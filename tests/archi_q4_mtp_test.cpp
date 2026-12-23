// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// tests/archi_q4_mtp_test.cpp - Wave 4a (Package C): unit + optional GPU parity test for the embedded-MTP overlays
// (own/q4/weights/mtp_gguf_q4.hpp, own/q4/runtime/{state_slot_key_q4,q4_vram_budget,mtp_adaptive_q4}.hpp and the Wave 4a
// draft samplers sample_greedy_prob_map_biased_ctx / coupled_draft_sample_ctx of include_q4/archi/kernels/sampler.hpp).
//   1. a synthetic GGUF (the 23 source tensors of blk.40 that expand to the 26 dense plan tensors, plus 3 stacked expert
//      tensors with n_expert = 35 so that the 32-expert read chunk is crossed; split.count = 2 / split.no = 0 with shard 2 absent)
//   2. state_slot_key_q4 (single pass == the flat per-layer ordinals; Looped T = 3 offsets are unique)
//   3. q4_vram_budget MTP admission + the 10 GB fallback
//   4. mtp_adaptive_q4 (--mtp source resolution, the K = 2..4 adaptive chain)
//   5. GPU parity of the ctx-bias draft samplers (skipped without a GPU)
// Sections 1-4 run everywhere (the temporary GGUF is removed on every exit path).

#include "archi/core/gpu.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/sampler.hpp"
#include "runtime/mtp_adaptive_q4.hpp"
#include "runtime/q4_vram_budget.hpp"
#include "runtime/state_slot_key_q4.hpp"
#include "weights/mtp_gguf_q4.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <new>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace mg = archi_own::mtp_gguf_q4;
namespace ss = archi_own::state_slot_q4;
namespace vb = archi_own::q4_vram;
namespace ma = archi_own::mtp_adaptive_q4;
namespace ks = archi::kernels;
namespace cpu_tr = own::cpu::traits;

namespace {

int g_cases = 0;
int g_fail = 0;

void check(bool ok, const char* expr, int line) {
    ++g_cases;
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL archi_q4_mtp_test.cpp:%d: %s\n", line, expr);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

bool contains(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

// ---------------------------------------------------------------------------------------------------------------------
// synthetic GGUF writer
// ---------------------------------------------------------------------------------------------------------------------

constexpr uint32_t kF32 = 0, kQ5K = 13;
constexpr int64_t kNExpert = 35;   // crosses the 32-expert read chunk (0..31 | 32..34)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
};

void fill_random(Rng& r, std::vector<uint8_t>& v) {
    size_t i = 0;
    for (; i + 8 <= v.size(); i += 8) {
        const uint64_t x = r.next();
        std::memcpy(v.data() + i, &x, 8);
    }
    for (; i < v.size(); ++i) v[i] = (uint8_t) r.next();
}

/// Random Q5_K blocks (176 B / 256 values) whose two fp16 scales are small finite numbers, so that no value is NaN / Inf.
std::vector<uint8_t> gen_q5k(Rng& r, uint64_t rows, uint64_t cols) {
    const size_t nblk = (size_t) (rows * (cols / 256));
    std::vector<uint8_t> v(nblk * 176);
    fill_random(r, v);
    for (size_t b = 0; b < nblk; ++b) {
        const uint16_t d = (uint16_t) (0x2C00u + (r.next() & 0x3FFu));      // 0.0625 .. 0.125
        const uint16_t dmin = (uint16_t) (0x2800u + (r.next() & 0x3FFu));   // 0.03125 .. 0.0625
        std::memcpy(v.data() + b * 176, &d, 2);
        std::memcpy(v.data() + b * 176 + 2, &dmin, 2);
    }
    return v;
}

std::vector<uint8_t> gen_f32(Rng& r, uint64_t n) {
    std::vector<uint8_t> v((size_t) n * 4);
    for (uint64_t i = 0; i < n; ++i) {
        const float f = (float) ((double) (r.next() >> 40) / (double) (1u << 24)) * 2.0f - 1.0f;
        std::memcpy(v.data() + (size_t) i * 4, &f, 4);
    }
    return v;
}

struct TensorSpec {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> shape;   // GGUF order: dim 0 varies fastest
    std::vector<uint8_t> data;
};

struct GgufOpts {
    std::string arch = "qwen4exp";
    int64_t block_count = 41;
    int64_t nextn = 1;     // < 0: key absent
    bool split = true;     // split.count = 2, split.no = 0
};

struct Bin {
    std::vector<uint8_t> b;
    template <class T> void put(T v) {
        const size_t o = b.size();
        b.resize(o + sizeof(T));
        std::memcpy(b.data() + o, &v, sizeof(T));
    }
    void str(const std::string& s) {
        put<uint64_t>((uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
};

uint64_t align32(uint64_t v) { return (v + 31) / 32 * 32; }

bool write_gguf(const fs::path& path, const std::vector<const TensorSpec*>& ts, const GgufOpts& o) {
    Bin kv;
    uint64_t n_kv = 0;
    const auto kv_str = [&](const char* k, const std::string& v) { kv.str(k); kv.put<uint32_t>(8); kv.str(v); ++n_kv; };
    const auto kv_u32 = [&](const char* k, uint32_t v) { kv.str(k); kv.put<uint32_t>(4); kv.put<uint32_t>(v); ++n_kv; };
    const auto kv_u16 = [&](const char* k, uint16_t v) { kv.str(k); kv.put<uint32_t>(2); kv.put<uint16_t>(v); ++n_kv; };
    kv_str("general.architecture", o.arch);
    kv_u32("general.alignment", 32);
    kv_u32("qwen4exp.block_count", (uint32_t) o.block_count);
    if (o.nextn >= 0) kv_u32("qwen4exp.nextn_predict_layers", (uint32_t) o.nextn);
    kv_u32("qwen4exp.embedding_length", 2048);
    kv_u32("qwen4exp.expert_count", 256);   // the model's guard value; the stacked tensors carry only kNExpert experts
    kv_u32("qwen4exp.expert_used_count", 8);
    kv_u32("qwen4exp.attention.head_count", 16);
    kv_u32("qwen4exp.attention.head_count_kv", 2);
    if (o.split) {
        kv_u16("split.count", 2);
        kv_u16("split.no", 0);
    }

    std::vector<uint64_t> offs;
    uint64_t cursor = 0;
    Bin hdr;
    hdr.put<uint32_t>(0x46554747u);   // "GGUF"
    hdr.put<uint32_t>(3);
    hdr.put<uint64_t>((uint64_t) ts.size());
    hdr.put<uint64_t>(n_kv);
    hdr.b.insert(hdr.b.end(), kv.b.begin(), kv.b.end());
    for (const TensorSpec* t : ts) {
        cursor = align32(cursor);
        offs.push_back(cursor);
        hdr.str(t->name);
        hdr.put<uint32_t>((uint32_t) t->shape.size());
        for (uint64_t d : t->shape) hdr.put<uint64_t>(d);
        hdr.put<uint32_t>(t->type);
        hdr.put<uint64_t>(cursor);
        cursor += t->data.size();
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    const auto pad_to = [&](uint64_t from, uint64_t to) {
        static const char zeros[64] = {};
        while (from < to) {
            const uint64_t n = std::min<uint64_t>(sizeof(zeros), to - from);
            f.write(zeros, (std::streamsize) n);
            from += n;
        }
    };
    f.write(reinterpret_cast<const char*>(hdr.b.data()), (std::streamsize) hdr.b.size());
    const uint64_t data_start = align32(hdr.b.size());
    pad_to(hdr.b.size(), data_start);
    uint64_t pos = 0;   // relative to data_start
    for (size_t i = 0; i < ts.size(); ++i) {
        pad_to(pos, offs[i]);
        f.write(reinterpret_cast<const char*>(ts[i]->data.data()), (std::streamsize) ts[i]->data.size());
        pos = offs[i] + ts[i]->data.size();
    }
    f.flush();
    return (bool) f;
}

struct TempDir {
    fs::path dir;
    TempDir() {
        const auto t = std::chrono::high_resolution_clock::now().time_since_epoch().count();
        dir = fs::temp_directory_path() / ("archi_q4_mtp_test_" + std::to_string((long long) t));
        std::error_code ec;
        fs::create_directories(dir, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

// ---- the 23 source tensors of blk.40 (independent of the table inside mtp_gguf_q4.hpp) ----

struct SrcDef {
    const char* src;
    uint32_t type;
    uint64_t ne0, ne1;   // ne1 == 0: a 1-D tensor
};

const SrcDef kSrcDefs[] = {
    {"nextn.enorm.weight", kF32, 2048, 0},
    {"nextn.hnorm.weight", kF32, 8192, 0},
    {"hc_attn_norm.weight", kF32, 8192, 0},
    {"attn_q_norm.weight", kF32, 256, 0},
    {"attn_k_norm.weight", kF32, 256, 0},
    {"hc_ffn_norm.weight", kF32, 8192, 0},
    {"nextn.hc_head_norm.weight", kF32, 8192, 0},
    {"nextn.eh_proj.weight", kQ5K, 4096, 2048},
    {"attn_q.weight", kQ5K, 2048, 8192},
    {"attn_k.weight", kQ5K, 2048, 512},
    {"attn_v.weight", kQ5K, 2048, 512},
    {"attn_output.weight", kQ5K, 4096, 2048},
    {"ffn_gate_shexp.weight", kQ5K, 2048, 512},
    {"ffn_up_shexp.weight", kQ5K, 2048, 512},
    {"ffn_down_shexp.weight", kQ5K, 512, 2048},
    {"hc_attn_down_inject.weight", kQ5K, 8192, 260},
    {"hc_attn_up.weight", kQ5K, 256, 8192},
    {"hc_ffn_down_inject.weight", kQ5K, 8192, 260},
    {"hc_ffn_up.weight", kQ5K, 256, 8192},
    {"nextn.hc_head_down.weight", kQ5K, 8192, 256},
    {"nextn.hc_head_up.weight", kQ5K, 256, 8192},
    {"ffn_gate_inp.weight", kF32, 2048, 256},
    {"ffn_gate_inp_shexp.weight", kF32, 2048, 0},
};

enum class Kind { F32, Quant, EhFront, EhBack, Bf16 };

struct OutDef {
    const char* out;
    const char* src;
    Kind kind;
    int64_t row0, rows;
};

// the 26 logical outputs: 7 F32 + 9 quantized (eh_proj twice) + 10 BF16
const OutDef kOutDefs[] = {
    {"pre_fc_norm_embedding.weight", "nextn.enorm.weight", Kind::F32, 0, 1},
    {"pre_fc_norm_hidden.weight", "nextn.hnorm.weight", Kind::F32, 0, 1},
    {"attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight", Kind::F32, 0, 1},
    {"self_attn.q_norm.weight", "attn_q_norm.weight", Kind::F32, 0, 1},
    {"self_attn.k_norm.weight", "attn_k_norm.weight", Kind::F32, 0, 1},
    {"mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight", Kind::F32, 0, 1},
    {"hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight", Kind::F32, 0, 1},
    {"fc_embedding.weight", "nextn.eh_proj.weight", Kind::EhFront, 0, 2048},
    {"fc_hidden.weight", "nextn.eh_proj.weight", Kind::EhBack, 0, 2048},
    {"self_attn.q_proj.weight", "attn_q.weight", Kind::Quant, 0, 8192},
    {"self_attn.k_proj.weight", "attn_k.weight", Kind::Quant, 0, 512},
    {"self_attn.v_proj.weight", "attn_v.weight", Kind::Quant, 0, 512},
    {"self_attn.o_proj.weight", "attn_output.weight", Kind::Quant, 0, 2048},
    {"mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", Kind::Quant, 0, 512},
    {"mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", Kind::Quant, 0, 512},
    {"mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", Kind::Quant, 0, 2048},
    {"attn_hyper_connection.input_mix_weight_down.weight", "hc_attn_down_inject.weight", Kind::Bf16, 0, 256},
    {"attn_hyper_connection.block_inject_weight.weight", "hc_attn_down_inject.weight", Kind::Bf16, 256, 4},
    {"attn_hyper_connection.input_mix_weight_up.weight", "hc_attn_up.weight", Kind::Bf16, 0, 8192},
    {"mlp_hyper_connection.input_mix_weight_down.weight", "hc_ffn_down_inject.weight", Kind::Bf16, 0, 256},
    {"mlp_hyper_connection.block_inject_weight.weight", "hc_ffn_down_inject.weight", Kind::Bf16, 256, 4},
    {"mlp_hyper_connection.input_mix_weight_up.weight", "hc_ffn_up.weight", Kind::Bf16, 0, 8192},
    {"hyper_connection_mixer.input_mix_weight_down.weight", "nextn.hc_head_down.weight", Kind::Bf16, 0, 256},
    {"hyper_connection_mixer.input_mix_weight_up.weight", "nextn.hc_head_up.weight", Kind::Bf16, 0, 8192},
    {"mlp.gate.weight", "ffn_gate_inp.weight", Kind::Bf16, 0, 256},
    {"mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight", Kind::Bf16, 0, 1},
};

// F32 bit patterns put at the start of ffn_gate_inp row 0 and their bfloat16 round-to-nearest-even results
struct RneCase { uint32_t f32_bits; uint16_t bf16; };
const RneCase kRne[] = {
    {0x3F808000u, 0x3F80},   // tie, even lsb: stays
    {0x3F818000u, 0x3F82},   // tie, odd lsb: rounds up to even
    {0x3F808001u, 0x3F81},   // just above the tie: up
    {0x3F807FFFu, 0x3F80},   // just below the tie: down
    {0x7FC00001u, 0x7FC0},   // quiet NaN stays a quiet NaN
    {0x7F800001u, 0x7FC0},   // signaling NaN becomes quiet (never an Inf)
    {0xFFC00000u, 0xFFC0},   // negative NaN
    {0x7F800000u, 0x7F80},   // +Inf
    {0xFF800000u, 0xFF80},   // -Inf
    {0x00008000u, 0x0000},   // subnormal tie, even
    {0x80008000u, 0x8000},   // negative subnormal tie, even
    {0x7F7FFFFFu, 0x7F80},   // FLT_MAX rounds to +Inf
};

struct Fixture {
    std::vector<TensorSpec> dense;   // the 23 sources
    TensorSpec gate, up, down;       // 3-D stacked experts, kNExpert experts
    std::map<std::string, const TensorSpec*> by_src;
};

void build_fixture(Fixture& fx) {
    fx.dense.reserve(sizeof(kSrcDefs) / sizeof(kSrcDefs[0]));
    uint64_t seed = 1;
    for (const SrcDef& d : kSrcDefs) {
        TensorSpec t;
        t.name = std::string("blk.40.") + d.src;
        t.type = d.type;
        t.shape = d.ne1 == 0 ? std::vector<uint64_t>{d.ne0} : std::vector<uint64_t>{d.ne0, d.ne1};
        Rng r(seed++);
        const uint64_t rows = d.ne1 == 0 ? 1 : d.ne1;
        t.data = d.type == kF32 ? gen_f32(r, d.ne0 * rows) : gen_q5k(r, rows, d.ne0);
        if (std::strcmp(d.src, "ffn_gate_inp.weight") == 0) {
            for (size_t i = 0; i < sizeof(kRne) / sizeof(kRne[0]); ++i) std::memcpy(t.data.data() + i * 4, &kRne[i].f32_bits, 4);
        }
        fx.dense.push_back(std::move(t));
    }
    for (const TensorSpec& t : fx.dense) fx.by_src[t.name.substr(7)] = &t;
    const auto make3 = [&](TensorSpec& t, const char* n, uint64_t ne0, uint64_t ne1, uint64_t s) {
        Rng r(s);
        t.name = std::string("blk.40.") + n;
        t.type = kQ5K;
        t.shape = {ne0, ne1, (uint64_t) kNExpert};
        t.data = gen_q5k(r, ne1 * (uint64_t) kNExpert, ne0);
    };
    make3(fx.gate, "ffn_gate_exps.weight", 2048, 512, 901);
    make3(fx.up, "ffn_up_exps.weight", 2048, 512, 902);
    make3(fx.down, "ffn_down_exps.weight", 512, 2048, 903);
}

const mg::EmbeddedMtpTensorDesc* find_desc(const mg::EmbeddedMtpPlan& p, const char* name) {
    for (const auto& d : p.tensors)
        if (d.name == name) return &d;
    return nullptr;
}

/// Verify every logical output of the dense host image against the source payloads.
void verify_dense(const Fixture& fx, const mg::EmbeddedMtpPlan& plan, const std::vector<uint8_t>& host, bool eh_swap) {
    CHECK(host.size() == plan.dense_bytes);
    for (const OutDef& o : kOutDefs) {
        const mg::EmbeddedMtpTensorDesc* d = find_desc(plan, o.out);
        CHECK(d != nullptr);
        if (!d || d->off + d->bytes > host.size()) continue;
        const TensorSpec& s = *fx.by_src.at(o.src);
        const uint8_t* dst = host.data() + d->off;
        const int64_t ne0 = (int64_t) s.shape[0];
        const uint64_t row_bytes = (uint64_t) cpu_tr::row_size((int) s.type, ne0);
        bool ok = true;
        switch (o.kind) {
            case Kind::F32:
            case Kind::Quant:
                ok = d->bytes == s.data.size() && std::memcmp(dst, s.data.data(), s.data.size()) == 0;
                break;
            case Kind::EhFront:
            case Kind::EhBack: {
                const uint64_t half = row_bytes / 2;
                const bool back = (o.kind == Kind::EhBack) != eh_swap;   // eh_swap exchanges the two halves
                ok = d->bytes == half * (uint64_t) o.rows;
                for (int64_t r = 0; ok && r < o.rows; ++r)
                    ok = std::memcmp(dst + (size_t) r * half, s.data.data() + (size_t) r * row_bytes + (back ? half : 0), (size_t) half) == 0;
                break;
            }
            case Kind::Bf16: {
                ok = d->bytes == (uint64_t) o.rows * (uint64_t) ne0 * 2;
                std::vector<uint16_t> ref((size_t) ne0);
                for (int64_t r = 0; ok && r < o.rows; ++r) {
                    ok = mg::dequant_row_to_bf16((int) s.type, s.data.data() + (size_t) (o.row0 + r) * row_bytes, ne0, ref.data()) &&
                         std::memcmp(ref.data(), dst + (size_t) r * (size_t) ne0 * 2, (size_t) ne0 * 2) == 0;
                }
                break;
            }
        }
        check(ok, o.out, __LINE__);
    }
    // the dense image is laid out without overlaps, every tensor 256-byte aligned
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    bool aligned = true;
    for (const auto& d : plan.tensors) {
        aligned = aligned && d.off % mg::kDenseAlign == 0;
        spans.emplace_back(d.off, d.off + d.bytes);
    }
    std::sort(spans.begin(), spans.end());
    bool disjoint = !spans.empty() && spans.back().second <= plan.dense_bytes;
    for (size_t i = 1; i < spans.size(); ++i) disjoint = disjoint && spans[i - 1].second <= spans[i].first;
    CHECK(aligned && disjoint);
}

void test_mtp_gguf_q4() {
    // ---- pure helpers ----
    {
        const auto bf = [](uint32_t bits) {
            float f;
            std::memcpy(&f, &bits, 4);
            return mg::f32_to_bf16_rne(f);
        };
        for (const RneCase& c : kRne) CHECK(bf(c.f32_bits) == c.bf16);
        CHECK(bf(0x3F800000u) == 0x3F80 && bf(0xBF800000u) == 0xBF80);   // +-1.0 are exact
        uint16_t out[4] = {};
        uint8_t junk[8] = {};
        CHECK(!mg::dequant_row_to_bf16(mg::kTypeF32, nullptr, 4, out));
        CHECK(!mg::dequant_row_to_bf16(mg::kTypeF32, junk, 4, nullptr));
        CHECK(!mg::dequant_row_to_bf16(mg::kTypeF32, junk, 0, out));
        CHECK(!mg::dequant_row_to_bf16(mg::kTypeQ5_K, junk, 100, out));   // not whole blocks
        CHECK(!mg::dequant_row_to_bf16(2, junk, 32, out));                // Q4_0 is not a supported source
        const uint16_t src_bf[4] = {1, 2, 0x7FC0, 0x8000};
        CHECK(mg::dequant_row_to_bf16(mg::kTypeBF16, reinterpret_cast<const uint8_t*>(src_bf), 4, out) &&
              std::memcmp(out, src_bf, sizeof(src_bf)) == 0);
    }

    TempDir tmp;
    const fs::path full = tmp.dir / "mtp-synth-00001-of-00002.gguf";   // shard 2 is deliberately absent
    CHECK(!fs::exists(tmp.dir / "mtp-synth-00002-of-00002.gguf"));

    // ---- negative cases: tiny headers first ----
    {
        std::string err;
        mg::EmbeddedMtpPlan plan;
        CHECK(!mg::probe_embedded_mtp_gguf((tmp.dir / "nope.gguf").string(), &plan, &err) && !err.empty());   // missing file
        GgufOpts o;
        o.block_count = 40;
        o.nextn = 0;
        const fs::path p0 = tmp.dir / "nonextn.gguf";
        CHECK(write_gguf(p0, {}, o));
        err.clear();
        CHECK(!mg::probe_embedded_mtp_gguf(p0.string(), &plan, &err) && !err.empty() && contains(err, "nextn_predict_layers"));
        CHECK(!mg::has_embedded_mtp_gguf(p0.string()));
        o.nextn = -1;   // the key is absent altogether
        CHECK(write_gguf(p0, {}, o));
        err.clear();
        CHECK(!mg::probe_embedded_mtp_gguf(p0.string(), &plan, &err) && !err.empty());
        o = GgufOpts{};
        o.arch = "llama";
        CHECK(write_gguf(p0, {}, o));
        err.clear();
        CHECK(!mg::probe_embedded_mtp_gguf(p0.string(), nullptr, &err) && contains(err, "qwen4exp"));
        o = GgufOpts{};
        o.block_count = 42;   // 42 - 1 != 40
        CHECK(write_gguf(p0, {}, o));
        err.clear();
        CHECK(!mg::probe_embedded_mtp_gguf(p0.string(), nullptr, &err) && !err.empty());
        o = GgufOpts{};
        CHECK(write_gguf(p0, {}, o));   // nextn = 1 but no tensors at all
        err.clear();
        CHECK(!mg::probe_embedded_mtp_gguf(p0.string(), nullptr, &err) && contains(err, "blk.40.nextn.enorm.weight"));

        TensorSpec t;
        t.name = "blk.40.nextn.enorm.weight";
        t.type = kF32;
        t.shape = {1024};   // wrong length
        t.data.assign(4096, 0);
        CHECK(write_gguf(p0, {&t}, o));
        err.clear();
        CHECK(!mg::probe_embedded_mtp_gguf(p0.string(), nullptr, &err) && contains(err, "shape"));
        t.shape = {2048};
        t.type = kQ5K;   // wrong type for a norm
        t.data.assign(1408, 0);
        CHECK(write_gguf(p0, {&t}, o));
        err.clear();
        CHECK(!mg::probe_embedded_mtp_gguf(p0.string(), nullptr, &err) && contains(err, "F32"));
        t.type = kF32;   // right type and shape, but the payload is cut short
        t.data.assign(100, 0);
        CHECK(write_gguf(p0, {&t}, o));
        err.clear();
        CHECK(!mg::probe_embedded_mtp_gguf(p0.string(), nullptr, &err) && contains(err, "outside the file"));
    }

    // ---- the full synthetic file ----
    Fixture fx;
    build_fixture(fx);
    std::vector<const TensorSpec*> all;
    for (const TensorSpec& t : fx.dense) all.push_back(&t);
    CHECK(fx.dense.size() == 23);

    {   // dense part only: the experts are missing
        const fs::path pd = tmp.dir / "dense-only.gguf";
        CHECK(write_gguf(pd, all, GgufOpts{}));
        std::string err;
        CHECK(!mg::probe_embedded_mtp_gguf(pd.string(), nullptr, &err) && contains(err, "ffn_gate_exps"));
        std::error_code ec;
        fs::remove(pd, ec);
    }

    all.push_back(&fx.gate);
    all.push_back(&fx.up);
    all.push_back(&fx.down);
    CHECK(write_gguf(full, all, GgufOpts{}));
    const std::string path = full.string();

    mg::EmbeddedMtpPlan plan;
    std::string err;
    CHECK(mg::probe_embedded_mtp_gguf(path, &plan, &err) && err.empty());
    CHECK(mg::has_embedded_mtp_gguf(path));
    CHECK(mg::probe_embedded_mtp_gguf(path, nullptr, nullptr));
    CHECK(plan.mtp_layer == 40);
    CHECK(plan.tensors.size() == 26);
    CHECK(plan.dense_bytes > 0 && plan.dense_bytes % mg::kDenseAlign == 0);
    CHECK(plan.experts.n_expert == kNExpert);
    CHECK(plan.experts.gu_type == 13 && plan.experts.d_type == 13);
    CHECK(plan.experts.n_embd == 2048 && plan.experts.n_ff == 512);
    CHECK(plan.experts.gate_bytes == 720896);
    CHECK(plan.experts.blob_bytes == 2162688);
    CHECK(plan.experts.up_off == 720896);
    CHECK(plan.experts.down_off == 1441792);
    CHECK(plan.experts.total_bytes == 2162688ull * (uint64_t) kNExpert);
    CHECK(plan.experts.gate_file_off < plan.experts.up_file_off && plan.experts.up_file_off < plan.experts.down_file_off);
    {
        // the kinds of the 26 outputs: 7 f32 / 9 q5_k / 10 bf16
        int nf = 0, nq = 0, nb = 0;
        for (const auto& d : plan.tensors) {
            nf += d.kind == "f32";
            nq += d.kind == "q5_k";
            nb += d.kind == "bf16";
        }
        CHECK(nf == 7 && nq == 9 && nb == 10);
        const auto* fe = find_desc(plan, "fc_embedding.weight");
        const auto* fh = find_desc(plan, "fc_hidden.weight");
        CHECK(fe && fh && fe->bytes == fh->bytes && fe->bytes == 2048ull * 1408ull);
        const auto* dn = find_desc(plan, "attn_hyper_connection.input_mix_weight_down.weight");
        const auto* inj = find_desc(plan, "attn_hyper_connection.block_inject_weight.weight");
        CHECK(dn && inj && dn->bytes == 256ull * 8192 * 2 && inj->bytes == 4ull * 8192 * 2);
    }

    // dense: both orientations of eh_proj
    for (const bool swap : {false, true}) {
        std::vector<uint8_t> host;
        err.clear();
        CHECK(mg::load_embedded_mtp_dense_host(path, plan, host, swap, err) && err.empty());
        verify_dense(fx, plan, host, swap);
        if (!swap) {
            // the two orientations differ only in the eh_proj halves
            std::vector<uint8_t> host2;
            CHECK(mg::load_embedded_mtp_dense_host(path, plan, host2, true, err));
            const auto* fe = find_desc(plan, "fc_embedding.weight");
            const auto* fh = find_desc(plan, "fc_hidden.weight");
            CHECK(fe && fh);
            if (fe && fh) {
                CHECK(std::memcmp(host.data() + fe->off, host2.data() + fh->off, (size_t) fe->bytes) == 0);   // swap moves half 0 -> fh
                CHECK(std::memcmp(host.data() + fh->off, host2.data() + fe->off, (size_t) fh->bytes) == 0);   // swap moves half 1 -> fe
                CHECK(std::memcmp(host.data() + fe->off, host2.data() + fe->off, (size_t) fe->bytes) != 0);   // random data: halves differ
                bool rest_equal = true;
                for (const auto& d : plan.tensors) {
                    if (&d == fe || &d == fh) continue;
                    rest_equal = rest_equal && std::memcmp(host.data() + d.off, host2.data() + d.off, (size_t) d.bytes) == 0;
                }
                CHECK(rest_equal);
            }
            // hc_attn_down_inject: first 256 rows = down, last 4 rows = inject, against an independent dequantizer
            const TensorSpec& src = *fx.by_src.at("hc_attn_down_inject.weight");
            const auto* dd = find_desc(plan, "attn_hyper_connection.input_mix_weight_down.weight");
            const auto* di = find_desc(plan, "attn_hyper_connection.block_inject_weight.weight");
            CHECK(dd && di);
            if (dd && di) {
                const uint64_t rb = (uint64_t) cpu_tr::row_size(13, 8192);
                std::vector<float> fl(8192);
                const int64_t src_rows[] = {0, 255, 256, 259};
                for (const int64_t r : src_rows) {
                    cpu_tr::to_float(13, src.data.data() + (size_t) r * rb, fl.data(), 8192);
                    const uint8_t* got = r < 256 ? host.data() + dd->off + (size_t) r * 8192 * 2
                                                 : host.data() + di->off + (size_t) (r - 256) * 8192 * 2;
                    bool ok = true;
                    for (int i = 0; ok && i < 8192; ++i) {
                        uint16_t g;
                        std::memcpy(&g, got + (size_t) i * 2, 2);
                        ok = g == mg::f32_to_bf16_rne(fl[(size_t) i]);
                    }
                    CHECK(ok);
                }
            }
            // ffn_gate_inp F32 -> BF16 RNE (ties-to-even, NaN, Inf, subnormal)
            const auto* gi = find_desc(plan, "mlp.gate.weight");
            CHECK(gi != nullptr);
            if (gi) {
                bool ok = true;
                for (size_t i = 0; i < sizeof(kRne) / sizeof(kRne[0]); ++i) {
                    uint16_t g;
                    std::memcpy(&g, host.data() + gi->off + i * 2, 2);
                    ok = ok && g == kRne[i].bf16;
                }
                CHECK(ok);
            }
        }
    }
    {   // a plan that does not belong to the file is refused with a message
        mg::EmbeddedMtpPlan bad = plan;
        bad.tensors.pop_back();
        std::vector<uint8_t> host;
        std::string e2;
        CHECK(!mg::load_embedded_mtp_dense_host(path, bad, host, false, e2) && !e2.empty());
    }

    // experts: 0..34 in order, [gate | up | down] byte for byte, across the 31 -> 32 chunk boundary
    {
        const auto& x = plan.experts;
        const size_t gb = (size_t) x.gate_bytes, db = (size_t) (x.blob_bytes - x.down_off);
        std::vector<int64_t> seen;
        bool bytes_ok = true, size_ok = true;
        err.clear();
        const bool ok = mg::stream_embedded_mtp_experts(
            path, plan,
            [&](int64_t idx, const uint8_t* blob, size_t n) {
                seen.push_back(idx);
                size_ok = size_ok && n == (size_t) x.blob_bytes;
                if (idx < 0 || idx >= kNExpert || n != (size_t) x.blob_bytes) return false;
                bytes_ok = bytes_ok && std::memcmp(blob, fx.gate.data.data() + (size_t) idx * gb, gb) == 0 &&
                           std::memcmp(blob + x.up_off, fx.up.data.data() + (size_t) idx * gb, gb) == 0 &&
                           std::memcmp(blob + x.down_off, fx.down.data.data() + (size_t) idx * db, db) == 0;
                return true;
            },
            err);
        CHECK(ok && err.empty());
        CHECK(seen.size() == (size_t) kNExpert);
        bool in_order = true;
        for (size_t i = 0; i < seen.size(); ++i) in_order = in_order && seen[i] == (int64_t) i;
        CHECK(in_order);
        CHECK(size_ok && bytes_ok);
        CHECK(gb + gb + db == (size_t) x.blob_bytes);

        // the callback may stop the stream (the 32nd expert is in the second chunk)
        int64_t last = -1;
        err.clear();
        CHECK(!mg::stream_embedded_mtp_experts(
                  path, plan, [&](int64_t idx, const uint8_t*, size_t) { last = idx; return idx < 32; }, err) &&
              last == 32 && contains(err, "stopped"));
        // an inconsistent plan is refused before anything is read
        mg::EmbeddedMtpPlan empty;
        err.clear();
        CHECK(!mg::stream_embedded_mtp_experts(path, empty, [](int64_t, const uint8_t*, size_t) { return true; }, err) && !err.empty());
        mg::EmbeddedMtpPlan skew = plan;
        skew.experts.down_off += 32;
        err.clear();
        CHECK(!mg::stream_embedded_mtp_experts(path, skew, [](int64_t, const uint8_t*, size_t) { return true; }, err) && !err.empty());
        err.clear();
        CHECK(!mg::stream_embedded_mtp_experts((tmp.dir / "gone.gguf").string(), plan, [](int64_t, const uint8_t*, size_t) { return true; }, err) &&
              !err.empty());
    }

    // the probe result feeds the --mtp resolution (auto-detect of the embedded layer)
    {
        const auto r = ma::resolve_mtp_source("", 5, path, false, mg::has_embedded_mtp_gguf(path));
        CHECK(r.kind == ma::MtpSourceKind::EmbeddedGguf && r.path == path && r.auto_detected);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// state_slot_key_q4
// ---------------------------------------------------------------------------------------------------------------------

static_assert(ss::LayerSlotLayout::q4_default(40, 3).total_gdn_slots() == 90, "T=3 GDN slots");
static_assert(ss::LayerSlotLayout::q4_default(40, 3).total_qsa_slots() == 30, "T=3 QSA slots");
static_assert(ss::LayerSlotLayout::q4_default(40, 0).is_single_pass(), "n_pass_slots < 1 is clamped to 1");

void test_state_slot_key() {
    {
        const auto L = ss::LayerSlotLayout::q4_default(40, 1);
        CHECK(L.is_single_pass());
        CHECK(L.total_gdn_slots() == 30 && L.total_qsa_slots() == 10);
        CHECK(L.gdn_layers_per_pass() == 30 && L.qsa_layers_per_pass() == 10);
        int gdn_flat = 0, qsa_flat = 0;   // the existing flat per-layer arrays: GDN and QSA layers counted in layer order
        bool ok = true;
        for (int layer = 0; layer < 40; ++layer) {
            const bool is_qsa = layer % 4 == 3;
            ok = ok && L.is_qsa_layer(layer) == is_qsa;
            ok = ok && L.gdn_slot_index({layer, 0}) == (is_qsa ? -1 : gdn_flat);
            ok = ok && L.qsa_slot_index({layer, 0}) == (is_qsa ? qsa_flat : -1);
            ok = ok && L.gdn_ordinal_in_pass(layer) == (is_qsa ? -1 : gdn_flat);
            ok = ok && L.qsa_ordinal_in_pass(layer) == (is_qsa ? qsa_flat : -1);
            (is_qsa ? qsa_flat : gdn_flat) += 1;
        }
        CHECK(ok);
        CHECK(gdn_flat == 30 && qsa_flat == 10);
        // out of range layer / pass, and the wrong kind of layer
        CHECK(L.gdn_slot_index({-1, 0}) == -1 && L.gdn_slot_index({40, 0}) == -1 && L.gdn_slot_index({1000, 0}) == -1);
        CHECK(L.qsa_slot_index({-1, 0}) == -1 && L.qsa_slot_index({40, 0}) == -1 && L.qsa_slot_index({1000, 0}) == -1);
        CHECK(L.gdn_slot_index({3, 0}) == -1 && L.qsa_slot_index({0, 0}) == -1);
        CHECK(L.gdn_slot_index({0, 1}) == -1 && L.qsa_slot_index({3, 1}) == -1 && L.gdn_slot_index({0, -1}) == -1);
        // the offsets reduce to the plain ordinals
        CHECK(L.gdn_state_offset_floats({4, 0}, 1000) == 3000 && L.gdn_state_offset_floats({3, 0}, 1000) == 0);
        CHECK(L.verify_qsa_snap_offset({39, 0}, 50) == 450 && L.verify_gdn_snap_offset({39, 0}, 50) == 0);
        CHECK((ss::StateSlotKey{4, 1} == ss::StateSlotKey{4, 1} && !(ss::StateSlotKey{4, 1} == ss::StateSlotKey{4, 0})));
    }
    {
        const auto L = ss::LayerSlotLayout::q4_default(40, 3);   // Looped T = 3
        CHECK(!L.is_single_pass());
        CHECK(L.total_gdn_slots() == 90 && L.total_qsa_slots() == 30);
        std::set<int32_t> gdn_idx, qsa_idx;
        std::set<uint64_t> gdn_off, snap_off, qsa_off;
        bool range_ok = true;
        const auto single = ss::LayerSlotLayout::q4_default(40, 1);
        bool pass0_matches_single = true;
        for (int32_t pass = 0; pass < 3; ++pass) {
            for (int32_t layer = 0; layer < 40; ++layer) {
                const ss::StateSlotKey k{layer, pass};
                if (L.is_qsa_layer(layer)) {
                    const int32_t q = L.qsa_slot_index(k);
                    range_ok = range_ok && q >= 0 && q < 30 && L.gdn_slot_index(k) == -1;
                    qsa_idx.insert(q);
                    qsa_off.insert(L.verify_qsa_snap_offset(k, 4096));
                    if (pass == 0) pass0_matches_single = pass0_matches_single && q == single.qsa_slot_index({layer, 0});
                } else {
                    const int32_t g = L.gdn_slot_index(k);
                    range_ok = range_ok && g >= 0 && g < 90 && L.qsa_slot_index(k) == -1;
                    gdn_idx.insert(g);
                    gdn_off.insert(L.gdn_state_offset_floats(k, 8192));
                    snap_off.insert(L.verify_gdn_snap_offset(k, 8192));
                    if (pass == 0) pass0_matches_single = pass0_matches_single && g == single.gdn_slot_index({layer, 0});
                }
            }
        }
        CHECK(range_ok);
        CHECK(pass0_matches_single);   // pass 0 of the looped layout is the single-pass layout
        CHECK(gdn_idx.size() == 90 && *gdn_idx.begin() == 0 && *gdn_idx.rbegin() == 89);   // unique, dense, no duplicate
        CHECK(qsa_idx.size() == 30 && *qsa_idx.begin() == 0 && *qsa_idx.rbegin() == 29);
        CHECK(gdn_off.size() == 90 && snap_off.size() == 90 && qsa_off.size() == 30);
        CHECK(*gdn_off.rbegin() == 89ull * 8192ull && *qsa_off.rbegin() == 29ull * 4096ull);
        CHECK(L.gdn_slot_index({4, 1}) == 33 && L.gdn_slot_index({4, 2}) == 63);   // pass-major layout
        CHECK(L.gdn_slot_index({0, 3}) == -1 && L.qsa_slot_index({3, 3}) == -1);   // pass 3 does not exist for T = 3
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// q4_vram_budget: MTP admission
// ---------------------------------------------------------------------------------------------------------------------

void test_vram_budget_mtp() {
    constexpr uint64_t MiB = 1ull << 20;
    const uint64_t est64k = vb::estimate_mtp_vram_bytes(65536, true);   // the 64K window, INT8 KV

    // B70 32 GB, unlimited
    {
        const auto r = vb::plan_mtp_admission(0, 31000 * MiB, 27700 * MiB, est64k);
        CHECK(r.admit && std::strcmp(r.reason, "ok") == 0);
        CHECK(r.mtp_est_bytes == est64k);
        CHECK(r.remaining_cache_bytes > 20000 * MiB);
        const auto r256 = vb::plan_mtp_admission(0, 31000 * MiB, 27700 * MiB, vb::estimate_mtp_vram_bytes(262144, false));
        CHECK(r256.admit);   // even the 256K F16 window fits on the 32 GB card
    }
    // 10 GB B570 simulation (budget 9728 MiB), 64K: fixed = 31000 - 27706 = 3294 MiB
    {
        const auto br = vb::apply_vram_budget(31000 * MiB, 27706 * MiB, 9728);
        CHECK(br.fixed_used_bytes == 3294 * MiB && br.clamped);
        CHECK(vb::cache_budget_bytes(br) == (9728 - 3294 - 768) * MiB);   // low band reserve 768 MiB
        const auto r = vb::plan_mtp_admission(9728, 31000 * MiB, 27706 * MiB, est64k);
        CHECK(r.admit && std::strcmp(r.reason, "ok") == 0);
        CHECK(r.remaining_cache_bytes >= 4096 * MiB);
        CHECK(r.remaining_cache_bytes == (9728 - 3294 - 768) * MiB - est64k);
        const auto rf = vb::plan_mtp_admission(9728, 31000 * MiB, 27706 * MiB, vb::estimate_mtp_vram_bytes(65536, false));
        CHECK(rf.admit && rf.remaining_cache_bytes >= 4096 * MiB);   // F16 KV also leaves 4 GiB for the Expert Cache
    }
    // very low VRAM: falls back to no-MTP
    {
        const auto r = vb::plan_mtp_admission(5120, 31000 * MiB, 27706 * MiB, est64k);
        CHECK(!r.admit);
        CHECK(std::strcmp(r.reason, "insufficient_vram_budget_for_mtp") == 0);
        const uint64_t avail = (5120 - 3294 - 768) * MiB;
        CHECK(avail > est64k && r.remaining_cache_bytes == avail - est64k);
        CHECK(r.remaining_cache_bytes < vb::kDefaultMtpMinCacheBytes);
        // the threshold is exact: avail == est + min admits, one byte more is refused
        const uint64_t min_ok = avail - est64k;
        CHECK(vb::plan_mtp_admission(5120, 31000 * MiB, 27706 * MiB, est64k, min_ok).admit);
        CHECK(!vb::plan_mtp_admission(5120, 31000 * MiB, 27706 * MiB, est64k, min_ok + 1).admit);
        // a budget that is gone entirely
        const auto z = vb::plan_mtp_admission(3000, 31000 * MiB, 27706 * MiB, est64k);
        CHECK(!z.admit && z.remaining_cache_bytes == 0 && std::strcmp(z.reason, "insufficient_vram_budget_for_mtp") == 0);
    }
    // estimate_mtp_vram_bytes: monotonic
    {
        for (const int64_t w : {1024ll, 8192ll, 65536ll, 262144ll}) CHECK(vb::estimate_mtp_vram_bytes(w, true) < vb::estimate_mtp_vram_bytes(w, false));
        CHECK(vb::estimate_mtp_vram_bytes(8192, true) < vb::estimate_mtp_vram_bytes(65536, true));
        CHECK(vb::estimate_mtp_vram_bytes(65536, true) < vb::estimate_mtp_vram_bytes(262144, true));
        CHECK(vb::estimate_mtp_vram_bytes(8192, false) < vb::estimate_mtp_vram_bytes(65536, false));
        CHECK(vb::estimate_mtp_vram_bytes(65536, false) < vb::estimate_mtp_vram_bytes(262144, false));
        CHECK(vb::estimate_mtp_vram_bytes(0, true) == vb::estimate_mtp_vram_bytes(65536, true));    // window <= 0 counts as 65536 cells
        CHECK(vb::estimate_mtp_vram_bytes(-5, false) == vb::estimate_mtp_vram_bytes(65536, false));
        CHECK(vb::estimate_mtp_vram_bytes(8192, true, 3) < vb::estimate_mtp_vram_bytes(8192, true, 5));
        CHECK(vb::estimate_mtp_vram_bytes(8192, true, 5, 700 * MiB) - vb::estimate_mtp_vram_bytes(8192, true, 5, 606 * MiB) == 94 * MiB);
        // INT8 one-layer KV: 65536 cells x 1056 B; F16: x 2048 B
        CHECK(vb::estimate_mtp_vram_bytes(65536, false) - vb::estimate_mtp_vram_bytes(65536, true) == 65536ull * (2048 - 1056));
        CHECK(est64k > 606 * MiB && est64k < 1024 * MiB);   // about 700 MiB for the 64K INT8 window
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// mtp_adaptive_q4
// ---------------------------------------------------------------------------------------------------------------------

void test_mtp_adaptive() {
    using K = ma::MtpSourceKind;
    const std::string nat = "/models/body.gguf";
    {
        auto r = ma::resolve_mtp_source("embedded", 1, nat, false, true);   // spec < 2: nothing is drafted
        CHECK(r.kind == K::Off && r.path.empty() && contains(r.note, "spec < 2"));
        CHECK(ma::resolve_mtp_source("auto", 0, nat, false, true).kind == K::Off);
        CHECK(ma::resolve_mtp_source("auto", 2, nat, false, true).kind == K::EmbeddedGguf);   // 2 is the smallest depth

        r = ma::resolve_mtp_source("embedded", 5, nat, true, true);   // ARCHI_MTP_DISABLE wins over everything
        CHECK(r.kind == K::Off && contains(r.note, "ARCHI_MTP_DISABLE"));
        CHECK(ma::resolve_mtp_source("foo.gguf", 5, nat, true, true).kind == K::Off);

        for (const char* off : {"off", "none", "0", "OFF", "None"}) {
            r = ma::resolve_mtp_source(off, 5, nat, false, true);
            CHECK(r.kind == K::Off && contains(r.note, "--mtp"));
        }

        r = ma::resolve_mtp_source("auto", 5, nat, false, true);
        CHECK(r.kind == K::EmbeddedGguf && r.path == nat && r.auto_detected);
        r = ma::resolve_mtp_source("AUTO", 5, nat, false, true);
        CHECK(r.kind == K::EmbeddedGguf && r.auto_detected);
        r = ma::resolve_mtp_source("auto", 5, nat, false, false);
        CHECK(r.kind == K::Off && r.path.empty() && contains(r.note, "no embedded"));

        r = ma::resolve_mtp_source("", 5, nat, false, true);   // not given: auto-detect
        CHECK(r.kind == K::EmbeddedGguf && r.path == nat && r.auto_detected);
        r = ma::resolve_mtp_source("", 5, nat, false, false);
        CHECK(r.kind == K::Off && contains(r.note, "not requested"));

        r = ma::resolve_mtp_source("embedded", 5, nat, false, true);
        CHECK(r.kind == K::EmbeddedGguf && r.path == nat && !r.auto_detected);
        r = ma::resolve_mtp_source("embedded", 5, nat, false, false);
        CHECK(r.kind == K::Off && r.note.rfind("error:", 0) == 0);

        r = ma::resolve_mtp_source("foo.gguf", 5, nat, false, false);
        CHECK(r.kind == K::EmbeddedGguf && r.path == "foo.gguf" && !r.auto_detected);
        r = ma::resolve_mtp_source("D:/m/Draft.GGUF", 5, nat, false, true);   // the suffix is matched case-insensitively
        CHECK(r.kind == K::EmbeddedGguf && r.path == "D:/m/Draft.GGUF");
        r = ma::resolve_mtp_source("x.gguf_file", 5, nat, false, false);
        CHECK(r.kind == K::EmbeddedGguf && r.path == "x.gguf_file");
        r = ma::resolve_mtp_source("/path/rt", 5, nat, false, true);
        CHECK(r.kind == K::ExternalDir && r.path == "/path/rt" && !r.auto_detected);
        r = ma::resolve_mtp_source("/path/rt", 5, nat, false, false);
        CHECK(r.kind == K::ExternalDir && r.path == "/path/rt");
    }
    {
        for (const char* on : {"1", "true", "TRUE", "on", "On", "yes", "YES"}) CHECK(ma::mtp_kill_switched_str(on));
        for (const char* off : {"0", "", "off", "no", "false", "2"}) CHECK(!ma::mtp_kill_switched_str(off));
        CHECK(!ma::mtp_kill_switched_str(nullptr));
        CHECK(ma::is_gguf_path("a.gguf") && ma::is_gguf_path("A.GGUF_FILE") && !ma::is_gguf_path("a.bin") && !ma::is_gguf_path("gguf"));
        set_env("ARCHI_MTP_DISABLE", nullptr);
        CHECK(!ma::mtp_kill_switched());
        set_env("ARCHI_MTP_DISABLE", "1");
        CHECK(ma::mtp_kill_switched());
        set_env("ARCHI_MTP_DISABLE", "0");
        CHECK(!ma::mtp_kill_switched());
        set_env("ARCHI_MTP_DISABLE", nullptr);
        CHECK(!ma::mtp_kill_switched());
    }
    {   // AdaptiveDraftController
        ma::AdaptiveDraftController c;
        CHECK(c.accept_ema() == 0.65 && c.recommended_max_k() == 3);   // the initial EMA is the middle band
        for (int i = 0; i < 40; ++i) c.observe(4, 4);
        CHECK(c.accept_ema() > 0.9 && c.recommended_max_k() == 4);
        c.reset();
        CHECK(c.accept_ema() == 0.65 && c.recommended_max_k() == 3);
        for (int i = 0; i < 60; ++i) c.observe(10, 1);   // acceptance 0.1
        CHECK(c.accept_ema() < 0.15 && c.recommended_max_k() == 2);
        c.reset();
        CHECK(c.accept_ema() == 0.65 && c.recommended_max_k() == 3);

        // observations the controller must ignore / clamp
        c.observe(0, 3);
        c.observe(-2, 1);
        CHECK(c.accept_ema() == 0.65);
        c.observe(2, 9);    // accepted > offered is clamped to a ratio of 1
        const double after_hi = c.accept_ema();
        c.reset();
        c.observe(2, 2);
        CHECK(after_hi == c.accept_ema());
        c.reset();
        c.observe(2, -3);   // negative accepted is clamped to 0
        const double after_lo = c.accept_ema();
        c.reset();
        c.observe(2, 0);
        CHECK(after_lo == c.accept_ema() && after_lo < 0.65);

        // should_extend
        ma::AdaptiveDraftController hi;
        for (int i = 0; i < 40; ++i) hi.observe(4, 4);
        const float good[4] = {0.9f, 0.9f, 0.9f, 0.9f};
        const float weak[4] = {0.10f, 0.9f, 0.9f, 0.9f};
        CHECK(hi.should_extend(0, nullptr, 4) && hi.should_extend(0, weak, 4));   // always extends up to min_k = 1
        CHECK(hi.should_extend(1, good, 4) && hi.should_extend(3, good, 4));
        CHECK(!hi.should_extend(1, weak, 4));                                      // below step_prob_floor: the chain ends
        CHECK(hi.should_extend(1, nullptr, 4));                                    // no confidence information
        CHECK(!hi.should_extend(4, good, 4) && !hi.should_extend(5, good, 8));     // recommended cap 4
        CHECK(!hi.should_extend(2, good, 2) && hi.should_extend(1, good, 2));      // the hard cap
        const float edge[2] = {0.9f, 0.19f};
        CHECK(hi.should_extend(2, edge, 4));                                       // 0.19 >= 0.18
        const float edge2[2] = {0.9f, 0.17f};
        CHECK(!hi.should_extend(2, edge2, 4));

        ma::AdaptiveDraftController lo;
        for (int i = 0; i < 60; ++i) lo.observe(10, 1);
        CHECK(lo.should_extend(1, good, 4) && !lo.should_extend(2, good, 4));      // low acceptance caps the chain at 2

        ma::AdaptiveChainConfig cfg;
        cfg.min_k = 2;
        ma::AdaptiveDraftController mk(cfg);
        const float weak2[2] = {0.9f, 0.10f};
        CHECK(mk.should_extend(1, weak, 4));       // below min_k: extends regardless of the confidence
        CHECK(!mk.should_extend(2, weak2, 4));     // at min_k a confidence below the floor ends the chain

        // max_k bounds the recommendation
        cfg = {};
        cfg.max_k = 3;
        ma::AdaptiveDraftController m3(cfg);
        for (int i = 0; i < 40; ++i) m3.observe(4, 4);
        CHECK(m3.recommended_max_k() == 3);
        cfg.max_k = 2;
        ma::AdaptiveDraftController m2(cfg);
        for (int i = 0; i < 40; ++i) m2.observe(4, 4);
        CHECK(m2.recommended_max_k() == 2);
        cfg.max_k = 1;
        ma::AdaptiveDraftController m1(cfg);
        for (int i = 0; i < 40; ++i) m1.observe(4, 4);
        CHECK(m1.recommended_max_k() == 1);
        CHECK(m1.config().max_k == 1);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU parity
// ---------------------------------------------------------------------------------------------------------------------

template <class T>
struct DevBuf {
    T* p = nullptr;
    explicit DevBuf(size_t n) { archi::gpu::alloc_device(&p, n * sizeof(T)); }
    ~DevBuf() { if (p) archi::gpu::free(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    bool up(const T* h, size_t n) { return p != nullptr && archi::gpu::copy(p, h, n * sizeof(T)); }
    bool down(T* h, size_t n) const { return p != nullptr && archi::gpu::copy(h, p, n * sizeof(T)); }
};

template <class T>
struct HostBuf {   // host-mapped USM the kernels read at run time
    T* h = nullptr;
    void* d = nullptr;
    explicit HostBuf(size_t n) {
        if (archi::gpu::alloc_host(&h, n * sizeof(T))) {
            std::memset(static_cast<void*>(h), 0, n * sizeof(T));
            if (!archi::gpu::device_pointer(&d, h)) d = nullptr;
        }
    }
    ~HostBuf() { if (h) archi::gpu::free(h); }
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    bool ok() const { return h != nullptr && d != nullptr; }
    const T* dev() const { return static_cast<const T*>(d); }
};

bool mask_bit(const uint32_t* m, int id) { return ((m[(size_t) id >> 5] >> (id & 31)) & 1u) != 0u; }

struct Oracle {
    int id = -1;
    float prob = 0.0f;
};

/// CPU reference of one row of sample_greedy_prob_map_biased_ctx (no logit_bias): ctx bias, argmax (lowest index wins a tie),
/// softmax probability of the winner, sub-vocabulary map.
Oracle oracle_row(const float* l, int nv, const int32_t* sub_to_id, int id_vocab, const uint32_t* ctx_mask, float scale, bool prev_ja) {
    std::vector<float> sc((size_t) nv);
    for (int v = 0; v < nv; ++v) {
        const int fid = sub_to_id ? sub_to_id[v] : v;
        float x = l[v];
        if (prev_ja && scale != 0.0f && fid >= 0 && fid < id_vocab && mask_bit(ctx_mask, fid)) x += scale;
        sc[(size_t) v] = x;
    }
    int best = 0;
    for (int v = 1; v < nv; ++v)
        if (sc[(size_t) v] > sc[(size_t) best]) best = v;
    double sum = 0.0;
    for (int v = 0; v < nv; ++v) sum += std::exp((double) sc[(size_t) v] - (double) sc[(size_t) best]);
    Oracle o;
    o.id = sub_to_id ? sub_to_id[best] : best;
    o.prob = (float) (1.0 / sum);
    return o;
}

constexpr int kIdVocab = 600;
constexpr int kFidA = 37;    // masked (the bare-lowercase style token): the winner unless penalized
constexpr int kFidB = 81;    // runner-up that wins once A is penalized
constexpr int kFidC = 201;   // a second masked token (row 2)
constexpr int kFidJa = 100;  // a JA-ending token
constexpr int kFidNonJa = 7;

std::vector<uint32_t> make_bitset(const std::vector<int>& ids) {
    std::vector<uint32_t> w((size_t) (kIdVocab + 31) / 32, 0u);
    for (int id : ids) w[(size_t) id >> 5] |= 1u << (id & 31);
    return w;
}

/// logits of `rows` rows over `nv` entries; entry of full id `fid` is fid (full vocab) or (fid - 1) / 2 (sub-vocabulary of odd ids).
void make_logits(std::vector<float>& lg, int rows, int nv, bool sub) {
    lg.assign((size_t) rows * (size_t) nv, 0.0f);
    const auto pos = [&](int fid) { return sub ? (fid - 1) / 2 : fid; };
    for (int r = 0; r < rows; ++r) {
        float* l = lg.data() + (size_t) r * (size_t) nv;
        for (int v = 0; v < nv; ++v) l[v] = -2.0f + 0.001f * (float) ((v + r) % 17);
        l[pos(kFidA)] = r == 1 ? 3.0f : 5.0f;
        l[pos(kFidB)] = 4.2f;
        if (r == 2) l[pos(kFidC)] = 4.9f;
    }
}

void test_gpu_draft_samplers() {
    if (archi::core::Runtime::count() <= 0) {
        std::printf("INFO: no GPU available, skipping Q4 MTP draft sampler parity section\n");
        return;
    }
    const std::vector<uint32_t> ctx_words = make_bitset({kFidA, kFidC});
    const std::vector<uint32_t> ja_words = make_bitset({kFidJa});
    const size_t nwords = ctx_words.size();

    HostBuf<uint32_t> h_ctx(nwords), h_ja(nwords);
    HostBuf<float> h_scale(1);
    CHECK(h_ctx.ok() && h_ja.ok() && h_scale.ok());
    if (!h_ctx.ok() || !h_ja.ok() || !h_scale.ok()) return;
    std::memcpy(h_ctx.h, ctx_words.data(), nwords * sizeof(uint32_t));
    std::memcpy(h_ja.h, ja_words.data(), nwords * sizeof(uint32_t));
    std::atomic_thread_fence(std::memory_order_seq_cst);

    // ---------------- sample_greedy_prob_map_biased_ctx ----------------
    constexpr int kRows = 3;
    for (const bool sub : {false, true}) {
        const int nv = sub ? 300 : kIdVocab;
        std::vector<float> logits;
        make_logits(logits, kRows, nv, sub);
        std::vector<int32_t> sub_map;
        if (sub) {
            sub_map.resize((size_t) nv);
            for (int v = 0; v < nv; ++v) sub_map[(size_t) v] = 2 * v + 1;
        }
        DevBuf<float> d_logits((size_t) kRows * (size_t) nv);
        DevBuf<int32_t> d_sub(sub ? (size_t) nv : 1);
        DevBuf<int32_t> d_prev(3), d_idx(1), d_ids(kRows);
        DevBuf<float> d_probs(kRows);
        CHECK(d_logits.up(logits.data(), logits.size()));
        if (sub) CHECK(d_sub.up(sub_map.data(), sub_map.size()));
        if (!d_logits.p || !d_ids.p || !d_probs.p || !d_prev.p || !d_idx.p) return;
        const int32_t* sub_ptr = sub ? d_sub.p : nullptr;

        // run one configuration; `ja` is the expected "previous token is JA-ending" decision of the case
        const auto run = [&](const char* label, const std::vector<int32_t>& prev_tok, const int32_t* row_idx, float scale, bool pass_ja_mask,
                             bool ja) {
            *h_scale.h = scale;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            int32_t prev3[3] = {prev_tok[0], prev_tok[1], prev_tok[2]};
            CHECK(d_prev.up(prev3, 3));
            if (row_idx) CHECK(d_idx.up(row_idx, 1));
            const int32_t init[kRows] = {-7, -7, -7};
            CHECK(d_ids.up(init, kRows));
            ks::sample_greedy_prob_map_biased_ctx(d_logits.p, kRows, nv, sub_ptr, nullptr, nullptr, h_ctx.dev(), h_scale.dev(),
                                                  pass_ja_mask ? h_ja.dev() : nullptr, d_prev.p, row_idx ? d_idx.p : nullptr, kIdVocab,
                                                  d_ids.p, d_probs.p, nullptr);
            archi::gpu::device_sync();
            int32_t ids[kRows] = {-1, -1, -1};
            float probs[kRows] = {-1, -1, -1};
            CHECK(d_ids.down(ids, kRows) && d_probs.down(probs, kRows));
            const bool effective = ja && scale != 0.0f && pass_ja_mask;
            bool match = true, prob_ok = true;
            for (int r = 0; r < kRows; ++r) {
                const Oracle o = oracle_row(logits.data() + (size_t) r * (size_t) nv, nv, sub ? sub_map.data() : nullptr, kIdVocab,
                                            ctx_words.data(), scale, ja && pass_ja_mask);
                match = match && ids[r] == o.id;
                prob_ok = prob_ok && std::fabs(probs[r] - o.prob) < 1e-5f;
            }
            // the design of the logits: rows 0 / 2 flip from A to B when the penalty acts, row 1 is B either way
            const bool flip_ok = ids[0] == (effective ? kFidB : kFidA) && ids[1] == kFidB && ids[2] == (effective ? kFidB : kFidA);
            check(match, label, __LINE__);
            check(prob_ok, label, __LINE__);
            check(flip_ok, label, __LINE__);
        };

        const int32_t one = 1, two = 2, zero = 0;
        // step j >= 1 (no prev_row_idx): prev = prev_tok[0]
        run("no-row-idx / prev[0]=JA", {kFidJa, kFidNonJa, kFidNonJa}, nullptr, -4.5f, true, true);
        run("no-row-idx / prev[0]=non-JA (prev[1..2] JA are ignored)", {kFidNonJa, kFidJa, kFidJa}, nullptr, -4.5f, true, false);
        // round step 0: prev = prev_tok[row_idx]
        run("row-idx=1 -> prev[1]=non-JA", {kFidJa, kFidNonJa, kFidJa}, &one, -4.5f, true, false);
        run("row-idx=2 -> prev[2]=JA", {kFidNonJa, kFidNonJa, kFidJa}, &two, -4.5f, true, true);
        run("row-idx=0 -> prev[0]=JA", {kFidJa, kFidNonJa, kFidNonJa}, &zero, -4.5f, true, true);
        run("row-idx=1 -> prev[1]=JA", {kFidNonJa, kFidJa, kFidNonJa}, &one, -4.5f, true, true);
        // scale 0 disables the bias even after a JA token; a null ends_ja_mask disables it as well
        run("scale 0", {kFidJa, kFidJa, kFidJa}, nullptr, 0.0f, true, true);
        run("scale 0 / row-idx", {kFidJa, kFidJa, kFidJa}, &two, 0.0f, true, true);
        run("ends_ja_mask null", {kFidJa, kFidJa, kFidJa}, nullptr, -4.5f, false, true);
        // a run-time change of the scale takes effect without relaunch parameters changing (read from mapped USM)
        run("scale back to -4.5", {kFidJa, kFidNonJa, kFidNonJa}, nullptr, -4.5f, true, true);
        run("scale -1 (5.0 - 1 = 4.0 < 4.2 still flips)", {kFidJa, kFidNonJa, kFidNonJa}, nullptr, -1.0f, true, true);
    }

    // ---------------- coupled_draft_sample_ctx ----------------
    for (const bool sub : {false, true}) {
        const int nv = sub ? 300 : kIdVocab;
        constexpr int cap = 8;
        std::vector<float> logits;
        make_logits(logits, 1, nv, sub);
        std::vector<int32_t> sub_map, id_map;
        if (sub) {
            sub_map.resize((size_t) nv);
            id_map.assign((size_t) kIdVocab, -1);
            for (int v = 0; v < nv; ++v) {
                sub_map[(size_t) v] = 2 * v + 1;
                id_map[(size_t) (2 * v + 1)] = v;
            }
        }
        const size_t scratch_bytes = ks::coupled_draft_scratch_bytes(nv);
        CHECK(scratch_bytes > 0);
        if (scratch_bytes == 0) return;
        DevBuf<float> d_logits((size_t) nv);
        DevBuf<int32_t> d_sub(sub ? (size_t) nv : 1), d_idmap(sub ? (size_t) kIdVocab : 1);
        DevBuf<int32_t> d_ring(32), d_prev(2), d_idx(1), d_out(1);
        DevBuf<float> d_prob(1);
        DevBuf<uint8_t> d_scratch(scratch_bytes);
        HostBuf<ks::SamplerParams> h_par(1);
        if (!h_par.ok() || !d_logits.p || !d_ring.p || !d_prev.p || !d_idx.p || !d_out.p || !d_prob.p || !d_scratch.p) {
            CHECK(false);
            return;
        }
        if (sub) {
            CHECK(d_sub.up(sub_map.data(), sub_map.size()) && d_idmap.up(id_map.data(), id_map.size()));
        }
        const int32_t zeros[32] = {};

        struct Cfg {
            float scale;
            uint32_t prev_ja_mask;
            int j;
            bool use_ends_ja;
            const int32_t* prev_tok;   // two entries, nullptr = pass no prev_tok_dev
            const int32_t* row_idx;    // nullptr = no prev_row_idx_dev
        };
        // returns the drafted full-vocabulary id
        const auto run = [&](const char* label, const Cfg& c, int expect_id) {
            ks::SamplerParams* par = new (h_par.h) ks::SamplerParams();
            par->greedy = true;
            par->top_k = 1;
            par->temperature = 0.01f;
            par->ctx_bias_mask = h_ctx.dev();
            par->ctx_bias_scale = c.scale;
            par->ctx_prev_ja_mask = c.prev_ja_mask;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            CHECK(d_logits.up(logits.data(), logits.size()));   // the kernel rewrites the logits in place
            CHECK(d_ring.up(zeros, 32));
            if (c.prev_tok) CHECK(d_prev.up(c.prev_tok, 2));
            if (c.row_idx) CHECK(d_idx.up(c.row_idx, 1));
            const int32_t init = -7;
            CHECK(d_out.up(&init, 1));
            ks::coupled_draft_sample_ctx(d_logits.p, nv, sub ? d_sub.p : nullptr, sub ? d_idmap.p : nullptr, kIdVocab, h_par.h, d_ring.p, cap, c.j,
                                         nullptr, d_scratch.p, c.use_ends_ja ? h_ja.dev() : nullptr, c.prev_tok ? d_prev.p : nullptr,
                                         c.row_idx ? d_idx.p : nullptr, d_out.p, d_prob.p, nullptr);
            archi::gpu::device_sync();
            int32_t out = -1;
            float prob = -1.0f;
            int32_t ring[32] = {};
            CHECK(d_out.down(&out, 1) && d_prob.down(&prob, 1) && d_ring.down(ring, 32));
            check(out == expect_id, label, __LINE__);
            check(prob > 0.0f && prob <= 1.0001f, label, __LINE__);
            check(ring[cap + c.j] == out, label, __LINE__);   // the drafted id is appended to the ring at cap + j
            return out;
        };

        const int32_t idx1 = 1, idx0 = 0;
        const int32_t p_ja[2] = {kFidJa, kFidNonJa};
        const int32_t p_non[2] = {kFidNonJa, kFidJa};
        // dynamic (ends_ja_mask + prev_tok_dev)
        const int dyn_ja = run("dynamic: prev[0]=JA", {-4.5f, 0u, 0, true, p_ja, nullptr}, kFidB);
        run("dynamic: prev[0]=non-JA (prev[1]=JA ignored)", {-4.5f, 0u, 0, true, p_non, nullptr}, kFidA);
        run("dynamic: row-idx=1 -> prev[1]=JA", {-4.5f, 0u, 0, true, p_non, &idx1}, kFidB);
        run("dynamic: row-idx=0 -> prev[0]=non-JA", {-4.5f, 0u, 0, true, p_non, &idx0}, kFidA);
        run("dynamic: scale 0 disables", {0.0f, 0u, 0, true, p_ja, nullptr}, kFidA);
        run("dynamic wins over the static mask (prev non-JA, static bit set)", {-4.5f, 1u, 0, true, p_non, nullptr}, kFidA);
        run("dynamic wins over the static mask (prev JA, static bit clear)", {-4.5f, 0u, 1, true, p_ja, nullptr}, kFidB);
        // fallback to the static ctx_prev_ja_mask (ends_ja_mask == nullptr)
        const int fb_ja = run("fallback: static bit 0, j=0", {-4.5f, 1u, 0, false, p_non, nullptr}, kFidB);
        run("fallback: static mask empty", {-4.5f, 0u, 0, false, p_ja, nullptr}, kFidA);
        run("fallback: j=1, bit 1 set", {-4.5f, 2u, 1, false, nullptr, nullptr}, kFidB);
        run("fallback: j=1, only bit 0 set", {-4.5f, 1u, 1, false, nullptr, nullptr}, kFidA);
        run("fallback: scale 0", {0.0f, 1u, 0, false, nullptr, nullptr}, kFidA);
        // either pointer missing -> static path
        run("ends_ja_mask given but prev_tok_dev null -> static", {-4.5f, 1u, 0, true, nullptr, nullptr}, kFidB);
        run("ends_ja_mask given but prev_tok_dev null -> static (clear)", {-4.5f, 0u, 0, true, nullptr, nullptr}, kFidA);
        CHECK(dyn_ja == fb_ja);   // the dynamic path and the static fallback agree on an equivalent situation
    }
}

void test_qgear2_three_profile_hysteresis() {
    using P = ma::EvictWindowProfile;
    // 1. Activation & kill-switch invariance (MTP OFF / min-p / ARCHI_MTP_ADAPTIVE_WINDOW=0 always OFF)
    CHECK(ma::resolve_mtp_adaptive_window_active_v2("auto", nullptr, true, true, true, false));
    CHECK(ma::resolve_mtp_adaptive_window_active_v2("auto", nullptr, false, true, true, false));
    CHECK(ma::resolve_mtp_adaptive_window_active_v2("auto", nullptr, false, false, true, false));
    CHECK(!ma::resolve_mtp_adaptive_window_active_v2("auto", nullptr, false, false, /*use_mtp=*/false, false));
    CHECK(!ma::resolve_mtp_adaptive_window_active_v2("auto", nullptr, true, true, true, /*minp=*/true));
    CHECK(!ma::resolve_mtp_adaptive_window_active_v2("auto", "0", false, false, true, false));
    CHECK(!ma::resolve_mtp_adaptive_window_active_v2("off", nullptr, true, true, true, false));

    // 2. 3-Profile automatic resolution
    CHECK(ma::resolve_evict_window_profile("auto", nullptr, /*uma=*/false, /*all_res=*/true) == P::DgpuAllResident);
    CHECK(ma::resolve_evict_window_profile("auto", nullptr, /*uma=*/true, /*all_res=*/true) == P::UmaAllResident);
    CHECK(ma::resolve_evict_window_profile("auto", nullptr, /*uma=*/false, /*all_res=*/false) == P::PartialResidentCold);
    CHECK(ma::resolve_evict_window_profile("auto", nullptr, /*uma=*/true, /*all_res=*/false) == P::PartialResidentCold);
    CHECK(ma::resolve_evict_window_profile("b70", nullptr, /*uma=*/true, /*all_res=*/false) == P::DgpuAllResident);
    CHECK(std::strcmp(ma::evict_window_profile_name(P::DgpuAllResident), "dgpu_all_resident") == 0);
    CHECK(std::strcmp(ma::evict_window_profile_name(P::UmaAllResident), "uma_all_resident") == 0);
    CHECK(std::strcmp(ma::evict_window_profile_name(P::PartialResidentCold), "partial_resident_cold") == 0);

    // 3. Profile B (258V 24GB all-resident): lifts legacy 0.42/0.40 over-trimming while gating ultra-low W=4 tail
    {
        const auto cfg = ma::resolve_evict_window_config_v2("auto", nullptr, /*uma=*/true, /*all_res=*/true);
        CHECK(cfg.tau_draft_1 < 0.30 && cfg.tau_verify_3 == 0.0 && cfg.tau_verify_4 <= 0.15 && cfg.hysteresis_enabled);
        ma::EvictAdaptiveWindowController ctl(cfg);
        const float mid[3] = {0.35f, 0.35f, 0.35f};
        CHECK(ctl.should_extend_draft(1, mid, 3));
        CHECK(ctl.select_verify_window(3, mid, 4) == 3 || ctl.select_verify_window(3, mid, 4) == 4);
        const float good3[3] = {0.60f, 0.55f, 0.50f};
        CHECK(ctl.select_verify_window(3, good3, 4) == 4);
        const float bad_tail[3] = {0.80f, 0.70f, 0.05f};
        CHECK(ctl.select_verify_window(3, bad_tail, 4) == 3);
    }

    // 4. Profile A (B70 all-resident F/F-loop): never discards already-drafted tokens (tau_verify == 0)
    {
        const auto cfg = ma::resolve_evict_window_config_v2("auto", nullptr, /*uma=*/false, /*all_res=*/true);
        CHECK(cfg.tau_w2 == 0.0 && cfg.tau_verify_3 == 0.0 && cfg.tau_verify_4 == 0.0 && cfg.hysteresis_enabled);
        ma::EvictAdaptiveWindowController ctl(cfg);
        const float weak[3] = {0.10f, 0.08f, 0.05f};
        CHECK(!ctl.should_extend_draft(1, weak, 3));
        CHECK(ctl.select_verify_window(3, weak, 4) == 4);
    }

    // 5. Profile C (B70 partial-resident H): asymmetric hysteresis + PCIe cold-wait ratio modulation
    {
        const auto cfg = ma::resolve_evict_window_config_v2("auto", nullptr, /*uma=*/false, /*all_res=*/false);
        CHECK(cfg.hysteresis_enabled && cfg.cold_wait_gain > 0.0 && cfg.tau_verify_4 > 0.0);
        ma::EvictAdaptiveWindowController ctl(cfg);
        const float hi[3] = {0.90f, 0.90f, 0.90f};
        ctl.observe_round(hi, 4, 3, 0, 10, 0.05);
        ctl.observe_round(hi, 4, 3, 0, 10, 0.05);
        CHECK(ctl.accept_streak() == 2 && ctl.hysteresis_bias() < 0.0);

        const float lo[3] = {0.50f, 0.45f, 0.40f};
        for (int i = 0; i < 6; ++i) ctl.observe_round(lo, 4, 0, 0, 10, 0.65);
        CHECK(ctl.reject_streak() >= 2 && ctl.cold_wait_ema() > 0.30 && ctl.hysteresis_bias() > 0.08);
        const float borderline[3] = {0.55f, 0.48f, 0.30f};
        CHECK(ctl.select_verify_window(3, borderline, 4) < 4);
    }
}

}  // namespace

int main() {
    try {
        test_mtp_gguf_q4();
        test_state_slot_key();
        test_vram_budget_mtp();
        test_mtp_adaptive();
        test_qgear2_three_profile_hysteresis();
        test_gpu_draft_samplers();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }
    std::printf("archi_q4_mtp_test: %d/%d PASS\n", g_cases - g_fail, g_cases);
    return g_fail == 0 ? 0 : 1;
}
