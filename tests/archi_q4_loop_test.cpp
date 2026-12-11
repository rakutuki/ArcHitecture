// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// tests/archi_q4_loop_test.cpp - Wave 5b P1: Adaptive Looped Qwen4-35B-A3B (architec-q4) sidecar + bridge kernels.
//   1. LoopConfig, the three kill-switches (env getter injected), the CLI flags and the serve INFO fields.
//   2. loop_sidecar.json parser: valid (flat and nested) and rejected cases.
//   3. Synthetic .safetensors in a temp dir (always removed; 0 .safetensors left in the repo): canonical workspace_entry.* /
//      cross_pass_mixers.* and legacy core_steps.* keys, T_fold = 2 and 3, the (p_idx, rem_idx) slot rule, BF16 bit exactness,
//      malformed files (bad header_len, offsets out of bounds, missing key, ...).
//   4. Disabled path: loop_bridge_upload / loop_bridge_scratch_alloc allocate 0 B.
//   5. GPU sections (self-skip only when no GPU is present): entry, mixer (4 mixers), hc_syndrome_l27, select_adapt_rows,
//      LoopCD-Hidden against the CPU oracle, fused and unfused; and the MTP verify-window anchor GDN equivalence (W = 5):
//      one anchor-window launch == W sequential 1-token pass-1 evaluations that advance the anchor state with pass 0.
//   6. Optional real-sidecar parity hook (ARCHI_TEST_LOOP_SIDECAR + ARCHI_TEST_LOOP_PARITY_JSON, see run_real_sidecar_parity).
//
// Error metric of the matmul-sized sections: max |gpu - ref| / max |ref| (normwise relative error), see rel_err().

#include "archi/core/gpu.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/gdn.hpp"
#include "archi/kernels/loop_bridge_q4.hpp"
#include "archi/kernels/verify_kernels.hpp"
#include "runtime/cli_options_b70.hpp"
#include "runtime/serve_protocol_b70.hpp"
#include "weights/loop_sidecar_q4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace ql = archi_own::q4_loop;
namespace ak = archi::kernels;
namespace fs = std::filesystem;

namespace {

int g_cases = 0;
int g_fail = 0;

void check(bool ok, const char* expr, int line) {
    ++g_cases;
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL archi_q4_loop_test.cpp:%d: %s\n", line, expr);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

// ---------------------------------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------------------------------

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 12345) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t) (s >> 11);
    }
    float uni() { return (float) (next() & 0xFFFFFF) / (float) 0x800000 - 1.0f; }   // [-1, 1)
};

std::vector<float> rand_vec(Rng& r, size_t n, float scale, float offset = 0.0f) {
    std::vector<float> v(n);
    for (auto& x : v) x = offset + scale * r.uni();
    return v;
}

double rel_err(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size() || ref.empty()) return 1e30;
    double dmax = 0.0, rmax = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        dmax = std::max(dmax, std::fabs((double) got[i] - (double) ref[i]));
        rmax = std::max(rmax, std::fabs((double) ref[i]));
    }
    return dmax / std::max(rmax, 1e-30);
}
double abs_err(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size() || ref.empty()) return 1e30;
    double dmax = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        dmax = std::max(dmax, std::fabs((double) got[i] - (double) ref[i]));
    }
    return dmax;
}

struct TempDir {
    fs::path path;
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("archi_q4_loop_test_" + std::to_string((long long) stamp));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_bytes(const fs::path& p, const std::vector<uint8_t>& b) {
    std::ofstream o(p, std::ios::binary);
    o.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
}
void write_text(const fs::path& p, const std::string& t) {
    std::ofstream o(p, std::ios::binary);
    o << t;
}

// env getter injected into the kill-switch helpers
std::map<std::string, std::string>* g_env = nullptr;
const char* fake_env(const char* name) {
    if (g_env == nullptr) return nullptr;
    const auto it = g_env->find(name);
    return it == g_env->end() ? nullptr : it->second.c_str();
}

// ---------------------------------------------------------------------------------------------------------------------
// synthetic sidecar
// ---------------------------------------------------------------------------------------------------------------------

struct SynthTensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void put_f32(std::vector<SynthTensor>& ts, const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
    SynthTensor t;
    t.name = name;
    t.dtype = "F32";
    t.shape = std::move(shape);
    t.bytes.resize(v.size() * 4);
    std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
    ts.push_back(std::move(t));
}
void put_mat(std::vector<SynthTensor>& ts, const std::string& name, int64_t d0, int64_t d1, const std::vector<float>& v, bool as_f32) {
    if (as_f32) { put_f32(ts, name, {d0, d1}, v); return; }
    SynthTensor t;
    t.name = name;
    t.dtype = "BF16";
    t.shape = {d0, d1};
    t.bytes.resize(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t b = ql::f32_to_bf16(v[i]);
        std::memcpy(&t.bytes[i * 2], &b, 2);
    }
    ts.push_back(std::move(t));
}

std::vector<uint8_t> build_safetensors(const std::vector<SynthTensor>& ts) {
    std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t off = 0;
    for (const auto& t : ts) {
        hdr += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < t.shape.size(); ++k) hdr += (k ? "," : "") + std::to_string(t.shape[k]);
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr += ' ';
    std::vector<uint8_t> out(8 + hdr.size());
    const uint64_t n = hdr.size();
    for (int k = 0; k < 8; ++k) out[(size_t) k] = (uint8_t) (n >> (8 * k));
    std::memcpy(out.data() + 8, hdr.data(), hdr.size());
    for (const auto& t : ts) out.insert(out.end(), t.bytes.begin(), t.bytes.end());
    return out;
}

struct SynthOpts {
    bool legacy = false;       // core_steps.<lid-12>.mixer.* keys, norm.weight stored as the full multiplier
    bool mat_f32 = false;      // matrices stored as F32 instead of BF16
    int slots = 2;             // rows of the *_pass / *_rem tensors
    std::string drop_key;      // tensor omitted from the file
    int entry_rank = 128, mixer_rank = 128;
};

struct SynthTruth {
    std::vector<float> gs_base, gs_pass, gs_rem, gm_base, gm_pass, gm_rem;
    std::vector<float> norm_s_w, mixer0_gamma, mixer0_gamma_pass, mixer0_gamma_rem, mixer0_dk, mixer0_dk_pass, mixer0_dk_rem;
    std::vector<float> entry_a;
};

constexpr int kS = 8192;

SynthTruth write_synth_sidecar(const fs::path& dir, const SynthOpts& o, uint64_t seed) {
    Rng r(seed);
    SynthTruth tr;
    std::vector<SynthTensor> ts;
    auto norm_store = [&](const std::vector<float>& w0) {   // canonical stores w, legacy stores 1 + w (the same one_plus_w)
        std::vector<float> v = w0;
        if (o.legacy)
            for (auto& x : v) x = 1.0f + x;
        return v;
    };
    const int64_t ns = o.slots;
    {
        const std::string e = "workspace_entry.";
        tr.norm_s_w = rand_vec(r, kS, 0.1f);
        put_f32(ts, e + "norm_s.weight", {4, 2048}, norm_store(tr.norm_s_w));
        put_f32(ts, e + "norm_a.weight", {4, 2048}, norm_store(rand_vec(r, kS, 0.1f)));
        tr.entry_a = rand_vec(r, (size_t) o.entry_rank * 2 * kS, 1.0f / 128.0f);
        put_mat(ts, e + "entry_a", o.entry_rank, 2 * kS, tr.entry_a, o.mat_f32);
        put_mat(ts, e + "entry_b", kS, o.entry_rank, rand_vec(r, (size_t) kS * o.entry_rank, 0.09f), o.mat_f32);
        tr.gs_base = rand_vec(r, kS, 0.5f);
        tr.gs_pass = rand_vec(r, (size_t) ns * kS, 0.5f);
        tr.gs_rem = rand_vec(r, (size_t) ns * kS, 0.5f);
        tr.gm_base = rand_vec(r, kS, 0.5f);
        tr.gm_pass = rand_vec(r, (size_t) ns * kS, 0.5f);
        tr.gm_rem = rand_vec(r, (size_t) ns * kS, 0.5f);
        put_f32(ts, e + "g_state_base", {4, 2048}, tr.gs_base);
        put_f32(ts, e + "g_state_pass", {ns, 4, 2048}, tr.gs_pass);
        put_f32(ts, e + "g_state_rem", {ns, 4, 2048}, tr.gs_rem);
        put_f32(ts, e + "g_mix_base", {4, 2048}, tr.gm_base);
        put_f32(ts, e + "g_mix_pass", {ns, 4, 2048}, tr.gm_pass);
        put_f32(ts, e + "g_mix_rem", {ns, 4, 2048}, tr.gm_rem);
    }
    const int lids[4] = {15, 19, 23, 27};
    for (int m = 0; m < 4; ++m) {
        const std::string p = o.legacy ? "core_steps." + std::to_string(lids[m] - 12) + ".mixer." : "cross_pass_mixers." + std::to_string(lids[m]) + ".";
        put_f32(ts, p + "norm.weight", {4, 2048}, norm_store(rand_vec(r, kS, 0.1f)));
        put_mat(ts, p + "mix_a", o.mixer_rank, kS, rand_vec(r, (size_t) o.mixer_rank * kS, 1.0f / 90.0f), o.mat_f32);
        put_mat(ts, p + "mix_b", kS, o.mixer_rank, rand_vec(r, (size_t) kS * o.mixer_rank, 0.09f), o.mat_f32);
        auto gamma = rand_vec(r, kS, 0.4f), gp = rand_vec(r, (size_t) ns * kS, 0.4f), gr = rand_vec(r, (size_t) ns * kS, 0.4f);
        auto dk = rand_vec(r, kS, 0.4f), dp = rand_vec(r, (size_t) ns * kS, 0.4f), dr = rand_vec(r, (size_t) ns * kS, 0.4f);
        if (m == 0) { tr.mixer0_gamma = gamma; tr.mixer0_gamma_pass = gp; tr.mixer0_gamma_rem = gr; tr.mixer0_dk = dk; tr.mixer0_dk_pass = dp; tr.mixer0_dk_rem = dr; }
        put_f32(ts, p + "gamma", {4, 2048}, gamma);
        put_f32(ts, p + "gamma_pass", {ns, 4, 2048}, gp);
        put_f32(ts, p + "gamma_rem", {ns, 4, 2048}, gr);
        put_f32(ts, p + "delta_kappa", {4, 2048}, dk);
        put_f32(ts, p + "dkappa_pass", {ns, 4, 2048}, dp);
        put_f32(ts, p + "dkappa_rem", {ns, 4, 2048}, dr);
    }
    if (!o.drop_key.empty())
        ts.erase(std::remove_if(ts.begin(), ts.end(), [&](const SynthTensor& t) { return t.name == o.drop_key; }), ts.end());
    fs::create_directories(dir);
    write_bytes(dir / "loop_sidecar.safetensors", build_safetensors(ts));
    const std::string body = "\"version\":3,\"t_max\":3,\"core_start\":12,\"core_end\":28,\"num_passes\":3,\"max_trained_passes\":3,\"hc_count\":4,"
                             "\"hidden_size\":2048,\"entry_rank\":" + std::to_string(o.entry_rank) + ",\"mixer_rank\":" + std::to_string(o.mixer_rank) +
                             ",\"lora_rank\":0,\"coda_lora_rank\":0,\"lora_moe_router\":false,\"per_pass_conditioning\":true,\"delta_rms_match\":true,"
                             "\"s_hat_mode\":\"rms_match\",\"mixer_source\":\"core_exit\",\"mixer_layers\":[15,19,23,27],\"loop_cd_omega\":0.0,"
                             "\"loop_cd_ref\":\"first\",\"loop_cd_rms_match\":true,\"loop_cd_rms_mode\":\"per_stream\"";
    write_text(dir / "loop_sidecar.json", o.legacy ? "{" + body + "}" : "{\"loop_config\":{" + body + "}}");
    return tr;
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. config, kill-switches, CLI, INFO
// ---------------------------------------------------------------------------------------------------------------------

void test_config_and_killswitches() {
    ql::LoopConfig c;
    CHECK(c.adapter_path.empty() && c.mode == ql::LoopMode::Off && c.max_passes == 3);
    CHECK(c.tau_p1 == 2.536153f && c.tau_p2 == 2.607781f);
    CHECK(c.cache_mode == ql::LoopCacheMode::CommitP1 && c.prefill_mode == ql::LoopPrefillMode::Same);
    CHECK(c.cd_omega == 0.0f && c.cd_ref == ql::LoopCdRef::First && c.cd_rms_match && c.cd_per_stream);
    std::map<std::string, std::string> env;
    g_env = &env;
    CHECK(!c.is_active(fake_env) && c.effective_passes(fake_env) == 1);
    c.adapter_path = "x";
    CHECK(!c.is_active(fake_env));   // mode Off
    c.mode = ql::LoopMode::Auto;
    CHECK(c.is_active(fake_env) && c.active(fake_env));
    CHECK(c.effective_mode(fake_env) == ql::LoopMode::Auto && c.effective_passes(fake_env) == 3);
    c.max_passes = 1;
    CHECK(!c.is_active(fake_env) && c.effective_passes(fake_env) == 1);
    c.max_passes = 2;
    CHECK(c.is_active(fake_env) && c.effective_passes(fake_env) == 2);
    c.max_passes = 3;
    // ARCHITEC_DISABLE_LOOP
    env["ARCHITEC_DISABLE_LOOP"] = "1";
    CHECK(ql::LoopConfig::loop_disabled(fake_env));
    CHECK(c.effective_mode(fake_env) == ql::LoopMode::Off && c.effective_passes(fake_env) == 1 && !c.is_active(fake_env));
    env["ARCHITEC_DISABLE_LOOP"] = "0";
    CHECK(!ql::LoopConfig::loop_disabled(fake_env) && c.is_active(fake_env));
    env["ARCHITEC_DISABLE_LOOP"] = "";
    CHECK(!ql::LoopConfig::loop_disabled(fake_env));
    env.clear();
    // ARCHITEC_DISABLE_LOOP_FUSION
    CHECK(!ql::LoopConfig::fusion_disabled(fake_env));
    env["ARCHITEC_DISABLE_LOOP_FUSION"] = "1";
    CHECK(ql::LoopConfig::fusion_disabled(fake_env) && c.is_active(fake_env));   // fusion does not change activity
    env.clear();
    // ARCHITEC_DISABLE_LOOP_ADAPTIVE: Auto -> Fixed, Fixed stays, passes unchanged
    env["ARCHITEC_DISABLE_LOOP_ADAPTIVE"] = "1";
    CHECK(ql::LoopConfig::adaptive_disabled(fake_env));
    CHECK(c.effective_mode(fake_env) == ql::LoopMode::Fixed && c.effective_passes(fake_env) == 3 && c.is_active(fake_env));
    c.mode = ql::LoopMode::Fixed;
    CHECK(c.effective_mode(fake_env) == ql::LoopMode::Fixed);
    env.clear();
    g_env = nullptr;
    // names / parsers
    ql::LoopMode lm;
    CHECK(ql::parse_loop_mode("auto", lm) && lm == ql::LoopMode::Auto && std::string(ql::loop_mode_name(lm)) == "auto");
    CHECK(ql::parse_loop_mode("fixed", lm) && lm == ql::LoopMode::Fixed && ql::parse_loop_mode("off", lm) && lm == ql::LoopMode::Off);
    CHECK(!ql::parse_loop_mode("Auto", lm) && !ql::parse_loop_mode("", lm));
    ql::LoopCacheMode cm;
    CHECK(ql::parse_loop_cache_mode("isolated", cm) && cm == ql::LoopCacheMode::Isolated && !ql::parse_loop_cache_mode("x", cm));
    ql::LoopPrefillMode pm;
    CHECK(ql::parse_loop_prefill_mode("off", pm) && pm == ql::LoopPrefillMode::Off && !ql::parse_loop_prefill_mode("on", pm));
    ql::LoopCdRef rf;
    CHECK(ql::parse_loop_cd_ref("prev", rf) && rf == ql::LoopCdRef::Prev && !ql::parse_loop_cd_ref("x", rf));
    // make_loop_config
    ql::LoopConfig mc;
    std::string err;
    CHECK(ql::make_loop_config("a", "fixed", 2, 1.0f, 2.0f, "isolated", "off", 0.5f, "prev", mc, err));
    CHECK(mc.mode == ql::LoopMode::Fixed && mc.max_passes == 2 && mc.cache_mode == ql::LoopCacheMode::Isolated && mc.cd_ref == ql::LoopCdRef::Prev);
    CHECK(!ql::make_loop_config("a", "fixed", 4, 1.0f, 2.0f, "commit_p1", "same", 0.0f, "first", mc, err));
    CHECK(!ql::make_loop_config("a", "bogus", 2, 1.0f, 2.0f, "commit_p1", "same", 0.0f, "first", mc, err));
    // bf16 helpers: round to nearest even
    CHECK(ql::f32_to_bf16(1.0f) == 0x3F80 && ql::bf16_to_f32(0x3F80) == 1.0f);
    uint32_t u = 0x3F808000u;   // tie, even below
    float f;
    std::memcpy(&f, &u, 4);
    CHECK(ql::f32_to_bf16(f) == 0x3F80);
    u = 0x3F818000u;   // tie, odd below -> rounds up to even
    std::memcpy(&f, &u, 4);
    CHECK(ql::f32_to_bf16(f) == 0x3F82);
    CHECK(ql::f16_to_f32(0x3C00) == 1.0f && ql::f16_to_f32(0xC000) == -2.0f);
}

void test_cli_and_info() {
    namespace cli = archi_own::cli;
    {
        cli::Options o;
        CHECK(o.loop_adapter.empty() && o.loop_mode == "auto" && o.loop_passes == 3 && o.loop_tau_p1 == 2.536153f && o.loop_tau_p2 == 2.607781f);
        CHECK(o.loop_cache_mode == "commit_p1" && o.loop_prefill == "same" && o.loopcd_omega == 0.0f && o.loopcd_ref == "first");
    }
    auto run = [](std::vector<const char*> args, cli::Options& o) {
        std::vector<const char*> argv = {"architec-q4"};
        argv.insert(argv.end(), args.begin(), args.end());
        bool have_tokens = false, have_stride = false;
        return cli::parse_cli_args((int) argv.size(), argv.data(), o, have_tokens, have_stride);
    };
    {
        cli::Options o;
        const auto r = run({"--loop-adapter", "D:/adapter", "--loop-mode", "fixed", "--loop-passes", "2", "--loop-tau-p1", "2.5", "--loop-tau-p2", "2.75",
                            "--loop-cache-mode", "isolated", "--loop-prefill", "off", "--loopcd-omega", "0.25", "--loopcd-ref", "prev"}, o);
        CHECK(r.status == cli::ParseResult::Status::ok);
        CHECK(o.loop_adapter == "D:/adapter" && o.loop_mode == "fixed" && o.loop_passes == 2 && o.loop_tau_p1 == 2.5f && o.loop_tau_p2 == 2.75f);
        CHECK(o.loop_cache_mode == "isolated" && o.loop_prefill == "off" && o.loopcd_omega == 0.25f && o.loopcd_ref == "prev");
        ql::LoopConfig c;
        std::string err;
        CHECK(ql::make_loop_config(o.loop_adapter, o.loop_mode, o.loop_passes, o.loop_tau_p1, o.loop_tau_p2, o.loop_cache_mode, o.loop_prefill,
                                   o.loopcd_omega, o.loopcd_ref, c, err));
    }
    {
        cli::Options o;
        CHECK(run({"--loop-passes", "4"}, o).status == cli::ParseResult::Status::error);
        CHECK(run({"--loop-passes", "0"}, o).status == cli::ParseResult::Status::error);
        CHECK(run({"--loop-passes", "2x"}, o).status == cli::ParseResult::Status::error);
        CHECK(run({"--loop-mode", "turbo"}, o).status == cli::ParseResult::Status::error);
        CHECK(run({"--loop-tau-p1", "nan"}, o).status == cli::ParseResult::Status::error);
        CHECK(run({"--loop-tau-p2", "9"}, o).status == cli::ParseResult::Status::error);
        CHECK(run({"--loopcd-omega", "inf"}, o).status == cli::ParseResult::Status::error);
        CHECK(run({"--loop-cache-mode", "x"}, o).status == cli::ParseResult::Status::error);
        CHECK(run({"--loop-prefill", "x"}, o).status == cli::ParseResult::Status::error);
        CHECK(run({"--loopcd-ref", "x"}, o).status == cli::ParseResult::Status::error);
        CHECK(run({"--loop-adapter"}, o).status == cli::ParseResult::Status::error);   // missing value
    }
    {
        std::FILE* f = std::tmpfile();
        CHECK(f != nullptr);
        if (f != nullptr) {
            cli::print_usage(f);
            const long n = std::ftell(f);
            std::rewind(f);
            std::string text((size_t) std::max(0L, n), '\0');
            const size_t got = std::fread(text.data(), 1, text.size(), f);
            std::fclose(f);
            text.resize(got);
            for (const char* flag : {"--loop-adapter", "--loop-mode", "--loop-passes", "--loop-tau-p1", "--loop-tau-p2", "--loop-cache-mode",
                                     "--loop-prefill", "--loopcd-omega", "--loopcd-ref", "ARCHITEC_DISABLE_LOOP_ADAPTIVE"})
                CHECK(text.find(flag) != std::string::npos);
        }
    }
    {   // INFO: byte-identical to stock while the loop is off, two extra fields only while it is on
        namespace sp = archi_own::serve_proto;
        sp::InfoFields f;
        f.kv = "int8"; f.cvec = "none"; f.spec_window = "auto"; f.experts_ram = "arena"; f.igc_workaround = "none"; f.engine = "t";
        const std::string off = sp::format_info(f);
        CHECK(off.find("loop_mode") == std::string::npos && off.back() == '\n' && off.find("top_nsigma=1\n") != std::string::npos);
        f.loop_mode = "auto";
        f.loop_passes = 3;
        const std::string on = sp::format_info(f);
        CHECK(on == off.substr(0, off.size() - 1) + " loop_mode=auto loop_passes=3\n");
        f.loop_mode = "off";
        CHECK(sp::format_info(f) == off);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. loop_sidecar.json
// ---------------------------------------------------------------------------------------------------------------------

void test_sidecar_json() {
    ql::LoopSidecarMeta m;
    std::string err;
    CHECK(ql::parse_loop_sidecar_json("{}", m, err));
    CHECK(m.version == 3 && m.t_max == 3 && m.core_start == 12 && m.core_end == 28 && m.hc_count == 4 && m.hidden_size == 2048);
    CHECK(m.entry_rank == 128 && m.mixer_rank == 128 && m.mixer_layers == std::vector<int>({15, 19, 23, 27}) && m.delta_rms_match);
    CHECK(m.s_hat_mode == "rms_match" && m.loop_cd_rms_mode == "per_stream" && m.max_trained_passes == 3);
    CHECK(ql::parse_loop_sidecar_json("{\"entry_rank\":64,\"mixer_rank\":32,\"mixer_layers\":[15,27],\"delta_rms_match\":false,\"s_hat_mode\":\"mul_ref_rms\","
                                      "\"loop_cd_omega\":0.5e0,\"loop_cd_ref\":\"prev\",\"unknown_key\":[1,{\"a\":null}]}", m, err));
    CHECK(m.entry_rank == 64 && m.mixer_rank == 32 && m.mixer_layers.size() == 2 && !m.delta_rms_match && m.s_hat_mode == "mul_ref_rms" &&
          m.loop_cd_omega == 0.5f && m.loop_cd_ref == "prev");
    CHECK(ql::parse_loop_sidecar_json("{\"loop_config\":{\"entry_rank\":96},\"t_max\":2}", m, err));
    CHECK(m.entry_rank == 96 && m.t_max == 2);   // nested wins, root fills the rest
    auto bad = [&](const std::string& text, const char* needle) {
        ql::LoopSidecarMeta x;
        std::string e;
        const bool ok = ql::parse_loop_sidecar_json(text, x, e);
        CHECK(!ok);
        CHECK(e.find(needle) != std::string::npos);
    };
    bad("{\"lora_rank\":8}", "lora_rank");
    bad("{\"coda_lora_rank\":8}", "coda_lora_rank");
    bad("{\"hidden_size\":4096}", "hidden_size");
    bad("{\"hc_count\":2}", "hc_count");
    bad("{\"core_start\":10}", "core");
    bad("{\"core_end\":30}", "core");
    bad("{\"entry_rank\":0}", "entry_rank");
    bad("{\"entry_rank\":9000}", "entry_rank");
    bad("{\"mixer_rank\":-4}", "mixer_rank");
    bad("{\"mixer_layers\":[]}", "mixer_layers");
    bad("{\"mixer_layers\":[11]}", "mixer_layers");
    bad("{\"mixer_layers\":[15,28]}", "mixer_layers");
    bad("{\"mixer_layers\":[15,15]}", "duplicate");
    bad("{\"mixer_layers\":[12,13,14,15,16]}", "at most 4");
    bad("{\"entry_rank\":\"128\"}", "entry_rank");
    bad("{\"entry_rank\":128.5}", "entry_rank");
    bad("{\"delta_rms_match\":1}", "delta_rms_match");
    bad("{\"s_hat_mode\":\"zero\"}", "s_hat_mode");
    bad("{\"mixer_source\":\"prev_exit\"}", "mixer_source");
    bad("{} trailing", "json");
    bad("[1,2]", "object");
    bad("{\"a\":}", "json");
    bad("{\"a\":1,}", "json");
    bad("", "json");
    bad("{\"loop_config\":3}", "loop_config");
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. safetensors + pre-fold
// ---------------------------------------------------------------------------------------------------------------------

void check_prefold(const ql::LoopSidecarWeights& w, const SynthTruth& tr, int t_fold, int slots) {
    CHECK(w.n_extra_passes == t_fold - 1 && w.n_mixers == 4 && w.entry_rank == 128 && w.mixer_rank == 128 && w.delta_rms_match && !w.s_hat_mul_ref_rms);
    CHECK(w.find_mixer_slot(15) == 0 && w.find_mixer_slot(27) == 3 && w.find_mixer_slot(16) == -1);
    CHECK(w.entry_a_bf16.size() == (size_t) 128 * 16384 && w.entry_b_bf16.size() == (size_t) kS * 128 && w.entry_norm_s_1pw.size() == (size_t) kS);
    const int mts = 1;   // max(0, max_trained_passes(3) - 2)
    auto slot = [&](int want) { return std::clamp(want, 0, std::min(slots - 1, mts)); };
    bool gates_ok = true, norm_ok = true, mixer_ok = true;
    for (int p = 1; p < t_fold; ++p) {
        const int pi = slot(p - 1), ri = slot((t_fold - 1) - p);
        const auto& g = w.entry_pass[p - 1];
        const auto& mg = w.mixers[0].pass[p - 1];
        for (int k = 0; k < kS; ++k) {
            const float gs = std::tanh(tr.gs_base[(size_t) k] + tr.gs_pass[(size_t) pi * kS + k] + tr.gs_rem[(size_t) ri * kS + k]);
            const float gm = std::tanh(tr.gm_base[(size_t) k] + tr.gm_pass[(size_t) pi * kS + k] + tr.gm_rem[(size_t) ri * kS + k]);
            gates_ok = gates_ok && g.gs_tanh[(size_t) k] == gs && g.gm_eff[(size_t) k] == gm;
            const float ge = std::tanh(tr.mixer0_gamma[(size_t) k] + tr.mixer0_gamma_pass[(size_t) pi * kS + k] + tr.mixer0_gamma_rem[(size_t) ri * kS + k]);
            const float de = std::tanh(tr.mixer0_dk[(size_t) k] + tr.mixer0_dk_pass[(size_t) pi * kS + k] + tr.mixer0_dk_rem[(size_t) ri * kS + k]);
            mixer_ok = mixer_ok && mg.g_eff[(size_t) k] == ge && mg.dk_eff[(size_t) k] == de;
        }
    }
    for (int k = 0; k < kS; ++k) norm_ok = norm_ok && w.entry_norm_s_1pw[(size_t) k] == 1.0f + tr.norm_s_w[(size_t) k];
    CHECK(gates_ok);
    CHECK(norm_ok);
    CHECK(mixer_ok);
}

void test_safetensors_and_prefold() {
    TempDir td;
    std::string err;
    for (int t_fold : {2, 3}) {
        const fs::path d = td.path / ("canon" + std::to_string(t_fold));
        const SynthTruth tr = write_synth_sidecar(d, SynthOpts{}, 11 + (uint64_t) t_fold);
        ql::LoopSidecarWeights w;
        CHECK(ql::load_and_prefold_loop_sidecar(d.string(), t_fold, w, err));
        check_prefold(w, tr, t_fold, 2);
        // BF16 source: the stored bits are copied exactly
        ql::SafeTensorsFile f;
        CHECK(ql::load_safetensors_file((d / "loop_sidecar.safetensors").string(), f, err));
        const ql::SafeTensorEntry* e = f.find("workspace_entry.entry_a");
        CHECK(e != nullptr && e->dtype == "BF16" && e->shape == std::vector<int64_t>({128, 16384}));
        if (e != nullptr) CHECK(std::memcmp(f.data(*e), w.entry_a_bf16.data(), w.entry_a_bf16.size() * 2) == 0);
        CHECK(f.tensors.size() == 46);
    }
    {   // file path with a sibling .json, F32 matrices rounded to nearest even, one slot (clamped)
        SynthOpts o;
        o.mat_f32 = true;
        o.slots = 1;
        const fs::path d = td.path / "f32";
        const SynthTruth tr = write_synth_sidecar(d, o, 21);
        ql::LoopSidecarWeights w;
        CHECK(ql::load_and_prefold_loop_sidecar((d / "loop_sidecar.safetensors").string(), 3, w, err));
        check_prefold(w, tr, 3, 1);
        bool exact = true;
        for (size_t i = 0; i < 4096; ++i) exact = exact && w.entry_a_bf16[i] == ql::f32_to_bf16(tr.entry_a[i]);
        CHECK(exact);
    }
    {   // legacy core_steps.* keys: norm.weight is the full multiplier, so the folded norms equal the canonical ones
        SynthOpts o;
        o.legacy = true;
        const fs::path d = td.path / "legacy";
        const SynthTruth tr = write_synth_sidecar(d, o, 31);
        ql::LoopSidecarWeights w;
        CHECK(ql::load_and_prefold_loop_sidecar(d.string(), 3, w, err));
        check_prefold(w, tr, 3, 2);
        CHECK(w.find_mixer_slot(23) == 2);
        // missing json: the v3 defaults apply
        fs::remove(d / "loop_sidecar.json");
        ql::LoopSidecarWeights w2;
        CHECK(ql::load_and_prefold_loop_sidecar(d.string(), 2, w2, err) && w2.n_extra_passes == 1);
    }
    {   // t_fold <= 1 reads nothing
        ql::LoopSidecarWeights w;
        CHECK(ql::load_and_prefold_loop_sidecar((td.path / "does_not_exist").string(), 1, w, err) && w.n_extra_passes == 0 && !w.loaded());
        CHECK(!ql::load_and_prefold_loop_sidecar((td.path / "does_not_exist").string(), 2, w, err));
        CHECK(!ql::load_and_prefold_loop_sidecar(td.path.string(), 4, w, err));
    }
    {   // path resolution
        std::string st, js;
        CHECK(ql::resolve_loop_adapter_paths((td.path / "canon3").string(), st, js, err) && !st.empty() && !js.empty());
        CHECK(ql::resolve_loop_adapter_paths(st, st, js, err) && !js.empty());
        CHECK(!ql::resolve_loop_adapter_paths((td.path / "canon3" / "loop_sidecar.json").string(), st, js, err));   // not a .safetensors
        CHECK(!ql::resolve_loop_adapter_paths(td.path.string(), st, js, err));   // directory without the file
        CHECK(!ql::resolve_loop_adapter_paths("", st, js, err));
    }
    {   // missing key / bad shape
        SynthOpts o;
        o.drop_key = "cross_pass_mixers.23.mix_b";
        const fs::path d = td.path / "missing";
        write_synth_sidecar(d, o, 41);
        ql::LoopSidecarWeights w;
        CHECK(!ql::load_and_prefold_loop_sidecar(d.string(), 3, w, err));
        CHECK(err.find("cross_pass_mixers.23") != std::string::npos);
        CHECK(!w.loaded());
        SynthOpts o2;
        o2.entry_rank = 64;   // the json says 64, the file is consistent: loads; then lie about the rank in the json
        const fs::path d2 = td.path / "rank64";
        write_synth_sidecar(d2, o2, 42);
        CHECK(ql::load_and_prefold_loop_sidecar(d2.string(), 2, w, err) && w.entry_rank == 64);
        std::string js;
        {
            std::ifstream in(d2 / "loop_sidecar.json");
            js.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        js.replace(js.find("\"entry_rank\":64"), 15, "\"entry_rank\":96");
        write_text(d2 / "loop_sidecar.json", js);
        CHECK(!ql::load_and_prefold_loop_sidecar(d2.string(), 2, w, err));
        CHECK(err.find("entry_a") != std::string::npos);
        write_text(d2 / "loop_sidecar.json", "{\"lora_rank\":4}");
        CHECK(!ql::load_and_prefold_loop_sidecar(d2.string(), 2, w, err) && err.find("lora_rank") != std::string::npos);
    }
    {   // malformed safetensors files
        std::vector<SynthTensor> ts;
        put_f32(ts, "a", {2, 2}, {1, 2, 3, 4});
        const std::vector<uint8_t> good = build_safetensors(ts);
        ql::SafeTensorsFile f;
        write_bytes(td.path / "good.safetensors", good);
        CHECK(ql::load_safetensors_file((td.path / "good.safetensors").string(), f, err) && f.tensors.size() == 1 && f.data_base == good.size() - 16);
        auto reject = [&](const char* name, std::vector<uint8_t> bytes) {
            write_bytes(td.path / name, bytes);
            ql::SafeTensorsFile x;
            std::string e;
            CHECK(!ql::load_safetensors_file((td.path / name).string(), x, e));
            CHECK(!e.empty());
            CHECK(x.tensors.empty());
        };
        reject("short.safetensors", {1, 2, 3});
        {   auto b = good; for (int k = 0; k < 8; ++k) b[(size_t) k] = 0; reject("zero_hdr.safetensors", b); }
        {   auto b = good; for (int k = 0; k < 8; ++k) b[(size_t) k] = 0xff; reject("huge_hdr.safetensors", b); }
        {   auto b = good; b[0] = (uint8_t) (b[0] + 200); reject("past_eof_hdr.safetensors", b); }
        {   auto b = good; b.resize(b.size() - 4); reject("truncated_data.safetensors", b); }   // data_offsets exceed the file
        // same-width edits of the header text keep header_len valid
        auto edit = [&](const std::string& from, const std::string& to) {
            auto x = good;
            const std::string hs(good.begin() + 8, good.end());
            const size_t p = hs.find(from);
            CHECK(p != std::string::npos && from.size() == to.size());
            if (p != std::string::npos) std::memcpy(x.data() + 8 + p, to.data(), to.size());
            return x;
        };
        reject("bad_dtype.safetensors", edit("F32", "I64"));
        reject("bad_len.safetensors", edit("[2,2]", "[2,3]"));              // 6 floats announced, 16 bytes given
        reject("begin_gt_end.safetensors", edit("[0,16]", "[9, 6]"));       // begin > end
        reject("neg_shape.safetensors", edit("[2,2]", "[2,-]"));
        reject("past_data.safetensors", edit("[0,16]", "[0,17]"));
        {   // header is not json
            std::vector<uint8_t> b(16, ' ');
            b[0] = 8;
            for (int k = 1; k < 8; ++k) b[(size_t) k] = 0;
            std::memcpy(b.data() + 8, "{not js}", 8);
            reject("bad_json.safetensors", b);
        }
    }
}

// CPU oracle sanity: algebraic properties of the Spec 3.4 - 3.7 math that hold independently of any weight values.
void test_cpu_oracle_properties() {
    TempDir td;
    std::string err;
    write_synth_sidecar(td.path / "o", SynthOpts{}, 3);
    ql::LoopSidecarWeights w;
    CHECK(ql::load_and_prefold_loop_sidecar((td.path / "o").string(), 3, w, err));
    constexpr int T = 2;
    Rng r(5);
    const auto anchor = rand_vec(r, (size_t) T * kS, 1.0f, 0.1f), sprev = rand_vec(r, (size_t) T * kS, 1.5f);
    auto stream_rms = [](const std::vector<float>& v, int row) {
        double ss = 0.0;
        for (int i = 0; i < 2048; ++i) ss += (double) v[(size_t) row * 2048 + i] * v[(size_t) row * 2048 + i];
        return std::sqrt(ss / 2048.0 + 1e-6);
    };
    auto set_gates = [&](float gs, float gm, float g, float dk) {
        for (auto& p : w.entry_pass) { std::fill(p.gs_tanh.begin(), p.gs_tanh.end(), gs); std::fill(p.gm_eff.begin(), p.gm_eff.end(), gm); }
        for (int m = 0; m < w.n_mixers; ++m)
            for (auto& p : w.mixers[m].pass) { std::fill(p.g_eff.begin(), p.g_eff.end(), g); std::fill(p.dk_eff.begin(), p.dk_eff.end(), dk); }
    };
    std::vector<float> out((size_t) T * kS);
    set_gates(0, 0, 0, 0);   // every gate closed: both bridges are the exact identity on their residual input
    ql::entry_forward_cpu(w, 0, anchor.data(), sprev.data(), out.data(), T);
    CHECK(std::memcmp(out.data(), anchor.data(), out.size() * 4) == 0);
    ql::mixer_forward_cpu(w, 2, 1, anchor.data(), sprev.data(), out.data(), T);
    CHECK(std::memcmp(out.data(), anchor.data(), out.size() * 4) == 0);
    set_gates(1, 0, 0, 0);   // entry = s_hat, which carries the anchor's RMS per stream
    ql::entry_forward_cpu(w, 1, anchor.data(), sprev.data(), out.data(), T);
    bool rms_ok = true;
    for (int row = 0; row < T * 4; ++row) rms_ok = rms_ok && std::fabs(stream_rms(out, row) / stream_rms(anchor, row) - 1.0) < 1e-4;
    CHECK(rms_ok);
    set_gates(0, 1, 1, 0);   // entry = anchor + delta_eff, mixer = x + delta_eff: the delta carries x's RMS per stream
    ql::entry_forward_cpu(w, 0, anchor.data(), sprev.data(), out.data(), T);
    std::vector<float> d((size_t) T * kS);
    for (size_t i = 0; i < d.size(); ++i) d[i] = out[i] - anchor[i];
    rms_ok = true;
    for (int row = 0; row < T * 4; ++row) rms_ok = rms_ok && std::fabs(stream_rms(d, row) / stream_rms(anchor, row) - 1.0) < 1e-3;
    CHECK(rms_ok);
    ql::mixer_forward_cpu(w, 0, 0, anchor.data(), sprev.data(), out.data(), T);
    for (size_t i = 0; i < d.size(); ++i) d[i] = out[i] - anchor[i];
    rms_ok = true;
    for (int row = 0; row < T * 4; ++row) rms_ok = rms_ok && std::fabs(stream_rms(d, row) / stream_rms(anchor, row) - 1.0) < 1e-3;
    CHECK(rms_ok);
    // syndrome: identical streams -> 0, four orthogonal (disjoint-support) streams -> 3, always inside [0, 4]
    std::vector<float> s((size_t) 2 * kS, 0.0f), syn(2);
    const auto base = rand_vec(r, 2048, 1.0f);
    for (int a = 0; a < 4; ++a)
        for (int i = 0; i < 2048; ++i) {
            s[(size_t) a * 2048 + i] = 2.0f * (float) (a + 1) * base[(size_t) i];
            if (i >= a * 512 && i < (a + 1) * 512) s[(size_t) kS + (size_t) a * 2048 + i] = base[(size_t) i] + 3.0f;
        }
    ql::hc_syndrome_l27_cpu(s.data(), syn.data(), 2);
    CHECK(std::fabs(syn[0]) < 1e-5f && std::fabs(syn[1] - 3.0f) < 1e-5f);
    // LoopCD-Hidden: omega 0 and mf == rf are identities; per-stream RMS is kept (or the whole row's for "global")
    std::vector<float> mf = rand_vec(r, (size_t) T * kS, 1.0f, 0.3f), rf = rand_vec(r, (size_t) T * kS, 1.0f), cp = mf;
    ql::loop_cd_hidden_cpu(cp.data(), rf.data(), T, 0.0f, true, true);
    CHECK(std::memcmp(cp.data(), mf.data(), mf.size() * 4) == 0);
    cp = mf;
    ql::loop_cd_hidden_cpu(cp.data(), mf.data(), T, 0.6f, true, false);
    CHECK(abs_err(cp, mf) < 1e-6);
    cp = mf;
    ql::loop_cd_hidden_cpu(cp.data(), rf.data(), T, 0.6f, true, true);
    rms_ok = true;
    for (int row = 0; row < T * 4; ++row) rms_ok = rms_ok && std::fabs(stream_rms(cp, row) / stream_rms(mf, row) - 1.0) < 1e-4;
    CHECK(rms_ok);
    cp = mf;
    ql::loop_cd_hidden_cpu(cp.data(), rf.data(), T, 0.6f, false, true);   // no rms match: plain extrapolation
    CHECK(std::fabs(cp[7] - (mf[7] + 0.6f * (mf[7] - rf[7]))) < 1e-6f);
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. disabled path = 0 B
// ---------------------------------------------------------------------------------------------------------------------

void test_disabled_zero_bytes() {
    ql::LoopSidecarWeights host;   // n_extra_passes == 0
    ak::LoopBridgeDeviceWeights dev;
    std::string err;
    CHECK(ak::loop_bridge_upload(host, dev, err));
    CHECK(dev.arena == nullptr && dev.arena_bytes == 0 && !dev.loaded() && dev.n_extra_passes == 0 && dev.find_mixer(15) == -1);
    ak::LoopBridgeScratch sc;
    CHECK(ak::loop_bridge_scratch_alloc(0, 128, sc, err));
    CHECK(sc.arena == nullptr && sc.arena_bytes == 0 && sc.max_t == 0 && sc.ns == nullptr);
    CHECK(ak::loop_bridge_scratch_alloc(-3, 128, sc, err) && sc.arena == nullptr);
    ak::loop_bridge_free(dev);
    ak::loop_bridge_scratch_free(sc);
    CHECK(dev.arena == nullptr && sc.arena == nullptr);
    // the Core loop's cd_hidden with omega == 0 is an exact identity that never touches a queue (works without any GPU)
    float row[4] = {1, 2, 3, 4};
    ak::loop_cd_hidden_q4(row, row, 0.0f, true, true, 1, nullptr);
    CHECK(row[0] == 1 && row[3] == 4);
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. GPU
// ---------------------------------------------------------------------------------------------------------------------

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t n_) { alloc(n_); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { if (p != nullptr) archi::gpu::free(p); }
    void alloc(size_t n_) {
        n = n_;
        p = static_cast<T*>(archi::gpu::alloc_device(n_ * sizeof(T)));
        CHECK(p != nullptr);
    }
    void up(const std::vector<T>& h) { CHECK(h.size() == n && archi::gpu::copy(p, h.data(), n * sizeof(T))); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CHECK(archi::gpu::copy(h.data(), p, n * sizeof(T)));
        return h;
    }
};

void sync() { archi::core::Runtime::get().finish(); }

struct GpuFixture {
    ql::LoopSidecarWeights host, host_alt;   // alt: delta_rms_match = false, s_hat = mul_ref_rms
    ak::LoopBridgeDeviceWeights dev, dev_alt;
    ak::LoopBridgeScratch sc;
    ~GpuFixture() {
        ak::loop_bridge_free(dev);
        ak::loop_bridge_free(dev_alt);
        ak::loop_bridge_scratch_free(sc);
        ak::loop_bridge_set_fusion(-1);
    }
};

void test_gpu_entry_mixer(GpuFixture& fx) {
    constexpr int kMaxT = 5;
    Rng r(77);
    for (int variant = 0; variant < 2; ++variant) {
        const ql::LoopSidecarWeights& host = variant == 0 ? fx.host : fx.host_alt;
        const ak::LoopBridgeDeviceWeights& dev = variant == 0 ? fx.dev : fx.dev_alt;
        for (int fused : {0, 1, -1}) {
            ak::loop_bridge_set_fusion(fused);
            for (int T : {1, kMaxT}) {
                const auto anchor = rand_vec(r, (size_t) T * kS, 1.0f, 0.1f), sprev = rand_vec(r, (size_t) T * kS, 1.5f);
                Dev<float> d_anchor((size_t) T * kS), d_sprev((size_t) T * kS), d_out((size_t) T * kS);
                d_anchor.up(anchor);
                d_sprev.up(sprev);
                for (int pass = 0; pass < host.n_extra_passes; ++pass) {
                    std::vector<float> ref((size_t) T * kS);
                    ql::entry_forward_cpu(host, pass, anchor.data(), sprev.data(), ref.data(), T);
                    ak::loop_entry_q4(d_anchor.p, d_sprev.p, dev, pass, d_out.p, fx.sc, T, nullptr);
                    sync();
                    const double e = rel_err(d_out.down(), ref);
                    if (!(e < 1e-4)) std::fprintf(stderr, "entry variant=%d fused=%d T=%d pass=%d rel_err=%g\n", variant, fused, T, pass, e);
                    CHECK(e < 1e-4);
                }
                for (int slot = 0; slot < host.n_mixers; ++slot)
                    for (int pass = 0; pass < host.n_extra_passes; ++pass) {
                        std::vector<float> ref((size_t) T * kS);
                        ql::mixer_forward_cpu(host, slot, pass, anchor.data(), sprev.data(), ref.data(), T);
                        CHECK(dev.find_mixer(host.mixers[slot].layer_idx) == slot);
                        ak::loop_mixer_q4(d_anchor.p, d_sprev.p, dev, slot, pass, d_out.p, fx.sc, T, nullptr);
                        sync();
                        const double e = rel_err(d_out.down(), ref);
                        if (!(e < 1e-4)) std::fprintf(stderr, "mixer variant=%d fused=%d T=%d slot=%d pass=%d rel_err=%g\n", variant, fused, T, slot, pass, e);
                        CHECK(e < 1e-4);
                    }
            }
        }
    }
    ak::loop_bridge_set_fusion(-1);
}

void test_gpu_syndrome_select_cd() {
    Rng r(88);
    // ---- hc_syndrome_l27
    for (int T : {1, 5}) {
        std::vector<float> s((size_t) T * kS);
        for (int t = 0; t < T; ++t) {
            const auto base = rand_vec(r, 2048, 1.0f);
            for (int a = 0; a < 4; ++a) {
                const float mix = (float) (t + a) / (float) (T + 3);   // 0 .. ~1: from independent to identical streams
                const auto noise = rand_vec(r, 2048, 1.0f);
                for (int i = 0; i < 2048; ++i) s[(size_t) t * kS + (size_t) a * 2048 + i] = (a == 0 ? 1.0f : 3.0f) * (mix * base[(size_t) i] + (1.0f - mix) * noise[(size_t) i]);
            }
        }
        if (T == 5)   // row 4: four identical streams -> syndrome 0
            for (int a = 1; a < 4; ++a) std::memcpy(&s[4 * (size_t) kS + (size_t) a * 2048], &s[4 * (size_t) kS], 2048 * 4);
        std::vector<float> ref((size_t) T);
        ql::hc_syndrome_l27_cpu(s.data(), ref.data(), T);
        Dev<float> d_s(s.size()), d_syn((size_t) T);
        d_s.up(s);
        ak::loop_hc_syndrome_l27_q4(d_s.p, d_syn.p, T, nullptr);
        sync();
        const auto got = d_syn.down();
        const double e = abs_err(got, ref);
        if (!(e < 1e-5)) std::fprintf(stderr, "syndrome T=%d abs_err=%g\n", T, e);
        CHECK(e < 1e-5);
        bool in_range = true;
        for (float v : got) in_range = in_range && v >= -1e-5f && v <= 4.0f + 1e-5f;
        CHECK(in_range);
        if (T == 5) CHECK(std::fabs(got[4]) < 1e-5f);
    }
    // ---- select_adapt_rows: <= boundary semantics
    {
        constexpr int T = 6;
        const float tau1 = 2.0f, tau2 = 3.0f;
        const float syn1[T] = {1.0f, 2.0f, 2.5f, 2.5f, 4.0f, std::nextafter(2.0f, 4.0f)};
        const float syn2[T] = {0.5f, 0.5f, 3.0f, 3.5f, 0.5f, std::nextafter(3.0f, 4.0f)};
        const bool take1[T] = {false, false, true, false, true, false};    // !done1 && syn2 <= tau2
        const bool take2[T] = {false, false, false, true, false, true};    // !done1 && !(syn2 <= tau2)
        Dev<float> d_syn1(T), d_syn2(T), d_cand((size_t) T * kS), d_out((size_t) T * kS);
        d_syn1.up(std::vector<float>(syn1, syn1 + T));
        d_syn2.up(std::vector<float>(syn2, syn2 + T));
        std::vector<float> cand((size_t) T * kS), s0((size_t) T * kS, 1.0f);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < kS; ++i) cand[(size_t) t * kS + i] = 10.0f + (float) t + 0.001f * (float) (i % 7);
        d_cand.up(cand);
        for (int stage : {1, 2}) {
            d_out.up(s0);
            ak::loop_select_adapt_rows_q4(d_out.p, d_cand.p, d_syn1.p, d_syn2.p, tau1, tau2, stage, T, nullptr);
            sync();
            const auto got = d_out.down();
            bool ok = true;
            for (int t = 0; t < T; ++t) {
                const bool take = stage == 1 ? take1[t] : take2[t];
                for (int i = 0; i < kS; ++i) ok = ok && got[(size_t) t * kS + i] == (take ? cand[(size_t) t * kS + i] : 1.0f);
            }
            CHECK(ok);
        }
    }
    // ---- cd_hidden
    for (int per_stream = 0; per_stream < 2; ++per_stream)
        for (int rms = 0; rms < 2; ++rms) {
            constexpr int T = 3;
            const auto mf = rand_vec(r, (size_t) T * kS, 1.0f, 0.2f), rf = rand_vec(r, (size_t) T * kS, 1.0f);
            std::vector<float> ref = mf;
            ql::loop_cd_hidden_cpu(ref.data(), rf.data(), T, 0.7f, rms != 0, per_stream != 0);
            Dev<float> d_mf((size_t) T * kS), d_rf((size_t) T * kS);
            d_mf.up(mf);
            d_rf.up(rf);
            ak::loop_cd_hidden_q4(d_mf.p, d_rf.p, 0.7f, rms != 0, per_stream != 0, T, nullptr);
            sync();
            const double e = abs_err(d_mf.down(), ref);
            if (!(e < 1e-5)) std::fprintf(stderr, "cd per_stream=%d rms=%d abs_err=%g\n", per_stream, rms, e);
            CHECK(e < 1e-5);
            // omega == 0: bit-exact identity
            d_mf.up(mf);
            ak::loop_cd_hidden_q4(d_mf.p, d_rf.p, 0.0f, rms != 0, per_stream != 0, T, nullptr);
            sync();
            CHECK(std::memcmp(d_mf.down().data(), mf.data(), mf.size() * 4) == 0);
            // T = 1 row with mf == rf (a token that left at T = 1): identity
            const std::vector<float> row(mf.begin(), mf.begin() + kS);
            Dev<float> d_row(kS), d_row_ref(kS);
            d_row.up(row);
            d_row_ref.up(row);
            ak::loop_cd_hidden_q4(d_row.p, d_row_ref.p, 0.7f, rms != 0, per_stream != 0, 1, nullptr);
            sync();
            CHECK(abs_err(d_row.down(), row) < 1e-5);
        }
}

/// MTP verify-window anchor GDN equivalence (Spec 4.3), W = 5.
void test_gpu_anchor_gdn_window() {
    constexpr int W = 5, h_k = 16, h_v = 32, C = 8192, qk_heads = 2 * h_k, value_dim = 128 * h_v;
    constexpr float eps = 1e-6f;
    const bool silu_before = ak::gdn_silu_gate();
    for (int silu = 0; silu < 2; ++silu) {
        ak::gdn_set_silu_gate(silu != 0);   // Qwen4 runs with silu_gate = true; the sigmoid form is covered too
        Rng r(99 + (uint64_t) silu);
        const auto state0 = rand_vec(r, (size_t) 128 * h_v * 128, 0.3f);
        const auto hist0 = rand_vec(r, (size_t) C * 3, 1.0f);
        const auto conv_w = rand_vec(r, (size_t) C * 4, 0.5f);
        const auto gamma = rand_vec(r, 128, 0.5f, 1.0f);
        const auto qkv_a = rand_vec(r, (size_t) W * C, 1.0f), qkv_p = rand_vec(r, (size_t) W * C, 1.0f);
        auto gate_a = rand_vec(r, (size_t) W * h_v, 0.4f, -0.5f), gate_p = rand_vec(r, (size_t) W * h_v, 0.4f, -0.5f);
        auto beta_a = rand_vec(r, (size_t) W * h_v, 0.4f, 0.5f), beta_p = rand_vec(r, (size_t) W * h_v, 0.4f, 0.5f);
        const auto z_p = rand_vec(r, (size_t) W * value_dim, 2.0f), z_a = rand_vec(r, (size_t) W * value_dim, 2.0f);
        const size_t q8_bytes = (size_t) W * value_dim / 32 * 36;

        Dev<float> d_state(state0.size()), d_state_adv(state0.size()), d_hist(hist0.size()), d_hist_adv(hist0.size()), d_cw(conv_w.size()), d_gamma(128);
        Dev<float> d_qa((size_t) W * C), d_qp((size_t) W * C), d_ga((size_t) W * h_v), d_gp((size_t) W * h_v), d_ba((size_t) W * h_v), d_bp((size_t) W * h_v);
        Dev<float> d_zp((size_t) W * value_dim), d_za((size_t) W * value_dim);
        d_state.up(state0); d_state_adv.up(state0); d_hist.up(hist0); d_hist_adv.up(hist0); d_cw.up(conv_w); d_gamma.up(gamma);
        d_qa.up(qkv_a); d_qp.up(qkv_p); d_ga.up(gate_a); d_gp.up(gate_p); d_ba.up(beta_a); d_bp.up(beta_p); d_zp.up(z_p); d_za.up(z_a);
        Dev<int32_t> d_keep(1);
        d_keep.up({1});

        // ---- Method A: W sequential 1-token pass evaluations on the advancing pass-0 anchor state
        Dev<float> d_h_seq((size_t) W * C), d_h_anchor_seq((size_t) W * C), d_y_seq((size_t) W * value_dim), d_y_dummy(value_dim);
        Dev<uint8_t> d_xq_seq(q8_bytes), d_xq_dummy(value_dim / 32 * 36);
        for (int t = 0; t < W; ++t) {
            // pass-1 token t on the anchor state / history BEFORE token t (read only: no n_keep, no commit)
            ak::gdn_conv_l2_multi(d_hist_adv.p, d_qp.p + (size_t) t * C, d_cw.p, d_h_seq.p + (size_t) t * C, C, qk_heads, eps, 1, nullptr, 0, false);
            ak::gdn_step_norm_multi(d_state_adv.p, d_h_seq.p + (size_t) t * C, C, d_gp.p + (size_t) t * h_v, d_bp.p + (size_t) t * h_v,
                                    d_zp.p + (size_t) t * value_dim, d_gamma.p, eps, d_y_seq.p + (size_t) t * value_dim, h_k, h_v, 1, nullptr, nullptr, 0,
                                    d_xq_seq.p + (size_t) t * value_dim / 32 * 36);
            // advance the anchor with pass-0 token t (commit)
            ak::gdn_conv_l2_multi(d_hist_adv.p, d_qa.p + (size_t) t * C, d_cw.p, d_h_anchor_seq.p + (size_t) t * C, C, qk_heads, eps, 1, nullptr, 0, true);
            ak::gdn_step_norm_multi(d_state_adv.p, d_h_anchor_seq.p + (size_t) t * C, C, d_ga.p + (size_t) t * h_v, d_ba.p + (size_t) t * h_v,
                                    d_za.p + (size_t) t * value_dim, d_gamma.p, eps, d_y_dummy.p, h_k, h_v, 1, d_keep.p, nullptr, 0, d_xq_dummy.p);
        }
        sync();
        const auto y_seq = d_y_seq.down();
        const auto xq_seq = d_xq_seq.down();
        const auto h_seq = d_h_seq.down();
        const auto h_anchor_seq = d_h_anchor_seq.down();

        // ---- Method B: the window anchor kernels, one launch each, on the ORIGINAL state / history
        Dev<float> d_h_anchor_win((size_t) W * C), d_h_pass_win((size_t) W * C), d_y_win((size_t) W * value_dim);
        Dev<uint8_t> d_xq_win(q8_bytes);
        ak::gdn_conv_l2_multi(d_hist.p, d_qa.p, d_cw.p, d_h_anchor_win.p, C, qk_heads, eps, W, nullptr, 0, false);   // stock window conv: the pass-0 h rows
        ak::loop_gdn_conv_l2_anchor_q4(d_hist.p, d_qa.p, d_qp.p, d_cw.p, d_h_pass_win.p, C, qk_heads, eps, W, nullptr);
        ak::loop_gdn_step_norm_anchor_q4(d_state.p, d_h_anchor_win.p, d_ga.p, d_ba.p, d_h_pass_win.p, d_gp.p, d_bp.p, d_zp.p, d_gamma.p, eps, d_y_win.p,
                                         h_k, h_v, C, W, d_xq_win.p, nullptr);
        sync();
        const auto y_win = d_y_win.down();
        const auto xq_win = d_xq_win.down();

        const double e_ha = abs_err(d_h_anchor_win.down(), h_anchor_seq);
        const double e_hp = abs_err(d_h_pass_win.down(), h_seq);
        const double e_y = abs_err(y_win, y_seq);
        size_t q_diff = 0, q_big = 0;
        for (size_t b = 0; b < q8_bytes / 36; ++b) {
            for (int k = 0; k < 4; ++k) {   // half2 {d, sum}
                if (xq_win[b * 36 + (size_t) k] != xq_seq[b * 36 + (size_t) k]) ++q_diff;
            }
            for (int k = 4; k < 36; ++k) {
                const int dq = (int) (int8_t) xq_win[b * 36 + (size_t) k] - (int) (int8_t) xq_seq[b * 36 + (size_t) k];
                if (dq != 0) ++q_diff;
                if (dq > 1 || dq < -1) ++q_big;
            }
        }
        std::printf("INFO anchor window silu=%d: |h_anchor|=%g |h_pass|=%g |y|=%g q8 byte diffs=%zu/%zu\n", silu, e_ha, e_hp, e_y, q_diff, q8_bytes);
        CHECK(e_ha < 1e-5);
        CHECK(e_hp < 1e-5);
        CHECK(e_y < 1e-5);
        CHECK(q_big == 0);
        CHECK(q_diff * 200 <= q8_bytes);   // at most 0.5 % of the bytes may differ (an int8 at a rounding tie); y itself matches to 1e-5
        // the original anchor state / history are untouched, bit for bit
        CHECK(std::memcmp(d_state.down().data(), state0.data(), state0.size() * 4) == 0);
        CHECK(std::memcmp(d_hist.down().data(), hist0.data(), hist0.size() * 4) == 0);
        // the pass-0 anchor inputs were not overwritten either
        CHECK(std::memcmp(d_qa.down().data(), qkv_a.data(), qkv_a.size() * 4) == 0);
        // and without q8
        Dev<float> d_y2((size_t) W * value_dim);
        ak::loop_gdn_step_norm_anchor_q4(d_state.p, d_h_anchor_win.p, d_ga.p, d_ba.p, d_h_pass_win.p, d_gp.p, d_bp.p, d_zp.p, d_gamma.p, eps, d_y2.p,
                                         h_k, h_v, C, W, nullptr, nullptr);
        sync();
        CHECK(abs_err(d_y2.down(), y_seq) < 1e-5);
        // W = 1 degenerates to the plain pass-1 step on the original state
        Dev<float> d_y1(value_dim);
        ak::loop_gdn_step_norm_anchor_q4(d_state.p, d_h_anchor_win.p, d_ga.p, d_ba.p, d_h_pass_win.p, d_gp.p, d_bp.p, d_zp.p, d_gamma.p, eps, d_y1.p,
                                         h_k, h_v, C, 1, nullptr, nullptr);
        sync();
        const auto y1 = d_y1.down();
        CHECK(abs_err(y1, std::vector<float>(y_seq.begin(), y_seq.begin() + value_dim)) < 1e-6);
    }
    ak::gdn_set_silu_gate(silu_before);
}

void test_gpu_all() {
    if (archi::core::Runtime::count() <= 0) {
        std::printf("INFO: no GPU available, skipping the Q4 loop bridge GPU sections\n");
        return;
    }
    TempDir td;
    GpuFixture fx;
    std::string err;
    write_synth_sidecar(td.path / "gpu", SynthOpts{}, 5);
    CHECK(ql::load_and_prefold_loop_sidecar((td.path / "gpu").string(), 3, fx.host, err));
    fx.host_alt = fx.host;
    fx.host_alt.delta_rms_match = false;
    fx.host_alt.s_hat_mul_ref_rms = true;
    CHECK(ak::loop_bridge_upload(fx.host, fx.dev, err));
    CHECK(ak::loop_bridge_upload(fx.host_alt, fx.dev_alt, err));
    CHECK(fx.dev.loaded() && fx.dev.arena != nullptr && fx.dev.arena_bytes >= fx.host.host_bytes() && fx.dev.n_mixers == 4);
    CHECK(fx.dev.mixer_layers[0] == 15 && fx.dev.mixer_layers[3] == 27 && fx.dev.find_mixer(23) == 2 && fx.dev.n_extra_passes == 2);
    CHECK(ak::loop_bridge_scratch_alloc(8, 128, fx.sc, err) && fx.sc.arena != nullptr && fx.sc.max_t == 8);
    try {
        test_gpu_entry_mixer(fx);
        test_gpu_syndrome_select_cd();
        test_gpu_anchor_gdn_window();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL GPU section threw: %s\n", e.what());
        CHECK(false);
    }
    // an upload after free leaves 0 B again
    ak::loop_bridge_free(fx.dev);
    CHECK(fx.dev.arena == nullptr && fx.dev.arena_bytes == 0 && !fx.dev.loaded());
}

// ---------------------------------------------------------------------------------------------------------------------
// 6. optional real-sidecar parity hook
// ---------------------------------------------------------------------------------------------------------------------
// ARCHI_TEST_LOOP_SIDECAR      path of the real loop_sidecar.safetensors (or its directory; the sibling json is read)
// ARCHI_TEST_LOOP_PARITY_JSON  fixture generated from upstream vllm_looped_qwen4_exp/layers.py (FP32), schema:
//   { "T": n, "t_fold": 2|3, "anchor": [n*8192], "s_prev": [n*8192], "x": [n*8192],
//     "entry":   [ [n*8192] per extra pass ],                       // entry(anchor, s_prev)
//     "mixers":  { "15": [ [n*8192] per extra pass ], "19": ..., },   // mixer(x, s_prev)
//     "syndrome": [n],                                              // hc_syndrome_l27(s_prev)
//     "cd": { "omega": f, "rms_match": bool, "per_stream": bool, "ref": [n*8192], "mf": [n*8192], "out": [n*8192] } }
// Every present entry is checked on the CPU oracle AND on the GPU (max_abs_err < 1e-4).

bool json_floats(const ql::JsonValue* v, std::vector<float>& out) {
    if (v == nullptr || v->type != ql::JsonValue::Type::Array) return false;
    out.clear();
    for (const auto& e : v->arr) {
        if (e.type != ql::JsonValue::Type::Number) return false;
        out.push_back((float) e.num);
    }
    return true;
}

void run_real_sidecar_parity() {
    const char* sc_path = std::getenv("ARCHI_TEST_LOOP_SIDECAR");
    const char* js_path = std::getenv("ARCHI_TEST_LOOP_PARITY_JSON");
    if (sc_path == nullptr || *sc_path == '\0' || js_path == nullptr || *js_path == '\0') {
        std::printf("INFO: ARCHI_TEST_LOOP_SIDECAR / ARCHI_TEST_LOOP_PARITY_JSON not set, skipping the real-sidecar parity hook\n");
        return;
    }
    std::ifstream in(js_path, std::ios::binary);
    CHECK((bool) in);
    if (!in) return;
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    ql::JsonValue fx;
    std::string err;
    CHECK(ql::parse_json(text, fx, err));
    if (fx.type != ql::JsonValue::Type::Object) return;
    const ql::JsonValue* jt = fx.find("T");
    const ql::JsonValue* jf = fx.find("t_fold");
    CHECK(jt != nullptr && jf != nullptr && jt->is_int && jf->is_int);
    if (jt == nullptr || jf == nullptr || !jt->is_int || !jf->is_int) return;
    const int T = (int) jt->i, t_fold = (int) jf->i;
    CHECK(T >= 1 && T <= 8 && t_fold >= 2 && t_fold <= 3);
    if (T < 1 || T > 8 || t_fold < 2 || t_fold > 3) return;
    ql::LoopSidecarWeights w;
    CHECK(ql::load_and_prefold_loop_sidecar(sc_path, t_fold, w, err));
    if (!w.loaded()) { std::fprintf(stderr, "real sidecar: %s\n", err.c_str()); return; }
    std::vector<float> anchor, sprev, x;
    CHECK(json_floats(fx.find("anchor"), anchor) && json_floats(fx.find("s_prev"), sprev) && json_floats(fx.find("x"), x));
    const size_t n = (size_t) T * kS;
    if (anchor.size() != n || sprev.size() != n || x.size() != n) { CHECK(false); return; }
    const bool gpu = archi::core::Runtime::count() > 0;
    ak::LoopBridgeDeviceWeights dev;
    ak::LoopBridgeScratch sc;
    if (gpu) {
        CHECK(ak::loop_bridge_upload(w, dev, err) && ak::loop_bridge_scratch_alloc(8, 128, sc, err));
    }
    Dev<float> d_anchor, d_sprev, d_x, d_out;
    if (gpu) { d_anchor.alloc(n); d_sprev.alloc(n); d_x.alloc(n); d_out.alloc(n); d_anchor.up(anchor); d_sprev.up(sprev); d_x.up(x); }
    auto compare = [&](const char* what, const std::vector<float>& expect, const std::vector<float>& cpu, Dev<float>* d) {
        const double ec = abs_err(cpu, expect);
        std::printf("INFO real-sidecar parity %-18s cpu max_abs_err=%g", what, ec);
        CHECK(ec < 1e-4);
        if (d != nullptr) {
            sync();
            const double eg = abs_err(d->down(), expect);
            std::printf(" gpu max_abs_err=%g", eg);
            CHECK(eg < 1e-4);
        }
        std::printf("\n");
    };
    if (const ql::JsonValue* je = fx.find("entry"); je != nullptr && je->type == ql::JsonValue::Type::Array)
        for (size_t p = 0; p < je->arr.size() && (int) p < w.n_extra_passes; ++p) {
            std::vector<float> expect, cpu(n);
            if (!json_floats(&je->arr[p], expect) || expect.size() != n) { CHECK(false); continue; }
            ql::entry_forward_cpu(w, (int) p, anchor.data(), sprev.data(), cpu.data(), T);
            if (gpu) ak::loop_entry_q4(d_anchor.p, d_sprev.p, dev, (int) p, d_out.p, sc, T, nullptr);
            compare(("entry pass" + std::to_string(p)).c_str(), expect, cpu, gpu ? &d_out : nullptr);
        }
    if (const ql::JsonValue* jm = fx.find("mixers"); jm != nullptr && jm->type == ql::JsonValue::Type::Object)
        for (size_t k = 0; k < jm->keys.size(); ++k) {
            const int lid = std::atoi(jm->keys[k].c_str());
            const int slot = w.find_mixer_slot(lid);
            CHECK(slot >= 0);
            if (slot < 0) continue;
            for (size_t p = 0; p < jm->vals[k].arr.size() && (int) p < w.n_extra_passes; ++p) {
                std::vector<float> expect, cpu(n);
                if (!json_floats(&jm->vals[k].arr[p], expect) || expect.size() != n) { CHECK(false); continue; }
                ql::mixer_forward_cpu(w, slot, (int) p, x.data(), sprev.data(), cpu.data(), T);
                if (gpu) ak::loop_mixer_q4(d_x.p, d_sprev.p, dev, slot, (int) p, d_out.p, sc, T, nullptr);
                compare(("mixer L" + std::to_string(lid) + " pass" + std::to_string(p)).c_str(), expect, cpu, gpu ? &d_out : nullptr);
            }
        }
    std::vector<float> syn_expect;
    if (json_floats(fx.find("syndrome"), syn_expect) && syn_expect.size() == (size_t) T) {
        std::vector<float> cpu((size_t) T);
        ql::hc_syndrome_l27_cpu(sprev.data(), cpu.data(), T);
        Dev<float> d_syn;
        if (gpu) { d_syn.alloc((size_t) T); ak::loop_hc_syndrome_l27_q4(d_sprev.p, d_syn.p, T, nullptr); }
        compare("hc_syndrome_l27", syn_expect, cpu, gpu ? &d_syn : nullptr);
    }
    if (const ql::JsonValue* jc = fx.find("cd"); jc != nullptr && jc->type == ql::JsonValue::Type::Object) {
        std::vector<float> ref, mf, expect;
        const ql::JsonValue* jo = jc->find("omega");
        const ql::JsonValue* jr = jc->find("rms_match");
        const ql::JsonValue* js = jc->find("per_stream");
        if (jo != nullptr && jr != nullptr && js != nullptr && json_floats(jc->find("ref"), ref) && json_floats(jc->find("mf"), mf) &&
            json_floats(jc->find("out"), expect) && ref.size() == n && mf.size() == n && expect.size() == n) {
            std::vector<float> cpu = mf;
            ql::loop_cd_hidden_cpu(cpu.data(), ref.data(), T, (float) jo->num, jr->b, js->b);
            Dev<float> d_mf, d_ref;
            if (gpu) {
                d_mf.alloc(n); d_ref.alloc(n); d_mf.up(mf); d_ref.up(ref);
                ak::loop_cd_hidden_q4(d_mf.p, d_ref.p, (float) jo->num, jr->b, js->b, T, nullptr);
            }
            compare("loop_cd_hidden", expect, cpu, gpu ? &d_mf : nullptr);
        }
    }
    ak::loop_bridge_free(dev);
    ak::loop_bridge_scratch_free(sc);
}

}  // namespace

// ---- Wave 5b P2/P4: the process-wide loop registry and the QSA indexer snapshot / restore kernels ----
void test_runtime_registry() {
    std::string err;
    ql::LoopConfig off;   // no adapter: inactive, 0 B
    CHECK(ak::loop_runtime_init(off, err) && !ak::loop_runtime_active());
    CHECK(ak::loop_runtime_weights().arena == nullptr && ak::loop_runtime_weights().arena_bytes == 0 && !ak::loop_runtime_weights().loaded());
    ql::LoopConfig mode_off;
    mode_off.adapter_path = "does/not/matter";
    mode_off.mode = ql::LoopMode::Off;
    CHECK(ak::loop_runtime_init(mode_off, err) && !ak::loop_runtime_active());   // --loop-mode off never reads the adapter
    ql::LoopConfig one_pass = mode_off;
    one_pass.mode = ql::LoopMode::Fixed;
    one_pass.max_passes = 1;
    CHECK(ak::loop_runtime_init(one_pass, err) && !ak::loop_runtime_active() && ak::loop_runtime_weights().arena == nullptr);
    ql::LoopConfig missing = mode_off;
    missing.mode = ql::LoopMode::Auto;
    CHECK(!ak::loop_runtime_init(missing, err) && !err.empty() && !ak::loop_runtime_active());   // a missing adapter fails cleanly
    ak::loop_runtime_reset_stats();
    ak::loop_runtime_record_stats(5, 2, 1);
    ak::loop_runtime_record_stats(0, 0, 3);
    const ak::LoopRuntimeStats st = ak::loop_runtime_stats();
    CHECK(st.tokens == 11 && st.p1 == 5 && st.p2 == 2 && st.p3 == 4 && st.windows == 2 && st.passes_sum == 5 + 4 + 12);
    ak::loop_runtime_reset_stats();
    CHECK(ak::loop_runtime_stats().tokens == 0 && ak::loop_runtime_stats().windows == 0);
}

void test_gpu_idx_snapshot() {
    constexpr int dim = 16, block = 4, rows = 10, tail_n = (block - 1) * dim;
    auto fill = [&](float base, std::vector<float>& tail, int32_t& bpos, std::vector<float>& pooled, std::vector<uint16_t>& bf, int bf_base) {
        tail.resize(tail_n); pooled.resize((size_t) rows * dim); bf.resize((size_t) rows * dim);
        for (int i = 0; i < tail_n; ++i) tail[i] = base + 0.25f * (float) i;
        bpos = (int32_t) (base * 3);
        for (size_t i = 0; i < pooled.size(); ++i) { pooled[i] = base * 2 + (float) i; bf[i] = (uint16_t) (bf_base + (int) i); }
    };
    std::vector<float> tA, pA, tB, pB;
    std::vector<uint16_t> bA, bB;
    int32_t bposA = 0, bposB = 0;
    fill(1.0f, tA, bposA, pA, bA, 100);
    fill(50.0f, tB, bposB, pB, bB, 5000);
    for (int pos : {7, 6, 3, 37}) {   // 7: first block 1; 3: a window starting on a block's last cell; 37: past the end (rows clamp)
        const int b0 = pos / block;
        Dev<float> d_tail(tail_n), d_pool((size_t) rows * dim), d_stail(tail_n), d_spool(3 * dim);
        Dev<int32_t> d_bpos(1), d_sbpos(1), d_pos(1);
        Dev<uint16_t> d_bf((size_t) rows * dim), d_sbf(3 * dim);
        d_tail.up(tA); d_pool.up(pA); d_bf.up(bA); d_bpos.up({bposA}); d_pos.up({pos});
        d_stail.up(std::vector<float>(tail_n, -7.0f)); d_spool.up(std::vector<float>(3 * dim, -7.0f)); d_sbpos.up({-7});
        d_sbf.up(std::vector<uint16_t>(3 * dim, 0xFFFF));
        ak::loop_qsa_idx_snap_q4(d_tail.p, d_bpos.p, d_pool.p, d_bf.p, d_pos.p, 3, dim, block, rows, d_stail.p, d_sbpos.p, d_spool.p, d_sbf.p, nullptr);
        sync();
        const auto st = d_stail.down(), sp = d_spool.down();
        const auto sb = d_sbf.down();
        CHECK(st == tA && d_sbpos.down()[0] == bposA);
        for (int bi = 0; bi < 3; ++bi)
            for (int d = 0; d < dim; ++d) {
                const bool in = b0 + bi < rows;
                const size_t li = (size_t) (b0 + bi) * dim + d, si = (size_t) bi * dim + d;
                CHECK(in ? (sp[si] == pA[li] && sb[si] == bA[li]) : (sp[si] == -7.0f && sb[si] == 0xFFFF));
            }
        // restore into a live state that holds B: the snapshot rows / tail / block_pos come back, every other row stays B
        d_tail.up(tB); d_pool.up(pB); d_bf.up(bB); d_bpos.up({bposB});
        ak::loop_qsa_idx_restore_q4(d_tail.p, d_bpos.p, d_pool.p, d_bf.p, d_pos.p, 3, dim, block, rows, d_stail.p, d_sbpos.p, d_spool.p, d_sbf.p, nullptr);
        sync();
        const auto lt = d_tail.down(), lp = d_pool.down();
        const auto lb = d_bf.down();
        CHECK(lt == tA && d_bpos.down()[0] == bposA);
        for (int r = 0; r < rows; ++r)
            for (int d = 0; d < dim; ++d) {
                const bool snap_row = r >= b0 && r < b0 + 3;
                const size_t i = (size_t) r * dim + d;
                CHECK(snap_row ? (lp[i] == pA[i] && lb[i] == bA[i]) : (lp[i] == pB[i] && lb[i] == bB[i]));
            }
        // no bf16 mirror: the BF16 rows are neither read nor written
        d_pool.up(pB); d_bf.up(bB);
        ak::loop_qsa_idx_restore_q4(d_tail.p, d_bpos.p, d_pool.p, nullptr, d_pos.p, 3, dim, block, rows, d_stail.p, d_sbpos.p, d_spool.p, nullptr, nullptr);
        sync();
        CHECK(d_bf.down() == bB);
    }
    // a negative position (an unused window row) copies nothing
    Dev<float> d_tail(tail_n), d_pool((size_t) rows * dim), d_stail(tail_n), d_spool(3 * dim);
    Dev<int32_t> d_bpos(1), d_sbpos(1), d_pos(1);
    d_tail.up(tA); d_pool.up(pA); d_bpos.up({bposA}); d_pos.up({-1});
    d_stail.up(std::vector<float>(tail_n, -7.0f)); d_spool.up(std::vector<float>(3 * dim, -7.0f)); d_sbpos.up({-7});
    ak::loop_qsa_idx_snap_q4(d_tail.p, d_bpos.p, d_pool.p, nullptr, d_pos.p, 3, dim, block, rows, d_stail.p, d_sbpos.p, d_spool.p, nullptr, nullptr);
    sync();
    CHECK(d_stail.down() == std::vector<float>(tail_n, -7.0f) && d_sbpos.down()[0] == -7);
}

int main() {
    try {
        test_config_and_killswitches();
        test_cli_and_info();
        test_sidecar_json();
        test_safetensors_and_prefold();
        test_cpu_oracle_properties();
        test_disabled_zero_bytes();
        test_runtime_registry();
        test_gpu_all();
        if (archi::core::Runtime::count() > 0) test_gpu_idx_snapshot();
        run_real_sidecar_parity();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL uncaught exception: %s\n", e.what());
        ++g_fail;
    }
    std::printf("archi_q4_loop_test: %d checks, %d failed\n", g_cases, g_fail);
    return g_fail == 0 ? 0 : 1;
}
