// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_q4_core_test.cpp - Wave 3b (ArcHitecture-F): pure-MIT unit test suite for
// Qwen4-35B-A3B geometry, layout, GGUF guard, PLE 128d dynamic metadata/dequant,
// fused attn_qkv_gate loader eligibility / blk.40 exclusion, and continuous VRAM budget control.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "archi/artifact/gguf_reader.hpp"
#include "archi/core/layout.hpp"
#include "archi/kernels/cpu/expert.hpp"
#include "archi/kernels/ngram.hpp"
#include "archi/kernels/qsa.hpp"
#include "archi/plan/plan.hpp"
#include "weights/model_layout_q4.hpp"
#include "weights/gguf_reader_q4.hpp"
#include "weights/gguf_split_q4.hpp"
#include "memory/native_dense_loader_q4.hpp"
#include "runtime/q4_vram_budget.hpp"
#include "runtime/q4_segment_bounds_q4.hpp"
#include "weights/q4_loader_policy_q4.hpp"
#include "runtime/q4_selective_spirv_q4.hpp"
#include "runtime/b70_startup_policy.hpp"
#include "runtime/mtp_adaptive_q4.hpp"
#include "runtime/cli_options_b70.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}
#define CHECK(x) check((x), #x, __LINE__)

void test_geometry_contracts() {
    const archi::core::ModelGeometry g{};
    CHECK(g.n_embd == 2048);
    CHECK(g.n_layers == 40);
    CHECK(g.qsa_interval == 4);
    CHECK(g.n_qsa_layers() == 10);
    CHECK(g.n_gdn_layers() == 30);
    CHECK(g.hc == 4);
    CHECK(g.hc_lr == 256);
    CHECK(g.hc_dim() == 8192);
    CHECK(g.ssm_state_size == 128);
    CHECK(g.ssm_k_heads == 16);
    CHECK(g.ssm_v_heads == 32);
    CHECK(g.ssm_conv_channels == 8192);
    CHECK(g.ssm_value_dim == 4096);
    CHECK(g.n_head == 16);
    CHECK(g.n_head_kv == 2);
    CHECK(g.head_dim == 256);
    CHECK(g.n_expert == 256);
    CHECK(g.n_ff == 512);

    CHECK(archi::kernels::cpu::H == 2048);
    CHECK(archi::kernels::cpu::FF == 512);
    CHECK(archi::kernels::cpu::NE == 256);
    CHECK(archi::kernels::cpu::BLOB == 884736);

    const archi::kernels::QsaShapes qs = archi::kernels::qsa_real_shapes();
    CHECK(qs.n_head == 16);
    CHECK(qs.n_head_kv == 2);
    CHECK(qs.head_dim == 256);

    const archi::plan::Geometry pd{};
    CHECK(pd.n_layers == 40);
    CHECK(pd.n_qsa_layers == 10);
    CHECK(pd.ssm_v_heads == 32);
    CHECK(pd.ssm_conv_channels == 8192);
    const archi::plan::Costs pc{};
    CHECK(pc.expert_blob == 884736);
}

void test_ple_128d_and_hash() {
    namespace kq4 = archi::kernels::q4;
    CHECK(archi::kernels::NG_N_EMBD == 2048);
    CHECK(archi::kernels::PLE_HEAD_DIM == 128);
    CHECK(archi::kernels::PLE_N_HEADS == 16);
    CHECK(archi::kernels::NG_HC_DIM == 8192);
    CHECK(archi::kernels::PLE_TABLE_ROWS == 160003584ull);
    CHECK(archi::kernels::PLE_ROW_BYTES == 72);

    const auto c = kq4::ple_artifact_consts();
    std::string err;
    CHECK(kq4::ple_consts_validate(c, kq4::PLE_TABLE_ROWS, err));

    // Verify running sum exactness against GGUF audit primary data
    uint64_t sum = 0;
    for (int i = 0; i < kq4::PLE_N_HEADS; ++i) {
        CHECK(c.offset[i] == sum);
        sum += c.vocab[i];
    }
    CHECK(sum == 160003086ull);
    CHECK(kq4::PLE_TABLE_ROWS - sum == 498ull);

    // Verify invalid offset is rejected
    auto bad = c;
    bad.offset[11] = 100001659ull;
    CHECK(!kq4::ple_consts_validate(bad, kq4::PLE_TABLE_ROWS, err));

    // Verify n-gram hash bounds & EOS propagation
    const int32_t toks[3] = {100, 200, 300};
    const int32_t prev[6] = {-1, -1, -1, 100, 100, 200};
    uint32_t rows[3 * 16] = {};
    kq4::ngram_rows(toks, prev, 3, c, rows);
    for (int t = 0; t < 3; ++t) {
        for (int h = 0; h < 16; ++h) {
            const uint32_t r = rows[t * 16 + h];
            CHECK(r >= c.offset[h] && r < c.offset[h] + c.vocab[h]);
        }
    }

    // Verify 72-byte IQ4_NL row dequantizes 128 values
    uint8_t raw[72] = {};
    for (int b = 0; b < 4; ++b) {
        raw[b * 18 + 0] = 0x00;
        raw[b * 18 + 1] = 0x3C;  // fp16 1.0
        for (int j = 0; j < 16; ++j) raw[b * 18 + 2 + j] = 0x88;  // code 8 -> +1
    }
    float out[128] = {};
    kq4::iq4nl_dequant_row(raw, out);
    for (int i = 0; i < 128; ++i) {
        CHECK(std::fabs(out[i] - 1.0f) < 1e-5f);
    }
}

void test_gguf_guard_and_dense_loader_q4() {
    // q4_body_layers_ok
    CHECK(archi::weights::q4_body_layers_ok(41, 1, 40, 1));
    CHECK(archi::weights::q4_body_layers_ok(40, 0, 40, 1));
    CHECK(!archi::weights::q4_body_layers_ok(41, 0, 40, 1));
    CHECK(!archi::weights::q4_body_layers_ok(48, 0, 40, 1));

    // Native dense loader Q4 eligibility & blk.40 exclusion
    namespace dl = archi_own::dense_loader_q4;
    CHECK(dl::eligible_dense_tensor("blk.0.attn_qkv_gate.weight", 13, false));
    CHECK(dl::eligible_dense_tensor("blk.39.attn_q.weight", 8, false));
    CHECK(!dl::eligible_dense_tensor("blk.40.attn_q.weight", 8, false));
    CHECK(!dl::eligible_dense_tensor("blk.40.attn_qkv_gate.weight", 13, false));
    CHECK(dl::in_layer_range("blk.0.attn_qkv_gate.weight", -1, -1));
    CHECK(dl::in_layer_range("blk.39.attn_output.weight", -1, -1));
    CHECK(!dl::in_layer_range("blk.40.attn_output.weight", -1, -1));
}

void test_vram_budget_control() {
    namespace vb = archi_own::q4_vram;
    // Precedence: CLI > env > 0
    CHECK(vb::resolve_vram_budget_mib(9728, "12288") == 9728);
    CHECK(vb::resolve_vram_budget_mib(0, "9728") == 9728);
    CHECK(vb::resolve_vram_budget_mib(0, nullptr) == 0);
    CHECK(vb::resolve_vram_budget_mib(0, "") == 0);
    CHECK(vb::resolve_vram_budget_mib(-10, "-5") == 0);
    CHECK(vb::resolve_vram_budget_mib(0, "abc") == 0);

    // Simulate 32 GiB B70 capped to 9.5 GiB (9728 MiB) B570 budget after 4.5 GiB fixed footprint
    const uint64_t GiB = 1ull << 30;
    const uint64_t MiB = 1ull << 20;
    const uint64_t start_free = 31ull * GiB;
    const uint64_t fixed_used = 4608ull * MiB;  // 4.5 GiB
    const uint64_t cur_free = start_free - fixed_used;

    const auto r_unbounded = vb::apply_vram_budget(start_free, cur_free, 0);
    CHECK(!r_unbounded.clamped);
    CHECK(r_unbounded.effective_free_bytes == cur_free);
    CHECK(r_unbounded.fixed_used_bytes == fixed_used);

    const auto r_b570 = vb::apply_vram_budget(start_free, cur_free, 9728);
    CHECK(r_b570.clamped);
    CHECK(r_b570.fixed_used_bytes == fixed_used);
    CHECK(r_b570.effective_free_bytes == (9728ull - 4608ull) * MiB);
    CHECK(vb::is_low_vram_band(9728));
    CHECK(vb::is_low_vram_band(12288));
    CHECK(!vb::is_low_vram_band(16384));

    // Over-budget fixed footprint clamps cleanly to 0 without underflow
    const auto r_over = vb::apply_vram_budget(start_free, cur_free, 4096);
    CHECK(r_over.clamped);
    CHECK(r_over.effective_free_bytes == 0);

    // Budget larger than actual GPU free VRAM never invents VRAM
    const auto r_small_gpu = vb::apply_vram_budget(8ull * GiB, 4ull * GiB, 24576);
    CHECK(!r_small_gpu.clamped);
    CHECK(r_small_gpu.effective_free_bytes == 4ull * GiB);
}

void test_model_layout_q4_check_all() {
    namespace ml = archi_own::model_layout_q4;
    struct FakeRef {
        int64_t ne0 = 0, ne1 = 0, elements = 0;
        int kind = 0;
        uint64_t bytes = 0;
    };
    struct FakeTable {
        std::unordered_map<std::string, FakeRef> m;
        const FakeRef* find(const std::string& s) const {
            auto it = m.find(s);
            return it == m.end() ? nullptr : &it->second;
        }
        void add2(int64_t l, const char* suf, int64_t n0, int64_t n1) {
            m[ml::tensor_name(l, suf)] = FakeRef{n0, n1, n0 * n1, 0, (uint64_t) (n0 * n1 * 2)};
        }
        void add1(int64_t l, const char* suf, int64_t elems, int kind) {
            m[ml::tensor_name(l, suf)] = FakeRef{elems, 0, elems, kind, (uint64_t) elems * (kind == 1 ? 2u : 4u)};
        }
    };

    const ml::Geometry g{};
    const ml::KindCodes k{2, 1};
    FakeTable t;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        t.add2(l, "hc_attn_down.weight", 8192, 256);
        t.add2(l, "hc_attn_up.weight", 256, 8192);
        t.add2(l, "hc_attn_inject.weight", 8192, 4);
        t.add2(l, "hc_ffn_down.weight", 8192, 256);
        t.add2(l, "hc_ffn_up.weight", 256, 8192);
        t.add2(l, "hc_ffn_inject.weight", 8192, 4);
        t.add2(l, "ffn_gate_inp.weight", 2048, 256);
        t.add2(l, "ffn_gate_shexp.weight", 2048, 512);
        t.add2(l, "ffn_up_shexp.weight", 2048, 512);
        t.add2(l, "ffn_down_shexp.weight", 512, 2048);
        t.add1(l, "hc_attn_norm.weight", 8192, 2);
        t.add1(l, "hc_ffn_norm.weight", 8192, 2);
        t.add1(l, "ffn_gate_inp_shexp.weight", 2048, 1);
        if (ml::is_qsa_layer(g, l)) {
            t.add2(l, "attn_q.weight", 2048, 8192);
            t.add2(l, "attn_k.weight", 2048, 512);
            t.add2(l, "attn_v.weight", 2048, 512);
            t.add2(l, "attn_output.weight", 4096, 2048);
            t.add2(l, "indexer.q_proj.weight", 2048, 512);
            t.add2(l, "indexer.k_proj.weight", 2048, 128);
            t.add1(l, "attn_q_norm.weight", 256, 2);
            t.add1(l, "attn_k_norm.weight", 256, 2);
            t.add1(l, "indexer.q_norm.weight", 128, 2);
            t.add1(l, "indexer.k_norm.weight", 128, 2);
        } else {
            t.add2(l, "attn_qkv.weight", 2048, 8192);
            t.add2(l, "attn_gate.weight", 2048, 4096);
            t.add2(l, "ssm_out.weight", 4096, 2048);
            t.add2(l, "ssm_conv1d.weight", 4, 8192);
            t.add2(l, "ssm_alpha.weight", 2048, 32);
            t.add2(l, "ssm_beta.weight", 2048, 32);
            t.add1(l, "ssm_a", 32, 2);
            t.add1(l, "ssm_dt.bias", 32, 2);
            t.add1(l, "ssm_norm.weight", 128, 2);
        }
    }
    std::string err;
    CHECK(ml::check_all(t, g, k, err));
    if (!err.empty()) std::fprintf(stderr, "model_layout_q4 err: %s\n", err.c_str());
}

// ---- Wave 3b-3 Step 1-b: gguf_split_q4.hpp (resolve_q4_native_shards) on minimal GGUF v3 files in a temp directory
void put_u32(std::string& b, uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); }
void put_u64(std::string& b, uint64_t v) { b.append(reinterpret_cast<const char*>(&v), 8); }
void put_str(std::string& b, const std::string& s) { put_u64(b, s.size()); b += s; }

// A valid GGUF v3 file: optional architecture / block_count / nextn metadata, one F32[1] tensor per name, 64 data bytes.
void write_min_gguf(const std::filesystem::path& p, const std::string& arch, int block_count, int nextn,
                    const std::vector<std::string>& tensors, uint32_t split_count = 0, uint32_t split_no = 0) {
    std::string kv;
    uint64_t n_kv = 0;
    auto kv_str = [&](const char* k, const std::string& v) { put_str(kv, k); put_u32(kv, 8); put_str(kv, v); ++n_kv; };
    auto kv_u32 = [&](const char* k, uint32_t v) { put_str(kv, k); put_u32(kv, 4); put_u32(kv, v); ++n_kv; };
    if (!arch.empty()) kv_str("general.architecture", arch);
    if (block_count > 0) kv_u32("qwen4exp.block_count", static_cast<uint32_t>(block_count));
    if (nextn > 0) kv_u32("qwen4exp.nextn_predict_layers", static_cast<uint32_t>(nextn));
    if (split_count > 0) {
        kv_u32("split.count", split_count);
        kv_u32("split.no", split_no);
    }
    std::string h;
    put_u32(h, 0x46554747u);
    put_u32(h, 3);
    put_u64(h, tensors.size());
    put_u64(h, n_kv);
    h += kv;
    for (const auto& t : tensors) {
        put_str(h, t);
        put_u32(h, 1);   // n_dims
        put_u64(h, 1);   // shape[0]
        put_u32(h, 0);   // F32
        put_u64(h, 0);   // offset
    }
    h.resize((h.size() + 31) / 32 * 32 + 64, '\0');   // alignment 32, then a data section
    std::ofstream(p, std::ios::binary).write(h.data(), static_cast<std::streamsize>(h.size()));
}

// A whole Q4 body in one file: block_count 41 / nextn 1, blk.0..39 experts (minus `omit`), the MTP blk.40, the globals.
void write_q4_body_shard(const std::filesystem::path& p, const std::string& omit) {
    std::vector<std::string> t = {"token_embd.weight", "output_hc_norm.weight", "output.weight"};
    for (int l = 0; l < 40; ++l)
        for (const char* s : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
            const std::string n = "blk." + std::to_string(l) + "." + s;
            if (n != omit) t.push_back(n);
        }
    t.push_back("blk.40.ffn_down_exps.weight");
    write_min_gguf(p, "qwen4exp", 41, 1, t, 2, 0);
}

void test_gguf_split_q4_resolve() {
    namespace fs = std::filesystem;
    namespace qw = archi::q4_weights;
    const fs::path dir = fs::temp_directory_path() / ("archi_q4_split_test_" + std::to_string(std::time(nullptr)));
    fs::create_directories(dir);
    auto P = [&](const char* n) { return (dir / n).string(); };

    const std::string ple1 = P("ple1.gguf"), ple2 = P("ple2.gguf");
    write_min_gguf(ple1, "", 0, 0, {"per_layer_token_embd.weight"});
    write_min_gguf(ple2, "", 0, 0, {"per_layer_token_embd.weight", "token_embd.weight"});

    std::vector<std::string> shards;
    bool standalone = false, skipped = true;
    int body = 0;
    std::string err;

    // 1) intact 2-shard model: both shards, nothing skipped (PLE argument irrelevant)
    write_min_gguf(dir / "foo-00001-of-00002.gguf", "qwen4exp", 41, 1, {"token_embd.weight"});
    write_min_gguf(dir / "foo-00002-of-00002.gguf", "", 0, 0, {"per_layer_token_embd.weight"});
    CHECK(qw::resolve_q4_native_shards(P("foo-00001-of-00002.gguf"), "", false, shards, standalone, skipped, body, err));
    CHECK(shards.size() == 2 && !skipped);

    // 2) shard 2 missing + standalone PLE + complete shard 1: waived
    write_q4_body_shard(dir / "bar-00001-of-00002.gguf", "");
    const std::string bar = P("bar-00001-of-00002.gguf");
    shards.clear(); skipped = false; body = 0; err.clear();
    CHECK(qw::resolve_q4_native_shards(bar, ple1, false, shards, standalone, skipped, body, err));
    CHECK(shards.size() == 1 && shards[0] == bar);
    CHECK(skipped && standalone && body == 40);

    // 3) same, --ple-gguf empty: the missing-shard error stays
    shards.clear(); err.clear();
    CHECK(!qw::resolve_q4_native_shards(bar, "", false, shards, standalone, skipped, body, err));
    CHECK(!skipped && !err.empty() && err.find("missing model shard") != std::string::npos);

    // 4) same, --no-ple: refused
    err.clear();
    CHECK(!qw::resolve_q4_native_shards(bar, ple1, true, shards, standalone, skipped, body, err));
    CHECK(!skipped && !err.empty());

    // 5) standalone PLE, but blk.39.ffn_down_exps.weight is missing: refused (and the reason names it)
    write_q4_body_shard(dir / "baz-00001-of-00002.gguf", "blk.39.ffn_down_exps.weight");
    err.clear();
    CHECK(!qw::resolve_q4_native_shards(P("baz-00001-of-00002.gguf"), ple1, false, shards, standalone, skipped, body, err));
    CHECK(!skipped && !err.empty());
    std::string reason;
    CHECK(!qw::has_complete_q4_body_layers(P("baz-00001-of-00002.gguf"), &body, &reason));
    CHECK(reason == "missing blk.39.ffn_down_exps.weight");

    // 6) the PLE file holds two tensors: not standalone, refused
    err.clear();
    CHECK(!qw::resolve_q4_native_shards(bar, ple2, false, shards, standalone, skipped, body, err));
    CHECK(!standalone && !skipped && !err.empty());

    // 7) archi::GgufModel::open() rejects missing shard 2 unless explicitly authorized for that exact path
    archi::allow_standalone_body_shard("");
    bool threw_unauth = false;
    try {
        (void) archi::GgufModel::open(bar);
    } catch (const std::exception&) {
        threw_unauth = true;
    }
    CHECK(threw_unauth);
    archi::allow_standalone_body_shard(bar);
    {
        const archi::GgufModel m = archi::GgufModel::open(bar);
        size_t at = 99;
        CHECK(m.size() == 1 && m.find("token_embd.weight", &at) != nullptr && at == 0);
    }
    bool threw_other = false;
    try {
        (void) archi::GgufModel::open(P("baz-00001-of-00002.gguf"));
    } catch (const std::exception&) {
        threw_other = true;
    }
    CHECK(threw_other);
    archi::allow_standalone_body_shard("");

    std::error_code ec;
    fs::remove_all(dir, ec);
}

void test_wave5a_segments_loader_and_arc_b_presets() {
    namespace q4s = archi_own::q4_segments;
    namespace q4l = archi::q4_loader;
    namespace qv = archi_own::q4_vram;
    // Segment layout for Wave 5b 4-subgraph Looped execution
    CHECK(q4s::kDefaultQ4Segments.valid());
    CHECK(q4s::kDefaultQ4Segments.prelude.contains(0) && q4s::kDefaultQ4Segments.prelude.contains(11) &&
          !q4s::kDefaultQ4Segments.prelude.contains(12));
    CHECK(q4s::kDefaultQ4Segments.core.contains(12) && q4s::kDefaultQ4Segments.core.contains(27));
    CHECK(q4s::kDefaultQ4Segments.coda.contains(28) && q4s::kDefaultQ4Segments.coda.contains(39));
    CHECK(q4s::valid_layer_window(40, 0, 40) && q4s::valid_layer_window(40, 12, 28) && !q4s::valid_layer_window(40, 28, 12));

    // Unified Q4 GGUF / PLE loader policy
    CHECK(q4l::is_standalone_ple_arch("strata-ple") && q4l::is_standalone_ple_arch("architec-ple") &&
          !q4l::is_standalone_ple_arch("qwen4exp"));
    CHECK(q4l::is_embedded_mtp_tensor("blk.40.attn_q.weight") && !q4l::is_embedded_mtp_tensor("blk.39.attn_q.weight"));
    CHECK(q4l::is_body_layer(0) && q4l::is_body_layer(39) && !q4l::is_body_layer(40));
    CHECK(q4l::allows_standalone_ple_waiver(true, true, true) && !q4l::allows_standalone_ple_waiver(false, true, true));

    // Intel Arc B / Arc Pro B virtual preset matrix (10 / 12 / 16 / 24 / 32 GB x 32 / 64 GB RAM)
    const auto p10 = qv::recommend_arc_b_preset(10240, 32);
    CHECK(p10.band == qv::ArcBGpuBand::B570_10GB && p10.recommended_vram_budget_mib == 9728 &&
          p10.recommended_batch_slots == 0 && p10.recommend_mtp && std::string(p10.recommended_model) == "qwen4-35b-a3b");
    const auto p12 = qv::recommend_arc_b_preset(12288, 32);
    CHECK(p12.band == qv::ArcBGpuBand::B580_12GB && p12.recommended_vram_budget_mib == 11520);
    const auto p16 = qv::recommend_arc_b_preset(16384, 32);
    CHECK(p16.band == qv::ArcBGpuBand::ProB50_16GB && p16.recommended_vram_budget_mib == 15360);
    const auto p24 = qv::recommend_arc_b_preset(24576, 64);
    CHECK(p24.band == qv::ArcBGpuBand::ProB60_24GB && p24.recommended_vram_budget_mib == 23552);
    const auto p32_64 = qv::recommend_arc_b_preset(32558, 64);
    CHECK(p32_64.band == qv::ArcBGpuBand::ProB65_B70_32GB && p32_64.recommended_vram_budget_mib == 0 &&
          p32_64.recommended_batch_slots == 4 && std::string(p32_64.recommended_model) == "ud-iq4-xs");
    const auto p32_32 = qv::recommend_arc_b_preset(32558, 32);
    CHECK(p32_32.band == qv::ArcBGpuBand::ProB65_B70_32GB && p32_32.recommended_max_context == 131072 &&
          std::string(p32_32.recommended_model) == "gyro-m");
}


void test_wave65_step_d_selective_spirv() {
    namespace qsel = archi_own::q4_selective_spirv;
    namespace b70s = archi_own::b70_startup;

    CHECK(qsel::selective_spirv_enabled(nullptr));
    CHECK(qsel::selective_spirv_enabled(""));
    CHECK(qsel::selective_spirv_enabled("1"));
    CHECK(!qsel::selective_spirv_enabled("0"));
    CHECK(!qsel::selective_spirv_enabled("off"));
    CHECK(!qsel::selective_spirv_enabled("FALSE"));

    qsel::SelectiveSpirvConfig iq4;
    iq4.configured = true;
    iq4.native_pack = true;
    iq4.kv_int8 = true;
    iq4.uma_xe2_lnl = true;
    iq4.record_gguf_tensor("blk.0.attn_norm.weight", 0, 2048, 1);
    iq4.record_gguf_tensor("blk.0.attn_qkv_gate.weight", 8, 2048, 2);
    iq4.record_gguf_tensor("blk.0.ssm_out.weight", 14, 2048, 2);
    iq4.record_gguf_tensor("output.weight", 13, 2048, 2);
    iq4.record_gguf_tensor("per_layer_token_embd.weight", 20, 5120, 2);
    iq4.record_expert_fmt(23, 12, -1, 0);

    CHECK(iq4.use_q8_0_rows && !iq4.use_mmvq_extra_q8_0);
    CHECK(iq4.use_q6k_rows && !iq4.use_mmvq_extra_q6k);
    CHECK(!iq4.has_matrix_iq4_nl);

    CHECK(qsel::should_preload_kernel("_ZTSZZN3own8mmvq_b7021launch_kernel_pair_dcINS0_5FmtQ6ENS0_6FmtQ5KELi5ELi1ELi2EEEv", iq4));
    CHECK(qsel::should_preload_kernel("_ZTSZZN3own8mmvq_b7021launch_kernel_pair_dcINS0_6FmtQ4KENS0_8FmtIQ4XSELi4ELi1ELi2EEEv", iq4));
    CHECK(qsel::should_preload_kernel("_ZTSN3own10iq_mmq_b706detail13GroupedKernelILi23ELi32ELi256ELb1ELb1ELb1EEE", iq4));
    CHECK(qsel::should_preload_kernel("_ZTSN3own10iq_mmq_b706detail13GroupedKernelILi12ELi32ELi256ELb1ELb1ELb1EEE", iq4));
    CHECK(qsel::should_preload_kernel("_ZTSN3own10iq_mmq_b706detail13GroupedKernelILi1481834497ELi64ELi256EEE", iq4));
    CHECK(qsel::should_preload_kernel("_ZTSN3own10iq_mmq_b706detail13GroupedKernelILi1481834498ELi64ELi256EEE", iq4));
    CHECK(qsel::should_preload_kernel("_ZTSZN3own21iq_expert_default_b7016launch_native_guILi23ELi16EEEN4sycl3_V15eventE", iq4));
    CHECK(qsel::should_preload_kernel("_ZTSZN3own21iq_expert_default_b7018launch_native_downILi12ELi8EEEN4sycl3_V15eventE", iq4));
    CHECK(qsel::should_preload_kernel("_ZTSZN3own13kv_gather_b7021kv_gather_q8_step_b70ERN4sycl3_V15queueE", iq4));
    CHECK(qsel::should_preload_kernel("_ZTSZZN3own12qsa_core_b7015qsa_attend_stepERN4sycl3_V15queueE", iq4));
    CHECK(qsel::should_preload_kernel("_ZTSZN3own17dequant_dense_b706detail14dequant_kernelILi1481834497EfEE", iq4));

    CHECK(!qsel::should_preload_kernel("_ZTSZN3own14mmvq_extra_b706detail10launch_rowINS1_9Q3KTraitsELi6ELi8EEE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSZZN3own14mmvq_extra_b706detail13launch_kernelINS1_9Q2KTraitsELi3ELi4ELi1EEE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSZZN3own14mmvq_extra_b706detail13launch_kernelINS1_9Q6KTraitsELi3ELi4ELi1EEE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSZN3own14mmvq_extra_b706detail10launch_rowINS1_11SmallTraitsINS1_10IQ4NLBlockELi4EEELi2ELi8EEE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSN3own10iq_mmq_b706detail13GroupedKernelILi18ELi32ELi256ELb1ELb1ELb1EEE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSZN3own11iq_mmvq_b7013launch_mmvq_nILi145ELi1EEEN4sycl3_V15eventE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSN3own2pf6detail8KernelG0INS1_5IQ4XSENS1_3Q20ELi0ELi0EEE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSZZN9archi_own3exq14gate_up_launchILi23EEEN4sycl3_V15eventE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSZZN3own12hadamard_b7020launch_hadamard_rowsIN4sycl3_V16detail9half_impl4halfEEE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSZZN3own15loop_bridge_b7012gdn_out_normILb1EEEN4sycl3_V15eventE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSZZN3own8cvec_b7015apply_2048_sg32ERN4sycl3_V15queueE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSZZN3own10s_gemv_b706detail15launch_q8_splitILi4ELb0EEEN4sycl3_V15eventE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSZN3own13kv_gather_b7021kv_gather_q4_step_b70ERN4sycl3_V15queueE", iq4));
    CHECK(!qsel::should_preload_kernel("_ZTSN3own16iq_mmq_probe_b7016IntelLayoutCheckILi1ELb1ELi16EEE", iq4));

    qsel::SelectiveSpirvConfig floop = iq4;
    floop.loop_active = true;
    floop.cvec_active = true;
    floop.kv_q4 = true;
    floop.hadamard_active = true;
    floop.record_gguf_tensor("custom_odd.weight", 14, 128, 2);
    CHECK(qsel::should_preload_kernel("_ZTSZZN3own15loop_bridge_b7012gdn_out_normILb1EEEN4sycl3_V15eventE", floop));
    CHECK(qsel::should_preload_kernel("_ZTSZZN3own8cvec_b7015apply_2048_sg32ERN4sycl3_V15queueE", floop));
    CHECK(qsel::should_preload_kernel("_ZTSZN3own13kv_gather_b7021kv_gather_q4_step_b70ERN4sycl3_V15queueE", floop));
    CHECK(qsel::should_preload_kernel("_ZTSZZN3own12hadamard_b7020launch_hadamard_rowsIN4sycl3_V16detail9half_impl4halfEEE", floop));
    CHECK(qsel::should_preload_kernel("_ZTSZZN3own14mmvq_extra_b706detail13launch_kernelINS1_9Q6KTraitsELi3ELi4ELi1EEE", floop));

    CHECK(b70s::is_arc_xe2_lnl_igpu("Intel(R) Arc(TM) 140V GPU (16GB)"));
    CHECK(!b70s::is_arc_xe2_lnl_igpu("Intel(R) Arc(TM) Pro B70 Graphics"));
    CHECK(b70s::mmq_int8_rows_below_policy("Intel(R) Arc(TM) 140V GPU (16GB)", 23, 12, 2048, 512, false) == 362);
    const auto hc_lnl = b70s::hc_q8_policy("Intel(R) Arc(TM) 140V GPU (16GB)", false, false);
    CHECK(hc_lnl.has_value() && hc_lnl->use_q8 && !hc_lnl->fuse_q8_1);
    const auto hc_b70 = b70s::hc_q8_policy("Intel(R) Arc(TM) Pro B70 Graphics", false, false);
    CHECK(hc_b70.has_value() && hc_b70->use_q8 && hc_b70->fuse_q8_1);
}

void test_wave65_step_c_evict_adaptive_window() {
    namespace ma = archi_own::mtp_adaptive_q4;

    // 1. CLI & Kill-Switch precedence + B70 / MTP-OFF isolation
    std::string canon;
    CHECK(ma::parse_mtp_adaptive_window_cli("auto", canon) && canon == "auto");
    CHECK(ma::parse_mtp_adaptive_window_cli("ON", canon) && canon == "on");
    CHECK(ma::parse_mtp_adaptive_window_cli("off", canon) && canon == "off");
    CHECK(ma::parse_mtp_adaptive_window_cli("b70", canon) && canon == "b70");
    CHECK(!ma::parse_mtp_adaptive_window_cli("bogus", canon));

    CHECK(ma::resolve_mtp_adaptive_window_active("auto", nullptr, /*uma=*/true, /*mtp=*/true, /*minp=*/false));
    CHECK(!ma::resolve_mtp_adaptive_window_active("auto", nullptr, /*uma=*/false, /*mtp=*/true, /*minp=*/false));
    CHECK(ma::resolve_mtp_adaptive_window_active("b70", nullptr, /*uma=*/false, /*mtp=*/true, /*minp=*/false));
    CHECK(!ma::resolve_mtp_adaptive_window_active("b70", "0", /*uma=*/false, /*mtp=*/true, /*minp=*/false));
    CHECK(!ma::resolve_mtp_adaptive_window_active("auto", nullptr, /*uma=*/true, /*mtp=*/false, /*minp=*/false));
    CHECK(!ma::resolve_mtp_adaptive_window_active("auto", nullptr, /*uma=*/true, /*mtp=*/true, /*minp=*/true));

    {
        const auto bcfg = ma::resolve_evict_window_config("b70", nullptr, /*uma=*/false);
        CHECK(bcfg.tau_w2 == 0.0 && bcfg.tau_verify_3 == 0.0 && bcfg.tau_verify_4 == 0.0);
        CHECK(bcfg.tau_draft_1 > 0.10 && bcfg.tau_draft_1 <= 0.25);
        ma::EvictAdaptiveWindowController bctl(bcfg);
        const float p_med[3] = {0.45f, 0.45f, 0.45f};
        CHECK(bctl.should_extend_draft(1, p_med, 3));
        CHECK(bctl.should_extend_draft(2, p_med, 3));
        CHECK(bctl.select_verify_window(3, p_med, 4) == 4);
        const float p_low[3] = {0.30f, 0.30f, 0.30f};
        CHECK(bctl.should_extend_draft(1, p_low, 3));
        CHECK(!bctl.should_extend_draft(2, p_low, 3));   // 0.30*0.30 = 0.09 < 0.15 early break
        CHECK(bctl.select_verify_window(2, p_low, 4) == 3);   // never discards already-drafted tokens
    }

    CHECK(!ma::resolve_mtp_adaptive_window_active("auto", "0", /*uma=*/true, /*mtp=*/true, /*minp=*/false));
    CHECK(!ma::resolve_mtp_adaptive_window_active("on", "0", /*uma=*/true, /*mtp=*/true, /*minp=*/false));
    CHECK(!ma::resolve_mtp_adaptive_window_active("off", nullptr, /*uma=*/true, /*mtp=*/true, /*minp=*/false));
    CHECK(ma::resolve_mtp_adaptive_window_active("on", nullptr, /*uma=*/false, /*mtp=*/true, /*minp=*/false));

    {
        archi_own::cli::Options opts;
        const char* argv_ok[] = {"architec", "--mtp-adaptive-window", "off"};
        bool have_tok = false, have_stride = false;
        const auto pr = archi_own::cli::parse_cli_args(3, argv_ok, opts, have_tok, have_stride);
        CHECK(pr.status == archi_own::cli::ParseResult::Status::ok && opts.mtp_adaptive_window == "off");

        const char* argv_bad[] = {"architec", "--mtp-adaptive-window", "invalid_mode"};
        const auto pr_bad = archi_own::cli::parse_cli_args(3, argv_bad, opts, have_tok, have_stride);
        CHECK(pr_bad.status == archi_own::cli::ParseResult::Status::error && pr_bad.exit_code != 0);
    }

    // 2. EVICT cumulative survival early stop & post-draft MoE Verify window trim (`W in {2, 3, 4}`)
    ma::EvictAdaptiveWindowController ctl;

    const float p_hi[3] = {0.92f, 0.88f, 0.85f};
    CHECK(ctl.should_extend_draft(1, p_hi, 3));
    CHECK(ctl.should_extend_draft(2, p_hi, 3));
    CHECK(!ctl.should_extend_draft(3, p_hi, 3));
    CHECK(ctl.select_verify_window(3, p_hi, 4) == 4);

    const float p_mid[3] = {0.65f, 0.62f, 0.0f};
    CHECK(ctl.should_extend_draft(1, p_mid, 3));
    CHECK(!ctl.should_extend_draft(2, p_mid, 3));
    CHECK(ctl.select_verify_window(2, p_mid, 4) == 3);

    const float p_w2[3] = {0.34f, 0.0f, 0.0f};
    CHECK(!ctl.should_extend_draft(1, p_w2, 3));
    CHECK(ctl.select_verify_window(1, p_w2, 4) == 2);

    const float p_tail_drop[3] = {0.85f, 0.80f, 0.25f};
    CHECK(ctl.should_extend_draft(2, p_tail_drop, 3));
    CHECK(ctl.select_verify_window(3, p_tail_drop, 4) == 3);
    CHECK(ctl.trimmed_count() >= 1);

    const float p_low[1] = {0.08f};
    CHECK(ctl.select_verify_window(1, p_low, 4) == 1);

    // 3. Unique active MoE expert counter & online probability calibration
    const int32_t routed[16] = {10, 20, 30, 40, 10, 20, 50, 60, 10, 30, 70, 80, -1, 20, 40, 90};
    CHECK(ma::count_unique_routed_experts(routed, 2, 8) == 9);

    const double g0 = ctl.calib_gamma();
    for (int i = 0; i < 15; ++i) {
        const float overconf[2] = {0.95f, 0.95f};
        ctl.observe_round(overconf, 3, /*accepted=*/0, /*unique_experts_sample=*/22, 8);
    }
    CHECK(ctl.calib_gamma() < g0);
    CHECK(ctl.moe_scatter_ema() > 1.0);
}

}  // namespace

int main() {
    test_gguf_split_q4_resolve();
    test_geometry_contracts();
    test_ple_128d_and_hash();
    test_gguf_guard_and_dense_loader_q4();
    test_vram_budget_control();
    test_model_layout_q4_check_all();
    test_wave5a_segments_loader_and_arc_b_presets();
    test_wave65_step_d_selective_spirv();
    test_wave65_step_c_evict_adaptive_window();
    std::printf("archi_q4_core_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
