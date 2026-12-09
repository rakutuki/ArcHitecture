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
#include <string>
#include <unordered_map>
#include <vector>

#include "archi/core/layout.hpp"
#include "archi/kernels/cpu/expert.hpp"
#include "archi/kernels/ngram.hpp"
#include "archi/kernels/qsa.hpp"
#include "archi/plan/plan.hpp"
#include "weights/model_layout_q4.hpp"
#include "weights/gguf_reader_q4.hpp"
#include "memory/native_dense_loader_q4.hpp"
#include "runtime/q4_vram_budget.hpp"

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

}  // namespace

int main() {
    test_geometry_contracts();
    test_ple_128d_and_hash();
    test_gguf_guard_and_dense_loader_q4();
    test_vram_budget_control();
    test_model_layout_q4_check_all();
    std::printf("archi_q4_core_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
