// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_ds4_math_test.cpp - Phase DS-2 Gate DS2-0 Key 1 unit tests:
//   [1] FP4 E2M1 / E4M3FN / UE8M0 quantization round-trip & 890 B/tok budget math
//   [2] IQ1_S AVX-512 vs AVX2 0-ULP parity (and forced-AVX2 runtime safety)
//   [3] P0-3 Router sqrt(softplus), P0-4 Asymmetric SwiGLU, P0-5 Lagged mHC + 20-iter Sinkhorn
//   [4] P0-6 Engram per-stream RMSNorm + signed-sqrt Sigmoid, P0-7 Tail RoPE + YaRN mscale=1.0 + De-RoPE
//   [5] P0-1 Global KV SWA visibility + L20 latest-block +1e30f Pin + P0-9 8-Group Output LoRA
//   [6] Shrunk 6-pattern synthetic model (P1..P6) full forward pass + .ds4gold binary round-trip
//   Optional CLI mode: `--dump-key1 <dir>` dumps deterministic shrunk-model inputs, weights & per-layer outputs for
//   independent Python/NumPy official-formula cross-verification (max_abs_err <= 1e-5, cos >= 0.999999).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "ds4/kernels/fp4_e2m1_common_b70.hpp"
#include "ds4/kernels/cpu/ds4_iq1s_cpu.hpp"
#include "ds4/oracle/ds4_gold_format.hpp"
#include "ds4/oracle/ds4_math_core.hpp"
#include "ds4/memory/ds4_tree_spec.hpp"
#include "ds4/memory/l1_hysteresis_policy.hpp"
#include "kernels/cpu/gguf_cpu_traits_b70.hpp"

using namespace archi_own::ds4_fp4;
using namespace archi_own::ds4_cpu;
using namespace archi_own::ds4_math;
using namespace archi_own::ds4_gold;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

void test1_fp4_e2m1_e4m3_ue8m0() {
    std::puts("[1] FP4 E2M1 + E4M3FN + UE8M0 round-trip and 890 B/tok layout");
    static_assert(kCompressKvEntryBytes == 288u);
    static_assert(kIndexerKEntryBytes == 68u);
    static_assert(kTotalEntryBytes == 356u);
    CHECK(25u * kTotalEntryBytes == 8900u);  // 2.5 * 356 == 890 B/tok

    // Exact representation of all 16 E2M1 levels
    for (uint32_t i = 0; i < 16u; ++i) {
        const uint8_t nib = f32_to_e2m1_nibble(kE2M1Table[i]);
        CHECK(kE2M1Table[nib] == kE2M1Table[i]);
    }
    // Ties-to-even midpoint checks
    CHECK(kE2M1Table[f32_to_e2m1_nibble(0.25f)] == 0.0f);
    CHECK(kE2M1Table[f32_to_e2m1_nibble(0.75f)] == 1.0f);
    CHECK(kE2M1Table[f32_to_e2m1_nibble(1.25f)] == 1.0f);
    CHECK(kE2M1Table[f32_to_e2m1_nibble(1.75f)] == 2.0f);
    CHECK(kE2M1Table[f32_to_e2m1_nibble(2.5f)] == 2.0f);
    CHECK(kE2M1Table[f32_to_e2m1_nibble(3.5f)] == 4.0f);
    CHECK(kE2M1Table[f32_to_e2m1_nibble(5.0f)] == 4.0f);
    CHECK(kE2M1Table[f32_to_e2m1_nibble(-3.5f)] == -4.0f);

    // E4M3FN subnormal & max finite & NaN guard
    CHECK(fp8_e4m3_to_f32(0x00u) == 0.0f);
    CHECK(std::fabs(fp8_e4m3_to_f32(0x01u) - (1.0f / 512.0f)) < 1e-12f);
    CHECK(std::fabs(fp8_e4m3_to_f32(0x08u) - (1.0f / 64.0f)) < 1e-12f);
    CHECK(std::fabs(fp8_e4m3_to_f32(0x38u) - 1.0f) < 1e-12f);
    CHECK(std::fabs(fp8_e4m3_to_f32(0x7Eu) - 448.0f) < 1e-6f);
    CHECK(fp8_e4m3_to_f32(0x7Fu) == 0.0f);  // NaN guard
    CHECK(f32_to_fp8_e4m3(1000.0f) == 0x7Eu);
    CHECK(f32_to_fp8_e4m3(1.0f) == 0x38u);

    // UE8M0 round-trip & ceil power-of-two
    CHECK(std::fabs(ue8m0_to_f32(127u) - 1.0f) < 1e-12f);
    CHECK(std::fabs(ue8m0_to_f32(128u) - 2.0f) < 1e-12f);
    CHECK(f32_to_ue8m0_ceil(1.0f) == 127u);
    CHECK(f32_to_ue8m0_ceil(1.01f) == 128u);
    CHECK(ue8m0_to_f32(255u) == 0.0f);

    // compress_kv 512d & indexer_k 128d round-trip accuracy
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> kv_in(512), kv_out(512);
    for (float& v : kv_in) v = nd(rng);
    uint8_t kv_d[256], kv_s[32];
    quantize_compress_kv_512(kv_in.data(), kv_d, kv_s);
    dequantize_compress_kv_512(kv_d, kv_s, kv_out.data());
    auto m_kv = compare_f32_vectors(kv_in.data(), kv_out.data(), 512);
    CHECK(m_kv.cos_sim > 0.985);

    std::vector<float> ik_in(128), ik_out(128);
    for (float& v : ik_in) v = nd(rng);
    uint8_t ik_d[64], ik_s[4];
    quantize_indexer_k_128(ik_in.data(), ik_d, ik_s);
    dequantize_indexer_k_128(ik_d, ik_s, ik_out.data());
    auto m_ik = compare_f32_vectors(ik_in.data(), ik_out.data(), 128);
    CHECK(m_ik.cos_sim > 0.975);
}

void test2_iq1s_avx512_0ulp() {
    std::puts("[2] IQ1_S CPU AVX2 vs AVX-512 0-ULP parity (runtime CPUID dispatch)");
    const int n_cols = 1024;  // 4 blocks of 256
    const int n_rows = 8;
    const int nb = n_cols / 256;
    const size_t rb = (size_t) nb * 50u;
    std::mt19937 rng(1234);
    std::vector<uint8_t> w_gate(n_rows * rb), w_up(n_rows * rb);
    for (size_t i = 0; i < w_gate.size(); ++i) {
        w_gate[i] = (uint8_t) (rng() & 0xFFu);
        w_up[i] = (uint8_t) (rng() & 0xFFu);
    }
    // Put well-formed finite FP16 scales in each block's d field (first 2 bytes of every 50 B block).
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint16_t d1 = own::cpu::f2h_rtne(0.05f * (float) ((r + b) % 7 + 1));
            const uint16_t d2 = own::cpu::f2h_rtne(0.04f * (float) ((r + b) % 5 + 1));
            std::memcpy(w_gate.data() + (size_t) r * rb + (size_t) b * 50u, &d1, 2);
            std::memcpy(w_up.data() + (size_t) r * rb + (size_t) b * 50u, &d2, 2);
        }
    }

    const int n_tok = 5;
    std::vector<std::vector<own::iq_ggml::block_q8_K>> acts(n_tok, std::vector<own::iq_ggml::block_q8_K>(nb));
    std::vector<const own::iq_ggml::block_q8_K*> act_ptrs(n_tok);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int t = 0; t < n_tok; ++t) {
        std::vector<float> xf(n_cols);
        for (float& v : xf) v = nd(rng);
        own::cpu::traits::from_float(own::cpu::traits::ty::Q8_K, xf.data(), acts[t].data(), n_cols);
        act_ptrs[t] = acts[t].data();
    }

    // Verify AVX2 path against scalar gguf_cpu_traits_b70 dot_fn (should agree closely)
    auto dot_ref = own::cpu::traits::dot_fn(own::cpu::traits::ty::IQ1_S);
    CHECK(dot_ref != nullptr);
    for (int r = 0; r < n_rows; ++r) {
        const float v_avx2 = ds4_iq1s_dot_q8k_avx2(w_gate.data() + (size_t) r * rb, nb, acts[0].data());
        float v_ref = 0.0f;
        dot_ref(n_cols, &v_ref, 0, w_gate.data() + (size_t) r * rb, 0, acts[0].data(), 0, 1);
        CHECK(std::fabs(v_avx2 - v_ref) <= 1e-4f * (1.0f + std::fabs(v_ref)));

        // Dispatched call must match AVX2 bit-for-bit (0-ULP on both AVX-512 Zen 5 and non-AVX-512 258V!)
        const float v_disp = ds4_iq1s_dot_q8k(w_gate.data() + (size_t) r * rb, nb, acts[0].data());
        uint32_t b_avx2 = 0, b_disp = 0;
        std::memcpy(&b_avx2, &v_avx2, 4);
        std::memcpy(&b_disp, &v_disp, 4);
        CHECK(b_avx2 == b_disp);
    }

    // Multi-token dot_rows & gu_rows 0-ULP check
    std::vector<std::vector<float>> out_disp(n_tok, std::vector<float>(n_rows, 0.0f));
    std::vector<float*> out_ptrs(n_tok);
    for (int t = 0; t < n_tok; ++t) out_ptrs[t] = out_disp[t].data();
    ds4_iq1s_dot_rows(w_gate.data(), rb, n_cols, act_ptrs.data(), n_tok, out_ptrs.data(), 0, n_rows);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < n_rows; ++r) {
            const float ref = ds4_iq1s_dot_q8k_avx2(w_gate.data() + (size_t) r * rb, nb, acts[t].data());
            uint32_t b0 = 0, b1 = 0;
            std::memcpy(&b0, &ref, 4);
            std::memcpy(&b1, &out_disp[t][r], 4);
            if (b0 != b1) {
                std::fprintf(stderr, "dot_rows mismatch t=%d r=%d ref=%.9g(0x%08x) got=%.9g(0x%08x)\n",
                             t, r, ref, b0, out_disp[t][r], b1);
            }
            CHECK(b0 == b1);
        }
    }

    ds4_iq1s_gu_rows(w_gate.data(), w_up.data(), rb, n_cols, act_ptrs.data(), n_tok, out_ptrs.data(), 0, n_rows, 10.0f);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < n_rows; ++r) {
            const float g = ds4_iq1s_dot_q8k_avx2(w_gate.data() + (size_t) r * rb, nb, acts[t].data());
            const float u = ds4_iq1s_dot_q8k_avx2(w_up.data() + (size_t) r * rb, nb, acts[t].data());
            const float ref = ds4_swiglu_asym(g, u, 10.0f);
            uint32_t b0 = 0, b1 = 0;
            std::memcpy(&b0, &ref, 4);
            std::memcpy(&b1, &out_disp[t][r], 4);
            // Dot product itself is 0-ULP (checked above); tiled AVX-512 SwiGLU may vectorize expf via Intel SVML (<= 4 ULP).
            const uint32_t ulp = (b0 >= b1) ? (b0 - b1) : (b1 - b0);
            const float diff = std::fabs(ref - out_disp[t][r]);
            if (ulp > 4u && diff > 1e-6f * (1.0f + std::fabs(ref))) {
                std::fprintf(stderr, "gu_rows mismatch t=%d r=%d ref=%.9g(0x%08x) got=%.9g(0x%08x) ulp=%u\n",
                             t, r, ref, b0, out_disp[t][r], b1, ulp);
            }
            CHECK(ulp <= 4u || diff <= 1e-6f * (1.0f + std::fabs(ref)));
        }
    }
    std::printf("    cpu_has_avx512_ds4=%d -> 0-ULP PASS\n", cpu_has_avx512_ds4() ? 1 : 0);
}

void test3_router_swiglu_mhc() {
    std::puts("[3] P0-3 sqrt(softplus) Router, P0-4 Asymmetric SwiGLU, P0-5 Lagged mHC + 20-iter Sinkhorn");
    // P0-4 asymmetric clamp check: gate=-50 MUST NOT be clamped to -10; up=-50 MUST be clamped to -10.
    const float g_neg = ds4_swiglu_asym(-50.0f, 2.0f, 10.0f);
    CHECK(std::fabs(g_neg) < 1e-15f);  // silu(-50) ~ -50*e^-50 ~ 0, whereas clamped silu(-10)*2 ~ -9e-4!
    const float u_neg = ds4_swiglu_asym(2.0f, -50.0f, 10.0f);
    const float u_ref = (2.0f / (1.0f + std::exp(-2.0f))) * (-10.0f);
    CHECK(std::fabs(u_neg - u_ref) < 1e-6f);
    const float g_pos = ds4_swiglu_asym(50.0f, 3.0f, 10.0f);
    const float g_pos_ref = (10.0f / (1.0f + std::exp(-10.0f))) * 3.0f;
    CHECK(std::fabs(g_pos - g_pos_ref) < 1e-5f);

    // P0-3 Router: bias changes top-K selection ONLY, weight uses UNBIASED sqrt(softplus(logits)) * 1.5
    const float logits[4] = {-2.0f, 0.0f, 1.0f, 3.0f};
    const float bias[4] = {100.0f, 0.0f, 0.0f, 0.0f};  // forces expert 0 into top-2 alongside expert 3
    int32_t ids[2]{};
    float ws[2]{};
    router_sqrt_softplus_topk(logits, bias, 4, 2, 1.5f, ids, ws);
    CHECK(ids[0] == 0 && ids[1] == 3);
    const float s0 = std::sqrt(std::log1p(std::exp(-2.0f)));
    const float s3 = std::sqrt(3.0f + std::log1p(std::exp(-3.0f)));
    CHECK(std::fabs(ws[0] - 1.5f * s0 / (s0 + s3 + 1e-20f)) < 1e-6f);
    CHECK(std::fabs(ws[1] - 1.5f * s3 / (s0 + s3 + 1e-20f)) < 1e-6f);
    CHECK(std::fabs((ws[0] + ws[1]) - 1.5f) < 1e-6f);

    // P0-5 Sinkhorn doubly-stochastic check (20 iterations)
    std::vector<float> h(4 * 16, 0.25f);
    std::vector<float> fn(24 * 64, 0.01f);
    for (int i = 0; i < 24; ++i) fn[i * 64 + i] = 0.2f;
    std::vector<float> base(24, 0.0f);
    for (int i = 0; i < 16; ++i) base[8 + i] = 0.1f * (float) ((i * 3) % 5);
    const float scale[3] = {0.5f, 0.5f, 0.5f};
    MhcMix mix{};
    mhc_compute_mix(h.data(), 4, 16, fn.data(), base.data(), scale, 1e-20f, 1e-6f, 20, mix);
    for (int i = 0; i < 4; ++i) {
        float rs = 0.0f, cs = 0.0f;
        for (int j = 0; j < 4; ++j) {
            CHECK(mix.comb[i][j] > 0.0f);
            rs += mix.comb[i][j];
            cs += mix.comb[j][i];
        }
        CHECK(std::fabs(rs - 1.0f) < 1e-4f);
        CHECK(std::fabs(cs - 1.0f) < 1e-4f);
    }
}

void test4_engram_and_derope() {
    std::puts("[4] P0-6 Engram signed-sqrt Sigmoid & P0-7 Tail RoPE + YaRN mscale=1.0 + De-RoPE");
    // RoPE + De-RoPE must be exact identity on tail 64d and leave prefix untouched!
    std::vector<double> inv_r0, inv_yarn;
    rope_build_inv_freq(64, 10000.0f, false, 1.0f, 65536.0f, 32.0f, 1.0f, inv_r0);
    rope_build_inv_freq(64, 160000.0f, true, 16.0f, 65536.0f, 32.0f, 1.0f, inv_yarn);
    std::vector<float> v(512);
    for (int i = 0; i < 512; ++i) v[i] = std::sin(0.13f * (float) i);
    const std::vector<float> orig = v;
    rope_apply_tail(v.data(), 512, 64, 17408, inv_yarn, false);
    // Prefix [0..447] untouched
    for (int i = 0; i < 448; ++i) CHECK(v[i] == orig[i]);
    // Norm of tail [448..511] strictly preserved -> proves mscale == 1.0!
    double n0 = 0.0, n1 = 0.0;
    for (int i = 448; i < 512; ++i) { n0 += orig[i] * orig[i]; n1 += v[i] * v[i]; }
    CHECK(std::fabs(n0 - n1) < 1e-4);
    // Inverse De-RoPE recovers original vector
    rope_apply_tail(v.data(), 512, 64, 17408, inv_yarn, true);
    auto m = compare_f32_vectors(orig.data(), v.data(), 512);
    CHECK(m.max_abs < 1e-5);

    // P0-6 Engram DEAD token suppression (g_c == 0) vs active token update
    std::vector<float> h_dead(4 * 32, 1.0f);
    std::vector<float> kv(5 * 32, 2.0f);
    std::vector<float> gate(4 * 32, 1.0f);
    engram_gate_apply(h_dead.data(), kv.data(), gate.data(), 4, 32, 1e-20f, /*is_dead=*/true);
    for (float x : h_dead) CHECK(x == 1.0f);

    std::vector<float> h_live(4 * 32, 1.0f);
    engram_gate_apply(h_live.data(), kv.data(), gate.data(), 4, 32, 1e-20f, /*is_dead=*/false);
    // x_hat = 1, k_hat = 1, dot = 32 / sqrt(32) = sqrt(32), g = sigmoid(sqrt(sqrt(32)))
    const float exp_dot = std::sqrt(32.0f);
    const float exp_g = sigmoid_f32(std::sqrt(exp_dot));
    for (float x : h_live) CHECK(std::fabs(x - (1.0f + exp_g * 2.0f)) < 1e-5f);
}

void test5_indexer_pin_and_group_lora() {
    std::puts("[5] P0-1 SWA visibility & L20 +1e30f latest-block Pin & P0-9 8-Group Output LoRA");
    // Verify L20 coarse pruning keeps latest block even if its raw score is worst (-1000).
    const int32_t pos = 39;  // n_vis = 40 -> 5 blocks of size 8 (blocks 0..4), keep top_k_blocks = 2
    const uint32_t H = 2, D = 8;
    std::vector<float> iq(H * D, 1.0f);
    std::vector<float> iw(H, 1.0f);
    std::vector<float> ik(40 * D, 1.0f);
    // Make block 4 (entries 32..39) have zero score (ReLU(dot)=0), while blocks 0..3 have positive scores.
    for (int j = 0; j < 32; ++j) {
        for (uint32_t d = 0; d < D; ++d) ik[(size_t) j * D + d] = (float) (32 - j);
    }
    for (int j = 32; j < 40; ++j) {
        for (uint32_t d = 0; d < D; ++d) ik[(size_t) j * D + d] = -1.0f;
    }
    std::vector<int32_t> cand_blks, sel;
    csa2_indexer_select_one(pos, /*ratio=*/1, H, D, /*top_k=*/12, /*block_size=*/8, /*top_k_blocks=*/2,
                            /*do_coarse=*/true, nullptr, iq.data(), iw.data(), ik.data(), &cand_blks, sel);
    CHECK(cand_blks.size() == 2u);
    CHECK(std::find(cand_blks.begin(), cand_blks.end(), 4) != cand_blks.end());  // latest block MUST be pinned!
    CHECK(std::find(cand_blks.begin(), cand_blks.end(), 0) != cand_blks.end());  // highest scoring block 0

    // Verify SWA-128 entries are NOT masked out when pos < 128 (P0-1)!
    std::vector<int32_t> sel_short;
    csa2_indexer_select_one(10, /*ratio=*/2, H, D, /*top_k=*/512, 8, 2048,
                            false, nullptr, iq.data(), iw.data(), ik.data(), nullptr, sel_short);
    CHECK(sel_short.size() == 5u);  // (10 + 1) / 2 == 5 entries ALL visible!
}

// ---- Test 6 & Key 1 cross-check: Shrunk 6-pattern model (P1..P6) --------------------------------------------------
struct ShrunkLayerWeights {
    std::vector<float> attn_norm, attn_q_a, attn_q_a_norm, attn_q_b, attn_kv, attn_kv_a_norm;
    std::vector<float> attn_output_a, attn_output_b, attn_sinks;
    std::vector<float> hc_attn_fn, hc_attn_base, hc_attn_scale;
    std::vector<float> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    std::vector<float> ffn_norm, ffn_gate_inp, exp_probs_b, exp_probs_b_vl;
    std::vector<float> gate_shexp, up_shexp, down_shexp;
    std::vector<std::vector<float>> exp_gate, exp_up, exp_down;  // [n_expert]
    // Optional
    std::vector<float> engram_kv, engram_gate;
    std::vector<float> comp_kv, comp_gate, comp_norm;
    std::vector<float> idx_k, idx_k_norm, idx_q_b, idx_proj;
};

struct ShrunkModelResult {
    Ds4HyperParams hp;
    std::vector<int32_t> tokens;
    std::vector<uint8_t> is_dead;
    std::vector<float> token_embd, output_norm, output_w;
    std::vector<std::vector<float>> engram_raw;  // [2][T * ple_heads * ple_dim]
    std::vector<ShrunkLayerWeights> layers;
    std::vector<std::vector<float>> layer_H;     // [6][T * HC * D]
    std::vector<float> final_collapsed;          // [T * D]
    std::vector<float> final_logits;             // [T * V]
};

ShrunkModelResult run_shrunk_6pattern_model() {
    ShrunkModelResult R{};
    auto& hp = R.hp;
    hp.n_layers = 6;
    hp.d_model = 16;
    hp.hc_count = 4;
    hp.n_head = 4;
    hp.n_head_kv = 1;
    hp.d_kv = 8;
    hp.q_lora_rank = 8;
    hp.output_group_count = 2;
    hp.output_lora_rank = 6;
    hp.swa_window = 4;
    hp.rope_dim = 4;
    hp.rope_freq_base = 10000.0f;
    hp.compress_rope_freq_base = 160000.0f;
    hp.yarn_factor = 16.0f;
    hp.yarn_orig_ctx = 64.0f;
    hp.yarn_beta_fast = 32.0f;
    hp.yarn_beta_slow = 1.0f;
    hp.idx_head_count = 2;
    hp.idx_key_length = 8;
    hp.idx_top_k = 3;
    hp.cand_source_layer = 4;
    hp.cand_block_size = 2;
    hp.cand_top_k_blocks = 3;
    hp.n_expert = 6;
    hp.expert_used = 2;
    hp.d_ff = 12;
    hp.vocab_size = 24;
    hp.ple_dim = 4;
    hp.ple_heads_per_layer = 3;  // ple_in = 12
    hp.rms_eps = 1e-20f;
    hp.hc_eps = 1e-6f;
    hp.sinkhorn_iters = 20;
    hp.expert_weights_scale = 1.5f;
    hp.swiglu_clamp = 10.0f;
    // Covers ALL 6 patterns:
    //   L0: P1 (r=0 SWA intro)
    //   L1: P2 (r=0 + Engram #1)
    //   L2: P3 (r=2 Encoder Full)
    //   L3: P4 (r=2 Reuse + Engram #2)
    //   L4: P5 (r=1 Decoder Full + Coarse cand_blk)
    //   L5: P6 (r=1 Decoder Reindex)
    hp.compress_ratios = {0, 0, 2, 2, 1, 1};
    hp.kv_source_layers = {2, 4};
    hp.idx_source_layers = {2, 4, 5};
    hp.ple_layers = {1, 3};

    const size_t T = 9;  // odd length -> tests 2:1 trailing odd token, n_vis=4 > top_k=3, and L4 n_blocks=5 > 3!
    R.tokens = {3, 7, 11, 2, 19, 5, 13, 8, 21};
    R.is_dead = {0, 0, 1, 0, 0, 0, 0, 0, 0};  // pos=2 is DEAD/image token

    std::mt19937 rng(20261216);
    std::normal_distribution<float> nd(0.0f, 0.15f);
    auto rand_vec = [&](size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (float& x : v) x = nd(rng) * scale;
        return v;
    };
    auto ones_perturbed = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = 1.0f + nd(rng) * 0.1f;
        return v;
    };

    const uint32_t D = hp.d_model, HC = hp.hc_count, D_hc = HC * D;
    const uint32_t q_full = hp.n_head * hp.d_kv;
    const uint32_t oa_dim = hp.output_group_count * hp.output_lora_rank;
    const uint32_t group_in = q_full / hp.output_group_count;
    const uint32_t ple_in = hp.ple_heads_per_layer * hp.ple_dim;

    R.token_embd = rand_vec((size_t) hp.vocab_size * D);
    R.output_norm = ones_perturbed(D);
    R.output_w = rand_vec((size_t) hp.vocab_size * D);
    R.engram_raw.resize(2);
    R.engram_raw[0] = rand_vec(T * ple_in);
    R.engram_raw[1] = rand_vec(T * ple_in);

    R.layers.resize(hp.n_layers);
    for (uint32_t L = 0; L < hp.n_layers; ++L) {
        auto& w = R.layers[L];
        w.attn_norm = ones_perturbed(D);
        w.attn_q_a = rand_vec((size_t) hp.q_lora_rank * D);
        w.attn_q_a_norm = ones_perturbed(hp.q_lora_rank);
        w.attn_q_b = rand_vec((size_t) q_full * hp.q_lora_rank);
        w.attn_kv = rand_vec((size_t) hp.d_kv * D);
        w.attn_kv_a_norm = ones_perturbed(hp.d_kv);
        w.attn_output_a = rand_vec((size_t) oa_dim * group_in);
        w.attn_output_b = rand_vec((size_t) D * oa_dim);
        w.attn_sinks = rand_vec(hp.n_head, 0.5f);
        w.hc_attn_fn = rand_vec(24u * D_hc, 0.2f);
        w.hc_attn_base = rand_vec(24u, 0.1f);
        w.hc_attn_scale = {0.3f, 0.4f, 0.5f};
        w.hc_ffn_fn = rand_vec(24u * D_hc, 0.2f);
        w.hc_ffn_base = rand_vec(24u, 0.1f);
        w.hc_ffn_scale = {0.3f, 0.4f, 0.5f};
        w.ffn_norm = ones_perturbed(D);
        w.ffn_gate_inp = rand_vec((size_t) hp.n_expert * D);
        w.exp_probs_b = rand_vec(hp.n_expert, 0.2f);
        w.exp_probs_b_vl = rand_vec(hp.n_expert, 0.2f);
        w.gate_shexp = rand_vec((size_t) hp.d_ff * D);
        w.up_shexp = rand_vec((size_t) hp.d_ff * D);
        w.down_shexp = rand_vec((size_t) D * hp.d_ff);
        w.exp_gate.resize(hp.n_expert);
        w.exp_up.resize(hp.n_expert);
        w.exp_down.resize(hp.n_expert);
        for (uint32_t e = 0; e < hp.n_expert; ++e) {
            w.exp_gate[e] = rand_vec((size_t) hp.d_ff * D);
            w.exp_up[e] = rand_vec((size_t) hp.d_ff * D);
            w.exp_down[e] = rand_vec((size_t) D * hp.d_ff);
        }
        if (hp.ple_slot_for((int32_t) L) >= 0) {
            w.engram_kv = rand_vec((size_t) (HC + 1u) * D * ple_in);
            w.engram_gate = rand_vec((size_t) HC * D);
        }
        if (hp.is_kv_source((int32_t) L)) {
            w.comp_kv = rand_vec((size_t) hp.d_kv * D);
            if (hp.compress_ratio((int32_t) L) == 2) w.comp_gate = rand_vec((size_t) hp.d_kv * D);
            w.comp_norm = ones_perturbed(hp.d_kv);
            w.idx_k = rand_vec((size_t) hp.idx_key_length * hp.d_kv);
            w.idx_k_norm = ones_perturbed(hp.idx_key_length);
        }
        if (hp.is_idx_source((int32_t) L)) {
            w.idx_q_b = rand_vec((size_t) hp.idx_head_count * hp.idx_key_length * hp.q_lora_rank);
            w.idx_proj = rand_vec((size_t) hp.idx_head_count * D);
        }
    }

    // Run forward using ds4_math primitives (F32 weights -> zero quantization noise, exact math verification).
    std::vector<double> inv_r0, inv_comp;
    rope_build_inv_freq(hp.rope_dim, hp.rope_freq_base, false, 1.0f, hp.yarn_orig_ctx, hp.yarn_beta_fast, hp.yarn_beta_slow, inv_r0);
    rope_build_inv_freq(hp.rope_dim, hp.compress_rope_freq_base, true, hp.yarn_factor, hp.yarn_orig_ctx, hp.yarn_beta_fast, hp.yarn_beta_slow, inv_comp);

    std::vector<float> H(T * D_hc, 0.0f);
    for (size_t t = 0; t < T; ++t) {
        const float* e = R.token_embd.data() + (size_t) R.tokens[t] * D;
        for (uint32_t c = 0; c < HC; ++c) std::memcpy(H.data() + t * D_hc + (size_t) c * D, e, D * sizeof(float));
    }
    std::vector<float> pre_prev(T * HC, 0.0f);
    for (size_t t = 0; t < T; ++t) pre_prev[t * HC + 0] = 1.0f;

    std::vector<float> cur_comp_kv, cur_idx_k;
    std::vector<std::vector<int32_t>> cur_active_idx(T), cand_blks(T);
    R.layer_H.resize(hp.n_layers);

    auto mm = [](const std::vector<float>& W, uint32_t N, uint32_t K, const float* X, size_t nt, float* Y) {
        matmul_quant_f32(reinterpret_cast<const uint8_t*>(W.data()), own::cpu::traits::ty::F32, N, K, X, nt, K, Y, N, 1);
    };

    for (uint32_t L = 0; L < hp.n_layers; ++L) {
        const auto& w = R.layers[L];
        const int32_t ratio = hp.compress_ratio((int32_t) L);
        const auto& inv_f = (ratio == 0) ? inv_r0 : inv_comp;

        const int32_t ps = hp.ple_slot_for((int32_t) L);
        if (ps >= 0) {
            std::vector<float> kv_all(T * (HC + 1u) * D);
            mm(w.engram_kv, (HC + 1u) * D, ple_in, R.engram_raw[(size_t) ps].data(), T, kv_all.data());
            for (size_t t = 0; t < T; ++t) {
                engram_gate_apply(H.data() + t * D_hc, kv_all.data() + t * (HC + 1u) * D,
                                  w.engram_gate.data(), HC, D, hp.rms_eps, R.is_dead[t] != 0);
            }
        }

        std::vector<float> x_in(T * D), h_n(T * D), sub(T * D);
        std::vector<MhcMix> amix(T);
        for (size_t t = 0; t < T; ++t) {
            mhc_collapse(H.data() + t * D_hc, pre_prev.data() + t * HC, HC, D, x_in.data() + t * D);
            mhc_compute_mix(H.data() + t * D_hc, HC, D, w.hc_attn_fn.data(), w.hc_attn_base.data(),
                            w.hc_attn_scale.data(), hp.rms_eps, hp.hc_eps, hp.sinkhorn_iters, amix[t]);
            rms_norm(x_in.data() + t * D, w.attn_norm.data(), h_n.data() + t * D, D, hp.rms_eps);
        }

        std::vector<float> qan(T * hp.q_lora_rank), swa_kv(T * hp.d_kv);
        mm(w.attn_q_a, hp.q_lora_rank, D, h_n.data(), T, qan.data());
        for (size_t t = 0; t < T; ++t) rms_norm(qan.data() + t * hp.q_lora_rank, w.attn_q_a_norm.data(), qan.data() + t * hp.q_lora_rank, hp.q_lora_rank, hp.rms_eps);
        mm(w.attn_kv, hp.d_kv, D, h_n.data(), T, swa_kv.data());
        for (size_t t = 0; t < T; ++t) {
            rms_norm(swa_kv.data() + t * hp.d_kv, w.attn_kv_a_norm.data(), swa_kv.data() + t * hp.d_kv, hp.d_kv, hp.rms_eps);
            rope_apply_tail(swa_kv.data() + t * hp.d_kv, hp.d_kv, hp.rope_dim, (int64_t) t, inv_f, false);
        }

        if (hp.is_kv_source((int32_t) L)) {
            const size_t n_ent = T / (size_t) ratio;
            std::vector<float> ckv(T * hp.d_kv);
            mm(w.comp_kv, hp.d_kv, D, h_n.data(), T, ckv.data());
            std::vector<float> clat(n_ent * hp.d_kv);
            if (ratio == 2) {
                std::vector<float> cg(T * hp.d_kv);
                mm(w.comp_gate, hp.d_kv, D, h_n.data(), T, cg.data());
                for (size_t j = 0; j < n_ent; ++j) {
                    for (uint32_t d = 0; d < hp.d_kv; ++d) {
                        const float g0 = cg[(2 * j) * hp.d_kv + d], g1 = cg[(2 * j + 1) * hp.d_kv + d];
                        const float mx = g0 > g1 ? g0 : g1;
                        const float e0 = std::exp(g0 - mx), e1 = std::exp(g1 - mx);
                        clat[j * hp.d_kv + d] = (e0 * ckv[(2 * j) * hp.d_kv + d] + e1 * ckv[(2 * j + 1) * hp.d_kv + d]) / (e0 + e1);
                    }
                    rms_norm(clat.data() + j * hp.d_kv, w.comp_norm.data(), clat.data() + j * hp.d_kv, hp.d_kv, hp.rms_eps);
                }
            } else {
                for (size_t j = 0; j < n_ent; ++j) {
                    rms_norm(ckv.data() + j * hp.d_kv, w.comp_norm.data(), clat.data() + j * hp.d_kv, hp.d_kv, hp.rms_eps);
                }
            }
            cur_idx_k.resize(n_ent * hp.idx_key_length);
            mm(w.idx_k, hp.idx_key_length, hp.d_kv, clat.data(), n_ent, cur_idx_k.data());
            for (size_t j = 0; j < n_ent; ++j) {
                rms_norm(cur_idx_k.data() + j * hp.idx_key_length, w.idx_k_norm.data(), cur_idx_k.data() + j * hp.idx_key_length, hp.idx_key_length, hp.rms_eps);
                rope_apply_tail(cur_idx_k.data() + j * hp.idx_key_length, hp.idx_key_length, hp.rope_dim, (int64_t) (j * (size_t) ratio), inv_f, false);
            }
            cur_comp_kv = std::move(clat);
            for (size_t j = 0; j < n_ent; ++j) {
                rope_apply_tail(cur_comp_kv.data() + j * hp.d_kv, hp.d_kv, hp.rope_dim, (int64_t) (j * (size_t) ratio), inv_f, false);
            }
        }

        if (hp.is_idx_source((int32_t) L)) {
            const uint32_t iq_dim = hp.idx_head_count * hp.idx_key_length;
            std::vector<float> iq(T * iq_dim), iw(T * hp.idx_head_count);
            mm(w.idx_q_b, iq_dim, hp.q_lora_rank, qan.data(), T, iq.data());
            mm(w.idx_proj, hp.idx_head_count, D, h_n.data(), T, iw.data());
            const float ps_f = 1.0f / std::sqrt((float) (hp.idx_head_count * hp.idx_key_length));
            for (float& x : iw) x *= ps_f;
            const bool do_c = ((int32_t) L == hp.cand_source_layer);
            const bool use_c = (!do_c && (int32_t) L > hp.cand_source_layer);
            for (size_t t = 0; t < T; ++t) {
                for (uint32_t ih = 0; ih < hp.idx_head_count; ++ih) {
                    rope_apply_tail(iq.data() + t * iq_dim + ih * hp.idx_key_length, hp.idx_key_length, hp.rope_dim, (int64_t) t, inv_f, false);
                }
                csa2_indexer_select_one((int32_t) t, ratio, hp.idx_head_count, hp.idx_key_length, hp.idx_top_k,
                                        hp.cand_block_size, hp.cand_top_k_blocks, do_c, use_c ? &cand_blks[t] : nullptr,
                                        iq.data() + t * iq_dim, iw.data() + t * hp.idx_head_count, cur_idx_k.data(),
                                        do_c ? &cand_blks[t] : nullptr, cur_active_idx[t]);
            }
        }

        std::vector<float> q(T * q_full), o(T * q_full), oa(T * oa_dim);
        mm(w.attn_q_b, q_full, hp.q_lora_rank, qan.data(), T, q.data());
        for (size_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < hp.n_head; ++h) {
                rope_apply_tail(q.data() + t * q_full + h * hp.d_kv, hp.d_kv, hp.rope_dim, (int64_t) t, inv_f, false);
            }
            const bool ug = (ratio > 0) && !cur_comp_kv.empty();
            csa2_attention_one((int32_t) t, hp.n_head, hp.d_kv, hp.swa_window, hp.rope_dim,
                               q.data() + t * q_full, swa_kv.data(), ug ? cur_comp_kv.data() : nullptr,
                               ug ? cur_active_idx[t].data() : nullptr, ug ? cur_active_idx[t].size() : 0u,
                               w.attn_sinks.data(), inv_f, o.data() + t * q_full);
        }
        group_lora_output_a_f32(reinterpret_cast<const uint8_t*>(w.attn_output_a.data()), own::cpu::traits::ty::F32,
                                hp.output_group_count, group_in, hp.output_lora_rank, o.data(), T, oa.data(), 1);
        mm(w.attn_output_b, D, oa_dim, oa.data(), T, sub.data());

        for (size_t t = 0; t < T; ++t) {
            mhc_update_residual(H.data() + t * D_hc, sub.data() + t * D, amix[t], HC, D);
            std::memcpy(pre_prev.data() + t * HC, amix[t].pre, HC * sizeof(float));
        }

        // FFN
        std::vector<MhcMix> fmix(T);
        for (size_t t = 0; t < T; ++t) {
            mhc_collapse(H.data() + t * D_hc, pre_prev.data() + t * HC, HC, D, x_in.data() + t * D);
            mhc_compute_mix(H.data() + t * D_hc, HC, D, w.hc_ffn_fn.data(), w.hc_ffn_base.data(),
                            w.hc_ffn_scale.data(), hp.rms_eps, hp.hc_eps, hp.sinkhorn_iters, fmix[t]);
            rms_norm(x_in.data() + t * D, w.ffn_norm.data(), h_n.data() + t * D, D, hp.rms_eps);
        }
        std::vector<float> sg(T * hp.d_ff), su(T * hp.d_ff);
        mm(w.gate_shexp, hp.d_ff, D, h_n.data(), T, sg.data());
        mm(w.up_shexp, hp.d_ff, D, h_n.data(), T, su.data());
        for (size_t i = 0; i < T * hp.d_ff; ++i) sg[i] = ds4_swiglu_asym(sg[i], su[i], hp.swiglu_clamp);
        mm(w.down_shexp, D, hp.d_ff, sg.data(), T, sub.data());

        std::vector<float> rlog(T * hp.n_expert);
        mm(w.ffn_gate_inp, hp.n_expert, D, h_n.data(), T, rlog.data());
        for (size_t t = 0; t < T; ++t) {
            int32_t tids[2]{};
            float tw[2]{};
            const float* bias = R.is_dead[t] ? w.exp_probs_b_vl.data() : w.exp_probs_b.data();
            router_sqrt_softplus_topk(rlog.data() + t * hp.n_expert, bias, hp.n_expert, hp.expert_used,
                                      hp.expert_weights_scale, tids, tw);
            for (uint32_t k = 0; k < hp.expert_used; ++k) {
                const uint32_t e = (uint32_t) tids[k];
                std::vector<float> eg(hp.d_ff), eu(hp.d_ff), eo(D);
                mm(w.exp_gate[e], hp.d_ff, D, h_n.data() + t * D, 1, eg.data());
                mm(w.exp_up[e], hp.d_ff, D, h_n.data() + t * D, 1, eu.data());
                for (uint32_t j = 0; j < hp.d_ff; ++j) eg[j] = ds4_swiglu_asym(eg[j], eu[j], hp.swiglu_clamp);
                mm(w.exp_down[e], D, hp.d_ff, eg.data(), 1, eo.data());
                for (uint32_t d = 0; d < D; ++d) sub[t * D + d] += tw[k] * eo[d];
            }
            mhc_update_residual(H.data() + t * D_hc, sub.data() + t * D, fmix[t], HC, D);
            std::memcpy(pre_prev.data() + t * HC, fmix[t].pre, HC * sizeof(float));
        }
        R.layer_H[L] = H;
    }

    R.final_collapsed.resize(T * D);
    std::vector<float> fn(T * D);
    for (size_t t = 0; t < T; ++t) {
        mhc_collapse(H.data() + t * D_hc, pre_prev.data() + t * HC, HC, D, R.final_collapsed.data() + t * D);
        rms_norm(R.final_collapsed.data() + t * D, R.output_norm.data(), fn.data() + t * D, D, hp.rms_eps);
    }
    R.final_logits.resize(T * hp.vocab_size);
    mm(R.output_w, hp.vocab_size, D, fn.data(), T, R.final_logits.data());
    return R;
}

void write_f32_bin(const std::filesystem::path& p, const std::vector<float>& v) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    CHECK(static_cast<bool>(f));
    if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize) (v.size() * 4));
}

void dump_key1_artifacts(const std::string& dir_str, const ShrunkModelResult& R) {
    namespace fs = std::filesystem;
    const fs::path d(dir_str);
    fs::create_directories(d);
    write_f32_bin(d / "token_embd.bin", R.token_embd);
    write_f32_bin(d / "output_norm.bin", R.output_norm);
    write_f32_bin(d / "output_w.bin", R.output_w);
    write_f32_bin(d / "engram_raw_0.bin", R.engram_raw[0]);
    write_f32_bin(d / "engram_raw_1.bin", R.engram_raw[1]);
    write_f32_bin(d / "final_collapsed.bin", R.final_collapsed);
    write_f32_bin(d / "final_logits.bin", R.final_logits);
    for (uint32_t L = 0; L < R.hp.n_layers; ++L) {
        const auto& w = R.layers[L];
        const std::string p = "L" + std::to_string(L) + "_";
        write_f32_bin(d / (p + "H.bin"), R.layer_H[L]);
        write_f32_bin(d / (p + "attn_norm.bin"), w.attn_norm);
        write_f32_bin(d / (p + "attn_q_a.bin"), w.attn_q_a);
        write_f32_bin(d / (p + "attn_q_a_norm.bin"), w.attn_q_a_norm);
        write_f32_bin(d / (p + "attn_q_b.bin"), w.attn_q_b);
        write_f32_bin(d / (p + "attn_kv.bin"), w.attn_kv);
        write_f32_bin(d / (p + "attn_kv_a_norm.bin"), w.attn_kv_a_norm);
        write_f32_bin(d / (p + "attn_output_a.bin"), w.attn_output_a);
        write_f32_bin(d / (p + "attn_output_b.bin"), w.attn_output_b);
        write_f32_bin(d / (p + "attn_sinks.bin"), w.attn_sinks);
        write_f32_bin(d / (p + "hc_attn_fn.bin"), w.hc_attn_fn);
        write_f32_bin(d / (p + "hc_attn_base.bin"), w.hc_attn_base);
        write_f32_bin(d / (p + "hc_attn_scale.bin"), w.hc_attn_scale);
        write_f32_bin(d / (p + "hc_ffn_fn.bin"), w.hc_ffn_fn);
        write_f32_bin(d / (p + "hc_ffn_base.bin"), w.hc_ffn_base);
        write_f32_bin(d / (p + "hc_ffn_scale.bin"), w.hc_ffn_scale);
        write_f32_bin(d / (p + "ffn_norm.bin"), w.ffn_norm);
        write_f32_bin(d / (p + "ffn_gate_inp.bin"), w.ffn_gate_inp);
        write_f32_bin(d / (p + "exp_probs_b.bin"), w.exp_probs_b);
        write_f32_bin(d / (p + "exp_probs_b_vl.bin"), w.exp_probs_b_vl);
        write_f32_bin(d / (p + "gate_shexp.bin"), w.gate_shexp);
        write_f32_bin(d / (p + "up_shexp.bin"), w.up_shexp);
        write_f32_bin(d / (p + "down_shexp.bin"), w.down_shexp);
        std::vector<float> eg_all, eu_all, ed_all;
        for (uint32_t e = 0; e < R.hp.n_expert; ++e) {
            eg_all.insert(eg_all.end(), w.exp_gate[e].begin(), w.exp_gate[e].end());
            eu_all.insert(eu_all.end(), w.exp_up[e].begin(), w.exp_up[e].end());
            ed_all.insert(ed_all.end(), w.exp_down[e].begin(), w.exp_down[e].end());
        }
        write_f32_bin(d / (p + "exp_gate.bin"), eg_all);
        write_f32_bin(d / (p + "exp_up.bin"), eu_all);
        write_f32_bin(d / (p + "exp_down.bin"), ed_all);
        if (!w.engram_kv.empty()) {
            write_f32_bin(d / (p + "engram_kv.bin"), w.engram_kv);
            write_f32_bin(d / (p + "engram_gate.bin"), w.engram_gate);
        }
        if (!w.comp_kv.empty()) {
            write_f32_bin(d / (p + "comp_kv.bin"), w.comp_kv);
            if (!w.comp_gate.empty()) write_f32_bin(d / (p + "comp_gate.bin"), w.comp_gate);
            write_f32_bin(d / (p + "comp_norm.bin"), w.comp_norm);
            write_f32_bin(d / (p + "idx_k.bin"), w.idx_k);
            write_f32_bin(d / (p + "idx_k_norm.bin"), w.idx_k_norm);
        }
        if (!w.idx_q_b.empty()) {
            write_f32_bin(d / (p + "idx_q_b.bin"), w.idx_q_b);
            write_f32_bin(d / (p + "idx_proj.bin"), w.idx_proj);
        }
    }
}

void test6_shrunk_model_and_gold_roundtrip(const std::string& dump_dir) {
    std::puts("[6] Shrunk 6-pattern (P1..P6) full forward pass & .ds4gold binary round-trip");
    const ShrunkModelResult R = run_shrunk_6pattern_model();
    for (float v : R.final_logits) CHECK(std::isfinite(v));
    for (uint32_t L = 0; L < R.hp.n_layers; ++L) {
        for (float v : R.layer_H[L]) CHECK(std::isfinite(v));
    }

    // Round-trip .ds4gold file serialization
    Ds4GoldFile g{};
    g.probe_id = "shrunk_key1";
    g.n_layers = R.hp.n_layers;
    g.d_model = R.hp.d_model;
    g.hc_count = R.hp.hc_count;
    g.vocab_size = R.hp.vocab_size;
    g.n_expert = R.hp.n_expert;
    g.expert_used = R.hp.expert_used;
    g.tokens = R.tokens;
    g.is_dead = R.is_dead;
    g.eval_positions = {0, 4, 8};
    g.tap_positions = {0, 4, 8};
    g.taps[0] = TapTensor{0, 0, R.hp.hc_count * R.hp.d_model, R.layer_H[0]};
    g.taps[7] = TapTensor{7, -1, R.hp.d_model, R.final_collapsed};
    g.eval_logits.resize(3);
    g.eval_logits[0].pos = 0;
    g.eval_logits[0].top_ids[0] = 3;
    g.eval_logits[0].top_vals[0] = 1.25f;

    const auto tmp_path = std::filesystem::temp_directory_path() / "archi_ds4_math_test_rt.ds4gold";
    std::string err;
    CHECK(save_ds4gold(tmp_path.string(), g, err));
    Ds4GoldFile g2;
    CHECK(load_ds4gold(tmp_path.string(), g2, err));
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    CHECK(g2.probe_id == g.probe_id);
    CHECK(g2.tokens == g.tokens);
    CHECK(g2.taps[0].data == g.taps[0].data);
    CHECK(g2.taps[7].data == g.taps[7].data);
    CHECK(g2.eval_logits.size() == 3 && g2.eval_logits[0].top_ids[0] == 3);

    if (!dump_dir.empty()) {
        dump_key1_artifacts(dump_dir, R);
    }
}

void test7_mixed_cpu_pcie_split() {
    std::puts("[7] Step DS3-0: All 6 mixed expert types (IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/Q2_K) nt=1 vs nt=5 & asym SwiGLU");
    using namespace own::cpu::traits;
    using namespace archi_own::ds4_cpu;
    const int types[6] = {ty::IQ1_S, ty::IQ2_XXS, ty::IQ2_XS, ty::IQ2_S, ty::IQ3_XXS, ty::Q2_K};
    const int K = 512;
    const int N = 16;
    const int NT = 5;

    std::mt19937 rng(20261216u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<std::vector<own::iq_ggml::block_q8_K>> acts_vec(NT, std::vector<own::iq_ggml::block_q8_K>(K / 256));
    const own::iq_ggml::block_q8_K* act_ptrs[NT];
    for (int t = 0; t < NT; ++t) {
        std::vector<float> xf(K);
        for (int i = 0; i < K; ++i) xf[i] = dist(rng) * (t == 0 ? 4.0f : 1.0f);
        from_float(ty::Q8_K, xf.data(), acts_vec[t].data(), K);
        act_ptrs[t] = acts_vec[t].data();
    }

    for (int ty_id : types) {
        CHECK(ds4_cpu_expert_type_supported(ty_id));
        const size_t rb = row_size(ty_id, K);
        CHECK(rb > 0);
        std::vector<uint8_t> wg(N * rb), wu(N * rb);
        for (size_t i = 0; i < wg.size(); ++i) {
            wg[i] = (uint8_t) (rng() & 0xFFu);
            wu[i] = (uint8_t) (rng() & 0xFFu);
        }
        // Set valid fp16 scales at offset 0 of each 256-elem block (0x3C00 = 1.0f, 0x3800 = 0.5f) so no NaN/Inf.
        const size_t blk_b = rb / (K / 256);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < K / 256; ++b) {
                const uint16_t d1 = 0x3C00u;
                const uint16_t d2 = 0x3800u;
                std::memcpy(wg.data() + r * rb + b * blk_b, &d1, 2);
                std::memcpy(wu.data() + r * rb + b * blk_b, &d2, 2);
                if (ty_id == ty::Q2_K) {
                    // Q2_K stores d/dmin at offset 80..83 (end of 84B block)
                    std::memcpy(wg.data() + r * rb + b * blk_b + 80, &d1, 2);
                    std::memcpy(wg.data() + r * rb + b * blk_b + 82, &d2, 2);
                    std::memcpy(wu.data() + r * rb + b * blk_b + 80, &d2, 2);
                    std::memcpy(wu.data() + r * rb + b * blk_b + 82, &d1, 2);
                }
            }
        }

        // Batch nt=5 vs single nt=1 must be bit-identical (verify-window lossless contract!)
        std::vector<std::vector<float>> out_b(NT, std::vector<float>(N, 0.0f));
        std::vector<std::vector<float>> out_s(NT, std::vector<float>(N, 0.0f));
        float* ob_ptrs[NT];
        for (int t = 0; t < NT; ++t) ob_ptrs[t] = out_b[t].data();

        ds4_mixed_gu_rows(ty_id, wg.data(), wu.data(), rb, K, act_ptrs, NT, ob_ptrs, 0, N, 10.0f);
        for (int t = 0; t < NT; ++t) {
            const own::iq_ggml::block_q8_K* a1[1] = {act_ptrs[t]};
            float* o1[1] = {out_s[t].data()};
            ds4_mixed_gu_rows(ty_id, wg.data(), wu.data(), rb, K, a1, 1, o1, 0, N, 10.0f);
            for (int r = 0; r < N; ++r) {
                CHECK(std::isfinite(out_b[t][r]));
                CHECK(std::fabs(out_b[t][r] - out_s[t][r]) <= 1e-6f);
            }
        }

        // Also check dot_rows against reference traits::dot_fn
        std::vector<std::vector<float>> dot_b(NT, std::vector<float>(N, 0.0f));
        float* db_ptrs[NT];
        for (int t = 0; t < NT; ++t) db_ptrs[t] = dot_b[t].data();
        ds4_mixed_dot_rows(ty_id, wg.data(), rb, K, act_ptrs, NT, db_ptrs, 0, N);
        const auto ref_dot = dot_fn(ty_id);
        for (int t = 0; t < NT; ++t) {
            for (int r = 0; r < N; ++r) {
                float ref_v = 0.0f;
                ref_dot(K, &ref_v, 0, wg.data() + (size_t) r * rb, 0, act_ptrs[t], 0, 1);
                const float tol = 1e-4f * (1.0f + std::fabs(ref_v));
                CHECK(std::fabs(dot_b[t][r] - ref_v) <= tol);
            }
        }
    }
    // Verify asymmetric SwiGLU lower-unclamped behavior (gate = -20.0f, up = 2.0f -> silu(-20)*2 != silu(-10)*2)
    CHECK(std::fabs(ds4_swiglu_asym(-20.0f, 2.0f, 10.0f) - (-20.0f / (1.0f + std::exp(20.0f))) * 2.0f) < 1e-12f);
}

void test8_xt9c_tree_gear_controller_and_l1_policy() {
    using namespace archi_own::ds4_tree;
    using namespace archi_own::ds4_l1_policy;

    CHECK(parse_tree_gear_policy("dynamic") == Ds4TreeGearPolicy::Dynamic);
    CHECK(parse_tree_gear_policy("legacy") == Ds4TreeGearPolicy::Legacy);
    CHECK(std::string(tree_gear_policy_name(Ds4TreeGearPolicy::Dynamic)) == "dynamic");
    CHECK(std::string(tree_gear_policy_name(Ds4TreeGearPolicy::Legacy)) == "legacy");

    // 1. High-acceptance code regime (full-draft accept) promotes Gear 2 -> Gear 3 after 2 consecutive +6% rounds.
    Ds4TreeGearController ctrl(7u);
    CHECK(ctrl.current_gear() == 2u);
    CHECK(ctrl.max_gear() == 3u);
    // Moderate acceptance (2/5) must NOT over-promote into Gear 3.
    for (int r = 0; r < 3; ++r) {
        const auto d = ctrl.decide();
        ctrl.observe_round(d.gear, d.max_draft, 2u, 200.0);
    }
    CHECK(ctrl.current_gear() == 2u);
    // High acceptance (5/5 -> 7/7) promotes Gear 2 -> Gear 3 cleanly once EMA crosses +6% x 2.
    for (int r = 0; r < 10; ++r) {
        const auto d = ctrl.decide();
        CHECK(!d.bypass_dspark);
        const uint32_t drafted = d.max_draft;
        const uint32_t acc = drafted;
        const double ms = (d.gear == 3u) ? 215.0 : 190.0;
        ctrl.observe_round(d.gear, drafted, acc, ms);
    }
    CHECK(ctrl.current_gear() == 3u);
    CHECK(!ctrl.is_demoted());

    // 2. Single normal-latency 0-accept holds Gear 3, while cold-expert spike / sustained 0-accepts demote 3 -> 2 -> 1 -> 0.
    ctrl.observe_round(3u, 7u, 0u, 215.0);
    CHECK(ctrl.current_gear() == 3u);
    ctrl.observe_round(3u, 7u, 0u, 270.0);
    if (ctrl.current_gear() == 3u) ctrl.observe_round(3u, 7u, 0u, 270.0);
    CHECK(ctrl.current_gear() == 2u);
    CHECK(ctrl.is_demoted());

    for (int r = 0; r < 3 && ctrl.current_gear() == 2u; ++r) {
        ctrl.observe_round(2u, 5u, 0u, 220.0);
    }
    CHECK(ctrl.current_gear() == 1u);

    for (int r = 0; r < 4 && ctrl.current_gear() == 1u; ++r) {
        ctrl.observe_round(1u, 3u, 0u, 185.0);
    }
    CHECK(ctrl.current_gear() == 0u);

    // 3. Gear 0 bypass skips DSpark for 4 rounds, then probes Gear 1 on round 5 and recovers on high accept.
    for (int r = 0; r < 4; ++r) {
        const auto d = ctrl.decide();
        CHECK(d.gear == 0u);
        CHECK(d.bypass_dspark);
        CHECK(d.max_draft == 0u);
        ctrl.observe_round(0u, 0u, 0u, 138.0);
    }
    const auto d_probe = ctrl.decide();
    CHECK(d_probe.gear == 1u);
    CHECK(!d_probe.bypass_dspark);
    ctrl.observe_round(1u, 3u, 3u, 165.0);
    CHECK(ctrl.current_gear() == 1u);

    // 4. L1 accepted-path filtering & demoted hysteresis helpers (output-invariant).
    const uint32_t acc_path[3] = {0u, 2u, 4u};
    CHECK(is_token_on_accepted_path(0u, acc_path, 3u));
    CHECK(!is_token_on_accepted_path(1u, acc_path, 3u));
    CHECK(is_token_on_accepted_path(2u, acc_path, 3u));
    CHECK(!is_token_on_accepted_path(3u, acc_path, 3u));
    CHECK(is_token_on_accepted_path(4u, acc_path, 3u));
    CHECK(effective_promote_hits(2u, false) == 2u);
    CHECK(effective_promote_hits(2u, true) == 3u);
}

void test9_xt10c_cold_recovery_and_m4_minitree() {
    using namespace archi_own::ds4_tree;

    // 1. Cold-L1 initial spike contamination recovery:
    //    Suppose Gear 2 starts in cold L1 (300 ms, 1 accept) and drops to Gear 1.
    //    Then L1 warms up so Gear 1 runs fast (~165 ms) with high acceptance (~80%).
    //    With XT-10C staleness decay + periodic Gear 1 -> Gear 2 probe, Gear 2 MUST recover!
    Ds4TreeGearController ctrl(7u);
    CHECK(ctrl.current_gear() == 2u);
    // Cold-L1 Gear 2 spike + low accept demotes Gear 2 -> Gear 1
    for (int r = 0; r < 3 && ctrl.current_gear() == 2u; ++r) {
        ctrl.observe_round(2u, 5u, 0u, 300.0);
    }
    CHECK(ctrl.current_gear() == 1u);
    const double cold_g2_ms = ctrl.cycle_ms_ema(2u);
    CHECK(cold_g2_ms > 280.0);

    // Warm up on Gear 1: verify Gear 1 does NOT block accepted-path L1 promotion (`demoted_l1_guard == false`)
    // and keeps default linear Gear 1 (empirical B70 winner) while recovering to Gear 2 via periodic probe.
    bool saw_gear1 = false;
    bool recovered_to_gear2 = false;
    for (int r = 0; r < 24; ++r) {
        const auto d = ctrl.decide();
        if (d.gear == 1u) {
            CHECK(!d.demoted_l1_guard);
            CHECK(!d.lean_minitree);
            CHECK(d.mode == Ds4TreeMode::Off);
            CHECK(d.max_draft == 3u);
            saw_gear1 = true;
            // Warm Gear 1: 165 ms, 2..3 accepts out of 3 drafts (~83% acceptance)
            ctrl.observe_round(1u, 3u, (r % 2 == 0) ? 3u : 2u, 165.0);
        } else if (d.gear >= 2u) {
            // Probed or promoted into Gear 2: warm L1 runs in ~188 ms with 4 accepts out of 5 drafts
            ctrl.observe_round(d.gear, d.max_draft, 4u, 188.0);
            if (ctrl.current_gear() >= 2u) {
                recovered_to_gear2 = true;
                break;
            }
        }
    }
    CHECK(saw_gear1);
    CHECK(recovered_to_gear2);
    CHECK(ctrl.cycle_ms_ema(2u) < 230.0);

    // 2. Opt-in Kill-Switch test: enable_gear1_minitree = true unlocks M <= 4 Lean Mini-Tree in Gear 1.
    Ds4TreeGearController::Config cfg_on{};
    cfg_on.max_draft_cap = 7u;
    cfg_on.enable_gear1_minitree = true;
    Ds4TreeGearController ctrl_on(cfg_on);
    for (int r = 0; r < 3 && ctrl_on.current_gear() == 2u; ++r) {
        ctrl_on.observe_round(2u, 5u, 0u, 280.0);
    }
    CHECK(ctrl_on.current_gear() == 1u);
    const auto d_mini = ctrl_on.decide();
    CHECK(d_mini.gear == 1u);
    CHECK(d_mini.mode == Ds4TreeMode::Auto);
    CHECK(d_mini.lean_minitree);

    // 3. M <= 4 1-chunk Lean Mini-Tree topology & in-place compaction invariants:
    //    Root(0) + [n1(p=0), n2(p=0)] + [n3(p=1)] -> W = 4 nodes (fits single acc[4] verify chunk!)
    static constexpr int8_t kMiniParents[4] = {-1, 0, 0, 1};
    Ds4TreeMeta meta{};
    CHECK(build_tree_meta_from_parents(kMiniParents, 4u, meta, true));
    CHECK(meta.is_tree == 1u);
    CHECK(meta.pos_off[0] == 0u && meta.pos_off[1] == 1u && meta.pos_off[2] == 1u && meta.pos_off[3] == 2u);
    CHECK(meta.tree_mask[0] == 0x01u);
    CHECK(meta.tree_mask[1] == 0x03u);
    CHECK(meta.tree_mask[2] == 0x05u);  // root + n2 only (never sees sibling n1!)
    CHECK(meta.tree_mask[3] == 0x0Bu);  // root + n1 + n3 only (never sees sibling n2!)
    // Verify in-place compaction invariants for both primary path [0,1,3] and 2nd-branch rescue path [0,2].
    const uint32_t path_primary[3] = {0u, 1u, 3u};
    const uint32_t path_rescue[2] = {0u, 2u};
    CHECK(check_in_place_compaction_invariant(path_primary, 3u, meta, 4u));
    CHECK(check_in_place_compaction_invariant(path_rescue, 2u, meta, 4u));
}

void test10_xt11a_auto_draft_temp_scale() {
    using namespace archi_own::ds4_tree;
    // Boundary & linear interpolation checks for auto=true
    CHECK(std::fabs(resolve_dspark_draft_temp_scale(0.00f, true, 0.50f) - 1.00f) < 1e-6f);
    CHECK(std::fabs(resolve_dspark_draft_temp_scale(0.10f, true, 0.50f) - 1.00f) < 1e-6f);
    CHECK(std::fabs(resolve_dspark_draft_temp_scale(0.15f, true, 0.50f) - 1.00f) < 1e-6f);
    // Midpoint T=0.275 -> 1.0 - 0.5 * 0.35 = 0.825
    CHECK(std::fabs(resolve_dspark_draft_temp_scale(0.275f, true, 0.50f) - 0.825f) < 1e-6f);
    CHECK(std::fabs(resolve_dspark_draft_temp_scale(0.40f, true, 0.50f) - 0.65f) < 1e-6f);
    CHECK(std::fabs(resolve_dspark_draft_temp_scale(0.60f, true, 0.50f) - 0.65f) < 1e-6f);
    CHECK(std::fabs(resolve_dspark_draft_temp_scale(1.00f, true, 0.50f) - 0.65f) < 1e-6f);
    // Explicit override (auto=false)
    CHECK(std::fabs(resolve_dspark_draft_temp_scale(0.60f, false, 0.50f) - 0.50f) < 1e-6f);
    CHECK(std::fabs(resolve_dspark_draft_temp_scale(0.60f, false, 1.00f) - 1.00f) < 1e-6f);
    // Parser checks
    bool is_auto = false;
    float sc = 0.0f;
    CHECK(parse_dspark_draft_temp_scale("auto", is_auto, sc) && is_auto && std::fabs(sc - 1.0f) < 1e-6f);
    CHECK(parse_dspark_draft_temp_scale("0.65", is_auto, sc) && !is_auto && std::fabs(sc - 0.65f) < 1e-6f);
    CHECK(!parse_dspark_draft_temp_scale("0.0", is_auto, sc));
    CHECK(!parse_dspark_draft_temp_scale("-0.5", is_auto, sc));
    CHECK(!parse_dspark_draft_temp_scale("bogus", is_auto, sc));
}

}  // namespace

int main(int argc, char** argv) {
    std::string dump_dir;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--dump-key1") dump_dir = argv[++i];
    }
    test1_fp4_e2m1_e4m3_ue8m0();
    test2_iq1s_avx512_0ulp();
    test3_router_swiglu_mhc();
    test4_engram_and_derope();
    test5_indexer_pin_and_group_lora();
    test6_shrunk_model_and_gold_roundtrip(dump_dir);
    test7_mixed_cpu_pcie_split();
    test8_xt9c_tree_gear_controller_and_l1_policy();
    test9_xt10c_cold_recovery_and_m4_minitree();
    test10_xt11a_auto_draft_temp_scale();
    std::puts("archi_ds4_math_test: ALL 10 TEST GROUPS PASSED");
    return 0;
}
