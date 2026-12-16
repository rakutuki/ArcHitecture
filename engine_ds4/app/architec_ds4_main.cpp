// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_ds4/app/architec_ds4_main.cpp - Phase DS-3 Xe2 SYCL CLI `architec-ds4.exe` for DeepSeek-V4.1-Flash-1214.
//
// Supported verification & benchmark modes:
//   * --selftest                          : Quick SYCL kernel smoke test (FP4, mHC, Radix Top-K, Coarse sort_asc)
//   * --parity-check <.ds4gold>           : Mode 2 free-running G-DS2 KL parity & 8-Tap comparison against Oracle
//   * --parity-pin-discrete               : Mode 1 discrete-pinned parity (pins Router Top-6 & Indexer Top-K)
//   * --check-prefill-vs-decode <tok.txt> : Prefill vs sequential 1-token Decode parity over last N tokens (default 32)
//   * --train-profile <t1,t2,...>         : Multi-sequence calibration to emit learned STRP v1 (--expert-profile-save)
//   * --verify-dspark-lossless <tok.txt>  : Verify 100.0% greedy token-ID match between DSpark OFF and DSpark ON
//   * --bench-decode <tok.txt>            : Decode tok/s (DSpark OFF or ON) + Prefill + L1/L2/L3 + WS/swap check
//   * --bench-prefill <tok.txt>           : Long-context chunk Prefill TTFT / tok/s (CED L21..39 tail pruning)
//   * --out-json <path>                   : Machine-readable JSON report
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../core/ds4_engine.hpp"
#include "runtime/eviction_guard_b70.hpp"

namespace {

bool load_int_list(const std::string& path, std::vector<int32_t>& out, std::string& err) {
    std::ifstream f(path);
    if (!f) { err = "cannot open token file: " + path; return false; }
    out.clear();
    int64_t v = 0;
    while (f >> v) out.push_back((int32_t) v);
    if (out.empty()) { err = "empty token file: " + path; return false; }
    return true;
}

int run_sycl_selftest() {
    using namespace archi_own::ds4_sycl;
    using namespace archi_own::ds4_fp4;
    using namespace archi_own::ds4_math;
    try {
        auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
        sycl::queue q(dev, sycl::property::queue::in_order{});
        std::fprintf(stderr, "[ds4-selftest] device=%s\n", dev.get_info<sycl::info::device::name>().c_str());

        // 1. FP4 compress_kv + indexer_k SYCL vs CPU exact parity
        {
            std::vector<float> kv_in(2 * 512), ik_in(2 * 128);
            for (size_t i = 0; i < kv_in.size(); ++i) kv_in[i] = std::sin((float) i * 0.13f) * 2.5f;
            for (size_t i = 0; i < ik_in.size(); ++i) ik_in[i] = std::cos((float) i * 0.17f) * 1.8f;

            Csa2SourceKvCache cache{};
            if (!cache.alloc(q, 4u, 2)) { std::fprintf(stderr, "FAIL: cache.alloc\n"); return 1; }
            float* d_kv = sycl::malloc_device<float>(kv_in.size(), q);
            float* d_ik = sycl::malloc_device<float>(ik_in.size(), q);
            q.memcpy(d_kv, kv_in.data(), kv_in.size() * sizeof(float));
            q.memcpy(d_ik, ik_in.data(), ik_in.size() * sizeof(float));
            launch_quant_compress_kv_fp4(q, d_kv, cache, 0u, 2u);
            launch_quant_indexer_k_fp4(q, d_ik, cache, 0u, 2u);

            std::vector<uint8_t> g_kvd(2 * 256), g_kvs(2 * 32), g_ikd(2 * 64), g_iks(2 * 4);
            q.memcpy(g_kvd.data(), cache.fp4_kv_data, g_kvd.size());
            q.memcpy(g_kvs.data(), cache.fp4_kv_scale, g_kvs.size());
            q.memcpy(g_ikd.data(), cache.idx_k_data, g_ikd.size());
            q.memcpy(g_iks.data(), cache.idx_k_scale, g_iks.size());
            q.wait();

            for (size_t e = 0; e < 2; ++e) {
                uint8_t c_kvd[256], c_kvs[32], c_ikd[64], c_iks[4];
                quantize_compress_kv_512(kv_in.data() + e * 512, c_kvd, c_kvs);
                quantize_indexer_k_128(ik_in.data() + e * 128, c_ikd, c_iks);
                if (std::memcmp(c_kvd, g_kvd.data() + e * 256, 256) != 0 ||
                    std::memcmp(c_kvs, g_kvs.data() + e * 32, 32) != 0 ||
                    std::memcmp(c_ikd, g_ikd.data() + e * 64, 64) != 0 ||
                    std::memcmp(c_iks, g_iks.data() + e * 4, 4) != 0) {
                    std::fprintf(stderr, "FAIL: FP4 SYCL vs CPU bit mismatch at entry %zu\n", e);
                    return 1;
                }
            }
            sycl::free(d_kv, q);
            sycl::free(d_ik, q);
            cache.free(q);
            std::fprintf(stderr, "[ds4-selftest] [PASS] FP4 compress_kv & indexer_k 0-bit match\n");
        }

        // 2. GPU Radix Top-K exact set match vs CPU partial_sort (N=4096, K=512, including ties & negative values)
        {
            const uint32_t N = 4096u, K = 512u;
            std::vector<float> scores(N);
            for (uint32_t i = 0; i < N; ++i) {
                scores[i] = (i % 17 == 0) ? 0.5f : std::sin((float) i * 0.31f) * 10.0f;
            }
            float* d_sc = sycl::malloc_device<float>(N, q);
            int32_t* d_ids = sycl::malloc_device<int32_t>(K, q);
            int32_t* d_cnt = sycl::malloc_device<int32_t>(1, q);
            q.memcpy(d_sc, scores.data(), N * sizeof(float));
            launch_radix_topk_gpu(q, d_sc, nullptr, d_ids, d_cnt, 1u, N, K, 0, 0, 1, 8u, N);
            std::vector<int32_t> got_ids(K);
            int32_t got_cnt = 0;
            q.memcpy(got_ids.data(), d_ids, K * sizeof(int32_t));
            q.memcpy(&got_cnt, d_cnt, sizeof(int32_t));
            q.wait();

            std::vector<std::pair<float, int32_t>> ref(N);
            for (uint32_t i = 0; i < N; ++i) ref[i] = {scores[i], (int32_t) i};
            std::partial_sort(ref.begin(), ref.begin() + K, ref.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            std::vector<int32_t> ref_ids(K);
            for (uint32_t i = 0; i < K; ++i) ref_ids[i] = ref[i].second;
            std::sort(ref_ids.begin(), ref_ids.end());
            std::sort(got_ids.begin(), got_ids.end());
            if (got_cnt != (int32_t) K || ref_ids != got_ids) {
                std::fprintf(stderr, "FAIL: RadixTopK mismatch (cnt=%d)\n", got_cnt);
                return 1;
            }
            sycl::free(d_sc, q);
            sycl::free(d_ids, q);
            sycl::free(d_cnt, q);
            std::fprintf(stderr, "[ds4-selftest] [PASS] GPU 3-pass Radix Top-K (4096 -> 512) exact tie-break match\n");
        }

        // 2b. Step DS3-0: Coarse Radix Top-K (2500 -> 2048) with in-SLM Bitonic sort_asc=true under heavy 0.0f ties
        {
            const uint32_t N = 2500u, K = 2048u;
            std::vector<float> scores(N, 0.0f);
            for (uint32_t i = 0; i < N; ++i) {
                // Create ~70% exact 0.0f ties (matching ReLU sparsity) + positive scores + latest block Pin
                if ((i % 3u) == 0u) scores[i] = (float) ((i * 37u) % 101u) * 0.01f;
            }
            scores[N - 1u] += 1e30f;  // P0-1 latest block Pin
            std::vector<int32_t> ord(N);
            for (uint32_t i = 0; i < N; ++i) ord[i] = (int32_t) i;
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int32_t a, int32_t b) {
                if (scores[a] != scores[b]) return scores[a] > scores[b];
                return a < b;
            });
            std::vector<int32_t> ref_ids(ord.begin(), ord.begin() + K);
            std::sort(ref_ids.begin(), ref_ids.end());

            float* d_sc = sycl::malloc_device<float>(N, q);
            int32_t* d_ids = sycl::malloc_device<int32_t>(K, q);
            int32_t* d_cnt = sycl::malloc_device<int32_t>(1, q);
            q.memcpy(d_sc, scores.data(), N * sizeof(float));
            launch_radix_topk_gpu(q, d_sc, nullptr, d_ids, d_cnt, 1u, N, K, 0, /*count_mode=*/0, 1, 8u, N,
                                  /*sort_asc=*/true);
            std::vector<int32_t> got_ids(K);
            int32_t got_cnt = 0;
            q.memcpy(got_ids.data(), d_ids, K * sizeof(int32_t));
            q.memcpy(&got_cnt, d_cnt, sizeof(int32_t));
            q.wait();
            sycl::free(d_sc, q);
            sycl::free(d_ids, q);
            sycl::free(d_cnt, q);
            if (got_cnt != (int32_t) K || got_ids != ref_ids) {
                std::fprintf(stderr, "FAIL: Coarse RadixTopK sort_asc=true mismatch (cnt=%d)\n", got_cnt);
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Coarse Radix Top-K (2500 -> 2048, sort_asc=true) exact ascending match\n");
        }

        // 3. Single-Pass mHC 20-iter Sinkhorn + comb[j][i] residual update SYCL vs CPU
        {
            const uint32_t HC = 4u, D = 64u, n = HC * D;
            std::vector<float> H(n), sub(D), fn(24 * n), base(24), sc(3);
            for (uint32_t i = 0; i < n; ++i) H[i] = std::sin((float) i * 0.07f);
            for (uint32_t i = 0; i < D; ++i) sub[i] = std::cos((float) i * 0.11f);
            for (uint32_t i = 0; i < 24 * n; ++i) fn[i] = std::sin((float) i * 0.013f) * 0.05f;
            for (uint32_t i = 0; i < 24; ++i) base[i] = ((float) i - 12.0f) * 0.02f;
            sc[0] = 0.25f; sc[1] = 0.5f; sc[2] = 0.3f;

            MhcMix cpu_mix{};
            mhc_compute_mix(H.data(), HC, D, fn.data(), base.data(), sc.data(), 1e-20f, 1e-6f, 20u, cpu_mix);
            std::vector<float> H_cpu = H;
            mhc_update_residual(H_cpu.data(), sub.data(), cpu_mix, HC, D);

            float* d_H = sycl::malloc_device<float>(n, q);
            float* d_sub = sycl::malloc_device<float>(D, q);
            float* d_fn = sycl::malloc_device<float>(24 * n, q);
            float* d_base = sycl::malloc_device<float>(24, q);
            float* d_sc = sycl::malloc_device<float>(3, q);
            float* d_pre = sycl::malloc_device<float>(HC, q);
            float* d_post = sycl::malloc_device<float>(HC, q);
            float* d_comb = sycl::malloc_device<float>(HC * HC, q);
            q.memcpy(d_H, H.data(), n * sizeof(float));
            q.memcpy(d_sub, sub.data(), D * sizeof(float));
            q.memcpy(d_fn, fn.data(), 24 * n * sizeof(float));
            q.memcpy(d_base, base.data(), 24 * sizeof(float));
            q.memcpy(d_sc, sc.data(), 3 * sizeof(float));
            launch_mhc_compute_mix(q, d_H, d_fn, d_base, d_sc, d_pre, d_post, d_comb, 1u, n, 1e-20f, 1e-6f, 20u);
            launch_mhc_update_residual(q, d_H, d_sub, d_post, d_comb, 1u, D);
            std::vector<float> H_gpu(n);
            q.memcpy(H_gpu.data(), d_H, n * sizeof(float)).wait();

            const auto m = archi_own::ds4_gold::compare_f32_vectors(H_cpu.data(), H_gpu.data(), n);
            sycl::free(d_H, q); sycl::free(d_sub, q); sycl::free(d_fn, q); sycl::free(d_base, q);
            sycl::free(d_sc, q); sycl::free(d_pre, q); sycl::free(d_post, q); sycl::free(d_comb, q);
            if (m.max_abs > 1e-5 || m.cos_sim < 0.999999) {
                std::fprintf(stderr, "FAIL: mHC SYCL vs CPU max_abs=%.3e cos=%.8f\n", m.max_abs, m.cos_sim);
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Single-Pass mHC 20-iter Sinkhorn + comb[j][i] (max_abs=%.2e)\n", m.max_abs);
        }

        // 4. Phase DS-3.5: Compile-time specialized Q6_K SIMD16 GEMV + Grouped Q6_K vs CPU reference
        {
            const uint32_t N = 64u, K = 512u, T = 3u;
            const size_t rb = own::cpu::traits::row_size(14, (int64_t) K);  // Q6_K = 210 B per 256
            std::vector<uint8_t> w_raw(N * rb);
            std::vector<float> x_h(T * K), w_f32(N * K), ref_y(T * N, 0.0f);
            for (size_t i = 0; i < w_raw.size(); ++i) w_raw[i] = (uint8_t) ((i * 73u + 19u) & 0xFFu);
            // Set valid small FP16 scales in block_q6_K.d (bytes [208..209] of each 210 B block) -> 0x2C00 = 0.0625
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t sb = 0; sb < K / 256u; ++sb) {
                    uint8_t* blk = w_raw.data() + (size_t) r * rb + (size_t) sb * 210u;
                    blk[208] = 0x00u;
                    blk[209] = 0x2Cu;
                }
                own::cpu::traits::to_float(14, w_raw.data() + (size_t) r * rb, w_f32.data() + (size_t) r * K, (int64_t) K);
            }
            for (size_t i = 0; i < x_h.size(); ++i) x_h[i] = std::sin((float) i * 0.09f) * 0.5f;
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t r = 0; r < N; ++r) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < K; ++k) s += (double) x_h[t * K + k] * (double) w_f32[r * K + k];
                    ref_y[t * N + r] = (float) s;
                }
            }
            uint8_t* d_w = sycl::malloc_device<uint8_t>(w_raw.size(), q);
            float* d_x = sycl::malloc_device<float>(x_h.size(), q);
            float* d_y = sycl::malloc_device<float>(T * N, q);
            q.memcpy(d_w, w_raw.data(), w_raw.size());
            q.memcpy(d_x, x_h.data(), x_h.size() * sizeof(float));
            launch_ds4_matmul(q, d_w, rb, 14, d_x, d_y, T, N, K, K, N, false, nullptr, false);
            std::vector<float> got_y(T * N);
            q.memcpy(got_y.data(), d_y, got_y.size() * sizeof(float)).wait();
            const auto mq = archi_own::ds4_gold::compare_f32_vectors(ref_y.data(), got_y.data(), ref_y.size());
            if (mq.rel_l2 > 1e-5 || mq.cos_sim < 0.999999) {
                std::fprintf(stderr, "FAIL: Q6_K SIMD16 GEMV parity rel_l2=%.3e cos=%.8f\n", mq.rel_l2, mq.cos_sim);
                return 1;
            }
            // Verify Grouped Q6_K (2 groups of N/2 x K/2) matches individual GEMV
            const uint32_t G = 2u, N_g = N / 2u, K_g = K / 2u;
            const size_t rb_g = own::cpu::traits::row_size(14, (int64_t) K_g);
            std::vector<float> ref_g(T * N, 0.0f);
            for (uint32_t g = 0; g < G; ++g) {
                for (uint32_t r = 0; r < N_g; ++r) {
                    std::vector<float> wr(K_g);
                    own::cpu::traits::to_float(14, w_raw.data() + ((size_t) g * N_g + r) * rb_g, wr.data(), (int64_t) K_g);
                    for (uint32_t t = 0; t < T; ++t) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K_g; ++k) s += (double) x_h[t * K + g * K_g + k] * (double) wr[k];
                        ref_g[t * N + g * N_g + r] = (float) s;
                    }
                }
            }
            if (!launch_grouped_ds4_gemv(q, d_w, rb_g, 14, d_x, d_y, T, G, N_g, K_g, K, N)) {
                std::fprintf(stderr, "FAIL: launch_grouped_ds4_gemv returned false for Q6_K\n");
                return 1;
            }
            q.memcpy(got_y.data(), d_y, got_y.size() * sizeof(float)).wait();
            const auto mg = archi_own::ds4_gold::compare_f32_vectors(ref_g.data(), got_y.data(), ref_g.size());
            sycl::free(d_w, q); sycl::free(d_x, q); sycl::free(d_y, q);
            if (mg.rel_l2 > 1e-5 || mg.cos_sim < 0.999999) {
                std::fprintf(stderr, "FAIL: Grouped Q6_K GEMV parity rel_l2=%.3e cos=%.8f\n", mg.rel_l2, mg.cos_sim);
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Specialized SIMD16 Q6_K & Grouped Q6_K GEMV (rel_l2=%.2e / %.2e)\n",
                         mq.rel_l2, mg.rel_l2);
        }

        // 5. Phase DS-3.5: Layer-Batched Multi-Expert 3-kernel fusion (IQ2_XXS/IQ1_S) 0-ULP nt=1 vs nt=5 determinism
        {
            const uint32_t D = 256u, d_ff = 256u, tc_win = 5u;
            const int32_t gu_ty = 16, d_ty = 19;  // IQ2_XXS (66 B) + IQ1_S (50 B)
            const size_t gu_rb = own::cpu::traits::row_size(gu_ty, (int64_t) D);
            const size_t d_rb = own::cpu::traits::row_size(d_ty, (int64_t) d_ff);
            const size_t up_off = (size_t) d_ff * gu_rb;
            const size_t down_off = 2u * up_off;
            const size_t blob_bytes = down_off + (size_t) D * d_rb;

            std::vector<uint8_t> b0(blob_bytes), b1(blob_bytes);
            for (size_t i = 0; i < blob_bytes; ++i) {
                b0[i] = (uint8_t) ((i * 37u + 11u) & 0xFFu);
                b1[i] = (uint8_t) ((i * 53u + 29u) & 0xFFu);
            }
            // Fix FP16 block scales `d` at byte 0..1 of each block (IQ2_XXS=66 B, IQ1_S=50 B) to 0x2C00 (0.0625)
            auto fix_scales = [&](std::vector<uint8_t>& b) {
                for (size_t off = 0; off < down_off; off += 66u) { b[off] = 0x00u; b[off + 1] = 0x2Cu; }
                for (size_t off = down_off; off < blob_bytes; off += 50u) { b[off] = 0x00u; b[off + 1] = 0x2Cu; }
            };
            fix_scales(b0); fix_scales(b1);

            std::vector<float> x_h(tc_win * D);
            for (size_t i = 0; i < x_h.size(); ++i) x_h[i] = std::cos((float) i * 0.13f) * 0.4f;

            uint8_t* d_b0 = sycl::malloc_device<uint8_t>(blob_bytes, q);
            uint8_t* d_b1 = sycl::malloc_device<uint8_t>(blob_bytes, q);
            float* d_x = sycl::malloc_device<float>(x_h.size(), q);
            float* d_act = sycl::malloc_device<float>(16u * d_ff, q);
            float* d_out = sycl::malloc_device<float>(16u * D, q);
            float* d_sub_win = sycl::malloc_device<float>(tc_win * D, q);
            float* d_sub_one = sycl::malloc_device<float>(D, q);
            Ds4ExpertTaskDesc* d_tasks = sycl::malloc_device<Ds4ExpertTaskDesc>(2, q);
            q.memcpy(d_b0, b0.data(), blob_bytes);
            q.memcpy(d_b1, b1.data(), blob_bytes);
            q.memcpy(d_x, x_h.data(), x_h.size() * sizeof(float));
            q.memset(d_sub_win, 0, tc_win * D * sizeof(float));
            q.memset(d_sub_one, 0, D * sizeof(float));

            // Multi-token verify window (nt=5 on exp 0, nt=3 on exp 1; token 2 appears in both!)
            Ds4ExpertTaskDesc h_win[2]{};
            h_win[0].blob = d_b0; h_win[0].nt = 5; h_win[0].out_slot_base = 0;
            for (int c = 0; c < 5; ++c) { h_win[0].tids[c] = c; h_win[0].twts[c] = 0.25f + 0.05f * c; }
            h_win[1].blob = d_b1; h_win[1].nt = 3; h_win[1].out_slot_base = 5;
            h_win[1].tids[0] = 0; h_win[1].tids[1] = 2; h_win[1].tids[2] = 4;
            h_win[1].twts[0] = 0.6f; h_win[1].twts[1] = 0.7f; h_win[1].twts[2] = 0.8f;
            q.memcpy(d_tasks, h_win, sizeof(h_win));
            if (!launch_batched_experts_f32(q, d_tasks, 2u, 5u, tc_win, d_x, d_act, d_out, d_sub_win,
                                            D, d_ff, gu_ty, gu_rb, up_off, d_ty, d_rb, down_off, 10.0f)) {
                std::fprintf(stderr, "FAIL: launch_batched_experts_f32 (win) returned false\n");
                return 1;
            }
            std::vector<float> got_win(tc_win * D);
            q.memcpy(got_win.data(), d_sub_win, got_win.size() * sizeof(float)).wait();

            // Single-token decode (MAX_NT=1) for token 2 alone (both exp 0 & exp 1 in same ascending order!)
            Ds4ExpertTaskDesc h_one[2]{};
            h_one[0].blob = d_b0; h_one[0].nt = 1; h_one[0].out_slot_base = 0; h_one[0].tids[0] = 0; h_one[0].twts[0] = 0.35f;
            h_one[1].blob = d_b1; h_one[1].nt = 1; h_one[1].out_slot_base = 1; h_one[1].tids[0] = 0; h_one[1].twts[0] = 0.7f;
            q.memcpy(d_tasks, h_one, sizeof(h_one));
            if (!launch_batched_experts_f32(q, d_tasks, 2u, 1u, 1u, d_x + 2u * D, d_act, d_out, d_sub_one,
                                            D, d_ff, gu_ty, gu_rb, up_off, d_ty, d_rb, down_off, 10.0f)) {
                std::fprintf(stderr, "FAIL: launch_batched_experts_f32 (one) returned false\n");
                return 1;
            }
            std::vector<float> got_one(D);
            q.memcpy(got_one.data(), d_sub_one, got_one.size() * sizeof(float)).wait();
            const bool bit_exact = (std::memcmp(got_win.data() + 2u * D, got_one.data(), D * sizeof(float)) == 0);
            sycl::free(d_b0, q); sycl::free(d_b1, q); sycl::free(d_x, q); sycl::free(d_act, q);
            sycl::free(d_out, q); sycl::free(d_sub_win, q); sycl::free(d_sub_one, q); sycl::free(d_tasks, q);
            if (!bit_exact) {
                const auto md = archi_own::ds4_gold::compare_f32_vectors(got_one.data(), got_win.data() + 2u * D, D);
                std::fprintf(stderr, "FAIL: BatchedExpert nt=1 vs nt=5 NOT 0-ULP! max_abs=%.3e\n", md.max_abs);
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] BatchedExpert 3-kernel fusion (IQ2_XXS+IQ1_S) nt=1 vs nt=5 0-ULP BIT-EXACT\n");
        }

        // Test 6: Ds4CpuPool 16-thread lock-free spin stress test across varying nt (1..64, partial & full active)
        {
            archi_ds4::Ds4CpuPool pool;
            pool.start(16);
            std::vector<int> marks(64, 0);
            for (int iter = 0; iter < 5000; ++iter) {
                const int total = 1 + (iter % 23);
                std::fill(marks.begin(), marks.begin() + total, 0);
                pool.parallel_for_range(total, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) marks[(size_t) r] = r + iter + 1;
                });
                for (int r = 0; r < total; ++r) {
                    if (marks[(size_t) r] != r + iter + 1) {
                        std::fprintf(stderr, "[ds4-selftest] FAIL: Ds4CpuPool mismatch at iter=%d r=%d\n", iter, r);
                        return 1;
                    }
                }
            }
            pool.stop();
            std::fprintf(stderr, "[ds4-selftest] [PASS] Ds4CpuPool 16-thread x 5000 partial/full dispatches\n");
        }

        // Test 7: Phase DS-3.6 4-in-1 mHC boundary fusion (update + pre_prev + collapse + rms_norm) parity & T=1 vs T=5 0-ULP
        {
            const uint32_t T = 5u, HC = 4u, D = 5120u;
            std::vector<float> H0((size_t) T * HC * D), sub((size_t) T * D);
            std::vector<float> post((size_t) T * HC), comb((size_t) T * HC * HC), mpre((size_t) T * HC), nw(D);
            for (size_t i = 0; i < H0.size(); ++i) H0[i] = std::sin((float) i * 0.017f) * 0.6f;
            for (size_t i = 0; i < sub.size(); ++i) sub[i] = std::cos((float) i * 0.023f) * 0.4f;
            for (size_t i = 0; i < post.size(); ++i) post[i] = 0.5f + 0.1f * (float) (i % 4u);
            for (size_t i = 0; i < comb.size(); ++i) comb[i] = 0.25f + 0.01f * (float) (i % 7u);
            for (size_t i = 0; i < mpre.size(); ++i) mpre[i] = 0.2f + 0.05f * (float) (i % 4u);
            for (uint32_t d = 0; d < D; ++d) nw[d] = 0.8f + 0.3f * std::sin((float) d * 0.03f);

            float* d_H_sep = sycl::malloc_device<float>(H0.size(), q);
            float* d_H_fus = sycl::malloc_device<float>(H0.size(), q);
            float* d_H_one = sycl::malloc_device<float>(HC * D, q);
            float* d_sub = sycl::malloc_device<float>(sub.size(), q);
            float* d_post = sycl::malloc_device<float>(post.size(), q);
            float* d_comb = sycl::malloc_device<float>(comb.size(), q);
            float* d_mpre = sycl::malloc_device<float>(mpre.size(), q);
            float* d_pp_sep = sycl::malloc_device<float>(mpre.size(), q);
            float* d_pp_fus = sycl::malloc_device<float>(mpre.size(), q);
            float* d_pp_one = sycl::malloc_device<float>(HC, q);
            float* d_nw = sycl::malloc_device<float>(D, q);
            float* d_xin = sycl::malloc_device<float>(sub.size(), q);
            float* d_y_sep = sycl::malloc_device<float>(sub.size(), q);
            float* d_y_fus = sycl::malloc_device<float>(sub.size(), q);
            float* d_y_one = sycl::malloc_device<float>(D, q);

            q.memcpy(d_H_sep, H0.data(), H0.size() * sizeof(float));
            q.memcpy(d_H_fus, H0.data(), H0.size() * sizeof(float));
            q.memcpy(d_H_one, H0.data() + 2u * HC * D, HC * D * sizeof(float));
            q.memcpy(d_sub, sub.data(), sub.size() * sizeof(float));
            q.memcpy(d_post, post.data(), post.size() * sizeof(float));
            q.memcpy(d_comb, comb.data(), comb.size() * sizeof(float));
            q.memcpy(d_mpre, mpre.data(), mpre.size() * sizeof(float));
            q.memcpy(d_nw, nw.data(), D * sizeof(float));

            // Separate reference path (4 commands)
            launch_mhc_update_residual(q, d_H_sep, d_sub, d_post, d_comb, T, D);
            q.memcpy(d_pp_sep, d_mpre, mpre.size() * sizeof(float));
            launch_mhc_collapse(q, d_H_sep, d_pp_sep, d_xin, T, HC, D);
            launch_rms_norm_rows(q, d_xin, d_nw, d_y_sep, T, D, 1e-20f);

            // Fused 4-in-1 path (1 kernel, T=5)
            launch_mhc_update_collapse_rms_norm(q, d_H_fus, d_sub, d_post, d_comb, d_mpre, d_pp_fus, d_nw, d_y_fus, d_xin, T, D, 1e-20f);

            // Fused 4-in-1 path (T=1 for token 2 alone)
            launch_mhc_update_collapse_rms_norm(q, d_H_one, d_sub + 2u * D, d_post + 2u * HC, d_comb + 2u * HC * HC,
                                                d_mpre + 2u * HC, d_pp_one, d_nw, d_y_one, d_xin, 1u, D, 1e-20f);

            std::vector<float> h_sep(H0.size()), h_fus(H0.size()), y_sep(sub.size()), y_fus(sub.size()), y_one(D);
            std::vector<float> pp_sep(mpre.size()), pp_fus(mpre.size());
            q.memcpy(h_sep.data(), d_H_sep, H0.size() * sizeof(float));
            q.memcpy(h_fus.data(), d_H_fus, H0.size() * sizeof(float));
            q.memcpy(y_sep.data(), d_y_sep, sub.size() * sizeof(float));
            q.memcpy(y_fus.data(), d_y_fus, sub.size() * sizeof(float));
            q.memcpy(y_one.data(), d_y_one, D * sizeof(float));
            q.memcpy(pp_sep.data(), d_pp_sep, mpre.size() * sizeof(float));
            q.memcpy(pp_fus.data(), d_pp_fus, mpre.size() * sizeof(float));
            q.wait();

            const auto mh = archi_own::ds4_gold::compare_f32_vectors(h_sep.data(), h_fus.data(), H0.size());
            const auto my = archi_own::ds4_gold::compare_f32_vectors(y_sep.data(), y_fus.data(), sub.size());
            const bool pp_ok = (std::memcmp(pp_sep.data(), pp_fus.data(), mpre.size() * sizeof(float)) == 0);
            const bool zero_ulp_t1_t5 = (std::memcmp(y_fus.data() + 2u * D, y_one.data(), D * sizeof(float)) == 0);

            sycl::free(d_H_sep, q); sycl::free(d_H_fus, q); sycl::free(d_H_one, q);
            sycl::free(d_sub, q); sycl::free(d_post, q); sycl::free(d_comb, q); sycl::free(d_mpre, q);
            sycl::free(d_pp_sep, q); sycl::free(d_pp_fus, q); sycl::free(d_pp_one, q);
            sycl::free(d_nw, q); sycl::free(d_xin, q); sycl::free(d_y_sep, q); sycl::free(d_y_fus, q); sycl::free(d_y_one, q);

            if (mh.max_abs > 1e-6 || my.max_abs > 1e-5 || !pp_ok || !zero_ulp_t1_t5) {
                std::fprintf(stderr, "FAIL: MhcUpdateCollapseRmsNorm H=%.2e Y=%.2e pp=%d 0ulp=%d\n",
                             mh.max_abs, my.max_abs, pp_ok ? 1 : 0, zero_ulp_t1_t5 ? 1 : 0);
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Fused 4-in-1 mHC boundary (max_abs=%.2e, T=1 vs T=5 0-ULP BIT-EXACT)\n",
                         my.max_abs);
        }

        // Test 8: Phase DS-3.6 Fused Shared Expert Gate+Up+AsymSwiGLU (Q8_0 & Q5_K) parity & T=1 vs T=5 0-ULP
        {
            const uint32_t N = 128u, K = 512u, T = 5u;
            std::vector<float> x_h((size_t) T * K);
            for (size_t i = 0; i < x_h.size(); ++i) x_h[i] = std::sin((float) i * 0.11f) * 0.5f;
            float* d_x = sycl::malloc_device<float>(x_h.size(), q);
            float* d_g = sycl::malloc_device<float>((size_t) T * N, q);
            float* d_u = sycl::malloc_device<float>((size_t) T * N, q);
            float* d_fus = sycl::malloc_device<float>((size_t) T * N, q);
            float* d_one = sycl::malloc_device<float>(N, q);
            q.memcpy(d_x, x_h.data(), x_h.size() * sizeof(float));

            for (int32_t ty : {8, 13}) {  // Q8_0 (30 layers) and Q5_K (10 layers)
                const size_t rb = own::cpu::traits::row_size(ty, (int64_t) K);
                std::vector<uint8_t> wg((size_t) N * rb), wu((size_t) N * rb);
                for (size_t i = 0; i < wg.size(); ++i) {
                    wg[i] = (uint8_t) ((i * 41u + 7u) & 0xFFu);
                    wu[i] = (uint8_t) ((i * 67u + 13u) & 0xFFu);
                }
                if (ty == 8) {
                    for (size_t off = 0; off < wg.size(); off += 34u) {
                        wg[off] = 0x00u; wg[off + 1] = 0x2Cu;
                        wu[off] = 0x00u; wu[off + 1] = 0x2Cu;
                    }
                } else {
                    for (size_t off = 0; off < wg.size(); off += 176u) {
                        wg[off] = 0x00u; wg[off + 1] = 0x2Cu; wg[off + 2] = 0x00u; wg[off + 3] = 0x28u;
                        wu[off] = 0x00u; wu[off + 1] = 0x2Cu; wu[off + 2] = 0x00u; wu[off + 3] = 0x28u;
                    }
                }
                uint8_t* d_wg = sycl::malloc_device<uint8_t>(wg.size(), q);
                uint8_t* d_wu = sycl::malloc_device<uint8_t>(wu.size(), q);
                q.memcpy(d_wg, wg.data(), wg.size());
                q.memcpy(d_wu, wu.data(), wu.size());

                // Separate 3-kernel reference
                launch_ds4_matmul(q, d_wg, rb, ty, d_x, d_g, T, N, K, K, N, false, nullptr, false);
                launch_ds4_matmul(q, d_wu, rb, ty, d_x, d_u, T, N, K, K, N, false, nullptr, false);
                launch_swiglu_asym(q, d_g, d_u, d_g, (size_t) T * N, 10.0f);

                // Fused 1-kernel T=5 and T=1 (token 3)
                if (!launch_fused_gate_up_swiglu(q, d_wg, d_wu, rb, ty, d_x, d_fus, T, N, K, K, N, 10.0f) ||
                    !launch_fused_gate_up_swiglu(q, d_wg, d_wu, rb, ty, d_x + 3u * K, d_one, 1u, N, K, K, N, 10.0f)) {
                    std::fprintf(stderr, "FAIL: launch_fused_gate_up_swiglu returned false for ty=%d\n", ty);
                    return 1;
                }
                std::vector<float> y_sep((size_t) T * N), y_fus((size_t) T * N), y_one(N);
                q.memcpy(y_sep.data(), d_g, y_sep.size() * sizeof(float));
                q.memcpy(y_fus.data(), d_fus, y_fus.size() * sizeof(float));
                q.memcpy(y_one.data(), d_one, N * sizeof(float));
                q.wait();
                sycl::free(d_wg, q);
                sycl::free(d_wu, q);

                const auto ms = archi_own::ds4_gold::compare_f32_vectors(y_sep.data(), y_fus.data(), y_sep.size());
                const bool zero_ulp = (std::memcmp(y_fus.data() + 3u * N, y_one.data(), N * sizeof(float)) == 0);
                if (ms.rel_l2 > 1e-6 || !zero_ulp) {
                    std::fprintf(stderr, "FAIL: FusedGateUpSwiglu ty=%d rel_l2=%.3e 0ulp=%d\n", ty, ms.rel_l2, zero_ulp ? 1 : 0);
                    return 1;
                }
            }
            sycl::free(d_x, q); sycl::free(d_g, q); sycl::free(d_u, q); sycl::free(d_fus, q); sycl::free(d_one, q);
            std::fprintf(stderr, "[ds4-selftest] [PASS] Fused Shared Expert Gate+Up+SwiGLU (Q8_0 & Q5_K, T=1 vs T=5 0-ULP BIT-EXACT)\n");
        }

        // Test 9: Phase DS-3.6 4096B-aligned Pinned Host USM + Win32 FILE_FLAG_NO_BUFFERING Direct I/O -> GPU DMA
        {
#if defined(_WIN32)
            constexpr size_t kSz = 65536u;
            uint8_t* h_pin = static_cast<uint8_t*>(sycl::aligned_alloc_host(4096u, kSz, q));
            if (!h_pin || ((reinterpret_cast<uintptr_t>(h_pin) & 4095u) != 0u)) {
                std::fprintf(stderr, "FAIL: sycl::aligned_alloc_host(4096) alignment violation\n");
                return 1;
            }
            std::vector<uint8_t> pattern(kSz);
            for (size_t i = 0; i < kSz; ++i) pattern[i] = (uint8_t) ((i * 131u + 17u) & 0xFFu);
            const auto tmp_path = std::filesystem::temp_directory_path() /
                                  ("archi_ds36_dio_" + std::to_string(::GetCurrentProcessId()) + ".bin");
            {
                std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(pattern.data()), (std::streamsize) kSz);
            }
            const std::wstring wp = tmp_path.wstring();
            HANDLE hf = ::CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
            if (hf == INVALID_HANDLE_VALUE) {
                std::error_code ec; std::filesystem::remove(tmp_path, ec);
                sycl::free(h_pin, q);
                std::fprintf(stderr, "FAIL: CreateFileW NO_BUFFERING|OVERLAPPED failed (%lu)\n", ::GetLastError());
                return 1;
            }
            OVERLAPPED ov{};
            ov.hEvent = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
            DWORD got_b = 0;
            BOOL rok = ::ReadFile(hf, h_pin, (DWORD) kSz, &got_b, &ov);
            if (!rok && ::GetLastError() == ERROR_IO_PENDING) {
                rok = ::GetOverlappedResult(hf, &ov, &got_b, TRUE);
            }
            ::CloseHandle(ov.hEvent);
            ::CloseHandle(hf);
            { std::error_code ec; std::filesystem::remove(tmp_path, ec); }
            if (!rok || got_b != (DWORD) kSz) {
                sycl::free(h_pin, q);
                std::fprintf(stderr, "FAIL: Direct I/O ReadFile into Pinned USM failed (got=%lu)\n", got_b);
                return 1;
            }
            uint8_t* d_buf = sycl::malloc_device<uint8_t>(kSz, q);
            std::vector<uint8_t> roundtrip(kSz, 0u);
            q.memcpy(d_buf, h_pin, kSz);
            q.memcpy(roundtrip.data(), d_buf, kSz).wait();
            const bool exact = (std::memcmp(pattern.data(), roundtrip.data(), kSz) == 0);
            sycl::free(d_buf, q);
            sycl::free(h_pin, q);
            if (!exact) {
                std::fprintf(stderr, "FAIL: 4K Pinned USM Direct I/O -> GPU DMA byte mismatch\n");
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] 4096B-aligned Pinned USM Direct I/O (NO_BUFFERING|OVERLAPPED) -> GPU DMA 0-bit match\n");
#endif
        }

        // Test 10: Phase DS-3.6 Hybrid L2 (L2_GPU + L2_CPU) deterministic reduction nt=1 vs nt=5 0-ULP bit-exactness
        {
            const uint32_t D = 256u, d_ff = 256u, tc_win = 5u;
            const int32_t ty = 22;  // IQ2_S
            const size_t rb = own::cpu::traits::row_size(ty, (int64_t) D);
            const size_t up_off = (size_t) d_ff * rb;
            const size_t down_off = 2u * up_off;
            const size_t blob_bytes = down_off + (size_t) D * rb;
            std::vector<uint8_t> b_gpu(blob_bytes), b_cpu(blob_bytes);
            for (size_t i = 0; i < blob_bytes; ++i) {
                b_gpu[i] = (uint8_t) ((i * 29u + 5u) & 0xFFu);
                b_cpu[i] = (uint8_t) ((i * 47u + 19u) & 0xFFu);
            }
            for (size_t off = 0; off < blob_bytes; off += 82u) {
                b_gpu[off] = 0x00u; b_gpu[off + 1] = 0x2Cu;
                b_cpu[off] = 0x00u; b_cpu[off + 1] = 0x2Cu;
            }
            std::vector<float> x_h((size_t) tc_win * D);
            for (size_t i = 0; i < x_h.size(); ++i) x_h[i] = std::sin((float) i * 0.09f) * 0.3f;

            // Compute L2_GPU (BatchedExpert) + L2_CPU (AVX-512/AVX2 Q8_K) for both tc=5 and tc=1 (token 2)
            uint8_t* d_bg = sycl::malloc_device<uint8_t>(blob_bytes, q);
            float* d_x = sycl::malloc_device<float>(x_h.size(), q);
            float* d_act = sycl::malloc_device<float>(8u * d_ff, q);
            float* d_out = sycl::malloc_device<float>(8u * D, q);
            float* d_sub_win = sycl::malloc_device<float>(tc_win * D, q);
            float* d_sub_one = sycl::malloc_device<float>(D, q);
            float* d_cpu_tmp = sycl::malloc_device<float>(tc_win * D, q);
            Ds4ExpertTaskDesc* d_td = sycl::malloc_device<Ds4ExpertTaskDesc>(1, q);
            q.memcpy(d_bg, b_gpu.data(), blob_bytes);
            q.memcpy(d_x, x_h.data(), x_h.size() * sizeof(float));
            q.memset(d_sub_win, 0, tc_win * D * sizeof(float));
            q.memset(d_sub_one, 0, D * sizeof(float));

            Ds4ExpertTaskDesc td_w{};
            td_w.blob = d_bg; td_w.nt = 5; td_w.out_slot_base = 0;
            for (int c = 0; c < 5; ++c) { td_w.tids[c] = c; td_w.twts[c] = 0.2f + 0.1f * c; }
            q.memcpy(d_td, &td_w, sizeof(td_w));
            launch_batched_experts_f32(q, d_td, 1u, 5u, tc_win, d_x, d_act, d_out, d_sub_win,
                                       D, d_ff, ty, rb, up_off, ty, rb, down_off, 10.0f);

            Ds4ExpertTaskDesc td_o{};
            td_o.blob = d_bg; td_o.nt = 1; td_o.out_slot_base = 0; td_o.tids[0] = 0; td_o.twts[0] = 0.4f;
            q.memcpy(d_td, &td_o, sizeof(td_o));
            launch_batched_experts_f32(q, d_td, 1u, 1u, 1u, d_x + 2u * D, d_act, d_out, d_sub_one,
                                       D, d_ff, ty, rb, up_off, ty, rb, down_off, 10.0f);

            // L2_CPU expert for tc=5 vs tc=1
            const size_t x_blk = D / 256u;
            std::vector<own::iq_ggml::block_q8_K> xq(tc_win * x_blk), gq(tc_win * x_blk);
            for (uint32_t t = 0; t < tc_win; ++t) {
                own::cpu::traits::from_float(own::cpu::traits::ty::Q8_K, x_h.data() + t * D, xq.data() + t * x_blk, D);
            }
            std::vector<float> g_win(tc_win * d_ff), o_win(tc_win * D), g_one(d_ff), o_one(D);
            const own::iq_ggml::block_q8_K* a0w[5]; float* gpw[5]; const own::iq_ggml::block_q8_K* a1w[5]; float* opw[5];
            for (int c = 0; c < 5; ++c) {
                a0w[c] = xq.data() + c * x_blk; gpw[c] = g_win.data() + c * d_ff;
                a1w[c] = gq.data() + c * x_blk; opw[c] = o_win.data() + c * D;
            }
            archi_own::ds4_cpu::ds4_mixed_gu_rows(ty, b_cpu.data(), b_cpu.data() + up_off, rb, D, a0w, 5, gpw, 0, d_ff, 10.0f);
            for (int c = 0; c < 5; ++c) own::cpu::traits::from_float(own::cpu::traits::ty::Q8_K, gpw[c], gq.data() + c * x_blk, d_ff);
            archi_own::ds4_cpu::ds4_mixed_dot_rows(ty, b_cpu.data() + down_off, rb, d_ff, a1w, 5, opw, 0, D);
            std::vector<float> acc_win(tc_win * D, 0.0f);
            for (int c = 0; c < 5; ++c) {
                const float wt = 0.3f + 0.05f * c;
                for (uint32_t d = 0; d < D; ++d) acc_win[c * D + d] += wt * opw[c][d];
            }

            const own::iq_ggml::block_q8_K* a0o[1] = {xq.data() + 2 * x_blk};
            float* gpo[1] = {g_one.data()};
            own::iq_ggml::block_q8_K gqo[1];
            const own::iq_ggml::block_q8_K* a1o[1] = {gqo};
            float* opo[1] = {o_one.data()};
            archi_own::ds4_cpu::ds4_mixed_gu_rows(ty, b_cpu.data(), b_cpu.data() + up_off, rb, D, a0o, 1, gpo, 0, d_ff, 10.0f);
            own::cpu::traits::from_float(own::cpu::traits::ty::Q8_K, g_one.data(), gqo, d_ff);
            archi_own::ds4_cpu::ds4_mixed_dot_rows(ty, b_cpu.data() + down_off, rb, d_ff, a1o, 1, opo, 0, D);
            std::vector<float> acc_one(D, 0.0f);
            for (uint32_t d = 0; d < D; ++d) acc_one[d] += 0.4f * o_one[d];

            q.memcpy(d_cpu_tmp, acc_win.data(), acc_win.size() * sizeof(float));
            launch_add_inplace(q, d_sub_win, d_cpu_tmp, tc_win * D, 1.0f);
            q.memcpy(d_cpu_tmp, acc_one.data(), D * sizeof(float));
            launch_add_inplace(q, d_sub_one, d_cpu_tmp, D, 1.0f);
            std::vector<float> fin_win(tc_win * D), fin_one(D);
            q.memcpy(fin_win.data(), d_sub_win, fin_win.size() * sizeof(float));
            q.memcpy(fin_one.data(), d_sub_one, D * sizeof(float)).wait();
            const bool hyb_exact = (std::memcmp(fin_win.data() + 2u * D, fin_one.data(), D * sizeof(float)) == 0);
            sycl::free(d_bg, q); sycl::free(d_x, q); sycl::free(d_act, q); sycl::free(d_out, q);
            sycl::free(d_sub_win, q); sycl::free(d_sub_one, q); sycl::free(d_cpu_tmp, q); sycl::free(d_td, q);
            if (!hyb_exact) {
                std::fprintf(stderr, "FAIL: Hybrid L2 (L2_GPU + L2_CPU) tc=1 vs tc=5 NOT 0-ULP!\n");
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Hybrid L2 (L2_GPU + L2_CPU) tc=1 vs tc=5 0-ULP BIT-EXACT\n");
        }

        std::fprintf(stderr, "[ds4-selftest] ALL SYCL KERNEL SELF-TESTS PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[ds4-selftest] EXCEPTION: %s\n", ex.what());
        return 1;
    }
}

void write_parity_json(const std::string& path, const archi_ds4::Ds4ParitySummary& s,
                       const archi_ds4::Ds4Engine& eng) {
    std::ofstream f(path);
    if (!f) return;
    const auto st = eng.arena().stats();
    f << "{\n";
    f << "  \"probe_id\": \"" << s.probe_id << "\",\n";
    f << "  \"device\": \"" << eng.device_name() << "\",\n";
    f << "  \"mode1_pinned\": " << (s.mode1_pinned ? "true" : "false") << ",\n";
    f << "  \"n_tokens\": " << s.n_tokens << ",\n";
    f << "  \"n_eval\": " << s.n_eval << ",\n";
    f << "  \"mean_kl16\": " << s.mean_kl16 << ",\n";
    f << "  \"max_kl16\": " << s.max_kl16 << ",\n";
    f << "  \"top1_match_rate\": " << s.top1_match_rate << ",\n";
    f << "  \"ref_mean_nll\": " << s.ref_mean_nll << ",\n";
    f << "  \"got_mean_nll\": " << s.got_mean_nll << ",\n";
    f << "  \"delta_nll\": " << s.delta_nll << ",\n";
    f << "  \"top512_overlap_mean\": " << s.top512_overlap_mean << ",\n";
    f << "  \"top512_overlap_min\": " << s.top512_overlap_min << ",\n";
    f << "  \"router_match_rate\": " << s.router_match_rate << ",\n";
    f << "  \"elapsed_s\": " << s.elapsed_s << ",\n";
    f << "  \"prefill_tok_s\": " << s.prefill_tok_s << ",\n";
    f << "  \"l1_experts\": " << st.l1_experts << ",\n";
    f << "  \"l2_experts\": " << st.l2_experts << ",\n";
    f << "  \"l3_experts\": " << st.l3_experts << ",\n";
    f << "  \"dense_vram_gib\": " << ((double) eng.dense_vram_bytes() / (1024.0 * 1024.0 * 1024.0)) << ",\n";
    f << "  \"l1_vram_gib\": " << ((double) eng.l1_vram_bytes() / (1024.0 * 1024.0 * 1024.0)) << ",\n";
    f << "  \"dspark_cos\": " << s.dspark_metrics.cos_sim << ",\n";
    f << "  \"dspark_rel_l2\": " << s.dspark_metrics.rel_l2 << ",\n";
    f << "  \"taps\": [\n";
    for (uint32_t i = 0; i < archi_own::ds4_gold::kNumTaps; ++i) {
        const auto& t = s.taps[i];
        f << "    {\"tap_id\": " << t.tap_id << ", \"layer\": " << t.layer
          << ", \"valid\": " << (t.valid ? "true" : "false")
          << ", \"cos\": " << t.metrics.cos_sim
          << ", \"rel_l2\": " << t.metrics.rel_l2
          << ", \"max_abs\": " << t.metrics.max_abs << "}"
          << (i + 1u < archi_own::ds4_gold::kNumTaps ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
}

void write_bench_json(std::ostream& f, const archi_ds4::Ds4BenchDecodeResult& br,
                      const archi_ds4::Ds4Engine& eng, const std::string& label = "") {
    const auto st = eng.arena().stats();
    f << "{\n";
    if (!label.empty()) f << "  \"probe\": \"" << label << "\",\n";
    f << "  \"device\": \"" << eng.device_name() << "\",\n"
      << "  \"prompt_tokens\": " << br.prompt_tokens << ",\n"
      << "  \"decode_steps\": " << br.decode_steps << ",\n"
      << "  \"dspark_enabled\": " << (br.dspark_enabled ? "true" : "false") << ",\n"
      << "  \"dspark_draft_max\": " << br.dspark_draft_max << ",\n"
      << "  \"dspark_p_min\": " << br.dspark_p_min << ",\n"
      << "  \"prefill_ms\": " << br.prefill_ms << ",\n"
      << "  \"prefill_tok_s\": " << br.prefill_tok_s << ",\n"
      << "  \"decode_ms\": " << br.decode_ms << ",\n"
      << "  \"decode_tok_s\": " << br.decode_tok_s << ",\n"
      << "  \"decode_ms_per_tok\": " << br.decode_ms_per_tok << ",\n"
      << "  \"l1_experts\": " << st.l1_experts << ",\n"
      << "  \"l2_experts\": " << st.l2_experts << ",\n"
      << "  \"l3_experts\": " << st.l3_experts << ",\n"
      << "  \"l1_hits\": " << br.l1_hits << ",\n"
      << "  \"l2_hits\": " << br.l2_hits << ",\n"
      << "  \"l3_hits\": " << br.l3_hits << ",\n"
      << "  \"dspark_rounds\": " << br.dspark_rounds << ",\n"
      << "  \"dspark_drafted\": " << br.dspark_drafted << ",\n"
      << "  \"dspark_accepted\": " << br.dspark_accepted << ",\n"
      << "  \"dspark_accept_rate\": " << br.dspark_accept_rate << ",\n"
      << "  \"dspark_mean_tok_per_round\": " << br.dspark_mean_tok_per_round << ",\n"
      << "  \"dspark_draft_ms\": " << br.dspark_draft_ms << ",\n"
      << "  \"dspark_verify_ms\": " << br.dspark_verify_ms << ",\n"
      << "  \"dspark_inject_ms\": " << br.dspark_inject_ms << ",\n"
      << "  \"dspark_vram_gib\": " << br.dspark_vram_gib << ",\n"
      << "  \"l1_vram_gib\": " << br.l1_vram_gib << ",\n"
      << "  \"l2_ram_gib\": " << br.l2_ram_gib << ",\n"
      << "  \"ws_start_gib\": " << br.ws_start_gib << ",\n"
      << "  \"ws_end_gib\": " << br.ws_end_gib << ",\n"
      << "  \"ws_bloat_gib\": " << br.ws_bloat_gib << ",\n"
      << "  \"pagefile_delta_mib\": " << br.pagefile_delta_mib << ",\n"
      << "  \"prof_engram_ms\": " << br.prof_engram_ms << ",\n"
      << "  \"prof_gpu_layer_ms\": " << br.prof_gpu_layer_ms << ",\n"
      << "  \"prof_l1_submit_ms\": " << br.prof_l1_submit_ms << ",\n"
      << "  \"prof_l2_gpu_ms\": " << br.prof_l2_gpu_ms << ",\n"
      << "  \"prof_l2_cpu_ms\": " << br.prof_l2_cpu_ms << ",\n"
      << "  \"prof_l3_nvme_wait_ms\": " << br.prof_l3_nvme_wait_ms << ",\n"
      << "  \"prof_l3_submit_ms\": " << br.prof_l3_submit_ms << ",\n"
      << "  \"prof_lm_head_ms\": " << br.prof_lm_head_ms << ",\n"
      << "  \"generated_tokens\": [";
    for (size_t i = 0; i < br.generated_tokens.size(); ++i) {
        f << br.generated_tokens[i] << (i + 1 < br.generated_tokens.size() ? ", " : "");
    }
    f << "]\n}\n";
}

std::vector<std::string> split_csv_arg(const std::string& s) {
    std::vector<std::string> out;
    if (s.empty()) return out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    archi_own::eviction_guard_b70::disable_console_quick_edit();

    archi_ds4::Ds4EngineConfig cfg{};
    bool selftest = false;
    std::string parity_gold_path;
    bool pin_discrete = false;
    std::string prefill_vs_dec_path;
    uint32_t prefill_vs_dec_tail = 32u;
    std::string bench_tok_path;
    std::string bench_prefill_path;
    std::string verify_dspark_path;
    std::string train_profile_csv;
    std::string expert_profile_save;
    bool force_no_dspark = false;
    uint32_t bench_steps = 32u;
    uint32_t idle_eviction_sec = 0u;
    std::string suite_gold_dir;
    std::string suite_out_dir;
    std::string out_json;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); std::exit(2); }
            return argv[++i];
        };
        if (a == "--selftest") selftest = true;
        else if (a == "--pack-dir") cfg.pack_dir = need("--pack-dir");
        else if (a == "--mirror-experts") cfg.mirror_experts_path = need("--mirror-experts");
        else if (a == "--engram-gguf") cfg.engram_gguf_path = need("--engram-gguf");
        else if (a == "--expert-profile") cfg.expert_profile_path = need("--expert-profile");
        else if (a == "--expert-profile-save") expert_profile_save = need("--expert-profile-save");
        else if (a == "--dspark-gguf") cfg.dspark_gguf_path = need("--dspark-gguf");
        else if (a == "--dspark-draft-max") cfg.dspark_draft_max = (uint32_t) std::atoi(need("--dspark-draft-max").c_str());
        else if (a == "--dspark-p-min") cfg.dspark_p_min = (float) std::atof(need("--dspark-p-min").c_str());
        else if (a == "--no-dspark") force_no_dspark = true;
        else if (a == "--l1-slots") cfg.l1_slots = std::atoi(need("--l1-slots").c_str());
        else if (a == "--l2-gb") cfg.l2_budget_gb = std::atof(need("--l2-gb").c_str());
        else if (a == "--vram-reserve-gb") cfg.vram_reserve_gb = std::atof(need("--vram-reserve-gb").c_str());
        else if (a == "--engram-lru-mb") cfg.engram_lru_mb = (uint64_t) std::strtoull(need("--engram-lru-mb").c_str(), nullptr, 10);
        else if (a == "--max-ctx") cfg.max_ctx = (uint32_t) std::atoi(need("--max-ctx").c_str());
        else if (a == "--prefill-chunk") cfg.prefill_chunk = (uint32_t) std::atoi(need("--prefill-chunk").c_str());
        else if (a == "--threads") cfg.cpu_threads = std::atoi(need("--threads").c_str());
        else if (a == "--pcie-split") cfg.enable_pcie_split = (std::atoi(need("--pcie-split").c_str()) != 0);
        else if (a == "--no-pcie-split") cfg.enable_pcie_split = false;
        else if (a == "--l2-gpu-ratio") cfg.l2_gpu_split_ratio = std::atof(need("--l2-gpu-ratio").c_str());
        else if (a == "--xmx-prefill") cfg.enable_xmx_prefill = (std::atoi(need("--xmx-prefill").c_str()) != 0);
        else if (a == "--no-xmx-prefill") cfg.enable_xmx_prefill = false;
        else if (a == "--no-ced-prune") cfg.enable_ced_prune = false;
        else if (a == "--ced-prune") cfg.enable_ced_prune = (std::atoi(need("--ced-prune").c_str()) != 0);
        else if (a == "--disable-global-kv") cfg.disable_global_kv = true;
        else if (a == "--parity-check") parity_gold_path = need("--parity-check");
        else if (a == "--parity-pin-discrete") pin_discrete = true;
        else if (a == "--check-prefill-vs-decode") prefill_vs_dec_path = need("--check-prefill-vs-decode");
        else if (a == "--tail-tokens") prefill_vs_dec_tail = (uint32_t) std::atoi(need("--tail-tokens").c_str());
        else if (a == "--bench-decode") bench_tok_path = need("--bench-decode");
        else if (a == "--bench-prefill") bench_prefill_path = need("--bench-prefill");
        else if (a == "--verify-dspark-lossless") verify_dspark_path = need("--verify-dspark-lossless");
        else if (a == "--train-profile") train_profile_csv = need("--train-profile");
        else if (a == "--decode-steps") bench_steps = (uint32_t) std::atoi(need("--decode-steps").c_str());
        else if (a == "--idle-eviction-sec") idle_eviction_sec = (uint32_t) std::atoi(need("--idle-eviction-sec").c_str());
        else if (a == "--run-ds2-suite") suite_gold_dir = need("--run-ds2-suite");
        else if (a == "--suite-out-dir") suite_out_dir = need("--suite-out-dir");
        else if (a == "--out-json") out_json = need("--out-json");
        else if (a == "--version") {
            std::printf("architec-ds4-0.3.6 (Phase DS-3.6 PinnedL3+HybridL2+FusedMHC/ShExp+AsyncEngram)\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (selftest) return run_sycl_selftest();

    if (cfg.pack_dir.empty()) {
        std::fprintf(stderr, "Usage: architec-ds4 --pack-dir <dir> [--parity-check <.ds4gold> [--parity-pin-discrete]] "
                             "[--check-prefill-vs-decode <tok.txt>] [--bench-decode <tok.txt>] [--selftest]\n");
        return 2;
    }

    archi_ds4::Ds4Engine eng;
    std::string err;
    if (!eng.open(cfg, err)) {
        std::fprintf(stderr, "[architec-ds4] ERROR open: %s\n", err.c_str());
        return 1;
    }

    if (!suite_gold_dir.empty()) {
        const std::filesystem::path gdir(suite_gold_dir);
        const std::filesystem::path odir(suite_out_dir.empty() ? "." : suite_out_dir);
        std::error_code ec;
        std::filesystem::create_directories(odir, ec);

        const std::vector<std::string> probes = {"probe_s64", "probe_m1153", "probe_l17409"};
        for (const auto& name : probes) {
            const std::filesystem::path gp = gdir / (name + ".ds4gold");
            if (!std::filesystem::is_regular_file(gp, ec)) {
                std::fprintf(stderr, "[ds2-suite] ERROR: missing golden file %s\n", gp.string().c_str());
                return 1;
            }
            archi_own::ds4_gold::Ds4GoldFile gold;
            if (!archi_own::ds4_gold::load_ds4gold(gp.string(), gold, err)) {
                std::fprintf(stderr, "[ds2-suite] ERROR load %s: %s\n", name.c_str(), err.c_str());
                return 1;
            }
            for (bool pin : {true, false}) {
                archi_ds4::Ds4ParitySummary sum;
                if (!eng.run_parity_check(gold, pin, sum, err)) {
                    std::fprintf(stderr, "[ds2-suite] ERROR parity %s (pin=%d): %s\n", name.c_str(), pin ? 1 : 0, err.c_str());
                    return 1;
                }
                const std::string tag = pin ? "mode1" : "mode2";
                std::printf("[SUITE %s %s] T=%u eval=%u mean_kl16=%.6f max_kl16=%.6f top1=%.4f "
                            "ref_nll=%.4f got_nll=%.4f dNLL=%+.5f ov512_mean=%.4f ov512_min=%.4f router=%.4f "
                            "time=%.2fs (%.1f tok/s)\n",
                            sum.probe_id.c_str(), tag.c_str(),
                            sum.n_tokens, sum.n_eval, sum.mean_kl16, sum.max_kl16, sum.top1_match_rate,
                            sum.ref_mean_nll, sum.got_mean_nll, sum.delta_nll,
                            sum.top512_overlap_mean, sum.top512_overlap_min, sum.router_match_rate,
                            sum.elapsed_s, sum.prefill_tok_s);
                for (uint32_t ti = 0; ti < archi_own::ds4_gold::kNumTaps; ++ti) {
                    const auto& t = sum.taps[ti];
                    if (!t.valid) continue;
                    std::printf("  Tap-%u (L%d): cos=%.7f rel_L2=%.3e max_abs=%.3e\n",
                                t.tap_id, t.layer, t.metrics.cos_sim, t.metrics.rel_l2, t.metrics.max_abs);
                }
                std::fflush(stdout);
                write_parity_json((odir / (name + "_" + tag + ".json")).string(), sum, eng);
                // Also record exact FP32-GEMV Mode 1 baseline on S64 & M1153 to separate math parity from FP16 XMX floor.
                if (pin && (name == "probe_s64" || name == "probe_m1153") && eng.xmx_prefill()) {
                    eng.set_xmx_prefill(false);
                    archi_ds4::Ds4ParitySummary sum_fp32;
                    if (eng.run_parity_check(gold, true, sum_fp32, err)) {
                        std::printf("[SUITE %s mode1_fp32] mean_kl16=%.6f max_kl16=%.6f top1=%.4f "
                                    "Tap7(cos=%.7f, rel_L2=%.3e) time=%.2fs\n",
                                    sum_fp32.probe_id.c_str(), sum_fp32.mean_kl16, sum_fp32.max_kl16,
                                    sum_fp32.top1_match_rate,
                                    sum_fp32.taps[archi_own::ds4_gold::kTap7_Final].metrics.cos_sim,
                                    sum_fp32.taps[archi_own::ds4_gold::kTap7_Final].metrics.rel_l2,
                                    sum_fp32.elapsed_s);
                        std::fflush(stdout);
                        write_parity_json((odir / (name + "_mode1_fp32.json")).string(), sum_fp32, eng);
                    }
                    eng.set_xmx_prefill(true);
                }
            }
        }

        // Prefill vs sequential 1-token Decode on Probe-S64 tail 32 tokens
        {
            std::vector<int32_t> s64_toks;
            if (!load_int_list((gdir / "probe_s64.tokens.txt").string(), s64_toks, err)) {
                std::fprintf(stderr, "[ds2-suite] ERROR load s64 tokens: %s\n", err.c_str());
                return 1;
            }
            double mean_kl = 0.0, max_kl = 0.0, t1 = 0.0;
            if (!eng.run_prefill_vs_decode_check(s64_toks, 32u, mean_kl, max_kl, t1, err)) {
                std::fprintf(stderr, "[ds2-suite] ERROR prefill_vs_decode: %s\n", err.c_str());
                return 1;
            }
            std::printf("[SUITE PREFILL-VS-DECODE S64] T=%zu tail=32 mean_kl16=%.6f max_kl16=%.6f top1=%.4f\n",
                        s64_toks.size(), mean_kl, max_kl, t1);
            std::fflush(stdout);
            std::ofstream f((odir / "prefill_vs_decode_s64.json").string());
            f << "{\n  \"tokens\": " << s64_toks.size() << ",\n  \"tail\": 32,\n  \"mean_kl16\": " << mean_kl
              << ",\n  \"max_kl16\": " << max_kl << ",\n  \"top1_match_rate\": " << t1 << "\n}\n";
        }

        // Strict DSpark-OFF Decode benchmarks on Probe-S64 (64 steps) and Probe-M1153 (32 steps)
        for (const auto& [bname, bsteps] : std::vector<std::pair<std::string, uint32_t>>{
                 {"probe_s64", 64u}, {"probe_m1153", 32u}}) {
            std::vector<int32_t> toks;
            if (!load_int_list((gdir / (bname + ".tokens.txt")).string(), toks, err)) {
                std::fprintf(stderr, "[ds2-suite] ERROR load %s tokens: %s\n", bname.c_str(), err.c_str());
                return 1;
            }
            archi_ds4::Ds4BenchDecodeResult br;
            if (!eng.run_bench_decode(toks, bsteps, br, err)) {
                std::fprintf(stderr, "[ds2-suite] ERROR bench %s: %s\n", bname.c_str(), err.c_str());
                return 1;
            }
            std::printf("[SUITE BENCH %s] prompt=%u prefill=%.1fms (%.1f tok/s) decode=%u steps=%.1fms "
                        "(%.2f tok/s, %.2f ms/tok) hits(L1=%llu,L2=%llu,L3=%llu) "
                        "WS=%.2f->%.2f GiB (bloat=%.3f GiB, priv_delta=%.1f MiB)\n",
                        bname.c_str(), br.prompt_tokens, br.prefill_ms, br.prefill_tok_s,
                        br.decode_steps, br.decode_ms, br.decode_tok_s, br.decode_ms_per_tok,
                        (unsigned long long) br.l1_hits, (unsigned long long) br.l2_hits, (unsigned long long) br.l3_hits,
                        br.ws_start_gib, br.ws_end_gib, br.ws_bloat_gib, br.pagefile_delta_mib);
            std::fflush(stdout);
            std::ofstream f((odir / ("bench_decode_" + bname + ".json")).string());
            f << "{\n"
              << "  \"probe\": \"" << bname << "\",\n"
              << "  \"device\": \"" << eng.device_name() << "\",\n"
              << "  \"prompt_tokens\": " << br.prompt_tokens << ",\n"
              << "  \"decode_steps\": " << br.decode_steps << ",\n"
              << "  \"prefill_ms\": " << br.prefill_ms << ",\n"
              << "  \"prefill_tok_s\": " << br.prefill_tok_s << ",\n"
              << "  \"decode_ms\": " << br.decode_ms << ",\n"
              << "  \"decode_tok_s\": " << br.decode_tok_s << ",\n"
              << "  \"decode_ms_per_tok\": " << br.decode_ms_per_tok << ",\n"
              << "  \"l1_hits\": " << br.l1_hits << ",\n"
              << "  \"l2_hits\": " << br.l2_hits << ",\n"
              << "  \"l3_hits\": " << br.l3_hits << ",\n"
              << "  \"ws_start_gib\": " << br.ws_start_gib << ",\n"
              << "  \"ws_end_gib\": " << br.ws_end_gib << ",\n"
              << "  \"ws_bloat_gib\": " << br.ws_bloat_gib << ",\n"
              << "  \"pagefile_delta_mib\": " << br.pagefile_delta_mib << ",\n"
              << "  \"generated_tokens\": [";
            for (size_t i = 0; i < br.generated_tokens.size(); ++i) {
                f << br.generated_tokens[i] << (i + 1 < br.generated_tokens.size() ? ", " : "");
            }
            f << "]\n}\n";
        }
        std::printf("[ds2-suite] ALL SUITE TASKS COMPLETED\n");
        return 0;
    }

    if (!parity_gold_path.empty()) {
        const auto paths = split_csv_arg(parity_gold_path);
        const auto outs = split_csv_arg(out_json);
        for (size_t pi = 0; pi < paths.size(); ++pi) {
            archi_own::ds4_gold::Ds4GoldFile gold;
            if (!archi_own::ds4_gold::load_ds4gold(paths[pi], gold, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR load_ds4gold: %s\n", err.c_str());
                return 1;
            }
            archi_ds4::Ds4ParitySummary sum;
            if (!eng.run_parity_check(gold, pin_discrete, sum, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR parity_check: %s\n", err.c_str());
                return 1;
            }
            std::printf("[PARITY %s %s] T=%u eval=%u mean_kl16=%.6f max_kl16=%.6f top1=%.4f "
                        "ref_nll=%.4f got_nll=%.4f dNLL=%+.5f ov512_mean=%.4f ov512_min=%.4f router=%.4f "
                        "time=%.2fs (%.1f tok/s)\n",
                        sum.probe_id.c_str(), pin_discrete ? "MODE1-PIN" : "MODE2-FREE",
                        sum.n_tokens, sum.n_eval, sum.mean_kl16, sum.max_kl16, sum.top1_match_rate,
                        sum.ref_mean_nll, sum.got_mean_nll, sum.delta_nll,
                        sum.top512_overlap_mean, sum.top512_overlap_min, sum.router_match_rate,
                        sum.elapsed_s, sum.prefill_tok_s);
            for (uint32_t i = 0; i < archi_own::ds4_gold::kNumTaps; ++i) {
                const auto& t = sum.taps[i];
                if (!t.valid) continue;
                std::printf("  Tap-%u (L%d): cos=%.7f rel_L2=%.3e max_abs=%.3e\n",
                            t.tap_id, t.layer, t.metrics.cos_sim, t.metrics.rel_l2, t.metrics.max_abs);
            }
            std::fflush(stdout);
            if (pi < outs.size()) write_parity_json(outs[pi], sum, eng);
        }
        return 0;
    }

    if (!prefill_vs_dec_path.empty()) {
        std::vector<int32_t> toks;
        if (!load_int_list(prefill_vs_dec_path, toks, err)) {
            std::fprintf(stderr, "[architec-ds4] ERROR: %s\n", err.c_str());
            return 1;
        }
        double mean_kl = 0.0, max_kl = 0.0, t1 = 0.0;
        if (!eng.run_prefill_vs_decode_check(toks, prefill_vs_dec_tail, mean_kl, max_kl, t1, err)) {
            std::fprintf(stderr, "[architec-ds4] ERROR prefill_vs_decode: %s\n", err.c_str());
            return 1;
        }
        std::printf("[PREFILL-VS-DECODE] T=%zu tail=%u mean_kl16=%.6f max_kl16=%.6f top1=%.4f\n",
                    toks.size(), prefill_vs_dec_tail, mean_kl, max_kl, t1);
        if (!out_json.empty()) {
            std::ofstream f(out_json);
            f << "{\n  \"tokens\": " << toks.size() << ",\n  \"tail\": " << prefill_vs_dec_tail
              << ",\n  \"mean_kl16\": " << mean_kl << ",\n  \"max_kl16\": " << max_kl
              << ",\n  \"top1_match_rate\": " << t1 << "\n}\n";
        }
        return 0;
    }

    if (!train_profile_csv.empty()) {
        if (expert_profile_save.empty()) {
            std::fprintf(stderr, "[architec-ds4] ERROR: --train-profile requires --expert-profile-save <path>\n");
            return 2;
        }
        std::vector<std::vector<int32_t>> seqs;
        std::stringstream ss(train_profile_csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            std::vector<int32_t> toks;
            if (!load_int_list(item, toks, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR train-profile load: %s\n", err.c_str());
                return 1;
            }
            seqs.push_back(std::move(toks));
        }
        if (seqs.empty()) {
            std::fprintf(stderr, "[architec-ds4] ERROR: no calibration sequences provided\n");
            return 2;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!eng.run_profile_calibration(seqs, bench_steps, expert_profile_save, err)) {
            std::fprintf(stderr, "[architec-ds4] ERROR train_profile: %s\n", err.c_str());
            return 1;
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[TRAIN-PROFILE] seqs=%zu decode_each=%u elapsed=%.2fs saved=%s\n",
                    seqs.size(), bench_steps, dt, expert_profile_save.c_str());
        return 0;
    }

    if (!verify_dspark_path.empty()) {
        const auto paths = split_csv_arg(verify_dspark_path);
        const auto outs = split_csv_arg(out_json);
        bool all_exact = true;
        for (size_t pi = 0; pi < paths.size(); ++pi) {
            std::vector<int32_t> toks;
            if (!load_int_list(paths[pi], toks, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR: %s\n", err.c_str());
                return 1;
            }
            archi_ds4::Ds4BenchDecodeResult off_r, on_r;
            int32_t first_mis = -1;
            if (!eng.run_verify_dspark_lossless(toks, bench_steps, off_r, on_r, first_mis, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR verify_dspark_lossless: %s\n", err.c_str());
                return 1;
            }
            const bool exact = (first_mis < 0);
            if (!exact) all_exact = false;
            const double speedup = (off_r.decode_tok_s > 0.0) ? (on_r.decode_tok_s / off_r.decode_tok_s) : 0.0;
            std::printf("[VERIFY-DSPARK-LOSSLESS] prompt=%u steps=%u exact=%s first_mismatch=%d "
                        "OFF=%.2f tok/s ON=%.2f tok/s (%.2fx) accept=%.3f mean_tok_round=%.2f "
                        "draft=%.1fms verify=%.1fms inject=%.1fms\n",
                        off_r.prompt_tokens, bench_steps, exact ? "PASS" : "FAIL", first_mis,
                        off_r.decode_tok_s, on_r.decode_tok_s, speedup,
                        on_r.dspark_accept_rate, on_r.dspark_mean_tok_per_round,
                        on_r.dspark_draft_ms, on_r.dspark_verify_ms, on_r.dspark_inject_ms);
            std::fflush(stdout);
            if (pi < outs.size()) {
                std::ofstream f(outs[pi]);
                f << "{\n"
                  << "  \"exact_match\": " << (exact ? "true" : "false") << ",\n"
                  << "  \"first_mismatch\": " << first_mis << ",\n"
                  << "  \"speedup\": " << speedup << ",\n"
                  << "  \"off\": ";
                write_bench_json(f, off_r, eng);
                f << ",\n  \"on\": ";
                write_bench_json(f, on_r, eng);
                f << "}\n";
            }
        }
        if (!expert_profile_save.empty()) {
            if (!eng.save_learned_profile(expert_profile_save, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR save_profile: %s\n", err.c_str());
                return 1;
            }
        }
        return all_exact ? 0 : 1;
    }

    if (!bench_prefill_path.empty()) {
        const auto paths = split_csv_arg(bench_prefill_path);
        const auto outs = split_csv_arg(out_json);
        for (size_t pi = 0; pi < paths.size(); ++pi) {
            std::vector<int32_t> toks;
            if (!load_int_list(paths[pi], toks, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR: %s\n", err.c_str());
                return 1;
            }
            double p_ms = 0.0, p_ts = 0.0;
            uint64_t l1h = 0, l2h = 0, l3h = 0;
            int32_t first_tok = -1;
            if (!eng.run_bench_prefill(toks, p_ms, p_ts, l1h, l2h, l3h, first_tok, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR bench_prefill: %s\n", err.c_str());
                return 1;
            }
            std::printf("[BENCH-PREFILL] prompt=%zu ced_prune=%d prefill=%.1fms (%.1f tok/s) "
                        "hits(L1=%llu,L2=%llu,L3=%llu) first_tok=%d\n",
                        toks.size(), eng.ced_prune() ? 1 : 0, p_ms, p_ts,
                        (unsigned long long) l1h, (unsigned long long) l2h, (unsigned long long) l3h, first_tok);
            std::fflush(stdout);
            if (pi < outs.size()) {
                std::ofstream f(outs[pi]);
                f << "{\n"
                  << "  \"device\": \"" << eng.device_name() << "\",\n"
                  << "  \"prompt_tokens\": " << toks.size() << ",\n"
                  << "  \"ced_prune\": " << (eng.ced_prune() ? "true" : "false") << ",\n"
                  << "  \"prefill_ms\": " << p_ms << ",\n"
                  << "  \"prefill_tok_s\": " << p_ts << ",\n"
                  << "  \"l1_hits\": " << l1h << ",\n"
                  << "  \"l2_hits\": " << l2h << ",\n"
                  << "  \"l3_hits\": " << l3h << ",\n"
                  << "  \"first_tok\": " << first_tok << "\n}\n";
            }
        }
        return 0;
    }

    if (!bench_tok_path.empty()) {
        const auto paths = split_csv_arg(bench_tok_path);
        const auto outs = split_csv_arg(out_json);
        const bool use_dspark = eng.has_dspark() && !force_no_dspark;
        for (size_t pi = 0; pi < paths.size(); ++pi) {
            std::vector<int32_t> toks;
            if (!load_int_list(paths[pi], toks, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR: %s\n", err.c_str());
                return 1;
            }
            archi_ds4::Ds4BenchDecodeResult br;
            if (!eng.run_bench_decode(toks, bench_steps, br, err, use_dspark)) {
                std::fprintf(stderr, "[architec-ds4] ERROR bench_decode: %s\n", err.c_str());
                return 1;
            }
            const double rnds = (br.dspark_rounds > 0u) ? (double) br.dspark_rounds : 1.0;
            std::printf("[BENCH-DECODE %s] prompt=%u prefill=%.1fms (%.1f tok/s) decode=%u steps=%.1fms "
                        "(%.2f tok/s, %.2f ms/tok) hits(L1=%llu,L2=%llu,L3=%llu) "
                        "dspark(rounds=%llu,acc=%llu/%llu=%.3f,mean_tok=%.2f,draft=%.1fms,ver=%.1fms,inj=%.1fms) "
                        "prof_ms/rnd(eng=%.1f,gpu_lay=%.1f,l1sub=%.1f,l2gpu=%.1f,l2cpu=%.1f,l3nvme=%.1f,l3sub=%.1f,lm=%.1f) "
                        "WS=%.2f->%.2f GiB (bloat=%.3f GiB, priv_delta=%.1f MiB)\n",
                        br.dspark_enabled ? "DSPARK-ON" : "DSPARK-OFF",
                        br.prompt_tokens, br.prefill_ms, br.prefill_tok_s, br.decode_steps, br.decode_ms,
                        br.decode_tok_s, br.decode_ms_per_tok,
                        (unsigned long long) br.l1_hits, (unsigned long long) br.l2_hits, (unsigned long long) br.l3_hits,
                        (unsigned long long) br.dspark_rounds, (unsigned long long) br.dspark_accepted,
                        (unsigned long long) br.dspark_drafted, br.dspark_accept_rate, br.dspark_mean_tok_per_round,
                        br.dspark_draft_ms, br.dspark_verify_ms, br.dspark_inject_ms,
                        br.prof_engram_ms / rnds, br.prof_gpu_layer_ms / rnds, br.prof_l1_submit_ms / rnds,
                        br.prof_l2_gpu_ms / rnds, br.prof_l2_cpu_ms / rnds, br.prof_l3_nvme_wait_ms / rnds,
                        br.prof_l3_submit_ms / rnds, br.prof_lm_head_ms / rnds,
                        br.ws_start_gib, br.ws_end_gib, br.ws_bloat_gib, br.pagefile_delta_mib);
            std::fflush(stdout);
            if (pi < outs.size()) {
                std::ofstream f(outs[pi]);
                write_bench_json(f, br, eng);
            }
        }
        if (!expert_profile_save.empty()) {
            if (!eng.save_learned_profile(expert_profile_save, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR save_profile: %s\n", err.c_str());
                return 1;
            }
        }
        if (idle_eviction_sec > 0u) {
            const auto st0 = eng.arena().stats();
            const auto pm0 = archi_own::ds4_io::sample_process_mem();
            std::fprintf(stderr, "[IDLE-CHECK] Sleeping %u s (eviction guard keep-warm active)...\n", idle_eviction_sec);
            std::this_thread::sleep_for(std::chrono::seconds(idle_eviction_sec));
            const auto st1 = eng.arena().stats();
            const auto pm1 = archi_own::ds4_io::sample_process_mem();
            std::printf("[IDLE-CHECK] slept=%us l2_yielded=%llu->%llu B l2_live_slabs=%u->%u "
                        "WS=%.2f->%.2f GiB priv=%.2f->%.2f GiB\n",
                        idle_eviction_sec,
                        (unsigned long long) st0.l2_yielded_bytes, (unsigned long long) st1.l2_yielded_bytes,
                        st0.l2_slabs_live, st1.l2_slabs_live,
                        (double) pm0.working_set_bytes / (1024.0 * 1024.0 * 1024.0),
                        (double) pm1.working_set_bytes / (1024.0 * 1024.0 * 1024.0),
                        (double) pm0.private_bytes / (1024.0 * 1024.0 * 1024.0),
                        (double) pm1.private_bytes / (1024.0 * 1024.0 * 1024.0));
        }
        return 0;
    }

    std::printf("[architec-ds4] Engine opened and closed cleanly.\n");
    return 0;
}
