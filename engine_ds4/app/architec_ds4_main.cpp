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
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../core/ds4_engine.hpp"
#include "ds4_sampler.hpp"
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

        // 11. Phase DS-4: VL Router Bias switching (is_dead==0 -> b_txt 0-ULP bit-exact; is_dead==1 -> b_vl).
        {
            const uint32_t T = 2u, E = 16u, K = 3u;
            std::vector<float> h_logits(T * E, 0.1f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t e = 0; e < E; ++e) h_logits[t * E + e] = -0.2f + 0.03f * (float) e;
            }
            std::vector<float> h_btxt(E, 0.0f), h_bvl(E, 0.0f);
            h_btxt[1] = 5.0f; h_btxt[3] = 4.5f; h_btxt[5] = 4.0f;
            h_bvl[10] = 5.0f; h_bvl[12] = 4.5f; h_bvl[14] = 4.0f;
            std::vector<uint8_t> h_dead = {0u, 1u};

            float* d_logits = sycl::malloc_device<float>(T * E, q);
            float* d_btxt = sycl::malloc_device<float>(E, q);
            float* d_bvl = sycl::malloc_device<float>(E, q);
            uint8_t* d_dead = sycl::malloc_device<uint8_t>(T, q);
            int32_t* d_ids_vl = sycl::malloc_device<int32_t>(T * K, q);
            float* d_wts_vl = sycl::malloc_device<float>(T * K, q);
            int32_t* d_ids_ref = sycl::malloc_device<int32_t>(T * K, q);
            float* d_wts_ref = sycl::malloc_device<float>(T * K, q);
            q.memcpy(d_logits, h_logits.data(), T * E * sizeof(float));
            q.memcpy(d_btxt, h_btxt.data(), E * sizeof(float));
            q.memcpy(d_bvl, h_bvl.data(), E * sizeof(float));
            q.memcpy(d_dead, h_dead.data(), T);

            archi_own::ds4_sycl::launch_router_sqrt_softplus_topk(q, d_logits, d_btxt, nullptr, d_ids_ref, d_wts_ref,
                                                                  T, E, K, 1.5f);
            archi_own::ds4_sycl::launch_router_sqrt_softplus_topk(q, d_logits, d_btxt, nullptr, d_ids_vl, d_wts_vl,
                                                                  T, E, K, 1.5f, d_bvl, d_dead);
            std::vector<int32_t> ids_ref(T * K), ids_vl(T * K);
            std::vector<float> wts_ref(T * K), wts_vl(T * K);
            q.memcpy(ids_ref.data(), d_ids_ref, T * K * sizeof(int32_t));
            q.memcpy(wts_ref.data(), d_wts_ref, T * K * sizeof(float));
            q.memcpy(ids_vl.data(), d_ids_vl, T * K * sizeof(int32_t));
            q.memcpy(wts_vl.data(), d_wts_vl, T * K * sizeof(float)).wait();
            sycl::free(d_logits, q); sycl::free(d_btxt, q); sycl::free(d_bvl, q); sycl::free(d_dead, q);
            sycl::free(d_ids_vl, q); sycl::free(d_wts_vl, q); sycl::free(d_ids_ref, q); sycl::free(d_wts_ref, q);

            const bool txt_bit_exact = (std::memcmp(ids_ref.data(), ids_vl.data(), K * sizeof(int32_t)) == 0) &&
                                       (std::memcmp(wts_ref.data(), wts_vl.data(), K * sizeof(float)) == 0);
            const bool vl_selected = (ids_vl[K + 0] == 10 && ids_vl[K + 1] == 12 && ids_vl[K + 2] == 14);
            const float sum_vl = wts_vl[K + 0] + wts_vl[K + 1] + wts_vl[K + 2];
            const bool wts_norm_ok = std::fabs(sum_vl - 1.5f) < 1e-5f;
            if (!txt_bit_exact || !vl_selected || !wts_norm_ok) {
                std::fprintf(stderr, "FAIL: VL Router Bias selftest (txt=%d vl=%d wsum=%.6f)\n",
                             (int)txt_bit_exact, (int)vl_selected, sum_vl);
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] VL Router Bias switch (txt 0-ULP bit-exact, vl=[10,12,14], wsum=%.4f)\n", sum_vl);
        }

        // 12. Phase DS-4: Sampler (top_nsigma + LangGuard after_think/code-fence) & multi-image .sve loader.
        {
            archi_own::lang_guard::BiasGroupRegistry reg;
            std::string gname, gerr;
            size_t gcnt = 0;
            if (!reg.define_group("ja_zh -10.0 5", 16, gname, gcnt, gerr) ||
                !reg.define_meta("think_end=10 fence=11 bt1=- bt2=-", 16, gerr)) {
                std::fprintf(stderr, "FAIL: LangGuard registry setup: %s\n", gerr.c_str());
                return 1;
            }
            archi_ds4::Ds4ServeSampling sp{};
            sp.base.temperature = 0.0f;
            sp.base.bias_groups = "ja_zh";
            sp.base.bias_phase = "after_think";
            sp.base.bias_code_exempt = 1;
            archi_ds4::Ds4TokenSampler sampler;
            sampler.prepare(16, sp, reg, gerr);

            std::vector<float> logits(16, 0.0f);
            logits[5] = 4.0f;  // blocked Chinese token
            logits[7] = 3.0f;  // Japanese fallback token
            std::vector<int32_t> recent;
            // Inside <think>: guard must NOT block token 5
            if (sampler.sample_one(logits.data(), recent) != 5) {
                std::fprintf(stderr, "FAIL: LangGuard blocked inside <think>\n");
                return 1;
            }
            // After </think> (tok 10): guard MUST block token 5 and pick token 7
            sampler.on_committed_token(10);
            if (sampler.sample_one(logits.data(), recent) != 7) {
                std::fprintf(stderr, "FAIL: LangGuard failed to block after </think>\n");
                return 1;
            }
            // Inside ``` code fence (tok 11): guard exempts token 5
            sampler.on_committed_token(11);
            if (sampler.sample_one(logits.data(), recent) != 5) {
                std::fprintf(stderr, "FAIL: LangGuard failed to exempt code fence\n");
                return 1;
            }
            // Close code fence (tok 11): guard resumes
            sampler.on_committed_token(11);
            if (sampler.sample_one(logits.data(), recent) != 7) {
                std::fprintf(stderr, "FAIL: LangGuard failed to resume after code fence\n");
                return 1;
            }

            // Concatenated 2-image .sve round-trip
            const std::filesystem::path tmp_sve =
                std::filesystem::temp_directory_path() / "architec_ds4_selftest_concat.sve";
            {
                std::FILE* f = std::fopen(tmp_sve.string().c_str(), "wb");
                if (!f) { std::fprintf(stderr, "FAIL: cannot write temp .sve\n"); return 1; }
                const int32_t h1[5] = {0x31455653, 2, 1, 1, 4};
                const float d1[8] = {1, 2, 3, 4, 5, 6, 7, 8};
                const int32_t h2[5] = {0x31455653, 1, 1, 1, 4};
                const float d2[4] = {9, 10, 11, 12};
                std::fwrite(h1, 4, 5, f); std::fwrite(d1, 4, 8, f);
                std::fwrite(h2, 4, 5, f); std::fwrite(d2, 4, 4, f);
                std::fclose(f);
            }
            archi_ds4::SveEmbeddings sve;
            const bool ok_sve = archi_ds4::load_sve_concatenated(tmp_sve.string(), 4, sve, gerr);
            std::error_code ec_rm;
            std::filesystem::remove(tmp_sve, ec_rm);
            if (!ok_sve || sve.n_tokens != 3 || sve.n_embd != 4 || sve.data.size() != 12u || sve.data[11] != 12.0f) {
                std::fprintf(stderr, "FAIL: concatenated .sve loader failed (%s)\n", gerr.c_str());
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Sampler (LangGuard after_think+fence) & Multi-Image .sve loader\n");
        }

        // 13. Phase XT-1: EngramDequantMXFP8Kernel (Xe2 SLM 256-entry LUT + UE8M0 + 0xFF NaN guard + 272B stride) 0-ULP
        {
            constexpr uint32_t kRows = 16u;
            constexpr uint32_t kStride = 272u;
            std::vector<uint8_t> raw(kRows * kStride, 0xCCu);  // non-zero padding in [264..271] to verify stride isolation
            // Covers full finite dynamic range + 0xFF NaN guard (2^-111 .. 2^+113 so all 256 F8_E4M3FN codes stay normal finite FP32)
            const uint8_t test_scales[8] = {16u, 64u, 118u, 126u, 127u, 128u, 240u, 255u};
            for (uint32_t r = 0; r < kRows; ++r) {
                uint8_t* row = raw.data() + (size_t) r * kStride;
                for (uint32_t d = 0; d < 256u; ++d) {
                    row[d] = (uint8_t) ((d + r * 17u) & 0xFFu);  // covers all 256 F8_E4M3FN codes including 0x7F/0xFF NaN!
                }
                for (uint32_t g = 0; g < 8u; ++g) {
                    row[256u + g] = test_scales[(g + r) & 7u];
                }
            }
            // Dedicated extreme-exponent row (row 15): e=0 (2^-127) with normal w=2.0 (0x40), e=254 (2^127) with w=1.0 (0x38), e=255 (NaN->0)
            {
                uint8_t* row = raw.data() + (size_t) (kRows - 1u) * kStride;
                for (uint32_t d = 0; d < 256u; ++d) row[d] = (d < 128u) ? 0x40u : 0x38u;
                row[256u + 0u] = 0u;    // 2^-127 * 2.0 = 2^-126 (exact min normal FP32)
                row[256u + 1u] = 1u;    // 2^-126 * 2.0 = 2^-125
                row[256u + 4u] = 254u;  // 2^127  * 1.0 = 2^127  (exact max power-of-2 FP32)
                row[256u + 7u] = 255u;  // NaN guard -> 0.0f
            }
            std::vector<float> ref_f32(kRows * 256u, 0.0f);
            for (uint32_t r = 0; r < kRows; ++r) {
                const uint8_t* row = raw.data() + (size_t) r * kStride;
                for (uint32_t d = 0; d < 256u; ++d) {
                    const float w = archi_own::ds4_fp4::fp8_e4m3_to_f32(row[d]);
                    const float s = archi_own::ds4_fp4::ue8m0_to_f32(row[256u + (d >> 5)]);
                    ref_f32[(size_t) r * 256u + d] = w * s;
                }
            }
            uint8_t* d_raw = sycl::malloc_device<uint8_t>(raw.size(), q);
            float* d_out = sycl::malloc_device<float>(ref_f32.size(), q);
            q.memcpy(d_raw, raw.data(), raw.size());
            archi_own::ds4_sycl::launch_engram_dequant_mxfp8(q, d_raw, d_out, kRows, kStride);
            std::vector<float> got_f32(ref_f32.size(), -1.0f);
            q.memcpy(got_f32.data(), d_out, got_f32.size() * sizeof(float)).wait();
            sycl::free(d_raw, q);
            sycl::free(d_out, q);
            size_t bit_mismatches = 0;
            size_t nonfinite = 0;
            for (size_t i = 0; i < ref_f32.size(); ++i) {
                if (!std::isfinite(got_f32[i])) ++nonfinite;
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &ref_f32[i], 4);
                std::memcpy(&b, &got_f32[i], 4);
                // Allow signed zero equivalence (+0.0 vs -0.0); require exact bit match on all non-zero values
                if (a != b && !(ref_f32[i] == 0.0f && got_f32[i] == 0.0f)) ++bit_mismatches;
            }
            if (bit_mismatches != 0u || nonfinite != 0u) {
                std::fprintf(stderr, "FAIL: EngramDequantMXFP8Kernel mismatch=%zu nonfinite=%zu\n",
                             bit_mismatches, nonfinite);
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] EngramDequantMXFP8Kernel (SLM 256-LUT + UE8M0 + 0xFF guard + 272B stride: 0-ULP EXACT)\n");
        }

        // 14. Phase XT-1: Lossless temperature > 0 Speculative Rejection Sampling (top_k + top_p, 100k trials)
        {
            archi_own::lang_guard::BiasGroupRegistry reg;
            std::string gerr;
            archi_ds4::Ds4ServeSampling sp{};
            sp.base.temperature = 0.7f;
            sp.base.top_k = 8;
            sp.base.top_p = 0.92f;
            sp.base.seed = 20261217ull;
            archi_ds4::Ds4TokenSampler sampler;
            sampler.prepare(12, sp, reg, gerr);

            const std::vector<float> tgt_logits = {2.1f, 1.8f, 1.2f, 0.9f, 0.4f, 0.1f, -0.5f, -1.0f, -2.0f, -3.0f, -4.0f, -5.0f};
            const std::vector<float> drf_logits = {1.5f, 2.3f, 0.6f, 1.4f, 0.2f, 0.5f, -0.2f, -0.8f, -1.5f, -2.5f, -3.5f, -4.5f};
            std::vector<int32_t> empty_recent;
            archi_ds4::SparseProbDist p_dist, q_dist;
            sampler.compute_distribution(tgt_logits.data(), empty_recent, p_dist);
            sampler.compute_distribution(drf_logits.data(), empty_recent, q_dist);

            constexpr int kTrials = 100000;
            std::vector<int> counts(12, 0);
            int acc_cnt = 0;
            for (int t = 0; t < kTrials; ++t) {
                const int32_t x = sampler.sample_from_dist(q_dist);
                int32_t out_tok = -1;
                if (sampler.speculative_accept_or_resample(p_dist, q_dist, x, out_tok)) ++acc_cnt;
                if (out_tok < 0 || out_tok >= 12) {
                    std::fprintf(stderr, "FAIL: speculative_accept_or_resample OOB tok=%d\n", out_tok);
                    return 1;
                }
                ++counts[(size_t) out_tok];
            }
            double tv_dist = 0.0;
            for (int v = 0; v < 12; ++v) {
                const double emp = (double) counts[(size_t) v] / (double) kTrials;
                const double exact_p = p_dist.prob_of(v);
                tv_dist += 0.5 * std::fabs(emp - exact_p);
            }
            if (tv_dist > 0.008) {
                std::fprintf(stderr, "FAIL: Speculative Rejection Sampling TV=%.5f > 0.008\n", tv_dist);
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Lossless temp>0 Speculative Rejection Sampling (100k trials, TV=%.5f, accept=%.3f)\n",
                         tv_dist, (double) acc_cnt / (double) kTrials);
        }

        // 15. Phase XT-1: Dual-Queue (q + q_copy sharing sycl::context) double-buffered H2D + Compute 0-bit integrity
        {
            sycl::queue q_copy(q.get_context(), dev, sycl::property::queue::in_order{});
            constexpr size_t kN = 4096u;
            float* h_pin0 = sycl::malloc_host<float>(kN, q);
            float* h_pin1 = sycl::malloc_host<float>(kN, q);
            float* d_stage0 = sycl::malloc_device<float>(kN, q);
            float* d_stage1 = sycl::malloc_device<float>(kN, q);
            float* d_acc = sycl::malloc_device<float>(kN, q);
            q.memset(d_acc, 0, kN * sizeof(float)).wait();
            for (size_t i = 0; i < kN; ++i) {
                h_pin0[i] = (float) (i % 97u) * 0.25f;
                h_pin1[i] = (float) ((i * 3u) % 89u) * 0.5f;
            }
            sycl::event ev_c0 = q_copy.memcpy(d_stage0, h_pin0, kN * sizeof(float));
            sycl::event ev_c1 = q_copy.memcpy(d_stage1, h_pin1, kN * sizeof(float));
            ev_c0.wait();
            sycl::event ev_k0{};
            launch_add_inplace(q, d_acc, d_stage0, kN, 1.0f, &ev_k0);
            ev_c1.wait();
            sycl::event ev_k1{};
            launch_add_inplace(q, d_acc, d_stage1, kN, 1.0f, &ev_k1);
            std::vector<float> got(kN, 0.0f);
            ev_k0.wait();
            ev_k1.wait();
            q.memcpy(got.data(), d_acc, kN * sizeof(float)).wait();
            bool ok_dq = true;
            for (size_t i = 0; i < kN; ++i) {
                if (got[i] != h_pin0[i] + h_pin1[i]) { ok_dq = false; break; }
            }
            sycl::free(h_pin0, q); sycl::free(h_pin1, q);
            sycl::free(d_stage0, q); sycl::free(d_stage1, q); sycl::free(d_acc, q);
            if (!ok_dq) {
                std::fprintf(stderr, "FAIL: Dual-Queue q_copy + q_compute double-buffer mismatch\n");
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Dual-Queue Copy Engine (q_copy + q_compute double-buffer 0-bit match)\n");
        }

        // Test 16: Phase XT-6 Track 1 tier-invariant ascending-expert-ID slot reduction (0-ULP across ANY tier order!)
        {
            const uint32_t D = 256u, d_ff = 256u, tc_w = 4u, max_k = 8u;
            const int32_t gu_ty = 16, d_ty = 19;
            const size_t gu_rb = own::cpu::traits::row_size(gu_ty, (int64_t) D);
            const size_t d_rb = own::cpu::traits::row_size(d_ty, (int64_t) d_ff);
            const size_t up_off = (size_t) d_ff * gu_rb;
            const size_t down_off = 2u * up_off;
            const size_t blob_b = down_off + (size_t) D * d_rb;
            auto make_blob = [&](uint32_t salt) {
                std::vector<uint8_t> b(blob_b);
                for (size_t i = 0; i < blob_b; ++i) b[i] = (uint8_t) ((i * (31u + salt * 17u) + salt * 7u) & 0xFFu);
                for (size_t off = 0; off < down_off; off += 66u) { b[off] = 0x00u; b[off + 1] = 0x2Cu; }
                for (size_t off = down_off; off < blob_b; off += 50u) { b[off] = 0x00u; b[off + 1] = 0x2Cu; }
                return b;
            };
            auto b0 = make_blob(1), b1 = make_blob(2), b2 = make_blob(3);
            std::vector<float> x_h(tc_w * D), base_sub(tc_w * D);
            for (size_t i = 0; i < x_h.size(); ++i) {
                x_h[i] = std::sin((float) i * 0.11f) * 0.35f;
                base_sub[i] = std::cos((float) i * 0.07f) * 0.2f;
            }
            uint8_t* db[3] = {
                sycl::malloc_device<uint8_t>(blob_b, q),
                sycl::malloc_device<uint8_t>(blob_b, q),
                sycl::malloc_device<uint8_t>(blob_b, q),
            };
            q.memcpy(db[0], b0.data(), blob_b);
            q.memcpy(db[1], b1.data(), blob_b);
            q.memcpy(db[2], b2.data(), blob_b);
            float* d_x = sycl::malloc_device<float>(x_h.size(), q);
            float* d_act = sycl::malloc_device<float>(16u * d_ff, q);
            float* d_out = sycl::malloc_device<float>(16u * D, q);
            float* d_slot_out = sycl::malloc_device<float>(tc_w * max_k * D, q);
            float* d_slot_wts = sycl::malloc_device<float>(tc_w * max_k, q);
            float* d_sub_a = sycl::malloc_device<float>(tc_w * D, q);
            float* d_sub_b = sycl::malloc_device<float>(tc_w * D, q);
            Ds4ExpertTaskDesc* d_tasks = sycl::malloc_device<Ds4ExpertTaskDesc>(3, q);
            q.memcpy(d_x, x_h.data(), x_h.size() * sizeof(float));
            q.memcpy(d_sub_a, base_sub.data(), base_sub.size() * sizeof(float));
            q.memcpy(d_sub_b, base_sub.data(), base_sub.size() * sizeof(float));

            // Order A: all 3 experts in one batch [E0, E1, E2] (simulating all-L1)
            Ds4ExpertTaskDesc t_all[3]{};
            for (int e = 0; e < 3; ++e) {
                t_all[e].blob = db[e];
                t_all[e].nt = tc_w;
                t_all[e].out_slot_base = (uint32_t) (e * tc_w);
                for (uint32_t t = 0; t < tc_w; ++t) {
                    t_all[e].tids[t] = (int32_t) t;
                    t_all[e].twts[t] = 0.3f + 0.1f * (float) e + 0.02f * (float) t;
                    t_all[e].slot_k[t] = (uint8_t) e;
                }
            }
            Ds4TokKCounts kc{};
            for (uint32_t t = 0; t < tc_w; ++t) kc.n[t] = 3u;
            q.memcpy(d_tasks, t_all, sizeof(t_all));
            launch_batched_experts_to_slots_f32(q, d_tasks, 3u, tc_w, tc_w, max_k, d_x, d_act, d_out,
                                                d_slot_out, d_slot_wts, D, d_ff, gu_ty, gu_rb, up_off, d_ty, d_rb, down_off, 10.0f);
            launch_deterministic_slot_reduce(q, d_slot_out, d_slot_wts, d_sub_a, kc, tc_w, max_k, D);

            // Order B: reversed/split tiers [E2] (L1), then [E0] (L2), then [E1] (L3)
            const int perm[3] = {2, 0, 1};
            Ds4ExpertTaskDesc t_perm[3]{};
            for (int p = 0; p < 3; ++p) {
                t_perm[p] = t_all[perm[p]];
                t_perm[p].out_slot_base = 0u;
                q.memcpy(d_tasks, &t_perm[p], sizeof(Ds4ExpertTaskDesc));
                launch_batched_experts_to_slots_f32(q, d_tasks, 1u, tc_w, tc_w, max_k, d_x, d_act, d_out,
                                                    d_slot_out, d_slot_wts, D, d_ff, gu_ty, gu_rb, up_off, d_ty, d_rb, down_off, 10.0f);
            }
            launch_deterministic_slot_reduce(q, d_slot_out, d_slot_wts, d_sub_b, kc, tc_w, max_k, D);

            std::vector<float> got_a(tc_w * D), got_b(tc_w * D);
            q.memcpy(got_a.data(), d_sub_a, got_a.size() * sizeof(float));
            q.memcpy(got_b.data(), d_sub_b, got_b.size() * sizeof(float)).wait();
            const bool exact_slot = (std::memcmp(got_a.data(), got_b.data(), got_a.size() * sizeof(float)) == 0);
            for (int e = 0; e < 3; ++e) sycl::free(db[e], q);
            sycl::free(d_x, q); sycl::free(d_act, q); sycl::free(d_out, q);
            sycl::free(d_slot_out, q); sycl::free(d_slot_wts, q);
            sycl::free(d_sub_a, q); sycl::free(d_sub_b, q); sycl::free(d_tasks, q);
            if (!exact_slot) {
                std::fprintf(stderr, "FAIL: Track 1 tier-invariant slot reduction NOT 0-ULP!\n");
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Track 1 Tier-Invariant Slot Reduction (L1/L2/L3 reordered: 0-ULP BIT-EXACT)\n");
        }

        // Test 17: Phase XT-6 Track 2 GPU-side DsparkBuildPackedTasksKernel (zero host sync) vs host sort 0-ULP
        {
            const uint32_t n_blk = 5u, K = 3u, max_t = 15u;
            const int32_t h_ids[15] = {7, 2, 11, 2, 5, 7, 11, 0, 2, 5, 7, 1, 2, 11, 9};
            const float h_wts[15] = {0.5f, 0.3f, 0.2f, 0.4f, 0.4f, 0.2f, 0.6f, 0.2f, 0.2f, 0.3f, 0.5f, 0.2f, 0.3f, 0.4f, 0.3f};
            int32_t* d_ids = sycl::malloc_device<int32_t>(15, q);
            float* d_wts = sycl::malloc_device<float>(15, q);
            Ds4ExpertTaskDesc* d_tasks = sycl::malloc_device<Ds4ExpertTaskDesc>(max_t, q);
            q.memcpy(d_ids, h_ids, sizeof(h_ids));
            q.memcpy(d_wts, h_wts, sizeof(h_wts));
            const uint8_t* fake_base = reinterpret_cast<const uint8_t*>(0x100000ull);
            const size_t fake_stride = 4096u;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(16, 16),
                               archi_own::ds4_dspark::detail_dspark_sycl::DsparkBuildPackedTasksKernel{
                                   d_ids, d_wts, fake_base, fake_stride, d_tasks, n_blk, K, max_t});
            });
            std::vector<Ds4ExpertTaskDesc> got(max_t);
            q.memcpy(got.data(), d_tasks, max_t * sizeof(Ds4ExpertTaskDesc)).wait();
            sycl::free(d_ids, q); sycl::free(d_wts, q); sycl::free(d_tasks, q);

            // Unique sorted experts: {0, 1, 2, 5, 7, 9, 11} -> 7 tasks, remaining 8 slots have nt == 0
            const int32_t exp_e[7] = {0, 1, 2, 5, 7, 9, 11};
            const uint32_t exp_nt[7] = {1, 1, 4, 2, 3, 1, 3};
            uint32_t cur_slot = 0u;
            bool ok_t = true;
            for (uint32_t g = 0; g < 7u; ++g) {
                if (got[g].blob != fake_base + (size_t) exp_e[g] * fake_stride ||
                    got[g].nt != exp_nt[g] || got[g].out_slot_base != cur_slot) {
                    ok_t = false;
                }
                cur_slot += exp_nt[g];
            }
            for (uint32_t g = 7u; g < max_t; ++g) {
                if (got[g].nt != 0u) ok_t = false;
            }
            if (!ok_t) {
                std::fprintf(stderr, "FAIL: Track 2 DsparkBuildPackedTasksKernel mismatch\n");
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Track 2 DsparkBuildPackedTasksKernel (GPU-side 0-sync task builder)\n");
        }

        // Test 18: Phase XT-6 Track 4 filter_and_renorm_router_topk (Top-5, Top-4, Adaptive cum_mass + weight preservation)
        {
            const int32_t in_ids[6] = {10, 20, 30, 40, 50, 60};
            const float in_wts[6] = {0.45f, 0.35f, 0.30f, 0.25f, 0.10f, 0.05f};  // sum = 1.50
            int32_t out_ids[6]{};
            float out_wts[6]{};
            // Adaptive cum_mass=0.88 starting at L20: L19 stays full Top-6, L20 drops bottom 2 (0.45+0.35+0.30+0.25=1.35 >= 0.88*1.50=1.32) -> keeps 4
            const uint32_t k19 = archi_ds4::Ds4Engine::filter_and_renorm_router_topk(19u, 1u, 6u, in_ids, in_wts, out_ids, out_wts, 0u, 0.88f, 20u, 4u);
            float sum19 = 0.0f;
            for (int i = 0; i < 6; ++i) sum19 += out_wts[i];
            const uint32_t k20 = archi_ds4::Ds4Engine::filter_and_renorm_router_topk(20u, 1u, 6u, in_ids, in_wts, out_ids, out_wts, 0u, 0.88f, 20u, 4u);
            float sum20 = 0.0f;
            for (int i = 0; i < 6; ++i) sum20 += out_wts[i];
            if (k19 != 6u || k20 != 4u || std::fabs(sum19 - 1.50f) > 1e-5f || std::fabs(sum20 - 1.50f) > 1e-5f ||
                out_ids[4] != -1 || out_ids[5] != -1) {
                std::fprintf(stderr, "FAIL: Track 4 filter_and_renorm_router_topk k19=%u k20=%u sum19=%.5f sum20=%.5f\n",
                             k19, k20, sum19, sum20);
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Track 4 Adaptive Top-K / cum_mass filter & exact weight renorm\n");
        }

        // Test 19: v1.13.0 DeepSeek-V4.1 5120d mHC 4-stream ControlVector (project Rank-2 & add) SYCL vs CPU parity
        {
            const uint32_t T = 3u, HC = 4u, D = 5120u;
            std::vector<float> H0((size_t) T * HC * D), v1(D), v2(D);
            for (size_t i = 0; i < H0.size(); ++i) H0[i] = std::sin((float) i * 0.013f) * 0.7f;
            double n1 = 0.0, n2 = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                v1[d] = std::cos((float) d * 0.017f);
                n1 += (double) v1[d] * (double) v1[d];
            }
            n1 = std::sqrt(n1);
            for (uint32_t d = 0; d < D; ++d) v1[d] = (float) ((double) v1[d] / n1);
            double dot12 = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                v2[d] = std::sin((float) d * 0.029f + 0.3f);
                dot12 += (double) v2[d] * (double) v1[d];
            }
            for (uint32_t d = 0; d < D; ++d) {
                v2[d] -= (float) (dot12 * (double) v1[d]);
                n2 += (double) v2[d] * (double) v2[d];
            }
            n2 = std::sqrt(n2);
            for (uint32_t d = 0; d < D; ++d) v2[d] = (float) ((double) v2[d] / n2);

            archi_own::ds4_cvec::Ds4CvecHostData host{};
            host.loaded = true;
            host.mode = 0;  // project
            host.first_layer = 0;
            host.last_layer = 0;
            host.n_layers = 1u;
            host.n_embd = D;
            host.rank = 2;
            host.dir1 = v1;
            host.s1 = {1.0f};
            host.dir2 = v2;
            host.s2 = {0.8f};

            archi_own::ds4_sycl::Ds4CvecDeviceState st{};
            std::string cerr;
            if (!st.upload(q, host, cerr)) {
                std::fprintf(stderr, "FAIL: Ds4CvecDeviceState::upload: %s\n", cerr.c_str());
                return 1;
            }
            float* d_H = sycl::malloc_device<float>(H0.size(), q);
            q.memcpy(d_H, H0.data(), H0.size() * sizeof(float));
            archi_own::ds4_sycl::launch_ds4_mhc4_cvec_apply(q, d_H, 0u, T, HC, D, st, 1.0f, 1.0f);
            std::vector<float> H_gpu(H0.size());
            q.memcpy(H_gpu.data(), d_H, H0.size() * sizeof(float)).wait();

            std::vector<float> H_cpu = H0;
            archi_own::ds4_cvec::apply_mhc4_cvec_cpu(H_cpu.data(), T, HC, D, 0,
                                                     v1.data(), 1.0f, 1.0f, v2.data(), 0.8f, 1.0f);
            const auto mc = archi_own::ds4_gold::compare_f32_vectors(H_cpu.data(), H_gpu.data(), H0.size());

            // Verify 4-stream mean orthogonality (<h_bar', v1> == 0) and exact uniform delta across all 4 streams!
            double max_ortho = 0.0, max_stream_diff = 0.0;
            for (uint32_t t = 0; t < T; ++t) {
                double d_dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    const double d0 = (double) H_gpu[((size_t) t * HC + 0u) * D + d] - (double) H0[((size_t) t * HC + 0u) * D + d];
                    double mean_after = 0.0;
                    for (uint32_t s = 0; s < HC; ++s) {
                        const double v_after = (double) H_gpu[((size_t) t * HC + s) * D + d];
                        const double ds = v_after - (double) H0[((size_t) t * HC + s) * D + d];
                        max_stream_diff = (std::max)(max_stream_diff, std::fabs(ds - d0));
                        mean_after += v_after;
                    }
                    d_dot += (mean_after * 0.25) * (double) v1[d];
                }
                max_ortho = (std::max)(max_ortho, std::fabs(d_dot));
            }
            sycl::free(d_H, q);
            st.release(q);
            if (mc.max_abs > 1e-5 || max_ortho > 1e-4 || max_stream_diff > 1e-6) {
                std::fprintf(stderr, "FAIL: Ds4Mhc4CvecKernel parity=%.2e ortho=%.2e sdiff=%.2e\n",
                             mc.max_abs, max_ortho, max_stream_diff);
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] 5120d mHC 4-stream ControlVector (max_abs=%.2e, ortho=%.2e, uniform_delta=%.2e)\n",
                         mc.max_abs, max_ortho, max_stream_diff);
        }

        // Test 20: Phase XT-7B Tree Attention (T1 2+2+1) + logical-pos SWA-128 left-boundary + De-RoPE + SWA Compact 0-ULP
        {
            using namespace archi_own::ds4_tree;
            const uint32_t n_head = 64u, rope_dim = 64u, swa_win = 128u;
            const int32_t pos0 = 131;  // crosses SWA-128 boundary (pos0+3 - 128 = 6 > 0)!
            const Ds4TreeMeta t1 = make_canonical_t1_meta();  // parents: [-1, 0, 0, 1, 2, 3], W=6
            std::vector<double> inv_d;
            archi_own::ds4_math::rope_build_inv_freq(rope_dim, 160000.0f, false, 1.0f, 0.0f, 32.0f, 1.0f, inv_d);
            std::vector<float> inv_f(inv_d.begin(), inv_d.end());

            // Pre-populate SWA ring for positions [0..pos0-1]
            std::vector<float> ring_h((size_t) kSwaRingCap * 512u, 0.0f);
            for (int32_t p = 0; p < pos0; ++p) {
                const uint32_t sl = (uint32_t) (p % (int32_t) kSwaRingCap);
                for (uint32_t d = 0u; d < 512u; ++d) {
                    ring_h[(size_t) sl * 512u + d] = std::sin((float) (p * 13 + (int32_t) d) * 0.017f) * 0.25f;
                }
            }
            // Build 6 distinct window Q/K vectors (nodes 0..5); branch 2 (n2 -> n4) has completely different values from branch 1 (n1 -> n3 -> n5)!
            std::vector<float> q_raw(6u * n_head * 512u), k_raw(6u * 512u), sinks_h(n_head, 0.15f);
            for (size_t i = 0; i < q_raw.size(); ++i) q_raw[i] = std::cos((float) i * 0.007f) * 0.2f;
            for (uint32_t w = 0u; w < 6u; ++w) {
                for (uint32_t d = 0u; d < 512u; ++d) {
                    k_raw[(size_t) w * 512u + d] = std::sin((float) ((w + 1u) * 37u + d) * 0.031f) * 0.35f;
                }
            }

            SwaRingBuffer ring_tree{}, ring_seq{};
            ring_tree.alloc(q, kSwaRingCap);
            ring_seq.alloc(q, kSwaRingCap);
            q.memcpy(ring_tree.data, ring_h.data(), ring_h.size() * sizeof(float));
            q.memcpy(ring_seq.data, ring_h.data(), ring_h.size() * sizeof(float));

            float* d_inv = sycl::malloc_device<float>(inv_f.size(), q);
            float* d_sinks = sycl::malloc_device<float>(n_head, q);
            float* d_q_tree = sycl::malloc_device<float>(q_raw.size(), q);
            float* d_k_tree = sycl::malloc_device<float>(k_raw.size(), q);
            float* d_o_tree = sycl::malloc_device<float>(q_raw.size(), q);
            float* d_q_seq = sycl::malloc_device<float>((size_t) n_head * 512u, q);
            float* d_k_seq = sycl::malloc_device<float>(512u, q);
            float* d_o_seq = sycl::malloc_device<float>((size_t) n_head * 512u, q);
            q.memcpy(d_inv, inv_f.data(), inv_f.size() * sizeof(float));
            q.memcpy(d_sinks, sinks_h.data(), n_head * sizeof(float));
            q.memcpy(d_q_tree, q_raw.data(), q_raw.size() * sizeof(float));
            q.memcpy(d_k_tree, k_raw.data(), k_raw.size() * sizeof(float));

            Ds4ExplicitPos epos{};
            epos.active = 1u;
            for (uint32_t w = 0u; w < 6u; ++w) epos.pos[w] = pos0 + (int32_t) t1.pos_off[w];
            launch_tail_rope(q, d_q_tree, d_inv, 6u, n_head, 512u, rope_dim, pos0, 1, false, epos);
            launch_tail_rope(q, d_k_tree, d_inv, 6u, 1u, 512u, rope_dim, pos0, 1, false, epos);
            launch_csa2_gqa_attn_derope(q, d_q_tree, ring_tree, d_k_tree, nullptr, nullptr, nullptr,
                                        d_sinks, d_inv, d_o_tree, 6u, n_head, swa_win, 0u, rope_dim,
                                        pos0, false, false, 0, t1);
            launch_swa_ring_commit(q, d_k_tree, ring_tree, 6u, pos0);

            // Verify second branch path [0, 2, 4] bit-identically against sequential T=1 execution!
            const uint32_t path_b2[3] = {0u, 2u, 4u};
            std::vector<float> o_tree_h(q_raw.size()), o_seq_h((size_t) n_head * 512u);
            q.memcpy(o_tree_h.data(), d_o_tree, o_tree_h.size() * sizeof(float)).wait();
            bool all_0ulp = true;
            for (uint32_t d = 0u; d < 3u; ++d) {
                const uint32_t w = path_b2[d];
                const int32_t p = pos0 + (int32_t) d;
                q.memcpy(d_q_seq, q_raw.data() + (size_t) w * n_head * 512u, (size_t) n_head * 512u * sizeof(float));
                q.memcpy(d_k_seq, k_raw.data() + (size_t) w * 512u, 512u * sizeof(float));
                launch_tail_rope(q, d_q_seq, d_inv, 1u, n_head, 512u, rope_dim, p, 1, false);
                launch_tail_rope(q, d_k_seq, d_inv, 1u, 1u, 512u, rope_dim, p, 1, false);
                launch_csa2_gqa_attn_derope(q, d_q_seq, ring_seq, d_k_seq, nullptr, nullptr, nullptr,
                                            d_sinks, d_inv, d_o_seq, 1u, n_head, swa_win, 0u, rope_dim,
                                            p, false, false, 0);
                launch_swa_ring_commit(q, d_k_seq, ring_seq, 1u, p);
                q.memcpy(o_seq_h.data(), d_o_seq, o_seq_h.size() * sizeof(float)).wait();
                if (std::memcmp(o_tree_h.data() + (size_t) w * n_head * 512u, o_seq_h.data(), o_seq_h.size() * sizeof(float)) != 0) {
                    all_0ulp = false;
                }
            }
            // Verify SwaRingCompactTreeKernel makes ring_tree match ring_seq on slots [pos0, pos0+1, pos0+2] 0-ULP!
            launch_swa_ring_compact_tree(q, &ring_tree, 1u, path_b2, 3u, pos0);
            std::vector<float> rt_after((size_t) kSwaRingCap * 512u), rs_after((size_t) kSwaRingCap * 512u);
            q.memcpy(rt_after.data(), ring_tree.data, rt_after.size() * sizeof(float));
            q.memcpy(rs_after.data(), ring_seq.data, rs_after.size() * sizeof(float)).wait();
            bool ring_0ulp = true;
            for (uint32_t d = 0u; d < 3u; ++d) {
                const uint32_t sl = (uint32_t) ((pos0 + (int32_t) d) % (int32_t) kSwaRingCap);
                if (std::memcmp(rt_after.data() + (size_t) sl * 512u, rs_after.data() + (size_t) sl * 512u, 512u * sizeof(float)) != 0) {
                    ring_0ulp = false;
                }
            }
            ring_tree.free(q); ring_seq.free(q);
            sycl::free(d_inv, q); sycl::free(d_sinks, q);
            sycl::free(d_q_tree, q); sycl::free(d_k_tree, q); sycl::free(d_o_tree, q);
            sycl::free(d_q_seq, q); sycl::free(d_k_seq, q); sycl::free(d_o_seq, q);
            if (!all_0ulp || !ring_0ulp) {
                std::fprintf(stderr, "FAIL: XT-7B Tree Attention/De-RoPE/SWA-Compact 0-ULP failed (attn=%d ring=%d)\n",
                             all_0ulp ? 1 : 0, ring_0ulp ? 1 : 0);
                return 1;
            }
            std::fprintf(stderr, "[ds4-selftest] [PASS] Phase XT-7B Tree Attention + Logical SWA-128 Boundary + De-RoPE + SWA Compact (0-ULP BIT-EXACT)\n");
        }

        // Test 21: Phase XT-8A Fused [Q_a; KV] + Strided RMSNorm + SYCL Command Graph + Ds4StepCtrl + Pinned USM Doorbell
        // Multi-round parity (pos0 mutation & tree_mode off -> T1 -> T2 -> T1+need_h_x): 0-ULP bit-exact vs Eager!
        {
            using namespace archi_own::ds4_tree;
            const bool db_ok = ds4_probe_doorbell_visible(q);
            std::fprintf(stderr, "[ds4-selftest] XT-8A doorbell_probe=%d\n", db_ok ? 1 : 0);

            // (a) Fused [attn_q_a; attn_kv] + strided RMSNorm vs 2 separate GEMV + RMSNorm (Q8_0, 0-ULP bit-exact)
            {
                const uint32_t T = 5u, K = 512u, N_qa = 128u, N_kv = 64u, N_tot = N_qa + N_kv;
                const int32_t ty = 8;  // Q8_0
                const size_t rb = own::cpu::traits::row_size(ty, (int64_t) K);
                std::vector<uint8_t> w_tot((size_t) N_tot * rb);
                for (size_t i = 0; i < w_tot.size(); ++i) w_tot[i] = (uint8_t) ((i * 59u + 13u) & 0xFFu);
                for (size_t off = 0; off < w_tot.size(); off += 34u) { w_tot[off] = 0x00u; w_tot[off + 1] = 0x2Cu; }
                std::vector<float> x_h((size_t) T * K), nw_qa(N_qa), nw_kv(N_kv);
                for (size_t i = 0; i < x_h.size(); ++i) x_h[i] = std::sin((float) i * 0.051f) * 0.4f;
                for (uint32_t d = 0; d < N_qa; ++d) nw_qa[d] = 0.7f + 0.2f * std::cos((float) d * 0.07f);
                for (uint32_t d = 0; d < N_kv; ++d) nw_kv[d] = 0.8f + 0.2f * std::sin((float) d * 0.09f);

                uint8_t* d_wt = sycl::malloc_device<uint8_t>(w_tot.size(), q);
                float* d_x = sycl::malloc_device<float>(x_h.size(), q);
                float* d_nw_qa = sycl::malloc_device<float>(N_qa, q);
                float* d_nw_kv = sycl::malloc_device<float>(N_kv, q);
                float* d_qkv = sycl::malloc_device<float>((size_t) T * N_tot, q);
                float* d_qa_sep = sycl::malloc_device<float>((size_t) T * N_qa, q);
                float* d_kv_sep = sycl::malloc_device<float>((size_t) T * N_kv, q);
                float* d_qa_fus = sycl::malloc_device<float>((size_t) T * N_qa, q);
                float* d_kv_fus = sycl::malloc_device<float>((size_t) T * N_kv, q);
                q.memcpy(d_wt, w_tot.data(), w_tot.size());
                q.memcpy(d_x, x_h.data(), x_h.size() * sizeof(float));
                q.memcpy(d_nw_qa, nw_qa.data(), N_qa * sizeof(float));
                q.memcpy(d_nw_kv, nw_kv.data(), N_kv * sizeof(float));

                // Separate path
                launch_ds4_matmul(q, d_wt, rb, ty, d_x, d_qa_sep, T, N_qa, K, K, N_qa, false, nullptr, false);
                launch_rms_norm_rows(q, d_qa_sep, d_nw_qa, d_qa_sep, T, N_qa, 1e-20f);
                launch_ds4_matmul(q, d_wt + (size_t) N_qa * rb, rb, ty, d_x, d_kv_sep, T, N_kv, K, K, N_kv, false, nullptr, false);
                launch_rms_norm_rows(q, d_kv_sep, d_nw_kv, d_kv_sep, T, N_kv, 1e-20f);

                // Fused vertical projection + strided RMSNorm path
                launch_ds4_matmul(q, d_wt, rb, ty, d_x, d_qkv, T, N_tot, K, K, N_tot, false, nullptr, false);
                launch_rms_norm_rows(q, d_qkv, d_nw_qa, d_qa_fus, T, N_qa, 1e-20f, N_tot);
                launch_rms_norm_rows(q, d_qkv + N_qa, d_nw_kv, d_kv_fus, T, N_kv, 1e-20f, N_tot);

                std::vector<float> h_qa_s((size_t) T * N_qa), h_qa_f((size_t) T * N_qa);
                std::vector<float> h_kv_s((size_t) T * N_kv), h_kv_f((size_t) T * N_kv);
                q.memcpy(h_qa_s.data(), d_qa_sep, h_qa_s.size() * sizeof(float));
                q.memcpy(h_qa_f.data(), d_qa_fus, h_qa_f.size() * sizeof(float));
                q.memcpy(h_kv_s.data(), d_kv_sep, h_kv_s.size() * sizeof(float));
                q.memcpy(h_kv_f.data(), d_kv_fus, h_kv_f.size() * sizeof(float)).wait();
                const bool qa_exact = (std::memcmp(h_qa_s.data(), h_qa_f.data(), h_qa_s.size() * sizeof(float)) == 0);
                const bool kv_exact = (std::memcmp(h_kv_s.data(), h_kv_f.data(), h_kv_s.size() * sizeof(float)) == 0);
                sycl::free(d_wt, q); sycl::free(d_x, q); sycl::free(d_nw_qa, q); sycl::free(d_nw_kv, q);
                sycl::free(d_qkv, q); sycl::free(d_qa_sep, q); sycl::free(d_kv_sep, q);
                sycl::free(d_qa_fus, q); sycl::free(d_kv_fus, q);
                if (!qa_exact || !kv_exact) {
                    std::fprintf(stderr, "FAIL: XT-8A fused [Q_a;KV]+strided RMSNorm not 0-ULP (qa=%d kv=%d)\n",
                                 qa_exact ? 1 : 0, kv_exact ? 1 : 0);
                    return 1;
                }
            }

            // (b) Multi-round Graph + Ds4StepCtrl + Router Doorbell vs Eager parity across changing pos0 & tree modes!
#if ARCHI_DS4_HAS_SYCL_GRAPH
            if (db_ok) {
                const uint32_t W = 6u, n_head = 64u, rope_dim = 64u, swa_win = 128u;
                const uint32_t n_exp = 64u, top_k = 6u, D_small = 256u;
                std::vector<double> inv_d;
                archi_own::ds4_math::rope_build_inv_freq(rope_dim, 160000.0f, false, 1.0f, 0.0f, 32.0f, 1.0f, inv_d);
                std::vector<float> inv_f(inv_d.begin(), inv_d.end());

                std::vector<float> ring_init((size_t) kSwaRingCap * 512u, 0.0f);
                for (uint32_t p = 0u; p < kSwaRingCap; ++p) {
                    for (uint32_t d = 0u; d < 512u; ++d) {
                        ring_init[(size_t) p * 512u + d] = std::sin((float) (p * 19u + d) * 0.013f) * 0.2f;
                    }
                }
                std::vector<float> sinks_h(n_head, 0.12f), rbias_h(n_exp, 0.0f);
                for (uint32_t e = 0u; e < n_exp; ++e) rbias_h[e] = std::cos((float) e * 0.23f) * 0.05f;

                SwaRingBuffer ring_g{}, ring_e{};
                ring_g.alloc(q, kSwaRingCap);
                ring_e.alloc(q, kSwaRingCap);
                q.memcpy(ring_g.data, ring_init.data(), ring_init.size() * sizeof(float));
                q.memcpy(ring_e.data, ring_init.data(), ring_init.size() * sizeof(float));

                float* d_inv = sycl::malloc_device<float>(inv_f.size(), q);
                float* d_sinks = sycl::malloc_device<float>(n_head, q);
                float* d_rbias = sycl::malloc_device<float>(n_exp, q);
                float* d_q_g = sycl::malloc_device<float>((size_t) W * n_head * 512u, q);
                float* d_k_g = sycl::malloc_device<float>((size_t) W * 512u, q);
                float* d_o_g = sycl::malloc_device<float>((size_t) W * n_head * 512u, q);
                float* d_q_e = sycl::malloc_device<float>((size_t) W * n_head * 512u, q);
                float* d_k_e = sycl::malloc_device<float>((size_t) W * 512u, q);
                float* d_o_e = sycl::malloc_device<float>((size_t) W * n_head * 512u, q);
                float* d_rlog = sycl::malloc_device<float>((size_t) W * n_exp, q);
                float* d_hnorm = sycl::malloc_device<float>((size_t) W * D_small, q);
                int32_t* d_rids_e = sycl::malloc_device<int32_t>((size_t) W * top_k, q);
                float* d_rwts_e = sycl::malloc_device<float>((size_t) W * top_k, q);
                Ds4StepCtrl* d_ctrl = sycl::malloc_device<Ds4StepCtrl>(1u, q);
                Ds4StepCtrl* h_ctrl = sycl::malloc_host<Ds4StepCtrl>(1u, q);
                Ds4DecodeSyncSlot* h_slot = sycl::malloc_host<Ds4DecodeSyncSlot>(1u, q);
                std::memset(h_slot, 0, sizeof(Ds4DecodeSyncSlot));
                q.memcpy(d_inv, inv_f.data(), inv_f.size() * sizeof(float));
                q.memcpy(d_sinks, sinks_h.data(), n_head * sizeof(float));
                q.memcpy(d_rbias, rbias_h.data(), n_exp * sizeof(float));
                q.wait();

                // Record ONE invariant command_graph covering RoPE + Tree/Linear Attn + SWA Commit + Router Doorbell!
                namespace sx = sycl::ext::oneapi::experimental;
                sx::command_graph<sx::graph_state::modifiable> gmod(q.get_context(), q.get_device());
                gmod.begin_recording(q);
                launch_tail_rope(q, d_q_g, d_inv, W, n_head, 512u, rope_dim, 0, 1, false, {}, &d_ctrl->pos0, &d_ctrl->epos);
                launch_tail_rope(q, d_k_g, d_inv, W, 1u, 512u, rope_dim, 0, 1, false, {}, &d_ctrl->pos0, &d_ctrl->epos);
                launch_csa2_gqa_attn_derope(q, d_q_g, ring_g, d_k_g, nullptr, nullptr, nullptr,
                                            d_sinks, d_inv, d_o_g, W, n_head, swa_win, 0u, rope_dim,
                                            0, false, false, 0, {}, &d_ctrl->pos0, &d_ctrl->swa_min_pos_dec, &d_ctrl->tree);
                launch_swa_ring_commit(q, d_k_g, ring_g, W, 0, &d_ctrl->pos0);
                launch_router_sqrt_softplus_topk_doorbell(
                    q, d_rlog, d_rbias, d_rbias, nullptr, d_hnorm, h_slot,
                    &d_ctrl->step_seq, &d_ctrl->need_h_x, W, n_exp, top_k, D_small, 2.5f);
                gmod.end_recording(q);
                auto gexec = gmod.finalize();

                struct RoundCase { int32_t pos0; int32_t swa_min; Ds4TreeMeta meta; uint32_t need_hx; };
                const RoundCase rounds[4] = {
                    {131, 0,  make_linear_tree_meta(W), 0u},  // Linear (tree_mode=off)
                    {137, 10, make_canonical_t1_meta(), 0u},  // T1 Root Branch
                    {143, 12, make_canonical_t2_meta(), 0u},  // T2 Depth-1 Branch
                    {149, 15, make_canonical_t1_meta(), 1u},  // T1 + need_h_x=1 (verifies h_norm copy!)
                };

                bool multi_ok = true;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const auto& rc = rounds[r];
                    std::vector<float> q_in((size_t) W * n_head * 512u), k_in((size_t) W * 512u);
                    std::vector<float> rlog_in((size_t) W * n_exp), hn_in((size_t) W * D_small);
                    for (size_t i = 0; i < q_in.size(); ++i) q_in[i] = std::cos((float) (i + r * 31u) * 0.009f) * 0.25f;
                    for (size_t i = 0; i < k_in.size(); ++i) k_in[i] = std::sin((float) (i + r * 47u) * 0.021f) * 0.3f;
                    for (size_t i = 0; i < rlog_in.size(); ++i) rlog_in[i] = std::sin((float) (i + r * 17u) * 0.17f) * 2.0f;
                    for (size_t i = 0; i < hn_in.size(); ++i) hn_in[i] = std::cos((float) (i + r * 11u) * 0.03f);

                    Ds4ExplicitPos epos{};
                    if (rc.meta.is_tree != 0u) {
                        epos.active = 1u;
                        for (uint32_t w = 0u; w < W; ++w) epos.pos[w] = rc.pos0 + (int32_t) rc.meta.pos_off[w];
                    }

                    // Run Graph + Doorbell path
                    *h_ctrl = Ds4StepCtrl{};
                    h_ctrl->pos0 = rc.pos0;
                    h_ctrl->step_seq = r + 1u;
                    h_ctrl->swa_min_pos_dec = rc.swa_min;
                    h_ctrl->need_h_x = rc.need_hx;
                    h_ctrl->tree = rc.meta;
                    h_ctrl->epos = epos;
                    q.memcpy(d_q_g, q_in.data(), q_in.size() * sizeof(float));
                    q.memcpy(d_k_g, k_in.data(), k_in.size() * sizeof(float));
                    q.memcpy(d_rlog, rlog_in.data(), rlog_in.size() * sizeof(float));
                    q.memcpy(d_hnorm, hn_in.data(), hn_in.size() * sizeof(float));
                    q.memcpy(d_ctrl, h_ctrl, sizeof(Ds4StepCtrl));
                    q.ext_oneapi_graph(gexec);

                    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    bool saw_db = false;
                    while (std::chrono::steady_clock::now() < dl) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        if (*reinterpret_cast<const volatile uint32_t*>(&h_slot->route_seq) >= r + 1u) {
                            saw_db = true;
                            break;
                        }
                        archi_ds4::Ds4CpuPool::cpu_pause();
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (!saw_db) { multi_ok = false; break; }

                    // Run Eager reference path
                    q.memcpy(d_q_e, q_in.data(), q_in.size() * sizeof(float));
                    q.memcpy(d_k_e, k_in.data(), k_in.size() * sizeof(float));
                    launch_tail_rope(q, d_q_e, d_inv, W, n_head, 512u, rope_dim, rc.pos0, 1, false, epos);
                    launch_tail_rope(q, d_k_e, d_inv, W, 1u, 512u, rope_dim, rc.pos0, 1, false, epos);
                    launch_csa2_gqa_attn_derope(q, d_q_e, ring_e, d_k_e, nullptr, nullptr, nullptr,
                                                d_sinks, d_inv, d_o_e, W, n_head, swa_win, 0u, rope_dim,
                                                rc.pos0, false, false, rc.swa_min, rc.meta);
                    launch_swa_ring_commit(q, d_k_e, ring_e, W, rc.pos0);
                    launch_router_sqrt_softplus_topk(q, d_rlog, d_rbias, nullptr, d_rids_e, d_rwts_e,
                                                     W, n_exp, top_k, 2.5f, d_rbias, nullptr);

                    std::vector<float> og(q_in.size()), oe(q_in.size());
                    std::vector<int32_t> rids_e((size_t) W * top_k);
                    std::vector<float> rwts_e((size_t) W * top_k);
                    q.memcpy(og.data(), d_o_g, og.size() * sizeof(float));
                    q.memcpy(oe.data(), d_o_e, oe.size() * sizeof(float));
                    q.memcpy(rids_e.data(), d_rids_e, rids_e.size() * sizeof(int32_t));
                    q.memcpy(rwts_e.data(), d_rwts_e, rwts_e.size() * sizeof(float)).wait();

                    if (std::memcmp(og.data(), oe.data(), og.size() * sizeof(float)) != 0 ||
                        std::memcmp(h_slot->rids, rids_e.data(), rids_e.size() * sizeof(int32_t)) != 0 ||
                        std::memcmp(h_slot->rwts, rwts_e.data(), rwts_e.size() * sizeof(float)) != 0) {
                        multi_ok = false;
                        break;
                    }
                    if (rc.need_hx != 0u &&
                        std::memcmp(h_slot->h_norm, hn_in.data(), hn_in.size() * sizeof(float)) != 0) {
                        multi_ok = false;
                        break;
                    }
                }

                // Also verify both SWA rings stayed 0-ULP identical across all 4 rounds!
                std::vector<float> rg_h((size_t) kSwaRingCap * 512u), re_h((size_t) kSwaRingCap * 512u);
                q.memcpy(rg_h.data(), ring_g.data, rg_h.size() * sizeof(float));
                q.memcpy(re_h.data(), ring_e.data, re_h.size() * sizeof(float)).wait();
                if (std::memcmp(rg_h.data(), re_h.data(), rg_h.size() * sizeof(float)) != 0) multi_ok = false;

                ring_g.free(q); ring_e.free(q);
                sycl::free(d_inv, q); sycl::free(d_sinks, q); sycl::free(d_rbias, q);
                sycl::free(d_q_g, q); sycl::free(d_k_g, q); sycl::free(d_o_g, q);
                sycl::free(d_q_e, q); sycl::free(d_k_e, q); sycl::free(d_o_e, q);
                sycl::free(d_rlog, q); sycl::free(d_hnorm, q); sycl::free(d_rids_e, q); sycl::free(d_rwts_e, q);
                sycl::free(d_ctrl, q); sycl::free(h_ctrl, q); sycl::free(h_slot, q);
                if (!multi_ok) {
                    std::fprintf(stderr, "FAIL: XT-8A multi-round Command Graph + Ds4StepCtrl + Doorbell vs Eager parity failed\n");
                    return 1;
                }
            }
#endif
            std::fprintf(stderr, "[ds4-selftest] [PASS] Phase XT-8A Fused [Q_a;KV] + Command Graph + Ds4StepCtrl + Doorbell (4-round off/T1/T2 0-ULP BIT-EXACT, doorbell=%d)\n",
                         db_ok ? 1 : 0);
        }

        // Test 22: Phase XT-8B SLM-XMX DPAS (Q8_0/Q6_K/Q5_K/IQ2_XXS/IQ1_S x M=3..6 + Grouped + FusedGU + extreme range),
        //          IQ1_S / IQ2_XXS SLM-LUT 16-row Batched MoE parity, and FILE_FLAG_NO_BUFFERING unaligned byte-exact I/O!
        {
            auto check_cos_finite = [](const std::vector<float>& ref, const std::vector<float>& got,
                                       double& out_cos, double& out_max_abs, double& out_rel_l2) -> bool {
                double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, mabs = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) return false;
                    const double a = (double) ref[i], b = (double) got[i];
                    dot += a * b; na += a * a; nb += b * b;
                    const double d = std::fabs(a - b);
                    if (d > mabs) mabs = d;
                    diff2 += d * d;
                }
                out_cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
                out_max_abs = mabs;
                out_rel_l2 = (na > 0.0) ? std::sqrt(diff2 / na) : std::sqrt(diff2);
                return true;
            };

            auto make_valid_quant_weights = [](int32_t ty, size_t n_rows, uint32_t K, std::vector<uint8_t>& out, size_t& rb) {
                rb = own::cpu::traits::row_size(ty, (int64_t) K);
                out.assign(n_rows * rb, 0u);
                for (size_t i = 0; i < out.size(); ++i) {
                    out[i] = (uint8_t) ((i * 73u + 19u) & 0xFFu);
                }
                // Patch FP16 scale fields inside every block so scales are clean finite values (~0.05..0.15) with 0 NaN/Inf.
                const size_t nsb = (size_t) (K / 256u);
                for (size_t r = 0; r < n_rows; ++r) {
                    uint8_t* row = out.data() + r * rb;
                    if (ty == 8) {
                        for (size_t b = 0; b < (size_t) (K / 32u); ++b) {
                            row[b * 34u + 0u] = 0x66u; row[b * 34u + 1u] = 0x2Au;  // ~0.05
                        }
                    } else if (ty == 14) {
                        for (size_t sb = 0; sb < nsb; ++sb) {
                            uint8_t* blk = row + sb * 210u;
                            blk[208u] = 0x66u; blk[209u] = 0x2Au;  // block_q6_K.d at tail
                        }
                    } else if (ty == 13) {
                        for (size_t sb = 0; sb < nsb; ++sb) {
                            uint8_t* blk = row + sb * 176u;
                            blk[0u] = 0x66u; blk[1u] = 0x2Au;  // d
                            blk[2u] = 0x33u; blk[3u] = 0x29u;  // dmin
                        }
                    } else if (ty == 16) {
                        for (size_t sb = 0; sb < nsb; ++sb) {
                            uint8_t* blk = row + sb * 66u;
                            blk[0u] = 0x66u; blk[1u] = 0x2Au;  // d
                        }
                    } else if (ty == 19) {
                        for (size_t sb = 0; sb < nsb; ++sb) {
                            uint8_t* blk = row + sb * 50u;
                            blk[0u] = 0x66u; blk[1u] = 0x2Au;  // d
                        }
                    }
                }
            };

            // (a) SLM-XMX DPAS vs SIMT across all 5 quantized types x M in {3,4,5,6} + extreme scales + Grouped + FusedGU
            {
                const int32_t qtypes[5] = {8, 14, 13, 16, 19};
                const uint32_t K = 512u, N = 144u;  // non-multiple of WN=64 to test edge tiles too
                double worst_cos = 1.0;
                for (int32_t ty : qtypes) {
                    std::vector<uint8_t> wh;
                    size_t rb = 0;
                    make_valid_quant_weights(ty, N, K, wh, rb);
                    uint8_t* d_w = sycl::malloc_device<uint8_t>(wh.size(), q);
                    q.memcpy(d_w, wh.data(), wh.size());
                    for (uint32_t M = 3u; M <= 6u; ++M) {
                        std::vector<float> xh((size_t) M * K);
                        for (uint32_t m = 0u; m < M; ++m) {
                            // Mix normal, tiny (1e-5), and large (1e+4) row dynamic ranges!
                            const float sc = (m == 1u) ? 1e-5f : ((m == 2u) ? 1e+4f : 1.0f);
                            for (uint32_t k = 0u; k < K; ++k) {
                                xh[(size_t) m * K + k] = sc * std::sin((float) (m * 97u + k * 13u) * 0.037f);
                            }
                        }
                        float* d_x = sycl::malloc_device<float>(xh.size(), q);
                        float* d_ref = sycl::malloc_device<float>((size_t) M * N, q);
                        float* d_got = sycl::malloc_device<float>((size_t) M * N, q);
                        q.memcpy(d_x, xh.data(), xh.size() * sizeof(float));
                        launch_ds4_matmul(q, d_w, rb, ty, d_x, d_ref, M, N, K, K, N, false, nullptr, false, /*use_slm_xmx=*/false);
                        launch_ds4_matmul(q, d_w, rb, ty, d_x, d_got, M, N, K, K, N, false, nullptr, false, /*use_slm_xmx=*/true);
                        std::vector<float> yref((size_t) M * N), ygot((size_t) M * N);
                        q.memcpy(yref.data(), d_ref, yref.size() * sizeof(float));
                        q.memcpy(ygot.data(), d_got, ygot.size() * sizeof(float)).wait();
                        sycl::free(d_x, q); sycl::free(d_ref, q); sycl::free(d_got, q);

                        double cos_s = 0.0, mabs = 0.0, rl2 = 0.0;
                        if (!check_cos_finite(yref, ygot, cos_s, mabs, rl2) || cos_s < 0.9999) {
                            std::fprintf(stderr, "FAIL: XT-8B SLM-XMX parity failed (ty=%d M=%u cos=%.8f rel_l2=%.6e)\n",
                                         ty, M, cos_s, rl2);
                            sycl::free(d_w, q);
                            return 1;
                        }
                        if (cos_s < worst_cos) worst_cos = cos_s;
                    }
                    sycl::free(d_w, q);
                }

                // Grouped SLM-XMX (Q6_K, Q5_K, Q8_0) & Fused Gate+Up+SwiGLU SLM-XMX (Q6_K, Q5_K, Q8_0)
                const int32_t dense_types[3] = {14, 13, 8};
                for (int32_t ty : dense_types) {
                    const uint32_t M = 5u, G = 4u, N_g = 96u, K_g = 256u;
                    std::vector<uint8_t> wg_h, wu_h;
                    size_t rb = 0;
                    make_valid_quant_weights(ty, (size_t) G * N_g, K_g, wg_h, rb);
                    make_valid_quant_weights(ty, (size_t) G * N_g, K_g, wu_h, rb);
                    for (size_t i = 0; i < wu_h.size(); ++i) wu_h[i] ^= (uint8_t) ((i % 34u >= 2u && i % 210u < 208u && i % 176u >= 4u) ? 0x5Au : 0u);
                    std::vector<float> xh((size_t) M * G * K_g);
                    for (size_t i = 0; i < xh.size(); ++i) xh[i] = std::cos((float) i * 0.029f) * 0.6f;

                    uint8_t* d_wg = sycl::malloc_device<uint8_t>(wg_h.size(), q);
                    uint8_t* d_wu = sycl::malloc_device<uint8_t>(wu_h.size(), q);
                    float* d_x = sycl::malloc_device<float>(xh.size(), q);
                    float* d_ref = sycl::malloc_device<float>((size_t) M * G * N_g, q);
                    float* d_got = sycl::malloc_device<float>((size_t) M * G * N_g, q);
                    q.memcpy(d_wg, wg_h.data(), wg_h.size());
                    q.memcpy(d_wu, wu_h.data(), wu_h.size());
                    q.memcpy(d_x, xh.data(), xh.size() * sizeof(float));

                    // Reference grouped via per-group SIMT matmul
                    for (uint32_t g = 0u; g < G; ++g) {
                        launch_ds4_matmul(q, d_wg + (size_t) g * N_g * rb, rb, ty,
                                          d_x + (size_t) g * K_g, d_ref + (size_t) g * N_g,
                                          M, N_g, K_g, G * K_g, G * N_g, false, nullptr, false, false);
                    }
                    const bool g_ok = launch_grouped_ds4_gemv(q, d_wg, rb, ty, d_x, d_got, M, G, N_g, K_g,
                                                              G * K_g, G * N_g, /*use_slm_xmx=*/true);
                    std::vector<float> yref((size_t) M * G * N_g), ygot((size_t) M * G * N_g);
                    q.memcpy(yref.data(), d_ref, yref.size() * sizeof(float));
                    q.memcpy(ygot.data(), d_got, ygot.size() * sizeof(float)).wait();
                    double cos_g = 0.0, mabs_g = 0.0, rl2_g = 0.0;
                    if (!g_ok || !check_cos_finite(yref, ygot, cos_g, mabs_g, rl2_g) || cos_g < 0.9999) {
                        std::fprintf(stderr, "FAIL: XT-8B Grouped SLM-XMX failed (ty=%d ok=%d cos=%.8f)\n",
                                     ty, g_ok ? 1 : 0, cos_g);
                        sycl::free(d_wg, q); sycl::free(d_wu, q); sycl::free(d_x, q); sycl::free(d_ref, q); sycl::free(d_got, q);
                        return 1;
                    }
                    if (cos_g < worst_cos) worst_cos = cos_g;

                    // Fused Gate + Up + Asymmetric SwiGLU
                    const uint32_t Nf = N_g;
                    const bool fref_ok = launch_fused_gate_up_swiglu(q, d_wg, d_wu, rb, ty, d_x, d_ref,
                                                                     M, Nf, K_g, G * K_g, Nf, 10.0f, /*use_slm_xmx=*/false);
                    const bool fgot_ok = launch_fused_gate_up_swiglu(q, d_wg, d_wu, rb, ty, d_x, d_got,
                                                                     M, Nf, K_g, G * K_g, Nf, 10.0f, /*use_slm_xmx=*/true);
                    yref.resize((size_t) M * Nf); ygot.resize((size_t) M * Nf);
                    q.memcpy(yref.data(), d_ref, yref.size() * sizeof(float));
                    q.memcpy(ygot.data(), d_got, ygot.size() * sizeof(float)).wait();
                    sycl::free(d_wg, q); sycl::free(d_wu, q); sycl::free(d_x, q); sycl::free(d_ref, q); sycl::free(d_got, q);
                    double cos_f = 0.0, mabs_f = 0.0, rl2_f = 0.0;
                    if (!fref_ok || !fgot_ok || !check_cos_finite(yref, ygot, cos_f, mabs_f, rl2_f) || cos_f < 0.9999) {
                        std::fprintf(stderr, "FAIL: XT-8B FusedGU SLM-XMX failed (ty=%d cos=%.8f)\n", ty, cos_f);
                        return 1;
                    }
                    if (cos_f < worst_cos) worst_cos = cos_f;
                }
                std::fprintf(stderr, "[ds4-selftest] [PASS] Test 22a: Phase XT-8B SLM-XMX DPAS (5 qtypes x M=3..6 + extreme-range + Grouped + FusedGU, min_cos=%.7f)\n",
                             worst_cos);
            }

            // (b) IQ1_S & IQ2_XXS SLM-LUT 16-row Batched MoE parity vs baseline Split-K (nt = 1, 2, 5)
            {
                const uint32_t D_m = 512u, d_ff_m = 256u, tc_m = 5u;
                double max_err_all = 0.0;
                for (int32_t ty : {19, 16}) {
                    std::vector<uint8_t> g_h, u_h, d_h;
                    size_t gu_rb = 0, d_rb = 0;
                    make_valid_quant_weights(ty, d_ff_m, D_m, g_h, gu_rb);
                    make_valid_quant_weights(ty, d_ff_m, D_m, u_h, gu_rb);
                    make_valid_quant_weights(ty, D_m, d_ff_m, d_h, d_rb);
                    const size_t up_off = g_h.size();
                    const size_t down_off = up_off + u_h.size();
                    std::vector<uint8_t> blob(down_off + d_h.size());
                    std::memcpy(blob.data(), g_h.data(), g_h.size());
                    std::memcpy(blob.data() + up_off, u_h.data(), u_h.size());
                    std::memcpy(blob.data() + down_off, d_h.data(), d_h.size());

                    uint8_t* d_blob = sycl::malloc_device<uint8_t>(blob.size(), q);
                    q.memcpy(d_blob, blob.data(), blob.size());
                    std::vector<float> xh((size_t) tc_m * D_m);
                    for (size_t i = 0; i < xh.size(); ++i) xh[i] = std::sin((float) i * 0.043f) * 0.5f;
                    float* d_x = sycl::malloc_device<float>(xh.size(), q);
                    q.memcpy(d_x, xh.data(), xh.size() * sizeof(float));

                    for (uint32_t nt_case : {1u, 2u, 5u}) {
                        Ds4ExpertTaskDesc td{};
                        td.blob = d_blob;
                        td.nt = nt_case;
                        td.out_slot_base = 0u;
                        for (uint32_t c = 0u; c < nt_case; ++c) {
                            td.tids[c] = (int32_t) c;
                            td.twts[c] = 0.25f + 0.1f * (float) c;
                            td.slot_k[c] = 0u;
                        }
                        Ds4ExpertTaskDesc* d_td = sycl::malloc_device<Ds4ExpertTaskDesc>(1u, q);
                        q.memcpy(d_td, &td, sizeof(td));
                        float* d_act = sycl::malloc_device<float>((size_t) nt_case * d_ff_m, q);
                        float* d_bo = sycl::malloc_device<float>((size_t) nt_case * D_m, q);
                        float* d_sub_ref = sycl::malloc_device<float>((size_t) tc_m * D_m, q);
                        float* d_sub_opt = sycl::malloc_device<float>((size_t) tc_m * D_m, q);
                        q.memset(d_sub_ref, 0, (size_t) tc_m * D_m * sizeof(float));
                        q.memset(d_sub_opt, 0, (size_t) tc_m * D_m * sizeof(float));

                        const bool ok1 = launch_batched_experts_f32(q, d_td, 1u, nt_case, tc_m, d_x, d_act, d_bo, d_sub_ref,
                                                                    D_m, d_ff_m, ty, gu_rb, up_off, ty, d_rb, down_off,
                                                                    10.0f, nullptr, /*use_moe_opt=*/false);
                        const bool ok2 = launch_batched_experts_f32(q, d_td, 1u, nt_case, tc_m, d_x, d_act, d_bo, d_sub_opt,
                                                                    D_m, d_ff_m, ty, gu_rb, up_off, ty, d_rb, down_off,
                                                                    10.0f, nullptr, /*use_moe_opt=*/true);
                        std::vector<float> yref((size_t) tc_m * D_m), yopt((size_t) tc_m * D_m);
                        q.memcpy(yref.data(), d_sub_ref, yref.size() * sizeof(float));
                        q.memcpy(yopt.data(), d_sub_opt, yopt.size() * sizeof(float)).wait();
                        sycl::free(d_td, q); sycl::free(d_act, q); sycl::free(d_bo, q);
                        sycl::free(d_sub_ref, q); sycl::free(d_sub_opt, q);

                        double cos_m = 0.0, mabs_m = 0.0, rl2_m = 0.0;
                        if (!ok1 || !ok2 || !check_cos_finite(yref, yopt, cos_m, mabs_m, rl2_m) || rl2_m > 1e-5) {
                            std::fprintf(stderr, "FAIL: XT-8B Batched MoE opt parity failed (ty=%d nt=%u max_abs=%.6e rel_l2=%.6e cos=%.8f)\n",
                                         ty, nt_case, mabs_m, rl2_m, cos_m);
                            sycl::free(d_blob, q); sycl::free(d_x, q);
                            return 1;
                        }
                        if (mabs_m > max_err_all) max_err_all = mabs_m;
                    }
                    sycl::free(d_blob, q); sycl::free(d_x, q);
                }
                std::fprintf(stderr, "[ds4-selftest] [PASS] Test 22b: Phase XT-8B SLM-LUT 16-row Batched MoE (IQ1_S & IQ2_XXS x nt=1,2,5, max_abs=%.3e)\n",
                             max_err_all);
            }

            // (c) FILE_FLAG_NO_BUFFERING Ds4FastFileReader unaligned & non-sector tail byte-exact test
            {
                const size_t fsz = 4096u * 3u + 137u;
                std::vector<uint8_t> orig(fsz);
                for (size_t i = 0; i < fsz; ++i) orig[i] = (uint8_t) ((i * 131u + 7u) & 0xFFu);
                const std::filesystem::path tmp_p = std::filesystem::temp_directory_path() / "architec_ds4_xt8b_fastload_test.bin";
                {
                    std::ofstream ofs(tmp_p, std::ios::binary | std::ios::trunc);
                    ofs.write(reinterpret_cast<const char*>(orig.data()), (std::streamsize) orig.size());
                }
                archi_own::ds4_io::Ds4FastFileReader fr;
                std::string ferr;
                bool io_ok = fr.open(tmp_p.string(), true, ferr, 4096u);
                if (io_ok) {
                    // Full non-sector-multiple read
                    std::vector<uint8_t> got_full(fsz, 0u);
                    if (!fr.read_exact_range(0ull, fsz, got_full.data(), ferr) ||
                        std::memcmp(orig.data(), got_full.data(), fsz) != 0) {
                        io_ok = false;
                    }
                }
                if (io_ok) {
                    // Unaligned offset + unaligned length read
                    const uint64_t off = 513ull;
                    const size_t len = 4096u * 2u + 79u;
                    std::vector<uint8_t> got_sub(len, 0u);
                    if (!fr.read_exact_range(off, len, got_sub.data(), ferr) ||
                        std::memcmp(orig.data() + off, got_sub.data(), len) != 0) {
                        io_ok = false;
                    }
                }
                if (io_ok) {
                    // Double-buffered pinned USM H2D stream with unaligned offset & tail
                    archi_own::ds4_io::Ds4FastFileReader::DoubleBufH2D db;
                    const uint64_t off = 777ull;
                    const size_t len = 4096u * 2u + 333u;
                    uint8_t* d_dst = sycl::malloc_device<uint8_t>(len, q);
                    if (!d_dst || !db.alloc(&q, 4096u) ||
                        !fr.stream_range_to_device(db, off, len, d_dst, ferr)) {
                        io_ok = false;
                    } else {
                        db.flush();
                        std::vector<uint8_t> got_dev(len, 0u);
                        q.memcpy(got_dev.data(), d_dst, len).wait();
                        if (std::memcmp(orig.data() + off, got_dev.data(), len) != 0) io_ok = false;
                    }
                    if (d_dst) sycl::free(d_dst, q);
                }
                const bool direct_flag = fr.direct_active();
                fr.close();
                std::error_code ec;
                std::filesystem::remove(tmp_p, ec);
                if (!io_ok) {
                    std::fprintf(stderr, "FAIL: XT-8B Ds4FastFileReader unaligned byte-exact test failed: %s\n", ferr.c_str());
                    return 1;
                }
                std::fprintf(stderr, "[ds4-selftest] [PASS] Test 22c: Phase XT-8B Ds4FastFileReader NO_BUFFERING=%d unaligned/tail/H2D byte-exact (%zu B)\n",
                             direct_flag ? 1 : 0, fsz);
            }

            // Test 22d: Dedicated Q5_K, GroupedQ5K, FusedGateUpSwigluQ6K, and Q8_0/Q6_K/Q5_K Multi-Row SLM-X SIMT parity
            {
                const uint32_t M = 5u, K = 512u, N = 512u;
                std::vector<float> hx((size_t) M * K);
                for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.05f * std::sin(0.13f * (float) i + 0.4f);
                auto* d_x = sycl::malloc_device<float>(hx.size(), q);
                auto* d_yref = sycl::malloc_device<float>((size_t) M * N, q);
                auto* d_yopt = sycl::malloc_device<float>((size_t) M * N, q);
                q.memcpy(d_x, hx.data(), hx.size() * sizeof(float)).wait();
                double max_err_d = 0.0;
                double max_rel_d = 0.0;
                auto check_pair = [&](const std::vector<float>& a, const std::vector<float>& b) {
                    double num = 0.0, den = 0.0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        const double diff = (double) a[i] - (double) b[i];
                        const double ad = std::fabs(diff);
                        if (ad > max_err_d) max_err_d = ad;
                        num += diff * diff;
                        den += (double) a[i] * (double) a[i];
                    }
                    const double rel = std::sqrt(num / (den + 1e-24));
                    if (rel > max_rel_d) max_rel_d = rel;
                };
                for (int32_t qt : {8, 14, 13}) {
                    const size_t rb = own::cpu::traits::row_size(qt, (int64_t) K);
                    std::vector<uint8_t> hw((size_t) N * rb);
                    uint32_t rng = 0x13579BDFu ^ (uint32_t) qt;
                    for (size_t i = 0; i < hw.size(); ++i) {
                        rng = rng * 1664525u + 1013904223u;
                        hw[i] = (uint8_t) (rng >> 24);
                    }
                    for (uint32_t r = 0; r < N; ++r) {
                        if (qt == 8) {
                            for (uint32_t b = 0; b < K / 32u; ++b) {
                                hw[r * rb + b * 34u + 0u] = 0x66u; hw[r * rb + b * 34u + 1u] = 0x2Au;
                            }
                        } else if (qt == 14) {
                            for (uint32_t sb = 0; sb < K / 256u; ++sb) {
                                hw[r * rb + sb * 210u + 208u] = 0x66u; hw[r * rb + sb * 210u + 209u] = 0x2Au;
                            }
                        } else {
                            for (uint32_t sb = 0; sb < K / 256u; ++sb) {
                                hw[r * rb + sb * 176u + 0u] = 0x66u; hw[r * rb + sb * 176u + 1u] = 0x2Au;
                                hw[r * rb + sb * 176u + 2u] = 0x33u; hw[r * rb + sb * 176u + 3u] = 0x29u;
                            }
                        }
                    }
                    auto* d_w = sycl::malloc_device<uint8_t>(hw.size(), q);
                    q.memcpy(d_w, hw.data(), hw.size()).wait();
                    archi_own::ds4_sycl::launch_ds4_matmul(q, d_w, rb, qt, d_x, d_yref, M, N, K, K, N, false, nullptr, false, false, false);
                    archi_own::ds4_sycl::launch_ds4_matmul(q, d_w, rb, qt, d_x, d_yopt, M, N, K, K, N, false, nullptr, false, false, true);
                    q.wait();
                    std::vector<float> yref((size_t) M * N), yopt((size_t) M * N);
                    q.memcpy(yref.data(), d_yref, yref.size() * sizeof(float));
                    q.memcpy(yopt.data(), d_yopt, yopt.size() * sizeof(float)).wait();
                    check_pair(yref, yopt);
                    if (qt == 14 || qt == 8) {
                        archi_own::ds4_sycl::launch_fused_gate_up_swiglu(q, d_w, d_w, rb, qt, d_x, d_yref, M, N, K, K, N, 10.0f, false, false);
                        archi_own::ds4_sycl::launch_fused_gate_up_swiglu(q, d_w, d_w, rb, qt, d_x, d_yopt, M, N, K, K, N, 10.0f, false, true);
                        q.wait();
                        q.memcpy(yref.data(), d_yref, yref.size() * sizeof(float));
                        q.memcpy(yopt.data(), d_yopt, yopt.size() * sizeof(float)).wait();
                        check_pair(yref, yopt);
                    }
                    if (qt == 13) {
                        const uint32_t G = 2u, Ng = 256u, Kg = 256u;
                        const size_t rb_g = own::cpu::traits::row_size(13, (int64_t) Kg);
                        archi_own::ds4_sycl::launch_grouped_ds4_gemv(q, d_w, rb_g, 13, d_x, d_yopt, M, G, Ng, Kg, K, N, false, true);
                        for (uint32_t g = 0u; g < G; ++g) {
                            archi_own::ds4_sycl::launch_ds4_matmul(
                                q, d_w + (size_t) g * Ng * rb_g, rb_g, 13, d_x + (size_t) g * Kg,
                                d_yref + (size_t) g * Ng, M, Ng, Kg, K, N, false, nullptr, false, false, false);
                        }
                        q.wait();
                        q.memcpy(yref.data(), d_yref, yref.size() * sizeof(float));
                        q.memcpy(yopt.data(), d_yopt, yopt.size() * sizeof(float)).wait();
                        check_pair(yref, yopt);
                    }
                    sycl::free(d_w, q);
                }
                sycl::free(d_x, q); sycl::free(d_yref, q); sycl::free(d_yopt, q);
                if (max_rel_d > 1e-5 || max_err_d > 1e-2) {
                    std::fprintf(stderr, "FAIL: Test 22d XT-8B Dense-Opt FP32 parity failed: rel_l2=%.3e max_abs=%.3e\n", max_rel_d, max_err_d);
                    return 1;
                }
                std::fprintf(stderr, "[ds4-selftest] [PASS] Test 22d: Phase XT-8B Dense-Opt (Q8_0 MR-SIMT, Q5_K SplitK/Grouped, FusedGU Q6_K/Q8_0, rel_l2=%.3e max_abs=%.3e)\n",
                             max_rel_d, max_err_d);
            }

            // Test 23a: Phase XT-9A Zero-Scratch On-the-Fly XMX Prefill parity (Q6_K, Q5_K, Q8_0, MXFP4, IQ2_XXS, IQ1_S, F16, BF16, F32)
            {
                archi_own::ds4_sycl::Ds4XmxScratch xsc{};
                if (!xsc.alloc(q, 256ull * 8192ull, 256u) || xsc.bytes_allocated() > 4500000ull) {
                    std::fprintf(stderr, "FAIL: Test 23a XT-9A scratch alloc failed or exceeded 4.5 MiB (%zu B)\n",
                                 xsc.bytes_allocated());
                    return 1;
                }
                // Test T=272 (>256 streaming chunk + 16 remainder) and non-multiple-of-64 N=80
                const uint32_t T = 272u, N = 80u, K = 512u;
                std::vector<float> hx((size_t) T * K);
                for (size_t i = 0; i < hx.size(); ++i) {
                    hx[i] = std::sin((float) (i * 0.017f + 0.3f)) * 0.5f;
                }
                auto* d_x = sycl::malloc_device<float>(hx.size(), q);
                auto* d_ref = sycl::malloc_device<float>((size_t) T * N, q);
                auto* d_got = sycl::malloc_device<float>((size_t) T * N, q);
                q.memcpy(d_x, hx.data(), hx.size() * sizeof(float)).wait();

                double max_rel = 0.0;
                const int32_t types[] = {14, 13, 8, 39, 16, 19, 1, 30, 0};
                for (int32_t qt : types) {
                    const size_t rb = (qt == 39) ? archi_own::ds4_mxfp4::mxfp4_row_bytes(K)
                                                 : own::cpu::traits::row_size(qt, (int64_t) K);
                    std::vector<uint8_t> hw((size_t) N * rb, 0u);
                    if (qt == 0) {
                        auto* fp = reinterpret_cast<float*>(hw.data());
                        for (size_t i = 0; i < (size_t) N * K; ++i) fp[i] = std::cos((float) (i * 0.013f)) * 0.125f;
                    } else if (qt == 1) {
                        auto* hp = reinterpret_cast<sycl::half*>(hw.data());
                        for (size_t i = 0; i < (size_t) N * K; ++i) hp[i] = sycl::half(std::cos((float) (i * 0.013f)) * 0.125f);
                    } else if (qt == 30) {
                        auto* bp = reinterpret_cast<uint16_t*>(hw.data());
                        for (size_t i = 0; i < (size_t) N * K; ++i) {
                            float v = std::cos((float) (i * 0.013f)) * 0.125f;
                            uint32_t u = 0; std::memcpy(&u, &v, 4);
                            bp[i] = (uint16_t) (u >> 16);
                        }
                    } else if (qt == 39) {
                        std::vector<float> tmp(K);
                        for (uint32_t r = 0; r < N; ++r) {
                            for (uint32_t k = 0; k < K; ++k) tmp[k] = std::sin((float) (r * 0.19f + k * 0.031f)) * 0.25f;
                            archi_own::ds4_mxfp4::quantize_row_mxfp4_cpu(tmp.data(), hw.data() + (size_t) r * rb, K);
                        }
                    } else {
                        for (size_t i = 0; i < hw.size(); ++i) hw[i] = (uint8_t) ((i * 37u + (size_t) qt * 13u + 7u) & 0xFFu);
                        for (uint32_t r = 0; r < N; ++r) {
                            if (qt == 8) {
                                for (uint32_t b = 0; b < K / 32u; ++b) {
                                    hw[r * rb + b * 34u + 0u] = 0x66u; hw[r * rb + b * 34u + 1u] = 0x2Au;
                                }
                            } else if (qt == 14) {
                                for (uint32_t sb = 0; sb < K / 256u; ++sb) {
                                    hw[r * rb + sb * 210u + 208u] = 0x66u; hw[r * rb + sb * 210u + 209u] = 0x2Au;
                                }
                            } else if (qt == 13) {
                                for (uint32_t sb = 0; sb < K / 256u; ++sb) {
                                    hw[r * rb + sb * 176u + 0u] = 0x66u; hw[r * rb + sb * 176u + 1u] = 0x2Au;
                                    hw[r * rb + sb * 176u + 2u] = 0x33u; hw[r * rb + sb * 176u + 3u] = 0x29u;
                                }
                            } else if (qt == 16) {
                                for (uint32_t sb = 0; sb < K / 256u; ++sb) {
                                    hw[r * rb + sb * 66u + 0u] = 0x66u; hw[r * rb + sb * 66u + 1u] = 0x2Au;
                                }
                            } else if (qt == 19) {
                                for (uint32_t sb = 0; sb < K / 256u; ++sb) {
                                    hw[r * rb + sb * 50u + 0u] = 0x66u; hw[r * rb + sb * 50u + 1u] = 0x2Au;
                                }
                            }
                        }
                    }
                    auto* d_w = sycl::malloc_device<uint8_t>(hw.size(), q);
                    q.memcpy(d_w, hw.data(), hw.size()).wait();
                    archi_own::ds4_sycl::launch_ds4_matmul(q, d_w, rb, qt, d_x, d_ref, T, N, K, K, N, false, nullptr, false, false, false);
                    archi_own::ds4_sycl::launch_ds4_matmul(q, d_w, rb, qt, d_x, d_got, T, N, K, K, N, false, &xsc, true, false, false);
                    q.wait();
                    std::vector<float> yref((size_t) T * N), ygot((size_t) T * N);
                    q.memcpy(yref.data(), d_ref, yref.size() * sizeof(float));
                    q.memcpy(ygot.data(), d_got, ygot.size() * sizeof(float)).wait();
                    double nd = 0.0, nr = 0.0;
                    for (size_t i = 0; i < yref.size(); ++i) {
                        const double d = (double) ygot[i] - (double) yref[i];
                        nd += d * d;
                        nr += (double) yref[i] * (double) yref[i];
                    }
                    const double rel = std::sqrt(nd) / (std::sqrt(nr) + 1e-12);
                    if (rel > max_rel) max_rel = rel;
                    sycl::free(d_w, q);
                    if (rel > 2e-3) {
                        std::fprintf(stderr, "FAIL: Test 23a XT-9A Prefill XMX qt=%d rel_l2=%.3e\n", qt, rel);
                        return 1;
                    }
                }
                sycl::free(d_x, q); sycl::free(d_ref, q); sycl::free(d_got, q);
                xsc.free(q);
                std::fprintf(stderr, "[ds4-selftest] [PASS] Test 23a: Phase XT-9A Zero-Scratch On-the-Fly XMX Prefill (9 types, T=272 stream, scratch=%.2f MiB, max_rel_l2=%.3e)\n",
                             (256.0 * 8192.0 * 2.0 + 256.0 * 4.0) / (1024.0 * 1024.0), max_rel);
            }

            // Test 23b: Phase XT-9B Zero-W-SLM Q8_1 SoA INT8 dp4a Verify (Single + FusedGU + Grouped + FP32 SG16 fallback)
            {
                archi_own::ds4_sycl::Ds4XmxScratch xsc{};
                if (!xsc.alloc(q, 16ull * 16384ull, 16u)) {
                    std::fprintf(stderr, "FAIL: Test 23b scratch alloc failed\n");
                    return 1;
                }
                double min_cos = 1.0, min_cos_fg = 1.0;
                auto check_cos = [&](const std::vector<float>& ref, const std::vector<float>& got,
                                     double thr, double& track_min, const char* tag) -> bool {
                    double dot = 0.0, nr = 0.0, ng = 0.0;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        dot += (double) ref[i] * (double) got[i];
                        nr  += (double) ref[i] * (double) ref[i];
                        ng  += (double) got[i] * (double) got[i];
                    }
                    const double cos_v = dot / (std::sqrt(nr * ng) + 1e-18);
                    if (cos_v < track_min) track_min = cos_v;
                    if (cos_v < thr) {
                        std::fprintf(stderr, "FAIL: Test 23b %s cos=%.7f (< %.4f)\n", tag, cos_v, thr);
                        return false;
                    }
                    return true;
                };
                const uint32_t K = 1024u;
                const uint32_t ms[] = {2u, 4u, 6u, 8u};
                const uint32_t ns[] = {512u, 4096u};
                const int32_t qts[] = {14, 13, 8};
                for (uint32_t N : ns) {
                    for (int32_t qt : qts) {
                        const size_t rb = own::cpu::traits::row_size(qt, (int64_t) K);
                        std::vector<uint8_t> hw((size_t) N * rb, 0u);
                        for (size_t i = 0; i < hw.size(); ++i) hw[i] = (uint8_t) ((i * 53u + (size_t) qt * 17u + 11u) & 0xFFu);
                        for (uint32_t r = 0; r < N; ++r) {
                            if (qt == 8) {
                                for (uint32_t b = 0; b < K / 32u; ++b) {
                                    hw[r * rb + b * 34u + 0u] = 0x66u; hw[r * rb + b * 34u + 1u] = 0x2Au;
                                }
                            } else if (qt == 14) {
                                for (uint32_t sb = 0; sb < K / 256u; ++sb) {
                                    hw[r * rb + sb * 210u + 208u] = 0x66u; hw[r * rb + sb * 210u + 209u] = 0x2Au;
                                }
                            } else {
                                for (uint32_t sb = 0; sb < K / 256u; ++sb) {
                                    hw[r * rb + sb * 176u + 0u] = 0x66u; hw[r * rb + sb * 176u + 1u] = 0x2Au;
                                    hw[r * rb + sb * 176u + 2u] = 0x33u; hw[r * rb + sb * 176u + 3u] = 0x29u;
                                }
                            }
                        }
                        auto* d_w = sycl::malloc_device<uint8_t>(hw.size(), q);
                        q.memcpy(d_w, hw.data(), hw.size()).wait();
                        for (uint32_t M : ms) {
                            std::vector<float> hx((size_t) M * K);
                            for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin((float) (i * 0.029f + M)) * 0.6f;
                            auto* d_x = sycl::malloc_device<float>(hx.size(), q);
                            auto* d_ref = sycl::malloc_device<float>((size_t) M * N, q);
                            auto* d_got = sycl::malloc_device<float>((size_t) M * N, q);
                            q.memcpy(d_x, hx.data(), hx.size() * sizeof(float)).wait();
                            std::vector<float> yref((size_t) M * N), ygot((size_t) M * N);

                            // Single GEMM (Split-K for N=512, 1-SG WG=16 Zero-Barrier for N=4096)
                            archi_own::ds4_sycl::launch_ds4_matmul(q, d_w, rb, qt, d_x, d_ref, M, N, K, K, N, false, nullptr, false, false, false, false);
                            archi_own::ds4_sycl::launch_ds4_matmul(q, d_w, rb, qt, d_x, d_got, M, N, K, K, N, false, &xsc, false, false, true, true);
                            q.wait();
                            q.memcpy(yref.data(), d_ref, yref.size() * sizeof(float));
                            q.memcpy(ygot.data(), d_got, ygot.size() * sizeof(float)).wait();
                            if (!check_cos(yref, ygot, 0.9995, min_cos, "single_dp4a")) return 1;

                            // Fused Gate+Up+SwiGLU (M=2..6 vs FP32 ref; nonlinear SwiGLU squares input error)
                            if (M <= 6u) {
                                archi_own::ds4_sycl::launch_fused_gate_up_swiglu(q, d_w, d_w, rb, qt, d_x, d_ref, M, N, K, K, N, 10.0f, false, false, nullptr, false);
                                archi_own::ds4_sycl::launch_fused_gate_up_swiglu(q, d_w, d_w, rb, qt, d_x, d_got, M, N, K, K, N, 10.0f, false, true, &xsc, true);
                                q.wait();
                                q.memcpy(yref.data(), d_ref, yref.size() * sizeof(float));
                                q.memcpy(ygot.data(), d_got, ygot.size() * sizeof(float)).wait();
                                if (!check_cos(yref, ygot, 0.9985, min_cos_fg, "fused_gu_dp4a")) return 1;
                            }

                            // Grouped GEMM (G=2, N_g=256, K_g=512)
                            if (N == 512u) {
                                const uint32_t G = 2u, Ng = 256u, Kg = 512u;
                                const size_t rbg = own::cpu::traits::row_size(qt, (int64_t) Kg);
                                archi_own::ds4_sycl::launch_grouped_ds4_gemv(q, d_w, rbg, qt, d_x, d_got, M, G, Ng, Kg, K, N, false, true, &xsc, true);
                                for (uint32_t g = 0u; g < G; ++g) {
                                    archi_own::ds4_sycl::launch_ds4_matmul(
                                        q, d_w + (size_t) g * Ng * rbg, rbg, qt, d_x + (size_t) g * Kg,
                                        d_ref + (size_t) g * Ng, M, Ng, Kg, K, N, false, nullptr, false, false, false, false);
                                }
                                q.wait();
                                q.memcpy(yref.data(), d_ref, yref.size() * sizeof(float));
                                q.memcpy(ygot.data(), d_got, ygot.size() * sizeof(float)).wait();
                                if (!check_cos(yref, ygot, 0.9995, min_cos, "grouped_dp4a")) return 1;
                            }

                            // Zero-quant-error FP32 1-SG WG=16 fallback check (Q6_K, Q5_K, Q8_0) + Phase XT-10D RPerSg=2 & FusedGU
                            if (N == 4096u && (M == 4u || M == 6u || M == 8u)) {
                                archi_own::ds4_sycl::launch_ds4_matmul(q, d_w, rb, qt, d_x, d_ref, M, N, K, K, N, false, nullptr, false, false, false, false, false, false);
                                archi_own::ds4_sycl::launch_ds4_matmul(q, d_w, rb, qt, d_x, d_got, M, N, K, K, N, false, nullptr, false, false, false, false, true, false);
                                q.wait();
                                q.memcpy(yref.data(), d_ref, yref.size() * sizeof(float));
                                q.memcpy(ygot.data(), d_got, ygot.size() * sizeof(float)).wait();
                                double nd = 0.0, nr = 0.0;
                                for (size_t i = 0; i < yref.size(); ++i) {
                                    const double d = (double) ygot[i] - (double) yref[i];
                                    nd += d * d; nr += (double) yref[i] * (double) yref[i];
                                }
                                const double rel = std::sqrt(nd) / (std::sqrt(nr) + 1e-12);
                                if (rel > 1e-5) {
                                    std::fprintf(stderr, "FAIL: Test 23b FP32 SG16 R1 qt=%d M=%u rel=%.3e\n", qt, M, rel);
                                    return 1;
                                }
                                // Phase XT-10D: RPerSg=2 parity vs legacy FP32 reference
                                archi_own::ds4_sycl::launch_ds4_matmul(q, d_w, rb, qt, d_x, d_got, M, N, K, K, N, false, nullptr, false, false, false, false, true, true);
                                q.wait();
                                q.memcpy(ygot.data(), d_got, ygot.size() * sizeof(float)).wait();
                                nd = 0.0;
                                for (size_t i = 0; i < yref.size(); ++i) {
                                    const double d = (double) ygot[i] - (double) yref[i];
                                    nd += d * d;
                                }
                                const double rel_r2 = std::sqrt(nd) / (std::sqrt(nr) + 1e-12);
                                if (rel_r2 > 1e-5) {
                                    std::fprintf(stderr, "FAIL: Test 23c XT-10D FP32 SG16 R2 qt=%d M=%u rel=%.3e\n", qt, M, rel_r2);
                                    return 1;
                                }
                                // Phase XT-10D: Fused Gate+Up+AsymSwiGLU FP32 SG16 parity (M=4,6,8)
                                {
                                    float* d_g_ref = sycl::malloc_device<float>((size_t) M * N, q);
                                    float* d_u_ref = sycl::malloc_device<float>((size_t) M * N, q);
                                    archi_own::ds4_sycl::launch_ds4_matmul(q, d_w, rb, qt, d_x, d_g_ref, M, N, K, K, N, false, nullptr, false, false, false, false, false, false);
                                    archi_own::ds4_sycl::launch_ds4_matmul(q, d_w, rb, qt, d_x, d_u_ref, M, N, K, K, N, false, nullptr, false, false, false, false, false, false);
                                    archi_own::ds4_sycl::launch_swiglu_asym(q, d_g_ref, d_u_ref, d_ref, (size_t) M * N, 10.0f);
                                    const bool fok = archi_own::ds4_sycl::launch_fused_gate_up_swiglu(
                                        q, d_w, d_w, rb, qt, d_x, d_got, M, N, K, K, N, 10.0f, false, false, nullptr, false, true);
                                    q.wait();
                                    sycl::free(d_g_ref, q);
                                    sycl::free(d_u_ref, q);
                                    if (!fok) {
                                        std::fprintf(stderr, "FAIL: Test 23c XT-10D FP32 SG16 FusedGU qt=%d M=%u returned false\n", qt, M);
                                        return 1;
                                    }
                                    q.memcpy(yref.data(), d_ref, yref.size() * sizeof(float));
                                    q.memcpy(ygot.data(), d_got, ygot.size() * sizeof(float)).wait();
                                    nd = 0.0; nr = 0.0;
                                    for (size_t i = 0; i < yref.size(); ++i) {
                                        const double d = (double) ygot[i] - (double) yref[i];
                                        nd += d * d; nr += (double) yref[i] * (double) yref[i];
                                    }
                                    const double rel_fg = std::sqrt(nd) / (std::sqrt(nr) + 1e-12);
                                    if (rel_fg > 1e-5) {
                                        std::fprintf(stderr, "FAIL: Test 23c XT-10D FP32 SG16 FusedGU qt=%d M=%u rel=%.3e\n", qt, M, rel_fg);
                                        return 1;
                                    }
                                }
                            }
                            // Phase XT-10D: Grouped GEMV T=7,8 support check
                            if (N == 512u && M == 8u) {
                                const uint32_t G = 4u, Ng = 128u, Kg = K / G;
                                const size_t grb = own::cpu::traits::row_size(qt, (int64_t) Kg);
                                const bool gok = archi_own::ds4_sycl::launch_grouped_ds4_gemv(
                                    q, d_w, grb, qt, d_x, d_got, M, G, Ng, Kg, K, N, false, true, nullptr, false);
                                q.wait();
                                if (!gok) {
                                    std::fprintf(stderr, "FAIL: Test 23c XT-10D Grouped GEMV T=8 qt=%d returned false\n", qt);
                                    return 1;
                                }
                            }

                            sycl::free(d_x, q); sycl::free(d_ref, q); sycl::free(d_got, q);
                        }
                        sycl::free(d_w, q);
                    }
                }
                xsc.free(q);
                std::fprintf(stderr, "[ds4-selftest] [PASS] Test 23b: Phase XT-9B Zero-W-SLM dp4a Verify (Q6_K/Q5_K/Q8_0 x M=2..8 x N=512/4096 + FusedGU + Grouped + FP32 SG16, min_cos=%.7f fused_min_cos=%.7f)\n",
                             min_cos, min_cos_fg);
            }

            // Test 24: Phase XT-11C Full Q4_K (ggml_type == 12) SYCL kernel suite vs exact CPU reference
            {
                constexpr int32_t kQ4K = 12;
                constexpr uint32_t N = 2048u, K = 1024u;
                const size_t rb = own::cpu::traits::row_size(kQ4K, (int64_t) K);
                const size_t nsb = K / 256u;
                std::vector<uint8_t> h_wg((size_t) N * rb), h_wu((size_t) N * rb);
                uint32_t rng = 0x514B11Cu;
                auto next_u32 = [&]() -> uint32_t {
                    rng = rng * 1664525u + 1013904223u;
                    return rng;
                };
                auto fill_q4k = [&](std::vector<uint8_t>& buf) {
                    for (uint32_t r = 0u; r < N; ++r) {
                        auto* blks = reinterpret_cast<own::iq_ggml::block_q4_K*>(buf.data() + (size_t) r * rb);
                        for (size_t b = 0; b < nsb; ++b) {
                            const float d = 0.002f + 0.006f * (float) (next_u32() & 255u) / 255.0f;
                            const float dmin = 0.001f + 0.004f * (float) (next_u32() & 255u) / 255.0f;
                            blks[b].dm = sycl::half2(sycl::half(d), sycl::half(dmin));
                            for (int i = 0; i < 12; ++i) blks[b].scales[i] = (uint8_t) (next_u32() & 0x3Fu);
                            for (int i = 0; i < 128; ++i) blks[b].qs[i] = (uint8_t) (next_u32() & 0xFFu);
                        }
                    }
                };
                fill_q4k(h_wg);
                fill_q4k(h_wu);

                // Dequantize CPU reference matrices
                std::vector<float> wf_g((size_t) N * K), wf_u((size_t) N * K);
                for (uint32_t r = 0u; r < N; ++r) {
                    own::cpu::traits::to_float(kQ4K, h_wg.data() + (size_t) r * rb, wf_g.data() + (size_t) r * K, (int64_t) K);
                    own::cpu::traits::to_float(kQ4K, h_wu.data() + (size_t) r * rb, wf_u.data() + (size_t) r * K, (int64_t) K);
                }

                uint8_t* d_wg = sycl::malloc_device<uint8_t>(h_wg.size(), q);
                uint8_t* d_wu = sycl::malloc_device<uint8_t>(h_wu.size(), q);
                q.memcpy(d_wg, h_wg.data(), h_wg.size());
                q.memcpy(d_wu, h_wu.data(), h_wu.size()).wait();

                auto check_vec = [&](const char* tag, const std::vector<float>& got, const std::vector<float>& ref,
                                     double max_rel, double min_cos_req) -> bool {
                    double dot = 0.0, na = 0.0, nb = 0.0, nd = 0.0;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        const double a = (double) got[i], b = (double) ref[i];
                        dot += a * b; na += a * a; nb += b * b;
                        nd += (a - b) * (a - b);
                    }
                    const double rel = std::sqrt(nd) / (std::sqrt(nb) + 1e-12);
                    const double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
                    if (!(rel <= max_rel) || !(cos_v >= min_cos_req)) {
                        std::fprintf(stderr, "FAIL: Test 24 Q4_K %s rel=%.3e (max %.3e) cos=%.7f (min %.7f)\n",
                                     tag, rel, max_rel, cos_v, min_cos_req);
                        return false;
                    }
                    return true;
                };

                // 24a: M=1 Decode, M=4/8 FP32 SG16 R1 & R2, M=4 SLM-X Multi-Row, M=1/4/8 Fused Gate+Up+SwiGLU
                for (uint32_t M : {1u, 4u, 8u}) {
                    std::vector<float> hx((size_t) M * K);
                    for (float& v : hx) v = ((float) (next_u32() & 1023u) / 512.0f - 1.0f) * 0.4f;
                    std::vector<float> yref((size_t) M * N, 0.0f), yref_fg((size_t) M * N, 0.0f);
                    for (uint32_t m = 0u; m < M; ++m) {
                        for (uint32_t r = 0u; r < N; ++r) {
                            double sg_v = 0.0, su_v = 0.0;
                            const float* xp = hx.data() + (size_t) m * K;
                            const float* gp = wf_g.data() + (size_t) r * K;
                            const float* up = wf_u.data() + (size_t) r * K;
                            for (uint32_t k = 0u; k < K; ++k) {
                                sg_v += (double) xp[k] * (double) gp[k];
                                su_v += (double) xp[k] * (double) up[k];
                            }
                            yref[(size_t) m * N + r] = (float) sg_v;
                            float gv = (float) sg_v, uv = (float) su_v;
                            if (gv > 10.0f) gv = 10.0f;
                            if (uv > 10.0f) uv = 10.0f;
                            if (uv < -10.0f) uv = -10.0f;
                            yref_fg[(size_t) m * N + r] = (gv / (1.0f + std::exp(-gv))) * uv;
                        }
                    }

                    float* d_x = sycl::malloc_device<float>(hx.size(), q);
                    float* d_y = sycl::malloc_device<float>(yref.size(), q);
                    q.memcpy(d_x, hx.data(), hx.size() * sizeof(float)).wait();
                    std::vector<float> ygot(yref.size());

                    if (M == 1u) {
                        archi_own::ds4_sycl::launch_ds4_matmul(q, d_wg, rb, kQ4K, d_x, d_y, M, N, K, K, N, false, nullptr, false, false, true, false, false, false);
                        q.memcpy(ygot.data(), d_y, ygot.size() * sizeof(float)).wait();
                        if (!check_vec("M=1_SplitK", ygot, yref, 1e-4, 0.999999)) return 1;

                        const bool fok = archi_own::ds4_sycl::launch_fused_gate_up_swiglu(
                            q, d_wg, d_wu, rb, kQ4K, d_x, d_y, M, N, K, K, N, 10.0f, false, true, nullptr, false, false);
                        q.memcpy(ygot.data(), d_y, ygot.size() * sizeof(float)).wait();
                        if (!fok || !check_vec("M=1_FusedGU", ygot, yref_fg, 1e-4, 0.999999)) return 1;
                    } else {
                        // SLM-X Multi-Row (M=4 only, since launch_quant_gemv_n takes <= 6 chunks)
                        if (M == 4u) {
                            archi_own::ds4_sycl::launch_ds4_matmul(q, d_wg, rb, kQ4K, d_x, d_y, M, N, K, K, N, false, nullptr, false, false, true, false, false, false);
                            q.memcpy(ygot.data(), d_y, ygot.size() * sizeof(float)).wait();
                            if (!check_vec("M=4_SlmX_MultiRow", ygot, yref, 1e-4, 0.999999)) return 1;
                        }
                        // FP32 SG16 RPerSg=1
                        archi_own::ds4_sycl::launch_ds4_matmul(q, d_wg, rb, kQ4K, d_x, d_y, M, N, K, K, N, false, nullptr, false, false, false, false, true, false);
                        q.memcpy(ygot.data(), d_y, ygot.size() * sizeof(float)).wait();
                        if (!check_vec(M == 4u ? "M=4_FP32_R1" : "M=8_FP32_R1", ygot, yref, 1e-4, 0.999999)) return 1;

                        // FP32 SG16 RPerSg=2
                        archi_own::ds4_sycl::launch_ds4_matmul(q, d_wg, rb, kQ4K, d_x, d_y, M, N, K, K, N, false, nullptr, false, false, false, false, true, true);
                        q.memcpy(ygot.data(), d_y, ygot.size() * sizeof(float)).wait();
                        if (!check_vec(M == 4u ? "M=4_FP32_R2" : "M=8_FP32_R2", ygot, yref, 1e-4, 0.999999)) return 1;

                        // FP32 SG16 Fused Gate+Up+SwiGLU
                        const bool fok = archi_own::ds4_sycl::launch_fused_gate_up_swiglu(
                            q, d_wg, d_wu, rb, kQ4K, d_x, d_y, M, N, K, K, N, 10.0f, false, true, nullptr, false, true);
                        q.memcpy(ygot.data(), d_y, ygot.size() * sizeof(float)).wait();
                        if (!fok || !check_vec(M == 4u ? "M=4_FP32_FusedGU" : "M=8_FP32_FusedGU", ygot, yref_fg, 1e-4, 0.999999)) return 1;
                    }
                    sycl::free(d_x, q);
                    sycl::free(d_y, q);
                }

                // 24b: Grouped Q4_K GEMV (G=4, N_g=128, K_g=256, M=1,4,8)
                {
                    constexpr uint32_t G = 4u, Ng = 128u, Kg = 256u;
                    const size_t grb = own::cpu::traits::row_size(kQ4K, (int64_t) Kg);
                    std::vector<float> wfg((size_t) G * Ng * Kg);
                    for (uint32_t gr = 0u; gr < G * Ng; ++gr) {
                        own::cpu::traits::to_float(kQ4K, h_wg.data() + (size_t) gr * grb, wfg.data() + (size_t) gr * Kg, (int64_t) Kg);
                    }
                    for (uint32_t M : {1u, 4u, 8u}) {
                        std::vector<float> hx((size_t) M * G * Kg);
                        for (float& v : hx) v = ((float) (next_u32() & 1023u) / 512.0f - 1.0f) * 0.4f;
                        std::vector<float> yref((size_t) M * G * Ng, 0.0f), ygot((size_t) M * G * Ng, 0.0f);
                        for (uint32_t m = 0u; m < M; ++m) {
                            for (uint32_t g = 0u; g < G; ++g) {
                                for (uint32_t r = 0u; r < Ng; ++r) {
                                    double s = 0.0;
                                    const float* xp = hx.data() + (size_t) m * G * Kg + (size_t) g * Kg;
                                    const float* wp = wfg.data() + ((size_t) g * Ng + r) * Kg;
                                    for (uint32_t k = 0u; k < Kg; ++k) s += (double) xp[k] * (double) wp[k];
                                    yref[(size_t) m * G * Ng + (size_t) g * Ng + r] = (float) s;
                                }
                            }
                        }
                        float* d_x = sycl::malloc_device<float>(hx.size(), q);
                        float* d_y = sycl::malloc_device<float>(yref.size(), q);
                        q.memcpy(d_x, hx.data(), hx.size() * sizeof(float)).wait();
                        const bool gok = archi_own::ds4_sycl::launch_grouped_ds4_gemv(
                            q, d_wg, grb, kQ4K, d_x, d_y, M, G, Ng, Kg, G * Kg, G * Ng, false, true, nullptr, false);
                        q.memcpy(ygot.data(), d_y, ygot.size() * sizeof(float)).wait();
                        sycl::free(d_x, q);
                        sycl::free(d_y, q);
                        if (!gok || !check_vec("Grouped_Q4K", ygot, yref, 1e-4, 0.999999)) return 1;
                    }
                }

                // 24c: M=32 On-the-Fly XMX Prefill (Ds4OnTheFlyPrefill128XmxKernel<12>)
                {
                    constexpr uint32_t Mp = 32u;
                    archi_own::ds4_sycl::Ds4XmxScratch xsc;
                    if (!xsc.alloc(q, 64u, K)) {
                        std::fprintf(stderr, "FAIL: Test 24c XMX scratch alloc failed\n");
                        return 1;
                    }
                    std::vector<float> hx((size_t) Mp * K);
                    for (float& v : hx) v = ((float) (next_u32() & 1023u) / 512.0f - 1.0f) * 0.4f;
                    std::vector<float> yref((size_t) Mp * N, 0.0f), ygot((size_t) Mp * N, 0.0f);
                    for (uint32_t m = 0u; m < Mp; ++m) {
                        for (uint32_t r = 0u; r < N; ++r) {
                            double s = 0.0;
                            const float* xp = hx.data() + (size_t) m * K;
                            const float* wp = wf_g.data() + (size_t) r * K;
                            for (uint32_t k = 0u; k < K; ++k) s += (double) xp[k] * (double) wp[k];
                            yref[(size_t) m * N + r] = (float) s;
                        }
                    }
                    float* d_x = sycl::malloc_device<float>(hx.size(), q);
                    float* d_y = sycl::malloc_device<float>(yref.size(), q);
                    q.memcpy(d_x, hx.data(), hx.size() * sizeof(float)).wait();
                    archi_own::ds4_sycl::launch_ds4_matmul(q, d_wg, rb, kQ4K, d_x, d_y, Mp, N, K, K, N, false, &xsc, true, false, false, false, false, false);
                    q.memcpy(ygot.data(), d_y, ygot.size() * sizeof(float)).wait();
                    sycl::free(d_x, q);
                    sycl::free(d_y, q);
                    xsc.free(q);
                    if (!check_vec("M=32_XMX_Prefill", ygot, yref, 5e-3, 0.9999)) return 1;
                }

                sycl::free(d_wg, q);
                sycl::free(d_wu, q);
                std::fprintf(stderr, "[ds4-selftest] [PASS] Test 24: Phase XT-11C Full Q4_K (type 12) Suite (M=1 SplitK + M=4 SLM-X + M=4/8 FP32 SG16 R1/R2 + FusedGU + Grouped M=1/4/8 + M=32 XMX Prefill vs CPU ref)\n");
            }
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
      << "  \"dspark_p_min_decay\": " << br.dspark_p_min_decay << ",\n"
      << "  \"dspark_draft_temp_scale\": " << br.dspark_draft_temp_scale << ",\n"
      << "  \"dspark_tree_mode\": \"" << br.dspark_tree_mode << "\",\n"
      << "  \"dspark_tree_gear_policy\": \"" << br.dspark_tree_gear_policy << "\",\n"
      << "  \"tree_gear_rounds\": [" << br.tree_gear_rounds[0] << ", " << br.tree_gear_rounds[1]
      << ", " << br.tree_gear_rounds[2] << ", " << br.tree_gear_rounds[3] << "],\n"
      << "  \"tree_t0_rounds\": " << br.tree_t0_rounds << ",\n"
      << "  \"tree_t1_rounds\": " << br.tree_t1_rounds << ",\n"
      << "  \"tree_t2_rounds\": " << br.tree_t2_rounds << ",\n"
      << "  \"tree_second_branch_rescues\": " << br.tree_second_branch_rescues << ",\n"
      << "  \"tree_total_nodes\": " << br.tree_total_nodes << ",\n"
      << "  \"l1_promote_margin\": " << eng.config().l1_promote_margin << ",\n"
      << "  \"l1_max_promotes_per_round\": " << eng.config().l1_max_promotes_per_round << ",\n"
      << "  \"l1_max_promotes_per_layer\": " << eng.config().l1_max_promotes_per_layer << ",\n"
      << "  \"l1_promote_cooldown_rounds\": " << eng.config().l1_promote_cooldown_rounds << ",\n"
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
      << "  \"dspark_host_pinned_gib\": " << br.dspark_host_pinned_gib << ",\n"
      << "  \"dspark_experts_tier\": \"" << br.dspark_experts_tier << "\",\n"
      << "  \"dspark_host_staging\": " << (br.dspark_host_staging ? "true" : "false") << ",\n"
      << "  \"ds4_verify_fp32_r2_active\": " << (eng.ds4_verify_fp32_r2_active() ? "true" : "false") << ",\n"
      << "  \"think_budget_triggered\": " << (br.think_budget_triggered ? "true" : "false") << ",\n"
      << "  \"think_budget_used\": " << br.think_budget_used << ",\n"
      << "  \"l1_vram_gib\": " << br.l1_vram_gib << ",\n"
      << "  \"l2_ram_gib\": " << br.l2_ram_gib << ",\n"
      << "  \"ws_start_gib\": " << br.ws_start_gib << ",\n"
      << "  \"ws_end_gib\": " << br.ws_end_gib << ",\n"
      << "  \"ws_bloat_gib\": " << br.ws_bloat_gib << ",\n"
      << "  \"pagefile_delta_mib\": " << br.pagefile_delta_mib << ",\n"
      << "  \"prof_engram_ms\": " << br.prof_engram_ms << ",\n"
      << "  \"prof_gpu_layer_ms\": " << br.prof_gpu_layer_ms << ",\n"
      << "  \"prof_prev_moe_gpu_ms\": " << br.prof_prev_moe_gpu_ms << ",\n"
      << "  \"prof_dense_trunk_ms\": " << br.prof_dense_trunk_ms << ",\n"
      << "  \"prof_l1_submit_ms\": " << br.prof_l1_submit_ms << ",\n"
      << "  \"prof_l2_gpu_ms\": " << br.prof_l2_gpu_ms << ",\n"
      << "  \"prof_l2_cpu_ms\": " << br.prof_l2_cpu_ms << ",\n"
      << "  \"prof_l3_nvme_wait_ms\": " << br.prof_l3_nvme_wait_ms << ",\n"
      << "  \"prof_l3_submit_ms\": " << br.prof_l3_submit_ms << ",\n"
      << "  \"prof_lm_head_ms\": " << br.prof_lm_head_ms << ",\n"
      << "  \"moe_nt_hist\": [" << br.moe_nt_hist[0] << ", " << br.moe_nt_hist[1] << ", "
      << br.moe_nt_hist[2] << ", " << br.moe_nt_hist[3] << ", "
      << br.moe_nt_hist[4] << ", " << br.moe_nt_hist[5] << "],\n"
      << "  \"dual_queue_dma\": " << (br.dual_queue_dma ? "true" : "false") << ",\n"
      << "  \"dspark_graph_active\": " << (br.dspark_graph_active ? "true" : "false") << ",\n"
      << "  \"ds4_graph_active\": " << (br.ds4_graph_active ? "true" : "false") << ",\n"
      << "  \"doorbell_active\": " << (br.doorbell_active ? "true" : "false") << ",\n"
      << "  \"ds4_xmx_active\": " << (br.ds4_xmx_active ? "true" : "false") << ",\n"
      << "  \"dspark_xmx_active\": " << (br.dspark_xmx_active ? "true" : "false") << ",\n"
      << "  \"ds4_moe_opt_active\": " << (br.ds4_moe_opt_active ? "true" : "false") << ",\n"
      << "  \"ds4_dense_opt_active\": " << (br.ds4_dense_opt_active ? "true" : "false") << ",\n"
      << "  \"ds4_verify_dp4a_active\": " << (eng.ds4_verify_dp4a_active() ? "true" : "false") << ",\n"
      << "  \"ds4_lmhead_fp32_active\": " << (eng.ds4_lmhead_fp32_active() ? "true" : "false") << ",\n"
      << "  \"ds4_verify_fp32_sg16_active\": " << (eng.ds4_verify_fp32_sg16_active() ? "true" : "false") << ",\n"
      << "  \"scratch_vram_mib\": " << ((double) eng.scratch_vram_bytes() / (1024.0 * 1024.0)) << ",\n"
      << "  \"xmx_scratch_mib\": " << ((double) eng.xmx_scratch_bytes() / (1024.0 * 1024.0)) << ",\n"
      << "  \"ds4_fastload_active\": " << (br.ds4_fastload_active ? "true" : "false") << ",\n"
      << "  \"profile_stages_active\": " << (br.profile_stages_active ? "true" : "false") << ",\n"
      << "  \"load_total_s\": " << br.load_total_s << ",\n"
      << "  \"load_dense_s\": " << br.load_dense_s << ",\n"
      << "  \"load_dspark_s\": " << br.load_dspark_s << ",\n"
      << "  \"load_l2_s\": " << br.load_l2_s << ",\n"
      << "  \"load_l1_s\": " << br.load_l1_s << ",\n"
      << "  \"load_avail_ram_gib\": " << br.load_avail_ram_gib << ",\n"
      << "  \"l2_slots\": " << br.l2_slots << ",\n"
      << "  \"l2_pinned_slots\": " << br.l2_pinned_slots << ",\n"
      << "  \"trunk_graph_count\": " << br.trunk_graph_count << ",\n"
      << "  \"cpu_single_ccd\": " << (br.cpu_single_ccd ? "true" : "false") << ",\n"
      << "  \"dma_h2d_banks\": " << br.dma_h2d_banks << ",\n"
      << "  \"dma_h2d_bytes\": " << br.dma_h2d_bytes << ",\n"
      << "  \"dma_h2d_overlapped_banks\": " << br.dma_h2d_overlapped_banks << ",\n"
      << "  \"dma_h2d_wait_ms\": " << br.dma_h2d_wait_ms << ",\n"
      << "  \"dma_h2d_overlap_pct\": " << br.dma_h2d_overlap_pct << ",\n"
      << "  \"l1_promotions\": " << br.l1_promotions << ",\n"
      << "  \"first_128_steps\": " << br.first_128_steps << ",\n"
      << "  \"first_128_ms\": " << br.first_128_ms << ",\n"
      << "  \"first_128_tok_s\": " << br.first_128_tok_s << ",\n"
      << "  \"first_128_l1_pct\": " << br.first_128_l1_pct << ",\n"
      << "  \"steady_tail_steps\": " << br.steady_tail_steps << ",\n"
      << "  \"steady_tail_ms\": " << br.steady_tail_ms << ",\n"
      << "  \"steady_tail_tok_s\": " << br.steady_tail_tok_s << ",\n"
      << "  \"steady_tail_l1_pct\": " << br.steady_tail_l1_pct << ",\n"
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

int run_ds4_serve_loop(archi_ds4::Ds4Engine& eng, bool use_dspark, int32_t image_token_id,
                       const std::string& dump_router_stats_path = "") {
    using namespace archi_own::serve_proto;
    const auto st = eng.arena().stats();
    const auto& hp = eng.hparams();
    const auto& ecfg = eng.config();

    // Emit INFO + READY compatible with own/serve/engine_ipc.py (ArchitecEngine, batch_slots=1).
    InfoFields info{};
    info.context = (long long) ecfg.max_ctx;
    info.kv = "csa2_fp4";
    info.kv_resident = (long long) ecfg.max_ctx;
    info.expert_slots = (long long) st.l1_experts;
    info.expert_cache_mib = (long long)(eng.l1_vram_bytes() / (1024ull * 1024ull));
    info.spec = (use_dspark && eng.has_dspark()) ? 1 : 0;
    info.mtp_max = (use_dspark && eng.has_dspark()) ? (int) ecfg.dspark_draft_max : 0;
    info.lookup = 0;
    info.vram_free_mib = (long long) eng.query_vram_free_mib();
    const std::string cvec_sum = eng.cvec_info_summary();
    info.cvec = cvec_sum.c_str();
    info.arena_mib = (long long)(st.l2_committed_bytes / (1024ull * 1024ull));
    info.pool_workers = ecfg.cpu_threads > 0 ? ecfg.cpu_threads : 0;
    info.pcie_frac = ecfg.enable_pcie_split ? ecfg.l2_gpu_split_ratio : 0.0;
    info.spec_min_p = (double) ecfg.dspark_p_min;
    info.spec_window = (use_dspark && eng.has_dspark()) ? "dspark" : "off";
    info.vram_elastic = 1;
    info.batch_slots = 1;
    info.rt_ctl = 1;
    info.bias_def = 1;
    info.cvec_loaded = eng.has_cvec() ? 1 : 0;
    info.experts_ram = "ro_map";
    info.igc_workaround = "none";
    info.engine = "architec-ds4-1.20.0";
    std::fputs(format_info(info).c_str(), stdout);
    std::fputs(format_ready((int64_t) ecfg.max_ctx).c_str(), stdout);
    std::fflush(stdout);

    // Background stdin reader so STOP interrupts active generation immediately.
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::string> cmd_queue;
    std::atomic<bool> stop_flag{false};
    bool eof_reached = false;

    std::thread reader([&]() {
        std::string line;
        while (std::getline(std::cin, line)) {
            strip_cr(line);
            if (line == "STOP") {
                stop_flag.store(true, std::memory_order_release);
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(q_mu);
                cmd_queue.push_back(std::move(line));
            }
            q_cv.notify_one();
        }
        stop_flag.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(q_mu);
            eof_reached = true;
        }
        q_cv.notify_one();
    });

    archi_own::lang_guard::BiasGroupRegistry bias_registry;
    const std::vector<int32_t> eos_ids = {1, 128805}; // <｜end▁of▁sentence｜>, <|EOT|>

    while (true) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q_mu);
            q_cv.wait(lk, [&]() { return !cmd_queue.empty() || eof_reached; });
            if (cmd_queue.empty()) break;
            line = std::move(cmd_queue.front());
            cmd_queue.pop_front();
        }
        const ServeCommand cmd = parse_serve_command(line);
        if (cmd.kind == CommandKind::Empty) continue;
        if (cmd.kind == CommandKind::Quit) break;
        if (line == "RESET") {
            eng.reset_kv_state();
            eng.clear_turn_checkpoints();
            const uint32_t restored = eng.restore_initial_l1_core();
            std::printf("OK reset restored_l1=%u\n", restored);
            std::fflush(stdout);
            continue;
        }
        if (line == "RESET_ROUTER_STATS") {
            eng.reset_router_counts();
            std::fputs("OK reset_router_stats\n", stdout);
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("DUMP_ROUTER_STATS ", 0) == 0) {
            const std::string rpath = line.substr(18);
            std::string rerr;
            if (!rpath.empty() && eng.save_router_stats_json(rpath, rerr)) {
                std::printf("OK dump_router_stats %s\n", rpath.c_str());
            } else {
                std::printf("ERR %s\n", rerr.empty() ? "empty path" : rerr.c_str());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("SET_OPT ", 0) == 0) {
            bool dyn_l1 = ecfg.enable_l1_dynamic_promote;
            uint32_t phits = ecfg.l1_promote_hits;
            bool pl3 = ecfg.l1_promote_from_l3;
            uint32_t pmargin = ecfg.l1_promote_margin;
            uint32_t pmax_rnd = ecfg.l1_max_promotes_per_round;
            uint32_t pmax_lay = ecfg.l1_max_promotes_per_layer;
            uint32_t pcooldown = ecfg.l1_promote_cooldown_rounds;
            bool dt_auto = ecfg.dspark_draft_temp_scale_auto;
            float dt_scale = ecfg.dspark_draft_temp_scale;
            uint32_t eused = ecfg.expert_used_override;
            float cmass = ecfg.expert_cum_mass;
            uint32_t astart = ecfg.expert_adapt_start_layer;
            uint32_t emin = ecfg.expert_min_used;
            auto tmode = ecfg.dspark_tree_mode;
            auto tgear = ecfg.dspark_tree_gear_policy;
            auto tthr = ecfg.dspark_tree_thr;
            bool dspark_g = ecfg.enable_dspark_graph;
            bool ds4_g = ecfg.enable_ds4_graph;
            bool ds4_db = ecfg.enable_ds4_doorbell;
            bool ds4_xmx = ecfg.enable_ds4_xmx;
            bool dspark_xmx = ecfg.enable_dspark_xmx;
            bool ds4_moe_opt = ecfg.enable_ds4_moe_opt;
            bool ds4_dense_opt = ecfg.enable_ds4_dense_opt;
            bool ds4_vdp4a = ecfg.enable_ds4_verify_dp4a;
            bool ds4_lm_fp32 = ecfg.ds4_lmhead_fp32;
            bool ds4_vfp32 = ecfg.ds4_verify_fp32_sg16;
            bool ds4_vfp32_r2 = ecfg.ds4_verify_fp32_r2;
            bool g1_mini = ecfg.enable_gear1_minitree;
            int32_t tb_toks = ecfg.max_think_tokens;
            float tb_frac = ecfg.max_think_frac;
            int32_t ts_id = ecfg.think_start_id;
            int32_t te_id = ecfg.think_end_id;
            bool set_tclose = false;
            std::vector<int32_t> tclose_ids = ecfg.think_close_ids;
            bool prof_stages = ecfg.enable_profile_stages;
            bool single_ccd = ecfg.cpu_single_ccd;
            bool set_l2_split = false;
            double l2_split = ecfg.l2_gpu_split_ratio;
            std::istringstream iss(line.substr(8));
            std::string tok;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = tok.substr(0, eq);
                const std::string v = tok.substr(eq + 1);
                if (k == "dyn_l1") dyn_l1 = (std::atoi(v.c_str()) != 0);
                else if (k == "promote_hits") phits = (uint32_t) (std::max)(1, std::atoi(v.c_str()));
                else if (k == "promote_l3") pl3 = (std::atoi(v.c_str()) != 0);
                else if (k == "promote_margin") pmargin = (uint32_t) (std::max)(0, std::atoi(v.c_str()));
                else if (k == "max_promotes_round") pmax_rnd = (uint32_t) (std::max)(0, std::atoi(v.c_str()));
                else if (k == "max_promotes_layer") pmax_lay = (uint32_t) (std::max)(0, std::atoi(v.c_str()));
                else if (k == "promote_cooldown") pcooldown = (uint32_t) (std::max)(0, std::atoi(v.c_str()));
                else if (k == "draft_temp_scale") {
                    archi_own::ds4_tree::parse_dspark_draft_temp_scale(v, dt_auto, dt_scale);
                }
                else if (k == "expert_used") eused = (uint32_t) (std::max)(0, std::atoi(v.c_str()));
                else if (k == "cum_mass") cmass = (float) std::atof(v.c_str());
                else if (k == "adapt_start") astart = (uint32_t) (std::max)(0, std::atoi(v.c_str()));
                else if (k == "min_used") emin = (uint32_t) (std::max)(1, std::atoi(v.c_str()));
                else if (k == "tree_mode") tmode = archi_own::ds4_tree::parse_tree_mode(v);
                else if (k == "tree_gear_policy") tgear = archi_own::ds4_tree::parse_tree_gear_policy(v);
                else if (k == "tree_conf_hi") tthr.conf_linear_hi = (float) std::atof(v.c_str());
                else if (k == "tree_conf_d1") tthr.conf_depth1_hi = (float) std::atof(v.c_str());
                else if (k == "tree_conf_lo") tthr.conf_branch_lo = (float) std::atof(v.c_str());
                else if (k == "tree_top2_trig") tthr.top2_trigger_prob = (float) std::atof(v.c_str());
                else if (k == "tree_branch_min") tthr.p_branch_min = (float) std::atof(v.c_str());
                else if (k == "tree_extend_min") tthr.p_extend_min = (float) std::atof(v.c_str());
                else if (k == "dspark_graph") dspark_g = (std::atoi(v.c_str()) != 0);
                else if (k == "ds4_graph") ds4_g = (std::atoi(v.c_str()) != 0);
                else if (k == "ds4_doorbell") ds4_db = (std::atoi(v.c_str()) != 0);
                else if (k == "ds4_xmx") ds4_xmx = (std::atoi(v.c_str()) != 0);
                else if (k == "dspark_xmx") dspark_xmx = (std::atoi(v.c_str()) != 0);
                else if (k == "ds4_moe_opt") ds4_moe_opt = (std::atoi(v.c_str()) != 0);
                else if (k == "ds4_dense_opt") ds4_dense_opt = (std::atoi(v.c_str()) != 0);
                else if (k == "ds4_verify_dp4a") ds4_vdp4a = (std::atoi(v.c_str()) != 0);
                else if (k == "ds4_lmhead_fp32") ds4_lm_fp32 = (std::atoi(v.c_str()) != 0);
                else if (k == "ds4_verify_fp32_sg16") ds4_vfp32 = (std::atoi(v.c_str()) != 0);
                else if (k == "ds4_verify_fp32_r2") ds4_vfp32_r2 = (std::atoi(v.c_str()) != 0);
                else if (k == "gear1_minitree") g1_mini = (std::atoi(v.c_str()) != 0);
                else if (k == "think_budget" || k == "max_think_tokens") tb_toks = (int32_t) (std::max)(0, std::atoi(v.c_str()));
                else if (k == "max_think_frac") tb_frac = (float) std::atof(v.c_str());
                else if (k == "think_start_id") ts_id = (int32_t) std::atoi(v.c_str());
                else if (k == "think_end_id") te_id = (int32_t) std::atoi(v.c_str());
                else if (k == "think_close_ids") { archi_ds4::parse_csv_int32_list(v, tclose_ids); set_tclose = true; }
                else if (k == "profile_stages") prof_stages = (std::atoi(v.c_str()) != 0);
                else if (k == "cpu_single_ccd") single_ccd = (std::atoi(v.c_str()) != 0);
                else if (k == "l2_gpu_split") { l2_split = std::atof(v.c_str()); set_l2_split = true; }
            }
            eng.set_runtime_turbo_options(dyn_l1, phits, pl3, eused, cmass, astart, emin,
                                          pmargin, pmax_rnd, pcooldown, dt_scale, pmax_lay);
            eng.set_dspark_draft_temp_scale(dt_auto, dt_scale);
            eng.set_dspark_tree_mode(tmode);
            eng.set_dspark_tree_gear_policy(tgear);
            eng.set_dspark_tree_thresholds(tthr);
            eng.set_graph_options(dspark_g, ds4_g, ds4_db);
            eng.set_xt8b_options(ds4_xmx, dspark_xmx, ds4_moe_opt, prof_stages, ds4_dense_opt);
            eng.set_xt9b_options(ds4_vdp4a, ds4_lm_fp32, ds4_vfp32);
            eng.set_xt10_options(ds4_vfp32_r2, g1_mini, tb_toks, tb_frac, ts_id, te_id,
                                 set_tclose ? &tclose_ids : nullptr);
            eng.set_cpu_single_ccd(single_ccd);
            if (set_l2_split) eng.set_l2_gpu_split_ratio(l2_split);
            std::printf("OK set_opt dyn_l1=%d hits=%u l3=%d margin=%u max_rnd=%u max_lay=%u cd=%u dt_auto=%d dt_scale=%.3f used=%u cm=%.3f start=%u min=%u tree_mode=%s tree_gear=%s dspark_g=%d ds4_g=%d db=%d gcnt=%u ds4_xmx=%d dspark_xmx=%d moe_opt=%d dense_opt=%d vdp4a=%d lmfp32=%d vfp32=%d vfp32_r2=%d g1mini=%d tb=%d tb_frac=%.2f pstages=%d ccd1=%d nt=%d l2split=%.2f scratch_mib=%.2f\n",
                        dyn_l1 ? 1 : 0, phits, pl3 ? 1 : 0, pmargin, pmax_rnd, pmax_lay, pcooldown,
                        dt_auto ? 1 : 0, dt_scale,
                        eused, cmass, astart, emin, archi_own::ds4_tree::tree_mode_name(tmode),
                        archi_own::ds4_tree::tree_gear_policy_name(tgear),
                        eng.dspark_graph_active() ? 1 : 0, eng.ds4_graph_active() ? 1 : 0,
                        eng.doorbell_active() ? 1 : 0, eng.trunk_graph_count(),
                        eng.ds4_xmx_active() ? 1 : 0, eng.dspark_xmx_active() ? 1 : 0,
                        eng.ds4_moe_opt_active() ? 1 : 0, eng.ds4_dense_opt_active() ? 1 : 0,
                        eng.ds4_verify_dp4a_active() ? 1 : 0, eng.ds4_lmhead_fp32_active() ? 1 : 0,
                        eng.ds4_verify_fp32_sg16_active() ? 1 : 0, eng.ds4_verify_fp32_r2_active() ? 1 : 0,
                        eng.config().enable_gear1_minitree ? 1 : 0,
                        eng.config().max_think_tokens, eng.config().max_think_frac,
                        eng.profile_stages_active() ? 1 : 0,
                        eng.cpu_single_ccd_active() ? 1 : 0,
                        eng.cpu_pool_size(), eng.config().l2_gpu_split_ratio,
                        (double) eng.scratch_vram_bytes() / (1024.0 * 1024.0));
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("BENCH_RUN ", 0) == 0) {
            uint32_t b_steps = 128u;
            float b_temp = 0.0f;
            uint64_t b_seed = 20261217ull;
            bool b_dspark = use_dspark;
            std::string b_tok_file, b_out_json;
            std::istringstream iss(line.substr(10));
            std::string tok;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = tok.substr(0, eq);
                const std::string v = tok.substr(eq + 1);
                if (k == "steps") b_steps = (uint32_t) (std::max)(2, std::atoi(v.c_str()));
                else if (k == "temp") b_temp = (float) std::atof(v.c_str());
                else if (k == "seed") b_seed = (uint64_t) std::strtoull(v.c_str(), nullptr, 10);
                else if (k == "dspark") b_dspark = (std::atoi(v.c_str()) != 0);
                else if (k == "tok_file") b_tok_file = v;
                else if (k == "out_json") b_out_json = v;
            }
            std::vector<int32_t> btoks;
            std::string berr;
            if (b_tok_file.empty() || !load_int_list(b_tok_file, btoks, berr)) {
                std::printf("ERR %s\n", berr.empty() ? "missing tok_file" : berr.c_str());
                std::fflush(stdout);
                continue;
            }
            archi_ds4::Ds4BenchDecodeResult br;
            bool ok_b = false;
            if (b_temp > 0.0f) {
                archi_own::lang_guard::BiasGroupRegistry empty_reg;
                archi_ds4::Ds4ServeSampling sp{};
                sp.base.temperature = b_temp;
                sp.base.top_p = 0.95f;
                sp.base.top_k = 64;
                sp.base.seed = b_seed;
                archi_ds4::Ds4TokenSampler sampler;
                std::string serr;
                sampler.prepare(hp.vocab_size, sp, empty_reg, serr);
                const std::vector<int32_t> no_eos;
                std::atomic<bool> no_stop{false};
                archi_ds4::Ds4Engine::ServeGenResult sres;
                eng.clear_turn_checkpoints();
                const bool prev_cp = eng.turn_checkpoint_enabled();
                eng.set_turn_checkpoint(false);
                ok_b = eng.run_serve_generation(
                    btoks, nullptr, image_token_id, b_steps, b_dspark, no_eos, no_stop, sampler,
                    [](int64_t, int64_t, double) {},
                    [&](int32_t t_id) { br.generated_tokens.push_back(t_id); },
                    sres, berr);
                eng.set_turn_checkpoint(prev_cp);
                if (ok_b) {
                    br.prompt_tokens = (uint32_t) sres.prompt_tokens;
                    br.decode_steps = (uint32_t) sres.generated;
                    br.dspark_enabled = b_dspark && eng.has_dspark();
                    br.dspark_draft_max = br.dspark_enabled ? ecfg.dspark_draft_max : 0u;
                    br.dspark_p_min = br.dspark_enabled ? ecfg.dspark_p_min : 0.0f;
                    br.dspark_p_min_decay = br.dspark_enabled ? ecfg.dspark_p_min_decay : 1.0f;
                    br.dspark_draft_temp_scale =
                        br.dspark_enabled
                            ? archi_own::ds4_tree::resolve_dspark_draft_temp_scale(
                                  b_temp, ecfg.dspark_draft_temp_scale_auto, ecfg.dspark_draft_temp_scale)
                            : 1.0f;
                    br.dspark_tree_mode = archi_own::ds4_tree::tree_mode_name(ecfg.dspark_tree_mode);
                    br.tree_t0_rounds = sres.tree_t0_rounds;
                    br.tree_t1_rounds = sres.tree_t1_rounds;
                    br.tree_t2_rounds = sres.tree_t2_rounds;
                    br.tree_second_branch_rescues = sres.tree_second_branch_rescues;
                    br.tree_total_nodes = sres.tree_total_nodes;
                    br.prefill_ms = sres.prompt_ms;
                    br.prefill_tok_s = (sres.prompt_ms > 0.0) ? ((double) sres.prompt_tokens * 1000.0 / sres.prompt_ms) : 0.0;
                    const uint32_t ts = (sres.generated > 1) ? (uint32_t) (sres.generated - 1) : 1u;
                    br.decode_ms = sres.decode_ms;
                    br.decode_tok_s = (sres.decode_ms > 0.0) ? ((double) ts * 1000.0 / sres.decode_ms) : 0.0;
                    br.decode_ms_per_tok = (sres.decode_ms > 0.0) ? (sres.decode_ms / (double) ts) : 0.0;
                    br.l1_hits = (uint64_t) sres.l1_hits;
                    br.l2_hits = (uint64_t) sres.l2_hits;
                    br.l3_hits = (uint64_t) sres.l3_hits;
                    br.l1_promotions = sres.l1_promotions;
                    br.dspark_drafted = (uint64_t) sres.drafts_offered;
                    br.dspark_accepted = (uint64_t) sres.drafts_accepted;
                    br.dspark_rounds = sres.dspark_rounds;
                    br.dspark_draft_ms = sres.dspark_draft_ms;
                    br.dspark_verify_ms = sres.dspark_verify_ms;
                    br.dspark_inject_ms = sres.dspark_inject_ms;
                    br.dspark_mean_tok_per_round = (sres.dspark_rounds > 0u)
                                                       ? ((double) ts / (double) sres.dspark_rounds)
                                                       : 1.0;
                    br.dspark_accept_rate = (sres.drafts_offered > 0)
                                                ? ((double) sres.drafts_accepted / (double) sres.drafts_offered)
                                                : 0.0;
                    br.prof_engram_ms = sres.prof_engram_ms;
                    br.prof_gpu_layer_ms = sres.prof_gpu_layer_ms;
                    br.prof_prev_moe_gpu_ms = sres.prof_prev_moe_gpu_ms;
                    br.prof_dense_trunk_ms = sres.prof_dense_trunk_ms;
                    br.prof_l1_submit_ms = sres.prof_l1_submit_ms;
                    br.prof_l2_gpu_ms = sres.prof_l2_gpu_ms;
                    br.prof_l2_cpu_ms = sres.prof_l2_cpu_ms;
                    br.prof_l3_nvme_wait_ms = sres.prof_l3_nvme_wait_ms;
                    br.prof_l3_submit_ms = sres.prof_l3_submit_ms;
                    br.prof_lm_head_ms = sres.prof_lm_head_ms;
                    for (size_t i = 0; i < 6u; ++i) br.moe_nt_hist[i] = sres.moe_nt_hist[i];
                    br.dma_h2d_banks = sres.dma_h2d_banks;
                    br.dma_h2d_bytes = sres.dma_h2d_bytes;
                    br.dma_h2d_overlapped_banks = sres.dma_h2d_overlapped_banks;
                    br.dma_h2d_wait_ms = sres.dma_h2d_wait_ms;
                    br.dma_h2d_overlap_pct = (sres.dma_h2d_banks > 0u)
                                                 ? (100.0 * (double) sres.dma_h2d_overlapped_banks / (double) sres.dma_h2d_banks)
                                                 : 0.0;
                    br.first_128_steps = sres.first_128_steps;
                    br.first_128_tok_s = sres.first_128_tok_s;
                    br.first_128_l1_pct = sres.first_128_l1_pct;
                    br.steady_tail_steps = sres.steady_tail_steps;
                    br.steady_tail_tok_s = sres.steady_tail_tok_s;
                    br.steady_tail_l1_pct = sres.steady_tail_l1_pct;
                    br.dual_queue_dma = eng.dual_queue_dma_enabled();
                    br.dspark_graph_active = eng.dspark_graph_active();
                    br.ds4_graph_active = eng.ds4_graph_active();
                    br.doorbell_active = eng.doorbell_active();
                    br.ds4_xmx_active = eng.ds4_xmx_active();
                    br.dspark_xmx_active = eng.dspark_xmx_active();
                    br.ds4_moe_opt_active = eng.ds4_moe_opt_active();
                    br.ds4_dense_opt_active = eng.ds4_dense_opt_active();
                    br.ds4_fastload_active = eng.ds4_fastload_active();
                    br.profile_stages_active = eng.profile_stages_active();
                    br.trunk_graph_count = eng.trunk_graph_count();
                    br.cpu_single_ccd = eng.cpu_single_ccd_active();
                    br.load_total_s = eng.load_total_s();
                    br.load_dense_s = eng.load_dense_s();
                    br.load_dspark_s = eng.load_dspark_s();
                    br.load_l2_s = eng.load_l2_s();
                    br.load_l1_s = eng.load_l1_s();
                    br.load_avail_ram_gib = eng.load_avail_ram_gib();
                    br.l2_slots = eng.load_l2_slots();
                    br.l2_pinned_slots = eng.load_l2_pinned_slots();
                    br.dspark_vram_gib = (double) eng.dspark_vram_bytes() / (1024.0 * 1024.0 * 1024.0);
                    br.l1_vram_gib = (double) eng.l1_vram_bytes() / (1024.0 * 1024.0 * 1024.0);
                    br.l2_ram_gib = (double) eng.arena().stats().l2_committed_bytes / (1024.0 * 1024.0 * 1024.0);
                }
            } else {
                ok_b = eng.run_bench_decode(btoks, b_steps, br, berr, b_dspark);
            }
            if (!ok_b) {
                std::printf("ERR %s\n", berr.c_str());
                std::fflush(stdout);
                continue;
            }
            if (!b_out_json.empty()) {
                std::ofstream f(b_out_json);
                write_bench_json(f, br, eng);
            }
            const double rnds = (br.dspark_rounds > 0u) ? (double) br.dspark_rounds : 1.0;
            std::printf("OK bench_run tok_s=%.3f l1=%llu l2=%llu l3=%llu prom=%llu f128=%.3f f128_l1=%.2f tail=%.3f tail_l1=%.2f mt=%.3f draft_ms_r=%.2f gpu_lay=%.1f prev_moe=%.1f dense_tr=%.1f l2gpu=%.1f l3nvme=%.1f l3sub=%.1f t0=%llu t1=%llu t2=%llu res2=%llu dspg=%d ds4g=%d db=%d gcnt=%u xmx=%d dxmx=%d mopt=%d ccd1=%d\n",
                        br.decode_tok_s,
                        (unsigned long long) br.l1_hits, (unsigned long long) br.l2_hits, (unsigned long long) br.l3_hits,
                        (unsigned long long) br.l1_promotions,
                        br.first_128_tok_s, br.first_128_l1_pct, br.steady_tail_tok_s, br.steady_tail_l1_pct,
                        br.dspark_mean_tok_per_round, br.dspark_draft_ms / rnds,
                        br.prof_gpu_layer_ms / rnds, br.prof_prev_moe_gpu_ms / rnds, br.prof_dense_trunk_ms / rnds,
                        br.prof_l2_gpu_ms / rnds,
                        br.prof_l3_nvme_wait_ms / rnds, br.prof_l3_submit_ms / rnds,
                        (unsigned long long) br.tree_t0_rounds, (unsigned long long) br.tree_t1_rounds,
                        (unsigned long long) br.tree_t2_rounds, (unsigned long long) br.tree_second_branch_rescues,
                        br.dspark_graph_active ? 1 : 0, br.ds4_graph_active ? 1 : 0,
                        br.doorbell_active ? 1 : 0, br.trunk_graph_count,
                        br.ds4_xmx_active ? 1 : 0, br.dspark_xmx_active ? 1 : 0, br.ds4_moe_opt_active ? 1 : 0,
                        br.cpu_single_ccd ? 1 : 0);
            std::fflush(stdout);
            continue;
        }

        if (cmd.kind == CommandKind::BiasDef) {
            std::string gname, gerr;
            size_t gcnt = 0;
            if (bias_registry.define_group(cmd.text, (int64_t) hp.vocab_size, gname, gcnt, gerr)) {
                std::printf("OK bias_def %s %zu\n", gname.c_str(), gcnt);
            } else {
                std::printf("ERR %s\n", gerr.c_str());
            }
            std::fflush(stdout);
            continue;
        }
        if (cmd.kind == CommandKind::BiasMeta) {
            std::string gerr;
            if (bias_registry.define_meta(cmd.text, (int64_t) hp.vocab_size, gerr)) {
                eng.set_think_meta_defaults(-1, bias_registry.meta().think_end_id);
                std::fputs("OK bias_meta\n", stdout);
            } else {
                std::printf("ERR %s\n", gerr.c_str());
            }
            std::fflush(stdout);
            continue;
        }
        if (cmd.kind == CommandKind::BiasClear) {
            bias_registry.clear();
            std::fputs("OK bias_clear\n", stdout);
            std::fflush(stdout);
            continue;
        }
        if (cmd.kind == CommandKind::Vram) {
            const auto cur_st = eng.arena().stats();
            const long long l1_mib = (long long)(eng.l1_vram_bytes() / (1024ull * 1024ull));
            std::fputs(format_vram((long long)(ecfg.vram_reserve_gb * 1024.0),
                                   (long long) cur_st.l1_experts, (long long) cur_st.l1_experts,
                                   l1_mib, l1_mib, (long long) eng.query_vram_free_mib(),
                                   (long long) ecfg.prefill_chunk).c_str(), stdout);
            std::fflush(stdout);
            continue;
        }
        if (cmd.kind == CommandKind::Gen || cmd.kind == CommandKind::GenI) {
            const bool is_img = (cmd.kind == CommandKind::GenI);
            stop_flag.store(false, std::memory_order_release);
            archi_ds4::Ds4ServeSampling spec{};
            spec.base.top_k = 64;
            const auto gh = archi_ds4::parse_ds4_gen_header(line, is_img, spec);
            std::vector<int32_t> prompt_ids;
            std::string perr;
            if (!parse_token_ids(gh.ids_begin ? std::string_view(gh.ids_begin) : std::string_view(), prompt_ids, perr)) {
                std::printf("ERR %s\n", perr.c_str());
                DoneFields df{};
                df.finish = "stop";
                std::fputs(format_done_line(df).c_str(), stdout);
                std::fflush(stdout);
                continue;
            }
            archi_ds4::SveEmbeddings sve;
            const std::vector<float>* vl_ptr = nullptr;
            if (is_img && !gh.emb_path.empty()) {
                if (!archi_ds4::load_sve_concatenated(gh.emb_path, (int32_t) hp.d_model, sve, perr)) {
                    std::printf("ERR %s\n", perr.c_str());
                    DoneFields df{};
                    df.prompt = (int64_t) prompt_ids.size();
                    df.finish = "stop";
                    std::fputs(format_done_line(df).c_str(), stdout);
                    std::fflush(stdout);
                    continue;
                }
                vl_ptr = &sve.data;
            }
            archi_ds4::Ds4TokenSampler sampler;
            std::string serr;
            sampler.prepare(hp.vocab_size, spec, bias_registry, serr);
            if (!serr.empty()) {
                std::fprintf(stderr, "[architec-ds4 --serve] sampler warning: %s\n", serr.c_str());
            }
            if (eng.has_cvec()) {
                const bool cv_on = (spec.base.cvec != 0);
                const float cv_s1 = spec.base.cvec_scale_set ? spec.base.cvec_scale : 1.0f;
                eng.set_request_cvec(cv_on, cv_s1, spec.base.cvec_scale2_set, spec.base.cvec_scale2);
            }
            const uint32_t max_new = (gh.max_new > 0) ? (uint32_t) std::min<long long>(gh.max_new, ecfg.max_ctx) : 0u;
            archi_ds4::Ds4Engine::ServeGenResult res;
            std::string gerr;
            const int32_t req_te = (spec.think_end_id >= 0) ? spec.think_end_id : bias_registry.meta().think_end_id;
            const bool ok = eng.run_serve_generation(
                prompt_ids, vl_ptr, image_token_id, max_new, use_dspark, eos_ids, stop_flag, sampler,
                [&](int64_t done, int64_t total, double ms) {
                    std::fputs(format_pp(done, total, ms, 0).c_str(), stdout);
                    std::fflush(stdout);
                },
                [&](int32_t tok) {
                    std::fputs(format_token((int) tok).c_str(), stdout);
                    std::fflush(stdout);
                },
                res, gerr,
                spec.max_think_tokens, spec.think_start_id, req_te,
                spec.think_close_ids.empty() ? nullptr : &spec.think_close_ids);
            if (!ok) {
                std::fprintf(stderr, "[architec-ds4 --serve] generation error: %s\n", gerr.c_str());
                std::printf("ERR %s\n", gerr.c_str());
            }
            if (res.reused_tokens > 0) {
                std::fputs(format_resume(res.reused_tokens).c_str(), stdout);
            }
            DoneFields df{};
            df.generated = res.generated;
            df.prompt = res.prompt_tokens;
            df.prompt_ms = res.prompt_ms;
            df.decode_ms = res.decode_ms;
            df.finish = ok ? res.finish.c_str() : "stop";
            df.draft_accepted = res.drafts_accepted;
            df.draft_offered = res.drafts_offered;
            df.reused = res.reused_tokens;
            df.hits = res.l1_hits + res.l2_hits;
            df.lookups = res.l1_hits + res.l2_hits + res.l3_hits;
            df.ram_blobs = res.l2_hits;
            df.file_blobs = res.l3_hits;
            df.prompt_read = res.prompt_tokens - res.reused_tokens;
            std::fputs(format_done_line(df).c_str(), stdout);
            std::fflush(stdout);
            continue;
        }
        std::fputs("ERR unknown command\n", stdout);
        std::fflush(stdout);
    }

    if (!dump_router_stats_path.empty()) {
        std::string rerr;
        if (!eng.save_router_stats_json(dump_router_stats_path, rerr)) {
            std::fprintf(stderr, "[architec-ds4 --serve] ERROR dump_router_stats: %s\n", rerr.c_str());
        }
    }
    if (reader.joinable()) reader.detach();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    archi_own::eviction_guard_b70::disable_console_quick_edit();

    archi_ds4::Ds4EngineConfig cfg{};
    bool selftest = false;
    bool serve_mode = false;
    int32_t image_token_id = 129264; // <｜deepseek_image｜>
    std::string parity_gold_path;
    bool pin_discrete = false;
    std::string prefill_vs_dec_path;
    uint32_t prefill_vs_dec_tail = 32u;
    std::string bench_tok_path;
    std::string bench_prefill_path;
    std::string verify_dspark_path;
    std::string train_profile_csv;
    std::string expert_profile_save;
    std::string dump_router_stats_path;
    bool force_no_dspark = false;
    uint32_t bench_steps = 32u;
    float bench_temp = 0.0f;
    float bench_top_p = 0.95f;
    int bench_top_k = 64;
    uint64_t bench_seed = 42ull;
    std::string verify_mxfp8_bin;
    std::string verify_mxfp8_out;
    uint32_t idle_eviction_sec = 0u;
    std::string suite_gold_dir;
    std::string suite_out_dir;
    std::string out_json;
    std::string cvec_tap_in;
    std::string cvec_tap_out;
    std::string tokens_file_path;
    uint32_t cli_max_new = 32u;
    bool cli_greedy = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); std::exit(2); }
            return argv[++i];
        };
        if (a == "--selftest") selftest = true;
        else if (a == "--serve") serve_mode = true;
        else if (a == "--vision") { /* accepted for own/serve compatibility */ }
        else if (a == "--pack-dir" || a == "--pack") cfg.pack_dir = need(a.c_str());
        else if (a == "--mirror-experts") cfg.mirror_experts_path = need("--mirror-experts");
        else if (a == "--engram-gguf" || a == "--engram") cfg.engram_gguf_path = need(a.c_str());
        else if (a == "--control-vector") {
            cfg.cvec_opts.files.push_back(archi_own::ds4_cvec::Ds4CvecFileSpec{need("--control-vector"), 1.0f});
        } else if (a == "--control-vector-scaled") {
            archi_own::ds4_cvec::Ds4CvecFileSpec sp{};
            std::string perr;
            if (!archi_own::ds4_cvec::parse_cvec_scaled_arg(need("--control-vector-scaled"), sp, perr)) {
                std::fprintf(stderr, "%s\n", perr.c_str());
                return 2;
            }
            cfg.cvec_opts.files.push_back(std::move(sp));
        } else if (a == "--control-vector-layer-range") {
            cfg.cvec_opts.layer_start = std::atoi(need("--control-vector-layer-range").c_str());
            cfg.cvec_opts.layer_end = std::atoi(need("--control-vector-layer-range").c_str());
        } else if (a == "--cvec-mode") {
            const std::string m = need("--cvec-mode");
            cfg.cvec_opts.mode = (m == "add" || m == "1") ? 1 : 0;
        } else if (a == "--cvec-dir") {
            cfg.cvec_opts.dir = need("--cvec-dir");
        } else if (a == "--cvec-scale2") {
            cfg.cvec_opts.scale2 = (float) std::atof(need("--cvec-scale2").c_str());
            cfg.cvec_opts.scale2_set = true;
        } else if (a == "--cvec-tap-in") cvec_tap_in = need("--cvec-tap-in");
        else if (a == "--cvec-tap-out") cvec_tap_out = need("--cvec-tap-out");
        else if (a == "--tokens-file") tokens_file_path = need("--tokens-file");
        else if (a == "--max-new") cli_max_new = (uint32_t) (std::max)(1, std::atoi(need("--max-new").c_str()));
        else if (a == "--greedy") cli_greedy = true;
        else if (a == "--vram-reserve-mib") cfg.vram_reserve_gb = std::atof(need("--vram-reserve-mib").c_str()) / 1024.0;
        else if (a == "--prefill") cfg.prefill_chunk = (uint32_t) (std::max)(1, std::atoi(need("--prefill").c_str()));
        else if (a == "--batch" || a == "--mtp" || a == "--spec" || a == "--expert-cache" || a == "--pcie-frac") {
            (void) need(a.c_str());  // accepted for tools/calibrate_cvec.py CLI compatibility
        }
        else if (a == "--expert-profile") cfg.expert_profile_path = need("--expert-profile");
        else if (a == "--dense-bin") cfg.dense_bin_path = need("--dense-bin");
        else if (a == "--dense-index") cfg.dense_index_path = need("--dense-index");
        else if (a == "--dump-dspark-calib") cfg.dump_dspark_calib_path = need("--dump-dspark-calib");
        else if (a == "--expert-profile-save") expert_profile_save = need("--expert-profile-save");
        else if (a == "--dump-router-stats") dump_router_stats_path = need("--dump-router-stats");
        else if (a == "--dspark-gguf" || a == "--dspark" || a == "--dspark-model") cfg.dspark_gguf_path = need(a.c_str());
        else if (a == "--dspark-draft-max") cfg.dspark_draft_max = (uint32_t) std::atoi(need("--dspark-draft-max").c_str());
        else if (a == "--dspark-p-min") cfg.dspark_p_min = (float) std::atof(need("--dspark-p-min").c_str());
        else if (a == "--dspark-p-min-decay") cfg.dspark_p_min_decay = (float) std::atof(need("--dspark-p-min-decay").c_str());
        else if (a == "--dspark-draft-temp-scale") {
            const std::string v = need("--dspark-draft-temp-scale");
            if (!archi_own::ds4_tree::parse_dspark_draft_temp_scale(
                    v, cfg.dspark_draft_temp_scale_auto, cfg.dspark_draft_temp_scale)) {
                std::fprintf(stderr, "Invalid --dspark-draft-temp-scale '%s' (expected auto or positive float)\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--dspark-tree-mode") cfg.dspark_tree_mode = archi_own::ds4_tree::parse_tree_mode(need("--dspark-tree-mode"));
        else if (a == "--dspark-tree-gear-policy") cfg.dspark_tree_gear_policy = archi_own::ds4_tree::parse_tree_gear_policy(need("--dspark-tree-gear-policy"));
        else if (a == "--dspark-tree-conf-hi") cfg.dspark_tree_thr.conf_linear_hi = (float) std::atof(need("--dspark-tree-conf-hi").c_str());
        else if (a == "--dspark-tree-conf-d1") cfg.dspark_tree_thr.conf_depth1_hi = (float) std::atof(need("--dspark-tree-conf-d1").c_str());
        else if (a == "--dspark-tree-conf-lo") cfg.dspark_tree_thr.conf_branch_lo = (float) std::atof(need("--dspark-tree-conf-lo").c_str());
        else if (a == "--dspark-tree-top2-trig") cfg.dspark_tree_thr.top2_trigger_prob = (float) std::atof(need("--dspark-tree-top2-trig").c_str());
        else if (a == "--dspark-tree-branch-min") cfg.dspark_tree_thr.p_branch_min = (float) std::atof(need("--dspark-tree-branch-min").c_str());
        else if (a == "--dspark-tree-extend-min") cfg.dspark_tree_thr.p_extend_min = (float) std::atof(need("--dspark-tree-extend-min").c_str());
        else if (a == "--no-dspark") force_no_dspark = true;
        else if (a == "--image-token-id") image_token_id = std::atoi(need("--image-token-id").c_str());
        else if (a == "--l1-slots") cfg.l1_slots = std::atoi(need("--l1-slots").c_str());
        else if (a == "--l2-gb") {
            const std::string v = need("--l2-gb");
            cfg.l2_budget_gb = (v == "auto" || v == "AUTO") ? 47.0 : std::atof(v.c_str());
        }
        else if (a == "--l2-pinned-gb") {
            const std::string v = need("--l2-pinned-gb");
            cfg.l2_pinned_budget_gb = (v == "auto" || v == "AUTO") ? -1.0 : std::atof(v.c_str());
        }
        else if (a == "--no-dual-queue-dma") cfg.enable_dual_queue_dma = false;
        else if (a == "--dual-queue-dma") cfg.enable_dual_queue_dma = (std::atoi(need("--dual-queue-dma").c_str()) != 0);
        else if (a == "--no-l1-dynamic-promote") cfg.enable_l1_dynamic_promote = false;
        else if (a == "--l1-dynamic-promote") {
            if (i + 1 < argc && (std::string(argv[i + 1]) == "0" || std::string(argv[i + 1]) == "1")) {
                cfg.enable_l1_dynamic_promote = (std::atoi(argv[++i]) != 0);
            } else {
                cfg.enable_l1_dynamic_promote = true;
            }
        }
        else if (a == "--l1-promote-hits") cfg.l1_promote_hits = (uint32_t) (std::max)(1, std::atoi(need("--l1-promote-hits").c_str()));
        else if (a == "--l1-promote-l3") cfg.l1_promote_from_l3 = (std::atoi(need("--l1-promote-l3").c_str()) != 0);
        else if (a == "--l1-promote-margin") cfg.l1_promote_margin = (uint32_t) (std::max)(0, std::atoi(need("--l1-promote-margin").c_str()));
        else if (a == "--l1-max-promotes-round") cfg.l1_max_promotes_per_round = (uint32_t) (std::max)(0, std::atoi(need("--l1-max-promotes-round").c_str()));
        else if (a == "--l1-max-promotes-layer") cfg.l1_max_promotes_per_layer = (uint32_t) (std::max)(0, std::atoi(need("--l1-max-promotes-layer").c_str()));
        else if (a == "--l1-promote-cooldown") cfg.l1_promote_cooldown_rounds = (uint32_t) (std::max)(0, std::atoi(need("--l1-promote-cooldown").c_str()));
        else if (a == "--expert-used") cfg.expert_used_override = (uint32_t) (std::max)(0, std::atoi(need("--expert-used").c_str()));
        else if (a == "--expert-cum-mass") cfg.expert_cum_mass = (float) std::atof(need("--expert-cum-mass").c_str());
        else if (a == "--expert-adapt-start-layer") cfg.expert_adapt_start_layer = (uint32_t) (std::max)(0, std::atoi(need("--expert-adapt-start-layer").c_str()));
        else if (a == "--expert-min-used") cfg.expert_min_used = (uint32_t) (std::max)(1, std::atoi(need("--expert-min-used").c_str()));
        else if (a == "--no-turn-checkpoint") cfg.enable_turn_checkpoint = false;
        else if (a == "--turn-checkpoint") cfg.enable_turn_checkpoint = (std::atoi(need("--turn-checkpoint").c_str()) != 0);
        else if (a == "--bench-temp") bench_temp = (float) std::atof(need("--bench-temp").c_str());
        else if (a == "--bench-top-p") bench_top_p = (float) std::atof(need("--bench-top-p").c_str());
        else if (a == "--bench-top-k") bench_top_k = std::atoi(need("--bench-top-k").c_str());
        else if (a == "--bench-seed") bench_seed = (uint64_t) std::strtoull(need("--bench-seed").c_str(), nullptr, 10);
        else if (a == "--verify-mxfp8-bin") verify_mxfp8_bin = need("--verify-mxfp8-bin");
        else if (a == "--verify-mxfp8-out") verify_mxfp8_out = need("--verify-mxfp8-out");
        else if (a == "--vram-reserve-gb") cfg.vram_reserve_gb = std::atof(need("--vram-reserve-gb").c_str());
        else if (a == "--engram-lru-mb") cfg.engram_lru_mb = (uint64_t) std::strtoull(need("--engram-lru-mb").c_str(), nullptr, 10);
        else if (a == "--max-ctx" || a == "--max-context") cfg.max_ctx = (uint32_t) std::atoi(need(a.c_str()).c_str());
        else if (a == "--prefill-chunk") cfg.prefill_chunk = (uint32_t) std::atoi(need("--prefill-chunk").c_str());
        else if (a == "--threads") cfg.cpu_threads = std::atoi(need("--threads").c_str());
        else if (a == "--cpu-single-ccd") cfg.cpu_single_ccd = (std::atoi(need("--cpu-single-ccd").c_str()) != 0);
        else if (a == "--dspark-graph") cfg.enable_dspark_graph = (std::atoi(need("--dspark-graph").c_str()) != 0);
        else if (a == "--ds4-graph") cfg.enable_ds4_graph = (std::atoi(need("--ds4-graph").c_str()) != 0);
        else if (a == "--ds4-doorbell") cfg.enable_ds4_doorbell = (std::atoi(need("--ds4-doorbell").c_str()) != 0);
        else if (a == "--ds4-xmx") cfg.enable_ds4_xmx = (std::atoi(need("--ds4-xmx").c_str()) != 0);
        else if (a == "--dspark-xmx") cfg.enable_dspark_xmx = (std::atoi(need("--dspark-xmx").c_str()) != 0);
        else if (a == "--ds4-moe-opt") cfg.enable_ds4_moe_opt = (std::atoi(need("--ds4-moe-opt").c_str()) != 0);
        else if (a == "--ds4-dense-opt") cfg.enable_ds4_dense_opt = (std::atoi(need("--ds4-dense-opt").c_str()) != 0);
        else if (a == "--ds4-verify-dp4a") cfg.enable_ds4_verify_dp4a = (std::atoi(need("--ds4-verify-dp4a").c_str()) != 0);
        else if (a == "--ds4-lmhead-fp32") cfg.ds4_lmhead_fp32 = (std::atoi(need("--ds4-lmhead-fp32").c_str()) != 0);
        else if (a == "--ds4-verify-fp32-sg16") cfg.ds4_verify_fp32_sg16 = (std::atoi(need("--ds4-verify-fp32-sg16").c_str()) != 0);
        else if (a == "--ds4-verify-fp32-r2") cfg.ds4_verify_fp32_r2 = (std::atoi(need("--ds4-verify-fp32-r2").c_str()) != 0);
        else if (a == "--gear1-minitree") cfg.enable_gear1_minitree = (std::atoi(need("--gear1-minitree").c_str()) != 0);
        else if (a == "--dspark-experts-tier") cfg.dspark_experts_tier = archi_own::ds4_dspark::parse_dspark_experts_tier(need("--dspark-experts-tier"));
        else if (a == "--dspark-host-staging") cfg.dspark_host_staging = (std::atoi(need("--dspark-host-staging").c_str()) != 0);
        else if (a == "--max-think-tokens") cfg.max_think_tokens = (int32_t) (std::max)(0, std::atoi(need("--max-think-tokens").c_str()));
        else if (a == "--max-think-frac") cfg.max_think_frac = (float) std::atof(need("--max-think-frac").c_str());
        else if (a == "--think-start-id") cfg.think_start_id = (int32_t) std::atoi(need("--think-start-id").c_str());
        else if (a == "--think-end-id") cfg.think_end_id = (int32_t) std::atoi(need("--think-end-id").c_str());
        else if (a == "--think-close-ids") archi_ds4::parse_csv_int32_list(need("--think-close-ids"), cfg.think_close_ids);
        else if (a == "--ds4-fastload") cfg.enable_ds4_fastload = (std::atoi(need("--ds4-fastload").c_str()) != 0);
        else if (a == "--profile-stages") cfg.enable_profile_stages = (std::atoi(need("--profile-stages").c_str()) != 0);
        else if (a == "--pcie-split") cfg.enable_pcie_split = (std::atoi(need("--pcie-split").c_str()) != 0);
        else if (a == "--no-pcie-split") cfg.enable_pcie_split = false;
        else if (a == "--l2-gpu-ratio" || a == "--l2-gpu-split") cfg.l2_gpu_split_ratio = std::atof(need(a.c_str()).c_str());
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
            std::printf("architec-ds4-1.20.0 (ArcHitecture-X 3-Tier Serve+VL+DSpark+ZVS+HybridTree+FastLoad+CVec5120d+XT11)\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (selftest) return run_sycl_selftest();

    if (!verify_mxfp8_bin.empty()) {
        // Standalone GPU MXFP8 Engram reader + EngramDequantMXFP8Kernel verification against Python reference.
        archi_own::ds4_io::Ds4EngramConfig ecfg{};
        ecfg.format = archi_own::ds4_io::Ds4EngramFormat::Auto;
        ecfg.lru_cache_max_bytes = 16ull << 20;
        archi_own::ds4_io::Ds4EngramReader reader;
        std::string merr;
        if (!reader.open(verify_mxfp8_bin, ecfg, merr)) {
            std::fprintf(stderr, "[verify-mxfp8] ERROR open: %s\n", merr.c_str());
            return 1;
        }
        if (!reader.is_mxfp8()) {
            std::fprintf(stderr, "[verify-mxfp8] ERROR: file not detected as MXFP8\n");
            return 1;
        }
        const uint32_t n_rows = (uint32_t) (std::min<uint64_t>)(reader.config().n_rows, 256ull);
        const uint32_t stride = reader.gpu_slot_stride();
        std::vector<uint32_t> rids(n_rows);
        for (uint32_t i = 0; i < n_rows; ++i) rids[i] = i;
        std::vector<uint8_t> h_raw((size_t) n_rows * stride, 0u);
        if (!reader.fetch_rows_sync(rids.data(), n_rows, h_raw.data(), nullptr, 30000, stride)) {
            std::fprintf(stderr, "[verify-mxfp8] ERROR fetch_rows_sync failed\n");
            return 1;
        }
        auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
        sycl::queue q(dev, sycl::property::queue::in_order{});
        uint8_t* d_raw = sycl::malloc_device<uint8_t>(h_raw.size(), q);
        float* d_out = sycl::malloc_device<float>((size_t) n_rows * 256u, q);
        q.memcpy(d_raw, h_raw.data(), h_raw.size());
        archi_own::ds4_sycl::launch_engram_dequant_mxfp8(q, d_raw, d_out, n_rows, stride);
        std::vector<float> h_out((size_t) n_rows * 256u, 0.0f);
        q.memcpy(h_out.data(), d_out, h_out.size() * sizeof(float)).wait();
        sycl::free(d_raw, q);
        sycl::free(d_out, q);
        if (!verify_mxfp8_out.empty()) {
            std::ofstream ofs(verify_mxfp8_out, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(h_out.data()), (std::streamsize) (h_out.size() * sizeof(float)));
        }
        std::printf("[verify-mxfp8] OK rows=%u stride=%u\n", n_rows, stride);
        return 0;
    }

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

    if (serve_mode) {
        const bool use_dspark = eng.has_dspark() && !force_no_dspark;
        return run_ds4_serve_loop(eng, use_dspark, image_token_id, dump_router_stats_path);
    }

    if (!cvec_tap_in.empty() || !cvec_tap_out.empty()) {
        if (cvec_tap_in.empty() || cvec_tap_out.empty()) {
            std::fprintf(stderr, "architec cvec-tap: --cvec-tap-in and --cvec-tap-out must both be set\n");
            return 2;
        }
        if (!eng.run_cvec_tap_batch(cvec_tap_in, cvec_tap_out, err)) {
            std::fprintf(stderr, "architec cvec-tap: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    if (!tokens_file_path.empty()) {
        (void) cli_greedy;
        std::ifstream tf(tokens_file_path);
        if (!tf) {
            std::fprintf(stderr, "[architec-ds4] ERROR cannot open tokens-file: %s\n", tokens_file_path.c_str());
            return 1;
        }
        std::string body((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        std::vector<int32_t> ptoks;
        if (!archi_own::serve_proto::parse_token_ids(body, ptoks, err)) {
            std::fprintf(stderr, "[architec-ds4] ERROR tokens-file parse: %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> gen;
        if (!eng.run_tokens_generate(ptoks, cli_max_new, gen, err)) {
            std::fprintf(stderr, "[architec-ds4] ERROR tokens-file generate: %s\n", err.c_str());
            return 1;
        }
        std::printf("output  :");
        for (int32_t tid : gen) std::printf(" %d", tid);
        std::printf("\n");
        std::fflush(stdout);
        return 0;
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
        if (!dump_router_stats_path.empty()) {
            if (!eng.save_router_stats_json(dump_router_stats_path, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR dump_router_stats: %s\n", err.c_str());
                return 1;
            }
        }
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
        if (!dump_router_stats_path.empty()) {
            if (!eng.save_router_stats_json(dump_router_stats_path, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR dump_router_stats: %s\n", err.c_str());
                return 1;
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
            if (bench_temp > 0.0f) {
                // Phase XT-1: Stochastic temperature > 0 benchmark via run_serve_generation (lossless DSpark Rejection Sampling).
                archi_own::lang_guard::BiasGroupRegistry empty_reg;
                archi_ds4::Ds4ServeSampling sp{};
                sp.base.temperature = bench_temp;
                sp.base.top_p = bench_top_p;
                sp.base.top_k = bench_top_k;
                sp.base.seed = bench_seed;
                archi_ds4::Ds4TokenSampler sampler;
                std::string serr;
                sampler.prepare(eng.hparams().vocab_size, sp, empty_reg, serr);
                const std::vector<int32_t> no_eos;
                std::atomic<bool> no_stop{false};
                archi_ds4::Ds4Engine::ServeGenResult sres;
                eng.clear_turn_checkpoints();
                const bool prev_cp = eng.turn_checkpoint_enabled();
                eng.set_turn_checkpoint(false);
                if (!eng.run_serve_generation(
                        toks, nullptr, image_token_id, bench_steps, use_dspark, no_eos, no_stop, sampler,
                        [](int64_t, int64_t, double) {},
                        [&](int32_t tok) { br.generated_tokens.push_back(tok); },
                        sres, err)) {
                    eng.set_turn_checkpoint(prev_cp);
                    std::fprintf(stderr, "[architec-ds4] ERROR bench_decode(temp=%.2f): %s\n", bench_temp, err.c_str());
                    return 1;
                }
                eng.set_turn_checkpoint(prev_cp);
                br.prompt_tokens = (uint32_t) sres.prompt_tokens;
                br.decode_steps = (uint32_t) sres.generated;
                br.dspark_enabled = use_dspark && eng.has_dspark();
                br.dspark_draft_max = br.dspark_enabled ? cfg.dspark_draft_max : 0u;
                br.dspark_p_min = br.dspark_enabled ? cfg.dspark_p_min : 0.0f;
                br.dspark_p_min_decay = br.dspark_enabled ? cfg.dspark_p_min_decay : 1.0f;
                br.dspark_draft_temp_scale =
                    br.dspark_enabled
                        ? archi_own::ds4_tree::resolve_dspark_draft_temp_scale(
                              bench_temp, cfg.dspark_draft_temp_scale_auto, cfg.dspark_draft_temp_scale)
                        : 1.0f;
                br.dspark_tree_mode = archi_own::ds4_tree::tree_mode_name(cfg.dspark_tree_mode);
                br.tree_t0_rounds = sres.tree_t0_rounds;
                br.tree_t1_rounds = sres.tree_t1_rounds;
                br.tree_t2_rounds = sres.tree_t2_rounds;
                br.tree_second_branch_rescues = sres.tree_second_branch_rescues;
                br.tree_total_nodes = sres.tree_total_nodes;
                br.prefill_ms = sres.prompt_ms;
                br.prefill_tok_s = (sres.prompt_ms > 0.0) ? ((double) sres.prompt_tokens * 1000.0 / sres.prompt_ms) : 0.0;
                const uint32_t timed_s = (sres.generated > 1) ? (uint32_t) (sres.generated - 1) : 1u;
                br.decode_ms = sres.decode_ms;
                br.decode_tok_s = (sres.decode_ms > 0.0) ? ((double) timed_s * 1000.0 / sres.decode_ms) : 0.0;
                br.decode_ms_per_tok = (sres.decode_ms > 0.0) ? (sres.decode_ms / (double) timed_s) : 0.0;
                br.l1_hits = (uint64_t) sres.l1_hits;
                br.l2_hits = (uint64_t) sres.l2_hits;
                br.l3_hits = (uint64_t) sres.l3_hits;
                br.dspark_drafted = (uint64_t) sres.drafts_offered;
                br.dspark_accepted = (uint64_t) sres.drafts_accepted;
                br.dspark_rounds = sres.dspark_rounds;
                br.dspark_draft_ms = sres.dspark_draft_ms;
                br.dspark_verify_ms = sres.dspark_verify_ms;
                br.dspark_inject_ms = sres.dspark_inject_ms;
                br.dspark_mean_tok_per_round = (sres.dspark_rounds > 0u)
                                                   ? ((double) timed_s / (double) sres.dspark_rounds)
                                                   : 1.0;
                br.dspark_accept_rate = (sres.drafts_offered > 0)
                                            ? ((double) sres.drafts_accepted / (double) sres.drafts_offered)
                                            : 0.0;
                br.prof_engram_ms = sres.prof_engram_ms;
                br.prof_gpu_layer_ms = sres.prof_gpu_layer_ms;
                br.prof_l1_submit_ms = sres.prof_l1_submit_ms;
                br.prof_l2_gpu_ms = sres.prof_l2_gpu_ms;
                br.prof_l2_cpu_ms = sres.prof_l2_cpu_ms;
                br.prof_l3_nvme_wait_ms = sres.prof_l3_nvme_wait_ms;
                br.prof_l3_submit_ms = sres.prof_l3_submit_ms;
                br.prof_lm_head_ms = sres.prof_lm_head_ms;
                br.dma_h2d_banks = sres.dma_h2d_banks;
                br.dma_h2d_bytes = sres.dma_h2d_bytes;
                br.dma_h2d_overlapped_banks = sres.dma_h2d_overlapped_banks;
                br.dma_h2d_wait_ms = sres.dma_h2d_wait_ms;
                br.dma_h2d_overlap_pct = (sres.dma_h2d_banks > 0u)
                                             ? (100.0 * (double) sres.dma_h2d_overlapped_banks / (double) sres.dma_h2d_banks)
                                             : 0.0;
                br.first_128_steps = sres.first_128_steps;
                br.first_128_tok_s = sres.first_128_tok_s;
                br.first_128_l1_pct = sres.first_128_l1_pct;
                br.steady_tail_steps = sres.steady_tail_steps;
                br.steady_tail_tok_s = sres.steady_tail_tok_s;
                br.steady_tail_l1_pct = sres.steady_tail_l1_pct;
                br.dual_queue_dma = eng.dual_queue_dma_enabled();
                br.dspark_graph_active = eng.dspark_graph_active();
                br.ds4_graph_active = eng.ds4_graph_active();
                br.doorbell_active = eng.doorbell_active();
                br.trunk_graph_count = eng.trunk_graph_count();
                br.cpu_single_ccd = eng.cpu_single_ccd_active();
                br.l1_promotions = sres.l1_promotions;
                br.dspark_vram_gib = (double) eng.dspark_vram_bytes() / (1024.0 * 1024.0 * 1024.0);
                br.l1_vram_gib = (double) eng.l1_vram_bytes() / (1024.0 * 1024.0 * 1024.0);
                br.l2_ram_gib = (double) eng.arena().stats().l2_committed_bytes / (1024.0 * 1024.0 * 1024.0);
            } else {
                if (!eng.run_bench_decode(toks, bench_steps, br, err, use_dspark)) {
                    std::fprintf(stderr, "[architec-ds4] ERROR bench_decode: %s\n", err.c_str());
                    return 1;
                }
            }
            const double rnds = (br.dspark_rounds > 0u) ? (double) br.dspark_rounds : 1.0;
            std::printf("[BENCH-DECODE %s temp=%.2f] prompt=%u prefill=%.1fms (%.1f tok/s) decode=%u steps=%.1fms "
                        "(%.2f tok/s, %.2f ms/tok) hits(L1=%llu,L2=%llu,L3=%llu,prom=%llu) "
                        "dspark(rounds=%llu,acc=%llu/%llu=%.3f,mean_tok=%.2f,draft=%.1fms,ver=%.1fms,inj=%.1fms) "
                        "dma(dualq=%d,banks=%llu,ovl=%llu=%.1f%%,wait=%.1fms,MiB=%.1f) "
                        "prof_ms/rnd(eng=%.1f,gpu_lay=%.1f,l1sub=%.1f,l2gpu=%.1f,l2cpu=%.1f,l3nvme=%.1f,l3sub=%.1f,lm=%.1f) "
                        "WS=%.2f->%.2f GiB (bloat=%.3f GiB, priv_delta=%.1f MiB)",
                        br.dspark_enabled ? "DSPARK-ON" : "DSPARK-OFF", bench_temp,
                        br.prompt_tokens, br.prefill_ms, br.prefill_tok_s, br.decode_steps, br.decode_ms,
                        br.decode_tok_s, br.decode_ms_per_tok,
                        (unsigned long long) br.l1_hits, (unsigned long long) br.l2_hits, (unsigned long long) br.l3_hits,
                        (unsigned long long) br.l1_promotions,
                        (unsigned long long) br.dspark_rounds, (unsigned long long) br.dspark_accepted,
                        (unsigned long long) br.dspark_drafted, br.dspark_accept_rate, br.dspark_mean_tok_per_round,
                        br.dspark_draft_ms, br.dspark_verify_ms, br.dspark_inject_ms,
                        br.dual_queue_dma ? 1 : 0, (unsigned long long) br.dma_h2d_banks,
                        (unsigned long long) br.dma_h2d_overlapped_banks, br.dma_h2d_overlap_pct,
                        br.dma_h2d_wait_ms, (double) br.dma_h2d_bytes / (1024.0 * 1024.0),
                        br.prof_engram_ms / rnds, br.prof_gpu_layer_ms / rnds, br.prof_l1_submit_ms / rnds,
                        br.prof_l2_gpu_ms / rnds, br.prof_l2_cpu_ms / rnds, br.prof_l3_nvme_wait_ms / rnds,
                        br.prof_l3_submit_ms / rnds, br.prof_lm_head_ms / rnds,
                        br.ws_start_gib, br.ws_end_gib, br.ws_bloat_gib, br.pagefile_delta_mib);
            if (br.steady_tail_steps > 0u) {
                std::printf(" long(f128=%.2f tok/s L1=%.1f%%, tail%u=%.2f tok/s L1=%.1f%%)",
                            br.first_128_tok_s, br.first_128_l1_pct, br.steady_tail_steps,
                            br.steady_tail_tok_s, br.steady_tail_l1_pct);
            }
            std::printf("\n");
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
        if (!dump_router_stats_path.empty()) {
            if (!eng.save_router_stats_json(dump_router_stats_path, err)) {
                std::fprintf(stderr, "[architec-ds4] ERROR dump_router_stats: %s\n", err.c_str());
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
