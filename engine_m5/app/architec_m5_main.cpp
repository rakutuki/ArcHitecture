// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_m5/app/architec_m5_main.cpp - Standalone CLI & `--serve` engine `architec-m5.exe` for
// Mistral 5 Nano (NemoChonk-95B-A7B-Preview, BF16-MXFP4 2-shard GGUF).
//
// Modes:
//   * --selftest                          : Quick SYCL kernel smoke test (Wide Residual, GDP, DSA FP8, MoE, CVec)
//   * --serve                             : Line-protocol IPC compatible with own/serve/engine_ipc.py
//   * --cvec-tap-in <acvi> --cvec-tap-out <acvt> : Offline 3-stream-averaged residual tap for ControlVector calibration
//   * --bench-decode <tok_file>           : Prefill + Decode throughput benchmark with JSON output
//   * --lang-guard off                    : Accepted and harmlessly ignored (Language Guard is NOT supported on M5)
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../core/m5_engine.hpp"
#include "runtime/serve_protocol_b70.hpp"

namespace {

static constexpr const char* kArchitecM5Version = "architec-m5-1.17.0";

int run_eviction_guard_selftest() {
    using namespace archi_own::eviction_guard_b70;
    struct FakeOs {
        uint64_t now = 1000u;
        uint64_t proc_ws = 4ull << 30;
        uint64_t avail_phys = 32ull << 30;
        uint64_t avail_pf = 48ull << 30;
        uint64_t ws_trims = 0u;
        bool terminated = false;
        uint32_t exit_code = 0u;
    } fake{};

    EvictionGuardConfig cfg{};
    cfg.enabled = true;
    cfg.deadman_ms = 5000u;
    GuardOsOps ops{};
    ops.ctx = &fake;
    ops.now_ms = [](void* c) -> uint64_t { return static_cast<FakeOs*>(c)->now; };
    ops.sample_mem = [](void* c) -> MemSnapshot {
        const auto* f = static_cast<FakeOs*>(c);
        return MemSnapshot{f->proc_ws, f->avail_phys, f->avail_pf, true};
    };
    ops.trim_working_set = [](void* c) -> bool {
        auto* f = static_cast<FakeOs*>(c);
        ++f->ws_trims;
        f->avail_phys += (2048ull << 20);
        return true;
    };
    ops.terminate = [](void* c, uint32_t code) {
        auto* f = static_cast<FakeOs*>(c);
        f->terminated = true;
        f->exit_code = code;
    };

    EvictionGuard guard(cfg, ops);
    guard.arm(false);
    // 1. Stage 1 soft pressure (< 2.5 GiB avail_phys) -> clean WorkingSet trim fires without terminating
    fake.now = 2500u;
    fake.avail_phys = 1800ull << 20;
    if (guard.evaluate_once() != TriggerReason::None || fake.ws_trims == 0u || fake.terminated) {
        std::fprintf(stderr, "[m5-evict-selftest] FAIL Stage 1 WS trim check (trims=%llu term=%d)\n",
                     (unsigned long long) fake.ws_trims, fake.terminated ? 1 : 0);
        return 1;
    }
    // 2. Keepalive within deadman window -> no trigger
    guard.mark_gpu_activity();
    fake.now = 6000u;
    if (guard.evaluate_once() != TriggerReason::None) {
        std::fprintf(stderr, "[m5-evict-selftest] FAIL premature trigger at 3.5s\n");
        return 1;
    }
    // 3. Deadman expiry (> 5.0s idle) -> DeadmanTimeout (0xE000004D)
    fake.now = 7700u;
    const auto r = guard.evaluate_once();
    if (r != TriggerReason::DeadmanTimeout) {
        std::fprintf(stderr, "[m5-evict-selftest] FAIL expected DeadmanTimeout, got %d\n", (int) r);
        return 1;
    }
    guard.disarm_and_stop();
    std::fprintf(stderr, "[m5-evict-selftest] [PASS] EvictionGuard Stage-1 WS trim (%llu) + 5s dead-man (0x%08X)\n",
                 (unsigned long long) fake.ws_trims, cfg.exit_code);
    return 0;
}

bool load_int_list(const std::string& path, std::vector<int32_t>& out, std::string& err) {
    std::ifstream f(path);
    if (!f) { err = "cannot open token file: " + path; return false; }
    out.clear();
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& ch : content) {
        if (ch == ',' || ch == '[' || ch == ']') ch = ' ';
    }
    std::istringstream iss(content);
    int64_t v = 0;
    while (iss >> v) out.push_back((int32_t) v);
    if (out.empty()) { err = "empty token file: " + path; return false; }
    return true;
}

int run_m5_selftest() {
    using namespace archi_own::m5_sycl;
    using namespace archi_own::m5_cvec;
    if (run_eviction_guard_selftest() != 0) return 1;
    try {
        auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
        sycl::queue q(dev, sycl::property::queue::in_order{});
        std::fprintf(stderr, "[m5-selftest] device=%s\n", dev.get_info<sycl::info::device::name>().c_str());

        // 1. Wide Residual 3-stream HC read+RMSNorm & HC write parity
        {
            const uint32_t T = 3u, D = 128u;
            std::vector<float> emb(T * D), hc_r = {0.35f, 0.45f, 0.20f}, norm_w(D, 1.1f);
            std::vector<float> hc_mix = {0.95f, 0.0f, 0.0f, 0.0f, 0.92f, 0.0f, 0.0f, 0.0f, 0.97f};
            std::vector<float> hc_w = {1.1f, 0.9f, 1.2f}, upd(T * D);
            for (size_t i = 0; i < emb.size(); ++i) emb[i] = std::sin((float) i * 0.17f);
            for (size_t i = 0; i < upd.size(); ++i) upd[i] = std::cos((float) i * 0.13f) * 0.5f;

            std::vector<float> s_cpu(T * 3 * D), r_cpu(T * D);
            m5_init_streams_cpu(emb.data(), s_cpu.data(), T, D);
            m5_hc_read_rmsnorm_cpu(s_cpu.data(), hc_r.data(), norm_w.data(), r_cpu.data(), T, D, 1e-5f);
            m5_hc_write_cpu(s_cpu.data(), hc_mix.data(), hc_w.data(), upd.data(), T, D);

            float *d_emb = sycl::malloc_device<float>(T * D, q);
            float *d_str = sycl::malloc_device<float>(T * 3 * D, q);
            float *d_hr = sycl::malloc_device<float>(3, q);
            float *d_nw = sycl::malloc_device<float>(D, q);
            float *d_out = sycl::malloc_device<float>(T * D, q);
            float *d_hm = sycl::malloc_device<float>(9, q);
            float *d_hw = sycl::malloc_device<float>(3, q);
            float *d_up = sycl::malloc_device<float>(T * D, q);
            q.memcpy(d_emb, emb.data(), T * D * sizeof(float));
            q.memcpy(d_hr, hc_r.data(), 3 * sizeof(float));
            q.memcpy(d_nw, norm_w.data(), D * sizeof(float));
            q.memcpy(d_hm, hc_mix.data(), 9 * sizeof(float));
            q.memcpy(d_hw, hc_w.data(), 3 * sizeof(float));
            q.memcpy(d_up, upd.data(), T * D * sizeof(float));

            launch_m5_init_streams(q, d_emb, d_str, T, D);
            launch_m5_hc_read_rmsnorm(q, d_str, d_hr, d_nw, d_out, T, D, 1e-5f);
            launch_m5_hc_write(q, d_str, d_hm, d_hw, d_up, T, D);

            std::vector<float> r_gpu(T * D), s_gpu(T * 3 * D);
            q.memcpy(r_gpu.data(), d_out, r_gpu.size() * sizeof(float));
            q.memcpy(s_gpu.data(), d_str, s_gpu.size() * sizeof(float)).wait();
            sycl::free(d_emb, q); sycl::free(d_str, q); sycl::free(d_hr, q); sycl::free(d_nw, q);
            sycl::free(d_out, q); sycl::free(d_hm, q); sycl::free(d_hw, q); sycl::free(d_up, q);

            float max_err = 0.0f;
            for (size_t i = 0; i < r_cpu.size(); ++i) max_err = std::max(max_err, std::fabs(r_cpu[i] - r_gpu[i]));
            for (size_t i = 0; i < s_cpu.size(); ++i) max_err = std::max(max_err, std::fabs(s_cpu[i] - s_gpu[i]));
            if (max_err > 1e-5f) {
                std::fprintf(stderr, "[m5-selftest] FAIL Wide Residual max_err=%.3e\n", max_err);
                return 1;
            }
            std::fprintf(stderr, "[m5-selftest] [PASS] Wide Residual 3-stream (max_err=%.2e)\n", max_err);
        }

        // 2. GDP 3-Householder recurrence parity
        {
            const uint32_t T = 3u, H = 4u, D_qk = 32u, D_v = 16u, R = 3u;
            const uint32_t C = H * (D_qk + R * (D_qk + D_v));
            std::vector<float> mixed(T * C), g(T * H), beta(T * H * R);
            for (size_t i = 0; i < mixed.size(); ++i) mixed[i] = std::sin((float) i * 0.07f);
            for (size_t i = 0; i < g.size(); ++i) g[i] = -0.1f - 0.05f * (float) (i % 4u);
            for (size_t i = 0; i < beta.size(); ++i) beta[i] = 0.2f + 0.1f * (float) (i % 5u);

            std::vector<float> s_cpu(H * D_qk * D_v, 0.0f), o_cpu(T * H * D_v, 0.0f);
            m5_gdp_3step_recurrence_cpu(mixed.data(), g.data(), beta.data(), s_cpu.data(), o_cpu.data(), T, H, D_qk, D_v, R);

            float *d_m = sycl::malloc_device<float>(mixed.size(), q);
            float *d_g = sycl::malloc_device<float>(g.size(), q);
            float *d_b = sycl::malloc_device<float>(beta.size(), q);
            float *d_s = sycl::malloc_device<float>(s_cpu.size(), q);
            float *d_o = sycl::malloc_device<float>(o_cpu.size(), q);
            q.memcpy(d_m, mixed.data(), mixed.size() * sizeof(float));
            q.memcpy(d_g, g.data(), g.size() * sizeof(float));
            q.memcpy(d_b, beta.data(), beta.size() * sizeof(float));
            q.memset(d_s, 0, s_cpu.size() * sizeof(float));
            launch_m5_gdp_3step_recurrence(q, d_m, d_g, d_b, d_s, d_o, T, H, D_qk, D_v, R);
            std::vector<float> o_gpu(o_cpu.size()), s_gpu(s_cpu.size());
            q.memcpy(o_gpu.data(), d_o, o_gpu.size() * sizeof(float));
            q.memcpy(s_gpu.data(), d_s, s_gpu.size() * sizeof(float)).wait();
            sycl::free(d_m, q); sycl::free(d_g, q); sycl::free(d_b, q); sycl::free(d_s, q); sycl::free(d_o, q);

            float max_err = 0.0f;
            for (size_t i = 0; i < o_cpu.size(); ++i) max_err = std::max(max_err, std::fabs(o_cpu[i] - o_gpu[i]));
            for (size_t i = 0; i < s_cpu.size(); ++i) max_err = std::max(max_err, std::fabs(s_cpu[i] - s_gpu[i]));
            if (max_err > 1e-5f) {
                std::fprintf(stderr, "[m5-selftest] FAIL GDP 3-step max_err=%.3e\n", max_err);
                return 1;
            }
            std::fprintf(stderr, "[m5-selftest] [PASS] GDP 3-Householder recurrence (max_err=%.2e)\n", max_err);
        }

        // 3. ControlVector 3-stream per-stream Rank-2 parity
        {
            const uint32_t T = 2u, D = 128u;
            std::vector<float> H(T * 3 * D), u1(D), u2(D);
            double n1 = 0.0, n2 = 0.0;
            for (size_t i = 0; i < H.size(); ++i) H[i] = std::sin((float) i * 0.11f);
            for (uint32_t d = 0; d < D; ++d) {
                u1[d] = std::cos((float) d * 0.19f);
                u2[d] = std::sin((float) d * 0.23f);
                n1 += (double) u1[d] * u1[d];
            }
            n1 = std::sqrt(n1);
            for (uint32_t d = 0; d < D; ++d) u1[d] = (float) (u1[d] / n1);
            double dot12 = 0.0;
            for (uint32_t d = 0; d < D; ++d) dot12 += (double) u2[d] * u1[d];
            for (uint32_t d = 0; d < D; ++d) { u2[d] -= (float) (dot12 * u1[d]); n2 += (double) u2[d] * u2[d]; }
            n2 = std::sqrt(n2);
            for (uint32_t d = 0; d < D; ++d) u2[d] = (float) (u2[d] / n2);

            std::vector<float> H_cpu = H;
            apply_m5_cvec_cpu(H_cpu.data(), T, 3u, D, 0, u1.data(), 1.2f, 0.8f, u2.data(), 0.7f, 0.5f);

            M5CvecHostData hd{};
            hd.loaded = true; hd.mode = 0; hd.first_layer = 0; hd.last_layer = 0;
            hd.n_layers = 1u; hd.n_embd = D; hd.rank = 2; hd.scale2_ratio = 1.0f;
            hd.dir1 = u1; hd.s1 = {1.2f};
            hd.dir2 = u2; hd.s2 = {0.7f};
            M5CvecDeviceState st{};
            std::string err;
            if (!st.upload(q, hd, err)) { std::fprintf(stderr, "FAIL upload: %s\n", err.c_str()); return 1; }
            float* d_H = sycl::malloc_device<float>(H.size(), q);
            q.memcpy(d_H, H.data(), H.size() * sizeof(float));
            launch_m5_cvec_apply(q, d_H, 0u, T, 3u, D, st, 0.8f, 0.5f);
            std::vector<float> H_gpu(H.size());
            q.memcpy(H_gpu.data(), d_H, H.size() * sizeof(float)).wait();
            sycl::free(d_H, q);
            st.release(q);

            float max_err = 0.0f;
            for (size_t i = 0; i < H_cpu.size(); ++i) max_err = std::max(max_err, std::fabs(H_cpu[i] - H_gpu[i]));
            if (max_err > 1e-5f) {
                std::fprintf(stderr, "[m5-selftest] FAIL CVec Rank-2 max_err=%.3e\n", max_err);
                return 1;
            }
            std::fprintf(stderr, "[m5-selftest] [PASS] ControlVector 3-stream Rank-2 (max_err=%.2e)\n", max_err);
        }

        // 4. GPU Router Top-10 & L1/Cold dispatch exact parity vs CPU m5_router_topk_cpu
        {
            const uint32_t T = 4u, E = 512u, K = 10u;
            std::vector<float> logits(T * E), bias(E);
            std::vector<int32_t> slots(E, -1);
            for (size_t i = 0; i < logits.size(); ++i) logits[i] = std::sin((float) i * 0.37f) * 2.5f;
            for (uint32_t e = 0; e < E; ++e) {
                bias[e] = std::cos((float) e * 0.19f) * 0.15f;
                if ((e % 3u) != 0u) slots[e] = (int32_t) e;
            }
            // Inject deliberate tie on token 0
            logits[10] = logits[20] = 3.0f;
            bias[10] = bias[20] = 0.0f;

            std::vector<int32_t> cpu_ids(T * K), gpu_ids(T * K);
            std::vector<float> cpu_w(T * K), gpu_w(T * K);
            std::vector<M5L1Task> gpu_tasks(T * K);
            m5_router_topk_cpu(logits.data(), bias.data(), T, E, K, false, true, 3.16f, cpu_ids.data(), cpu_w.data());

            float* d_log = sycl::malloc_device<float>(logits.size(), q);
            float* d_b = sycl::malloc_device<float>(bias.size(), q);
            int32_t* d_sl = sycl::malloc_device<int32_t>(slots.size(), q);
            int32_t* d_oi = sycl::malloc_device<int32_t>(T * K, q);
            float* d_ow = sycl::malloc_device<float>(T * K, q);
            M5L1Task* d_ot = sycl::malloc_device<M5L1Task>(T * K, q);
            q.memcpy(d_log, logits.data(), logits.size() * sizeof(float));
            q.memcpy(d_b, bias.data(), bias.size() * sizeof(float));
            q.memcpy(d_sl, slots.data(), slots.size() * sizeof(int32_t));
            launch_m5_router_topk_dispatch(q, d_log, d_b, d_sl, d_oi, d_ow, d_ot, T, E, K, false, true, 3.16f);
            q.memcpy(gpu_ids.data(), d_oi, T * K * sizeof(int32_t));
            q.memcpy(gpu_w.data(), d_ow, T * K * sizeof(float));
            q.memcpy(gpu_tasks.data(), d_ot, T * K * sizeof(M5L1Task)).wait();
            sycl::free(d_log, q); sycl::free(d_b, q); sycl::free(d_sl, q);
            sycl::free(d_oi, q); sycl::free(d_ow, q); sycl::free(d_ot, q);

            float max_werr = 0.0f;
            for (size_t i = 0; i < T * K; ++i) {
                if (cpu_ids[i] != gpu_ids[i]) {
                    std::fprintf(stderr, "[m5-selftest] FAIL GPU Router Top-K id mismatch at %zu: cpu=%d gpu=%d\n",
                                 i, cpu_ids[i], gpu_ids[i]);
                    return 1;
                }
                max_werr = std::max(max_werr, std::fabs(cpu_w[i] - gpu_w[i]));
                const uint32_t exp_slot = (slots[(size_t) cpu_ids[i]] >= 0) ? (uint32_t) slots[(size_t) cpu_ids[i]] : kM5ColdSlotSentinel;
                if (gpu_tasks[i].l1_slot != exp_slot) {
                    std::fprintf(stderr, "[m5-selftest] FAIL GPU Router L1 slot mismatch at %zu\n", i);
                    return 1;
                }
            }
            if (max_werr > 1e-5f) {
                std::fprintf(stderr, "[m5-selftest] FAIL GPU Router Top-K max_werr=%.3e\n", max_werr);
                return 1;
            }
            std::fprintf(stderr, "[m5-selftest] [PASS] GPU Router Top-10 & L1 dispatch (max_werr=%.2e)\n", max_werr);
        }

        // 5. Pure-SYCL Xe2 XMX DPAS / SLM Tiled GEMM parity (T=2,4,6,15,16,33,64,256; BF16 & Per-Row FP8) + Grouped L1 MXFP4 XMX
        {
            const uint32_t Ts[] = {2u, 4u, 6u, 15u, 16u, 33u, 64u, 256u};
            const bool xmx_on = detail_m5_wr::m5_device_supports_bf16_xmx(dev);
            for (uint32_t T : Ts) {
                const uint32_t N = 192u, K = 256u;
                std::vector<float> X(T * K), Wf(N * K);
                std::vector<uint16_t> Wb(N * K);
                for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin((float) i * 0.13f);
                for (size_t i = 0; i < Wf.size(); ++i) {
                    Wf[i] = std::cos((float) i * 0.09f) * 0.5f;
                    Wb[i] = archi_own::m5_io::f32_to_bf16(Wf[i]);
                }
                std::vector<uint8_t> Wfp8(N * K);
                std::vector<float> Wsc(N);
                archi_own::m5_io::convert_weight_to_fp8_row_parallel(
                    reinterpret_cast<const uint8_t*>(Wb.data()), archi_own::m5_io::kGgmlTypeBf16,
                    N, K, Wfp8.data(), Wsc.data(), 4);

                std::vector<float> y_bf16_cpu(T * N), y_fp8_cpu(T * N);
                m5_linear_cpu(reinterpret_cast<const uint8_t*>(Wb.data()), archi_own::m5_io::kGgmlTypeBf16,
                              (size_t) K * 2u, X.data(), y_bf16_cpu.data(), T, N, K, K, N, false);
                m5_linear_fp8_row_cpu(Wfp8.data(), Wsc.data(), X.data(), y_fp8_cpu.data(), T, N, K, K, N, false);

                float* d_x = sycl::malloc_device<float>(X.size(), q);
                uint16_t* d_wb = sycl::malloc_device<uint16_t>(Wb.size(), q);
                uint8_t* d_w8 = sycl::malloc_device<uint8_t>(Wfp8.size(), q);
                float* d_sc = sycl::malloc_device<float>(Wsc.size(), q);
                float* d_y = sycl::malloc_device<float>(T * N, q);
                q.memcpy(d_x, X.data(), X.size() * sizeof(float));
                q.memcpy(d_wb, Wb.data(), Wb.size() * sizeof(uint16_t));
                q.memcpy(d_w8, Wfp8.data(), Wfp8.size());
                q.memcpy(d_sc, Wsc.data(), Wsc.size() * sizeof(float));

                std::vector<float> y_bf16_gpu(T * N), y_fp8_gpu(T * N);
                launch_m5_linear(q, d_wb, archi_own::m5_io::kGgmlTypeBf16, d_x, d_y, T, N, K, K, N, false);
                q.memcpy(y_bf16_gpu.data(), d_y, T * N * sizeof(float)).wait();
                launch_m5_linear(q, d_w8, archi_own::m5_io::kM5DevTypeFp8Row, d_x, d_y, T, N, K, K, N, false, d_sc);
                q.memcpy(y_fp8_gpu.data(), d_y, T * N * sizeof(float)).wait();
                sycl::free(d_x, q); sycl::free(d_wb, q); sycl::free(d_w8, q); sycl::free(d_sc, q); sycl::free(d_y, q);

                auto check_rel_cos = [](const std::vector<float>& ref, const std::vector<float>& got, double& out_rel, double& out_cos) {
                    double err2 = 0.0, ref2 = 0.0, dot = 0.0, got2 = 0.0;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        const double d = (double) ref[i] - (double) got[i];
                        err2 += d * d;
                        ref2 += (double) ref[i] * (double) ref[i];
                        got2 += (double) got[i] * (double) got[i];
                        dot += (double) ref[i] * (double) got[i];
                    }
                    out_rel = std::sqrt(err2 / std::max(1e-30, ref2));
                    out_cos = dot / std::sqrt(std::max(1e-30, ref2 * got2));
                };
                double rel_b = 0.0, cos_b = 0.0, rel_8 = 0.0, cos_8 = 0.0;
                check_rel_cos(y_bf16_cpu, y_bf16_gpu, rel_b, cos_b);
                check_rel_cos(y_fp8_cpu, y_fp8_gpu, rel_8, cos_8);
                if (rel_b > 5e-3 || cos_b < 0.9995 || rel_8 > 5e-3 || cos_8 < 0.9995) {
                    std::fprintf(stderr, "[m5-selftest] FAIL XMX/Tiled GEMM T=%u bf16(rel=%.3e cos=%.6f) fp8(rel=%.3e cos=%.6f)\n",
                                 T, rel_b, cos_b, rel_8, cos_8);
                    return 1;
                }
                if (T == 33u) {
                    std::fprintf(stderr, "[m5-selftest] [PASS] Xe2 %s GEMM T=16,33,64,256 (T=33: BF16 rel=%.2e cos=%.6f, FP8 rel=%.2e cos=%.6f)\n",
                                 xmx_on ? "XMX DPAS" : "SLM Tiled", rel_b, cos_b, rel_8, cos_8);
                }
            }

            // 5b. Grouped L1 MXFP4 XMX GEMM parity (T=36 tokens -> 1 XMX tile of 32 + 1 small group of 4)
            {
                const uint32_t T = 36u, D_lat = 128u, F_exp = 256u, top_k = 1u;
                const uint32_t nb_up = D_lat / 32u, nb_dn = F_exp / 32u;
                const size_t up_rb = (size_t) nb_up * 17u, dn_rb = (size_t) nb_dn * 17u;
                const size_t up_bytes = (size_t) F_exp * up_rb, dn_bytes = (size_t) D_lat * dn_rb;
                const size_t down_off = (up_bytes + 255u) & ~255ull;
                const size_t stride = down_off + ((dn_bytes + 255u) & ~255ull);

                std::vector<float> up_f(F_exp * D_lat), dn_f(D_lat * F_exp), x_lat(T * D_lat);
                for (size_t i = 0; i < up_f.size(); ++i) up_f[i] = std::sin((float) i * 0.037f) * 0.4f;
                for (size_t i = 0; i < dn_f.size(); ++i) dn_f[i] = std::cos((float) i * 0.029f) * 0.4f;
                for (size_t i = 0; i < x_lat.size(); ++i) x_lat[i] = std::sin((float) i * 0.071f) * 0.8f;

                std::vector<uint8_t> up_q(up_bytes), dn_q(dn_bytes), l1_soa(stride, 0u);
                for (uint32_t r = 0; r < F_exp; ++r) {
                    archi_own::ds4_mxfp4::quantize_row_mxfp4_cpu(up_f.data() + (size_t) r * D_lat, up_q.data() + (size_t) r * up_rb, D_lat);
                }
                for (uint32_t r = 0; r < D_lat; ++r) {
                    archi_own::ds4_mxfp4::quantize_row_mxfp4_cpu(dn_f.data() + (size_t) r * F_exp, dn_q.data() + (size_t) r * dn_rb, F_exp);
                }
                m5_mxfp4_pack_aos_to_soa(up_q.data(), up_rb, l1_soa.data(), F_exp, D_lat);
                m5_mxfp4_pack_aos_to_soa(dn_q.data(), dn_rb, l1_soa.data() + down_off, D_lat, F_exp);

                std::vector<int32_t> top_ids(T, 0);
                std::vector<float> top_w(T, 0.5f), cpu_out(T * D_lat, 0.0f);
                m5_moe_routed_cpu(up_q.data(), up_rb, dn_q.data(), dn_rb, x_lat.data(), top_ids.data(), top_w.data(), cpu_out.data(), T, top_k, D_lat, F_exp, 16.0f);

                std::vector<M5L1Task> tasks(T);
                std::vector<uint32_t> csr_tok(T), csr_task(T);
                std::vector<float> csr_w(T, 0.5f);
                for (uint32_t t = 0; t < T; ++t) {
                    tasks[t] = M5L1Task{t, 0u, 0.5f};
                    csr_tok[t] = t;
                    csr_task[t] = t;
                }
                std::vector<M5L1XmxTile> xmx_tiles;
                std::vector<M5L1Group> small_grps;
                uint32_t p = 0u;
                if (xmx_on) {
                    xmx_tiles.push_back(M5L1XmxTile{0u, 0u, 32u});
                    p = 32u;
                }
                for (; p < T; p += 8u) {
                    M5L1Group g{};
                    g.l1_slot = 0u;
                    g.count = (T - p >= 8u) ? 8u : (T - p);
                    for (uint32_t c = 0; c < g.count; ++c) {
                        g.tok_idx[c] = p + c;
                        g.task_idx[c] = p + c;
                        g.weight[c] = 0.5f;
                    }
                    small_grps.push_back(g);
                }

                uint8_t* d_pool = sycl::malloc_device<uint8_t>(stride, q);
                M5L1XmxTile* d_tiles = sycl::malloc_device<M5L1XmxTile>(std::max<size_t>(1u, xmx_tiles.size()), q);
                uint32_t* d_ctok = sycl::malloc_device<uint32_t>(T, q);
                uint32_t* d_ctask = sycl::malloc_device<uint32_t>(T, q);
                float* d_cw = sycl::malloc_device<float>(T, q);
                M5L1Group* d_grps = sycl::malloc_device<M5L1Group>(std::max<size_t>(1u, small_grps.size()), q);
                M5L1Task* d_tasks = sycl::malloc_device<M5L1Task>(T, q);
                float* d_xin = sycl::malloc_device<float>(T * D_lat, q);
                float* d_hid = sycl::malloc_device<float>(T * F_exp, q);
                float* d_tout = sycl::malloc_device<float>(T * D_lat, q);
                float* d_out = sycl::malloc_device<float>(T * D_lat, q);
                q.memcpy(d_pool, l1_soa.data(), stride);
                if (!xmx_tiles.empty()) q.memcpy(d_tiles, xmx_tiles.data(), xmx_tiles.size() * sizeof(M5L1XmxTile));
                q.memcpy(d_ctok, csr_tok.data(), T * sizeof(uint32_t));
                q.memcpy(d_ctask, csr_task.data(), T * sizeof(uint32_t));
                q.memcpy(d_cw, csr_w.data(), T * sizeof(float));
                if (!small_grps.empty()) q.memcpy(d_grps, small_grps.data(), small_grps.size() * sizeof(M5L1Group));
                q.memcpy(d_tasks, tasks.data(), T * sizeof(M5L1Task));
                q.memcpy(d_xin, x_lat.data(), T * D_lat * sizeof(float));

                launch_m5_l1_experts_grouped_xmx(q, d_pool, stride, up_rb, down_off, dn_rb,
                                                 d_tiles, (uint32_t) xmx_tiles.size(), d_ctok, d_ctask, d_cw,
                                                 d_grps, (uint32_t) small_grps.size(), d_tasks, T, top_k,
                                                 d_xin, d_hid, d_tout, d_out, D_lat, F_exp, 16.0f);
                std::vector<float> gpu_out(T * D_lat);
                q.memcpy(gpu_out.data(), d_out, T * D_lat * sizeof(float)).wait();
                sycl::free(d_pool, q); sycl::free(d_tiles, q); sycl::free(d_ctok, q);
                sycl::free(d_ctask, q); sycl::free(d_cw, q); sycl::free(d_grps, q);
                sycl::free(d_tasks, q); sycl::free(d_xin, q); sycl::free(d_hid, q);
                sycl::free(d_tout, q); sycl::free(d_out, q);

                double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
                for (size_t i = 0; i < cpu_out.size(); ++i) {
                    const double d = (double) cpu_out[i] - (double) gpu_out[i];
                    err2 += d * d;
                    ref2 += (double) cpu_out[i] * (double) cpu_out[i];
                    got2 += (double) gpu_out[i] * (double) gpu_out[i];
                    dot += (double) cpu_out[i] * (double) gpu_out[i];
                }
                const double rel = std::sqrt(err2 / std::max(1e-30, ref2));
                const double cs = dot / std::sqrt(std::max(1e-30, ref2 * got2));
                if (rel > 5e-3 || cs < 0.9995) {
                    std::fprintf(stderr, "[m5-selftest] FAIL Grouped L1 MXFP4 XMX rel=%.3e cos=%.6f\n", rel, cs);
                    return 1;
                }
                std::fprintf(stderr, "[m5-selftest] [PASS] Grouped L1 MXFP4 %s (T=36, rel=%.2e, cos=%.6f)\n",
                             xmx_on ? "XMX DPAS" : "SIMT", rel, cs);
            }
        }

        // 6. DSA SLM 2-pass Radix Top-K + 32-Head Split-K Shared GQA parity (M=300, top_k=64, n_heads=32, hd=256)
        {
            const uint32_t n_kv = 300u, n_heads = 32u, hd = 256u, idx_h = 4u, idx_d = 128u, top_k = 64u;
            std::vector<float> k_in(n_kv * hd), v_in(n_kv * hd), ik_in(n_kv * idx_d);
            for (size_t i = 0; i < k_in.size(); ++i) {
                k_in[i] = std::sin((float) i * 0.031f) * 0.6f;
                v_in[i] = std::cos((float) i * 0.027f) * 0.5f;
            }
            for (size_t i = 0; i < ik_in.size(); ++i) ik_in[i] = std::sin((float) i * 0.053f) * 0.7f;
            std::vector<float> q_in(n_heads * hd), q_idx(idx_h * idx_d), w_idx(idx_h);
            for (size_t i = 0; i < q_in.size(); ++i) q_in[i] = std::cos((float) i * 0.041f) * 0.6f;
            for (size_t i = 0; i < q_idx.size(); ++i) q_idx[i] = std::sin((float) i * 0.067f) * 0.8f;
            for (uint32_t h = 0; h < idx_h; ++h) w_idx[h] = 0.5f + 0.25f * (float) h;

            std::vector<uint8_t> k8(n_kv * hd), v8(n_kv * hd), ik8(n_kv * idx_d);
            std::vector<float> ks(n_kv), vs(n_kv), iks(n_kv), out_cpu(n_heads * hd);
            m5_dsa_store_kv_cpu(k_in.data(), v_in.data(), ik_in.data(),
                                k8.data(), ks.data(), v8.data(), vs.data(), ik8.data(), iks.data(),
                                0u, n_kv, hd, idx_d);
            m5_dsa_attn_cpu(q_in.data(), k8.data(), ks.data(), v8.data(), vs.data(),
                            q_idx.data(), w_idx.data(), ik8.data(), iks.data(),
                            out_cpu.data(), n_kv - 1u, 1u, n_heads, hd, idx_h, idx_d, top_k);

            M5DsaLayerKvCache kv{};
            M5DsaSplitScratch sp{};
            if (!kv.alloc(q, n_kv, hd, idx_d) || !sp.alloc(q, 4u, n_heads, 16u, hd)) {
                std::fprintf(stderr, "[m5-selftest] FAIL DSA alloc\n"); return 1;
            }
            float* d_k = sycl::malloc_device<float>(k_in.size(), q);
            float* d_v = sycl::malloc_device<float>(v_in.size(), q);
            float* d_ik = sycl::malloc_device<float>(ik_in.size(), q);
            float* d_q = sycl::malloc_device<float>(q_in.size(), q);
            float* d_qi = sycl::malloc_device<float>(q_idx.size(), q);
            float* d_wi = sycl::malloc_device<float>(w_idx.size(), q);
            float* d_sc = sycl::malloc_device<float>(n_kv, q);
            int32_t* d_tk = sycl::malloc_device<int32_t>(top_k, q);
            int32_t* d_cnt = sycl::malloc_device<int32_t>(1, q);
            float* d_o = sycl::malloc_device<float>(n_heads * hd, q);
            q.memcpy(d_k, k_in.data(), k_in.size() * sizeof(float));
            q.memcpy(d_v, v_in.data(), v_in.size() * sizeof(float));
            q.memcpy(d_ik, ik_in.data(), ik_in.size() * sizeof(float));
            q.memcpy(d_q, q_in.data(), q_in.size() * sizeof(float));
            q.memcpy(d_qi, q_idx.data(), q_idx.size() * sizeof(float));
            q.memcpy(d_wi, w_idx.data(), w_idx.size() * sizeof(float));

            launch_m5_dsa_store_kv(q, d_k, d_v, d_ik, kv, 0u, n_kv);
            launch_m5_dsa_indexer_topk(q, d_qi, d_wi, kv, d_sc, d_tk, d_cnt, n_kv - 1u, 1u, idx_h, top_k);
            launch_m5_dsa_attn(q, d_q, kv, d_tk, d_cnt, d_o, n_kv - 1u, 1u, n_heads, top_k, &sp);
            std::vector<float> out_gpu(n_heads * hd);
            q.memcpy(out_gpu.data(), d_o, out_gpu.size() * sizeof(float)).wait();
            sycl::free(d_k, q); sycl::free(d_v, q); sycl::free(d_ik, q); sycl::free(d_q, q);
            sycl::free(d_qi, q); sycl::free(d_wi, q); sycl::free(d_sc, q); sycl::free(d_tk, q);
            sycl::free(d_cnt, q); sycl::free(d_o, q);
            sp.free(q); kv.free(q);

            float max_err = 0.0f;
            for (size_t i = 0; i < out_cpu.size(); ++i) max_err = std::max(max_err, std::fabs(out_cpu[i] - out_gpu[i]));
            if (max_err > 1e-4f) {
                std::fprintf(stderr, "[m5-selftest] FAIL DSA 32-Head Split-K GQA max_err=%.3e\n", max_err);
                return 1;
            }
            std::fprintf(stderr, "[m5-selftest] [PASS] DSA 2-pass Radix Top-K + 32-Head SLM GQA (max_err=%.2e)\n", max_err);
        }

        std::fprintf(stderr, "[m5-selftest] ALL PASS\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[m5-selftest] EXCEPTION: %s\n", ex.what());
        return 1;
    }
}

struct M5GenHeader {
    long long max_new = 0;
    archi_own::serve_proto::SamplingSpec base{};
    float top_nsigma = 0.0f;
    float cvec_scale3 = 1.0f;
    bool cvec_scale3_set = false;
    float cvec_scale4 = 1.0f;
    bool cvec_scale4_set = false;
    float cvec_scale5 = 1.0f;
    bool cvec_scale5_set = false;
    float cvec_scale6 = 1.0f;
    bool cvec_scale6_set = false;
    int32_t max_think_tokens = -1;
    int32_t think_start_id = -1;
    int32_t think_end_id = -1;
    const char* ids_begin = nullptr;
};

M5GenHeader parse_m5_gen_line(const std::string& line) {
    M5GenHeader gh{};
    const char* p = line.c_str();
    while (*p != '\0' && *p != ' ') ++p;
    while (*p == ' ') ++p;
    char* endp = nullptr;
    gh.max_new = std::strtoll(p, &endp, 10);
    p = endp ? endp : p;

    // Parse key=value tokens including top_nsigma
    for (;;) {
        while (*p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ' ') ++p;
        if (p == start) break;
        const std::string_view tok(start, (size_t) (p - start));
        const size_t eq = tok.find('=');
        if (eq == std::string_view::npos) {
            gh.ids_begin = start;
            return gh;
        }
        const std::string_view k = tok.substr(0, eq);
        const std::string_view v = tok.substr(eq + 1);
        if (k == "top_nsigma") {
            gh.top_nsigma = std::strtof(std::string(v).c_str(), nullptr);
        } else if (k == "cvec_scale3") {
            gh.cvec_scale3 = std::strtof(std::string(v).c_str(), nullptr);
            gh.cvec_scale3_set = true;
        } else if (k == "cvec_scale4") {
            gh.cvec_scale4 = std::strtof(std::string(v).c_str(), nullptr);
            gh.cvec_scale4_set = true;
        } else if (k == "cvec_scale5") {
            gh.cvec_scale5 = std::strtof(std::string(v).c_str(), nullptr);
            gh.cvec_scale5_set = true;
        } else if (k == "cvec_scale6") {
            gh.cvec_scale6 = std::strtof(std::string(v).c_str(), nullptr);
            gh.cvec_scale6_set = true;
        } else if (k == "max_think_tokens") {
            gh.max_think_tokens = (int32_t) std::strtol(std::string(v).c_str(), nullptr, 10);
        } else if (k == "think_start_id") {
            gh.think_start_id = (int32_t) std::strtol(std::string(v).c_str(), nullptr, 10);
        } else if (k == "think_end_id") {
            gh.think_end_id = (int32_t) std::strtol(std::string(v).c_str(), nullptr, 10);
        } else {
            std::string ign;
            archi_own::serve_proto::parse_sampling_kv(k, v, gh.base, ign);
        }
    }
    gh.ids_begin = p;
    return gh;
}

int run_m5_serve_loop(archi_m5::M5Engine& eng) {
    using namespace archi_own::serve_proto;
    const auto& hp = eng.hparams();
    const auto& cfg = eng.config();
    const auto& pl = eng.placement_plan();

    if (cfg.use_graph) {
        (void) eng.prewarm_graphs(/*include_sparse=*/true);
    }

    InfoFields info{};
    info.context = (long long) cfg.max_ctx;
    info.kv = "dsa_fp8_gdp";
    info.kv_resident = (long long) cfg.max_ctx;
    info.expert_slots = (long long) pl.l1_expert_slots;
    info.expert_cache_mib = (long long) (pl.l1_vram_bytes / (1024ull * 1024ull));
    info.spec = (eng.effective_spec_mode() != archi_own::m5_spec::M5SpecMode::Off) ? 1 : 0;
    info.mtp_max = eng.has_mtp() ? (int) cfg.spec_max_k : 0;
    info.lookup = (eng.effective_spec_mode() == archi_own::m5_spec::M5SpecMode::Look ||
                   eng.effective_spec_mode() == archi_own::m5_spec::M5SpecMode::DmtpLook) ? 1 : 0;
    info.vram_free_mib = (long long) eng.query_vram_free_mib();
    const std::string cvec_sum = eng.cvec_info_summary();
    info.cvec = cvec_sum.c_str();
    info.arena_mib = (long long) (pl.host_cold_bytes / (1024ull * 1024ull));
    info.pool_workers = cfg.cpu_threads;
    info.pcie_frac = 0.0;
    info.spec_min_p = (double) cfg.mtp_tau_stop;
    info.spec_window = archi_own::m5_spec::m5_spec_mode_name(eng.effective_spec_mode());
    info.vram_elastic = 0;
    info.batch_slots = 1;
    info.rt_ctl = 1;
    info.bias_def = 0;  // Language Guard intentionally disabled for M5
    info.cvec_loaded = eng.has_cvec() ? 1 : 0;
    info.experts_ram = "ro_map";
    info.igc_workaround = "none";
    info.engine = kArchitecM5Version;
    eng.sample_vram_free_min();
    {
        std::string info_line = format_info(info);
        if (!info_line.empty() && info_line.back() == '\n') info_line.pop_back();
        char extra[192];
        std::snprintf(extra, sizeof(extra), " eviction_guard=%d vram_free_min_mib=%llu gear_policy=%s\n",
                      eng.eviction_guard_armed() ? 1 : 0,
                      (unsigned long long) eng.vram_free_min_mib(),
                      archi_own::m5_spec::m5_gear_policy_name(eng.gear_policy()));
        info_line += extra;
        std::fputs(info_line.c_str(), stdout);
    }
    {
        std::string ready_line = format_ready((int64_t) cfg.max_ctx);
        if (!ready_line.empty() && ready_line.back() == '\n') ready_line.pop_back();
        char rmeta[192];
        std::snprintf(rmeta, sizeof(rmeta),
                      " {\"version\":\"%s\",\"eviction_guard\":%s,\"vram_free_min_mib\":%llu,\"xmx_w_bf16_bytes\":%llu}\n",
                      kArchitecM5Version,
                      eng.eviction_guard_armed() ? "true" : "false",
                      (unsigned long long) eng.vram_free_min_mib(),
                      (unsigned long long) eng.xmx_w_bf16_bytes());
        ready_line += rmeta;
        std::fputs(ready_line.c_str(), stdout);
    }
    std::fflush(stdout);

    struct ServeReaderState {
        std::mutex q_mu;
        std::condition_variable q_cv;
        std::deque<std::string> cmd_queue;
        std::atomic<bool> stop_flag{false};
        bool eof_reached = false;
    };
    auto rstate = std::make_shared<ServeReaderState>();

    std::thread reader([rstate]() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "STOP") {
                rstate->stop_flag.store(true, std::memory_order_release);
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(rstate->q_mu);
                rstate->cmd_queue.push_back(std::move(line));
            }
            rstate->q_cv.notify_one();
        }
        rstate->stop_flag.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(rstate->q_mu);
            rstate->eof_reached = true;
        }
        rstate->q_cv.notify_one();
    });

    const std::vector<int32_t> eos_ids = {hp.eos_token_id};

    while (true) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(rstate->q_mu);
            rstate->q_cv.wait(lk, [&]() { return !rstate->cmd_queue.empty() || rstate->eof_reached; });
            if (rstate->cmd_queue.empty()) break;
            line = std::move(rstate->cmd_queue.front());
            rstate->cmd_queue.pop_front();
        }
        const ServeCommand cmd = parse_serve_command(line);
        if (cmd.kind == CommandKind::Empty) continue;
        if (cmd.kind == CommandKind::Quit) break;
        if (line == "RESET") {
            eng.reset_state();
            eng.clear_turn_checkpoints();
            std::fputs("OK reset\n", stdout);
            std::fflush(stdout);
            continue;
        }
        if (line == "GET_STATS") {
            eng.sample_vram_free_min();
            std::printf(
                "STATS {\"version\":\"%s\",\"eviction_guard\":%s,\"vram_free_mib\":%llu,"
                "\"vram_free_min_mib\":%llu,\"xmx_w_bf16_bytes\":%llu,\"l1_slots\":%u,"
                "\"spec_mode\":\"%s\",\"gear_policy\":\"%s\","
                "\"gear_rounds\":[%llu,%llu,%llu,%llu]}\n",
                kArchitecM5Version,
                eng.eviction_guard_armed() ? "true" : "false",
                (unsigned long long) eng.query_vram_free_mib(),
                (unsigned long long) eng.vram_free_min_mib(),
                (unsigned long long) eng.xmx_w_bf16_bytes(),
                pl.l1_expert_slots,
                archi_own::m5_spec::m5_spec_mode_name(eng.effective_spec_mode()),
                archi_own::m5_spec::m5_gear_policy_name(eng.gear_policy()),
                (unsigned long long) eng.last_gear_rounds(0u),
                (unsigned long long) eng.last_gear_rounds(1u),
                (unsigned long long) eng.last_gear_rounds(2u),
                (unsigned long long) eng.last_gear_rounds(3u));
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("SET_OPT ", 0) == 0) {
            std::istringstream iss(line.substr(8));
            std::string tok;
            bool ok_opt = true;
            std::string oerr;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = tok.substr(0, eq);
                const std::string v = tok.substr(eq + 1);
                if (k == "m5_gear_policy" || k == "gear_policy") {
                    archi_own::m5_spec::M5GearPolicy gp{};
                    if (!archi_own::m5_spec::parse_m5_gear_policy(v, gp)) {
                        ok_opt = false; oerr = "invalid m5_gear_policy: " + v; break;
                    }
                    eng.set_gear_policy_runtime(gp);
                } else if (k == "spec_mode") {
                    archi_own::m5_spec::M5SpecMode sm{};
                    if (!archi_own::m5_spec::parse_m5_spec_mode(v, sm)) {
                        ok_opt = false; oerr = "invalid spec_mode: " + v; break;
                    }
                    eng.set_spec_mode_runtime(sm);
                } else if (k == "dynamic_l1") {
                    eng.set_dynamic_l1_runtime(v != "0" && v != "off" && v != "false");
                } else if (k == "mtp_draft_k") {
                    eng.set_mtp_draft_k((uint32_t) std::max(1, std::min(4, std::atoi(v.c_str()))));
                } else if (k == "mtp_conf_min" || k == "mtp_tau_stop") {
                    eng.set_mtp_conf_min(std::strtof(v.c_str(), nullptr));
                } else {
                    ok_opt = false; oerr = "unknown SET_OPT key: " + k; break;
                }
            }
            if (!ok_opt) {
                std::printf("ERR %s\n", oerr.c_str());
            } else {
                std::printf("OK set_opt m5_gear_policy=%s spec_mode=%s dynamic_l1=%d\n",
                            archi_own::m5_spec::m5_gear_policy_name(eng.gear_policy()),
                            archi_own::m5_spec::m5_spec_mode_name(eng.effective_spec_mode()),
                            eng.dynamic_l1_enabled() ? 1 : 0);
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("CVEC_RELOAD", 0) == 0 && (line.size() == 11u || line[11] == ' ')) {
            archi_own::m5_cvec::M5CvecLoadOptions opt{};
            opt.layer_start = 0;
            opt.layer_end = (int) hp.n_layer - 1;
            opt.mode = 0;
            opt.dir = "per-layer";
            float file_scale = 1.0f;
            std::string cv_path;
            const size_t ppos = line.find(" path=");
            const std::string head_part = (ppos != std::string::npos) ? line.substr(11, ppos - 11) : line.substr(11);
            if (ppos != std::string::npos) {
                cv_path = line.substr(ppos + 6);
                while (!cv_path.empty() && (cv_path.back() == ' ' || cv_path.back() == '\r' || cv_path.back() == '\n')) {
                    cv_path.pop_back();
                }
            }
            std::istringstream iss(head_part);
            std::string tok;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = tok.substr(0, eq);
                const std::string v = tok.substr(eq + 1);
                if (k == "layer_start") opt.layer_start = std::atoi(v.c_str());
                else if (k == "layer_end") opt.layer_end = std::atoi(v.c_str());
                else if (k == "mode") opt.mode = (v == "add") ? 1 : 0;
                else if (k == "dir") opt.dir = v;
                else if (k == "scale") file_scale = std::strtof(v.c_str(), nullptr);
                else if (k == "scale2") { opt.scale2 = std::strtof(v.c_str(), nullptr); opt.scale2_set = true; }
                else if (k == "scale3") { opt.scale3 = std::strtof(v.c_str(), nullptr); opt.scale3_set = true; }
                else if (k == "scale4") { opt.scale4 = std::strtof(v.c_str(), nullptr); opt.scale4_set = true; }
                else if (k == "scale5") { opt.scale5 = std::strtof(v.c_str(), nullptr); opt.scale5_set = true; }
                else if (k == "scale6") { opt.scale6 = std::strtof(v.c_str(), nullptr); opt.scale6_set = true; }
            }
            if (!cv_path.empty()) {
                opt.files.push_back(archi_own::m5_cvec::M5CvecFileSpec{cv_path, file_scale});
            }
            std::string rerr;
            if (!eng.reload_cvec(opt, rerr)) {
                std::printf("ERR %s\n", rerr.c_str());
            } else {
                std::printf("OK cvec_reload %s\n", eng.cvec_info_summary().c_str());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("LOGITS ", 0) == 0) {
            bool cv_on = false;
            float s1 = 1.0f, s2 = 1.0f, s3 = 1.0f, s4 = 1.0f, s5 = 1.0f, s6 = 1.0f;
            bool s2_set = false, s3_set = false, s4_set = false, s5_set = false, s6_set = false;
            uint32_t topk = 128u;
            std::vector<int32_t> query_ids;
            std::vector<int32_t> prompt_ids;
            std::istringstream iss(line.substr(7));
            std::string tok;
            bool in_ids = false;
            while (iss >> tok) {
                if (!in_ids) {
                    const size_t eq = tok.find('=');
                    if (eq != std::string::npos) {
                        const std::string k = tok.substr(0, eq);
                        const std::string v = tok.substr(eq + 1);
                        if (k == "cvec") cv_on = (std::atoi(v.c_str()) != 0);
                        else if (k == "cvec_scale") s1 = std::strtof(v.c_str(), nullptr);
                        else if (k == "cvec_scale2") { s2 = std::strtof(v.c_str(), nullptr); s2_set = true; }
                        else if (k == "cvec_scale3") { s3 = std::strtof(v.c_str(), nullptr); s3_set = true; }
                        else if (k == "cvec_scale4") { s4 = std::strtof(v.c_str(), nullptr); s4_set = true; }
                        else if (k == "cvec_scale5") { s5 = std::strtof(v.c_str(), nullptr); s5_set = true; }
                        else if (k == "cvec_scale6") { s6 = std::strtof(v.c_str(), nullptr); s6_set = true; }
                        else if (k == "topk") topk = (uint32_t) std::max(1, std::min(1024, std::atoi(v.c_str())));
                        else if (k == "ids") {
                            std::string part;
                            std::istringstream cs(v);
                            while (std::getline(cs, part, ',')) {
                                if (!part.empty()) query_ids.push_back((int32_t) std::strtol(part.c_str(), nullptr, 10));
                            }
                        }
                        continue;
                    }
                    in_ids = true;
                }
                prompt_ids.push_back((int32_t) std::strtol(tok.c_str(), nullptr, 10));
            }
            if (prompt_ids.empty()) {
                std::fputs("ERR empty prompt for LOGITS\n", stdout);
                std::fflush(stdout);
                continue;
            }
            if (eng.has_cvec()) {
                eng.set_cvec_request(cv_on, s1, s2_set ? s2 : s1, s3_set ? s3 : s1, s4_set ? s4 : s1,
                                     s5_set ? s5 : s1, s6_set ? s6 : s1);
            }
            eng.reset_state();
            std::vector<float> logits;
            std::string ferr;
            if (!eng.forward_tokens(prompt_ids.data(), (uint32_t) prompt_ids.size(), 0u, logits, ferr)) {
                std::printf("ERR %s\n", ferr.c_str());
                std::fflush(stdout);
                continue;
            }
            double max_l = -1e300;
            for (float lv : logits) {
                if (std::isfinite(lv) && (double) lv > max_l) max_l = (double) lv;
            }
            double sum_exp = 0.0;
            for (float lv : logits) {
                if (std::isfinite(lv)) sum_exp += std::exp((double) lv - max_l);
            }
            const double lse = max_l + std::log((std::max)(sum_exp, 1e-300));
            std::ostringstream oss;
            oss.precision(9);
            oss << "LOGITS {\"lse\":" << lse;
            if (!query_ids.empty()) {
                oss << ",\"vals\":[";
                for (size_t qi = 0; qi < query_ids.size(); ++qi) {
                    if (qi > 0u) oss << ',';
                    const int32_t tid = query_ids[qi];
                    const float val = (tid >= 0 && (size_t) tid < logits.size() && std::isfinite(logits[(size_t) tid]))
                                          ? logits[(size_t) tid]
                                          : -1e9f;
                    oss << val;
                }
                oss << "]}";
            } else {
                const size_t k = (std::min)((size_t) topk, logits.size());
                std::vector<uint32_t> idx(logits.size());
                for (size_t j = 0; j < logits.size(); ++j) idx[j] = (uint32_t) j;
                std::partial_sort(idx.begin(), idx.begin() + (ptrdiff_t) k, idx.end(),
                                  [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
                oss << ",\"top\":[";
                for (size_t j = 0; j < k; ++j) {
                    if (j > 0u) oss << ',';
                    oss << '[' << idx[j] << ',' << logits[idx[j]] << ']';
                }
                oss << "]}";
            }
            oss << "\n";
            std::fputs(oss.str().c_str(), stdout);
            std::fflush(stdout);
            continue;
        }
        if (cmd.kind == CommandKind::Vram) {
            const long long l1_mib = (long long) (pl.l1_vram_bytes / (1024ull * 1024ull));
            std::fputs(format_vram((long long) cfg.wddm_reserve_mib,
                                   (long long) pl.l1_expert_slots, (long long) pl.l1_expert_slots,
                                   l1_mib, l1_mib, (long long) eng.query_vram_free_mib(),
                                   (long long) archi_m5::M5Engine::kMaxChunkT).c_str(), stdout);
            std::fflush(stdout);
            continue;
        }
        if (cmd.kind == CommandKind::BiasDef || cmd.kind == CommandKind::BiasMeta || cmd.kind == CommandKind::BiasClear) {
            // Harmlessly acknowledge no-op if a shared client sends bias clear
            std::fputs("OK bias_noop\n", stdout);
            std::fflush(stdout);
            continue;
        }
        if (cmd.kind == CommandKind::Gen) {
            rstate->stop_flag.store(false, std::memory_order_release);
            const auto gh = parse_m5_gen_line(line);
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
            if (eng.has_cvec()) {
                const bool cv_on = (gh.base.cvec != 0);
                const float s1 = gh.base.cvec_scale_set ? gh.base.cvec_scale : 1.0f;
                const float s2 = gh.base.cvec_scale2_set ? gh.base.cvec_scale2 : s1;
                const float s3 = gh.cvec_scale3_set ? gh.cvec_scale3 : s1;
                const float s4 = gh.cvec_scale4_set ? gh.cvec_scale4 : s1;
                const float s5 = gh.cvec_scale5_set ? gh.cvec_scale5 : s1;
                const float s6 = gh.cvec_scale6_set ? gh.cvec_scale6 : s1;
                eng.set_cvec_request(cv_on, s1, s2, s3, s4, s5, s6);
            }
            const bool prev_ckpt = eng.turn_checkpoint_enabled();
            if (gh.base.ckpt == 0) eng.set_turn_checkpoint(false);

            archi_m5::M5SamplingParams sp{};
            sp.temperature = gh.base.temperature;
            sp.top_p = gh.base.top_p;
            sp.top_k = (gh.base.temperature > 0.0f && line.find("top_k=") != std::string::npos) ? gh.base.top_k : 0;
            sp.min_p = gh.base.min_p;
            sp.top_nsigma = gh.top_nsigma;
            sp.penalty_repeat = gh.base.penalty_repeat;
            sp.penalty_freq = gh.base.penalty_freq;
            sp.penalty_present = gh.base.penalty_present;
            sp.penalty_last_n = gh.base.penalty_last_n;
            sp.seed = (uint64_t) gh.base.seed;

            const uint32_t max_new = (gh.max_new > 0) ? (uint32_t) std::min<long long>(gh.max_new, cfg.max_ctx) : 0u;
            archi_m5::M5GenStats st{};
            std::string gerr;
            const bool ok = eng.run_serve_generation(
                prompt_ids, max_new, sp, eos_ids, rstate->stop_flag,
                [&](int64_t done, int64_t total, double ms) {
                    std::fputs(format_pp(done, total, ms, 0).c_str(), stdout);
                    std::fflush(stdout);
                },
                [&](int32_t tok) {
                    std::fputs(format_token((int) tok).c_str(), stdout);
                    std::fflush(stdout);
                },
                st, gerr,
                gh.max_think_tokens, gh.think_start_id, gh.think_end_id);
            eng.set_turn_checkpoint(prev_ckpt);

            if (!ok) {
                std::fprintf(stderr, "[architec-m5 --serve] error: %s\n", gerr.c_str());
                std::printf("ERR %s\n", gerr.c_str());
            }
            if (st.reused_tokens > 0u) {
                std::fputs(format_resume((int64_t) st.reused_tokens).c_str(), stdout);
            }
            DoneFields df{};
            df.generated = (int64_t) st.generated_tokens;
            df.prompt = (int64_t) st.prompt_tokens;
            df.prompt_ms = st.prefill_ms;
            df.decode_ms = st.decode_ms;
            df.finish = (ok && st.generated_tokens >= max_new && max_new > 0u) ? "length" : "stop";
            df.reused = (int64_t) st.reused_tokens;
            df.hits = (int64_t) st.l1_hits;
            df.lookups = (int64_t) (st.l1_hits + st.cpu_cold_hits);
            df.ram_blobs = (int64_t) st.cpu_cold_hits;
            df.prompt_read = (int64_t) (st.prompt_tokens - st.reused_tokens);
            std::fputs(format_done_line(df).c_str(), stdout);
            std::fflush(stdout);
            std::fprintf(stderr,
                "[architec-m5 --serve done] gen=%u prompt=%u pp_ms=%.1f dec_ms=%.1f eviction_guard=%s vram_free_min_mib=%llu\n",
                st.generated_tokens, st.prompt_tokens, st.prefill_ms, st.decode_ms,
                eng.eviction_guard_armed() ? "true" : "false",
                (unsigned long long) st.vram_free_min_mib);
            continue;
        }
        std::fputs("ERR unknown command\n", stdout);
        std::fflush(stdout);
    }

    rstate->stop_flag.store(true, std::memory_order_release);
    bool reader_eof = false;
    {
        std::lock_guard<std::mutex> lk(rstate->q_mu);
        reader_eof = rstate->eof_reached;
    }
    if (reader.joinable()) {
        if (reader_eof) {
            reader.join();
        } else {
            // Client sent QUIT while keeping stdin open; detach safely (reader only owns rstate).
            reader.detach();
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    archi_own::eviction_guard_b70::disable_console_quick_edit();
    // Default to Level Zero Immediate Command Lists for zero-batch-delay GPU/CPU overlap (unless explicitly overridden).
#if defined(_WIN32)
    if (!std::getenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS")) {
        _putenv_s("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "1");
    }
    if (!std::getenv("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS")) {
        _putenv_s("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS", "1");
    }
#endif
    bool selftest = false;
    bool serve = false;
    std::string bench_decode_file;
    std::string tokens_file;
    std::string out_json_path;
    std::string cvec_tap_in, cvec_tap_out;
    uint32_t cvec_tap_rollout = 0u;
    uint32_t cvec_tap_skip = 0u;
    uint32_t cvec_tap_post_think = 6u;
    bool cvec_tap_with_cvec = false;
    float cvec_tap_cvec_scale = 1.0f;
    uint32_t cli_max_new = 32u;
    bool cli_greedy = false;
    uint32_t bench_steps = 128u;
    float bench_temp = 0.0f;
    float bench_top_p = 1.0f;
    float bench_min_p = 0.005f;
    uint64_t bench_seed = 42ull;
    std::string bench_dump_tokens_path;
    std::string bench_multi_path;
    archi_m5::M5EngineConfig cfg{};

    auto need = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "architec-m5: missing value for %s\n", flag);
            std::exit(2);
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") selftest = true;
        else if (a == "--serve") serve = true;
        else if (a == "--model" || a == "-m" || a == "--pack") cfg.model_path = need(i, "--model");
        else if (a == "--max-context" || a == "-c") cfg.max_ctx = (uint32_t) std::max(1, std::atoi(need(i, "--max-context").c_str()));
        else if (a == "--prefill-chunk") cfg.prefill_chunk = (uint32_t) std::max(1, std::atoi(need(i, "--prefill-chunk").c_str()));
        else if (a == "--batch" || a == "--prefill" ||
                 a == "--vram-reserve-mib" || a == "--engram") {
            (void) need(i, a.c_str());
        } else if (a == "--spec" || a == "--speculative") {
            const std::string v = need(i, a.c_str());
            archi_own::m5_spec::M5SpecMode sm = cfg.spec_mode;
            if (v == "0" || v == "off" || v == "false" || v == "none") {
                cfg.spec_mode = archi_own::m5_spec::M5SpecMode::Off;
            } else if (archi_own::m5_spec::parse_m5_spec_mode(v, sm)) {
                cfg.spec_mode = sm;
            }
        } else if (a == "--mtp") {
            const std::string v = need(i, "--mtp");
            if (v == "0" || v == "off" || v == "false" || v == "none") {
                cfg.mtp_model_path = "off";
                if (cfg.spec_mode == archi_own::m5_spec::M5SpecMode::Mtp) {
                    cfg.spec_mode = archi_own::m5_spec::M5SpecMode::Off;
                } else if (cfg.spec_mode == archi_own::m5_spec::M5SpecMode::Auto ||
                           cfg.spec_mode == archi_own::m5_spec::M5SpecMode::DmtpLook) {
                    cfg.spec_mode = archi_own::m5_spec::M5SpecMode::Look;
                }
            } else if (v == "auto") {
                cfg.mtp_model_path = "auto";
            } else {
                cfg.mtp_model_path = v;
            }
        }
        else if (a == "--tokens-file") tokens_file = need(i, "--tokens-file");
        else if (a == "--max-new") cli_max_new = (uint32_t) std::max(1, std::atoi(need(i, "--max-new").c_str()));
        else if (a == "--greedy") cli_greedy = true;
        else if (a == "--l1-slots") cfg.l1_slots = std::atoi(need(i, "--l1-slots").c_str());
        else if (a == "--cpu-threads" || a == "-t") cfg.cpu_threads = std::max(1, std::atoi(need(i, "--cpu-threads").c_str()));
        else if (a == "--wddm-reserve-mib" || a == "--vram-min-free-mib") cfg.wddm_reserve_mib = (uint64_t) std::max(0, std::atoi(need(i, a.c_str()).c_str()));
        else if (a == "--trunk-precision") {
            const std::string p = need(i, "--trunk-precision");
            if (p == "fp8") cfg.trunk_fp8 = true;
            else if (p == "bf16") cfg.trunk_fp8 = false;
            else {
                std::fprintf(stderr, "architec-m5: --trunk-precision must be fp8 or bf16 (got '%s')\n", p.c_str());
                return 2;
            }
        } else if (a == "--trunk-fp8-output") {
            const std::string v = need(i, "--trunk-fp8-output");
            cfg.trunk_fp8_output = (v != "0" && v != "off" && v != "false");
        } else if (a == "--expert-profile") cfg.expert_profile_path = need(i, "--expert-profile");
        else if (a == "--dump-expert-freq") cfg.dump_expert_freq_path = need(i, "--dump-expert-freq");
        else if (a == "--min-slots-per-layer") cfg.min_slots_per_moe_layer = (uint32_t) std::max(0, std::atoi(need(i, "--min-slots-per-layer").c_str()));
        else if (a == "--max-think-frac") cfg.max_think_frac = (float) std::max(0.0, std::min(1.0, std::atof(need(i, "--max-think-frac").c_str())));
        else if (a == "--no-turn-checkpoint") cfg.enable_turn_checkpoint = false;
        else if (a == "--no-graph") cfg.use_graph = false;
        else if (a == "--eviction-guard") {
            const std::string v = need(i, "--eviction-guard");
            if (v == "on" || v == "1" || v == "true") cfg.enable_eviction_guard = true;
            else if (v == "off" || v == "0" || v == "false") cfg.enable_eviction_guard = false;
            else {
                std::fprintf(stderr, "architec-m5: --eviction-guard must be on or off (got '%s')\n", v.c_str());
                return 2;
            }
        } else if (a == "--no-eviction-guard") cfg.enable_eviction_guard = false;
        else if (a == "--profile-stages") cfg.profile_stages = true;
        else if (a == "--pack-cache") cfg.pack_cache_path = need(i, "--pack-cache");
        else if (a == "--dynamic-l1") {
            const std::string v = need(i, "--dynamic-l1");
            cfg.dynamic_l1 = (v != "0" && v != "off" && v != "false");
        } else if (a == "--spec-mode") {
            const std::string v = need(i, "--spec-mode");
            if (!archi_own::m5_spec::parse_m5_spec_mode(v, cfg.spec_mode)) {
                std::fprintf(stderr, "architec-m5: --spec-mode must be auto|dmtp_look|mtp|look|off (got '%s')\n", v.c_str());
                return 2;
            }
        } else if (a == "--mtp-model") cfg.mtp_model_path = need(i, "--mtp-model");
        else if (a == "--m5-gear-policy") {
            const std::string v = need(i, "--m5-gear-policy");
            if (!archi_own::m5_spec::parse_m5_gear_policy(v, cfg.gear_policy)) {
                std::fprintf(stderr, "architec-m5: --m5-gear-policy must be dynamic or legacy (got '%s')\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--spec-max-k") cfg.spec_max_k = (uint32_t) std::max(1, std::min(5, std::atoi(need(i, "--spec-max-k").c_str())));
        else if (a == "--mtp-draft-k") cfg.mtp_draft_k = (uint32_t) std::max(1, std::min(4, std::atoi(need(i, "--mtp-draft-k").c_str())));
        else if (a == "--mtp-conf-min" || a == "--mtp-tau-stop") cfg.mtp_tau_stop = (float) std::max(0.0, std::min(1.0, std::atof(need(i, a.c_str()).c_str())));
        else if (a == "--mtp-moe-mode") {
            const std::string v = need(i, "--mtp-moe-mode");
            if (!archi_own::m5_mtp::parse_m5_mtp_moe_mode(v, cfg.mtp_moe_mode)) {
                std::fprintf(stderr, "architec-m5: --mtp-moe-mode must be hybrid|partial (got '%s')\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--mtp-hot-slots") cfg.mtp_hot_slots = (uint32_t) std::max(0, std::atoi(need(i, "--mtp-hot-slots").c_str()));
        else if (a == "--mtp-proxy-vocab") cfg.mtp_proxy_vocab = (uint32_t) std::max(0, std::atoi(need(i, "--mtp-proxy-vocab").c_str()));
        else if (a == "--prefill-cold-stage") {
            const std::string v = need(i, "--prefill-cold-stage");
            cfg.prefill_cold_stage = (v != "0" && v != "off" && v != "false");
        } else if (a == "--bench-temp") bench_temp = (float) std::atof(need(i, "--bench-temp").c_str());
        else if (a == "--bench-top-p") bench_top_p = (float) std::atof(need(i, "--bench-top-p").c_str());
        else if (a == "--bench-min-p") bench_min_p = (float) std::atof(need(i, "--bench-min-p").c_str());
        else if (a == "--bench-seed") bench_seed = (uint64_t) std::strtoull(need(i, "--bench-seed").c_str(), nullptr, 10);
        else if (a == "--dump-tokens") bench_dump_tokens_path = need(i, "--dump-tokens");
        else if (a == "--bench-multi") bench_multi_path = need(i, "--bench-multi");
        else if (a == "--lang-guard") {
            const std::string lg = need(i, "--lang-guard");
            if (lg != "off" && lg != "0" && lg != "none") {
                std::fprintf(stderr, "[architec-m5] note: --lang-guard '%s' ignored (Language Guard is not supported on M5)\n", lg.c_str());
            }
        } else if (a == "--control-vector") {
            cfg.cvec_opts.files.push_back(archi_own::m5_cvec::M5CvecFileSpec{need(i, "--control-vector"), 1.0f});
        } else if (a == "--control-vector-scaled") {
            archi_own::m5_cvec::M5CvecFileSpec sp{};
            std::string perr;
            if (!archi_own::m5_cvec::parse_cvec_scaled_arg(need(i, "--control-vector-scaled"), sp, perr)) {
                std::fprintf(stderr, "architec-m5: %s\n", perr.c_str());
                return 2;
            }
            cfg.cvec_opts.files.push_back(std::move(sp));
        } else if (a == "--control-vector-layer-range") {
            cfg.cvec_opts.layer_start = std::atoi(need(i, "--control-vector-layer-range").c_str());
            cfg.cvec_opts.layer_end = std::atoi(need(i, "--control-vector-layer-range").c_str());
        } else if (a == "--control-vector-mode" || a == "--cvec-mode") {
            const std::string m = need(i, a.c_str());
            cfg.cvec_opts.mode = (m == "add") ? 1 : 0;
        } else if (a == "--control-vector-dir" || a == "--cvec-dir") {
            cfg.cvec_opts.dir = need(i, a.c_str());
        } else if (a == "--control-vector-scale2" || a == "--cvec-scale2") {
            cfg.cvec_opts.scale2 = (float) std::atof(need(i, a.c_str()).c_str());
            cfg.cvec_opts.scale2_set = true;
        } else if (a == "--control-vector-scale3" || a == "--cvec-scale3") {
            cfg.cvec_opts.scale3 = (float) std::atof(need(i, a.c_str()).c_str());
            cfg.cvec_opts.scale3_set = true;
        } else if (a == "--control-vector-scale4" || a == "--cvec-scale4") {
            cfg.cvec_opts.scale4 = (float) std::atof(need(i, a.c_str()).c_str());
            cfg.cvec_opts.scale4_set = true;
        } else if (a == "--control-vector-scale5" || a == "--cvec-scale5") {
            cfg.cvec_opts.scale5 = (float) std::atof(need(i, a.c_str()).c_str());
            cfg.cvec_opts.scale5_set = true;
        } else if (a == "--control-vector-scale6" || a == "--cvec-scale6") {
            cfg.cvec_opts.scale6 = (float) std::atof(need(i, a.c_str()).c_str());
            cfg.cvec_opts.scale6_set = true;
        } else if (a == "--cvec-tap-in") {
            cvec_tap_in = need(i, "--cvec-tap-in");
        } else if (a == "--cvec-tap-out") {
            cvec_tap_out = need(i, "--cvec-tap-out");
        } else if (a == "--cvec-tap-rollout") {
            cvec_tap_rollout = (uint32_t) std::max(0, std::atoi(need(i, "--cvec-tap-rollout").c_str()));
        } else if (a == "--cvec-tap-skip") {
            cvec_tap_skip = (uint32_t) std::max(0, std::atoi(need(i, "--cvec-tap-skip").c_str()));
        } else if (a == "--cvec-tap-post-think") {
            cvec_tap_post_think = (uint32_t) std::max(0, std::min(32, std::atoi(need(i, "--cvec-tap-post-think").c_str())));
        } else if (a == "--cvec-tap-with-cvec") {
            cvec_tap_with_cvec = true;
        } else if (a == "--cvec-tap-cvec-scale") {
            cvec_tap_cvec_scale = (float) std::atof(need(i, "--cvec-tap-cvec-scale").c_str());
        } else if (a == "--bench-decode") {
            bench_decode_file = need(i, "--bench-decode");
        } else if (a == "--bench-steps") {
            bench_steps = (uint32_t) std::max(1, std::atoi(need(i, "--bench-steps").c_str()));
        } else if (a == "--out-json") {
            out_json_path = need(i, "--out-json");
        } else if (a == "--version" || a == "-V") {
            std::printf("%s (ArcHitecture-M5 Mistral 5 Nano 95B-A7B MXFP4)\n", kArchitecM5Version);
            return 0;
        } else if (a == "--help" || a == "-h") {
            std::fprintf(stderr,
                "architec-m5 (Mistral 5 Nano / NemoChonk-95B-A7B-Preview standalone engine)\n"
                "  --model <path>         Path to 2-shard BF16-MXFP4 GGUF (shard 1 auto-discovers shard 2)\n"
                "  --max-context <N>      Max KV context length (default 32768)\n"
                "  --prefill-chunk <N>    Prefill chunk token size (default 256)\n"
                "  --l1-slots <N>         Override L1 VRAM MXFP4 expert slots (-1 = auto)\n"
                "  --trunk-precision <p>  Trunk 2D linear precision: fp8 (default) or bf16\n"
                "  --vram-min-free-mib N  Target free VRAM headroom in MiB (default 1250)\n"
                "  --eviction-guard on|off Enable/disable B70 VRAM eviction guard & WS trim (default on)\n"
                "  --no-eviction-guard    Alias for --eviction-guard off\n"
                "  --m5-gear-policy <p>   Speculative 4-Gear hysteresis policy: dynamic (default) or legacy\n"
                "  --expert-profile <p>   Load non-uniform MoE activation frequency JSON\n"
                "  --dump-expert-freq <p> Dump per-layer MoE activation counts JSON\n"
                "  --max-think-frac <f>   Thinking budget cap fraction of max_tokens (default 0.75, 0=off)\n"
                "  --no-graph             Disable SYCL Command Graph & doorbell overlap for T==1 decode\n"
                "  --pack-cache <path>    Fast-load pre-quantized/packed binary cache file\n"
                "  --cpu-threads <N>      CPU threads for AVX-512 cold MXFP4 experts (default 16)\n"
                "  --serve                Line-protocol IPC server mode\n"
                "  --control-vector*      Rank-1..6 3072d ControlVector options (block_end / branch_writes)\n"
                "  --cvec-tap-in/out      ACVI -> ACVT offline residual tap (hc_head_read weighted)\n"
                "  --cvec-tap-rollout <K> Rollout K greedy thinking tokens during cvec-tap (max 256, default 0)\n"
                "  --cvec-tap-skip <S>    Skip first S rollout tokens when averaging residuals (default 0)\n"
                "  --cvec-tap-post-think <N> Capture N post-[/THINK] answer tokens during rollout tap (default 6)\n"
                "  --cvec-tap-with-cvec   Keep loaded ControlVector active during cvec-tap (On-Policy steered tap)\n"
                "  --cvec-tap-cvec-scale <f> Request scale multiplier for --cvec-tap-with-cvec (default 1.0)\n"
                "  --tokens-file <p>      One-shot token-id generation (--max-new N --greedy)\n"
                "  --selftest             Run SYCL kernel smoke tests\n");
            return 0;
        }
    }

    if (selftest) return run_m5_selftest();

    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "architec-m5: --model is required (or use --selftest)\n");
        return 2;
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    archi_m5::M5Engine eng;
    std::string err;
    if (!eng.init(cfg, err)) {
        std::fprintf(stderr, "architec-m5: init failed: %s\n", err.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
    const auto& pl = eng.placement_plan();
    const char* graph_str = eng.use_graph() ? (eng.doorbell_enabled() ? "on(doorbell)" : "on") : "off";
    std::fprintf(stderr,
        "[architec-m5] loaded in %.1f ms | ver=%s | dev=%s | xmx=%s | evict_guard=%s | w_bf16=%llu B | graph=%s | dyn_l1=%s | spec=%s | mtp=%s | pf_stage=%s | ccd_cores=%d | pack_cache=%s | trunk=%s(out=%s) | L1=%u/%u slots (%.2f GiB) | HostCold=%u (%.2f GiB) | "
        "HostEmbd=%.2f GiB | VRAM_free=%llu MiB | profile=%s | cvec=%s\n",
        load_ms, kArchitecM5Version, eng.device_name().c_str(), eng.xmx_enabled() ? "on" : "off",
        eng.eviction_guard_armed() ? "on" : "off", (unsigned long long) eng.xmx_w_bf16_bytes(), graph_str,
        eng.dynamic_l1_enabled() ? "on" : "off",
        archi_own::m5_spec::m5_spec_mode_name(eng.effective_spec_mode()),
        eng.mtp_status().c_str(),
        eng.prefill_cold_stage_active() ? "on" : "off",
        eng.cpu_primary_l3_cores(),
        eng.pack_cache_status().c_str(), cfg.trunk_fp8 ? "fp8" : "bf16",
        (cfg.trunk_fp8 && cfg.trunk_fp8_output) ? "fp8" : "bf16",
        pl.l1_expert_slots, pl.total_expert_slots, (double) pl.l1_vram_bytes / (1024.0 * 1024.0 * 1024.0),
        pl.host_cold_expert_slots, (double) pl.host_cold_bytes / (1024.0 * 1024.0 * 1024.0),
        (double) pl.host_embd_bytes / (1024.0 * 1024.0 * 1024.0),
        (unsigned long long) eng.query_vram_free_mib(),
        cfg.expert_profile_path.empty() ? "uniform" : cfg.expert_profile_path.c_str(),
        eng.cvec_info_summary().c_str());

    if (!cvec_tap_in.empty() || !cvec_tap_out.empty()) {
        if (cvec_tap_in.empty() || cvec_tap_out.empty()) {
            std::fprintf(stderr, "architec-m5: both --cvec-tap-in and --cvec-tap-out must be set\n");
            return 2;
        }
        if (!eng.run_cvec_tap(cvec_tap_in, cvec_tap_out, err, cvec_tap_rollout, cvec_tap_skip, cvec_tap_post_think,
                              cvec_tap_with_cvec, cvec_tap_cvec_scale)) {
            std::fprintf(stderr, "architec-m5 cvec-tap failed: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[architec-m5] cvec-tap OK (rollout=%u skip=%u post_think=%u with_cvec=%d) -> %s\n",
                     cvec_tap_rollout, cvec_tap_skip, cvec_tap_post_think, cvec_tap_with_cvec ? 1 : 0, cvec_tap_out.c_str());
        return 0;
    }

    if (!tokens_file.empty()) {
        std::vector<int32_t> toks;
        if (!load_int_list(tokens_file, toks, err)) {
            std::fprintf(stderr, "architec-m5: %s\n", err.c_str());
            return 1;
        }
        archi_m5::M5SamplingParams sp{};
        sp.temperature = cli_greedy ? 0.0f : 1.0f;
        std::atomic<bool> stop_flag{false};
        archi_m5::M5GenStats st{};
        std::vector<int32_t> gen_ids;
        gen_ids.reserve(cli_max_new);
        const std::vector<int32_t> eos_ids = {eng.hparams().eos_token_id};
        eng.set_turn_checkpoint(false);
        if (!eng.run_serve_generation(
                toks, cli_max_new, sp, eos_ids, stop_flag, nullptr,
                [&](int32_t tid) { gen_ids.push_back(tid); }, st, err)) {
            std::fprintf(stderr, "architec-m5 tokens-file generate failed: %s\n", err.c_str());
            return 1;
        }
        std::fputs("output  :", stdout);
        for (int32_t tid : gen_ids) std::printf(" %d", (int) tid);
        std::fputs("\n", stdout);
        std::fflush(stdout);
        return 0;
    }

    if (!bench_decode_file.empty()) {
        std::vector<int32_t> toks;
        if (!load_int_list(bench_decode_file, toks, err)) {
            std::fprintf(stderr, "architec-m5: %s\n", err.c_str());
            return 1;
        }
        archi_m5::M5SamplingParams sp{};
        sp.temperature = bench_temp;
        sp.top_p = bench_top_p;
        sp.min_p = bench_min_p;
        sp.seed = bench_seed;
        std::atomic<bool> stop_flag{false};
        archi_m5::M5GenStats st{};
        std::vector<int32_t> gen_toks;
        gen_toks.reserve(bench_steps);
        eng.set_turn_checkpoint(false);
        if (!eng.run_serve_generation(toks, bench_steps, sp, {}, stop_flag, nullptr,
                                      [&](int32_t tid) { gen_toks.push_back(tid); }, st, err)) {
            std::fprintf(stderr, "architec-m5 bench failed: %s\n", err.c_str());
            return 1;
        }
        if (!bench_dump_tokens_path.empty()) {
            std::ofstream tf(bench_dump_tokens_path);
            for (size_t ti = 0; ti < gen_toks.size(); ++ti) {
                if (ti > 0u) tf << ' ';
                tf << gen_toks[ti];
            }
            tf << '\n';
        }
        const double pp_ts = (st.prefill_ms > 0.0) ? ((double) st.prompt_tokens * 1000.0 / st.prefill_ms) : 0.0;
        const uint32_t dec_n = (st.generated_tokens > 1u) ? (st.generated_tokens - 1u) : 1u;
        const double dec_ts = (st.decode_ms > 0.0) ? ((double) dec_n * 1000.0 / st.decode_ms) : 0.0;
        const uint64_t tot_lookups = st.l1_hits + st.cpu_cold_hits;
        const double l1_hr = (tot_lookups > 0u) ? ((double) st.l1_hits / (double) tot_lookups) : 0.0;
        const double mean_acc = (st.spec_rounds > 0u) ? ((double) (st.spec_accepted + st.spec_rounds) / (double) st.spec_rounds) : 1.0;
        std::fprintf(stderr,
            "[architec-m5 bench] prompt=%u (%.1f ms, %.2f tok/s) | decode=%u (%.1f ms, %.2f tok/s) | "
            "L1_hits=%llu Cold_hits=%llu (l1_hit_rate=%.4f, dyn_swaps=%llu, pf_staged=%llu) | "
            "spec=%s rounds=%llu drafted=%llu acc=%llu mean_len=%.2f look=%llu/%llu mtp=%llu/%llu geardown=%llu\n",
            st.prompt_tokens, st.prefill_ms, pp_ts, st.generated_tokens, st.decode_ms, dec_ts,
            (unsigned long long) st.l1_hits, (unsigned long long) st.cpu_cold_hits, l1_hr,
            (unsigned long long) st.dyn_l1_swaps, (unsigned long long) st.prefill_cold_staged_experts,
            archi_own::m5_spec::m5_spec_mode_name(eng.effective_spec_mode()),
            (unsigned long long) st.spec_rounds, (unsigned long long) st.spec_drafted,
            (unsigned long long) st.spec_accepted, mean_acc,
            (unsigned long long) st.spec_look_accepted, (unsigned long long) st.spec_look_rounds,
            (unsigned long long) st.spec_mtp_accepted, (unsigned long long) st.spec_mtp_rounds,
            (unsigned long long) st.spec_geardown_steps);
        if (cfg.profile_stages) {
            const auto& spf = eng.stage_profile();
            const double p_den = spf.prefill_calls ? 1.0 : 1.0;
            const double d_den = spf.decode_calls ? (double) spf.decode_calls : 1.0;
            const double pf_tot = spf.pf_embd_ms + spf.pf_router_ms + spf.pf_gdp_ms + spf.pf_dsa_ms +
                                  spf.pf_dense_ms + spf.pf_shared_ms + spf.pf_l1_ms + spf.pf_cold_ms +
                                  spf.pf_tail_ms + spf.pf_cvec_ms + spf.pf_head_ms;
            const double dc_tot = spf.dc_embd_ms + spf.dc_router_ms + spf.dc_gdp_ms + spf.dc_dsa_ms +
                                  spf.dc_dense_ms + spf.dc_shared_ms + spf.dc_l1_ms + spf.dc_cold_ms +
                                  spf.dc_tail_ms + spf.dc_cvec_ms + spf.dc_head_ms;
            (void) p_den;
            std::fprintf(stderr,
                "[m5-profile PREFILL] calls=%llu toks=%llu total=%.1f ms | embd=%.1f router=%.1f gdp=%.1f "
                "dsa=%.1f dense=%.1f shared=%.1f l1=%.1f cold=%.1f tail=%.1f cvec=%.1f head=%.1f\n",
                (unsigned long long) spf.prefill_calls, (unsigned long long) spf.prefill_tokens, pf_tot,
                spf.pf_embd_ms, spf.pf_router_ms, spf.pf_gdp_ms, spf.pf_dsa_ms, spf.pf_dense_ms,
                spf.pf_shared_ms, spf.pf_l1_ms, spf.pf_cold_ms, spf.pf_tail_ms, spf.pf_cvec_ms, spf.pf_head_ms);
            std::fprintf(stderr,
                "[m5-profile DECODE ] steps=%llu avg=%.2f ms/tok | embd=%.2f router=%.2f gdp=%.2f "
                "dsa=%.2f dense=%.2f shared+l1=%.2f cold=%.2f tail=%.2f cvec=%.2f head=%.2f\n",
                (unsigned long long) spf.decode_calls, dc_tot / d_den,
                spf.dc_embd_ms / d_den, spf.dc_router_ms / d_den, spf.dc_gdp_ms / d_den,
                spf.dc_dsa_ms / d_den, spf.dc_dense_ms / d_den,
                (spf.dc_shared_ms + spf.dc_l1_ms) / d_den, spf.dc_cold_ms / d_den,
                spf.dc_tail_ms / d_den, spf.dc_cvec_ms / d_den, spf.dc_head_ms / d_den);
        }
        if (!out_json_path.empty()) {
            const double vf_avg_ms = (st.verify_graph_rounds > 0u) ? (st.verify_graph_ms / (double) st.verify_graph_rounds) : 0.0;
            const double p0_cr = (st.spec_mtp_pos_cond_trials[0] > 0u) ? ((double) st.spec_mtp_pos_accepted[0] / (double) st.spec_mtp_pos_cond_trials[0]) : 0.0;
            const double p1_cr = (st.spec_mtp_pos_cond_trials[1] > 0u) ? ((double) st.spec_mtp_pos_accepted[1] / (double) st.spec_mtp_pos_cond_trials[1]) : 0.0;
            const double p2_cr = (st.spec_mtp_pos_cond_trials[2] > 0u) ? ((double) st.spec_mtp_pos_accepted[2] / (double) st.spec_mtp_pos_cond_trials[2]) : 0.0;
            std::ofstream jf(out_json_path);
            jf << "{\n"
               << "  \"load_ms\": " << load_ms << ",\n"
               << "  \"trunk_precision\": \"" << (cfg.trunk_fp8 ? "fp8" : "bf16") << "\",\n"
               << "  \"prompt_tokens\": " << st.prompt_tokens << ",\n"
               << "  \"prefill_ms\": " << st.prefill_ms << ",\n"
               << "  \"prefill_tok_s\": " << pp_ts << ",\n"
               << "  \"generated_tokens\": " << st.generated_tokens << ",\n"
               << "  \"decode_ms\": " << st.decode_ms << ",\n"
               << "  \"decode_tok_s\": " << dec_ts << ",\n"
               << "  \"l1_slots\": " << pl.l1_expert_slots << ",\n"
               << "  \"total_slots\": " << pl.total_expert_slots << ",\n"
               << "  \"l1_hits\": " << st.l1_hits << ",\n"
               << "  \"cpu_cold_hits\": " << st.cpu_cold_hits << ",\n"
               << "  \"l1_hit_rate\": " << l1_hr << ",\n"
               << "  \"dyn_l1\": " << (eng.dynamic_l1_enabled() ? "true" : "false") << ",\n"
               << "  \"dyn_l1_swaps\": " << st.dyn_l1_swaps << ",\n"
               << "  \"prefill_cold_staged_experts\": " << st.prefill_cold_staged_experts << ",\n"
               << "  \"spec_mode\": \"" << archi_own::m5_spec::m5_spec_mode_name(eng.effective_spec_mode()) << "\",\n"
               << "  \"mtp_status\": \"" << eng.mtp_status() << "\",\n"
               << "  \"mtp_moe_mode\": \"" << archi_own::m5_mtp::m5_mtp_moe_mode_name(eng.mtp_moe_mode()) << "\",\n"
               << "  \"spec_rounds\": " << st.spec_rounds << ",\n"
               << "  \"spec_drafted\": " << st.spec_drafted << ",\n"
               << "  \"spec_accepted\": " << st.spec_accepted << ",\n"
               << "  \"spec_look_rounds\": " << st.spec_look_rounds << ",\n"
               << "  \"spec_look_accepted\": " << st.spec_look_accepted << ",\n"
               << "  \"spec_mtp_rounds\": " << st.spec_mtp_rounds << ",\n"
               << "  \"spec_mtp_accepted\": " << st.spec_mtp_accepted << ",\n"
               << "  \"mtp_pos_drafted\": [" << st.spec_mtp_pos_drafted[0] << ", " << st.spec_mtp_pos_drafted[1] << ", " << st.spec_mtp_pos_drafted[2] << "],\n"
               << "  \"mtp_pos_cond_trials\": [" << st.spec_mtp_pos_cond_trials[0] << ", " << st.spec_mtp_pos_cond_trials[1] << ", " << st.spec_mtp_pos_cond_trials[2] << "],\n"
               << "  \"mtp_pos_accepted\": [" << st.spec_mtp_pos_accepted[0] << ", " << st.spec_mtp_pos_accepted[1] << ", " << st.spec_mtp_pos_accepted[2] << "],\n"
               << "  \"mtp_pos_cond_rates\": [" << p0_cr << ", " << p1_cr << ", " << p2_cr << "],\n"
               << "  \"verify_graph_rounds\": " << st.verify_graph_rounds << ",\n"
               << "  \"verify_graph_ms\": " << st.verify_graph_ms << ",\n"
               << "  \"verify_graph_avg_ms\": " << vf_avg_ms << ",\n"
               << "  \"mean_accepted_len\": " << mean_acc << ",\n"
               << "  \"spec_geardown_steps\": " << st.spec_geardown_steps << ",\n"
               << "  \"gear_policy\": \"" << archi_own::m5_spec::m5_gear_policy_name(eng.gear_policy()) << "\",\n"
               << "  \"gear_rounds\": [" << st.gear_rounds[0] << ", " << st.gear_rounds[1] << ", " << st.gear_rounds[2] << ", " << st.gear_rounds[3] << "],\n"
               << "  \"temperature\": " << bench_temp << ",\n"
               << "  \"eviction_guard\": " << (eng.eviction_guard_armed() ? "true" : "false") << ",\n"
               << "  \"xmx_w_bf16_bytes\": " << eng.xmx_w_bf16_bytes() << ",\n"
               << "  \"vram_free_min_mib\": " << st.vram_free_min_mib << ",\n"
               << "  \"vram_free_mib\": " << eng.query_vram_free_mib() << "\n"
               << "}\n";
        }
        return 0;
    }

    if (!bench_multi_path.empty()) {
        std::ifstream mf(bench_multi_path);
        if (!mf) {
            std::fprintf(stderr, "architec-m5: cannot open --bench-multi manifest: %s\n", bench_multi_path.c_str());
            return 1;
        }
        {
            const auto t_pw0 = std::chrono::steady_clock::now();
            const uint32_t n_pw = eng.prewarm_graphs(/*include_sparse=*/true);
            const double pw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pw0).count();
            std::fprintf(stderr, "[architec-m5 multi:prewarm] recorded %u SYCL graphs (T=1 & W=2..5) in %.1f ms\n", n_pw, pw_ms);
        }
        std::string line;
        while (std::getline(mf, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::vector<std::string> cols;
            size_t p0 = 0u;
            while (true) {
                const size_t tab = line.find('\t', p0);
                if (tab == std::string::npos) { cols.push_back(line.substr(p0)); break; }
                cols.push_back(line.substr(p0, tab - p0));
                p0 = tab + 1u;
            }
            if (cols.size() < 13u) {
                std::fprintf(stderr, "architec-m5: malformed --bench-multi row (need 13 tab cols): %s\n", line.c_str());
                return 2;
            }
            const std::string& rname = cols[0];
            const std::string& tok_p = cols[1];
            const uint32_t rsteps = (uint32_t) std::max(1, std::atoi(cols[2].c_str()));
            archi_own::m5_spec::M5SpecMode rspec = archi_own::m5_spec::M5SpecMode::Off;
            if (!archi_own::m5_spec::parse_m5_spec_mode(cols[3], rspec)) {
                std::fprintf(stderr, "architec-m5: invalid spec_mode '%s' in %s\n", cols[3].c_str(), rname.c_str());
                return 2;
            }
            const bool rdyn = (cols[4] != "0" && cols[4] != "off" && cols[4] != "false");
            const bool rpf  = (cols[5] != "0" && cols[5] != "off" && cols[5] != "false");
            const bool rcv  = (cols[6] != "0" && cols[6] != "off" && cols[6] != "false");
            const float rtemp = (float) std::atof(cols[7].c_str());
            const float rtopp = (float) std::atof(cols[8].c_str());
            const float rminp = (float) std::atof(cols[9].c_str());
            const uint64_t rseed = (uint64_t) std::strtoull(cols[10].c_str(), nullptr, 10);
            const std::string& rjson = cols[11];
            const std::string& rdump = cols[12];
            archi_own::m5_mtp::M5MtpMoeMode rmoe = cfg.mtp_moe_mode;
            if (cols.size() >= 14u && !cols[13].empty() && cols[13] != "-") {
                if (!archi_own::m5_mtp::parse_m5_mtp_moe_mode(cols[13], rmoe)) {
                    std::fprintf(stderr, "architec-m5: invalid mtp_moe_mode '%s' in %s\n", cols[13].c_str(), rname.c_str());
                    return 2;
                }
            }
            const uint32_t rdraft_k = (cols.size() >= 15u && !cols[14].empty() && cols[14] != "-")
                                          ? (uint32_t) std::max(1, std::min(4, std::atoi(cols[14].c_str())))
                                          : cfg.mtp_draft_k;
            const float rconf_min = (cols.size() >= 16u && !cols[15].empty() && cols[15] != "-")
                                        ? (float) std::max(0.0, std::min(1.0, std::atof(cols[15].c_str())))
                                        : cfg.mtp_tau_stop;
            archi_own::m5_spec::M5GearPolicy rgear = cfg.gear_policy;
            if (cols.size() >= 17u && !cols[16].empty() && cols[16] != "-") {
                if (!archi_own::m5_spec::parse_m5_gear_policy(cols[16], rgear)) {
                    std::fprintf(stderr, "architec-m5: invalid gear_policy '%s' in %s\n", cols[16].c_str(), rname.c_str());
                    return 2;
                }
            }

            std::vector<int32_t> toks;
            if (!load_int_list(tok_p, toks, err)) {
                std::fprintf(stderr, "architec-m5: %s: %s\n", rname.c_str(), err.c_str());
                return 1;
            }
            eng.set_spec_mode_runtime(rspec);
            eng.set_mtp_moe_mode(rmoe);
            eng.set_mtp_draft_k(rdraft_k);
            eng.set_mtp_conf_min(rconf_min);
            eng.set_gear_policy_runtime(rgear);
            eng.set_dynamic_l1_runtime(rdyn);
            eng.set_prefill_cold_stage_runtime(rpf);
            eng.set_cvec_request(rcv && eng.has_cvec(), 1.0f, 1.0f);
            eng.set_turn_checkpoint(false);
            eng.reset_state();

            archi_m5::M5SamplingParams sp{};
            sp.temperature = rtemp;
            sp.top_p = rtopp;
            sp.min_p = rminp;
            sp.seed = rseed;
            std::atomic<bool> stop_flag{false};
            archi_m5::M5GenStats st{};
            std::vector<int32_t> gen_toks;
            gen_toks.reserve(rsteps);
            if (!eng.run_serve_generation(toks, rsteps, sp, {}, stop_flag, nullptr,
                                          [&](int32_t tid) { gen_toks.push_back(tid); }, st, err)) {
                std::fprintf(stderr, "architec-m5 bench-multi [%s] failed: %s\n", rname.c_str(), err.c_str());
                return 1;
            }
            if (!rdump.empty() && rdump != "-") {
                std::ofstream tf(rdump);
                for (size_t ti = 0; ti < gen_toks.size(); ++ti) {
                    if (ti > 0u) tf << ' ';
                    tf << gen_toks[ti];
                }
                tf << '\n';
            }
            const double pp_ts = (st.prefill_ms > 0.0) ? ((double) st.prompt_tokens * 1000.0 / st.prefill_ms) : 0.0;
            const uint32_t dec_n = (st.generated_tokens > 1u) ? (st.generated_tokens - 1u) : 1u;
            const double dec_ts = (st.decode_ms > 0.0) ? ((double) dec_n * 1000.0 / st.decode_ms) : 0.0;
            const uint64_t tot_lookups = st.l1_hits + st.cpu_cold_hits;
            const double l1_hr = (tot_lookups > 0u) ? ((double) st.l1_hits / (double) tot_lookups) : 0.0;
            const double mean_acc = (st.spec_rounds > 0u) ? ((double) (st.spec_accepted + st.spec_rounds) / (double) st.spec_rounds) : 1.0;
            const double vf_avg_ms = (st.verify_graph_rounds > 0u) ? (st.verify_graph_ms / (double) st.verify_graph_rounds) : 0.0;
            const double p0_cr = (st.spec_mtp_pos_cond_trials[0] > 0u) ? ((double) st.spec_mtp_pos_accepted[0] / (double) st.spec_mtp_pos_cond_trials[0]) : 0.0;
            const double p1_cr = (st.spec_mtp_pos_cond_trials[1] > 0u) ? ((double) st.spec_mtp_pos_accepted[1] / (double) st.spec_mtp_pos_cond_trials[1]) : 0.0;
            const double p2_cr = (st.spec_mtp_pos_cond_trials[2] > 0u) ? ((double) st.spec_mtp_pos_accepted[2] / (double) st.spec_mtp_pos_cond_trials[2]) : 0.0;
            std::fprintf(stderr,
                "[architec-m5 multi:%s] pf=%u(%.1f tok/s) dec=%u(%.2f tok/s) l1_hr=%.4f "
                "spec=%s(%s,%s) acc=%.2f g=(%llu/%llu/%llu/%llu) look=%llu/%llu mtp=%llu/%llu pos=(%.2f/%.2f/%.2f) vf=%.2fms(%llu) gd=%llu vram=%lluMiB\n",
                rname.c_str(), st.prompt_tokens, pp_ts, st.generated_tokens, dec_ts, l1_hr,
                archi_own::m5_spec::m5_spec_mode_name(eng.effective_spec_mode()),
                archi_own::m5_mtp::m5_mtp_moe_mode_name(eng.mtp_moe_mode()),
                archi_own::m5_spec::m5_gear_policy_name(eng.gear_policy()), mean_acc,
                (unsigned long long) st.gear_rounds[0], (unsigned long long) st.gear_rounds[1],
                (unsigned long long) st.gear_rounds[2], (unsigned long long) st.gear_rounds[3],
                (unsigned long long) st.spec_look_accepted, (unsigned long long) st.spec_look_rounds,
                (unsigned long long) st.spec_mtp_accepted, (unsigned long long) st.spec_mtp_rounds,
                p0_cr, p1_cr, p2_cr, vf_avg_ms, (unsigned long long) st.verify_graph_rounds,
                (unsigned long long) st.spec_geardown_steps, (unsigned long long) eng.query_vram_free_mib());
            std::ofstream jf(rjson);
            jf << "{\n"
               << "  \"name\": \"" << rname << "\",\n"
               << "  \"load_ms\": " << load_ms << ",\n"
               << "  \"trunk_precision\": \"" << (cfg.trunk_fp8 ? "fp8" : "bf16") << "\",\n"
               << "  \"prompt_tokens\": " << st.prompt_tokens << ",\n"
               << "  \"prefill_ms\": " << st.prefill_ms << ",\n"
               << "  \"prefill_tok_s\": " << pp_ts << ",\n"
               << "  \"generated_tokens\": " << st.generated_tokens << ",\n"
               << "  \"decode_ms\": " << st.decode_ms << ",\n"
               << "  \"decode_tok_s\": " << dec_ts << ",\n"
               << "  \"l1_slots\": " << pl.l1_expert_slots << ",\n"
               << "  \"total_slots\": " << pl.total_expert_slots << ",\n"
               << "  \"l1_hits\": " << st.l1_hits << ",\n"
               << "  \"cpu_cold_hits\": " << st.cpu_cold_hits << ",\n"
               << "  \"l1_hit_rate\": " << l1_hr << ",\n"
               << "  \"dyn_l1\": " << (eng.dynamic_l1_enabled() ? "true" : "false") << ",\n"
               << "  \"dyn_l1_swaps\": " << st.dyn_l1_swaps << ",\n"
               << "  \"prefill_cold_staged_experts\": " << st.prefill_cold_staged_experts << ",\n"
               << "  \"spec_mode\": \"" << archi_own::m5_spec::m5_spec_mode_name(eng.effective_spec_mode()) << "\",\n"
               << "  \"mtp_status\": \"" << eng.mtp_status() << "\",\n"
               << "  \"mtp_moe_mode\": \"" << archi_own::m5_mtp::m5_mtp_moe_mode_name(eng.mtp_moe_mode()) << "\",\n"
               << "  \"spec_rounds\": " << st.spec_rounds << ",\n"
               << "  \"spec_drafted\": " << st.spec_drafted << ",\n"
               << "  \"spec_accepted\": " << st.spec_accepted << ",\n"
               << "  \"spec_look_rounds\": " << st.spec_look_rounds << ",\n"
               << "  \"spec_look_accepted\": " << st.spec_look_accepted << ",\n"
               << "  \"spec_mtp_rounds\": " << st.spec_mtp_rounds << ",\n"
               << "  \"spec_mtp_accepted\": " << st.spec_mtp_accepted << ",\n"
               << "  \"mtp_pos_drafted\": [" << st.spec_mtp_pos_drafted[0] << ", " << st.spec_mtp_pos_drafted[1] << ", " << st.spec_mtp_pos_drafted[2] << "],\n"
               << "  \"mtp_pos_cond_trials\": [" << st.spec_mtp_pos_cond_trials[0] << ", " << st.spec_mtp_pos_cond_trials[1] << ", " << st.spec_mtp_pos_cond_trials[2] << "],\n"
               << "  \"mtp_pos_accepted\": [" << st.spec_mtp_pos_accepted[0] << ", " << st.spec_mtp_pos_accepted[1] << ", " << st.spec_mtp_pos_accepted[2] << "],\n"
               << "  \"mtp_pos_cond_rates\": [" << p0_cr << ", " << p1_cr << ", " << p2_cr << "],\n"
               << "  \"verify_graph_rounds\": " << st.verify_graph_rounds << ",\n"
               << "  \"verify_graph_ms\": " << st.verify_graph_ms << ",\n"
               << "  \"verify_graph_avg_ms\": " << vf_avg_ms << ",\n"
               << "  \"mean_accepted_len\": " << mean_acc << ",\n"
               << "  \"spec_geardown_steps\": " << st.spec_geardown_steps << ",\n"
               << "  \"gear_policy\": \"" << archi_own::m5_spec::m5_gear_policy_name(eng.gear_policy()) << "\",\n"
               << "  \"gear_rounds\": [" << st.gear_rounds[0] << ", " << st.gear_rounds[1] << ", " << st.gear_rounds[2] << ", " << st.gear_rounds[3] << "],\n"
               << "  \"cvec_on\": " << ((rcv && eng.has_cvec()) ? "true" : "false") << ",\n"
               << "  \"temperature\": " << rtemp << ",\n"
               << "  \"eviction_guard\": " << (eng.eviction_guard_armed() ? "true" : "false") << ",\n"
               << "  \"xmx_w_bf16_bytes\": " << eng.xmx_w_bf16_bytes() << ",\n"
               << "  \"vram_free_min_mib\": " << st.vram_free_min_mib << ",\n"
               << "  \"vram_free_mib\": " << eng.query_vram_free_mib() << "\n"
               << "}\n";
        }
        return 0;
    }

    if (serve) return run_m5_serve_loop(eng);

    std::fprintf(stderr, "architec-m5: specify --serve, --bench-decode, --cvec-tap-in/out, or --selftest\n");
    return 0;
}
