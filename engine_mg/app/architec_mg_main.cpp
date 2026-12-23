// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/app/architec_mg_main.cpp - Standalone CLI engine `architec-mg.exe` for
// ArcHitecture-MG (Meta Muse Glimmer 1.5 30B Dense + 39:13 Hybrid SWA/Global SYCL engine).
//
// Modes:
//   * --version                                : Print engine version string
//   * --selftest                               : Full Xe2 SYCL kernel & Hybrid SWA/Global parity smoke test
//   * --eviction-guard-selftest                : Verify AD-492 B70 dead-man & eviction guard triggers (injectable)
//   * --inspect <model.gguf>                   : Parse GGUF metadata, layer map, and KV cache budget
//   * --bench-decode <model.gguf> [options]    : Benchmark Prefill + Decode throughput (Graph ON/OFF)
//   * --generate <model.gguf> --tokens <csv>   : Deterministic (T=0.0) or sampled token generation
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../core/mg_engine.hpp"

namespace {

inline constexpr const char* kArchitecMgVersion = "architec-mg-1.16.4";

void print_usage() {
    std::fprintf(stderr,
                 "Usage: architec-mg [options]\n"
                 "  --version\n"
                 "  --selftest\n"
                 "  --eviction-guard-selftest\n"
                 "  --inspect <model.gguf>\n"
                 "  --bench-decode <model.gguf> [--ctx N] [--prompt-len N] [--gen N] [--prefill-chunk N] [--no-graph]\n"
                 "      [--dflash <dflash.gguf>] [--draft-gear <auto|off|k4|k7|k15>] [--json]\n"
                 "  --generate <model.gguf> --tokens <id,id,...> [--mmproj <mmproj-BF16.gguf>] [--image <file>]...\n"
                 "      [--dflash <dflash.gguf>] [--draft-gear <auto|off|k4|k7|k15>]\n"
                 "      [--image-max-tokens N] [--max-tokens N] [--temp F] [--top-p F] [--top-k N] [--ctx N] [--no-graph] [--dump-logits <f32.bin>] [--json]\n"
                 "  --serve --model <model.gguf> [--mmproj <mmproj-BF16.gguf>] [--dflash <dflash.gguf>] [--draft-gear <auto|off|k4|k7|k15>]\n"
                 "      [--image-max-tokens N] [--ctx N] [--prefill-chunk N]\n"
                 "  --cvec-tap <model.gguf> --cvec-tap-in <in.acvi> --cvec-tap-out <out.acvt>\n"
                 "      [--cvec-tap-kind <prompt_end|think_end>] [--cvec-tap-with-cvec]\n"
                 "      [--cvec-tap-think-end-tok <csv>] [--cvec-tap-max-rollout N] [--ctx N]\n"
                 "  Dual-Mode ControlVector options (usable with --bench-decode / --generate / --cvec-tap / --serve):\n"
                 "      [--cvec <cvec.gguf>] [--cvec-mode <off|additive_rms|project_orth>]\n"
                 "      [--cvec-target <auto|branch_writes|block_end>] [--cvec-scale F] [--cvec-layers <lo-hi>] [--cvec-max-rank N]\n");
}

bool decode_base64(const std::string& in, std::vector<uint8_t>& out) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63, 52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14, 15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40, 41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((in.size() * 3u) / 4u);
    uint32_t val = 0u;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\r' || c == '\n' || c == '\t') continue;
        const int8_t d = kDec[c];
        if (d == -2) break;
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return true;
}

bool parse_csv_tokens(const std::string& arg, std::vector<int32_t>& out) {
    out.clear();
    std::string s = arg;
    std::ifstream f(arg);
    if (f) {
        s.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }
    for (char& ch : s) {
        if (ch == ',' || ch == '[' || ch == ']' || ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
    }
    std::istringstream iss(s);
    int64_t v = 0;
    while (iss >> v) out.push_back(static_cast<int32_t>(v));
    return !out.empty();
}

uint16_t f32_to_f16_host(float f) noexcept {
    sycl::half h = static_cast<sycl::half>(f);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

void write_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

/// Builds deterministic synthetic Q4_K weight rows [N, K] (K multiple of 256) for kernel parity tests.
std::vector<uint8_t> make_synth_q4k(uint32_t N, uint32_t K, uint32_t seed) {
    const uint32_t nb = K / 256u;
    std::vector<uint8_t> buf(static_cast<size_t>(N) * nb * 144u, 0u);
    uint32_t st = seed ^ 0xA5A55A5Au;
    auto next_u32 = [&]() -> uint32_t {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        return st;
    };
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t b = 0u; b < nb; ++b) {
            uint8_t* blk = buf.data() + (static_cast<size_t>(r) * nb + b) * 144u;
            const float d = 0.01f + 0.005f * static_cast<float>(next_u32() & 7u);
            const float dm = 0.005f + 0.002f * static_cast<float>(next_u32() & 7u);
            write_u16_le(blk + 0u, f32_to_f16_host(d));
            write_u16_le(blk + 2u, f32_to_f16_host(dm));
            for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(next_u32() & 0xFFu);
            for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(next_u32() & 0xFFu);
        }
    }
    return buf;
}

std::vector<uint8_t> make_synth_q80(uint32_t N, uint32_t K, uint32_t seed) {
    const uint32_t nb = K / 32u;
    std::vector<uint8_t> buf(static_cast<size_t>(N) * nb * 34u, 0u);
    uint32_t st = seed ^ 0x13579BDFu;
    auto next_u32 = [&]() -> uint32_t {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        return st;
    };
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t b = 0u; b < nb; ++b) {
            uint8_t* blk = buf.data() + (static_cast<size_t>(r) * nb + b) * 34u;
            const float d = 0.008f + 0.003f * static_cast<float>(next_u32() & 7u);
            write_u16_le(blk, f32_to_f16_host(d));
            for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>((next_u32() % 121u) - 60));
        }
    }
    return buf;
}

int run_eviction_guard_selftest() {
    using namespace archi_own::eviction_guard_b70;
    struct FakeOs {
        uint64_t now = 1000u;
        bool terminated = false;
        uint32_t exit_code = 0u;
    } fake{};

    EvictionGuardConfig cfg{};
    cfg.enabled = true;
    cfg.deadman_ms = 5000u; // 5-second dead-man switch
    GuardOsOps ops{};
    ops.ctx = &fake;
    ops.now_ms = [](void* c) -> uint64_t { return static_cast<FakeOs*>(c)->now; };
    ops.sample_mem = [](void*) -> MemSnapshot { return MemSnapshot{4ull << 30, 32ull << 30, 48ull << 30, true}; };
    ops.terminate = [](void* c, uint32_t code) {
        auto* f = static_cast<FakeOs*>(c);
        f->terminated = true;
        f->exit_code = code;
    };

    EvictionGuard guard(cfg, ops);
    guard.arm(false);
    fake.now = 4500u;
    if (guard.evaluate_once() != TriggerReason::None) {
        std::fprintf(stderr, "[mg-evict-selftest] FAIL premature trigger at 3.5s\n");
        return 1;
    }
    fake.now = 6200u; // 5.2s idle -> must trigger DeadmanTimeout (0xE000004D)
    const auto r = guard.evaluate_once();
    if (r != TriggerReason::DeadmanTimeout) {
        std::fprintf(stderr, "[mg-evict-selftest] FAIL expected DeadmanTimeout, got %d\n", static_cast<int>(r));
        return 1;
    }
    std::fprintf(stderr, "[mg-evict-selftest] [PASS] AD-492 5s dead-man guard verified (exit_code=0x%08X)\n", cfg.exit_code);
    return 0;
}

int run_mg_selftest() {
    using namespace archi_mg;
    using namespace archi_mg::kernels;

    if (run_eviction_guard_selftest() != 0) return 1;

    try {
        auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
        sycl::queue q(dev, sycl::property::queue::in_order{});
        const bool xmx_on = detail_mg_q::mg_device_supports_bf16_xmx(dev);
        std::fprintf(stderr, "[mg-selftest] device=%s xmx=%s\n",
                     dev.get_info<sycl::info::device::name>().c_str(), xmx_on ? "ON" : "OFF");

        // 1. Weightless Embedding RMSNorm + Sandwich Post-RMSNorm (eps=1e-8) + Residual Add parity
        {
            const uint32_t T = 4u, D = 256u;
            std::vector<float> x(T * D), b(T * D), w(D);
            for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.13f);
            for (size_t i = 0; i < b.size(); ++i) b[i] = std::cos(static_cast<float>(i) * 0.17f) * 0.4f;
            for (uint32_t d = 0; d < D; ++d) w[d] = quantize_bf16_one_plus_w(0.05f * std::sin(static_cast<float>(d)));

            std::vector<float> y_cpu(T * D), r_cpu = x;
            mg_rmsnorm_cpu(x.data(), nullptr, y_cpu.data(), T, D, kMgDefaultRmsNormEps);
            mg_post_rmsnorm_residual_add_cpu(b.data(), w.data(), r_cpu.data(), T, D, kMgDefaultPostNormEps);

            float* dx = sycl::malloc_device<float>(T * D, q);
            float* db = sycl::malloc_device<float>(T * D, q);
            float* dw = sycl::malloc_device<float>(D, q);
            float* dy = sycl::malloc_device<float>(T * D, q);
            q.memcpy(dx, x.data(), T * D * sizeof(float));
            q.memcpy(db, b.data(), T * D * sizeof(float));
            q.memcpy(dw, w.data(), D * sizeof(float));

            launch_mg_rmsnorm(q, dx, nullptr, dy, T, D, kMgDefaultRmsNormEps);
            launch_mg_post_rmsnorm_residual_add(q, db, dw, dx, T, D, kMgDefaultPostNormEps);

            std::vector<float> y_gpu(T * D), r_gpu(T * D);
            q.memcpy(y_gpu.data(), dy, T * D * sizeof(float));
            q.memcpy(r_gpu.data(), dx, T * D * sizeof(float)).wait();
            sycl::free(dx, q); sycl::free(db, q); sycl::free(dw, q); sycl::free(dy, q);

            float max_err = 0.0f;
            for (size_t i = 0; i < y_cpu.size(); ++i) {
                max_err = (std::max)(max_err, std::fabs(y_cpu[i] - y_gpu[i]));
                max_err = (std::max)(max_err, std::fabs(r_cpu[i] - r_gpu[i]));
            }
            if (max_err > 1e-5f) {
                std::fprintf(stderr, "[mg-selftest] FAIL RMSNorm/Sandwich max_err=%.3e\n", max_err);
                return 1;
            }
            std::fprintf(stderr, "[mg-selftest] [PASS] Embedding RMSNorm + Sandwich Post-RMSNorm (eps=1e-8) max_err=%.2e\n", max_err);
        }

        // 2. Q4_K & Q8_0 Decode M=1 GEMV + Prefill M=16 XMX BF16 DPAS GEMM parity
        {
            const uint32_t N = 192u, K = 512u, T_pf = 16u;
            const auto w_q4k = make_synth_q4k(N, K, 42u);
            const auto w_q80 = make_synth_q80(N, K, 99u);
            std::vector<float> X(T_pf * K);
            for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.07f);

            std::vector<float> y1_q4_cpu(N), y1_q8_cpu(N), yp_q4_cpu(T_pf * N);
            mg_linear_cpu(w_q4k.data(), kMgGgmlQ4_K, (K / 256u) * 144u, X.data(), y1_q4_cpu.data(), 1u, N, K);
            mg_linear_cpu(w_q80.data(), kMgGgmlQ8_0, (K / 32u) * 34u, X.data(), y1_q8_cpu.data(), 1u, N, K);
            mg_linear_cpu(w_q4k.data(), kMgGgmlQ4_K, (K / 256u) * 144u, X.data(), yp_q4_cpu.data(), T_pf, N, K);

            uint8_t* dw4 = sycl::malloc_device<uint8_t>(w_q4k.size(), q);
            uint8_t* dw8 = sycl::malloc_device<uint8_t>(w_q80.size(), q);
            float* dX = sycl::malloc_device<float>(X.size(), q);
            float* dY = sycl::malloc_device<float>(T_pf * N, q);
            uint16_t* dScr = sycl::malloc_device<uint16_t>(static_cast<size_t>(N) * K, q);
            uint16_t* dXbf = sycl::malloc_device<uint16_t>(static_cast<size_t>(T_pf) * K, q);
            auto* dXq = sycl::malloc_device<detail_mg_q::MgQ81Block>(K / 32u, q);

            q.memcpy(dw4, w_q4k.data(), w_q4k.size());
            q.memcpy(dw8, w_q80.data(), w_q80.size());
            q.memcpy(dX, X.data(), X.size() * sizeof(float));

            std::vector<float> y1_q4_gpu(N), y1_q8_gpu(N), yp_q4_gpu(T_pf * N);
            launch_mg_quantize_q81(q, dX, dXq, K);
            launch_mg_linear(q, dw4, kMgGgmlQ4_K, dX, dY, 1u, N, K, nullptr, 0u, false, dXq);
            q.memcpy(y1_q4_gpu.data(), dY, N * sizeof(float)).wait();
            launch_mg_linear(q, dw8, kMgGgmlQ8_0, dX, dY, 1u, N, K);
            q.memcpy(y1_q8_gpu.data(), dY, N * sizeof(float)).wait();
            launch_mg_linear(q, dw4, kMgGgmlQ4_K, dX, dY, T_pf, N, K, dScr, static_cast<size_t>(N) * K, false, nullptr, nullptr, dXbf);
            q.memcpy(yp_q4_gpu.data(), dY, T_pf * N * sizeof(float)).wait();

            sycl::free(dw4, q); sycl::free(dw8, q); sycl::free(dX, q); sycl::free(dY, q);
            sycl::free(dScr, q); sycl::free(dXbf, q); sycl::free(dXq, q);

            auto rel_err = [](const std::vector<float>& a, const std::vector<float>& b) {
                double e2 = 0.0, r2 = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                    e2 += d * d; r2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                }
                return std::sqrt(e2 / (std::max)(1e-30, r2));
            };
            const double e_q4 = rel_err(y1_q4_cpu, y1_q4_gpu);
            const double e_q8 = rel_err(y1_q8_cpu, y1_q8_gpu);
            const double e_xmx = rel_err(yp_q4_cpu, yp_q4_gpu);
            if (e_q4 > 8e-3 || e_q8 > 1e-4 || e_xmx > 5e-3) {
                std::fprintf(stderr, "[mg-selftest] FAIL Quant GEMV/XMX q4=%.3e q8=%.3e xmx=%.3e\n", e_q4, e_q8, e_xmx);
                return 1;
            }
            std::fprintf(stderr, "[mg-selftest] [PASS] Q4_K(dp4a)/Q8_0 GEMV + %s Direct Prefill GEMM (q4=%.2e q8=%.2e pf=%.2e)\n",
                         xmx_on ? "Xe2 XMX" : "SLM Tiled", e_q4, e_q8, e_xmx);
        }

        // 3. QK-Norm (3.87) + Normal RoPE (Local SWA ring wrap past window=8) + Gated Attention + Softcap parity
        {
            const uint32_t T = 14u, H = 4u, HKV = 2u, HD = 128u, SWA = 8u;
            std::vector<float> Q(T * H * HD), K(T * HKV * HD), V(T * HKV * HD), G(T * H * HD);
            for (size_t i = 0; i < Q.size(); ++i) {
                Q[i] = std::sin(static_cast<float>(i) * 0.11f);
                G[i] = std::cos(static_cast<float>(i) * 0.07f);
            }
            for (size_t i = 0; i < K.size(); ++i) {
                K[i] = std::cos(static_cast<float>(i) * 0.09f);
                V[i] = std::sin(static_cast<float>(i) * 0.19f) * 0.5f;
            }
            std::vector<float> qnw(HD, kMgDefaultQkScaleFactor), knw(HD, 1.0f);

            // CPU reference (Local SWA ring window=8, Normal RoPE)
            std::vector<float> Q_cpu = Q, K_cpu = K;
            mg_qk_norm_rope_cpu(Q_cpu.data(), K_cpu.data(), qnw.data(), knw.data(),
                                T, H, HKV, HD, 0u, kMgDefaultRmsNormEps, true, kMgDefaultRopeTheta);
            std::vector<float> out_cpu(H * HD, 0.0f);
            const uint32_t tq = T - 1u; // pos 13 -> SWA window covers [6..13] (wraps ring buffer!)
            const uint32_t start = tq + 1u - SWA;
            const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HD));
            for (uint32_t h = 0u; h < H; ++h) {
                const uint32_t kh = h / (H / HKV);
                const float* qp = Q_cpu.data() + (static_cast<size_t>(tq) * H + h) * HD;
                std::vector<double> sc(SWA);
                double mx = -1e30;
                for (uint32_t j = 0u; j < SWA; ++j) {
                    const uint32_t tk = start + j;
                    const float* kp = K_cpu.data() + (static_cast<size_t>(tk) * HKV + kh) * HD;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < HD; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                    sc[j] = dot * static_cast<double>(kq_scale);
                    if (sc[j] > mx) mx = sc[j];
                }
                double se = 0.0;
                for (double& s : sc) { s = std::exp(s - mx); se += s; }
                for (uint32_t j = 0u; j < SWA; ++j) {
                    const uint32_t tk = start + j;
                    const float* vp = V.data() + (static_cast<size_t>(tk) * HKV + kh) * HD;
                    for (uint32_t d = 0u; d < HD; ++d) out_cpu[h * HD + d] += static_cast<float>((sc[j] / se) * vp[d]);
                }
            }
            mg_gated_attn_mul_cpu(out_cpu.data(), G.data() + static_cast<size_t>(tq) * H * HD, H * HD);

            // GPU execution: prefill first T-1 tokens, then decode token T-1 with d_pos
            float* dQ = sycl::malloc_device<float>(Q.size(), q);
            float* dK = sycl::malloc_device<float>(K.size(), q);
            float* dV = sycl::malloc_device<float>(V.size(), q);
            float* dG = sycl::malloc_device<float>(G.size(), q);
            float* dQn = sycl::malloc_device<float>(HD, q);
            float* dKn = sycl::malloc_device<float>(HD, q);
            float* dOut = sycl::malloc_device<float>(H * HD, q);
            sycl::half* dKvK = sycl::malloc_device<sycl::half>(static_cast<size_t>(SWA) * HKV * HD, q);
            sycl::half* dKvV = sycl::malloc_device<sycl::half>(static_cast<size_t>(SWA) * HKV * HD, q);
            uint32_t* dPos = sycl::malloc_device<uint32_t>(1u, q);

            q.memcpy(dQ, Q.data(), Q.size() * sizeof(float));
            q.memcpy(dK, K.data(), K.size() * sizeof(float));
            q.memcpy(dV, V.data(), V.size() * sizeof(float));
            q.memcpy(dG, G.data(), G.size() * sizeof(float));
            q.memcpy(dQn, qnw.data(), HD * sizeof(float));
            q.memcpy(dKn, knw.data(), HD * sizeof(float));
            q.memcpy(dPos, &tq, sizeof(uint32_t));

            // Prefill 0..T-2 in chunks <= SWA so SWA ring slots never alias inside one kernel launch (wraps 8..12 -> 0..4)
            const uint32_t pf_total = T - 1u;
            for (uint32_t p0 = 0u; p0 < pf_total; p0 += SWA) {
                const uint32_t tc = (std::min)(SWA, pf_total - p0);
                launch_mg_qk_norm_rope_kv_write(q,
                                                dQ + static_cast<size_t>(p0) * H * HD,
                                                dK + static_cast<size_t>(p0) * HKV * HD,
                                                dV + static_cast<size_t>(p0) * HKV * HD,
                                                dQn, dKn, dKvK, dKvV, nullptr, p0,
                                                tc, H, HKV, HD, SWA, true, true, kMgDefaultRmsNormEps, kMgDefaultRopeTheta);
            }
            // Decode token T-1 via d_pos
            launch_mg_qk_norm_rope_kv_write(q, dQ + static_cast<size_t>(tq) * H * HD,
                                            dK + static_cast<size_t>(tq) * HKV * HD,
                                            dV + static_cast<size_t>(tq) * HKV * HD,
                                            dQn, dKn, dKvK, dKvV, dPos, 0u,
                                            1u, H, HKV, HD, SWA, true, true, kMgDefaultRmsNormEps, kMgDefaultRopeTheta);
            launch_mg_decode_attn_t1(q, dQ + static_cast<size_t>(tq) * H * HD, dKvK, dKvV, dOut,
                                     dPos, 0u, H, HKV, HD, SWA, SWA, true, kq_scale);
            launch_mg_gated_attn_mul(q, dOut, dG + static_cast<size_t>(tq) * H * HD, H * HD);

            std::vector<float> out_gpu(H * HD);
            q.memcpy(out_gpu.data(), dOut, out_gpu.size() * sizeof(float)).wait();
            sycl::free(dQ, q); sycl::free(dK, q); sycl::free(dV, q); sycl::free(dG, q);
            sycl::free(dQn, q); sycl::free(dKn, q); sycl::free(dOut, q);
            sycl::free(dKvK, q); sycl::free(dKvV, q); sycl::free(dPos, q);

            float max_err = 0.0f;
            for (size_t i = 0; i < out_cpu.size(); ++i) max_err = (std::max)(max_err, std::fabs(out_cpu[i] - out_gpu[i]));
            if (max_err > 2e-3f) {
                std::fprintf(stderr, "[mg-selftest] FAIL SWA wrap+QK-Norm+RoPE+Gate max_err=%.3e\n", max_err);
                return 1;
            }
            std::fprintf(stderr, "[mg-selftest] [PASS] QK-Norm(3.87) + Normal RoPE + SWA Ring Wrap + Gated Attn (max_err=%.2e)\n", max_err);
        }

        // 4. Final Logit Scale + Softcap(20.0) parity
        {
            const uint32_t V = 1024u;
            std::vector<float> l_cpu(V);
            for (uint32_t i = 0u; i < V; ++i) l_cpu[i] = (static_cast<float>(i) - 512.0f) * 0.8f;
            std::vector<float> l_in = l_cpu;
            mg_logit_scale_softcap_cpu(l_cpu.data(), V, kMgDefaultLogitScale, kMgDefaultFinalLogitSoftcapping);

            float* dL = sycl::malloc_device<float>(V, q);
            q.memcpy(dL, l_in.data(), V * sizeof(float));
            launch_mg_logit_scale_softcap(q, dL, V, kMgDefaultLogitScale, kMgDefaultFinalLogitSoftcapping);
            std::vector<float> l_gpu(V);
            q.memcpy(l_gpu.data(), dL, V * sizeof(float)).wait();
            sycl::free(dL, q);

            float max_err = 0.0f;
            for (uint32_t i = 0u; i < V; ++i) max_err = (std::max)(max_err, std::fabs(l_cpu[i] - l_gpu[i]));
            if (max_err > 1e-5f) {
                std::fprintf(stderr, "[mg-selftest] FAIL Logit Scale+Softcap max_err=%.3e\n", max_err);
                return 1;
            }
            std::fprintf(stderr, "[mg-selftest] [PASS] Logit Scale (1/sqrt(26)) + Softcap (20.0) max_err=%.2e\n", max_err);
        }

        std::fprintf(stderr, "[mg-selftest] ALL PASS\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[mg-selftest] EXCEPTION: %s\n", ex.what());
        return 1;
    }
}

int run_inspect(const std::string& path) {
    archi_mg::MgGgufModel m;
    std::string err;
    if (!m.load(path, err)) {
        std::fprintf(stderr, "[architec-mg] FAIL load %s: %s\n", path.c_str(), err.c_str());
        return 1;
    }
    const auto& hp = m.config();
    const auto kv32 = hp.compute_kv_budget(32768u);
    const auto kv128 = hp.compute_kv_budget(131072u);
    std::printf("arch=%s layers=%u (local_swa=%u global=%u) hidden=%u ffn=%u heads=%u:%u hd=%u swa=%u vocab=%u\n",
                hp.architecture.c_str(), hp.num_hidden_layers, hp.local_swa_layer_count(), hp.global_full_layer_count(),
                hp.hidden_size, hp.intermediate_size, hp.num_attention_heads, hp.num_key_value_heads,
                hp.head_dim, hp.sliding_window, hp.vocab_size);
    std::printf("tensors=%zu total_weight_gib=%.3f kv_32k_mib=%.2f kv_128k_gib=%.3f\n",
                m.tensor_count(), static_cast<double>(m.total_weight_bytes()) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(kv32.total_kv_bytes) / (1024.0 * 1024.0), kv128.total_kv_gib());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }

    std::string mode;
    std::string model_path;
    std::string tokens_arg;
    std::string dump_logits_path;
    std::string cvec_path;
    std::string cvec_mode_str;
    std::string cvec_target_str = "auto";
    std::string cvec_layers_str;
    float cvec_scale = 1.0f;
    bool cvec_scale_set = false;
    uint32_t cvec_max_rank = archi_mg::cvec::kMaxRank;
    bool cvec_max_rank_set = false;
    std::string tap_in_path;
    std::string tap_out_path;
    std::string tap_kind_str = "prompt_end";
    bool tap_with_cvec = false;
    std::string tap_think_end_str;
    uint32_t tap_max_rollout = 96u;
    uint32_t max_ctx = 32768u;
    uint32_t prompt_len = 512u;
    uint32_t gen_tokens = 64u;
    uint32_t prefill_chunk = 0u; // 0 = auto (1024 on dGPU, 512 on 258V UMA)
    float temp = 0.0f;
    float top_p = 0.95f;
    uint32_t top_k = 64u;
    bool use_graph = true;
    bool emit_json = false;
    std::string mmproj_path;
    std::vector<std::string> image_paths;
    uint32_t image_max_tokens = 4096u;
    bool vision_streaming = false;
    int vision_ondemand_override = -1; // -1=auto (true on UMA, false on dGPU), 0=resident, 1=ondemand
    bool vision_release_after_encode = false;
    std::string dflash_path;
    std::string draft_gear_str = "auto";
    archi_mg::MgDraftGearMode draft_gear = archi_mg::MgDraftGearMode::Auto;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--version") {
            std::printf("%s\n", kArchitecMgVersion);
            return 0;
        } else if (a == "--selftest") {
            return run_mg_selftest();
        } else if (a == "--eviction-guard-selftest") {
            return run_eviction_guard_selftest();
        } else if (a == "--inspect" && i + 1 < argc) {
            mode = "inspect";
            model_path = argv[++i];
        } else if (a == "--profile-ops" && i + 1 < argc) {
            mode = "profile";
            model_path = argv[++i];
        } else if (a == "--bench-decode" && i + 1 < argc) {
            mode = "bench";
            model_path = argv[++i];
        } else if (a == "--generate" && i + 1 < argc) {
            mode = "generate";
            model_path = argv[++i];
        } else if (a == "--serve") {
            mode = "serve";
        } else if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--mmproj" && i + 1 < argc) {
            mmproj_path = argv[++i];
        } else if (a == "--dflash" && i + 1 < argc) {
            dflash_path = argv[++i];
        } else if (a == "--draft-gear" && i + 1 < argc) {
            draft_gear_str = argv[++i];
            if (!archi_mg::parse_mg_draft_gear_mode(draft_gear_str, draft_gear)) {
                std::fprintf(stderr, "[architec-mg] FAIL unknown --draft-gear: %s (expected auto|off|k4|k7|k15)\n", draft_gear_str.c_str());
                return 2;
            }
        } else if (a == "--image" && i + 1 < argc) {
            image_paths.push_back(argv[++i]);
        } else if (a == "--image-max-tokens" && i + 1 < argc) {
            image_max_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--vision-streaming") {
            vision_streaming = true;
        } else if (a == "--vision-ondemand") {
            vision_ondemand_override = 1;
        } else if (a == "--vision-resident") {
            vision_ondemand_override = 0;
        } else if (a == "--vision-release-after-encode") {
            vision_release_after_encode = true;
        } else if (a == "--cvec-tap" && i + 1 < argc) {
            mode = "tap";
            model_path = argv[++i];
        } else if (a == "--tokens" && i + 1 < argc) {
            tokens_arg = argv[++i];
        } else if (a == "--dump-logits" && i + 1 < argc) {
            dump_logits_path = argv[++i];
        } else if (a == "--cvec" && i + 1 < argc) {
            cvec_path = argv[++i];
        } else if (a == "--cvec-mode" && i + 1 < argc) {
            cvec_mode_str = argv[++i];
        } else if (a == "--cvec-target" && i + 1 < argc) {
            cvec_target_str = argv[++i];
        } else if (a == "--cvec-scale" && i + 1 < argc) {
            cvec_scale = std::strtof(argv[++i], nullptr);
            cvec_scale_set = true;
        } else if (a == "--cvec-layers" && i + 1 < argc) {
            cvec_layers_str = argv[++i];
        } else if (a == "--cvec-max-rank" && i + 1 < argc) {
            cvec_max_rank = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            cvec_max_rank_set = true;
        } else if (a == "--cvec-tap-in" && i + 1 < argc) {
            tap_in_path = argv[++i];
        } else if (a == "--cvec-tap-out" && i + 1 < argc) {
            tap_out_path = argv[++i];
        } else if (a == "--cvec-tap-kind" && i + 1 < argc) {
            tap_kind_str = argv[++i];
        } else if (a == "--cvec-tap-with-cvec") {
            tap_with_cvec = true;
        } else if (a == "--cvec-tap-think-end-tok" && i + 1 < argc) {
            tap_think_end_str = argv[++i];
        } else if (a == "--cvec-tap-max-rollout" && i + 1 < argc) {
            tap_max_rollout = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--ctx" && i + 1 < argc) {
            max_ctx = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--prompt-len" && i + 1 < argc) {
            prompt_len = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if ((a == "--gen" || a == "--max-tokens") && i + 1 < argc) {
            gen_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--prefill-chunk" && i + 1 < argc) {
            prefill_chunk = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--temp" && i + 1 < argc) {
            temp = std::strtof(argv[++i], nullptr);
        } else if (a == "--top-p" && i + 1 < argc) {
            top_p = std::strtof(argv[++i], nullptr);
        } else if (a == "--top-k" && i + 1 < argc) {
            top_k = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--no-graph") {
            use_graph = false;
        } else if (a == "--json") {
            emit_json = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage();
            return 2;
        }
    }

    if (mode == "inspect") {
        return run_inspect(model_path);
    }

    if (mode == "profile") {
        archi_mg::MgEngineConfig cfg{};
        cfg.model_path = model_path;
        cfg.max_ctx = max_ctx;
        cfg.prefill_chunk = prefill_chunk;
        cfg.use_graph = false;
        archi_mg::MgEngine eng;
        std::string err, rep;
        if (!eng.load(cfg, err) || !eng.run_profile_ops(rep, err)) {
            std::fprintf(stderr, "[architec-mg] FAIL profile: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s", rep.c_str());
        return 0;
    }

    if (mode == "bench" || mode == "generate" || mode == "tap" || mode == "serve") {
        if (model_path.empty()) {
            std::fprintf(stderr, "[architec-mg] FAIL missing --model <path>\n");
            return 2;
        }
        archi_mg::MgEngineConfig cfg{};
        cfg.model_path = model_path;
        cfg.max_ctx = max_ctx;
        cfg.prefill_chunk = prefill_chunk;
        cfg.use_graph = use_graph;

        archi_mg::MgEngine eng;
        std::string err;
        const auto t_load0 = std::chrono::steady_clock::now();
        if (!eng.load(cfg, err)) {
            std::fprintf(stderr, "[architec-mg] FAIL load: %s\n", err.c_str());
            return 1;
        }
        const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

        if (!mmproj_path.empty()) {
            const auto tv0 = std::chrono::steady_clock::now();
            const bool use_ondemand = (vision_ondemand_override >= 0) ? (vision_ondemand_override != 0) : eng.effective_uma_mode();
            const bool rel_after = vision_release_after_encode || (use_ondemand && eng.effective_uma_mode());
            if (!eng.load_mmproj(mmproj_path, err, vision_streaming, use_ondemand, rel_after)) {
                std::fprintf(stderr, "[architec-mg] FAIL load_mmproj: %s\n", err.c_str());
                return 1;
            }
            const double vload_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            std::fprintf(stderr, "[architec-mg] vision loaded: %s resident=%s ondemand=%s vram=%.1f MiB (%.1f ms)\n",
                         eng.vision_config().projector_type.c_str(),
                         eng.vision_is_resident() ? "true" : "false",
                         eng.vision_is_ondemand() ? "true" : "false",
                         static_cast<double>(eng.vision_vram_bytes()) / (1024.0 * 1024.0), vload_ms);
        }

        if (!dflash_path.empty()) {
            const auto tdf0 = std::chrono::steady_clock::now();
            if (!eng.load_dflash(dflash_path, err)) {
                std::fprintf(stderr, "[architec-mg] FAIL load_dflash: %s\n", err.c_str());
                return 1;
            }
            const double dfload_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tdf0).count();
            std::fprintf(stderr, "[architec-mg] dflash loaded: layers=%u swa=%u top_k=%u gear=%s vram=%.1f MiB (%.1f ms)\n",
                         eng.dflash_config().num_layers, eng.dflash_config().sliding_window,
                         eng.dflash_config().selector_top_k, archi_mg::mg_draft_gear_mode_name(draft_gear),
                         static_cast<double>(eng.dflash_vram_bytes()) / (1024.0 * 1024.0), dfload_ms);
        }

        // Optional Dual-Mode ControlVector setup (zero re-graph)
        if (!cvec_path.empty()) {
            archi_mg::cvec::MgCvecLoadOptions copts{};
            copts.path = cvec_path;
            if (!cvec_mode_str.empty()) {
                copts.has_mode_override = true;
                if (cvec_mode_str == "off") copts.mode_override = archi_mg::MgCvecMode::Off;
                else if (cvec_mode_str == "additive_rms" || cvec_mode_str == "add") copts.mode_override = archi_mg::MgCvecMode::AdditiveRms;
                else if (cvec_mode_str == "project_orth" || cvec_mode_str == "project") copts.mode_override = archi_mg::MgCvecMode::ProjectOrth;
                else {
                    std::fprintf(stderr, "[architec-mg] FAIL unknown --cvec-mode: %s\n", cvec_mode_str.c_str());
                    return 2;
                }
            }
            if (cvec_target_str != "auto") {
                copts.has_target_override = true;
                if (cvec_target_str == "branch_writes") copts.target_override = archi_mg::cvec::MgCvecApplyTarget::BranchWrites;
                else if (cvec_target_str == "block_end") copts.target_override = archi_mg::cvec::MgCvecApplyTarget::BlockEnd;
                else {
                    std::fprintf(stderr, "[architec-mg] FAIL unknown --cvec-target: %s\n", cvec_target_str.c_str());
                    return 2;
                }
            }
            if (!cvec_layers_str.empty()) {
                const auto dash = cvec_layers_str.find('-');
                if (dash == std::string::npos) {
                    std::fprintf(stderr, "[architec-mg] FAIL --cvec-layers expects lo-hi (e.g. 20-42)\n");
                    return 2;
                }
                copts.first_layer = static_cast<uint32_t>(std::strtoul(cvec_layers_str.substr(0, dash).c_str(), nullptr, 10));
                copts.last_layer = static_cast<uint32_t>(std::strtoul(cvec_layers_str.substr(dash + 1).c_str(), nullptr, 10));
                copts.has_layer_override = true;
            }
            if (!eng.load_cvec(copts, err)) {
                std::fprintf(stderr, "[architec-mg] FAIL load_cvec: %s\n", err.c_str());
                return 1;
            }
            if (cvec_scale_set || cvec_max_rank_set) {
                const auto& hc = eng.cvec_ctrl();
                const float use_s = cvec_scale_set ? cvec_scale : hc.req_scales[0];
                const uint32_t use_r = cvec_max_rank_set ? cvec_max_rank : hc.rank;
                eng.set_cvec_control(static_cast<archi_mg::MgCvecMode>(hc.mode), use_s,
                                     hc.first_layer, hc.last_layer,
                                     static_cast<archi_mg::cvec::MgCvecApplyTarget>(hc.apply_target), use_r);
            }
            std::fprintf(stderr, "[architec-mg] cvec loaded: %s scale=%.3f rank=%u\n",
                         eng.cvec_summary().c_str(), eng.cvec_ctrl().req_scales[0], eng.cvec_ctrl().rank);
        }

        if (mode == "serve") {
            std::setvbuf(stdout, nullptr, _IONBF, 0);
            std::printf("READY version=%s vocab=%u ctx=%u vision=%d cvec=%d dflash=%d draft_gear=%s vram_free_mib=%llu\n",
                        kArchitecMgVersion, eng.config().vocab_size, eng.kv().max_ctx(),
                        eng.is_vision_loaded() ? 1 : 0, eng.cvec_loaded() ? 1 : 0,
                        eng.is_dflash_loaded() ? 1 : 0, archi_mg::mg_draft_gear_mode_name(draft_gear),
                        static_cast<unsigned long long>(eng.query_free_vram_mib()));
            std::fflush(stdout);

            auto parse_mode_s = [](const std::string& s, archi_mg::MgCvecMode& m) -> bool {
                if (s == "off") { m = archi_mg::MgCvecMode::Off; return true; }
                if (s == "additive_rms" || s == "add") { m = archi_mg::MgCvecMode::AdditiveRms; return true; }
                if (s == "project_orth" || s == "project") { m = archi_mg::MgCvecMode::ProjectOrth; return true; }
                return false;
            };
            auto parse_target_s = [](const std::string& s, archi_mg::cvec::MgCvecApplyTarget& t) -> bool {
                if (s == "block_end") { t = archi_mg::cvec::MgCvecApplyTarget::BlockEnd; return true; }
                if (s == "branch_writes") { t = archi_mg::cvec::MgCvecApplyTarget::BranchWrites; return true; }
                return false;
            };

            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line.empty()) continue;

                std::istringstream iss(line);
                std::string cmd;
                iss >> cmd;
                if (cmd == "QUIT" || cmd == "EXIT") {
                    std::printf("BYE\n");
                    std::fflush(stdout);
                    break;
                } else if (cmd == "PING") {
                    std::printf("PONG vram_free_mib=%llu graph_records=%u verify_graph_records=%u dflash=%d draft_gear=%s\n",
                                static_cast<unsigned long long>(eng.query_free_vram_mib()),
                                eng.graph_record_count(), eng.verify_graph_record_count(),
                                eng.is_dflash_loaded() ? 1 : 0, archi_mg::mg_draft_gear_mode_name(draft_gear));
                    std::fflush(stdout);
                } else if (cmd == "DRAFT_GEAR") {
                    std::string g_s;
                    iss >> g_s;
                    archi_mg::MgDraftGearMode gm{};
                    if (!archi_mg::parse_mg_draft_gear_mode(g_s, gm)) {
                        std::printf("ERR invalid DRAFT_GEAR %s\n", g_s.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    draft_gear = gm;
                    std::printf("OK draft_gear=%s dflash=%d verify_graph_records=%u\n",
                                archi_mg::mg_draft_gear_mode_name(draft_gear),
                                eng.is_dflash_loaded() ? 1 : 0, eng.verify_graph_record_count());
                    std::fflush(stdout);
                } else if (cmd == "INFO") {
                    const auto& hc = eng.cvec_ctrl();
                    std::printf("INFO {\"version\":\"%s\",\"device\":\"%s\",\"vocab\":%u,\"ctx\":%u,"
                                "\"vision_loaded\":%s,\"vision_resident\":%s,\"cvec_loaded\":%s,"
                                "\"cvec_mode\":%u,\"cvec_scale\":%.4f,\"cvec_layers\":[%u,%u],"
                                "\"cvec_rank\":%u,\"dflash_loaded\":%s,\"draft_gear\":\"%s\","
                                "\"graph_records\":%u,\"verify_graph_records\":%u,\"eviction_guard\":%s,\"vram_free_mib\":%llu}\n",
                                kArchitecMgVersion, eng.device_name().c_str(), eng.config().vocab_size, eng.kv().max_ctx(),
                                eng.is_vision_loaded() ? "true" : "false",
                                eng.vision_is_resident() ? "true" : "false",
                                eng.cvec_loaded() ? "true" : "false",
                                hc.mode, hc.req_scales[0], hc.first_layer, hc.last_layer, hc.rank,
                                eng.is_dflash_loaded() ? "true" : "false", archi_mg::mg_draft_gear_mode_name(draft_gear),
                                eng.graph_record_count(), eng.verify_graph_record_count(),
                                eng.eviction_guard_armed() ? "true" : "false",
                                static_cast<unsigned long long>(eng.query_free_vram_mib()));
                    std::fflush(stdout);
                } else if (cmd == "CVEC_LOAD") {
                    std::string m_s, t_s;
                    uint32_t fl = 0u, ll = 51u, mr = 1u;
                    float sc = 0.0f;
                    iss >> m_s >> t_s >> fl >> ll >> sc >> mr;
                    std::string path_rest;
                    std::getline(iss, path_rest);
                    while (!path_rest.empty() && path_rest.front() == ' ') path_rest.erase(path_rest.begin());
                    archi_mg::MgCvecMode cm{};
                    archi_mg::cvec::MgCvecApplyTarget ct{};
                    if (!parse_mode_s(m_s, cm) || !parse_target_s(t_s, ct) || path_rest.empty()) {
                        std::printf("ERR invalid CVEC_LOAD arguments\n");
                        std::fflush(stdout);
                        continue;
                    }
                    archi_mg::cvec::MgCvecLoadOptions copts{};
                    copts.path = path_rest;
                    copts.has_mode_override = true; copts.mode_override = cm;
                    copts.has_target_override = true; copts.target_override = ct;
                    copts.has_layer_override = true; copts.first_layer = fl; copts.last_layer = ll;
                    if (!eng.load_cvec(copts, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    eng.set_cvec_control(cm, sc, fl, ll, ct, mr);
                    std::printf("OK cvec=%s scale=%.4f graph_records=%u\n",
                                eng.cvec_summary().c_str(), sc, eng.graph_record_count());
                    std::fflush(stdout);
                } else if (cmd == "CVEC_SET") {
                    std::string m_s, t_s;
                    uint32_t fl = 0u, ll = 51u, mr = 1u;
                    float sc = 0.0f;
                    iss >> m_s >> t_s >> fl >> ll >> sc >> mr;
                    archi_mg::MgCvecMode cm{};
                    archi_mg::cvec::MgCvecApplyTarget ct{};
                    if (!parse_mode_s(m_s, cm) || !parse_target_s(t_s, ct)) {
                        std::printf("ERR invalid CVEC_SET arguments\n");
                        std::fflush(stdout);
                        continue;
                    }
                    eng.set_cvec_control(cm, sc, fl, ll, ct, mr);
                    std::printf("OK mode=%s scale=%.4f layers=%u-%u rank=%u graph_records=%u\n",
                                m_s.c_str(), sc, fl, ll, mr, eng.graph_record_count());
                    std::fflush(stdout);
                } else if (cmd == "GEN") {
                    uint32_t req_max_tok = 512u, req_top_k = 64u, n_imgs = 0u;
                    float req_temp = 1.0f, req_top_p = 0.95f;
                    std::string csv_toks;
                    iss >> req_max_tok >> req_temp >> req_top_p >> req_top_k >> n_imgs >> csv_toks;
                    std::vector<int32_t> req_prompt;
                    if (!parse_csv_tokens(csv_toks, req_prompt)) {
                        std::printf("ERR invalid GEN tokens\n");
                        std::fflush(stdout);
                        continue;
                    }
                    std::vector<archi_mg::vision::MgVisionEncodeResult> enc_imgs;
                    enc_imgs.reserve(n_imgs);
                    double vis_ms = 0.0;
                    bool img_ok = true;
                    for (uint32_t im = 0u; im < n_imgs; ++im) {
                        std::string iline;
                        if (!std::getline(std::cin, iline)) {
                            err = "unexpected EOF reading image payload";
                            img_ok = false;
                            break;
                        }
                        while (!iline.empty() && (iline.back() == '\r' || iline.back() == '\n')) iline.pop_back();
                        archi_mg::vision::MgVisionEncodeResult er{};
                        if (iline.rfind("IMG_PATH ", 0) == 0) {
                            const std::string ipath = iline.substr(9);
                            if (!eng.encode_image_file(ipath, image_max_tokens, er, err)) { img_ok = false; break; }
                        } else if (iline.rfind("IMG_B64 ", 0) == 0) {
                            std::vector<uint8_t> raw_bytes;
                            if (!decode_base64(iline.substr(8), raw_bytes)) {
                                err = "invalid base64 image payload";
                                img_ok = false;
                                break;
                            }
                            if (!eng.encode_image_memory(raw_bytes.data(), raw_bytes.size(), image_max_tokens, er, err)) {
                                img_ok = false;
                                break;
                            }
                        } else {
                            err = "expected IMG_PATH or IMG_B64 line";
                            img_ok = false;
                            break;
                        }
                        vis_ms += er.encode_ms;
                        enc_imgs.push_back(std::move(er));
                    }
                    if (!img_ok) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        continue;
                    }

                    eng.reset_kv();
                    std::vector<float> req_logits;
                    uint32_t expanded_p = 0u;
                    uint64_t vmin = eng.query_free_vram_mib();
                    const auto tpf0 = std::chrono::steady_clock::now();
                    if (!eng.forward_prefill_multimodal(req_prompt, enc_imgs, req_logits, expanded_p, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    const double req_pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpf0).count();
                    const uint64_t v_pf = eng.query_free_vram_mib();
                    if (v_pf > 0u && (vmin == 0u || v_pf < vmin)) vmin = v_pf;

                    archi_mg::MgSamplingParams rsp{};
                    rsp.temperature = req_temp;
                    rsp.top_p = req_top_p;
                    rsp.top_k = static_cast<int32_t>(req_top_k);
                    archi_mg::MgTokenSampler rsam;
                    rsam.reset(rsp, eng.config().vocab_size);
                    for (int32_t t : req_prompt) rsam.observe(t);

                    const bool r_greedy = (req_temp <= 0.0f);
                    const bool r_use_dflash = eng.is_dflash_loaded() && (draft_gear != archi_mg::MgDraftGearMode::Off);
                    archi_mg::MgDraftGearController r_gear;
                    r_gear.configure_for_verify_ratio(eng.recommended_verify_ratio());
                    r_gear.reset(r_use_dflash ? draft_gear : archi_mg::MgDraftGearMode::Off, r_greedy ? 2u : 1u);

                    int32_t cur_tok = rsam.sample(req_logits.data());
                    uint32_t gen_cnt = 0u;
                    const auto tdc0 = std::chrono::steady_clock::now();
                    if (req_max_tok > 0u) {
                        std::printf("TOK %d\n", cur_tok);
                        ++gen_cnt;
                        if (!r_greedy) rsam.observe(cur_tok);
                        if (r_use_dflash) {
                            std::vector<int32_t> step_toks;
                            while (gen_cnt < req_max_tok && !eng.config().is_eos_token(cur_tok)) {
                                const uint32_t rem = req_max_tok - gen_cnt;
                                if (!eng.forward_speculative_step(cur_tok, rem, rsam, r_gear, step_toks, err, !use_graph)) {
                                    std::printf("ERR %s\n", err.c_str());
                                    break;
                                }
                                bool hit_eos = false;
                                for (int32_t nt : step_toks) {
                                    if (gen_cnt >= req_max_tok) break;
                                    std::printf("TOK %d\n", nt);
                                    ++gen_cnt;
                                    cur_tok = nt;
                                    if (eng.config().is_eos_token(nt)) { hit_eos = true; break; }
                                }
                                if (hit_eos) break;
                            }
                        } else {
                            for (uint32_t st = 1u; st < req_max_tok; ++st) {
                                if (eng.config().is_eos_token(cur_tok)) break;
                                if (r_greedy) {
                                    if (!eng.forward_decode_one_greedy(cur_tok, cur_tok, err, !use_graph)) {
                                        std::printf("ERR %s\n", err.c_str());
                                        break;
                                    }
                                } else {
                                    if (!eng.forward_decode_one(cur_tok, req_logits, err, !use_graph)) {
                                        std::printf("ERR %s\n", err.c_str());
                                        break;
                                    }
                                    cur_tok = rsam.sample(req_logits.data());
                                    rsam.observe(cur_tok);
                                }
                                std::printf("TOK %d\n", cur_tok);
                                ++gen_cnt;
                            }
                        }
                    }
                    const double req_dc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tdc0).count();
                    const uint64_t v_end = eng.query_free_vram_mib();
                    if (v_end > 0u && (vmin == 0u || v_end < vmin)) vmin = v_end;
                    const auto& gs = r_gear.stats();
                    std::printf("DONE prompt_tokens=%u generated_tokens=%u prefill_ms=%.2f decode_ms=%.2f "
                                "vision_ms=%.2f graph_used=%d graph_records=%u verify_graph_records=%u verify_m16_graph_records=%u "
                                "dflash_used=%d spec_cycles=%llu mean_accept_len=%.3f "
                                "gear0_steps=%llu gear1_cycles=%llu gear2_cycles=%llu gear3_cycles=%llu "
                                "draft_ms=%.2f verify_ms=%.2f inject_ms=%.2f bf16_scratch_bytes=%llu vram_free_min_mib=%llu\n",
                                expanded_p, gen_cnt, req_pf_ms, req_dc_ms, vis_ms,
                                (r_use_dflash ? (eng.last_verify_used_graph() || eng.last_decode_used_graph()) : eng.last_decode_used_graph()) ? 1 : 0,
                                eng.graph_record_count(), eng.verify_graph_record_count(), eng.verify_m16_graph_record_count(),
                                r_use_dflash ? 1 : 0,
                                static_cast<unsigned long long>(gs.spec_cycles), gs.mean_accept_len(),
                                static_cast<unsigned long long>(gs.gear0_steps),
                                static_cast<unsigned long long>(gs.gear1_cycles),
                                static_cast<unsigned long long>(gs.gear2_cycles),
                                static_cast<unsigned long long>(gs.gear3_cycles),
                                gs.draft_ms_total, gs.verify_ms_total, gs.inject_ms_total,
                                static_cast<unsigned long long>(eng.bf16_scratch_bytes()),
                                static_cast<unsigned long long>(vmin));
                    std::fflush(stdout);
                } else {
                    std::printf("ERR unknown command %s\n", cmd.c_str());
                    std::fflush(stdout);
                }
            }
            return 0;
        }

        if (mode == "tap") {
            if (tap_in_path.empty() || tap_out_path.empty()) {
                std::fprintf(stderr, "[architec-mg] FAIL --cvec-tap requires --cvec-tap-in and --cvec-tap-out\n");
                return 2;
            }
            const auto tkind = (tap_kind_str == "think_end")
                                   ? archi_mg::MgCvecTapKind::ThinkEnd
                                   : archi_mg::MgCvecTapKind::PromptEnd;
            std::vector<int32_t> think_end_toks;
            if (!tap_think_end_str.empty()) {
                parse_csv_tokens(tap_think_end_str, think_end_toks);
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (!eng.collect_tap_acvi(tap_in_path, tap_out_path, tkind, tap_with_cvec,
                                      think_end_toks, tap_max_rollout, err)) {
                std::fprintf(stderr, "[architec-mg] FAIL collect_tap_acvi: %s\n", err.c_str());
                return 1;
            }
            const double tap_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[architec-mg] tap_done kind=%s steered=%s elapsed_ms=%.1f out=%s\n",
                        tap_kind_str.c_str(), tap_with_cvec ? "true" : "false", tap_ms, tap_out_path.c_str());
            return 0;
        }

        std::vector<int32_t> prompt;
        if (!tokens_arg.empty()) {
            if (!parse_csv_tokens(tokens_arg, prompt)) {
                std::fprintf(stderr, "[architec-mg] FAIL parse --tokens\n");
                return 1;
            }
        } else {
            prompt.resize(prompt_len);
            prompt[0] = eng.config().bos_token_id;
            for (uint32_t i = 1u; i < prompt_len; ++i) prompt[i] = static_cast<int32_t>(100u + (i % 1000u));
        }

        archi_mg::MgSamplingParams sp{};
        sp.temperature = temp;
        sp.top_p = top_p;
        sp.top_k = static_cast<int32_t>(top_k);
        archi_mg::MgTokenSampler sampler;
        sampler.reset(sp, eng.config().vocab_size);
        for (int32_t t : prompt) sampler.observe(t);

        std::vector<archi_mg::vision::MgVisionEncodeResult> enc_images;
        double vision_ms = 0.0;
        if (!image_paths.empty()) {
            if (!eng.is_vision_loaded()) {
                std::fprintf(stderr, "[architec-mg] FAIL --image requires --mmproj <mmproj-BF16.gguf>\n");
                return 2;
            }
            enc_images.reserve(image_paths.size());
            for (const auto& ip : image_paths) {
                archi_mg::vision::MgVisionEncodeResult er{};
                if (!eng.encode_image_file(ip, image_max_tokens, er, err)) {
                    std::fprintf(stderr, "[architec-mg] FAIL encode_image_file(%s): %s\n", ip.c_str(), err.c_str());
                    return 1;
                }
                vision_ms += er.encode_ms;
                std::fprintf(stderr, "[architec-mg] encoded image %s -> %u tokens (%ux%u, %.1f ms)\n",
                             ip.c_str(), er.n_tokens, er.out_w, er.out_h, er.encode_ms);
                enc_images.push_back(std::move(er));
            }
        }

        std::vector<float> logits;
        uint64_t vram_min = eng.query_free_vram_mib();
        uint32_t expanded_prompt_tokens = static_cast<uint32_t>(prompt.size());
        const auto t_pf0 = std::chrono::steady_clock::now();
        if (!enc_images.empty()) {
            if (!eng.forward_prefill_multimodal(prompt, enc_images, logits, expanded_prompt_tokens, err)) {
                std::fprintf(stderr, "[architec-mg] FAIL multimodal prefill: %s\n", err.c_str());
                return 1;
            }
        } else {
            if (!eng.forward_prefill(prompt, logits, err)) {
                std::fprintf(stderr, "[architec-mg] FAIL prefill: %s\n", err.c_str());
                return 1;
            }
        }
        const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        const uint64_t v_after_pf = eng.query_free_vram_mib();
        if (v_after_pf > 0u && (vram_min == 0u || v_after_pf < vram_min)) vram_min = v_after_pf;

        if (!dump_logits_path.empty()) {
            std::ofstream lf(dump_logits_path, std::ios::binary);
            if (!lf || !lf.write(reinterpret_cast<const char*>(logits.data()),
                                 static_cast<std::streamsize>(logits.size() * sizeof(float)))) {
                std::fprintf(stderr, "[architec-mg] FAIL write --dump-logits %s\n", dump_logits_path.c_str());
                return 1;
            }
        }

        std::vector<int32_t> generated;
        generated.reserve(gen_tokens + 2u);
        int32_t next_tok = sampler.sample(logits.data());
        generated.push_back(next_tok);
        sampler.observe(next_tok);

        double graph_warmup_ms = 0.0;
        const bool fast_greedy = (temp <= 0.0f);
        const bool use_dflash = eng.is_dflash_loaded() && (draft_gear != archi_mg::MgDraftGearMode::Off);
        archi_mg::MgDraftGearController gear_ctrl;
        gear_ctrl.configure_for_verify_ratio(eng.recommended_verify_ratio());
        gear_ctrl.reset(use_dflash ? draft_gear : archi_mg::MgDraftGearMode::Off);

        if (mode == "bench") {
            // Warm up outside the steady-state timer (captures M=1 and/or M=8 SYCL Graph compilation once!)
            const auto t_w0 = std::chrono::steady_clock::now();
            if (use_dflash) {
                std::vector<int32_t> wtoks;
                archi_mg::MgDraftGearController w_gear;
                w_gear.configure_for_verify_ratio(eng.recommended_verify_ratio());
                w_gear.reset(draft_gear);
                for (uint32_t w = 0u; w < 2u; ++w) {
                    if (!eng.forward_speculative_step(next_tok, 16u, sampler, w_gear, wtoks, err, !use_graph)) {
                        std::fprintf(stderr, "[architec-mg] FAIL warmup dflash step %u: %s\n", w, err.c_str());
                        return 1;
                    }
                    if (!wtoks.empty()) next_tok = wtoks.back();
                }
            } else {
                for (uint32_t w = 0u; w < 2u; ++w) {
                    if (fast_greedy) {
                        if (!eng.forward_decode_one_greedy(next_tok, next_tok, err, !use_graph)) {
                            std::fprintf(stderr, "[architec-mg] FAIL warmup decode %u: %s\n", w, err.c_str());
                            return 1;
                        }
                    } else {
                        if (!eng.forward_decode_one(next_tok, logits, err, !use_graph)) {
                            std::fprintf(stderr, "[architec-mg] FAIL warmup decode %u: %s\n", w, err.c_str());
                            return 1;
                        }
                        next_tok = sampler.sample(logits.data());
                    }
                }
            }
            graph_warmup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_w0).count();
        }

        const uint32_t target_steps = (mode == "bench") ? gen_tokens : ((gen_tokens > 1u) ? (gen_tokens - 1u) : 0u);
        uint32_t dec_steps = 0u;
        const auto t_dc0 = std::chrono::steady_clock::now();
        if (use_dflash) {
            std::vector<int32_t> step_toks;
            while (dec_steps < target_steps) {
                if (mode == "generate" && eng.config().is_eos_token(next_tok)) break;
                const uint32_t rem = target_steps - dec_steps;
                if (!eng.forward_speculative_step(next_tok, rem, sampler, gear_ctrl, step_toks, err, !use_graph)) {
                    std::fprintf(stderr, "[architec-mg] FAIL speculative step at %u: %s\n", dec_steps, err.c_str());
                    return 1;
                }
                bool hit_eos = false;
                for (int32_t nt : step_toks) {
                    if (dec_steps >= target_steps) break;
                    ++dec_steps;
                    generated.push_back(nt);
                    next_tok = nt;
                    if (mode == "generate" && eng.config().is_eos_token(nt)) { hit_eos = true; break; }
                }
                if (hit_eos) break;
            }
        } else {
            for (uint32_t step = 0u; step < target_steps; ++step) {
                if (mode == "generate" && eng.config().is_eos_token(next_tok)) break;
                if (fast_greedy) {
                    if (!eng.forward_decode_one_greedy(next_tok, next_tok, err, !use_graph)) {
                        std::fprintf(stderr, "[architec-mg] FAIL decode step %u: %s\n", step, err.c_str());
                        return 1;
                    }
                } else {
                    if (!eng.forward_decode_one(next_tok, logits, err, !use_graph)) {
                        std::fprintf(stderr, "[architec-mg] FAIL decode step %u: %s\n", step, err.c_str());
                        return 1;
                    }
                    next_tok = sampler.sample(logits.data());
                }
                ++dec_steps;
                generated.push_back(next_tok);
                if (!fast_greedy) sampler.observe(next_tok);
            }
        }
        const double dc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dc0).count();
        const uint64_t vf_end = eng.query_free_vram_mib();
        if (vf_end > 0u && (vram_min == 0u || vf_end < vram_min)) vram_min = vf_end;
        const double pf_tps = (pf_ms > 0.0) ? (static_cast<double>(expanded_prompt_tokens) * 1000.0 / pf_ms) : 0.0;
        const double dc_tps = (dc_ms > 0.0 && dec_steps > 0u) ? (static_cast<double>(dec_steps) * 1000.0 / dc_ms) : 0.0;
        const auto& gs = gear_ctrl.stats();

        if (emit_json) {
            std::printf(
                "{\"version\":\"%s\",\"device\":\"%s\",\"load_ms\":%.2f,\"prompt_tokens\":%u,"
                "\"vision_ms\":%.2f,\"prefill_ms\":%.2f,\"prefill_tok_s\":%.2f,\"graph_warmup_ms\":%.2f,\"decode_tokens\":%u,\"decode_ms\":%.2f,"
                "\"decode_tok_s\":%.2f,\"graph_used\":%s,\"graph_records\":%u,\"verify_graph_records\":%u,\"verify_m16_graph_records\":%u,"
                "\"dflash_used\":%s,\"draft_gear\":\"%s\",\"spec_cycles\":%llu,\"gear0_steps\":%llu,"
                "\"gear1_cycles\":%llu,\"gear2_cycles\":%llu,\"gear3_cycles\":%llu,\"drafted_tokens\":%llu,\"accepted_drafts\":%llu,"
                "\"mean_accept_len\":%.3f,\"draft_accept_rate\":%.4f,\"draft_ms\":%.2f,\"verify_ms\":%.2f,\"inject_ms\":%.2f,\"dflash_vram_bytes\":%llu,"
                "\"cvec\":\"%s\",\"cvec_scale\":%.3f,"
                "\"eviction_guard\":%s,\"bf16_scratch_bytes\":%llu,\"vram_free_min_mib\":%llu,"
                "\"kv_bytes\":%llu,\"weight_vram_bytes\":%llu,"
                "\"uma_mode\":%s,\"uma_partial_mmap\":%s,\"host_mapped_bytes\":%llu,\"dflash_host_mapped_bytes\":%llu,"
                "\"prefill_chunk\":%u,\"vision_ondemand\":%s,\"vision_vram_bytes\":%llu}\n",
                kArchitecMgVersion, eng.device_name().c_str(), load_ms, expanded_prompt_tokens,
                vision_ms, pf_ms, pf_tps, graph_warmup_ms, dec_steps, dc_ms, dc_tps,
                (use_dflash ? (eng.last_verify_used_graph() || eng.last_decode_used_graph()) : eng.last_decode_used_graph()) ? "true" : "false",
                eng.graph_record_count(), eng.verify_graph_record_count(), eng.verify_m16_graph_record_count(),
                use_dflash ? "true" : "false", archi_mg::mg_draft_gear_mode_name(draft_gear),
                static_cast<unsigned long long>(gs.spec_cycles), static_cast<unsigned long long>(gs.gear0_steps),
                static_cast<unsigned long long>(gs.gear1_cycles), static_cast<unsigned long long>(gs.gear2_cycles),
                static_cast<unsigned long long>(gs.gear3_cycles),
                static_cast<unsigned long long>(gs.total_drafted), static_cast<unsigned long long>(gs.total_accepted_drafts),
                gs.mean_accept_len(), gs.draft_accept_rate(),
                gs.draft_ms_total, gs.verify_ms_total, gs.inject_ms_total,
                static_cast<unsigned long long>(eng.dflash_vram_bytes()),
                eng.cvec_summary().c_str(),
                eng.cvec_ctrl().req_scales[0],
                eng.eviction_guard_armed() ? "true" : "false",
                static_cast<unsigned long long>(eng.bf16_scratch_bytes()),
                static_cast<unsigned long long>(vram_min),
                static_cast<unsigned long long>(eng.kv().total_bytes()),
                static_cast<unsigned long long>(eng.weight_vram_bytes()),
                eng.effective_uma_mode() ? "true" : "false",
                eng.is_uma_partial_mapped() ? "true" : "false",
                static_cast<unsigned long long>(eng.host_mapped_bytes()),
                static_cast<unsigned long long>(eng.dflash_host_mapped_bytes()),
                eng.prefill_chunk(),
                eng.vision_is_ondemand() ? "true" : "false",
                static_cast<unsigned long long>(eng.vision_vram_bytes()));
        } else {
            std::printf("[architec-mg] device=%s load=%.1fms vision=%.1fms prefill=%u tok (%.2f tok/s) decode=%u tok (%.2f tok/s) graph=%s dflash=%s(gear=%s tau=%.2f) vram_min=%llu MiB\n",
                        eng.device_name().c_str(), load_ms, vision_ms, expanded_prompt_tokens, pf_tps, dec_steps, dc_tps,
                        (use_dflash ? (eng.last_verify_used_graph() || eng.last_decode_used_graph()) : eng.last_decode_used_graph()) ? "ON" : "OFF",
                        use_dflash ? "ON" : "OFF", archi_mg::mg_draft_gear_mode_name(draft_gear), gs.mean_accept_len(),
                        static_cast<unsigned long long>(vram_min));
            if (mode == "generate") {
                std::printf("generated_tokens=");
                for (size_t i = 0; i < generated.size(); ++i) {
                    std::printf("%s%d", (i ? "," : ""), generated[i]);
                }
                std::printf("\n");
            }
        }
        return 0;
    }

    print_usage();
    return 2;
}
