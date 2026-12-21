// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_mg_dflash_test.cpp - Phase MG-5 On-the-Fly VNNI INT8 XMX, Zero-Scratch Prefill,
// M=16 Fixed SYCL Graph & Dynamic 4-Gear Parity Test Suite:
//   1. Strict 0-ULP Canonical Q4_K check: M=1 == M=5 == M=8 == M=11 == M=16 == T=128/512 VNNI XMX == SLM-int2!
//      (Tests N=512, N=192 non-multiple-of-128 tail, and N=256 small-N + Xe2 micro-benchmark report)
//   2. Small-M BF16 XMX GEMM parity vs CPU oracle (T=5, 8, 16 for DFlash-2 conv_proj).
//   3. DFlash-2 grouped 2-tap dynamic conv, non-causal SWA attention (B=16), and GPU Top-16 selector walk (K=15) vs CPU.
//   4. Dynamic 4-gear EMA controller unit verification (Gear 0 <-> 1 <-> 2 <-> 3, 2x 8/8 streak, <3.85 demotion).
//   5. Synthetic 6-layer Muse Glimmer + 2-layer DFlash-2 GGUF End-to-End:
//        - Zero-scratch Prefill confirmation (bf16_scratch_bytes == 0)
//        - Fixed M=8 & M=16 SYCL Command Graphs Zero-Regraph across K4/K7/K15/Auto and CVec toggles
//        - T=0.0 Greedy 100% exact token-sequence match: off == k4 == k7 == k15 == auto (CVec OFF/SG/CR)
//        - Atomic Global/SWA/DFlash KV rollback (`truncate_kv`) exact regeneration match after M=16 step
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "architec_mg/mg_config.hpp"
#include "architec_mg/mg_dflash_config.hpp"
#include "../engine_mg/core/mg_engine.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (cond) {                                                                                \
            ++g_pass;                                                                              \
        } else {                                                                                   \
            ++g_fail;                                                                              \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__);                        \
        }                                                                                          \
    } while (0)

struct SynthGgufWriter {
    struct Kv {
        std::string key;
        uint32_t vtype;
        std::vector<uint8_t> payload;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t gtype;
        std::vector<uint8_t> bytes;
    };
    std::vector<Kv> kvs;
    std::vector<Tensor> tensors;

    static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t p = b.size(); b.resize(p + 4); std::memcpy(b.data() + p, &v, 4);
    }
    static void append_i32(std::vector<uint8_t>& b, int32_t v) {
        const size_t p = b.size(); b.resize(p + 4); std::memcpy(b.data() + p, &v, 4);
    }
    static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t p = b.size(); b.resize(p + 8); std::memcpy(b.data() + p, &v, 8);
    }
    static void append_f32(std::vector<uint8_t>& b, float v) {
        const size_t p = b.size(); b.resize(p + 4); std::memcpy(b.data() + p, &v, 4);
    }
    static void append_str(std::vector<uint8_t>& b, const std::string& s) {
        append_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> p; append_str(p, v); kvs.push_back({k, 8u, std::move(p)});
    }
    void add_u32(const std::string& k, uint32_t v) {
        std::vector<uint8_t> p; append_u32(p, v); kvs.push_back({k, 4u, std::move(p)});
    }
    void add_f32(const std::string& k, float v) {
        std::vector<uint8_t> p; append_f32(p, v); kvs.push_back({k, 6u, std::move(p)});
    }
    void add_bool(const std::string& k, bool v) {
        std::vector<uint8_t> p = {v ? uint8_t(1) : uint8_t(0)}; kvs.push_back({k, 7u, std::move(p)});
    }
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& arr) {
        std::vector<uint8_t> p; append_u32(p, 4u); append_u64(p, arr.size());
        for (uint32_t v : arr) append_u32(p, v);
        kvs.push_back({k, 9u, std::move(p)});
    }
    void add_bool_arr(const std::string& k, const std::vector<bool>& arr) {
        std::vector<uint8_t> p; append_u32(p, 7u); append_u64(p, arr.size());
        for (bool v : arr) p.push_back(v ? uint8_t(1) : uint8_t(0));
        kvs.push_back({k, 9u, std::move(p)});
    }
    void add_tensor(const std::string& name, const std::vector<uint64_t>& dims, uint32_t gtype, std::vector<uint8_t> bytes) {
        tensors.push_back({name, dims, gtype, std::move(bytes)});
    }

    bool write_file(const std::string& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        append_u32(hdr, 3u);
        append_u64(hdr, tensors.size());
        append_u64(hdr, kvs.size());
        for (const auto& kv : kvs) {
            append_str(hdr, kv.key);
            append_u32(hdr, kv.vtype);
            hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
        }
        uint64_t cur_off = 0u;
        for (const auto& t : tensors) {
            append_str(hdr, t.name);
            append_u32(hdr, static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) append_u64(hdr, d);
            append_u32(hdr, t.gtype);
            append_u64(hdr, cur_off);
            cur_off = ((cur_off + t.bytes.size() + 31u) / 32u) * 32u;
        }
        while ((hdr.size() % 32u) != 0u) hdr.push_back(0u);
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        for (const auto& t : tensors) {
            f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
            const size_t pad = ((t.bytes.size() + 31u) / 32u) * 32u - t.bytes.size();
            for (size_t i = 0; i < pad; ++i) { char z = 0; f.write(&z, 1); }
        }
        return static_cast<bool>(f);
    }
};

uint16_t f32_to_f16_le(float f) noexcept {
    sycl::half h = static_cast<sycl::half>(f);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, 2);
    return bits;
}

std::vector<uint8_t> make_q4k_matrix(uint32_t N, uint32_t K, uint32_t seed) {
    const uint32_t nb = K / 256u;
    std::vector<uint8_t> buf(static_cast<size_t>(N) * nb * 144u, 0u);
    uint32_t st = seed ^ 0x9E3779B9u;
    auto nxt = [&]() -> uint32_t { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t b = 0u; b < nb; ++b) {
            uint8_t* blk = buf.data() + (static_cast<size_t>(r) * nb + b) * 144u;
            const float d = 0.008f + 0.003f * static_cast<float>(nxt() & 7u);
            const float dm = 0.003f + 0.001f * static_cast<float>(nxt() & 7u);
            const uint16_t hd = f32_to_f16_le(d);
            const uint16_t hm = f32_to_f16_le(dm);
            blk[0] = static_cast<uint8_t>(hd & 0xFFu); blk[1] = static_cast<uint8_t>(hd >> 8);
            blk[2] = static_cast<uint8_t>(hm & 0xFFu); blk[3] = static_cast<uint8_t>(hm >> 8);
            for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(nxt() & 0xFFu);
            for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(nxt() & 0xFFu);
        }
    }
    return buf;
}

std::vector<uint8_t> make_bf16_matrix(uint32_t N, uint32_t K, uint32_t seed, float scale = 0.05f) {
    std::vector<uint8_t> buf(static_cast<size_t>(N) * K * 2u);
    uint32_t st = seed ^ 0x517CC1B7u;
    auto nxt = [&]() -> uint32_t { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    auto* dst = reinterpret_cast<uint16_t*>(buf.data());
    for (size_t i = 0u; i < static_cast<size_t>(N) * K; ++i) {
        const float v = (static_cast<float>(static_cast<int32_t>(nxt() % 201u) - 100) / 100.0f) * scale;
        dst[i] = archi_mg::f32_to_bf16_rne(v);
    }
    return buf;
}

std::vector<uint8_t> make_f32_vec(size_t n, float val, float jitter = 0.0f, uint32_t seed = 1u) {
    std::vector<uint8_t> buf(n * 4u);
    auto* dst = reinterpret_cast<float*>(buf.data());
    uint32_t st = seed ^ 0xA5A55A5Au;
    auto nxt = [&]() -> uint32_t { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (size_t i = 0u; i < n; ++i) {
        const float j = (jitter > 0.0f) ? (static_cast<float>(static_cast<int32_t>(nxt() % 201u) - 100) / 100.0f) * jitter : 0.0f;
        dst[i] = archi_mg::quantize_bf16_one_plus_w((val - 1.0f) + j);
    }
    return buf;
}

std::vector<uint8_t> make_f32_raw(size_t n, uint32_t seed, float scale) {
    std::vector<uint8_t> buf(n * 4u);
    auto* dst = reinterpret_cast<float*>(buf.data());
    uint32_t st = seed ^ 0x243F6A88u;
    auto nxt = [&]() -> uint32_t { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (size_t i = 0u; i < n; ++i) {
        dst[i] = (static_cast<float>(static_cast<int32_t>(nxt() % 201u) - 100) / 100.0f) * scale;
    }
    return buf;
}

} // namespace

int main() {
    using namespace archi_mg;
    using namespace archi_mg::kernels;

    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
    sycl::queue q(dev, sycl::property::queue::in_order{});
    std::fprintf(stderr, "[mg-dflash-test] device=%s\n", dev.get_info<sycl::info::device::name>().c_str());

    // =========================================================================
    // 1. Phase MG-5 Strict 0-ULP Q4_K Check (M=1 == M=5 == M=8 == M=11 == M=16 == T=512 VNNI XMX == SLM-int2)
    // =========================================================================
    {
        const bool has_i8_xmx = detail_mg_q::mg_device_supports_int8_xmx_cached(dev);
        const bool has_bf16_xmx = detail_mg_q::mg_device_supports_bf16_xmx_cached(dev);
        std::fprintf(stderr, "[mg-dflash-test] int8_xmx=%s bf16_xmx=%s\n",
                     has_i8_xmx ? "YES" : "NO", has_bf16_xmx ? "YES" : "NO");

        auto check_q4k_0ulp_shape = [&](uint32_t N, uint32_t K, const char* tag) {
            const uint32_t M_BIG = 512u;
            const auto w1 = make_q4k_matrix(N, K, 11u + N);
            const auto w2 = make_q4k_matrix(N, K, 22u + N);
            std::vector<float> X(static_cast<size_t>(M_BIG) * K);
            for (size_t i = 0u; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.031f);

            uint8_t* dw1 = sycl::malloc_device<uint8_t>(w1.size(), q);
            uint8_t* dw2 = sycl::malloc_device<uint8_t>(w2.size(), q);
            float* dX = sycl::malloc_device<float>(X.size(), q);
            float* dY1_ref = sycl::malloc_device<float>(static_cast<size_t>(M_BIG) * N, q);
            float* dY2_ref = sycl::malloc_device<float>(static_cast<size_t>(M_BIG) * N, q);
            float* dY1_out = sycl::malloc_device<float>(static_cast<size_t>(M_BIG) * N, q);
            float* dY2_out = sycl::malloc_device<float>(static_cast<size_t>(M_BIG) * N, q);
            uint32_t* dAct = sycl::malloc_device<uint32_t>(1u, q);
            auto* dXq = sycl::malloc_device<detail_mg_q::MgQ81Block>(static_cast<size_t>(M_BIG) * (K / 32u), q);

            q.memcpy(dw1, w1.data(), w1.size());
            q.memcpy(dw2, w2.data(), w2.size());
            q.memcpy(dX, X.data(), X.size() * sizeof(float));

            // Reference: M=1 Canonical Q4kGemvCoalescedDp4aKernel for tokens [0..15] and [504..511]
            for (uint32_t t = 0u; t < 16u; ++t) {
                launch_mg_quantize_q81(q, dX + static_cast<size_t>(t) * K, dXq + static_cast<size_t>(t) * (K / 32u), K);
                launch_mg_gemv_t1_pair(q, dw1, kMgGgmlQ4_K, dY1_ref + static_cast<size_t>(t) * N,
                                       dw2, kMgGgmlQ4_K, dY2_ref + static_cast<size_t>(t) * N,
                                       dX + static_cast<size_t>(t) * K, N, K, dXq + static_cast<size_t>(t) * (K / 32u));
            }
            for (uint32_t t = M_BIG - 8u; t < M_BIG; ++t) {
                launch_mg_quantize_q81(q, dX + static_cast<size_t>(t) * K, dXq + static_cast<size_t>(t) * (K / 32u), K);
                launch_mg_gemv_t1_pair(q, dw1, kMgGgmlQ4_K, dY1_ref + static_cast<size_t>(t) * N,
                                       dw2, kMgGgmlQ4_K, dY2_ref + static_cast<size_t>(t) * N,
                                       dX + static_cast<size_t>(t) * K, N, K, dXq + static_cast<size_t>(t) * (K / 32u));
            }
            std::vector<float> y1_ref(static_cast<size_t>(M_BIG) * N), y2_ref(static_cast<size_t>(M_BIG) * N);
            q.memcpy(y1_ref.data(), dY1_ref, y1_ref.size() * sizeof(float));
            q.memcpy(y2_ref.data(), dY2_ref, y2_ref.size() * sizeof(float)).wait();

            auto verify_range = [&](uint32_t n_check_toks, uint32_t start_tok = 0u) -> float {
                std::vector<float> y1(static_cast<size_t>(n_check_toks) * N), y2(static_cast<size_t>(n_check_toks) * N);
                q.memcpy(y1.data(), dY1_out + static_cast<size_t>(start_tok) * N, y1.size() * sizeof(float));
                q.memcpy(y2.data(), dY2_out + static_cast<size_t>(start_tok) * N, y2.size() * sizeof(float)).wait();
                float md = 0.0f;
                for (size_t i = 0u; i < y1.size(); ++i) {
                    const size_t ri = static_cast<size_t>(start_tok) * N + i;
                    md = (std::max)(md, std::fabs(y1_ref[ri] - y1[i]));
                    md = (std::max)(md, std::fabs(y2_ref[ri] - y2[i]));
                }
                return md;
            };

            // (a) Masked Gear 1 (active_m=5 inside fixed M=8 launch)
            const uint32_t act5 = 5u;
            q.memcpy(dAct, &act5, sizeof(uint32_t));
            launch_mg_quantize_q81_batch(q, dX, dXq, 8u, K, dAct);
            launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_out, dw2, kMgGgmlQ4_K, dY2_out, dX, 8u, N, K, dXq, dAct);
            const float d_m5 = verify_range(5u);

            // (b) Full Gear 2 (active_m=8)
            const uint32_t act8 = 8u;
            q.memcpy(dAct, &act8, sizeof(uint32_t));
            launch_mg_quantize_q81_batch(q, dX, dXq, 8u, K, dAct);
            launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_out, dw2, kMgGgmlQ4_K, dY2_out, dX, 8u, N, K, dXq, dAct);
            const float d_m8 = verify_range(8u);

            // (c) Masked Gear 3 (active_m=11 inside fixed M=16 launch)
            const uint32_t act11 = 11u;
            q.memcpy(dAct, &act11, sizeof(uint32_t));
            launch_mg_quantize_q81_batch(q, dX, dXq, 16u, K, dAct);
            launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_out, dw2, kMgGgmlQ4_K, dY2_out, dX, 16u, N, K, dXq, dAct);
            const float d_m11 = verify_range(11u);

            // (d) Full Gear 3 (active_m=16)
            const uint32_t act16 = 16u;
            q.memcpy(dAct, &act16, sizeof(uint32_t));
            launch_mg_quantize_q81_batch(q, dX, dXq, 16u, K, dAct);
            launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_out, dw2, kMgGgmlQ4_K, dY2_out, dX, 16u, N, K, dXq, dAct);
            const float d_m16 = verify_range(16u);

            // (e) Zero-scratch Prefill T=512 (WM=64) and WM=128
            launch_mg_quantize_q81_batch(q, dX, dXq, M_BIG, K, nullptr);
            launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_out, dw2, kMgGgmlQ4_K, dY2_out, dX, M_BIG, N, K, dXq, nullptr);
            const float d_p512_head = verify_range(16u, 0u);
            const float d_p512_tail = verify_range(8u, M_BIG - 8u);
            float d_p512_wm128 = 0.0f;
            if (has_i8_xmx) {
                launch_mg_q4k_vnni_xmx_variant(q, dw1, dw2, dXq, dY1_out, dY2_out, M_BIG, N, K, false, nullptr, 8);
                d_p512_wm128 = (std::max)(verify_range(16u, 0u), verify_range(8u, M_BIG - 8u));
            }

            // (f) Canonical SLM-int2 fallback check (M=8)
            launch_mg_q4k_gemm_multicol_dp4a(q, dw1, dw2, dXq, dY1_out, dY2_out, 8u, N, K, false, nullptr);
            const float d_slm = verify_range(8u);

            // (g) Phase MG-5 v7/v8 SoA Direct-2D-A GRF-128 Verify (M=5/8/11/16, 4SB, ZeroSlmDp4a) & FULL_256 ci[4] / 1BSB Prefill (T=128)
            float d_soa_m5 = 0.0f, d_soa_m8 = 0.0f, d_soa_m11 = 0.0f, d_soa_m16 = 0.0f, d_soa_pf = 0.0f, d_soa_zdp = 0.0f, d_soa_pf256 = 0.0f;
            if (has_i8_xmx) {
                auto* dXqs = sycl::malloc_device<int8_t>(static_cast<size_t>(M_BIG) * K, q);
                auto* dXds = sycl::malloc_device<sycl::half2>(static_cast<size_t>(M_BIG) * (K / 32u), q);
                q.memcpy(dAct, &act5, sizeof(uint32_t));
                launch_mg_quantize_q81_soa(q, dX, dXqs, dXds, 8u, K, dAct);
                launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_out, dw2, kMgGgmlQ4_K, dY2_out, dX, 8u, N, K, nullptr, dAct, nullptr, 0u, nullptr, nullptr, dXqs, dXds);
                d_soa_m5 = verify_range(5u);

                q.memcpy(dAct, &act8, sizeof(uint32_t));
                launch_mg_quantize_q81_soa(q, dX, dXqs, dXds, 8u, K, dAct);
                launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_out, dw2, kMgGgmlQ4_K, dY2_out, dX, 8u, N, K, nullptr, dAct, nullptr, 0u, nullptr, nullptr, dXqs, dXds);
                d_soa_m8 = verify_range(8u);

                launch_mg_q4k_vnni_xmx_soa_variant(q, dw1, dw2, dXqs, dXds, dY1_out, dY2_out, 8u, N, K, false, dAct, 2);
                d_soa_zdp = verify_range(8u);

                q.memcpy(dAct, &act11, sizeof(uint32_t));
                launch_mg_quantize_q81_soa(q, dX, dXqs, dXds, 16u, K, dAct);
                launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_out, dw2, kMgGgmlQ4_K, dY2_out, dX, 16u, N, K, nullptr, dAct, nullptr, 0u, nullptr, nullptr, dXqs, dXds);
                d_soa_m11 = verify_range(11u);

                q.memcpy(dAct, &act16, sizeof(uint32_t));
                launch_mg_quantize_q81_soa(q, dX, dXqs, dXds, 16u, K, dAct);
                launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_out, dw2, kMgGgmlQ4_K, dY2_out, dX, 16u, N, K, nullptr, dAct, nullptr, 0u, nullptr, nullptr, dXqs, dXds);
                d_soa_m16 = verify_range(16u);

                launch_mg_quantize_q81_soa(q, dX, dXqs, dXds, M_BIG, K, nullptr);
                launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_out, dw2, kMgGgmlQ4_K, dY2_out, dX, M_BIG, N, K, nullptr, nullptr, nullptr, 0u, nullptr, nullptr, dXqs, dXds);
                d_soa_pf = (std::max)(verify_range(16u, 0u), verify_range(8u, M_BIG - 8u));

                launch_mg_q4k_vnni_xmx_soa_variant(q, dw1, dw2, dXqs, dXds, dY1_out, dY2_out, M_BIG, N, K, false, nullptr, 14);
                d_soa_pf256 = (std::max)(verify_range(16u, 0u), verify_range(8u, M_BIG - 8u));

                // (h) Phase MG-5.1: Verify all candidate M=16 (var 15..19) & M=8 (var 20..22) kernels across boundary T=9..16 active_m!
                float d_mg51_m16 = 0.0f, d_mg51_m8 = 0.0f;
                for (uint32_t act_m : {9u, 11u, 15u, 16u}) {
                    q.memcpy(dAct, &act_m, sizeof(uint32_t));
                    launch_mg_quantize_q81_soa(q, dX, dXqs, dXds, 16u, K, dAct);
                    for (int var : {15, 16, 17, 18, 19, 23, 24, 25}) {
                        q.memset(dY1_out, 0, static_cast<size_t>(16u) * N * sizeof(float));
                        q.memset(dY2_out, 0, static_cast<size_t>(16u) * N * sizeof(float));
                        launch_mg_q4k_vnni_xmx_soa_variant(q, dw1, dw2, dXqs, dXds, dY1_out, dY2_out, 16u, N, K, false, dAct, var);
                        d_mg51_m16 = (std::max)(d_mg51_m16, verify_range(act_m));
                    }
                    // Also check unmasked exact T = act_m (e.g., DFlash-2 lm_head T=15!)
                    launch_mg_quantize_q81_soa(q, dX, dXqs, dXds, act_m, K, nullptr);
                    for (int var : {15, 16, 17, 18, 19, 23, 24, 25}) {
                        launch_mg_q4k_vnni_xmx_soa_variant(q, dw1, dw2, dXqs, dXds, dY1_out, dY2_out, act_m, N, K, false, nullptr, var);
                        d_mg51_m16 = (std::max)(d_mg51_m16, verify_range(act_m));
                    }
                }
                for (uint32_t act_m : {5u, 8u}) {
                    q.memcpy(dAct, &act_m, sizeof(uint32_t));
                    launch_mg_quantize_q81_soa(q, dX, dXqs, dXds, 8u, K, dAct);
                    for (int var : {20, 21, 22, 26, 27}) {
                        launch_mg_q4k_vnni_xmx_soa_variant(q, dw1, dw2, dXqs, dXds, dY1_out, dY2_out, 8u, N, K, false, dAct, var);
                        d_mg51_m8 = (std::max)(d_mg51_m8, verify_range(act_m));
                    }
                }
                CHECK(d_mg51_m16 == 0.0f && d_mg51_m8 == 0.0f,
                      "Phase MG-5.1 M=16 (var 15..19, T=9..16) & M=8 (var 20..22, T=5/8) must be 0-ULP identical to M=1 GEMV");
                sycl::free(dXqs, q); sycl::free(dXds, q);
            }

            CHECK(d_m5 == 0.0f && d_m8 == 0.0f, "Q4_K M=5/M=8 VNNI XMX must be 0-ULP identical to M=1 GEMV");
            CHECK(d_m11 == 0.0f && d_m16 == 0.0f, "Q4_K M=11/M=16 VNNI XMX must be 0-ULP identical to M=1 GEMV");
            CHECK(d_p512_head == 0.0f && d_p512_tail == 0.0f && d_p512_wm128 == 0.0f,
                  "Q4_K T=512 Prefill VNNI XMX (WM=64 & WM=128) must be 0-ULP identical to M=1 GEMV");
            CHECK(d_slm == 0.0f, "Q4_K Canonical SLM-int2 fallback must be 0-ULP identical to M=1 GEMV");
            CHECK(d_soa_m5 == 0.0f && d_soa_m8 == 0.0f && d_soa_m11 == 0.0f && d_soa_m16 == 0.0f && d_soa_pf == 0.0f && d_soa_zdp == 0.0f && d_soa_pf256 == 0.0f,
                  "Phase MG-5 v8 SoA DirectA-4SB, ZeroSlmDp4a & FULL_256 ci[4] must be 0-ULP identical to M=1 GEMV");
            std::fprintf(stderr,
                         "[mg-dflash-test] [PASS] Q4_K 0-ULP (%s N=%u K=%u): m5=%.1e m8=%.1e m11=%.1e m16=%.1e p512=%.1e/%.1e wm128=%.1e slm=%.1e soa=%.1e/%.1e/%.1e/%.1e/%.1e/%.1e/%.1e\n",
                         tag, N, K, d_m5, d_m8, d_m11, d_m16, d_p512_head, d_p512_tail, d_p512_wm128, d_slm,
                         d_soa_m5, d_soa_m8, d_soa_m11, d_soa_m16, d_soa_pf, d_soa_zdp, d_soa_pf256);

            sycl::free(dw1, q); sycl::free(dw2, q); sycl::free(dX, q);
            sycl::free(dY1_ref, q); sycl::free(dY2_ref, q);
            sycl::free(dY1_out, q); sycl::free(dY2_out, q);
            sycl::free(dAct, q); sycl::free(dXq, q);
        };

        check_q4k_0ulp_shape(512u, 512u, "std-WN128");
        check_q4k_0ulp_shape(192u, 512u, "tail-N192");
        check_q4k_0ulp_shape(256u, 512u, "small-N256");

        // Phase MG-5.1 Medium-N (N=6656, K=1024) single-matrix 0-ULP parity & Xe2 micro-benchmark (ffn_down / wo geometry!)
        if (has_i8_xmx) {
            const uint32_t N_m = 6656u, K_m = 1024u;
            const auto wm = make_q4k_matrix(N_m, K_m, 6656u);
            std::vector<float> Xm(16u * K_m);
            for (size_t i = 0u; i < Xm.size(); ++i) Xm[i] = std::sin(static_cast<float>(i) * 0.019f);
            uint8_t* dwm = sycl::malloc_device<uint8_t>(wm.size(), q);
            float* dXm = sycl::malloc_device<float>(Xm.size(), q);
            float* dYm_ref = sycl::malloc_device<float>(16u * N_m, q);
            float* dYm_out = sycl::malloc_device<float>(16u * N_m, q);
            auto* dXqm = sycl::malloc_device<detail_mg_q::MgQ81Block>(16u * (K_m / 32u), q);
            auto* dXqs = sycl::malloc_device<int8_t>(16u * K_m, q);
            auto* dXds = sycl::malloc_device<sycl::half2>(16u * (K_m / 32u), q);
            uint32_t* dAct = sycl::malloc_device<uint32_t>(1u, q);
            q.memcpy(dwm, wm.data(), wm.size());
            q.memcpy(dXm, Xm.data(), Xm.size() * sizeof(float));
            for (uint32_t t = 0u; t < 16u; ++t) {
                launch_mg_quantize_q81(q, dXm + static_cast<size_t>(t) * K_m, dXqm + static_cast<size_t>(t) * (K_m / 32u), K_m);
                launch_mg_gemv_t1(q, dwm, kMgGgmlQ4_K, dXm + static_cast<size_t>(t) * K_m, dYm_ref + static_cast<size_t>(t) * N_m,
                                  N_m, K_m, false, dXqm + static_cast<size_t>(t) * (K_m / 32u));
            }
            std::vector<float> yref(16u * N_m), yout(16u * N_m);
            q.memcpy(yref.data(), dYm_ref, yref.size() * sizeof(float)).wait();
            float max_d16 = 0.0f, max_d8 = 0.0f;
            for (uint32_t act_m : {9u, 13u, 16u}) {
                q.memcpy(dAct, &act_m, sizeof(uint32_t));
                launch_mg_quantize_q81_soa(q, dXm, dXqs, dXds, 16u, K_m, dAct);
                for (int var : {8, 15, 16, 17, 18, 19, 23, 24, 25}) {
                    launch_mg_q4k_vnni_xmx_soa_variant(q, dwm, nullptr, dXqs, dXds, dYm_out, nullptr, 16u, N_m, K_m, false, dAct, var);
                    q.memcpy(yout.data(), dYm_out, static_cast<size_t>(act_m) * N_m * sizeof(float)).wait();
                    for (size_t i = 0u; i < static_cast<size_t>(act_m) * N_m; ++i)
                        max_d16 = (std::max)(max_d16, std::fabs(yref[i] - yout[i]));
                }
            }
            const uint32_t act8 = 8u;
            q.memcpy(dAct, &act8, sizeof(uint32_t));
            launch_mg_quantize_q81_soa(q, dXm, dXqs, dXds, 8u, K_m, dAct);
            for (int var : {6, 20, 21, 22, 26, 27}) {
                launch_mg_q4k_vnni_xmx_soa_variant(q, dwm, nullptr, dXqs, dXds, dYm_out, nullptr, 8u, N_m, K_m, false, dAct, var);
                q.memcpy(yout.data(), dYm_out, static_cast<size_t>(8u) * N_m * sizeof(float)).wait();
                for (size_t i = 0u; i < static_cast<size_t>(8u) * N_m; ++i)
                    max_d8 = (std::max)(max_d8, std::fabs(yref[i] - yout[i]));
            }
            CHECK(max_d16 == 0.0f && max_d8 == 0.0f, "Phase MG-5.1 N=6656 medium-N M=16(var 15..19) & M=8(var 20..22) strict 0-ULP");
            std::fprintf(stderr, "[mg-dflash-test] [PASS] Phase MG-5.1 N=6656x1024 0-ULP: m16=%.1e m8=%.1e\n", max_d16, max_d8);
            sycl::free(dwm, q); sycl::free(dXm, q); sycl::free(dYm_ref, q); sycl::free(dYm_out, q);
            sycl::free(dXqm, q); sycl::free(dXqs, q); sycl::free(dXds, q); sycl::free(dAct, q);
        }

        // 1b. Xe2 Micro-Benchmark: Old SLM-int2 vs New VNNI INT8 XMX (M=8, M=16, Prefill T=128)
        if (has_i8_xmx) {
            const uint32_t N_b = 4096u, K_b = 4096u, T_pf = 128u;
            const auto w1 = make_q4k_matrix(N_b, K_b, 77u);
            const auto w2 = make_q4k_matrix(N_b, K_b, 88u);
            std::vector<float> X(static_cast<size_t>(T_pf) * K_b, 0.25f);
            uint8_t* dw1 = sycl::malloc_device<uint8_t>(w1.size(), q);
            uint8_t* dw2 = sycl::malloc_device<uint8_t>(w2.size(), q);
            float* dX = sycl::malloc_device<float>(X.size(), q);
            float* dY1 = sycl::malloc_device<float>(static_cast<size_t>(T_pf) * N_b, q);
            float* dY2 = sycl::malloc_device<float>(static_cast<size_t>(T_pf) * N_b, q);
            auto* dXq = sycl::malloc_device<detail_mg_q::MgQ81Block>(static_cast<size_t>(T_pf) * (K_b / 32u), q);
            q.memcpy(dw1, w1.data(), w1.size());
            q.memcpy(dw2, w2.data(), w2.size());
            q.memcpy(dX, X.data(), X.size() * sizeof(float));
            launch_mg_quantize_q81_batch(q, dX, dXq, T_pf, K_b, nullptr);
            q.wait();

            auto bench_ms = [&](int reps, auto&& fn) -> double {
                fn(); q.wait();
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) fn();
                q.wait();
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            };
            const double wbytes = 2.0 * static_cast<double>(w1.size());
            const double ms_m1    = bench_ms(6, [&] { launch_mg_gemv_t1_pair(q, dw1, kMgGgmlQ4_K, dY1, dw2, kMgGgmlQ4_K, dY2, dX, N_b, K_b, dXq); });
            const double ms_old   = bench_ms(6, [&] { launch_mg_q4k_gemm_multicol_dp4a(q, dw1, dw2, dXq, dY1, dY2, 8u, N_b, K_b, false, nullptr); });
            const double ms_m8_w128 = bench_ms(6, [&] { launch_mg_q4k_vnni_xmx_variant(q, dw1, dw2, dXq, dY1, dY2, 8u, N_b, K_b, false, nullptr, 0); });
            const double ms_m8_s16  = bench_ms(6, [&] { launch_mg_q4k_vnni_xmx_variant(q, dw1, dw2, dXq, dY1, dY2, 8u, N_b, K_b, false, nullptr, 9); });
            const double ms_m8_s20  = bench_ms(6, [&] { launch_mg_q4k_vnni_xmx_variant(q, dw1, dw2, dXq, dY1, dY2, 8u, N_b, K_b, false, nullptr, 10); });
            const double ms_m8_g128 = bench_ms(6, [&] { launch_mg_q4k_vnni_xmx_variant(q, dw1, dw2, dXq, dY1, dY2, 8u, N_b, K_b, false, nullptr, 13); });
            const double ms_m16_w128= bench_ms(6, [&] { launch_mg_q4k_vnni_xmx_variant(q, dw1, dw2, dXq, dY1, dY2, 16u, N_b, K_b, false, nullptr, 3); });
            const double ms_m16_s16 = bench_ms(6, [&] { launch_mg_q4k_vnni_xmx_variant(q, dw1, dw2, dXq, dY1, dY2, 16u, N_b, K_b, false, nullptr, 11); });
            const double ms_m16_s20 = bench_ms(6, [&] { launch_mg_q4k_vnni_xmx_variant(q, dw1, dw2, dXq, dY1, dY2, 16u, N_b, K_b, false, nullptr, 12); });
            const double ms_p64   = bench_ms(4, [&] { launch_mg_q4k_vnni_xmx_variant(q, dw1, dw2, dXq, dY1, dY2, T_pf, N_b, K_b, false, nullptr, 7); });
            const double ms_p128  = bench_ms(4, [&] { launch_mg_q4k_vnni_xmx_variant(q, dw1, dw2, dXq, dY1, dY2, T_pf, N_b, K_b, false, nullptr, 8); });
            std::fprintf(stderr,
                         "[mg-dflash-test] [BENCH-Xe2 pair 2x(4096x4096) %.2f MB] M=1 %.3f ms (%.1f GB/s) | "
                         "M=8 SLM %.3f / W128 %.3f / 1SG-16 %.3f / 1SG-20 %.3f (%.1f GB/s) / 1SG-WG128 %.3f ms | "
                         "M=16 W128 %.3f / 1SG-16 %.3f / 1SG-20 %.3f (%.1f GB/s) | T=128 WM64 %.3f / WM128 %.3f ms\n",
                         wbytes / 1e6,
                         ms_m1, wbytes / (ms_m1 * 1e6),
                         ms_old, ms_m8_w128, ms_m8_s16, ms_m8_s20, wbytes / (ms_m8_s20 * 1e6), ms_m8_g128,
                         ms_m16_w128, ms_m16_s16, ms_m16_s20, wbytes / (ms_m16_s20 * 1e6),
                         ms_p64, ms_p128);
            sycl::free(dw1, q); sycl::free(dw2, q); sycl::free(dX, q);
            sycl::free(dY1, q); sycl::free(dY2, q); sycl::free(dXq, q);
        }

        // 1c. Small-M BF16 XMX GEMM parity (DFlash-2 conv_proj N=1664, K=512 for T=5, 8, 16)
        {
            const uint32_t Nb = 1664u, Kb = 512u;
            const auto wb = make_bf16_matrix(Nb, Kb, 333u, 0.05f);
            uint8_t* dwb = sycl::malloc_device<uint8_t>(wb.size(), q);
            q.memcpy(dwb, wb.data(), wb.size());
            for (uint32_t Tb : {5u, 8u, 16u}) {
                std::vector<float> Xb(static_cast<size_t>(Tb) * Kb);
                for (size_t i = 0; i < Xb.size(); ++i) Xb[i] = std::cos(static_cast<float>(i) * 0.023f);
                std::vector<float> y_cpu(static_cast<size_t>(Tb) * Nb, 0.0f), y_gpu(static_cast<size_t>(Tb) * Nb, 0.0f);
                mg_linear_cpu(wb.data(), kMgGgmlBF16, static_cast<size_t>(Kb) * 2u, Xb.data(), y_cpu.data(), Tb, Nb, Kb);

                float* dXb = sycl::malloc_device<float>(Xb.size(), q);
                float* dYb = sycl::malloc_device<float>(y_gpu.size(), q);
                uint16_t* dXbf = sycl::malloc_device<uint16_t>(Xb.size(), q);
                q.memcpy(dXb, Xb.data(), Xb.size() * sizeof(float));
                launch_mg_linear(q, dwb, kMgGgmlBF16, dXb, dYb, Tb, Nb, Kb, nullptr, 0u, false, nullptr, nullptr, dXbf);
                q.memcpy(y_gpu.data(), dYb, y_gpu.size() * sizeof(float)).wait();
                double e2 = 0.0, r2 = 0.0;
                for (size_t i = 0; i < y_cpu.size(); ++i) {
                    const double d = static_cast<double>(y_cpu[i]) - static_cast<double>(y_gpu[i]);
                    e2 += d * d; r2 += static_cast<double>(y_cpu[i]) * static_cast<double>(y_cpu[i]);
                }
                const double rel = std::sqrt(e2 / (std::max)(1e-30, r2));
                CHECK(rel < 5e-3, "Small-M BF16 XMX GEMM parity vs CPU oracle (T=5/8/16)");
                sycl::free(dXb, q); sycl::free(dYb, q); sycl::free(dXbf, q);
            }
            sycl::free(dwb, q);
            std::fprintf(stderr, "[mg-dflash-test] [PASS] Small-M BF16 XMX GEMM parity (T=5/8/16, N=1664, K=512)\n");
        }
    }

    // =========================================================================
    // 2. DFlash-2 Conv + Non-Causal SWA Attn + Top-16 Selector GPU vs CPU Parity
    // =========================================================================
    {
        // 2a. Grouped 2-tap Dynamic Conv (side 0 & side 1, B=16 for K=15!)
        const uint32_t B = 16u, D = 256u, Ksz = 2u, Grp = 16u, Ng = D / Grp;
        std::vector<float> x(B * D), dyn(B * 2 * Ksz * Ng), base(2 * Ksz * D);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.07f);
        for (size_t i = 0; i < dyn.size(); ++i) dyn[i] = std::cos(static_cast<float>(i) * 0.13f) * 0.2f;
        for (size_t i = 0; i < base.size(); ++i) base[i] = std::sin(static_cast<float>(i) * 0.11f) * 0.3f;

        float* dx = sycl::malloc_device<float>(x.size(), q);
        float* dd = sycl::malloc_device<float>(dyn.size(), q);
        float* db = sycl::malloc_device<float>(base.size(), q);
        float* dy = sycl::malloc_device<float>(x.size(), q);
        q.memcpy(dx, x.data(), x.size() * 4);
        q.memcpy(dd, dyn.data(), dyn.size() * 4);
        q.memcpy(db, base.data(), base.size() * 4);

        for (uint32_t side = 0u; side < 2u; ++side) {
            std::vector<float> y_cpu(B * D), y_gpu(B * D);
            mg_dflash2_conv_cpu(x.data(), dyn.data(), base.data(), y_cpu.data(), B, D, Ksz, Grp, side);
            launch_mg_dflash2_conv(q, dx, dd, db, dy, B, D, Ksz, Grp, side);
            q.memcpy(y_gpu.data(), dy, y_gpu.size() * 4).wait();
            float me = 0.0f;
            for (size_t i = 0; i < y_cpu.size(); ++i) me = (std::max)(me, std::fabs(y_cpu[i] - y_gpu[i]));
            CHECK(me < 1e-5f, "DFlash-2 grouped 2-tap dynamic conv GPU/CPU parity");
        }
        sycl::free(dx, q); sycl::free(dd, q); sycl::free(db, q); sycl::free(dy, q);

        // 2b. Non-Causal SWA Attention (past wrapped context + 8-token non-causal block)
        const uint32_t H = 8u, HKV = 2u, HD = 64u, SWA = 12u, CAP = 16u, POS0 = 18u;
        std::vector<float> Q(B * H * HD), Kb(B * HKV * HD), Vb(B * HKV * HD);
        std::vector<float> Ck_f(CAP * HKV * HD), Cv_f(CAP * HKV * HD);
        std::vector<sycl::half> Ck_h(CAP * HKV * HD), Cv_h(CAP * HKV * HD);
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = std::sin(static_cast<float>(i) * 0.09f);
        for (size_t i = 0; i < Kb.size(); ++i) { Kb[i] = std::cos(static_cast<float>(i) * 0.05f); Vb[i] = std::sin(static_cast<float>(i) * 0.17f); }
        for (size_t i = 0; i < Ck_f.size(); ++i) {
            Ck_h[i] = static_cast<sycl::half>(std::cos(static_cast<float>(i) * 0.03f));
            Cv_h[i] = static_cast<sycl::half>(std::sin(static_cast<float>(i) * 0.06f));
            Ck_f[i] = static_cast<float>(Ck_h[i]);
            Cv_f[i] = static_cast<float>(Cv_h[i]);
        }
        const float kqs = 1.0f / std::sqrt(static_cast<float>(HD));
        std::vector<float> ao_cpu(B * H * HD), ao_gpu(B * H * HD);
        mg_dflash2_noncausal_attn_cpu(Q.data(), Kb.data(), Vb.data(), Ck_f.data(), Cv_f.data(),
                                      ao_cpu.data(), POS0, POS0, B, H, HKV, HD, SWA, CAP, kqs);
        float* dQ = sycl::malloc_device<float>(Q.size(), q);
        float* dKb = sycl::malloc_device<float>(Kb.size(), q);
        float* dVb = sycl::malloc_device<float>(Vb.size(), q);
        sycl::half* dCk = sycl::malloc_device<sycl::half>(Ck_h.size(), q);
        sycl::half* dCv = sycl::malloc_device<sycl::half>(Cv_h.size(), q);
        float* dAo = sycl::malloc_device<float>(ao_gpu.size(), q);
        q.memcpy(dQ, Q.data(), Q.size() * 4);
        q.memcpy(dKb, Kb.data(), Kb.size() * 4);
        q.memcpy(dVb, Vb.data(), Vb.size() * 4);
        q.memcpy(dCk, Ck_h.data(), Ck_h.size() * 2);
        q.memcpy(dCv, Cv_h.data(), Cv_h.size() * 2);
        launch_mg_dflash2_noncausal_attn(q, dQ, dKb, dVb, dCk, dCv, dAo, POS0, POS0, B, H, HKV, HD, SWA, CAP, kqs);
        q.memcpy(ao_gpu.data(), dAo, ao_gpu.size() * 4).wait();
        float me_a = 0.0f;
        for (size_t i = 0; i < ao_cpu.size(); ++i) me_a = (std::max)(me_a, std::fabs(ao_cpu[i] - ao_gpu[i]));
        CHECK(me_a < 2e-3f, "DFlash-2 non-causal SWA attention GPU/CPU parity");
        sycl::free(dQ, q); sycl::free(dKb, q); sycl::free(dVb, q); sycl::free(dCk, q); sycl::free(dCv, q); sycl::free(dAo, q);

        // 2c. GPU Top-16 + Left-to-Right Pairwise Path Selector Walk vs CPU (K=15!)
        const uint32_t Ks = 15u, V = 1024u, Tk = 16u, Rk = 64u;
        std::vector<float> logits(Ks * V), gate(Ks * Rk);
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = std::sin(static_cast<float>(i) * 0.23f) * 3.0f;
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = std::cos(static_cast<float>(i) * 0.19f) * 0.5f;
        std::vector<uint16_t> sprev(V * Rk), snext(V * Rk);
        for (size_t i = 0; i < V * Rk; ++i) {
            sprev[i] = f32_to_bf16_rne(std::sin(static_cast<float>(i) * 0.017f) * 0.4f);
            snext[i] = f32_to_bf16_rne(std::cos(static_cast<float>(i) * 0.029f) * 0.4f);
        }
        std::vector<int32_t> cids_cpu(Ks * Tk);
        std::vector<float> unary_cpu(Ks * Tk);
        for (uint32_t s = 0; s < Ks; ++s) {
            std::vector<std::pair<float, int32_t>> pairs(V);
            for (uint32_t i = 0; i < V; ++i) pairs[i] = {logits[s * V + i], static_cast<int32_t>(i)};
            std::partial_sort(pairs.begin(), pairs.begin() + Tk, pairs.end(),
                              [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            for (uint32_t c = 0; c < Tk; ++c) {
                cids_cpu[s * Tk + c] = pairs[c].second;
                unary_cpu[s * Tk + c] = pairs[c].first;
            }
        }
        std::vector<int32_t> draft_cpu(Ks), draft_gpu(Ks);
        std::vector<float> sc_cpu(Ks * Tk), sc_gpu(Ks * Tk);
        mg_dflash2_selector_walk_cpu(cids_cpu.data(), unary_cpu.data(), gate.data(), sprev.data(), snext.data(),
                                     42, Ks, Tk, Rk, 0.0f, draft_cpu.data(), sc_cpu.data());

        float* dL = sycl::malloc_device<float>(logits.size(), q);
        float* dG = sycl::malloc_device<float>(gate.size(), q);
        uint16_t* dP = sycl::malloc_device<uint16_t>(sprev.size(), q);
        uint16_t* dN = sycl::malloc_device<uint16_t>(snext.size(), q);
        int32_t* dCi = sycl::malloc_device<int32_t>(Ks * Tk, q);
        float* dCu = sycl::malloc_device<float>(Ks * Tk, q);
        int32_t* dDr = sycl::malloc_device<int32_t>(Ks, q);
        float* dSc = sycl::malloc_device<float>(Ks * Tk, q);
        q.memcpy(dL, logits.data(), logits.size() * 4);
        q.memcpy(dG, gate.data(), gate.size() * 4);
        q.memcpy(dP, sprev.data(), sprev.size() * 2);
        q.memcpy(dN, snext.data(), snext.size() * 2);
        launch_mg_dflash2_selector(q, dL, dG, dP, dN, dCi, dCu, dDr, dSc, 42, Ks, V, Tk, Rk, 0.0f, 0.0f, 0ull);
        q.memcpy(draft_gpu.data(), dDr, Ks * 4);
        q.memcpy(sc_gpu.data(), dSc, Ks * Tk * 4).wait();

        CHECK(draft_cpu == draft_gpu, "DFlash-2 GPU Top-16 + Left-to-Right selector walk must match CPU 100%");
        float me_s = 0.0f;
        for (size_t i = 0; i < sc_cpu.size(); ++i) me_s = (std::max)(me_s, std::fabs(sc_cpu[i] - sc_gpu[i]));
        CHECK(me_s < 1e-4f, "DFlash-2 GPU selector transition scores match CPU");

        // Also verify v8 2-Pass Parallel TopK-16 (P=16, vocab=8192) exact 100% match against CPU
        {
            const uint32_t V2 = 8192u, P2 = 16u;
            std::vector<float> l2(Ks * V2);
            uint32_t s2 = 314159u;
            for (auto& v : l2) { s2 = s2 * 1664525u + 1013904223u; v = (static_cast<float>(s2 & 0xFFFFu) / 32768.0f - 1.0f) * 8.0f; }
            std::vector<int32_t> ci_ref(Ks * Tk);
            for (uint32_t st = 0; st < Ks; ++st) {
                std::vector<std::pair<float, int32_t>> pr(V2);
                for (uint32_t v = 0; v < V2; ++v) pr[v] = {l2[st * V2 + v], static_cast<int32_t>(v)};
                std::partial_sort(pr.begin(), pr.begin() + Tk, pr.end(),
                    [](const auto& a, const auto& b) { return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second); });
                for (uint32_t c = 0; c < Tk; ++c) ci_ref[st * Tk + c] = pr[c].second;
            }
            float* dL2 = sycl::malloc_device<float>(l2.size(), q);
            int32_t* dPi = sycl::malloc_device<int32_t>(Ks * P2 * Tk, q);
            float* dPv = sycl::malloc_device<float>(Ks * P2 * Tk, q);
            int32_t* dCi2 = sycl::malloc_device<int32_t>(Ks * Tk, q);
            float* dCu2 = sycl::malloc_device<float>(Ks * Tk, q);
            q.memcpy(dL2, l2.data(), l2.size() * 4);
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sv(sycl::range<1>(256u), h);
                sycl::local_accessor<int32_t, 1> si(sycl::range<1>(256u), h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(Ks) * P2 * 256u, 256u),
                               detail_mg_df::MgDFlash2TopK16PartKernel{dL2, dPi, dPv, Ks, V2, Tk, P2, sv, si});
            });
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sv(sycl::range<1>(256u), h);
                sycl::local_accessor<int32_t, 1> si(sycl::range<1>(256u), h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(Ks) * 256u, 256u),
                               detail_mg_df::MgDFlash2TopK16MergeKernel{dPi, dPv, dCi2, dCu2, Ks, Tk, P2, sv, si});
            });
            std::vector<int32_t> ci_gpu(Ks * Tk);
            q.memcpy(ci_gpu.data(), dCi2, ci_gpu.size() * 4).wait();
            CHECK(ci_ref == ci_gpu, "DFlash-2 v8 2-Pass Parallel TopK-16 must match CPU 100%");
            sycl::free(dL2, q); sycl::free(dPi, q); sycl::free(dPv, q); sycl::free(dCi2, q); sycl::free(dCu2, q);
        }
        std::fprintf(stderr, "[mg-dflash-test] [PASS] DFlash-2 Conv/NonCausalAttn/Selector(1-pass & 2-pass) parity (attn=%.2e sel=%.2e)\n", me_a, me_s);
        sycl::free(dL, q); sycl::free(dG, q); sycl::free(dP, q); sycl::free(dN, q);
        sycl::free(dCi, q); sycl::free(dCu, q); sycl::free(dDr, q); sycl::free(dSc, q);
    }

    // =========================================================================
    // 3. Dynamic 4-Gear EMA Controller Unit Verification (Gear 0 <-> 1 <-> 2 <-> 3)
    // =========================================================================
    {
        MgDraftGearMode parsed{};
        CHECK(parse_mg_draft_gear_mode("k15", parsed) && parsed == MgDraftGearMode::K15, "parse k15 mode");
        CHECK(std::string(mg_draft_gear_mode_name(MgDraftGearMode::K15)) == "k15", "k15 mode name");

        MgDraftGearController gc;
        gc.reset(MgDraftGearMode::K15);
        CHECK(gc.select_k(32u, 1u) == 15u, "Forced K15 selects K=15");
        CHECK(gc.select_k(10u, 1u) == 9u, "Forced K15 respects remaining_budget - 1");

        gc.reset(MgDraftGearMode::Auto, 2u);
        CHECK(gc.select_k(32u, 1u) == 7u, "Auto initial Gear 2 selects K=7");
        CHECK(gc.select_k(32u, 2u) == 0u, "Parallel request (>1) forces Gear 0 (K=0)");
        gc.reset(MgDraftGearMode::Auto, 2u);
        // Simulate kMinWarmupSpecCycles low-acceptance cycles -> drops to Gear 0 with cooldown=0
        for (uint32_t i = 0u; i < MgDraftGearController::kMinWarmupSpecCycles; ++i) {
            const uint32_t k = gc.select_k(64u, 1u);
            gc.observe(k, 1u);
        }
        CHECK(gc.stats().current_gear == 0u, "Low acceptance EMA drops to Gear 0");
        CHECK(gc.select_k(64u, 1u) == 0u, "Gear 0 returns K=0 during cooldown");
        // Advance kProbeInterval Gear 0 steps -> next step triggers Gear 1 periodic probe
        for (uint32_t i = 0u; i < MgDraftGearController::kProbeInterval; ++i) {
            CHECK(gc.select_k(64u, 1u) == 0u, "Gear 0 cooldown step stays K=0");
            gc.observe(0u, 1u);
        }
        CHECK(gc.select_k(64u, 1u) == 4u, "Post-cooldown step triggers Gear 1 (K=4) probe");
        // Moderate acceptance (~3.0-3.5, Coding Python regime) promotes to Gear 2 (K=7) without falsely jumping to Gear 3
        for (int i = 0; i < 6; ++i) gc.observe(4u, 3u);
        CHECK(gc.stats().current_gear == 2u, "Moderate acceptance (~3.0) promotes to Gear 2 (not Gear 3)");
        CHECK(gc.select_k(64u, 1u) == 7u, "Gear 2 selects K=7");
        for (int i = 0; i < 6; ++i) gc.observe(7u, (i % 2 == 0) ? 3u : 4u);
        CHECK(gc.stats().current_gear == 2u, "Coding Python regime (~3.5) stays in Gear 2 without false Gear 3 promotion");
        // 2 consecutive 8/8 full accepts immediately boost Gear 2 -> Gear 3 (K=15)
        gc.observe(7u, 8u);
        gc.observe(7u, 8u);
        CHECK(gc.stats().current_gear == 3u, "2 consecutive 8/8 full accepts promote Gear 2 -> Gear 3");
        CHECK(gc.select_k(64u, 1u) == 15u, "Promoted Gear 3 selects K=15");
        // Stay in Gear 3 while acceptance remains above Gear-3 break-even (~5.0-5.3 Tool JSON regime)
        for (int i = 0; i < 4; ++i) gc.observe(15u, 5u);
        CHECK(gc.stats().current_gear == 3u, "Tool JSON regime (~5.0-5.3) stays in Gear 3");
        // Drop acceptance to ~3.0 -> EMA falls below 4.45 and demotes Gear 3 -> Gear 2
        for (int i = 0; i < 6; ++i) gc.observe(15u, 3u);
        CHECK(gc.stats().current_gear == 2u, "EMA < 4.45 immediately demotes Gear 3 -> Gear 2");
        CHECK(gc.stats().gear3_cycles == 10u, "gear3_cycles tracked accurately");
        // Pure EMA >= 4.50 promotion without 8/8 full streak (e.g. steady 6 tokens/cycle)
        for (int i = 0; i < 8; ++i) gc.observe(7u, 6u);
        CHECK(gc.stats().current_gear == 3u, "EMA >= 4.50 promotes Gear 2 -> Gear 3 without full streak");
        std::fprintf(stderr, "[mg-dflash-test] [PASS] Dynamic 4-gear EMA controller verified\n");
    }

    // =========================================================================
    // 4. Synthetic 6-Layer MG + 2-Layer DFlash-2 E2E Parity, Zero-Regraph & KV Rollback
    // =========================================================================
    {
        const uint32_t L = 6u, D = 256u, FF = 512u, H = 4u, HKV = 2u, HD = 64u, SWA = 8u, V = 512u;
        const uint32_t QD = H * HD, KVD = HKV * HD;
        const auto tmp_dir = std::filesystem::temp_directory_path();
        const std::string tgt_path = (tmp_dir / "archi_mg4_synth_target.gguf").string();
        const std::string df_path  = (tmp_dir / "archi_mg4_synth_dflash.gguf").string();
        const std::string cv_path  = (tmp_dir / "archi_mg4_synth_cvec.gguf").string();

        // Build synthetic 6-layer Muse Glimmer GGUF (Q4_K trunk + F32 norms)
        {
            SynthGgufWriter w;
            w.add_str("general.architecture", "muse-glimmer");
            w.add_u32("muse-glimmer.block_count", L);
            w.add_u32("muse-glimmer.embedding_length", D);
            w.add_u32("muse-glimmer.feed_forward_length", FF);
            w.add_u32("muse-glimmer.attention.head_count", H);
            w.add_u32("muse-glimmer.attention.head_count_kv", HKV);
            w.add_u32("muse-glimmer.attention.key_length", HD);
            w.add_u32("muse-glimmer.attention.value_length", HD);
            w.add_u32("muse-glimmer.attention.sliding_window", SWA);
            w.add_bool_arr("muse-glimmer.attention.sliding_window_pattern", {true, true, true, false, true, true});
            w.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_f32("muse-glimmer.rope.freq_base", 500000.0f);
            w.add_f32("muse-glimmer.logit_scale", kMgDefaultLogitScale);
            w.add_f32("muse-glimmer.final_logit_softcapping", 20.0f);
            w.add_u32("tokenizer.ggml.bos_token_id", 1u);
            w.add_u32("tokenizer.ggml.eos_token_id", 2u);
            w.add_u32("tokenizer.ggml.eot_token_id", 3u);
            w.add_u32("tokenizer.ggml.padding_token_id", 0u);

            w.add_tensor("token_embd.weight", {D, V}, kMgGgmlQ4_K, make_q4k_matrix(V, D, 100u));
            w.add_tensor("output_norm.weight", {D}, kMgGgmlF32, make_f32_vec(D, 1.0f, 0.05f, 101u));
            w.add_tensor("output.weight", {D, V}, kMgGgmlQ4_K, make_q4k_matrix(V, D, 102u));
            for (uint32_t il = 0u; il < L; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                const uint32_t sd = 200u + il * 20u;
                w.add_tensor(p + "attn_norm.weight",           {D},       kMgGgmlF32,  make_f32_vec(D, 1.0f, 0.05f, sd + 1u));
                w.add_tensor(p + "post_attention_norm.weight", {D},       kMgGgmlF32,  make_f32_vec(D, 1.0f, 0.05f, sd + 2u));
                w.add_tensor(p + "attn_q_norm.weight",         {HD},      kMgGgmlF32,  make_f32_vec(HD, 3.87f, 0.0f, sd + 3u));
                w.add_tensor(p + "attn_k_norm.weight",         {HD},      kMgGgmlF32,  make_f32_vec(HD, 1.0f, 0.0f, sd + 4u));
                w.add_tensor(p + "attn_q.weight",              {D, QD},   kMgGgmlQ4_K, make_q4k_matrix(QD, D, sd + 5u));
                w.add_tensor(p + "attn_k.weight",              {D, KVD},  kMgGgmlQ4_K, make_q4k_matrix(KVD, D, sd + 6u));
                w.add_tensor(p + "attn_v.weight",              {D, KVD},  kMgGgmlQ4_K, make_q4k_matrix(KVD, D, sd + 7u));
                w.add_tensor(p + "attn_output.weight",         {QD, D},   kMgGgmlQ4_K, make_q4k_matrix(D, QD, sd + 8u));
                w.add_tensor(p + "attn_gate.weight",           {D, QD},   kMgGgmlQ4_K, make_q4k_matrix(QD, D, sd + 9u));
                w.add_tensor(p + "ffn_norm.weight",            {D},       kMgGgmlF32,  make_f32_vec(D, 1.0f, 0.05f, sd + 10u));
                w.add_tensor(p + "post_ffw_norm.weight",       {D},       kMgGgmlF32,  make_f32_vec(D, 1.0f, 0.05f, sd + 11u));
                w.add_tensor(p + "ffn_gate.weight",            {D, FF},   kMgGgmlQ4_K, make_q4k_matrix(FF, D, sd + 12u));
                w.add_tensor(p + "ffn_up.weight",              {D, FF},   kMgGgmlQ4_K, make_q4k_matrix(FF, D, sd + 13u));
                w.add_tensor(p + "ffn_down.weight",            {FF, D},   kMgGgmlQ4_K, make_q4k_matrix(D, FF, sd + 14u));
            }
            CHECK(w.write_file(tgt_path), "Write synthetic 6-layer target GGUF");
        }

        // Build synthetic 2-layer DFlash-2 GGUF (target_layers = [2, 4] -> tap outputs {1, 3})
        {
            const uint32_t DL = 2u, DH = 4u, DHKV = 2u, DHD = 64u, DQD = DH * DHD, DKVD = DHKV * DHD;
            const uint32_t CK = 2u, CG = 16u, CP = 2u * CK * (D / CG), SR = 32u, STK = 8u;
            SynthGgufWriter w;
            w.add_str("general.architecture", "dflash");
            w.add_u32("dflash.block_count", DL);
            w.add_u32("dflash.embedding_length", D);
            w.add_u32("dflash.feed_forward_length", FF);
            w.add_u32("dflash.attention.head_count", DH);
            w.add_u32("dflash.attention.head_count_kv", DHKV);
            w.add_u32("dflash.attention.key_length", DHD);
            w.add_u32("dflash.attention.value_length", DHD);
            w.add_bool("dflash.attention.causal", false);
            w.add_u32("dflash.attention.sliding_window", SWA);
            w.add_bool_arr("dflash.attention.sliding_window_pattern", {true, true});
            w.add_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_f32("dflash.rope.freq_base", 500000.0f);
            w.add_u32("dflash.block_size", 16u);
            w.add_u32("dflash.conv_kernel_size", CK);
            w.add_u32("dflash.conv_group_size", CG);
            w.add_u32("dflash.selector_rank", SR);
            w.add_u32("dflash.selector_top_k", STK);
            w.add_u32_arr("dflash.target_layers", {2u, 4u});
            w.add_u32("tokenizer.ggml.mask_token_id", 500u);

            w.add_tensor("fc.weight",                   {2u * D, D}, kMgGgmlQ4_K,  make_q4k_matrix(D, 2u * D, 501u));
            w.add_tensor("enc.output_norm.weight",      {D},         kMgGgmlF32,   make_f32_vec(D, 1.0f, 0.05f, 502u));
            w.add_tensor("output_norm.weight",          {D},         kMgGgmlF32,   make_f32_vec(D, 1.0f, 0.05f, 503u));
            w.add_tensor("selector_hidden.weight",      {D, SR},     kMgGgmlBF16,  make_bf16_matrix(SR, D, 504u));
            w.add_tensor("selector_predecessor.weight", {SR, V},     kMgGgmlBF16,  make_bf16_matrix(V, SR, 505u));
            w.add_tensor("selector_successor.weight",   {SR, V},     kMgGgmlBF16,  make_bf16_matrix(V, SR, 506u));
            for (uint32_t il = 0u; il < DL; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                const uint32_t sd = 600u + il * 20u;
                w.add_tensor(p + "attn_norm.weight",      {D},         kMgGgmlF32,  make_f32_vec(D, 1.0f, 0.05f, sd + 1u));
                w.add_tensor(p + "attn_conv_base",        {D, CK, 2u}, kMgGgmlF32,  make_f32_raw(D * CK * 2u, sd + 2u, 0.25f));
                w.add_tensor(p + "attn_conv_proj.weight", {D, CP},     kMgGgmlBF16, make_bf16_matrix(CP, D, sd + 3u));
                w.add_tensor(p + "attn_q.weight",         {D, DQD},    kMgGgmlQ4_K, make_q4k_matrix(DQD, D, sd + 4u));
                w.add_tensor(p + "attn_k.weight",         {D, DKVD},   kMgGgmlQ4_K, make_q4k_matrix(DKVD, D, sd + 5u));
                w.add_tensor(p + "attn_v.weight",         {D, DKVD},   kMgGgmlQ4_K, make_q4k_matrix(DKVD, D, sd + 6u));
                w.add_tensor(p + "attn_output.weight",    {DQD, D},    kMgGgmlQ4_K, make_q4k_matrix(D, DQD, sd + 7u));
                w.add_tensor(p + "attn_q_norm.weight",    {DHD},       kMgGgmlF32,  make_f32_vec(DHD, 1.0f, 0.0f, sd + 8u));
                w.add_tensor(p + "attn_k_norm.weight",    {DHD},       kMgGgmlF32,  make_f32_vec(DHD, 1.0f, 0.0f, sd + 9u));
                w.add_tensor(p + "ffn_norm.weight",       {D},         kMgGgmlF32,  make_f32_vec(D, 1.0f, 0.05f, sd + 10u));
                w.add_tensor(p + "ffn_conv_base",         {D, CK, 2u}, kMgGgmlF32,  make_f32_raw(D * CK * 2u, sd + 11u, 0.25f));
                w.add_tensor(p + "ffn_conv_proj.weight",  {D, CP},     kMgGgmlBF16, make_bf16_matrix(CP, D, sd + 12u));
                w.add_tensor(p + "ffn_gate.weight",       {D, FF},     kMgGgmlQ4_K, make_q4k_matrix(FF, D, sd + 13u));
                w.add_tensor(p + "ffn_up.weight",         {D, FF},     kMgGgmlQ4_K, make_q4k_matrix(FF, D, sd + 14u));
                w.add_tensor(p + "ffn_down.weight",       {FF, D},     kMgGgmlQ4_K, make_q4k_matrix(D, FF, sd + 15u));
            }
            CHECK(w.write_file(df_path), "Write synthetic 2-layer DFlash-2 GGUF");
        }

        // Build synthetic 6-layer CVec GGUF (direction.0..5)
        {
            SynthGgufWriter w;
            w.add_str("general.architecture", "controlvector");
            w.add_str("controlvector.model_hint", "muse-glimmer");
            w.add_u32("controlvector.layer_count", L);
            for (uint32_t il = 0u; il < L; ++il) {
                std::vector<float> dir(D);
                double n2 = 0.0;
                for (uint32_t d = 0u; d < D; ++d) {
                    dir[d] = std::sin(static_cast<float>(il * 37u + d) * 0.11f);
                    n2 += static_cast<double>(dir[d]) * dir[d];
                }
                const float inv = 1.0f / static_cast<float>(std::sqrt(n2));
                for (float& v : dir) v *= inv;
                std::vector<uint8_t> raw(D * 4u);
                std::memcpy(raw.data(), dir.data(), D * 4u);
                w.add_tensor("direction." + std::to_string(il), {D}, kMgGgmlF32, std::move(raw));
            }
            CHECK(w.write_file(cv_path), "Write synthetic 6-layer CVec GGUF");
        }

        MgEngine eng;
        MgEngineConfig cfg{};
        cfg.model_path = tgt_path;
        cfg.max_ctx = 128u;
        cfg.prefill_chunk = 8u;
        cfg.use_graph = true;
        cfg.enable_eviction_guard = false;
        std::string err;
        CHECK(eng.load(cfg, err), "Load synthetic target engine");
        CHECK(eng.bf16_scratch_bytes() == 0u, "Phase MG-5B: Pure Q4_K model allocates 0 B d_bf16_scratch_");
        CHECK(eng.load_dflash(df_path, err), "Load synthetic DFlash-2 drafter");

        cvec::MgCvecLoadOptions copts{};
        copts.path = cv_path;
        copts.has_mode_override = true; copts.mode_override = MgCvecMode::Off;
        copts.has_layer_override = true; copts.first_layer = 1u; copts.last_layer = 4u;
        CHECK(eng.load_cvec(copts, err), "Load synthetic CVec GGUF");

        const std::vector<int32_t> prompt = {1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130}; // 14 > SWA 8!
        const uint32_t kGenLen = 20u;

        auto run_greedy_seq = [&](MgDraftGearMode mode, std::vector<int32_t>& out_seq, uint32_t* out_vgr = nullptr) -> bool {
            eng.reset_kv();
            std::vector<float> logits;
            if (!eng.forward_prefill(prompt, logits, err)) return false;
            MgSamplingParams sp{}; sp.temperature = 0.0f;
            MgTokenSampler sam; sam.reset(sp, V);
            MgDraftGearController gc; gc.reset(mode);
            int32_t cur = sam.sample(logits.data());
            out_seq.clear();
            out_seq.push_back(cur);
            if (mode == MgDraftGearMode::Off) {
                for (uint32_t i = 1u; i < kGenLen; ++i) {
                    if (!eng.forward_decode_one_greedy(cur, cur, err)) return false;
                    out_seq.push_back(cur);
                }
            } else {
                std::vector<int32_t> step_toks;
                while (out_seq.size() < kGenLen) {
                    const uint32_t rem = kGenLen - static_cast<uint32_t>(out_seq.size());
                    if (!eng.forward_speculative_step(cur, rem, sam, gc, step_toks, err)) return false;
                    for (int32_t nt : step_toks) {
                        if (out_seq.size() >= kGenLen) break;
                        out_seq.push_back(nt);
                        cur = nt;
                    }
                }
            }
            if (out_vgr) *out_vgr = eng.verify_graph_record_count();
            return true;
        };

        // (a) CVec OFF: DFlash-2 OFF vs K7 vs K4 vs K15 vs Auto must produce 100% identical 20-token greedy sequence
        eng.set_cvec_control(MgCvecMode::Off, 0.0f, 1u, 4u, cvec::MgCvecApplyTarget::BlockEnd, 1u);
        std::vector<int32_t> seq_off, seq_k7, seq_k4, seq_k15, seq_auto;
        uint32_t vgr_k7 = 0u, vgr_k4 = 0u, vgr_k15 = 0u, vgr_auto = 0u;
        CHECK(run_greedy_seq(MgDraftGearMode::Off, seq_off), "Run greedy baseline (DFlash OFF, CVec OFF)");
        CHECK(run_greedy_seq(MgDraftGearMode::K7, seq_k7, &vgr_k7), "Run greedy DFlash K7 (CVec OFF)");
        CHECK(run_greedy_seq(MgDraftGearMode::K4, seq_k4, &vgr_k4), "Run greedy DFlash K4 (CVec OFF)");
        CHECK(run_greedy_seq(MgDraftGearMode::K15, seq_k15, &vgr_k15), "Run greedy DFlash K15 (CVec OFF)");
        const uint32_t vgr16_k15 = eng.verify_m16_graph_record_count();
        CHECK(run_greedy_seq(MgDraftGearMode::Auto, seq_auto, &vgr_auto), "Run greedy DFlash Auto (CVec OFF)");
        CHECK(seq_off == seq_k7,   "T=0.0 Greedy CVec OFF: DFlash K7 == DFlash OFF (100% identical)");
        CHECK(seq_off == seq_k4,   "T=0.0 Greedy CVec OFF: DFlash K4 == DFlash OFF (100% identical)");
        CHECK(seq_off == seq_k15,  "T=0.0 Greedy CVec OFF: DFlash K15 == DFlash OFF (100% identical)");
        CHECK(seq_off == seq_auto, "T=0.0 Greedy CVec OFF: DFlash Auto == DFlash OFF (100% identical)");
        CHECK(vgr_k7 == 1u && vgr_k4 == 1u && vgr_k15 == 1u && vgr_auto == 1u,
              "Fixed M=8 SYCL Graph recorded exactly once across K7/K4/K15/Auto");
        CHECK(vgr16_k15 == 1u && eng.verify_m16_graph_record_count() == 1u,
              "Fixed M=16 SYCL Graph recorded exactly once across K15/Auto");

        // (b) CVec strict_guard (AdditiveRms) ON: DFlash-2 K7 & K15 == DFlash-2 OFF & Zero-Regraph
        eng.set_cvec_control(MgCvecMode::AdditiveRms, 0.35f, 1u, 4u, cvec::MgCvecApplyTarget::BlockEnd, 1u);
        std::vector<int32_t> sg_off, sg_k7, sg_k15;
        uint32_t vgr_sg = 0u;
        CHECK(run_greedy_seq(MgDraftGearMode::Off, sg_off), "Run greedy baseline (strict_guard ON)");
        CHECK(run_greedy_seq(MgDraftGearMode::K7, sg_k7, &vgr_sg), "Run greedy DFlash K7 (strict_guard ON)");
        CHECK(run_greedy_seq(MgDraftGearMode::K15, sg_k15, &vgr_sg), "Run greedy DFlash K15 (strict_guard ON)");
        CHECK(sg_off == sg_k7,  "T=0.0 Greedy strict_guard ON: DFlash K7 == DFlash OFF (100% identical)");
        CHECK(sg_off == sg_k15, "T=0.0 Greedy strict_guard ON: DFlash K15 == DFlash OFF (100% identical)");
        CHECK(vgr_sg == 1u && eng.verify_m16_graph_record_count() == 1u,
              "Zero-Regraph preserved under strict_guard inside M=8 & M=16 Graphs");

        // (c) CVec creative (ProjectOrth) ON: DFlash-2 K7 & K15 == DFlash-2 OFF & Zero-Regraph
        eng.set_cvec_control(MgCvecMode::ProjectOrth, 1.0f, 1u, 4u, cvec::MgCvecApplyTarget::BlockEnd, 1u);
        std::vector<int32_t> cr_off, cr_k7, cr_k15;
        uint32_t vgr_cr = 0u;
        CHECK(run_greedy_seq(MgDraftGearMode::Off, cr_off), "Run greedy baseline (creative ON)");
        CHECK(run_greedy_seq(MgDraftGearMode::K7, cr_k7, &vgr_cr), "Run greedy DFlash K7 (creative ON)");
        CHECK(run_greedy_seq(MgDraftGearMode::K15, cr_k15, &vgr_cr), "Run greedy DFlash K15 (creative ON)");
        CHECK(cr_off == cr_k7,  "T=0.0 Greedy creative ON: DFlash K7 == DFlash OFF (100% identical)");
        CHECK(cr_off == cr_k15, "T=0.0 Greedy creative ON: DFlash K15 == DFlash OFF (100% identical)");
        CHECK(vgr_cr == 1u && eng.verify_m16_graph_record_count() == 1u,
              "Zero-Regraph preserved under creative inside M=8 & M=16 Graphs");

        // (d) Atomic KV rollback test (`truncate_kv` rewinds Global, SWA, and DFlash-2 KV simultaneously after K=15!)
        eng.set_cvec_control(MgCvecMode::Off, 0.0f, 1u, 4u, cvec::MgCvecApplyTarget::BlockEnd, 1u);
        eng.reset_kv();
        std::vector<float> lg;
        CHECK(eng.forward_prefill(prompt, lg, err), "Rollback test prefill");
        const uint32_t snap_pos = eng.kv().n_past();
        CHECK(eng.dflash_kv_n_past() == snap_pos, "DFlash KV n_past matches target KV after prefill");
        MgSamplingParams sp0{}; sp0.temperature = 0.0f;
        MgTokenSampler sam0; sam0.reset(sp0, V);
        MgDraftGearController gc0; gc0.reset(MgDraftGearMode::K15);
        const int32_t first_tok = sam0.sample(lg.data());
        std::vector<int32_t> run_a = {first_tok}, step_t;
        int32_t cur = first_tok;
        while (run_a.size() < 20u) {
            CHECK(eng.forward_speculative_step(cur, 20u - static_cast<uint32_t>(run_a.size()), sam0, gc0, step_t, err), "Rollback run A step (K15)");
            for (int32_t nt : step_t) { if (run_a.size() < 20u) { run_a.push_back(nt); cur = nt; } }
        }
        CHECK(eng.kv().n_past() == eng.dflash_kv_n_past(), "Target & DFlash KV stay synchronized after K15 speculative steps");
        // Now atomically truncate back to `snap_pos` (prompt end) and re-run!
        CHECK(eng.truncate_kv(snap_pos), "Atomic truncate_kv back to prompt end");
        CHECK(eng.kv().n_past() == snap_pos && eng.dflash_kv_n_past() == snap_pos, "Both target and DFlash KV truncated to snap_pos");
        std::vector<int32_t> run_b = {first_tok};
        cur = first_tok;
        gc0.reset(MgDraftGearMode::K15);
        while (run_b.size() < 20u) {
            CHECK(eng.forward_speculative_step(cur, 20u - static_cast<uint32_t>(run_b.size()), sam0, gc0, step_t, err), "Rollback run B step (K15)");
            for (int32_t nt : step_t) { if (run_b.size() < 20u) { run_b.push_back(nt); cur = nt; } }
        }
        CHECK(run_a == run_b, "Regeneration after M=16 atomic truncate_kv matches original 100%");
        std::fprintf(stderr, "[mg-dflash-test] [PASS] E2E Greedy 100%% parity (OFF/K4/K7/K15/Auto x CVec OFF/SG/CR), Zero-Regraph (m8=%u m16=%u), M=16 Rollback\n",
                     vgr_cr, eng.verify_m16_graph_record_count());

        eng.release();
        std::error_code ec;
        std::filesystem::remove(tgt_path, ec);
        std::filesystem::remove(df_path, ec);
        std::filesystem::remove(cv_path, ec);
    }

    std::fprintf(stderr, "[mg-dflash-test] SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
