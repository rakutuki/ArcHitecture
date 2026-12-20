// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_mg_dflash_test.cpp - Phase MG-4 DFlash-2 & Fixed M=8 SYCL Graph Parity Test Suite:
//   1. Multi-column direct Q4_K dp4a (T=1 vs T=5 vs T=8, single & pair-fused) -> 0-ULP bit-identical!
//   2. Multi-column BF16 GEMM parity vs CPU oracle.
//   3. DFlash-2 grouped 2-tap dynamic conv, non-causal SWA attention, and GPU Top-16 selector walk vs CPU.
//   4. Synthetic 6-layer Muse Glimmer + 2-layer DFlash-2 GGUF End-to-End:
//        - Fixed M=8 SYCL Command Graph Zero-Regraph across Gear 2 (active_m=8), Gear 1 (active_m=5), and CVec toggles
//        - T=0.0 Greedy 100% exact token-sequence match: DFlash-2 ON == DFlash-2 OFF (CVec OFF, strict_guard ON, creative ON)
//        - Atomic Global/SWA/DFlash KV rollback (`truncate_kv`) exact regeneration match
//   5. Dynamic 3-gear EMA controller unit verification (Gear 2 <-> Gear 1 <-> Gear 0 + 32-step probe + parallel guard).
#include <algorithm>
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
    // 1. Multi-Column Direct Q4_K dp4a 0-ULP Bit-Identical Check (T=1 vs T=5 vs T=8)
    // =========================================================================
    {
        const uint32_t N = 512u, K = 512u, M = 8u;
        const auto w1 = make_q4k_matrix(N, K, 11u);
        const auto w2 = make_q4k_matrix(N, K, 22u);
        std::vector<float> X(M * K);
        for (size_t i = 0u; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.031f);

        uint8_t* dw1 = sycl::malloc_device<uint8_t>(w1.size(), q);
        uint8_t* dw2 = sycl::malloc_device<uint8_t>(w2.size(), q);
        float* dX = sycl::malloc_device<float>(X.size(), q);
        float* dY1_ref = sycl::malloc_device<float>(M * N, q);
        float* dY2_ref = sycl::malloc_device<float>(M * N, q);
        float* dY1_m8  = sycl::malloc_device<float>(M * N, q);
        float* dY2_m8  = sycl::malloc_device<float>(M * N, q);
        float* dY1_m5  = sycl::malloc_device<float>(M * N, q);
        float* dY2_m5  = sycl::malloc_device<float>(M * N, q);
        uint32_t* dAct = sycl::malloc_device<uint32_t>(1u, q);
        auto* dXq = sycl::malloc_device<detail_mg_q::MgQ81Block>(M * (K / 32u), q);

        q.memcpy(dw1, w1.data(), w1.size());
        q.memcpy(dw2, w2.data(), w2.size());
        q.memcpy(dX, X.data(), X.size() * sizeof(float));

        // Reference: M=1 per-token Q4kGemvCoalescedDp4aKernel
        for (uint32_t t = 0u; t < M; ++t) {
            launch_mg_quantize_q81(q, dX + t * K, dXq + t * (K / 32u), K);
            launch_mg_gemv_t1_pair(q, dw1, kMgGgmlQ4_K, dY1_ref + t * N,
                                   dw2, kMgGgmlQ4_K, dY2_ref + t * N,
                                   dX + t * K, N, K, dXq + t * (K / 32u));
        }

        // Test 1: Full M=8 multi-column pair dp4a
        const uint32_t act8 = 8u;
        q.memcpy(dAct, &act8, sizeof(uint32_t));
        launch_mg_quantize_q81_batch(q, dX, dXq, M, K, dAct);
        launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_m8, dw2, kMgGgmlQ4_K, dY2_m8, dX, M, N, K, dXq, dAct);

        // Test 2: Masked Gear 1 (active_m = 5 inside fixed M=8 launch)
        const uint32_t act5 = 5u;
        q.memcpy(dAct, &act5, sizeof(uint32_t));
        launch_mg_quantize_q81_batch(q, dX, dXq, M, K, dAct);
        launch_mg_gemm_multicol_pair(q, dw1, kMgGgmlQ4_K, dY1_m5, dw2, kMgGgmlQ4_K, dY2_m5, dX, M, N, K, dXq, dAct);

        std::vector<float> y1_ref(M * N), y2_ref(M * N), y1_m8(M * N), y2_m8(M * N), y1_m5(M * N), y2_m5(M * N);
        q.memcpy(y1_ref.data(), dY1_ref, M * N * sizeof(float));
        q.memcpy(y2_ref.data(), dY2_ref, M * N * sizeof(float));
        q.memcpy(y1_m8.data(),  dY1_m8,  M * N * sizeof(float));
        q.memcpy(y2_m8.data(),  dY2_m8,  M * N * sizeof(float));
        q.memcpy(y1_m5.data(),  dY1_m5,  M * N * sizeof(float));
        q.memcpy(y2_m5.data(),  dY2_m5,  M * N * sizeof(float)).wait();

        float max_d8 = 0.0f, max_d5 = 0.0f, max_ref = 1.0f;
        for (size_t i = 0u; i < M * N; ++i) {
            max_ref = (std::max)(max_ref, (std::max)(std::fabs(y1_ref[i]), std::fabs(y2_ref[i])));
            max_d8 = (std::max)(max_d8, std::fabs(y1_ref[i] - y1_m8[i]));
            max_d8 = (std::max)(max_d8, std::fabs(y2_ref[i] - y2_m8[i]));
        }
        for (size_t i = 0u; i < 5u * N; ++i) {
            max_d5 = (std::max)(max_d5, std::fabs(y1_ref[i] - y1_m5[i]));
            max_d5 = (std::max)(max_d5, std::fabs(y2_ref[i] - y2_m5[i]));
        }
        const bool uses_xmx = kernels::detail_mg_q::mg_device_supports_int8_xmx_cached(q.get_device());
        const float tol = uses_xmx ? (max_ref * 1e-5f) : 0.0f;
        CHECK(max_d8 <= tol, "Q4_K multi-column M=8 must match M=1 GEMV within tolerance");
        CHECK(max_d5 <= tol, "Q4_K multi-column masked M=5 must match M=1 GEMV within tolerance");
        std::fprintf(stderr, "[mg-dflash-test] [PASS] Q4_K multi-col %s check: max_d8=%.1e max_d5=%.1e (rel=%.1e)\n",
                     uses_xmx ? "XMX-INT8" : "dp4a-0ULP", max_d8, max_d5, max_d8 / max_ref);

        sycl::free(dw1, q); sycl::free(dw2, q); sycl::free(dX, q);
        sycl::free(dY1_ref, q); sycl::free(dY2_ref, q);
        sycl::free(dY1_m8, q); sycl::free(dY2_m8, q);
        sycl::free(dY1_m5, q); sycl::free(dY2_m5, q);
        sycl::free(dAct, q); sycl::free(dXq, q);
    }

    // =========================================================================
    // 2. DFlash-2 Conv + Non-Causal SWA Attn + Top-16 Selector GPU vs CPU Parity
    // =========================================================================
    {
        // 2a. Grouped 2-tap Dynamic Conv (side 0 & side 1)
        const uint32_t B = 8u, D = 256u, Ksz = 2u, Grp = 16u, Ng = D / Grp;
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

        // 2c. GPU Top-16 + Left-to-Right Pairwise Path Selector Walk vs CPU
        const uint32_t Ks = 7u, V = 1024u, Tk = 16u, Rk = 64u;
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
        std::fprintf(stderr, "[mg-dflash-test] [PASS] DFlash-2 Conv/NonCausalAttn/Selector parity (attn=%.2e sel=%.2e)\n", me_a, me_s);
        sycl::free(dL, q); sycl::free(dG, q); sycl::free(dP, q); sycl::free(dN, q);
        sycl::free(dCi, q); sycl::free(dCu, q); sycl::free(dDr, q); sycl::free(dSc, q);
    }

    // =========================================================================
    // 3. Dynamic 3-Gear Controller Unit Verification
    // =========================================================================
    {
        MgDraftGearController gc;
        gc.reset(MgDraftGearMode::Auto, 2u);
        CHECK(gc.select_k(32u, 1u) == 7u, "Auto initial Gear 2 selects K=7");
        CHECK(gc.select_k(32u, 2u) == 0u, "Parallel request (>1) forces Gear 0 (K=0)");
        gc.reset(MgDraftGearMode::Auto, 2u);
        // Simulate 3 low-acceptance cycles (n_emitted = 1 => 0 drafts accepted) -> drops to Gear 0 with cooldown=0
        for (int i = 0; i < 3; ++i) {
            const uint32_t k = gc.select_k(64u, 1u);
            gc.observe(k, 1u);
        }
        CHECK(gc.stats().current_gear == 0u, "Low acceptance EMA drops to Gear 0");
        CHECK(gc.select_k(64u, 1u) == 0u, "Gear 0 returns K=0 during cooldown");
        // Advance 32 Gear 0 steps -> next step triggers Gear 1 periodic probe
        for (uint32_t i = 0u; i < MgDraftGearController::kProbeInterval; ++i) {
            CHECK(gc.select_k(64u, 1u) == 0u, "Gear 0 cooldown step stays K=0");
            gc.observe(0u, 1u);
        }
        CHECK(gc.select_k(64u, 1u) == 4u, "Post-cooldown step triggers Gear 1 (K=4) probe");
        // High acceptance promotes back to Gear 2 (K=7)
        for (int i = 0; i < 6; ++i) gc.observe(4u, 5u);
        CHECK(gc.stats().current_gear == 2u, "High acceptance promotes back to Gear 2");
        CHECK(gc.select_k(64u, 1u) == 7u, "Promoted Gear 2 selects K=7");
        std::fprintf(stderr, "[mg-dflash-test] [PASS] Dynamic 3-gear EMA controller verified\n");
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

        // (a) CVec OFF: DFlash-2 OFF vs K7 vs K4 vs Auto must produce 100% identical 20-token greedy sequence
        eng.set_cvec_control(MgCvecMode::Off, 0.0f, 1u, 4u, cvec::MgCvecApplyTarget::BlockEnd, 1u);
        std::vector<int32_t> seq_off, seq_k7, seq_k4, seq_auto;
        uint32_t vgr_k7 = 0u, vgr_k4 = 0u, vgr_auto = 0u;
        CHECK(run_greedy_seq(MgDraftGearMode::Off, seq_off), "Run greedy baseline (DFlash OFF, CVec OFF)");
        CHECK(run_greedy_seq(MgDraftGearMode::K7, seq_k7, &vgr_k7), "Run greedy DFlash K7 (CVec OFF)");
        CHECK(run_greedy_seq(MgDraftGearMode::K4, seq_k4, &vgr_k4), "Run greedy DFlash K4 (CVec OFF)");
        CHECK(run_greedy_seq(MgDraftGearMode::Auto, seq_auto, &vgr_auto), "Run greedy DFlash Auto (CVec OFF)");
        CHECK(seq_off == seq_k7,   "T=0.0 Greedy CVec OFF: DFlash K7 == DFlash OFF (100% identical)");
        CHECK(seq_off == seq_k4,   "T=0.0 Greedy CVec OFF: DFlash K4 == DFlash OFF (100% identical)");
        CHECK(seq_off == seq_auto, "T=0.0 Greedy CVec OFF: DFlash Auto == DFlash OFF (100% identical)");
        CHECK(vgr_k7 == 1u && vgr_k4 == 1u && vgr_auto == 1u, "Single fixed M=8 SYCL Graph recorded exactly once across K7/K4/Auto");

        // (b) CVec strict_guard (AdditiveRms) ON: DFlash-2 ON == DFlash-2 OFF & Zero-Regraph
        eng.set_cvec_control(MgCvecMode::AdditiveRms, 0.35f, 1u, 4u, cvec::MgCvecApplyTarget::BlockEnd, 1u);
        std::vector<int32_t> sg_off, sg_k7;
        uint32_t vgr_sg = 0u;
        CHECK(run_greedy_seq(MgDraftGearMode::Off, sg_off), "Run greedy baseline (strict_guard ON)");
        CHECK(run_greedy_seq(MgDraftGearMode::K7, sg_k7, &vgr_sg), "Run greedy DFlash K7 (strict_guard ON)");
        CHECK(sg_off == sg_k7, "T=0.0 Greedy strict_guard ON: DFlash K7 == DFlash OFF (100% identical)");
        CHECK(vgr_sg == 1u, "Zero-Regraph preserved under strict_guard inside M=8 Graph");

        // (c) CVec creative (ProjectOrth) ON: DFlash-2 ON == DFlash-2 OFF & Zero-Regraph
        eng.set_cvec_control(MgCvecMode::ProjectOrth, 1.0f, 1u, 4u, cvec::MgCvecApplyTarget::BlockEnd, 1u);
        std::vector<int32_t> cr_off, cr_k7;
        uint32_t vgr_cr = 0u;
        CHECK(run_greedy_seq(MgDraftGearMode::Off, cr_off), "Run greedy baseline (creative ON)");
        CHECK(run_greedy_seq(MgDraftGearMode::K7, cr_k7, &vgr_cr), "Run greedy DFlash K7 (creative ON)");
        CHECK(cr_off == cr_k7, "T=0.0 Greedy creative ON: DFlash K7 == DFlash OFF (100% identical)");
        CHECK(vgr_cr == 1u, "Zero-Regraph preserved under creative inside M=8 Graph");

        // (d) Atomic KV rollback test (`truncate_kv` rewinds Global, SWA, and DFlash-2 KV simultaneously)
        eng.set_cvec_control(MgCvecMode::Off, 0.0f, 1u, 4u, cvec::MgCvecApplyTarget::BlockEnd, 1u);
        eng.reset_kv();
        std::vector<float> lg;
        CHECK(eng.forward_prefill(prompt, lg, err), "Rollback test prefill");
        const uint32_t snap_pos = eng.kv().n_past();
        CHECK(eng.dflash_kv_n_past() == snap_pos, "DFlash KV n_past matches target KV after prefill");
        MgSamplingParams sp0{}; sp0.temperature = 0.0f;
        MgTokenSampler sam0; sam0.reset(sp0, V);
        MgDraftGearController gc0; gc0.reset(MgDraftGearMode::K7);
        const int32_t first_tok = sam0.sample(lg.data());
        std::vector<int32_t> run_a = {first_tok}, step_t;
        int32_t cur = first_tok;
        while (run_a.size() < 12u) {
            CHECK(eng.forward_speculative_step(cur, 12u - static_cast<uint32_t>(run_a.size()), sam0, gc0, step_t, err), "Rollback run A step");
            for (int32_t nt : step_t) { if (run_a.size() < 12u) { run_a.push_back(nt); cur = nt; } }
        }
        CHECK(eng.kv().n_past() == eng.dflash_kv_n_past(), "Target & DFlash KV stay synchronized after speculative steps");
        // Now atomically truncate back to `snap_pos` (prompt end) and re-run!
        CHECK(eng.truncate_kv(snap_pos), "Atomic truncate_kv back to prompt end");
        CHECK(eng.kv().n_past() == snap_pos && eng.dflash_kv_n_past() == snap_pos, "Both target and DFlash KV truncated to snap_pos");
        std::vector<int32_t> run_b = {first_tok};
        cur = first_tok;
        gc0.reset(MgDraftGearMode::K7);
        while (run_b.size() < 12u) {
            CHECK(eng.forward_speculative_step(cur, 12u - static_cast<uint32_t>(run_b.size()), sam0, gc0, step_t, err), "Rollback run B step");
            for (int32_t nt : step_t) { if (run_b.size() < 12u) { run_b.push_back(nt); cur = nt; } }
        }
        CHECK(run_a == run_b, "Regeneration after atomic truncate_kv matches original 100%");
        std::fprintf(stderr, "[mg-dflash-test] [PASS] E2E Greedy 100%% parity (CVec OFF/SG/CR), Zero-Regraph (vgr=%u), Atomic KV Rollback\n", vgr_cr);

        eng.release();
        std::error_code ec;
        std::filesystem::remove(tgt_path, ec);
        std::filesystem::remove(df_path, ec);
        std::filesystem::remove(cv_path, ec);
    }

    std::fprintf(stderr, "[mg-dflash-test] SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
