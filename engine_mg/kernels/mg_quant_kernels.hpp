// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/kernels/mg_quant_kernels.hpp - Xe2 SYCL quantized GEMV (Decode M=1) and
// XMX BF16 DPAS GEMM (Prefill M>=8) kernels for ArcHitecture-MG (Muse Glimmer 1.5 30B).
//
// Supported GGML weight formats:
//   Q4_K (primary UD-Q4_K_XL format), Q5_K, Q6_K, Q8_0, BF16, F16, F32, Q4_0, Q5_0, Q5_1, Q2_K, Q3_K.
//
// Strict invariants:
//   * NEVER uses `#pragma clang fp contract(off)` (ContractionOff == 0 guaranteed).
//   * Uses in-order SYCL queue only (never calls `h.depends_on`).
//   * Generic x86-64-v3 host code only (zero AVX-512 instructions).
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "architec_mg/mg_config.hpp"
#include "architec_mg/mg_gguf_loader.hpp"

#ifndef ARCHI_DEVICE_NOT_INTEL
#  define ARCHI_DEVICE_NOT_INTEL 0
#endif

namespace archi_mg::kernels {

// ---- CPU reference linear projection (exact parity oracle for all GGML types) ----
inline bool mg_linear_cpu(const uint8_t* W, uint32_t gtype, size_t row_bytes,
                          const float* X, float* Y,
                          uint32_t T, uint32_t N, uint32_t K,
                          bool accumulate = false) {
    if (!W || !X || !Y || T == 0u || N == 0u || K == 0u) return false;
    std::vector<float> row_f32(K);
    for (uint32_t r = 0u; r < N; ++r) {
        if (!mg_dequantize_row_cpu(W + static_cast<size_t>(r) * row_bytes, gtype, K, row_f32.data())) {
            return false;
        }
        for (uint32_t t = 0u; t < T; ++t) {
            const float* xt = X + static_cast<size_t>(t) * K;
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<double>(row_f32[k]) * static_cast<double>(xt[k]);
            }
            float& dst = Y[static_cast<size_t>(t) * N + r];
            dst = accumulate ? (dst + static_cast<float>(acc)) : static_cast<float>(acc);
        }
    }
    return true;
}

namespace detail_mg_q {

inline float dev_f16_to_f32(uint16_t h) noexcept {
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
}

inline float dev_bf16_to_f32(uint16_t b) noexcept {
    return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t dev_f32_to_bf16_bits(float f) noexcept {
    const uint32_t bits = sycl::bit_cast<uint32_t>(f);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rb = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rb) >> 16);
}

inline sycl::ext::oneapi::bfloat16 dev_f32_to_bf16(float f) noexcept {
    return sycl::bit_cast<sycl::ext::oneapi::bfloat16>(dev_f32_to_bf16_bits(f));
}

inline uint16_t dev_read_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline void dev_scale_min_k4(int j, const uint8_t* q, uint32_t& sc, uint32_t& mn) noexcept {
    if (j < 4) {
        sc = static_cast<uint32_t>(q[j] & 63u);
        mn = static_cast<uint32_t>(q[j + 4] & 63u);
    } else {
        sc = static_cast<uint32_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        mn = static_cast<uint32_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline bool mg_device_supports_bf16_xmx(const sycl::device& dev) noexcept {
#if ARCHI_DEVICE_NOT_INTEL
    (void) dev;
    return false;
#else
    if (const char* env = std::getenv("ARCHI_MG_DISABLE_XMX")) {
        if (env[0] == '1' && env[1] == '\0') return false;
    }
    try {
        if (!dev.is_gpu()) return false;
        const uint32_t vid = dev.get_info<sycl::info::device::vendor_id>();
        if (vid != 0x8086u) return false;
        const auto caps = dev.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
        for (const auto& c : caps) {
            const uint32_t em = c.max_msize ? static_cast<uint32_t>(c.max_msize) : static_cast<uint32_t>(c.msize);
            const uint32_t en = c.max_nsize ? static_cast<uint32_t>(c.max_nsize) : static_cast<uint32_t>(c.nsize);
            const uint32_t ek = c.max_ksize ? static_cast<uint32_t>(c.max_ksize) : static_cast<uint32_t>(c.ksize);
            if (c.atype == sycl::ext::oneapi::experimental::matrix::matrix_type::bf16 &&
                c.btype == sycl::ext::oneapi::experimental::matrix::matrix_type::bf16 &&
                c.ctype == sycl::ext::oneapi::experimental::matrix::matrix_type::fp32 &&
                c.dtype == sycl::ext::oneapi::experimental::matrix::matrix_type::fp32 &&
                em >= 8u && en >= 16u && ek >= 16u) {
                return true;
            }
        }
    } catch (...) {
    }
    return false;
#endif
}

inline bool mg_device_supports_bf16_xmx_cached(const sycl::device& dev) noexcept {
    static sycl::device cached_dev;
    static bool cached_valid = false;
    static bool cached_res = false;
    if (!cached_valid || !(cached_dev == dev)) {
        cached_dev = dev;
        cached_res = mg_device_supports_bf16_xmx(dev);
        cached_valid = true;
    }
    return cached_res;
}

// ============================================================================
// 1. High-throughput Xe2 SIMD16 Decode GEMV kernels (T == 1)
// ============================================================================

inline void dev_scale_min_k4_pair(int g, const uint8_t* sc8, uint32_t& s_lo, uint32_t& m_lo, uint32_t& s_hi, uint32_t& m_hi) noexcept {
    // Unpacks scales & mins for sub-blocks (2*g) and (2*g + 1) using 16-bit loads (branchless).
    const auto* sc16 = reinterpret_cast<const uint16_t*>(sc8);
    const int jm = g & 1;
    const uint32_t s0 = sc16[jm];
    const uint32_t s2 = sc16[jm + 2];
    const uint32_t s4 = sc16[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(g >= 2));
    const uint32_t a0 = ((s0 & 0x3F3Fu) & ~hi) | ((((s4 >> 0) & 0x0F0Fu) | ((s0 & 0xC0C0u) >> 2)) & hi);
    const uint32_t a1 = ((s2 & 0x3F3Fu) & ~hi) | ((((s4 >> 4) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2)) & hi);
    s_lo = a0 & 0xFFu;
    s_hi = (a0 >> 8) & 0xFFu;
    m_lo = a1 & 0xFFu;
    m_hi = (a1 >> 8) & 0xFFu;
}

/// Primary UD-Q4_K_XL GEMV (Xe2 B70 P1R4 winner):
/// 1 SIMD16 subgroup computes `RPerSg` (=4) rows in parallel; each lane handles 1/16 of a 256-elem Q4_K block
/// via g = lane >> 2 (0..3), sub = lane & 3 (0..3) with TWO coalesced 32-bit loads per row and 4 float4 X loads
/// reused across all 4 rows in registers.
template <int RPerSg>
struct Q4kGemvT1Kernel {
    const uint8_t* W;    // [N, (K/256)*144]
    const float* X;      // [K]
    float* Y;            // [N]
    uint32_t N;
    uint32_t K;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t r0 = static_cast<uint32_t>(it.get_global_id(0) / 16u) * static_cast<uint32_t>(RPerSg);
        if (r0 >= N) return;

        const uint32_t g = lane >> 2;         // 0..3 (which 64-elem chunk)
        const uint32_t sub = lane & 3u;       // 0..3 (which 4-byte group inside 16-byte half-chunk)
        const uint32_t q_off = 16u + g * 32u + sub * 4u;
        const uint32_t x_off = g * 64u + sub * 4u;

        const uint32_t nb = K >> 8; // K / 256
        const size_t row_bytes = static_cast<size_t>(nb) * 144u;

        const uint8_t* wp[RPerSg];
        bool valid[RPerSg];
        float acc[RPerSg];
#pragma unroll
        for (int k = 0; k < RPerSg; ++k) {
            valid[k] = (r0 + static_cast<uint32_t>(k) < N);
            wp[k] = valid[k] ? (W + static_cast<size_t>(r0 + static_cast<uint32_t>(k)) * row_bytes) : W;
            acc[k] = 0.0f;
        }

        for (uint32_t b = 0u; b < nb; ++b) {
            const float* xb = X + static_cast<size_t>(b) * 256u + x_off;
            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xb + 0u);
            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xb + 16u);
            const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xb + 32u);
            const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xb + 48u);

            const float sum_x_lo = (x0.x() + x0.y()) + (x0.z() + x0.w()) +
                                   (x1.x() + x1.y()) + (x1.z() + x1.w());
            const float sum_x_hi = (x2.x() + x2.y()) + (x2.z() + x2.w()) +
                                   (x3.x() + x3.y()) + (x3.z() + x3.w());

            const size_t boff = static_cast<size_t>(b) * 144u;
#pragma unroll
            for (int k = 0; k < RPerSg; ++k) {
                if (!valid[k]) continue;
                const uint8_t* blk = wp[k] + boff;
                const sycl::half2 dm = *reinterpret_cast<const sycl::half2*>(blk);
                const float d = static_cast<float>(dm.x());
                const float dmin = static_cast<float>(dm.y());

                uint32_t s_lo, m_lo, s_hi, m_hi;
                dev_scale_min_k4_pair(static_cast<int>(g), blk + 4u, s_lo, m_lo, s_hi, m_hi);

                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(blk + q_off);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(blk + q_off + 16u);

                float dot_lo = static_cast<float>(u0 & 0x0Fu) * x0.x();
                dot_lo = sycl::fma(static_cast<float>((u0 >> 8) & 0x0Fu), x0.y(), dot_lo);
                dot_lo = sycl::fma(static_cast<float>((u0 >> 16) & 0x0Fu), x0.z(), dot_lo);
                dot_lo = sycl::fma(static_cast<float>((u0 >> 24) & 0x0Fu), x0.w(), dot_lo);
                dot_lo = sycl::fma(static_cast<float>(u1 & 0x0Fu), x1.x(), dot_lo);
                dot_lo = sycl::fma(static_cast<float>((u1 >> 8) & 0x0Fu), x1.y(), dot_lo);
                dot_lo = sycl::fma(static_cast<float>((u1 >> 16) & 0x0Fu), x1.z(), dot_lo);
                dot_lo = sycl::fma(static_cast<float>((u1 >> 24) & 0x0Fu), x1.w(), dot_lo);

                float dot_hi = static_cast<float>((u0 >> 4) & 0x0Fu) * x2.x();
                dot_hi = sycl::fma(static_cast<float>((u0 >> 12) & 0x0Fu), x2.y(), dot_hi);
                dot_hi = sycl::fma(static_cast<float>((u0 >> 20) & 0x0Fu), x2.z(), dot_hi);
                dot_hi = sycl::fma(static_cast<float>((u0 >> 28) & 0x0Fu), x2.w(), dot_hi);
                dot_hi = sycl::fma(static_cast<float>((u1 >> 4) & 0x0Fu), x3.x(), dot_hi);
                dot_hi = sycl::fma(static_cast<float>((u1 >> 12) & 0x0Fu), x3.y(), dot_hi);
                dot_hi = sycl::fma(static_cast<float>((u1 >> 20) & 0x0Fu), x3.z(), dot_hi);
                dot_hi = sycl::fma(static_cast<float>((u1 >> 28) & 0x0Fu), x3.w(), dot_hi);

                const float dl_lo = d * static_cast<float>(s_lo);
                const float ml_lo = dmin * static_cast<float>(m_lo);
                const float dl_hi = d * static_cast<float>(s_hi);
                const float ml_hi = dmin * static_cast<float>(m_hi);
                acc[k] = sycl::fma(dl_lo, dot_lo, sycl::fma(-ml_lo, sum_x_lo, acc[k]));
                acc[k] = sycl::fma(dl_hi, dot_hi, sycl::fma(-ml_hi, sum_x_hi, acc[k]));
            }
        }

#pragma unroll
        for (int k = 0; k < RPerSg; ++k) {
            if (valid[k]) {
                const float tot = sycl::reduce_over_group(sg, acc[k], sycl::plus<float>());
                if (lane == 0u) {
                    const uint32_t rr = r0 + static_cast<uint32_t>(k);
                    Y[rr] = accumulate ? (Y[rr] + tot) : tot;
                }
            }
        }
    }
};

/// Q5_K Decode GEMV (T == 1, SIMD16 coalesced)
struct Q5kGemvT1Kernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t r = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (r >= N) return;

        const uint32_t nb = K >> 8;
        const uint8_t* wr = W + static_cast<size_t>(r) * static_cast<size_t>(nb) * 176u;
        float acc = 0.0f;

        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* blk = wr + static_cast<size_t>(b) * 176u;
            const float d = dev_f16_to_f32(dev_read_u16(blk));
            const float dm = dev_f16_to_f32(dev_read_u16(blk + 2u));
            const uint8_t* sc = blk + 4u;
            const uint8_t* qh = blk + 16u;
            const uint8_t* ql = blk + 48u;
            const float* xb = X + static_cast<size_t>(b) * 256u;
            const uint8_t h_a = qh[lane];
            const uint8_t h_b = qh[lane + 16u];

            for (int g = 0; g < 4; ++g) {
                const uint8_t u1 = static_cast<uint8_t>(1u << (2 * g));
                const uint8_t u2 = static_cast<uint8_t>(2u << (2 * g));
                const uint8_t qa = ql[g * 32 + lane];
                const uint8_t qb = ql[g * 32 + lane + 16u];

                uint32_t s_lo, m_lo, s_hi, m_hi;
                dev_scale_min_k4(g * 2 + 0, sc, s_lo, m_lo);
                dev_scale_min_k4(g * 2 + 1, sc, s_hi, m_hi);
                const float dl_lo = d * static_cast<float>(s_lo);
                const float ml_lo = dm * static_cast<float>(m_lo);
                const float dl_hi = d * static_cast<float>(s_hi);
                const float ml_hi = dm * static_cast<float>(m_hi);

                const float xa_lo = xb[g * 64 + lane];
                const float xb_lo = xb[g * 64 + lane + 16u];
                const float xa_hi = xb[g * 64 + 32 + lane];
                const float xb_hi = xb[g * 64 + 32 + lane + 16u];

                const int v_a0 = static_cast<int>(qa & 0x0Fu) + ((h_a & u1) ? 16 : 0);
                const int v_b0 = static_cast<int>(qb & 0x0Fu) + ((h_b & u1) ? 16 : 0);
                const int v_a1 = static_cast<int>(qa >> 4) + ((h_a & u2) ? 16 : 0);
                const int v_b1 = static_cast<int>(qb >> 4) + ((h_b & u2) ? 16 : 0);

                acc = sycl::fma(dl_lo, sycl::fma(static_cast<float>(v_a0), xa_lo, static_cast<float>(v_b0) * xb_lo),
                                sycl::fma(-ml_lo, xa_lo + xb_lo, acc));
                acc = sycl::fma(dl_hi, sycl::fma(static_cast<float>(v_a1), xa_hi, static_cast<float>(v_b1) * xb_hi),
                                sycl::fma(-ml_hi, xa_hi + xb_hi, acc));
            }
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0u) Y[r] = accumulate ? (Y[r] + acc) : acc;
    }
};

/// Q6_K Decode GEMV (T == 1, SIMD16 coalesced)
struct Q6kGemvT1Kernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t r = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (r >= N) return;

        const uint32_t nb = K >> 8;
        const uint8_t* wr = W + static_cast<size_t>(r) * static_cast<size_t>(nb) * 210u;
        float acc = 0.0f;

        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* blk = wr + static_cast<size_t>(b) * 210u;
            const float d = dev_f16_to_f32(dev_read_u16(blk + 208u));
            const float* xb = X + static_cast<size_t>(b) * 256u;

            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = blk + half * 64;
                const uint8_t* qh = blk + 128 + half * 32;
                const auto* sc = reinterpret_cast<const int8_t*>(blk + 192) + half * 8;
                const float* xh = xb + half * 128;

                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t l = lane + static_cast<uint32_t>(sub * 16);
                    const int is = sub; // l / 16
                    const uint8_t qhl = qh[l];
                    const uint8_t ql0 = ql[l];
                    const uint8_t ql1 = ql[l + 32u];
                    const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qhl >> 0) & 3u) << 4)) - 32;
                    const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhl >> 2) & 3u) << 4)) - 32;
                    const int q3 = static_cast<int>((ql0 >> 4) | (((qhl >> 4) & 3u) << 4)) - 32;
                    const int q4 = static_cast<int>((ql1 >> 4) | (((qhl >> 6) & 3u) << 4)) - 32;

                    float part = static_cast<float>(sc[is + 0] * q1) * xh[l + 0u];
                    part = sycl::fma(static_cast<float>(sc[is + 2] * q2), xh[l + 32u], part);
                    part = sycl::fma(static_cast<float>(sc[is + 4] * q3), xh[l + 64u], part);
                    part = sycl::fma(static_cast<float>(sc[is + 6] * q4), xh[l + 96u], part);
                    acc = sycl::fma(d, part, acc);
                }
            }
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0u) Y[r] = accumulate ? (Y[r] + acc) : acc;
    }
};

/// Q8_0 Decode GEMV (T == 1, SIMD16 coalesced)
struct Q80GemvT1Kernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t r = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (r >= N) return;

        const uint32_t nb = K >> 5;
        const uint8_t* wr = W + static_cast<size_t>(r) * static_cast<size_t>(nb) * 34u;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* blk = wr + static_cast<size_t>(b) * 34u;
            const float d = dev_f16_to_f32(dev_read_u16(blk));
            const auto* qs = reinterpret_cast<const int8_t*>(blk + 2u);
            const float* xb = X + static_cast<size_t>(b) * 32u;
            const float p = sycl::fma(static_cast<float>(qs[lane]), xb[lane],
                                      static_cast<float>(qs[lane + 16u]) * xb[lane + 16u]);
            acc = sycl::fma(d, p, acc);
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0u) Y[r] = accumulate ? (Y[r] + acc) : acc;
    }
};

/// BF16 / F16 / F32 Decode GEMV (T == 1, SIMD16 coalesced)
template <uint32_t GType>
struct DenseFloatGemvT1Kernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t r = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (r >= N) return;

        float acc = 0.0f;
        if constexpr (GType == kMgGgmlBF16) {
            const auto* wr = reinterpret_cast<const uint16_t*>(W) + static_cast<size_t>(r) * K;
            for (uint32_t k = lane; k < K; k += 16u) {
                acc = sycl::fma(dev_bf16_to_f32(wr[k]), X[k], acc);
            }
        } else if constexpr (GType == kMgGgmlF16) {
            const auto* wr = reinterpret_cast<const uint16_t*>(W) + static_cast<size_t>(r) * K;
            for (uint32_t k = lane; k < K; k += 16u) {
                acc = sycl::fma(dev_f16_to_f32(wr[k]), X[k], acc);
            }
        } else {
            const auto* wr = reinterpret_cast<const float*>(W) + static_cast<size_t>(r) * K;
            for (uint32_t k = lane; k < K; k += 16u) {
                acc = sycl::fma(wr[k], X[k], acc);
            }
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0u) Y[r] = accumulate ? (Y[r] + acc) : acc;
    }
};

// ============================================================================
// 2. High-speed GPU Dequant -> BF16 expander (feeds Xe2 XMX DPAS GEMM for Prefill)
// ============================================================================

struct DequantQ4kToBf16Kernel {
    const uint8_t* W;
    uint16_t* dst; // [N, K] BF16
    uint32_t N;
    uint32_t K;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t nb = K >> 8;
        const uint32_t total_blocks = N * nb;
        const uint32_t bid = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (bid >= total_blocks) return;

        const uint32_t g = lane >> 2;
        const uint32_t sub = lane & 3u;
        const uint8_t* blk = W + static_cast<size_t>(bid) * 144u;
        uint16_t* out = dst + static_cast<size_t>(bid) * 256u + g * 64u + sub * 4u;

        const sycl::half2 dm = *reinterpret_cast<const sycl::half2*>(blk);
        const float d = static_cast<float>(dm.x());
        const float dmin = static_cast<float>(dm.y());
        uint32_t s_lo, m_lo, s_hi, m_hi;
        dev_scale_min_k4_pair(static_cast<int>(g), blk + 4u, s_lo, m_lo, s_hi, m_hi);
        const float dl_lo = d * static_cast<float>(s_lo);
        const float ml_lo = dmin * static_cast<float>(m_lo);
        const float dl_hi = d * static_cast<float>(s_hi);
        const float ml_hi = dmin * static_cast<float>(m_hi);

        const uint32_t q_off = 16u + g * 32u + sub * 4u;
        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(blk + q_off);
        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(blk + q_off + 16u);

        auto pack2 = [](float a, float b) -> uint32_t {
            return static_cast<uint32_t>(dev_f32_to_bf16_bits(a)) |
                   (static_cast<uint32_t>(dev_f32_to_bf16_bits(b)) << 16);
        };
        *reinterpret_cast<sycl::uint2*>(out + 0u) = sycl::uint2(
            pack2(dl_lo * static_cast<float>(u0 & 0x0Fu) - ml_lo,
                  dl_lo * static_cast<float>((u0 >> 8) & 0x0Fu) - ml_lo),
            pack2(dl_lo * static_cast<float>((u0 >> 16) & 0x0Fu) - ml_lo,
                  dl_lo * static_cast<float>((u0 >> 24) & 0x0Fu) - ml_lo));
        *reinterpret_cast<sycl::uint2*>(out + 16u) = sycl::uint2(
            pack2(dl_lo * static_cast<float>(u1 & 0x0Fu) - ml_lo,
                  dl_lo * static_cast<float>((u1 >> 8) & 0x0Fu) - ml_lo),
            pack2(dl_lo * static_cast<float>((u1 >> 16) & 0x0Fu) - ml_lo,
                  dl_lo * static_cast<float>((u1 >> 24) & 0x0Fu) - ml_lo));
        *reinterpret_cast<sycl::uint2*>(out + 32u) = sycl::uint2(
            pack2(dl_hi * static_cast<float>((u0 >> 4) & 0x0Fu) - ml_hi,
                  dl_hi * static_cast<float>((u0 >> 12) & 0x0Fu) - ml_hi),
            pack2(dl_hi * static_cast<float>((u0 >> 20) & 0x0Fu) - ml_hi,
                  dl_hi * static_cast<float>((u0 >> 28) & 0x0Fu) - ml_hi));
        *reinterpret_cast<sycl::uint2*>(out + 48u) = sycl::uint2(
            pack2(dl_hi * static_cast<float>((u1 >> 4) & 0x0Fu) - ml_hi,
                  dl_hi * static_cast<float>((u1 >> 12) & 0x0Fu) - ml_hi),
            pack2(dl_hi * static_cast<float>((u1 >> 20) & 0x0Fu) - ml_hi,
                  dl_hi * static_cast<float>((u1 >> 28) & 0x0Fu) - ml_hi));
    }
};

struct DequantQ5kToBf16Kernel {
    const uint8_t* W;
    uint16_t* dst;
    uint32_t N;
    uint32_t K;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t nb = K >> 8;
        const uint32_t bid = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (bid >= N * nb) return;

        const uint8_t* blk = W + static_cast<size_t>(bid) * 176u;
        uint16_t* out = dst + static_cast<size_t>(bid) * 256u;

        const float d = dev_f16_to_f32(dev_read_u16(blk));
        const float dm = dev_f16_to_f32(dev_read_u16(blk + 2u));
        const uint8_t* sc = blk + 4u;
        const uint8_t* qh = blk + 16u;
        const uint8_t* ql = blk + 48u;
        const uint8_t ha = qh[lane];
        const uint8_t hb = qh[lane + 16u];

        for (int g = 0; g < 4; ++g) {
            uint32_t s_lo, m_lo, s_hi, m_hi;
            dev_scale_min_k4(g * 2 + 0, sc, s_lo, m_lo);
            dev_scale_min_k4(g * 2 + 1, sc, s_hi, m_hi);
            const float dl_lo = d * static_cast<float>(s_lo);
            const float ml_lo = dm * static_cast<float>(m_lo);
            const float dl_hi = d * static_cast<float>(s_hi);
            const float ml_hi = dm * static_cast<float>(m_hi);
            const uint8_t u1 = static_cast<uint8_t>(1u << (2 * g));
            const uint8_t u2 = static_cast<uint8_t>(2u << (2 * g));
            const uint8_t qa = ql[g * 32 + lane];
            const uint8_t qb = ql[g * 32 + lane + 16u];

            out[g * 64 + lane]       = dev_f32_to_bf16_bits(dl_lo * static_cast<float>((qa & 0x0Fu) + ((ha & u1) ? 16 : 0)) - ml_lo);
            out[g * 64 + lane + 16u] = dev_f32_to_bf16_bits(dl_lo * static_cast<float>((qb & 0x0Fu) + ((hb & u1) ? 16 : 0)) - ml_lo);
            out[g * 64 + 32 + lane]  = dev_f32_to_bf16_bits(dl_hi * static_cast<float>((qa >> 4) + ((ha & u2) ? 16 : 0)) - ml_hi);
            out[g * 64 + 48 + lane]  = dev_f32_to_bf16_bits(dl_hi * static_cast<float>((qb >> 4) + ((hb & u2) ? 16 : 0)) - ml_hi);
        }
    }
};

struct DequantQ6kToBf16Kernel {
    const uint8_t* W;
    uint16_t* dst;
    uint32_t N;
    uint32_t K;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t nb = K >> 8;
        const uint32_t bid = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (bid >= N * nb) return;

        const uint8_t* blk = W + static_cast<size_t>(bid) * 210u;
        uint16_t* out = dst + static_cast<size_t>(bid) * 256u;
        const float d = dev_f16_to_f32(dev_read_u16(blk + 208u));

        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const auto* sc = reinterpret_cast<const int8_t*>(blk + 192) + half * 8;
            uint16_t* oh = out + half * 128;
            for (int sub = 0; sub < 2; ++sub) {
                const uint32_t l = lane + static_cast<uint32_t>(sub * 16);
                const uint8_t qhl = qh[l];
                const uint8_t ql0 = ql[l];
                const uint8_t ql1 = ql[l + 32u];
                const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qhl >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhl >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql0 >> 4) | (((qhl >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql1 >> 4) | (((qhl >> 6) & 3u) << 4)) - 32;
                oh[l + 0u]  = dev_f32_to_bf16_bits(d * static_cast<float>(sc[sub + 0] * q1));
                oh[l + 32u] = dev_f32_to_bf16_bits(d * static_cast<float>(sc[sub + 2] * q2));
                oh[l + 64u] = dev_f32_to_bf16_bits(d * static_cast<float>(sc[sub + 4] * q3));
                oh[l + 96u] = dev_f32_to_bf16_bits(d * static_cast<float>(sc[sub + 6] * q4));
            }
        }
    }
};

struct DequantQ80ToBf16Kernel {
    const uint8_t* W;
    uint16_t* dst;
    uint32_t N;
    uint32_t K;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t nb = K >> 5;
        const uint32_t bid = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (bid >= N * nb) return;

        const uint8_t* blk = W + static_cast<size_t>(bid) * 34u;
        uint16_t* out = dst + static_cast<size_t>(bid) * 32u;
        const float d = dev_f16_to_f32(dev_read_u16(blk));
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2u);
        out[lane]       = dev_f32_to_bf16_bits(static_cast<float>(qs[lane]) * d);
        out[lane + 16u] = dev_f32_to_bf16_bits(static_cast<float>(qs[lane + 16u]) * d);
    }
};

template <uint32_t GType>
struct ConvertFloatToBf16Kernel {
    const uint8_t* W;
    uint16_t* dst;
    size_t total;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        if constexpr (GType == kMgGgmlF16) {
            dst[i] = dev_f32_to_bf16_bits(dev_f16_to_f32(reinterpret_cast<const uint16_t*>(W)[i]));
        } else {
            dst[i] = dev_f32_to_bf16_bits(reinterpret_cast<const float*>(W)[i]);
        }
    }
};

// ============================================================================
// 3. Xe2 XMX DPAS BF16->FP32 Prefill GEMM (Y[T, N] = X[T, K] @ W_bf16[N, K]^T)
// ============================================================================

template <uint32_t WM, uint32_t WN>
struct MgXmxBf16GemmKernel {
    static constexpr uint32_t KC = 64u;
    static constexpr uint32_t LDK = KC + 8u;
    static constexpr uint32_t LDN = WN + 8u;
    static constexpr int TM = 8, TN = 16, TK = 16;
    static constexpr int NSG_M = 4;
    static constexpr int NSG_N = 2;
    static constexpr int SGM = (WM == 128u) ? 4 : 2;
    static constexpr int SGN = 4;
    static constexpr uint32_t NSG = static_cast<uint32_t>(NSG_M * NSG_N); // 8
    static constexpr uint32_t WG = NSG * 16u;                             // 128

    using bf16_t = sycl::ext::oneapi::bfloat16;

    const uint16_t* W_bf16; // [N, K]
    const float* X;         // [T, K]
    float* Y;               // [T, N]
    uint32_t T;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;
    sycl::local_accessor<bf16_t, 1> slm_x;   // [WM * LDK]
    sycl::local_accessor<bf16_t, 1> slm_w;   // [KC * LDN]
    sycl::local_accessor<float, 1> slm_out;  // [NSG * 128]

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<256>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());

        const uint32_t nN = (N + WN - 1u) / WN;
        const uint32_t g = static_cast<uint32_t>(it.get_group(0));
        const uint32_t bm = (g / nN) * WM;
        const uint32_t bn = (g % nN) * WN;

        const uint32_t sg_m = sg_id / static_cast<uint32_t>(NSG_N);
        const uint32_t sg_n = sg_id % static_cast<uint32_t>(NSG_N);
        const uint32_t m_sg = sg_m * static_cast<uint32_t>(SGM * TM);
        const uint32_t n_sg = sg_n * static_cast<uint32_t>(SGN * TN);

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c[SGM][SGN];
        for (int i = 0; i < SGM; ++i)
            for (int j = 0; j < SGN; ++j)
                mx::joint_matrix_fill(sg, c[i][j], 0.0f);

        const auto p_slm_x = slm_x.template get_multi_ptr<sycl::access::decorated::no>();
        const auto p_slm_w = slm_w.template get_multi_ptr<sycl::access::decorated::no>();
        const bf16_t zero_bf = sycl::bit_cast<bf16_t>(static_cast<uint16_t>(0u));

        for (uint32_t k0 = 0u; k0 < K; k0 += KC) {
            const uint32_t k_off = k0 + lane * 4u;
            const bool k_vec_ok = (k_off + 3u < K);

            for (uint32_t m = sg_id; m < WM; m += NSG) {
                const uint32_t gt = bm + m;
                bf16_t* dst = &slm_x[static_cast<size_t>(m) * LDK + lane * 4u];
                if (gt < T && k_vec_ok) {
                    const float* gx = X + static_cast<size_t>(gt) * K + k_off;
                    dst[0] = dev_f32_to_bf16(gx[0]);
                    dst[1] = dev_f32_to_bf16(gx[1]);
                    dst[2] = dev_f32_to_bf16(gx[2]);
                    dst[3] = dev_f32_to_bf16(gx[3]);
                } else if (gt < T) {
                    const float* gx = X + static_cast<size_t>(gt) * K + k_off;
                    for (uint32_t cc = 0u; cc < 4u; ++cc) {
                        dst[cc] = (k_off + cc < K) ? dev_f32_to_bf16(gx[cc]) : zero_bf;
                    }
                } else {
                    dst[0] = zero_bf; dst[1] = zero_bf; dst[2] = zero_bf; dst[3] = zero_bf;
                }
            }

            for (uint32_t n = sg_id; n < WN; n += NSG) {
                const uint32_t gn = bn + n;
                const uint32_t kl = lane * 4u;
                if (gn < N) {
                    const uint16_t* gw = W_bf16 + static_cast<size_t>(gn) * K + k_off;
                    if (k_vec_ok && (((reinterpret_cast<uintptr_t>(gw)) & 7u) == 0u)) {
                        const sycl::uint2 p = *reinterpret_cast<const sycl::uint2*>(gw);
                        slm_w[static_cast<size_t>(kl + 0u) * LDN + n] = sycl::bit_cast<bf16_t>(static_cast<uint16_t>(p.x() & 0xFFFFu));
                        slm_w[static_cast<size_t>(kl + 1u) * LDN + n] = sycl::bit_cast<bf16_t>(static_cast<uint16_t>(p.x() >> 16));
                        slm_w[static_cast<size_t>(kl + 2u) * LDN + n] = sycl::bit_cast<bf16_t>(static_cast<uint16_t>(p.y() & 0xFFFFu));
                        slm_w[static_cast<size_t>(kl + 3u) * LDN + n] = sycl::bit_cast<bf16_t>(static_cast<uint16_t>(p.y() >> 16));
                    } else {
                        for (uint32_t cc = 0u; cc < 4u; ++cc) {
                            const uint16_t b = (k_off + cc < K) ? gw[cc] : static_cast<uint16_t>(0u);
                            slm_w[static_cast<size_t>(kl + cc) * LDN + n] = sycl::bit_cast<bf16_t>(b);
                        }
                    }
                } else {
                    slm_w[static_cast<size_t>(kl + 0u) * LDN + n] = zero_bf;
                    slm_w[static_cast<size_t>(kl + 1u) * LDN + n] = zero_bf;
                    slm_w[static_cast<size_t>(kl + 2u) * LDN + n] = zero_bf;
                    slm_w[static_cast<size_t>(kl + 3u) * LDN + n] = zero_bf;
                }
            }

            sycl::group_barrier(grp);

            for (int kk = 0; kk < static_cast<int>(KC); kk += TK) {
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, TM, TK, mx::layout::row_major> a[SGM];
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, mx::layout::row_major> b[SGN];
                for (int i = 0; i < SGM; ++i) {
                    const auto off_a = static_cast<std::ptrdiff_t>(
                        static_cast<size_t>(m_sg + static_cast<uint32_t>(i * TM)) * LDK + static_cast<size_t>(kk));
                    mx::joint_matrix_load(sg, a[i], p_slm_x + off_a, LDK);
                }
                for (int j = 0; j < SGN; ++j) {
                    const auto off_b = static_cast<std::ptrdiff_t>(
                        static_cast<size_t>(kk) * LDN + static_cast<size_t>(n_sg + static_cast<uint32_t>(j * TN)));
                    mx::joint_matrix_load(sg, b[j], p_slm_w + off_b, LDN);
                }
                for (int i = 0; i < SGM; ++i)
                    for (int j = 0; j < SGN; ++j)
                        mx::joint_matrix_mad(sg, c[i][j], a[i], b[j], c[i][j]);
            }

            if (k0 + KC < K) sycl::group_barrier(grp);
        }

        const auto p_slm_out = slm_out.template get_multi_ptr<sycl::access::decorated::no>() +
                               static_cast<std::ptrdiff_t>(sg_id * 128u);
        float* s_tile = &slm_out[sg_id * 128u];
        for (int j = 0; j < SGN; ++j) {
            const uint32_t gn = bn + n_sg + static_cast<uint32_t>(j * TN) + lane;
            const bool valid_n = (gn < N);
            for (int i = 0; i < SGM; ++i) {
                mx::joint_matrix_store(sg, c[i][j], p_slm_out, static_cast<size_t>(TN), mx::layout::row_major);
                sycl::group_barrier(sg);
                if (valid_n) {
                    const uint32_t m_base = bm + m_sg + static_cast<uint32_t>(i * TM);
                    for (int r = 0; r < TM; ++r) {
                        const uint32_t gt = m_base + static_cast<uint32_t>(r);
                        if (gt < T) {
                            const float val = s_tile[static_cast<size_t>(r) * TN + lane];
                            float& dst = Y[static_cast<size_t>(gt) * N + gn];
                            dst = accumulate ? (dst + val) : val;
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
        }
#endif
    }
};

/// SLM Tiled BF16 GEMM fallback (used if device lacks Intel BF16 XMX)
struct MgSlmBf16GemmKernel {
    const uint16_t* W_bf16;
    const float* X;
    float* Y;
    uint32_t T;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;
    sycl::local_accessor<float, 1> slm_x; // [64 * 33]
    sycl::local_accessor<float, 1> slm_w; // [64 * 33]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        constexpr uint32_t BM = 64u, BN = 64u, BK = 32u, SLD = 33u;
        const uint32_t bm = static_cast<uint32_t>(it.get_group(0)) * BM;
        const uint32_t bn = static_cast<uint32_t>(it.get_group(1)) * BN;
        const uint32_t ty = static_cast<uint32_t>(it.get_local_id(0));
        const uint32_t tx = static_cast<uint32_t>(it.get_local_id(1));
        const uint32_t lid = ty * 16u + tx;
        auto grp = it.get_group();

        float acc[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

        const uint32_t lr0 = lid >> 3;
        const uint32_t lc0 = (lid & 7u) << 2;

        for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t rr = lr0 + half * 32u;
                const uint32_t gt = bm + rr;
                float* dx = &slm_x[rr * SLD + lc0];
                if (gt < T) {
                    const float* gx = X + static_cast<size_t>(gt) * K + k0 + lc0;
                    for (uint32_t c = 0u; c < 4u; ++c) dx[c] = (k0 + lc0 + c < K) ? gx[c] : 0.0f;
                } else {
                    dx[0] = 0.0f; dx[1] = 0.0f; dx[2] = 0.0f; dx[3] = 0.0f;
                }

                const uint32_t gn = bn + rr;
                float* dw = &slm_w[rr * SLD + lc0];
                if (gn < N) {
                    const uint16_t* gw = W_bf16 + static_cast<size_t>(gn) * K + k0 + lc0;
                    for (uint32_t c = 0u; c < 4u; ++c) dw[c] = (k0 + lc0 + c < K) ? dev_bf16_to_f32(gw[c]) : 0.0f;
                } else {
                    dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
                }
            }
            sycl::group_barrier(grp);
            for (uint32_t k = 0u; k < BK; ++k) {
                float vx[4], vw[4];
                for (uint32_t i = 0u; i < 4u; ++i) vx[i] = slm_x[(ty + i * 16u) * SLD + k];
                for (uint32_t j = 0u; j < 4u; ++j) vw[j] = slm_w[(tx + j * 16u) * SLD + k];
                for (uint32_t i = 0u; i < 4u; ++i)
                    for (uint32_t j = 0u; j < 4u; ++j)
                        acc[i][j] = sycl::fma(vx[i], vw[j], acc[i][j]);
            }
            sycl::group_barrier(grp);
        }

        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t gt = bm + ty + i * 16u;
            if (gt >= T) continue;
            float* yr = Y + static_cast<size_t>(gt) * N;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t gn = bn + tx + j * 16u;
                if (gn >= N) continue;
                yr[gn] = accumulate ? (yr[gn] + acc[i][j]) : acc[i][j];
            }
        }
    }
};

} // namespace detail_mg_q

/// Launches Decode M=1 GEMV for one token (direct quantized read, Graph-capture safe).
inline void launch_mg_gemv_t1(sycl::queue& q, const uint8_t* W, uint32_t gtype,
                              const float* X, float* Y,
                              uint32_t N, uint32_t K, bool accumulate = false) {
    using namespace detail_mg_q;
    constexpr size_t wg = 256u;
    const int32_t acc = accumulate ? 1 : 0;

    if (gtype == kMgGgmlQ4_K) {
        constexpr uint32_t kR = 4u;
        const size_t n_sg = (static_cast<size_t>(N) + kR - 1u) / kR;
        const size_t gs = ((n_sg * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), Q4kGemvT1Kernel<4>{W, X, Y, N, K, acc});
        });
        return;
    }
    const size_t gs = ((static_cast<size_t>(N) * 16u + wg - 1u) / wg) * wg;
    if (gtype == kMgGgmlQ5_K) {
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), Q5kGemvT1Kernel{W, X, Y, N, K, acc}); });
    } else if (gtype == kMgGgmlQ6_K) {
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), Q6kGemvT1Kernel{W, X, Y, N, K, acc}); });
    } else if (gtype == kMgGgmlQ8_0) {
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), Q80GemvT1Kernel{W, X, Y, N, K, acc}); });
    } else if (gtype == kMgGgmlBF16) {
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), DenseFloatGemvT1Kernel<kMgGgmlBF16>{W, X, Y, N, K, acc}); });
    } else if (gtype == kMgGgmlF16) {
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), DenseFloatGemvT1Kernel<kMgGgmlF16>{W, X, Y, N, K, acc}); });
    } else {
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), DenseFloatGemvT1Kernel<kMgGgmlF32>{W, X, Y, N, K, acc}); });
    }
}

/// Expands a quantized weight matrix [N, K] into BF16 scratch [N, K] on GPU for XMX DPAS Prefill.
inline bool launch_mg_dequant_to_bf16(sycl::queue& q, const uint8_t* W, uint32_t gtype,
                                      uint16_t* dst_bf16, uint32_t N, uint32_t K) {
    using namespace detail_mg_q;
    constexpr size_t wg = 256u;
    if (gtype == kMgGgmlQ4_K && (K % 256u) == 0u) {
        const size_t total_blk = static_cast<size_t>(N) * (K >> 8);
        const size_t gs = ((total_blk * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), DequantQ4kToBf16Kernel{W, dst_bf16, N, K});
        });
        return true;
    }
    if (gtype == kMgGgmlQ5_K && (K % 256u) == 0u) {
        const size_t total_blk = static_cast<size_t>(N) * (K >> 8);
        const size_t gs = ((total_blk * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), DequantQ5kToBf16Kernel{W, dst_bf16, N, K});
        });
        return true;
    }
    if (gtype == kMgGgmlQ6_K && (K % 256u) == 0u) {
        const size_t total_blk = static_cast<size_t>(N) * (K >> 8);
        const size_t gs = ((total_blk * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), DequantQ6kToBf16Kernel{W, dst_bf16, N, K});
        });
        return true;
    }
    if (gtype == kMgGgmlQ8_0 && (K % 32u) == 0u) {
        const size_t total_blk = static_cast<size_t>(N) * (K >> 5);
        const size_t gs = ((total_blk * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), DequantQ80ToBf16Kernel{W, dst_bf16, N, K});
        });
        return true;
    }
    if (gtype == kMgGgmlF16 || gtype == kMgGgmlF32) {
        const size_t total = static_cast<size_t>(N) * K;
        const size_t gs = ((total + wg - 1u) / wg) * wg;
        if (gtype == kMgGgmlF16) {
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, wg), ConvertFloatToBf16Kernel<kMgGgmlF16>{W, dst_bf16, total});
            });
        } else {
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, wg), ConvertFloatToBf16Kernel<kMgGgmlF32>{W, dst_bf16, total});
            });
        }
        return true;
    }
    return false;
}

inline void launch_mg_bf16_gemm(sycl::queue& q, const uint16_t* W_bf16, const float* X, float* Y,
                                uint32_t T, uint32_t N, uint32_t K, bool accumulate = false) {
    using namespace detail_mg_q;
    const int32_t acc = accumulate ? 1 : 0;
    if (mg_device_supports_bf16_xmx_cached(q.get_device())) {
        if (T >= 96u) {
            using Ker = MgXmxBf16GemmKernel<128u, 128u>;
            const uint32_t nM = (T + 127u) / 128u;
            const uint32_t nN = (N + 127u) / 128u;
            const size_t gs = static_cast<size_t>(nM) * static_cast<size_t>(nN) * Ker::WG;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<Ker::bf16_t, 1> slm_x(sycl::range<1>(128u * Ker::LDK), h);
                sycl::local_accessor<Ker::bf16_t, 1> slm_w(sycl::range<1>(Ker::KC * Ker::LDN), h);
                sycl::local_accessor<float, 1> slm_out(sycl::range<1>(Ker::NSG * 128u), h);
                h.parallel_for(sycl::nd_range<1>(gs, Ker::WG),
                               Ker{W_bf16, X, Y, T, N, K, acc, slm_x, slm_w, slm_out});
            });
        } else {
            using Ker = MgXmxBf16GemmKernel<64u, 128u>;
            const uint32_t nM = (T + 63u) / 64u;
            const uint32_t nN = (N + 127u) / 128u;
            const size_t gs = static_cast<size_t>(nM) * static_cast<size_t>(nN) * Ker::WG;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<Ker::bf16_t, 1> slm_x(sycl::range<1>(64u * Ker::LDK), h);
                sycl::local_accessor<Ker::bf16_t, 1> slm_w(sycl::range<1>(Ker::KC * Ker::LDN), h);
                sycl::local_accessor<float, 1> slm_out(sycl::range<1>(Ker::NSG * 128u), h);
                h.parallel_for(sycl::nd_range<1>(gs, Ker::WG),
                               Ker{W_bf16, X, Y, T, N, K, acc, slm_x, slm_w, slm_out});
            });
        }
        return;
    }

    const size_t gm = static_cast<size_t>((T + 63u) / 64u) * 16u;
    const size_t gn = static_cast<size_t>((N + 63u) / 64u) * 16u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_x(sycl::range<1>(64u * 33u), h);
        sycl::local_accessor<float, 1> slm_w(sycl::range<1>(64u * 33u), h);
        h.parallel_for(sycl::nd_range<2>({gm, gn}, {16u, 16u}),
                       MgSlmBf16GemmKernel{W_bf16, X, Y, T, N, K, acc, slm_x, slm_w});
    });
}

/// Unified linear projection dispatch:
///   * T == 1: direct quantized Xe2 SIMD16 GEMV (zero scratch overhead, Graph-capture safe)
///   * T >= 8 (and scratch fits [N, K] BF16): GPU dequant -> Xe2 XMX DPAS BF16 GEMM (no FP32 fallback collapse)
///   * Small T (2..7) or huge N (e.g. lm_head): per-token quantized GEMV loop
inline void launch_mg_linear(sycl::queue& q, const uint8_t* W, uint32_t gtype,
                             const float* X, float* Y,
                             uint32_t T, uint32_t N, uint32_t K,
                             uint16_t* d_bf16_scratch = nullptr,
                             size_t bf16_scratch_elems = 0u,
                             bool accumulate = false) {
    if (T == 0u || N == 0u || K == 0u) return;
    if (T == 1u) {
        launch_mg_gemv_t1(q, W, gtype, X, Y, N, K, accumulate);
        return;
    }
    const size_t need_elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (T >= 8u) {
        if (gtype == kMgGgmlBF16) {
            launch_mg_bf16_gemm(q, reinterpret_cast<const uint16_t*>(W), X, Y, T, N, K, accumulate);
            return;
        }
        if (d_bf16_scratch != nullptr && need_elems <= bf16_scratch_elems) {
            if (launch_mg_dequant_to_bf16(q, W, gtype, d_bf16_scratch, N, K)) {
                launch_mg_bf16_gemm(q, d_bf16_scratch, X, Y, T, N, K, accumulate);
                return;
            }
        }
    }
    for (uint32_t t = 0u; t < T; ++t) {
        launch_mg_gemv_t1(q, W, gtype, X + static_cast<size_t>(t) * K, Y + static_cast<size_t>(t) * N, N, K, accumulate);
    }
}

} // namespace archi_mg::kernels
