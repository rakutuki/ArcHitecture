// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/kernels/mg_quant_kernels.hpp - Xe2 SYCL quantized GEMV (Decode M=1),
// multi-column direct quantized dp4a GEMM (Verify/Draft M=2..8), and
// XMX BF16 DPAS GEMM (Prefill M>=64) kernels for ArcHitecture-MG (Muse Glimmer 1.5 30B).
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

#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
extern SYCL_EXTERNAL int __spirv_SDotKHR(int a, int b, int packed_format); // 0: PackedVectorFormat4x8Bit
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

inline bool mg_device_supports_int8_xmx(const sycl::device& dev) noexcept {
#if ARCHI_DEVICE_NOT_INTEL
    (void) dev;
    return false;
#else
    if (const char* env = std::getenv("ARCHI_MG_DISABLE_XMX")) {
        if (env[0] == '1' && env[1] == '\0') return false;
    }
    if (const char* env = std::getenv("ARCHI_MG_DISABLE_INT8_XMX")) {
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
            if (c.atype == sycl::ext::oneapi::experimental::matrix::matrix_type::sint8 &&
                c.btype == sycl::ext::oneapi::experimental::matrix::matrix_type::uint8 &&
                c.ctype == sycl::ext::oneapi::experimental::matrix::matrix_type::sint32 &&
                c.dtype == sycl::ext::oneapi::experimental::matrix::matrix_type::sint32 &&
                em >= 8u && en >= 16u && ek >= 32u) {
                return true;
            }
        }
    } catch (...) {
    }
    return false;
#endif
}

inline bool mg_device_supports_int8_xmx_cached(const sycl::device& dev) noexcept {
    static sycl::device cached_dev;
    static bool cached_valid = false;
    static bool cached_res = false;
    if (!cached_valid || !(cached_dev == dev)) {
        cached_dev = dev;
        cached_res = mg_device_supports_int8_xmx(dev);
        cached_valid = true;
    }
    return cached_res;
}

// ============================================================================
// 1. High-throughput Xe2 SIMD16 Decode GEMV kernels (T == 1)
// ============================================================================

struct MgQ81Block {
    sycl::half2 ds; // ds.x() = d (scale), ds.y() = s (sum * d, unused here since dot2a computes sum directly)
    int8_t qs[32];
};
static_assert(sizeof(MgQ81Block) == 36 && alignof(MgQ81Block) == 4, "MgQ81Block layout");

inline int mg_dot4x8(int a, int b, int c) noexcept {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
    return c + __spirv_SDotKHR(a, b, 0);
#else
    for (int k = 0; k < 4; ++k) {
        c += static_cast<int>(static_cast<int8_t>(static_cast<uint32_t>(a) >> (8 * k))) *
             static_cast<int>(static_cast<int8_t>(static_cast<uint32_t>(b) >> (8 * k)));
    }
    return c;
#endif
}

inline float mg_reduce16(const sycl::sub_group& sg, float v) noexcept {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

/// Quantizes FP32 activation vector X[K] into MgQ81Block[K/32] (~2 us on B70, 1 subgroup per 32-elem block).
struct MgQuantizeF32ToQ81Kernel {
    const float* X;
    MgQ81Block* dst;
    uint32_t n_blocks; // K / 32

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t blk = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (blk >= n_blocks) return;

        const float* xp = X + static_cast<size_t>(blk) * 32u;
        const float v0 = xp[lane];
        const float v1 = xp[lane + 16u];
        float amax = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 8));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 4));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));

        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = sycl::clamp(static_cast<int>(sycl::rint(v0 * inv_d)), -127, 127);
        const int q1 = sycl::clamp(static_cast<int>(sycl::rint(v1 * inv_d)), -127, 127);
        int qsum = q0 + q1;
        qsum += sycl::permute_group_by_xor(sg, qsum, 8);
        qsum += sycl::permute_group_by_xor(sg, qsum, 4);
        qsum += sycl::permute_group_by_xor(sg, qsum, 2);
        qsum += sycl::permute_group_by_xor(sg, qsum, 1);
        MgQ81Block* out = dst + blk;
        out->qs[lane]       = static_cast<int8_t>(q0);
        out->qs[lane + 16u] = static_cast<int8_t>(q1);
        if (lane == 0u) {
            out->ds = sycl::half2(static_cast<sycl::half>(d), static_cast<sycl::half>(d * static_cast<float>(qsum)));
        }
    }
};

/// Batch Q8_1 quantization of X[T, K] -> dst[T, K/32] in a single launch (0-ULP identical per token to M=1).
/// Supports optional device pointer `d_active_m` to skip inactive tail columns inside a fixed M=8 SYCL Graph.
struct MgQuantizeF32ToQ81BatchKernel {
    const float* X;
    MgQ81Block* dst;
    const uint32_t* d_active_m;
    uint32_t T;
    uint32_t nb_per_tok; // K / 32

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t gblk = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        const uint32_t total_blk = T * nb_per_tok;
        if (gblk >= total_blk) return;

        const uint32_t t = gblk / nb_per_tok;
        if (d_active_m != nullptr && t >= *d_active_m) return;

        const float* xp = X + static_cast<size_t>(gblk) * 32u;
        const float v0 = xp[lane];
        const float v1 = xp[lane + 16u];
        float amax = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 8));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 4));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));

        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = sycl::clamp(static_cast<int>(sycl::rint(v0 * inv_d)), -127, 127);
        const int q1 = sycl::clamp(static_cast<int>(sycl::rint(v1 * inv_d)), -127, 127);
        int qsum = q0 + q1;
        qsum += sycl::permute_group_by_xor(sg, qsum, 8);
        qsum += sycl::permute_group_by_xor(sg, qsum, 4);
        qsum += sycl::permute_group_by_xor(sg, qsum, 2);
        qsum += sycl::permute_group_by_xor(sg, qsum, 1);
        MgQ81Block* out = dst + gblk;
        out->qs[lane]       = static_cast<int8_t>(q0);
        out->qs[lane + 16u] = static_cast<int8_t>(q1);
        if (lane == 0u) {
            out->ds = sycl::half2(static_cast<sycl::half>(d), static_cast<sycl::half>(d * static_cast<float>(qsum)));
        }
    }
};

inline void dev_scale_min_k4_pair(int g, const uint8_t* sc8, uint32_t& s_lo, uint32_t& m_lo, uint32_t& s_hi, uint32_t& m_hi) noexcept {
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

inline void dev_scale_min_k4_from_u32(uint32_t g, uint32_t h1, uint32_t h2, uint32_t h3,
                                      uint32_t& s_lo, uint32_t& m_lo, uint32_t& s_hi, uint32_t& m_hi) noexcept {
    const uint32_t sh16 = (g & 1u) ? 16u : 0u;
    const uint32_t s0 = (h1 >> sh16) & 0xFFFFu;
    const uint32_t s2 = (h2 >> sh16) & 0xFFFFu;
    const uint32_t s4 = (h3 >> sh16) & 0xFFFFu;
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(g >= 2u));
    const uint32_t a0 = ((s0 & 0x3F3Fu) & ~hi) | ((((s4 >> 0) & 0x0F0Fu) | ((s0 & 0xC0C0u) >> 2)) & hi);
    const uint32_t a1 = ((s2 & 0x3F3Fu) & ~hi) | ((((s4 >> 4) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2)) & hi);
    s_lo = a0 & 0xFFu;
    s_hi = (a0 >> 8) & 0xFFu;
    m_lo = a1 & 0xFFu;
    m_hi = (a1 >> 8) & 0xFFu;
}

/// 128B-Coalesced Q4_K Decode GEMV (hardware dp4a, 0-gap uint2 weight loads + 16B header subgroup broadcast + preloaded R rows):
/// Every 144-byte Q4_K block is fetched in exactly 2 contiguous coalesced transactions:
///   (1) 16B header [dm + scales[12]] by lanes 0..3 -> select_from_group broadcast (zero memory gathers for scales!)
///   (2) 128B payload qs[0..127] by lanes 0..15 via contiguous sycl::uint2[lane] (exact 2 cachelines, zero gaps!)
template <int RPerSg>
struct Q4kGemvCoalescedDp4aKernel {
    const uint8_t* W1;
    const uint8_t* W2;
    const MgQ81Block* Xq;
    float* Y1;
    float* Y2;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t sg_global = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        const uint32_t sg_per_mat = (N + static_cast<uint32_t>(RPerSg) - 1u) / static_cast<uint32_t>(RPerSg);
        const bool second = (W2 != nullptr) && (sg_global >= sg_per_mat);
        const uint32_t sg_local = second ? (sg_global - sg_per_mat) : sg_global;
        const uint32_t r0 = sg_local * static_cast<uint32_t>(RPerSg);
        if (r0 >= N) return;

        const uint8_t* W = second ? W2 : W1;
        float* Y = second ? Y2 : Y1;

        const uint32_t g = lane >> 2;         // 0..3
        const uint32_t sub = lane & 3u;       // 0..3
        const uint32_t bq8 = 2u * g;
        const uint32_t qidx = 2u * sub;       // 0, 2, 4, 6 (contiguous 8 bytes in Q8_1 block)

        const uint32_t nb = K >> 8;
        const size_t row_bytes = static_cast<size_t>(nb) * 144u;

        const uint8_t* bp[RPerSg];
        bool valid[RPerSg];
        float acc[RPerSg];
#pragma unroll
        for (int k = 0; k < RPerSg; ++k) {
            valid[k] = (r0 + static_cast<uint32_t>(k) < N);
            bp[k] = valid[k] ? (W + static_cast<size_t>(r0 + static_cast<uint32_t>(k)) * row_bytes) : W;
            acc[k] = 0.0f;
        }

        const MgQ81Block* xp = Xq;
        for (uint32_t b = 0u; b < nb; ++b) {
            // Issue all RPerSg contiguous 16B header + 128B payload loads up front to maximize HBM MLP
            uint32_t hdr_lane[RPerSg];
            sycl::uint2 qs_lane[RPerSg];
#pragma unroll
            for (int k = 0; k < RPerSg; ++k) {
                const uint8_t* blk = bp[k];
                hdr_lane[k] = (lane < 4u) ? reinterpret_cast<const uint32_t*>(blk)[lane] : 0u;
                qs_lane[k]  = reinterpret_cast<const sycl::uint2*>(blk + 16u)[lane];
                bp[k] += 144u;
            }

            const MgQ81Block* xa = xp + bq8;
            const MgQ81Block* xb = xa + 1;
            const auto* qa = reinterpret_cast<const int*>(xa->qs);
            const auto* qb = reinterpret_cast<const int*>(xb->qs);
            const int u0 = qa[qidx], u1 = qa[qidx + 1u];
            const int u2 = qb[qidx], u3 = qb[qidx + 1u];
            const float dx0 = static_cast<float>(xa->ds.x());
            const float dx1 = static_cast<float>(xb->ds.x());
            const float sx0 = (sub == 0u) ? static_cast<float>(xa->ds.y()) : 0.0f;
            const float sx1 = (sub == 0u) ? static_cast<float>(xb->ds.y()) : 0.0f;
            xp += 8u;

#pragma unroll
            for (int k = 0; k < RPerSg; ++k) {
                const uint32_t h0 = sycl::select_from_group(sg, hdr_lane[k], 0u);
                const uint32_t h1 = sycl::select_from_group(sg, hdr_lane[k], 1u);
                const uint32_t h2 = sycl::select_from_group(sg, hdr_lane[k], 2u);
                const uint32_t h3 = sycl::select_from_group(sg, hdr_lane[k], 3u);
                const sycl::half2 dm = sycl::bit_cast<sycl::half2>(h0);
                uint32_t s_lo, m_lo, s_hi, m_hi;
                dev_scale_min_k4_from_u32(g, h1, h2, h3, s_lo, m_lo, s_hi, m_hi);

                const uint32_t ql0 = qs_lane[k].x();
                const uint32_t ql1 = qs_lane[k].y();
                const int v00 = static_cast<int>(ql0 & 0x0F0F0F0Fu);
                const int v10 = static_cast<int>(ql1 & 0x0F0F0F0Fu);
                const int v01 = static_cast<int>((ql0 >> 4) & 0x0F0F0F0Fu);
                const int v11 = static_cast<int>((ql1 >> 4) & 0x0F0F0F0Fu);

                const int dot1a = mg_dot4x8(v10, u1, mg_dot4x8(v00, u0, 0));
                const int dot1b = mg_dot4x8(v11, u3, mg_dot4x8(v01, u2, 0));

                const float sumf_d = sycl::fma(dx0, static_cast<float>(dot1a * static_cast<int>(s_lo)),
                                               dx1 * static_cast<float>(dot1b * static_cast<int>(s_hi)));
                const float sumf_m = sycl::fma(sx0, static_cast<float>(m_lo), sx1 * static_cast<float>(m_hi));
                acc[k] = sycl::fma(static_cast<float>(dm.x()), sumf_d, sycl::fma(-static_cast<float>(dm.y()), sumf_m, acc[k]));
            }
        }

#pragma unroll
        for (int k = 0; k < RPerSg; ++k) {
            if (valid[k]) {
                const float tot = mg_reduce16(sg, acc[k]);
                if (lane == 0u) {
                    const uint32_t rr = r0 + static_cast<uint32_t>(k);
                    Y[rr] = accumulate ? (Y[rr] + tot) : tot;
                }
            }
        }
    }
};

/// 128B-Coalesced Zero-Spill SLM Multi-Column Direct Q4_K dp4a GEMM (T = 2..8, single GDDR6 weight pass!):
///   * Uses pure scalar accumulators `a0..a7` (ZERO dynamic array indexing -> ZERO GRF register spills!).
///   * Cooperatively stages each K-block's Q8_1 activations (`active_t * 288 B <= 2.25 KiB`) into
///     bank-conflict-free SLM once per work-group (16x global X_q81 traffic reduction for WgSize=256).
///   * Preserves the EXACT 16-lane partition and FMA order of Q4kGemvCoalescedDp4aKernel (0-ULP bit-identical to M=1).
///   * Supports optional dual-matrix pair fusion (W2/Y2) and dynamic device `*d_active_m` masking
///     for single fixed M=8 SYCL Command Graph reuse across Gear 1 (K=4, active=5) and Gear 2 (K=7, active=8).
template <int MaxT, int WgSize>
struct Q4kGemmMultiColDp4aKernel {
    const uint8_t* W1;     // [N, (K/256)*144]
    const uint8_t* W2;     // optional second matrix [N, (K/256)*144]
    const MgQ81Block* Xq;  // [T, K/32]
    float* Y1;             // [T, N]
    float* Y2;             // optional [T, N]
    const uint32_t* d_active_m; // optional device active token count (<= T <= MaxT)
    uint32_t T;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;
    sycl::local_accessor<int, 1> smem_qs;         // [MaxT * 64] (<= 2048 B)
    sycl::local_accessor<sycl::half2, 1> smem_ds; // [MaxT * 8]  (<= 256 B)

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t active_t = (d_active_m != nullptr)
            ? ((*d_active_m < T) ? *d_active_m : T)
            : T;
        if (active_t == 0u) return;

        auto sg = it.get_sub_group();
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t sg_global = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        const bool second = (W2 != nullptr) && (sg_global >= N);
        const uint32_t rr = second ? (sg_global - N) : sg_global;
        const bool row_valid = (rr < N);

        const uint8_t* W = second ? W2 : W1;
        float* Y = second ? Y2 : Y1;

        const uint32_t g = lane >> 2;         // 0..3
        const uint32_t sub = lane & 3u;       // 0..3
        const uint32_t bq8 = 2u * g;          // 0, 2, 4, 6
        const uint32_t qidx = 2u * sub;       // 0, 2, 4, 6

        const uint32_t nb = K >> 8;
        const uint32_t q8_stride = K >> 5;    // K / 32 = nb * 8
        const size_t row_bytes = static_cast<size_t>(nb) * 144u;
        const uint8_t* bp = row_valid ? (W + static_cast<size_t>(rr) * row_bytes) : W;

        // Pure scalar register accumulators: impossible for compiler to spill to private scratch memory
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        const uint32_t total_qs = active_t * 64u;
        const uint32_t total_ds = active_t * 8u;

        for (uint32_t b = 0u; b < nb; ++b) {
            const size_t b_q8 = static_cast<size_t>(b) * 8u;

            // Cooperative SLM load of active_t x 8 MgQ81Blocks (division-free, coalesced)
            for (uint32_t i = lid; i < total_qs; i += static_cast<uint32_t>(WgSize)) {
                const uint32_t t_ld = i >> 6;
                const uint32_t b8 = (i >> 3) & 7u;
                const uint32_t w8 = i & 7u;
                const MgQ81Block* xb = Xq + static_cast<size_t>(t_ld) * q8_stride + b_q8 + b8;
                smem_qs[i] = reinterpret_cast<const int*>(xb->qs)[w8];
            }
            for (uint32_t i = lid; i < total_ds; i += static_cast<uint32_t>(WgSize)) {
                const uint32_t t_ld = i >> 3;
                const uint32_t b8 = i & 7u;
                smem_ds[i] = Xq[static_cast<size_t>(t_ld) * q8_stride + b_q8 + b8].ds;
            }
            it.barrier(sycl::access::fence_space::local_space);

            if (row_valid) {
                // Single GDDR6 pass: fetch 16B header + 128B payload ONCE for all active_t columns
                const uint32_t hdr_lane = (lane < 4u) ? reinterpret_cast<const uint32_t*>(bp)[lane] : 0u;
                const sycl::uint2 qs_lane = reinterpret_cast<const sycl::uint2*>(bp + 16u)[lane];
                bp += 144u;

                const uint32_t h0 = sycl::select_from_group(sg, hdr_lane, 0u);
                const uint32_t h1 = sycl::select_from_group(sg, hdr_lane, 1u);
                const uint32_t h2 = sycl::select_from_group(sg, hdr_lane, 2u);
                const uint32_t h3 = sycl::select_from_group(sg, hdr_lane, 3u);
                const sycl::half2 dm = sycl::bit_cast<sycl::half2>(h0);
                const float dm_x = static_cast<float>(dm.x());
                const float dm_y = static_cast<float>(dm.y());
                uint32_t s_lo, m_lo, s_hi, m_hi;
                dev_scale_min_k4_from_u32(g, h1, h2, h3, s_lo, m_lo, s_hi, m_hi);
                const int is_lo = static_cast<int>(s_lo);
                const int is_hi = static_cast<int>(s_hi);
                const float fm_lo = static_cast<float>(m_lo);
                const float fm_hi = static_cast<float>(m_hi);

                const uint32_t ql0 = qs_lane.x();
                const uint32_t ql1 = qs_lane.y();
                const int v00 = static_cast<int>(ql0 & 0x0F0F0F0Fu);
                const int v10 = static_cast<int>(ql1 & 0x0F0F0F0Fu);
                const int v01 = static_cast<int>((ql0 >> 4) & 0x0F0F0F0Fu);
                const int v11 = static_cast<int>((ql1 >> 4) & 0x0F0F0F0Fu);

                auto step_col = [&](uint32_t tidx, float& acc_v) {
                    const uint32_t qb_off = (tidx * 8u + bq8) * 8u;
                    const int u0 = smem_qs[qb_off + qidx];
                    const int u1 = smem_qs[qb_off + qidx + 1u];
                    const int u2 = smem_qs[qb_off + 8u + qidx];
                    const int u3 = smem_qs[qb_off + 8u + qidx + 1u];
                    const sycl::half2 ds0 = smem_ds[tidx * 8u + bq8];
                    const sycl::half2 ds1 = smem_ds[tidx * 8u + bq8 + 1u];
                    const float dx0 = static_cast<float>(ds0.x());
                    const float dx1 = static_cast<float>(ds1.x());
                    const float sx0 = (sub == 0u) ? static_cast<float>(ds0.y()) : 0.0f;
                    const float sx1 = (sub == 0u) ? static_cast<float>(ds1.y()) : 0.0f;
                    const int dot1a = mg_dot4x8(v10, u1, mg_dot4x8(v00, u0, 0));
                    const int dot1b = mg_dot4x8(v11, u3, mg_dot4x8(v01, u2, 0));
                    const float sumf_d = sycl::fma(dx0, static_cast<float>(dot1a * is_lo),
                                                   dx1 * static_cast<float>(dot1b * is_hi));
                    const float sumf_m = sycl::fma(sx0, fm_lo, sx1 * fm_hi);
                    acc_v = sycl::fma(dm_x, sumf_d, sycl::fma(-dm_y, sumf_m, acc_v));
                };

                if (0u < active_t) step_col(0u, a0);
                if (1u < active_t) step_col(1u, a1);
                if (2u < active_t) step_col(2u, a2);
                if (3u < active_t) step_col(3u, a3);
                if constexpr (MaxT > 4) {
                    if (4u < active_t) step_col(4u, a4);
                    if (5u < active_t) step_col(5u, a5);
                    if (6u < active_t) step_col(6u, a6);
                    if (7u < active_t) step_col(7u, a7);
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        if (row_valid) {
            auto store_col = [&](uint32_t tidx, float av) {
                const float tot = mg_reduce16(sg, av);
                if (lane == 0u) {
                    float& dst = Y[static_cast<size_t>(tidx) * N + rr];
                    dst = accumulate ? (dst + tot) : tot;
                }
            };
            if (0u < active_t) store_col(0u, a0);
            if (1u < active_t) store_col(1u, a1);
            if (2u < active_t) store_col(2u, a2);
            if (3u < active_t) store_col(3u, a3);
            if constexpr (MaxT > 4) {
                if (4u < active_t) store_col(4u, a4);
                if (5u < active_t) store_col(5u, a5);
                if (6u < active_t) store_col(6u, a6);
                if (7u < active_t) store_col(7u, a7);
            }
        }
    }
};

/// Fast Zero-Spill Multi-Column BF16 GEMM (T = 1..8, single coalesced uint4 weight pass, pure scalar a0..a7):
/// Used for DFlash-2 BF16 conv_proj [1664, 6656] and selector_hidden [256, 6656].
template <int MaxT>
struct Bf16GemmMultiColKernel {
    const uint16_t* W; // [N, K] BF16
    const float* X;    // [T, K] FP32
    float* Y;          // [T, N] FP32
    uint32_t T;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t r = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (r >= N) return;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        const uint16_t* wr = W + static_cast<size_t>(r) * K;
        if ((K & 127u) == 0u) {
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                const uint32_t kl = k0 + lane * 8u;
                const sycl::uint4 wraw = *reinterpret_cast<const sycl::uint4*>(wr + kl);
                const float w0 = dev_bf16_to_f32(static_cast<uint16_t>(wraw.x() & 0xFFFFu));
                const float w1 = dev_bf16_to_f32(static_cast<uint16_t>(wraw.x() >> 16));
                const float w2 = dev_bf16_to_f32(static_cast<uint16_t>(wraw.y() & 0xFFFFu));
                const float w3 = dev_bf16_to_f32(static_cast<uint16_t>(wraw.y() >> 16));
                const float w4 = dev_bf16_to_f32(static_cast<uint16_t>(wraw.z() & 0xFFFFu));
                const float w5 = dev_bf16_to_f32(static_cast<uint16_t>(wraw.z() >> 16));
                const float w6 = dev_bf16_to_f32(static_cast<uint16_t>(wraw.w() & 0xFFFFu));
                const float w7 = dev_bf16_to_f32(static_cast<uint16_t>(wraw.w() >> 16));
                auto bf_col = [&](uint32_t tidx, float& av) {
                    const float* xt = X + static_cast<size_t>(tidx) * K + kl;
                    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xt);
                    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xt + 4u);
                    av = sycl::fma(w0, x0.x(), av);
                    av = sycl::fma(w1, x0.y(), av);
                    av = sycl::fma(w2, x0.z(), av);
                    av = sycl::fma(w3, x0.w(), av);
                    av = sycl::fma(w4, x1.x(), av);
                    av = sycl::fma(w5, x1.y(), av);
                    av = sycl::fma(w6, x1.z(), av);
                    av = sycl::fma(w7, x1.w(), av);
                };
                if (0u < T) bf_col(0u, a0);
                if (1u < T) bf_col(1u, a1);
                if (2u < T) bf_col(2u, a2);
                if (3u < T) bf_col(3u, a3);
                if constexpr (MaxT > 4) {
                    if (4u < T) bf_col(4u, a4);
                    if (5u < T) bf_col(5u, a5);
                    if (6u < T) bf_col(6u, a6);
                    if (7u < T) bf_col(7u, a7);
                }
            }
        } else {
            for (uint32_t k = lane; k < K; k += 16u) {
                const float wv = dev_bf16_to_f32(wr[k]);
                if (0u < T) a0 = sycl::fma(wv, X[static_cast<size_t>(0u) * K + k], a0);
                if (1u < T) a1 = sycl::fma(wv, X[static_cast<size_t>(1u) * K + k], a1);
                if (2u < T) a2 = sycl::fma(wv, X[static_cast<size_t>(2u) * K + k], a2);
                if (3u < T) a3 = sycl::fma(wv, X[static_cast<size_t>(3u) * K + k], a3);
                if constexpr (MaxT > 4) {
                    if (4u < T) a4 = sycl::fma(wv, X[static_cast<size_t>(4u) * K + k], a4);
                    if (5u < T) a5 = sycl::fma(wv, X[static_cast<size_t>(5u) * K + k], a5);
                    if (6u < T) a6 = sycl::fma(wv, X[static_cast<size_t>(6u) * K + k], a6);
                    if (7u < T) a7 = sycl::fma(wv, X[static_cast<size_t>(7u) * K + k], a7);
                }
            }
        }

        auto store_bf = [&](uint32_t tidx, float av) {
            const float tot = mg_reduce16(sg, av);
            if (lane == 0u) {
                float& dst = Y[static_cast<size_t>(tidx) * N + r];
                dst = accumulate ? (dst + tot) : tot;
            }
        };
        if (0u < T) store_bf(0u, a0);
        if (1u < T) store_bf(1u, a1);
        if (2u < T) store_bf(2u, a2);
        if (3u < T) store_bf(3u, a3);
        if constexpr (MaxT > 4) {
            if (4u < T) store_bf(4u, a4);
            if (5u < T) store_bf(5u, a5);
            if (6u < T) store_bf(6u, a6);
            if (7u < T) store_bf(7u, a7);
        }
    }
};

/// 128B-Coalesced Q4_K Decode GEMV (exact FP32 activation, zero Q8_1 quantization error, 0-gap uint2 weight loads + header broadcast):
template <int RPerSg>
struct Q4kGemvCoalescedFp32Kernel {
    const uint8_t* W1;
    const uint8_t* W2;
    const float* X;
    float* Y1;
    float* Y2;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t sg_global = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        const uint32_t sg_per_mat = (N + static_cast<uint32_t>(RPerSg) - 1u) / static_cast<uint32_t>(RPerSg);
        const bool second = (W2 != nullptr) && (sg_global >= sg_per_mat);
        const uint32_t sg_local = second ? (sg_global - sg_per_mat) : sg_global;
        const uint32_t r0 = sg_local * static_cast<uint32_t>(RPerSg);
        if (r0 >= N) return;

        const uint8_t* W = second ? W2 : W1;
        float* Y = second ? Y2 : Y1;

        const uint32_t g = lane >> 2;
        const uint32_t sub = lane & 3u;
        const uint32_t x_off = g * 64u + sub * 8u;

        const uint32_t nb = K >> 8;
        const size_t row_bytes = static_cast<size_t>(nb) * 144u;

        const uint8_t* bp[RPerSg];
        bool valid[RPerSg];
        float acc[RPerSg];
#pragma unroll
        for (int k = 0; k < RPerSg; ++k) {
            valid[k] = (r0 + static_cast<uint32_t>(k) < N);
            bp[k] = valid[k] ? (W + static_cast<size_t>(r0 + static_cast<uint32_t>(k)) * row_bytes) : W;
            acc[k] = 0.0f;
        }

        const float* xp = X + x_off;
        for (uint32_t b = 0u; b < nb; ++b) {
            uint32_t hdr_lane[RPerSg];
            sycl::uint2 qs_lane[RPerSg];
#pragma unroll
            for (int k = 0; k < RPerSg; ++k) {
                const uint8_t* blk = bp[k];
                hdr_lane[k] = (lane < 4u) ? reinterpret_cast<const uint32_t*>(blk)[lane] : 0u;
                qs_lane[k]  = reinterpret_cast<const sycl::uint2*>(blk + 16u)[lane];
                bp[k] += 144u;
            }

            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0u);
            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4u);
            const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xp + 32u);
            const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xp + 36u);
            xp += 256u;

            const float sum_x_lo = (x0.x() + x0.y()) + (x0.z() + x0.w()) + (x1.x() + x1.y()) + (x1.z() + x1.w());
            const float sum_x_hi = (x2.x() + x2.y()) + (x2.z() + x2.w()) + (x3.x() + x3.y()) + (x3.z() + x3.w());

#pragma unroll
            for (int k = 0; k < RPerSg; ++k) {
                const uint32_t h0 = sycl::select_from_group(sg, hdr_lane[k], 0u);
                const uint32_t h1 = sycl::select_from_group(sg, hdr_lane[k], 1u);
                const uint32_t h2 = sycl::select_from_group(sg, hdr_lane[k], 2u);
                const uint32_t h3 = sycl::select_from_group(sg, hdr_lane[k], 3u);
                const sycl::half2 dm = sycl::bit_cast<sycl::half2>(h0);
                const float d = static_cast<float>(dm.x());
                const float dmin = static_cast<float>(dm.y());
                uint32_t s_lo, m_lo, s_hi, m_hi;
                dev_scale_min_k4_from_u32(g, h1, h2, h3, s_lo, m_lo, s_hi, m_hi);

                const uint32_t u0 = qs_lane[k].x();
                const uint32_t u1 = qs_lane[k].y();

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

                acc[k] = sycl::fma(d * static_cast<float>(s_lo), dot_lo, sycl::fma(-(dmin * static_cast<float>(m_lo)), sum_x_lo, acc[k]));
                acc[k] = sycl::fma(d * static_cast<float>(s_hi), dot_hi, sycl::fma(-(dmin * static_cast<float>(m_hi)), sum_x_hi, acc[k]));
            }
        }

#pragma unroll
        for (int k = 0; k < RPerSg; ++k) {
            if (valid[k]) {
                const float tot = mg_reduce16(sg, acc[k]);
                if (lane == 0u) {
                    const uint32_t rr = r0 + static_cast<uint32_t>(k);
                    Y[rr] = accumulate ? (Y[rr] + tot) : tot;
                }
            }
        }
    }
};

/// High-bandwidth Q4_K Decode GEMV (Xe2 B70, RPerSg rows/subgroup, hardware dp4a, zero dot2a/dot2b via precomputed ds.y):
/// Supports optional dual-matrix pair fusion (W2/Y2 of identical [N, K] shape) to halve launches & double L1 X_q81 reuse.
template <int RPerSg>
struct Q4kGemvT1Dp4aOptKernel {
    const uint8_t* W1;     // [N, (K/256)*144]
    const uint8_t* W2;     // optional second matrix [N, (K/256)*144]
    const MgQ81Block* Xq;  // [K/32]
    float* Y1;             // [N]
    float* Y2;             // optional [N]
    uint32_t N;
    uint32_t K;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t sg_global = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        const uint32_t sg_per_mat = (N + static_cast<uint32_t>(RPerSg) - 1u) / static_cast<uint32_t>(RPerSg);
        const bool second = (W2 != nullptr) && (sg_global >= sg_per_mat);
        const uint32_t sg_local = second ? (sg_global - sg_per_mat) : sg_global;
        const uint32_t r0 = sg_local * static_cast<uint32_t>(RPerSg);
        if (r0 >= N) return;

        const uint8_t* W = second ? W2 : W1;
        float* Y = second ? Y2 : Y1;

        const uint32_t g = lane >> 2;         // 0..3
        const uint32_t sub = lane & 3u;       // 0..3
        const uint32_t bq8 = 2u * g;
        const uint32_t q_off = 16u + g * 32u + sub * 4u;

        const uint32_t nb = K >> 8;
        const size_t row_bytes = static_cast<size_t>(nb) * 144u;

        const uint8_t* bp[RPerSg];
        bool valid[RPerSg];
        float acc[RPerSg];
#pragma unroll
        for (int k = 0; k < RPerSg; ++k) {
            valid[k] = (r0 + static_cast<uint32_t>(k) < N);
            bp[k] = valid[k] ? (W + static_cast<size_t>(r0 + static_cast<uint32_t>(k)) * row_bytes) : W;
            acc[k] = 0.0f;
        }

        const MgQ81Block* xp = Xq;
        for (uint32_t b = 0u; b < nb; ++b) {
            const MgQ81Block* xa = xp + bq8;
            const MgQ81Block* xb = xa + 1;
            const auto* qa = reinterpret_cast<const int*>(xa->qs);
            const auto* qb = reinterpret_cast<const int*>(xb->qs);
            const int u0 = qa[sub], u1 = qa[sub + 4u];
            const int u2 = qb[sub], u3 = qb[sub + 4u];
            const float dx0 = static_cast<float>(xa->ds.x());
            const float dx1 = static_cast<float>(xb->ds.x());
            const float sx0 = (sub == 0u) ? static_cast<float>(xa->ds.y()) : 0.0f;
            const float sx1 = (sub == 0u) ? static_cast<float>(xb->ds.y()) : 0.0f;

#pragma unroll
            for (int k = 0; k < RPerSg; ++k) {
                if (!valid[k]) continue;
                const uint8_t* blk = bp[k];
                const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(blk + q_off);
                const uint32_t ql4 = *reinterpret_cast<const uint32_t*>(blk + q_off + 16u);
                const sycl::half2 dm = *reinterpret_cast<const sycl::half2*>(blk);
                uint32_t s_lo, m_lo, s_hi, m_hi;
                dev_scale_min_k4_pair(static_cast<int>(g), blk + 4u, s_lo, m_lo, s_hi, m_hi);

                const int v00 = static_cast<int>(ql0 & 0x0F0F0F0Fu);
                const int v10 = static_cast<int>(ql4 & 0x0F0F0F0Fu);
                const int v01 = static_cast<int>((ql0 >> 4) & 0x0F0F0F0Fu);
                const int v11 = static_cast<int>((ql4 >> 4) & 0x0F0F0F0Fu);

                const int dot1a = mg_dot4x8(v10, u1, mg_dot4x8(v00, u0, 0));
                const int dot1b = mg_dot4x8(v11, u3, mg_dot4x8(v01, u2, 0));

                const float sumf_d = sycl::fma(dx0, static_cast<float>(dot1a * static_cast<int>(s_lo)),
                                               dx1 * static_cast<float>(dot1b * static_cast<int>(s_hi)));
                const float sumf_m = sycl::fma(sx0, static_cast<float>(m_lo), sx1 * static_cast<float>(m_hi));
                acc[k] = sycl::fma(static_cast<float>(dm.x()), sumf_d, sycl::fma(-static_cast<float>(dm.y()), sumf_m, acc[k]));
                bp[k] += 144u;
            }
            xp += 8u;
        }

#pragma unroll
        for (int k = 0; k < RPerSg; ++k) {
            if (valid[k]) {
                const float tot = mg_reduce16(sg, acc[k]);
                if (lane == 0u) {
                    const uint32_t rr = r0 + static_cast<uint32_t>(k);
                    Y[rr] = accumulate ? (Y[rr] + tot) : tot;
                }
            }
        }
    }
};

/// Split-K Q4_K Decode GEMV (P subgroups cooperate on each output row via 1 local_space barrier):
/// Saturates all 32 Xe2 cores on tall/narrow matrices (wk/wv 256x6656, ffn_down 6656x19968, wo 6656x4096).
template <int P>
struct Q4kGemvT1Dp4aSplitKernel {
    static constexpr uint32_t kRowsWg = (P == 2) ? 2u : 1u;
    static constexpr uint32_t kWg = kRowsWg * static_cast<uint32_t>(P) * 16u;

    const uint8_t* W1;
    const uint8_t* W2;
    const MgQ81Block* Xq;
    float* Y1;
    float* Y2;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;
    sycl::local_accessor<float, 1> slm; // [kRowsWg * P]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t sgid = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t pr = sgid / static_cast<uint32_t>(P);
        const uint32_t part = sgid % static_cast<uint32_t>(P);
        const uint32_t rows_all = (W2 != nullptr) ? (2u * N) : N;
        uint32_t row = static_cast<uint32_t>(it.get_group(0)) * kRowsWg + pr;
        const bool act = (row < rows_all);

        const uint8_t* W = W1;
        float* Y = Y1;
        if (act && row >= N) {
            row -= N;
            W = W2;
            Y = Y2;
        }

        float acc = 0.0f;
        if (act) {
            const uint32_t g = lane >> 2;
            const uint32_t sub = lane & 3u;
            const uint32_t bq8 = 2u * g;
            const uint32_t q_off = 16u + g * 32u + sub * 4u;
            const uint32_t nb = K >> 8;
            const uint8_t* blk = W + (static_cast<size_t>(row) * static_cast<size_t>(nb) + part) * 144u;
            const MgQ81Block* xp = Xq + static_cast<size_t>(part) * 8u;

            for (uint32_t b = part; b < nb; b += static_cast<uint32_t>(P)) {
                const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(blk + q_off);
                const uint32_t ql4 = *reinterpret_cast<const uint32_t*>(blk + q_off + 16u);
                const sycl::half2 dm = *reinterpret_cast<const sycl::half2*>(blk);
                uint32_t s_lo, m_lo, s_hi, m_hi;
                dev_scale_min_k4_pair(static_cast<int>(g), blk + 4u, s_lo, m_lo, s_hi, m_hi);

                const int v00 = static_cast<int>(ql0 & 0x0F0F0F0Fu);
                const int v10 = static_cast<int>(ql4 & 0x0F0F0F0Fu);
                const int v01 = static_cast<int>((ql0 >> 4) & 0x0F0F0F0Fu);
                const int v11 = static_cast<int>((ql4 >> 4) & 0x0F0F0F0Fu);

                const MgQ81Block* xa = xp + bq8;
                const MgQ81Block* xb = xa + 1;
                const auto* qa = reinterpret_cast<const int*>(xa->qs);
                const auto* qb = reinterpret_cast<const int*>(xb->qs);
                const int u0 = qa[sub], u1 = qa[sub + 4u];
                const int u2 = qb[sub], u3 = qb[sub + 4u];

                const float dx0 = static_cast<float>(xa->ds.x());
                const float dx1 = static_cast<float>(xb->ds.x());
                const float sx0 = (sub == 0u) ? static_cast<float>(xa->ds.y()) : 0.0f;
                const float sx1 = (sub == 0u) ? static_cast<float>(xb->ds.y()) : 0.0f;

                const int dot1a = mg_dot4x8(v10, u1, mg_dot4x8(v00, u0, 0));
                const int dot1b = mg_dot4x8(v11, u3, mg_dot4x8(v01, u2, 0));

                const float sumf_d = sycl::fma(dx0, static_cast<float>(dot1a * static_cast<int>(s_lo)),
                                               dx1 * static_cast<float>(dot1b * static_cast<int>(s_hi)));
                const float sumf_m = sycl::fma(sx0, static_cast<float>(m_lo), sx1 * static_cast<float>(m_hi));
                acc = sycl::fma(static_cast<float>(dm.x()), sumf_d, sycl::fma(-static_cast<float>(dm.y()), sumf_m, acc));

                blk += static_cast<size_t>(P) * 144u;
                xp += static_cast<size_t>(P) * 8u;
            }
        }

        const float part_sum = mg_reduce16(sg, acc);
        if (lane == 0u) {
            slm[pr * static_cast<uint32_t>(P) + part] = part_sum;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (act && part == 0u && lane == 0u) {
            float tot = slm[pr * static_cast<uint32_t>(P)];
#pragma unroll
            for (int p = 1; p < P; ++p) tot += slm[pr * static_cast<uint32_t>(P) + static_cast<uint32_t>(p)];
            Y[row] = accumulate ? (Y[row] + tot) : tot;
        }
    }
};

/// Direct FP32-activation Q4_K fallback GEMV (used when no Q8_1 scratch buffer is provided, e.g. standalone calls).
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

        const uint32_t g = lane >> 2;
        const uint32_t sub = lane & 3u;
        const uint32_t q_off = 16u + g * 32u + sub * 4u;
        const uint32_t x_off = g * 64u + sub * 4u;

        const uint32_t nb = K >> 8;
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

                acc[k] = sycl::fma(d * static_cast<float>(s_lo), dot_lo, sycl::fma(-(dmin * static_cast<float>(m_lo)), sum_x_lo, acc[k]));
                acc[k] = sycl::fma(d * static_cast<float>(s_hi), dot_hi, sycl::fma(-(dmin * static_cast<float>(m_hi)), sum_x_hi, acc[k]));
            }
        }

#pragma unroll
        for (int k = 0; k < RPerSg; ++k) {
            if (valid[k]) {
                const float tot = mg_reduce16(sg, acc[k]);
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
// 3. Zero-SLM 2D Block-Load Xe2 XMX DPAS BF16->FP32 Prefill GEMM
//    Y[T, N] = X_bf16[T, K] @ W_bf16[N, K]^T  (matches B70 native 100+ TFLOPS path)
// ============================================================================

struct MgConvertXToBf16Kernel {
    const float* X;
    uint16_t* dst;
    size_t total;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        dst[i] = dev_f32_to_bf16_bits(X[i]);
    }
};

template <int WM, int WN, bool ACC>
struct MgXmxBf16DirectGemmKernel {
    static constexpr int TM = 8, TN = 16, TK = 16;
    static constexpr int SGM = (WM == 128) ? 4 : 2;
    static constexpr int SGN = 4;
    static constexpr int MS = TM * SGM;          // 32 or 16
    static constexpr int NS = TN * SGN;          // 64
    static constexpr int NSG_M = WM / MS;        // 4
    static constexpr int NSG_N = WN / NS;        // 2
    static constexpr uint32_t NSG = static_cast<uint32_t>(NSG_M * NSG_N); // 8
    static constexpr uint32_t WG = NSG * 16u;                             // 128
    static constexpr int KC = 32;
    static constexpr int GM = 2;

    using bf16_t = sycl::ext::oneapi::bfloat16;

    const bf16_t* X_bf16; // [T, K] row-major
    const bf16_t* W_bf16; // [N, K] row-major (loaded directly as [K, N] col-major!)
    float* Y;             // [T, N] row-major
    int64_t T, N, K, nM, nN;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <bool CHECKED>
    void run_tile(sycl::sub_group sg, int sgid, int64_t wm0, int64_t wn0) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) sg; (void) sgid; (void) wm0; (void) wn0;
#else
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        namespace ix = sycl::ext::intel::experimental::matrix;

        const int64_t m0 = wm0 + static_cast<int64_t>(sgid / NSG_N) * MS;
        const int64_t n0 = wn0 + static_cast<int64_t>(sgid % NSG_N) * NS;

        int64_t bn[SGN];
        for (int j = 0; j < SGN; ++j) {
            bn[j] = CHECKED ? sycl::min(n0 + static_cast<int64_t>(j) * TN, N - TN)
                            : (n0 + static_cast<int64_t>(j) * TN);
        }

        const auto gx = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(const_cast<bf16_t*>(X_bf16));
        const auto gw = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(const_cast<bf16_t*>(W_bf16));
        const auto gy = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(Y);

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c[SGM][SGN];
        for (int i = 0; i < SGM; ++i) {
            for (int j = 0; j < SGN; ++j) {
                if constexpr (!ACC) {
                    mx::joint_matrix_fill(sg, c[i][j], 0.0f);
                } else if constexpr (CHECKED) {
                    ix::joint_matrix_load_checked(sg, c[i][j], gy, N, mx::layout::row_major, T, N,
                                                  m0 + static_cast<int64_t>(i) * TM,
                                                  n0 + static_cast<int64_t>(j) * TN);
                } else {
                    mx::joint_matrix_load(sg, c[i][j],
                                          gy + (m0 + static_cast<int64_t>(i) * TM) * N + n0 + static_cast<int64_t>(j) * TN,
                                          N, mx::layout::row_major);
                }
            }
        }

        // Software-pipelined PIPE=2 K-loop (zero SLM, zero barriers, direct hardware 2D block loads)
        for (int64_t k0 = 0; k0 < K; k0 += KC) {
            mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, TM, TK, mx::layout::row_major> a0[SGM], a1[SGM];
            mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, mx::layout::col_major> b[SGN];
            for (int i = 0; i < SGM; ++i) {
                const int64_t r = m0 + static_cast<int64_t>(i) * TM;
                if constexpr (CHECKED) ix::joint_matrix_load_checked(sg, a0[i], gx, K, T, K, r, k0);
                else mx::joint_matrix_load(sg, a0[i], gx + r * K + k0, K);
            }
            for (int j = 0; j < SGN; ++j) {
                mx::joint_matrix_load(sg, b[j], gw + bn[j] * K + k0, K);
            }
            for (int i = 0; i < SGM; ++i) {
                const int64_t r = m0 + static_cast<int64_t>(i) * TM;
                if constexpr (CHECKED) ix::joint_matrix_load_checked(sg, a1[i], gx, K, T, K, r, k0 + TK);
                else mx::joint_matrix_load(sg, a1[i], gx + r * K + k0 + TK, K);
            }
            for (int i = 0; i < SGM; ++i)
                for (int j = 0; j < SGN; ++j)
                    mx::joint_matrix_mad(sg, c[i][j], a0[i], b[j], c[i][j]);
            for (int j = 0; j < SGN; ++j) {
                mx::joint_matrix_load(sg, b[j], gw + bn[j] * K + k0 + TK, K);
            }
            for (int i = 0; i < SGM; ++i)
                for (int j = 0; j < SGN; ++j)
                    mx::joint_matrix_mad(sg, c[i][j], a1[i], b[j], c[i][j]);
        }

        for (int i = 0; i < SGM; ++i) {
            for (int j = 0; j < SGN; ++j) {
                if constexpr (CHECKED) {
                    ix::joint_matrix_store_checked(sg, c[i][j], gy, N, mx::layout::row_major, T, N,
                                                   m0 + static_cast<int64_t>(i) * TM,
                                                   n0 + static_cast<int64_t>(j) * TN);
                } else {
                    mx::joint_matrix_store(sg, c[i][j],
                                           gy + (m0 + static_cast<int64_t>(i) * TM) * N + n0 + static_cast<int64_t>(j) * TN,
                                           N, mx::layout::row_major);
                }
            }
        }
#endif
    }

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto sg = it.get_sub_group();
        const int64_t g = static_cast<int64_t>(it.get_group(0));
        const int64_t strip = g / (GM * nN);
        const int64_t r = g % (GM * nN);
        const int64_t gmm = (GM < (nM - strip * GM)) ? GM : (nM - strip * GM);
        const int64_t tm = strip * GM + (r % gmm);
        const int64_t tn = r / gmm;
        const int64_t wm0 = tm * WM;
        const int64_t wn0 = tn * WN;
        if (wm0 + WM <= T && wn0 + WN <= N) {
            run_tile<false>(sg, static_cast<int>(sg.get_group_linear_id()), wm0, wn0);
        } else {
            run_tile<true>(sg, static_cast<int>(sg.get_group_linear_id()), wm0, wn0);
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

/// Quantize FP32 activation vector X[K] into MgQ81Block[K/32] for hardware dp4a Q4_K GEMV.
inline void launch_mg_quantize_q81(sycl::queue& q, const float* X, detail_mg_q::MgQ81Block* dst, uint32_t K) {
    constexpr size_t wg = 256u;
    const uint32_t nb = K >> 5;
    const size_t gs = ((static_cast<size_t>(nb) * 16u + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mg_q::MgQuantizeF32ToQ81Kernel{X, dst, nb});
    });
}

/// Batch quantize FP32 activations X[T, K] into MgQ81Block[T, K/32] (Graph-capture & d_active_m safe).
inline void launch_mg_quantize_q81_batch(sycl::queue& q, const float* X, detail_mg_q::MgQ81Block* dst,
                                         uint32_t T, uint32_t K, const uint32_t* d_active_m = nullptr) {
    if (T == 0u || K == 0u) return;
    if (T == 1u && d_active_m == nullptr) {
        launch_mg_quantize_q81(q, X, dst, K);
        return;
    }
    constexpr size_t wg = 256u;
    const uint32_t nb_per_tok = K >> 5;
    const size_t total_blk = static_cast<size_t>(T) * nb_per_tok;
    const size_t gs = ((total_blk * 16u + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_mg_q::MgQuantizeF32ToQ81BatchKernel{X, dst, d_active_m, T, nb_per_tok});
    });
}

namespace detail_mg_q {

/// Xe2 Hardware XMX INT8 DPAS (8x16x32 sint8 x uint8 -> sint32) Direct Quantized Q4_K Multi-Column GEMM:
///   * ZERO global BF16 weight expansion (reads 144B Q4_K blocks ONCE directly from GDDR6 via 128B coalesced uint2 loads).
///   * Unpacks 4-bit nibbles -> uint8_t in subgroup-private SLM [8 sub-blocks, 16 rows, 32 cols] (4 KiB/sg),
///     and stages shared Q8_1 activations into WG SLM [8 sub-blocks, 8 tokens, 32 cols] (2 KiB/WG).
///   * Executes 8 hardware XMX INT8 DPAS instructions (joint_matrix_mad 8x16x32 = 4,096 MACs/instruction!) per Q4_K block.
///   * Exact integer dot product identical to dp4a; eliminates XVE instruction-issue bottleneck at M=2..8!
///   * Supports optional dual-matrix pair fusion (W2/Y2) and dynamic device `*d_active_m` masking.
struct Q4kGemmMultiColXmxInt8Kernel {
    static constexpr uint32_t kNSg = 4u;
    static constexpr uint32_t kWg  = kNSg * 16u; // 64 threads = 64 output rows / WG
    static constexpr uint32_t kTM  = 8u;
    static constexpr uint32_t kTN  = 16u;
    static constexpr uint32_t kTK  = 32u;

    const uint8_t* W1;          // [N, (K/256)*144]
    const uint8_t* W2;          // optional second matrix [N, (K/256)*144]
    const MgQ81Block* Xq;       // [T, K/32]
    float* Y1;                  // [T, N]
    float* Y2;                  // optional [T, N]
    const uint32_t* d_active_m; // optional device active token count (<= T <= 8)
    uint32_t T;
    uint32_t N;
    uint32_t K;
    int32_t accumulate;
    sycl::local_accessor<int8_t, 1> smem_a;   // [8 * 8 * 32] = 2048 B  ([sb][t][k])
    sycl::local_accessor<float, 1> smem_dx;   // [8 * 8]      = 256 B   ([sb][t])
    sycl::local_accessor<float, 1> smem_sx;   // [8 * 8]      = 256 B   ([sb][t])
    sycl::local_accessor<uint8_t, 1> smem_b;  // [kNSg * 8 * 16 * 32] = 16384 B ([sg][sb][r][k])
    sycl::local_accessor<uint32_t, 1> smem_h; // [kNSg * 16 * 4] = 1024 B ([sg][r][4 u32 hdr])
    sycl::local_accessor<int32_t, 1> smem_c;  // [kNSg * 8 * 16] = 2048 B ([sg][t][r])

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        const uint32_t active_t = (d_active_m != nullptr)
            ? ((*d_active_m < T) ? *d_active_m : T)
            : T;
        if (active_t == 0u) return;

        auto sg = it.get_sub_group();
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());

        const uint32_t sg_per_mat = (N + kTN - 1u) / kTN;
        const uint32_t sg_global = static_cast<uint32_t>(it.get_group(0)) * kNSg + sg_id;
        const bool second = (W2 != nullptr) && (sg_global >= sg_per_mat);
        const uint32_t sg_local = second ? (sg_global - sg_per_mat) : sg_global;
        const uint32_t r0 = sg_local * kTN;
        const bool sg_active = (r0 < N);
        const uint32_t my_row = r0 + lane;
        const bool row_valid = (my_row < N);

        const uint8_t* W = second ? W2 : W1;
        float* Y = second ? Y2 : Y1;

        const uint32_t nb = K >> 8;
        const uint32_t q8_stride = K >> 5;
        const size_t row_bytes = static_cast<size_t>(nb) * 144u;

        // Pre-compute byte-unpack coordinates for 16 lanes x 8 bytes = 128B qs per Q4_K block
        const uint32_t g_lane = lane >> 2;          // 0..3
        const uint32_t off_lane = (lane & 3u) << 3; // 0, 8, 16, 24

        auto smem_a_ptr = smem_a.template get_multi_ptr<sycl::access::decorated::no>();
        auto smem_b_ptr = smem_b.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * 4096u;
        auto smem_c_ptr = smem_c.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * 128u;
        uint8_t* sb_raw = &smem_b[static_cast<size_t>(sg_id) * 4096u];
        uint32_t* sh_raw = &smem_h[static_cast<size_t>(sg_id) * 64u];
        const int32_t* sc_raw = &smem_c[static_cast<size_t>(sg_id) * 128u];

        // Pure scalar FP32 accumulators for this lane's output row `my_row` across 8 tokens (zero spill!)
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (uint32_t b = 0u; b < nb; ++b) {
            const size_t b_q8 = static_cast<size_t>(b) * 8u;

            // 1. Cooperatively stage active_t x 8 MgQ81Blocks into WG SLM (`smem_a[sb][t][k]`, `smem_dx/sx[sb][t]`)
            //    64 threads load 512 int32 (= 2048 B) in 8 coalesced steps -> zero division!
            for (uint32_t i = lid; i < 512u; i += kWg) {
                const uint32_t sb_i = i >> 6;        // 0..7
                const uint32_t t_i  = (i >> 3) & 7u; // 0..7
                const uint32_t w_i  = i & 7u;        // 0..7 (4 int8 each)
                int32_t v = 0;
                if (t_i < active_t) {
                    const MgQ81Block* xb = Xq + static_cast<size_t>(t_i) * q8_stride + b_q8 + sb_i;
                    v = reinterpret_cast<const int32_t*>(xb->qs)[w_i];
                }
                reinterpret_cast<int32_t*>(&smem_a[0])[i] = v;
            }
            {
                const uint32_t sb_i = lid >> 3; // 0..7
                const uint32_t t_i  = lid & 7u; // 0..7
                float dx = 0.0f, sx = 0.0f;
                if (t_i < active_t) {
                    const sycl::half2 ds = Xq[static_cast<size_t>(t_i) * q8_stride + b_q8 + sb_i].ds;
                    dx = static_cast<float>(ds.x());
                    sx = static_cast<float>(ds.y());
                }
                smem_dx[lid] = dx;
                smem_sx[lid] = sx;
            }
            it.barrier(sycl::access::fence_space::local_space);

            if (sg_active) {
                // 2. Coalesced 128B load of 16 rows x 144B Q4_K block -> unpack 4-bit nibbles into subgroup SLM `smem_b`
                const size_t b_off = static_cast<size_t>(b) * 144u;
                for (uint32_t r = 0u; r < kTN; ++r) {
                    const uint32_t rr = r0 + r;
                    const uint8_t* blk = (rr < N) ? (W + static_cast<size_t>(rr) * row_bytes + b_off) : W;
                    if (lane < 4u) {
                        sh_raw[r * 4u + lane] = (rr < N) ? reinterpret_cast<const uint32_t*>(blk)[lane] : 0u;
                    }
                    const sycl::uint2 ql = (rr < N) ? reinterpret_cast<const sycl::uint2*>(blk + 16u)[lane] : sycl::uint2(0u, 0u);
                    const uint32_t q0 = ql.x();
                    const uint32_t q1 = ql.y();
                    const uint32_t lo0 = q0 & 0x0F0F0F0Fu;
                    const uint32_t lo1 = q1 & 0x0F0F0F0Fu;
                    const uint32_t hi0 = (q0 >> 4) & 0x0F0F0F0Fu;
                    const uint32_t hi1 = (q1 >> 4) & 0x0F0F0F0Fu;
                    const size_t dst_lo = static_cast<size_t>(2u * g_lane) * 512u + static_cast<size_t>(r) * 32u + off_lane;
                    const size_t dst_hi = static_cast<size_t>(2u * g_lane + 1u) * 512u + static_cast<size_t>(r) * 32u + off_lane;
                    *reinterpret_cast<uint32_t*>(sb_raw + dst_lo)      = lo0;
                    *reinterpret_cast<uint32_t*>(sb_raw + dst_lo + 4u) = lo1;
                    *reinterpret_cast<uint32_t*>(sb_raw + dst_hi)      = hi0;
                    *reinterpret_cast<uint32_t*>(sb_raw + dst_hi + 4u) = hi1;
                }
                sycl::group_barrier(sg);

                // Each lane decodes its own output row (`r = lane`) header once for all 8 sub-blocks
                const uint32_t h0 = sh_raw[lane * 4u + 0u];
                const uint32_t h1 = sh_raw[lane * 4u + 1u];
                const uint32_t h2 = sh_raw[lane * 4u + 2u];
                const uint32_t h3 = sh_raw[lane * 4u + 3u];
                const sycl::half2 dm = sycl::bit_cast<sycl::half2>(h0);
                const float dm_x = static_cast<float>(dm.x());
                const float dm_y = static_cast<float>(dm.y());

                // 3. Execute 8 hardware XMX INT8 DPAS (8x16x32) tiles across the 8 Q4_K sub-blocks
                for (uint32_t g = 0u; g < 4u; ++g) {
                    uint32_t s_lo, m_lo, s_hi, m_hi;
                    dev_scale_min_k4_from_u32(g, h1, h2, h3, s_lo, m_lo, s_hi, m_hi);
                    const float d_pair[2] = { dm_x * static_cast<float>(s_lo), dm_x * static_cast<float>(s_hi) };
                    const float m_pair[2] = { -dm_y * static_cast<float>(m_lo), -dm_y * static_cast<float>(m_hi) };

#pragma unroll
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        const uint32_t sb = 2u * g + p;
                        mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, kTM, kTK, mx::layout::row_major> ma;
                        mx::joint_matrix<sycl::sub_group, uint8_t, mx::use::b, kTK, kTN, mx::layout::col_major> mb;
                        mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, kTM, kTN> mc;
                        mx::joint_matrix_fill(sg, mc, 0);
                        mx::joint_matrix_load(sg, ma, smem_a_ptr + static_cast<size_t>(sb) * 256u, kTK);
                        mx::joint_matrix_load(sg, mb, smem_b_ptr + static_cast<size_t>(sb) * 512u, kTK);
                        mx::joint_matrix_mad(sg, mc, ma, mb, mc);
                        mx::joint_matrix_store(sg, mc, smem_c_ptr, kTN, mx::layout::row_major);
                        sycl::group_barrier(sg);

                        const float de = d_pair[p];
                        const float me = m_pair[p];
                        const uint32_t d_base = sb * 8u;
                        auto acc_t = [&](uint32_t tidx, float& av) {
                            const float dot_f = static_cast<float>(sc_raw[tidx * kTN + lane]);
                            const float dx = smem_dx[d_base + tidx];
                            const float sx = smem_sx[d_base + tidx];
                            av = sycl::fma(de * dx, dot_f, sycl::fma(me, sx, av));
                        };
                        if (0u < active_t) acc_t(0u, a0);
                        if (1u < active_t) acc_t(1u, a1);
                        if (2u < active_t) acc_t(2u, a2);
                        if (3u < active_t) acc_t(3u, a3);
                        if (4u < active_t) acc_t(4u, a4);
                        if (5u < active_t) acc_t(5u, a5);
                        if (6u < active_t) acc_t(6u, a6);
                        if (7u < active_t) acc_t(7u, a7);
                        sycl::group_barrier(sg);
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        if (row_valid) {
            auto store_row = [&](uint32_t tidx, float av) {
                float& dst = Y[static_cast<size_t>(tidx) * N + my_row];
                dst = accumulate ? (dst + av) : av;
            };
            if (0u < active_t) store_row(0u, a0);
            if (1u < active_t) store_row(1u, a1);
            if (2u < active_t) store_row(2u, a2);
            if (3u < active_t) store_row(3u, a3);
            if (4u < active_t) store_row(4u, a4);
            if (5u < active_t) store_row(5u, a5);
            if (6u < active_t) store_row(6u, a6);
            if (7u < active_t) store_row(7u, a7);
        }
#endif
    }
};

} // namespace detail_mg_q

/// Launches Zero-Spill SLM 128B-Coalesced Multi-Column Q4_K dp4a GEMM (T = 2..8, optional W2/Y2 pair fusion, optional d_active_m).
/// Automatically dispatches to Xe2 Hardware XMX INT8 DPAS (8x16x32) when supported (eliminates XVE compute bottleneck!).
inline void launch_mg_q4k_gemm_multicol_dp4a(sycl::queue& q,
                                             const uint8_t* W1, const uint8_t* W2,
                                             const detail_mg_q::MgQ81Block* d_xq81,
                                             float* Y1, float* Y2,
                                             uint32_t T, uint32_t N, uint32_t K,
                                             bool accumulate = false,
                                             const uint32_t* d_active_m = nullptr) {
    using namespace detail_mg_q;
    const int32_t acc = accumulate ? 1 : 0;
    const size_t n_mat = (W2 != nullptr) ? 2u : 1u;

    // Xe2 Hardware XMX INT8 DPAS path (8x16x32, zero global BF16 expansion, 128B coalesced Q4_K)
    if (T >= 2u && T <= 8u && mg_device_supports_int8_xmx_cached(q.get_device())) {
        using Ker = Q4kGemmMultiColXmxInt8Kernel;
        const size_t sg_per_mat = (static_cast<size_t>(N) + Ker::kTN - 1u) / Ker::kTN;
        const size_t total_sg = sg_per_mat * n_mat;
        const size_t n_wg = (total_sg + Ker::kNSg - 1u) / Ker::kNSg;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int8_t, 1> smem_a(sycl::range<1>(2048u), h);
            sycl::local_accessor<float, 1> smem_dx(sycl::range<1>(64u), h);
            sycl::local_accessor<float, 1> smem_sx(sycl::range<1>(64u), h);
            sycl::local_accessor<uint8_t, 1> smem_b(sycl::range<1>(Ker::kNSg * 4096u), h);
            sycl::local_accessor<uint32_t, 1> smem_h(sycl::range<1>(Ker::kNSg * 64u), h);
            sycl::local_accessor<int32_t, 1> smem_c(sycl::range<1>(Ker::kNSg * 128u), h);
            h.parallel_for(
                sycl::nd_range<1>(n_wg * Ker::kWg, Ker::kWg),
                Ker{W1, W2, d_xq81, Y1, Y2, d_active_m, T, N, K, acc,
                    smem_a, smem_dx, smem_sx, smem_b, smem_h, smem_c});
        });
        return;
    }

    const size_t rows_all = static_cast<size_t>(N) * n_mat;

    if (T <= 4u && d_active_m == nullptr) {
        if (rows_all <= 1024u) {
            constexpr size_t wg = 64u;
            const size_t gs = ((rows_all * 16u + wg - 1u) / wg) * wg;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<int, 1> smem_qs(sycl::range<1>(4u * 64u), h);
                sycl::local_accessor<sycl::half2, 1> smem_ds(sycl::range<1>(4u * 8u), h);
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               Q4kGemmMultiColDp4aKernel<4, 64>{W1, W2, d_xq81, Y1, Y2, nullptr, T, N, K, acc, smem_qs, smem_ds});
            });
        } else {
            constexpr size_t wg = 256u;
            const size_t gs = ((rows_all * 16u + wg - 1u) / wg) * wg;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<int, 1> smem_qs(sycl::range<1>(4u * 64u), h);
                sycl::local_accessor<sycl::half2, 1> smem_ds(sycl::range<1>(4u * 8u), h);
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               Q4kGemmMultiColDp4aKernel<4, 256>{W1, W2, d_xq81, Y1, Y2, nullptr, T, N, K, acc, smem_qs, smem_ds});
            });
        }
        return;
    }

    if (rows_all <= 1024u) {
        constexpr size_t wg = 64u;
        const size_t gs = ((rows_all * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int, 1> smem_qs(sycl::range<1>(8u * 64u), h);
            sycl::local_accessor<sycl::half2, 1> smem_ds(sycl::range<1>(8u * 8u), h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           Q4kGemmMultiColDp4aKernel<8, 64>{W1, W2, d_xq81, Y1, Y2, d_active_m, T, N, K, acc, smem_qs, smem_ds});
        });
    } else {
        constexpr size_t wg = 256u;
        const size_t gs = ((rows_all * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int, 1> smem_qs(sycl::range<1>(8u * 64u), h);
            sycl::local_accessor<sycl::half2, 1> smem_ds(sycl::range<1>(8u * 8u), h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           Q4kGemmMultiColDp4aKernel<8, 256>{W1, W2, d_xq81, Y1, Y2, d_active_m, T, N, K, acc, smem_qs, smem_ds});
        });
    }
}

/// Launches single-pass coalesced BF16 multi-column GEMM (T = 1..8) for DFlash-2 BF16 layers.
inline void launch_mg_bf16_gemm_multicol(sycl::queue& q, const uint16_t* W_bf16,
                                         const float* X, float* Y,
                                         uint32_t T, uint32_t N, uint32_t K, bool accumulate = false) {
    using namespace detail_mg_q;
    constexpr size_t wg = 256u;
    const size_t gs = ((static_cast<size_t>(N) * 16u + wg - 1u) / wg) * wg;
    const int32_t acc = accumulate ? 1 : 0;
    if (T <= 4u) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), Bf16GemmMultiColKernel<4>{W_bf16, X, Y, T, N, K, acc});
        });
    } else {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), Bf16GemmMultiColKernel<8>{W_bf16, X, Y, T, N, K, acc});
        });
    }
}

/// Convert FP32 activation matrix X[T, K] to BF16[T, K] for zero-SLM direct 2D block-load XMX GEMM.
inline void launch_mg_convert_x_bf16(sycl::queue& q, const float* X, uint16_t* dst, uint32_t T, uint32_t K) {
    constexpr size_t wg = 256u;
    const size_t total = static_cast<size_t>(T) * K;
    const size_t gs = ((total + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mg_q::MgConvertXToBf16Kernel{X, dst, total});
    });
}

/// Explicit Q4_K dp4a variant launcher (var: 0=R4P1, 1=R2P1, 2=R1P2, 3=R1P4, 4=R1P8) with optional W2/Y2 pair fusion.
inline void launch_mg_q4k_dp4a_variant(sycl::queue& q,
                                       const uint8_t* W1, const uint8_t* W2,
                                       const detail_mg_q::MgQ81Block* d_xq81,
                                       float* Y1, float* Y2,
                                       uint32_t N, uint32_t K, bool accumulate, int variant) {
    using namespace detail_mg_q;
    const int32_t acc = accumulate ? 1 : 0;
    const size_t n_mat = (W2 != nullptr) ? 2u : 1u;
    if (variant == 0) {
        constexpr size_t wg = 64u; // 4 subgroups x 4 rows = 16 rows/WG
        const size_t sg_per_mat = (static_cast<size_t>(N) + 3u) / 4u;
        const size_t gs = ((sg_per_mat * n_mat * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), Q4kGemvT1Dp4aOptKernel<4>{W1, W2, d_xq81, Y1, Y2, N, K, acc});
        });
    } else if (variant == 1) {
        constexpr size_t wg = 64u; // 4 subgroups x 2 rows = 8 rows/WG
        const size_t sg_per_mat = (static_cast<size_t>(N) + 1u) / 2u;
        const size_t gs = ((sg_per_mat * n_mat * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), Q4kGemvT1Dp4aOptKernel<2>{W1, W2, d_xq81, Y1, Y2, N, K, acc});
        });
    } else if (variant == 2) {
        using Ker = Q4kGemvT1Dp4aSplitKernel<2>;
        const size_t rows_all = static_cast<size_t>(N) * n_mat;
        const size_t groups = (rows_all + Ker::kRowsWg - 1u) / Ker::kRowsWg;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(Ker::kRowsWg * 2u), h);
            h.parallel_for(sycl::nd_range<1>(groups * Ker::kWg, Ker::kWg), Ker{W1, W2, d_xq81, Y1, Y2, N, K, acc, slm});
        });
    } else if (variant == 3) {
        using Ker = Q4kGemvT1Dp4aSplitKernel<4>;
        const size_t rows_all = static_cast<size_t>(N) * n_mat;
        const size_t groups = (rows_all + Ker::kRowsWg - 1u) / Ker::kRowsWg;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(Ker::kRowsWg * 4u), h);
            h.parallel_for(sycl::nd_range<1>(groups * Ker::kWg, Ker::kWg), Ker{W1, W2, d_xq81, Y1, Y2, N, K, acc, slm});
        });
    } else {
        using Ker = Q4kGemvT1Dp4aSplitKernel<8>;
        const size_t rows_all = static_cast<size_t>(N) * n_mat;
        const size_t groups = (rows_all + Ker::kRowsWg - 1u) / Ker::kRowsWg;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(Ker::kRowsWg * 8u), h);
            h.parallel_for(sycl::nd_range<1>(groups * Ker::kWg, Ker::kWg), Ker{W1, W2, d_xq81, Y1, Y2, N, K, acc, slm});
        });
    }
}

/// 128B-Coalesced Q4_K GEMV variant launcher (dp4a or exact FP32, wg=256 or wg=64):
///   var 0: Coalesced dp4a R4 WG256, 1: Coalesced dp4a R2 WG256, 2: Coalesced dp4a R1 WG256,
///   var 3: Coalesced FP32 R4 WG256, 4: Coalesced FP32 R2 WG256, 5: Coalesced FP32 R1 WG64
inline void launch_mg_q4k_coalesced_variant(sycl::queue& q,
                                            const uint8_t* W1, const uint8_t* W2,
                                            const float* X, const detail_mg_q::MgQ81Block* d_xq81,
                                            float* Y1, float* Y2,
                                            uint32_t N, uint32_t K, bool accumulate, int variant) {
    using namespace detail_mg_q;
    const int32_t acc = accumulate ? 1 : 0;
    const size_t n_mat = (W2 != nullptr) ? 2u : 1u;
    if (variant == 0) {
        constexpr size_t wg = 256u;
        const size_t sg_per_mat = (static_cast<size_t>(N) + 3u) / 4u;
        const size_t gs = ((sg_per_mat * n_mat * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), Q4kGemvCoalescedDp4aKernel<4>{W1, W2, d_xq81, Y1, Y2, N, K, acc}); });
    } else if (variant == 1) {
        constexpr size_t wg = 256u;
        const size_t sg_per_mat = (static_cast<size_t>(N) + 1u) / 2u;
        const size_t gs = ((sg_per_mat * n_mat * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), Q4kGemvCoalescedDp4aKernel<2>{W1, W2, d_xq81, Y1, Y2, N, K, acc}); });
    } else if (variant == 2) {
        constexpr size_t wg = 256u;
        const size_t gs = ((static_cast<size_t>(N) * n_mat * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), Q4kGemvCoalescedDp4aKernel<1>{W1, W2, d_xq81, Y1, Y2, N, K, acc}); });
    } else if (variant == 3) {
        constexpr size_t wg = 256u;
        const size_t sg_per_mat = (static_cast<size_t>(N) + 3u) / 4u;
        const size_t gs = ((sg_per_mat * n_mat * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), Q4kGemvCoalescedFp32Kernel<4>{W1, W2, X, Y1, Y2, N, K, acc}); });
    } else if (variant == 4) {
        constexpr size_t wg = 256u;
        const size_t sg_per_mat = (static_cast<size_t>(N) + 1u) / 2u;
        const size_t gs = ((sg_per_mat * n_mat * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), Q4kGemvCoalescedFp32Kernel<2>{W1, W2, X, Y1, Y2, N, K, acc}); });
    } else {
        constexpr size_t wg = 64u;
        const size_t gs = ((static_cast<size_t>(N) * n_mat * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(gs, wg), Q4kGemvCoalescedFp32Kernel<1>{W1, W2, X, Y1, Y2, N, K, acc}); });
    }
}

/// Launches Decode M=1 GEMV for one token (128B-coalesced Q4_K GEMV, Graph-capture safe).
inline void launch_mg_gemv_t1(sycl::queue& q, const uint8_t* W, uint32_t gtype,
                              const float* X, float* Y,
                              uint32_t N, uint32_t K, bool accumulate = false,
                              const detail_mg_q::MgQ81Block* d_xq81 = nullptr) {
    using namespace detail_mg_q;
    const int32_t acc = accumulate ? 1 : 0;

    if (gtype == kMgGgmlQ4_K) {
        if ((K % 256u) == 0u) {
            if (d_xq81 != nullptr) {
                const int var = (N <= 1024u) ? 2 : ((N <= 8192u) ? 1 : 0);
                launch_mg_q4k_coalesced_variant(q, W, nullptr, X, d_xq81, Y, nullptr, N, K, accumulate, var);
            } else {
                const int var = (N <= 1024u) ? 5 : ((N <= 8192u) ? 4 : 3);
                launch_mg_q4k_coalesced_variant(q, W, nullptr, X, nullptr, Y, nullptr, N, K, accumulate, var);
            }
            return;
        }
        constexpr size_t wg = 256u;
        constexpr uint32_t kR = 4u;
        const size_t n_sg = (static_cast<size_t>(N) + kR - 1u) / kR;
        const size_t gs = ((n_sg * 16u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), Q4kGemvT1Kernel<4>{W, X, Y, N, K, acc});
        });
        return;
    }
    constexpr size_t wg = 256u;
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

/// Fused dual-matrix Decode M=1 GEMV (same X, same shape [N, K]) -> halves kernel launches & doubles L1 X reuse.
inline void launch_mg_gemv_t1_pair(sycl::queue& q,
                                   const uint8_t* W1, uint32_t gtype1, float* Y1,
                                   const uint8_t* W2, uint32_t gtype2, float* Y2,
                                   const float* X, uint32_t N, uint32_t K,
                                   const detail_mg_q::MgQ81Block* d_xq81 = nullptr) {
    if (gtype1 == kMgGgmlQ4_K && gtype2 == kMgGgmlQ4_K && (K % 256u) == 0u) {
        const uint32_t rows_all = 2u * N;
        if (d_xq81 != nullptr) {
            const int var = (rows_all <= 2048u) ? 2 : ((rows_all <= 8192u) ? 1 : 0);
            launch_mg_q4k_coalesced_variant(q, W1, W2, X, d_xq81, Y1, Y2, N, K, false, var);
        } else {
            const int var = (rows_all <= 2048u) ? 5 : ((rows_all <= 8192u) ? 4 : 3);
            launch_mg_q4k_coalesced_variant(q, W1, W2, X, nullptr, Y1, Y2, N, K, false, var);
        }
        return;
    }
    launch_mg_gemv_t1(q, W1, gtype1, X, Y1, N, K, false, d_xq81);
    launch_mg_gemv_t1(q, W2, gtype2, X, Y2, N, K, false, d_xq81);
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
                                uint32_t T, uint32_t N, uint32_t K, bool accumulate = false,
                                const uint16_t* X_bf16_pre = nullptr, uint16_t* x_bf16_scratch = nullptr) {
    using namespace detail_mg_q;
    using bf16_t = sycl::ext::oneapi::bfloat16;
    const int32_t acc = accumulate ? 1 : 0;

    if (mg_device_supports_bf16_xmx_cached(q.get_device()) && N >= 16u && (K % 32u) == 0u &&
        (X_bf16_pre != nullptr || x_bf16_scratch != nullptr)) {
        const uint16_t* x_src = X_bf16_pre;
        if (x_src == nullptr) {
            launch_mg_convert_x_bf16(q, X, x_bf16_scratch, T, K);
            x_src = x_bf16_scratch;
        }
        const auto* xb = reinterpret_cast<const bf16_t*>(x_src);
        const auto* wb = reinterpret_cast<const bf16_t*>(W_bf16);
        if (T >= 96u) {
            const int64_t nM = (static_cast<int64_t>(T) + 127) / 128;
            const int64_t nN = (static_cast<int64_t>(N) + 127) / 128;
            if (!accumulate) {
                using Ker = MgXmxBf16DirectGemmKernel<128, 128, false>;
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nM * nN) * Ker::WG, Ker::WG),
                                   Ker{xb, wb, Y, T, N, K, nM, nN});
                });
            } else {
                using Ker = MgXmxBf16DirectGemmKernel<128, 128, true>;
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nM * nN) * Ker::WG, Ker::WG),
                                   Ker{xb, wb, Y, T, N, K, nM, nN});
                });
            }
        } else {
            const int64_t nM = (static_cast<int64_t>(T) + 63) / 64;
            const int64_t nN = (static_cast<int64_t>(N) + 127) / 128;
            if (!accumulate) {
                using Ker = MgXmxBf16DirectGemmKernel<64, 128, false>;
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nM * nN) * Ker::WG, Ker::WG),
                                   Ker{xb, wb, Y, T, N, K, nM, nN});
                });
            } else {
                using Ker = MgXmxBf16DirectGemmKernel<64, 128, true>;
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nM * nN) * Ker::WG, Ker::WG),
                                   Ker{xb, wb, Y, T, N, K, nM, nN});
                });
            }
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
///   * T == 1: hardware dp4a Q4_K GEMV (when d_xq81 provided) or direct quantized SIMD16 GEMV
///   * T = 2..8 (direct quantized, zero BF16 weight expansion!):
///       - Q4_K + d_xq81 -> single-pass 128B-coalesced multi-column dp4a kernel (0-ULP identical to M=1)
///       - BF16          -> single-pass coalesced BF16 multi-column kernel
///   * T >= 64 (chunked Prefill only; avoids 55.7 GB/step BF16 weight expansion hazard at M=8):
///       - GPU dequant -> Zero-SLM 2D Block-Load Xe2 XMX DPAS GEMM
///   * Intermediate T (9..63): native BF16 uses XMX GEMM directly; Q4_K slices into 8-token direct dp4a blocks
inline void launch_mg_linear(sycl::queue& q, const uint8_t* W, uint32_t gtype,
                             const float* X, float* Y,
                             uint32_t T, uint32_t N, uint32_t K,
                             uint16_t* d_bf16_scratch = nullptr,
                             size_t bf16_scratch_elems = 0u,
                             bool accumulate = false,
                             const detail_mg_q::MgQ81Block* d_xq81 = nullptr,
                             const uint16_t* d_x_bf16_pre = nullptr,
                             uint16_t* d_x_bf16_scratch = nullptr,
                             const uint32_t* d_active_m = nullptr) {
    if (T == 0u || N == 0u || K == 0u) return;
    if (T == 1u) {
        launch_mg_gemv_t1(q, W, gtype, X, Y, N, K, accumulate, d_xq81);
        return;
    }
    // Direct multi-column quantized path for T = 2..8 (M=8 verification & DFlash-2 drafting, zero BF16 expansion!)
    if (T <= 8u) {
        if (gtype == kMgGgmlQ4_K && (K % 256u) == 0u && d_xq81 != nullptr) {
            launch_mg_q4k_gemm_multicol_dp4a(q, W, nullptr, d_xq81, Y, nullptr, T, N, K, accumulate, d_active_m);
            return;
        }
        if (gtype == kMgGgmlBF16 && d_active_m == nullptr) {
            launch_mg_bf16_gemm_multicol(q, reinterpret_cast<const uint16_t*>(W), X, Y, T, N, K, accumulate);
            return;
        }
    }
    // Native BF16 weights need zero dequant expansion -> XMX GEMM already pays off at T >= 16
    if (gtype == kMgGgmlBF16 && T >= 16u) {
        launch_mg_bf16_gemm(q, reinterpret_cast<const uint16_t*>(W), X, Y, T, N, K, accumulate,
                            d_x_bf16_pre, d_x_bf16_scratch);
        return;
    }
    // Quantized full-weight BF16 expansion -> XMX GEMM restricted strictly to chunked Prefill (T >= 64u)
    const size_t need_elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (T >= 64u && d_bf16_scratch != nullptr && need_elems <= bf16_scratch_elems) {
        if (launch_mg_dequant_to_bf16(q, W, gtype, d_bf16_scratch, N, K)) {
            launch_mg_bf16_gemm(q, d_bf16_scratch, X, Y, T, N, K, accumulate,
                                d_x_bf16_pre, d_x_bf16_scratch);
            return;
        }
    }
    // Intermediate T (9..63) Q4_K with pre-quantized batch Q8_1 -> chunk into 8-token direct dp4a passes
    if (gtype == kMgGgmlQ4_K && (K % 256u) == 0u && d_xq81 != nullptr) {
        const size_t q8_stride = static_cast<size_t>(K >> 5);
        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
            const uint32_t tc = (t0 + 8u <= T) ? 8u : (T - t0);
            if (tc == 1u) {
                launch_mg_gemv_t1(q, W, gtype, X + static_cast<size_t>(t0) * K, Y + static_cast<size_t>(t0) * N,
                                  N, K, accumulate, d_xq81 + static_cast<size_t>(t0) * q8_stride);
            } else {
                launch_mg_q4k_gemm_multicol_dp4a(q, W, nullptr, d_xq81 + static_cast<size_t>(t0) * q8_stride,
                                                 Y + static_cast<size_t>(t0) * N, nullptr, tc, N, K, accumulate, nullptr);
            }
        }
        return;
    }
    // Fallback per-token quantized GEMV (synthetic non-Q4_K / small-K models)
    const size_t q8_stride = static_cast<size_t>(K >> 5);
    for (uint32_t t = 0u; t < T; ++t) {
        const detail_mg_q::MgQ81Block* xqt = (d_xq81 != nullptr) ? (d_xq81 + static_cast<size_t>(t) * q8_stride) : nullptr;
        launch_mg_gemv_t1(q, W, gtype, X + static_cast<size_t>(t) * K, Y + static_cast<size_t>(t) * N, N, K, accumulate, xqt);
    }
}

/// Fused dual-matrix Multi-Column GEMM (T = 2..8, same X/Xq, same [N, K]) -> 1 launch & single weight pass.
inline void launch_mg_gemm_multicol_pair(sycl::queue& q,
                                         const uint8_t* W1, uint32_t gtype1, float* Y1,
                                         const uint8_t* W2, uint32_t gtype2, float* Y2,
                                         const float* X, uint32_t T, uint32_t N, uint32_t K,
                                         const detail_mg_q::MgQ81Block* d_xq81 = nullptr,
                                         const uint32_t* d_active_m = nullptr) {
    if (T >= 2u && T <= 8u && gtype1 == kMgGgmlQ4_K && gtype2 == kMgGgmlQ4_K &&
        (K % 256u) == 0u && d_xq81 != nullptr) {
        launch_mg_q4k_gemm_multicol_dp4a(q, W1, W2, d_xq81, Y1, Y2, T, N, K, false, d_active_m);
        return;
    }
    launch_mg_linear(q, W1, gtype1, X, Y1, T, N, K, nullptr, 0u, false, d_xq81, nullptr, nullptr, d_active_m);
    launch_mg_linear(q, W2, gtype2, X, Y2, T, N, K, nullptr, 0u, false, d_xq81, nullptr, nullptr, d_active_m);
}

} // namespace archi_mg::kernels
