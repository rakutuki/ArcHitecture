// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/kernels/mg_quant_kernels.hpp - Xe2 SYCL quantized GEMV (Decode M=1),
// on-the-fly VNNI INT8 XMX GEMM (Verify/Draft M=2..16 & Zero-Scratch Prefill T>=17),
// multi-column direct quantized dp4a GEMM fallback, and
// XMX BF16 DPAS GEMM (DFlash-2 BF16 conv_proj & non-Q4_K Prefill fallback) kernels for ArcHitecture-MG.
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
                c.btype == sycl::ext::oneapi::experimental::matrix::matrix_type::sint8 &&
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
        if (d_active_m != nullptr && t >= *d_active_m) {
            // Zero-fill inactive tail rows so downstream Straight-Line XMX K-loops need zero branches on *d_active_m
            MgQ81Block* out = dst + gblk;
            out->qs[lane]       = 0;
            out->qs[lane + 16u] = 0;
            if (lane == 0u) {
                out->ds = sycl::half2(static_cast<sycl::half>(0.0f), static_cast<sycl::half>(0.0f));
            }
            return;
        }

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

            const MgQ81Block* xp_cur = xp;
            const MgQ81Block* xa = xp + bq8;
            const MgQ81Block* xb = xa + 1;
            const auto* qa = reinterpret_cast<const int*>(xa->qs);
            const auto* qb = reinterpret_cast<const int*>(xb->qs);
            const int u0 = qa[qidx], u1 = qa[qidx + 1u];
            const int u2 = qb[qidx], u3 = qb[qidx + 1u];
            xp += 8u;

            float xs_arr[8], xu_arr[8];
            if (lane == 0u) {
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const sycl::half2 ds = xp_cur[ib].ds;
                    xs_arr[ib] = static_cast<float>(ds.x());
                    xu_arr[ib] = static_cast<float>(ds.y());
                }
            }

#pragma unroll
            for (int k = 0; k < RPerSg; ++k) {
                const uint32_t h0 = sycl::select_from_group(sg, hdr_lane[k], 0u);
                const uint32_t h1 = sycl::select_from_group(sg, hdr_lane[k], 1u);
                const uint32_t h2 = sycl::select_from_group(sg, hdr_lane[k], 2u);
                const uint32_t h3 = sycl::select_from_group(sg, hdr_lane[k], 3u);
                const sycl::half2 dm = sycl::bit_cast<sycl::half2>(h0);
                const float d_sup = static_cast<float>(dm.x());
                const float dmin_sup = static_cast<float>(dm.y());

                const uint32_t ql0 = qs_lane[k].x();
                const uint32_t ql1 = qs_lane[k].y();
                const int v00 = static_cast<int>(ql0 & 0x0F0F0F0Fu);
                const int v10 = static_cast<int>(ql1 & 0x0F0F0F0Fu);
                const int v01 = static_cast<int>((ql0 >> 4) & 0x0F0F0F0Fu);
                const int v11 = static_cast<int>((ql1 >> 4) & 0x0F0F0F0Fu);

                int dot1a = mg_dot4x8(v10, u1, mg_dot4x8(v00, u0, 0));
                int dot1b = mg_dot4x8(v11, u3, mg_dot4x8(v01, u2, 0));
                // Canonical 32-elem exact int32 reduction across sub=0..3 (strict 0-ULP match with XMX 8x16x32!)
                dot1a += sycl::permute_group_by_xor(sg, dot1a, 1);
                dot1a += sycl::permute_group_by_xor(sg, dot1a, 2);
                dot1b += sycl::permute_group_by_xor(sg, dot1b, 1);
                dot1b += sycl::permute_group_by_xor(sg, dot1b, 2);

                const uint64_t pk = (static_cast<uint64_t>(static_cast<uint32_t>(dot1b)) << 32) |
                                     static_cast<uint64_t>(static_cast<uint32_t>(dot1a));
                const uint64_t p0 = sycl::select_from_group(sg, pk, 0u);
                const uint64_t p1 = sycl::select_from_group(sg, pk, 4u);
                const uint64_t p2 = sycl::select_from_group(sg, pk, 8u);
                const uint64_t p3 = sycl::select_from_group(sg, pk, 12u);

                if (lane == 0u) {
                    auto accum_pair = [&](uint32_t gg, uint64_t p) {
                        const int ca = static_cast<int>(static_cast<uint32_t>(p));
                        const int cb = static_cast<int>(static_cast<uint32_t>(p >> 32));
                        uint32_t s_lo, m_lo, s_hi, m_hi;
                        dev_scale_min_k4_from_u32(gg, h1, h2, h3, s_lo, m_lo, s_hi, m_hi);
                        const float ws_a = d_sup * static_cast<float>(s_lo);
                        const float wm_a = dmin_sup * static_cast<float>(m_lo);
                        const float ws_b = d_sup * static_cast<float>(s_hi);
                        const float wm_b = dmin_sup * static_cast<float>(m_hi);
                        acc[k] = sycl::fma(ws_a * xs_arr[2u * gg], static_cast<float>(ca),
                                           sycl::fma(-wm_a, xu_arr[2u * gg], acc[k]));
                        acc[k] = sycl::fma(ws_b * xs_arr[2u * gg + 1u], static_cast<float>(cb),
                                           sycl::fma(-wm_b, xu_arr[2u * gg + 1u], acc[k]));
                    };
                    accum_pair(0u, p0);
                    accum_pair(1u, p1);
                    accum_pair(2u, p2);
                    accum_pair(3u, p3);
                }
            }
        }

#pragma unroll
        for (int k = 0; k < RPerSg; ++k) {
            if (valid[k] && lane == 0u) {
                const uint32_t rr = r0 + static_cast<uint32_t>(k);
                Y[rr] = accumulate ? (Y[rr] + acc[k]) : acc[k];
            }
        }
    }
};

/// 128B-Coalesced Zero-Spill SLM-int2 Multi-Column Direct Q4_K dp4a GEMM (fallback / small-N path):
///   * Uses pure scalar accumulators (ZERO GRF spills in GRF128 mode) and Canonical 32-Elem Integer Reduction
///     -> strict 0-ULP parity with M=1 Q4kGemvCoalescedDp4aKernel AND MgQ4kVnniXmxInt8Kernel!
///   * Supports optional dual-matrix pair fusion (W2/Y2) and dynamic device `*d_active_m` masking.
template <int MaxT, int RPerSg, int WgSize>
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
    sycl::local_accessor<sycl::int2, 1> smem_qs;    // [MaxT * 32]
    sycl::local_accessor<sycl::float2, 1> smem_ds;  // [MaxT * 8]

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
        const uint32_t sg_per_mat = (N + static_cast<uint32_t>(RPerSg) - 1u) / static_cast<uint32_t>(RPerSg);
        const bool second = (W2 != nullptr) && (sg_global >= sg_per_mat);
        const uint32_t sg_local = second ? (sg_global - sg_per_mat) : sg_global;
        const uint32_t r0 = sg_local * static_cast<uint32_t>(RPerSg);

        const uint8_t* W = second ? W2 : W1;
        float* Y = second ? Y2 : Y1;

        const uint32_t g = lane >> 2;         // 0..3
        const uint32_t sub = lane & 3u;       // 0..3
        const uint32_t bq8 = 2u * g;          // 0, 2, 4, 6

        const uint32_t nb = K >> 8;
        const uint32_t q8_stride = K >> 5;    // K / 32 = nb * 8
        const size_t row_bytes = static_cast<size_t>(nb) * 144u;

        const bool v0 = (r0 < N);
        const bool v1 = (RPerSg >= 2) && (r0 + 1u < N);
        const bool v2 = (RPerSg >= 3) && (r0 + 2u < N);
        const uint8_t* bp0 = v0 ? (W + static_cast<size_t>(r0) * row_bytes) : W;
        const uint8_t* bp1 = v1 ? (W + static_cast<size_t>(r0 + 1u) * row_bytes) : W;
        const uint8_t* bp2 = v2 ? (W + static_cast<size_t>(r0 + 2u) * row_bytes) : W;

        float acc0[MaxT];
        float acc1[MaxT];
        float acc2[MaxT];
#pragma unroll
        for (int ti = 0; ti < MaxT; ++ti) {
            acc0[ti] = 0.0f;
            acc1[ti] = 0.0f;
            acc2[ti] = 0.0f;
        }

        const uint32_t total_i2 = active_t * 32u;
        const uint32_t total_ds = active_t * 8u;

        for (uint32_t b = 0u; b < nb; ++b) {
            const size_t b_q8 = static_cast<size_t>(b) * 8u;

            for (uint32_t i = lid; i < total_i2; i += static_cast<uint32_t>(WgSize)) {
                const uint32_t t_ld = i >> 5;
                const uint32_t b8   = (i >> 2) & 7u;
                const uint32_t p4   = i & 3u;
                const MgQ81Block* xb = Xq + static_cast<size_t>(t_ld) * q8_stride + b_q8 + b8;
                smem_qs[i] = reinterpret_cast<const sycl::int2*>(xb->qs)[p4];
            }
            for (uint32_t i = lid; i < total_ds; i += static_cast<uint32_t>(WgSize)) {
                const uint32_t t_ld = i >> 3;
                const uint32_t b8   = i & 7u;
                const sycl::half2 h2 = Xq[static_cast<size_t>(t_ld) * q8_stride + b_q8 + b8].ds;
                smem_ds[i] = sycl::float2(static_cast<float>(h2.x()), static_cast<float>(h2.y()));
            }
            it.barrier(sycl::access::fence_space::local_space);

            if (v0) {
                auto load_row = [&](const uint8_t*& bp, float& d_sup, float& dmin_sup,
                                    uint32_t& h1, uint32_t& h2, uint32_t& h3,
                                    int& q00, int& q10, int& q01, int& q11) {
                    const uint32_t hdr = (lane < 4u) ? reinterpret_cast<const uint32_t*>(bp)[lane] : 0u;
                    const sycl::uint2 qs = reinterpret_cast<const sycl::uint2*>(bp + 16u)[lane];
                    bp += 144u;
                    const sycl::half2 dm = sycl::bit_cast<sycl::half2>(sycl::select_from_group(sg, hdr, 0u));
                    d_sup = static_cast<float>(dm.x());
                    dmin_sup = static_cast<float>(dm.y());
                    h1 = sycl::select_from_group(sg, hdr, 1u);
                    h2 = sycl::select_from_group(sg, hdr, 2u);
                    h3 = sycl::select_from_group(sg, hdr, 3u);
                    q00 = static_cast<int>(qs.x() & 0x0F0F0F0Fu);
                    q10 = static_cast<int>(qs.y() & 0x0F0F0F0Fu);
                    q01 = static_cast<int>((qs.x() >> 4) & 0x0F0F0F0Fu);
                    q11 = static_cast<int>((qs.y() >> 4) & 0x0F0F0F0Fu);
                };

                float dmx0, dmy0; uint32_t h1_0, h2_0, h3_0;
                int q00_0, q10_0, q01_0, q11_0;
                load_row(bp0, dmx0, dmy0, h1_0, h2_0, h3_0, q00_0, q10_0, q01_0, q11_0);

                float dmx1 = 0.0f, dmy1 = 0.0f; uint32_t h1_1 = 0u, h2_1 = 0u, h3_1 = 0u;
                int q00_1 = 0, q10_1 = 0, q01_1 = 0, q11_1 = 0;
                if constexpr (RPerSg >= 2) load_row(bp1, dmx1, dmy1, h1_1, h2_1, h3_1, q00_1, q10_1, q01_1, q11_1);

                float dmx2 = 0.0f, dmy2 = 0.0f; uint32_t h1_2 = 0u, h2_2 = 0u, h3_2 = 0u;
                int q00_2 = 0, q10_2 = 0, q01_2 = 0, q11_2 = 0;
                if constexpr (RPerSg >= 3) load_row(bp2, dmx2, dmy2, h1_2, h2_2, h3_2, q00_2, q10_2, q01_2, q11_2);

                for (uint32_t tidx = 0u; tidx < active_t; ++tidx) {
                    const uint32_t qoff = (tidx * 8u + bq8) * 4u + sub;
                    const sycl::int2 ua = smem_qs[qoff];
                    const sycl::int2 ub = smem_qs[qoff + 4u];
                    const uint32_t ds_base = tidx * 8u;

                    auto dot_r = [&](float d_sup, float dmin_sup, uint32_t h1, uint32_t h2, uint32_t h3,
                                     int q00, int q10, int q01, int q11, float& acc_v) {
                        int dot1a = mg_dot4x8(q10, ua.y(), mg_dot4x8(q00, ua.x(), 0));
                        int dot1b = mg_dot4x8(q11, ub.y(), mg_dot4x8(q01, ub.x(), 0));
                        dot1a += sycl::permute_group_by_xor(sg, dot1a, 1);
                        dot1a += sycl::permute_group_by_xor(sg, dot1a, 2);
                        dot1b += sycl::permute_group_by_xor(sg, dot1b, 1);
                        dot1b += sycl::permute_group_by_xor(sg, dot1b, 2);
                        const int c0 = sycl::select_from_group(sg, dot1a, 0u);
                        const int c1 = sycl::select_from_group(sg, dot1b, 0u);
                        const int c2 = sycl::select_from_group(sg, dot1a, 4u);
                        const int c3 = sycl::select_from_group(sg, dot1b, 4u);
                        const int c4 = sycl::select_from_group(sg, dot1a, 8u);
                        const int c5 = sycl::select_from_group(sg, dot1b, 8u);
                        const int c6 = sycl::select_from_group(sg, dot1a, 12u);
                        const int c7 = sycl::select_from_group(sg, dot1b, 12u);
                        if (lane == 0u) {
                            auto accum_pair = [&](uint32_t gg, int ca, int cb) {
                                uint32_t s_lo, m_lo, s_hi, m_hi;
                                dev_scale_min_k4_from_u32(gg, h1, h2, h3, s_lo, m_lo, s_hi, m_hi);
                                const sycl::float2 dsa = smem_ds[ds_base + 2u * gg];
                                const sycl::float2 dsb = smem_ds[ds_base + 2u * gg + 1u];
                                const float ws_a = d_sup * static_cast<float>(s_lo);
                                const float wm_a = dmin_sup * static_cast<float>(m_lo);
                                const float ws_b = d_sup * static_cast<float>(s_hi);
                                const float wm_b = dmin_sup * static_cast<float>(m_hi);
                                acc_v = sycl::fma(ws_a * dsa.x(), static_cast<float>(ca), sycl::fma(-wm_a, dsa.y(), acc_v));
                                acc_v = sycl::fma(ws_b * dsb.x(), static_cast<float>(cb), sycl::fma(-wm_b, dsb.y(), acc_v));
                            };
                            accum_pair(0u, c0, c1);
                            accum_pair(1u, c2, c3);
                            accum_pair(2u, c4, c5);
                            accum_pair(3u, c6, c7);
                        }
                    };
                    dot_r(dmx0, dmy0, h1_0, h2_0, h3_0, q00_0, q10_0, q01_0, q11_0, acc0[tidx]);
                    if constexpr (RPerSg >= 2) dot_r(dmx1, dmy1, h1_1, h2_1, h3_1, q00_1, q10_1, q01_1, q11_1, acc1[tidx]);
                    if constexpr (RPerSg >= 3) dot_r(dmx2, dmy2, h1_2, h2_2, h3_2, q00_2, q10_2, q01_2, q11_2, acc2[tidx]);
                }
            }
            if (b + 1u < nb) it.barrier(sycl::access::fence_space::local_space);
        }

        if (v0 && lane == 0u) {
            for (uint32_t tidx = 0u; tidx < active_t; ++tidx) {
                float& dst0 = Y[static_cast<size_t>(tidx) * N + r0];
                dst0 = accumulate ? (dst0 + acc0[tidx]) : acc0[tidx];
                if constexpr (RPerSg >= 2) {
                    if (v1) {
                        float& dst1 = Y[static_cast<size_t>(tidx) * N + r0 + 1u];
                        dst1 = accumulate ? (dst1 + acc1[tidx]) : acc1[tidx];
                    }
                }
                if constexpr (RPerSg >= 3) {
                    if (v2) {
                        float& dst2 = Y[static_cast<size_t>(tidx) * N + r0 + 2u];
                        dst2 = accumulate ? (dst2 + acc2[tidx]) : acc2[tidx];
                    }
                }
            }
        }
    }
};

// ============================================================================
// 1b. Phase MG-5 On-the-Fly VNNI INT8 XMX Q4_K GEMM (Strict 0-ULP Canonical!)
//     Self-contained B70/Xe2 kernel following all hardware invariants:
//       * Functor + properties{grf_size<256>, sub_group_size<16>}
//       * NO joint_matrix_prefetch, NO joint_matrix_load_checked on packed B
//       * Straight-Line CFG inside K-loop (zero runtime branches on *d_active_m)
//       * 4-lane 64B-coalesced uint4 weight loads + constant-XOR 16B header share
//       * Tail barrier omitted on final K-step; dual-matrix W2/Y2 pair fusion
// ============================================================================

template <typename T>
inline auto mg_local_as(sycl::multi_ptr<uint8_t, sycl::access::address_space::local_space, sycl::access::decorated::no> p) {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(V(p));
}

constexpr int mg_up128(int b) noexcept { return (b + 127) / 128 * 128; }

template <int WM_, int WN_, int WG_, bool PRE_>
struct MgQ4kVnniXmxInt8Kernel {
    static constexpr int kTm = 8, kTk = 32, kTn = 16, KC = 128, NB = KC / 32, LDA = KC + 16;
    static constexpr int WM = WM_, WN = WN_, WG = WG_;
    static constexpr bool PRE = PRE_;
    static constexpr int NSUB = WG / kTn;
    static constexpr int NT = WN / kTn;
    static constexpr int RG = NSUB / NT;
    static constexpr int TPS = WM / kTm / RG;
    static_assert(WN % kTn == 0 && WG % kTn == 0 && NSUB % NT == 0 && (WM % (kTm * RG)) == 0 && TPS >= 1,
                  "MgQ4kVnniXmxInt8Kernel tile/subgroup geometry");
    static_assert((WN * NB) % WG == 0, "MgQ4kVnniXmxInt8Kernel coalesced 4-lane weight loader requires full iterations");

    static constexpr int LDBV   = WN * 4; // 1 VNNI row: 4 K values of every output column (bytes)
    static constexpr int A_OFF  = 0;
    static constexpr int B_OFF  = mg_up128(A_OFF  + WM * LDA);
    static constexpr int XS_OFF = mg_up128(B_OFF  + WN * KC);
    static constexpr int XU_OFF = mg_up128(XS_OFF + NB * WM * 4);
    static constexpr int WS_OFF = mg_up128(XU_OFF + NB * WM * 4);
    static constexpr int WM_OFF = mg_up128(WS_OFF + NB * WN * 4);
    static constexpr int LOCAL  = mg_up128(WM_OFF + NB * WN * 4);

    const uint8_t* W1;          // [N, (K/256)*144] Q4_K
    const uint8_t* W2;          // optional second Q4_K matrix [N, (K/256)*144]
    const MgQ81Block* Xq;       // [T, K/32]
    float* Y1;                  // [T, N]
    float* Y2;                  // optional [T, N]
    const uint32_t* d_active_m; // optional device active token count (<= T; inactive rows already zero-filled in Xq!)
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t tiles_m;
    uint32_t tiles_n;
    int32_t accumulate;
    sycl::local_accessor<uint8_t, 1> lm;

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

        const uint32_t g = static_cast<uint32_t>(it.get_group(0));
        const uint32_t per_mat = tiles_m * tiles_n;
        const bool second = (W2 != nullptr) && (g >= per_mat);
        const uint32_t r = second ? (g - per_mat) : g;
        const uint32_t tm = r % tiles_m;
        const uint32_t tn = r / tiles_m;
        const uint32_t m0 = tm * static_cast<uint32_t>(WM);
        const uint32_t n0 = tn * static_cast<uint32_t>(WN);
        if (m0 >= T || n0 >= N) return;

        const uint8_t* W = second ? W2 : W1;
        float* Y = second ? Y2 : Y1;

        const auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lid  = static_cast<int>(it.get_local_id(0));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int rs = (sgid / NT) * TPS * kTm;
        const int cs = (sgid % NT) * kTn;

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        const auto ap = mg_local_as<int8_t>(base + A_OFF);
        const auto bp = mg_local_as<int8_t>(base + B_OFF);
        int8_t* al    = ap.get();
        uint32_t* bw  = mg_local_as<uint32_t>(base + B_OFF).get();
        float* xsl    = mg_local_as<float>(base + XS_OFF).get();
        float* xul    = mg_local_as<float>(base + XU_OFF).get();
        float* wsl    = mg_local_as<float>(base + WS_OFF).get();
        float* wml    = mg_local_as<float>(base + WM_OFF).get();

        float acc[TPS][kTm];
#pragma unroll
        for (int t = 0; t < TPS; ++t)
#pragma unroll
            for (int i = 0; i < kTm; ++i) acc[t][i] = 0.0f;

        mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, kTm, kTn> ci;
        mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, kTk, kTn, mx::layout::ext_intel_packed> bms[PRE ? NB : 1];

        const uint32_t kb = K >> 5;
        const size_t row_bytes = static_cast<size_t>(K >> 8) * 144u;

        // Straight-Line CFG K-loop (KC=128 = half Q4_K super-block = 4 sub-blocks of 32)
        for (uint32_t k0 = 0u; k0 < K; k0 += static_cast<uint32_t>(KC)) {
            const uint32_t sb0 = k0 >> 5;
            const uint32_t sup_b = k0 >> 8;
            const uint32_t half = (k0 >> 7) & 1u;

            // 1. Load A tile (WM x KC int8 from MgQ81Block::qs) into SLM (padding LDA=144 avoids bank conflicts)
            for (int v = lid; v < WM * (KC / 4); v += WG) {
                const int rr = v / (KC / 4);
                const int c4 = v % (KC / 4);
                const uint32_t sb = static_cast<uint32_t>(c4 >> 3);
                const uint32_t w4 = static_cast<uint32_t>(c4 & 7);
                const uint32_t row = m0 + static_cast<uint32_t>(rr);
                const uint32_t val = (row < T)
                    ? reinterpret_cast<const uint32_t*>(Xq[static_cast<size_t>(row) * kb + sb0 + sb].qs)[w4]
                    : 0u;
                *reinterpret_cast<uint32_t*>(al + static_cast<ptrdiff_t>(rr) * LDA + c4 * 4) = val;
            }
            for (int v = lid; v < WM * NB; v += WG) {
                const int b = v / WM;
                const int rr = v % WM;
                const uint32_t row = m0 + static_cast<uint32_t>(rr);
                float vx = 0.0f, vu = 0.0f;
                if (row < T) {
                    const sycl::half2 ds = Xq[static_cast<size_t>(row) * kb + sb0 + static_cast<uint32_t>(b)].ds;
                    vx = static_cast<float>(ds.x());
                    vu = static_cast<float>(ds.y());
                }
                xsl[v] = vx;
                xul[v] = vu;
            }

            // 2. Load & unpack Q4_K weights into SLM VNNI tile B ([KC/4][WN][4]):
            //    4 adjacent lanes cooperatively fetch 16B header + 64B payload (100% cacheline coalesced!)
            for (int v = lid; v < WN * NB; v += WG) {
                const uint32_t nn = static_cast<uint32_t>(v >> 2);
                const uint32_t sub = static_cast<uint32_t>(v & 3);
                const uint32_t raw_n = n0 + nn;
                const uint32_t safe_n = (raw_n < N) ? raw_n : (N - 1u);
                const uint8_t* blk = W + static_cast<size_t>(safe_n) * row_bytes + static_cast<size_t>(sup_b) * 144u;

                const uint32_t hdr = reinterpret_cast<const uint32_t*>(blk)[sub];
                const uint32_t p1 = sycl::permute_group_by_xor(sg, hdr, 1);
                const uint32_t p2 = sycl::permute_group_by_xor(sg, hdr, 2);
                const uint32_t p3 = sycl::permute_group_by_xor(sg, p1, 2);
                const uint32_t e0 = (sub & 1u) ? p1 : hdr;
                const uint32_t e1 = (sub & 1u) ? hdr : p1;
                const uint32_t e2 = (sub & 1u) ? p3 : p2;
                const uint32_t e3 = (sub & 1u) ? p2 : p3;
                const uint32_t h0 = (sub & 2u) ? e2 : e0;
                const uint32_t h1 = (sub & 2u) ? e3 : e1;
                const uint32_t h2 = (sub & 2u) ? e0 : e2;
                const uint32_t h3 = (sub & 2u) ? e1 : e3;

                const sycl::half2 dm = sycl::bit_cast<sycl::half2>(h0);
                const uint32_t gg = (half << 1) + (sub >> 1);
                uint32_t s_lo, m_lo, s_hi, m_hi;
                dev_scale_min_k4_from_u32(gg, h1, h2, h3, s_lo, m_lo, s_hi, m_hi);
                const uint32_t sc = (sub & 1u) ? s_hi : s_lo;
                const uint32_t mn = (sub & 1u) ? m_hi : m_lo;
                wsl[sub * static_cast<uint32_t>(WN) + nn] = static_cast<float>(dm.x()) * static_cast<float>(sc);
                wml[sub * static_cast<uint32_t>(WN) + nn] = static_cast<float>(dm.y()) * static_cast<float>(mn);

                const uint8_t* qs_half = blk + 16u + (half << 6);
                const sycl::uint4 qv = reinterpret_cast<const sycl::uint4*>(qs_half)[sub];
                const uint32_t sb_lo = (sub & 2u);
                const uint32_t sb_hi = sb_lo + 1u;
                const uint32_t j_off = (sub & 1u) << 2;
                const uint32_t b_lo_base = (sb_lo * 8u + j_off) * static_cast<uint32_t>(WN) + nn;
                const uint32_t b_hi_base = (sb_hi * 8u + j_off) * static_cast<uint32_t>(WN) + nn;
                bw[b_lo_base + 0u * static_cast<uint32_t>(WN)] = qv.x() & 0x0F0F0F0Fu;
                bw[b_lo_base + 1u * static_cast<uint32_t>(WN)] = qv.y() & 0x0F0F0F0Fu;
                bw[b_lo_base + 2u * static_cast<uint32_t>(WN)] = qv.z() & 0x0F0F0F0Fu;
                bw[b_lo_base + 3u * static_cast<uint32_t>(WN)] = qv.w() & 0x0F0F0F0Fu;
                bw[b_hi_base + 0u * static_cast<uint32_t>(WN)] = (qv.x() >> 4) & 0x0F0F0F0Fu;
                bw[b_hi_base + 1u * static_cast<uint32_t>(WN)] = (qv.y() >> 4) & 0x0F0F0F0Fu;
                bw[b_hi_base + 2u * static_cast<uint32_t>(WN)] = (qv.z() >> 4) & 0x0F0F0F0Fu;
                bw[b_hi_base + 3u * static_cast<uint32_t>(WN)] = (qv.w() >> 4) & 0x0F0F0F0Fu;
            }

            sycl::group_barrier(it.get_group());

            // 3. Hardware 8x16x32 INT8 XMX DPAS across 4 sub-blocks in exact Canonical FMA order (0-ULP!)
            if constexpr (PRE) {
#pragma unroll
                for (int b = 0; b < NB; ++b)
                    mx::joint_matrix_load(sg, bms[b], bp + static_cast<int>(b * 8 * LDBV + cs * 4), LDBV);
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if constexpr (!PRE) mx::joint_matrix_load(sg, bms[0], bp + static_cast<int>(b * 8 * LDBV + cs * 4), LDBV);
                const float ws = wsl[b * WN + cs + lane];
                const float wm = wml[b * WN + cs + lane];
#pragma unroll
                for (int t = 0; t < TPS; ++t) {
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, kTm, kTk, mx::layout::row_major> a;
                    mx::joint_matrix_load(sg, a, ap + static_cast<int>((rs + t * kTm) * LDA + b * 32), LDA);
                    mx::joint_matrix_fill(sg, ci, 0);
                    mx::joint_matrix_mad(sg, ci, a, bms[PRE ? b : 0], ci);
                    const float* xr  = xsl + static_cast<ptrdiff_t>(b * WM + rs + t * kTm);
                    const float* xur = xul + static_cast<ptrdiff_t>(b * WM + rs + t * kTm);
                    int i = 0;
                    mx::joint_matrix_apply(sg, ci, [&](int32_t& c) {
                        acc[t][i] = sycl::fma(ws * xr[i], static_cast<float>(c), sycl::fma(-wm, xur[i], acc[t][i]));
                        ++i;
                    });
                }
            }

            if (k0 + static_cast<uint32_t>(KC) < K) sycl::group_barrier(it.get_group());
        }

        // 4. Masked store (respects both N bounds and dynamic *d_active_m without touching K-loop CFG)
        const uint32_t active_t = (d_active_m != nullptr)
            ? ((*d_active_m < T) ? *d_active_m : T)
            : T;
        const uint32_t col = n0 + static_cast<uint32_t>(cs + lane);
        if (col < N) {
#pragma unroll
            for (int t = 0; t < TPS; ++t) {
#pragma unroll
                for (int i = 0; i < kTm; ++i) {
                    const uint32_t row = m0 + static_cast<uint32_t>(rs + t * kTm + i);
                    if (row < active_t) {
                        float& dst_v = Y[static_cast<size_t>(row) * N + col];
                        dst_v = accumulate ? (dst_v + acc[t][i]) : acc[t][i];
                    }
                }
            }
        }
#endif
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

/// Small-M Zero-SLM 2D Block-Load Xe2 XMX DPAS BF16->FP32 GEMM (T = 5..16, DFlash-2 conv_proj & selector_hidden)
template <int WM, int WN, bool ACC>
struct MgXmxBf16SmallGemmKernel {
    static constexpr int TM = 8, TN = 16, TK = 16;
    static constexpr int SGM = WM / TM;          // 1 (WM=8) or 2 (WM=16)
    static constexpr int SGN = 1;                // 16 cols per subgroup
    static constexpr int NSG_N = WN / (TN * SGN); // 4 (WN=64) or 8 (WN=128)
    static constexpr uint32_t WG = static_cast<uint32_t>(NSG_N) * 16u;
    static constexpr int KC = 32;

    using bf16_t = sycl::ext::oneapi::bfloat16;

    const bf16_t* X_bf16; // [T, K] row-major
    const bf16_t* W_bf16; // [N, K] row-major (loaded as [K, N] col-major)
    float* Y;             // [T, N] row-major
    int64_t T, N, K;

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
        namespace ix = sycl::ext::intel::experimental::matrix;

        const auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int64_t wn0 = static_cast<int64_t>(it.get_group(0)) * WN;
        const int64_t n0 = wn0 + static_cast<int64_t>(sgid) * TN;
        if (n0 >= N) return;
        const int64_t bn = sycl::min(n0, N - TN);

        const auto gx = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(const_cast<bf16_t*>(X_bf16));
        const auto gw = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(const_cast<bf16_t*>(W_bf16));
        const auto gy = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(Y);

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c[SGM];
#pragma unroll
        for (int i = 0; i < SGM; ++i) {
            if constexpr (!ACC) {
                mx::joint_matrix_fill(sg, c[i], 0.0f);
            } else {
                ix::joint_matrix_load_checked(sg, c[i], gy, N, mx::layout::row_major, T, N,
                                              static_cast<int64_t>(i) * TM, n0);
            }
        }

        const bool full_m = (WM <= T);
        for (int64_t k0 = 0; k0 < K; k0 += KC) {
            mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, TM, TK, mx::layout::row_major> a0[SGM], a1[SGM];
            mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, mx::layout::col_major> b0, b1;
#pragma unroll
            for (int i = 0; i < SGM; ++i) {
                const int64_t r = static_cast<int64_t>(i) * TM;
                if (full_m) mx::joint_matrix_load(sg, a0[i], gx + r * K + k0, K);
                else ix::joint_matrix_load_checked(sg, a0[i], gx, K, T, K, r, k0);
            }
            mx::joint_matrix_load(sg, b0, gw + bn * K + k0, K);
#pragma unroll
            for (int i = 0; i < SGM; ++i) {
                const int64_t r = static_cast<int64_t>(i) * TM;
                if (full_m) mx::joint_matrix_load(sg, a1[i], gx + r * K + k0 + TK, K);
                else ix::joint_matrix_load_checked(sg, a1[i], gx, K, T, K, r, k0 + TK);
            }
#pragma unroll
            for (int i = 0; i < SGM; ++i) mx::joint_matrix_mad(sg, c[i], a0[i], b0, c[i]);
            mx::joint_matrix_load(sg, b1, gw + bn * K + k0 + TK, K);
#pragma unroll
            for (int i = 0; i < SGM; ++i) mx::joint_matrix_mad(sg, c[i], a1[i], b1, c[i]);
        }

#pragma unroll
        for (int i = 0; i < SGM; ++i) {
            if (full_m && n0 + TN <= N) {
                mx::joint_matrix_store(sg, c[i], gy + static_cast<int64_t>(i) * TM * N + n0, N, mx::layout::row_major);
            } else {
                ix::joint_matrix_store_checked(sg, c[i], gy, N, mx::layout::row_major, T, N,
                                               static_cast<int64_t>(i) * TM, n0);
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

/// Launches Zero-Spill SLM-int2 128B-Coalesced Multi-Column Q4_K dp4a GEMM (T = 2..8, optional W2/Y2 pair fusion, optional d_active_m).
/// Selects optimal RPerSg (1 for narrow wk+wv, 2 for medium wo/ffn_down/wq+wgate, 3 for large ffn_gate+up/lm_head)
/// while guaranteeing strict 0-ULP parity with M=1 Q4kGemvCoalescedDp4aKernel.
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
    const size_t rows_all = static_cast<size_t>(N) * n_mat;

    auto dispatch = [&](auto max_t_tag) {
        constexpr int MT = decltype(max_t_tag)::value;
        if (rows_all <= 1024u) {
            constexpr size_t wg = 64u;
            const size_t gs = ((rows_all * 16u + wg - 1u) / wg) * wg;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::int2, 1> smem_qs(sycl::range<1>(static_cast<size_t>(MT) * 32u), h);
                sycl::local_accessor<sycl::float2, 1> smem_ds(sycl::range<1>(static_cast<size_t>(MT) * 8u), h);
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               Q4kGemmMultiColDp4aKernel<MT, 1, 64>{W1, W2, d_xq81, Y1, Y2, d_active_m, T, N, K, acc, smem_qs, smem_ds});
            });
        } else if (rows_all <= 8192u) {
            constexpr size_t wg = 256u;
            const size_t sg_per_mat = (static_cast<size_t>(N) + 1u) / 2u;
            const size_t gs = ((sg_per_mat * n_mat * 16u + wg - 1u) / wg) * wg;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::int2, 1> smem_qs(sycl::range<1>(static_cast<size_t>(MT) * 32u), h);
                sycl::local_accessor<sycl::float2, 1> smem_ds(sycl::range<1>(static_cast<size_t>(MT) * 8u), h);
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               Q4kGemmMultiColDp4aKernel<MT, 2, 256>{W1, W2, d_xq81, Y1, Y2, d_active_m, T, N, K, acc, smem_qs, smem_ds});
            });
        } else {
            constexpr size_t wg = 256u;
            const size_t sg_per_mat = (static_cast<size_t>(N) + 2u) / 3u;
            const size_t gs = ((sg_per_mat * n_mat * 16u + wg - 1u) / wg) * wg;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::int2, 1> smem_qs(sycl::range<1>(static_cast<size_t>(MT) * 32u), h);
                sycl::local_accessor<sycl::float2, 1> smem_ds(sycl::range<1>(static_cast<size_t>(MT) * 8u), h);
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               Q4kGemmMultiColDp4aKernel<MT, 3, 256>{W1, W2, d_xq81, Y1, Y2, d_active_m, T, N, K, acc, smem_qs, smem_ds});
            });
        }
    };

    if (T <= 4u && d_active_m == nullptr) {
        dispatch(std::integral_constant<int, 4>{});
    } else if (T <= 8u) {
        dispatch(std::integral_constant<int, 8>{});
    } else {
        dispatch(std::integral_constant<int, 16>{});
    }
}

/// Phase MG-5 On-the-Fly VNNI INT8 XMX Q4_K GEMM launcher (strict 0-ULP identical to M=1!):
///   * Variant selector (override < 0 => auto):
///     0: WM=8,  WN=128, WG=128 (Verify M=2..8, large/medium N)
///     1: WM=8,  WN=64,  WG=64  (Verify M=2..8, small N <= 512)
///     2: WM=8,  WN=32,  WG=32  (Verify M=2..8, very small N <= 256)
///     3: WM=16, WN=128, WG=128 (Verify M=9..16, large/medium N)
///     4: WM=16, WN=64,  WG=64  (Verify M=9..16, small N <= 512)
///     5: WM=16, WN=32,  WG=32  (Verify M=9..16, very small N <= 256)
///     6: WM=32, WN=128, WG=256 (Intermediate T=17..32)
///     7: WM=64, WN=128, WG=256 (Prefill T>=33, 31 KiB SLM -> 4 WGs/Xe2-core)
///     8: WM=128,WN=128, WG=512 (Prefill large T>=128, 42 KiB SLM -> 3 WGs/Xe2-core)
inline void launch_mg_q4k_vnni_xmx_variant(sycl::queue& q,
                                           const uint8_t* W1, const uint8_t* W2,
                                           const detail_mg_q::MgQ81Block* d_xq81,
                                           float* Y1, float* Y2,
                                           uint32_t T, uint32_t N, uint32_t K,
                                           bool accumulate,
                                           const uint32_t* d_active_m,
                                           int variant) {
    using namespace detail_mg_q;
    const int32_t acc = accumulate ? 1 : 0;
    const uint32_t n_mat = (W2 != nullptr) ? 2u : 1u;
    auto run_ker = [&](auto ker_tag) {
        using Ker = decltype(ker_tag);
        const uint32_t tiles_m = (T + static_cast<uint32_t>(Ker::WM) - 1u) / static_cast<uint32_t>(Ker::WM);
        const uint32_t tiles_n = (N + static_cast<uint32_t>(Ker::WN) - 1u) / static_cast<uint32_t>(Ker::WN);
        const size_t n_wg = static_cast<size_t>(n_mat) * static_cast<size_t>(tiles_m) * static_cast<size_t>(tiles_n);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(Ker::LOCAL)), h);
            h.parallel_for(sycl::nd_range<1>(n_wg * static_cast<size_t>(Ker::WG), static_cast<size_t>(Ker::WG)),
                           Ker{W1, W2, d_xq81, Y1, Y2, d_active_m, T, N, K, tiles_m, tiles_n, acc, lm});
        });
    };

    switch (variant) {
        case 0: run_ker(MgQ4kVnniXmxInt8Kernel<8, 128, 128, true>{}); break;
        case 1: run_ker(MgQ4kVnniXmxInt8Kernel<8, 64, 64, true>{}); break;
        case 2: run_ker(MgQ4kVnniXmxInt8Kernel<8, 32, 32, true>{}); break;
        case 3: run_ker(MgQ4kVnniXmxInt8Kernel<16, 128, 128, true>{}); break;
        case 4: run_ker(MgQ4kVnniXmxInt8Kernel<16, 64, 64, true>{}); break;
        case 5: run_ker(MgQ4kVnniXmxInt8Kernel<16, 32, 32, true>{}); break;
        case 6: run_ker(MgQ4kVnniXmxInt8Kernel<32, 128, 256, true>{}); break;
        case 8: run_ker(MgQ4kVnniXmxInt8Kernel<128, 128, 512, true>{}); break;
        case 7:
        default: run_ker(MgQ4kVnniXmxInt8Kernel<64, 128, 256, true>{}); break;
    }
}

inline void launch_mg_q4k_vnni_xmx(sycl::queue& q,
                                   const uint8_t* W1, const uint8_t* W2,
                                   const detail_mg_q::MgQ81Block* d_xq81,
                                   float* Y1, float* Y2,
                                   uint32_t T, uint32_t N, uint32_t K,
                                   bool accumulate = false,
                                   const uint32_t* d_active_m = nullptr) {
    const uint32_t rows_all = (W2 != nullptr) ? (2u * N) : N;
    int var = 7;
    if (T <= 8u) {
        if (rows_all <= 512u) var = 2;      // WN=32, WG=32 -> 16 WGs for wk+wv (512 rows)
        else if (rows_all <= 1024u) var = 1; // WN=64, WG=64
        else var = 0;                        // WN=128, WG=128
    } else if (T <= 16u) {
        if (rows_all <= 512u) var = 5;      // WN=32, WG=32
        else if (rows_all <= 1024u) var = 4; // WN=64, WG=64
        else var = 3;                        // WN=128, WG=128
    } else if (T <= 32u) {
        var = 6;                             // WM=32, WN=128, WG=256
    } else if (T >= 128u && rows_all >= 2048u) {
        var = 8;                             // WM=128, WN=128, WG=512 (halves GDDR6 weight re-reads on large Prefill!)
    } else {
        var = 7;                             // WM=64, WN=128, WG=256 (31 KiB SLM, 4 WGs/Xe2-core)
    }
    launch_mg_q4k_vnni_xmx_variant(q, W1, W2, d_xq81, Y1, Y2, T, N, K, accumulate, d_active_m, var);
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
        if (T <= 8u) {
            const size_t n_wg = (static_cast<size_t>(N) + 63u) / 64u;
            if (!accumulate) {
                using Ker = MgXmxBf16SmallGemmKernel<8, 64, false>;
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(n_wg * Ker::WG, Ker::WG), Ker{xb, wb, Y, T, N, K});
                });
            } else {
                using Ker = MgXmxBf16SmallGemmKernel<8, 64, true>;
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(n_wg * Ker::WG, Ker::WG), Ker{xb, wb, Y, T, N, K});
                });
            }
        } else if (T <= 16u) {
            const size_t n_wg = (static_cast<size_t>(N) + 63u) / 64u;
            if (!accumulate) {
                using Ker = MgXmxBf16SmallGemmKernel<16, 64, false>;
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(n_wg * Ker::WG, Ker::WG), Ker{xb, wb, Y, T, N, K});
                });
            } else {
                using Ker = MgXmxBf16SmallGemmKernel<16, 64, true>;
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(n_wg * Ker::WG, Ker::WG), Ker{xb, wb, Y, T, N, K});
                });
            }
        } else if (T >= 96u) {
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

/// Unified linear projection dispatch (Phase MG-5):
///   * T == 1: hardware dp4a Q4_K GEMV (Canonical 32-elem reduction, 0-ULP) or direct quantized SIMD16 GEMV
///   * Q4_K + d_xq81 + (K % 256 == 0) for ANY T >= 2 (M=2..16 Verify/Draft AND T>=17 Zero-Scratch Prefill!):
///       - Intel Xe2 INT8 XMX: on-the-fly SLM VNNI INT8 XMX (`MgQ4kVnniXmxInt8Kernel`, 0-ULP, 0 B BF16 scratch!)
///       - Non-XMX fallback: multi-column dp4a (0-ULP)
///   * Native BF16 weights (DFlash-2 conv_proj / selector_hidden):
///       - T >= 5 with BF16 XMX + x_bf16 scratch -> `MgXmxBf16SmallGemmKernel` / `MgXmxBf16DirectGemmKernel`
///       - T <= 4 (or non-XMX) -> coalesced multi-column BF16 kernel
///   * Non-Q4_K quantized weights (custom GGUFs): GPU dequant -> XMX BF16 GEMM (T >= 64) or per-token GEMV.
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
    // Phase MG-5: On-the-fly VNNI INT8 XMX for ALL Q4_K projections (T = 2..16 Verify/Draft & T >= 17 Zero-Scratch Prefill!)
    if (gtype == kMgGgmlQ4_K && (K % 256u) == 0u && d_xq81 != nullptr) {
        if (detail_mg_q::mg_device_supports_int8_xmx_cached(q.get_device())) {
            launch_mg_q4k_vnni_xmx(q, W, nullptr, d_xq81, Y, nullptr, T, N, K, accumulate, d_active_m);
            return;
        }
        // Non-XMX fallback: slice into <=16-token Canonical dp4a passes
        if (T <= 16u) {
            launch_mg_q4k_gemm_multicol_dp4a(q, W, nullptr, d_xq81, Y, nullptr, T, N, K, accumulate, d_active_m);
            return;
        }
        const size_t q8_stride = static_cast<size_t>(K >> 5);
        for (uint32_t t0 = 0u; t0 < T; t0 += 16u) {
            const uint32_t tc = (t0 + 16u <= T) ? 16u : (T - t0);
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
    // Native BF16 weights: route T >= 5 to direct XMX BF16 GEMM (0 B weight scratch, cuts DFlash-2 conv_proj ~2x!)
    if (gtype == kMgGgmlBF16) {
        if (T >= 5u && d_active_m == nullptr && (d_x_bf16_pre != nullptr || d_x_bf16_scratch != nullptr) &&
            detail_mg_q::mg_device_supports_bf16_xmx_cached(q.get_device()) && N >= 16u && (K % 32u) == 0u) {
            launch_mg_bf16_gemm(q, reinterpret_cast<const uint16_t*>(W), X, Y, T, N, K, accumulate,
                                d_x_bf16_pre, d_x_bf16_scratch);
            return;
        }
        if (T <= 8u && d_active_m == nullptr) {
            launch_mg_bf16_gemm_multicol(q, reinterpret_cast<const uint16_t*>(W), X, Y, T, N, K, accumulate);
            return;
        }
        if (T >= 16u) {
            launch_mg_bf16_gemm(q, reinterpret_cast<const uint16_t*>(W), X, Y, T, N, K, accumulate,
                                d_x_bf16_pre, d_x_bf16_scratch);
            return;
        }
    }
    // Non-Q4_K quantized full-weight BF16 expansion fallback -> XMX GEMM (custom GGUFs only, T >= 64u)
    const size_t need_elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (T >= 64u && d_bf16_scratch != nullptr && need_elems <= bf16_scratch_elems) {
        if (launch_mg_dequant_to_bf16(q, W, gtype, d_bf16_scratch, N, K)) {
            launch_mg_bf16_gemm(q, d_bf16_scratch, X, Y, T, N, K, accumulate,
                                d_x_bf16_pre, d_x_bf16_scratch);
            return;
        }
    }
    // Fallback per-token quantized GEMV (synthetic non-Q4_K / small-K models)
    const size_t q8_stride = static_cast<size_t>(K >> 5);
    for (uint32_t t = 0u; t < T; ++t) {
        const detail_mg_q::MgQ81Block* xqt = (d_xq81 != nullptr) ? (d_xq81 + static_cast<size_t>(t) * q8_stride) : nullptr;
        launch_mg_gemv_t1(q, W, gtype, X + static_cast<size_t>(t) * K, Y + static_cast<size_t>(t) * N, N, K, accumulate, xqt);
    }
}

/// Fused dual-matrix Multi-Column / Prefill GEMM (T >= 2, same X/Xq, same [N, K]) -> 1 launch & shared SLM/L2 Xq!
inline void launch_mg_gemm_multicol_pair(sycl::queue& q,
                                         const uint8_t* W1, uint32_t gtype1, float* Y1,
                                         const uint8_t* W2, uint32_t gtype2, float* Y2,
                                         const float* X, uint32_t T, uint32_t N, uint32_t K,
                                         const detail_mg_q::MgQ81Block* d_xq81 = nullptr,
                                         const uint32_t* d_active_m = nullptr,
                                         uint16_t* d_bf16_scratch = nullptr,
                                         size_t bf16_scratch_elems = 0u,
                                         const uint16_t* d_x_bf16_pre = nullptr,
                                         uint16_t* d_x_bf16_scratch = nullptr) {
    if (T >= 2u && gtype1 == kMgGgmlQ4_K && gtype2 == kMgGgmlQ4_K &&
        (K % 256u) == 0u && d_xq81 != nullptr) {
        if (detail_mg_q::mg_device_supports_int8_xmx_cached(q.get_device())) {
            launch_mg_q4k_vnni_xmx(q, W1, W2, d_xq81, Y1, Y2, T, N, K, false, d_active_m);
            return;
        }
        if (T <= 16u) {
            launch_mg_q4k_gemm_multicol_dp4a(q, W1, W2, d_xq81, Y1, Y2, T, N, K, false, d_active_m);
            return;
        }
    }
    launch_mg_linear(q, W1, gtype1, X, Y1, T, N, K, d_bf16_scratch, bf16_scratch_elems, false, d_xq81, d_x_bf16_pre, d_x_bf16_scratch, d_active_m);
    launch_mg_linear(q, W2, gtype2, X, Y2, T, N, K, d_bf16_scratch, bf16_scratch_elems, false, d_xq81, d_x_bf16_pre, d_x_bf16_scratch, d_active_m);
}

} // namespace archi_mg::kernels
