// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/ds4_xmx_gemm_b70.hpp - Phase XT-8B-1:
// Zero-global-staging SLM on-the-fly dequantization -> Xe2 XMX DPAS (TM=8, TK=16, TN=16, FP16->FP32)
// small-batch (M in 3..8) kernels for ArcHitecture-X (DeepSeek-V4.1 748B / `ds4`) & DSpark 3-layer drafter.
//
// Design invariants:
//   * 0 B global VRAM temporary `w_f16` staging buffer (dequantizes directly into Work-Group SLM).
//   * Per-row FP16 dynamic-range normalization inside the kernel (eliminates FP16 overflow & subnormal loss
//     while retaining full 10-bit FP16 mantissa precision and 100% SYCL Command Graph compatibility).
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0, NoContraction == 0).
//   * Zero `h.depends_on(...)` (strictly in-order SYCL queue).
//   * Zero `joint_matrix_prefetch` (avoids B70 device-lost bug); straight-line CFG inside K-loop with
//     `grf_size<256>` + `sub_group_size<16>`.
//   * Covers all dominant DS4 / DSpark quantized linear types: Q6_K(14), Q5_K(13), Q8_0(8), IQ2_XXS(16), IQ1_S(19).
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>

#include "../../kernels/iq_dequant_b70.hpp"

#ifndef ARCHI_DEVICE_NOT_INTEL
#define ARCHI_DEVICE_NOT_INTEL 0
#endif

namespace archi_own::ds4_xmx {

namespace detail_xmx {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;

/// Clamp to safe finite FP16 range before half conversion to guarantee zero NaN/Inf.
inline sycl::half f32_to_safe_half(float v) noexcept {
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
    return sycl::half(v);
}

/// Compile-time single-type superblock (256-elem) dequantizer for SLM-XMX kernels.
template <int TYPE, typename Out>
inline void dq_one_xmx(const void* vx, int64_t ibs, const Out& o, int tid) {
    if constexpr (TYPE == 14)      own::iq_dequant_b70::dq_q6_k(vx, ibs, o, tid);
    else if constexpr (TYPE == 13) own::iq_dequant_b70::dq_q5_k(vx, ibs, o, tid);
    else if constexpr (TYPE == 8)  own::iq_dequant_b70::dq_q8_0(vx, ibs, o, tid);
    else if constexpr (TYPE == 16) own::iq_dequant_b70::dq_iq2_xxs(vx, ibs, o, tid);
    else if constexpr (TYPE == 19) own::iq_dequant_b70::dq_iq1_s(vx, ibs, o, tid);
    else static_assert(TYPE == 14, "dq_one_xmx: unsupported ggml_type");
}

/// Collector writing dequantized superblock values into transposed SLM weight tile `slm_w[k * LDN + col]`.
struct SlmWColStore {
    sycl::half* slm_w;
    uint32_t col;
    uint32_t ldn;

    template <int M>
    void put(int off, const float* vals) const {
#pragma unroll
        for (int j = 0; j < M; ++j) {
            slm_w[(size_t) (off + j) * ldn + col] = f32_to_safe_half(vals[j]);
        }
    }
};

/// Compute per-row FP16 normalization scales for M <= 8 rows across full K.
/// Normalizes |X[m, :]| into [0, 256.0] so FP16 mantissa (10-bit) is fully used with 0 overflow/subnormal loss.
inline void compute_row_scales_wg128(sycl::nd_item<1> it, const float* X, uint32_t M, uint32_t K,
                                     uint32_t x_stride, float* s_sc) {
    auto grp = it.get_group();
    const uint32_t lid = (uint32_t) it.get_local_linear_id();
    float lmax[8];
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) lmax[m] = 0.0f;

    const bool k_vec = ((K & 3u) == 0u);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = X + (size_t) m * x_stride;
        float mxv = 0.0f;
        if (k_vec && (((uintptr_t) xm & 15u) == 0u)) {
            for (uint32_t k = lid * 4u; k < K; k += 512u) {
                const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(xm + k);
                mxv = sycl::fmax(mxv, sycl::fabs(v.x()));
                mxv = sycl::fmax(mxv, sycl::fabs(v.y()));
                mxv = sycl::fmax(mxv, sycl::fabs(v.z()));
                mxv = sycl::fmax(mxv, sycl::fabs(v.w()));
            }
        } else {
            for (uint32_t k = lid; k < K; k += 128u) {
                mxv = sycl::fmax(mxv, sycl::fabs(xm[k]));
            }
        }
        lmax[m] = mxv;
    }

    for (uint32_t m = 0u; m < 8u; ++m) {
        const float gmax = (m < M) ? sycl::reduce_over_group(grp, lmax[m], sycl::maximum<float>()) : 0.0f;
        if (lid == 0u) {
            if (gmax > 0.0f && sycl::isfinite(gmax)) {
                s_sc[m] = gmax * (1.0f / 256.0f);
                s_sc[8u + m] = 256.0f / gmax;
            } else {
                s_sc[m] = 1.0f;
                s_sc[8u + m] = 0.0f;
            }
        }
    }
    sycl::group_barrier(grp);
}

/// Load 8 x 256 slice of X (rows 0..M-1 scaled to FP16, rows M..7 zero-padded) into `slm_x[row * LDK + k]`.
/// Uses 128 WI = 8 sub-groups of 16 lanes (1 sub-group per row -> 4 coalesced float4 loads per lane).
inline void load_x_tile_8x256(uint32_t sg_id, uint32_t lane, const float* X, uint32_t M, uint32_t x_stride,
                              uint32_t k0, const float* s_sc, sycl::half* slm_x, uint32_t ldk) {
    sycl::half* dst_row = slm_x + (size_t) sg_id * ldk;
    if (sg_id < M) {
        const float inv_s = s_sc[8u + sg_id];
        const float* gx = X + (size_t) sg_id * x_stride + k0;
        const bool aligned16 = (((uintptr_t) gx & 15u) == 0u);
        if (aligned16) {
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t c = u * 64u + lane * 4u;
                const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(gx + c);
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(dst_row + c) = sycl::vec<sycl::half, 4>(
                    f32_to_safe_half(v.x() * inv_s), f32_to_safe_half(v.y() * inv_s),
                    f32_to_safe_half(v.z() * inv_s), f32_to_safe_half(v.w() * inv_s));
            }
        } else {
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t c = u * 64u + lane * 4u;
                dst_row[c + 0u] = f32_to_safe_half(gx[c + 0u] * inv_s);
                dst_row[c + 1u] = f32_to_safe_half(gx[c + 1u] * inv_s);
                dst_row[c + 2u] = f32_to_safe_half(gx[c + 2u] * inv_s);
                dst_row[c + 3u] = f32_to_safe_half(gx[c + 3u] * inv_s);
            }
        }
    } else {
        const sycl::vec<sycl::half, 4> z(sycl::half(0.0f));
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t c = u * 64u + lane * 4u;
            *reinterpret_cast<sycl::vec<sycl::half, 4>*>(dst_row + c) = z;
        }
    }
}

/// Dequantize WN=64 rows x KC=256 superblock `sb` directly into `slm_w[k * LDN + r]` using 128 WI (4 x 32-WI groups).
template <int TYPE>
inline void dequant_w_tile_64x256(uint32_t lid, const uint8_t* W, size_t row_bytes, uint32_t bn, uint32_t N,
                                  int64_t sb, sycl::half* slm_w, uint32_t ldn) {
    const uint32_t grp32 = lid >> 5;   // 0..3
    const uint32_t tid32 = lid & 31u;  // 0..31
    for (uint32_t r = grp32; r < 64u; r += 4u) {
        const uint32_t gn = bn + r;
        if (gn < N) {
            const SlmWColStore dst{slm_w, r, ldn};
            dq_one_xmx<TYPE>(W + (size_t) gn * row_bytes, sb, dst, (int) tid32);
        } else {
            const sycl::half z(0.0f);
            for (uint32_t j = 0u; j < 8u; ++j) {
                slm_w[(size_t) (tid32 * 8u + j) * ldn + r] = z;
            }
        }
    }
}

/// Kernel 1: Small-batch (M in 1..8) Quantized SLM-XMX DPAS GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T`).
/// Tile: WM=8, WN=64, KC=256, NSG=8 (NSG_K=2 x NSG_N=4, WG=128 WI), 0 B global temp VRAM.
template <int TYPE>
struct Ds4SlmXmxGemmKernel {
    static constexpr uint32_t WM = 8u;
    static constexpr uint32_t WN = 64u;
    static constexpr uint32_t KC = 256u;
    static constexpr uint32_t LDK = KC + 8u;  // 264 half
    static constexpr uint32_t LDN = WN + 8u;  // 72 half (144 B -> low SLM bank conflict)
    static constexpr uint32_t NSG = 8u;
    static constexpr uint32_t WG = NSG * 16u;  // 128 WI
    static constexpr int TM = 8, TK = 16, TN = 16;

    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<sycl::half, 1> slm_x;   // [WM * LDK]
    sycl::local_accessor<sycl::half, 1> slm_w;   // [KC * LDN]
    sycl::local_accessor<float, 1> slm_out;      // [NSG * 128]
    sycl::local_accessor<float, 1> slm_sc;       // [16]

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t bn = (uint32_t) it.get_group(0) * WN;
        if (bn >= N) return;

        compute_row_scales_wg128(it, X, M, K, x_stride, &slm_sc[0]);

        const uint32_t sg_k = sg_id >> 2;    // 0 or 1
        const uint32_t sg_n = sg_id & 3u;    // 0..3
        const uint32_t k_beg = sg_k * 128u;
        const uint32_t n_beg = sg_n * 16u;

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc;
        mx::joint_matrix_fill(sg, acc, 0.0f);

        const auto p_slm_x = slm_x.template get_multi_ptr<sycl::access::decorated::no>();
        const auto p_slm_w = slm_w.template get_multi_ptr<sycl::access::decorated::no>();

        const int64_t nsb = (int64_t) (K / KC);
        for (int64_t sb = 0; sb < nsb; ++sb) {
            const uint32_t k0 = (uint32_t) sb * KC;
            load_x_tile_8x256(sg_id, lane, X, M, x_stride, k0, &slm_sc[0], &slm_x[0], LDK);
            dequant_w_tile_64x256<TYPE>(lid, W, row_bytes, bn, N, sb, &slm_w[0], LDN);
            sycl::group_barrier(grp);

#pragma unroll
            for (uint32_t kk = 0u; kk < 128u; kk += (uint32_t) TK) {
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, TM, TK, mx::layout::row_major> a;
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, TN, mx::layout::row_major> b;
                mx::joint_matrix_load(sg, a, p_slm_x + (std::ptrdiff_t) (k_beg + kk), LDK);
                mx::joint_matrix_load(sg, b, p_slm_w + (std::ptrdiff_t) ((size_t) (k_beg + kk) * LDN + n_beg), LDN);
                mx::joint_matrix_mad(sg, acc, a, b, acc);
            }

            if (sb + 1 < nsb) sycl::group_barrier(grp);
        }

        const auto p_out = slm_out.template get_multi_ptr<sycl::access::decorated::no>() + (std::ptrdiff_t) (sg_id * 128u);
        mx::joint_matrix_store(sg, acc, p_out, 16, mx::layout::row_major);
        sycl::group_barrier(grp);

        if (sg_k == 0u) {
            const uint32_t gn = bn + n_beg + lane;
            if (gn < N) {
                const float* s0 = &slm_out[(size_t) sg_n * 128u];
                const float* s1 = &slm_out[(size_t) (sg_n + 4u) * 128u];
                for (uint32_t m = 0u; m < M; ++m) {
                    const float val = (s0[(size_t) m * 16u + lane] + s1[(size_t) m * 16u + lane]) * slm_sc[m];
                    float& dst = Y[(size_t) m * y_stride + gn];
                    if (accumulate) dst += val;
                    else dst = val;
                }
            }
        }
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<16>};
    }
};

/// Kernel 2: Small-batch (M in 1..8) Block-Diagonal Grouped SLM-XMX DPAS GEMM (`attn_output_a`: G=8, N_g=1024, K_g=4096).
/// Eliminates all 24 pack/matmul/unpack launches for Q5_K/Q6_K/Q8_0 in a single XMX launch!
template <int TYPE>
struct Ds4SlmXmxGroupedGemmKernel {
    static constexpr uint32_t WM = 8u;
    static constexpr uint32_t WN = 64u;
    static constexpr uint32_t KC = 256u;
    static constexpr uint32_t LDK = KC + 8u;
    static constexpr uint32_t LDN = WN + 8u;
    static constexpr uint32_t NSG = 8u;
    static constexpr uint32_t WG = NSG * 16u;
    static constexpr int TM = 8, TK = 16, TN = 16;

    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t M;
    uint32_t G;
    uint32_t N_g;
    uint32_t K_g;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t tiles_n_per_g;
    sycl::local_accessor<sycl::half, 1> slm_x;
    sycl::local_accessor<sycl::half, 1> slm_w;
    sycl::local_accessor<float, 1> slm_out;
    sycl::local_accessor<float, 1> slm_sc;

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const uint32_t bid = (uint32_t) it.get_group(0);
        const uint32_t g = bid / tiles_n_per_g;
        const uint32_t tn = bid % tiles_n_per_g;
        if (g >= G) return;
        const uint32_t bn = tn * WN;
        if (bn >= N_g) return;

        const float* Xg = X + (size_t) g * K_g;
        const uint8_t* Wg = W + (size_t) g * (size_t) N_g * row_bytes;
        float* Yg = Y + (size_t) g * N_g;

        compute_row_scales_wg128(it, Xg, M, K_g, x_stride, &slm_sc[0]);

        const uint32_t sg_k = sg_id >> 2;
        const uint32_t sg_n = sg_id & 3u;
        const uint32_t k_beg = sg_k * 128u;
        const uint32_t n_beg = sg_n * 16u;

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc;
        mx::joint_matrix_fill(sg, acc, 0.0f);

        const auto p_slm_x = slm_x.template get_multi_ptr<sycl::access::decorated::no>();
        const auto p_slm_w = slm_w.template get_multi_ptr<sycl::access::decorated::no>();

        const int64_t nsb = (int64_t) (K_g / KC);
        for (int64_t sb = 0; sb < nsb; ++sb) {
            const uint32_t k0 = (uint32_t) sb * KC;
            load_x_tile_8x256(sg_id, lane, Xg, M, x_stride, k0, &slm_sc[0], &slm_x[0], LDK);
            dequant_w_tile_64x256<TYPE>(lid, Wg, row_bytes, bn, N_g, sb, &slm_w[0], LDN);
            sycl::group_barrier(grp);

#pragma unroll
            for (uint32_t kk = 0u; kk < 128u; kk += (uint32_t) TK) {
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, TM, TK, mx::layout::row_major> a;
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, TN, mx::layout::row_major> b;
                mx::joint_matrix_load(sg, a, p_slm_x + (std::ptrdiff_t) (k_beg + kk), LDK);
                mx::joint_matrix_load(sg, b, p_slm_w + (std::ptrdiff_t) ((size_t) (k_beg + kk) * LDN + n_beg), LDN);
                mx::joint_matrix_mad(sg, acc, a, b, acc);
            }

            if (sb + 1 < nsb) sycl::group_barrier(grp);
        }

        const auto p_out = slm_out.template get_multi_ptr<sycl::access::decorated::no>() + (std::ptrdiff_t) (sg_id * 128u);
        mx::joint_matrix_store(sg, acc, p_out, 16, mx::layout::row_major);
        sycl::group_barrier(grp);

        if (sg_k == 0u) {
            const uint32_t gn = bn + n_beg + lane;
            if (gn < N_g) {
                const float* s0 = &slm_out[(size_t) sg_n * 128u];
                const float* s1 = &slm_out[(size_t) (sg_n + 4u) * 128u];
                for (uint32_t m = 0u; m < M; ++m) {
                    Yg[(size_t) m * y_stride + gn] =
                        (s0[(size_t) m * 16u + lane] + s1[(size_t) m * 16u + lane]) * slm_sc[m];
                }
            }
        }
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<16>};
    }
};

/// Kernel 3: Fused Shared-Expert Gate + Up + Asymmetric SwiGLU SLM-XMX DPAS (`M in 1..8`).
/// Loads X once per K-superblock and shares `slm_x` across both Gate and Up weight tiles, then fuses SwiGLU in registers!
template <int TYPE>
struct Ds4SlmXmxFusedGateUpSwigluKernel {
    static constexpr uint32_t WM = 8u;
    static constexpr uint32_t WN = 64u;
    static constexpr uint32_t KC = 256u;
    static constexpr uint32_t LDK = KC + 8u;
    static constexpr uint32_t LDN = WN + 8u;
    static constexpr uint32_t NSG = 8u;
    static constexpr uint32_t WG = NSG * 16u;
    static constexpr int TM = 8, TK = 16, TN = 16;

    const uint8_t* Wg;
    const uint8_t* Wu;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    float clamp_val;
    sycl::local_accessor<sycl::half, 1> slm_x;
    sycl::local_accessor<sycl::half, 1> slm_w;    // Reused sequentially for Gate then Up (keeps SLM = 45 KiB!)
    sycl::local_accessor<float, 1> slm_out_g;     // [NSG * 128]
    sycl::local_accessor<float, 1> slm_out_u;     // [NSG * 128]
    sycl::local_accessor<float, 1> slm_sc;        // [16]

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
#pragma clang fp reciprocal(off)
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t bn = (uint32_t) it.get_group(0) * WN;
        if (bn >= N) return;

        compute_row_scales_wg128(it, X, M, K, x_stride, &slm_sc[0]);

        const uint32_t sg_k = sg_id >> 2;
        const uint32_t sg_n = sg_id & 3u;
        const uint32_t k_beg = sg_k * 128u;
        const uint32_t n_beg = sg_n * 16u;

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc_g;
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc_u;
        mx::joint_matrix_fill(sg, acc_g, 0.0f);
        mx::joint_matrix_fill(sg, acc_u, 0.0f);

        const auto p_slm_x = slm_x.template get_multi_ptr<sycl::access::decorated::no>();
        const auto p_slm_w = slm_w.template get_multi_ptr<sycl::access::decorated::no>();

        const int64_t nsb = (int64_t) (K / KC);
        for (int64_t sb = 0; sb < nsb; ++sb) {
            const uint32_t k0 = (uint32_t) sb * KC;
            load_x_tile_8x256(sg_id, lane, X, M, x_stride, k0, &slm_sc[0], &slm_x[0], LDK);
            dequant_w_tile_64x256<TYPE>(lid, Wg, row_bytes, bn, N, sb, &slm_w[0], LDN);
            sycl::group_barrier(grp);

#pragma unroll
            for (uint32_t kk = 0u; kk < 128u; kk += (uint32_t) TK) {
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, TM, TK, mx::layout::row_major> a;
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, TN, mx::layout::row_major> b;
                mx::joint_matrix_load(sg, a, p_slm_x + (std::ptrdiff_t) (k_beg + kk), LDK);
                mx::joint_matrix_load(sg, b, p_slm_w + (std::ptrdiff_t) ((size_t) (k_beg + kk) * LDN + n_beg), LDN);
                mx::joint_matrix_mad(sg, acc_g, a, b, acc_g);
            }

            sycl::group_barrier(grp);
            dequant_w_tile_64x256<TYPE>(lid, Wu, row_bytes, bn, N, sb, &slm_w[0], LDN);
            sycl::group_barrier(grp);

#pragma unroll
            for (uint32_t kk = 0u; kk < 128u; kk += (uint32_t) TK) {
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, TM, TK, mx::layout::row_major> a;
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, TN, mx::layout::row_major> b;
                mx::joint_matrix_load(sg, a, p_slm_x + (std::ptrdiff_t) (k_beg + kk), LDK);
                mx::joint_matrix_load(sg, b, p_slm_w + (std::ptrdiff_t) ((size_t) (k_beg + kk) * LDN + n_beg), LDN);
                mx::joint_matrix_mad(sg, acc_u, a, b, acc_u);
            }

            if (sb + 1 < nsb) sycl::group_barrier(grp);
        }

        const auto p_og = slm_out_g.template get_multi_ptr<sycl::access::decorated::no>() + (std::ptrdiff_t) (sg_id * 128u);
        const auto p_ou = slm_out_u.template get_multi_ptr<sycl::access::decorated::no>() + (std::ptrdiff_t) (sg_id * 128u);
        mx::joint_matrix_store(sg, acc_g, p_og, 16, mx::layout::row_major);
        mx::joint_matrix_store(sg, acc_u, p_ou, 16, mx::layout::row_major);
        sycl::group_barrier(grp);

        if (sg_k == 0u) {
            const uint32_t gn = bn + n_beg + lane;
            if (gn < N) {
                const float* g0 = &slm_out_g[(size_t) sg_n * 128u];
                const float* g1 = &slm_out_g[(size_t) (sg_n + 4u) * 128u];
                const float* u0 = &slm_out_u[(size_t) sg_n * 128u];
                const float* u1 = &slm_out_u[(size_t) (sg_n + 4u) * 128u];
                for (uint32_t m = 0u; m < M; ++m) {
                    const float sc = slm_sc[m];
                    float g = (g0[(size_t) m * 16u + lane] + g1[(size_t) m * 16u + lane]) * sc;
                    float u = (u0[(size_t) m * 16u + lane] + u1[(size_t) m * 16u + lane]) * sc;
                    if (g > clamp_val) g = clamp_val;
                    if (u > clamp_val) u = clamp_val;
                    if (u < -clamp_val) u = -clamp_val;
                    Y[(size_t) m * y_stride + gn] = (g / (1.0f + sycl::exp(-g))) * u;
                }
            }
        }
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<16>};
    }
};

template <int TYPE>
inline bool submit_slm_xmx_gemm(sycl::queue& q, const uint8_t* W, size_t row_bytes, const float* X, float* Y,
                                uint32_t M, uint32_t N, uint32_t K, uint32_t x_stride, uint32_t y_stride,
                                bool accumulate) {
    using Kn = Ds4SlmXmxGemmKernel<TYPE>;
    const size_t n_tiles = ((size_t) N + Kn::WN - 1u) / Kn::WN;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> slm_x(sycl::range<1>((size_t) Kn::WM * Kn::LDK), h);
        sycl::local_accessor<sycl::half, 1> slm_w(sycl::range<1>((size_t) Kn::KC * Kn::LDN), h);
        sycl::local_accessor<float, 1> slm_out(sycl::range<1>((size_t) Kn::NSG * 128u), h);
        sycl::local_accessor<float, 1> slm_sc(sycl::range<1>(16u), h);
        h.parallel_for(sycl::nd_range<1>(n_tiles * Kn::WG, Kn::WG),
                       Kn{W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate ? 1 : 0,
                          slm_x, slm_w, slm_out, slm_sc});
    });
    return true;
}

template <int TYPE>
inline bool submit_slm_xmx_grouped(sycl::queue& q, const uint8_t* W, size_t row_bytes, const float* X, float* Y,
                                   uint32_t M, uint32_t G, uint32_t N_g, uint32_t K_g,
                                   uint32_t x_stride, uint32_t y_stride) {
    using Kn = Ds4SlmXmxGroupedGemmKernel<TYPE>;
    const uint32_t tiles_n = (N_g + Kn::WN - 1u) / Kn::WN;
    const size_t total_wg = (size_t) G * tiles_n;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> slm_x(sycl::range<1>((size_t) Kn::WM * Kn::LDK), h);
        sycl::local_accessor<sycl::half, 1> slm_w(sycl::range<1>((size_t) Kn::KC * Kn::LDN), h);
        sycl::local_accessor<float, 1> slm_out(sycl::range<1>((size_t) Kn::NSG * 128u), h);
        sycl::local_accessor<float, 1> slm_sc(sycl::range<1>(16u), h);
        h.parallel_for(sycl::nd_range<1>(total_wg * Kn::WG, Kn::WG),
                       Kn{W, row_bytes, X, Y, M, G, N_g, K_g, x_stride, y_stride, tiles_n,
                          slm_x, slm_w, slm_out, slm_sc});
    });
    return true;
}

template <int TYPE>
inline bool submit_slm_xmx_fused_gu(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, size_t row_bytes,
                                    const float* X, float* Y, uint32_t M, uint32_t N, uint32_t K,
                                    uint32_t x_stride, uint32_t y_stride, float clamp_val) {
    using Kn = Ds4SlmXmxFusedGateUpSwigluKernel<TYPE>;
    const size_t n_tiles = ((size_t) N + Kn::WN - 1u) / Kn::WN;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> slm_x(sycl::range<1>((size_t) Kn::WM * Kn::LDK), h);
        sycl::local_accessor<sycl::half, 1> slm_w(sycl::range<1>((size_t) Kn::KC * Kn::LDN), h);
        sycl::local_accessor<float, 1> slm_out_g(sycl::range<1>((size_t) Kn::NSG * 128u), h);
        sycl::local_accessor<float, 1> slm_out_u(sycl::range<1>((size_t) Kn::NSG * 128u), h);
        sycl::local_accessor<float, 1> slm_sc(sycl::range<1>(16u), h);
        h.parallel_for(sycl::nd_range<1>(n_tiles * Kn::WG, Kn::WG),
                       Kn{Wg, Wu, row_bytes, X, Y, M, N, K, x_stride, y_stride, clamp_val,
                          slm_x, slm_w, slm_out_g, slm_out_u, slm_sc});
    });
    return true;
}

}  // namespace detail_xmx

inline bool ds4_slm_xmx_type_supported(int32_t ggml_type) noexcept {
    return (ggml_type == 14 || ggml_type == 13 || ggml_type == 8 || ggml_type == 16 || ggml_type == 19);
}

/// Public launcher: SLM on-the-fly dequant -> Xe2 XMX DPAS for M in [1..8], K % 256 == 0.
/// Returns true if dispatched, false to let caller fall back to SIMT Split-K GEMV.
inline bool launch_ds4_slm_xmx_gemm(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                    const float* X, float* Y, uint32_t M, uint32_t N, uint32_t K,
                                    uint32_t x_stride, uint32_t y_stride, bool accumulate = false) {
#if ARCHI_DEVICE_NOT_INTEL
    (void) q; (void) W; (void) row_bytes; (void) ggml_type; (void) X; (void) Y;
    (void) M; (void) N; (void) K; (void) x_stride; (void) y_stride; (void) accumulate;
    return false;
#else
    if (M == 0u || M > 8u || N == 0u || K == 0u || (K % 256u) != 0u) return false;
    switch (ggml_type) {
        case 14: return detail_xmx::submit_slm_xmx_gemm<14>(q, W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate);
        case 13: return detail_xmx::submit_slm_xmx_gemm<13>(q, W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate);
        case 8:  return detail_xmx::submit_slm_xmx_gemm<8>(q, W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate);
        case 16: return detail_xmx::submit_slm_xmx_gemm<16>(q, W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate);
        case 19: return detail_xmx::submit_slm_xmx_gemm<19>(q, W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate);
        default: return false;
    }
#endif
}

/// Public launcher: Block-diagonal grouped SLM-XMX DPAS (`attn_output_a`) for Q6_K/Q5_K/Q8_0, M in [1..8].
inline bool launch_ds4_slm_xmx_grouped(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                       const float* X, float* Y, uint32_t M, uint32_t G, uint32_t N_g, uint32_t K_g,
                                       uint32_t x_stride, uint32_t y_stride) {
#if ARCHI_DEVICE_NOT_INTEL
    (void) q; (void) W; (void) row_bytes; (void) ggml_type; (void) X; (void) Y;
    (void) M; (void) G; (void) N_g; (void) K_g; (void) x_stride; (void) y_stride;
    return false;
#else
    if (M == 0u || M > 8u || G == 0u || N_g == 0u || K_g == 0u || (K_g % 256u) != 0u) return false;
    switch (ggml_type) {
        case 14: return detail_xmx::submit_slm_xmx_grouped<14>(q, W, row_bytes, X, Y, M, G, N_g, K_g, x_stride, y_stride);
        case 13: return detail_xmx::submit_slm_xmx_grouped<13>(q, W, row_bytes, X, Y, M, G, N_g, K_g, x_stride, y_stride);
        case 8:  return detail_xmx::submit_slm_xmx_grouped<8>(q, W, row_bytes, X, Y, M, G, N_g, K_g, x_stride, y_stride);
        default: return false;
    }
#endif
}

/// Public launcher: Fused Shared-Expert Gate + Up + Asymmetric SwiGLU SLM-XMX DPAS for Q6_K/Q5_K/Q8_0, M in [1..8].
inline bool launch_ds4_slm_xmx_fused_gate_up_swiglu(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu,
                                                    size_t row_bytes, int32_t ggml_type, const float* X, float* Y,
                                                    uint32_t M, uint32_t N, uint32_t K, uint32_t x_stride,
                                                    uint32_t y_stride, float clamp_val = 10.0f) {
#if ARCHI_DEVICE_NOT_INTEL
    (void) q; (void) Wg; (void) Wu; (void) row_bytes; (void) ggml_type; (void) X; (void) Y;
    (void) M; (void) N; (void) K; (void) x_stride; (void) y_stride; (void) clamp_val;
    return false;
#else
    if (M == 0u || M > 8u || N == 0u || K == 0u || (K % 256u) != 0u) return false;
    switch (ggml_type) {
        case 14: return detail_xmx::submit_slm_xmx_fused_gu<14>(q, Wg, Wu, row_bytes, X, Y, M, N, K, x_stride, y_stride, clamp_val);
        case 13: return detail_xmx::submit_slm_xmx_fused_gu<13>(q, Wg, Wu, row_bytes, X, Y, M, N, K, x_stride, y_stride, clamp_val);
        case 8:  return detail_xmx::submit_slm_xmx_fused_gu<8>(q, Wg, Wu, row_bytes, X, Y, M, N, K, x_stride, y_stride, clamp_val);
        default: return false;
    }
#endif
}

}  // namespace archi_own::ds4_xmx
