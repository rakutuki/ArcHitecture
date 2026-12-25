// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/ds4_xmx_gemm_b70.hpp - Phase XT-8B-1 (v2):
// Zero-global-staging SLM on-the-fly dequantization -> Xe2 XMX DPAS (TM=8, TK=16, TN=16, FP16->FP32)
// small-batch (M in 3..8) kernels for ArcHitecture-X (DeepSeek-V4.1 748B / `ds4`) & DSpark 3-layer drafter.
//
// Design invariants:
//   * 0 B global VRAM temporary `w_f16` staging buffer (dequantizes directly into Work-Group SLM).
//   * WG = 128 (8 SG x 16 lanes), WN = 32, KC = 256:
//     - Fast float4 per-row FP16 dynamic-range normalization inside WG (eliminates FP16 overflow & subnormal
//       loss while retaining full 10-bit FP16 mantissa precision -> cos >= 0.99999 even on nonlinear FusedGU).
//     - All 128 WI dequantize 32 rows x 256 elems in parallel (64 elems/WI) with 4-row coalesced `vec<half, 4>`
//       SLM stores (LDN = 36 half = 72 B -> conflict-free) for Q8_0/Q6_K/Q5_K.
//     - 2 N-tiles x 4 K-splits = 8 SG perform TM=8, TK=16, TN=16 FP16->FP32 DPAS.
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
#include "mxfp4_b70.hpp"

#ifndef ARCHI_DEVICE_NOT_INTEL
#define ARCHI_DEVICE_NOT_INTEL 0
#endif

namespace archi_own::ds4_xmx {

namespace detail_xmx {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;

inline sycl::half f32_to_safe_half(float v) noexcept {
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
    return sycl::half(v);
}

inline void get_q5k_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/// Sink writing dequantized FP32 values into column `col` of FP16 SLM tile `[KC, LDN]`.
struct SlmWColStoreF16 {
    sycl::half* slm_w;
    uint32_t ldn;
    uint32_t col;

    template <int N_ELEMS>
    void put(int offset, const float* vals) const noexcept {
#pragma unroll
        for (int i = 0; i < N_ELEMS; ++i) {
            slm_w[(size_t) (offset + i) * ldn + col] = f32_to_safe_half(vals[i]);
        }
    }
};

/// Fast float4 per-row FP16 dynamic-range scale (slm_sc[0..7]=scale, slm_sc[8..15]=inv_scale).
inline void compute_row_scales_wg128(sycl::group<1> grp, uint32_t lid, const float* X, uint32_t M,
                                     uint32_t K, uint32_t x_stride, float* slm_sc) noexcept {
    const uint32_t k4_cnt = K >> 2;
    for (uint32_t m = 0u; m < 8u; ++m) {
        float lmax = 0.0f;
        if (m < M) {
            const float* row = X + (size_t) m * x_stride;
            for (uint32_t i = lid; i < k4_cnt; i += 128u) {
                const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(row + (size_t) i * 4u);
                const float a0 = sycl::fmax(sycl::fabs(v.x()), sycl::fabs(v.y()));
                const float a1 = sycl::fmax(sycl::fabs(v.z()), sycl::fabs(v.w()));
                lmax = sycl::fmax(lmax, sycl::fmax(a0, a1));
            }
        }
        const float gmax = sycl::reduce_over_group(grp, lmax, sycl::maximum<float>());
        if (lid == 0u) {
            if (m < M && gmax > 0.0f) {
                const float sc = gmax * (1.0f / 256.0f);
                slm_sc[m] = sc;
                slm_sc[8u + m] = 1.0f / sc;
            } else {
                slm_sc[m] = 1.0f;
                slm_sc[8u + m] = 1.0f;
            }
        }
    }
    sycl::group_barrier(grp);
}

/// Cooperative 128-WI load of X[0..M-1, k_off..k_off+255] into slm_x[WM * LDK] as normalized FP16.
inline void load_x_tile_f16_wg128(const float* X, uint32_t M, uint32_t x_stride, uint32_t k_off,
                                  uint32_t lid, uint32_t ldk, const float* slm_inv_sc,
                                  sycl::half* slm_x) noexcept {
    const uint32_t k2 = lid * 2u;
    const sycl::half z = sycl::half(0.0f);
    for (uint32_t m = 0u; m < 8u; ++m) {
        sycl::half* dst = slm_x + (size_t) m * ldk + k2;
        if (m < M) {
            const float inv = slm_inv_sc[m];
            const float* gx = X + (size_t) m * x_stride + k_off + k2;
            dst[0] = f32_to_safe_half(gx[0] * inv);
            dst[1] = f32_to_safe_half(gx[1] * inv);
        } else {
            dst[0] = z;
            dst[1] = z;
        }
    }
}

/// Cooperative 128-WI on-the-fly dequantization of 32 weight rows x 256 elements (superblock `sb`)
/// directly into SLM `[256, LDN]` as FP16 with 4-row coalesced `vec<half, 4>` stores for Q8_0/Q6_K/Q5_K.
template <int TYPE>
inline void dequant_w_tile_32x256_f16_wg128(const uint8_t* W_base, size_t row_bytes, uint32_t bn,
                                            uint32_t N, int64_t sb, uint32_t lid, uint32_t ldn,
                                            sycl::half* slm_w) noexcept {
    const sycl::half z = sycl::half(0.0f);
    if constexpr (TYPE == 8) {
        const uint32_t r4 = (lid >> 4) * 4u;
        const uint32_t lane = lid & 15u;
        const uint32_t qb_sub = lane >> 1;
        const uint32_t half16 = lane & 1u;
        const uint32_t k_off = qb_sub * 32u + half16 * 16u;
        const size_t blk_idx = (size_t) sb * 8u + qb_sub;
        const auto* b0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W_base + (size_t) (bn + r4 + 0u) * row_bytes) + blk_idx) : nullptr;
        const auto* b1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W_base + (size_t) (bn + r4 + 1u) * row_bytes) + blk_idx) : nullptr;
        const auto* b2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W_base + (size_t) (bn + r4 + 2u) * row_bytes) + blk_idx) : nullptr;
        const auto* b3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W_base + (size_t) (bn + r4 + 3u) * row_bytes) + blk_idx) : nullptr;
        const float d0 = b0 ? (float) b0->d : 0.0f;
        const float d1 = b1 ? (float) b1->d : 0.0f;
        const float d2 = b2 ? (float) b2->d : 0.0f;
        const float d3 = b3 ? (float) b3->d : 0.0f;
        const uint32_t qbase = half16 * 16u;
#pragma unroll
        for (uint32_t e = 0u; e < 16u; ++e) {
            const sycl::half v0 = b0 ? f32_to_safe_half(d0 * (float) b0->qs[qbase + e]) : z;
            const sycl::half v1 = b1 ? f32_to_safe_half(d1 * (float) b1->qs[qbase + e]) : z;
            const sycl::half v2 = b2 ? f32_to_safe_half(d2 * (float) b2->qs[qbase + e]) : z;
            const sycl::half v3 = b3 ? f32_to_safe_half(d3 * (float) b3->qs[qbase + e]) : z;
            *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (k_off + e) * ldn + r4) =
                sycl::vec<sycl::half, 4>(v0, v1, v2, v3);
        }
    } else if constexpr (TYPE == 14) {
        const uint32_t r4 = (lid >> 4) * 4u;
        const uint32_t lane = lid & 15u;
        const auto* b0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const own::iq_ggml::block_q6_K*>(W_base + (size_t) (bn + r4 + 0u) * row_bytes) + sb) : nullptr;
        const auto* b1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const own::iq_ggml::block_q6_K*>(W_base + (size_t) (bn + r4 + 1u) * row_bytes) + sb) : nullptr;
        const auto* b2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const own::iq_ggml::block_q6_K*>(W_base + (size_t) (bn + r4 + 2u) * row_bytes) + sb) : nullptr;
        const auto* b3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const own::iq_ggml::block_q6_K*>(W_base + (size_t) (bn + r4 + 3u) * row_bytes) + sb) : nullptr;
        const float d0 = b0 ? (float) b0->d : 0.0f;
        const float d1 = b1 ? (float) b1->d : 0.0f;
        const float d2 = b2 ? (float) b2->d : 0.0f;
        const float d3 = b3 ? (float) b3->d : 0.0f;
#pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int il = (int) lane + 16 * h;
                const int is = 8 * ip + h;
                sycl::half v0[4], v1[4], v2[4], v3[4];
                auto dec4 = [&](const own::iq_ggml::block_q6_K* b, float d, int qi) {
                    if (!b) { v0[qi] = v1[qi] = v2[qi] = v3[qi] = z; return; }
                    const uint8_t ql0 = b->ql[64 * ip + il];
                    const uint8_t ql1 = b->ql[64 * ip + il + 32];
                    const uint8_t qh  = b->qh[32 * ip + il];
                    const int8_t* sc  = b->scales + is;
                    v0[qi] = f32_to_safe_half(d * (float) sc[0] * (float) ((int) ((ql0 & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32));
                    v1[qi] = f32_to_safe_half(d * (float) sc[2] * (float) ((int) ((ql1 & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32));
                    v2[qi] = f32_to_safe_half(d * (float) sc[4] * (float) ((int) ((ql0 >> 4)   | (((qh >> 4) & 3u) << 4)) - 32));
                    v3[qi] = f32_to_safe_half(d * (float) sc[6] * (float) ((int) ((ql1 >> 4)   | (((qh >> 6) & 3u) << 4)) - 32));
                };
                dec4(b0, d0, 0); dec4(b1, d1, 1); dec4(b2, d2, 2); dec4(b3, d3, 3);
                const uint32_t kb = (uint32_t) (128 * ip + il);
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (kb + 0u)  * ldn + r4) = sycl::vec<sycl::half, 4>(v0[0], v0[1], v0[2], v0[3]);
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (kb + 32u) * ldn + r4) = sycl::vec<sycl::half, 4>(v1[0], v1[1], v1[2], v1[3]);
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (kb + 64u) * ldn + r4) = sycl::vec<sycl::half, 4>(v2[0], v2[1], v2[2], v2[3]);
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (kb + 96u) * ldn + r4) = sycl::vec<sycl::half, 4>(v3[0], v3[1], v3[2], v3[3]);
            }
        }
    } else if constexpr (TYPE == 13) {
        const uint32_t r4 = (lid >> 4) * 4u;
        const uint32_t lane = lid & 15u;
        const uint32_t j = lane >> 3;
        const uint32_t l0 = (lane & 7u) * 4u;
        const auto* b0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const own::iq_ggml::block_q5_K*>(W_base + (size_t) (bn + r4 + 0u) * row_bytes) + sb) : nullptr;
        const auto* b1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const own::iq_ggml::block_q5_K*>(W_base + (size_t) (bn + r4 + 1u) * row_bytes) + sb) : nullptr;
        const auto* b2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const own::iq_ggml::block_q5_K*>(W_base + (size_t) (bn + r4 + 2u) * row_bytes) + sb) : nullptr;
        const auto* b3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const own::iq_ggml::block_q5_K*>(W_base + (size_t) (bn + r4 + 3u) * row_bytes) + sb) : nullptr;
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t chunk = j * 2u + p;
            const int is = (int) (chunk * 2u);
            const uint8_t u0 = (uint8_t) (1u << (chunk * 2u));
            const uint8_t u1 = (uint8_t) (2u << (chunk * 2u));
            sycl::half vlo[4][4], vhi[4][4];
            auto dec_q5 = [&](const own::iq_ggml::block_q5_K* b, int qi) {
                if (!b) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) { vlo[k][qi] = z; vhi[k][qi] = z; }
                    return;
                }
                const float dall = (float) b->dm[0];
                const float dmin = (float) b->dm[1];
                uint8_t sc0, m0, sc1, m1;
                get_q5k_scale_min(is, b->scales, sc0, m0);
                get_q5k_scale_min(is + 1, b->scales, sc1, m1);
                const float d0 = dall * (float) sc0, mn0 = dmin * (float) m0;
                const float d1 = dall * (float) sc1, mn1 = dmin * (float) m1;
                const uint8_t* q = b->qs + chunk * 32u + l0;
                const uint8_t* hm = b->qh + l0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint8_t qb = q[k];
                    const uint8_t hb = hm[k];
                    vlo[k][qi] = f32_to_safe_half(d0 * (float) ((qb & 0x0Fu) + ((hb & u0) ? 16u : 0u)) - mn0);
                    vhi[k][qi] = f32_to_safe_half(d1 * (float) ((qb >> 4)    + ((hb & u1) ? 16u : 0u)) - mn1);
                }
            };
            dec_q5(b0, 0); dec_q5(b1, 1); dec_q5(b2, 2); dec_q5(b3, 3);
            const uint32_t off_lo = chunk * 64u + l0;
            const uint32_t off_hi = off_lo + 32u;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (off_lo + k) * ldn + r4) =
                    sycl::vec<sycl::half, 4>(vlo[k][0], vlo[k][1], vlo[k][2], vlo[k][3]);
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (off_hi + k) * ldn + r4) =
                    sycl::vec<sycl::half, 4>(vhi[k][0], vhi[k][1], vhi[k][2], vhi[k][3]);
            }
        }
    } else {
        const uint32_t r_local = lid >> 2;
        const uint32_t q_part = lid & 3u;
        const uint32_t gn = bn + r_local;
        if (gn < N) {
            const uint8_t* w_row = W_base + (size_t) gn * row_bytes;
            const SlmWColStoreF16 sink{slm_w, ldn, r_local};
            const int t0 = (int) (q_part * 8u);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int tid = t0 + dt;
                if constexpr (TYPE == 16) {
                    own::iq_dequant_b70::dq_iq2_xxs(w_row, sb, sink, tid);
                } else if constexpr (TYPE == 19) {
                    own::iq_dequant_b70::dq_iq1_s(w_row, sb, sink, tid);
                }
            }
        } else {
            const uint32_t k0 = q_part * 64u;
            for (uint32_t dk = 0u; dk < 64u; ++dk) {
                slm_w[(size_t) (k0 + dk) * ldn + r_local] = z;
            }
        }
    }
}

// =========================================================================
// Kernel 1: Standard Linear Projection  Y[M, N] = X[M, K] * W[N, K]^T
// =========================================================================
template <int TYPE>
struct Ds4SlmXmxGemmKernel {
    static constexpr uint32_t WM = 8u;
    static constexpr uint32_t WN = 32u;
    static constexpr uint32_t KC = 256u;
    static constexpr uint32_t LDK = KC + 8u;   // 264 half
    static constexpr uint32_t LDN = WN + 4u;   // 36 half (72 B)
    static constexpr uint32_t NSG = 8u;
    static constexpr uint32_t WG = 128u;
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
#if !ARCHI_DEVICE_NOT_INTEL
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t bn = (uint32_t) it.get_group(0) * WN;
        if (bn >= N) return;

        const auto p_sc = slm_sc.template get_multi_ptr<sycl::access::decorated::no>();
        compute_row_scales_wg128(grp, lid, X, M, K, x_stride, p_sc.get());

        const uint32_t n_tile = sg_id >> 2;
        const uint32_t k_part = sg_id & 3u;
        const uint32_t n_beg = n_tile * 16u;
        const uint32_t k_beg = k_part * 64u;

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc;
        mx::joint_matrix_fill(sg, acc, 0.0f);

        const auto p_slm_x = slm_x.template get_multi_ptr<sycl::access::decorated::no>();
        const auto p_slm_w = slm_w.template get_multi_ptr<sycl::access::decorated::no>();
        const int64_t nsb = (int64_t) (K / 256u);

        for (int64_t sb = 0; sb < nsb; ++sb) {
            const uint32_t k0 = (uint32_t) (sb * 256);
            load_x_tile_f16_wg128(X, M, x_stride, k0, lid, LDK, p_sc.get() + 8u, p_slm_x.get());
            dequant_w_tile_32x256_f16_wg128<TYPE>(W, row_bytes, bn, N, sb, lid, LDN, p_slm_w.get());
            sycl::group_barrier(grp);

#pragma unroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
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

        if (k_part == 0u) {
            const uint32_t gn = bn + n_beg + lane;
            if (gn < N) {
                const uint32_t base_sg = n_tile * 4u;
                for (uint32_t m = 0u; m < M; ++m) {
                    const size_t off = (size_t) m * 16u + lane;
                    const float sum = (
                        slm_out[(size_t) (base_sg + 0u) * 128u + off] +
                        slm_out[(size_t) (base_sg + 1u) * 128u + off] +
                        slm_out[(size_t) (base_sg + 2u) * 128u + off] +
                        slm_out[(size_t) (base_sg + 3u) * 128u + off]) * slm_sc[m];
                    if (accumulate) {
                        Y[(size_t) m * y_stride + gn] += sum;
                    } else {
                        Y[(size_t) m * y_stride + gn] = sum;
                    }
                }
            }
        }
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<16>};
    }
};

// =========================================================================
// Kernel 2: Grouped Linear Projection (`attn_output_a`, G groups x [N_g, K_g])
// =========================================================================
template <int TYPE>
struct Ds4SlmXmxGroupedGemmKernel {
    static constexpr uint32_t WM = 8u;
    static constexpr uint32_t WN = 32u;
    static constexpr uint32_t KC = 256u;
    static constexpr uint32_t LDK = KC + 8u;
    static constexpr uint32_t LDN = WN + 4u;
    static constexpr uint32_t NSG = 8u;
    static constexpr uint32_t WG = 128u;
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
    uint32_t tiles_n;
    sycl::local_accessor<sycl::half, 1> slm_x;
    sycl::local_accessor<sycl::half, 1> slm_w;
    sycl::local_accessor<float, 1> slm_out;
    sycl::local_accessor<float, 1> slm_sc;

    void operator()(sycl::nd_item<1> it) const {
#if !ARCHI_DEVICE_NOT_INTEL
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t wg_id = (uint32_t) it.get_group(0);
        const uint32_t g = wg_id / tiles_n;
        const uint32_t tn = wg_id % tiles_n;
        if (g >= G) return;
        const uint32_t bn = tn * WN;
        if (bn >= N_g) return;

        const uint8_t* Wg_base = W + (size_t) g * N_g * row_bytes;
        const float* Xg = X + (size_t) g * K_g;
        const uint32_t y_col0 = g * N_g;

        const auto p_sc = slm_sc.template get_multi_ptr<sycl::access::decorated::no>();
        compute_row_scales_wg128(grp, lid, Xg, M, K_g, x_stride, p_sc.get());

        const uint32_t n_tile = sg_id >> 2;
        const uint32_t k_part = sg_id & 3u;
        const uint32_t n_beg = n_tile * 16u;
        const uint32_t k_beg = k_part * 64u;

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc;
        mx::joint_matrix_fill(sg, acc, 0.0f);

        const auto p_slm_x = slm_x.template get_multi_ptr<sycl::access::decorated::no>();
        const auto p_slm_w = slm_w.template get_multi_ptr<sycl::access::decorated::no>();
        const int64_t nsb = (int64_t) (K_g / 256u);

        for (int64_t sb = 0; sb < nsb; ++sb) {
            const uint32_t k0 = (uint32_t) (sb * 256);
            load_x_tile_f16_wg128(Xg, M, x_stride, k0, lid, LDK, p_sc.get() + 8u, p_slm_x.get());
            dequant_w_tile_32x256_f16_wg128<TYPE>(Wg_base, row_bytes, bn, N_g, sb, lid, LDN, p_slm_w.get());
            sycl::group_barrier(grp);

#pragma unroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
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

        if (k_part == 0u) {
            const uint32_t gn = bn + n_beg + lane;
            if (gn < N_g) {
                const uint32_t base_sg = n_tile * 4u;
                for (uint32_t m = 0u; m < M; ++m) {
                    const size_t off = (size_t) m * 16u + lane;
                    Y[(size_t) m * y_stride + (size_t) (y_col0 + gn)] = (
                        slm_out[(size_t) (base_sg + 0u) * 128u + off] +
                        slm_out[(size_t) (base_sg + 1u) * 128u + off] +
                        slm_out[(size_t) (base_sg + 2u) * 128u + off] +
                        slm_out[(size_t) (base_sg + 3u) * 128u + off]) * slm_sc[m];
                }
            }
        }
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<16>};
    }
};

// =========================================================================
// Kernel 3: Fused Shared Expert Gate + Up + Asymmetric SwiGLU via SLM-XMX
// =========================================================================
template <int TYPE>
struct Ds4SlmXmxFusedGateUpSwigluKernel {
    static constexpr uint32_t WM = 8u;
    static constexpr uint32_t WN = 32u;
    static constexpr uint32_t KC = 256u;
    static constexpr uint32_t LDK = KC + 8u;
    static constexpr uint32_t LDN = WN + 4u;
    static constexpr uint32_t NSG = 8u;
    static constexpr uint32_t WG = 128u;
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
    sycl::local_accessor<sycl::half, 1> slm_w;
    sycl::local_accessor<float, 1> slm_out_g;
    sycl::local_accessor<float, 1> slm_out_u;
    sycl::local_accessor<float, 1> slm_sc;

    void operator()(sycl::nd_item<1> it) const {
#if !ARCHI_DEVICE_NOT_INTEL
#pragma clang fp reciprocal(off)
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t bn = (uint32_t) it.get_group(0) * WN;
        if (bn >= N) return;

        const auto p_sc = slm_sc.template get_multi_ptr<sycl::access::decorated::no>();
        compute_row_scales_wg128(grp, lid, X, M, K, x_stride, p_sc.get());

        const uint32_t n_tile = sg_id >> 2;
        const uint32_t k_part = sg_id & 3u;
        const uint32_t n_beg = n_tile * 16u;
        const uint32_t k_beg = k_part * 64u;

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc_g;
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc_u;
        mx::joint_matrix_fill(sg, acc_g, 0.0f);
        mx::joint_matrix_fill(sg, acc_u, 0.0f);

        const auto p_slm_x = slm_x.template get_multi_ptr<sycl::access::decorated::no>();
        const auto p_slm_w = slm_w.template get_multi_ptr<sycl::access::decorated::no>();
        const int64_t nsb = (int64_t) (K / 256u);

        for (int64_t sb = 0; sb < nsb; ++sb) {
            const uint32_t k0 = (uint32_t) (sb * 256);
            load_x_tile_f16_wg128(X, M, x_stride, k0, lid, LDK, p_sc.get() + 8u, p_slm_x.get());
            dequant_w_tile_32x256_f16_wg128<TYPE>(Wg, row_bytes, bn, N, sb, lid, LDN, p_slm_w.get());
            sycl::group_barrier(grp);

#pragma unroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, TM, TK, mx::layout::row_major> a;
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, TN, mx::layout::row_major> b;
                mx::joint_matrix_load(sg, a, p_slm_x + (std::ptrdiff_t) (k_beg + kk), LDK);
                mx::joint_matrix_load(sg, b, p_slm_w + (std::ptrdiff_t) ((size_t) (k_beg + kk) * LDN + n_beg), LDN);
                mx::joint_matrix_mad(sg, acc_g, a, b, acc_g);
            }
            sycl::group_barrier(grp);

            dequant_w_tile_32x256_f16_wg128<TYPE>(Wu, row_bytes, bn, N, sb, lid, LDN, p_slm_w.get());
            sycl::group_barrier(grp);

#pragma unroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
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

        if (k_part == 0u) {
            const uint32_t gn = bn + n_beg + lane;
            if (gn < N) {
                const uint32_t base_sg = n_tile * 4u;
                for (uint32_t m = 0u; m < M; ++m) {
                    const size_t off = (size_t) m * 16u + lane;
                    const float sc = slm_sc[m];
                    float g = (
                        slm_out_g[(size_t) (base_sg + 0u) * 128u + off] +
                        slm_out_g[(size_t) (base_sg + 1u) * 128u + off] +
                        slm_out_g[(size_t) (base_sg + 2u) * 128u + off] +
                        slm_out_g[(size_t) (base_sg + 3u) * 128u + off]) * sc;
                    float u = (
                        slm_out_u[(size_t) (base_sg + 0u) * 128u + off] +
                        slm_out_u[(size_t) (base_sg + 1u) * 128u + off] +
                        slm_out_u[(size_t) (base_sg + 2u) * 128u + off] +
                        slm_out_u[(size_t) (base_sg + 3u) * 128u + off]) * sc;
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

// =========================================================================
// Phase XT-9A: Zero-Global-Weight-Scratch On-the-Fly XMX Prefill Kernels
//   * Eliminates the 160 MiB global `w_f16` buffer completely (0 B weight staging).
//   * Uses Direct-2D-A global loads for row-scaled FP16 `X` (0 B A-SLM) + GRF-128.
//   * Fuses `row_scales[m]` multiplication into the epilogue (eliminates RescaleRowsKernel).
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0, NoContraction == 0).
// =========================================================================

inline auto global_f16_ptr(const sycl::half* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
        const_cast<sycl::half*>(p));
}

/// On-the-fly FP16 XMX Prefill kernel with KC=128 (Q6_K=14, Q5_K=13, Q8_0=8, MXFP4=39).
/// WM=64, WN=64, WG=256 (16 SG = 8 row groups x 2 col groups, SGN=2 -> 32 cols/SG, 8 rows/SG).
template <int TYPE>
struct Ds4OnTheFlyPrefill128XmxKernel {
    static constexpr uint32_t WM = 64u;
    static constexpr uint32_t WN = 64u;
    static constexpr uint32_t KC = 128u;
    static constexpr uint32_t LDN = WN + 4u;  // 68 half = 136 B (conflict-free 4-half stores)
    static constexpr uint32_t WG = 256u;
    static constexpr uint32_t NSG = 16u;
    static constexpr int TM = 8, TK = 16, TN = 16;
    static constexpr size_t kSlmHalfs = (size_t) KC * LDN;  // 8,704 half = 17,408 B (>= 16*128*4 B = 8,192 B)

    const uint8_t* W;
    size_t row_bytes;
    const sycl::half* X_f16;   // [T, K] row-scaled FP16
    const float* row_scales;   // [T]
    float* Y;                  // [T, y_stride]
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t y_stride;
    uint32_t tiles_m;
    uint32_t tiles_n;
    int32_t accumulate;
    sycl::local_accessor<sycl::half, 1> slm_buf;  // [kSlmHalfs], reused as float[16*128] in epilogue

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<16>};
    }

    template <bool FULL_M>
    void run_tile(sycl::nd_item<1> it, uint32_t m0, uint32_t bn) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it; (void) m0; (void) bn;
#else
        namespace ix = sycl::ext::intel::experimental::matrix;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const uint32_t sg_m = sg_id >> 1;    // 0..7 -> 8 rows each = 64 rows
        const uint32_t sg_n = sg_id & 1u;    // 0..1 -> 32 cols each = 64 cols
        const uint32_t rs = sg_m * 8u;
        const uint32_t cs = sg_n * 32u;

        const auto p_slm_w = slm_buf.template get_multi_ptr<sycl::access::decorated::no>();
        sycl::half* slm_w = p_slm_w.get();
        const auto gx = global_f16_ptr(X_f16);
        const sycl::half z = sycl::half(0.0f);

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc0, acc1;
        mx::joint_matrix_fill(sg, acc0, 0.0f);
        mx::joint_matrix_fill(sg, acc1, 0.0f);

        const uint32_t r4 = (lid >> 4) * 4u;  // 0, 4, ..., 60 (16 groups x 4 rows = 64 rows)
        const uint32_t n_chunks = K / 128u;
        const int64_t row_a = (int64_t) (m0 + rs);

        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            if constexpr (TYPE == 14) {
                const int64_t sb = (int64_t) (ch >> 1);
                const int ip = (int) (ch & 1u);
                const auto* b0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) (bn + r4 + 0u) * row_bytes) + sb) : nullptr;
                const auto* b1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) (bn + r4 + 1u) * row_bytes) + sb) : nullptr;
                const auto* b2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) (bn + r4 + 2u) * row_bytes) + sb) : nullptr;
                const auto* b3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) (bn + r4 + 3u) * row_bytes) + sb) : nullptr;
                const float d0 = b0 ? (float) b0->d : 0.0f;
                const float d1 = b1 ? (float) b1->d : 0.0f;
                const float d2 = b2 ? (float) b2->d : 0.0f;
                const float d3 = b3 ? (float) b3->d : 0.0f;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int il = (int) lane + 16 * h;
                    const int is = 8 * ip + h;
                    sycl::half v0[4], v1[4], v2[4], v3[4];
                    auto dec4 = [&](const own::iq_ggml::block_q6_K* b, float d, int qi) {
                        if (!b) { v0[qi] = v1[qi] = v2[qi] = v3[qi] = z; return; }
                        const uint8_t ql0 = b->ql[64 * ip + il];
                        const uint8_t ql1 = b->ql[64 * ip + il + 32];
                        const uint8_t qh  = b->qh[32 * ip + il];
                        const int8_t* sc  = b->scales + is;
                        v0[qi] = f32_to_safe_half(d * (float) sc[0] * (float) ((int) ((ql0 & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32));
                        v1[qi] = f32_to_safe_half(d * (float) sc[2] * (float) ((int) ((ql1 & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32));
                        v2[qi] = f32_to_safe_half(d * (float) sc[4] * (float) ((int) ((ql0 >> 4)   | (((qh >> 4) & 3u) << 4)) - 32));
                        v3[qi] = f32_to_safe_half(d * (float) sc[6] * (float) ((int) ((ql1 >> 4)   | (((qh >> 6) & 3u) << 4)) - 32));
                    };
                    dec4(b0, d0, 0); dec4(b1, d1, 1); dec4(b2, d2, 2); dec4(b3, d3, 3);
                    const uint32_t kb = (uint32_t) il;
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (kb + 0u)  * LDN + r4) = sycl::vec<sycl::half, 4>(v0[0], v0[1], v0[2], v0[3]);
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (kb + 32u) * LDN + r4) = sycl::vec<sycl::half, 4>(v1[0], v1[1], v1[2], v1[3]);
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (kb + 64u) * LDN + r4) = sycl::vec<sycl::half, 4>(v2[0], v2[1], v2[2], v2[3]);
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (kb + 96u) * LDN + r4) = sycl::vec<sycl::half, 4>(v3[0], v3[1], v3[2], v3[3]);
                }
            } else if constexpr (TYPE == 13) {
                const int64_t sb = (int64_t) (ch >> 1);
                const uint32_t half_id = ch & 1u;
                const uint32_t j = lane >> 3;         // 0 or 1
                const uint32_t l0 = (lane & 7u) * 4u; // 0, 4, ..., 28
                const uint32_t chunk = half_id * 2u + j;
                const int is = (int) (chunk * 2u);
                const uint8_t u0 = (uint8_t) (1u << (chunk * 2u));
                const uint8_t u1 = (uint8_t) (2u << (chunk * 2u));
                const auto* b0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + (size_t) (bn + r4 + 0u) * row_bytes) + sb) : nullptr;
                const auto* b1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + (size_t) (bn + r4 + 1u) * row_bytes) + sb) : nullptr;
                const auto* b2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + (size_t) (bn + r4 + 2u) * row_bytes) + sb) : nullptr;
                const auto* b3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + (size_t) (bn + r4 + 3u) * row_bytes) + sb) : nullptr;
                sycl::half vlo[4][4], vhi[4][4];
                auto dec_q5 = [&](const own::iq_ggml::block_q5_K* b, int qi) {
                    if (!b) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) { vlo[k][qi] = z; vhi[k][qi] = z; }
                        return;
                    }
                    const float dall = (float) b->dm[0];
                    const float dmin = (float) b->dm[1];
                    uint8_t sc0, m0s, sc1, m1s;
                    get_q5k_scale_min(is, b->scales, sc0, m0s);
                    get_q5k_scale_min(is + 1, b->scales, sc1, m1s);
                    const float d0 = dall * (float) sc0, mn0 = dmin * (float) m0s;
                    const float d1 = dall * (float) sc1, mn1 = dmin * (float) m1s;
                    const uint8_t* q = b->qs + chunk * 32u + l0;
                    const uint8_t* hm = b->qh + l0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = q[k];
                        const uint8_t hb = hm[k];
                        vlo[k][qi] = f32_to_safe_half(d0 * (float) ((qb & 0x0Fu) + ((hb & u0) ? 16u : 0u)) - mn0);
                        vhi[k][qi] = f32_to_safe_half(d1 * (float) ((qb >> 4)    + ((hb & u1) ? 16u : 0u)) - mn1);
                    }
                };
                dec_q5(b0, 0); dec_q5(b1, 1); dec_q5(b2, 2); dec_q5(b3, 3);
                const uint32_t off_lo = j * 64u + l0;
                const uint32_t off_hi = off_lo + 32u;
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (off_lo + k) * LDN + r4) =
                        sycl::vec<sycl::half, 4>(vlo[k][0], vlo[k][1], vlo[k][2], vlo[k][3]);
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (off_hi + k) * LDN + r4) =
                        sycl::vec<sycl::half, 4>(vhi[k][0], vhi[k][1], vhi[k][2], vhi[k][3]);
                }
            } else if constexpr (TYPE == 12) {
                const int64_t sb = (int64_t) (ch >> 1);
                const uint32_t half_id = ch & 1u;
                const uint32_t j = lane >> 3;         // 0 or 1
                const uint32_t l0 = (lane & 7u) * 4u; // 0, 4, ..., 28
                const uint32_t chunk = half_id * 2u + j;
                const int is = (int) (chunk * 2u);
                const auto* b0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const own::iq_ggml::block_q4_K*>(W + (size_t) (bn + r4 + 0u) * row_bytes) + sb) : nullptr;
                const auto* b1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const own::iq_ggml::block_q4_K*>(W + (size_t) (bn + r4 + 1u) * row_bytes) + sb) : nullptr;
                const auto* b2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const own::iq_ggml::block_q4_K*>(W + (size_t) (bn + r4 + 2u) * row_bytes) + sb) : nullptr;
                const auto* b3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const own::iq_ggml::block_q4_K*>(W + (size_t) (bn + r4 + 3u) * row_bytes) + sb) : nullptr;
                sycl::half vlo[4][4], vhi[4][4];
                auto dec_q4 = [&](const own::iq_ggml::block_q4_K* b, int qi) {
                    if (!b) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) { vlo[k][qi] = z; vhi[k][qi] = z; }
                        return;
                    }
                    const float dall = (float) b->dm[0];
                    const float dmin = (float) b->dm[1];
                    uint8_t sc0, m0s, sc1, m1s;
                    get_q5k_scale_min(is, b->scales, sc0, m0s);
                    get_q5k_scale_min(is + 1, b->scales, sc1, m1s);
                    const float d0 = dall * (float) sc0, mn0 = dmin * (float) m0s;
                    const float d1 = dall * (float) sc1, mn1 = dmin * (float) m1s;
                    const uint8_t* q = b->qs + chunk * 32u + l0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = q[k];
                        vlo[k][qi] = f32_to_safe_half(d0 * (float) (qb & 0x0Fu) - mn0);
                        vhi[k][qi] = f32_to_safe_half(d1 * (float) (qb >> 4)    - mn1);
                    }
                };
                dec_q4(b0, 0); dec_q4(b1, 1); dec_q4(b2, 2); dec_q4(b3, 3);
                const uint32_t off_lo = j * 64u + l0;
                const uint32_t off_hi = off_lo + 32u;
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (off_lo + k) * LDN + r4) =
                        sycl::vec<sycl::half, 4>(vlo[k][0], vlo[k][1], vlo[k][2], vlo[k][3]);
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (off_hi + k) * LDN + r4) =
                        sycl::vec<sycl::half, 4>(vhi[k][0], vhi[k][1], vhi[k][2], vhi[k][3]);
                }
            } else if constexpr (TYPE == 8) {
                const uint32_t qb_sub = lane >> 2;    // 0..3 (4 blocks = 128 elems)
                const uint32_t q_part = lane & 3u;    // 0..3 (8 elems each)
                const size_t blk_idx = (size_t) ch * 4u + qb_sub;
                const auto* b0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) (bn + r4 + 0u) * row_bytes) + blk_idx) : nullptr;
                const auto* b1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) (bn + r4 + 1u) * row_bytes) + blk_idx) : nullptr;
                const auto* b2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) (bn + r4 + 2u) * row_bytes) + blk_idx) : nullptr;
                const auto* b3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) (bn + r4 + 3u) * row_bytes) + blk_idx) : nullptr;
                const float d0 = b0 ? (float) b0->d : 0.0f;
                const float d1 = b1 ? (float) b1->d : 0.0f;
                const float d2 = b2 ? (float) b2->d : 0.0f;
                const float d3 = b3 ? (float) b3->d : 0.0f;
                const uint32_t qbase = q_part * 8u;
                const uint32_t k_off = qb_sub * 32u + qbase;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const sycl::half v0 = b0 ? f32_to_safe_half(d0 * (float) b0->qs[qbase + e]) : z;
                    const sycl::half v1 = b1 ? f32_to_safe_half(d1 * (float) b1->qs[qbase + e]) : z;
                    const sycl::half v2 = b2 ? f32_to_safe_half(d2 * (float) b2->qs[qbase + e]) : z;
                    const sycl::half v3 = b3 ? f32_to_safe_half(d3 * (float) b3->qs[qbase + e]) : z;
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (k_off + e) * LDN + r4) =
                        sycl::vec<sycl::half, 4>(v0, v1, v2, v3);
                }
            } else if constexpr (TYPE == 39) {
                const uint32_t qb_sub = lane >> 2;    // 0..3 (4 MXFP4 blocks = 128 elems)
                const uint32_t q_part = lane & 3u;    // 0..3 (4 bytes -> 4 lo + 4 hi = 8 elems)
                const size_t blk_off = ((size_t) ch * 4u + qb_sub) * archi_own::ds4_mxfp4::kBlockMxfp4Bytes;
                const uint8_t* p0 = (bn + r4 + 0u < N) ? (W + (size_t) (bn + r4 + 0u) * row_bytes + blk_off) : nullptr;
                const uint8_t* p1 = (bn + r4 + 1u < N) ? (W + (size_t) (bn + r4 + 1u) * row_bytes + blk_off) : nullptr;
                const uint8_t* p2 = (bn + r4 + 2u < N) ? (W + (size_t) (bn + r4 + 2u) * row_bytes + blk_off) : nullptr;
                const uint8_t* p3 = (bn + r4 + 3u < N) ? (W + (size_t) (bn + r4 + 3u) * row_bytes + blk_off) : nullptr;
                const float d0 = p0 ? archi_own::ds4_mxfp4::e8m0_to_fp32_half(p0[0]) : 0.0f;
                const float d1 = p1 ? archi_own::ds4_mxfp4::e8m0_to_fp32_half(p1[0]) : 0.0f;
                const float d2 = p2 ? archi_own::ds4_mxfp4::e8m0_to_fp32_half(p2[0]) : 0.0f;
                const float d3 = p3 ? archi_own::ds4_mxfp4::e8m0_to_fp32_half(p3[0]) : 0.0f;
                const uint32_t jbase = q_part * 4u;
                const uint32_t k_lo = qb_sub * 32u + jbase;
                const uint32_t k_hi = k_lo + 16u;
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint8_t b0 = p0 ? p0[1u + jbase + e] : 0u;
                    const uint8_t b1 = p1 ? p1[1u + jbase + e] : 0u;
                    const uint8_t b2 = p2 ? p2[1u + jbase + e] : 0u;
                    const uint8_t b3 = p3 ? p3[1u + jbase + e] : 0u;
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (k_lo + e) * LDN + r4) =
                        sycl::vec<sycl::half, 4>(
                            p0 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b0 & 0x0Fu] * d0) : z,
                            p1 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b1 & 0x0Fu] * d1) : z,
                            p2 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b2 & 0x0Fu] * d2) : z,
                            p3 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b3 & 0x0Fu] * d3) : z);
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (k_hi + e) * LDN + r4) =
                        sycl::vec<sycl::half, 4>(
                            p0 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b0 >> 4] * d0) : z,
                            p1 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b1 >> 4] * d1) : z,
                            p2 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b2 >> 4] * d2) : z,
                            p3 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b3 >> 4] * d3) : z);
                }
            }
            sycl::group_barrier(grp);

            const int64_t k_base = (int64_t) ch * 128;
#pragma unroll
            for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, TM, TK, mx::layout::row_major> a;
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, TN, mx::layout::row_major> b0_m, b1_m;
                if constexpr (FULL_M) {
                    mx::joint_matrix_load(sg, a, gx + row_a * (int64_t) K + (k_base + (int64_t) kk), K);
                } else {
                    ix::joint_matrix_load_checked(sg, a, gx, K, T, K, row_a, k_base + (int64_t) kk);
                }
                mx::joint_matrix_load(sg, b0_m, p_slm_w + (std::ptrdiff_t) ((size_t) kk * LDN + cs), LDN);
                mx::joint_matrix_load(sg, b1_m, p_slm_w + (std::ptrdiff_t) ((size_t) kk * LDN + cs + 16u), LDN);
                mx::joint_matrix_mad(sg, acc0, a, b0_m, acc0);
                mx::joint_matrix_mad(sg, acc1, a, b1_m, acc1);
            }
            if (ch + 1u < n_chunks) sycl::group_barrier(grp);
        }

        // Reuse SLM buffer as float[16 * 128] (8,192 B <= 17,408 B) for portable store + fused row_scales
        sycl::group_barrier(grp);
        auto p_out_f = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<float*>(slm_w));
        float* sg_buf = p_out_f.get() + (size_t) sg_id * 128u;

        // First half (cs + 0..15)
        mx::joint_matrix_store(sg, acc0, p_out_f + (std::ptrdiff_t) (sg_id * 128u), 16, mx::layout::row_major);
        sycl::group_barrier(sg);
        const uint32_t gn0 = bn + cs + lane;
        if (gn0 < N) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t row = m0 + rs + i;
                if (FULL_M || row < T) {
                    const float val = sg_buf[(size_t) i * 16u + lane] * row_scales[row];
                    float& dst = Y[(size_t) row * y_stride + gn0];
                    dst = accumulate ? (dst + val) : val;
                }
            }
        }
        sycl::group_barrier(sg);

        // Second half (cs + 16..31)
        mx::joint_matrix_store(sg, acc1, p_out_f + (std::ptrdiff_t) (sg_id * 128u), 16, mx::layout::row_major);
        sycl::group_barrier(sg);
        const uint32_t gn1 = bn + cs + 16u + lane;
        if (gn1 < N) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t row = m0 + rs + i;
                if (FULL_M || row < T) {
                    const float val = sg_buf[(size_t) i * 16u + lane] * row_scales[row];
                    float& dst = Y[(size_t) row * y_stride + gn1];
                    dst = accumulate ? (dst + val) : val;
                }
            }
        }
#endif
    }

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t tm = g % tiles_m;
        const uint32_t tn = g / tiles_m;
        const uint32_t m0 = tm * WM;
        const uint32_t bn = tn * WN;
        if (m0 >= T || bn >= N) return;
        if (m0 + WM <= T) run_tile<true>(it, m0, bn);
        else              run_tile<false>(it, m0, bn);
#endif
    }
};

/// On-the-fly FP16 XMX Prefill kernel with KC=32 for K % 32 == 0 types (F32=0, F16=1, BF16=30, Q8_0=8, MXFP4=39, Q4_0=2).
template <int TYPE>
struct Ds4OnTheFlyPrefill32XmxKernel {
    static constexpr uint32_t WM = 64u;
    static constexpr uint32_t WN = 64u;
    static constexpr uint32_t KC = 32u;
    static constexpr uint32_t LDN = WN + 4u;  // 68 half
    static constexpr uint32_t WG = 256u;
    static constexpr int TM = 8, TK = 16, TN = 16;
    static constexpr size_t kSlmHalfs = 4096u; // 8,192 B (>= 32*68*2=4,352 B and == 16*128*4 B)

    const uint8_t* W;
    size_t row_bytes;
    const sycl::half* X_f16;
    const float* row_scales;
    float* Y;
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t y_stride;
    uint32_t tiles_m;
    uint32_t tiles_n;
    int32_t accumulate;
    sycl::local_accessor<sycl::half, 1> slm_buf;

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<16>};
    }

    template <bool FULL_M>
    void run_tile(sycl::nd_item<1> it, uint32_t m0, uint32_t bn) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it; (void) m0; (void) bn;
#else
        namespace ix = sycl::ext::intel::experimental::matrix;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const uint32_t sg_m = sg_id >> 1;
        const uint32_t sg_n = sg_id & 1u;
        const uint32_t rs = sg_m * 8u;
        const uint32_t cs = sg_n * 32u;

        const auto p_slm_w = slm_buf.template get_multi_ptr<sycl::access::decorated::no>();
        sycl::half* slm_w = p_slm_w.get();
        const auto gx = global_f16_ptr(X_f16);
        const sycl::half z = sycl::half(0.0f);

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc0, acc1;
        mx::joint_matrix_fill(sg, acc0, 0.0f);
        mx::joint_matrix_fill(sg, acc1, 0.0f);

        const uint32_t r4 = (lid >> 4) * 4u;
        const uint32_t n_blks = K / 32u;
        const int64_t row_a = (int64_t) (m0 + rs);

        for (uint32_t bi = 0u; bi < n_blks; ++bi) {
            const uint32_t k0 = bi * 32u;
            if constexpr (TYPE == 0) {
                const float* p0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const float*>(W + (size_t) (bn + r4 + 0u) * row_bytes) + k0) : nullptr;
                const float* p1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const float*>(W + (size_t) (bn + r4 + 1u) * row_bytes) + k0) : nullptr;
                const float* p2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const float*>(W + (size_t) (bn + r4 + 2u) * row_bytes) + k0) : nullptr;
                const float* p3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const float*>(W + (size_t) (bn + r4 + 3u) * row_bytes) + k0) : nullptr;
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t e = lane + h * 16u;
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) e * LDN + r4) = sycl::vec<sycl::half, 4>(
                        p0 ? f32_to_safe_half(p0[e]) : z,
                        p1 ? f32_to_safe_half(p1[e]) : z,
                        p2 ? f32_to_safe_half(p2[e]) : z,
                        p3 ? f32_to_safe_half(p3[e]) : z);
                }
            } else if constexpr (TYPE == 1) {
                const sycl::half* p0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const sycl::half*>(W + (size_t) (bn + r4 + 0u) * row_bytes) + k0) : nullptr;
                const sycl::half* p1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const sycl::half*>(W + (size_t) (bn + r4 + 1u) * row_bytes) + k0) : nullptr;
                const sycl::half* p2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const sycl::half*>(W + (size_t) (bn + r4 + 2u) * row_bytes) + k0) : nullptr;
                const sycl::half* p3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const sycl::half*>(W + (size_t) (bn + r4 + 3u) * row_bytes) + k0) : nullptr;
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t e = lane + h * 16u;
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) e * LDN + r4) = sycl::vec<sycl::half, 4>(
                        p0 ? p0[e] : z, p1 ? p1[e] : z, p2 ? p2[e] : z, p3 ? p3[e] : z);
                }
            } else if constexpr (TYPE == 30) {
                const uint16_t* p0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const uint16_t*>(W + (size_t) (bn + r4 + 0u) * row_bytes) + k0) : nullptr;
                const uint16_t* p1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const uint16_t*>(W + (size_t) (bn + r4 + 1u) * row_bytes) + k0) : nullptr;
                const uint16_t* p2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const uint16_t*>(W + (size_t) (bn + r4 + 2u) * row_bytes) + k0) : nullptr;
                const uint16_t* p3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const uint16_t*>(W + (size_t) (bn + r4 + 3u) * row_bytes) + k0) : nullptr;
                auto bf = [&](const uint16_t* p, uint32_t e) -> sycl::half {
                    return p ? f32_to_safe_half(sycl::bit_cast<float>((uint32_t) p[e] << 16)) : z;
                };
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t e = lane + h * 16u;
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) e * LDN + r4) =
                        sycl::vec<sycl::half, 4>(bf(p0, e), bf(p1, e), bf(p2, e), bf(p3, e));
                }
            } else if constexpr (TYPE == 8) {
                const auto* b0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) (bn + r4 + 0u) * row_bytes) + bi) : nullptr;
                const auto* b1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) (bn + r4 + 1u) * row_bytes) + bi) : nullptr;
                const auto* b2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) (bn + r4 + 2u) * row_bytes) + bi) : nullptr;
                const auto* b3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) (bn + r4 + 3u) * row_bytes) + bi) : nullptr;
                const float d0 = b0 ? (float) b0->d : 0.0f;
                const float d1 = b1 ? (float) b1->d : 0.0f;
                const float d2 = b2 ? (float) b2->d : 0.0f;
                const float d3 = b3 ? (float) b3->d : 0.0f;
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t e = lane + h * 16u;
                    *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) e * LDN + r4) = sycl::vec<sycl::half, 4>(
                        b0 ? f32_to_safe_half(d0 * (float) b0->qs[e]) : z,
                        b1 ? f32_to_safe_half(d1 * (float) b1->qs[e]) : z,
                        b2 ? f32_to_safe_half(d2 * (float) b2->qs[e]) : z,
                        b3 ? f32_to_safe_half(d3 * (float) b3->qs[e]) : z);
                }
            } else if constexpr (TYPE == 39) {
                const size_t blk_off = (size_t) bi * archi_own::ds4_mxfp4::kBlockMxfp4Bytes;
                const uint8_t* p0 = (bn + r4 + 0u < N) ? (W + (size_t) (bn + r4 + 0u) * row_bytes + blk_off) : nullptr;
                const uint8_t* p1 = (bn + r4 + 1u < N) ? (W + (size_t) (bn + r4 + 1u) * row_bytes + blk_off) : nullptr;
                const uint8_t* p2 = (bn + r4 + 2u < N) ? (W + (size_t) (bn + r4 + 2u) * row_bytes + blk_off) : nullptr;
                const uint8_t* p3 = (bn + r4 + 3u < N) ? (W + (size_t) (bn + r4 + 3u) * row_bytes + blk_off) : nullptr;
                const float d0 = p0 ? archi_own::ds4_mxfp4::e8m0_to_fp32_half(p0[0]) : 0.0f;
                const float d1 = p1 ? archi_own::ds4_mxfp4::e8m0_to_fp32_half(p1[0]) : 0.0f;
                const float d2 = p2 ? archi_own::ds4_mxfp4::e8m0_to_fp32_half(p2[0]) : 0.0f;
                const float d3 = p3 ? archi_own::ds4_mxfp4::e8m0_to_fp32_half(p3[0]) : 0.0f;
                const uint8_t b0 = p0 ? p0[1u + lane] : 0u;
                const uint8_t b1 = p1 ? p1[1u + lane] : 0u;
                const uint8_t b2 = p2 ? p2[1u + lane] : 0u;
                const uint8_t b3 = p3 ? p3[1u + lane] : 0u;
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) lane * LDN + r4) = sycl::vec<sycl::half, 4>(
                    p0 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b0 & 0x0Fu] * d0) : z,
                    p1 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b1 & 0x0Fu] * d1) : z,
                    p2 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b2 & 0x0Fu] * d2) : z,
                    p3 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b3 & 0x0Fu] * d3) : z);
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (lane + 16u) * LDN + r4) = sycl::vec<sycl::half, 4>(
                    p0 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b0 >> 4] * d0) : z,
                    p1 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b1 >> 4] * d1) : z,
                    p2 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b2 >> 4] * d2) : z,
                    p3 ? f32_to_safe_half((float) archi_own::ds4_mxfp4::kValuesMxfp4[b3 >> 4] * d3) : z);
            } else if constexpr (TYPE == 2) {
                const auto* b0 = (bn + r4 + 0u < N) ? (reinterpret_cast<const own::iq_ggml::block_q4_0*>(W + (size_t) (bn + r4 + 0u) * row_bytes) + bi) : nullptr;
                const auto* b1 = (bn + r4 + 1u < N) ? (reinterpret_cast<const own::iq_ggml::block_q4_0*>(W + (size_t) (bn + r4 + 1u) * row_bytes) + bi) : nullptr;
                const auto* b2 = (bn + r4 + 2u < N) ? (reinterpret_cast<const own::iq_ggml::block_q4_0*>(W + (size_t) (bn + r4 + 2u) * row_bytes) + bi) : nullptr;
                const auto* b3 = (bn + r4 + 3u < N) ? (reinterpret_cast<const own::iq_ggml::block_q4_0*>(W + (size_t) (bn + r4 + 3u) * row_bytes) + bi) : nullptr;
                const float d0 = b0 ? (float) b0->d : 0.0f;
                const float d1 = b1 ? (float) b1->d : 0.0f;
                const float d2 = b2 ? (float) b2->d : 0.0f;
                const float d3 = b3 ? (float) b3->d : 0.0f;
                const uint8_t q0 = b0 ? b0->qs[lane] : 0u;
                const uint8_t q1 = b1 ? b1->qs[lane] : 0u;
                const uint8_t q2 = b2 ? b2->qs[lane] : 0u;
                const uint8_t q3 = b3 ? b3->qs[lane] : 0u;
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) lane * LDN + r4) = sycl::vec<sycl::half, 4>(
                    b0 ? f32_to_safe_half(d0 * (float) ((int) (q0 & 0x0Fu) - 8)) : z,
                    b1 ? f32_to_safe_half(d1 * (float) ((int) (q1 & 0x0Fu) - 8)) : z,
                    b2 ? f32_to_safe_half(d2 * (float) ((int) (q2 & 0x0Fu) - 8)) : z,
                    b3 ? f32_to_safe_half(d3 * (float) ((int) (q3 & 0x0Fu) - 8)) : z);
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(slm_w + (size_t) (lane + 16u) * LDN + r4) = sycl::vec<sycl::half, 4>(
                    b0 ? f32_to_safe_half(d0 * (float) ((int) (q0 >> 4) - 8)) : z,
                    b1 ? f32_to_safe_half(d1 * (float) ((int) (q1 >> 4) - 8)) : z,
                    b2 ? f32_to_safe_half(d2 * (float) ((int) (q2 >> 4) - 8)) : z,
                    b3 ? f32_to_safe_half(d3 * (float) ((int) (q3 >> 4) - 8)) : z);
            }
            sycl::group_barrier(grp);

#pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, TM, TK, mx::layout::row_major> a;
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, TN, mx::layout::row_major> b0_m, b1_m;
                if constexpr (FULL_M) {
                    mx::joint_matrix_load(sg, a, gx + row_a * (int64_t) K + (int64_t) (k0 + kk), K);
                } else {
                    ix::joint_matrix_load_checked(sg, a, gx, K, T, K, row_a, (int64_t) (k0 + kk));
                }
                mx::joint_matrix_load(sg, b0_m, p_slm_w + (std::ptrdiff_t) ((size_t) kk * LDN + cs), LDN);
                mx::joint_matrix_load(sg, b1_m, p_slm_w + (std::ptrdiff_t) ((size_t) kk * LDN + cs + 16u), LDN);
                mx::joint_matrix_mad(sg, acc0, a, b0_m, acc0);
                mx::joint_matrix_mad(sg, acc1, a, b1_m, acc1);
            }
            if (bi + 1u < n_blks) sycl::group_barrier(grp);
        }

        sycl::group_barrier(grp);
        auto p_out_f = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<float*>(slm_w));
        float* sg_buf = p_out_f.get() + (size_t) sg_id * 128u;

        mx::joint_matrix_store(sg, acc0, p_out_f + (std::ptrdiff_t) (sg_id * 128u), 16, mx::layout::row_major);
        sycl::group_barrier(sg);
        const uint32_t gn0 = bn + cs + lane;
        if (gn0 < N) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t row = m0 + rs + i;
                if (FULL_M || row < T) {
                    const float val = sg_buf[(size_t) i * 16u + lane] * row_scales[row];
                    float& dst = Y[(size_t) row * y_stride + gn0];
                    dst = accumulate ? (dst + val) : val;
                }
            }
        }
        sycl::group_barrier(sg);

        mx::joint_matrix_store(sg, acc1, p_out_f + (std::ptrdiff_t) (sg_id * 128u), 16, mx::layout::row_major);
        sycl::group_barrier(sg);
        const uint32_t gn1 = bn + cs + 16u + lane;
        if (gn1 < N) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t row = m0 + rs + i;
                if (FULL_M || row < T) {
                    const float val = sg_buf[(size_t) i * 16u + lane] * row_scales[row];
                    float& dst = Y[(size_t) row * y_stride + gn1];
                    dst = accumulate ? (dst + val) : val;
                }
            }
        }
#endif
    }

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t tm = g % tiles_m;
        const uint32_t tn = g / tiles_m;
        const uint32_t m0 = tm * WM;
        const uint32_t bn = tn * WN;
        if (m0 >= T || bn >= N) return;
        if (m0 + WM <= T) run_tile<true>(it, m0, bn);
        else              run_tile<false>(it, m0, bn);
#endif
    }
};

/// On-the-fly FP16 XMX Prefill kernel for all 256-elem GGML superblock types (IQ2_XXS, IQ1_S, IQ2_S, Q2_K, etc.).
/// WM=64, WN=32, WG=128 (8 SG x 16 lanes: 8 rows/SG x 32 cols/SG), KC=256.
struct Ds4OnTheFlyPrefill256GenericXmxKernel {
    static constexpr uint32_t WM = 64u;
    static constexpr uint32_t WN = 32u;
    static constexpr uint32_t KC = 256u;
    static constexpr uint32_t LDN = WN + 4u;   // 36 half = 72 B
    static constexpr uint32_t WG = 128u;
    static constexpr int TM = 8, TK = 16, TN = 16;
    static constexpr size_t kSlmHalfs = (size_t) KC * LDN;  // 9,216 half = 18,432 B (>= 8*128*4 = 4,096 B)

    const uint8_t* W;
    size_t row_bytes;
    int32_t ggml_type;
    const sycl::half* X_f16;
    const float* row_scales;
    float* Y;
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t y_stride;
    uint32_t tiles_m;
    uint32_t tiles_n;
    int32_t accumulate;
    sycl::local_accessor<sycl::half, 1> slm_buf;

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<16>};
    }

    template <bool FULL_M>
    void run_tile(sycl::nd_item<1> it, uint32_t m0, uint32_t bn) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it; (void) m0; (void) bn;
#else
        namespace ix = sycl::ext::intel::experimental::matrix;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const uint32_t rs = sg_id * 8u;
        const auto p_slm_w = slm_buf.template get_multi_ptr<sycl::access::decorated::no>();
        sycl::half* slm_w = p_slm_w.get();
        const auto gx = global_f16_ptr(X_f16);
        const sycl::half z = sycl::half(0.0f);

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc0, acc1;
        mx::joint_matrix_fill(sg, acc0, 0.0f);
        mx::joint_matrix_fill(sg, acc1, 0.0f);

        const uint32_t r_local = lid >> 2;  // 0..31
        const uint32_t q_part = lid & 3u;   // 0..3
        const uint32_t gn = bn + r_local;
        const int64_t nsb = (int64_t) (K / 256u);
        const int64_t row_a = (int64_t) (m0 + rs);

        for (int64_t sb = 0; sb < nsb; ++sb) {
            if (gn < N) {
                const uint8_t* w_row = W + (size_t) gn * row_bytes;
                const SlmWColStoreF16 sink{slm_w, LDN, r_local};
                const int t0 = (int) (q_part * 8u);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    own::iq_dequant_b70::dq_dispatch(ggml_type, w_row, sb, sink, t0 + dt);
                }
            } else {
                const uint32_t k0 = q_part * 64u;
                for (uint32_t dk = 0u; dk < 64u; ++dk) {
                    slm_w[(size_t) (k0 + dk) * LDN + r_local] = z;
                }
            }
            sycl::group_barrier(grp);

            const int64_t k_base = sb * 256;
#pragma unroll
            for (uint32_t kk = 0u; kk < 256u; kk += 16u) {
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, TM, TK, mx::layout::row_major> a;
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, TN, mx::layout::row_major> b0_m, b1_m;
                if constexpr (FULL_M) {
                    mx::joint_matrix_load(sg, a, gx + row_a * (int64_t) K + (k_base + (int64_t) kk), K);
                } else {
                    ix::joint_matrix_load_checked(sg, a, gx, K, T, K, row_a, k_base + (int64_t) kk);
                }
                mx::joint_matrix_load(sg, b0_m, p_slm_w + (std::ptrdiff_t) ((size_t) kk * LDN + 0u), LDN);
                mx::joint_matrix_load(sg, b1_m, p_slm_w + (std::ptrdiff_t) ((size_t) kk * LDN + 16u), LDN);
                mx::joint_matrix_mad(sg, acc0, a, b0_m, acc0);
                mx::joint_matrix_mad(sg, acc1, a, b1_m, acc1);
            }
            if (sb + 1 < nsb) sycl::group_barrier(grp);
        }

        sycl::group_barrier(grp);
        auto p_out_f = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<float*>(slm_w));
        float* sg_buf = p_out_f.get() + (size_t) sg_id * 128u;

        mx::joint_matrix_store(sg, acc0, p_out_f + (std::ptrdiff_t) (sg_id * 128u), 16, mx::layout::row_major);
        sycl::group_barrier(sg);
        const uint32_t gn0 = bn + lane;
        if (gn0 < N) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t row = m0 + rs + i;
                if (FULL_M || row < T) {
                    const float val = sg_buf[(size_t) i * 16u + lane] * row_scales[row];
                    float& dst = Y[(size_t) row * y_stride + gn0];
                    dst = accumulate ? (dst + val) : val;
                }
            }
        }
        sycl::group_barrier(sg);

        mx::joint_matrix_store(sg, acc1, p_out_f + (std::ptrdiff_t) (sg_id * 128u), 16, mx::layout::row_major);
        sycl::group_barrier(sg);
        const uint32_t gn1 = bn + 16u + lane;
        if (gn1 < N) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t row = m0 + rs + i;
                if (FULL_M || row < T) {
                    const float val = sg_buf[(size_t) i * 16u + lane] * row_scales[row];
                    float& dst = Y[(size_t) row * y_stride + gn1];
                    dst = accumulate ? (dst + val) : val;
                }
            }
        }
#endif
    }

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t tm = g % tiles_m;
        const uint32_t tn = g / tiles_m;
        const uint32_t m0 = tm * WM;
        const uint32_t bn = tn * WN;
        if (m0 >= T || bn >= N) return;
        if (m0 + WM <= T) run_tile<true>(it, m0, bn);
        else              run_tile<false>(it, m0, bn);
#endif
    }
};

template <int TYPE>
inline bool submit_onthefly_prefill_128(sycl::queue& q, const uint8_t* W, size_t row_bytes,
                                        const sycl::half* X_f16, const float* row_scales, float* Y,
                                        uint32_t T, uint32_t N, uint32_t K, uint32_t y_stride, bool accumulate) {
    using Kn = Ds4OnTheFlyPrefill128XmxKernel<TYPE>;
    const uint32_t tiles_m = (T + Kn::WM - 1u) / Kn::WM;
    const uint32_t tiles_n = (N + Kn::WN - 1u) / Kn::WN;
    const size_t total_wg = (size_t) tiles_m * tiles_n;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> slm_buf(sycl::range<1>(Kn::kSlmHalfs), h);
        h.parallel_for(sycl::nd_range<1>(total_wg * Kn::WG, Kn::WG),
                       Kn{W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, tiles_m, tiles_n,
                          accumulate ? 1 : 0, slm_buf});
    });
    return true;
}

template <int TYPE>
inline bool submit_onthefly_prefill_32(sycl::queue& q, const uint8_t* W, size_t row_bytes,
                                       const sycl::half* X_f16, const float* row_scales, float* Y,
                                       uint32_t T, uint32_t N, uint32_t K, uint32_t y_stride, bool accumulate) {
    using Kn = Ds4OnTheFlyPrefill32XmxKernel<TYPE>;
    const uint32_t tiles_m = (T + Kn::WM - 1u) / Kn::WM;
    const uint32_t tiles_n = (N + Kn::WN - 1u) / Kn::WN;
    const size_t total_wg = (size_t) tiles_m * tiles_n;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> slm_buf(sycl::range<1>(Kn::kSlmHalfs), h);
        h.parallel_for(sycl::nd_range<1>(total_wg * Kn::WG, Kn::WG),
                       Kn{W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, tiles_m, tiles_n,
                          accumulate ? 1 : 0, slm_buf});
    });
    return true;
}

}  // namespace detail_xmx

/// Phase XT-9A public launcher: Zero-global-weight-scratch on-the-fly XMX Prefill GEMM.
/// Expects row-scaled FP16 `X_f16 [T, K]` + `row_scales [T]`; writes `Y [T, y_stride]` directly.
inline bool launch_ds4_onthefly_prefill_xmx(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                            const sycl::half* X_f16, const float* row_scales, float* Y,
                                            uint32_t T, uint32_t N, uint32_t K, uint32_t y_stride,
                                            bool accumulate = false) {
#if ARCHI_DEVICE_NOT_INTEL
    (void) q; (void) W; (void) row_bytes; (void) ggml_type; (void) X_f16; (void) row_scales;
    (void) Y; (void) T; (void) N; (void) K; (void) y_stride; (void) accumulate;
    return false;
#else
    if (T == 0u || N == 0u || K == 0u || (K % 32u) != 0u) return false;
    if ((K % 256u) == 0u) {
        switch (ggml_type) {
            case 14: return detail_xmx::submit_onthefly_prefill_128<14>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
            case 13: return detail_xmx::submit_onthefly_prefill_128<13>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
            case 12: return detail_xmx::submit_onthefly_prefill_128<12>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
            case 8:  return detail_xmx::submit_onthefly_prefill_128<8>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
            case 39: return detail_xmx::submit_onthefly_prefill_128<39>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
            case 0:  return detail_xmx::submit_onthefly_prefill_32<0>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
            case 1:  return detail_xmx::submit_onthefly_prefill_32<1>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
            case 30: return detail_xmx::submit_onthefly_prefill_32<30>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
            case 2:  return detail_xmx::submit_onthefly_prefill_32<2>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
            default: {
                using Kn = detail_xmx::Ds4OnTheFlyPrefill256GenericXmxKernel;
                const uint32_t tiles_m = (T + Kn::WM - 1u) / Kn::WM;
                const uint32_t tiles_n = (N + Kn::WN - 1u) / Kn::WN;
                const size_t total_wg = (size_t) tiles_m * tiles_n;
                q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<sycl::half, 1> slm_buf(sycl::range<1>(Kn::kSlmHalfs), h);
                    h.parallel_for(sycl::nd_range<1>(total_wg * Kn::WG, Kn::WG),
                                   Kn{W, row_bytes, ggml_type, X_f16, row_scales, Y, T, N, K, y_stride,
                                      tiles_m, tiles_n, accumulate ? 1 : 0, slm_buf});
                });
                return true;
            }
        }
    }
    if ((K % 128u) == 0u) {
        if (ggml_type == 8)  return detail_xmx::submit_onthefly_prefill_128<8>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
        if (ggml_type == 39) return detail_xmx::submit_onthefly_prefill_128<39>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
    }
    switch (ggml_type) {
        case 0:  return detail_xmx::submit_onthefly_prefill_32<0>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
        case 1:  return detail_xmx::submit_onthefly_prefill_32<1>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
        case 30: return detail_xmx::submit_onthefly_prefill_32<30>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
        case 8:  return detail_xmx::submit_onthefly_prefill_32<8>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
        case 39: return detail_xmx::submit_onthefly_prefill_32<39>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
        case 2:  return detail_xmx::submit_onthefly_prefill_32<2>(q, W, row_bytes, X_f16, row_scales, Y, T, N, K, y_stride, accumulate);
        default: return false;
    }
#endif
}

inline bool ds4_slm_xmx_type_supported(int32_t ggml_type) noexcept {
    return (ggml_type == 14 || ggml_type == 13 || ggml_type == 8 || ggml_type == 16 || ggml_type == 19);
}

/// Public launcher: SLM on-the-fly dequant -> Xe2 XMX DPAS (FP16->FP32) for M in [1..8], K % 256 == 0.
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

inline bool launch_ds4_slm_xmx_fused_gate_up_swiglu(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu,
                                                    size_t row_bytes, int32_t ggml_type, const float* X, float* Y,
                                                    uint32_t M, uint32_t N, uint32_t K,
                                                    uint32_t x_stride, uint32_t y_stride, float clamp_val = 10.0f) {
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
