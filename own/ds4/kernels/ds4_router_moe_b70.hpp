// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/ds4_router_moe_b70.hpp - Phase DS-3.5 Xe2 SYCL kernels for DS4:
//   * Compile-time type-specialized Xe2 native SIMD16 quantized GEMV kernels (eliminating runtime 24-way dq_dispatch
//     switch pressure inside inner superblock loops) with work-group SLM activation tiling:
//       - Dedicated coalesced SIMD16 Q6_K (output.weight [129280,5120] hotspot), Q8_0, Q5_K
//       - Compile-time specialized SIMD16 IQ2_S, IQ2_XXS, IQ3_XXS, IQ1_S, IQ2_XS, Q2_K (2x16 lanes/SB + SLM X)
//       - Prefill path (T >= 16): row-scaled FP16 XMX joint_matrix GEMM via `own::xmx_gemm_b70::launch_gemm`
//   * Fused 8-Group Output LoRA GEMV (1 kernel instead of 24 pack/matmul/unpack launches per layer for T < 16)
//   * Layer-batched multi-expert MoE kernels (3 launches per tier/bank instead of 5-8 per expert):
//       1) BatchedExpertGateUpSwigluKernel<TYPE, MAX_NT>: fused gather + gate + up + P0-4 asym SwiGLU in 1 launch
//       2) BatchedExpertDownKernel<TYPE, MAX_NT>: batched down projection across all active experts
//       3) BatchedExpertDeterministicReduceKernel: strict ascending expert-ID accumulation (0-ULP OFF vs ON lossless!)
//   * P0-3: Pure-FP32 sqrt(softplus) MoE Router (bias for Top-6 selection only, unbiased weights * 1.5, Mode 1 pin)
//   * P0-4: Asymmetric SwiGLU clamp (up in [-10, +10], gate <= +10)
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0) and zero `h.depends_on(ev)` (in-order queue).
#pragma once

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "kernels/iq_dequant_b70.hpp"
#include "kernels/xmx_gemm_b70.hpp"
#include "mxfp4_b70.hpp"

namespace archi_own::ds4_sycl {

/// 64-byte aligned task descriptor for layer-batched multi-expert GPU execution (lives in host Pinned USM ring).
struct alignas(64) Ds4ExpertTaskDesc {
    const uint8_t* blob;     // Device pointer to expert blob (gate || up || down)
    int32_t tids[8];         // Token indices in [0, tc)
    float   twts[8];         // Router weights corresponding to tids[0..nt-1]
    uint32_t nt;             // Number of active tokens routed to this expert (1..6, max 8)
    uint32_t out_slot_base;  // Starting slot index in dev_batched_act_ / dev_batched_out_
};
static_assert(sizeof(Ds4ExpertTaskDesc) == 128 || sizeof(Ds4ExpertTaskDesc) == 64 || (sizeof(Ds4ExpertTaskDesc) % 64 == 0),
              "Ds4ExpertTaskDesc must be 64-byte aligned");

namespace detail_ds4_moe {

/// Row-wise RMSNorm: y[t, d] = x[t, d] * rsqrt(mean(x^2) + eps) * (w ? w[d] : 1.0f).
struct RmsNormRowsKernel {
    const float* x;   // [T, D]
    const float* w;   // [D] or nullptr
    float* y;         // [T, D]
    uint32_t T;
    uint32_t D;
    float eps;
    sycl::local_accessor<float, 1> smem;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        const float* xt = x + (size_t) t * D;
        float* yt = y + (size_t) t * D;

        float ss = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            const float v = xt[d];
            ss = sycl::fma(v, v, ss);
        }
        auto sg = it.get_sub_group();
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = ss;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t s = 0; s < lsz / 16u; ++s) tot += smem[s];
            smem[0] = 1.0f / sycl::sqrt(tot / (float) D + eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        if (w != nullptr) {
            for (uint32_t d = lid; d < D; d += lsz) yt[d] = xt[d] * inv * w[d];
        } else {
            for (uint32_t d = lid; d < D; d += lsz) yt[d] = xt[d] * inv;
        }
    }
};

/// P0-3: Pure-FP32 sqrt(softplus(logits)) MoE Router Top-K selection + unbiased weight normalization.
/// 1 work-group (256 WI) per token `t`. Supports up to 512 experts (DS4 has 384).
struct RouterSqrtSoftplusTopKKernel {
    const float* logits;         // [T, n_expert]
    const float* bias;           // [n_expert] or nullptr
    const int16_t* pinned_ids;   // [T, K] or nullptr (Mode 1 discrete pinning)
    int32_t* out_ids;            // [T, K]
    float* out_weights;          // [T, K]
    uint32_t T;
    uint32_t n_expert;           // 384
    uint32_t K;                  // 6
    float weights_scale;         // 1.5f
    sycl::local_accessor<float, 1> sm_scores;  // [512]
    sycl::local_accessor<float, 1> sm_biased;  // [512]

    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        const float* lt = logits + (size_t) t * n_expert;

        for (uint32_t e = lid; e < n_expert; e += lsz) {
            const float z = lt[e];
            const float sp = (z > 0.0f ? z : 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(z)));
            const float sc = sycl::sqrt(sp > 0.0f ? sp : 0.0f);
            sm_scores[e] = sc;
            sm_biased[e] = sc + (bias != nullptr ? bias[e] : 0.0f);
        }
        sycl::group_barrier(it.get_group());

        if (lid == 0u) {
            int32_t* ids = out_ids + (size_t) t * K;
            float* wts = out_weights + (size_t) t * K;
            if (pinned_ids != nullptr) {
                const int16_t* p = pinned_ids + (size_t) t * K;
                for (uint32_t i = 0; i < K; ++i) ids[i] = (int32_t) p[i];
            } else {
                // Exact Top-K selection over n_expert (384) with deterministic tie-break (lower id wins).
                for (uint32_t i = 0; i < K; ++i) {
                    float best_v = -1e38f;
                    int32_t best_e = 0;
                    for (uint32_t e = 0; e < n_expert; ++e) {
                        const float v = sm_biased[e];
                        if (v > best_v) {
                            best_v = v;
                            best_e = (int32_t) e;
                        }
                    }
                    ids[i] = best_e;
                    sm_biased[(uint32_t) best_e] = -1e38f;
                }
            }
            float sum_s = 1e-20f;
            for (uint32_t i = 0; i < K; ++i) sum_s += sm_scores[(uint32_t) ids[i]];
            const float inv_s = weights_scale / sum_s;
            for (uint32_t i = 0; i < K; ++i) wts[i] = sm_scores[(uint32_t) ids[i]] * inv_s;
        }
    }
};

/// P0-4: Asymmetric SwiGLU clamp: up in [-clamp, +clamp], gate <= +clamp (NO lower clamp!), out = silu(gate) * up.
struct SwiGluAsymKernel {
    const float* gate;
    const float* up;
    float* out;
    size_t count;
    float clamp_val;

    void operator()(sycl::id<1> id) const {
#pragma clang fp reciprocal(off)
        const size_t i = id[0];
        if (i >= count) return;
        float g = gate[i];
        float u = up[i];
        if (g > clamp_val) g = clamp_val;
        if (u > clamp_val) u = clamp_val;
        if (u < -clamp_val) u = -clamp_val;
        const float silu_g = g / (1.0f + sycl::exp(-g));
        out[i] = silu_g * u;
    }
};

/// Convert F32 [T, K] to row-scaled FP16 [T, K] + `row_scales[T]` so FP16 XMX never overflows or underflows.
struct F32ToScaledF16Kernel {
    const float* src;      // [T, K]
    sycl::half* dst;       // [T, K]
    float* row_scales;     // [T]
    uint32_t T;
    uint32_t K;
    sycl::local_accessor<float, 1> smem;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        const float* sr = src + (size_t) t * K;
        sycl::half* dr = dst + (size_t) t * K;

        float amax = 0.0f;
        for (uint32_t k = lid; k < K; k += lsz) {
            amax = sycl::fmax(amax, sycl::fabs(sr[k]));
        }
        auto sg = it.get_sub_group();
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = amax;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float mx = 0.0f;
            for (uint32_t s = 0; s < lsz / 16u; ++s) mx = sycl::fmax(mx, smem[s]);
            float sc = 1.0f;
            float inv = 1.0f;
            if (mx > 0.0f) {
                const uint32_t mx_u = sycl::bit_cast<uint32_t>(mx);
                int32_t exp_mx = (int32_t) ((mx_u >> 23) & 0xFFu) - 127;
                if (exp_mx < -126) exp_mx = -126;
                int32_t shift = exp_mx - 8;  // maps mx into [256.0, 512.0)
                if (shift < -120) shift = -120;
                if (shift > 120) shift = 120;
                sc = sycl::bit_cast<float>((uint32_t) (shift + 127) << 23);
                inv = sycl::bit_cast<float>((uint32_t) (127 - shift) << 23);
            }
            smem[0] = inv;
            row_scales[t] = sc;
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        for (uint32_t k = lid; k < K; k += lsz) {
            dr[k] = sycl::half(sr[k] * inv);
        }
    }
};

/// Multiply each row `t` of Y[T, N] by `row_scales[t]`.
struct RescaleRowsKernel {
    float* Y;
    const float* row_scales;
    uint32_t T;
    uint32_t N;
    uint32_t ldy;

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t n = (uint32_t) it.get_global_id(1);
        if (t >= T || n >= N) return;
        const float sc = row_scales[t];
        if (sc != 1.0f) Y[(size_t) t * ldy + n] *= sc;
    }
};

/// Dequantize F32, F16, or BF16 flat array into FP16.
struct FlatToF16Kernel {
    const void* src;
    sycl::half* dst;
    size_t count;
    int32_t ggml_type;  // 0 = F32, 1 = F16, 30 = BF16

    void operator()(sycl::id<1> id) const {
        const size_t i = id[0];
        if (i >= count) return;
        if (ggml_type == 0) {
            dst[i] = sycl::half(reinterpret_cast<const float*>(src)[i]);
        } else if (ggml_type == 1) {
            dst[i] = reinterpret_cast<const sycl::half*>(src)[i];
        } else if (ggml_type == 30) {
            const uint16_t b = reinterpret_cast<const uint16_t*>(src)[i];
            dst[i] = sycl::half(sycl::bit_cast<float>((uint32_t) b << 16));
        }
    }
};

// =================================================================================================
// Compile-time type-specialized Xe2 native SIMD16 GEMV kernels (SLM activation tiling, zero switch)
// =================================================================================================

/// Compile-time single-type superblock dequantizer (covers ALL DS4 quantized types; zero runtime switch!).
template <int TYPE, typename Out>
inline void dq_one_ds4(const void* vx, int64_t ibs, const Out& o, int tid) {
    if constexpr (TYPE == 16) own::iq_dequant_b70::dq_iq2_xxs(vx, ibs, o, tid);
    else if constexpr (TYPE == 17) own::iq_dequant_b70::dq_iq2_xs(vx, ibs, o, tid);
    else if constexpr (TYPE == 18) own::iq_dequant_b70::dq_iq3_xxs(vx, ibs, o, tid);
    else if constexpr (TYPE == 19) own::iq_dequant_b70::dq_iq1_s(vx, ibs, o, tid);
    else if constexpr (TYPE == 22) own::iq_dequant_b70::dq_iq2_s(vx, ibs, o, tid);
    else if constexpr (TYPE == 10) own::iq_dequant_b70::dq_q2_k(vx, ibs, o, tid);
    else if constexpr (TYPE == 13) own::iq_dequant_b70::dq_q5_k(vx, ibs, o, tid);
    else if constexpr (TYPE == 14) own::iq_dequant_b70::dq_q6_k(vx, ibs, o, tid);
    else if constexpr (TYPE == 8)  own::iq_dequant_b70::dq_q8_0(vx, ibs, o, tid);
    else static_assert(TYPE == 16, "dq_one_ds4: unsupported type");
}

/// Dot-product collector reading the current 256-element activation superblock from work-group SLM `sm_x[NC * 256]`.
template <int NC>
struct DotAccumSmem {
    const float* sm_x;  // [NC, 256] in local memory
    float* acc;         // [NC] in registers

    template <int M>
    void put(int off, const float* vals) const {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float* xc = sm_x + c * 256 + off;
            float s = acc[c];
#pragma unroll
            for (int j = 0; j < M; ++j) {
                s = sycl::fma(vals[j], xc[j], s);
            }
            acc[c] = s;
        }
    }
};

/// Dynamic-count (`nt <= MAX_NT`) SLM dot-product collector for batched multi-expert kernels (0-ULP identical to NC=1!).
template <int MAX_NT>
struct DotAccumSmemDyn {
    const float* sm_x;  // [MAX_NT, 256] in local memory
    float* acc;         // [MAX_NT] in registers
    uint32_t nt;

    template <int M>
    void put(int off, const float* vals) const {
        if constexpr (MAX_NT == 1) {
            const float* xc = sm_x + off;
            float s = acc[0];
#pragma unroll
            for (int j = 0; j < M; ++j) s = sycl::fma(vals[j], xc[j], s);
            acc[0] = s;
        } else {
            for (uint32_t c = 0; c < nt; ++c) {
                const float* xc = sm_x + c * 256u + (uint32_t) off;
                float s = acc[c];
#pragma unroll
                for (int j = 0; j < M; ++j) s = sycl::fma(vals[j], xc[j], s);
                acc[c] = s;
            }
        }
    }
};

/// Direct FP32-activation x Dense (F32 / F16 / BF16) weight GEMV for NC tokens (SIMD16 + SLM X tile).
template <int NC, int DENSE_TY>
struct DenseGemvSpecKernel {
    const void* W;         // [N, K] in F32 (0), F16 (1), or BF16 (30)
    const float* X;        // [NC, K] with stride `x_stride`
    float* Y;              // [NC, N] with stride `y_stride`
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> sm_x;  // [NC * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_id(0);  // 0..127
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15
        const uint32_t r = (uint32_t) it.get_group(0) * 8u + (uint32_t) sg.get_group_linear_id();
        const bool active = (r < N);

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        float* sx = sm_x.get_multi_ptr<sycl::access::decorated::no>().get();

        for (uint32_t k0 = 0; k0 < K; k0 += 256u) {
            const uint32_t tile_k = (K - k0 < 256u) ? (K - k0) : 256u;
            for (int c = 0; c < NC; ++c) {
                const float* xc = X + (size_t) c * x_stride + k0;
                for (uint32_t j = lid; j < tile_k; j += 128u) {
                    sx[c * 256 + j] = xc[j];
                }
            }
            sycl::group_barrier(it.get_group());

            if (active) {
                if constexpr (DENSE_TY == 0) {
                    const float* wr = reinterpret_cast<const float*>(W) + (size_t) r * K + k0;
                    for (uint32_t j = lane; j < tile_k; j += 16u) {
                        const float wv = wr[j];
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[c] = sycl::fma(wv, sx[c * 256 + j], acc[c]);
                    }
                } else if constexpr (DENSE_TY == 1) {
                    const sycl::half* wr = reinterpret_cast<const sycl::half*>(W) + (size_t) r * K + k0;
                    for (uint32_t j = lane; j < tile_k; j += 16u) {
                        const float wv = (float) wr[j];
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[c] = sycl::fma(wv, sx[c * 256 + j], acc[c]);
                    }
                } else {
                    const uint16_t* wr = reinterpret_cast<const uint16_t*>(W) + (size_t) r * K + k0;
                    for (uint32_t j = lane; j < tile_k; j += 16u) {
                        const float wv = sycl::bit_cast<float>((uint32_t) wr[j] << 16);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[c] = sycl::fma(wv, sx[c * 256 + j], acc[c]);
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        if (active) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    float& dst = Y[(size_t) c * y_stride + r];
                    dst = accumulate ? (dst + s) : s;
                }
            }
        }
    }
};

/// Dedicated Xe2 SIMD16 Q6_K GEMV (hotspot: `output.weight [129280, 5120]` + Attention/Engram Q6_K).
/// Coalesced 16-lane decode (eliminates scalar `put<1>` overhead) + work-group SLM activation tiling (8 rows/WG).
template <int NC>
struct Q6KGemvF32Kernel {
    const uint8_t* W;      // [N, row_bytes] in GGML_TYPE_Q6_K (14)
    size_t row_bytes;
    const float* X;        // [NC, K]
    float* Y;              // [NC, N]
    uint32_t N;
    uint32_t K;            // multiple of 256
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> sm_x;  // [NC * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_id(0);         // 0..127
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15
        const uint32_t r = (uint32_t) it.get_group(0) * 8u + (uint32_t) sg.get_group_linear_id();
        const bool active = (r < N);

        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) r * row_bytes);
        const uint32_t nsb = K / 256u;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        float* sx = sm_x.get_multi_ptr<sycl::access::decorated::no>().get();

        for (uint32_t sb = 0; sb < nsb; ++sb) {
            const size_t k_off = (size_t) sb * 256u;
            for (int c = 0; c < NC; ++c) {
                const float* xc = X + (size_t) c * x_stride + k_off;
                sx[c * 256 + lid] = xc[lid];
                sx[c * 256 + lid + 128u] = xc[lid + 128u];
            }
            sycl::group_barrier(it.get_group());

            if (active) {
                const own::iq_ggml::block_q6_K* x = blks + sb;
                const float d = (float) x->d;
#pragma unroll
                for (int ip = 0; ip < 2; ++ip) {
                    const uint8_t* ql_base = x->ql + (ptrdiff_t) 64 * ip;
                    const uint8_t* qh_base = x->qh + (ptrdiff_t) 32 * ip;
                    const int8_t* sc0 = x->scales + 8 * ip;
                    // Pass h=0: il = lane (0..15, sc offset 0); Pass h=1: il = lane + 16 (16..31, sc offset 1)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int il = (int) lane + 16 * h;
                        const uint8_t ql0 = ql_base[il];
                        const uint8_t ql1 = ql_base[il + 32];
                        const uint8_t qh = qh_base[il];
                        const int8_t* sc = sc0 + h;
                        const float d0 = d * (float) sc[0];
                        const float d2 = d * (float) sc[2];
                        const float d4 = d * (float) sc[4];
                        const float d6 = d * (float) sc[6];
                        const float w0 = d0 * (float) ((int) ((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32);
                        const float w1 = d2 * (float) ((int) ((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32);
                        const float w2 = d4 * (float) ((int) ((ql0 >> 4)    | (((qh >> 4) & 3u) << 4)) - 32);
                        const float w3 = d6 * (float) ((int) ((ql1 >> 4)    | (((qh >> 6) & 3u) << 4)) - 32);
                        const int base = 128 * ip + il;
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const float* xc = sx + c * 256 + base;
                            float s = acc[c];
                            s = sycl::fma(w0, xc[0], s);
                            s = sycl::fma(w1, xc[32], s);
                            s = sycl::fma(w2, xc[64], s);
                            s = sycl::fma(w3, xc[96], s);
                            acc[c] = s;
                        }
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        if (active) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float tot = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    float& dst = Y[(size_t) c * y_stride + r];
                    dst = accumulate ? (dst + tot) : tot;
                }
            }
        }
    }
};

/// Dedicated Xe2 SIMD16 Q8_0 GEMV (any K % 32 == 0) with 256-element SLM activation tiling (8 rows/WG).
template <int NC>
struct Q80GemvSpecKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> sm_x;  // [NC * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_id(0);         // 0..127
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15
        const uint32_t r = (uint32_t) it.get_group(0) * 8u + (uint32_t) sg.get_group_linear_id();
        const bool active = (r < N);

        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) r * row_bytes);
        const uint32_t nb = K / 32u;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        float* sx = sm_x.get_multi_ptr<sycl::access::decorated::no>().get();

        for (uint32_t b0 = 0; b0 < nb; b0 += 8u) {
            const uint32_t b_cnt = (nb - b0 < 8u) ? (nb - b0) : 8u;
            const uint32_t tile_k = b_cnt * 32u;
            const size_t k_off = (size_t) b0 * 32u;
            for (int c = 0; c < NC; ++c) {
                const float* xc = X + (size_t) c * x_stride + k_off;
                for (uint32_t j = lid; j < tile_k; j += 128u) {
                    sx[c * 256 + j] = xc[j];
                }
            }
            sycl::group_barrier(it.get_group());

            if (active) {
                for (uint32_t bi = 0; bi < b_cnt; ++bi) {
                    const auto& blk = blks[b0 + bi];
                    const float d = (float) blk.d;
                    const float w0 = d * (float) blk.qs[lane];
                    const float w1 = d * (float) blk.qs[lane + 16u];
                    const uint32_t ko = bi * 32u + lane;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float* xc = sx + c * 256 + ko;
                        acc[c] = sycl::fma(w0, xc[0], acc[c]);
                        acc[c] = sycl::fma(w1, xc[16], acc[c]);
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        if (active) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float tot = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    float& dst = Y[(size_t) c * y_stride + r];
                    dst = accumulate ? (dst + tot) : tot;
                }
            }
        }
    }
};

/// Compile-time specialized Xe2 native SIMD16 Quantized GEMV for 256-element superblock types
/// (`IQ2_S, IQ2_XXS, IQ3_XXS, IQ1_S, IQ2_XS, Q2_K, Q5_K`).
/// 1 SIMD16 subgroup = 1 output row (each lane covers tid=lane & tid=lane+16 -> half GRF vs SIMD32!).
/// 8 rows/WG share the 256-element activation tile in SLM (`sm_x[NC * 256]`).
template <int TYPE, int NC>
struct QuantGemvSpecKernel {
    const uint8_t* W;      // [N, row_bytes]
    size_t row_bytes;
    const float* X;        // [NC, K]
    float* Y;              // [NC, N]
    uint32_t N;
    uint32_t K;            // multiple of 256
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> sm_x;  // [NC * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_id(0);         // 0..127
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15
        const uint32_t r = (uint32_t) it.get_group(0) * 8u + (uint32_t) sg.get_group_linear_id();
        const bool active = (r < N);

        const uint8_t* wr = W + (size_t) r * row_bytes;
        const int64_t nsb = (int64_t) (K / 256u);
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        float* sx = sm_x.get_multi_ptr<sycl::access::decorated::no>().get();

        for (int64_t sb = 0; sb < nsb; ++sb) {
            const size_t k_off = (size_t) sb * 256u;
            for (int c = 0; c < NC; ++c) {
                const float* xc = X + (size_t) c * x_stride + k_off;
                sx[c * 256 + lid] = xc[lid];
                sx[c * 256 + lid + 128u] = xc[lid + 128u];
            }
            sycl::group_barrier(it.get_group());

            if (active) {
                const DotAccumSmem<NC> dot_acc{sx, acc};
                dq_one_ds4<TYPE>(wr, sb, dot_acc, (int) lane);
                dq_one_ds4<TYPE>(wr, sb, dot_acc, (int) (lane + 16u));
            }
            sycl::group_barrier(it.get_group());
        }

        if (active) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float tot = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    float& dst = Y[(size_t) c * y_stride + r];
                    dst = accumulate ? (dst + tot) : tot;
                }
            }
        }
    }
};

/// Generic fallback GEMV for rare/unspecialized GGML types (never hit on DS4 production tensors).
template <int NC>
struct DotAccumGlobal {
    const float* X;
    size_t base;
    uint32_t x_stride;
    float* acc;

    template <int M>
    void put(int off, const float* vals) const {
        const size_t k0 = base + (size_t) off;
        for (int c = 0; c < NC; ++c) {
            const float* xc = X + (size_t) c * x_stride + k0;
            float s = acc[c];
            for (int j = 0; j < M; ++j) s = sycl::fma(vals[j], xc[j], s);
            acc[c] = s;
        }
    }
};

template <int NC>
struct QuantGemvFallbackKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t ggml_type;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) (it.get_global_id(0) / 32u);
        if (r >= N) return;
        const uint8_t* wr = W + (size_t) r * row_bytes;
        const int64_t nsb = (int64_t) (K / 256u);
        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        for (int64_t sb = 0; sb < nsb; ++sb) {
            const DotAccumGlobal<NC> dot_acc{X, (size_t) sb * 256u, x_stride, acc};
            own::iq_dequant_b70::dq_dispatch(ggml_type, wr, sb, dot_acc, (int) lane);
        }
        for (int c = 0; c < NC; ++c) {
            const float tot = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) {
                float& dst = Y[(size_t) c * y_stride + r];
                dst = accumulate ? (dst + tot) : tot;
            }
        }
    }
};

// =================================================================================================
// Fused 8-Group Block-Diagonal Output LoRA GEMV (24 launches/layer -> 1 launch/layer for T < 16!)
// =================================================================================================

template <int NC>
struct GroupedQ80GemvKernel {
    const uint8_t* W;       // [G, N_g, row_bytes]
    size_t row_bytes;
    const float* X;         // [NC, G * K_g] with stride x_stride
    float* Y;               // [NC, G * N_g] with stride y_stride
    uint32_t G;
    uint32_t N_g;
    uint32_t K_g;
    uint32_t x_stride;
    uint32_t y_stride;
    sycl::local_accessor<float, 1> sm_x;  // [NC * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t lid = (uint32_t) it.get_local_id(1);
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) it.get_group(1) * 8u + (uint32_t) sg.get_group_linear_id();
        const bool active = (g < G && r < N_g);

        const uint8_t* Wg = W + ((size_t) g * N_g + r) * row_bytes;
        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q8_0*>(Wg);
        const uint32_t nb = K_g / 32u;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        float* sx = sm_x.get_multi_ptr<sycl::access::decorated::no>().get();
        const size_t x_col0 = (size_t) g * K_g;

        for (uint32_t b0 = 0; b0 < nb; b0 += 8u) {
            const uint32_t b_cnt = (nb - b0 < 8u) ? (nb - b0) : 8u;
            const uint32_t tile_k = b_cnt * 32u;
            const size_t k_off = x_col0 + (size_t) b0 * 32u;
            for (int c = 0; c < NC; ++c) {
                const float* xc = X + (size_t) c * x_stride + k_off;
                for (uint32_t j = lid; j < tile_k; j += 128u) sx[c * 256 + j] = xc[j];
            }
            sycl::group_barrier(it.get_group());

            if (active) {
                for (uint32_t bi = 0; bi < b_cnt; ++bi) {
                    const auto& blk = blks[b0 + bi];
                    const float d = (float) blk.d;
                    const float w0 = d * (float) blk.qs[lane];
                    const float w1 = d * (float) blk.qs[lane + 16u];
                    const uint32_t ko = bi * 32u + lane;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float* xc = sx + c * 256 + ko;
                        acc[c] = sycl::fma(w0, xc[0], acc[c]);
                        acc[c] = sycl::fma(w1, xc[16], acc[c]);
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        if (active) {
            const size_t y_col = (size_t) g * N_g + r;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float tot = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) Y[(size_t) c * y_stride + y_col] = tot;
            }
        }
    }
};

template <int NC>
struct GroupedQ6KGemvKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t G;
    uint32_t N_g;
    uint32_t K_g;
    uint32_t x_stride;
    uint32_t y_stride;
    sycl::local_accessor<float, 1> sm_x;  // [NC * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t lid = (uint32_t) it.get_local_id(1);
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) it.get_group(1) * 8u + (uint32_t) sg.get_group_linear_id();
        const bool active = (g < G && r < N_g);

        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + ((size_t) g * N_g + r) * row_bytes);
        const uint32_t nsb = K_g / 256u;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        float* sx = sm_x.get_multi_ptr<sycl::access::decorated::no>().get();
        const size_t x_col0 = (size_t) g * K_g;

        for (uint32_t sb = 0; sb < nsb; ++sb) {
            const size_t k_off = x_col0 + (size_t) sb * 256u;
            for (int c = 0; c < NC; ++c) {
                const float* xc = X + (size_t) c * x_stride + k_off;
                sx[c * 256 + lid] = xc[lid];
                sx[c * 256 + lid + 128u] = xc[lid + 128u];
            }
            sycl::group_barrier(it.get_group());

            if (active) {
                const own::iq_ggml::block_q6_K* x = blks + sb;
                const float d = (float) x->d;
#pragma unroll
                for (int ip = 0; ip < 2; ++ip) {
                    const uint8_t* ql_base = x->ql + (ptrdiff_t) 64 * ip;
                    const uint8_t* qh_base = x->qh + (ptrdiff_t) 32 * ip;
                    const int8_t* sc0 = x->scales + 8 * ip;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int il = (int) lane + 16 * h;
                        const uint8_t ql0 = ql_base[il];
                        const uint8_t ql1 = ql_base[il + 32];
                        const uint8_t qh = qh_base[il];
                        const int8_t* sc = sc0 + h;
                        const float d0 = d * (float) sc[0];
                        const float d2 = d * (float) sc[2];
                        const float d4 = d * (float) sc[4];
                        const float d6 = d * (float) sc[6];
                        const float w0 = d0 * (float) ((int) ((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32);
                        const float w1 = d2 * (float) ((int) ((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32);
                        const float w2 = d4 * (float) ((int) ((ql0 >> 4)    | (((qh >> 4) & 3u) << 4)) - 32);
                        const float w3 = d6 * (float) ((int) ((ql1 >> 4)    | (((qh >> 6) & 3u) << 4)) - 32);
                        const int base = 128 * ip + il;
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const float* xc = sx + c * 256 + base;
                            float s = acc[c];
                            s = sycl::fma(w0, xc[0], s);
                            s = sycl::fma(w1, xc[32], s);
                            s = sycl::fma(w2, xc[64], s);
                            s = sycl::fma(w3, xc[96], s);
                            acc[c] = s;
                        }
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        if (active) {
            const size_t y_col = (size_t) g * N_g + r;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float tot = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) Y[(size_t) c * y_stride + y_col] = tot;
            }
        }
    }
};

// =================================================================================================
// Layer-Batched Multi-Expert MoE Kernels (3 launches/batch, strict ascending expert-ID determinism!)
// =================================================================================================

/// Kernel 1: Fused Gather + Gate GEMV + Up GEMV + P0-4 Asymmetric SwiGLU across all `n_tasks` experts in one launch!
///   * 1 WG (128 WI = 8 SIMD16 subgroups) computes 8 rows of BOTH gate and up for expert `tasks[task_idx]`,
///     sharing a single SLM activation tile `sm_x[MAX_NT * 256]` between gate & up.
///   * Output is written contiguously to `batched_act[(td.out_slot_base + c) * d_ff + r]`.
template <int TYPE, int MAX_NT>
struct BatchedExpertGateUpSwigluKernel {
    const Ds4ExpertTaskDesc* tasks;  // [n_tasks] in host Pinned USM (or device)
    const float* X;                  // dev_h_norm_ [tc, D]
    float* batched_act;              // [total_hits, d_ff]
    uint32_t n_tasks;
    uint32_t D;                      // multiple of 256
    uint32_t d_ff;
    size_t gu_rb;
    size_t up_off;
    float clamp_val;
    sycl::local_accessor<float, 1> sm_x;  // [MAX_NT * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t task_idx = (uint32_t) it.get_group(0);
        if (task_idx >= n_tasks) return;
        const uint32_t lid = (uint32_t) it.get_local_id(1);         // 0..127
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15
        const uint32_t r = (uint32_t) it.get_group(1) * 8u + (uint32_t) sg.get_group_linear_id();
        const bool active = (r < d_ff);

        const Ds4ExpertTaskDesc td = tasks[task_idx];
        const uint32_t nt = (MAX_NT == 1) ? 1u : td.nt;
        const uint8_t* wg_row = td.blob + (size_t) r * gu_rb;
        const uint8_t* wu_row = td.blob + up_off + (size_t) r * gu_rb;

        float g_acc[MAX_NT];
        float u_acc[MAX_NT];
#pragma unroll
        for (int c = 0; c < MAX_NT; ++c) {
            g_acc[c] = 0.0f;
            u_acc[c] = 0.0f;
        }

        float* sx = sm_x.get_multi_ptr<sycl::access::decorated::no>().get();
        const int64_t nsb = (int64_t) (D / 256u);

        for (int64_t sb = 0; sb < nsb; ++sb) {
            const size_t k_off = (size_t) sb * 256u;
            for (uint32_t c = 0; c < nt; ++c) {
                const float* xc = X + (size_t) td.tids[c] * D + k_off;
                sx[c * 256u + lid] = xc[lid];
                sx[c * 256u + lid + 128u] = xc[lid + 128u];
            }
            sycl::group_barrier(it.get_group());

            if (active) {
                const DotAccumSmemDyn<MAX_NT> g_dot{sx, g_acc, nt};
                dq_one_ds4<TYPE>(wg_row, sb, g_dot, (int) lane);
                dq_one_ds4<TYPE>(wg_row, sb, g_dot, (int) (lane + 16u));

                const DotAccumSmemDyn<MAX_NT> u_dot{sx, u_acc, nt};
                dq_one_ds4<TYPE>(wu_row, sb, u_dot, (int) lane);
                dq_one_ds4<TYPE>(wu_row, sb, u_dot, (int) (lane + 16u));
            }
            sycl::group_barrier(it.get_group());
        }

        if (active) {
            for (uint32_t c = 0; c < nt; ++c) {
                float g = sycl::reduce_over_group(sg, g_acc[c], sycl::plus<float>());
                float u = sycl::reduce_over_group(sg, u_acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    if (g > clamp_val) g = clamp_val;
                    if (u > clamp_val) u = clamp_val;
                    if (u < -clamp_val) u = -clamp_val;
                    const float act = (g / (1.0f + sycl::exp(-g))) * u;
                    batched_act[(size_t) (td.out_slot_base + c) * d_ff + r] = act;
                }
            }
        }
    }
};

/// Kernel 2: Batched Down projection across all `n_tasks` experts in one launch!
///   * Reads `batched_act[(td.out_slot_base + c) * d_ff]` into SLM and writes `batched_out[(td.out_slot_base + c) * D + r]`.
template <int TYPE, int MAX_NT>
struct BatchedExpertDownKernel {
    const Ds4ExpertTaskDesc* tasks;  // [n_tasks]
    const float* batched_act;        // [total_hits, d_ff]
    float* batched_out;              // [total_hits, D]
    uint32_t n_tasks;
    uint32_t D;
    uint32_t d_ff;                   // multiple of 256
    size_t d_rb;
    size_t down_off;
    sycl::local_accessor<float, 1> sm_x;  // [MAX_NT * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t task_idx = (uint32_t) it.get_group(0);
        if (task_idx >= n_tasks) return;
        const uint32_t lid = (uint32_t) it.get_local_id(1);
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) it.get_group(1) * 8u + (uint32_t) sg.get_group_linear_id();
        const bool active = (r < D);

        const Ds4ExpertTaskDesc td = tasks[task_idx];
        const uint32_t nt = (MAX_NT == 1) ? 1u : td.nt;
        const uint8_t* wd_row = td.blob + down_off + (size_t) r * d_rb;

        float acc[MAX_NT];
#pragma unroll
        for (int c = 0; c < MAX_NT; ++c) acc[c] = 0.0f;

        float* sx = sm_x.get_multi_ptr<sycl::access::decorated::no>().get();
        const int64_t nsb = (int64_t) (d_ff / 256u);

        for (int64_t sb = 0; sb < nsb; ++sb) {
            const size_t k_off = (size_t) sb * 256u;
            for (uint32_t c = 0; c < nt; ++c) {
                const float* xc = batched_act + (size_t) (td.out_slot_base + c) * d_ff + k_off;
                sx[c * 256u + lid] = xc[lid];
                sx[c * 256u + lid + 128u] = xc[lid + 128u];
            }
            sycl::group_barrier(it.get_group());

            if (active) {
                const DotAccumSmemDyn<MAX_NT> dot_acc{sx, acc, nt};
                dq_one_ds4<TYPE>(wd_row, sb, dot_acc, (int) lane);
                dq_one_ds4<TYPE>(wd_row, sb, dot_acc, (int) (lane + 16u));
            }
            sycl::group_barrier(it.get_group());
        }

        if (active) {
            for (uint32_t c = 0; c < nt; ++c) {
                const float tot = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) batched_out[(size_t) (td.out_slot_base + c) * D + r] = tot;
            }
        }
    }
};

/// Kernel 3: Strict ascending expert-ID deterministic weighted accumulation into `dst[tc, D]`.
/// Guarantees 0-ULP bit-identical summation order between DSpark OFF (tc=1) and DSpark ON (tc<=6)!
struct BatchedExpertDeterministicReduceKernel {
    const Ds4ExpertTaskDesc* tasks;  // [n_tasks] sorted in ascending expert-ID order
    const float* batched_out;        // [total_hits, D]
    float* dst;                      // dev_sub_out_ [tc, D]
    uint32_t n_tasks;
    uint32_t tc;
    uint32_t D;

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t d = (uint32_t) it.get_global_id(1);
        if (t >= tc || d >= D) return;
        float sum = dst[(size_t) t * D + d];
        for (uint32_t ti = 0; ti < n_tasks; ++ti) {
            const Ds4ExpertTaskDesc& td = tasks[ti];
            for (uint32_t c = 0; c < td.nt; ++c) {
                if (td.tids[c] == (int32_t) t) {
                    sum += td.twts[c] * batched_out[(size_t) (td.out_slot_base + c) * D + d];
                    break;  // each token appears at most once per expert
                }
            }
        }
        dst[(size_t) t * D + d] = sum;
    }
};

/// Add weighted rows from expert output `src[nt, D]` into `dst[T, D]` using `tok_ids[nt]` and `tok_weights[nt]`.
struct ScatterAddWeightedKernel {
    const float* src;          // [nt, D]
    const int32_t* tok_ids;    // [nt]
    const float* tok_weights;  // [nt]
    float* dst;                // [T, D]
    uint32_t nt;
    uint32_t D;

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t i = (uint32_t) it.get_global_id(0);
        const uint32_t d = (uint32_t) it.get_global_id(1);
        if (i >= nt || d >= D) return;
        const int32_t tok = tok_ids[i];
        const float w = tok_weights[i];
        dst[(size_t) tok * D + d] += w * src[(size_t) i * D + d];
    }
};

/// Gather `nt` rows from `src[T, D]` into contiguous `dst[nt, D]` using `tok_ids[nt]`.
struct GatherRowsKernel {
    const float* src;
    const int32_t* tok_ids;
    float* dst;
    uint32_t nt;
    uint32_t D;

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t i = (uint32_t) it.get_global_id(0);
        const uint32_t d = (uint32_t) it.get_global_id(1);
        if (i >= nt || d >= D) return;
        dst[(size_t) i * D + d] = src[(size_t) tok_ids[i] * D + d];
    }
};

/// Simple vector add / scale helpers.
struct AddInplaceKernel {
    float* dst;
    const float* src;
    size_t count;
    float alpha;
    void operator()(sycl::id<1> id) const {
        const size_t i = id[0];
        if (i < count) dst[i] += alpha * src[i];
    }
};

struct ScaleInplaceKernel {
    float* dst;
    size_t count;
    float alpha;
    void operator()(sycl::id<1> id) const {
        const size_t i = id[0];
        if (i < count) dst[i] *= alpha;
    }
};

/// Pack a strided sub-matrix `[T, cols]` from `src[T, src_stride]` starting at column `col_off` into contiguous `dst[T, cols]`.
struct PackStridedColsKernel {
    const float* src;
    float* dst;
    uint32_t T;
    uint32_t cols;
    uint32_t src_stride;
    uint32_t col_off;
    void operator()(sycl::nd_item<2> it) const {
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t c = (uint32_t) it.get_global_id(1);
        if (t < T && c < cols) dst[(size_t) t * cols + c] = src[(size_t) t * src_stride + col_off + c];
    }
};

/// Unpack contiguous `src[T, cols]` into `dst[T, dst_stride]` starting at column `col_off`.
struct UnpackStridedColsKernel {
    const float* src;
    float* dst;
    uint32_t T;
    uint32_t cols;
    uint32_t dst_stride;
    uint32_t col_off;
    void operator()(sycl::nd_item<2> it) const {
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t c = (uint32_t) it.get_global_id(1);
        if (t < T && c < cols) dst[(size_t) t * dst_stride + col_off + c] = src[(size_t) t * cols + c];
    }
};

// ---- Launchers for specialized GEMV kernels -----------------------------------------------------

template <int NC>
inline void launch_dense_gemv_n(sycl::queue& q, const void* W, int32_t ggml_type, const float* X, float* Y,
                                uint32_t N, uint32_t K, uint32_t x_stride, uint32_t y_stride, bool acc) {
    const size_t wg = 128;  // 8 SIMD16 subgroups = 8 rows per WG
    const size_t n_wg = ((size_t) N + 7u) / 8u;
    const size_t gs = n_wg * wg;
    const int32_t ai = acc ? 1 : 0;
    if (ggml_type == 0) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_x((size_t) NC * 256u, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           DenseGemvSpecKernel<NC, 0>{W, X, Y, N, K, x_stride, y_stride, ai, sm_x});
        });
    } else if (ggml_type == 1) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_x((size_t) NC * 256u, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           DenseGemvSpecKernel<NC, 1>{W, X, Y, N, K, x_stride, y_stride, ai, sm_x});
        });
    } else {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_x((size_t) NC * 256u, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           DenseGemvSpecKernel<NC, 30>{W, X, Y, N, K, x_stride, y_stride, ai, sm_x});
        });
    }
}

template <int TYPE, int NC>
inline void submit_quant_spec(sycl::queue& q, const uint8_t* W, size_t row_bytes, const float* X, float* Y,
                              uint32_t N, uint32_t K, uint32_t x_stride, uint32_t y_stride, int32_t ai) {
    const size_t wg = 128;  // 8 SIMD16 subgroups = 8 rows per WG
    const size_t gs = (((size_t) N + 7u) / 8u) * wg;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_x((size_t) NC * 256u, h);
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       QuantGemvSpecKernel<TYPE, NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, sm_x});
    });
}

template <int NC>
inline void launch_quant_gemv_n(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                const float* X, float* Y, uint32_t N, uint32_t K,
                                uint32_t x_stride, uint32_t y_stride, bool acc) {
    const int32_t ai = acc ? 1 : 0;
    const size_t wg = 128;
    const size_t gs = (((size_t) N + 7u) / 8u) * wg;

    if (ggml_type == 8) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_x((size_t) NC * 256u, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           Q80GemvSpecKernel<NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, sm_x});
        });
        return;
    }
    if (ggml_type == 14 && (K % 256u) == 0u) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_x((size_t) NC * 256u, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           Q6KGemvF32Kernel<NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, sm_x});
        });
        return;
    }
    if ((K % 256u) == 0u) {
        switch (ggml_type) {
            case 22: submit_quant_spec<22, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 16: submit_quant_spec<16, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 18: submit_quant_spec<18, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 19: submit_quant_spec<19, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 17: submit_quant_spec<17, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 10: submit_quant_spec<10, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 13: submit_quant_spec<13, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            default: break;
        }
    }
    const size_t wg32 = 256;
    const size_t gs32 = ((size_t) N * 32u + wg32 - 1u) / wg32 * wg32;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs32, wg32),
                       QuantGemvFallbackKernel<NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, ggml_type, ai});
    });
}

template <int NC>
inline bool launch_grouped_gemv_n(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                  const float* X, float* Y, uint32_t G, uint32_t N_g, uint32_t K_g,
                                  uint32_t x_stride, uint32_t y_stride) {
    const size_t wg = 128;
    const size_t gs1 = (((size_t) N_g + 7u) / 8u) * wg;
    if (ggml_type == 8 && (K_g % 32u) == 0u) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_x((size_t) NC * 256u, h);
            h.parallel_for(sycl::nd_range<2>({(size_t) G, gs1}, {1, wg}),
                           GroupedQ80GemvKernel<NC>{W, row_bytes, X, Y, G, N_g, K_g, x_stride, y_stride, sm_x});
        });
        return true;
    }
    if (ggml_type == 14 && (K_g % 256u) == 0u) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_x((size_t) NC * 256u, h);
            h.parallel_for(sycl::nd_range<2>({(size_t) G, gs1}, {1, wg}),
                           GroupedQ6KGemvKernel<NC>{W, row_bytes, X, Y, G, N_g, K_g, x_stride, y_stride, sm_x});
        });
        return true;
    }
    return false;
}

template <int TYPE, int MAX_NT>
inline void submit_batched_gu(sycl::queue& q, const Ds4ExpertTaskDesc* tasks, const float* X, float* batched_act,
                              uint32_t n_tasks, uint32_t D, uint32_t d_ff, size_t gu_rb, size_t up_off,
                              float clamp_val) {
    const size_t wg = 128;
    const size_t gs1 = (((size_t) d_ff + 7u) / 8u) * wg;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_x((size_t) MAX_NT * 256u, h);
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, gs1}, {1, wg}),
                       BatchedExpertGateUpSwigluKernel<TYPE, MAX_NT>{
                           tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val, sm_x});
    });
}

template <int TYPE, int MAX_NT>
inline void submit_batched_down(sycl::queue& q, const Ds4ExpertTaskDesc* tasks, const float* batched_act,
                                float* batched_out, uint32_t n_tasks, uint32_t D, uint32_t d_ff, size_t d_rb,
                                size_t down_off) {
    const size_t wg = 128;
    const size_t gs1 = (((size_t) D + 7u) / 8u) * wg;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_x((size_t) MAX_NT * 256u, h);
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, gs1}, {1, wg}),
                       BatchedExpertDownKernel<TYPE, MAX_NT>{
                           tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off, sm_x});
    });
}

template <int MAX_NT>
inline bool dispatch_batched_gu(sycl::queue& q, int32_t gu_type, const Ds4ExpertTaskDesc* tasks, const float* X,
                                float* batched_act, uint32_t n_tasks, uint32_t D, uint32_t d_ff, size_t gu_rb,
                                size_t up_off, float clamp_val) {
    switch (gu_type) {
        case 22: submit_batched_gu<22, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 16: submit_batched_gu<16, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 18: submit_batched_gu<18, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 19: submit_batched_gu<19, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 17: submit_batched_gu<17, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 10: submit_batched_gu<10, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 8:  submit_batched_gu<8,  MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        default: return false;
    }
}

template <int MAX_NT>
inline bool dispatch_batched_down(sycl::queue& q, int32_t d_type, const Ds4ExpertTaskDesc* tasks,
                                  const float* batched_act, float* batched_out, uint32_t n_tasks, uint32_t D,
                                  uint32_t d_ff, size_t d_rb, size_t down_off) {
    switch (d_type) {
        case 22: submit_batched_down<22, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 16: submit_batched_down<16, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 18: submit_batched_down<18, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 19: submit_batched_down<19, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 17: submit_batched_down<17, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 10: submit_batched_down<10, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 8:  submit_batched_down<8,  MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        default: return false;
    }
}

}  // namespace detail_ds4_moe

/// Scratch device buffers for XMX FP16 prefill GEMM (allocated once per engine).
struct Ds4XmxScratch {
    sycl::half* w_f16 = nullptr;
    sycl::half* x_f16 = nullptr;
    float* row_scales = nullptr;
    size_t max_w_elems = 0;
    size_t max_x_elems = 0;
    uint32_t max_T = 0;

    bool alloc(sycl::queue& q, size_t w_elems, size_t x_elems, uint32_t max_t) {
        free(q);
        max_w_elems = w_elems;
        max_x_elems = x_elems;
        max_T = max_t;
        w_f16 = sycl::malloc_device<sycl::half>(w_elems, q);
        x_f16 = sycl::malloc_device<sycl::half>(x_elems, q);
        row_scales = sycl::malloc_device<float>(max_t, q);
        return w_f16 && x_f16 && row_scales;
    }

    void free(sycl::queue& q) {
        if (w_f16) { sycl::free(w_f16, q); w_f16 = nullptr; }
        if (x_f16) { sycl::free(x_f16, q); x_f16 = nullptr; }
        if (row_scales) { sycl::free(row_scales, q); row_scales = nullptr; }
        max_w_elems = 0;
        max_x_elems = 0;
        max_T = 0;
    }
};

inline bool ds4_batched_expert_types_supported(int32_t gu_type, int32_t d_type, uint32_t D, uint32_t d_ff) noexcept {
    if ((D % 256u) != 0u || (d_ff % 256u) != 0u) return false;
    auto ok = [](int32_t t) {
        return t == 22 || t == 16 || t == 18 || t == 19 || t == 17 || t == 10 || t == 8;
    };
    return ok(gu_type) && ok(d_type);
}

/// Launch 3-kernel layer-batched multi-expert execution (GateUp+SwiGLU -> Down -> Deterministic Ascending Reduce).
/// `tasks` must reside in device USM or host Pinned USM (`sycl::malloc_host`) and remain valid until GPU completes.
inline bool launch_batched_experts_f32(sycl::queue& q, const Ds4ExpertTaskDesc* tasks, uint32_t n_tasks,
                                       uint32_t max_nt, uint32_t tc, const float* X_norm, float* batched_act,
                                       float* batched_out, float* sub_out, uint32_t D, uint32_t d_ff,
                                       int32_t gu_type, size_t gu_rb, size_t up_off, int32_t d_type, size_t d_rb,
                                       size_t down_off, float clamp_val) {
    if (n_tasks == 0u || tc == 0u) return true;
    if (!ds4_batched_expert_types_supported(gu_type, d_type, D, d_ff)) return false;

    if (max_nt <= 1u) {
        if (!detail_ds4_moe::dispatch_batched_gu<1>(q, gu_type, tasks, X_norm, batched_act, n_tasks, D, d_ff,
                                                    gu_rb, up_off, clamp_val)) return false;
        if (!detail_ds4_moe::dispatch_batched_down<1>(q, d_type, tasks, batched_act, batched_out, n_tasks, D, d_ff,
                                                      d_rb, down_off)) return false;
    } else {
        if (!detail_ds4_moe::dispatch_batched_gu<6>(q, gu_type, tasks, X_norm, batched_act, n_tasks, D, d_ff,
                                                    gu_rb, up_off, clamp_val)) return false;
        if (!detail_ds4_moe::dispatch_batched_down<6>(q, d_type, tasks, batched_act, batched_out, n_tasks, D, d_ff,
                                                      d_rb, down_off)) return false;
    }

    const size_t wg = 256;
    const size_t gs1 = (((size_t) D + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) tc, gs1}, {1, wg}),
                       detail_ds4_moe::BatchedExpertDeterministicReduceKernel{
                           tasks, batched_out, sub_out, n_tasks, tc, D});
    });
    return true;
}

/// Fused 8-Group Block-Diagonal Output LoRA GEMV for T <= 8 (returns false if caller should use XMX/fallback).
inline bool launch_grouped_ds4_gemv(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                    const float* X, float* Y, uint32_t T, uint32_t G, uint32_t N_g, uint32_t K_g,
                                    uint32_t x_stride, uint32_t y_stride) {
    if (T == 0u || T > 6u) return false;
    if (ggml_type != 8 && ggml_type != 14) return false;
    switch (T) {
        case 1: return detail_ds4_moe::launch_grouped_gemv_n<1>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride);
        case 2: return detail_ds4_moe::launch_grouped_gemv_n<2>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride);
        case 3: return detail_ds4_moe::launch_grouped_gemv_n<3>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride);
        case 4: return detail_ds4_moe::launch_grouped_gemv_n<4>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride);
        case 5: return detail_ds4_moe::launch_grouped_gemv_n<5>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride);
        case 6: return detail_ds4_moe::launch_grouped_gemv_n<6>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride);
        default: return false;
    }
}

inline void launch_rms_norm_rows(sycl::queue& q, const float* x, const float* w, float* y,
                                 uint32_t T, uint32_t D, float eps = 1e-20f) {
    if (T == 0u) return;
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(16, h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_ds4_moe::RmsNormRowsKernel{x, w, y, T, D, eps, smem});
    });
}

inline void launch_router_sqrt_softplus_topk(sycl::queue& q, const float* logits, const float* bias,
                                             const int16_t* pinned_ids, int32_t* out_ids, float* out_weights,
                                             uint32_t T, uint32_t n_expert, uint32_t K, float weights_scale) {
    if (T == 0u) return;
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_scores(512, h);
        sycl::local_accessor<float, 1> sm_biased(512, h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_ds4_moe::RouterSqrtSoftplusTopKKernel{
                           logits, bias, pinned_ids, out_ids, out_weights, T, n_expert, K, weights_scale,
                           sm_scores, sm_biased});
    });
}

inline void launch_swiglu_asym(sycl::queue& q, const float* gate, const float* up, float* out,
                               size_t count, float clamp_val = 10.0f) {
    if (count == 0u) return;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(count), detail_ds4_moe::SwiGluAsymKernel{gate, up, out, count, clamp_val});
    });
}

inline void launch_gather_rows(sycl::queue& q, const float* src, const int32_t* tok_ids, float* dst,
                               uint32_t nt, uint32_t D) {
    if (nt == 0u) return;
    const size_t wg = 256;
    const size_t gs = ((size_t) D + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) nt, gs}, {1, wg}),
                       detail_ds4_moe::GatherRowsKernel{src, tok_ids, dst, nt, D});
    });
}

inline void launch_scatter_add_weighted(sycl::queue& q, const float* src, const int32_t* tok_ids,
                                        const float* tok_weights, float* dst, uint32_t nt, uint32_t D) {
    if (nt == 0u) return;
    const size_t wg = 256;
    const size_t gs = ((size_t) D + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) nt, gs}, {1, wg}),
                       detail_ds4_moe::ScatterAddWeightedKernel{src, tok_ids, tok_weights, dst, nt, D});
    });
}

inline void launch_add_inplace(sycl::queue& q, float* dst, const float* src, size_t count, float alpha = 1.0f) {
    if (count == 0u) return;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(count), detail_ds4_moe::AddInplaceKernel{dst, src, count, alpha});
    });
}

inline void launch_scale_inplace(sycl::queue& q, float* dst, size_t count, float alpha) {
    if (count == 0u) return;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(count), detail_ds4_moe::ScaleInplaceKernel{dst, count, alpha});
    });
}

inline void launch_pack_strided(sycl::queue& q, const float* src, float* dst, uint32_t T, uint32_t cols,
                                uint32_t src_stride, uint32_t col_off) {
    if (T == 0u || cols == 0u) return;
    const size_t wg = 256;
    const size_t gs = ((size_t) cols + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) T, gs}, {1, wg}),
                       detail_ds4_moe::PackStridedColsKernel{src, dst, T, cols, src_stride, col_off});
    });
}

inline void launch_unpack_strided(sycl::queue& q, const float* src, float* dst, uint32_t T, uint32_t cols,
                                  uint32_t dst_stride, uint32_t col_off) {
    if (T == 0u || cols == 0u) return;
    const size_t wg = 256;
    const size_t gs = ((size_t) cols + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) T, gs}, {1, wg}),
                       detail_ds4_moe::UnpackStridedColsKernel{src, dst, T, cols, dst_stride, col_off});
    });
}

/// Universal DS4 matrix multiply: Y[T, N] = X[T, K] @ dequant(W[N, K])^T (with optional `accumulate`).
///   * When `use_xmx` is true and T >= 16, N >= 16, (N % 16 == 0), (K % 32 == 0), and `!accumulate`,
///     uses row-scaled FP16 XMX joint_matrix GEMM (chunking along N if N*K > scratch capacity).
///   * Otherwise uses compile-time type-specialized Xe2 SIMD16 FP32-activation GEMV (chunks of up to 6 tokens).
inline void launch_ds4_matmul(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                              const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                              uint32_t x_stride, uint32_t y_stride, bool accumulate,
                              Ds4XmxScratch* xmx_scratch, bool allow_xmx = true) {
    if (T == 0u || N == 0u || K == 0u) return;

    const bool is_dense = (ggml_type == 0 || ggml_type == 1 || ggml_type == 30);
    const bool is_mxfp4 = (ggml_type == archi_own::ds4_mxfp4::kGgmlTypeMxfp4);
    const bool xmx_elig = allow_xmx && !accumulate && (xmx_scratch != nullptr) &&
                          (T >= 16u) && (N >= 16u) && ((N % 16u) == 0u) && ((K % 32u) == 0u) &&
                          (x_stride == K) && ((y_stride % 16u) == 0u) &&
                          (T <= xmx_scratch->max_T) && ((size_t) T * K <= xmx_scratch->max_x_elems) &&
                          (is_dense || is_mxfp4 || ((K % 256u) == 0u));

    if (xmx_elig) {
        {
            const size_t wg = 256;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smem(16, h);
                h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                               detail_ds4_moe::F32ToScaledF16Kernel{X, xmx_scratch->x_f16, xmx_scratch->row_scales, T, K, smem});
            });
        }
        uint32_t max_rows = (uint32_t) (xmx_scratch->max_w_elems / (size_t) K);
        max_rows = (max_rows / 16u) * 16u;
        if (max_rows == 0u) max_rows = 16u;

        for (uint32_t n0 = 0; n0 < N; n0 += max_rows) {
            const uint32_t nc = (N - n0 < max_rows) ? (N - n0) : max_rows;
            const uint8_t* w_sub = W + (size_t) n0 * row_bytes;
            const size_t n_elems = (size_t) nc * K;
            if (is_dense) {
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::range<1>(n_elems),
                                   detail_ds4_moe::FlatToF16Kernel{w_sub, xmx_scratch->w_f16, n_elems, ggml_type});
                });
            } else if (is_mxfp4) {
                archi_own::ds4_mxfp4::launch_mxfp4_dequant_f16(q, w_sub, xmx_scratch->w_f16, n_elems);
            } else {
                own::iq_dequant_b70::launch_dequant_flat<sycl::half>(q, ggml_type, w_sub, (int64_t) n_elems,
                                                                     xmx_scratch->w_f16);
            }
            own::xmx_gemm_b70::launch_gemm(q, /*is_bf16=*/false,
                                           reinterpret_cast<const uint16_t*>(xmx_scratch->x_f16),
                                           reinterpret_cast<const uint16_t*>(xmx_scratch->w_f16),
                                           Y + n0, (int64_t) T, (int64_t) nc, (int64_t) K, (int64_t) y_stride,
                                           /*accumulate=*/false, /*var=*/0, /*fill_many=*/4096, /*fill_few=*/1024);
        }
        {
            const size_t wg = 256;
            const size_t gs = ((size_t) N + wg - 1u) / wg * wg;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<2>({(size_t) T, gs}, {1, wg}),
                               detail_ds4_moe::RescaleRowsKernel{Y, xmx_scratch->row_scales, T, N, y_stride});
            });
        }
        return;
    }

    if (is_mxfp4) {
        archi_own::ds4_mxfp4::launch_mxfp4_gemv(q, W, row_bytes, X, Y, T, N, K, x_stride, y_stride, accumulate);
        return;
    }

    // Compile-time type-specialized Xe2 SIMD16 FP32-activation GEMV in chunks of up to 6 tokens.
    for (uint32_t t0 = 0; t0 < T;) {
        const uint32_t rem = T - t0;
        const uint32_t take = (rem >= 6u) ? 6u : rem;
        const float* xt = X + (size_t) t0 * x_stride;
        float* yt = Y + (size_t) t0 * y_stride;
        if (is_dense) {
            switch (take) {
                case 6: detail_ds4_moe::launch_dense_gemv_n<6>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 5: detail_ds4_moe::launch_dense_gemv_n<5>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 4: detail_ds4_moe::launch_dense_gemv_n<4>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 3: detail_ds4_moe::launch_dense_gemv_n<3>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 2: detail_ds4_moe::launch_dense_gemv_n<2>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                default: detail_ds4_moe::launch_dense_gemv_n<1>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            }
        } else {
            switch (take) {
                case 6: detail_ds4_moe::launch_quant_gemv_n<6>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 5: detail_ds4_moe::launch_quant_gemv_n<5>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 4: detail_ds4_moe::launch_quant_gemv_n<4>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 3: detail_ds4_moe::launch_quant_gemv_n<3>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 2: detail_ds4_moe::launch_quant_gemv_n<2>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                default: detail_ds4_moe::launch_quant_gemv_n<1>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            }
        }
        t0 += take;
    }
}

}  // namespace archi_own::ds4_sycl
