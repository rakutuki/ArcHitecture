// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/ds4_router_moe_b70.hpp - Xe2 SYCL kernels for DS4:
//   * Universal quantized-weight matrix multiply (all 11+ DS4 GGML types + F32/F16/BF16):
//       - Decode / sensitive path: direct FP32-activation x register-dequantized weight GEMV (0 act-quant error!)
//       - Prefill path (T >= 16): row-scaled FP16 XMX joint_matrix GEMM via `own::xmx_gemm_b70::launch_gemm`
//   * P0-3: Pure-FP32 sqrt(softplus) MoE Router (bias for Top-6 selection only, unbiased weights * 1.5, Mode 1 pin)
//   * P0-4: Asymmetric SwiGLU clamp (up in [-10, +10], gate <= +10)
//   * P0-9: 8-Group block-diagonal Output LoRA helpers
//   * RMSNorm, residual add, scale, and MoE weighted accumulation helpers
//   * Zero `#pragma clang fp contract(off)` and zero `h.depends_on(ev)` (in-order queue).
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
            // Exact power-of-two dynamic scaling to FP16 sweet spot [256, 512):
            //   * Zero mantissa rounding error in both scale (x * inv) and unscale (y * sc)!
            //   * Preserves full 10-bit FP16 mantissa across ~22 bits of dynamic range (down to mx * 2^-22),
            //     eliminating subnormal precision loss on small-amplitude rows without overflowing FP16 (max 65504).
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

/// Multiply each row `t` of Y[T, N] by `row_scales[t]` (and optionally add into `dst` with scale `alpha`).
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

/// Dequantize F32 or F16 flat array into FP16 (handles ggml types 0 and 1 alongside iq_dequant_b70).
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

/// Direct FP32-activation x Dense (F32 / F16 / BF16) weight GEMV for up to NC tokens (NC = 1..8) without act quant.
/// 1 SIMD16 subgroup handles 1 output row `r` across `NC` tokens simultaneously (weight loaded once!).
template <int NC>
struct DenseGemvF32Kernel {
    const void* W;         // [N, K] in F32 (0), F16 (1), or BF16 (30)
    const float* X;        // [NC, K] with stride `x_stride`
    float* Y;              // [NC, N] with stride `y_stride`
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t ggml_type;     // 0, 1, 30
    int32_t accumulate;    // 0 = overwrite, 1 = Y += result

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) (it.get_global_id(0) / 16u);
        if (r >= N) return;

        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        if (ggml_type == 0) {
            const float* wr = reinterpret_cast<const float*>(W) + (size_t) r * K;
            for (uint32_t k = lane; k < K; k += 16u) {
                const float wv = wr[k];
                for (int c = 0; c < NC; ++c) acc[c] = sycl::fma(wv, X[(size_t) c * x_stride + k], acc[c]);
            }
        } else if (ggml_type == 1) {
            const sycl::half* wr = reinterpret_cast<const sycl::half*>(W) + (size_t) r * K;
            for (uint32_t k = lane; k < K; k += 16u) {
                const float wv = (float) wr[k];
                for (int c = 0; c < NC; ++c) acc[c] = sycl::fma(wv, X[(size_t) c * x_stride + k], acc[c]);
            }
        } else {
            const uint16_t* wr = reinterpret_cast<const uint16_t*>(W) + (size_t) r * K;
            for (uint32_t k = lane; k < K; k += 16u) {
                const float wv = sycl::bit_cast<float>((uint32_t) wr[k] << 16);
                for (int c = 0; c < NC; ++c) acc[c] = sycl::fma(wv, X[(size_t) c * x_stride + k], acc[c]);
            }
        }

        for (int c = 0; c < NC; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) {
                float& dst = Y[(size_t) c * y_stride + r];
                dst = accumulate ? (dst + s) : s;
            }
        }
    }
};

/// Direct FP32-activation x Quantized-weight GEMV using `own::iq_dequant_b70::dq_dispatch` with an inline
/// dot-product collector `DotAccum<NC>` that supports ALL put<N> widths (N=1 for Q6_K, N=4 for Q3_K/IQ4_*, N=8 for IQ1_S/Q4_K/Q5_K/Q8_0).
/// 1 SIMD32 subgroup (32 lanes) handles 1 output row `r` across `NC` tokens simultaneously (weight decoded once!).
template <int NC>
struct DotAccum {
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
            for (int j = 0; j < M; ++j) {
                s = sycl::fma(vals[j], xc[j], s);
            }
            acc[c] = s;
        }
    }
};

template <int NC>
struct QuantGemvF32Kernel {
    const uint8_t* W;      // [N, row_bytes]
    size_t row_bytes;
    const float* X;        // [NC, K] with stride `x_stride`
    float* Y;              // [NC, N] with stride `y_stride`
    uint32_t N;
    uint32_t K;            // multiple of 256
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t ggml_type;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..31 == dq_dispatch tid!
        const uint32_t r = (uint32_t) (it.get_global_id(0) / 32u);
        if (r >= N) return;

        const uint8_t* wr = W + (size_t) r * row_bytes;
        const int64_t nsb = (int64_t) (K / 256u);
        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        for (int64_t sb = 0; sb < nsb; ++sb) {
            const DotAccum<NC> dot_acc{X, (size_t) sb * 256u, x_stride, acc};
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

/// Special case for Q8_0 (type 8) when K % 32 == 0 but K % 256 != 0 (e.g., K=128 if ever used).
template <int NC>
struct Q80GemvF32Kernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) (it.get_global_id(0) / 16u);
        if (r >= N) return;
        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) r * row_bytes);
        const uint32_t nb = K / 32u;
        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            const float d = (float) blks[b].d;
            const float w0 = d * (float) blks[b].qs[lane];
            const float w1 = d * (float) blks[b].qs[lane + 16u];
            const uint32_t k0 = b * 32u + lane;
            for (int c = 0; c < NC; ++c) {
                const float* xc = X + (size_t) c * x_stride;
                acc[c] = sycl::fma(w0, xc[k0], acc[c]);
                acc[c] = sycl::fma(w1, xc[k0 + 16u], acc[c]);
            }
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
        // Note: each (expert, tok) pair is called sequentially per expert or unique per token in a batch -> no race!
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

template <int NC>
inline void launch_dense_gemv_n(sycl::queue& q, const void* W, int32_t ggml_type, const float* X, float* Y,
                                uint32_t N, uint32_t K, uint32_t x_stride, uint32_t y_stride, bool acc) {
    const size_t wg = 256;
    const size_t gs = ((size_t) N * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       DenseGemvF32Kernel<NC>{W, X, Y, N, K, x_stride, y_stride, ggml_type, acc ? 1 : 0});
    });
}

template <int NC>
inline void launch_quant_gemv_n(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                const float* X, float* Y, uint32_t N, uint32_t K,
                                uint32_t x_stride, uint32_t y_stride, bool acc) {
    if (ggml_type == 8 && (K % 256u) != 0u) {
        const size_t wg = 256;
        const size_t gs = ((size_t) N * 16u + wg - 1u) / wg * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           Q80GemvF32Kernel<NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, acc ? 1 : 0});
        });
        return;
    }
    const size_t wg = 256;  // 8 subgroups of 32
    const size_t gs = ((size_t) N * 32u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       QuantGemvF32Kernel<NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, ggml_type, acc ? 1 : 0});
    });
}

}  // namespace detail_ds4_moe

/// Scratch device buffers for XMX FP16 prefill GEMM (allocated once per engine).
struct Ds4XmxScratch {
    sycl::half* w_f16 = nullptr;     // [max_w_elems] (e.g. 129280 * 5120 -> capped to tile or 32768 * 5120 = 320 MiB)
    sycl::half* x_f16 = nullptr;     // [max_T * max_K] (e.g. 1024 * 8192 = 16 MiB)
    float* row_scales = nullptr;     // [max_T]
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
///   * Otherwise uses exact FP32-activation x weight GEMV (chunks up to 8 tokens per launch, 0 act-quant error!).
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
        // Convert X[T, K] -> row-scaled FP16 once.
        {
            const size_t wg = 256;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smem(16, h);
                h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                               detail_ds4_moe::F32ToScaledF16Kernel{X, xmx_scratch->x_f16, xmx_scratch->row_scales, T, K, smem});
            });
        }
        // Chunk along N if N*K exceeds scratch capacity (always aligned to 16 rows).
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
            // Xe2 B70 XMX joint_matrix FP16 GEMM (FP32 accumulators).
            own::xmx_gemm_b70::launch_gemm(q, /*is_bf16=*/false,
                                           reinterpret_cast<const uint16_t*>(xmx_scratch->x_f16),
                                           reinterpret_cast<const uint16_t*>(xmx_scratch->w_f16),
                                           Y + n0, (int64_t) T, (int64_t) nc, (int64_t) K, (int64_t) y_stride,
                                           /*accumulate=*/false, /*var=*/0, /*fill_many=*/4096, /*fill_few=*/1024);
        }
        // Unscale rows back to true FP32 magnitude.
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

    // Exact FP32-activation x weight GEMV in chunks of up to 8 tokens.
    for (uint32_t t0 = 0; t0 < T;) {
        const uint32_t rem = T - t0;
        const uint32_t take = (rem >= 8u) ? 8u : rem;
        const float* xt = X + (size_t) t0 * x_stride;
        float* yt = Y + (size_t) t0 * y_stride;
        if (is_dense) {
            switch (take) {
                case 8: detail_ds4_moe::launch_dense_gemv_n<8>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 7: detail_ds4_moe::launch_dense_gemv_n<7>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 6: detail_ds4_moe::launch_dense_gemv_n<6>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 5: detail_ds4_moe::launch_dense_gemv_n<5>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 4: detail_ds4_moe::launch_dense_gemv_n<4>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 3: detail_ds4_moe::launch_dense_gemv_n<3>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 2: detail_ds4_moe::launch_dense_gemv_n<2>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                default: detail_ds4_moe::launch_dense_gemv_n<1>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            }
        } else {
            switch (take) {
                case 8: detail_ds4_moe::launch_quant_gemv_n<8>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 7: detail_ds4_moe::launch_quant_gemv_n<7>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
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
