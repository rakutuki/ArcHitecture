// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/gr_ops_b70.hpp - ArcHitecture Phase 15 (Track 4): the gated residual / hyper-connection kernels of
// src/kernels/xe/gr.cpp, 0-ULP ports of the engine's kernels (the arithmetic order of every reduction is kept):
//   native GR   gr_rms_norm_weighted_b70 (work-group 256 / 512 / 1024: the sum order depends on it), gr_down_silu_b70,
//               gr_pre_gated_b70
//   gr_read     gr_norm_b70 / gr_down_b70 / gr_gate_b70 / gr_inject_b70 / gr_mean_b70 (the non-native BF16 / FP32 activation
//               contracts) and gr_read_nonnative_b70, which launches them in the engine's order
// (gr_write / native_gr_post(_multi) are gr_write_multi_b70 in head_embed_ple_b70.hpp.)
// Header only (SYCL 2020).  Every launch takes the queue, enqueues without waiting and returns the event (or void).
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#include "kernels/m15_common_b70.hpp"

namespace own::gr_ops_b70 {

inline constexpr int kThreads = 256;
inline constexpr int kWarps = kThreads / 32;
inline constexpr int kWarp = 32;

namespace detail {

inline float activation_f32(float x) { return x; }
inline float activation_f32(std::uint16_t x) { return ::own::m15::f32_from_bf16_bits(x); }
inline void store_activation(float* dst, int i, float x) { dst[i] = x; }
inline void store_activation(std::uint16_t* dst, int i, float x) { dst[i] = ::own::m15::bf16_from_f32_bits(x); }

// silu and sigmoid exactly as ref/gr.py writes them - in FLOAT
inline float silu_f(float x) { return x / (1.0f + sycl::exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

// xor butterfly (descending 16 -> 1) whose lane-0 value is broadcast
inline float warp_sumf(const sycl::sub_group& sg, float v) {
    for (int off = 16; off > 0; off >>= 1) v += sycl::permute_group_by_xor(sg, v, off);
    return sycl::group_broadcast(sg, v, 0);
}

// the FP32 work-group sum, broadcast to every work-item (the leading barrier is part of the order)
inline float block_sumf(const sycl::nd_item<1>& it, float v, const sycl::local_accessor<float, 1>& scratch) {
    const auto g = it.get_group();
    const sycl::sub_group sg = it.get_sub_group();
    sycl::group_barrier(g);
    const int tid = (int) it.get_local_id(0);
    const int lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
    v = warp_sumf(sg, v);
    if (lane == 0) scratch[warp] = v;
    sycl::group_barrier(g);
    const int nw = ((int) it.get_local_range(0) + 31) >> 5;
    v = (tid < nw) ? scratch[tid] : 0.0f;
    if (warp == 0) v = warp_sumf(sg, v);
    if (tid == 0) scratch[0] = v;
    sycl::group_barrier(g);
    return scratch[0];
}

inline float scale_zero_bias(float x, float scale) { return sycl::fma(scale, x, 0.0f); }   // ggml SCALE's zero bias

template <int BlockSize>
inline sycl::event weighted_rms_norm(sycl::queue& q, const float* input, const float* gamma, float* output, int n_cols,
                                     int n_rows, float epsilon) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_rows * BlockSize, BlockSize),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            const size_t row_offset = it.get_group(0) * (size_t) n_cols;
            const float* in = input + row_offset;
            const float* ga = gamma + row_offset;
            float* out = output + row_offset;
            float partial = 0.0f;
            for (int col = tid; col < n_cols; col += BlockSize) {
                const float value = in[col];
                partial += value * value;
            }
            // block_reduce<SUM, BlockSize>: every sub-group repeats the final xor reduction.
            for (int o = 16; o > 0; o >>= 1) partial += sycl::permute_group_by_xor(sg, partial, o);
            const int lane = tid % 32;
            if (lane == 0) sums[tid / 32] = partial;
            sycl::group_barrier(it.get_group());
            partial = 0.0f;
            if (lane < BlockSize / 32) partial = sums[lane];
            for (int o = 16; o > 0; o >>= 1) partial += sycl::permute_group_by_xor(sg, partial, o);
            const float mean = partial / n_cols;
            const float scale = sycl::rsqrt(mean + epsilon);
            for (int col = tid; col < n_cols; col += BlockSize) out[col] = scale * in[col] * ga[col];
        });
    });
}

}  // namespace detail

// output[r, :] = rsqrt(mean(input[r, :]^2) + eps) * input[r, :] * gamma[r, :], n_rows rows of n_cols (gamma is per row too).
// wg_size is the work-group the sums are ordered by: 256, 512 or 1024 (the engine: 256 below 1024 columns, else the device's
// largest of the three).
inline sycl::event gr_rms_norm_weighted_b70(sycl::queue& q, int wg_size, const float* input, const float* gamma, float* output,
                                            int n_cols, int n_rows, float epsilon) {
    if (wg_size == 1024) return detail::weighted_rms_norm<1024>(q, input, gamma, output, n_cols, n_rows, epsilon);
    if (wg_size == 512) return detail::weighted_rms_norm<512>(q, input, gamma, output, n_cols, n_rows, epsilon);
    return detail::weighted_rms_norm<256>(q, input, gamma, output, n_cols, n_rows, epsilon);
}

// lo[i] = silu(lo[i] / hc) in place (the division as a fma with a zero bias, as ggml's SCALE)
inline sycl::event gr_down_silu_b70(sycl::queue& q, float* lo, int hc_lr, int hc) {
    const float scale = 1.0f / float(hc);
    return q.parallel_for(sycl::range<1>((size_t) hc_lr), [=](sycl::id<1> i) {
        const float x = detail::scale_zero_bias(lo[i], scale);
        lo[i] = x / (1.0f + sycl::exp(-x));
    });
}

// gate[c, d] = xn[c, d] * sigmoid(gate[c, d]) in place; mixed[d] = the mean over the hc streams (fused_layer: fma-accumulated
// and scaled; otherwise the plain sum and the zero-bias scale)
inline sycl::event gr_pre_gated_b70(sycl::queue& q, const float* xn, float* gate, float* mixed, int n_embd, int hc,
                                    bool fused_layer) {
    const float scale = 1.0f / float(hc);
    return q.parallel_for(sycl::range<1>((size_t) n_embd), [=](sycl::id<1> id) {
        const size_t d = id[0];
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t i = size_t(c) * n_embd + d;
            const float x = xn[i], w = detail::sigmoid_f(gate[i]);
            const float product = x * w;
            gate[i] = product;
            if (fused_layer) sum = sycl::fma(x, w, sum);
            else sum = c == 0 ? product : sum + product;
        }
        mixed[d] = fused_layer ? scale * sum : detail::scale_zero_bias(sum, scale);
    });
}

// ---- gr_read's non-native projections (BF16 weights, activations bf16-rounded or FP32)

// xn[c, :] = R[c, :] * rsqrt(mean(R[c, :]^2) + eps) * w_norm[c, :]; xq = bf16(xn) unless FP32_ACT.  One work-group of 256 a stream.
template <bool FP32_ACT>
inline sycl::event gr_norm_b70(sycl::queue& q, const float* R, const float* w_norm, float eps, int n_embd, int hc, float* xn,
                               std::uint16_t* xq) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> scratch(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>((size_t) hc * kThreads, kThreads),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const size_t c = it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const float* Rc = R + c * n_embd;
            float* xnc = xn + c * n_embd;
            std::uint16_t* xqc = xq + c * n_embd;
            float ss = 0.0f;
            for (int d = tid; d < n_embd; d += kThreads) {
                const float v = Rc[d];
                ss += v * v;
            }
            const float ms = detail::block_sumf(it, ss, scratch) / (float) n_embd;
            const float rs = sycl::rsqrt(ms + eps);
            for (int d = tid; d < n_embd; d += kThreads) {
                const float x = Rc[d] * rs * w_norm[c * n_embd + d];
                xnc[d] = x;
                if constexpr (!FP32_ACT) xqc[d] = ::own::m15::bf16_from_f32_bits(x);
            }
        });
    });
}

// lq[k] = silu((xq . w_down[k, :]) / hc): one work-group per output row, its sub-groups splitting the reduction.  Activation is
// float (FP32 activations) or uint16_t (bf16 bits).
template <typename Activation>
inline sycl::event gr_down_b70(sycl::queue& q, const Activation* xq, const std::uint16_t* w_down, int hc_dim, int hc_lr, int hc,
                               Activation* lq) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(kWarps), h);
        h.parallel_for(sycl::nd_range<1>((size_t) hc_lr * kThreads, kThreads),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int k = (int) it.get_group(0);
            const int lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
            const int nw = kWarps;
            const std::uint16_t* row = w_down + (size_t) k * hc_dim;
            float acc = 0.0f;
            for (int i = warp * 32 + lane; i < hc_dim; i += nw * 32)
                acc += detail::activation_f32(xq[i]) * ::own::m15::f32_from_bf16_bits(row[i]);
            acc = detail::warp_sumf(sg, acc);
            if (lane == 0) part[warp] = acc;
            sycl::group_barrier(it.get_group());
            if (warp == 0) {
                float t = (lane < nw) ? part[lane] : 0.0f;
                t = detail::warp_sumf(sg, t);
                if (lane == 0) detail::store_activation(lq, k, detail::silu_f(t / (float) hc));
            }
        });
    });
}

// gated[i] = xn[i] * sigmoid(lq . w_up[i, :]): one sub-group per output row, the lanes striding hc_lr
template <typename Activation>
inline sycl::event gr_gate_b70(sycl::queue& q, const Activation* lq, const std::uint16_t* w_up, const float* xn, int hc_dim,
                               int hc_lr, float* gated) {
    const size_t groups = (size_t) ((hc_dim + kWarps - 1) / kWarps);
    return q.parallel_for(sycl::nd_range<1>(groups * kThreads, kThreads), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int i = (int) it.get_group(0) * kWarps + (int) sg.get_group_linear_id();
        if (i >= hc_dim) return;
        const int lane = (int) sg.get_local_linear_id();
        const std::uint16_t* row = w_up + (size_t) i * hc_lr;
        float acc = 0.0f;
        for (int k = lane; k < hc_lr; k += 32) acc += detail::activation_f32(lq[k]) * ::own::m15::f32_from_bf16_bits(row[k]);
        acc = detail::warp_sumf(sg, acc);
        if (lane == 0) gated[i] = xn[i] * detail::sigmoid_f(acc);
    });
}

// inject[c] = xq . w_inject[c, :]: one sub-group per stream, the lanes striding hc_dim
template <typename Activation>
inline sycl::event gr_inject_b70(sycl::queue& q, const Activation* xq, const std::uint16_t* w_inject, int hc_dim, int hc,
                                 float* inject) {
    return q.parallel_for(sycl::nd_range<1>((size_t) 32 * hc, (size_t) 32 * hc), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int c = (int) sg.get_group_linear_id();
        if (c >= hc) return;
        const int lane = (int) sg.get_local_linear_id();
        const std::uint16_t* row = w_inject + (size_t) c * hc_dim;
        float acc = 0.0f;
        for (int i = lane; i < hc_dim; i += 32) acc += detail::activation_f32(xq[i]) * ::own::m15::f32_from_bf16_bits(row[i]);
        acc = detail::warp_sumf(sg, acc);
        if (lane == 0) inject[c] = acc;
    });
}

// mixed[d] = (sum over the streams c, ascending, of gated[c, d]) / hc
inline sycl::event gr_mean_b70(sycl::queue& q, const float* gated, float* mixed, int n_embd, int hc) {
    return q.parallel_for(sycl::range<1>((size_t) n_embd), [=](sycl::id<1> id) {
        const int d = (int) id[0];
        float m = 0.0f;
        for (int c = 0; c < hc; ++c) m += gated[(size_t) c * n_embd + d];
        mixed[d] = m / (float) hc;
    });
}

// gr_read without the native MMVF projections, in the engine's launch order: norm, down, gate, mean, then (w_inject non-null)
// inject.  use_fp32: FP32 activations (xn / lo); otherwise bf16-rounded (xq / lq).
inline void gr_read_nonnative_b70(sycl::queue& q, bool use_fp32, const float* R, const float* w_norm,
                                  const std::uint16_t* w_down, const std::uint16_t* w_up, const std::uint16_t* w_inject,
                                  float eps, int n_embd, int hc, int hc_lr, float* xn, std::uint16_t* xq, std::uint16_t* lq,
                                  float* lo, float* gated, float* mixed, float* inject) {
    const int hc_dim = hc * n_embd;
    if (use_fp32) {
        gr_norm_b70<true>(q, R, w_norm, eps, n_embd, hc, xn, xq);
        gr_down_b70<float>(q, xn, w_down, hc_dim, hc_lr, hc, lo);
        gr_gate_b70<float>(q, lo, w_up, xn, hc_dim, hc_lr, gated);
    } else {
        gr_norm_b70<false>(q, R, w_norm, eps, n_embd, hc, xn, xq);
        gr_down_b70<std::uint16_t>(q, xq, w_down, hc_dim, hc_lr, hc, lq);
        gr_gate_b70<std::uint16_t>(q, lq, w_up, xn, hc_dim, hc_lr, gated);
    }
    gr_mean_b70(q, gated, mixed, n_embd, hc);
    if (w_inject != nullptr) {
        if (use_fp32) gr_inject_b70<float>(q, xn, w_inject, hc_dim, hc, inject);
        else gr_inject_b70<std::uint16_t>(q, xq, w_inject, hc_dim, hc, inject);
    }
}

}  // namespace own::gr_ops_b70
