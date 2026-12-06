// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/shared_expert_ops_b70.hpp - ArcHitecture Phase 15 (Track 4): the shared expert's elementwise kernels and the MoE
// block's final combination of src/kernels/xe/shared_expert.cpp, 0-ULP ports of the engine's kernels:
//   swiglu_b70         silu(gate) * up with the silu in D (double where the device has FP64, float elsewhere), ref/moe.py's
//   native_swiglu_b70  ggml unary op_silu then the gated multiply, in FP32 (the exponential is the precise one)
//   scalar_gate_b70    sigmoid(dot(x, w)) over BF16 operands accumulated in D: one work-group of 256, a two-level xor-butterfly
//                      warp sum (lane 0's value broadcast, the order of CUDA's shuffle-down tree)
//   moe_combine_b70    y = sum over k routed experts of w[i] * parts[i] (in D, ascending i) + shared (added plain, may be null)
// has_fp64 picks D = double or float exactly as the engine's xe::has_fp64(q) did.  Header only (SYCL 2020); every launch takes
// the queue, enqueues without waiting and returns the event.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#include "kernels/m15_common_b70.hpp"

namespace own::shared_expert_ops_b70 {

inline constexpr int kWarp = 32;
inline constexpr int kGateThreads = 256;
inline constexpr int kMaxK = 64;

namespace detail {

template <typename D>
inline sycl::event swiglu_t(sycl::queue& q, const float* gate, const float* up, float* out, int n) {
    return q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const D x = (D) gate[i];
        out[i] = (float) (x / ((D) 1 + sycl::exp(-x))) * up[i];
    });
}

template <typename D>
inline D warp_sum_d(const sycl::sub_group& sg, D v) {
    for (int off = 16; off > 0; off >>= 1) v += sycl::permute_group_by_xor(sg, v, off);
    return sycl::group_broadcast(sg, v, 0);
}

template <typename D>
inline sycl::event scalar_gate_t(sycl::queue& q, const std::uint16_t* x_bf16, const std::uint16_t* w_bf16, float* out, int n_embd) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<D, 1> scratch(sycl::range<1>(kGateThreads / kWarp), h);
        h.parallel_for(sycl::nd_range<1>(kGateThreads, kGateThreads),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            D acc = 0;
            for (int i = tid; i < n_embd; i += kGateThreads)
                acc += (D) ::own::m15::f32_from_bf16_bits(x_bf16[i]) * (D) ::own::m15::f32_from_bf16_bits(w_bf16[i]);
            sycl::group_barrier(it.get_group());
            const int lane = tid & 31, warp = tid >> 5;
            acc = warp_sum_d<D>(sg, acc);
            if (lane == 0) scratch[warp] = acc;
            sycl::group_barrier(it.get_group());
            constexpr int nw = kGateThreads / kWarp;
            if (warp == 0) {
                acc = tid < nw ? scratch[tid] : (D) 0;
                acc = warp_sum_d<D>(sg, acc);
                if (tid == 0) out[0] = (float) ((D) 1 / ((D) 1 + sycl::exp(-acc)));
            }
        });
    });
}

template <typename D>
inline sycl::event moe_combine_t(sycl::queue& q, const float* parts, const float* weights, const float* shared, float* y, int n,
                                 int kk) {
    return q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int j = (int) id[0];
        D acc = 0;
        for (int i = 0; i < kk; ++i) acc += (D) weights[i] * (D) parts[(size_t) i * n + j];
        if (shared) acc += (D) shared[j];
        y[j] = (float) acc;
    });
}

}  // namespace detail

// out[i] = (float) (silu_D(gate[i])) * up[i], i < n (out may alias gate)
inline sycl::event swiglu_b70(sycl::queue& q, bool has_fp64, const float* gate, const float* up, float* out, int n) {
    return has_fp64 ? detail::swiglu_t<double>(q, gate, up, out, n) : detail::swiglu_t<float>(q, gate, up, out, n);
}

// out[i] = gate[i] / (1 + exp(-gate[i])) * up[i], all in FP32 (out may alias gate)
inline sycl::event native_swiglu_b70(sycl::queue& q, const float* gate, const float* up, float* out, int n) {
    return q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        out[i] = gate[i] / (1.0f + sycl::exp(-gate[i])) * up[i];
    });
}

// out[0] = sigmoid(sum_i x_bf16[i] * w_bf16[i]), n_embd terms
inline sycl::event scalar_gate_b70(sycl::queue& q, bool has_fp64, const std::uint16_t* x_bf16, const std::uint16_t* w_bf16,
                                   float* out, int n_embd) {
    return has_fp64 ? detail::scalar_gate_t<double>(q, x_bf16, w_bf16, out, n_embd)
                    : detail::scalar_gate_t<float>(q, x_bf16, w_bf16, out, n_embd);
}

// y[j] = (float) (sum_{i<kk} weights[i] * parts[i * n + j] [+ shared[j]]), kk <= 64 (the caller refuses more); shared may be null
inline sycl::event moe_combine_b70(sycl::queue& q, bool has_fp64, const float* parts, const float* weights, const float* shared,
                                   float* y, int n, int kk) {
    return has_fp64 ? detail::moe_combine_t<double>(q, parts, weights, shared, y, n, kk)
                    : detail::moe_combine_t<float>(q, parts, weights, shared, y, n, kk);
}

}  // namespace own::shared_expert_ops_b70
