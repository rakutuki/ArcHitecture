// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/router_top10.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/router_top10.hpp - ArcHitecture P16: the MoE router's expert choice for a decode window: for each of
// n_tok tokens, the 8 best of 256 experts and their weights, optionally followed by a "publish" (the results and the
// window's activations copied to host-visible buffers, then a host-visible counter incremented).  Header only (SYCL
// 2020).
//
// What it computes per token, from 256 fp32 logits L[e] (e = 0..255).  The softmax and the weights follow the
// top-k MoE contract of ggml (llama.cpp, MIT): probabilities p = softmax(L), the 8 largest p in descending order
// (equal p: the smaller e first), weights = the 8 p divided by max(their sum, 2^-14).  The floating-point order,
// written as a definition (meant to be bit for bit that of an existing kernel; only the order is shared):
//   Place the experts on 32 "virtual lanes": virtual lane u holds e = u + 32 i, i = 0..7.
//   1. max: each virtual lane takes sycl::max from -inf over its 8 logits in i order; then a butterfly of
//      sycl::fmax at distances 16, 8, 4, 2, 1 (xor), each virtual lane using its own result.
//   2. each value becomes exp(L - max); each virtual lane sums its 8 from 0 in i order; a butterfly of + at the same
//      distances; r = 1 / sum (per virtual lane, from its own butterfly result); p = value * r, a NaN p becomes
//      -FLT_MAX.
//   3. 8 rounds: the best remaining (p, e) by "larger p, or equal p and smaller e" is chosen and removed (its p set
//      to -inf).  The virtual lane holding the chosen expert adds its p to its own running sum (from 0, in round
//      order).  After the rounds the 32 running sums go through the butterfly of +; s = max(that, 2^-14) with
//      sycl::max; weight of round k = p_k * (1 / s).
// A sub-group here has W = 32 lanes (the default: lane j is virtual lane j) or 16 (lane j plays virtual lanes j and
// j + 16, distance 16 being a step inside the lane, done once for each virtual lane so each keeps its own operand
// order).  The choice in step 3 is order-free (a total order), so it is found here by two plain reductions, the
// largest p and then the smallest expert holding it; the chosen p is then read from the lane that holds it, so its
// bits are the stored ones.
//
// Publish (the caller's protocol): the routes go to (ids, weights) and to (ids2, weights2); x (n_x floats) is copied
// to x_out; every work-item then makes its writes visible system-wide (release fence), the work-group meets at a
// barrier, and one work-item increments *seq in host-visible memory (a plain read, +1, a fence, a plain write).  All
// tokens are routed by one work-group so that a single increment follows all of them.
#pragma once

#include <sycl/sycl.hpp>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace archi_own {

constexpr int kRtExperts = 256;
constexpr int kRtTop = 8;
constexpr int kRtLanes = 32;   // the default sub-group width
constexpr int kRtPerLane = kRtExperts / 32;   // 8 values a virtual lane
static_assert(kRtExperts == 256 && kRtTop == 8 && kRtPerLane == 8 && kRtTop <= kRtLanes / 2,
              "Qwen4-35B-A3B router (names router_top10* are kept for the callers' ABI: they route 256 experts, top 8)");

namespace detail {

// one token by one sub-group of W lanes (16 or 32); lane j plays the virtual lanes j + W h, h < 32 / W.  ids2 /
// weights2 may be null.
template <int W>
inline void rt_token(const sycl::sub_group& sg, const float* logits, std::int32_t* ids, float* weights,
                     std::int32_t* ids2, float* weights2) {
#pragma clang fp contract(off)
    static_assert(W == 16 || W == 32, "16 or 32 lanes");
    constexpr int H = 32 / W;
    const int lane = (int) sg.get_local_linear_id();
    float p[H][kRtPerLane];
    for (int i = 0; i < kRtPerLane; ++i)
        for (int h = 0; h < H; ++h) p[h][i] = logits[lane + W * h + 32 * i];
    // 1. the max
    float m[H];
    for (int h = 0; h < H; ++h) {
        m[h] = -INFINITY;
        for (int i = 0; i < kRtPerLane; ++i) m[h] = sycl::max(m[h], p[h][i]);
    }
    if constexpr (H == 2) {   // distance 16 inside the lane, each virtual lane its own operand first
        const float m0 = m[0];
        m[0] = sycl::fmax(m[0], m[1]);
        m[1] = sycl::fmax(m[1], m0);
    }
    for (int d = W / 2; d > 0; d >>= 1)
        for (int h = 0; h < H; ++h) m[h] = sycl::fmax(m[h], sycl::permute_group_by_xor(sg, m[h], d));
    // 2. exponentials, sums, probabilities
    float sum[H];
    for (int h = 0; h < H; ++h) {
        sum[h] = 0.0f;
        for (int i = 0; i < kRtPerLane; ++i) {
            p[h][i] = sycl::exp(p[h][i] - m[h]);
            sum[h] += p[h][i];
        }
    }
    if constexpr (H == 2) {
        const float s0 = sum[0];
        sum[0] = sum[0] + sum[1];
        sum[1] = sum[1] + s0;
    }
    for (int d = W / 2; d > 0; d >>= 1)
        for (int h = 0; h < H; ++h) sum[h] = sum[h] + sycl::permute_group_by_xor(sg, sum[h], d);
    for (int h = 0; h < H; ++h) {
        const float r = 1.0f / sum[h];
        for (int i = 0; i < kRtPerLane; ++i) {
            p[h][i] *= r;
            if (sycl::isnan(p[h][i])) p[h][i] = -FLT_MAX;
        }
    }
    // 3. the eight rounds
    float run[H], mine_p = 0.0f;
    for (int h = 0; h < H; ++h) run[h] = 0.0f;
    int mine_e = 0;
    for (int round = 0; round < kRtTop; ++round) {
        // this lane's best, scanning its experts in ascending index (a strict > keeps the smaller index)
        float bv = p[0][0];
        int be = lane;
        for (int i = 0; i < kRtPerLane; ++i)
            for (int h = 0; h < H; ++h)
                if ((i > 0 || h > 0) && p[h][i] > bv) { bv = p[h][i]; be = lane + W * h + 32 * i; }
        // the largest p, then the smallest expert among the lanes holding it (no NaN here, so this is the total order)
        const float top = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
        const int e = sycl::reduce_over_group(sg, bv == top ? be : kRtExperts, sycl::minimum<int>());
        const int u = e & 31, slot = e >> 5;
        const float pv = sycl::select_from_group(sg, bv, (std::uint32_t) (u % W));
        for (int h = 0; h < H; ++h)
            if (u == lane + W * h) {
                run[h] += pv;
                for (int i = 0; i < kRtPerLane; ++i)
                    if (i == slot) p[h][i] = -INFINITY;
            }
        if (lane == round) { mine_p = pv; mine_e = e; }
    }
    float s = run[0];
    if constexpr (H == 2) s = run[0] + run[1];   // the distance 16 of virtual lane `lane`
    for (int d = W / 2; d > 0; d >>= 1) s = s + sycl::permute_group_by_xor(sg, s, d);
    s = sycl::max(s, 6.103515625e-5f);
    const float inv = 1.0f / s;
    if (lane < kRtTop) {
        const float wv = mine_p * inv;
        ids[lane] = mine_e;
        weights[lane] = wv;
        if (ids2 != nullptr) { ids2[lane] = mine_e; weights2[lane] = wv; }
    }
}

// the publish's end: every work-item's writes made visible system-wide, the work-group met, then work-item 0 rings
// the host's counter (read, +1, fence, write)
inline void rt_ring(const sycl::nd_item<1>& it, std::uint32_t* seq) {
    using sycl::memory_order;
    using sycl::memory_scope;
    sycl::atomic_fence(memory_order::release, memory_scope::system);
    sycl::group_barrier(it.get_group());
    if (it.get_local_linear_id() != 0) return;
    sycl::atomic_fence(memory_order::acq_rel, memory_scope::system);
    volatile std::uint32_t* counter = seq;
    const std::uint32_t next = *counter + 1u;
    sycl::atomic_fence(memory_order::acq_rel, memory_scope::system);
    *counter = next;
}

}  // namespace detail

// n_tok tokens, a work-group of one sub-group each (no publish).
template <int W = kRtLanes>
sycl::event router_top10(sycl::queue& q, const float* logits, std::int32_t* ids, float* weights, int n_tok) {
    return q.parallel_for(sycl::nd_range<1>((std::size_t) n_tok * W, W),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(W)]] {
        const std::size_t t = it.get_group(0);
        detail::rt_token<W>(it.get_sub_group(), logits + t * kRtExperts, ids + t * kRtTop, weights + t * kRtTop, nullptr,
                         nullptr);
    });
}

struct RouterPublishArgs {
    const float* logits = nullptr;
    std::int32_t* ids = nullptr;
    float* weights = nullptr;
    int n_tok = 0;
    const float* x = nullptr;
    std::int64_t n_x = 0;
    float* x_out = nullptr;
    std::int32_t* ids_out = nullptr;
    float* weights_out = nullptr;
    std::uint32_t* seq = nullptr;
};

// One work-group of `wg` work-items (a multiple of W, at least W * n_tok).
template <int W = kRtLanes>
sycl::event router_top10_publish(sycl::queue& q, const RouterPublishArgs a, int wg) {
    const bool vec4 = (a.n_x & 3) == 0 && (reinterpret_cast<std::uintptr_t>(a.x) & 15u) == 0 &&
                      (reinterpret_cast<std::uintptr_t>(a.x_out) & 15u) == 0;
    return q.parallel_for(sycl::nd_range<1>((std::size_t) wg, (std::size_t) wg),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(W)]] {
        const std::size_t token = it.get_sub_group().get_group_linear_id();
        if ((int) token < a.n_tok) {
            const std::size_t r = token * kRtTop;
            detail::rt_token<W>(it.get_sub_group(), a.logits + token * kRtExperts, a.ids + r, a.weights + r,
                                a.ids_out + r, a.weights_out + r);
        }
        const std::int64_t first = (std::int64_t) it.get_local_linear_id();
        if (vec4) {
            const auto* from = reinterpret_cast<const sycl::float4*>(a.x);
            auto* to = reinterpret_cast<sycl::float4*>(a.x_out);
            for (std::int64_t j = first; j < a.n_x / 4; j += wg) to[j] = from[j];
        } else {
            for (std::int64_t j = first; j < a.n_x; j += wg) a.x_out[j] = a.x[j];
        }
        detail::rt_ring(it, a.seq);
    });
}

}  // namespace archi_own
