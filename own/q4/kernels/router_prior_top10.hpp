// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/router_prior_top10.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/router_prior_top10.hpp - ArcHitecture P16-1b: the MoE router's cache-conditioned expert choice for a
// decode window ("route prior"): for each of n_tok tokens, 10 of 512 experts chosen on the logits with a bonus
// `lambda` for the experts already resident, weighted by the router's own probabilities.  Header only (SYCL 2020).
// The idea is from "Mixture of Cache-Conditional Experts" (arXiv 2412.00099), used without training.
//
// What it computes per token, from 512 fp32 logits L[e] and a residency row R[e] (resident when R[e] >= 0).  The
// floating-point order, written as a definition (meant to be bit for bit that of an existing kernel; only the order
// is shared):
//   Place the experts on 32 "virtual lanes": virtual lane u holds e = u + 32 i, i = 0..15.
//   1. m: each virtual lane takes sycl::fmax from -inf over its 16 logits in i order; then a butterfly of sycl::fmax
//      at distances 16, 8, 4, 2, 1 (xor), each virtual lane using its own result.
//   2. score S[e] = L[e] + (R[e] >= 0 ? lambda : 0);  q[e] = exp(L[e] - m)  (m of e's own virtual lane).
//   3. 10 rounds: the best (S, e) by "larger S, or equal S and smaller e" among the experts whose S is above -FLT_MAX
//      and not yet taken is chosen (its S is then set to -FLT_MAX); with none left the round yields e = 2^30 and
//      q = 0.  Round k gives id_k = e and q_k = q[e].  The sum Q = q_0 + q_1 + ... + q_9 from 0 in round order.
//   4. weight_k = q_k / fmax(Q, 1e-30)  (a division, not a product with a reciprocal).
// The weights are not renormalised probabilities of a softmax: q is unnormalised, and only the ratio matters.
//
// How this file lays the work out (its own choice).  One sub-group of W lanes a token (32 the default, or 16: lane j
// plays virtual lanes j and j + 16, distance 16 being a step inside the lane, done once for each virtual lane).  The
// choice in step 3 is order-free (a total order on the candidates), so it is found by two plain reductions, the
// largest S and then the smallest expert holding it; q of the chosen expert is read from the lane that holds it.
// The "none left" round (only with fewer than 10 candidates, e.g. mostly -inf or NaN logits) writes nothing outside
// this lane's own values.
#pragma once

#include <sycl/sycl.hpp>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace archi_own {

constexpr int kRpExperts = 256;
constexpr int kRpTop = 8;
constexpr int kRpPerLane = kRpExperts / 32;   // 8
static_assert(kRpExperts == 256 && kRpTop == 8 && kRpPerLane == 8, "Qwen4-35B-A3B router (256 experts, top 8)");
constexpr int kRpNone = 1 << 30;   // the expert id of a round with no candidate

namespace detail {

template <int W>
inline void rp_token(const sycl::sub_group& sg, const float* logits, const std::int32_t* resident, float lambda,
                     std::int32_t* ids, float* weights, std::int32_t* ids2 = nullptr, float* weights2 = nullptr) {
    static_assert(W == 16 || W == 32, "16 or 32 lanes");
    constexpr int H = 32 / W;
    const int lane = (int) sg.get_local_linear_id();
    float sc[H][kRpPerLane], q[H][kRpPerLane];
    float m[H];
    for (int h = 0; h < H; ++h) {
        m[h] = -INFINITY;
        for (int i = 0; i < kRpPerLane; ++i) {
            q[h][i] = logits[lane + W * h + 32 * i];
            m[h] = sycl::fmax(m[h], q[h][i]);
        }
    }
    if constexpr (H == 2) {
        const float m0 = m[0];
        m[0] = sycl::fmax(m[0], m[1]);
        m[1] = sycl::fmax(m[1], m0);
    }
    for (int d = W / 2; d > 0; d >>= 1)
        for (int h = 0; h < H; ++h) m[h] = sycl::fmax(m[h], sycl::permute_group_by_xor(sg, m[h], d));
    for (int h = 0; h < H; ++h)
        for (int i = 0; i < kRpPerLane; ++i) {
            const int e = lane + W * h + 32 * i;
            sc[h][i] = q[h][i] + (resident[e] >= 0 ? lambda : 0.0f);
            q[h][i] = sycl::exp(q[h][i] - m[h]);
        }
    float mine_q = 0.0f, total = 0.0f;
    int mine_e = 0;
    for (int round = 0; round < kRpTop; ++round) {
        // this lane's best candidate, ascending index (a strict > keeps the smaller index and skips -FLT_MAX)
        float bv = -FLT_MAX, bq = 0.0f;
        int be = kRpNone;
        for (int i = 0; i < kRpPerLane; ++i)
            for (int h = 0; h < H; ++h)
                if (sc[h][i] > bv) { bv = sc[h][i]; be = lane + W * h + 32 * i; bq = q[h][i]; }
        const float top = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
        const int e = sycl::reduce_over_group(sg, bv == top ? be : kRpNone, sycl::minimum<int>());
        float qe = 0.0f;
        if (e != kRpNone) {
            const int u = e & 31, slot = e >> 5;
            qe = sycl::select_from_group(sg, bq, (std::uint32_t) (u % W));
            for (int h = 0; h < H; ++h)
                if (u == lane + W * h)
                    for (int i = 0; i < kRpPerLane; ++i)
                        if (i == slot) sc[h][i] = -FLT_MAX;
        }
        total += qe;   // the same on every lane, in round order
        if (lane == round) { mine_q = qe; mine_e = e; }
    }
    if (lane < kRpTop) {
        const float wv = mine_q / sycl::fmax(total, 1e-30f);
        ids[lane] = mine_e;
        weights[lane] = wv;
        if (ids2 != nullptr) { ids2[lane] = mine_e; weights2[lane] = wv; }   // the doorbell's mapped copies
    }
}

// the doorbell: *p += 1, read and incremented in memory, then a system-scope fence, then the plain write (the host's ring)
inline void rp_bump_host(std::uint32_t* p) {
    volatile std::uint32_t* v = p;
    const std::uint32_t n = *v + 1u;
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    *v = n;
}

}  // namespace detail

// n_tok tokens (logits n_tok x 512, ids / weights n_tok x 10), a work-group of one sub-group of W lanes each.
template <int W = 32>
sycl::event router_prior_top10(sycl::queue& q, const float* logits, const std::int32_t* resident, float lambda,
                               std::int32_t* ids, float* weights, int n_tok) {
    return q.parallel_for(sycl::nd_range<1>((std::size_t) n_tok * W, W),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(W)]] {
        const std::size_t token = it.get_group(0);
        detail::rp_token<W>(it.get_sub_group(), logits + token * kRpExperts, resident, lambda, ids + token * kRpTop,
                            weights + token * kRpTop);
    });
}

// ArcHitecture Phase 15 (Track 4): the route-prior top-10 fused with the doorbell (ARCHI_ROUTE_FUSE=1 / 2).
struct RouterPriorPublishArgs {
    const float* logits = nullptr;
    const std::int32_t* resident = nullptr;
    float lambda = 0.0f;
    std::int32_t* ids = nullptr;
    float* weights = nullptr;
    int n_tok = 0;
    const float* x = nullptr;
    std::int64_t n_x = 0;
    float* x_out = nullptr;
    std::int32_t* ids_out = nullptr;
    float* weights_out = nullptr;
    std::uint32_t* seq = nullptr;   // the host-visible counter
    std::uint32_t* ctr = nullptr;   // publish2 only: the device counter (zero at first, reset by the last work-group)
};

// ROUTE_FUSE=1: one work-group of `wg` work-items (a multiple of W, at least W * n_tok); the first n_tok sub-groups route a
// token each, every work-item copies x, then after the system-scope release fence and the barrier work-item 0 rings the host.
template <int W = 32>
sycl::event router_prior_top10_publish(sycl::queue& q, const RouterPriorPublishArgs a, int wg) {
    return q.parallel_for(sycl::nd_range<1>((std::size_t) wg, (std::size_t) wg),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(W)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int t = (int) it.get_local_id(0);
        const int tok = (int) sg.get_group_linear_id();
        if (tok < a.n_tok) {
            const std::size_t r = (std::size_t) tok * kRpTop;
            detail::rp_token<W>(sg, a.logits + (std::size_t) tok * kRpExperts, a.resident, a.lambda, a.ids + r,
                                a.weights + r, a.ids_out + r, a.weights_out + r);
        }
        const int ni = (int) a.n_x;
        for (int i = t; i < ni; i += wg) a.x_out[i] = a.x[i];
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        sycl::group_barrier(it.get_group());
        if (t == 0) {
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
            detail::rp_bump_host(a.seq);
        }
    });
}

// ROUTE_FUSE=2: one work-group (one sub-group of W lanes) a token; each routes its token, copies its slice of x (n_x / n_tok
// floats), release fence (system), then one lane fetch_adds the device counter (acq_rel, device scope); the work-group that saw
// n_tok - 1 is the last: acquire fence, counter back to 0 (graph replays), host ring.  No work-group waits for another.
template <int W = 32>
sycl::event router_prior_top10_publish2(sycl::queue& q, const RouterPriorPublishArgs a) {
    const int row = (int) (a.n_x / a.n_tok);
    const std::uint32_t last = (std::uint32_t) a.n_tok - 1u;
    return q.parallel_for(sycl::nd_range<1>((std::size_t) a.n_tok * W, W),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(W)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const std::size_t tok = it.get_group(0);
        const int lane = (int) it.get_local_id(0);
        const std::size_t r = tok * kRpTop;
        detail::rp_token<W>(sg, a.logits + tok * kRpExperts, a.resident, a.lambda, a.ids + r, a.weights + r, a.ids_out + r,
                            a.weights_out + r);
        const float* xs = a.x + tok * (std::size_t) row;
        float* xo = a.x_out + tok * (std::size_t) row;
        for (int i = lane; i < row; i += W) xo[i] = xs[i];
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        sycl::group_barrier(it.get_group());
        if (lane == 0) {
            sycl::atomic_ref<std::uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                             sycl::access::address_space::global_space> ctr(*a.ctr);
            const std::uint32_t old = ctr.fetch_add(1u);
            if (old == last) {
                sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
                ctr.store(0u, sycl::memory_order::relaxed);
                sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
                detail::rp_bump_host(a.seq);
            }
        }
    });
}

}  // namespace archi_own
