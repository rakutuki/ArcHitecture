// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/router_ext_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/router_ext_b70.hpp - ArcHitecture Phase 15 (Track 4): the router kernels of src/kernels/xe/router.cpp that
// router_top10.hpp / router_prior_top10.hpp do not cover, 0-ULP ports of the engine's kernels:
//   router_top10_generic_b70   router_top10(logits, n_tokens, n_expert, k, ...): the reference-faithful router for any
//                              n_expert (<= 512 * 64) and k <= 64.  One work-group a token, softmax over all experts with the
//                              exponentials in D (double where the device has FP64, float elsewhere), the sum serial and
//                              ascending on one work-item, k passes of a stable argmax (the smaller index wins a tie), the
//                              weights renormalised with ggml's lower clamp 2^-14.
//   route_resident_b70         native_route_resident (256 experts x top 8), the parallel sub-group-a-token form.
// Header only (SYCL 2020).  Every launch takes the queue, enqueues without waiting and returns the event.
#pragma once

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace own::router_ext_b70 {

inline constexpr int kRtMaxThreads = 512;
inline constexpr int kWarp = 32;
inline constexpr int kMaxK = 64;

namespace detail {

// the argmax order: the larger probability wins, a tie keeps the lower expert index (a total order)
inline void better(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template <typename D>
inline sycl::event router_top10_t(sycl::queue& q, const float* logits, int n_tokens, int n_expert, int k, int* ids,
                                  float* weights, int threads, int nw) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<unsigned char, 1> s_taken(sycl::range<1>((size_t) n_expert), h);
        sycl::local_accessor<D, 1> s_ex(sycl::range<1>((size_t) n_expert), h);
        sycl::local_accessor<float, 1> s_p(sycl::range<1>((size_t) n_expert), h);
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(kRtMaxThreads / kWarp), h);
        sycl::local_accessor<int, 1> s_rid(sycl::range<1>(kRtMaxThreads / kWarp), h);
        sycl::local_accessor<D, 1> s_sum(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * threads, threads),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const auto g = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_group(0);
            const int tid = (int) it.get_local_id(0), nt = threads;
            const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const float* l = logits + (size_t) t * n_expert;

            // softmax over ALL experts, for stability: the max (an exact, order-independent tree)
            float mx = -INFINITY;
            for (int x = tid; x < n_expert; x += nt) mx = sycl::fmax(mx, l[x]);
            mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
            if (lane == 0) s_red[warp] = mx;
            sycl::group_barrier(g);
            if (warp == 0) {
                float v = lane < nw ? s_red[lane] : -INFINITY;
                v = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                if (lane == 0) s_red[0] = v;
            }
            sycl::group_barrier(g);
            mx = s_red[0];

            // the exponentials, once each, in parallel
            for (int x = tid; x < n_expert; x += nt) s_ex[x] = sycl::exp((D) l[x] - (D) mx);
            sycl::group_barrier(g);

            // the sum, ascending, on one work-item
            if (tid == 0) {
                D sum = 0;
                for (int x = 0; x < n_expert; ++x) sum += s_ex[x];
                s_sum[0] = sum;
            }
            sycl::group_barrier(g);
            const float inv = (float) ((D) 1 / s_sum[0]);

            // p[] once
            for (int x = tid; x < n_expert; x += nt) { s_p[x] = (float) (s_ex[x] * inv); s_taken[x] = 0; }
            sycl::group_barrier(g);

            // k passes of a stable argmax: ascending scan with strict `>` keeps the lowest index on a tie
            for (int i = 0; i < k; ++i) {
                float bv = -INFINITY;
                int bi = n_expert;               // a sentinel that loses to every real index
                for (int x = tid; x < n_expert; x += nt) {
                    if (s_taken[x]) continue;
                    const float pe = s_p[x];
                    if (pe > bv) { bv = pe; bi = x; }
                }
                for (int off = 16; off > 0; off >>= 1)
                    better(bv, bi, sycl::permute_group_by_xor(sg, bv, off), sycl::permute_group_by_xor(sg, bi, off));
                if (lane == 0) { s_red[warp] = bv; s_rid[warp] = bi; }
                sycl::group_barrier(g);
                if (warp == 0) {
                    float v = lane < nw ? s_red[lane] : -INFINITY;
                    int ix = lane < nw ? s_rid[lane] : n_expert;
                    for (int off = 16; off > 0; off >>= 1)
                        better(v, ix, sycl::permute_group_by_xor(sg, v, off), sycl::permute_group_by_xor(sg, ix, off));
                    if (lane == 0 && ix < n_expert) {
                        ids[(size_t) t * k + i] = ix;
                        weights[(size_t) t * k + i] = v;
                        s_taken[ix] = 1;
                    }
                }
                sycl::group_barrier(g);
            }

            // renormalise, with ggml's lower clamp.  Order preserved.
            if (tid == 0) {
                D s = 0;
                for (int i = 0; i < k; ++i) s += (D) weights[(size_t) t * k + i];
                const D sc = sycl::fmax(s, (D) 6.103515625e-05);       // 2**-14
                for (int i = 0; i < k; ++i)
                    weights[(size_t) t * k + i] = (float) ((D) weights[(size_t) t * k + i] / sc);
            }
        });
    });
}

}  // namespace detail

// Preconditions (the caller's): n_tokens, n_expert, k >= 1; k <= 64; n_expert >= k; n_expert <= 512 * 64.  has_fp64 picks the
// accumulator type: double where the device has FP64, float elsewhere.
inline sycl::event router_top10_generic_b70(sycl::queue& q, bool has_fp64, const float* logits, int n_tokens, int n_expert,
                                            int k, int* ids, float* weights) {
    int threads = n_expert < kRtMaxThreads ? n_expert : kRtMaxThreads;
    threads = (threads + kWarp - 1) & ~(kWarp - 1);   // whole sub-groups, for the reductions
    const int nw = threads / kWarp;
    return has_fp64 ? detail::router_top10_t<double>(q, logits, n_tokens, n_expert, k, ids, weights, threads, nw)
                    : detail::router_top10_t<float>(q, logits, n_tokens, n_expert, k, ids, weights, threads, nw);
}

// ARCHI_ROUTE_RESIDENT: after the top-8, for the ranks lo..hi a non-resident expert is replaced by the best resident expert
// not already picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits.  A sub-group a token, lane j scanning experts j, j + 32, ...: a strictly greater logit wins, the smaller expert index
// breaks a tie, the ranks in order.  stats (device, 4 x uint64, may be null): [0] tail entries seen, [1] swaps, [2] non-resident
// entries before, [3] after.  `ids` is read and rewritten in place; `weights` is written only for a token with a swap.
inline sycl::event route_resident_b70(sycl::queue& q, const float* logits, std::int32_t* ids, float* weights,
                                      const std::int32_t* res_layer, int n_tok, float margin, int rank_lo, int rank_hi,
                                      unsigned long long* stats) {
    const int lo = rank_lo, hi = rank_hi;
    return q.parallel_for(
        sycl::nd_range<1>((size_t) n_tok * kWarp, kWarp), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const size_t t = it.get_group_linear_id();
            const float* l = logits + t * 256;
            std::int32_t* idp = ids + t * 8;
            std::int32_t id[8];
            for (int r = 0; r < 8; ++r) id[r] = idp[r];
            int swaps = 0, tail = 0, before = 0;
            for (int r = 0; r < 8; ++r) before += res_layer[id[r]] < 0;
            for (int r = lo; r <= hi && r < 8; ++r) {
                const int e = id[r];
                if (res_layer[e] >= 0) continue;
                ++tail;
                int best = -1;
                float bl = -INFINITY;
                for (int f = lane; f < 256; f += kWarp) {   // ascending: the lane keeps its first maximum
                    if (res_layer[f] < 0 || l[f] <= bl) continue;
                    bool used = false;
                    for (int j = 0; j < 8; ++j) used |= id[j] == f;
                    if (!used) { best = f; bl = l[f]; }
                }
                for (int o = kWarp / 2; o > 0; o >>= 1) {   // the greatest logit, the smallest index on a tie
                    const float ob = sycl::permute_group_by_xor(sg, bl, o);
                    const int oi = sycl::permute_group_by_xor(sg, best, o);
                    if (oi >= 0 && (best < 0 || ob > bl || (ob == bl && oi < best))) { bl = ob; best = oi; }
                }
                if (best >= 0 && l[e] - bl <= margin) { id[r] = best; ++swaps; }
            }
            if (lane != 0) return;
            int after = 0;
            for (int r = 0; r < 8; ++r) after += res_layer[id[r]] < 0;
            if (swaps) {
                for (int r = 0; r < 8; ++r) idp[r] = id[r];
                float m = -INFINITY;
                for (int r = 0; r < 8; ++r) m = sycl::fmax(m, l[id[r]]);
                float ex[8], sum = 0.0f;
                for (int r = 0; r < 8; ++r) { ex[r] = sycl::exp(l[id[r]] - m); sum += ex[r]; }
                for (int r = 0; r < 8; ++r) weights[t * 8 + r] = ex[r] / sum;
            }
            if (stats) {
                using A = sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                           sycl::access::address_space::global_space>;
                A(stats[0]).fetch_add((unsigned long long) tail);
                A(stats[1]).fetch_add((unsigned long long) swaps);
                A(stats[2]).fetch_add((unsigned long long) before);
                A(stats[3]).fetch_add((unsigned long long) after);
            }
        });
}

}  // namespace own::router_ext_b70
