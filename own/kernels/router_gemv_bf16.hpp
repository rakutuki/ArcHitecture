// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/router_gemv_bf16.hpp - ArcHitecture P16: the MoE router's matrix-vector product for a decode window.
// Header only (SYCL 2020).
//
// What it computes.  T activation rows x[k] (k = 0..T-1, T = 2..8, n_in fp32 values each, row k at x + k * ldx) times
// n_out weight rows of n_in BF16 values (row j at w + j * n_in), plus optionally one more weight row (w_extra, the
// shared expert's scalar gate in the model this was written for):
//   y[k * ldy + j]        = dot(x[k], w[j])        j = 0..n_out-1
//   y_extra[k * ldy_extra] = dot(x[k], w_extra)
// A BF16 value is the upper 16 bits of an fp32; two of them share a 32-bit word, the lower half first.
//
// The order of the arithmetic, written as a definition (the results are meant to be bit for bit those of an existing
// GEMV that uses this order; only the order is shared, the code below is this file's own).  For a row of n_in values
// there are P = n_in / 2 word pairs.  A number B of "virtual threads" (a multiple of 32, 32..256, given by the
// caller) is fixed per n_in, and the virtual threads are grouped in V = B / 32 "virtual warps" of 32.
//   1. Virtual thread t (0..B-1) runs one chain from +0: for p = t, t + B, t + 2B, ... below P, with (w0, w1) the
//      two BF16 of word p:  a = fma(w0, x[2p], a);  a = fma(w1, x[2p + 1], a).
//   2. In each virtual warp the 32 chain values are combined by a butterfly: at distance d = 16, 8, 4, 2, 1 every
//      member adds the member d away (xor); all members end with the same value W.
//   3. If V == 1 the result is W.  Otherwise a second butterfly over 32 slots: slot i holds W of virtual warp i for
//      i < V and +0 beyond; the same distances 16, 8, 4, 2, 1.  With V <= 8 the first two stages only add +0 twice
//      to each W (S = (W + 0) + 0, which turns a -0 into +0), then slots 0..7 go through distances 4, 2, 1.
// Float addition is commutative, so only which values meet matters, not which operand is first.
//
// How this file lays the work out (its own choice).  A sub-group has 16 lanes; lane j plays virtual threads 32 v + j
// and 32 v + 16 + j of each virtual warp v, so stage 2's distance 16 is an add inside the lane and the other distances
// are xor shuffles of 16 lanes.  For stage 3, lane i of the sub-group keeps S of virtual warp i (lanes beyond V keep
// +0), and distances 4, 2, 1 are xor shuffles again.  Two layouts:
//   - "whole": one sub-group computes whole rows (RPS of them, sharing the activation loads), walking the virtual
//     warps one after the other; no local memory, no barrier.
//   - "split": a work-group of V sub-groups computes RPS rows; sub-group v does virtual warp v, writes S to local
//     memory, and sub-group 0 finishes stage 3.
// The +0 adds of stage 3 use a zero the compiler cannot see as a constant (taken from an argument), so they are
// really performed whatever floating-point model the compiler uses.
//
// Data layout (the caller's): x 8-byte aligned and ldx even; w and w_extra 4-byte aligned; y and y_extra fp32.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace archi_own {

struct RouterGemvArgs {
    const float* x = nullptr;
    std::int64_t ldx = 0;
    const std::uint16_t* w = nullptr;
    float* y = nullptr;
    std::int64_t ldy = 0;
    int n_in = 0;
    int n_out = 0;
    const std::uint16_t* w_extra = nullptr;   // may be null: then no extra row
    float* y_extra = nullptr;
    std::int64_t ldy_extra = 0;
    int n_tok = 0;                            // 2..8
    int vthreads = 0;                         // B above: a multiple of 32 in 32..256
    unsigned zero_bits = 0;                   // must be 0; read at run time so that the +0 adds stay real adds
};

constexpr int kRgLanes = 16;

inline bool router_gemv_supported(const RouterGemvArgs& a) {
    return a.n_tok >= 2 && a.n_tok <= 8 && a.n_in > 0 && (a.n_in & 1) == 0 && a.n_out >= 1 && a.vthreads >= 32 &&
           a.vthreads <= 256 && (a.vthreads & 31) == 0 && (a.ldx & 1) == 0 && a.zero_bits == 0u && a.x && a.w &&
           a.y && (!a.w_extra || a.y_extra) && (reinterpret_cast<std::uintptr_t>(a.x) & 7u) == 0 &&
           (reinterpret_cast<std::uintptr_t>(a.w) & 3u) == 0 &&
           (!a.w_extra || (reinterpret_cast<std::uintptr_t>(a.w_extra) & 3u) == 0);
}

namespace detail {

inline float rg_lo(std::uint32_t word) { return sycl::bit_cast<float>(word << 16); }
inline float rg_hi(std::uint32_t word) { return sycl::bit_cast<float>(word & 0xffff0000u); }

// The chains of virtual threads c0 = base + lane and c1 = c0 + 16 for RPS rows and T tokens, then the in-warp
// butterfly (stage 2).  rows[r] null: that row is skipped (its values stay +0 and are never stored).
template <int T, int RPS>
inline void rg_warp(const sycl::sub_group& sg, const float* x, std::int64_t ldx, const std::uint32_t* const* rows,
                    int c0, int npairs, int B, float (&out)[RPS][T]) {
#pragma clang fp contract(off)
    float a0[RPS][T], a1[RPS][T];
    for (int r = 0; r < RPS; ++r)
        for (int k = 0; k < T; ++k) { a0[r][k] = 0.0f; a1[r][k] = 0.0f; }
    for (int p = c0; p < npairs; p += B) {
        // the second chain's word; its chain is never longer than the first one's (it starts 16 later), so walking
        // the first chain's steps and skipping the words past the row covers both
        const int q = p + 16;
        sycl::float2 xa[T], xb[T];
        const bool has_q = q < npairs;
        for (int k = 0; k < T; ++k) {
            xa[k] = *reinterpret_cast<const sycl::float2*>(x + (std::size_t) k * ldx + 2 * (std::size_t) p);
            xb[k] = has_q ? *reinterpret_cast<const sycl::float2*>(x + (std::size_t) k * ldx + 2 * (std::size_t) q)
                          : sycl::float2(0.0f, 0.0f);
        }
        for (int r = 0; r < RPS; ++r) {
            if (rows[r] == nullptr) continue;
            const std::uint32_t wa = rows[r][p];
            const float a_lo = rg_lo(wa), a_hi = rg_hi(wa);
            for (int k = 0; k < T; ++k) {
                a0[r][k] = sycl::fma(a_lo, xa[k].x(), a0[r][k]);
                a0[r][k] = sycl::fma(a_hi, xa[k].y(), a0[r][k]);
            }
            if (has_q) {
                const std::uint32_t wb = rows[r][q];
                const float b_lo = rg_lo(wb), b_hi = rg_hi(wb);
                for (int k = 0; k < T; ++k) {
                    a1[r][k] = sycl::fma(b_lo, xb[k].x(), a1[r][k]);
                    a1[r][k] = sycl::fma(b_hi, xb[k].y(), a1[r][k]);
                }
            }
        }
    }
    for (int r = 0; r < RPS; ++r)
        for (int k = 0; k < T; ++k) {
            float v = a0[r][k] + a1[r][k];                          // distance 16
            for (int d = 8; d > 0; d >>= 1) v = v + sycl::permute_group_by_xor(sg, v, d);
            out[r][k] = v;
        }
}

// Stage 3 on lanes 0..7 (lane i holds S_i or +0): distances 4, 2, 1.
inline float rg_cross(const sycl::sub_group& sg, float s) {
    for (int d = 4; d > 0; d >>= 1) s = s + sycl::permute_group_by_xor(sg, s, d);
    return s;
}

template <int T, int RPS>
inline void rg_store(const RouterGemvArgs& a, int row0, int r, const float (&v)[T]) {
    const int row = row0 + r;
    if (row < a.n_out) {
        for (int k = 0; k < T; ++k) a.y[(std::size_t) k * a.ldy + row] = v[k];
    } else if (row == a.n_out && a.w_extra != nullptr) {
        for (int k = 0; k < T; ++k) a.y_extra[(std::size_t) k * a.ldy_extra] = v[k];
    }
}

template <int RPS>
inline void rg_rows(const RouterGemvArgs& a, int row0, int n_rows, const std::uint32_t* (&rows)[RPS]) {
    for (int r = 0; r < RPS; ++r) {
        const int row = row0 + r;
        rows[r] = row < a.n_out ? reinterpret_cast<const std::uint32_t*>(a.w + (std::size_t) row * a.n_in)
                  : (row < n_rows ? reinterpret_cast<const std::uint32_t*>(a.w_extra) : nullptr);
    }
}

// "whole": SPW sub-groups a work-group, RPS rows a sub-group.
template <int T, int RPS, int SPW>
sycl::event rg_launch_whole(sycl::queue& q, const RouterGemvArgs a) {
    const int n_rows = a.n_out + (a.w_extra ? 1 : 0);
    const int per_group = RPS * SPW;
    const std::size_t groups = (std::size_t) ((n_rows + per_group - 1) / per_group);
    return q.parallel_for(sycl::nd_range<1>(groups * SPW * kRgLanes, SPW * kRgLanes),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kRgLanes)]] {
#pragma clang fp contract(off)
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int row0 = ((int) it.get_group(0) * SPW + (int) sg.get_group_linear_id()) * RPS;
        if (row0 >= n_rows) return;
        const std::uint32_t* rows[RPS];
        rg_rows<RPS>(a, row0, n_rows, rows);
        const int B = a.vthreads, V = B / 32, npairs = a.n_in / 2;
        const float zero = sycl::bit_cast<float>(a.zero_bits);
        float keep[RPS][T];
        for (int r = 0; r < RPS; ++r)
            for (int k = 0; k < T; ++k) keep[r][k] = 0.0f;
        for (int v = 0; v < V; ++v) {
            float wv[RPS][T];
            rg_warp<T, RPS>(sg, a.x, a.ldx, rows, 32 * v + lane, npairs, B, wv);
            for (int r = 0; r < RPS; ++r)
                for (int k = 0; k < T; ++k) {
                    if (V == 1) keep[r][k] = wv[r][k];
                    else if (lane == v) keep[r][k] = (wv[r][k] + zero) + zero;
                }
        }
        for (int r = 0; r < RPS; ++r) {
            float res[T];
            for (int k = 0; k < T; ++k) res[k] = V == 1 ? keep[r][k] : rg_cross(sg, keep[r][k]);
            if (lane == 0) rg_store<T, RPS>(a, row0, r, res);
        }
    });
}

// "split": V sub-groups a work-group (V = B / 32, at most 8), RPS rows a work-group.
template <int T, int RPS>
sycl::event rg_launch_split(sycl::queue& q, const RouterGemvArgs a) {
    const int n_rows = a.n_out + (a.w_extra ? 1 : 0);
    const int V = a.vthreads / 32;
    const std::size_t groups = (std::size_t) ((n_rows + RPS - 1) / RPS);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slots(sycl::range<1>((std::size_t) RPS * T * 8), h);
        h.parallel_for(sycl::nd_range<1>(groups * V * kRgLanes, (std::size_t) V * kRgLanes),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kRgLanes)]] {
#pragma clang fp contract(off)
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int v = (int) sg.get_group_linear_id();
            const int row0 = (int) it.get_group(0) * RPS;
            const std::uint32_t* rows[RPS];
            rg_rows<RPS>(a, row0, n_rows, rows);
            const int B = a.vthreads, npairs = a.n_in / 2;
            const float zero = sycl::bit_cast<float>(a.zero_bits);
            float wv[RPS][T];
            rg_warp<T, RPS>(sg, a.x, a.ldx, rows, 32 * v + lane, npairs, B, wv);
            if (V == 1) {
                if (lane == 0)
                    for (int r = 0; r < RPS; ++r) rg_store<T, RPS>(a, row0, r, wv[r]);
                return;
            }
            if (lane == 0)
                for (int r = 0; r < RPS; ++r)
                    for (int k = 0; k < T; ++k) slots[(r * T + k) * 8 + v] = (wv[r][k] + zero) + zero;
            sycl::group_barrier(it.get_group());
            if (v != 0) return;
            for (int r = 0; r < RPS; ++r) {
                float res[T];
                for (int k = 0; k < T; ++k) res[k] = rg_cross(sg, lane < V ? slots[(r * T + k) * 8 + lane] : 0.0f);
                if (lane == 0) rg_store<T, RPS>(a, row0, r, res);
            }
        });
    });
}

template <int T>
sycl::event rg_launch_t(sycl::queue& q, const RouterGemvArgs& a, int layout) {
    switch (layout) {
        case 2: return rg_launch_split<T, 1>(q, a);
        case 3: return rg_launch_whole<T, 1, 8>(q, a);
        case 4: return rg_launch_whole<T, 2, 4>(q, a);
        default: return rg_launch_split<T, 2>(q, a);
    }
}

}  // namespace detail

// layout: 1 (the default) = "split", 2 rows a work-group; 2 = "split", 1 row a work-group; 3 = "whole", 1 row a
// sub-group, 8 sub-groups a work-group; 4 = "whole", 2 rows a sub-group, 4 sub-groups.  The results do not depend on
// the layout.
inline sycl::event router_gemv_bf16(sycl::queue& q, const RouterGemvArgs& a, int layout = 1) {
    switch (a.n_tok) {
        case 2: return detail::rg_launch_t<2>(q, a, layout);
        case 3: return detail::rg_launch_t<3>(q, a, layout);
        case 4: return detail::rg_launch_t<4>(q, a, layout);
        case 5: return detail::rg_launch_t<5>(q, a, layout);
        case 6: return detail::rg_launch_t<6>(q, a, layout);
        case 7: return detail::rg_launch_t<7>(q, a, layout);
        default: return detail::rg_launch_t<8>(q, a, layout);
    }
}

}  // namespace archi_own
