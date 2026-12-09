// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/prefill_prep_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/prefill_prep_b70.hpp - ArcHitecture M5-2: the prefill's preparation kernels for the Arc Pro B70 (Xe2):
// the gated-residual norm scale (gr_norm_rs), the router's softmax / top-10, the in-place row RMS norm and the
// attention's query split and output gate.  Header only (SYCL 2020).  Every kernel computes each output element with
// the same expression, in the same order, as the engine's kernel in src/prefill/kernels.cpp (gr_norm_rs, route_launch,
// rms_rows, split_q, gate_attn), so the results are the same bits.  What changes is the launch shape: work-group 256,
// sub-group 16 (the engine's reductions were written for a 32-wide warp):
//   reductions   the engine's 32-lane xor tree over a warp, then over the 8 warps, is reproduced term for term: the
//                xor-16 step is the add of the two 16-lane sub-groups' partner lanes (through local memory), the
//                xor 8..1 steps are the sub-group's shuffles, the warp results are added in the engine's order
//   route        a sub-group holds the engine's 32 virtual lanes (lane and lane + 16) per physical lane; the top-10 by
//                (value, lowest index) is the same total order, so ids, weights and their order are the same
//   gr_norm_rs   the row's 10 values per work-item stay in registers between the sum of squares and the scaling
//   split_q, gate_attn   16-byte (four-element) accesses when the pointers are aligned, else the element form
// None of the kernels reads a value measured on one card.
#pragma once

#include <sycl/sycl.hpp>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../../kernels/b70_float_bits.hpp"

namespace own::prefill_prep_b70 {

constexpr int kWg = 256;
constexpr int kSg = 16;
constexpr int kN = 2048;          // the model width
constexpr int kHC = 4;            // residual streams
constexpr int kHeads = 16;        // query heads
constexpr int kHeadDim = 256;     // a query head's width (qf holds [q | gate] = 512 per head; 16 * 2 * 256 = 8192 a token)

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using f32x4 = float __attribute__((ext_vector_type(4)));

namespace detail {

// the engine's bf / bf_lo / hf (no NaN handling in bf: kernels.cpp's)
inline uint16_t bf(float f) {
    uint32_t u = sycl::bit_cast<uint32_t>(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
inline uint16_t bf_lo(float f, uint16_t hi) { return bf(f - sycl::bit_cast<float>((uint32_t) hi << 16)); }
inline uint16_t hf(float f) { return archi::kernels::f16_from_f32(f); }

inline float sg_sum(const sycl::sub_group& sg, float v) {
    for (int o = 8; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}
inline float sg_max(const sycl::sub_group& sg, float v) {
    for (int o = 8; o > 0; o >>= 1) v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, o));
    return v;
}

inline float sg_sum32(const sycl::sub_group& sg, float v) {   // the engine's warp_sum on a 32-lane sub-group
    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}
inline float sg_max32(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, o));
    return v;
}

// The engine's block_sum for a work-group of 256 threads (8 warps of 32), bit for bit, on a work-group of 128 with
// 16-lane sub-groups: sub-group w is the engine's warp w, a lane holds the engine's threads `lane` and `lane + 16` of it.
//   warp sum   a0 + a1 of the two threads first (the engine's xor 16), then xor 8, 4, 2, 1 in registers
//   block sum  the 8 warp sums h0..h7 through `sh` (8 floats), one barrier, in the order
//              ((h0 + h4) + (h2 + h6)) + ((h1 + h5) + (h3 + h7))
// The result is in every work-item.
inline float wg_sum2(const sycl::nd_item<1>& it, float a0, float a1, float* sh) {
#pragma clang fp contract(off)
    const sycl::sub_group sg = it.get_sub_group();
    const float sum01 = a0 + a1;
    const float a = sg_sum(sg, sum01);
    if (sg.get_local_linear_id() == 0) sh[sg.get_group_linear_id()] = a;
    sycl::group_barrier(it.get_group());
    return ((sh[0] + sh[4]) + (sh[2] + sh[6])) + ((sh[1] + sh[5]) + (sh[3] + sh[7]));
}

}  // namespace detail

// R: T x 4 rows of 2048 floats (row = t * 4 + c); w: 4 x 2048 norm weights.  For each row: rs = rsqrt(sum(r^2) / N + eps)
// (sum over d = tid, tid + 256, ... then the block sum), rs_out[row] = rs, and xn16 (and xn16_lo when given) the BF16
// hi / lo images of r * rs * w[c].
inline sycl::event gr_norm_rs_b70(sycl::queue& q, const float* R, const float* w, float eps, float* rs_out,
                                  uint16_t* xn16, int64_t T, uint16_t* xn16_lo) {
    constexpr int WG = 256;
    if (T <= 0) return sycl::event();
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(8), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (T * kHC) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t row = (int64_t) it.get_group(0);   // t * 4 + c
            const int c = (int) (row % kHC);
            const int tid = (int) it.get_local_id(0);
            const float* r = R + row * kN;
            float ss = 0.0f;
            for (int d = tid; d < kN; d += WG) ss += r[d] * r[d];
            const float wv = detail::sg_sum32(sg, ss);
            if ((tid & 31) == 0) sh[tid >> 5] = wv;
            sycl::group_barrier(it.get_group());
            const float total = ((sh[0] + sh[4]) + (sh[2] + sh[6])) + ((sh[1] + sh[5]) + (sh[3] + sh[7]));
            const float rs = sycl::rsqrt(total / (float) kN + eps);
            if (tid == 0) rs_out[row] = rs;
            for (int d = tid; d < kN; d += WG) {
                const float v = r[d] * rs * w[c * kN + d];
                const uint16_t hi = detail::bf(v);
                xn16[row * kN + d] = hi;
                if (xn16_lo) xn16_lo[row * kN + d] = detail::bf_lo(v, hi);
            }
        });
    });
}

// The router: logits T x (G * 32) (G = 8 for the 256 experts).  Per token: softmax over the experts, the top 8
// by (value, lowest index), ids[t * 8 + rank] (rank 0 the largest), wout[t * 8 + rank] = value / max(sum of the
// eight, 2^-14).  One 32-lane sub-group per token, lane l the engine's lane l (G values a lane, no second copy), 8 tokens
// a work-group of 256.
template <int G>
inline sycl::event route_b70(sycl::queue& q, const float* logits, int32_t* ids, float* wout, int64_t T) {
    static_assert(G >= 1, "at least 32 experts");
    if (T <= 0) return sycl::event();
    constexpr int WG = 256, kTok = WG / 32;   // tokens (sub-groups) per work-group
    return q.parallel_for(sycl::nd_range<1>((size_t) ((T + kTok - 1) / kTok) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t t = (int64_t) it.get_group(0) * kTok + (int64_t) sg.get_group_linear_id();
        if (t >= T) return;   // uniform over the sub-group
        const int lane = (int) sg.get_local_linear_id();   // 0..31
        const float* lg = logits + t * (G * 32);
        float v[G];
        for (int i = 0; i < G; ++i) v[i] = lg[lane + i * 32];
        float mx = -INFINITY;
        for (int i = 0; i < G; ++i) mx = sycl::fmax(mx, v[i]);
        mx = detail::sg_max32(sg, mx);
        float sum = 0.0f;
        for (int i = 0; i < G; ++i) { v[i] = sycl::exp(v[i] - mx); sum += v[i]; }
        const float rcp = 1.0f / detail::sg_sum32(sg, sum);
        for (int i = 0; i < G; ++i) { v[i] *= rcp; if (sycl::isnan(v[i])) v[i] = -FLT_MAX; }
        float selected = 0.0f, sel = 0.0f;
        for (int rank = 0; rank < 8; ++rank) {
            float best = v[0];
            int ex = lane;
            for (int i = 1; i < G; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
            for (int m = 16; m; m >>= 1) {
                const float ob = sycl::permute_group_by_xor(sg, best, m);
                const int oi = sycl::permute_group_by_xor(sg, ex, m);
                if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
            }
            if ((ex & 31) == lane) {   // this lane holds the winner: slot ex / 32
                const int slot = ex >> 5;
                for (int i = 0; i < G; ++i) if (slot == i) v[i] = -INFINITY;
                sel += best;
            }
            if (lane == 0) ids[t * 8 + rank] = ex;
            if (rank == lane) selected = best;
        }
        const float selected_sum = sycl::fmax(detail::sg_sum32(sg, sel), 6.103515625e-5f);
        if (lane < 8) wout[t * 8 + lane] = selected / selected_sum;
    });
}

// In place: for each of `rows` rows (stride ld floats) of `dim` values, x = rsqrt(sum(x^2) / dim + eps) * x * w.
inline sycl::event rms_rows_b70(sycl::queue& q, float* x, const float* w, int64_t rows, int64_t dim, int64_t ld, float eps) {
    constexpr int WG = 256;
    if (rows <= 0) return sycl::event();
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(8), h);
        h.parallel_for(sycl::nd_range<1>((size_t) rows * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            float* r = x + (int64_t) it.get_group(0) * ld;
            const int tid = (int) it.get_local_id(0);
            float ss = 0.0f;
            for (int64_t c = tid; c < dim; c += WG) ss += r[c] * r[c];
            const float wv = detail::sg_sum32(sg, ss);
            if ((tid & 31) == 0) sh[tid >> 5] = wv;
            sycl::group_barrier(it.get_group());
            const float total = ((sh[0] + sh[4]) + (sh[2] + sh[6])) + ((sh[1] + sh[5]) + (sh[3] + sh[7]));
            const float s = sycl::rsqrt(total / (float) dim + eps);
            for (int64_t c = tid; c < dim; c += WG) r[c] = s * r[c] * w[c];
        });
    });
}

// q_out[(t * 16 + h) * 256 + d] = qf[t * 16 * 512 + h * 512 + d]  (the query half of the interleaved [q | gate] rows).
inline sycl::event split_q_b70(sycl::queue& q, const float* qf, float* q_out, int64_t T) {
    if (T <= 0) return sycl::event();
    constexpr int V = kHeadDim / 4;                     // 4-float vectors per head
    constexpr int PER_T = kHeads * V;                    // per token
    const bool vec = reinterpret_cast<uintptr_t>(qf) % 16 == 0 && reinterpret_cast<uintptr_t>(q_out) % 16 == 0;
    const uint64_t total = vec ? (uint64_t) T * PER_T : (uint64_t) T * kHeads * kHeadDim;
    const size_t global = (size_t) ((total + kWg - 1) / kWg) * kWg;
    return q.parallel_for(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
        const int64_t g = (int64_t) it.get_global_id(0);
        if ((uint64_t) g >= total) return;
        if (vec) {
            const int64_t t = g / PER_T, rem = g % PER_T, h = rem / V, d4 = rem % V;
            *reinterpret_cast<u32x4*>(q_out + g * 4) =
                *reinterpret_cast<const u32x4*>(qf + t * (kHeads * 2 * kHeadDim) + h * (2 * kHeadDim) + d4 * 4);
        } else {
            const int64_t t = g / (kHeads * kHeadDim), h = (g / kHeadDim) % kHeads, d = g % kHeadDim;
            q_out[g] = qf[t * (kHeads * 2 * kHeadDim) + h * (2 * kHeadDim) + d];
        }
    });
}

// o16[i] = hf(a[i] * (1 / (1 + exp(-gate)))) with gate = qf[t * 24 * 512 + h * 512 + 256 + d] for i = (t * 24 + h) * 256 + d.
inline sycl::event gate_attn_b70(sycl::queue& q, const float* a, const float* qf, uint16_t* o16, int64_t T) {
    if (T <= 0) return sycl::event();
    constexpr int V = kHeadDim / 4;
    constexpr int PER_T = kHeads * V;
    const bool vec = reinterpret_cast<uintptr_t>(a) % 16 == 0 && reinterpret_cast<uintptr_t>(qf) % 16 == 0 &&
                     reinterpret_cast<uintptr_t>(o16) % 8 == 0;
    const uint64_t total = vec ? (uint64_t) T * PER_T : (uint64_t) T * kHeads * kHeadDim;
    const size_t global = (size_t) ((total + kWg - 1) / kWg) * kWg;
    return q.parallel_for(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
        const int64_t g = (int64_t) it.get_global_id(0);
        if ((uint64_t) g >= total) return;
        if (vec) {
            const int64_t t = g / PER_T, rem = g % PER_T, h = rem / V, d4 = rem % V;
            const f32x4 av = *reinterpret_cast<const f32x4*>(a + g * 4);
            const f32x4 gv = *reinterpret_cast<const f32x4*>(qf + t * (kHeads * 2 * kHeadDim) + h * (2 * kHeadDim) + kHeadDim + d4 * 4);
            uint16_t o[4];
            for (int k = 0; k < 4; ++k) o[k] = detail::hf(av[k] * (1.0f / (1.0f + sycl::exp(-gv[k]))));
            *reinterpret_cast<u32x2*>(o16 + g * 4) = u32x2{(uint32_t) o[0] | (uint32_t) o[1] << 16, (uint32_t) o[2] | (uint32_t) o[3] << 16};
        } else {
            const int64_t t = g / (kHeads * kHeadDim), h = (g / kHeadDim) % kHeads, d = g % kHeadDim;
            o16[g] = detail::hf(a[g] * (1.0f / (1.0f + sycl::exp(-qf[t * (kHeads * 2 * kHeadDim) + h * (2 * kHeadDim) + kHeadDim + d]))));
        }
    });
}

}  // namespace own::prefill_prep_b70
