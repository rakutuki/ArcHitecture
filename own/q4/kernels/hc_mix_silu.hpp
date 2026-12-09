// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/hc_mix_silu.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/hc_mix_silu.hpp - ArcHitecture P28-2: two small element-wise parts of a hyper-connection (hc) read.
// Header only (SYCL 2020).  Geometry: N = 2048 (width of one stream), HC = 4 streams, D = N * HC = 8192,
// LR = 256 (low rank).  T (tokens) is any integer >= 1.  All pointers are USM; outputs never overlap each other or
// the inputs.  Every value is formed by the operations below in exactly this order, so the results are defined bit
// for bit (the work-item mapping is free; elements do not depend on each other).
//
// Rounding helpers (integer arithmetic only, no hardware conversion, so NaN bits are fixed):
//   bf(f):      f32 -> bf16 bits.  u = bits of f; u = u + 0x7FFF + bit 16 of u (unsigned 32-bit, wraps); result is
//               the top 16 bits of u.  NaN and inf get no special treatment (the formula is applied as it is).
//   bf_lo(f,h): the residual after bf: bf(f - H) where H is the f32 whose top 16 bits are h and low 16 bits are 0.
//   hf(f):      f32 -> IEEE binary16 bits, round to nearest even.  Exponent all ones: inf -> sign | 0x7C00, NaN ->
//               sign | 0x7E00.  A finite value that rounds above 65504 -> sign | 0x7C00.  Subnormal halves are
//               rounded correctly; below 2^-25 (and exactly 2^-25, by the even rule) the result is a signed zero.
//   sigm(g):    1.0f / (1.0f + sycl::exp(-g)), exact f32 division (build with -foffload-fp32-prec-div).
//
// hc_silu: for each element i < T * LR of lo:
//     x = lo[i] / 4.0f;   v = x / (1.0f + sycl::exp(-x));   h = bf(v);   act_bf[i] = h;
//     if act_bf_rest != nullptr:  act_bf_rest[i] = bf_lo(v, h).
//
// hc_mix: for each (t, d), t < T, d < N, in f32:
//     s = 0.0f;
//     for c = 0, 1, 2, 3 (in this order):
//         x = (R[t*D + c*N + d] * rs[t*HC + c]) * w[c*N + d];        // two roundings, multiplied left to right
//         s = fma(x, sigm(g[t*D + c*N + d]), s);                     // one fused multiply-add
//     s = s / 4.0f;
//     out_mean[t*N + d] = s;    h = bf(s);   out_bf[t*N + d] = h;   out_bf_rest[t*N + d] = bf_lo(s, h);
//     out_half[t*N + d] = hf(s);
// Any output pointer may be null (nothing is written there); out_bf_rest is written only when out_bf is non-null.
//
// Mapping used here: one work-item per output element, element index i = t * N + d, so neighbouring work-items read
// neighbouring d (coalesced) in each of the four streams.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace archi_own {

constexpr int kHcN = 2048;
constexpr int kHcStreams = 4;
constexpr int kHcD = kHcN * kHcStreams;
constexpr int kHcLR = 256;

namespace detail {

inline std::uint16_t hcms_bf16_rne(float f) {
    std::uint32_t u = sycl::bit_cast<std::uint32_t>(f);
    u = u + 0x7FFFu + ((u >> 16) & 1u);
    return (std::uint16_t) (u >> 16);
}

inline std::uint16_t hcms_bf16_resid(float f, std::uint16_t h) {
    const float top = sycl::bit_cast<float>((std::uint32_t) h << 16);
    return hcms_bf16_rne(f - top);
}

inline std::uint16_t hcms_f16_rne(float f) {
    const std::uint32_t u = sycl::bit_cast<std::uint32_t>(f);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const std::uint32_t e = (u >> 23) & 0xFFu;
    const std::uint32_t m = u & 0x7FFFFFu;
    if (e == 0xFFu) return (std::uint16_t) (sign | (m != 0u ? 0x7E00u : 0x7C00u));
    const int ex = (int) e - 127;
    if (ex > 15) return (std::uint16_t) (sign | 0x7C00u);
    std::uint32_t h;
    if (ex >= -14) {   // normal half: 10 mantissa bits, 13 dropped
        h = ((std::uint32_t) (ex + 15) << 10) | (m >> 13);
        const std::uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) ++h;   // a carry may reach 0x7C00 = inf
    } else if (ex >= -25) {   // subnormal half (unit 2^-24), also 2^-25 <= |f| < 2^-24
        const std::uint32_t full = m | 0x800000u;
        const int s = -ex - 1;   // 14 .. 24
        h = full >> s;
        const std::uint32_t rem = full & ((1u << s) - 1u);
        const std::uint32_t half = 1u << (s - 1);
        if (rem > half || (rem == half && (h & 1u) != 0u)) ++h;
    } else {
        h = 0u;
    }
    return (std::uint16_t) (sign | h);
}

}  // namespace detail

inline void hc_silu(sycl::queue& q, const float* lo, std::uint16_t* act_bf, std::int64_t T,
                    std::uint16_t* act_bf_rest /* nullable */) {
    const std::size_t n = (std::size_t) T * kHcLR;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
#pragma clang fp contract(off)
        const std::size_t i = id[0];
        const float x = lo[i] / 4.0f;
        const float v = x / (1.0f + sycl::exp(-x));
        const std::uint16_t h = detail::hcms_bf16_rne(v);
        act_bf[i] = h;
        if (act_bf_rest != nullptr) act_bf_rest[i] = detail::hcms_bf16_resid(v, h);
    });
}

inline void hc_mix(sycl::queue& q, const float* R, const float* rs, const float* w, const float* g,
                          float* out_mean /* nullable */, std::uint16_t* out_bf /* nullable */, std::int64_t T,
                          std::uint16_t* out_half /* nullable */,
                          std::uint16_t* out_bf_rest /* nullable; only used when out_bf != nullptr */) {
    const std::size_t n = (std::size_t) T * kHcN;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
#pragma clang fp contract(off)
        const std::size_t i = id[0];
        const std::size_t t = i / kHcN;
        const std::size_t d = i - t * kHcN;
        const float* Rt = R + t * kHcD + d;
        const float* gt = g + t * kHcD + d;
        const float* wt = w + d;
        const float* rst = rs + t * kHcStreams;
        float s = 0.0f;
        for (int c = 0; c < kHcStreams; ++c) {
            const float x = (Rt[(std::size_t) c * kHcN] * rst[c]) * wt[(std::size_t) c * kHcN];
            const float sg = 1.0f / (1.0f + sycl::exp(-gt[(std::size_t) c * kHcN]));
            s = sycl::fma(x, sg, s);
        }
        s = s / 4.0f;
        if (out_mean != nullptr) out_mean[i] = s;
        if (out_bf != nullptr) {
            const std::uint16_t h = detail::hcms_bf16_rne(s);
            out_bf[i] = h;
            if (out_bf_rest != nullptr) out_bf_rest[i] = detail::hcms_bf16_resid(s, h);
        }
        if (out_half != nullptr) out_half[i] = detail::hcms_f16_rne(s);
    });
}

}  // namespace archi_own
