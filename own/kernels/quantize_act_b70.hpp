// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/quantize_act_b70.hpp - ArcHitecture Phase 12 Track C: activation quantization (Q8_0 and Q8_K) for the Arc Pro B70
// (Xe2).  Header only (SYCL 2020), free of the engine's headers (the fp16 conversions are written out below, bit for bit the
// engine's f16_bits.hpp).  One work-item a block (Q8_0, Q8_K, the dequantizers), one sub-group a block (the scaled Q8_0), with
// the rounding rules of ggml's quantize_row_q8_0 / quantize_row_q8_K_ref and of the CPU's act_quant_q8_1:
//   q8_0          rint(x / d) in D (double where the device has FP64, float elsewhere), clamped to [-128, 127]
//   q8_0_scaled   fp32 scale s = amax / 127, int((x * (1 / s)) +- 0.5) clamped to +-127
//   q8_K          iscale = -127 / max (the SIGNED max), nearest_int = round-half-to-even through the 12582912.0f magic number,
//                 MIN only (no lower clamp), d = 1 / iscale stored as f32, bsums as int16
// Every function that divides says `#pragma clang fp reciprocal(off)` (no `x * (1 / d)` for `x / d`).  Not used here:
// a contraction pragma (it would add a SPIR-V ContractionOff), an event-dependency call.  Each function returns its event;
// the caller checks the sizes (n a multiple of 32 / 256), the 4-byte alignment of the Q8_K blocks, and waits.
#pragma once

#include <sycl/sycl.hpp>
#include "runtime/env_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifndef OWN_M12_XE_OWN_SWITCH
#define OWN_M12_XE_OWN_SWITCH
namespace own::m12_xe {
// ARCHI_M12_XE_OWN (default 1 = the own/ kernels, 0 = the legacy bodies where the build carries them).  Read once.
inline bool own_on() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M12_XE_OWN");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}
}  // namespace own::m12_xe
#endif

namespace own::quantize_act_b70 {

inline constexpr int kQK8_0 = 32;
inline constexpr int kQK_K = 256;
inline constexpr int kQ8KBytes = 292;

namespace detail {

// Round-to-nearest-even f32 -> fp16 bits (the engine's f16_from_f32).
inline uint16_t f16_from_f32(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    int exp = (int) rawexp - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return (uint16_t) (sign | 0x7C00u | (man ? 0x200u : 0u));   // inf, or a quiet/NaN
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);                             // finite overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;                                // underflows to a signed zero
        man |= 0x800000u;                                                     // restore the implicit 1
        const uint32_t sh = (uint32_t) (14 - exp);
        uint32_t h = (man >> sh) & 0x3FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    uint16_t h = (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;                   // the carry may bump the exponent
    return h;
}

// Exact fp16 bits -> f32 (the engine's f32_from_f16): no rounding, subnormals kept.
inline float f32_from_f16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++s; }
            out = sign | ((uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline int nearest_int_dev(float fval) {
    const float val = fval + 12582912.0f;
    int i;
    std::memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}

}  // namespace detail

/// Whether `q`'s device runs FP64 kernels (the double instantiation of quantize_q8_0).
inline bool has_fp64(const sycl::queue& q) { return q.get_device().has(sycl::aspect::fp64); }

// D: double where the device has FP64 (the reference's rounding), float elsewhere
template <typename D>
inline sycl::event quantize_q8_0_t(sycl::queue& queue, const float* x, uint8_t* blocks, int64_t n) {
    return queue.parallel_for(sycl::range<1>((size_t) (n / kQK8_0)), [=](sycl::id<1> id) {
        const int64_t b = (int64_t) id[0];
        const float* xb = x + b * kQK8_0;
        uint8_t* out = blocks + b * 34;                 // { fp16 d ; int8 qs[32] }
        float amax = 0.0f;
        for (int i = 0; i < kQK8_0; ++i) amax = sycl::fmax(amax, sycl::fabs(xb[i]));
        if (amax == 0.0f) {
            const uint16_t zb = detail::f16_from_f32(0.0f);
            out[0] = (uint8_t) (zb & 0xFF);
            out[1] = (uint8_t) (zb >> 8);
            for (int i = 0; i < kQK8_0; ++i) out[2 + i] = 0;
            return;
        }
        const float d32 = amax / 127.0f;
        const uint16_t d16bits = detail::f16_from_f32(d32);
        out[0] = (uint8_t) (d16bits & 0xFF);
        out[1] = (uint8_t) (d16bits >> 8);
        for (int i = 0; i < kQK8_0; ++i) {
            D q = sycl::rint((D) xb[i] / (D) d32);
            if (q > (D) 127) q = (D) 127;
            if (q < (D) -128) q = (D) -128;
            out[2 + i] = (uint8_t) (int8_t) q;
        }
    });
}

/// x (n floats) -> block_q8_0 (34 B per 32: { fp16 d ; int8 qs[32] }); `fp64` picks the double instantiation.
inline sycl::event quantize_q8_0(sycl::queue& q, const float* x, uint8_t* blocks, int64_t n, bool fp64) {
    return fp64 ? quantize_q8_0_t<double>(q, x, blocks, n) : quantize_q8_0_t<float>(q, x, blocks, n);
}
inline sycl::event quantize_q8_0(sycl::queue& q, const float* x, uint8_t* blocks, int64_t n) {
    return quantize_q8_0(q, x, blocks, n, has_fp64(q));
}

/// The same blocks plus the fp32 scale per block (the CPU's rounding rule): one sub-group a block, lane i holds value i.
inline sycl::event quantize_q8_0_scaled(sycl::queue& q, const float* x, uint8_t* blocks, float* scales, int64_t n) {
    const int64_t n_blocks = n / kQK8_0;
    const size_t groups = (size_t) ((n_blocks + 7) / 8);
    return q.parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t b = (int64_t) it.get_group(0) * 8 + (int64_t) sg.get_group_linear_id();
        if (b >= n_blocks) return;   // uniform over the sub-group
        const int lane = (int) sg.get_local_linear_id();
        const float xv = x[b * kQK8_0 + lane];
        uint8_t* out = blocks + b * 34;
        float amax = sycl::fabs(xv);
        for (int o = 16; o > 0; o >>= 1) amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        if (lane == 0) {
            scales[b] = s;
            const uint16_t d16bits = detail::f16_from_f32(s);
            out[0] = (uint8_t) (d16bits & 0xFF);
            out[1] = (uint8_t) (d16bits >> 8);
        }
        const float t = xv * inv;
        const float r = t + (t >= 0.f ? 0.5f : -0.5f);
        int v = (int) r;
        v = v < -127 ? -127 : (v > 127 ? 127 : v);
        out[2 + lane] = (uint8_t) (int8_t) v;
    });
}

/// The inverse: each element becomes `q * d16`.
inline sycl::event dequant_q8_0(sycl::queue& q, const uint8_t* blocks, float* x, int64_t n) {
    return q.parallel_for(sycl::range<1>((size_t) (n / kQK8_0)), [=](sycl::id<1> id) {
        const int64_t b = (int64_t) id[0];
        const uint8_t* blk = blocks + b * 34;
        const float d = detail::f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
        float* out = x + b * kQK8_0;
        for (int i = 0; i < kQK8_0; ++i) out[i] = (float) (int8_t) blk[2 + i] * d;
    });
}

/// x (n floats) -> block_q8_K (292 B per 256: { float d ; int8 qs[256] ; int16 bsums[16] }); `blocks` 4-byte aligned.
inline sycl::event quantize_q8_K(sycl::queue& q, const float* x, uint8_t* blocks, int64_t n) {
    return q.parallel_for(sycl::range<1>((size_t) (n / kQK_K)), [=](sycl::id<1> id) {
        const int64_t b = (int64_t) id[0];
        const float* xb = x + b * kQK_K;
        uint8_t* out = static_cast<uint8_t*>(__builtin_assume_aligned(blocks + b * kQ8KBytes, 4));
        int8_t* qs = (int8_t*) (out + 4);
        uint8_t* bsums = out + 4 + kQK_K;
        float max = 0.0f, amax = 0.0f;
        for (int j = 0; j < kQK_K; ++j) {
            const float ax = sycl::fabs(xb[j]);
            if (ax > amax) {
                amax = ax;
                max = xb[j];
            }
        }
        if (amax == 0.0f) {
            const float zero = 0.0f;
            std::memcpy(out, &zero, 4);
            for (int j = 0; j < kQK_K; ++j) qs[j] = 0;
            for (int j = 0; j < 2 * kQK_K / 16; ++j) bsums[j] = 0;
            return;
        }
        const float iscale = -127.0f / max;          // -127, NOT -128
        for (int j = 0; j < kQK_K; ++j) {
            const int v = detail::nearest_int_dev(iscale * xb[j]);
            qs[j] = (int8_t) sycl::min(127, v);      // MIN only - the source has no lower clamp
        }
        for (int j = 0; j < kQK_K / 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) sum += qs[j * 16 + ii];
            const int16_t s16 = (int16_t) sum;
            std::memcpy(bsums + 2 * j, &s16, 2);
        }
        const float d = 1.0f / iscale;
        std::memcpy(out, &d, 4);
    });
}

/// The inverse: each element becomes `d * qs[j]`.
inline sycl::event dequant_q8_K(sycl::queue& q, const uint8_t* blocks, float* x, int64_t n) {
    return q.parallel_for(sycl::range<1>((size_t) (n / kQK_K)), [=](sycl::id<1> id) {
        const int64_t b = (int64_t) id[0];
        const uint8_t* blk = blocks + b * kQ8KBytes;
        float d;
        std::memcpy(&d, blk, 4);
        const int8_t* qs = (const int8_t*) (blk + 4);
        float* out = x + b * kQK_K;
        for (int i = 0; i < kQK_K; ++i) out[i] = (float) qs[i] * d;
    });
}

}  // namespace own::quantize_act_b70
