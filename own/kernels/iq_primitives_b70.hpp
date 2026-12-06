// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/iq_primitives_b70.hpp - ArcHitecture Phase 15 Track 1: the i-quant decoders' word and bit helpers, the q8_1
// finite clamp, the SwiGLU clamp, and the canonical arithmetic (fma / rcp / exp / silu_mul / q8_scale / q8_inv / q8_value)
// the expert path takes on every device and on the CPU alike.  Self-contained (SYCL + STL + own/kernels only).
//
// The canonical arithmetic is written out with explicit sycl::fma and bit casts; it contains no clang fp pragma: the
// translation units that include it (src/kernels/xe/iq_kernels.cpp and its siblings, library strata_kernels) are built with
// -fno-fast-math -ffp-contract=off, so `a * b + c` is never contracted behind these functions' backs.  exp()'s rounding of
// x / ln2 uses sycl::rint (round to nearest even) instead of the (x * c + 1.5 * 2^23) - 1.5 * 2^23 trick: for |x * c| below
// 2^22 the two are the same integer-valued float, and rint does not depend on the contraction mode.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#include "kernels/m15_common_b70.hpp"

// IQ4_NL's codebook through the exact bit-select SWAR lookup (same bytes as the byte_perm tree); a compile definition of
// the library, as before.
#ifndef STRATA_XE_IQ4_LUT_SWAR
#define STRATA_XE_IQ4_LUT_SWAR 0
#endif

namespace own::iq_prim {

using own::m15::byte_perm;

// Q2_0's block (2 bits a value, 64 values: ggml-common.h QK2_0 = 64, 18 bytes).  own/kernels/iq_ggml_grids_mit.hpp's block_q2_0 has
// QK2_0 = 32 (10 bytes), which is not the GGUF layout; the Q2_0 code of the headers of this track uses this struct instead.
struct block_q2_0_64 {
    sycl::half d;
    uint8_t qs[64 / 4];
};
static_assert(sizeof(block_q2_0_64) == 18, "Q2_0 block: d + 64 / 4 bytes");

// ---------------------------------------------------------------- words of a block
inline int get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    return (int) ((uint32_t) x16[2 * i32 + 0] | ((uint32_t) x16[2 * i32 + 1] << 16));
}
inline int get_int_b4(const void* x, int i32) { return ((const int*) x)[i32]; }
// Two consecutive ints at a two-byte aligned address (get_int_b2 at i32 and i32 + 1): the aligned words around them,
// joined by shifts, instead of four 16-bit loads each with its own address.
struct U2 { uint32_t x, y; };
inline U2 get_int2_b2(const void* x, int i32) {
    const uintptr_t a = (uintptr_t) ((const uint8_t*) x + (size_t) 4 * i32);
    const uint32_t* w = (const uint32_t*) (a & ~(uintptr_t) 3);
    const uint32_t w0 = w[0], w1 = w[1];
    if ((a & 2) == 0) return {w0, w1};
    const uint32_t w2 = w[2];
    return {(w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16)};
}
inline uint8_t byte_of(uint32_t v, int i) { return (uint8_t) (v >> (8 * i)); }
inline uint16_t half_of(uint32_t v, int i) { return (uint16_t) (v >> (16 * i)); }
// The 7-bit signs with their parity as bit 7 (one byte instead of four copies).
inline uint32_t ksigns_byte(uint8_t v) { return (uint32_t) (v ^ (sycl::popcount((uint32_t) v) & 1) << 7) & 0xFF; }
struct Int2 { int x, y; };

inline Int2 get_int_from_table_16(int q4, const int8_t* table) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(table);
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210 | (((uint32_t) q4 & 0x88888888) >> 1);
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = byte_perm(table32[0], table32[1], (uint32_t) q4 >> shift);
        const uint32_t high = byte_perm(table32[2], table32[3], (uint32_t) q4 >> shift);
        tmp[i] = byte_perm(low, high, sel >> shift);
    }
    return {(int) byte_perm(tmp[0], tmp[1], 0x6420), (int) byte_perm(tmp[0], tmp[1], 0x7531)};
}

// IQ4_NL's 16-entry codebook for four nibbles at once through an exact bit-select tree (MIT; the table and the operations
// are those of Strata's iq4_lut.hpp bit_select).  Each byte of q holds a nibble 0..15.
inline uint32_t iq4_lut4_swar(uint32_t q) {
    constexpr uint32_t table[] = {
        0x81818181u, 0x98989898u, 0xadadadadu, 0xbfbfbfbfu,
        0xcfcfcfcfu, 0xddddddddu, 0xeaeaeaeau, 0xf6f6f6f6u,
        0x01010101u, 0x0d0d0d0du, 0x19191919u, 0x26262626u,
        0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u};
    uint32_t mask[4];
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (q >> i) & 0x01010101u;
        mask[i] = (b << 8) - b;   // a byte of 0/1 -> 0/255 without a carry into its neighbour
    }
    uint32_t a[8], b[4], c[2];
    for (int i = 0; i < 8; ++i) a[i] = sycl::bitselect(table[2 * i], table[2 * i + 1], mask[0]);
    for (int i = 0; i < 4; ++i) b[i] = sycl::bitselect(a[2 * i], a[2 * i + 1], mask[1]);
    for (int i = 0; i < 2; ++i) c[i] = sycl::bitselect(b[2 * i], b[2 * i + 1], mask[2]);
    return sycl::bitselect(c[0], c[1], mask[3]);
}

// IQ4_NL's eight nibbles of q4 through its codebook, {low nibbles, high nibbles}.
inline Int2 get_int_iq4nl(int q4, const int8_t* table) {
#if STRATA_XE_IQ4_LUT_SWAR
    (void) table;
    const uint32_t u = (uint32_t) q4;
    return {(int) iq4_lut4_swar(u & 0x0F0F0F0Fu), (int) iq4_lut4_swar((u >> 4) & 0x0F0F0F0Fu)};
#else
    return get_int_from_table_16(q4, table);
#endif
}
inline Int2 grid_pair(const uint64_t* grid, int index) {
    const uint64_t g = grid[index];
    return {(int) (uint32_t) g, (int) (uint32_t) (g >> 32)};
}
// four sign bits as a 0xFF byte mask each
inline uint32_t sign_mask(uint32_t nib) { return (((nib & 0xF) * 0x00204081u) & 0x01010101u) * 0xFFu; }

// Q2_0's four 2-bit codes of a byte (the lowest first) as four signed bytes code - 1.
inline uint32_t q2_0_bytes(uint32_t b) {
    uint32_t t = (b | (b << 12)) & 0x000F000Fu;
    t = (t | (t << 6)) & 0x03030303u;
    return ((t | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

// IQ1_M's FP16 block scale, its four nibbles spread over the tops of the four scale words.
inline float iq1m_scale(const uint16_t* sc) {
    const uint16_t u16 =
        (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
    return (float) sycl::bit_cast<sycl::half>(u16);
}

// ---------------------------------------------------------------- q8_1 sum and the experts' SwiGLU limit
constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(const float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }

/// gate <= lim, -lim <= up <= lim when lim > 0 (lim == 0: untouched).
inline void swiglu_clamp_val(float& gate, float& up, float lim) {
    if (lim > 0.0f) {
        gate = gate < lim ? gate : lim;
        up = up < -lim ? -lim : (up > lim ? lim : up);
    }
}

// ---------------------------------------------------------------- the canonical arithmetic
// Additions, multiplications and fused multiply-adds are exact IEEE operations on every CPU and GPU; a division, an exp
// and the hardware's reciprocal are not.  So the expert path's SwiGLU and its activations' int8 scale are built from the
// first kind only, with the fused multiply-adds written out.
namespace canon {

inline float fma(float a, float b, float c) { return sycl::fma(a, b, c); }

inline uint32_t bits(float v) { return sycl::bit_cast<uint32_t>(v); }
inline float from_bits(uint32_t u) { return sycl::bit_cast<float>(u); }

/// 1 / v for a positive normal v whose reciprocal is normal too: a seed from the exponent bits, then three Newton steps.
inline float rcp(float v) {
    float r = from_bits(0x7EF311C3u - bits(v));
    for (int i = 0; i < 3; ++i) {
        const float e = fma(-v, r, 1.0f);
        r = fma(r, e, r);
    }
    return r;
}

/// e^x for x in [-80, 80] (clamped): x = k ln2 + r, |r| <= ln2 / 2, a degree-6 polynomial in r, and k added to the
/// exponent bits.  Results stay normal (e^-80 = 1.8e-35).
inline float exp(float x) {
    x = x < -80.0f ? -80.0f : x > 80.0f ? 80.0f : x;
    const float t = x * 1.44269504f;           // one rounded product
    const float kf = sycl::rint(t) + 0.0f;     // round(x / ln2), to nearest even (+ 0.0f: no negative zero)
    float r = fma(-kf, 0.693145752f, x);       // ln2's high bits: kf * hi is exact
    r = fma(-kf, 1.42860677e-06f, r);          // and its low bits
    float p = 1.0f / 720.0f;
    p = fma(p, r, 1.0f / 120.0f);
    p = fma(p, r, 1.0f / 24.0f);
    p = fma(p, r, 1.0f / 6.0f);
    p = fma(p, r, 0.5f);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    return from_bits(bits(p) + (uint32_t) ((int32_t) kf << 23));
}

/// The expert's SwiGLU: g / (1 + e^-g) * u.
inline float silu_mul(float g, float u) { return g * rcp(1.0f + exp(-g)) * u; }

/// A q8_1 block's scale for the largest |x| `amax` of its 32 values, kept finite as an fp16.
inline float q8_scale(float amax) {
    const float d = amax * (1.0f / 127.0f);
    return d > kHalfMax ? kHalfMax : d;
}
/// The inverse of that scale; 0 (every value 0) for an all-zero block and below 1e-30.
inline float q8_inv(float d) { return d >= 1e-30f ? rcp(d) : 0.0f; }
/// One value's int8: rounded half away from zero, held to [-127, 127].
inline int8_t q8_value(float x, float id) {
    const float t = x * id;
    const float r = t + (t < 0.0f ? -0.5f : 0.5f);
    const float c = r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r;
    return (int8_t) (int32_t) c;
}

}  // namespace canon

}  // namespace own::iq_prim
