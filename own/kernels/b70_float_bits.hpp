// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/b70_float_bits.hpp - the fp16 / bf16 bit conversions and the canon (CPU == GPU) expert arithmetic, pure MIT.
// No engine includes and references.  include/strata/kernels/{f16_bits,bf16_bits,canon_math}.hpp re-export these.
// The bodies are the engine's, bit for bit (IEEE-754 round-to-nearest-even; subnormals kept; a NaN stays a quiet NaN).
// The canon functions each say their own function-scoped contraction-off (_Pragma, spelled by ARCHI_B70_CANON_NO_CONTRACT,
// the same text the engine's canon_math.hpp carried): a * b + c is not fused behind the written fma calls' backs.  There is no
// file-scope pragma.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#else
#include <cmath>
#endif

#define ARCHI_B70_HD

#if defined(__clang__)
#define ARCHI_B70_CANON_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define ARCHI_B70_CANON_NO_CONTRACT
#endif

namespace archi::kernels {

/// Round-to-nearest-even f32 -> fp16, returned as raw bits.
ARCHI_B70_HD inline uint16_t f16_from_f32(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    int exp = (int) rawexp - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    // TWO different things reach here and they must not be conflated: an f32 inf/NaN (raw exponent 255) stays
    // an inf/NaN, and a FINITE value too large for fp16 (1e30) SATURATES TO INF.  The version of this function
    // in quantize_act.cu and shared_expert.cu tests `if (exp >= 31) return sign | 0x7C00 | (man ? 0x200 : 0)`
    // and therefore returns a NaN for every overflowing finite value - which their own fixtures cannot see,
    // because all of their values are O(1).  Round 198's numpy oracle caught it here on the first run (1e30,
    // 65536, 1e45: numpy says inf, the conflated test said NaN).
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

/// Exact fp16 bits -> f32.  No rounding, no exceptions: every one of the 65,536 inputs maps to a value f32
/// represents exactly, including the subnormals (which is why the `ex == 0` case cannot be skipped).
ARCHI_B70_HD inline float f32_from_f16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        // Subnormal or zero.  The value is `man * 2^-24`, so after `s` left shifts the leading 1 reaches bit
        // 10 and the value is `(1 + frac) * 2^(-14-s)`: the f32 exponent field is 113 - s and `frac` is the low
        // ten bits.  Flushing these to zero - which the two private copies of this function in the tree do -
        // maps 0x0001 to 0.0 instead of 2^-24, a 100% relative error on any KL-quant scale that lands here.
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

/// Round-to-nearest-even f32 -> bf16, returned as raw bits in the LOW half of the uint16.
///
/// A NaN is passed through, quieted, as `ggml_compute_fp32_to_bf16` does: the rounding add alone carries out of the
/// mantissa for a NaN (0x7FFFFFFF became 0x8000, -0; 0x7F800001 became 0x7F80, +inf), so a NaN was masked instead of
/// propagated.  The result keeps the sign and the top mantissa bits and sets the quiet bit (64, bit 6 of the bf16);
/// every other input rounds as before (upstream 6dc9fe8).
ARCHI_B70_HD inline uint16_t bf16_from_f32(float f) {
    uint32_t i;
    std::memcpy(&i, &f, 4);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t) (i >> 16);
}

/// bf16 bits -> f32.  Exact, and no rounding: the low 16 bits of an f32 are simply zero.
ARCHI_B70_HD inline float f32_from_bf16(uint16_t h) {
    const uint32_t i = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &i, 4);
    return f;
}


namespace canon {

inline float fma(float a, float b, float c) {
#if defined(SYCL_LANGUAGE_VERSION)
    return sycl::fma(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

inline uint32_t bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}
inline float from_bits(uint32_t u) {
    float v;
    std::memcpy(&v, &u, sizeof v);
    return v;
}

/// 1 / v for a positive normal v whose reciprocal is normal too: a seed from the exponent bits, then three Newton
/// steps (relative error well below one ulp of the result; the same bits everywhere, not always the rounded quotient).
inline float rcp(float v) {
    ARCHI_B70_CANON_NO_CONTRACT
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
    ARCHI_B70_CANON_NO_CONTRACT
    x = x < -80.0f ? -80.0f : x > 80.0f ? 80.0f : x;
    const float kf = (x * 1.44269504f + 12582912.0f) - 12582912.0f;   // round(x / ln2), to nearest even
    float r = fma(-kf, 0.693145752f, x);                                // ln2's high bits: kf * hi is exact
    r = fma(-kf, 1.42860677e-06f, r);                                   // and its low bits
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
inline float silu_mul(float g, float u) {
    ARCHI_B70_CANON_NO_CONTRACT
    return g * rcp(1.0f + exp(-g)) * u;
}

constexpr float kHalfMax = 65504.0f;

/// A q8_1 block's scale for the largest |x| `amax` of its 32 values, kept finite as an fp16 (#606).
inline float q8_scale(float amax) {
    ARCHI_B70_CANON_NO_CONTRACT
    const float d = amax * (1.0f / 127.0f);
    return d > kHalfMax ? kHalfMax : d;
}
/// The inverse of that scale; 0 (every value 0) for an all-zero block and below 1e-30, where rcp's seed and steps
/// would meet subnormals.
inline float q8_inv(float d) { return d >= 1e-30f ? rcp(d) : 0.0f; }
/// One value's int8: rounded half away from zero, held to [-127, 127].
inline int8_t q8_value(float x, float id) {
    ARCHI_B70_CANON_NO_CONTRACT
    const float t = x * id;
    const float r = t + (t < 0.0f ? -0.5f : 0.5f);
    const float c = r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r;
    return (int8_t) (int32_t) c;
}

}  // namespace canon

}  // namespace archi::kernels
