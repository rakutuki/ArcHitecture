// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/fp4_e2m1_common_b70.hpp - Shared FP4 (E2M1) + FP8 (E4M3FN) + UE8M0 quantization/dequantization
// primitives shared by CSA2 FP4 Global KV (890 B/tok = 2.5 * 356 B/entry) and DSpark MXFP4 (Phase DS-3).
//
// Xe2 SYCL contract (Report 03 Pitfall 2, Guide 04 P0-8):
//   * E2M1 has exactly 16 values; on Xe2 SYCL (`[[sycl::reqd_sub_group_size(16)]]`), each lane holds one entry of
//     kE2M1Table[lane_id] in a register and decodes nibbles via `sycl::select_from_group(sg, my_lut, nibble)`
//     -> 0 B SLM, 0 bank conflicts, 1-cycle register shuffle.
//   * compress_kv (512d): 256 B E2M1 + 32 B E4M3FN scale (16ch/group, amax floor 6 * 2^-9) = 288 B/entry.
//   * indexer_k   (128d):  64 B E2M1 +  4 B UE8M0  scale (32ch/group, amax floor 6 * 2^-126) =  68 B/entry.
//   * Total = 356 B/entry; 2.5 entries/tok (L02/L08/L14 2:1 + L20 1:1) = 890 B/tok.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#endif

namespace archi_own::ds4_fp4 {

inline constexpr uint32_t kCompressKvDim = 512u;
inline constexpr uint32_t kCompressKvGroup = 16u;
inline constexpr uint32_t kCompressKvGroups = kCompressKvDim / kCompressKvGroup;  // 32
inline constexpr uint32_t kCompressKvDataBytes = kCompressKvDim / 2u;             // 256
inline constexpr uint32_t kCompressKvScaleBytes = kCompressKvGroups;              // 32
inline constexpr uint32_t kCompressKvEntryBytes = kCompressKvDataBytes + kCompressKvScaleBytes;  // 288

inline constexpr uint32_t kIndexerKDim = 128u;
inline constexpr uint32_t kIndexerKGroup = 32u;
inline constexpr uint32_t kIndexerKGroups = kIndexerKDim / kIndexerKGroup;        // 4
inline constexpr uint32_t kIndexerKDataBytes = kIndexerKDim / 2u;                 // 64
inline constexpr uint32_t kIndexerKScaleBytes = kIndexerKGroups;                  // 4
inline constexpr uint32_t kIndexerKEntryBytes = kIndexerKDataBytes + kIndexerKScaleBytes;  // 68

inline constexpr uint32_t kTotalEntryBytes = kCompressKvEntryBytes + kIndexerKEntryBytes;  // 356
inline constexpr float kE2M1MaxAbs = 6.0f;
inline constexpr float kCompressKvAmaxFloor = 6.0f * (1.0f / 512.0f);  // 6 * 2^-9 (P0-8)
inline constexpr float kIndexerKAmaxFloor = 6.0f * 1.1754943508222875e-38f;  // 6 * 2^-126 (P0-8)

/// Canonical OCP FP4 E2M1 16-entry value table indexed by 4-bit code (bit 3 = sign, bits 2..0 = magnitude index).
inline constexpr float kE2M1Table[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float bit_u32_to_f32(uint32_t u) noexcept {
#if defined(SYCL_LANGUAGE_VERSION)
    return sycl::bit_cast<float>(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

inline uint32_t bit_f32_to_u32(float f) noexcept {
#if defined(SYCL_LANGUAGE_VERSION)
    return sycl::bit_cast<uint32_t>(f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

/// Branchless-friendly FP8 E4M3FN -> FP32 conversion (bias=7, no Inf, 0x7F/0xFF=NaN -> 0.0f guard for scales).
inline float fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t sign = ((uint32_t) (b >> 7)) << 31;
    const uint32_t exp = (uint32_t) ((b >> 3) & 0xFu);
    const uint32_t mant = (uint32_t) (b & 0x7u);
    if (exp == 0u) {
        // Subnormal: (-1)^s * 2^-6 * (mant / 8) = (-1)^s * mant * 2^-9.
        const float mag = (float) mant * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) {
        // E4M3FN NaN sentinel -> return 0.0f safely so a corrupted scale never poisons Softmax.
        return 0.0f;
    }
    const uint32_t f32_exp = exp + (127u - 7u);
    const uint32_t f32_mant = mant << 20;
    return bit_u32_to_f32(sign | (f32_exp << 23) | f32_mant);
}

/// FP32 -> FP8 E4M3FN (round-to-nearest-even, clamped to [-448, +448]).
inline uint8_t f32_to_fp8_e4m3(float x) noexcept {
    const uint32_t u = bit_f32_to_u32(x);
    const uint8_t sign = (uint8_t) ((u >> 24) & 0x80u);
    const float ax = bit_u32_to_f32(u & 0x7FFFFFFFu);
    if (!(ax > 0.0f)) return sign;  // zero or NaN -> signed zero
    if (ax >= 448.0f) return (uint8_t) (sign | 0x7Eu);  // max finite E4M3FN = 448.0

    // Subnormal range: < 2^-6 (= 1/64 = 0.015625), step = 2^-9 (= 1/512).
    if (ax < 0.015625f) {
        // RTNE on scaled value ax * 512 in [0, 8].
        const float scaled = ax * 512.0f;
        const int fl = (int) scaled;
        const float frac = scaled - (float) fl;
        int m = fl;
        if (frac > 0.5f || (frac == 0.5f && (fl & 1))) ++m;
        if (m >= 8) return (uint8_t) (sign | 0x08u);  // promotes to smallest normal 2^-6
        return (uint8_t) (sign | (uint8_t) m);
    }

    // Normal range: 2^-6 <= ax < 448.0.
    const uint32_t au = bit_f32_to_u32(ax);
    int f32_exp = (int) ((au >> 23) & 0xFFu) - 127;
    const uint32_t f32_mant = au & 0x7FFFFFu;
    // Top 3 bits of mantissa (bits 22..20), round bit at bit 19, sticky in bits 18..0.
    uint32_t mant3 = f32_mant >> 20;
    const uint32_t rem = f32_mant & 0xFFFFFu;
    const uint32_t half = 0x80000u;
    if (rem > half || (rem == half && (mant3 & 1u))) {
        ++mant3;
        if (mant3 == 8u) {
            mant3 = 0u;
            ++f32_exp;
        }
    }
    int e4 = f32_exp + 7;
    if (e4 >= 15 && mant3 >= 7u) return (uint8_t) (sign | 0x7Eu);  // clamp to 448.0 (never emit 0x7F NaN)
    if (e4 > 15) return (uint8_t) (sign | 0x7Eu);
    return (uint8_t) (sign | (uint8_t) ((e4 << 3) | (int) mant3));
}

/// UE8M0 (unsigned 8-bit exponent, bias=127) -> FP32 power-of-two scale.
/// e=0 -> 2^-127 (subnormal 0x00400000); e=1..254 -> 2^(e-127); e=255 -> 0.0f guard.
inline float ue8m0_to_f32(uint8_t e) noexcept {
    if (e == 0u) return bit_u32_to_f32(0x00400000u);  // 2^-127
    if (e == 255u) return 0.0f;
    return bit_u32_to_f32(((uint32_t) e) << 23);
}

/// FP32 positive scale -> UE8M0 ceiling power-of-two (smallest 2^(e-127) >= s), clamped to [1, 254] (2^-126..2^127).
inline uint8_t f32_to_ue8m0_ceil(float s) noexcept {
    if (!(s > 0.0f)) return 1u;  // 2^-126 floor (P0-8: amax >= 6*2^-126 -> scale >= 2^-126)
    const uint32_t u = bit_f32_to_u32(s);
    uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 0u) return 1u;  // subnormal -> clamp up to 2^-126
    if (mant != 0u && exp < 254u) ++exp;
    if (exp > 254u) exp = 254u;
    return (uint8_t) exp;
}

/// Quantize one scaled FP32 value into a 4-bit E2M1 nibble using IEEE round-to-nearest-even midpoints:
///   |x| thresholds: 0.25 (even 0), 0.75 (odd 0.5 -> tie to 1.0), 1.25 (even 1.0), 1.75 (odd 1.5 -> tie to 2.0),
///                   2.5 (even 2.0), 3.5 (odd 3.0 -> tie to 4.0), 5.0 (even 4.0).
inline uint8_t f32_to_e2m1_nibble(float v) noexcept {
    const uint32_t u = bit_f32_to_u32(v);
    const uint8_t sgn = (uint8_t) ((u >> 28) & 0x8u);
    const float a = bit_u32_to_f32(u & 0x7FFFFFFFu);
    uint8_t mag = 0u;
    if (a <= 0.25f) mag = 0u;       // 0.0 (tie 0.25 -> even 0)
    else if (a < 0.75f) mag = 1u;   // 0.5 (tie 0.75 -> even 1.0)
    else if (a <= 1.25f) mag = 2u;  // 1.0 (tie 1.25 -> even 1.0)
    else if (a < 1.75f) mag = 3u;   // 1.5 (tie 1.75 -> even 2.0)
    else if (a <= 2.5f) mag = 4u;   // 2.0 (tie 2.5  -> even 2.0)
    else if (a < 3.5f) mag = 5u;    // 3.0 (tie 3.5  -> even 4.0)
    else if (a <= 5.0f) mag = 6u;   // 4.0 (tie 5.0  -> even 4.0)
    else mag = 7u;                  // 6.0
    return (uint8_t) (sgn | mag);
}

#if defined(SYCL_LANGUAGE_VERSION)
/// Per-lane E2M1 LUT value for SIMD16 register-shuffle decode (0 B SLM).
inline float e2m1_lut_lane(uint32_t lane) noexcept {
    return kE2M1Table[lane & 0xFu];
}

/// Xe2 SIMD16 register-shuffle E2M1 decode (0 B SLM, 0 bank conflicts).
/// Every lane in the 16-wide sub-group passes `my_lut = e2m1_lut_lane(sg.get_local_linear_id())`.
inline float e2m1_decode_sg16(sycl::sub_group sg, float my_lut, uint32_t nibble) noexcept {
    return sycl::select_from_group(sg, my_lut, nibble & 0xFu);
}
#endif

/// Quantize a 512d compress_kv vector into SoA buffers: out_data[256] (E2M1) + out_scale[32] (E4M3FN, 16ch groups).
inline void quantize_compress_kv_512(const float* src512, uint8_t* out_data256, uint8_t* out_scale32) noexcept {
    for (uint32_t g = 0; g < kCompressKvGroups; ++g) {
        const float* x = src512 + g * kCompressKvGroup;
        float amax = kCompressKvAmaxFloor;
        for (uint32_t i = 0; i < kCompressKvGroup; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const uint8_t sc_byte = f32_to_fp8_e4m3(amax * (1.0f / kE2M1MaxAbs));
        out_scale32[g] = sc_byte;
        const float sc = fp8_e4m3_to_f32(sc_byte);
        const float inv_sc = sc > 0.0f ? (1.0f / sc) : 0.0f;
        uint8_t* dst = out_data256 + g * (kCompressKvGroup / 2u);
        for (uint32_t i = 0; i < kCompressKvGroup; i += 2u) {
            const uint8_t lo = f32_to_e2m1_nibble(x[i] * inv_sc);
            const uint8_t hi = f32_to_e2m1_nibble(x[i + 1u] * inv_sc);
            dst[i >> 1] = (uint8_t) (lo | (hi << 4));
        }
    }
}

/// Dequantize a 512d compress_kv entry from SoA buffers into dst512.
inline void dequantize_compress_kv_512(const uint8_t* data256, const uint8_t* scale32, float* dst512) noexcept {
    for (uint32_t g = 0; g < kCompressKvGroups; ++g) {
        const float sc = fp8_e4m3_to_f32(scale32[g]);
        const uint8_t* src = data256 + g * (kCompressKvGroup / 2u);
        float* y = dst512 + g * kCompressKvGroup;
        for (uint32_t i = 0; i < kCompressKvGroup; i += 2u) {
            const uint8_t p = src[i >> 1];
            y[i] = kE2M1Table[p & 0xFu] * sc;
            y[i + 1u] = kE2M1Table[p >> 4] * sc;
        }
    }
}

/// Quantize a 128d indexer_k vector into SoA buffers: out_data[64] (E2M1) + out_scale[4] (UE8M0, 32ch groups).
inline void quantize_indexer_k_128(const float* src128, uint8_t* out_data64, uint8_t* out_scale4) noexcept {
    for (uint32_t g = 0; g < kIndexerKGroups; ++g) {
        const float* x = src128 + g * kIndexerKGroup;
        float amax = kIndexerKAmaxFloor;
        for (uint32_t i = 0; i < kIndexerKGroup; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const uint8_t sc_byte = f32_to_ue8m0_ceil(amax * (1.0f / kE2M1MaxAbs));
        out_scale4[g] = sc_byte;
        const float sc = ue8m0_to_f32(sc_byte);
        const float inv_sc = sc > 0.0f ? (1.0f / sc) : 0.0f;
        uint8_t* dst = out_data64 + g * (kIndexerKGroup / 2u);
        for (uint32_t i = 0; i < kIndexerKGroup; i += 2u) {
            const uint8_t lo = f32_to_e2m1_nibble(x[i] * inv_sc);
            const uint8_t hi = f32_to_e2m1_nibble(x[i + 1u] * inv_sc);
            dst[i >> 1] = (uint8_t) (lo | (hi << 4));
        }
    }
}

/// Dequantize a 128d indexer_k entry from SoA buffers into dst128.
inline void dequantize_indexer_k_128(const uint8_t* data64, const uint8_t* scale4, float* dst128) noexcept {
    for (uint32_t g = 0; g < kIndexerKGroups; ++g) {
        const float sc = ue8m0_to_f32(scale4[g]);
        const uint8_t* src = data64 + g * (kIndexerKGroup / 2u);
        float* y = dst128 + g * kIndexerKGroup;
        for (uint32_t i = 0; i < kIndexerKGroup; i += 2u) {
            const uint8_t p = src[i >> 1];
            y[i] = kE2M1Table[p & 0xFu] * sc;
            y[i + 1u] = kE2M1Table[p >> 4] * sc;
        }
    }
}

}  // namespace archi_own::ds4_fp4
