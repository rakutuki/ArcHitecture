// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cpu/cpu_common_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cpu/cpu_common_b70.hpp - Phase 17 Wave 1 shared host (CPU) foundation.
//
// Host-only: no strata/*, src/*, third_party/*, ggml*.h or <sycl/sycl.hpp> include.  Block layouts and codebook
// grids come from ../iq_ggml_grids_mit.hpp (re-exported into own::cpu below).
// canon:: is written from its numeric spec (rcp seed + Newton steps, exp range reduction + degree-6 Horner); its bit
// identity with the reference canon math is NOT verified by this header and must be checked by a build-and-compare job.
#pragma once

#include <cmath>
#include "../../../runtime/env_b70.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../../../kernels/iq_ggml_grids_mit.hpp"

// a * b + c must not be contracted into one rounding behind these functions' back (clang contracts across statements)
#if defined(__clang__)
#define OWN_CPU_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define OWN_CPU_NO_CONTRACT
#endif

#if !defined(ARCHI_AVXVNNI)
#define ARCHI_AVXVNNI 0
#endif

namespace own::cpu {

// ---- re-export of own::iq_ggml (constants, block layouts, codebooks) ----
using own::iq_ggml::ggml_half;
using own::iq_ggml::ggml_half2;

using own::iq_ggml::QK_K;
using own::iq_ggml::K_SCALE_SIZE;
using own::iq_ggml::QK2_0;
using own::iq_ggml::QK4_0;
using own::iq_ggml::QK4_1;
using own::iq_ggml::QK4_NL;
using own::iq_ggml::QK5_0;
using own::iq_ggml::QK5_1;
using own::iq_ggml::QK8_0;
using own::iq_ggml::QK8_1;
using own::iq_ggml::QK_TQ2_T;
using own::iq_ggml::QK_TQK;
using own::iq_ggml::IQ3S_N_SCALE;
using own::iq_ggml::TQ_STATE_BITS;
using own::iq_ggml::TQ_STATE_MASK;
using own::iq_ggml::IQ1S_DELTA;
using own::iq_ggml::IQ1M_DELTA;
using own::iq_ggml::TQ_LUT_I8_SCALE;

using own::iq_ggml::block_q2_0;
using own::iq_ggml::block_q4_0;
using own::iq_ggml::block_q4_1;
using own::iq_ggml::block_q5_0;
using own::iq_ggml::block_q5_1;
using own::iq_ggml::block_q8_0;
using own::iq_ggml::block_q8_1;
using own::iq_ggml::block_q2_K;
using own::iq_ggml::block_q3_K;
using own::iq_ggml::block_q4_K;
using own::iq_ggml::block_q5_K;
using own::iq_ggml::block_q6_K;
using own::iq_ggml::block_iq2_xxs;
using own::iq_ggml::block_iq2_xs;
using own::iq_ggml::block_iq2_s;
using own::iq_ggml::block_iq3_xxs;
using own::iq_ggml::block_iq3_s;
using own::iq_ggml::block_iq1_s;
using own::iq_ggml::block_iq1_m;
using own::iq_ggml::block_iq4_nl;
using own::iq_ggml::block_iq4_xs;
using own::iq_ggml::block_tq2_t;
using own::iq_ggml::block_tqk6;
using own::iq_ggml::block_tqk7;

using own::iq_ggml::iq2xxs_grid;
using own::iq_ggml::iq2xs_grid;
using own::iq_ggml::iq2s_grid;
using own::iq_ggml::iq3xxs_grid;
using own::iq_ggml::iq3s_grid;
using own::iq_ggml::kvalues_iq4nl;
using own::iq_ggml::iq1s_grid_gpu;
using own::iq_ggml::tq_lut_f16;
using own::iq_ggml::tq_lut_i8;

// ---- Q8_K block (256 values, one float scale, 16 group sums): the layout lives in own::iq_ggml ----
using own::iq_ggml::block_q8_K;

// ---- Q2_0 fixed geometry (one expert blob) ----
// H: hidden, FF: expert FFN width, NE: experts, QK: values per block, QKA: values per scale group (ASSUMPTION: matches
// the 32 scales per gate/up row), BB: bytes per block (2 fp16 scale + 16 code bytes), MAXC: ActQ chunks of a row (H / QKA).
inline constexpr int kH = 2048;
inline constexpr int kFF = 512;
inline constexpr int kNE = 256;
inline constexpr int kQK = 64;
inline constexpr int kQKA = 32;
inline constexpr int kBB = 18;
inline constexpr int kMAXC = kH / kQKA;   // 64 (the original's literal 80 was 2560 / 32)
inline constexpr int kROW_GU = 512;   // gate/up code bytes per row: kH * 2 bits / 8
inline constexpr int kROW_D = 128;    // down code bytes per row:   kFF * 2 bits / 8
inline constexpr int kSC_GU = 32;     // gate/up scales per row:   kH / kQK
inline constexpr int kSC_D = 8;       // down scales per row:      kFF / kQK
inline constexpr std::size_t kBLOB = 884736; // bytes per expert: GU codes 524288 + D codes 262144 + GU scales 65536 + D scales 32768
// Offsets inside one expert blob (ASSUMPTION of this layout; sequential: gate rows then up rows per section)
inline constexpr std::size_t kO_GU_CODES = 0;                                // kFF rows x 2 (gate, up) x kROW_GU
inline constexpr std::size_t kO_D_CODES = kO_GU_CODES + 2 * kFF * kROW_GU;   // kH rows x kROW_D
inline constexpr std::size_t kO_GU_SCALES = kO_D_CODES + kH * kROW_D;        // 2 x kFF x kSC_GU fp16
inline constexpr std::size_t kO_D_SCALES = kO_GU_SCALES + 2 * kFF * kSC_GU * 2; // kH x kSC_D fp16
static_assert(kO_D_SCALES + std::size_t(kH) * kSC_D * 2 == kBLOB, "Q2_0 expert blob layout");
static_assert(kH == 2048 && kFF == 512 && kNE == 256 && kROW_GU == 512 && kROW_D == 128 && kSC_GU == 32 && kSC_D == 8 &&
                  kBLOB == 884736 && kMAXC == 64,
              "Qwen4-35B-A3B expert blob geometry");
// the K-quant / IQ256 rows read n_ff in whole 256-value super-blocks: 512 % 256 == 0 (native_down_rows for Q4_K / IQ4_XS)
static_assert(kFF % 256 == 0 && kH % 256 == 0, "256-value super-blocks");

// ---- IQ2_XS sign helpers ----
using own::iq_ggml::kmask_iq2xs;
using own::iq_ggml::ksigns_iq2xs;

// ksigns_iq2xs: a 7-bit sign index, plus bit 7 = parity of the index, so the 8 sign bits have even parity.
static constexpr std::uint8_t ksigns_iq2xs_val(std::uint32_t i) noexcept {
    const std::uint32_t p = i & 127u;
    std::uint32_t par = 0;
    for (std::uint32_t t = p; t != 0; t >>= 1) par ^= (t & 1u);
    return static_cast<std::uint8_t>(p | (par << 7));
}

// IQ1_S GPU grid word -> eight int8 values {-1,0,+1}.
// Encoding (iq_dequant_b70.hpp dq_iq1_s): lo = packed & 0x0F0F0F0F (bytes 0..3), hi = (packed >> 4) & 0x0F0F0F0F (bytes 4..7).
// So nibbles 0,2,4,6 -> bytes 0,1,2,3 and nibbles 1,3,5,7 -> bytes 4,5,6,7.
static constexpr std::uint64_t iq1s_grid_from_gpu(std::uint32_t packed) noexcept {
    std::uint64_t out = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const int c_lo = static_cast<int>((packed >> (8u * i)) & 0xFu);
        const int c_hi = static_cast<int>((packed >> (8u * i + 4u)) & 0xFu);
        out |= (static_cast<std::uint64_t>(c_lo - 1) & 0xFFu) << (8u * i);
        out |= (static_cast<std::uint64_t>(c_hi - 1) & 0xFFu) << (8u * (i + 4u));
    }
    return out;
}

// ---- fp16 <-> fp32 (exact IEEE-754 binary16; no _cvtsh_ss) ----
static inline float h2f_strict(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t e = (h >> 10) & 0x1Fu;
    const std::uint32_t m = h & 0x3FFu;
    std::uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = sign;
        } else {
            // subnormal half: m * 2^-24, exact in fp32 (a normal value)
            const float v = static_cast<float>(m) * (1.0f / 16777216.0f);
            return sign != 0 ? -v : v;
        }
    } else if (e == 31) {
        out = sign | 0x7F800000u | (m << 13);   // Inf (m == 0) or NaN (payload kept)
    } else {
        out = sign | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof f);
    return f;
}

// fp32 -> fp16, round to nearest even; overflow -> Inf, NaN -> quiet NaN.
static inline std::uint16_t f2h_rtne(float v) noexcept {
    std::uint32_t x;
    std::memcpy(&x, &v, sizeof x);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::uint32_t fexp = (x >> 23) & 0xFFu;
    std::uint32_t mant = x & 0x7FFFFFu;
    if (fexp == 0xFFu) {
        return static_cast<std::uint16_t>(mant != 0 ? (sign | 0x7E00u) : (sign | 0x7C00u));
    }
    const int e = static_cast<int>(fexp) - 112;   // biased half exponent
    if (e >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        // half subnormal or zero: unit 2^-24; below 2^-25 rounds to zero
        if (e < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - e;   // 14 .. 24
        std::uint32_t hm = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1u);
        const std::uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1u) != 0)) hm++;
        return static_cast<std::uint16_t>(sign | hm);
    }
    std::uint32_t hm = mant >> 13;
    const std::uint32_t rem = mant & 0x1FFFu;
    std::uint32_t h = (static_cast<std::uint32_t>(e) << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0)) h++;   // a carry may reach the exponent (even Inf)
    return static_cast<std::uint16_t>(sign | h);
}

// ---- SwiGLU gate/up clamp (same semantics as the GPU side; lim <= 0 disables the clamp) ----
static inline void swiglu_clamp(float& gate, float& up, float lim) noexcept {
    if (lim > 0.0f) {
        gate = gate < lim ? gate : lim;
        up = up < -lim ? -lim : (up > lim ? lim : up);
    }
}

// ---- canon: arithmetic shared by CPU and GPU paths (exact ops only where the bits must match) ----
namespace canon {

static inline float fma(float a, float b, float c) noexcept { return std::fma(a, b, c); }

static inline std::uint32_t bits(float v) noexcept {
    std::uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

static inline float from_bits(std::uint32_t u) noexcept {
    float v;
    std::memcpy(&v, &u, sizeof v);
    return v;
}

// 1 / v for a positive normal v with a normal reciprocal: exponent-bit seed, then three Newton steps.
static inline float rcp(float v) noexcept {
    OWN_CPU_NO_CONTRACT
    float r = from_bits(0x7EF311C3u - bits(v));
    for (int i = 0; i < 3; ++i) {
        const float e = fma(-v, r, 1.0f);
        r = fma(r, e, r);
    }
    return r;
}

// e^x for x clamped to [-80, 80]: x = k ln2 + r with |r| <= ln2/2, degree-6 polynomial in r, k added to the exponent.
static inline float exp(float x) noexcept {
    OWN_CPU_NO_CONTRACT
    x = x < -80.0f ? -80.0f : (x > 80.0f ? 80.0f : x);
    const float kf = (x * 1.44269504f + 12582912.0f) - 12582912.0f;   // round(x / ln2), to nearest even
    float r = fma(-kf, 0.693145752f, x);                                // ln2 high part: kf * hi is exact
    r = fma(-kf, 1.42860677e-06f, r);                                   // ln2 low part
    float p = 1.0f / 720.0f;
    p = fma(p, r, 1.0f / 120.0f);
    p = fma(p, r, 1.0f / 24.0f);
    p = fma(p, r, 1.0f / 6.0f);
    p = fma(p, r, 0.5f);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    const std::uint32_t kbits = static_cast<std::uint32_t>(static_cast<std::int32_t>(kf)) * (1u << 23);
    return from_bits(bits(p) + kbits);
}

// silu(g) * u = g / (1 + e^-g) * u
static inline float silu_mul(float g, float u) noexcept {
    OWN_CPU_NO_CONTRACT
    return g * rcp(1.0f + exp(-g)) * u;
}

inline constexpr float kHalfMax = 65504.0f;

// Q8 block scale for the largest |x| amax: amax / 127, kept finite as an fp16.
static inline float q8_scale(float amax) noexcept {
    OWN_CPU_NO_CONTRACT
    const float d = amax * (1.0f / 127.0f);
    return d > kHalfMax ? kHalfMax : d;
}

// Inverse of the scale; 0 for an all-zero block and below 1e-30 (where rcp would meet subnormals).
static inline float q8_inv(float d) noexcept { return d >= 1e-30f ? rcp(d) : 0.0f; }

// One int8 value: round half away from zero, clamped to [-127, 127].
static inline std::int8_t q8_value(float x, float id) noexcept {
    OWN_CPU_NO_CONTRACT
    const float t = x * id;
    const float r = t + (t < 0.0f ? -0.5f : 0.5f);
    const float c = r > 127.0f ? 127.0f : (r < -127.0f ? -127.0f : r);
    return static_cast<std::int8_t>(static_cast<std::int32_t>(c));
}

}  // namespace canon

static inline float swiglu_host(float gate, float up, float lim) noexcept {
    swiglu_clamp(gate, up, lim);
    return (gate / (1.0f + std::exp(-gate))) * up;
}

// Environment switch: enabled unless the variable is set to exactly "0".
static inline bool env_flag_default_on(const char* name) noexcept {
    const char* v = archi::env::get(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

}  // namespace own::cpu
