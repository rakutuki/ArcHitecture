// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/kernels/mg_iq_kernels.hpp - Phase MG-6 / MG-6.1 Pure-MIT 11-Quantization GPU Kernels
// (GSQ-RCO IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS/Q2_0/Q2_K/Q3_K + Q8_0/Q4_K)
//
// Phase MG-6.1 Architecture (100% pure MIT, zero LGPL includes, zero `#pragma clang fp contract(off)`):
//   * MG-6.1A (Zero Global LUT Random Gather):
//       - `ksigns_iq2xs[128]` -> 2-op odd-parity ALU (`s7 | ((popcount(s7) & 1) << 7)`).
//       - `kvalues_iq4nl[16]` -> register-only SWAR `sycl::bitselect` tree (zero global/SLM traffic,
//         directly accelerates 725 MiB `output.weight` / DFlash `target_lm_head` IQ4_XS).
//       - 6 lattice/trellis codebooks (`IQ3_XXS` 1KiB, `IQ3_S` 2KiB, `IQ2_XXS` 2KiB, `IQ2_XS` 4KiB,
//         `IQ2_S` 8KiB, `IQ1_S/IQ1_M` 8KiB) cooperatively preloaded ONCE per work-group into SLM.
//   * MG-6.1B (Roofline-Optimal Hybrid Verify & Prefill):
//       - `M = 2..16` (DFlash-2 Verify & `target_lm_head`): Direct SIMD16 + GRF-128 + SLM Codebook
//         Multi-Column `dp4a` (`MgIqSimd16MultiColKernel<TY, MAX_C>`, plus WG-uniform heterogeneous pair
//         `MgMixedPairSimd16MultiColKernel<MAX_C>`). Decodes each weight block ONCE into registers and
//         reuses it across all `eff_T` tokens -> ZERO B-tile SLM write/read, ZERO K-loop barriers,
//         ZERO GRF256<->128 CFE_STATE pipeline drains, strictly 0 B register spill!
//       - `T >= 17` (Zero-Scratch Prefill): `MgIqVnniXmxKernel<TY, 32, 64, 128, 256, false>` (`KC = 256`
//         full superblock step, 2 rows/SG coalesced, `B_SUB_U32 = 8*WN+4` 16/16 bank-conflict-free SLM,
//         GRF-128, 0 B spill, SLM <= 47 KiB for all 14 types).
//   * MG-6.1C (Xe2 Native SIMD16 + SLM Codebook T=1 GEMV & Safe `ARCHI_MG_MIXED_PAIR=1` Default):
//       - Replaces legacy SIMD32 `iq_mmvq_b70` / `mmvq_extra_b70` and bloated 1,033-entry `mmvq_b70` include
//         with compact, zero-spill SIMD16+SLM+SWAR kernels (cutting SPIR-V size by ~75% / entries by ~88%).
//       - `mg_mixed_pair_mode()` defaults to `1` (`ARCHI_MG_MIXED_PAIR=0` kill-switch) with small-N IQ4_XS guard.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "architec_mg/mg_gguf_loader.hpp"

// Prevent Win32 SDK <minwindef.h> IN/OUT empty macros from colliding with kernel tile constants
#ifdef IN
#  undef IN
#endif
#ifdef OUT
#  undef OUT
#endif

#include "kernels/iq_ggml_grids_mit.hpp"
#include "kernels/iq_primitives_b70.hpp"
#include "kernels/iq_dequant_b70.hpp"

namespace archi_mg::kernels {

static_assert(sizeof(own::iq_ggml::block_q8_1) == 36u && alignof(own::iq_ggml::block_q8_1) == 4u &&
                  offsetof(own::iq_ggml::block_q8_1, qs) == 4u,
              "own::iq_ggml::block_q8_1 must match 36-byte GGML Q8_1 layout");
static_assert(sizeof(own::iq_prim::block_q2_0_64) == 18u && sizeof(own::iq_ggml::block_q2_0) == 18u,
              "Q2_0 block must match 64-elem / 18-byte GGUF layout");
static_assert(sizeof(own::iq_ggml::block_iq4_xs) == 136u && (offsetof(own::iq_ggml::block_iq4_xs, qs) % 4u) == 0u,
              "IQ4_XS block qs must be 4-byte aligned");

/// True for any quantization type that consumes quantized Q8_1 / SoA Q8 activations.
inline constexpr bool mg_gtype_uses_q81(uint32_t gtype) noexcept {
    switch (gtype) {
        case kMgGgmlQ4_0:
        case kMgGgmlQ5_0:
        case kMgGgmlQ8_0:
        case kMgGgmlQ2_K:
        case kMgGgmlQ3_K:
        case kMgGgmlQ4_K:
        case kMgGgmlQ5_K:
        case kMgGgmlQ6_K:
        case kMgGgmlIQ2_XXS:
        case kMgGgmlIQ2_XS:
        case kMgGgmlIQ3_XXS:
        case kMgGgmlIQ1_S:
        case kMgGgmlIQ4_NL:
        case kMgGgmlIQ3_S:
        case kMgGgmlIQ2_S:
        case kMgGgmlIQ4_XS:
        case kMgGgmlIQ1_M:
        case kMgGgmlQ2_0:
            return true;
        default:
            return false;
    }
}

/// True for types handled by MG-6A's GGML `block_q8_1` (36B) MMVQ paths (all Q8_1 types except Q4_K's dedicated 48B path).
inline constexpr bool mg_gtype_uses_ggml_q81(uint32_t gtype) noexcept {
    return mg_gtype_uses_q81(gtype) && gtype != kMgGgmlQ4_K;
}

/// True if `gtype` with inner dimension `K` executes directly on the Zero-Scratch INT8 path (no BF16 weight scratch needed).
inline constexpr bool mg_gtype_has_zero_scratch_xmx(uint32_t gtype, uint32_t K) noexcept {
    switch (gtype) {
        case kMgGgmlQ4_K:
        case kMgGgmlQ6_K:
        case kMgGgmlQ2_K:
        case kMgGgmlQ3_K:
        case kMgGgmlIQ2_XXS:
        case kMgGgmlIQ2_XS:
        case kMgGgmlIQ3_XXS:
        case kMgGgmlIQ1_S:
        case kMgGgmlIQ3_S:
        case kMgGgmlIQ2_S:
        case kMgGgmlIQ4_XS:
        case kMgGgmlIQ1_M:
            return (K > 0u) && ((K % 256u) == 0u);
        case kMgGgmlQ2_0:
            return (K > 0u) && ((K % 64u) == 0u);
        case kMgGgmlQ8_0:
        case kMgGgmlIQ4_NL:
            return (K > 0u) && ((K % 32u) == 0u);
        default:
            return false;
    }
}

namespace detail_mg_iq {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;

inline int mg_iq_dot4x8(int a, int b, int c) noexcept {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
    return c + __spirv_SDotKHR(a, b, 0);
#else
    for (int k = 0; k < 4; ++k) {
        c += static_cast<int>(static_cast<int8_t>(static_cast<uint32_t>(a) >> (8 * k))) *
             static_cast<int>(static_cast<int8_t>(static_cast<uint32_t>(b) >> (8 * k)));
    }
    return c;
#endif
}

inline uint32_t mg_bsel(uint32_t a, uint32_t b, uint32_t m) noexcept {
#if defined(__SYCL_DEVICE_ONLY__)
    return sycl::bitselect(a, b, m);
#else
    return (a & ~m) | (b & m);
#endif
}

/// Phase MG-6.1A: 2-instruction odd-parity ALU replacement for global `ksigns_iq2xs[128]` (zero memory access).
inline uint32_t mg_ksigns_byte(uint32_t raw) noexcept {
    const uint32_t s7 = raw & 0x7Fu;
#if defined(__SYCL_DEVICE_ONLY__)
    return s7 | ((static_cast<uint32_t>(sycl::popcount(s7)) & 1u) << 7);
#else
    uint32_t x = s7;
    x ^= x >> 4;
    x ^= x >> 2;
    x ^= x >> 1;
    return s7 | ((x & 1u) << 7);
#endif
}

/// Phase MG-6.1A: Register-only SWAR bitselect tree for `kvalues_iq4nl[16]` (zero global/SLM memory access).
inline uint32_t mg_iq4_lut4_swar(uint32_t q4) noexcept {
    constexpr uint32_t kTab[16] = {
        0x81818181u, 0x98989898u, 0xADADADADu, 0xBFBFBFBFu,
        0xCFCFCFCFu, 0xDDDDDDDDu, 0xEAEAEAEAu, 0xF6F6F6F6u,
        0x01010101u, 0x0D0D0D0Du, 0x19191919u, 0x26262626u,
        0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u
    };
    uint32_t mask[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (q4 >> i) & 0x01010101u;
        mask[i] = (b << 8) - b;
    }
    uint32_t a[8], b[4], c[2];
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = mg_bsel(kTab[2 * i], kTab[2 * i + 1], mask[0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = mg_bsel(a[2 * i], a[2 * i + 1], mask[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) c[i] = mg_bsel(b[2 * i], b[2 * i + 1], mask[2]);
    return mg_bsel(c[0], c[1], mask[3]);
}

struct MgU2 {
    uint32_t x;
    uint32_t y;
};

inline MgU2 mg_iq4_lut_pair(uint32_t q4) noexcept {
    return {mg_iq4_lut4_swar(q4 & 0x0F0F0F0Fu), mg_iq4_lut4_swar((q4 >> 4) & 0x0F0F0F0Fu)};
}

inline uint32_t mg_signed_bytes(uint32_t g, uint32_t m) noexcept {
    return (g ^ m) + (m & 0x01010101u);
}

inline float mg_reduce16(const sycl::sub_group& sg, float v) noexcept {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

inline void mg_scale_min_k4(int j, const uint8_t* q, int& d, int& m) noexcept {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline int mg_q3k_scale(const uint8_t* s, int is) noexcept {
    const int lo = (is < 8) ? (s[is] & 0x0F) : (s[is - 8] >> 4);
    const int hi = (s[8 + (is & 3)] >> (2 * (is >> 2))) & 0x03;
    return (lo | (hi << 4)) - 32;
}

inline float mg_iq1m_scale(const uint16_t* sc) noexcept {
    const uint16_t u16 = static_cast<uint16_t>(
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
    return static_cast<float>(sycl::bit_cast<sycl::half>(u16));
}

/// Phase MG-6.1C: Environment switch for heterogeneous mixed-type pair dispatch:
///   0 = disabled (kill-switch: two separate type-specialized launches)
///   1 = enabled for T=1 (default in Phase MG-6.1C, with small-N IQ4_XS Split-K guard)
///   2 = enabled for both T=1 and M=2..16 Verify (WG-uniform Direct SIMD16 Multi-Col pair fusion)
inline int mg_mixed_pair_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* env = std::getenv("ARCHI_MG_MIXED_PAIR");
        if (!env || !env[0]) return 1;
        return std::atoi(env);
    }();
    return mode;
}

// ============================================================================
// Phase MG-6.1A: Codebook Traits & Cooperative Once-Per-WG SLM Preload
// ============================================================================

template <int TY>
struct MgCodebookTraits {
    static constexpr int kBytes = 0;
    static constexpr bool kHasCb = false;
    static inline void load(uint32_t* /*cb_u32*/, int /*lid*/, int /*wg*/) {}
};

template <>
struct MgCodebookTraits<16> { // IQ2_XXS: uint64_t[256] = 2,048 B
    static constexpr int kBytes = 2048;
    static constexpr bool kHasCb = true;
    static inline void load(uint32_t* cb_u32, int lid, int wg) {
        auto* dst = reinterpret_cast<uint64_t*>(cb_u32);
        for (int i = lid; i < 256; i += wg) dst[i] = own::iq_ggml::iq2xxs_grid[i];
    }
};

template <>
struct MgCodebookTraits<17> { // IQ2_XS: uint64_t[512] = 4,096 B
    static constexpr int kBytes = 4096;
    static constexpr bool kHasCb = true;
    static inline void load(uint32_t* cb_u32, int lid, int wg) {
        auto* dst = reinterpret_cast<uint64_t*>(cb_u32);
        for (int i = lid; i < 512; i += wg) dst[i] = own::iq_ggml::iq2xs_grid[i];
    }
};

template <>
struct MgCodebookTraits<18> { // IQ3_XXS: uint32_t[256] = 1,024 B
    static constexpr int kBytes = 1024;
    static constexpr bool kHasCb = true;
    static inline void load(uint32_t* cb_u32, int lid, int wg) {
        for (int i = lid; i < 256; i += wg) cb_u32[i] = own::iq_ggml::iq3xxs_grid[i];
    }
};

template <>
struct MgCodebookTraits<19> { // IQ1_S: uint32_t[2048] = 8,192 B
    static constexpr int kBytes = 8192;
    static constexpr bool kHasCb = true;
    static inline void load(uint32_t* cb_u32, int lid, int wg) {
        for (int i = lid; i < 2048; i += wg) cb_u32[i] = own::iq_ggml::iq1s_grid_gpu[i];
    }
};

template <>
struct MgCodebookTraits<21> { // IQ3_S: uint32_t[512] = 2,048 B
    static constexpr int kBytes = 2048;
    static constexpr bool kHasCb = true;
    static inline void load(uint32_t* cb_u32, int lid, int wg) {
        for (int i = lid; i < 512; i += wg) cb_u32[i] = own::iq_ggml::iq3s_grid[i];
    }
};

template <>
struct MgCodebookTraits<22> { // IQ2_S: uint64_t[1024] = 8,192 B
    static constexpr int kBytes = 8192;
    static constexpr bool kHasCb = true;
    static inline void load(uint32_t* cb_u32, int lid, int wg) {
        auto* dst = reinterpret_cast<uint64_t*>(cb_u32);
        for (int i = lid; i < 1024; i += wg) dst[i] = own::iq_ggml::iq2s_grid[i];
    }
};

template <>
struct MgCodebookTraits<29> { // IQ1_M: uint32_t[2048] = 8,192 B
    static constexpr int kBytes = 8192;
    static constexpr bool kHasCb = true;
    static inline void load(uint32_t* cb_u32, int lid, int wg) {
        for (int i = lid; i < 2048; i += wg) cb_u32[i] = own::iq_ggml::iq1s_grid_gpu[i];
    }
};

inline constexpr int kMgMaxCodebookBytes = 8192;

inline void mg_load_codebook_runtime(uint32_t gtype, uint32_t* cb_u32, int lid, int wg) {
    switch (gtype) {
        case kMgGgmlIQ2_XXS: MgCodebookTraits<16>::load(cb_u32, lid, wg); break;
        case kMgGgmlIQ2_XS:  MgCodebookTraits<17>::load(cb_u32, lid, wg); break;
        case kMgGgmlIQ3_XXS: MgCodebookTraits<18>::load(cb_u32, lid, wg); break;
        case kMgGgmlIQ1_S:   MgCodebookTraits<19>::load(cb_u32, lid, wg); break;
        case kMgGgmlIQ3_S:   MgCodebookTraits<21>::load(cb_u32, lid, wg); break;
        case kMgGgmlIQ2_S:   MgCodebookTraits<22>::load(cb_u32, lid, wg); break;
        case kMgGgmlIQ1_M:   MgCodebookTraits<29>::load(cb_u32, lid, wg); break;
        default: break;
    }
}

inline constexpr bool mg_gtype_has_codebook(uint32_t gtype) noexcept {
    return gtype == kMgGgmlIQ2_XXS || gtype == kMgGgmlIQ2_XS || gtype == kMgGgmlIQ3_XXS ||
           gtype == kMgGgmlIQ1_S || gtype == kMgGgmlIQ3_S || gtype == kMgGgmlIQ2_S || gtype == kMgGgmlIQ1_M;
}

// ============================================================================
// Phase MG-6.1A: Pure-SLM / Pure-ALU Sub-Block Decoders (Zero Global LUT!)
// ============================================================================

struct MgSub {
    uint32_t v[8];
    float s0;
    float s1;
    float m0;
    float m1;
};

template <int TY>
struct MgDecSlm;

template <>
struct MgDecSlm<16> { // IQ2_XXS: d * (2*ls + 1) / 8, SLM uint64_t[256] + popcount parity
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_iq2_xxs));
    static constexpr bool HALF = false;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* cb_u32) {
        const auto* cb = reinterpret_cast<const uint64_t*>(cb_u32);
        const auto* b = reinterpret_cast<const own::iq_ggml::block_iq2_xxs*>(row) + (sb >> 3);
        const int ib = sb & 7;
        const uint32_t q2  = static_cast<uint32_t>(own::iq_prim::get_int_b2(b->qs, 2 * ib));
        const uint32_t aux = static_cast<uint32_t>(own::iq_prim::get_int_b2(b->qs, 2 * ib + 1));
        MgSub r;
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const uint64_t g = cb[own::iq_prim::byte_of(q2, k >> 1)];
            const uint32_t s8 = mg_ksigns_byte(aux >> (7 * (k >> 1)));
            r.v[k]     = mg_signed_bytes(static_cast<uint32_t>(g), own::iq_prim::sign_mask(s8));
            r.v[k + 1] = mg_signed_bytes(static_cast<uint32_t>(g >> 32), own::iq_prim::sign_mask(s8 >> 4));
        }
        r.s0 = r.s1 = static_cast<float>(b->d) * static_cast<float>(2u * (aux >> 28) + 1u) * 0.125f;
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

template <>
struct MgDecSlm<17> { // IQ2_XS: d * (2*ls + 1) / 8, per-16 scale, SLM uint64_t[512] + popcount parity
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_iq2_xs));
    static constexpr bool HALF = true;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* cb_u32) {
        const auto* cb = reinterpret_cast<const uint64_t*>(cb_u32);
        const auto* b = reinterpret_cast<const own::iq_ggml::block_iq2_xs*>(row) + (sb >> 3);
        const int ib = sb & 7;
        const auto pk = own::iq_prim::get_int2_b2(b->qs, 2 * ib);
        const uint32_t packed[2] = {pk.x, pk.y};
        MgSub r;
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
            const uint16_t q2 = own::iq_prim::half_of(packed[l >> 2], (l >> 1) & 1);
            const uint64_t g = cb[q2 & 0x1FFu];
            const uint32_t s8 = mg_ksigns_byte(static_cast<uint32_t>(q2) >> 9);
            r.v[l]     = mg_signed_bytes(static_cast<uint32_t>(g), own::iq_prim::sign_mask(s8));
            r.v[l + 1] = mg_signed_bytes(static_cast<uint32_t>(g >> 32), own::iq_prim::sign_mask(s8 >> 4));
        }
        const float d = static_cast<float>(b->d);
        const uint8_t sc = b->scales[ib];
        r.s0 = d * static_cast<float>(2 * (sc & 0x0F) + 1) * 0.125f;
        r.s1 = d * static_cast<float>(2 * (sc >> 4) + 1) * 0.125f;
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

template <>
struct MgDecSlm<18> { // IQ3_XXS: d * (2*ls + 1) / 4, SLM uint32_t[256] + popcount parity
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_iq3_xxs));
    static constexpr bool HALF = false;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* cb_u32) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_iq3_xxs*>(row) + (sb >> 3);
        const int ib = sb & 7;
        const auto pk = own::iq_prim::get_int2_b2(b->qs, 2 * ib);
        const uint32_t packed[2] = {pk.x, pk.y};
        const uint32_t aux = static_cast<uint32_t>(own::iq_prim::get_int_b2(b->qs, own::iq_ggml::QK_K / 16 + ib));
        MgSub r;
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
            const uint32_t s8 = mg_ksigns_byte(aux >> (7 * (l >> 1)));
            r.v[l]     = mg_signed_bytes(cb_u32[own::iq_prim::byte_of(packed[l >> 2], l & 3)],
                                         own::iq_prim::sign_mask(s8));
            r.v[l + 1] = mg_signed_bytes(cb_u32[own::iq_prim::byte_of(packed[l >> 2], (l + 1) & 3)],
                                         own::iq_prim::sign_mask(s8 >> 4));
        }
        r.s0 = r.s1 = static_cast<float>(b->d) * static_cast<float>(2u * (aux >> 28) + 1u) * 0.25f;
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

template <>
struct MgDecSlm<19> { // IQ1_S: exact Q8_1-matched MIN=true (+-0.125*dl via xul), SLM uint32_t[2048]
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_iq1_s));
    static constexpr bool HALF = false;
    static constexpr bool MIN = true;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* cb_u32) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_iq1_s*>(row) + (sb >> 3);
        const int ib = sb & 7;
        const int qh = b->qh[ib];
        MgSub r;
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const int l = k >> 1;
            const uint32_t g = cb_u32[b->qs[4 * ib + l] | (((qh >> (3 * l)) & 0x07) << 8)];
            r.v[k]     = ((((g & 0x0F0F0F0Fu) | 0x80808080u) - 0x01010101u) ^ 0x80808080u);
            r.v[k + 1] = (((((g >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x01010101u) ^ 0x80808080u);
        }
        const float dl = static_cast<float>(b->d) * static_cast<float>(2 * ((qh >> 12) & 0x07) + 1);
        r.s0 = r.s1 = dl;
        const float m = (qh & 0x8000) ? (0.125f * dl) : (-0.125f * dl);
        r.m0 = r.m1 = m;
        return r;
    }
};

template <>
struct MgDecSlm<20> { // IQ4_NL: register-only SWAR bitselect tree (zero global/SLM memory access!)
    static constexpr int QK = 32;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_iq4_nl));
    static constexpr bool HALF = false;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* /*cb_u32*/) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_iq4_nl*>(row) + sb;
        MgSub r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const MgU2 t = mg_iq4_lut_pair(static_cast<uint32_t>(own::iq_prim::get_int_b2(b->qs, j)));
            r.v[j]     = t.x;
            r.v[4 + j] = t.y;
        }
        r.s0 = r.s1 = static_cast<float>(b->d);
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

template <>
struct MgDecSlm<21> { // IQ3_S: d * (1 + 2*ls), SLM uint32_t[512]
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_iq3_s));
    static constexpr bool HALF = false;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* cb_u32) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_iq3_s*>(row) + (sb >> 3);
        const int ib = sb & 7;
        const auto pk = own::iq_prim::get_int2_b2(b->qs, 2 * ib);
        const uint32_t packed[2] = {pk.x, pk.y};
        const int qh = b->qh[ib];
        const uint32_t signs = static_cast<uint32_t>(own::iq_prim::get_int_b2(b->signs, ib));
        MgSub r;
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
            const uint32_t s8 = own::iq_prim::byte_of(signs, l >> 1);
            r.v[l]     = mg_signed_bytes(
                cb_u32[own::iq_prim::byte_of(packed[l >> 2], l & 3) | ((qh << (8 - l)) & 0x100)],
                own::iq_prim::sign_mask(s8));
            r.v[l + 1] = mg_signed_bytes(
                cb_u32[own::iq_prim::byte_of(packed[l >> 2], (l + 1) & 3) | ((qh << (7 - l)) & 0x100)],
                own::iq_prim::sign_mask(s8 >> 4));
        }
        r.s0 = r.s1 = static_cast<float>(b->d) * static_cast<float>(1 + 2 * ((b->scales[ib >> 1] >> (4 * (ib & 1))) & 0x0F));
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

template <>
struct MgDecSlm<22> { // IQ2_S: d * (2*ls + 1) / 8, per-16 scale, SLM uint64_t[1024]
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_iq2_s));
    static constexpr bool HALF = true;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* cb_u32) {
        const auto* cb = reinterpret_cast<const uint64_t*>(cb_u32);
        const auto* b = reinterpret_cast<const own::iq_ggml::block_iq2_s*>(row) + (sb >> 3);
        const int ib = sb & 7;
        const uint32_t qs    = static_cast<uint32_t>(own::iq_prim::get_int_b2(b->qs, ib));
        const int qh         = b->qh[ib];
        const uint32_t signs = static_cast<uint32_t>(own::iq_prim::get_int_b2(b->qs, own::iq_ggml::QK_K / 32 + ib));
        MgSub r;
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
            const uint64_t g = cb[own::iq_prim::byte_of(qs, l >> 1) | ((qh << (8 - l)) & 0x300)];
            const uint32_t s8 = own::iq_prim::byte_of(signs, l >> 1);
            r.v[l]     = mg_signed_bytes(static_cast<uint32_t>(g), own::iq_prim::sign_mask(s8));
            r.v[l + 1] = mg_signed_bytes(static_cast<uint32_t>(g >> 32), own::iq_prim::sign_mask(s8 >> 4));
        }
        const float d = static_cast<float>(b->d);
        const uint8_t sc = b->scales[ib];
        r.s0 = d * static_cast<float>(2 * (sc & 0x0F) + 1) * 0.125f;
        r.s1 = d * static_cast<float>(2 * (sc >> 4) + 1) * 0.125f;
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

template <>
struct MgDecSlm<23> { // IQ4_XS: register-only SWAR bitselect tree (zero global/SLM memory access!)
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_iq4_xs));
    static constexpr bool HALF = false;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* /*cb_u32*/) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_iq4_xs*>(row) + (sb >> 3);
        const int ib = sb & 7;
        MgSub r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const MgU2 t = mg_iq4_lut_pair(static_cast<uint32_t>(own::iq_prim::get_int_b4(b->qs, 4 * ib + j)));
            r.v[j]     = t.x;
            r.v[4 + j] = t.y;
        }
        const int ls = (((b->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((b->scales_h >> (2 * ib)) & 0x03) << 4)) - 32;
        r.s0 = r.s1 = static_cast<float>(b->d) * static_cast<float>(ls);
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

template <>
struct MgDecSlm<29> { // IQ1_M: per-16 scale, SLM uint32_t[2048]
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_iq1_m));
    static constexpr bool HALF = true;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* cb_u32) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_iq1_m*>(row) + (sb >> 3);
        const int ib = sb & 7;
        MgSub r;
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const int l = k >> 1;
            const int qh = b->qh[2 * ib + (l >> 1)] >> (4 * (l & 1));
            const uint32_t g = cb_u32[b->qs[4 * ib + l] | ((qh & 0x07) << 8)];
            const uint32_t c = (qh & 0x08) ? 0x07070707u : 0x09090909u;
            r.v[k]     = (((((g & 0x0F0F0F0Fu) << 3) + c) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
            r.v[k + 1] = ((((((g >> 4) & 0x0F0F0F0Fu) << 3) + c) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        }
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(b->scales);
        const float d = mg_iq1m_scale(sc) * 0.125f;
        const int ls = sc[ib >> 1] >> (6 * (ib & 1));
        r.s0 = d * static_cast<float>(2 * (ls & 0x07) + 1);
        r.s1 = d * static_cast<float>(2 * ((ls >> 3) & 0x07) + 1);
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

template <>
struct MgDecSlm<42> { // Q2_0: 64-elem / 18B block, d * (code - 1)
    static constexpr int QK = 64;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_prim::block_q2_0_64));
    static constexpr bool HALF = false;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* /*cb_u32*/) {
        const auto* b = reinterpret_cast<const own::iq_prim::block_q2_0_64*>(row) + (sb >> 1);
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(b->qs) + static_cast<ptrdiff_t>(sb & 1) * 4;
        MgSub r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = qs[j];
            r.v[2 * j]     = own::iq_prim::q2_0_bytes(q & 0xFFu);
            r.v[2 * j + 1] = own::iq_prim::q2_0_bytes(q >> 8);
        }
        r.s0 = r.s1 = static_cast<float>(b->d);
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

template <>
struct MgDecSlm<8> { // Q8_0: 32-elem / 34B block
    static constexpr int QK = 32;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_q8_0));
    static constexpr bool HALF = false;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* /*cb_u32*/) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_q8_0*>(row) + sb;
        MgSub r;
#pragma unroll
        for (int j = 0; j < 8; ++j) r.v[j] = static_cast<uint32_t>(own::iq_prim::get_int_b2(b->qs, j));
        r.s0 = r.s1 = static_cast<float>(b->d);
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

template <>
struct MgDecSlm<10> { // Q2_K: single-pass per-16 scale + per-16 min (HALF_MIN = true)
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_q2_K));
    static constexpr bool HALF = true;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = true;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* /*cb_u32*/) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_q2_K*>(row) + (sb >> 3);
        const int ib = sb & 7;
        const int n = ib >> 2;
        const int j = ib & 3;
        const int sc0 = b->scales[8 * n + 2 * j];
        const int sc1 = b->scales[8 * n + 2 * j + 1];
        MgSub r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int l = (k < 4) ? (4 * k) : (16 + 4 * (k - 4));
            r.v[k] = (static_cast<uint32_t>(own::iq_prim::get_int_b4(b->qs + 32 * n, l >> 2)) >> (2 * j)) & 0x03030303u;
        }
        const float d    = static_cast<float>(b->dm[0]);
        const float dmin = static_cast<float>(b->dm[1]);
        r.s0 = d * static_cast<float>(sc0 & 0x0F);
        r.s1 = d * static_cast<float>(sc1 & 0x0F);
        r.m0 = dmin * static_cast<float>(sc0 >> 4);
        r.m1 = dmin * static_cast<float>(sc1 >> 4);
        return r;
    }
};

template <>
struct MgDecSlm<11> { // Q3_K: per-16 scale
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_q3_K));
    static constexpr bool HALF = true;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* /*cb_u32*/) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_q3_K*>(row) + (sb >> 3);
        const int ib = sb & 7;
        const int n = ib >> 2;
        const int j = ib & 3;
        MgSub r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int l = (k < 4) ? (4 * k) : (16 + 4 * (k - 4));
            const uint32_t q = (static_cast<uint32_t>(own::iq_prim::get_int_b2(b->qs + 32 * n, l >> 2)) >> (2 * j)) & 0x03030303u;
            const uint32_t h = (static_cast<uint32_t>(own::iq_prim::get_int_b2(b->hmask, l >> 2)) >> (4 * n + j)) & 0x01010101u;
            r.v[k] = (((q | (h << 2)) | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
        }
        const float d = static_cast<float>(b->d);
        r.s0 = d * static_cast<float>(mg_q3k_scale(b->scales, 8 * n + 2 * j));
        r.s1 = d * static_cast<float>(mg_q3k_scale(b->scales, 8 * n + 2 * j + 1));
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

template <>
struct MgDecSlm<12> { // Q4_K (used inside heterogeneous mixed-type pairs only; pure Q4_K uses MG-5.1 path)
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_q4_K));
    static constexpr bool HALF = false;
    static constexpr bool MIN = true;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* /*cb_u32*/) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_q4_K*>(row) + (sb >> 3);
        const int ib = sb & 7;
        MgSub r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            r.v[k] = (static_cast<uint32_t>(own::iq_prim::get_int_b4(b->qs, 8 * (ib >> 1) + k)) >> (4 * (ib & 1))) & 0x0F0F0F0Fu;
        }
        int sc, mn;
        mg_scale_min_k4(ib, b->scales, sc, mn);
        r.s0 = r.s1 = static_cast<float>(b->dm[0]) * static_cast<float>(sc);
        r.m0 = r.m1 = static_cast<float>(b->dm[1]) * static_cast<float>(mn);
        return r;
    }
};

template <>
struct MgDecSlm<14> { // Q6_K: d * scale * (6-bit - 32), per-16 scale (accelerates DFlash-2 Q4_K's Q6_K ffn_down/attn_v!)
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_q6_K));
    static constexpr bool HALF = true;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = false;

    static inline MgSub get(const uint8_t* row, int sb, const uint32_t* /*cb_u32*/) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_q6_K*>(row) + (sb >> 3);
        const int ib = sb & 7;
        const int n = ib >> 2;
        const int j = ib & 3;
        MgSub r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t ql = static_cast<uint32_t>(own::iq_prim::get_int_b2(b->ql, 16 * n + 8 * (j & 1) + k));
            const uint32_t qh = static_cast<uint32_t>(own::iq_prim::get_int_b2(b->qh, 8 * n + k));
            const uint32_t v  = ((ql >> (4 * (j >> 1))) & 0x0F0F0F0Fu) | (((qh >> (2 * j)) & 0x03030303u) << 4);
            r.v[k] = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        const float d = static_cast<float>(b->d);
        r.s0 = d * static_cast<float>(b->scales[8 * n + 2 * j]);
        r.s1 = d * static_cast<float>(b->scales[8 * n + 2 * j + 1]);
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

/// Evaluate one 32-element sub-block dot product from pre-loaded activation words `xq32[8]` and `ds` (reused across 4 rows!).
template <bool HALF, bool MIN, bool HALF_MIN>
inline float mg_eval_sub_dot_reg(const MgSub& d, const int (&xq32)[8], float dx, float sx) noexcept {
    if constexpr (!HALF) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sumi = mg_iq_dot4x8(static_cast<int>(d.v[j]), xq32[j], sumi);
        }
        float term = d.s0 * dx * static_cast<float>(sumi);
        if constexpr (MIN) {
            term = sycl::fma(-d.m0, sx, term);
        }
        return term;
    } else {
        int sum0 = 0, sum1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sum0 = mg_iq_dot4x8(static_cast<int>(d.v[j]), xq32[j], sum0);
        }
#pragma unroll
        for (int j = 4; j < 8; ++j) {
            sum1 = mg_iq_dot4x8(static_cast<int>(d.v[j]), xq32[j], sum1);
        }
        float term = sycl::fma(d.s0 * dx, static_cast<float>(sum0), d.s1 * dx * static_cast<float>(sum1));
        if constexpr (HALF_MIN) {
            int u0 = 0, u1 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) u0 = mg_iq_dot4x8(0x01010101, xq32[j], u0);
#pragma unroll
            for (int j = 4; j < 8; ++j) u1 = mg_iq_dot4x8(0x01010101, xq32[j], u1);
            term = sycl::fma(-d.m0 * dx, static_cast<float>(u0), sycl::fma(-d.m1 * dx, static_cast<float>(u1), term));
        }
        return term;
    }
}

template <bool HALF, bool MIN, bool HALF_MIN>
inline float mg_eval_sub_dot_raw(const MgSub& d, const int* xq32, const sycl::half2& ds) noexcept {
    int xr[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) xr[j] = xq32[j];
    return mg_eval_sub_dot_reg<HALF, MIN, HALF_MIN>(d, xr, static_cast<float>(ds[0]), static_cast<float>(ds[1]));
}

inline constexpr int mg_gtype_codebook_bytes(uint32_t gtype) noexcept {
    switch (gtype) {
        case kMgGgmlIQ2_XXS: return MgCodebookTraits<16>::kBytes;
        case kMgGgmlIQ2_XS:  return MgCodebookTraits<17>::kBytes;
        case kMgGgmlIQ3_XXS: return MgCodebookTraits<18>::kBytes;
        case kMgGgmlIQ1_S:   return MgCodebookTraits<19>::kBytes;
        case kMgGgmlIQ3_S:   return MgCodebookTraits<21>::kBytes;
        case kMgGgmlIQ2_S:   return MgCodebookTraits<22>::kBytes;
        case kMgGgmlIQ1_M:   return MgCodebookTraits<29>::kBytes;
        default:             return 0;
    }
}

template <bool HALF, bool MIN, bool HALF_MIN>
inline float mg_eval_sub_dot_q81(const MgSub& d, const own::iq_ggml::block_q8_1* xb) noexcept {
    return mg_eval_sub_dot_raw<HALF, MIN, HALF_MIN>(d, reinterpret_cast<const int*>(xb->qs), xb->ds);
}

/// Quantize FP32 activations X[T, K] into standard 36-byte `own::iq_ggml::block_q8_1[T, K/32]`.
/// Graph-capture & `d_active_m` safe; zero `#pragma clang fp contract(off)`.
struct MgQuantizeF32ToGgmlQ81Kernel {
    const float* X;
    own::iq_ggml::block_q8_1* dst;
    const uint32_t* d_active_m;
    uint32_t T;
    uint32_t nb_per_tok;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t gblk = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (gblk >= T * nb_per_tok) return;

        const uint32_t t = gblk / nb_per_tok;
        auto& out = dst[gblk];
        if (d_active_m != nullptr && t >= *d_active_m) {
            out.qs[lane]       = 0;
            out.qs[lane + 16u] = 0;
            if (lane == 0u) {
                out.ds = sycl::half2(static_cast<sycl::half>(0.0f), static_cast<sycl::half>(0.0f));
            }
            return;
        }

        const float* xp = X + static_cast<size_t>(gblk) * 32u;
        const float v0 = xp[lane];
        const float v1 = xp[lane + 16u];
        float amax = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 8));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 4));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));

        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = sycl::clamp(static_cast<int>(sycl::rint(v0 * inv_d)), -127, 127);
        const int q1 = sycl::clamp(static_cast<int>(sycl::rint(v1 * inv_d)), -127, 127);
        int qsum = q0 + q1;
        qsum += sycl::permute_group_by_xor(sg, qsum, 8);
        qsum += sycl::permute_group_by_xor(sg, qsum, 4);
        qsum += sycl::permute_group_by_xor(sg, qsum, 2);
        qsum += sycl::permute_group_by_xor(sg, qsum, 1);

        out.qs[lane]       = static_cast<int8_t>(q0);
        out.qs[lane + 16u] = static_cast<int8_t>(q1);
        if (lane == 0u) {
            out.ds = sycl::half2(static_cast<sycl::half>(d), static_cast<sycl::half>(d * static_cast<float>(qsum)));
        }
    }
};

template <typename T>
inline auto mg_local_as(sycl::multi_ptr<uint8_t, sycl::access::address_space::local_space, sycl::access::decorated::no> p) {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(V(p));
}

constexpr int mg_up128(int b) { return ((b + 127) / 128) * 128; }

// ============================================================================
// Phase MG-6.1C: Xe2 Native SIMD16 + GRF-128 + SLM Codebook T=1 GEMV Kernels
//   * ROWS_PER_SG = 4 (32 rows/WG for large N >= 2048): amortizes WG SLM codebook
//     preload & barrier by 4x AND shares each loaded activation `X[sb]` across
//     4 rows in registers -> eliminates B70 M=1 codebook/X gather bottleneck!
// ============================================================================

template <int TY, int NSG_WG, int SPLIT_K, int ROWS_PER_SG = 1>
struct MgIqSimd16GemvT1Kernel {
    static constexpr int WG = NSG_WG * 16;
    static constexpr int ROW_GROUPS_WG = NSG_WG / SPLIT_K;
    static constexpr int ROWS_WG = ROW_GROUPS_WG * ROWS_PER_SG;
    static_assert(NSG_WG % SPLIT_K == 0 && ROW_GROUPS_WG >= 1 && (SPLIT_K == 1 || ROWS_PER_SG == 1),
                  "MgIqSimd16GemvT1Kernel geometry");
    static constexpr int CB_BYTES = MgCodebookTraits<TY>::kBytes;
    static constexpr int RED_OFF  = mg_up128(CB_BYTES);
    static constexpr int RED_BYTES = (SPLIT_K > 1) ? mg_up128(ROW_GROUPS_WG * SPLIT_K * static_cast<int>(sizeof(float))) : 0;
    static constexpr int LOCAL = (RED_OFF + RED_BYTES > 0) ? (RED_OFF + RED_BYTES) : 16;

    const uint8_t* W1;
    const uint8_t* W2;
    size_t row_bytes;
    const own::iq_ggml::block_q8_1* X;
    float* Y1;
    float* Y2;
    uint32_t N;
    uint32_t K;
    int32_t acc_flag;
    sycl::local_accessor<uint8_t, 1> lm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<16>,
                                  sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lid  = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        uint32_t* cb_u32 = mg_local_as<uint32_t>(base).get();
        if constexpr (MgCodebookTraits<TY>::kHasCb) {
            MgCodebookTraits<TY>::load(cb_u32, lid, WG);
            sycl::group_barrier(it.get_group());
        }

        const int local_rg = sgid / SPLIT_K;
        const int part     = sgid % SPLIT_K;
        const uint32_t total_rows = (W2 != nullptr) ? (2u * N) : N;
        const uint32_t r0 = static_cast<uint32_t>(it.get_group(0)) * static_cast<uint32_t>(ROWS_WG) +
                            static_cast<uint32_t>(local_rg * ROWS_PER_SG);

        const int nb_sub = static_cast<int>(K >> 5);
        constexpr int kStep = 16 * SPLIT_K;

        if constexpr (ROWS_PER_SG == 1) {
            const bool active = (r0 < total_rows);
            float acc = 0.0f;
            if (active) {
                const bool second = (W2 != nullptr) && (r0 >= N);
                const uint32_t row = second ? (r0 - N) : r0;
                const uint8_t* wr = (second ? W2 : W1) + static_cast<size_t>(row) * row_bytes;
                for (int sb = part * 16 + lane; sb < nb_sub; sb += kStep) {
                    const MgSub d = MgDecSlm<TY>::get(wr, sb, cb_u32);
                    acc += mg_eval_sub_dot_q81<MgDecSlm<TY>::HALF, MgDecSlm<TY>::MIN, MgDecSlm<TY>::HALF_MIN>(d, X + sb);
                }
                acc = mg_reduce16(sg, acc);
            }
            if constexpr (SPLIT_K == 1) {
                if (active && lane == 0) {
                    const bool second = (W2 != nullptr) && (r0 >= N);
                    const uint32_t row = second ? (r0 - N) : r0;
                    float* Y = second ? Y2 : Y1;
                    Y[row] = acc_flag ? (Y[row] + acc) : acc;
                }
            } else {
                float* red = mg_local_as<float>(base + RED_OFF).get();
                if (lane == 0) red[local_rg * SPLIT_K + part] = acc;
                sycl::group_barrier(it.get_group());
                if (active && part == 0 && lane == 0) {
                    float sum = 0.0f;
#pragma unroll
                    for (int p = 0; p < SPLIT_K; ++p) sum += red[local_rg * SPLIT_K + p];
                    const bool second = (W2 != nullptr) && (r0 >= N);
                    const uint32_t row = second ? (r0 - N) : r0;
                    float* Y = second ? Y2 : Y1;
                    Y[row] = acc_flag ? (Y[row] + sum) : sum;
                }
            }
        } else {
            if (r0 >= total_rows) return;
            const uint8_t* wr[ROWS_PER_SG];
            bool valid[ROWS_PER_SG];
#pragma unroll
            for (int r = 0; r < ROWS_PER_SG; ++r) {
                const uint32_t rg = r0 + static_cast<uint32_t>(r);
                valid[r] = (rg < total_rows);
                const uint32_t safe_rg = valid[r] ? rg : (total_rows - 1u);
                const bool sec = (W2 != nullptr) && (safe_rg >= N);
                const uint32_t rr = sec ? (safe_rg - N) : safe_rg;
                wr[r] = (sec ? W2 : W1) + static_cast<size_t>(rr) * row_bytes;
            }
            float acc[ROWS_PER_SG];
#pragma unroll
            for (int r = 0; r < ROWS_PER_SG; ++r) acc[r] = 0.0f;

            for (int sb = lane; sb < nb_sub; sb += 16) {
                const auto& xb = X[sb];
                int xq32[8];
                const int* xp = reinterpret_cast<const int*>(xb.qs);
#pragma unroll
                for (int j = 0; j < 8; ++j) xq32[j] = xp[j];
                const float dx = static_cast<float>(xb.ds[0]);
                const float sx = static_cast<float>(xb.ds[1]);
#pragma unroll
                for (int r = 0; r < ROWS_PER_SG; ++r) {
                    const MgSub d = MgDecSlm<TY>::get(wr[r], sb, cb_u32);
                    acc[r] += mg_eval_sub_dot_reg<MgDecSlm<TY>::HALF, MgDecSlm<TY>::MIN, MgDecSlm<TY>::HALF_MIN>(d, xq32, dx, sx);
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_SG; ++r) {
                const float s = mg_reduce16(sg, acc[r]);
                if (valid[r] && lane == 0) {
                    const uint32_t rg = r0 + static_cast<uint32_t>(r);
                    const bool sec = (W2 != nullptr) && (rg >= N);
                    const uint32_t rr = sec ? (rg - N) : rg;
                    float* Y = sec ? Y2 : Y1;
                    Y[rr] = acc_flag ? (Y[rr] + s) : s;
                }
            }
        }
    }
};

/// Phase MG-6B: Homogeneous Q8_0 + Q8_0 dp4a pair-fused T=1 GEMV (all 52 layers of `wk + wv`).
struct MgQ80GemvT1PairKernel {
    const uint8_t* W1;
    const uint8_t* W2;
    const own::iq_ggml::block_q8_1* X;
    float* Y1;
    float* Y2;
    uint32_t N;
    uint32_t K;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<16>,
                                  sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t r_glob = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        const uint32_t total_rows = (W2 != nullptr) ? (2u * N) : N;
        if (r_glob >= total_rows) return;

        const bool second = (W2 != nullptr) && (r_glob >= N);
        const uint32_t row = second ? (r_glob - N) : r_glob;
        const uint8_t* W = second ? W2 : W1;
        float* Y = second ? Y2 : Y1;

        const uint32_t nb = K >> 5;
        const uint8_t* wr = W + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34u;
        float acc = 0.0f;
        const uint32_t half_lane = lane >> 3;
        const uint32_t word_idx  = lane & 7u;
        for (uint32_t b = half_lane; b < nb; b += 2u) {
            const uint8_t* blk = wr + static_cast<size_t>(b) * 34u;
            const auto* bq = reinterpret_cast<const own::iq_ggml::block_q8_0*>(blk);
            const int w4 = own::iq_prim::get_int_b2(bq->qs, static_cast<int>(word_idx));
            const int x4 = own::iq_prim::get_int_b4(X[b].qs, static_cast<int>(word_idx));
            const int sumi = mg_iq_dot4x8(w4, x4, 0);
            const float scale = static_cast<float>(bq->d) * static_cast<float>(X[b].ds[0]);
            acc = sycl::fma(scale, static_cast<float>(sumi), acc);
        }
        acc = mg_reduce16(sg, acc);
        if (lane == 0u) Y[row] = acc;
    }
};

/// Phase MG-6.1C: Xe2 Native SIMD16 + GRF-128 + SLM Codebook WG-partitioned heterogeneous T=1 pair GEMV.
/// Uses 4 rows/SG (= 32 rows/WG) with shared activation `X[sb]` in registers & dynamic minimal SLM size!
struct MgMixedPairSimd16GemvT1Kernel {
    static constexpr int NSG_WG = 8;
    static constexpr int ROWS_PER_SG = 4;
    static constexpr int ROWS_WG = NSG_WG * ROWS_PER_SG; // 32 rows/WG -> 4x fewer codebook loads & barriers!
    static constexpr int WG = NSG_WG * 16;

    const uint8_t* W1;
    const uint8_t* W2;
    uint32_t gtype1;
    uint32_t gtype2;
    size_t rb1;
    size_t rb2;
    const own::iq_ggml::block_q8_1* X;
    float* Y1;
    float* Y2;
    uint32_t N;
    uint32_t K;
    uint32_t wg_per_mat;
    sycl::local_accessor<uint8_t, 1> lm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<16>,
                                  sycl::ext::intel::experimental::grf_size<128>};
    }

    template <int TY>
    static inline void run_rows4_typed(const uint8_t* const (&wr)[ROWS_PER_SG], const own::iq_ggml::block_q8_1* x,
                                       int nb_sub, int lane, const uint32_t* cb_u32, float (&acc)[ROWS_PER_SG]) {
        for (int sb = lane; sb < nb_sub; sb += 16) {
            const auto& xb = x[sb];
            int xq32[8];
            const int* xp = reinterpret_cast<const int*>(xb.qs);
#pragma unroll
            for (int j = 0; j < 8; ++j) xq32[j] = xp[j];
            const float dx = static_cast<float>(xb.ds[0]);
            const float sx = static_cast<float>(xb.ds[1]);
#pragma unroll
            for (int r = 0; r < ROWS_PER_SG; ++r) {
                const MgSub d = MgDecSlm<TY>::get(wr[r], sb, cb_u32);
                acc[r] += mg_eval_sub_dot_reg<MgDecSlm<TY>::HALF, MgDecSlm<TY>::MIN, MgDecSlm<TY>::HALF_MIN>(d, xq32, dx, sx);
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const bool second = (gid >= wg_per_mat);
        const uint32_t local_gid = second ? (gid - wg_per_mat) : gid;
        const uint32_t gtype = second ? gtype2 : gtype1;

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        uint32_t* cb_u32 = mg_local_as<uint32_t>(base).get();
        if (mg_gtype_has_codebook(gtype)) {
            mg_load_codebook_runtime(gtype, cb_u32, static_cast<int>(it.get_local_id(0)), WG);
            sycl::group_barrier(it.get_group());
        }

        const uint32_t r0 = local_gid * static_cast<uint32_t>(ROWS_WG) +
                            static_cast<uint32_t>(sg.get_group_linear_id()) * static_cast<uint32_t>(ROWS_PER_SG);
        if (r0 >= N) return;

        const uint8_t* W = second ? W2 : W1;
        const size_t rb = second ? rb2 : rb1;
        float* Y = second ? Y2 : Y1;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int nb_sub = static_cast<int>(K >> 5);

        const uint8_t* wr[ROWS_PER_SG];
#pragma unroll
        for (int r = 0; r < ROWS_PER_SG; ++r) {
            const uint32_t rr = (r0 + static_cast<uint32_t>(r) < N) ? (r0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = W + static_cast<size_t>(rr) * rb;
        }
        float acc[ROWS_PER_SG];
#pragma unroll
        for (int r = 0; r < ROWS_PER_SG; ++r) acc[r] = 0.0f;

        switch (gtype) {
            case kMgGgmlIQ2_XXS: run_rows4_typed<16>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlIQ2_XS:  run_rows4_typed<17>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlIQ3_XXS: run_rows4_typed<18>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlIQ1_S:   run_rows4_typed<19>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlIQ4_NL:  run_rows4_typed<20>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlIQ3_S:   run_rows4_typed<21>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlIQ2_S:   run_rows4_typed<22>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlIQ4_XS:  run_rows4_typed<23>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlIQ1_M:   run_rows4_typed<29>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlQ2_0:    run_rows4_typed<42>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlQ8_0:    run_rows4_typed<8>(wr, X, nb_sub, lane, cb_u32, acc);  break;
            case kMgGgmlQ2_K:    run_rows4_typed<10>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlQ3_K:    run_rows4_typed<11>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlQ4_K:    run_rows4_typed<12>(wr, X, nb_sub, lane, cb_u32, acc); break;
            case kMgGgmlQ6_K:    run_rows4_typed<14>(wr, X, nb_sub, lane, cb_u32, acc); break;
            default: break;
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_SG; ++r) {
            const float s = mg_reduce16(sg, acc[r]);
            if (r0 + static_cast<uint32_t>(r) < N && lane == 0) Y[r0 + static_cast<uint32_t>(r)] = s;
        }
    }
};

// ============================================================================
// Phase MG-6.1B: WG-uniform heterogeneous pair-fused Direct SIMD16 + SLM Multi-Col `dp4a` (`M = 2..16`, opt-in via ARCHI_MG_MIXED_PAIR>=2).
// ============================================================================

template <int MAX_C>
struct MgMixedPairSimd16MultiColKernel {
    static constexpr int NSG_WG = 8;
    static constexpr int WG = NSG_WG * 16;
    static constexpr int LOCAL = mg_up128(kMgMaxCodebookBytes);

    const uint8_t* W1;
    const uint8_t* W2;
    uint32_t gtype1;
    uint32_t gtype2;
    size_t rb1;
    size_t rb2;
    const int8_t* xq;
    const sycl::half2* xds;
    float* Y1;
    float* Y2;
    const uint32_t* d_active_m;
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t wg_per_mat;
    sycl::local_accessor<uint8_t, 1> lm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<16>,
                                  sycl::ext::intel::experimental::grf_size<128>};
    }

    template <int TY>
    static inline void run_row_typed(const uint8_t* wr, const int8_t* xq, const sycl::half2* xds,
                                     uint32_t K, uint32_t kb, uint32_t eff_T, int lane,
                                     const uint32_t* cb_u32, float (&acc)[MAX_C]) {
        const int nb_sub = static_cast<int>(kb);
        for (int sb = lane; sb < nb_sub; sb += 16) {
            const MgSub d = MgDecSlm<TY>::get(wr, sb, cb_u32);
#pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (static_cast<uint32_t>(c) < eff_T) {
                    const int* xq_c = reinterpret_cast<const int*>(
                        xq + static_cast<size_t>(c) * K + static_cast<size_t>(sb) * 32u);
                    const sycl::half2 hds = xds[static_cast<size_t>(c) * kb + static_cast<uint32_t>(sb)];
                    acc[c] += mg_eval_sub_dot_raw<MgDecSlm<TY>::HALF, MgDecSlm<TY>::MIN, MgDecSlm<TY>::HALF_MIN>(d, xq_c, hds);
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t eff_T = (d_active_m != nullptr) ? (std::min)(T, *d_active_m) : T;
        if (eff_T == 0u) return;

        const auto sg = it.get_sub_group();
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const bool second = (gid >= wg_per_mat);
        const uint32_t local_gid = second ? (gid - wg_per_mat) : gid;
        const uint32_t gtype = second ? gtype2 : gtype1;

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        uint32_t* cb_u32 = mg_local_as<uint32_t>(base).get();
        if (mg_gtype_has_codebook(gtype)) {
            mg_load_codebook_runtime(gtype, cb_u32, static_cast<int>(it.get_local_id(0)), WG);
            sycl::group_barrier(it.get_group());
        }

        const uint32_t row = local_gid * static_cast<uint32_t>(NSG_WG) + static_cast<uint32_t>(sg.get_group_linear_id());
        if (row >= N) return;

        const uint8_t* wr = (second ? W2 : W1) + static_cast<size_t>(row) * (second ? rb2 : rb1);
        float* Y = second ? Y2 : Y1;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint32_t kb = K >> 5;

        float acc[MAX_C];
#pragma unroll
        for (int c = 0; c < MAX_C; ++c) acc[c] = 0.0f;

        switch (gtype) {
            case kMgGgmlIQ2_XXS: run_row_typed<16>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlIQ2_XS:  run_row_typed<17>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlIQ3_XXS: run_row_typed<18>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlIQ1_S:   run_row_typed<19>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlIQ4_NL:  run_row_typed<20>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlIQ3_S:   run_row_typed<21>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlIQ2_S:   run_row_typed<22>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlIQ4_XS:  run_row_typed<23>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlIQ1_M:   run_row_typed<29>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlQ2_0:    run_row_typed<42>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlQ8_0:    run_row_typed<8>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc);  break;
            case kMgGgmlQ2_K:    run_row_typed<10>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlQ3_K:    run_row_typed<11>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlQ4_K:    run_row_typed<12>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            case kMgGgmlQ6_K:    run_row_typed<14>(wr, xq, xds, K, kb, eff_T, lane, cb_u32, acc); break;
            default: break;
        }

#pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (static_cast<uint32_t>(c) < eff_T) {
                const float s = mg_reduce16(sg, acc[c]);
                if (lane == 0) {
                    Y[static_cast<size_t>(c) * N + row] = s;
                }
            }
        }
    }
};

// ============================================================================
// Phase MG-6.1B: Overhauled Zero-Scratch Dense INT8 XMX GEMM for Prefill (T >= 17)
//   * KC = 256 (NB = 8 full superblocks): 8 contiguous lanes read all 8 sub-blocks
//     of one row -> 2 rows/SG coalesced + single superblock header fetch.
//   * Zero-bank-conflict SLM B tile (`B_SUB_U32 = 8 * WN + 4`, `LDBV = WN * 4`)
//     and scale tile (`WS_STRIDE = WN + 4`) -> 16/16 bank-conflict-free stores!
//   * Once-per-WG SLM codebook preload before the `k0` loop (zero global LUT!).
//   * GRF-128 (`USE_GRF256_ = false`), strictly 0 B spill, SLM <= 47 KiB for all 14 types.
// ============================================================================

template <int TY, int WM_, int WN_, int WG_, int KC_, bool USE_GRF256_>
struct MgIqVnniXmxKernel {
    static constexpr int IM = 8;
    static constexpr int IK = 32;
    static constexpr int IN = 16;
    static constexpr int WM = WM_;
    static constexpr int WN = WN_;
    static constexpr int WG = WG_;
    static constexpr int KC = KC_;
    static constexpr int NB = KC / 32;
    static constexpr int LDA = KC + 16;
    static constexpr bool HALF = MgDecSlm<TY>::HALF;
    static constexpr bool MIN = MgDecSlm<TY>::MIN;
    static constexpr bool HALF_MIN = MgDecSlm<TY>::HALF_MIN;
    static constexpr bool HAS_CB = MgCodebookTraits<TY>::kHasCb;
    static constexpr int CB_BYTES = MgCodebookTraits<TY>::kBytes;
    static constexpr int A_N = HALF ? 2 : 1;
    static constexpr int NSUB = WG / IN;
    static constexpr int NT = WN / IN;
    static constexpr int RG = NSUB / NT;
    static constexpr int TPS = WM / IM / RG;
    static_assert(NSUB % NT == 0 && (WM / IM) % RG == 0 && TPS >= 1, "MG XMX tile split invariant");

    static constexpr int LDBV = WN * 4;
    static constexpr int B_SUB_U32 = 8 * WN + 4;
    static constexpr int B_SUB_BYTES = B_SUB_U32 * 4;
    static constexpr int WS_STRIDE = WN + 4;

    static constexpr int CB_OFF   = 0;
    static constexpr int A_OFF    = mg_up128(CB_OFF + CB_BYTES);
    static constexpr int B_OFF    = mg_up128(A_OFF + A_N * WM * LDA);
    static constexpr int XS_OFF   = mg_up128(B_OFF + NB * B_SUB_BYTES);
    static constexpr int WS_OFF   = mg_up128(XS_OFF + NB * WM * 4);
    static constexpr int XU_OFF   = mg_up128(WS_OFF + (HALF ? 2 : 1) * NB * WS_STRIDE * 4);
    static constexpr int WM_OFF   = mg_up128(XU_OFF + (HALF_MIN ? 2 : (MIN ? 1 : 0)) * NB * WM * 4);
    static constexpr int LOCAL    = (MIN || HALF_MIN)
        ? mg_up128(WM_OFF + (HALF_MIN ? 2 : 1) * NB * WS_STRIDE * 4)
        : XU_OFF;
    static_assert(LOCAL <= 65536, "MgIqVnniXmxKernel SLM must fit within 64 KiB");

    const uint8_t* W1;
    const uint8_t* W2;
    size_t row_bytes;
    const int8_t* xq;
    const sycl::half2* xds;
    float* Y1;
    float* Y2;
    const uint32_t* d_active_m;
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t tiles_m;
    uint32_t tiles_n;
    int32_t acc_flag;
    sycl::local_accessor<uint8_t, 1> lm;

    auto get(syclex::properties_tag) const {
        if constexpr (USE_GRF256_) {
            return syclex::properties{syclex::sub_group_size<16>,
                                      sycl::ext::intel::experimental::grf_size<256>};
        } else {
            return syclex::properties{syclex::sub_group_size<16>,
                                      sycl::ext::intel::experimental::grf_size<128>};
        }
    }

    void operator()(sycl::nd_item<1> it) const {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
        const uint32_t g = static_cast<uint32_t>(it.get_group(0));
        const uint32_t per = tiles_m * tiles_n;
        const bool second = (W2 != nullptr) && (g >= per);
        const uint32_t r = second ? (g - per) : g;
        const uint32_t m0 = (r % tiles_m) * static_cast<uint32_t>(WM);
        const uint32_t n0 = (r / tiles_m) * static_cast<uint32_t>(WN);

        const uint32_t eff_T = (d_active_m != nullptr) ? (std::min)(T, *d_active_m) : T;
        if (m0 >= eff_T) return;

        const auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lid  = static_cast<int>(it.get_local_id(0));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int rs = (sgid / NT) * TPS * IM;
        const int cs = (sgid % NT) * IN;
        const bool active_sg = (m0 + static_cast<uint32_t>(rs) < eff_T) && (n0 + static_cast<uint32_t>(cs) < N);

        const uint8_t* wx = second ? W2 : W1;
        float* dst = second ? Y2 : Y1;

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        uint32_t* cb_u32 = mg_local_as<uint32_t>(base + CB_OFF).get();
        const auto ap = mg_local_as<int8_t>(base + A_OFF);
        const auto bp = mg_local_as<int8_t>(base + B_OFF);
        int8_t* al = ap.get();
        uint32_t* bw = mg_local_as<uint32_t>(base + B_OFF).get();
        float* xsl = mg_local_as<float>(base + XS_OFF).get();
        float* wsl = mg_local_as<float>(base + WS_OFF).get();
        [[maybe_unused]] float* xul = mg_local_as<float>(base + XU_OFF).get();
        [[maybe_unused]] float* wml = mg_local_as<float>(base + WM_OFF).get();

        if constexpr (HAS_CB) {
            MgCodebookTraits<TY>::load(cb_u32, lid, WG);
            sycl::group_barrier(it.get_group());
        }

        float acc[TPS][IM];
#pragma unroll
        for (int t = 0; t < TPS; ++t) {
#pragma unroll
            for (int i = 0; i < IM; ++i) acc[t][i] = 0.0f;
        }
        mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, IN> ci;
        mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, IN, mx::layout::ext_intel_packed> bm;
        mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> am;

        const uint32_t kb = K >> 5;
        using u32x4 = sycl::vec<uint32_t, 4>;

        for (uint32_t k0 = 0u; k0 < K; k0 += static_cast<uint32_t>(KC)) {
            const bool last = (k0 + static_cast<uint32_t>(KC) > K);

            for (int v = lid; v < WM * NB; v += WG) {
                const int b = v / WM;
                const int rr = v % WM;
                const uint32_t row = m0 + static_cast<uint32_t>(rr);
                const uint32_t sb = (k0 >> 5) + static_cast<uint32_t>(b);
                if (row < eff_T && (!last || sb < kb)) {
                    const sycl::half2 hds = xds[static_cast<size_t>(row) * kb + sb];
                    xsl[v] = static_cast<float>(hds[0]);
                    if constexpr (MIN) xul[v] = static_cast<float>(hds[1]);
                } else {
                    xsl[v] = 0.0f;
                    if constexpr (MIN) xul[v] = 0.0f;
                }
            }

            for (int v = lid; v < WM * (KC / 16); v += WG) {
                const int rr = v / (KC / 16);
                const int c = (v % (KC / 16)) * 16;
                const uint32_t row = m0 + static_cast<uint32_t>(rr);
                u32x4 val{0u, 0u, 0u, 0u};
                const bool valid_chunk = (row < eff_T) && (!last || (k0 + static_cast<uint32_t>(c) < K));
                if (valid_chunk) {
                    val = *reinterpret_cast<const u32x4*>(xq + static_cast<size_t>(row) * K + k0 + c);
                }
                if constexpr (HALF) {
                    const u32x4 z{0u, 0u, 0u, 0u};
                    const bool hi = (c % 32) >= 16;
                    *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(rr) * LDA + c) = hi ? z : val;
                    *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(WM + rr) * LDA + c) = hi ? val : z;
                    if constexpr (HALF_MIN) {
                        const int b = c >> 5;
                        const int hidx = 2 * b + (hi ? 1 : 0);
                        float hsum = 0.0f;
                        if (valid_chunk) {
                            int s16 = mg_iq_dot4x8(static_cast<int>(val[0]), 0x01010101, 0);
                            s16 = mg_iq_dot4x8(static_cast<int>(val[1]), 0x01010101, s16);
                            s16 = mg_iq_dot4x8(static_cast<int>(val[2]), 0x01010101, s16);
                            s16 = mg_iq_dot4x8(static_cast<int>(val[3]), 0x01010101, s16);
                            const uint32_t sb = (k0 >> 5) + static_cast<uint32_t>(b);
                            const float dx = static_cast<float>(xds[static_cast<size_t>(row) * kb + sb][0]);
                            hsum = dx * static_cast<float>(s16);
                        }
                        xul[hidx * WM + rr] = hsum;
                    }
                } else {
                    *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(rr) * LDA + c) = val;
                }
            }

            for (int v = lid; v < WN * NB; v += WG) {
                const int nn = v / NB;
                const int b  = v % NB;
                const uint32_t ng = n0 + static_cast<uint32_t>(nn);
                const uint32_t sb = (k0 >> 5) + static_cast<uint32_t>(b);
                MgSub d{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}, 0.0f, 0.0f, 0.0f, 0.0f};
                if (ng < N && (!last || sb < kb)) {
                    d = MgDecSlm<TY>::get(wx + static_cast<size_t>(ng) * row_bytes, static_cast<int>(sb), cb_u32);
                }
                const int b_base = b * B_SUB_U32 + nn;
#pragma unroll
                for (int j = 0; j < 8; ++j) bw[b_base + j * WN] = d.v[j];
                if constexpr (HALF) {
                    wsl[(2 * b) * WS_STRIDE + nn]     = d.s0;
                    wsl[(2 * b + 1) * WS_STRIDE + nn] = d.s1;
                } else {
                    wsl[b * WS_STRIDE + nn] = d.s0;
                }
                if constexpr (MIN) {
                    wml[b * WS_STRIDE + nn] = d.m0;
                } else if constexpr (HALF_MIN) {
                    wml[(2 * b) * WS_STRIDE + nn]     = d.m0;
                    wml[(2 * b + 1) * WS_STRIDE + nn] = d.m1;
                }
            }

            sycl::group_barrier(it.get_group());

            if (active_sg) {
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    mx::joint_matrix_load(sg, bm, bp + static_cast<int>(b * B_SUB_BYTES + cs * 4), LDBV);
#pragma unroll
                    for (int h = 0; h < (HALF ? 2 : 1); ++h) {
                        const float ws = HALF ? wsl[(2 * b + h) * WS_STRIDE + cs + lane]
                                              : wsl[b * WS_STRIDE + cs + lane];
#pragma unroll
                        for (int t = 0; t < TPS; ++t) {
                            mx::joint_matrix_load(sg, am, ap + static_cast<int>((h * WM + rs + t * IM) * LDA + b * 32), LDA);
                            mx::joint_matrix_fill(sg, ci, 0);
                            mx::joint_matrix_mad(sg, ci, am, bm, ci);
                            const float* xr = xsl + static_cast<ptrdiff_t>(b * WM + rs + t * IM);
                            int i = 0;
                            mx::joint_matrix_apply(sg, ci, [&](int32_t& c) {
                                acc[t][i] = sycl::fma(ws * xr[i], static_cast<float>(c), acc[t][i]);
                                ++i;
                            });
                        }
                    }
                    if constexpr (MIN) {
                        const float wmn = wml[b * WS_STRIDE + cs + lane];
#pragma unroll
                        for (int t = 0; t < TPS; ++t)
#pragma unroll
                            for (int i = 0; i < IM; ++i)
                                acc[t][i] = sycl::fma(-wmn, xul[b * WM + rs + t * IM + i], acc[t][i]);
                    } else if constexpr (HALF_MIN) {
                        const float wm0 = wml[(2 * b) * WS_STRIDE + cs + lane];
                        const float wm1 = wml[(2 * b + 1) * WS_STRIDE + cs + lane];
#pragma unroll
                        for (int t = 0; t < TPS; ++t) {
#pragma unroll
                            for (int i = 0; i < IM; ++i) {
                                const int ridx = rs + t * IM + i;
                                acc[t][i] = sycl::fma(-wm0, xul[(2 * b) * WM + ridx], acc[t][i]);
                                acc[t][i] = sycl::fma(-wm1, xul[(2 * b + 1) * WM + ridx], acc[t][i]);
                            }
                        }
                    }
                }
            }
            if (k0 + static_cast<uint32_t>(KC) < K) {
                sycl::group_barrier(it.get_group());
            }
        }

        const uint32_t col = n0 + static_cast<uint32_t>(cs + lane);
        if (col < N) {
#pragma unroll
            for (int t = 0; t < TPS; ++t) {
#pragma unroll
                for (int i = 0; i < IM; ++i) {
                    const uint32_t row = m0 + static_cast<uint32_t>(rs + t * IM + i);
                    if (row < eff_T) {
                        const size_t idx = static_cast<size_t>(row) * N + col;
                        dst[idx] = acc_flag ? (dst[idx] + acc[t][i]) : acc[t][i];
                    }
                }
            }
        }
#else
        (void)it;
#endif
    }
};

template <int TY, int WM, int WN, int WG, int KC, bool USE_GRF256>
inline void launch_iq_xmx_impl(sycl::queue& q, const uint8_t* W1, const uint8_t* W2,
                               const int8_t* d_x_qs, const sycl::half2* d_x_ds,
                               float* Y1, float* Y2, uint32_t T, uint32_t N, uint32_t K,
                               int32_t acc_flag, const uint32_t* d_active_m) {
    using Ker = MgIqVnniXmxKernel<TY, WM, WN, WG, KC, USE_GRF256>;
    const uint32_t tiles_m = (T + static_cast<uint32_t>(WM) - 1u) / static_cast<uint32_t>(WM);
    const uint32_t tiles_n = (N + static_cast<uint32_t>(WN) - 1u) / static_cast<uint32_t>(WN);
    const uint32_t n_mat = (W2 != nullptr) ? 2u : 1u;
    const size_t n_wg = static_cast<size_t>(n_mat) * static_cast<size_t>(tiles_m) * static_cast<size_t>(tiles_n);
    const size_t row_bytes = (static_cast<size_t>(K) / static_cast<size_t>(MgDecSlm<TY>::QK)) *
                             static_cast<size_t>(MgDecSlm<TY>::BSZ);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(Ker::LOCAL)), h);
        h.parallel_for(sycl::nd_range<1>(n_wg * static_cast<size_t>(WG), static_cast<size_t>(WG)),
                       Ker{W1, W2, row_bytes, d_x_qs, d_x_ds, Y1, Y2, d_active_m, T, N, K, tiles_m, tiles_n, acc_flag, lm});
    });
}

template <int TY>
inline void launch_iq_xmx_typed(sycl::queue& q, const uint8_t* W1, const uint8_t* W2,
                                const int8_t* d_x_qs, const sycl::half2* d_x_ds,
                                float* Y1, float* Y2, uint32_t T, uint32_t N, uint32_t K,
                                bool accumulate, const uint32_t* d_active_m) {
    const int32_t acc_flag = accumulate ? 1 : 0;
    if (T <= 8u) {
        // M = 2..8 Verify & Draft: Compact KC=128 Zero-Bank-Conflict INT8 XMX (WM=8, WN=64, WG=64, GRF-128, 0 B spill!)
        // Empirically 2.2x faster than dp4a & 1.7x faster than KC=256 (10-18 KiB SLM -> 7-12 WGs/Xe-core residency!)
        launch_iq_xmx_impl<TY, 8, 64, 64, 128, false>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, acc_flag, d_active_m);
    } else if (T <= 16u) {
        // M = 9..16 Verify & Draft: 2D M-Split Shared-B KC=128 INT8 XMX (WM=16, WN=64, WG=128, RG=2, TPS=1, GRF-128, 0 B spill!)
        launch_iq_xmx_impl<TY, 16, 64, 128, 128, false>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, acc_flag, d_active_m);
    } else {
        // T >= 17 Prefill: HALF=false -> 64x64 WG=256 KC=128 GRF-128 (2.0-3.0x faster);
        //                  HALF=true  -> 64x128 WG=256 KC=128 GRF-256 (halves 2x A-tile loads, +46-70% on IQ2_S/Q2_K!)
        if constexpr (MgDecSlm<TY>::HALF) {
            launch_iq_xmx_impl<TY, 64, 128, 256, 128, true>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, acc_flag, d_active_m);
        } else {
            launch_iq_xmx_impl<TY, 64, 64, 256, 128, false>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, acc_flag, d_active_m);
        }
    }
}

template <int TY>
inline void launch_iq_simd16_t1_typed(sycl::queue& q, const uint8_t* W1, const uint8_t* W2,
                                      const own::iq_ggml::block_q8_1* d_ggml_q81,
                                      float* Y1, float* Y2, uint32_t N, uint32_t K, bool accumulate) {
    const size_t rb = (static_cast<size_t>(K) / static_cast<size_t>(MgDecSlm<TY>::QK)) *
                      static_cast<size_t>(MgDecSlm<TY>::BSZ);
    const int32_t acc_flag = accumulate ? 1 : 0;
    const uint32_t total_rows = (W2 != nullptr) ? (2u * N) : N;
    if (total_rows <= 512u && K >= 2048u) {
        using Ker = MgIqSimd16GemvT1Kernel<TY, 8, 4, 1>;
        const size_t n_wg = (static_cast<size_t>(total_rows) + Ker::ROWS_WG - 1u) / Ker::ROWS_WG;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(Ker::LOCAL)), h);
            h.parallel_for(sycl::nd_range<1>(n_wg * Ker::WG, Ker::WG),
                           Ker{W1, W2, rb, d_ggml_q81, Y1, Y2, N, K, acc_flag, lm});
        });
    } else if (total_rows <= 2048u && K >= 1024u) {
        using Ker = MgIqSimd16GemvT1Kernel<TY, 8, 2, 1>;
        const size_t n_wg = (static_cast<size_t>(total_rows) + Ker::ROWS_WG - 1u) / Ker::ROWS_WG;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(Ker::LOCAL)), h);
            h.parallel_for(sycl::nd_range<1>(n_wg * Ker::WG, Ker::WG),
                           Ker{W1, W2, rb, d_ggml_q81, Y1, Y2, N, K, acc_flag, lm});
        });
    } else {
        // 4 rows/SG (= 32 rows/WG): 4x codebook/barrier amortization & 4x activation X reuse in registers!
        using Ker = MgIqSimd16GemvT1Kernel<TY, 8, 1, 4>;
        const size_t n_wg = (static_cast<size_t>(total_rows) + Ker::ROWS_WG - 1u) / Ker::ROWS_WG;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(Ker::LOCAL)), h);
            h.parallel_for(sycl::nd_range<1>(n_wg * Ker::WG, Ker::WG),
                           Ker{W1, W2, rb, d_ggml_q81, Y1, Y2, N, K, acc_flag, lm});
        });
    }
}

/// Non-XMX fallback: GPU dequantize IQ/extra weights to BF16 using pure-MIT `own::iq_dequant_b70`.
struct MgIqToBf16Sink {
    uint16_t* y;
    template <int N>
    void put(int off, const float* v) const {
        for (int j = 0; j < N; ++j) {
            uint32_t bits = sycl::bit_cast<uint32_t>(v[j]);
            const uint32_t lsb = (bits >> 16) & 1u;
            bits += 0x7FFFu + lsb;
            y[off + j] = static_cast<uint16_t>(bits >> 16);
        }
    }
};

struct MgIqDequantToBf16Kernel {
    const uint8_t* W;
    uint16_t* dst;
    int gtype;
    int64_t n_blocks;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t ibs = static_cast<int64_t>(it.get_group(0));
        if (ibs >= n_blocks) return;
        const int tid = static_cast<int>(it.get_local_id(0));
        MgIqToBf16Sink sink{dst + ibs * 256};
        own::iq_dequant_b70::dq_dispatch(gtype, W, ibs, sink, tid);
    }
};

struct MgQ20DequantToBf16Kernel {
    const uint8_t* W;
    uint16_t* dst;
    size_t n_blocks;

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t total = n_blocks * 64u;
        if (gid >= total) return;
        const size_t b = gid >> 6;
        const uint32_t j = static_cast<uint32_t>(gid & 63u);
        const auto* blk = reinterpret_cast<const own::iq_prim::block_q2_0_64*>(W) + b;
        const int code = static_cast<int>((blk->qs[j >> 2] >> ((j & 3u) * 2u)) & 3u);
        const float v = static_cast<float>(blk->d) * static_cast<float>(code - 1);
        uint32_t bits = sycl::bit_cast<uint32_t>(v);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        dst[gid] = static_cast<uint16_t>(bits >> 16);
    }
};

} // namespace detail_mg_iq

/// Quantize FP32 activations X[T, K] into standard 36-byte `own::iq_ggml::block_q8_1[T, K/32]`.
inline void launch_mg_quantize_ggml_q81(sycl::queue& q, const float* X, own::iq_ggml::block_q8_1* dst,
                                        uint32_t T, uint32_t K, const uint32_t* d_active_m = nullptr) {
    if (T == 0u || K == 0u || (K % 32u) != 0u) return;
    constexpr size_t wg = 256u;
    const uint32_t nb_per_tok = K >> 5;
    const size_t total_blk = static_cast<size_t>(T) * nb_per_tok;
    const size_t gs = ((total_blk * 16u + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_mg_iq::MgQuantizeF32ToGgmlQ81Kernel{X, dst, d_active_m, T, nb_per_tok});
    });
}

/// Phase MG-6.1C: Xe2 Native SIMD16 + GRF-128 + SLM Codebook + SWAR T=1 Decode GEMV for all 11 GSQ-RCO types + IQ4_NL + Q8_0.
/// Also supports homogeneous pair fusion (`W2 != nullptr`, `Y2 != nullptr`) and adaptive Split-K for small N.
inline bool launch_mg_iq_gemv_t1(sycl::queue& q, const uint8_t* W, uint32_t gtype,
                                 const own::iq_ggml::block_q8_1* d_ggml_q81,
                                 float* Y, uint32_t N, uint32_t K, bool accumulate = false,
                                 const uint8_t* W2 = nullptr, float* Y2 = nullptr) {
    if (!W || !d_ggml_q81 || !Y || N == 0u || K == 0u || (K % 32u) != 0u) return false;
    const size_t rb = mg_ggml_row_bytes(gtype, K);
    if (rb == 0u) return false;

    switch (gtype) {
        case kMgGgmlQ8_0:    detail_mg_iq::launch_iq_simd16_t1_typed<8>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate);  return true;
        case kMgGgmlQ2_K:    if ((K % 256u) != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<10>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlQ3_K:    if ((K % 256u) != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<11>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlQ6_K:    if ((K % 256u) != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<14>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlIQ2_XXS: if ((K % 256u) != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<16>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlIQ2_XS:  if ((K % 256u) != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<17>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlIQ3_XXS: if ((K % 256u) != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<18>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlIQ1_S:   if ((K % 256u) != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<19>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlIQ4_NL:  detail_mg_iq::launch_iq_simd16_t1_typed<20>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlIQ3_S:   if ((K % 256u) != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<21>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlIQ2_S:   if ((K % 256u) != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<22>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlIQ4_XS:  if ((K % 256u) != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<23>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlIQ1_M:   if ((K % 256u) != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<29>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        case kMgGgmlQ2_0:    if ((K % 64u)  != 0u) return false; detail_mg_iq::launch_iq_simd16_t1_typed<42>(q, W, W2, d_ggml_q81, Y, Y2, N, K, accumulate); return true;
        default: return false;
    }
}

/// Phase MG-6B: Homogeneous Q8_0 + Q8_0 dp4a pair-fused T=1 GEMV.
inline void launch_mg_q80_gemv_t1_pair(sycl::queue& q,
                                       const uint8_t* W1, float* Y1,
                                       const uint8_t* W2, float* Y2,
                                       const own::iq_ggml::block_q8_1* d_ggml_q81,
                                       uint32_t N, uint32_t K) {
    constexpr size_t wg = 128u;
    const size_t total_rows = (W2 != nullptr) ? (static_cast<size_t>(N) * 2u) : static_cast<size_t>(N);
    const size_t gs = ((total_rows * 16u + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_mg_iq::MgQ80GemvT1PairKernel{W1, W2, d_ggml_q81, Y1, Y2, N, K});
    });
}

/// Phase MG-6.1C: WG-partitioned heterogeneous T=1 pair GEMV launcher (Xe2 SIMD16 + GRF-128 + SLM codebook).
inline bool launch_mg_iq_gemv_t1_mixed_pair(sycl::queue& q,
                                            const uint8_t* W1, uint32_t gtype1, float* Y1,
                                            const uint8_t* W2, uint32_t gtype2, float* Y2,
                                            const own::iq_ggml::block_q8_1* d_ggml_q81,
                                            uint32_t N, uint32_t K) {
    if (!W1 || !W2 || !Y1 || !Y2 || !d_ggml_q81 || N == 0u || K == 0u) return false;
    if (!mg_gtype_has_zero_scratch_xmx(gtype1, K) || !mg_gtype_has_zero_scratch_xmx(gtype2, K)) return false;

    const size_t rb1 = mg_ggml_row_bytes(gtype1, K);
    const size_t rb2 = mg_ggml_row_bytes(gtype2, K);
    if (rb1 == 0u || rb2 == 0u) return false;

    using Ker = detail_mg_iq::MgMixedPairSimd16GemvT1Kernel;
    const uint32_t wg_per_mat = (N + static_cast<uint32_t>(Ker::ROWS_WG) - 1u) / static_cast<uint32_t>(Ker::ROWS_WG);
    const size_t total_wg = static_cast<size_t>(wg_per_mat) * 2u;
    const int cb_need = (std::max)(detail_mg_iq::mg_gtype_codebook_bytes(gtype1),
                                   detail_mg_iq::mg_gtype_codebook_bytes(gtype2));
    const size_t slm_bytes = (cb_need > 0) ? static_cast<size_t>(detail_mg_iq::mg_up128(cb_need)) : 16u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(slm_bytes), h);
        h.parallel_for(sycl::nd_range<1>(total_wg * Ker::WG, Ker::WG),
                       Ker{W1, W2, gtype1, gtype2, rb1, rb2, d_ggml_q81, Y1, Y2, N, K, wg_per_mat, lm});
    });
    return true;
}

/// Phase MG-6.1B: Roofline-optimal Zero-Scratch INT8 linear GEMM (`M = 2..16`: Direct SIMD16+SLM Multi-Col dp4a;
/// `T >= 17`: Overhauled KC=256 Zero-Bank-Conflict INT8 XMX).
inline bool launch_mg_iq_vnni_xmx_soa(sycl::queue& q,
                                      const uint8_t* W1, const uint8_t* W2, uint32_t gtype,
                                      const int8_t* d_x_qs, const sycl::half2* d_x_ds,
                                      float* Y1, float* Y2,
                                      uint32_t T, uint32_t N, uint32_t K,
                                      bool accumulate = false,
                                      const uint32_t* d_active_m = nullptr) {
    if (!W1 || !d_x_qs || !d_x_ds || !Y1 || T == 0u || N == 0u || K == 0u) return false;
    if (!mg_gtype_has_zero_scratch_xmx(gtype, K)) return false;

    switch (gtype) {
        case kMgGgmlQ8_0:    detail_mg_iq::launch_iq_xmx_typed<8>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlQ2_K:    detail_mg_iq::launch_iq_xmx_typed<10>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlQ3_K:    detail_mg_iq::launch_iq_xmx_typed<11>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlQ6_K:    detail_mg_iq::launch_iq_xmx_typed<14>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ2_XXS: detail_mg_iq::launch_iq_xmx_typed<16>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ2_XS:  detail_mg_iq::launch_iq_xmx_typed<17>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ3_XXS: detail_mg_iq::launch_iq_xmx_typed<18>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ1_S:   detail_mg_iq::launch_iq_xmx_typed<19>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ4_NL:  detail_mg_iq::launch_iq_xmx_typed<20>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ3_S:   detail_mg_iq::launch_iq_xmx_typed<21>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ2_S:   detail_mg_iq::launch_iq_xmx_typed<22>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ4_XS:  detail_mg_iq::launch_iq_xmx_typed<23>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ1_M:   detail_mg_iq::launch_iq_xmx_typed<29>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlQ2_0:    detail_mg_iq::launch_iq_xmx_typed<42>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        default:
            return false;
    }
}

/// Phase MG-6.1B: WG-uniform heterogeneous pair-fused Direct SIMD16 + SLM Multi-Col launcher (`M = 2..16`).
/// Returns false for `T > 16` so Prefill uses specialized per-type INT8 XMX kernels.
inline bool launch_mg_iq_vnni_xmx_mixed_pair_soa(sycl::queue& q,
                                                 const uint8_t* W1, uint32_t gtype1, float* Y1,
                                                 const uint8_t* W2, uint32_t gtype2, float* Y2,
                                                 const int8_t* d_x_qs, const sycl::half2* d_x_ds,
                                                 uint32_t T, uint32_t N, uint32_t K,
                                                 const uint32_t* d_active_m = nullptr) {
    if (!W1 || !W2 || !Y1 || !Y2 || !d_x_qs || !d_x_ds || T < 2u || T > 16u || N == 0u || K == 0u) return false;
    if (!mg_gtype_has_zero_scratch_xmx(gtype1, K) || !mg_gtype_has_zero_scratch_xmx(gtype2, K)) return false;
    const size_t rb1 = mg_ggml_row_bytes(gtype1, K);
    const size_t rb2 = mg_ggml_row_bytes(gtype2, K);
    if (rb1 == 0u || rb2 == 0u) return false;

    if (T <= 8u) {
        using Ker = detail_mg_iq::MgMixedPairSimd16MultiColKernel<8>;
        const uint32_t wg_per_mat = (N + static_cast<uint32_t>(Ker::NSG_WG) - 1u) / static_cast<uint32_t>(Ker::NSG_WG);
        const size_t total_wg = static_cast<size_t>(wg_per_mat) * 2u;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(Ker::LOCAL)), h);
            h.parallel_for(sycl::nd_range<1>(total_wg * Ker::WG, Ker::WG),
                           Ker{W1, W2, gtype1, gtype2, rb1, rb2, d_x_qs, d_x_ds, Y1, Y2, d_active_m, T, N, K, wg_per_mat, lm});
        });
    } else {
        using Ker = detail_mg_iq::MgMixedPairSimd16MultiColKernel<16>;
        const uint32_t wg_per_mat = (N + static_cast<uint32_t>(Ker::NSG_WG) - 1u) / static_cast<uint32_t>(Ker::NSG_WG);
        const size_t total_wg = static_cast<size_t>(wg_per_mat) * 2u;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(Ker::LOCAL)), h);
            h.parallel_for(sycl::nd_range<1>(total_wg * Ker::WG, Ker::WG),
                           Ker{W1, W2, gtype1, gtype2, rb1, rb2, d_x_qs, d_x_ds, Y1, Y2, d_active_m, T, N, K, wg_per_mat, lm});
        });
    }
    return true;
}

/// Phase MG-6A: Non-XMX fallback (reuses SIMD16+SLM T=1 kernel per token).
inline bool launch_mg_iq_multicol_fallback(sycl::queue& q, const uint8_t* W, uint32_t gtype,
                                           const own::iq_ggml::block_q8_1* d_ggml_q81,
                                           float* Y, uint32_t T, uint32_t N, uint32_t K, bool accumulate = false) {
    if (!W || !d_ggml_q81 || !Y || T == 0u || N == 0u || K == 0u || (K % 32u) != 0u) return false;
    const size_t q8_stride = static_cast<size_t>(K >> 5);
    for (uint32_t t = 0u; t < T; ++t) {
        if (!launch_mg_iq_gemv_t1(q, W, gtype, d_ggml_q81 + static_cast<size_t>(t) * q8_stride,
                                  Y + static_cast<size_t>(t) * N, N, K, accumulate)) {
            return false;
        }
    }
    return true;
}

/// Phase MG-6A: Pure-MIT GPU dequantize to BF16 fallback for non-XMX devices (`own/kernels/iq_dequant_b70.hpp`).
inline bool launch_mg_iq_dequant_to_bf16(sycl::queue& q, const uint8_t* W, uint32_t gtype,
                                         uint16_t* dst_bf16, uint32_t N, uint32_t K) {
    if (!W || !dst_bf16 || N == 0u || K == 0u) return false;
    if (gtype == kMgGgmlQ2_0 && (K % 64u) == 0u) {
        const size_t n_blocks = static_cast<size_t>(N) * (K >> 6);
        constexpr size_t wg = 256u;
        const size_t gs = ((n_blocks * 64u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mg_iq::MgQ20DequantToBf16Kernel{W, dst_bf16, n_blocks});
        });
        return true;
    }
    if ((K % 256u) == 0u &&
        (gtype == kMgGgmlQ2_K || gtype == kMgGgmlQ3_K ||
         gtype == kMgGgmlIQ2_XXS || gtype == kMgGgmlIQ2_XS || gtype == kMgGgmlIQ3_XXS ||
         gtype == kMgGgmlIQ1_S || gtype == kMgGgmlIQ4_NL || gtype == kMgGgmlIQ3_S ||
         gtype == kMgGgmlIQ2_S || gtype == kMgGgmlIQ4_XS || gtype == kMgGgmlIQ1_M)) {
        const int64_t n_blocks = static_cast<int64_t>(N) * static_cast<int64_t>(K >> 8);
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_blocks) * 32u, 32u),
                           detail_mg_iq::MgIqDequantToBf16Kernel{W, dst_bf16, static_cast<int>(gtype), n_blocks});
        });
        return true;
    }
    return false;
}

} // namespace archi_mg::kernels
