// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// include_mg/architec_mg/mg_gguf_loader.hpp - Zero-copy GGUF v2/v3 loader for ArcHitecture-MG
// (Meta Muse Glimmer 1.5 30B Dense + 39:13 Hybrid SWA/Global Attention).
//
// Features:
//   * Pure C++20 stdlib + OS mmap (Win32 CreateFileMappingW / POSIX mmap), zero external dependencies.
//   * Supports all GGML quantization block formats used in Unsloth UD-Q4_K_XL / UD-Q5_K_XL / BF16:
//     F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.
//   * Accepts both "muse-glimmer" and "muse_glimmer" architecture keys.
//   * Resolves all 52 layers x 14 tensors + 3 global tensors (731 tensors total) with exact dimension checks.
//   * Preserves bf16(1+w) norm contract and exposes diagnostics for QAT / norm grid verification.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mg_config.hpp"
#include "kernels/iq_ggml_grids_mit.hpp"

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace archi_mg {

static_assert(std::endian::native == std::endian::little, "MG GGUF loader requires little-endian host");

// GGML tensor type IDs
inline constexpr uint32_t kMgGgmlF32   = 0u;
inline constexpr uint32_t kMgGgmlF16   = 1u;
inline constexpr uint32_t kMgGgmlQ4_0  = 2u;
inline constexpr uint32_t kMgGgmlQ4_1  = 3u;
inline constexpr uint32_t kMgGgmlQ5_0  = 6u;
inline constexpr uint32_t kMgGgmlQ5_1  = 7u;
inline constexpr uint32_t kMgGgmlQ8_0  = 8u;
inline constexpr uint32_t kMgGgmlQ2_K  = 10u;
inline constexpr uint32_t kMgGgmlQ3_K  = 11u;
inline constexpr uint32_t kMgGgmlQ4_K  = 12u;
inline constexpr uint32_t kMgGgmlQ5_K  = 13u;
inline constexpr uint32_t kMgGgmlQ6_K    = 14u;
inline constexpr uint32_t kMgGgmlIQ2_XXS = 16u;
inline constexpr uint32_t kMgGgmlIQ2_XS  = 17u;
inline constexpr uint32_t kMgGgmlIQ3_XXS = 18u;
inline constexpr uint32_t kMgGgmlIQ1_S   = 19u;
inline constexpr uint32_t kMgGgmlIQ4_NL  = 20u;
inline constexpr uint32_t kMgGgmlIQ3_S   = 21u;
inline constexpr uint32_t kMgGgmlIQ2_S   = 22u;
inline constexpr uint32_t kMgGgmlIQ4_XS  = 23u;
inline constexpr uint32_t kMgGgmlIQ1_M   = 29u;
inline constexpr uint32_t kMgGgmlBF16    = 30u;
inline constexpr uint32_t kMgGgmlQ2_0    = 42u;

inline const char* mg_ggml_type_name(uint32_t gtype) noexcept {
    switch (gtype) {
        case kMgGgmlF32:     return "F32";
        case kMgGgmlF16:     return "F16";
        case kMgGgmlQ4_0:    return "Q4_0";
        case kMgGgmlQ4_1:    return "Q4_1";
        case kMgGgmlQ5_0:    return "Q5_0";
        case kMgGgmlQ5_1:    return "Q5_1";
        case kMgGgmlQ8_0:    return "Q8_0";
        case kMgGgmlQ2_K:    return "Q2_K";
        case kMgGgmlQ3_K:    return "Q3_K";
        case kMgGgmlQ4_K:    return "Q4_K";
        case kMgGgmlQ5_K:    return "Q5_K";
        case kMgGgmlQ6_K:    return "Q6_K";
        case kMgGgmlIQ2_XXS: return "IQ2_XXS";
        case kMgGgmlIQ2_XS:  return "IQ2_XS";
        case kMgGgmlIQ3_XXS: return "IQ3_XXS";
        case kMgGgmlIQ1_S:   return "IQ1_S";
        case kMgGgmlIQ4_NL:  return "IQ4_NL";
        case kMgGgmlIQ3_S:   return "IQ3_S";
        case kMgGgmlIQ2_S:   return "IQ2_S";
        case kMgGgmlIQ4_XS:  return "IQ4_XS";
        case kMgGgmlIQ1_M:   return "IQ1_M";
        case kMgGgmlBF16:    return "BF16";
        case kMgGgmlQ2_0:    return "Q2_0";
        default:             return "UNKNOWN";
    }
}

inline bool mg_ggml_block_spec(uint32_t gtype, uint32_t& block_elems, uint32_t& block_bytes) noexcept {
    switch (gtype) {
        case kMgGgmlF32:     block_elems = 1u;   block_bytes = 4u;   return true;
        case kMgGgmlF16:     block_elems = 1u;   block_bytes = 2u;   return true;
        case kMgGgmlBF16:    block_elems = 1u;   block_bytes = 2u;   return true;
        case kMgGgmlQ4_0:    block_elems = 32u;  block_bytes = 18u;  return true;
        case kMgGgmlQ4_1:    block_elems = 32u;  block_bytes = 20u;  return true;
        case kMgGgmlQ5_0:    block_elems = 32u;  block_bytes = 22u;  return true;
        case kMgGgmlQ5_1:    block_elems = 32u;  block_bytes = 24u;  return true;
        case kMgGgmlQ8_0:    block_elems = 32u;  block_bytes = 34u;  return true;
        case kMgGgmlQ2_K:    block_elems = 256u; block_bytes = 84u;  return true;
        case kMgGgmlQ3_K:    block_elems = 256u; block_bytes = 110u; return true;
        case kMgGgmlQ4_K:    block_elems = 256u; block_bytes = 144u; return true;
        case kMgGgmlQ5_K:    block_elems = 256u; block_bytes = 176u; return true;
        case kMgGgmlQ6_K:    block_elems = 256u; block_bytes = 210u; return true;
        case kMgGgmlIQ2_XXS: block_elems = 256u; block_bytes = 66u;  return true;
        case kMgGgmlIQ2_XS:  block_elems = 256u; block_bytes = 74u;  return true;
        case kMgGgmlIQ3_XXS: block_elems = 256u; block_bytes = 98u;  return true;
        case kMgGgmlIQ1_S:   block_elems = 256u; block_bytes = 50u;  return true;
        case kMgGgmlIQ4_NL:  block_elems = 32u;  block_bytes = 18u;  return true;
        case kMgGgmlIQ3_S:   block_elems = 256u; block_bytes = 110u; return true;
        case kMgGgmlIQ2_S:   block_elems = 256u; block_bytes = 82u;  return true;
        case kMgGgmlIQ4_XS:  block_elems = 256u; block_bytes = 136u; return true;
        case kMgGgmlIQ1_M:   block_elems = 256u; block_bytes = 56u;  return true;
        case kMgGgmlQ2_0:    block_elems = 64u;  block_bytes = 18u;  return true;
        default:             block_elems = 0u;   block_bytes = 0u;   return false;
    }
}

inline size_t mg_ggml_row_bytes(uint32_t gtype, uint64_t ne0) noexcept {
    uint32_t qk = 0u, bs = 0u;
    if (!mg_ggml_block_spec(gtype, qk, bs) || qk == 0u) return 0u;
    if ((ne0 % qk) != 0u) return 0u;
    return static_cast<size_t>((ne0 / qk) * bs);
}

inline float mg_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            uint32_t mant = m;
            int32_t exp = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = s | (static_cast<uint32_t>(exp + 127) << 23) | (mant << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t mg_read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline void mg_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63u);
        m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline constexpr uint64_t mg_iq1s_grid_from_gpu(uint32_t packed) noexcept {
    uint64_t out = 0u;
    for (unsigned i = 0u; i < 4u; ++i) {
        const int c_lo = static_cast<int>((packed >> (8u * i)) & 0xFu);
        const int c_hi = static_cast<int>((packed >> (8u * i + 4u)) & 0xFu);
        out |= (static_cast<uint64_t>(static_cast<uint8_t>(c_lo - 1))) << (8u * i);
        out |= (static_cast<uint64_t>(static_cast<uint8_t>(c_hi - 1))) << (8u * (i + 4u));
    }
    return out;
}

/// Scalar CPU dequantization of one row (ne0 elements) for all supported MG GGML types.
inline bool mg_dequantize_row_cpu(const uint8_t* src, uint32_t gtype, uint32_t ne0, float* dst) noexcept {
    if (!src || !dst) return false;
    switch (gtype) {
        case kMgGgmlF32:
            std::memcpy(dst, src, static_cast<size_t>(ne0) * sizeof(float));
            return true;
        case kMgGgmlF16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (uint32_t i = 0u; i < ne0; ++i) dst[i] = mg_fp16_to_f32(p[i]);
            return true;
        }
        case kMgGgmlBF16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (uint32_t i = 0u; i < ne0; ++i) dst[i] = bf16_to_f32(p[i]);
            return true;
        }
        case kMgGgmlQ8_0: {
            if ((ne0 % 32u) != 0u) return false;
            const uint32_t nb = ne0 / 32u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 34u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const auto* qs = reinterpret_cast<const int8_t*>(blk + 2u);
                float* out = dst + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0u; j < 32u; ++j) out[j] = static_cast<float>(qs[j]) * d;
            }
            return true;
        }
        case kMgGgmlQ4_0: {
            if ((ne0 % 32u) != 0u) return false;
            const uint32_t nb = ne0 / 32u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 18u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const uint8_t* qs = blk + 2u;
                float* out = dst + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    out[j]       = static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d;
                    out[j + 16u] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
                }
            }
            return true;
        }
        case kMgGgmlQ5_0: {
            if ((ne0 % 32u) != 0u) return false;
            const uint32_t nb = ne0 / 32u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 22u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const uint32_t qh = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8) |
                                    (static_cast<uint32_t>(blk[4]) << 16) | (static_cast<uint32_t>(blk[5]) << 24);
                const uint8_t* qs = blk + 6u;
                float* out = dst + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const int x0 = static_cast<int>(qs[j] & 0x0Fu) | static_cast<int>(((qh >> j) & 1u) << 4);
                    const int x1 = static_cast<int>(qs[j] >> 4) | static_cast<int>(((qh >> (j + 16u)) & 1u) << 4);
                    out[j]       = static_cast<float>(x0 - 16) * d;
                    out[j + 16u] = static_cast<float>(x1 - 16) * d;
                }
            }
            return true;
        }
        case kMgGgmlQ5_1: {
            if ((ne0 % 32u) != 0u) return false;
            const uint32_t nb = ne0 / 32u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 24u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const float m = mg_fp16_to_f32(mg_read_u16_le(blk + 2u));
                const uint32_t qh = static_cast<uint32_t>(blk[4]) | (static_cast<uint32_t>(blk[5]) << 8) |
                                    (static_cast<uint32_t>(blk[6]) << 16) | (static_cast<uint32_t>(blk[7]) << 24);
                const uint8_t* qs = blk + 8u;
                float* out = dst + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const int x0 = static_cast<int>(qs[j] & 0x0Fu) | static_cast<int>(((qh >> j) & 1u) << 4);
                    const int x1 = static_cast<int>(qs[j] >> 4) | static_cast<int>(((qh >> (j + 16u)) & 1u) << 4);
                    out[j]       = static_cast<float>(x0) * d + m;
                    out[j + 16u] = static_cast<float>(x1) * d + m;
                }
            }
            return true;
        }
        case kMgGgmlQ4_K: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 144u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const float mn = mg_fp16_to_f32(mg_read_u16_le(blk + 2u));
                const uint8_t* scales = blk + 4u;
                const uint8_t* q = blk + 16u;
                float* y = dst + static_cast<size_t>(b) * 256u;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    mg_get_scale_min_k4(is + 0, scales, sc1, m1);
                    mg_get_scale_min_k4(is + 1, scales, sc2, m2);
                    const float d1 = d * static_cast<float>(sc1), min1 = mn * static_cast<float>(m1);
                    const float d2 = d * static_cast<float>(sc2), min2 = mn * static_cast<float>(m2);
                    for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - min2;
                    q += 32;
                    is += 2;
                }
            }
            return true;
        }
        case kMgGgmlQ5_K: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 176u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const float mn = mg_fp16_to_f32(mg_read_u16_le(blk + 2u));
                const uint8_t* scales = blk + 4u;
                const uint8_t* qh = blk + 16u;
                const uint8_t* ql = blk + 48u;
                float* y = dst + static_cast<size_t>(b) * 256u;
                int is = 0;
                uint8_t u1 = 1u, u2 = 2u;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    mg_get_scale_min_k4(is + 0, scales, sc1, m1);
                    mg_get_scale_min_k4(is + 1, scales, sc2, m2);
                    const float d1 = d * static_cast<float>(sc1), min1 = mn * static_cast<float>(m1);
                    const float d2 = d * static_cast<float>(sc2), min2 = mn * static_cast<float>(m2);
                    for (int l = 0; l < 32; ++l) {
                        *y++ = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - min1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        *y++ = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - min2;
                    }
                    ql += 32;
                    is += 2;
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return true;
        }
        case kMgGgmlQ6_K: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 210u;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128u;
                const auto* sc = reinterpret_cast<const int8_t*>(blk + 192u);
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk + 208u));
                float* y = dst + static_cast<size_t>(b) * 256u;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        y[l + 0]  = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                        y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                        y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                        y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return true;
        }
        case kMgGgmlQ2_K: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 84u;
                const uint8_t* scales = blk;
                const uint8_t* q = blk + 16u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk + 80u));
                const float mn = mg_fp16_to_f32(mg_read_u16_le(blk + 82u));
                float* y = dst + static_cast<size_t>(b) * 256u;
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        float dl = d * static_cast<float>(sc & 0x0Fu);
                        float ml = mn * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                        sc = scales[is++];
                        dl = d * static_cast<float>(sc & 0x0Fu);
                        ml = mn * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return true;
        }
        case kMgGgmlQ3_K: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 110u;
                const uint8_t* hm = blk;
                const uint8_t* q = blk + 32u;
                const uint8_t* sc_raw = blk + 96u;
                const float d_all = mg_fp16_to_f32(mg_read_u16_le(blk + 108u));
                uint32_t aux[4];
                std::memcpy(aux, sc_raw, 12u);
                const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0F0F0F0Fu, tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const auto* scales = reinterpret_cast<const int8_t*>(aux);
                float* y = dst + static_cast<size_t>(b) * 256u;
                int is = 0;
                uint8_t m = 1u;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4));
                        }
                        dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4));
                        }
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                    q += 32;
                }
            }
            return true;
        }
        case kMgGgmlIQ2_XXS: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 66u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const uint8_t* qs = blk + 2u;
                float* y = dst + static_cast<size_t>(b) * 256u;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32[2];
                    std::memcpy(aux32, qs + 8 * ib32, 8u);
                    const auto* aux8 = reinterpret_cast<const uint8_t*>(aux32);
                    const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t grid = own::iq_ggml::iq2xxs_grid[aux8[l]];
                        const uint8_t signs = own::iq_ggml::ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127u];
                        for (int j = 0; j < 8; ++j) {
                            const float g = static_cast<float>((grid >> (8 * j)) & 0xFFu);
                            y[32 * ib32 + 8 * l + j] = db * ((signs & (1u << j)) ? -g : g);
                        }
                    }
                }
            }
            return true;
        }
        case kMgGgmlIQ2_XS: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 74u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const uint8_t* qs = blk + 2u;
                const uint8_t* scales = blk + 66u;
                float* y = dst + static_cast<size_t>(b) * 256u;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db[2] = {
                        d * (0.5f + static_cast<float>(scales[ib32] & 0x0Fu)) * 0.25f,
                        d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f,
                    };
                    for (int l = 0; l < 4; ++l) {
                        const uint16_t v = mg_read_u16_le(qs + (4 * ib32 + l) * 2);
                        const uint64_t grid = own::iq_ggml::iq2xs_grid[v & 511u];
                        const uint8_t signs = own::iq_ggml::ksigns_iq2xs[v >> 9];
                        const float dl = db[l / 2];
                        for (int j = 0; j < 8; ++j) {
                            const float g = static_cast<float>((grid >> (8 * j)) & 0xFFu);
                            y[32 * ib32 + 8 * l + j] = dl * ((signs & (1u << j)) ? -g : g);
                        }
                    }
                }
            }
            return true;
        }
        case kMgGgmlIQ2_S: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 82u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const uint8_t* qs = blk + 2u;
                const uint8_t* signs_base = qs + 32u;
                const uint8_t* qh = blk + 66u;
                const uint8_t* scales = blk + 74u;
                float* y = dst + static_cast<size_t>(b) * 256u;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db[2] = {
                        d * (0.5f + static_cast<float>(scales[ib32] & 0x0Fu)) * 0.25f,
                        d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f,
                    };
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gidx = static_cast<uint32_t>(qs[4 * ib32 + l]) |
                                              ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
                        const uint64_t grid = own::iq_ggml::iq2s_grid[gidx];
                        const uint8_t sg = signs_base[4 * ib32 + l];
                        const float dl = db[l / 2];
                        for (int j = 0; j < 8; ++j) {
                            const float g = static_cast<float>((grid >> (8 * j)) & 0xFFu);
                            y[32 * ib32 + 8 * l + j] = dl * ((sg & (1u << j)) ? -g : g);
                        }
                    }
                }
            }
            return true;
        }
        case kMgGgmlIQ3_XXS: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 98u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const uint8_t* qs = blk + 2u;
                const uint8_t* sc_s = qs + 64u;
                float* y = dst + static_cast<size_t>(b) * 256u;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32 = 0u;
                    std::memcpy(&aux32, sc_s + 4 * ib32, 4u);
                    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = own::iq_ggml::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                        const uint32_t g1 = own::iq_ggml::iq3xxs_grid[qs[8 * ib32 + 2 * l + 0]];
                        const uint32_t g2 = own::iq_ggml::iq3xxs_grid[qs[8 * ib32 + 2 * l + 1]];
                        for (int j = 0; j < 4; ++j) {
                            const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                            const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                            y[32 * ib32 + 8 * l + j]     = db * ((signs & (1u << j))       ? -v1 : v1);
                            y[32 * ib32 + 8 * l + j + 4] = db * ((signs & (1u << (j + 4))) ? -v2 : v2);
                        }
                    }
                }
            }
            return true;
        }
        case kMgGgmlIQ3_S: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 110u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const uint8_t* qs = blk + 2u;
                const uint8_t* qh = blk + 66u;
                const uint8_t* signs = blk + 74u;
                const uint8_t* scales = blk + 106u;
                float* y = dst + static_cast<size_t>(b) * 256u;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const int nib = (ib32 & 1) ? (scales[ib32 / 2] >> 4) : (scales[ib32 / 2] & 0x0F);
                    const float db = d * static_cast<float>(1 + 2 * nib);
                    const uint32_t qhb = qh[ib32];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = own::iq_ggml::iq3s_grid[qs[8 * ib32 + 2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u)];
                        const uint32_t g2 = own::iq_ggml::iq3s_grid[qs[8 * ib32 + 2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u)];
                        const uint8_t sg = signs[4 * ib32 + l];
                        for (int j = 0; j < 4; ++j) {
                            const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                            const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                            y[32 * ib32 + 8 * l + j]     = db * ((sg & (1u << j))       ? -v1 : v1);
                            y[32 * ib32 + 8 * l + j + 4] = db * ((sg & (1u << (j + 4))) ? -v2 : v2);
                        }
                    }
                }
            }
            return true;
        }
        case kMgGgmlIQ1_S: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 50u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const uint8_t* qs = blk + 2u;
                const uint8_t* qh_bytes = blk + 34u;
                float* y = dst + static_cast<size_t>(b) * 256u;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint16_t qh = mg_read_u16_le(qh_bytes + 2 * ib);
                    const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7u) + 1u);
                    const float delta = (qh & 0x8000u) ? -own::iq_ggml::IQ1S_DELTA : own::iq_ggml::IQ1S_DELTA;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = static_cast<uint32_t>(qs[4 * ib + l]) |
                                             ((static_cast<uint32_t>(qh >> (3 * l)) & 7u) << 8);
                        const uint64_t g = mg_iq1s_grid_from_gpu(own::iq_ggml::iq1s_grid_gpu[idx]);
                        for (int j = 0; j < 8; ++j) {
                            const int8_t w = static_cast<int8_t>(static_cast<uint8_t>((g >> (8 * j)) & 0xFFu));
                            y[32 * ib + 8 * l + j] = dl * (static_cast<float>(w) + delta);
                        }
                    }
                }
            }
            return true;
        }
        case kMgGgmlIQ1_M: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 56u;
                const uint8_t* qs = blk;
                const uint8_t* qh = blk + 32u;
                uint16_t sc[4];
                for (int k = 0; k < 4; ++k) sc[k] = mg_read_u16_le(blk + 48u + 2 * k);
                const uint16_t su = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                          ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                const float d = mg_fp16_to_f32(su);
                float* y = dst + static_cast<size_t>(b) * 256u;
                for (int ib = 0; ib < 8; ++ib) {
                    const float dl1 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7u) + 1u);
                    const float dl2 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7u) + 1u);
                    const uint8_t* qsb = qs + 4 * ib;
                    const uint8_t* qhb = qh + 2 * ib;
                    const uint32_t idx[4] = {
                        static_cast<uint32_t>(qsb[0]) | ((static_cast<uint32_t>(qhb[0]) << 8) & 0x700u),
                        static_cast<uint32_t>(qsb[1]) | ((static_cast<uint32_t>(qhb[0]) << 4) & 0x700u),
                        static_cast<uint32_t>(qsb[2]) | ((static_cast<uint32_t>(qhb[1]) << 8) & 0x700u),
                        static_cast<uint32_t>(qsb[3]) | ((static_cast<uint32_t>(qhb[1]) << 4) & 0x700u),
                    };
                    const float delta[4] = {
                        (qhb[0] & 0x08u) ? -own::iq_ggml::IQ1M_DELTA : own::iq_ggml::IQ1M_DELTA,
                        (qhb[0] & 0x80u) ? -own::iq_ggml::IQ1M_DELTA : own::iq_ggml::IQ1M_DELTA,
                        (qhb[1] & 0x08u) ? -own::iq_ggml::IQ1M_DELTA : own::iq_ggml::IQ1M_DELTA,
                        (qhb[1] & 0x80u) ? -own::iq_ggml::IQ1M_DELTA : own::iq_ggml::IQ1M_DELTA,
                    };
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t g = mg_iq1s_grid_from_gpu(own::iq_ggml::iq1s_grid_gpu[idx[l]]);
                        const float dl = (l < 2) ? dl1 : dl2;
                        for (int j = 0; j < 8; ++j) {
                            const int8_t w = static_cast<int8_t>(static_cast<uint8_t>((g >> (8 * j)) & 0xFFu));
                            y[32 * ib + 8 * l + j] = dl * (static_cast<float>(w) + delta[l]);
                        }
                    }
                }
            }
            return true;
        }
        case kMgGgmlIQ4_NL: {
            if ((ne0 % 32u) != 0u) return false;
            const uint32_t nb = ne0 / 32u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 18u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const uint8_t* qs = blk + 2u;
                float* out = dst + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    out[j]       = d * static_cast<float>(own::iq_ggml::kvalues_iq4nl[qs[j] & 0x0Fu]);
                    out[j + 16u] = d * static_cast<float>(own::iq_ggml::kvalues_iq4nl[qs[j] >> 4]);
                }
            }
            return true;
        }
        case kMgGgmlIQ4_XS: {
            if ((ne0 % 256u) != 0u) return false;
            const uint32_t nb = ne0 / 256u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 136u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const uint16_t scales_h = mg_read_u16_le(blk + 2u);
                const uint8_t* scales_l = blk + 4u;
                const uint8_t* qs = blk + 8u;
                float* y = dst + static_cast<size_t>(b) * 256u;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = static_cast<int>((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                                   (static_cast<int>((scales_h >> (2 * ib)) & 3u) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* qsb = qs + 16 * ib;
                    for (int j = 0; j < 16; ++j) {
                        y[32 * ib + j]      = dl * static_cast<float>(own::iq_ggml::kvalues_iq4nl[qsb[j] & 0x0Fu]);
                        y[32 * ib + j + 16] = dl * static_cast<float>(own::iq_ggml::kvalues_iq4nl[qsb[j] >> 4]);
                    }
                }
            }
            return true;
        }
        case kMgGgmlQ2_0: {
            if ((ne0 % 64u) != 0u) return false;
            const uint32_t nb = ne0 / 64u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 18u;
                const float d = mg_fp16_to_f32(mg_read_u16_le(blk));
                const uint8_t* qs = blk + 2u;
                float* out = dst + static_cast<size_t>(b) * 64u;
                for (uint32_t j = 0u; j < 64u; ++j) {
                    const int code = static_cast<int>((qs[j >> 2] >> ((j & 3u) * 2u)) & 3u);
                    out[j] = d * static_cast<float>(code - 1);
                }
            }
            return true;
        }
        default:
            return false;
    }
}

struct MgTensorView {
    std::string name;
    const uint8_t* data = nullptr;
    size_t nbytes = 0u;
    size_t row_bytes = 0u;
    size_t file_offset = 0u;
    uint32_t gtype = 0u;
    uint32_t n_dims = 0u;
    uint64_t ne[4] = {1u, 1u, 1u, 1u};

    bool valid() const noexcept { return data != nullptr && nbytes > 0u; }
    uint64_t numel() const noexcept { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

struct MgLayerHostViews {
    MgTensorView attn_norm;
    MgTensorView post_attention_norm;
    MgTensorView attn_q;
    MgTensorView attn_k;
    MgTensorView attn_v;
    MgTensorView attn_output;
    MgTensorView attn_gate;
    MgTensorView attn_q_norm; // Optional: synthesized 3.87 fallback if absent
    MgTensorView attn_k_norm; // Optional: synthesized 1.0 fallback if absent
    MgTensorView ffn_norm;
    MgTensorView post_ffw_norm;
    MgTensorView ffn_gate;
    MgTensorView ffn_up;
    MgTensorView ffn_down;
};

/// RAII read-only memory-mapped file handle (Win32 / POSIX).
class MgMappedFile {
public:
    MgMappedFile() = default;
    ~MgMappedFile() { close(); }
    MgMappedFile(const MgMappedFile&) = delete;
    MgMappedFile& operator=(const MgMappedFile&) = delete;
    MgMappedFile(MgMappedFile&& o) noexcept { move_from(std::move(o)); }
    MgMappedFile& operator=(MgMappedFile&& o) noexcept {
        if (this != &o) { close(); move_from(std::move(o)); }
        return *this;
    }

    bool open(const std::string& path, std::string& err) {
        close();
#if defined(_WIN32)
        std::wstring wp;
        if (!path.empty()) {
            const int wlen = ::MultiByteToWideChar(CP_UTF8, 0, path.c_str(), static_cast<int>(path.size()), nullptr, 0);
            if (wlen > 0) {
                wp.resize(static_cast<size_t>(wlen));
                ::MultiByteToWideChar(CP_UTF8, 0, path.c_str(), static_cast<int>(path.size()), wp.data(), wlen);
            } else {
                wp.assign(path.begin(), path.end());
            }
        }
        h_file_ = ::CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_file_ == INVALID_HANDLE_VALUE) {
            err = "CreateFileW failed for: " + path;
            return false;
        }
        LARGE_INTEGER fsz{};
        if (!::GetFileSizeEx(h_file_, &fsz) || fsz.QuadPart <= 0) {
            close();
            err = "GetFileSizeEx failed or empty file: " + path;
            return false;
        }
        size_ = static_cast<size_t>(fsz.QuadPart);
        h_map_ = ::CreateFileMappingW(h_file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map_) {
            close();
            err = "CreateFileMappingW failed for: " + path;
            return false;
        }
        data_ = static_cast<const uint8_t*>(::MapViewOfFile(h_map_, FILE_MAP_READ, 0, 0, 0));
        if (!data_) {
            close();
            err = "MapViewOfFile failed for: " + path;
            return false;
        }
        mapped_size_ = size_;
        partial_mapped_ = false;
        return true;
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = "open failed for: " + path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            close();
            err = "fstat failed or empty file: " + path;
            return false;
        }
        size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            close();
            err = "mmap failed for: " + path;
            return false;
        }
        data_ = static_cast<const uint8_t*>(p);
        mapped_size_ = size_;
        partial_mapped_ = false;
        return true;
#endif
    }

    /// Phase MG-6C: Replace the full-file mapping with a granularity-aligned subrange view covering
    /// [byte_off, byte_off + byte_len). On failure, preserves the existing full view untouched.
    bool remap_subrange(size_t byte_off, size_t byte_len, size_t& out_view_delta, std::string& err) noexcept {
        if (!data_ || byte_len == 0u || byte_off > size_ || byte_len > size_ - byte_off) {
            err = "remap_subrange: invalid range";
            return false;
        }
#if defined(_WIN32)
        if (!h_map_) {
            err = "remap_subrange: file mapping handle closed";
            return false;
        }
        SYSTEM_INFO si{};
        ::GetSystemInfo(&si);
        const size_t gran = (si.dwAllocationGranularity > 0u) ? static_cast<size_t>(si.dwAllocationGranularity) : 65536u;
        const size_t aligned_off = (byte_off / gran) * gran;
        const size_t delta = byte_off - aligned_off;
        const size_t map_len = delta + byte_len;
        const DWORD off_hi = static_cast<DWORD>((static_cast<uint64_t>(aligned_off) >> 32) & 0xFFFFFFFFull);
        const DWORD off_lo = static_cast<DWORD>(static_cast<uint64_t>(aligned_off) & 0xFFFFFFFFull);
        void* new_view = ::MapViewOfFile(h_map_, FILE_MAP_READ, off_hi, off_lo, map_len);
        if (!new_view) {
            err = "remap_subrange: MapViewOfFile partial view failed";
            return false;
        }
        ::UnmapViewOfFile(data_);
        data_ = static_cast<const uint8_t*>(new_view);
        mapped_size_ = map_len;
        partial_mapped_ = true;
        out_view_delta = delta;
        return true;
#else
        if (fd_ < 0) {
            err = "remap_subrange: fd closed";
            return false;
        }
        const long ps = ::sysconf(_SC_PAGESIZE);
        const size_t gran = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
        const size_t aligned_off = (byte_off / gran) * gran;
        const size_t delta = byte_off - aligned_off;
        const size_t map_len = delta + byte_len;
        void* new_view = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd_, static_cast<off_t>(aligned_off));
        if (new_view == MAP_FAILED) {
            err = "remap_subrange: partial mmap failed";
            return false;
        }
        ::munmap(const_cast<uint8_t*>(data_), mapped_size_);
        data_ = static_cast<const uint8_t*>(new_view);
        mapped_size_ = map_len;
        partial_mapped_ = true;
        out_view_delta = delta;
        return true;
#endif
    }

    void close() noexcept {
#if defined(_WIN32)
        if (data_) { ::UnmapViewOfFile(data_); data_ = nullptr; }
        if (h_map_) { ::CloseHandle(h_map_); h_map_ = nullptr; }
        if (h_file_ != INVALID_HANDLE_VALUE) { ::CloseHandle(h_file_); h_file_ = INVALID_HANDLE_VALUE; }
#else
        if (data_) { ::munmap(const_cast<uint8_t*>(data_), mapped_size_); data_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        size_ = 0u;
        mapped_size_ = 0u;
        partial_mapped_ = false;
    }

    const uint8_t* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    size_t mapped_bytes() const noexcept { return mapped_size_; }
    bool is_partial_mapped() const noexcept { return partial_mapped_; }

private:
    void move_from(MgMappedFile&& o) noexcept {
        data_ = o.data_; o.data_ = nullptr;
        size_ = o.size_; o.size_ = 0u;
        mapped_size_ = o.mapped_size_; o.mapped_size_ = 0u;
        partial_mapped_ = o.partial_mapped_; o.partial_mapped_ = false;
#if defined(_WIN32)
        h_file_ = o.h_file_; o.h_file_ = INVALID_HANDLE_VALUE;
        h_map_ = o.h_map_; o.h_map_ = nullptr;
#else
        fd_ = o.fd_; o.fd_ = -1;
#endif
    }

    const uint8_t* data_ = nullptr;
    size_t size_ = 0u;
    size_t mapped_size_ = 0u;
    bool partial_mapped_ = false;
#if defined(_WIN32)
    HANDLE h_file_ = INVALID_HANDLE_VALUE;
    HANDLE h_map_ = nullptr;
#else
    int fd_ = -1;
#endif
};

class MgGgufModel {
public:
    bool load(const std::string& path, std::string& err) {
        close();
        if (!map_.open(path, err)) return false;

        const uint8_t* base = map_.data();
        const size_t fsize = map_.size();
        size_t off = 0u;

        auto need = [&](size_t n) -> bool {
            if (off > fsize || n > fsize - off) {
                err = "GGUF truncated while reading header";
                return false;
            }
            return true;
        };
        auto read_u32 = [&](uint32_t& out) -> bool {
            if (!need(4u)) return false;
            std::memcpy(&out, base + off, 4u);
            off += 4u;
            return true;
        };
        auto read_u64 = [&](uint64_t& out) -> bool {
            if (!need(8u)) return false;
            std::memcpy(&out, base + off, 8u);
            off += 8u;
            return true;
        };
        auto read_f32 = [&](float& out) -> bool {
            if (!need(4u)) return false;
            std::memcpy(&out, base + off, 4u);
            off += 4u;
            return true;
        };
        auto read_str = [&](std::string& out) -> bool {
            uint64_t len = 0u;
            if (!read_u64(len)) return false;
            if (len > (64ull << 20) || !need(static_cast<size_t>(len))) {
                err = "invalid GGUF string length";
                return false;
            }
            out.assign(reinterpret_cast<const char*>(base + off), static_cast<size_t>(len));
            off += static_cast<size_t>(len);
            return true;
        };

        auto scalar_size = [](uint32_t vt) -> size_t {
            switch (vt) {
                case 0u: case 1u: case 7u: return 1u;
                case 2u: case 3u: return 2u;
                case 4u: case 5u: case 6u: return 4u;
                case 10u: case 11u: case 12u: return 8u;
                default: return 0u;
            }
        };

        if (!need(24u)) return false;
        if (std::memcmp(base, "GGUF", 4u) != 0) {
            err = "invalid GGUF magic";
            return false;
        }
        off = 4u;
        uint32_t ver = 0u;
        uint64_t n_tensors = 0u, n_kv = 0u;
        if (!read_u32(ver) || !read_u64(n_tensors) || !read_u64(n_kv)) return false;
        if (ver != 2u && ver != 3u) {
            err = "unsupported GGUF version";
            return false;
        }

        uint64_t alignment = 32u;
        std::vector<bool> swa_pattern;
        bool has_swa_pattern = false;
        uint64_t vocab_from_tokens = 0u;

        auto read_int_any = [&](uint32_t vt, int64_t& out) -> bool {
            if (vt == 4u) { uint32_t v = 0u; if (!read_u32(v)) return false; out = static_cast<int64_t>(v); return true; }
            if (vt == 5u) { uint32_t v = 0u; if (!read_u32(v)) return false; out = static_cast<int64_t>(static_cast<int32_t>(v)); return true; }
            if (vt == 10u) { uint64_t v = 0u; if (!read_u64(v)) return false; out = static_cast<int64_t>(v); return true; }
            if (vt == 11u) { uint64_t v = 0u; if (!read_u64(v)) return false; out = static_cast<int64_t>(v); return true; }
            return false;
        };

        auto skip_val = [&](uint32_t vt) -> bool {
            if (vt == 8u) {
                uint64_t len = 0u;
                if (!read_u64(len) || !need(static_cast<size_t>(len))) return false;
                off += static_cast<size_t>(len);
                return true;
            }
            if (vt == 9u) {
                uint32_t et = 0u;
                uint64_t cnt = 0u;
                if (!read_u32(et) || !read_u64(cnt)) return false;
                if (et == 8u) {
                    for (uint64_t i = 0u; i < cnt; ++i) {
                        uint64_t sl = 0u;
                        if (!read_u64(sl) || !need(static_cast<size_t>(sl))) return false;
                        off += static_cast<size_t>(sl);
                    }
                    return true;
                }
                const size_t esz = scalar_size(et);
                if (esz == 0u || cnt > (fsize / esz) || !need(static_cast<size_t>(cnt) * esz)) return false;
                off += static_cast<size_t>(cnt) * esz;
                return true;
            }
            const size_t sz = scalar_size(vt);
            if (sz == 0u || !need(sz)) return false;
            off += sz;
            return true;
        };

        auto suffix_match = [](const std::string& k, std::string_view suf) -> bool {
            for (std::string_view p : {std::string_view("muse-glimmer."), std::string_view("muse_glimmer.")}) {
                if (k.size() == p.size() + suf.size() &&
                    std::string_view(k).substr(0, p.size()) == p &&
                    std::string_view(k).substr(p.size()) == suf) {
                    return true;
                }
            }
            return false;
        };

        cfg_ = MgModelConfig{};
        for (uint64_t i = 0u; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0u;
            if (!read_str(key) || !read_u32(vt)) return false;

            if (key == "general.architecture" && vt == 8u) {
                if (!read_str(cfg_.architecture)) return false;
            } else if (key == "general.alignment") {
                int64_t v = 32;
                if (!read_int_any(vt, v)) { if (!skip_val(vt)) return false; }
                else if (v > 0) alignment = static_cast<uint64_t>(v);
            } else if (suffix_match(key, "block_count")) {
                int64_t v = 0; if (!read_int_any(vt, v)) return false; cfg_.num_hidden_layers = static_cast<uint32_t>(v);
            } else if (suffix_match(key, "embedding_length")) {
                int64_t v = 0; if (!read_int_any(vt, v)) return false; cfg_.hidden_size = static_cast<uint32_t>(v);
            } else if (suffix_match(key, "feed_forward_length")) {
                int64_t v = 0; if (!read_int_any(vt, v)) return false; cfg_.intermediate_size = static_cast<uint32_t>(v);
            } else if (suffix_match(key, "attention.head_count")) {
                int64_t v = 0; if (!read_int_any(vt, v)) return false; cfg_.num_attention_heads = static_cast<uint32_t>(v);
            } else if (suffix_match(key, "attention.head_count_kv")) {
                int64_t v = 0; if (!read_int_any(vt, v)) return false; cfg_.num_key_value_heads = static_cast<uint32_t>(v);
            } else if (suffix_match(key, "attention.key_length")) {
                int64_t v = 0; if (!read_int_any(vt, v)) return false; cfg_.head_dim = static_cast<uint32_t>(v);
            } else if (suffix_match(key, "attention.sliding_window")) {
                int64_t v = 0; if (!read_int_any(vt, v)) return false; cfg_.sliding_window = static_cast<uint32_t>(v);
            } else if (suffix_match(key, "context_length")) {
                int64_t v = 0; if (!read_int_any(vt, v)) return false; cfg_.max_position_embeddings = static_cast<uint32_t>(v);
            } else if (suffix_match(key, "rope.freq_base") && vt == 6u) {
                if (!read_f32(cfg_.rope_theta)) return false;
            } else if (suffix_match(key, "attention.layer_norm_rms_epsilon") && vt == 6u) {
                if (!read_f32(cfg_.rms_norm_eps)) return false;
            } else if (suffix_match(key, "final_logit_softcapping") && vt == 6u) {
                if (!read_f32(cfg_.final_logit_softcapping)) return false;
            } else if (suffix_match(key, "logit_scale") && vt == 6u) {
                if (!read_f32(cfg_.logit_scale)) return false;
            } else if (suffix_match(key, "attention.sliding_window_pattern") && vt == 9u) {
                uint32_t et = 0u; uint64_t cnt = 0u;
                if (!read_u32(et) || !read_u64(cnt)) return false;
                if (et == 7u && cnt <= 256u && need(static_cast<size_t>(cnt))) {
                    swa_pattern.resize(static_cast<size_t>(cnt));
                    for (uint64_t j = 0u; j < cnt; ++j) swa_pattern[j] = (base[off + j] != 0u);
                    off += static_cast<size_t>(cnt);
                    has_swa_pattern = true;
                } else {
                    const size_t esz = scalar_size(et);
                    if (esz == 0u || !need(static_cast<size_t>(cnt) * esz)) return false;
                    off += static_cast<size_t>(cnt) * esz;
                }
            } else if (key == "tokenizer.ggml.tokens" && vt == 9u) {
                uint32_t et = 0u; uint64_t cnt = 0u;
                if (!read_u32(et) || !read_u64(cnt)) return false;
                vocab_from_tokens = cnt;
                if (et == 8u) {
                    for (uint64_t j = 0u; j < cnt; ++j) {
                        uint64_t sl = 0u;
                        if (!read_u64(sl) || !need(static_cast<size_t>(sl))) return false;
                        off += static_cast<size_t>(sl);
                    }
                } else {
                    const size_t esz = scalar_size(et);
                    if (esz == 0u || !need(static_cast<size_t>(cnt) * esz)) return false;
                    off += static_cast<size_t>(cnt) * esz;
                }
            } else if (key == "tokenizer.ggml.bos_token_id") {
                int64_t v = 0; if (!read_int_any(vt, v)) { if (!skip_val(vt)) return false; } else cfg_.bos_token_id = static_cast<int32_t>(v);
            } else if (key == "tokenizer.ggml.eos_token_id") {
                int64_t v = 0; if (!read_int_any(vt, v)) { if (!skip_val(vt)) return false; } else cfg_.eos_token_id = static_cast<int32_t>(v);
            } else if (key == "tokenizer.ggml.eot_token_id") {
                int64_t v = 0; if (!read_int_any(vt, v)) { if (!skip_val(vt)) return false; } else cfg_.eot_token_id = static_cast<int32_t>(v);
            } else if (key == "tokenizer.ggml.padding_token_id") {
                int64_t v = 0; if (!read_int_any(vt, v)) { if (!skip_val(vt)) return false; } else cfg_.pad_token_id = static_cast<int32_t>(v);
            } else {
                if (!skip_val(vt)) return false;
            }
        }

        if (has_swa_pattern) {
            cfg_.apply_swa_pattern(swa_pattern);
        } else {
            cfg_.init_default_layer_schedule();
        }

        // Read tensor directory
        struct RawTensorDesc {
            std::string name;
            uint32_t n_dims = 0u;
            uint64_t ne[4] = {1u, 1u, 1u, 1u};
            uint32_t gtype = 0u;
            uint64_t rel_off = 0u;
        };
        std::vector<RawTensorDesc> rts;
        rts.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t ti = 0u; ti < n_tensors; ++ti) {
            RawTensorDesc td{};
            if (!read_str(td.name) || !read_u32(td.n_dims)) return false;
            if (td.n_dims == 0u || td.n_dims > 4u) {
                err = "invalid tensor n_dims for " + td.name;
                return false;
            }
            for (uint32_t d = 0u; d < td.n_dims; ++d) {
                if (!read_u64(td.ne[d])) return false;
            }
            if (!read_u32(td.gtype) || !read_u64(td.rel_off)) return false;
            rts.push_back(std::move(td));
        }

        const size_t data_off = static_cast<size_t>(((off + alignment - 1u) / alignment) * alignment);
        if (data_off > fsize) {
            err = "GGUF data_offset exceeds file size";
            return false;
        }

        tensors_.clear();
        tensors_.reserve(rts.size());
        for (const auto& td : rts) {
            const size_t rb = mg_ggml_row_bytes(td.gtype, td.ne[0]);
            if (rb == 0u) {
                err = "unsupported GGML type " + std::to_string(td.gtype) + " or unaligned ne0 for tensor " + td.name;
                return false;
            }
            const uint64_t rows = td.ne[1] * td.ne[2] * td.ne[3];
            const size_t nb = rb * static_cast<size_t>(rows);
            const size_t abs_off = data_off + static_cast<size_t>(td.rel_off);
            if (abs_off > fsize || nb > fsize - abs_off) {
                err = "tensor out of file bounds: " + td.name;
                return false;
            }
            MgTensorView tv{};
            tv.name = td.name;
            tv.data = base + abs_off;
            tv.nbytes = nb;
            tv.row_bytes = rb;
            tv.file_offset = abs_off;
            tv.gtype = td.gtype;
            tv.n_dims = td.n_dims;
            for (int d = 0; d < 4; ++d) tv.ne[d] = td.ne[d];
            tensors_.emplace(tv.name, std::move(tv));
        }

        // Infer vocab_size if not in tokenizer metadata
        if (vocab_from_tokens > 0u) {
            cfg_.vocab_size = static_cast<uint32_t>(vocab_from_tokens);
        } else if (auto it = tensors_.find("token_embd.weight"); it != tensors_.end() && it->second.n_dims >= 2u) {
            cfg_.vocab_size = static_cast<uint32_t>(it->second.ne[1]);
        }

        if (!cfg_.validate(err, false)) return false;

        // Resolve canonical tensors
        auto req_tensor = [&](const std::string& name, uint64_t e0, uint64_t e1, MgTensorView& out) -> bool {
            auto it = tensors_.find(name);
            if (it == tensors_.end()) {
                err = "missing required tensor: " + name;
                return false;
            }
            const auto& tv = it->second;
            if (tv.ne[0] != e0 || tv.ne[1] != e1) {
                err = "tensor shape mismatch for " + name + " (got [" +
                      std::to_string(tv.ne[0]) + "," + std::to_string(tv.ne[1]) + "], expected [" +
                      std::to_string(e0) + "," + std::to_string(e1) + "])";
                return false;
            }
            out = tv;
            return true;
        };

        if (!req_tensor("token_embd.weight", cfg_.hidden_size, cfg_.vocab_size, token_embd_)) return false;
        if (!req_tensor("output_norm.weight", cfg_.hidden_size, 1u, output_norm_)) return false;
        if (!req_tensor("output.weight", cfg_.hidden_size, cfg_.vocab_size, output_head_)) return false;

        layers_.clear();
        layers_.resize(cfg_.num_hidden_layers);
        const uint64_t D = cfg_.hidden_size;
        const uint64_t FF = cfg_.intermediate_size;
        const uint64_t QD = cfg_.q_dim();
        const uint64_t KVD = cfg_.kv_dim();
        const uint64_t HD = cfg_.head_dim;

        for (uint32_t il = 0u; il < cfg_.num_hidden_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            auto& L = layers_[il];
            if (!req_tensor(p + "attn_norm.weight", D, 1u, L.attn_norm)) return false;
            if (!req_tensor(p + "post_attention_norm.weight", D, 1u, L.post_attention_norm)) return false;
            if (!req_tensor(p + "attn_q.weight", D, QD, L.attn_q)) return false;
            if (!req_tensor(p + "attn_k.weight", D, KVD, L.attn_k)) return false;
            if (!req_tensor(p + "attn_v.weight", D, KVD, L.attn_v)) return false;
            if (!req_tensor(p + "attn_output.weight", QD, D, L.attn_output)) return false;
            if (!req_tensor(p + "attn_gate.weight", D, QD, L.attn_gate)) return false;
            if (!req_tensor(p + "ffn_norm.weight", D, 1u, L.ffn_norm)) return false;
            if (!req_tensor(p + "post_ffw_norm.weight", D, 1u, L.post_ffw_norm)) return false;
            if (!req_tensor(p + "ffn_gate.weight", D, FF, L.ffn_gate)) return false;
            if (!req_tensor(p + "ffn_up.weight", D, FF, L.ffn_up)) return false;
            if (!req_tensor(p + "ffn_down.weight", FF, D, L.ffn_down)) return false;

            // Optional synthesized QK-norm tensors (expected in Unsloth/llama.cpp GGUFs)
            if (auto itq = tensors_.find(p + "attn_q_norm.weight"); itq != tensors_.end()) {
                if (itq->second.ne[0] != HD) {
                    err = "attn_q_norm dim mismatch at layer " + std::to_string(il);
                    return false;
                }
                L.attn_q_norm = itq->second;
            }
            if (auto itk = tensors_.find(p + "attn_k_norm.weight"); itk != tensors_.end()) {
                if (itk->second.ne[0] != HD) {
                    err = "attn_k_norm dim mismatch at layer " + std::to_string(il);
                    return false;
                }
                L.attn_k_norm = itk->second;
            }
        }

        // Measure total weight bytes for diagnostics
        total_weight_bytes_ = token_embd_.nbytes + output_norm_.nbytes + output_head_.nbytes;
        for (const auto& L : layers_) {
            total_weight_bytes_ += L.attn_norm.nbytes + L.post_attention_norm.nbytes +
                                   L.attn_q.nbytes + L.attn_k.nbytes + L.attn_v.nbytes +
                                   L.attn_output.nbytes + L.attn_gate.nbytes +
                                   L.attn_q_norm.nbytes + L.attn_k_norm.nbytes +
                                   L.ffn_norm.nbytes + L.post_ffw_norm.nbytes +
                                   L.ffn_gate.nbytes + L.ffn_up.nbytes + L.ffn_down.nbytes;
        }
        loaded_ = true;
        return true;
    }

    /// Phase MG-6C: On UMA systems, unmap the full GGUF view after all device weights are uploaded
    /// and remap only the 64KiB-aligned `token_embd.weight` subrange to eliminate ~9-11 GiB double residency.
    bool release_device_uploaded_mmap_on_uma(std::string& err) noexcept {
        if (!loaded_ || !token_embd_.valid()) {
            err = "model not loaded or token_embd invalid";
            return false;
        }
        if (map_.is_partial_mapped()) return true;
        size_t view_delta = 0u;
        if (!map_.remap_subrange(token_embd_.file_offset, token_embd_.nbytes, view_delta, err)) {
            return false;
        }
        // Invalidate all host pointers that were uploaded to GPU to prevent any accidental stale dereference.
        for (auto& kv : tensors_) kv.second.data = nullptr;
        output_norm_.data = nullptr;
        output_head_.data = nullptr;
        for (auto& L : layers_) {
            L.attn_norm.data = nullptr;
            L.post_attention_norm.data = nullptr;
            L.attn_q.data = nullptr;
            L.attn_k.data = nullptr;
            L.attn_v.data = nullptr;
            L.attn_output.data = nullptr;
            L.attn_gate.data = nullptr;
            L.attn_q_norm.data = nullptr;
            L.attn_k_norm.data = nullptr;
            L.ffn_norm.data = nullptr;
            L.post_ffw_norm.data = nullptr;
            L.ffn_gate.data = nullptr;
            L.ffn_up.data = nullptr;
            L.ffn_down.data = nullptr;
        }
        token_embd_.data = map_.data() + view_delta;
        if (auto it = tensors_.find("token_embd.weight"); it != tensors_.end()) {
            it->second.data = token_embd_.data;
        }
        return true;
    }

    bool is_uma_partial_mapped() const noexcept { return map_.is_partial_mapped(); }
    size_t mapped_bytes() const noexcept { return map_.mapped_bytes(); }
    size_t file_size_bytes() const noexcept { return map_.size(); }

    void close() noexcept {
        loaded_ = false;
        layers_.clear();
        tensors_.clear();
        map_.close();
        total_weight_bytes_ = 0u;
    }

    bool is_loaded() const noexcept { return loaded_; }
    const MgModelConfig& config() const noexcept { return cfg_; }
    const MgTensorView& token_embd() const noexcept { return token_embd_; }
    const MgTensorView& output_norm() const noexcept { return output_norm_; }
    const MgTensorView& output_head() const noexcept { return output_head_; }
    const std::vector<MgLayerHostViews>& layers() const noexcept { return layers_; }
    size_t tensor_count() const noexcept { return tensors_.size(); }
    uint64_t total_weight_bytes() const noexcept { return total_weight_bytes_; }

    /// Extracts a 1D norm tensor into FP32 while preserving exact bf16(1+w) bits already stored in GGUF.
    static bool extract_1d_f32(const MgTensorView& tv, std::vector<float>& out) {
        if (!tv.valid()) return false;
        const uint32_t n = static_cast<uint32_t>(tv.ne[0]);
        out.resize(n);
        return mg_dequantize_row_cpu(tv.data, tv.gtype, n, out.data());
    }

private:
    bool loaded_ = false;
    MgMappedFile map_;
    MgModelConfig cfg_;
    MgTensorView token_embd_;
    MgTensorView output_norm_;
    MgTensorView output_head_;
    std::vector<MgLayerHostViews> layers_;
    std::unordered_map<std::string, MgTensorView> tensors_;
    uint64_t total_weight_bytes_ = 0u;
};

} // namespace archi_mg
