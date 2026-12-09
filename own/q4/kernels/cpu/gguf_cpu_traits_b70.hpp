// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cpu/gguf_cpu_traits_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cpu/gguf_cpu_traits_b70.hpp - Phase 23: the CPU type traits of the GGUF block formats, written from the
// format specification alone (block layouts and codebooks: ../iq_ggml_grids_mit.hpp).  Pure MIT, host-only, header only,
// no external library: this replaces the type-traits table an external CPU math library used to provide.
//
// What it answers, per GGUF type id (the plain numbers of the GGUF type enumeration):
//   blck_size / type_size / row_size      the block geometry
//   has_dot / dot_type / dot_fn           the scalar reference dot product of a weight row against a quantized activation
//                                         row (Q8_0 / Q8_1 / Q8_K / F32 / F16 / BF16, whichever dot_type names)
//   has_from_float / from_float           the activation quantizers (F32, F16, BF16, Q8_0, Q8_1, Q8_K)
//   has_to_float / to_float               the row decoders of all 25 types
// An unknown or out-of-range type id is answered with zero sizes and false flags (never a division by zero).
//
// The dot products are the integer form of the formats: integer sums of weight x activation values, then scaled by the
// block scales (K-quant / i-quant: one activation block of 256 values with 16 group sums, Q8_K).  The AVX2 / AVX-512
// kernels next to this file are the fast paths; these loops are the portable reference behind them (any ISA, any CPU).
#pragma once

#include "cpu_common_b70.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace own::cpu::traits {

inline constexpr int kTypeCount = 48;

using DotFn = void (*)(int n, float* s, std::size_t bs, const void* vx, std::size_t bx, const void* vy, std::size_t by, int nrc);

inline void cpu_init() noexcept {}

// ---- the type ids ----
namespace ty {
inline constexpr int F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9, Q2_K = 10, Q3_K = 11,
                     Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19,
                     IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, BF16 = 30, Q2_0 = 42;
}  // namespace ty

namespace detail {

struct Meta {
    int blck;       // values per block (0: unknown type)
    int size;       // bytes per block
    int dot_type;   // the activation type its dot product takes (-1: not a weight type)
};

constexpr Meta meta(int t) noexcept {
    switch (t) {
        case ty::F32: return {1, 4, ty::F32};
        case ty::F16: return {1, 2, ty::F16};
        case ty::Q4_0: return {32, (int) sizeof(block_q4_0), ty::Q8_0};
        case ty::Q4_1: return {32, (int) sizeof(block_q4_1), ty::Q8_1};
        case ty::Q5_0: return {32, (int) sizeof(block_q5_0), ty::Q8_0};
        case ty::Q5_1: return {32, (int) sizeof(block_q5_1), ty::Q8_1};
        case ty::Q8_0: return {32, (int) sizeof(block_q8_0), ty::Q8_0};
        case ty::Q8_1: return {32, (int) sizeof(block_q8_1), -1};
        case ty::Q2_K: return {256, (int) sizeof(block_q2_K), ty::Q8_K};
        case ty::Q3_K: return {256, (int) sizeof(block_q3_K), ty::Q8_K};
        case ty::Q4_K: return {256, (int) sizeof(block_q4_K), ty::Q8_K};
        case ty::Q5_K: return {256, (int) sizeof(block_q5_K), ty::Q8_K};
        case ty::Q6_K: return {256, (int) sizeof(block_q6_K), ty::Q8_K};
        case ty::Q8_K: return {256, (int) sizeof(block_q8_K), -1};
        case ty::IQ2_XXS: return {256, (int) sizeof(block_iq2_xxs), ty::Q8_K};
        case ty::IQ2_XS: return {256, (int) sizeof(block_iq2_xs), ty::Q8_K};
        case ty::IQ3_XXS: return {256, (int) sizeof(block_iq3_xxs), ty::Q8_K};
        case ty::IQ1_S: return {256, (int) sizeof(block_iq1_s), ty::Q8_K};
        case ty::IQ4_NL: return {32, (int) sizeof(block_iq4_nl), ty::Q8_0};
        case ty::IQ3_S: return {256, (int) sizeof(block_iq3_s), ty::Q8_K};
        case ty::IQ2_S: return {256, (int) sizeof(block_iq2_s), ty::Q8_K};
        case ty::IQ4_XS: return {256, (int) sizeof(block_iq4_xs), ty::Q8_K};
        case ty::IQ1_M: return {256, (int) sizeof(block_iq1_m), ty::Q8_K};
        case ty::BF16: return {1, 2, ty::BF16};
        case ty::Q2_0: return {64, (int) sizeof(block_q2_0), ty::Q8_0};
        default: return {0, 0, -1};
    }
}

static_assert(meta(ty::Q4_0).size == 18 && meta(ty::Q4_1).size == 20 && meta(ty::Q5_0).size == 22 &&
              meta(ty::Q5_1).size == 24 && meta(ty::Q8_0).size == 34 && meta(ty::Q8_1).size == 36 &&
              meta(ty::Q2_K).size == 84 && meta(ty::Q3_K).size == 110 && meta(ty::Q4_K).size == 144 &&
              meta(ty::Q5_K).size == 176 && meta(ty::Q6_K).size == 210 && meta(ty::Q8_K).size == 292 &&
              meta(ty::IQ2_XXS).size == 66 && meta(ty::IQ2_XS).size == 74 && meta(ty::IQ3_XXS).size == 98 &&
              meta(ty::IQ1_S).size == 50 && meta(ty::IQ4_NL).size == 18 && meta(ty::IQ3_S).size == 110 &&
              meta(ty::IQ2_S).size == 82 && meta(ty::IQ4_XS).size == 136 && meta(ty::IQ1_M).size == 56 &&
              meta(ty::Q2_0).size == 18, "GGUF block sizes");

constexpr bool has_meta(int t) noexcept { return t >= 0 && t < kTypeCount && meta(t).blck > 0; }

// A half-precision field of a block (a plain 16-bit word on the host), widened exactly.
template <class H>
inline float hf(const H& h) noexcept {
    std::uint16_t u;
    std::memcpy(&u, &h, sizeof u);
    return h2f_strict(u);
}

inline std::uint32_t ld32(const void* p) noexcept { std::uint32_t v; std::memcpy(&v, p, 4); return v; }
inline std::uint16_t ld16(const void* p) noexcept { std::uint16_t v; std::memcpy(&v, p, 2); return v; }

// ---------------------------------------------------------------------------------------------------------------------
// The K-quants and i-quants (256-value blocks) decode into one common shape, so the row decoder and the dot product
// each exist once:   value[i] = dl[g] * (w[i] + delta[g]) - ml[g]      g = i / 8 (a group of 8 values)
//                    dot with a Q8_K block: dmul * yd * sum_g sc[g] * (sum_i w[i] q[i] + delta[g] * sum_i q[i])
//                                           - dmin * yd * sum_g mn[g] * sum_i q[i]
// where sc[g] is the integer scale (dl = dmul * sc up to float rounding) and mn[g] the integer minimum (ml = dmin * mn).
// ---------------------------------------------------------------------------------------------------------------------
struct Dec {
    std::int8_t w[256];
    int sc[32];
    int mn[32];
    float dl[32];
    float ml[32];
    float dt[32];
    float dmul;
    float dmin;
};

inline void dec_begin(Dec& D) noexcept {
    std::memset(D.mn, 0, sizeof D.mn);
    std::memset(D.ml, 0, sizeof D.ml);
    std::memset(D.dt, 0, sizeof D.dt);
    D.dmul = 0.f;
    D.dmin = 0.f;
}

inline void dec_group(Dec& D, int g, int sc, float dl) noexcept { D.sc[g] = sc; D.dl[g] = dl; }

inline void dec_min(Dec& D, int g, int mn, float ml) noexcept { D.mn[g] = mn; D.ml[g] = ml; }

inline std::int8_t sgn(std::uint8_t signs, int j, unsigned v) noexcept {
    return (std::int8_t) ((signs & kmask_iq2xs[j]) ? -(int) v : (int) v);
}

inline void dec_q2_K(const block_q2_K& b, Dec& D) noexcept {
    dec_begin(D);
    const float d = hf(b.data.d), min = hf(b.data.dmin);
    D.dmul = d;
    D.dmin = min;
    const std::uint8_t* q = b.qs;
    int is = 0, pos = 0;
    for (int n = 0; n < QK_K; n += 128) {
        for (int j = 0; j < 4; ++j) {
            for (int h = 0; h < 2; ++h) {
                const int sc = b.scales[is++];
                const float dl = d * (sc & 0xF), ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) D.w[pos + l] = (std::int8_t) ((q[l + 16 * h] >> (2 * j)) & 3);
                for (int g = pos / 8; g < pos / 8 + 2; ++g) {
                    dec_group(D, g, sc & 0xF, dl);
                    dec_min(D, g, sc >> 4, ml);
                }
                pos += 16;
            }
        }
        q += 32;
    }
}

inline void dec_q3_K(const block_q3_K& b, Dec& D) noexcept {
    dec_begin(D);
    const std::uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    std::uint32_t aux[4];
    std::memcpy(aux, b.scales, 12);
    const std::uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    std::int8_t scales[16];
    std::memcpy(scales, aux, 16);
    const float d_all = hf(b.d);
    D.dmul = d_all;
    const std::uint8_t* q = b.qs;
    std::uint8_t m = 1;
    int is = 0, pos = 0;
    for (int n = 0; n < QK_K; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            for (int h = 0; h < 2; ++h) {
                const int sc = scales[is++] - 32;
                const float dl = d_all * sc;
                for (int l = 0; l < 16; ++l)
                    D.w[pos + l] = (std::int8_t) (((q[l + 16 * h] >> shift) & 3) - ((b.hmask[l + 16 * h] & m) ? 0 : 4));
                for (int g = pos / 8; g < pos / 8 + 2; ++g) dec_group(D, g, sc, dl);
                pos += 16;
            }
            shift += 2;
            m = (std::uint8_t) (m << 1);
        }
        q += 32;
    }
}

// the 6-bit scale and minimum j (0..7) of a Q4_K / Q5_K block
inline void scale_min_k4(int j, const std::uint8_t* q, int& d, int& m) noexcept {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline void dec_q4_K(const block_q4_K& b, Dec& D) noexcept {
    dec_begin(D);
    const float d = hf(b.data.d), min = hf(b.data.dmin);
    D.dmul = d;
    D.dmin = min;
    const std::uint8_t* q = b.qs;
    int is = 0, pos = 0;
    for (int j = 0; j < QK_K; j += 64) {
        for (int h = 0; h < 2; ++h) {
            int sc, m;
            scale_min_k4(is + h, b.scales, sc, m);
            const float dd = d * sc, mm = min * m;
            for (int l = 0; l < 32; ++l) D.w[pos + l] = (std::int8_t) (h == 0 ? (q[l] & 0xF) : (q[l] >> 4));
            for (int g = pos / 8; g < pos / 8 + 4; ++g) {
                dec_group(D, g, sc, dd);
                dec_min(D, g, m, mm);
            }
            pos += 32;
        }
        q += 32;
        is += 2;
    }
}

inline void dec_q5_K(const block_q5_K& b, Dec& D) noexcept {
    dec_begin(D);
    const float d = hf(b.data.d), min = hf(b.data.dmin);
    D.dmul = d;
    D.dmin = min;
    const std::uint8_t* ql = b.qs;
    const std::uint8_t* qh = b.qh;
    int is = 0, pos = 0;
    std::uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
        for (int h = 0; h < 2; ++h) {
            int sc, m;
            scale_min_k4(is + h, b.scales, sc, m);
            const float dd = d * sc, mm = min * m;
            const std::uint8_t u = h == 0 ? u1 : u2;
            for (int l = 0; l < 32; ++l)
                D.w[pos + l] = (std::int8_t) ((h == 0 ? (ql[l] & 0xF) : (ql[l] >> 4)) + ((qh[l] & u) ? 16 : 0));
            for (int g = pos / 8; g < pos / 8 + 4; ++g) {
                dec_group(D, g, sc, dd);
                dec_min(D, g, m, mm);
            }
            pos += 32;
        }
        ql += 32;
        is += 2;
        u1 = (std::uint8_t) (u1 << 2);
        u2 = (std::uint8_t) (u2 << 2);
    }
}

inline void dec_q6_K(const block_q6_K& b, Dec& D) noexcept {
    dec_begin(D);
    const float d = hf(b.d);
    D.dmul = d;
    const std::uint8_t* ql = b.ql;
    const std::uint8_t* qh = b.qh;
    for (int n = 0; n < QK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            D.w[n + l + 0] = (std::int8_t) (((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
            D.w[n + l + 32] = (std::int8_t) (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
            D.w[n + l + 64] = (std::int8_t) (((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            D.w[n + l + 96] = (std::int8_t) (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        }
        ql += 64;
        qh += 32;
    }
    for (int g = 0; g < 32; ++g) dec_group(D, g, b.scales[g / 2], d * (float) b.scales[g / 2]);
}

inline void dec_iq2_xxs(const block_iq2_xxs& b, Dec& D) noexcept {
    dec_begin(D);
    const float d = hf(b.d);
    D.dmul = 0.125f * d;
    const std::uint8_t* qs = reinterpret_cast<const std::uint8_t*>(b.qs);
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        std::uint32_t aux32[2];
        std::memcpy(aux32, qs + 8 * ib32, 8);
        const std::uint8_t* aux8 = reinterpret_cast<const std::uint8_t*>(aux32);
        const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
        const int ls = (int) (2 * (aux32[1] >> 28) + 1);
        for (int l = 0; l < 4; ++l) {
            const std::uint64_t grid = iq2xxs_grid[aux8[l]];
            const std::uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
            for (int j = 0; j < 8; ++j) D.w[32 * ib32 + 8 * l + j] = sgn(signs, j, (unsigned) ((grid >> (8 * j)) & 0xFF));
            dec_group(D, 4 * ib32 + l, ls, db);
        }
    }
}

inline void dec_iq2_xs(const block_iq2_xs& b, Dec& D) noexcept {
    dec_begin(D);
    const float d = hf(b.d);
    D.dmul = 0.125f * d;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        const int nib[2] = {b.scales[ib32] & 0xf, b.scales[ib32] >> 4};
        const float db[2] = {d * (0.5f + nib[0]) * 0.25f, d * (0.5f + nib[1]) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const std::uint16_t v = ld16(b.qs + 4 * ib32 + l);
            const std::uint64_t grid = iq2xs_grid[v & 511];
            const std::uint8_t signs = ksigns_iq2xs[v >> 9];
            for (int j = 0; j < 8; ++j) D.w[32 * ib32 + 8 * l + j] = sgn(signs, j, (unsigned) ((grid >> (8 * j)) & 0xFF));
            dec_group(D, 4 * ib32 + l, 2 * nib[l / 2] + 1, db[l / 2]);
        }
    }
}

inline void dec_iq2_s(const block_iq2_s& b, Dec& D) noexcept {
    dec_begin(D);
    const float d = hf(b.d);
    D.dmul = 0.125f * d;
    const std::uint8_t* qs = b.qs;
    const std::uint8_t* signs = b.qs + QK_K / 8;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        const int nib[2] = {b.scales[ib32] & 0xf, b.scales[ib32] >> 4};
        const float db[2] = {d * (0.5f + nib[0]) * 0.25f, d * (0.5f + nib[1]) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const std::uint64_t grid = iq2s_grid[qs[l] | (((unsigned) b.qh[ib32] << (8 - 2 * l)) & 0x300u)];
            for (int j = 0; j < 8; ++j) D.w[32 * ib32 + 8 * l + j] = sgn(signs[l], j, (unsigned) ((grid >> (8 * j)) & 0xFF));
            dec_group(D, 4 * ib32 + l, 2 * nib[l / 2] + 1, db[l / 2]);
        }
        qs += 4;
        signs += 4;
    }
}

inline void dec_iq3_xxs(const block_iq3_xxs& b, Dec& D) noexcept {
    dec_begin(D);
    const float d = hf(b.d);
    D.dmul = 0.25f * d;
    const std::uint8_t* qs = b.qs;
    const std::uint8_t* scales_and_signs = qs + QK_K / 4;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        const std::uint32_t aux32 = ld32(scales_and_signs + 4 * ib32);
        const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
        const int ls = (int) (2 * (aux32 >> 28) + 1);
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            const std::uint32_t g1 = iq3xxs_grid[qs[2 * l + 0]];
            const std::uint32_t g2 = iq3xxs_grid[qs[2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                D.w[32 * ib32 + 8 * l + j] = sgn(signs, j, (g1 >> (8 * j)) & 0xFF);
                D.w[32 * ib32 + 8 * l + j + 4] = sgn(signs, j + 4, (g2 >> (8 * j)) & 0xFF);
            }
            dec_group(D, 4 * ib32 + l, ls, db);
        }
        qs += 8;
    }
}

inline void dec_iq3_s(const block_iq3_s& b, Dec& D) noexcept {
    dec_begin(D);
    const float d = hf(b.d);
    D.dmul = d;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        const int nib = (ib32 & 1) ? (b.scales[ib32 / 2] >> 4) : (b.scales[ib32 / 2] & 0xf);
        const int ls = 1 + 2 * nib;
        const float db = d * ls;
        const std::uint8_t* qs = b.qs + 8 * ib32;
        const std::uint8_t* signs = b.signs + 4 * ib32;
        const unsigned qh = b.qh[ib32];
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256u)];
            const std::uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u)];
            for (int j = 0; j < 4; ++j) {
                D.w[32 * ib32 + 8 * l + j] = sgn(signs[l], j, (g1 >> (8 * j)) & 0xFF);
                D.w[32 * ib32 + 8 * l + j + 4] = sgn(signs[l], j + 4, (g2 >> (8 * j)) & 0xFF);
            }
            dec_group(D, 4 * ib32 + l, ls, db);
        }
    }
}

inline void iq1_grid(unsigned idx, std::int8_t* w) noexcept {
    const std::uint64_t g = iq1s_grid_from_gpu(iq1s_grid_gpu[idx]);
    for (int j = 0; j < 8; ++j) w[j] = (std::int8_t) (std::uint8_t) ((g >> (8 * j)) & 0xFF);
}

inline void dec_iq1_s(const block_iq1_s& b, Dec& D) noexcept {
    dec_begin(D);
    const float d = hf(b.d);
    D.dmul = d;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const unsigned qh = ld16(b.qh + ib);
        const int ls = (int) (2 * ((qh >> 12) & 7) + 1);
        const float dl = d * ls;
        const float delta = (qh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            iq1_grid(b.qs[4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8), D.w + 32 * ib + 8 * l);
            dec_group(D, 4 * ib + l, ls, dl);
            D.dt[4 * ib + l] = delta;
        }
    }
}

inline void dec_iq1_m(const block_iq1_m& b, Dec& D) noexcept {
    dec_begin(D);
    std::uint16_t sc[4];
    std::memcpy(sc, b.scales, 8);
    const std::uint16_t su = (std::uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = h2f_strict(su);
    D.dmul = d;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const int ls1 = (int) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        const int ls2 = (int) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        const std::uint8_t* qs = b.qs + 4 * ib;
        const std::uint8_t* qh = b.qh + 2 * ib;
        const unsigned idx[4] = {qs[0] | (((unsigned) qh[0] << 8) & 0x700u), qs[1] | (((unsigned) qh[0] << 4) & 0x700u),
                                 qs[2] | (((unsigned) qh[1] << 8) & 0x700u), qs[3] | (((unsigned) qh[1] << 4) & 0x700u)};
        const float delta[4] = {(qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA, (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA,
                                (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA, (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA};
        const float dl1 = d * ls1, dl2 = d * ls2;
        for (int l = 0; l < 4; ++l) {
            iq1_grid(idx[l], D.w + 32 * ib + 8 * l);
            dec_group(D, 4 * ib + l, l < 2 ? ls1 : ls2, l < 2 ? dl1 : dl2);
            D.dt[4 * ib + l] = delta[l];
        }
    }
}

inline void dec_iq4_xs(const block_iq4_xs& b, Dec& D) noexcept {
    dec_begin(D);
    const float d = hf(b.d);
    D.dmul = d;
    const std::uint16_t scales_h = ld16(&b.scales_h);
    const std::uint8_t* qs = b.qs;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const int ls = ((b.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (ls - 32);
        for (int j = 0; j < 16; ++j) {
            D.w[32 * ib + j] = kvalues_iq4nl[qs[j] & 0xf];
            D.w[32 * ib + j + 16] = kvalues_iq4nl[qs[j] >> 4];
        }
        for (int g = 4 * ib; g < 4 * ib + 4; ++g) dec_group(D, g, ls - 32, dl);
        qs += 16;
    }
}

template <int T> struct Block;
template <> struct Block<ty::Q2_K> { using type = block_q2_K; static void dec(const type& b, Dec& D) noexcept { dec_q2_K(b, D); } };
template <> struct Block<ty::Q3_K> { using type = block_q3_K; static void dec(const type& b, Dec& D) noexcept { dec_q3_K(b, D); } };
template <> struct Block<ty::Q4_K> { using type = block_q4_K; static void dec(const type& b, Dec& D) noexcept { dec_q4_K(b, D); } };
template <> struct Block<ty::Q5_K> { using type = block_q5_K; static void dec(const type& b, Dec& D) noexcept { dec_q5_K(b, D); } };
template <> struct Block<ty::Q6_K> { using type = block_q6_K; static void dec(const type& b, Dec& D) noexcept { dec_q6_K(b, D); } };
template <> struct Block<ty::IQ2_XXS> { using type = block_iq2_xxs; static void dec(const type& b, Dec& D) noexcept { dec_iq2_xxs(b, D); } };
template <> struct Block<ty::IQ2_XS> { using type = block_iq2_xs; static void dec(const type& b, Dec& D) noexcept { dec_iq2_xs(b, D); } };
template <> struct Block<ty::IQ2_S> { using type = block_iq2_s; static void dec(const type& b, Dec& D) noexcept { dec_iq2_s(b, D); } };
template <> struct Block<ty::IQ3_XXS> { using type = block_iq3_xxs; static void dec(const type& b, Dec& D) noexcept { dec_iq3_xxs(b, D); } };
template <> struct Block<ty::IQ3_S> { using type = block_iq3_s; static void dec(const type& b, Dec& D) noexcept { dec_iq3_s(b, D); } };
template <> struct Block<ty::IQ1_S> { using type = block_iq1_s; static void dec(const type& b, Dec& D) noexcept { dec_iq1_s(b, D); } };
template <> struct Block<ty::IQ1_M> { using type = block_iq1_m; static void dec(const type& b, Dec& D) noexcept { dec_iq1_m(b, D); } };
template <> struct Block<ty::IQ4_XS> { using type = block_iq4_xs; static void dec(const type& b, Dec& D) noexcept { dec_iq4_xs(b, D); } };

template <int T>
inline constexpr bool is_kiq = T == ty::Q2_K || T == ty::Q3_K || T == ty::Q4_K || T == ty::Q5_K || T == ty::Q6_K ||
                               T == ty::IQ2_XXS || T == ty::IQ2_XS || T == ty::IQ2_S || T == ty::IQ3_XXS ||
                               T == ty::IQ3_S || T == ty::IQ1_S || T == ty::IQ1_M || T == ty::IQ4_XS;

// ---- one 256-value block of a K / i-quant row against its Q8_K block ----
inline float kiq_block_dot(const Dec& D, const block_q8_K& y) noexcept {
    int isum = 0, msum = 0;
    float fd = 0.f;
    for (int g = 0; g < 32; ++g) {
        const std::int8_t* q = y.qs + 8 * g;
        const std::int8_t* w = D.w + 8 * g;
        int s = 0, qs8 = 0;
        for (int j = 0; j < 8; ++j) {
            s += (int) w[j] * (int) q[j];
            qs8 += q[j];
        }
        isum += D.sc[g] * s;
        msum += D.mn[g] * qs8;
        if (D.dt[g] != 0.f) fd += (float) (D.sc[g] * qs8) * D.dt[g];
    }
    return D.dmul * y.d * ((float) isum + fd) - D.dmin * y.d * (float) msum;
}

// ---------------------------------------------------------------------------------------------------------------------
// vec_dot of one row: n values of weight type T (row x) against the activation row y of that type's dot_type
// ---------------------------------------------------------------------------------------------------------------------
template <int T>
inline float row_dot(int n, const std::uint8_t* x, const std::uint8_t* y) noexcept {
    if constexpr (is_kiq<T>) {
        using B = typename Block<T>::type;
        const int nb = n / QK_K;
        const B* bx = reinterpret_cast<const B*>(x);
        const block_q8_K* by = reinterpret_cast<const block_q8_K*>(y);
        Dec D;
        float sumf = 0.f;
        for (int i = 0; i < nb; ++i) {
            Block<T>::dec(bx[i], D);
            sumf += kiq_block_dot(D, by[i]);
        }
        return sumf;
    } else if constexpr (T == ty::Q4_0 || T == ty::Q5_0 || T == ty::Q8_0 || T == ty::IQ4_NL) {
        using B = std::conditional_t<T == ty::Q4_0, block_q4_0,
                  std::conditional_t<T == ty::Q5_0, block_q5_0, std::conditional_t<T == ty::Q8_0, block_q8_0, block_iq4_nl>>>;
        const int nb = n / 32;
        const B* bx = reinterpret_cast<const B*>(x);
        const block_q8_0* by = reinterpret_cast<const block_q8_0*>(y);
        float sumf = 0.f;
        for (int i = 0; i < nb; ++i) {
            int sumi = 0;
            if constexpr (T == ty::Q8_0) {
                for (int j = 0; j < 32; ++j) sumi += (int) bx[i].qs[j] * (int) by[i].qs[j];
            } else if constexpr (T == ty::Q4_0) {
                for (int j = 0; j < 16; ++j) {
                    sumi += ((bx[i].qs[j] & 0x0F) - 8) * (int) by[i].qs[j];
                    sumi += ((bx[i].qs[j] >> 4) - 8) * (int) by[i].qs[j + 16];
                }
            } else if constexpr (T == ty::IQ4_NL) {
                for (int j = 0; j < 16; ++j) {
                    sumi += (int) kvalues_iq4nl[bx[i].qs[j] & 0x0F] * (int) by[i].qs[j];
                    sumi += (int) kvalues_iq4nl[bx[i].qs[j] >> 4] * (int) by[i].qs[j + 16];
                }
            } else {   // Q5_0
                const std::uint32_t qh = ld32(bx[i].qh);
                for (int j = 0; j < 16; ++j) {
                    const int x0 = ((bx[i].qs[j] & 0x0F) | (int) (((qh >> j) & 1u) << 4)) - 16;
                    const int x1 = ((bx[i].qs[j] >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4)) - 16;
                    sumi += x0 * (int) by[i].qs[j] + x1 * (int) by[i].qs[j + 16];
                }
            }
            sumf += (float) sumi * (hf(bx[i].d) * hf(by[i].d));
        }
        return sumf;
    } else if constexpr (T == ty::Q4_1 || T == ty::Q5_1) {
        using B = std::conditional_t<T == ty::Q4_1, block_q4_1, block_q5_1>;
        const int nb = n / 32;
        const B* bx = reinterpret_cast<const B*>(x);
        const block_q8_1* by = reinterpret_cast<const block_q8_1*>(y);
        float sumf = 0.f;
        for (int i = 0; i < nb; ++i) {
            int sumi = 0;
            if constexpr (T == ty::Q4_1) {
                for (int j = 0; j < 16; ++j) {
                    sumi += (bx[i].qs[j] & 0x0F) * (int) by[i].qs[j];
                    sumi += (bx[i].qs[j] >> 4) * (int) by[i].qs[j + 16];
                }
            } else {
                const std::uint32_t qh = ld32(bx[i].qh);
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (bx[i].qs[j] & 0x0F) | (int) (((qh >> j) & 1u) << 4);
                    const int x1 = (bx[i].qs[j] >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
                    sumi += x0 * (int) by[i].qs[j] + x1 * (int) by[i].qs[j + 16];
                }
            }
            sumf += hf(bx[i].data.d) * hf(by[i].data.d) * (float) sumi + hf(bx[i].data.m) * hf(by[i].data.s);
        }
        return sumf;
    } else if constexpr (T == ty::Q2_0) {
        const int nb = n / 64;
        const block_q2_0* bx = reinterpret_cast<const block_q2_0*>(x);
        const block_q8_0* by = reinterpret_cast<const block_q8_0*>(y);
        float sumf = 0.f;
        for (int i = 0; i < nb; ++i) {
            int s0 = 0, s1 = 0;
            for (int j = 0; j < 64; ++j) {
                const int w = ((bx[i].qs[j / 4] >> ((j % 4) * 2)) & 3) - 1;   // codes 0..3 -> -1, 0, +1, +2
                if (j < 32) s0 += w * (int) by[2 * i].qs[j];
                else s1 += w * (int) by[2 * i + 1].qs[j - 32];
            }
            sumf += hf(bx[i].d) * ((float) s0 * hf(by[2 * i].d) + (float) s1 * hf(by[2 * i + 1].d));
        }
        return sumf;
    } else if constexpr (T == ty::F32) {
        const float* a = reinterpret_cast<const float*>(x);
        const float* b = reinterpret_cast<const float*>(y);
        float sum = 0.f;
        for (int i = 0; i < n; ++i) sum += a[i] * b[i];
        return sum;
    } else if constexpr (T == ty::F16) {
        float sum = 0.f;
        for (int i = 0; i < n; ++i) sum += h2f_strict(ld16(x + 2 * (std::size_t) i)) * h2f_strict(ld16(y + 2 * (std::size_t) i));
        return sum;
    } else {   // BF16
        float sum = 0.f;
        for (int i = 0; i < n; ++i) {
            const std::uint32_t a = (std::uint32_t) ld16(x + 2 * (std::size_t) i) << 16, b = (std::uint32_t) ld16(y + 2 * (std::size_t) i) << 16;
            float fa, fb;
            std::memcpy(&fa, &a, 4);
            std::memcpy(&fb, &b, 4);
            sum += fa * fb;
        }
        return sum;
    }
}

// the common signature: nrc rows of x (stride bx bytes) against nrc rows of y (stride by), the results bs bytes apart
template <int T>
inline void dot_entry(int n, float* s, std::size_t bs, const void* vx, std::size_t bx, const void* vy, std::size_t by, int nrc) {
    for (int i = 0; i < nrc; ++i) {
        const float r = row_dot<T>(n, static_cast<const std::uint8_t*>(vx) + (std::size_t) i * bx,
                                   static_cast<const std::uint8_t*>(vy) + (std::size_t) i * by);
        *reinterpret_cast<float*>(reinterpret_cast<char*>(s) + (std::size_t) i * bs) = r;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the row decoders (to_float)
// ---------------------------------------------------------------------------------------------------------------------
template <int T>
inline void row_to_float(const std::uint8_t* src, float* dst, std::int64_t n) noexcept {
    if constexpr (is_kiq<T>) {
        using B = typename Block<T>::type;
        const B* bx = reinterpret_cast<const B*>(src);
        const std::int64_t nb = n / QK_K;
        Dec D;
        for (std::int64_t i = 0; i < nb; ++i) {
            Block<T>::dec(bx[i], D);
            for (int g = 0; g < 32; ++g)
                for (int j = 0; j < 8; ++j) dst[i * QK_K + 8 * g + j] = D.dl[g] * ((float) D.w[8 * g + j] + D.dt[g]) - D.ml[g];
        }
    } else if constexpr (T == ty::Q4_0) {
        const block_q4_0* b = reinterpret_cast<const block_q4_0*>(src);
        for (std::int64_t i = 0; i < n / 32; ++i) {
            const float d = hf(b[i].d);
            for (int j = 0; j < 16; ++j) {
                dst[i * 32 + j] = ((b[i].qs[j] & 0x0F) - 8) * d;
                dst[i * 32 + j + 16] = ((b[i].qs[j] >> 4) - 8) * d;
            }
        }
    } else if constexpr (T == ty::Q4_1) {
        const block_q4_1* b = reinterpret_cast<const block_q4_1*>(src);
        for (std::int64_t i = 0; i < n / 32; ++i) {
            const float d = hf(b[i].data.d), m = hf(b[i].data.m);
            for (int j = 0; j < 16; ++j) {
                dst[i * 32 + j] = (b[i].qs[j] & 0x0F) * d + m;
                dst[i * 32 + j + 16] = (b[i].qs[j] >> 4) * d + m;
            }
        }
    } else if constexpr (T == ty::Q5_0) {
        const block_q5_0* b = reinterpret_cast<const block_q5_0*>(src);
        for (std::int64_t i = 0; i < n / 32; ++i) {
            const float d = hf(b[i].d);
            const std::uint32_t qh = ld32(b[i].qh);
            for (int j = 0; j < 16; ++j) {
                const int x0 = ((b[i].qs[j] & 0x0F) | (int) (((qh >> j) & 1u) << 4)) - 16;
                const int x1 = ((b[i].qs[j] >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4)) - 16;
                dst[i * 32 + j] = x0 * d;
                dst[i * 32 + j + 16] = x1 * d;
            }
        }
    } else if constexpr (T == ty::Q5_1) {
        const block_q5_1* b = reinterpret_cast<const block_q5_1*>(src);
        for (std::int64_t i = 0; i < n / 32; ++i) {
            const float d = hf(b[i].data.d), m = hf(b[i].data.m);
            const std::uint32_t qh = ld32(b[i].qh);
            for (int j = 0; j < 16; ++j) {
                const int x0 = (b[i].qs[j] & 0x0F) | (int) (((qh >> j) & 1u) << 4);
                const int x1 = (b[i].qs[j] >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
                dst[i * 32 + j] = x0 * d + m;
                dst[i * 32 + j + 16] = x1 * d + m;
            }
        }
    } else if constexpr (T == ty::Q8_0) {
        const block_q8_0* b = reinterpret_cast<const block_q8_0*>(src);
        for (std::int64_t i = 0; i < n / 32; ++i) {
            const float d = hf(b[i].d);
            for (int j = 0; j < 32; ++j) dst[i * 32 + j] = b[i].qs[j] * d;
        }
    } else if constexpr (T == ty::Q8_1) {
        const block_q8_1* b = reinterpret_cast<const block_q8_1*>(src);
        for (std::int64_t i = 0; i < n / 32; ++i) {
            const float d = hf(b[i].data.d);
            for (int j = 0; j < 32; ++j) dst[i * 32 + j] = b[i].qs[j] * d;
        }
    } else if constexpr (T == ty::Q8_K) {
        const block_q8_K* b = reinterpret_cast<const block_q8_K*>(src);
        for (std::int64_t i = 0; i < n / QK_K; ++i)
            for (int j = 0; j < QK_K; ++j) dst[i * QK_K + j] = b[i].d * b[i].qs[j];
    } else if constexpr (T == ty::IQ4_NL) {
        const block_iq4_nl* b = reinterpret_cast<const block_iq4_nl*>(src);
        for (std::int64_t i = 0; i < n / 32; ++i) {
            const float d = hf(b[i].d);
            for (int j = 0; j < 16; ++j) {
                dst[i * 32 + j] = d * kvalues_iq4nl[b[i].qs[j] & 0xf];
                dst[i * 32 + j + 16] = d * kvalues_iq4nl[b[i].qs[j] >> 4];
            }
        }
    } else if constexpr (T == ty::Q2_0) {
        const block_q2_0* b = reinterpret_cast<const block_q2_0*>(src);
        for (std::int64_t i = 0; i < n / 64; ++i) {
            const float d = hf(b[i].d);
            for (int j = 0; j < 64; ++j) dst[i * 64 + j] = (float) (((b[i].qs[j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
        }
    } else if constexpr (T == ty::F32) {
        std::memcpy(dst, src, (std::size_t) n * 4);
    } else if constexpr (T == ty::F16) {
        for (std::int64_t i = 0; i < n; ++i) dst[i] = h2f_strict(ld16(src + 2 * i));
    } else {   // BF16
        for (std::int64_t i = 0; i < n; ++i) {
            const std::uint32_t u = (std::uint32_t) ld16(src + 2 * i) << 16;
            std::memcpy(&dst[i], &u, 4);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the activation quantizers (from_float)
// ---------------------------------------------------------------------------------------------------------------------
inline std::uint16_t f2bf16_rtne(float f) noexcept {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (std::uint16_t) ((u >> 16) | 64u);   // NaN stays a NaN
    return (std::uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

inline void quantize_q8_0(const float* x, void* dst, std::int64_t n) noexcept {
    block_q8_0* y = static_cast<block_q8_0*>(dst);
    for (std::int64_t i = 0; i < n / 32; ++i) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[i * 32 + j]));
        const float d = amax / 127.0f;
        const float id = d != 0.f ? 1.0f / d : 0.0f;
        const std::uint16_t dh = f2h_rtne(d);
        std::memcpy(&y[i].d, &dh, 2);
        for (int j = 0; j < 32; ++j) {
            const long v = std::lroundf(x[i * 32 + j] * id);
            y[i].qs[j] = (std::int8_t) std::clamp<long>(v, -127, 127);
        }
    }
}

inline void quantize_q8_1(const float* x, void* dst, std::int64_t n) noexcept {
    block_q8_1* y = static_cast<block_q8_1*>(dst);
    for (std::int64_t i = 0; i < n / 32; ++i) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[i * 32 + j]));
        const float d = amax / 127.0f;
        const float id = d != 0.f ? 1.0f / d : 0.0f;
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            const long v = std::lroundf(x[i * 32 + j] * id);
            y[i].qs[j] = (std::int8_t) std::clamp<long>(v, -127, 127);
            sum += y[i].qs[j];
        }
        const std::uint16_t dh = f2h_rtne(d), sh = f2h_rtne(d * (float) sum);
        std::memcpy(&y[i].data.d, &dh, 2);
        std::memcpy(&y[i].data.s, &sh, 2);
    }
}

// Bit-identical to q8k_quant_avx2 (iq_avx2_b70.hpp): the sign-carrying value of the FIRST largest magnitude sets the
// scale, one IEEE multiply, the 1.5 * 2^23 rounding add (nearest even), min(127, v) kept as an int8, the 16-value sums
// of those bytes.  A zero block is d = 0 with every byte and sum zero.
inline void quantize_q8_k(const float* x, void* dst, std::int64_t n) noexcept {
    OWN_CPU_NO_CONTRACT
    block_q8_K* y = static_cast<block_q8_K*>(dst);
    const std::int64_t nb = n / QK_K;
    for (std::int64_t i = 0; i < nb; ++i, x += QK_K) {
        float mx = 0.f, amax = 0.f;
        for (int j = 0; j < QK_K; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) {
                amax = ax;
                mx = x[j];
            }
        }
        if (amax == 0.f) {
            y[i].d = 0.f;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof y[i].bsums);
            continue;
        }
        const float iscale = -127.0f / mx;
        for (int j = 0; j < QK_K; ++j) {
            float p = iscale * x[j];
#if defined(__GNUC__) && !defined(__clang__) && defined(__SSE2__)
            __asm__("" : "+x"(p));   // keep the product rounded before the add (no FMA contraction)
#endif
            const float t = p + 12582912.0f;
            std::uint32_t bits;
            std::memcpy(&bits, &t, 4);
            const std::int32_t v = (std::int32_t) (bits & 0x007fffffu) - 0x00400000;
            y[i].qs[j] = (std::int8_t) std::min<std::int32_t>(127, v);
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int k = 0; k < 16; ++k) sum += y[i].qs[j * 16 + k];
            y[i].bsums[j] = (std::int16_t) sum;
        }
        y[i].d = 1.0f / iscale;
    }
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// the public traits
// ---------------------------------------------------------------------------------------------------------------------
inline int blck_size(int t) noexcept { return detail::has_meta(t) ? detail::meta(t).blck : 0; }
inline std::size_t type_size(int t) noexcept { return detail::has_meta(t) ? (std::size_t) detail::meta(t).size : 0; }
inline std::size_t row_size(int t, std::int64_t n) noexcept {
    const int b = blck_size(t);
    return b > 0 && n > 0 ? (std::size_t) (n / b) * type_size(t) : 0;
}

inline bool has_dot(int t) noexcept { return detail::has_meta(t) && detail::meta(t).dot_type >= 0; }
inline int dot_type(int t) noexcept { return detail::has_meta(t) ? detail::meta(t).dot_type : -1; }

inline DotFn dot_fn(int t) noexcept {
    switch (t) {
#define OWN_TRAITS_DOT(T) case ty::T: return &detail::dot_entry<ty::T>;
        OWN_TRAITS_DOT(F32) OWN_TRAITS_DOT(F16) OWN_TRAITS_DOT(BF16) OWN_TRAITS_DOT(Q4_0) OWN_TRAITS_DOT(Q4_1)
        OWN_TRAITS_DOT(Q5_0) OWN_TRAITS_DOT(Q5_1) OWN_TRAITS_DOT(Q8_0) OWN_TRAITS_DOT(Q2_K) OWN_TRAITS_DOT(Q3_K)
        OWN_TRAITS_DOT(Q4_K) OWN_TRAITS_DOT(Q5_K) OWN_TRAITS_DOT(Q6_K) OWN_TRAITS_DOT(IQ2_XXS) OWN_TRAITS_DOT(IQ2_XS)
        OWN_TRAITS_DOT(IQ3_XXS) OWN_TRAITS_DOT(IQ1_S) OWN_TRAITS_DOT(IQ4_NL) OWN_TRAITS_DOT(IQ3_S) OWN_TRAITS_DOT(IQ2_S)
        OWN_TRAITS_DOT(IQ4_XS) OWN_TRAITS_DOT(IQ1_M) OWN_TRAITS_DOT(Q2_0)
#undef OWN_TRAITS_DOT
        default: return nullptr;
    }
}

inline bool has_from_float(int t) noexcept {
    return t == ty::F32 || t == ty::F16 || t == ty::BF16 || t == ty::Q8_0 || t == ty::Q8_1 || t == ty::Q8_K;
}

inline void from_float(int t, const float* x, void* dst, std::int64_t n) noexcept {
    switch (t) {
        case ty::F32: std::memcpy(dst, x, (std::size_t) n * 4); break;
        case ty::F16: {
            std::uint16_t* o = static_cast<std::uint16_t*>(dst);
            for (std::int64_t i = 0; i < n; ++i) o[i] = f2h_rtne(x[i]);
            break;
        }
        case ty::BF16: {
            std::uint16_t* o = static_cast<std::uint16_t*>(dst);
            for (std::int64_t i = 0; i < n; ++i) o[i] = detail::f2bf16_rtne(x[i]);
            break;
        }
        case ty::Q8_0: detail::quantize_q8_0(x, dst, n); break;
        case ty::Q8_1: detail::quantize_q8_1(x, dst, n); break;
        case ty::Q8_K: detail::quantize_q8_k(x, dst, n); break;
        default: break;
    }
}

inline bool has_to_float(int t) noexcept { return detail::has_meta(t); }

inline void to_float(int t, const void* src, float* dst, std::int64_t n) noexcept {
    const std::uint8_t* s = static_cast<const std::uint8_t*>(src);
    switch (t) {
#define OWN_TRAITS_TOF(T) case ty::T: detail::row_to_float<ty::T>(s, dst, n); break;
        OWN_TRAITS_TOF(F32) OWN_TRAITS_TOF(F16) OWN_TRAITS_TOF(BF16) OWN_TRAITS_TOF(Q4_0) OWN_TRAITS_TOF(Q4_1)
        OWN_TRAITS_TOF(Q5_0) OWN_TRAITS_TOF(Q5_1) OWN_TRAITS_TOF(Q8_0) OWN_TRAITS_TOF(Q8_1) OWN_TRAITS_TOF(Q2_K)
        OWN_TRAITS_TOF(Q3_K) OWN_TRAITS_TOF(Q4_K) OWN_TRAITS_TOF(Q5_K) OWN_TRAITS_TOF(Q6_K) OWN_TRAITS_TOF(Q8_K)
        OWN_TRAITS_TOF(IQ2_XXS) OWN_TRAITS_TOF(IQ2_XS) OWN_TRAITS_TOF(IQ3_XXS) OWN_TRAITS_TOF(IQ1_S)
        OWN_TRAITS_TOF(IQ4_NL) OWN_TRAITS_TOF(IQ3_S) OWN_TRAITS_TOF(IQ2_S) OWN_TRAITS_TOF(IQ4_XS)
        OWN_TRAITS_TOF(IQ1_M) OWN_TRAITS_TOF(Q2_0)
#undef OWN_TRAITS_TOF
        default: break;
    }
}

}  // namespace own::cpu::traits
