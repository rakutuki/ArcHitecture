// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/iq_dot_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// Derived from llama.cpp's vecdotq.cuh / dequantize.cuh / quantize.cu (MIT, (c) 2023-2026 The ggml authors) through the
// engine's Xe port; the block layouts and codebooks are own/kernels/iq_ggml_grids_mit.hpp's.
//
// own/q4/kernels/iq_dot_b70.hpp - ArcHitecture Phase 15 Track 1: the i-quant / K-quant dot products of src/kernels/xe/iq_kernels.cpp
// (Split<TY> load/apply, the trellis types, the formats Fmt<TY>) and the row dots (seg_dot_canon / seg_dot_multi for an
// expert's rows, row_dot_multi for iq_mmvq), bit for bit the engine's.  No strata includes; no clang fp pragma.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../../kernels/iq_ggml_grids_mit.hpp"
#include "../../kernels/iq_primitives_b70.hpp"
#include "../../kernels/m15_common_b70.hpp"

namespace own::iq_dot_b70 {

using namespace own::iq_ggml;
using namespace own::iq_prim;
using own::m15::dp4a;

constexpr int kWarp = 32;

// ggml-common.h's QR / QI constants of the formats below
constexpr int QR4_0 = 2, QI4_0 = QK4_0 / (4 * QR4_0);
constexpr int QR4_1 = 2, QI4_1 = QK4_1 / (4 * QR4_1);
constexpr int QR5_0 = 2, QI5_0 = QK5_0 / (4 * QR5_0);
constexpr int QR5_1 = 2, QI5_1 = QK5_1 / (4 * QR5_1);
constexpr int QR8_0 = 1, QI8_0 = QK8_0 / (4 * QR8_0);
constexpr int QR8_1 = 1, QI8_1 = QK8_1 / (4 * QR8_1);
constexpr int QR2_K = 4, QI2_K = QK_K / (4 * QR2_K);
constexpr int QR3_K = 4, QI3_K = QK_K / (4 * QR3_K);
constexpr int QR4_K = 2, QI4_K = QK_K / (4 * QR4_K);
constexpr int QR5_K = 2, QI5_K = QK_K / (4 * QR5_K);
constexpr int QR6_K = 2, QI6_K = QK_K / (4 * QR6_K);

inline float low_half(const ggml_half2& ds) { return (float) ds[0]; }

// CUDA's __shfl_xor butterfly, in the same order (16 -> 1), so a row's sum does not depend on the backend's reduction tree.
inline float warp_sum(const sycl::sub_group& sg, float v) { return own::m15::warp_sum32(sg, v); }
inline float warp_max(const sycl::sub_group& sg, float v) { return own::m15::warp_max32(sg, v); }

// The sign handling: CUDA builds a 0xFF byte mask with __vcmpne4 and negates the grid bytes with __vsub4 (two thirds
// of the decoders' integer instructions on Xe); here the negated bytes are taken out twice from the plain dot instead,
// with the mask spread from the four sign bits by one multiply (sign_mask).  Exact integers, so the same sum (grid bytes are below
// 128).
// The grid bytes (1-62 in every i-quant grid) negated where m is 0xFF, then one dp4a: (g ^ 0xFF) + 1 is -g in that
// byte, and with g never 0 the + 1 cannot carry into the next byte.  The same integer as CUDA's
// dp4a(g, u) - 2 * dp4a(g, u & m), in one dp4a instead of two (the Xe decode is integer-issue bound).
inline int dot_masked(int g, int u, uint32_t m, int acc) {
    return dp4a((int) (((uint32_t) g ^ m) + (m & 0x01010101u)), u, acc);
}

template<int TY> struct Split;

template<> struct Split<42> {   // Q2_0
    struct W { int qx[4], qy[4]; float d; };
    static W load(const void* vbq, int kbx, int iqs) {
        const block_q2_0_64* bq2_0 = (const block_q2_0_64*) vbq + kbx;
        const uint16_t* qs = (const uint16_t*) bq2_0->qs + (ptrdiff_t) iqs * 4;
        W r{};
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = qs[j];   // eight codes, the lowest bits first
            r.qx[j] = (int) q2_0_bytes(q & 0xFFu);
            r.qy[j] = (int) q2_0_bytes(q >> 8);
        }
        r.d = (float) bq2_0->d;
        return r;
    }
    static void parts(const W& r, const block_q8_1* bq8_1, int iqs, float& c, int& s) {
        const block_q8_1* chunk = bq8_1 + iqs;
        int sumi = 0;
        for (int j = 0; j < 4; ++j) {
            sumi = dp4a(get_int_b4(chunk->qs, j * 2 + 0), r.qx[j], sumi);
            sumi = dp4a(get_int_b4(chunk->qs, j * 2 + 1), r.qy[j], sumi);
        }
        s = sumi;
        c = r.d * low_half(chunk->ds);
    }
    // the products' order an expert's row takes on every device and on the CPU (canon_math.hpp, seg_dot_multi)
    static constexpr bool kParts = true;
    // the calls in a row that share one activation scale (their integer sums add before the scale)
    static constexpr int kGroup = 1;
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        float c;
        int s;
        parts(r, bq8_1, iqs, c, s);
        return c * (float) s;
    }
};

// IQ2_XXS, IQ3_XXS, IQ3_S: eight signed grid words, one 32-value sub-block
struct SignedGrid { int g[8]; uint32_t m[8]; int ls; float d; };
inline int signed_sum(const SignedGrid& r, const block_q8_1* q8) {
    int sumi = 0;
    for (int j = 0; j < 8; ++j) sumi = dot_masked(r.g[j], get_int_b4(q8->qs, j), r.m[j], sumi);
    return sumi;
}

template<> struct Split<16> {   // IQ2_XXS
    using W = SignedGrid;
    static W load(const void* vbq, int kbx, int iqs) { return load(vbq, kbx, iqs, iq2xxs_grid); }
    // grid: the codebook, the global table or a work-group's copy of it (GridOf below)
    static W load(const void* vbq, int kbx, int iqs, const uint64_t* grid) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
        const uint32_t q2 = (uint32_t) get_int_b2(bq2->qs, iqs);
        const uint32_t aux32 = (uint32_t) get_int_b2(bq2->qs, iqs + 1);
        W r{};
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const Int2 grid_pos = grid_pair(grid, byte_of(q2, k0 / 2));
            const uint32_t s8 = ksigns_byte((uint8_t) (aux32 >> (7 * k0 / 2)));
            r.g[k0] = grid_pos.x; r.m[k0] = sign_mask(s8);
            r.g[k0 + 1] = grid_pos.y; r.m[k0 + 1] = sign_mask(s8 >> 4);
        }
        r.ls = (int) (aux32 >> 27 | 1);
        r.d = (float) bq2->d;
        return r;
    }
    static void parts(const W& r, const block_q8_1* bq8_1, int iqs, float& c, int& s) {
        s = signed_sum(r, &bq8_1[iqs / 2]) * r.ls;   // r.ls = 2 ls + 1: (2 ls + 1) / 8 a value
        c = r.d * low_half(bq8_1[iqs / 2].ds) * 0.125f;
    }
    // the products' order an expert's row takes on every device and on the CPU (canon_math.hpp, seg_dot_multi)
    static constexpr bool kParts = true;
    // the calls in a row that share one activation scale (their integer sums add before the scale)
    static constexpr int kGroup = 8;
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        float c;
        int s;
        parts(r, bq8_1, iqs, c, s);
        return c * (float) s;
    }
};

template<> struct Split<18> {   // IQ3_XXS
    using W = SignedGrid;
    static W load(const void* vbq, int kbx, int iqs) { return load(vbq, kbx, iqs, iq3xxs_grid); }
    static W load(const void* vbq, int kbx, int iqs, const uint32_t* grid) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
        const U2 pk = get_int2_b2(bq3->qs, iqs);
        const uint32_t packed[2] = {pk.x, pk.y};
        const uint32_t aux32 = (uint32_t) get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
        W r{};
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t s8 = ksigns_byte((uint8_t) (aux32 >> (7 * l0 / 2)));
            r.g[l0] = (int) grid[byte_of(packed[l0 / 4], (l0 + 0) % 4)]; r.m[l0] = sign_mask(s8);
            r.g[l0 + 1] = (int) grid[byte_of(packed[l0 / 4], (l0 + 1) % 4)]; r.m[l0 + 1] = sign_mask(s8 >> 4);
        }
        r.ls = (int) (aux32 >> 28);
        r.d = (float) bq3->d;
        return r;
    }
    static void parts(const W& r, const block_q8_1* bq8_1, int iqs, float& c, int& s) {
        s = signed_sum(r, &bq8_1[iqs / 2]) * (2 * r.ls + 1);   // d (0.5 + ls) / 2 a value: (2 ls + 1) / 4
        c = r.d * low_half(bq8_1[iqs / 2].ds) * 0.25f;
    }
    // the products' order an expert's row takes on every device and on the CPU (canon_math.hpp, seg_dot_multi)
    static constexpr bool kParts = true;
    // the calls in a row that share one activation scale (their integer sums add before the scale)
    static constexpr int kGroup = 8;
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        float c;
        int s;
        parts(r, bq8_1, iqs, c, s);
        return c * (float) s;
    }
};

template<> struct Split<21> {   // IQ3_S
    using W = SignedGrid;
    static W load(const void* vbq, int kbx, int iqs) { return load(vbq, kbx, iqs, iq3s_grid); }
    static W load(const void* vbq, int kbx, int iqs, const uint32_t* grid) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        const U2 pk = get_int2_b2(bq3->qs, iqs);
        const uint32_t packed[2] = {pk.x, pk.y};
        const int qh = bq3->qh[iqs / 2];
        const uint32_t signs_packed = (uint32_t) get_int_b2(bq3->signs, iqs / 2);
        W r{};
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t s8 = byte_of(signs_packed, l0 / 2);
            r.g[l0] = (int) grid[byte_of(packed[l0 / 4], (l0 + 0) % 4) | ((qh << (8 - l0)) & 0x100)];
            r.g[l0 + 1] = (int) grid[byte_of(packed[l0 / 4], (l0 + 1) % 4) | ((qh << (7 - l0)) & 0x100)];
            r.m[l0] = sign_mask(s8);
            r.m[l0 + 1] = sign_mask(s8 >> 4);
        }
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.d = (float) bq3->d;
        return r;
    }
    static void parts(const W& r, const block_q8_1* bq8_1, int iqs, float& c, int& s) {
        const int sumi = signed_sum(r, &bq8_1[iqs / 2]) * r.ls;
        s = sumi;
        c = r.d * low_half(bq8_1[iqs / 2].ds);
    }
    // the products' order an expert's row takes on every device and on the CPU (canon_math.hpp, seg_dot_multi)
    static constexpr bool kParts = true;
    // the calls in a row that share one activation scale (their integer sums add before the scale)
    static constexpr int kGroup = 8;
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        float c;
        int s;
        parts(r, bq8_1, iqs, c, s);
        return c * (float) s;
    }
};

// IQ2_XS and IQ2_S: two half sums, each with its 4-bit scale
struct SignedGrid2 { int g[8]; uint32_t m[8]; int ls0, ls1; float d; };
inline void parts_ls2(const SignedGrid2& r, const block_q8_1* bq8_1, int iqs, float& c, int& s) {
    const block_q8_1* q8 = &bq8_1[iqs / 2];
    int sumi0 = 0, sumi1 = 0;
    for (int j = 0; j < 4; ++j) sumi0 = dot_masked(r.g[j], get_int_b4(q8->qs, j), r.m[j], sumi0);
    for (int j = 4; j < 8; ++j) sumi1 = dot_masked(r.g[j], get_int_b4(q8->qs, j), r.m[j], sumi1);
    s = sumi0 * (2 * r.ls0 + 1) + sumi1 * (2 * r.ls1 + 1);   // d (0.5 + ls) / 4 a value: (2 ls + 1) / 8
    c = r.d * low_half(q8->ds) * 0.125f;
}

template<> struct Split<17> {   // IQ2_XS
    using W = SignedGrid2;
    static W load(const void* vbq, int kbx, int iqs) {
        const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
        const U2 pk = get_int2_b2(bq2->qs, iqs);
        const uint32_t packed[2] = {pk.x, pk.y};
        W r{};
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint16_t q2 = half_of(packed[l0 / 4], (l0 / 2) % 2);
            const Int2 grid_pos = grid_pair(iq2xs_grid, q2 & 0x1FF);
            const uint32_t s8 = ksigns_byte((uint8_t) (q2 >> 9));
            r.g[l0] = grid_pos.x; r.m[l0] = sign_mask(s8);
            r.g[l0 + 1] = grid_pos.y; r.m[l0 + 1] = sign_mask(s8 >> 4);
        }
        r.d = (float) bq2->d;
        return r;
    }
    static void parts(const W& r, const block_q8_1* bq8_1, int iqs, float& c, int& s) { parts_ls2(r, bq8_1, iqs, c, s); }
    // the products' order an expert's row takes on every device and on the CPU (canon_math.hpp, seg_dot_multi)
    static constexpr bool kParts = true;
    // the calls in a row that share one activation scale (their integer sums add before the scale)
    static constexpr int kGroup = 8;
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        float c;
        int s;
        parts(r, bq8_1, iqs, c, s);
        return c * (float) s;
    }
};

template<> struct Split<22> {   // IQ2_S
    using W = SignedGrid2;
    static W load(const void* vbq, int kbx, int iqs) { return load(vbq, kbx, iqs, iq2s_grid); }
    static W load(const void* vbq, int kbx, int iqs, const uint64_t* grid) {
        const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
        const uint32_t qs = (uint32_t) get_int_b2(bq2->qs, iqs / 2);
        const int qh = bq2->qh[iqs / 2];
        const uint32_t signs_packed = (uint32_t) get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        W r{};
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const Int2 grid_pos = grid_pair(grid, byte_of(qs, l0 / 2) | ((qh << (8 - l0)) & 0x300));
            const uint32_t s8 = byte_of(signs_packed, l0 / 2);
            r.g[l0] = grid_pos.x; r.m[l0] = sign_mask(s8);
            r.g[l0 + 1] = grid_pos.y; r.m[l0 + 1] = sign_mask(s8 >> 4);
        }
        r.d = (float) bq2->d;
        return r;
    }
    static void parts(const W& r, const block_q8_1* bq8_1, int iqs, float& c, int& s) { parts_ls2(r, bq8_1, iqs, c, s); }
    // the products' order an expert's row takes on every device and on the CPU (canon_math.hpp, seg_dot_multi)
    static constexpr bool kParts = true;
    // the calls in a row that share one activation scale (their integer sums add before the scale)
    static constexpr int kGroup = 8;
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        float c;
        int s;
        parts(r, bq8_1, iqs, c, s);
        return c * (float) s;
    }
};

template<> struct Split<19> {   // IQ1_S (ggml-cuda's vec_dot_iq1_s_q8_1): one 32-value sub-block, a scale and a delta
    struct W { int g[8]; float d1q, delta; };
    static W load(const void* vbq, int kbx, int iqs) {
        const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
        const uint32_t qs = (uint32_t) get_int_b2(bq1->qs, iqs);
        const int qh = bq1->qh[iqs];
        W r{};
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid = (int) iq1s_grid_gpu[byte_of(qs, l0 / 2) | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
            r.g[l0] = (grid >> 0) & 0x0F0F0F0F;
            r.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
        }
        r.d1q = (float) bq1->d * (float) (((qh >> 11) & 0x0E) + 1);
        r.delta = -1.0f + IQ1S_DELTA - (float) (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
        return r;
    }
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        int sumi = 0;
        for (int l0 = 0; l0 < 8; l0 += 2) {
            sumi = dp4a(r.g[l0], get_int_b4(bq8_1[iqs].qs, l0 + 0), sumi);
            sumi = dp4a(r.g[l0 + 1], get_int_b4(bq8_1[iqs].qs, l0 + 1), sumi);
        }
        return r.d1q * (low_half(bq8_1[iqs].ds) * (float) sumi + (float) bq8_1[iqs].ds[1] * r.delta);
    }
};

template<> struct Split<29> {   // IQ1_M
    struct W { int g[8]; float delta[4]; int sc0, sc1; float d; };
    static W load(const void* vbq, int kbx, int iqs) {
        const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
        const uint32_t qs = (uint32_t) get_int_b4(bq1->qs, iqs);
        W r{};
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
            const int grid = (int) iq1s_grid_gpu[byte_of(qs, l0 / 2) | ((qhl & 0x07) << 8)];
            r.g[l0] = (grid >> 0) & 0x0F0F0F0F;
            r.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
            r.delta[l0 / 2] = -1.0f + IQ1M_DELTA - (float) (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        }
        const uint16_t* sc = (const uint16_t*) bq1->scales;
        r.d = iq1m_scale(sc);
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        r.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        r.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return r;
    }
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi[l0 / 4] = dp4a(r.g[l0], u0, sumi[l0 / 4]);
            sumi[l0 / 4] = dp4a(r.g[l0 + 1], u1, sumi[l0 / 4]);
            int sumy = 0;
            sumy = dp4a(u0, 0x01010101, sumy);
            sumy = dp4a(u1, 0x01010101, sumy);
            sumf[l0 / 4] += r.delta[l0 / 2] * (float) sumy;
        }
        const float d = r.d * low_half(bq8_1[iqs].ds);
        return d * (((float) sumi[0] + sumf[0]) * (float) r.sc0 + ((float) sumi[1] + sumf[1]) * (float) r.sc1);
    }
};

template<> struct Split<20> {   // IQ4_NL
    struct W { Int2 v[2]; float d; };
    static W load(const void* vbq, int kbx, int iqs) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
        W r{};
        for (int l = 0; l < 2; ++l) r.v[l] = get_int_iq4nl(get_int_b2(bq4->qs, iqs + l), kvalues_iq4nl);
        r.d = (float) bq4->d;
        return r;
    }
    static void parts(const W& r, const block_q8_1* bq8_1, int iqs, float& c, int& s) {
        const int* q8 = (const int*) bq8_1->qs + iqs;
        int sumi = 0;
        for (int l = 0; l < 2; ++l) {
            sumi = dp4a(r.v[l].x, q8[l + 0], sumi);
            sumi = dp4a(r.v[l].y, q8[l + 4], sumi);
        }
        s = sumi;
        c = r.d * low_half(bq8_1->ds);
    }
    // the products' order an expert's row takes on every device and on the CPU (canon_math.hpp, seg_dot_multi)
    static constexpr bool kParts = true;
    // the calls in a row that share one activation scale (their integer sums add before the scale): one, though a
    // block's two calls have the same scale, so a call is a lane's own fma and no lanes exchange sums (the CPU's rows
    // add the 8 lanes as cheaply)
    static constexpr int kGroup = 1;
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        float c;
        int s;
        parts(r, bq8_1, iqs, c, s);
        return c * (float) s;
    }
};

// IQ4_XS: 256 values as 8 sub-blocks of 32 (6-bit scale each); one call covers one sub-block (iqs = 4 * sub-block),
// and `bq8_1` is the super-block's first q8_1 block, so the call's activation is bq8_1[iqs / 4].
template<> struct Split<23> {   // IQ4_XS
    struct W { Int2 v[4]; int ls; float d; };
    static W load(const void* vbq, int kbx, int iqs) {
        const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
        W r{};
        for (int j = 0; j < 4; ++j) r.v[j] = get_int_iq4nl(get_int_b4(bq4->qs, iqs + j), kvalues_iq4nl);
        r.ls = (((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4)) - 32;
        r.d = (float) bq4->d;
        return r;
    }
    static void parts(const W& r, const block_q8_1* bq8_1, int iqs, float& c, int& s) {
        int sumi = 0;
        for (int j = 0; j < 4; ++j) {
            sumi = dp4a(r.v[j].x, get_int_b4(bq8_1[iqs / 4].qs, j + 0), sumi);
            sumi = dp4a(r.v[j].y, get_int_b4(bq8_1[iqs / 4].qs, j + 4), sumi);
        }
        s = sumi * r.ls;
        c = r.d * low_half(bq8_1[iqs / 4].ds);
    }
    // the products' order an expert's gate/up row takes on every device and on the CPU (canon_math.hpp,
    // seg_dot_multi); a down row's h has a scale for each 32, so there its calls stay apart
    static constexpr bool kParts = true;
    // the calls in a row that share one activation scale (their integer sums add before the scale)
    static constexpr int kGroup = 8;
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        float c;
        int s;
        parts(r, bq8_1, iqs, c, s);
        return c * (float) s;
    }
};

// ---------------------------------------------------------------- Unsloth's UD-Q4_K_XL experts (upstream efeffd8)
// Q4_K / Q5_K gate/up and Q5_1 / Q8_0 down: llama.cpp's vec_dot_*_q8_1 (vecdotq.cuh, VDR 2 each), transcribed through
// upstream's CUDA version; the Q5_1 min term is its one departure (below).  Their decode-once splits follow the dots.
constexpr int VDR_Q4_K = 2, VDR_Q5_K = 2, VDR_Q5_1 = 2, VDR_Q8_0 = 2;

inline float vec_dot_q4_K_q8_1_impl_vmmq(const int* v, const int* u, const uint8_t* sc, const uint8_t* m,
                                         const ggml_half2& dm4, const float* d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = dp4a(v1i, u[2 * i + 1], dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = dp4a(0x01010101, u[2 * i + 1], dp4a(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (float) (dot1 * sc[i]);
        sumf_m += d8[i] * (float) (dot2 * m[i]);   // the min times the sum of the QUANTIZED activations
    }
    return (float) dm4[0] * sumf_d - (float) dm4[1] * sumf_m;
}
inline float vec_dot_q5_K_q8_1_impl_vmmq(const int* vl, const int* vh, const int* u, const uint8_t* sc,
                                         const uint8_t* m, const ggml_half2& dm5, const float* d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = dp4a(v0i, u[2 * i + 0], dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = dp4a(0x01010101, u[2 * i + 0], dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (float) (dot1 * sc[i]);
        sumf_m += d8[i] * (float) (dot2 * m[i]);
    }
    return (float) dm5[0] * sumf_d - (float) dm5[1] * sumf_m;
}
// the 6-bit scales and mins of the 32-value group pair bq8_offset / 2, branchless (llama.cpp; shared by Q4_K, Q5_K)
inline void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const auto* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}
// Q5_0 (OrcaRouter Q4_K_S's down projections, upstream d652cd6): llama.cpp's vec_dot_q5_0_q8_1 integer chain, with its
// -16 offset taken from the sum of the QUANTIZED activations as for Q5_1 (ggml-cpu's exact sum of (q - 16) * u), not
// from the q8_1 block's `ds.y`.
constexpr int VDR_Q5_0 = 2;
inline float vec_dot_q5_0_q8_1(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs) {
    const block_q5_0* bq5_0 = (const block_q5_0*) vbq + kbx;
    int sumi = 0, sumu = 0;
    for (int i = 0; i < VDR_Q5_0; ++i) {
        const int vl = get_int_b2(bq5_0->qs, iqs + i);
        const int vh = get_int_b2(bq5_0->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = dp4a(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = dp4a(vi1, u1, sumi);
        sumu = dp4a(0x01010101, u1, dp4a(0x01010101, u0, sumu));
    }
    return (float) bq5_0->d * low_half(bq8_1->ds) * (float) (sumi - 16 * sumu);
}
// Q4_0 (plain llama-quantize Q4_0 files: gate/up and most down projections; upstream 16bdc707): the codes are centred
// (q - 8 as signed bytes) before the dot, the exact integer form ggml-cpu's q4_0 x q8_0 dot uses, rather than llama.cpp's
// CUDA chain (uncentred codes minus 8 x the q8_1 block's float sum `ds.y`: 1.4e-2 against the float product on a real
// Q4_0 expert, the centred form 5.3e-3).  Unsigned: (b & 0x08080808) * 0x1E reaches 0xF0F0F0F0, which overflows a
// signed int (upstream 44b0ed4a: the sm_60 build optimised it into a wrong value).
constexpr int VDR_Q4_0 = 2, VDR_Q4_1 = 2;
inline int q4_0_centred(int v) {
    const uint32_t b = (uint32_t) v ^ 0x08080808u;    // per byte: 0..15 -> (q - 8) as a 4-bit two's complement value
    return (int) (b | ((b & 0x08080808u) * 0x1Eu));   // sign-extend each nibble into its byte (0x08 * 0x1E = 0xF0)
}
inline float vec_dot_q4_0_q8_1(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs) {
    const block_q4_0* bq4 = (const block_q4_0*) vbq + kbx;
    int sumi = 0;
    for (int i = 0; i < VDR_Q4_0; ++i) {
        const int v = get_int_b2(bq4->qs, iqs + i);
        sumi = dp4a(q4_0_centred((v >> 0) & 0x0F0F0F0F), get_int_b4(bq8_1->qs, iqs + i), sumi);
        sumi = dp4a(q4_0_centred((v >> 4) & 0x0F0F0F0F), get_int_b4(bq8_1->qs, iqs + i + QI4_0), sumi);
    }
    return (float) bq4->d * low_half(bq8_1->ds) * (float) sumi;
}
// Q4_1 (llama-quantize puts it on a few down projections of its Q4_0 files): the Q5_1 chain (Split<7> below) without
// the fifth bit, the same min-term choice (the activations' own int8 codes)
inline float vec_dot_q4_1_q8_1(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs) {
    const block_q4_1* bq4_1 = (const block_q4_1*) vbq + kbx;
    int sumi = 0, sumu = 0;
    for (int i = 0; i < VDR_Q4_1; ++i) {
        const int v = get_int_b4(bq4_1->qs, iqs + i);
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
        sumi = dp4a((v >> 0) & 0x0F0F0F0F, u0, sumi);
        sumi = dp4a((v >> 4) & 0x0F0F0F0F, u1, sumi);
        sumu = dp4a(0x01010101, u1, dp4a(0x01010101, u0, sumu));
    }
    const float d8 = low_half(bq8_1->ds);
    return (float) sumi * ((float) bq4_1->dm[0] * d8) + (float) sumu * ((float) bq4_1->dm[1] * d8);
}
// Q6_K gate/up (Unsloth's UD-Q6_K_XL experts; upstream 87659162): llama.cpp's integer chain verbatim
// (vecdotq.cuh vec_dot_q6_K_q8_1_impl_mmvq / vec_dot_q6_K_q8_1) - signed per-16-element scales, the -32 offset folded
// into the per-byte value, the q8_1 block's ds.low for the scales (Q6_K has no learned min); its split is below
constexpr int VDR_Q6_K = 1;
// Q3_K experts (Ornith-1.5's GSQ-RCO files, GLM-5.3-Flash's): llama.cpp's vecdotq.cuh vec_dot_q3_K_q8_1 with its
// _impl_mmvq, VDR 1 - QI 16 calls a block, each one 32-bit word of the quants against four q8_1 blocks (Q2_K's: below)
constexpr int VDR_Q3_K = 1;
inline float vec_dot_q3_K_q8_1(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs) {
    const block_q3_K* bq3_K = (const block_q3_K*) vbq + kbx;
    const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
    const int vl = get_int_b2(bq3_K->qs, iqs);
    const int vh = ~get_int_b2(bq3_K->hmask, iqs % (QI3_K / 2)) >> bq8_offset;   // a 0 bit subtracts 4
    float sumf = 0.0f;
    for (int i = 0; i < QR3_K; ++i) {
        const block_q8_1* b8 = bq8_1 + bq8_offset + i;
        const int isc = scale_offset + 2 * i;
        const int sc_low = (bq3_K->scales[isc % 8] >> (4 * (isc / 8))) & 0xF;
        const int sc_high = ((bq3_K->scales[8 + isc % 4] >> (2 * (isc / 4))) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = own::m15::vsubss4(vil, vih);
        sumf += low_half(b8->ds) * (float) (dp4a(vi, get_int_b4(b8->qs, iqs % QI8_1), 0) * sc);
    }
    return (float) bq3_K->d * sumf;
}

template<float (*DOT)(const void*, const block_q8_1*, int, int)>
struct WholeDot {
    struct W { const void* v; int kbx; };
    static W load(const void* vbq, int kbx, int iqs) { (void) iqs; return {vbq, kbx}; }
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) { return DOT(r.v, bq8_1, r.kbx, iqs); }
};
// Unsloth's expert formats decode each weight word once for a group's entries and a window's columns (upstream
// e65858f8, its KqSplit): `load` takes the weight words, the unpacked scales and the block scale, `apply` the
// activations and the same integer chain and float expression as the whole dot above, so every entry's sum is the
// whole dot's bit for bit.  (B70 upstream, measured at 2560 x 640 experts (Qwen4: 2048 x 512), 2- / 4-token windows: Q4_K/Q5_1 362 -> 402 / 369 -> 425
// GB/s of expert bytes, Q6_K/Q8_0 259 -> 307 / 256 -> 318; one token within 1-2%.)
template<> struct Split<12> {   // Q4_K
    struct W { int v[2]; uint16_t aux[2]; ggml_half2 dm; int bq8_offset; };
    static W load(const void* vbq, int kbx, int iqs) {
        const block_q4_K* b = (const block_q4_K*) vbq + kbx;
        W r{};
        r.bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const auto* q4 = reinterpret_cast<const int*>(b->qs + (size_t) (16 * r.bq8_offset + 4 * ((iqs / 2) % 4)));
        r.v[0] = q4[0];
        r.v[1] = q4[4];
        k_scale_min(b->scales, r.bq8_offset, r.aux);
        r.dm = b->dm;
        return r;
    }
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        int u[2 * QR4_K] = {};
        float d8[QR4_K] = {};
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + r.bq8_offset + i;
            d8[i] = low_half(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const auto* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return vec_dot_q4_K_q8_1_impl_vmmq(r.v, u, sc, sc + 2, r.dm, d8);
    }
};
template<> struct Split<13> {   // Q5_K
    struct W { int vl[2], vh[2]; uint16_t aux[2]; ggml_half2 dm; int bq8_offset; };
    static W load(const void* vbq, int kbx, int iqs) {
        const block_q5_K* b = (const block_q5_K*) vbq + kbx;
        W r{};
        r.bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const auto* ql = reinterpret_cast<const int*>(b->qs + (size_t) (16 * r.bq8_offset + 4 * ((iqs / 2) % 4)));
        const auto* qh = reinterpret_cast<const int*>(b->qh + (size_t) (4 * ((iqs / 2) % 4)));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        k_scale_min(b->scales, r.bq8_offset, r.aux);
        r.dm = b->dm;
        return r;
    }
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        int u[2 * QR5_K] = {};
        float d8[QR5_K] = {};
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + r.bq8_offset + i;
            d8[i] = low_half(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const auto* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return vec_dot_q5_K_q8_1_impl_vmmq(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};
// Q5_1: llama.cpp's integer chain, but the min term multiplies the sum of the QUANTIZED activations (dp4a with
// 0x01010101, times d8) instead of the q8_1 block's `ds.y`, which the quantizer (like llama.cpp's) fills with the sum
// of the ORIGINAL activations: ggml-cpu's convention, and the one the K-quant mins use.
template<> struct Split<7> {   // Q5_1
    struct W { int vi0[VDR_Q5_1], vi1[VDR_Q5_1]; float d, m; };
    static W load(const void* vbq, int kbx, int iqs) {
        const block_q5_1* b = (const block_q5_1*) vbq + kbx;
        W r{};
        for (int i = 0; i < VDR_Q5_1; ++i) {
            const int vl = get_int_b4(b->qs, iqs + i);
            const int vh = get_int_b4(b->qh, 0) >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0F0F0F0F;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            int vi1 = (vl >> 4) & 0x0F0F0F0F;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.vi0[i] = vi0;
            r.vi1[i] = vi1;
        }
        r.d = (float) b->dm[0];
        r.m = (float) b->dm[1];
        return r;
    }
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        int sumi = 0, sumu = 0;
        for (int i = 0; i < VDR_Q5_1; ++i) {
            const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
            sumi = dp4a(r.vi0[i], u0, sumi);
            sumi = dp4a(r.vi1[i], u1, sumi);
            sumu = dp4a(0x01010101, u1, dp4a(0x01010101, u0, sumu));
        }
        const float d8 = low_half(bq8_1->ds);
        return (float) sumi * (r.d * d8) + (float) sumu * (r.m * d8);
    }
};
template<> struct Split<8> {   // Q8_0
    struct W { int v[VDR_Q8_0]; float d; };
    static W load(const void* vbq, int kbx, int iqs) {
        const block_q8_0* b = (const block_q8_0*) vbq + kbx;
        W r{};
        for (int i = 0; i < VDR_Q8_0; ++i) r.v[i] = get_int_b2(b->qs, iqs + i);
        r.d = (float) b->d;
        return r;
    }
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        int sumi = 0;
        for (int i = 0; i < VDR_Q8_0; ++i) sumi = dp4a(r.v[i], get_int_b4(bq8_1->qs, iqs + i), sumi);
        return r.d * low_half(bq8_1->ds) * (float) sumi;
    }
};
template<> struct Split<6> : WholeDot<vec_dot_q5_0_q8_1> {};    // Q5_0
template<> struct Split<2> : WholeDot<vec_dot_q4_0_q8_1> {};    // Q4_0
template<> struct Split<3> : WholeDot<vec_dot_q4_1_q8_1> {};    // Q4_1
template<> struct Split<14> {   // Q6_K: the whole dot's chain, the weight words and scales loaded once
    struct W { int vl, vh; int8_t sc[QR6_K]; float d; int bq8_offset; };
    static W load(const void* vbq, int kbx, int iqs) {
        const block_q6_K* b = (const block_q6_K*) vbq + kbx;
        W r{};
        r.bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        r.vl = get_int_b2(b->ql, iqs);
        r.vh = get_int_b2(b->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
        for (int i = 0; i < QR6_K; ++i) r.sc[i] = b->scales[scale_offset + 4 * i];
        r.d = (float) b->d;
        return r;
    }
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        float sumf = 0.0f;
        for (int i = 0; i < QR6_K; ++i) {
            const block_q8_1* b8 = bq8_1 + r.bq8_offset + (ptrdiff_t) 2 * i;
            const int sc = r.sc[i];  // NOLINT(bugprone-signed-char-misuse): Q6_K scales are signed
            const int vil = (r.vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((r.vh >> (4 * i)) << 4) & 0x30303030;
            const int vi = own::m15::vsubss4(vil | vih, 0x20202020);   // (vil | vih) - 32
            sumf += low_half(b8->ds) * (float) (dp4a(vi, get_int_b4(b8->qs, iqs % QI8_1), 0) * sc);
        }
        return r.d * sumf;
    }
};
// Q2_K two words a call: the two share their q8_1 blocks and their scales (and the block's d and dmin), so the scales
// are unpacked, the integer sums made and the floats multiplied once for both - a decode token's experts (one entry
// each) were bound by that per-word work (B70: 131 GB/s against Q4_K's 343).  The sums add in another order than
// llama.cpp's vec_dot_q2_K_q8_1 (one word a call).
template<> struct Split<10> {
    struct W { int v0, v1, bq8_offset; uint32_t sc; float d, dmin; };
    static W load(const void* vbq, int kbx, int iqs) {
        const block_q2_K* b = (const block_q2_K*) vbq + kbx;
        W r{};
        r.bq8_offset = QR2_K * (iqs / QI8_1);
        const int so = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
        r.v0 = get_int_b4(b->qs, iqs);
        r.v1 = get_int_b4(b->qs, iqs + 1);
        r.sc = 0;
        for (int i = 0; i < QR2_K; ++i) r.sc |= (uint32_t) b->scales[so + 2 * i] << (8 * i);
        r.d = (float) b->dm[0];
        r.dmin = (float) b->dm[1];
        return r;
    }
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        float sumf_d = 0.0f, sumf_m = 0.0f;
        for (int i = 0; i < QR2_K; ++i) {
            const block_q8_1* b8 = bq8_1 + r.bq8_offset + i;
            const int u0 = get_int_b4(b8->qs, iqs % QI8_1), u1 = get_int_b4(b8->qs, iqs % QI8_1 + 1);
            const float d8 = low_half(b8->ds);
            const int sc = (int) ((r.sc >> (8 * i)) & 0xFF);
            const int sumi = dp4a((r.v1 >> (2 * i)) & 0x03030303, u1, dp4a((r.v0 >> (2 * i)) & 0x03030303, u0, 0));
            const int m = (sc >> 4) * 0x01010101;   // the min in every byte, against the q8_1 values' sum
            sumf_d += d8 * (float) (sumi * (sc & 0xF));
            sumf_m += d8 * (float) dp4a(m, u1, dp4a(m, u0, 0));
        }
        return r.d * sumf_d - r.dmin * sumf_m;
    }
};
template<> struct Split<11> : WholeDot<vec_dot_q3_K_q8_1> {};   // Q3_K

// ---------------------------------------------------------------- the formats
// bsz = bytes per block, qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.
// ---------------------------------------------------------------- APR trellis types (ggml 144 TQ2_T, 145 TQK6, 146 TQK7)
// Upstream's (src/kernels/cuda/iq_kernels.cu, transcribed from the agention llama.cpp fork's ggml-cuda/tq.cuh; format
// in ggml-common-tq.h).  A 128-value block is 8 lanes of 4 trellis steps (16 values); lane l reads q8_1 block l / 2,
// ints 4 (l & 1) .. 4 (l & 1) + 3.  The lane's 16 codebook values come from the int8 codebook tq_lut_i8 (one global
// scale, relative RMS error 0.85% of the codebook's), two 2-byte entries a step = one int of packed int8, so a lane is
// 4 dp4a; the prompt path's FP16 dequantizer (dq_tq) reads the fp16 codebook, as ggml's to_float does, so the decode
// and the prompt agree within tolerance, not bitwise (upstream's Numerics).
template<int TY> struct TqInfo;
template<> struct TqInfo<144> { using block_t = block_tq2_t; };   // byte-aligned, no K
template<> struct TqInfo<145> { using block_t = block_tqk6; static constexpr int K = 6; };
template<> struct TqInfo<146> { using block_t = block_tqk7; static constexpr int K = 7; };
inline float tq_h2f(uint32_t bits) { return (float) sycl::bit_cast<sycl::half>((uint16_t) bits); }
// the states of steps 4l .. 4l + 3 of one block (qs is 2-byte aligned: every trellis block has an even size)
template<int TY>
inline void tq_states4(const uint8_t* qs, int l, uint32_t s[4]) {
    const uint16_t* qs16 = (const uint16_t*) qs;
    if constexpr (TY == 144) {   // s_t = qs[(t + 31) % 32] << 8 | qs[t]
        const uint32_t w01 = qs16[2 * l + 0], w23 = qs16[2 * l + 1];
        const uint32_t prev = qs[(4 * l + 31) & 31];
        const uint32_t b0 = w01 & 0xFF, b1 = w01 >> 8, b2 = w23 & 0xFF, b3 = w23 >> 8;
        s[0] = (prev << 8) | b0;
        s[1] = (b0 << 8) | b1;
        s[2] = (b1 << 8) | b2;
        s[3] = (b2 << 8) | b3;
    } else {
        // step t's state: the 16 stream bits from bit (31 - t) K, circular over 2K u16 words; steps 4l .. 4l + 3 all
        // lie in the four words from (28 - 4l) K >> 4
        constexpr int K = TqInfo<TY>::K, nwords = 2 * K;
        const int off3 = (28 - 4 * l) * K, wb = off3 >> 4, r = off3 & 15;
        const int wi1 = wb + 1 >= nwords ? wb + 1 - nwords : wb + 1;
        const int wi2 = wb + 2 >= nwords ? wb + 2 - nwords : wb + 2;
        const int wi3 = wb + 3 >= nwords ? wb + 3 - nwords : wb + 3;
        const uint64_t v = (uint64_t) qs16[wb] | ((uint64_t) qs16[wi1] << 16) | ((uint64_t) qs16[wi2] << 32) |
                           ((uint64_t) qs16[wi3] << 48);
        for (int i = 0; i < 4; ++i) s[i] = (uint32_t) (v >> (r + (3 - i) * K)) & 0xFFFFu;
    }
}
template<int TY> struct SplitTq {
    struct W { int q[4]; float d; };
    static W load(const void* vbq, int kbx, int iqs) {
        const auto* b = (const typename TqInfo<TY>::block_t*) vbq + kbx;
        uint32_t s[4];
        tq_states4<TY>(b->qs, iqs / 4, s);
        W r{};
        for (int i = 0; i < 4; ++i) {
            const uint32_t x = (s[i] & TQ_STATE_MASK) * 0x9e3779b1u;
            r.q[i] = (int) ((uint32_t) tq_lut_i8[x >> 21] | ((uint32_t) tq_lut_i8[(x >> 10) & 2047u] << 16));
        }
        r.d = tq_h2f(b->d);
        return r;
    }
    static float apply(const W& r, const block_q8_1* bq8_1, int iqs) {
        const int l = iqs / 4;
        const block_q8_1* b8 = bq8_1 + l / 2;
        const int* q8 = (const int*) b8->qs + 4 * (l & 1);
        int sumi = 0;
        for (int i = 0; i < 4; ++i) sumi = dp4a(r.q[i], q8[i], sumi);
        return r.d * (low_half(b8->ds) * TQ_LUT_I8_SCALE) * (float) sumi;
    }
};
template<> struct Split<144> : SplitTq<144> {};
template<> struct Split<145> : SplitTq<145> {};
template<> struct Split<146> : SplitTq<146> {};

template<int TY, int BSZ, int QK, int IPB, int STEP> struct FmtOf {
    static constexpr int bsz = BSZ, qk = QK, ipb = IPB, step = STEP;
    using S = Split<TY>;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return S::apply(S::load(v, kbx, iqs), y, iqs);
    }
};
template<int TY> struct Fmt;
template<> struct Fmt<16> : FmtOf<16, (int) sizeof(block_iq2_xxs), 256, 8, 2> {};
template<> struct Fmt<17> : FmtOf<17, (int) sizeof(block_iq2_xs), 256, 8, 2> {};
template<> struct Fmt<18> : FmtOf<18, (int) sizeof(block_iq3_xxs), 256, 8, 2> {};
template<> struct Fmt<20> : FmtOf<20, (int) sizeof(block_iq4_nl), 32, 2, 2> {};
template<> struct Fmt<21> : FmtOf<21, (int) sizeof(block_iq3_s), 256, 8, 2> {};
template<> struct Fmt<22> : FmtOf<22, (int) sizeof(block_iq2_s), 256, 8, 2> {};
template<> struct Fmt<23> : FmtOf<23, (int) sizeof(block_iq4_xs), 256, 8, 4> {};
template<> struct Fmt<19> : FmtOf<19, (int) sizeof(block_iq1_s), 256, 8, 1> {};
template<> struct Fmt<29> : FmtOf<29, (int) sizeof(block_iq1_m), 256, 8, 1> {};
template<> struct Fmt<42> : FmtOf<42, (int) sizeof(block_q2_0_64), 64, 2, 1> {};
template<> struct Fmt<12> : FmtOf<12, (int) sizeof(block_q4_K), 256, QI4_K / VDR_Q4_K, VDR_Q4_K> {};
template<> struct Fmt<13> : FmtOf<13, (int) sizeof(block_q5_K), 256, QI5_K / VDR_Q5_K, VDR_Q5_K> {};
template<> struct Fmt<7> : FmtOf<7, (int) sizeof(block_q5_1), 32, QI5_1 / VDR_Q5_1, VDR_Q5_1> {};
template<> struct Fmt<8> : FmtOf<8, (int) sizeof(block_q8_0), 32, QI8_0 / VDR_Q8_0, VDR_Q8_0> {};
template<> struct Fmt<6> : FmtOf<6, (int) sizeof(block_q5_0), 32, QI5_0 / VDR_Q5_0, VDR_Q5_0> {};
template<> struct Fmt<2> : FmtOf<2, (int) sizeof(block_q4_0), 32, QI4_0 / VDR_Q4_0, VDR_Q4_0> {};
template<> struct Fmt<3> : FmtOf<3, (int) sizeof(block_q4_1), 32, QI4_1 / VDR_Q4_1, VDR_Q4_1> {};
template<> struct Fmt<14> : FmtOf<14, (int) sizeof(block_q6_K), 256, QI6_K / VDR_Q6_K, VDR_Q6_K> {};
// the trellis types: 8 lanes of 4 steps a 128-value block, iqs = 4 * lane
template<> struct Fmt<144> : FmtOf<144, (int) sizeof(block_tq2_t), 128, 8, 4> {};
template<> struct Fmt<145> : FmtOf<145, (int) sizeof(block_tqk6), 128, 8, 4> {};
template<> struct Fmt<146> : FmtOf<146, (int) sizeof(block_tqk7), 128, 8, 4> {};
template<> struct Fmt<10> : FmtOf<10, (int) sizeof(block_q2_K), 256, QI2_K / 2, 2> {};   // two words a call
template<> struct Fmt<11> : FmtOf<11, (int) sizeof(block_q3_K), 256, QI3_K / VDR_Q3_K, VDR_Q3_K> {};


// A row's block kbx, its offset in 32 bits: an int index into the block array made the compiler multiply and add the
// addresses in 64 bits (two SIMD16 halves each on Xe).  A row is far below 4 GiB.
template<class F>
inline const void* block_at(const uint8_t* row, int kbx) { return row + (size_t) ((uint32_t) kbx * (uint32_t) F::bsz); }

// One row against up to NE activations (x[e], the first `n` in use) on LPR lanes (a segment of the sub-group, LPR a
// power of two up to 32): the sub-group carries WARP / LPR rows at once, so a short row (the experts' 512-wide down
// projection: 180-360 bytes) keeps its lanes busy and reduces in log2(LPR) steps.  Each block is loaded once for all
// the entries (upstream 8ec94aa); entry e's sum is what one entry alone gives, bit for bit.  `grid`
// (GridOf<TY>::T): the codebook the blocks are decoded with, when not the global table.
template<class S, class = void> struct HasParts : std::false_type {};
template<class S> struct HasParts<S, std::void_t<decltype(S::kParts)>> : std::true_type {};
// a format with parts: the calls in a row that share one activation scale (0 for a format without)
template<class S> constexpr int group_of() {
    if constexpr (HasParts<S>::value) return S::kGroup;
    else return 0;
}

// A format with parts (canon_math.hpp; the CPU's rows take the same steps): the calls of a row that share one
// activation scale (kGroup neighbouring calls, on kGroup neighbouring lanes, a block of an i-quant) add their exact
// integer sums first, a butterfly of integers, and each lane then adds the group's scale times that sum in one
// written-out fma; the lane sums are reduced over the lanes kGroup apart and more (the lanes of a group hold the same
// sum).  With groups, every lane runs nb_all blocks' trips, so the integer butterflies see the whole sub-group, and a
// lane whose row is out of range (nb 0) adds nothing; a call with a scale of its own (kGroup 1) is its lane's own
// fma, in the plain loop, which was 2.5% faster on an RTX 4070 (the Q2_0 down rows).  Two trips a round of exchanges
// (half the exchanges) were 5-13% slower on the B70 and the RTX 4070.
template<int TY, int LPR, int NE, class G>
inline void seg_dot_canon(const sycl::sub_group& sg, const uint8_t* row, const block_q8_1* const (&x)[NE], int n,
                          int nb, int nb_all, int seg_lane, float (&out)[NE], const G* grid) {
    using F = Fmt<TY>;
    constexpr int KG = F::S::kGroup;
    static_assert(LPR % KG == 0 && (KG & (KG - 1)) == 0, "a group's calls on neighbouring lanes of one segment");
    float s[NE];
    for (int e = 0; e < NE; ++e) s[e] = 0.0f;
    const int total = nb_all * F::ipb, mine = nb * F::ipb;
    if constexpr (KG == 1) {   // no integer butterfly: each lane its own calls, as seg_dot_multi's plain loop
        (void) total;
        for (int k = seg_lane; k < mine; k += LPR) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const auto wd = [&] {
                if constexpr (std::is_void_v<G>) return F::S::load(block_at<F>(row, kbx), 0, iqs);
                else return F::S::load(block_at<F>(row, kbx), 0, iqs, grid);
            }();
            const uint32_t xo32 = (uint32_t) kbx * (uint32_t) (F::qk / 32);   // in 32 bits (block_at)
            const size_t xo = xo32;
            for (int e = 0; e < NE; ++e)
                if (e < n) {
                    float c;
                    int t;
                    F::S::parts(wd, x[e] + xo, iqs, c, t);
                    s[e] = canon::fma(c, (float) t, s[e]);
                }
        }
    } else
    for (int k0 = 0; k0 < total; k0 += LPR) {
        const int k = k0 + seg_lane;
        const bool on = k < mine;
        const int kk = on ? k : 0, kbx = kk / F::ipb, iqs = F::step * (kk % F::ipb);
        const auto wd = [&] {
            if constexpr (std::is_void_v<G>) return F::S::load(block_at<F>(row, kbx), 0, iqs);
            else return F::S::load(block_at<F>(row, kbx), 0, iqs, grid);
        }();
        const uint32_t xo32 = (uint32_t) kbx * (uint32_t) (F::qk / 32);   // in 32 bits (block_at)
        const size_t xo = xo32;
        for (int e = 0; e < NE; ++e)
            if (e < n) {   // n is the whole sub-group's: the butterflies stay uniform
                float c = 0.0f;
                int t = 0;
                if (on) F::S::parts(wd, x[e] + xo, iqs, c, t);
                for (int o = KG / 2; o > 0; o >>= 1) t += sycl::permute_group_by_xor(sg, t, o);
                if (on) s[e] = canon::fma(c, (float) t, s[e]);
            }
    }
    for (int e = 0; e < NE; ++e) {
        for (int o = LPR / 2; o >= KG; o >>= 1) s[e] += sycl::permute_group_by_xor(sg, s[e], o);
        out[e] = s[e];
    }
}

// S256: the activation's scale is one for each 256 values (the gate/up rows' x, quantize_q8_1_rows); a down row's h
// has one for each 32, where a format's calls of a block (kGroup > 1) do not share it: the plain loop
template<int TY, int LPR, int NE, class G = void, bool S256 = true>
inline void seg_dot_multi(const sycl::sub_group& sg, const uint8_t* row, const block_q8_1* const (&x)[NE], int n,
                          int nb, int nb_all, int seg_lane, float (&out)[NE], const G* grid = nullptr) {
    using F = Fmt<TY>;
    if constexpr (HasParts<typename F::S>::value && (S256 || group_of<typename F::S>() == 1)) {
        seg_dot_canon<TY, LPR, NE, G>(sg, row, x, n, nb, nb_all, seg_lane, out, grid);
        return;
    } else {
    (void) nb_all;
    float s[NE];
    for (int e = 0; e < NE; ++e) s[e] = 0.0f;
    for (int k = seg_lane; k < nb * F::ipb; k += LPR) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const auto wd = [&] {
            if constexpr (std::is_void_v<G>) return F::S::load(block_at<F>(row, kbx), 0, iqs);
            else return F::S::load(block_at<F>(row, kbx), 0, iqs, grid);
        }();
        const size_t xo = (size_t) ((uint32_t) kbx * (uint32_t) (F::qk / 32));
        for (int e = 0; e < NE; ++e)
            if (e < n) s[e] += F::S::apply(wd, x[e] + xo, iqs);
    }
    for (int e = 0; e < NE; ++e) {
        for (int o = LPR / 2; o > 0; o >>= 1) s[e] += sycl::permute_group_by_xor(sg, s[e], o);
        out[e] = s[e];
    }
    }
}


// One row against NC q8_1 activations at once (x + c * xstride), the whole sub-group: call k = (block, part) is
// lane-strided, each block loaded once and applied to every column (upstream 8ec94aa: the verify window's tokens
// re-read and re-decoded every row once each).  Column c's sum is what one column alone gives, bit for bit.
template<int TY, int NC>
inline void row_dot_multi(const sycl::sub_group& sg, const uint8_t* row, const block_q8_1* x, size_t xstride, int nb,
                          int lane, float (&out)[NC]) {
    using F = Fmt<TY>;
    float s[NC];
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += kWarp) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const auto wd = F::S::load(block_at<F>(row, kbx), 0, iqs);
        const size_t xo = (size_t) ((uint32_t) kbx * (uint32_t) (F::qk / 32));
        for (int c = 0; c < NC; ++c) s[c] += F::S::apply(wd, x + (size_t) c * xstride + xo, iqs);
    }
    for (int c = 0; c < NC; ++c) out[c] = warp_sum(sg, s[c]);
}


}  // namespace own::iq_dot_b70
