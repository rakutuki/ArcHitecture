// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/prefill_dequant_ref.hpp - ArcHitecture P23-2: plain C++ (no SYCL) reference expansion of one expert's
// quantized blob to FP16 bits, written from own/spec/prefill-expert.md sections 1, 2 (formats) only, value by value
// (slow on purpose: one function per value, no sharing with the SYCL kernel).  Used to check
// own/kernels/prefill_dequant.hpp bit for bit.
//
// Also holds the type-id constants shared with prefill_dequant.hpp.  Tables: own/kernels/iq_ggml_grids_mit.hpp (MIT).
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include "iq_ggml_grids_mit.hpp"

namespace own::pf {

using own::iq_ggml::iq3xxs_grid;
using own::iq_ggml::iq3s_grid;
using own::iq_ggml::iq2s_grid;
using own::iq_ggml::ksigns_iq2xs;
using own::iq_ggml::kvalues_iq4nl;

// ggml type enum values (public ggml numbering): GGML_TYPE_IQ3_XXS = 18, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22,
// IQ4_XS = 23.  Q2_0 is not in the public numbering known to the author; 42 is a PLACEHOLDER that the integrator
// must replace with the engine's value (the spec gives the format but no id).
constexpr int kTypeIQ3_XXS = 18;
constexpr int kTypeIQ4_NL  = 20;
constexpr int kTypeIQ3_S   = 21;
constexpr int kTypeIQ2_S   = 22;
constexpr int kTypeIQ4_XS  = 23;
constexpr int kTypeQ2_0    = 42;  // PLACEHOLDER, see above

namespace ref {

// ---- binary16 <-> float32 (hand written; round to nearest even; overflow -> inf; no saturation) ----
inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp((float)m, -24);
    else if (e == 31) { uint32_t b = (s << 31) | 0x7f800000u | (m << 13); float f; std::memcpy(&f, &b, 4); return f; }
    else v = std::ldexp((float)(m | 1024), (int)e - 25);
    return s ? -v : v;
}
inline uint16_t f32_to_f16_rne(float f) {
    uint32_t b; std::memcpy(&b, &f, 4);
    const uint32_t s = (b >> 16) & 0x8000u;
    const uint32_t ex = (b >> 23) & 0xff, mant = b & 0x7fffffu;
    if (ex == 0xff) return (uint16_t)(s | 0x7c00u | (mant ? 0x200u : 0u));  // inf / NaN
    int e = (int)ex - 127 + 15;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);  // overflow -> inf
    uint32_t full = mant | (ex ? 0x800000u : 0u);  // 24-bit significand (float denormals are far below half range)
    int shift;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;  // underflow to (signed) zero
        shift = 14 - e;                    // subnormal half
    } else {
        shift = 13;
    }
    uint32_t q = full >> shift;
    const uint32_t rem = full & ((1u << shift) - 1u), half = 1u << (shift - 1);
    uint32_t r;
    if (e <= 0) r = q;
    else r = ((uint32_t)e << 10) | (q & 1023u);
    if (rem > half || (rem == half && (q & 1u))) r += 1;  // carry may roll into exponent (correct)
    return (uint16_t)(s | r);
}

inline float rd_d(const uint8_t* blk) { uint16_t h; std::memcpy(&h, blk, 2); return f16_to_f32(h); }
inline uint16_t rd16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline uint32_t rd32(const uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }

constexpr int8_t kK4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline int block_values(int t) {
    switch (t) {
        case kTypeIQ3_XXS: case kTypeIQ3_S: case kTypeIQ2_S: case kTypeIQ4_XS: return 256;
        case kTypeIQ4_NL: return 32;
        case kTypeQ2_0: return 64;
    }
    return 0;
}
inline int block_bytes(int t) {
    switch (t) {
        case kTypeIQ3_XXS: return 98;
        case kTypeIQ3_S: return 110;
        case kTypeIQ2_S: return 82;
        case kTypeIQ4_XS: return 136;
        case kTypeIQ4_NL: return 18;
        case kTypeQ2_0: return 18;
    }
    return 0;
}

inline int parity7(int x) { int p = 0; for (int i = 0; i < 7; ++i) p ^= (x >> i) & 1; return p; }

// The float32 value at position pos (0 .. block_values-1) of the block blk (spec section 2).
inline float block_value(int t, const uint8_t* blk, int pos) {
    const float d = rd_d(blk);
    if (t == kTypeIQ3_XXS || t == kTypeIQ3_S || t == kTypeIQ2_S) {
        const int ib = pos / 32, l = (pos % 32) / 8, j = pos % 8;
        float dsb; int gbyte; bool neg;
        if (t == kTypeIQ3_XXS) {
            const uint8_t* q = blk + 2;
            const uint32_t A = rd32(blk + 66 + 4 * ib);
            dsb = d * (0.5f + (float)(A >> 28)) * 0.5f;
            const uint32_t g = iq3xxs_grid[q[8 * ib + 2 * l + (j / 4)]];
            gbyte = (g >> (8 * (j % 4))) & 255;
            const int s7 = (A >> (7 * l)) & 127;
            const int sb = s7 | (parity7(s7) << 7);  // KS[s7]
            neg = (sb >> j) & 1;
        } else if (t == kTypeIQ3_S) {
            const uint8_t* qs = blk + 2; const uint8_t* qh = blk + 66; const uint8_t* sg = blk + 74; const uint8_t* sc = blk + 106;
            const int half = j / 4, qi = 2 * l + half;
            const int idx = qs[8 * ib + qi] | (((qh[ib] >> qi) & 1) << 8);
            const uint32_t g = iq3s_grid[idx];
            gbyte = (g >> (8 * (j % 4))) & 255;
            const int scv = (sc[ib / 2] >> (4 * (ib % 2))) & 15;
            dsb = d * (float)(1 + 2 * scv);
            neg = (sg[4 * ib + l] >> j) & 1;
        } else {
            const uint8_t* qs = blk + 2; const uint8_t* qh = blk + 66; const uint8_t* sc = blk + 74;
            const int idx = qs[4 * ib + l] | ((qh[ib] >> (2 * l)) & 3) << 8;
            const uint64_t g = iq2s_grid[idx];
            gbyte = (int)((g >> (8 * j)) & 255);
            const int scv = (sc[ib] >> (4 * (l / 2))) & 15;
            dsb = d * (0.5f + (float)scv) * 0.25f;
            neg = (qs[32 + 4 * ib + l] >> j) & 1;
        }
        const float v = dsb * (float)gbyte;
        return neg ? -v : v;
    }
    if (t == kTypeIQ4_XS) {
        const int ib = pos / 32, p = pos % 32;
        const uint16_t sh = rd16(blk + 2);
        const int sl = (blk[4 + ib / 2] >> (4 * (ib % 2))) & 15;
        const int sc6 = sl | (((sh >> (2 * ib)) & 3) << 4);
        const uint8_t byte = blk[8 + 16 * ib + (p % 16)];
        const int nib = (p < 16) ? (byte & 15) : (byte >> 4);
        return d * (float)(sc6 - 32) * (float)kK4[nib];
    }
    if (t == kTypeIQ4_NL) {
        const uint8_t byte = blk[2 + (pos % 16)];
        const int nib = (pos < 16) ? (byte & 15) : (byte >> 4);
        return d * (float)kK4[nib];
    }
    // Q2_0
    const int c = (blk[2 + pos / 4] >> (2 * (pos % 4))) & 3;
    return d * (float)(c - 1);
}

// Expands a rows x cols matrix (row-major, rows contiguous, cols a multiple of the block size) to FP16 bits.
inline void expand_matrix(int t, const uint8_t* src, int64_t rows, int64_t cols, uint16_t* dst) {
    const int bv = block_values(t), bb = block_bytes(t);
    const int64_t bpr = cols / bv;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < bpr; ++b) {
            const uint8_t* blk = src + (r * bpr + b) * bb;
            for (int p = 0; p < bv; ++p) dst[r * cols + b * bv + p] = f32_to_f16_rne(block_value(t, blk, p));
        }
}

inline int64_t matrix_bytes(int t, int64_t rows, int64_t cols) { return rows * (cols / block_values(t)) * block_bytes(t); }

// gu_dst: 2*n_ff rows x n_embd (row 2r = gate row r, row 2r+1 = up row r); d_dst: n_embd rows x n_ff.
inline void expand_expert(int gu_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* gu_dst,
                          int d_type, const void* down, uint16_t* d_dst) {
    const int64_t gn = n_ff * n_embd;
    uint16_t* tmp = new uint16_t[gn];
    expand_matrix(gu_type, (const uint8_t*)gate, n_ff, n_embd, tmp);
    for (int64_t r = 0; r < n_ff; ++r) std::memcpy(gu_dst + (2 * r) * n_embd, tmp + r * n_embd, n_embd * 2);
    expand_matrix(gu_type, (const uint8_t*)up, n_ff, n_embd, tmp);
    for (int64_t r = 0; r < n_ff; ++r) std::memcpy(gu_dst + (2 * r + 1) * n_embd, tmp + r * n_embd, n_embd * 2);
    delete[] tmp;
    expand_matrix(d_type, (const uint8_t*)down, n_embd, n_ff, d_dst);
}

}  // namespace ref
}  // namespace own::pf
