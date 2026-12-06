// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/mmvq_extra_b70.hpp - ArcHitecture Phase 15 Track 2: the decode MMVQ of the eight formats that
// own/kernels/mmvq_b70.hpp does not cover: Q4_0 (2), Q5_0 (6), Q8_0 GGUF (8), Q2_K (10), Q3_K (11), Q6_K GGUF (14),
// IQ4_NL (20), Q2_0 (42), single and pair, 1..8 columns.  Header only (SYCL 2020), self-contained.
// The formats and the dot expressions are llama.cpp's (MIT), as the engine's legacy native_mmvq.cpp has them.
//
// 0-ULP: the thread mapping is the legacy SIMD32 one, unchanged (WARP = 32, xor 16 -> 8 -> 4 -> 2 -> 1, 4 sub-groups + SLM
// for the work-group layout, the 2-byte aligned load_int_b2 loads, the same dp4a / byte_perm / vsubss4 / IQ4 lookup bytes),
// so every output bit equals the legacy kernels'.
// No engine includes (only SYCL, the STL and m15_common_b70.hpp).
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "kernels/m15_common_b70.hpp"

#ifndef STRATA_XE_IQ4_LUT_SWAR
#define STRATA_XE_IQ4_LUT_SWAR 0
#endif

namespace own::mmvq_extra_b70 {

constexpr int kTypeQ40 = 2, kTypeQ50 = 6, kTypeQ80 = 8, kTypeQ2K = 10, kTypeQ3K = 11, kTypeQ6K = 14, kTypeIQ4NL = 20,
              kTypeQ20 = 42;

/// true for the eight GGML type ids this header serves
inline bool supports(int t) {
    return t == kTypeQ40 || t == kTypeQ50 || t == kTypeQ80 || t == kTypeQ2K || t == kTypeQ3K || t == kTypeQ6K ||
           t == kTypeIQ4NL || t == kTypeQ20;
}
/// elements per weight block (the divisor n_in must have)
inline int block_elems(int t) {
    switch (t) {
    case kTypeQ2K: case kTypeQ3K: case kTypeQ6K: return 256;
    case kTypeQ20: return 64;
    default: return 32;
    }
}

namespace detail {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QI = 32;

using half = sycl::half;
using half2 = sycl::half2;

struct Q81Block { half2 ds; int8_t qs[32]; };
struct Q20Block { half d; uint8_t qs[16]; };
struct Q3KBlock { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; half d; };
struct Q2KBlock { uint8_t scales[16]; uint8_t qs[64]; half2 dm; };
struct Q6KBlock { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; };
struct Q40Block { half d; uint8_t qs[16]; };
struct Q50Block { half d; uint8_t qh[4]; uint8_t qs[16]; };
struct Q80Block { half d; int8_t qs[32]; };
struct IQ4NLBlock { half d; uint8_t qs[16]; };
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(Q2KBlock) == 84 && alignof(Q2KBlock) == 4 && offsetof(Q2KBlock, qs) == 16 &&
              offsetof(Q2KBlock, dm) == 80);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 && offsetof(Q6KBlock, qh) == 128 &&
              offsetof(Q6KBlock, scales) == 192 && offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 && offsetof(Q50Block, qh) == 2 &&
              offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

inline int dp4a(int a, int b, int c) { return ::own::m15::dp4a(a, b, c); }
inline int byte_perm(uint32_t x, uint32_t y, uint32_t s) { return (int) ::own::m15::byte_perm(x, y, s); }
inline int vsubss4(int a, int b) { return ::own::m15::vsubss4(a, b); }
inline float low(const half2& v) { return (float) v[0]; }
inline float high(const half2& v) { return (float) v[1]; }
inline int load_int(const void* p, int i) { return static_cast<const int*>(p)[i]; }

// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment: a pair of 16-bit loads, little-endian combine.
inline int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    return (int) ((uint32_t) x[2 * i32] | ((uint32_t) x[2 * i32 + 1] << 16));
}

// The pinned nonlinear IQ4 codebook.
alignas(4) inline constexpr int8_t iq4nl_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                       1,    13,   25,  38,  53,  69,  89,  113};
struct Int2 { int x, y; };

#if STRATA_XE_IQ4_LUT_SWAR
inline uint32_t bsel(uint32_t a, uint32_t b, uint32_t m) {
#if defined(__SYCL_DEVICE_ONLY__)
    return sycl::bitselect(a, b, m);
#else
    return (a & ~m) | (b & m);
#endif
}
// four nibbles (one per byte, 0..15) through the codebook: a bit-select tree
inline uint32_t iq4_lut4_swar(uint32_t q4) {
    constexpr uint32_t kTab[16] = {0x81818181u, 0x98989898u, 0xadadadadu, 0xbfbfbfbfu, 0xcfcfcfcfu, 0xddddddddu,
                                   0xeaeaeaeau, 0xf6f6f6f6u, 0x01010101u, 0x0d0d0d0du, 0x19191919u, 0x26262626u,
                                   0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u};
    uint32_t mask[4];
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (q4 >> i) & 0x01010101u;
        mask[i] = (b << 8) - b;
    }
    uint32_t a[8], b[4], c[2];
    for (int i = 0; i < 8; ++i) a[i] = bsel(kTab[2 * i], kTab[2 * i + 1], mask[0]);
    for (int i = 0; i < 4; ++i) b[i] = bsel(a[2 * i], a[2 * i + 1], mask[1]);
    for (int i = 0; i < 2; ++i) c[i] = bsel(b[2 * i], b[2 * i + 1], mask[2]);
    return bsel(c[0], c[1], mask[3]);
}
#endif

// {low nibbles, high nibbles} of q4 through the codebook (CUDA's get_int_from_table_16)
inline Int2 iq4_table_lookup(int q4) {
#if STRATA_XE_IQ4_LUT_SWAR
    const uint32_t u = (uint32_t) q4;
    return {(int) iq4_lut4_swar(u & 0x0F0F0F0Fu), (int) iq4_lut4_swar((u >> 4) & 0x0F0F0F0Fu)};
#else
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | (((uint32_t) q4 & 0x88888888) >> 1);
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t lo = (uint32_t) byte_perm(table32[0], table32[1], (uint32_t) q4 >> shift);
        const uint32_t hi = (uint32_t) byte_perm(table32[2], table32[3], (uint32_t) q4 >> shift);
        tmp[i] = (uint32_t) byte_perm(lo, hi, low_high_selection_indices >> shift);
    }
    return {byte_perm(tmp[0], tmp[1], 0x6420), byte_perm(tmp[0], tmp[1], 0x7531)};
#endif
}

// ---------------------------------------------------------------- the pinned dot expressions
// vec_dot_q2_K_q8_1_impl_mmvq: a 4-bit scale and a 4-bit min a 16 values, the min against the Q8_1 values' sum by
// DP4A with the min in every byte
inline float q2_q8_dot_impl(int v, const int* u, const uint8_t* scales, const half2& dm2, const float* d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int sc = scales[2 * (ptrdiff_t) i];
        const int vi = (v >> (2 * i)) & 0x03030303;
        sumf_d += d8[i] * (float) (dp4a(vi, u[i], 0) * (sc & 0xF));
        int m = sc >> 4;
        m |= m << 8;
        m |= m << 16;
        sumf_m += d8[i] * (float) dp4a(m, u[i], 0);
    }
    return low(dm2) * sumf_d - high(dm2) * sumf_m;
}

// vec_dot_q6_K_q8_1: signed per-16-element scales, signed-byte subtraction, DP4A order, the float accumulation sequence.
inline float q6_q8_dot_impl(int vl, int vh, const int* u, const int8_t* scales, float d, const float* d8) {
    float sumf = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

// The four 32-element formats use native two-byte loads and VDR=2.  The affine Q4_0/Q5_0 correction consumes the
// original-input sum stored in Q8_1, exactly as the pinned CUDA dot does.
inline float small_q8_dot(const Q40Block* w, const Q81Block* x, int iqs) {
    int sumi = 0;
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = dp4a(vi0, load_int(x->qs, iqs + i), sumi);
        sumi = dp4a(vi1, load_int(x->qs, iqs + i + 4), sumi);
    }
    const float d = (float) w->d;
    return d * (sumi * low(x->ds) - 4 * high(x->ds));
}
inline float small_q8_dot(const Q50Block* w, const Q81Block* x, int iqs) {
    int sumi = 0;
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = dp4a(vi0, load_int(x->qs, iqs + i), sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = dp4a(vi1, load_int(x->qs, iqs + i + 4), sumi);
    }
    const float d = (float) w->d;
    return d * (sumi * low(x->ds) - 8 * high(x->ds));
}
inline float small_q8_dot(const Q80Block* w, const Q81Block* x, int iqs) {
    int sumi = 0;
    for (int i = 0; i < 2; ++i) sumi = dp4a(load_int_b2(w->qs, iqs + i), load_int(x->qs, iqs + i), sumi);
    const float d0 = (float) w->d;
    const float d1 = low(x->ds);
    return d0 * d1 * float(sumi);
}
inline float small_q8_dot(const IQ4NLBlock* w, const Q81Block* x, int iqs) {
    int sumi = 0;
    for (int i = 0; i < 2; ++i) {
        const Int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = dp4a(v.x, load_int(x->qs, iqs + i), sumi);
        sumi = dp4a(v.y, load_int(x->qs, iqs + i + 4), sumi);
    }
    return (float) w->d * low(x->ds) * sumi;
}

// ---------------------------------------------------------------- per-format iteration traits
// `load` is everything that depends only on the weight block; `apply` is the activation loads and the pinned
// expression, once per column.
// Q2_0: each thread handles one 32-element chunk.  The weight block is only 2-byte aligned, so qs is loaded as int16_t.
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    static W load(const Block* w, int iqs) {
        W r;
        r.d2 = (float) w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const uint32_t qe = (uint32_t) byte_perm(0x020100ff, 0x020100ff, (uint32_t) (q >> 0));
            const uint32_t qo = (uint32_t) byte_perm(0x020100ff, 0x020100ff, (uint32_t) (q >> 2));
            r.qx[j] = byte_perm(qe, qo, 0x5140);
            r.qy[j] = byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    static float apply(const W& r, const Q81Block* x, int iqs) {
        const Q81Block* chunk = x + iqs;
        int sumi = 0;
        for (int j = 0; j < 4; ++j) {
            sumi = dp4a(load_int(chunk->qs, j * 2), r.qx[j], sumi);
            sumi = dp4a(load_int(chunk->qs, j * 2 + 1), r.qy[j], sumi);
        }
        return r.d2 * low(chunk->ds) * sumi;
    }
};
// The signed values and the scales of a lane's Q3_K chunk are worked out once in load() and reused for every column.
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    static int kqs(int tid) { return tid % 16; }
    struct W { int vi[4], sc[4]; float d; int bq8_offset; };
    static W load(const Block* w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = (float) w->d;
        const int vl = load_int_b2(w->qs, iqs);
        const int vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        for (int i = 0; i < 4; ++i) {
            const int isc = scale_offset + 2 * i;
            const int sc_low = (w->scales[isc % 8] >> (4 * (isc / 8))) & 0xf;
            const int sc_high = ((w->scales[8 + isc % 4] >> (2 * (isc / 4))) & 3) << 4;
            r.sc[i] = (sc_low | sc_high) - 32;
            r.vi[i] = vsubss4((vl >> (2 * i)) & 0x03030303, ((vh >> i) << 2) & 0x04040404);
        }
        return r;
    }
    static float apply(const W& r, const Q81Block* x, int iqs) {
        float sumf = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int u = load_int(x[r.bq8_offset + i].qs, iqs % 8);
            sumf += low(x[r.bq8_offset + i].ds) * (float) (dp4a(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};
// vec_dot_q2_K_q8_1: QI2_K = 16 lanes a block, each one 32-bit word of qs against four Q8_1 blocks
struct Q2KTraits {
    using Block = Q2KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    static int kqs(int tid) { return tid % 16; }
    struct W { int v; half2 dm; const uint8_t* scales; int bq8_offset; };
    static W load(const Block* w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scales = w->scales + (iqs - iqs % 8 + (iqs % 8) / 4);
        r.v = load_int(w->qs, iqs);
        r.dm = w->dm;
        return r;
    }
    static float apply(const W& r, const Q81Block* x, int iqs) {
        int u[4];
        float d8[4];
        for (int i = 0; i < 4; ++i) {
            u[i] = load_int(x[r.bq8_offset + i].qs, iqs % 8);
            d8[i] = low(x[r.bq8_offset + i].ds);
        }
        return q2_q8_dot_impl(r.v, u, r.scales, r.dm, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh; float d; const int8_t* scales; int bq8_offset; };
    static W load(const Block* w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = (float) w->d;
        return r;
    }
    static float apply(const W& r, const Q81Block* x, int iqs) {
        int u[2];
        float d8[2];
        for (int i = 0; i < 2; ++i) {
            u[i] = load_int(x[r.bq8_offset + 2 * i].qs, iqs % 8);
            d8[i] = low(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_impl(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves the pinned 64/32-block iteration and
// 2048/1024-element small-K thresholds.
template <typename Weight, int Qi>
struct SmallTraits {
    using Block = Weight;
    static constexpr int DIV = 32, T = Qi / 2, KBY = 1, BPI = 2 * WARPS * WARP / Qi;
    static int kqs(int tid) { return 2 * (tid % (Qi / 2)); }
    struct W { const Weight* w; };
    static W load(const Block* w, int) { return W{w}; }
    static float apply(const W& r, const Q81Block* x, int k) { return small_q8_dot(r.w, x, k); }
};
using Q40Traits = SmallTraits<Q40Block, 4>;
using Q50Traits = SmallTraits<Q50Block, 4>;
using Q80Traits = SmallTraits<Q80Block, 8>;
using IQ4NLTraits = SmallTraits<IQ4NLBlock, 4>;

// ---------------------------------------------------------------- the kernels (SIMD32)
inline float warp_sum(const sycl::sub_group& sg, float x) {
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += sycl::permute_group_by_xor(sg, x, offset);
    return x;
}

// NW warps per work-group and ROWS rows per work-group, partial sums through SLM.  The EXACT layout (NW = 4, ROWS = 1, or 4
// for small K) is the ncols = 1 layout and keeps every column bitwise equal to a single-column call.  The UPSTREAM layout
// (multi_exact = false) is llama.cpp's multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows).
template <typename F, int NCOLS, int NW, int ROWS>
inline sycl::event launch_kernel(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                                 size_t groups) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    constexpr int PW = NW - 1 > 0 ? NW - 1 : 1;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(sycl::range<1>(PW * NCOLS * ROWS * WARP), h);
        h.parallel_for(sycl::nd_range<1>(groups * NW * WARP, NW * WARP),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            constexpr int BPI = F::BPI * NW / WARPS;           // blocks per iteration scale with the warp count
            const sycl::sub_group sg = it.get_sub_group();
            const int ty = (int) sg.get_group_linear_id(), tx = (int) sg.get_local_linear_id();
            const int tid = WARP * ty + tx;
            const int row0 = ROWS * (int) it.get_group(0);
            const int blocks_per_row = n_in / F::DIV;
            const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
            float tmp[NCOLS][ROWS] = {};
            for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
                const int kby = kbx * F::KBY;
                const int kqs = F::kqs(tid);
                #pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    // guard: a partial row group reads no row past n_out
                    if (row0 + i < n_out) {
                        const typename F::W wv = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
                        #pragma unroll
                        for (int j = 0; j < NCOLS; ++j)
                            tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
                    }
                }
            }
            auto at = [&](int l, int j, int i, int lane) -> float& {
                return partial[((l * NCOLS + j) * ROWS + i) * WARP + lane];
            };
            if (ty > 0) {
                #pragma unroll
                for (int j = 0; j < NCOLS; ++j)
                    #pragma unroll
                    for (int i = 0; i < ROWS; ++i) at(ty - 1, j, i, tx) = tmp[j][i];
            }
            sycl::group_barrier(it.get_group());
            if (ty > 0) return;
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                #pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    for (int l = 0; l < NW - 1; ++l) tmp[j][i] += at(l, j, i, tx);
                    tmp[j][i] = warp_sum(sg, tmp[j][i]);
                    if (tx == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
                }
            }
        });
    });
}

// One sub-group a row, RPG rows a work-group; the sub-group walks the row's blocks (WARP / T at a time), applies each
// loaded block to every column, and reduces by xor within the sub-group: no local memory and no barrier.
// With `weights2` (a second matrix of the same type and shape), rows n_out .. 2 n_out - 1 are its rows, written to y2.
template <typename F, int NCOLS, int RPG>
inline sycl::event launch_row(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                              const void* weights2 = nullptr, float* y2 = nullptr) {
    static_assert(WARP % F::T == 0, "a block's lanes must divide the sub-group");
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const int rows_all = weights2 ? 2 * n_out : n_out;
    const std::size_t groups = (std::size_t(rows_all) + RPG - 1) / RPG;
    return q.parallel_for(sycl::nd_range<1>(groups * RPG * WARP, std::size_t(RPG) * WARP),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        int row = (int) it.get_group(0) * RPG + (int) sg.get_group_linear_id();
        if (row >= rows_all) return;                        // whole sub-groups only, and no barrier follows
        const void* wsrc = weights;
        float* ydst = y;
        if (row >= n_out) {   // the second matrix
            row -= n_out;
            wsrc = weights2;
            ydst = y2;
        }
        const auto* w = static_cast<const typename F::Block*>(wsrc);
        const int blocks_per_row = n_in / F::DIV;
        const int x_stride = n_in / Q8K;
        const int kqs = F::kqs(lane);
        float tmp[NCOLS] = {};
        for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += WARP / F::T) {
            const typename F::W wv = F::load(w + std::size_t(row) * blocks_per_row + kbx, kqs);
            for (int j = 0; j < NCOLS; ++j)
                tmp[j] += F::apply(wv, x + std::size_t(j) * x_stride + std::size_t(kbx) * F::KBY, kqs);
        }
        for (int j = 0; j < NCOLS; ++j) {
            const float s = warp_sum(sg, tmp[j]);
            if (lane == 0) ydst[std::size_t(j) * n_out + row] = s;
        }
    });
}

template <typename F>
constexpr int steps_of(int n_in) { return (n_in / F::DIV + WARP / F::T - 1) / (WARP / F::T); }

template <typename F, int NCOLS>
inline void launch_n(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                     bool multi_exact) {
    if (NCOLS > 1 && !multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        launch_kernel<F, NCOLS, NW, 2>(q, weights, x_q8_1, y, n_in, n_out, (std::size_t(n_out) + 1) / 2);
        return;
    }
    // A sub-group alone walks a row in ceil(blocks / (WARP / T)) dependent steps: up to 10 it beats the work-group layout,
    // beyond it the work-group's four sub-groups win.
    if (steps_of<F>(n_in) <= 10) {
        launch_row<F, NCOLS, 8>(q, weights, x_q8_1, y, n_in, n_out);
        return;
    }
    if (n_in / F::DIV < F::BPI)
        launch_kernel<F, NCOLS, WARPS, WARPS>(q, weights, x_q8_1, y, n_in, n_out,
                                              (std::size_t(n_out) + WARPS - 1) / WARPS);
    else
        launch_kernel<F, NCOLS, WARPS, 1>(q, weights, x_q8_1, y, n_in, n_out, std::size_t(n_out));
}

template <typename F>
inline void launch_f(sycl::queue& q, const void* w, const void* x, float* y, int n_in, int n_out, int ncols,
                     bool multi_exact) {
    switch (ncols) {
    case 1: launch_n<F, 1>(q, w, x, y, n_in, n_out, multi_exact); break;
    case 2: launch_n<F, 2>(q, w, x, y, n_in, n_out, multi_exact); break;
    case 3: launch_n<F, 3>(q, w, x, y, n_in, n_out, multi_exact); break;
    case 4: launch_n<F, 4>(q, w, x, y, n_in, n_out, multi_exact); break;
    case 5: launch_n<F, 5>(q, w, x, y, n_in, n_out, multi_exact); break;
    case 6: launch_n<F, 6>(q, w, x, y, n_in, n_out, multi_exact); break;
    case 7: launch_n<F, 7>(q, w, x, y, n_in, n_out, multi_exact); break;
    case 8: launch_n<F, 8>(q, w, x, y, n_in, n_out, multi_exact); break;
    default: break;
    }
}

// the pair in one launch where launch_n would take launch_row (a row of at most 10 steps; exact multi-column layout);
// false, launching nothing, otherwise
template <typename F>
inline bool launch_pair_f(sycl::queue& q, const void* w1, const void* w2, const void* x, float* y1, float* y2, int n_in,
                          int n_out, int ncols, bool multi_exact) {
    if ((ncols > 1 && !multi_exact) || steps_of<F>(n_in) > 10) return false;
    switch (ncols) {
    case 1: launch_row<F, 1, 8>(q, w1, x, y1, n_in, n_out, w2, y2); break;
    case 2: launch_row<F, 2, 8>(q, w1, x, y1, n_in, n_out, w2, y2); break;
    case 3: launch_row<F, 3, 8>(q, w1, x, y1, n_in, n_out, w2, y2); break;
    case 4: launch_row<F, 4, 8>(q, w1, x, y1, n_in, n_out, w2, y2); break;
    case 5: launch_row<F, 5, 8>(q, w1, x, y1, n_in, n_out, w2, y2); break;
    case 6: launch_row<F, 6, 8>(q, w1, x, y1, n_in, n_out, w2, y2); break;
    case 7: launch_row<F, 7, 8>(q, w1, x, y1, n_in, n_out, w2, y2); break;
    case 8: launch_row<F, 8, 8>(q, w1, x, y1, n_in, n_out, w2, y2); break;
    default: return false;
    }
    return true;
}

}  // namespace detail

/// y (n_out x ncols, column stride n_out) = W (n_out rows of n_in) * x_q8_1 (ncols Q8_1 columns).  ncols 1..8.
/// Returns false, launching nothing, for a type this header does not serve or ncols outside 1..8.
inline bool launch(sycl::queue& q, int ggml_type, const void* W, const void* x_q8_1, float* y, int n_in, int n_out,
                   int ncols, bool multi_exact) {
    using namespace detail;
    if (ncols < 1 || ncols > 8) return false;
    switch (ggml_type) {
    case kTypeQ40: launch_f<Q40Traits>(q, W, x_q8_1, y, n_in, n_out, ncols, multi_exact); return true;
    case kTypeQ50: launch_f<Q50Traits>(q, W, x_q8_1, y, n_in, n_out, ncols, multi_exact); return true;
    case kTypeQ80: launch_f<Q80Traits>(q, W, x_q8_1, y, n_in, n_out, ncols, multi_exact); return true;
    case kTypeQ2K: launch_f<Q2KTraits>(q, W, x_q8_1, y, n_in, n_out, ncols, multi_exact); return true;
    case kTypeQ3K: launch_f<Q3KTraits>(q, W, x_q8_1, y, n_in, n_out, ncols, multi_exact); return true;
    case kTypeQ6K: launch_f<Q6KTraits>(q, W, x_q8_1, y, n_in, n_out, ncols, multi_exact); return true;
    case kTypeIQ4NL: launch_f<IQ4NLTraits>(q, W, x_q8_1, y, n_in, n_out, ncols, multi_exact); return true;
    case kTypeQ20: launch_f<Q20Traits>(q, W, x_q8_1, y, n_in, n_out, ncols, multi_exact); return true;
    default: return false;
    }
}

/// Two matrices of one type and shape over the same activations in one launch (W0 -> y0, W1 -> y1), every output the two
/// single launches' bits.  False, launching nothing, where that layout does not apply (a row of more than 10 steps,
/// ncols > 1 without multi_exact, an unsupported type).
inline bool launch_pair(sycl::queue& q, int ggml_type, const void* W0, const void* W1, const void* x_q8_1, float* y0,
                        float* y1, int n_in, int n_out, int ncols, bool multi_exact) {
    using namespace detail;
    switch (ggml_type) {
    case kTypeQ40: return launch_pair_f<Q40Traits>(q, W0, W1, x_q8_1, y0, y1, n_in, n_out, ncols, multi_exact);
    case kTypeQ50: return launch_pair_f<Q50Traits>(q, W0, W1, x_q8_1, y0, y1, n_in, n_out, ncols, multi_exact);
    case kTypeQ80: return launch_pair_f<Q80Traits>(q, W0, W1, x_q8_1, y0, y1, n_in, n_out, ncols, multi_exact);
    case kTypeQ2K: return launch_pair_f<Q2KTraits>(q, W0, W1, x_q8_1, y0, y1, n_in, n_out, ncols, multi_exact);
    case kTypeQ3K: return launch_pair_f<Q3KTraits>(q, W0, W1, x_q8_1, y0, y1, n_in, n_out, ncols, multi_exact);
    case kTypeQ6K: return launch_pair_f<Q6KTraits>(q, W0, W1, x_q8_1, y0, y1, n_in, n_out, ncols, multi_exact);
    case kTypeIQ4NL: return launch_pair_f<IQ4NLTraits>(q, W0, W1, x_q8_1, y0, y1, n_in, n_out, ncols, multi_exact);
    case kTypeQ20: return launch_pair_f<Q20Traits>(q, W0, W1, x_q8_1, y0, y1, n_in, n_out, ncols, multi_exact);
    default: return false;
    }
}

}  // namespace own::mmvq_extra_b70
