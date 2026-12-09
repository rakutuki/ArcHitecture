// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/mmvq_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/mmvq_b70.hpp - ArcHitecture M4-3a: the decode MMVQ (a quantized weight row against q8_1 activations, 1..8
// columns) of Q8_0 rows, Q6_K rows, Q4_K, Q5_K and IQ4_XS, written for the B70 (Xe2, SIMD16).  Header only (SYCL 2020),
// self-contained.  The weight formats and the dot expressions are llama.cpp's (MIT), as the engine's native_mmvq.cpp has
// them; here only the thread mapping differs.
//
// Layout: sub-group 16, P sub-groups a row (P = 1 no split, P = 2, 4, 8 split-K).  Every lane
// decodes its weight block ONCE per K-step and dots it against every column (NCOLS 1..8), so each column does exactly
// the arithmetic of NCOLS == 1 (the same per-lane order, the same xor butterfly): every column is bitwise the
// single-column call.  Default 128 GRF (no grf_size), no local memory and no barrier except the split-K ones.  Pointers
// step through the K loop (no `base + k * odd stride` indexing, which IGC on Windows has miscompiled).
//
// Formats (a row of n_in values; bpr = blocks per row)
//   Q8_0 rows (kTypeQ8Rows)   n_in % 64 == 0, bpr = n_in / 32: the row's qs (32 B a block), then its d (2 B a block)
//   Q6_K rows (kTypeQ6KRows)  n_in % 512 == 0, bpr = n_in / 256: ql (128 B a block), qh (64), scales (16), d (2), each array
//                             in block order
//   Q4_K / Q5_K / IQ4_XS      GGUF blocks of 144 / 176 / 136 bytes per 256 values, n_in % 256 == 0
// Activations: ggml's block_q8_1 (36 B per 32 values), column j at x + j * n_in / 32 blocks; y column j at y + j * n_out.
//
// Variants (var), each picking P sub-groups a row (split-K over K blocks, P in 1, 2, 4, 8) per format, n_in and n_out (pick_cfg):
//   0 production default (verified B70 winners: long n_in >= 4096 -> P4 except Q4_K P1R4; short -> P1R4, Q6_K P2, Q8 P2 below
//   65536 rows); 1 and 2 are A/B alternatives (more / fewer split-K sub-groups, 8-SG work-groups of 128).
//   P = 1: 4 (or 8) rows a work-group, no SLM, no barrier; P >= 2: one SLM float a part, row and column, one barrier.
//   `weights2` / `y2`: a second matrix of the same type and shape in the same launch (rows n_out .. 2 n_out - 1), every
//   row's arithmetic unchanged.
#pragma once

#include <sycl/sycl.hpp>
#include "../../runtime/env_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
extern SYCL_EXTERNAL int __spirv_SDotKHR(int a, int b, int packed_format);   // 0: PackedVectorFormat4x8Bit
#endif

namespace own::mmvq_b70 {

constexpr int kVariants = 3;
constexpr int kTypeQ4K = 12, kTypeQ5K = 13, kTypeIQ4XS = 23;
constexpr int kTypeQ6KRows = 0x58530001, kTypeQ8Rows = 0x58530002;   // the engine's kNativeQ6KRows / kNativeQ8Rows
constexpr int kLanes = 16;                                            // sub-group size
constexpr int kMaxCols = 8;

// c + the 4 x int8 dot product of a and b (SPIR-V OpSDot, no saturation)
inline int dot4x8(int a, int b, int c) {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
    return c + __spirv_SDotKHR(a, b, 0);
#else
    for (int k = 0; k < 4; ++k) c += (int) (int8_t) ((uint32_t) a >> (8 * k)) * (int) (int8_t) ((uint32_t) b >> (8 * k));
    return c;
#endif
}

inline uint32_t bsel(uint32_t a, uint32_t b, uint32_t m) {   // bit i of the result: a's where m's bit is 0, else b's
#if defined(__SYCL_DEVICE_ONLY__)
    return sycl::bitselect(a, b, m);
#else
    return (a & ~m) | (b & m);
#endif
}

// kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113} for four nibbles at once (one per byte,
// 0..15): a bit-select tree, level i selecting by bit i of every nibble (a byte's mask is 0xFF or 0).
inline uint32_t iq4_lut4_swar(uint32_t q4) {
    constexpr uint32_t kTab[16] = {0x81818181u, 0x98989898u, 0xadadadadu, 0xbfbfbfbfu, 0xcfcfcfcfu, 0xddddddddu,
                                   0xeaeaeaeau, 0xf6f6f6f6u, 0x01010101u, 0x0d0d0d0du, 0x19191919u, 0x26262626u,
                                   0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u};
    uint32_t mask[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (q4 >> i) & 0x01010101u;
        mask[i] = (b << 8) - b;   // 0/1 in a byte -> 0/255, no carry to its neighbour
    }
    uint32_t a[8], b[4], c[2];
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = bsel(kTab[2 * i], kTab[2 * i + 1], mask[0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = bsel(a[2 * i], a[2 * i + 1], mask[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) c[i] = bsel(b[2 * i], b[2 * i + 1], mask[2]);
    return bsel(c[0], c[1], mask[3]);
}

struct Int2 { int x, y; };
// the codebook values of a word's low nibbles (x) and high nibbles (y), four int8 each
inline Int2 iq4_lut_pair(uint32_t q4) {
    return {(int) iq4_lut4_swar(q4 & 0x0F0F0F0Fu), (int) iq4_lut4_swar((q4 >> 4) & 0x0F0F0F0Fu)};
}

// sum of a sub-group of 16: four xor steps
inline float reduce16(const sycl::sub_group& sg, float v) {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

struct Q81Block { sycl::half2 ds; int8_t qs[32]; };
struct Q4KBlock { sycl::half2 dm; uint8_t scales[12]; uint8_t qs[128]; };
struct Q5KBlock { sycl::half2 dm; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct IQ4XSBlock { sycl::half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4, "q8_1 block");
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4, "q4_K block");
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4, "q5_K block");
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2, "iq4_xs block");

inline int load_i32(const void* p, int i) { return static_cast<const int*>(p)[i]; }
inline uint32_t load_u32(const void* p, int i) { return static_cast<const uint32_t*>(p)[i]; }

// the K-quants' 6-bit scales and mins of the two Q8_1 blocks bq8_offset, bq8_offset + 1 (bq8_offset even):
// sc[0], sc[1] the scales, sc[2], sc[3] the mins
inline void unpack_k_scales_b70(const uint8_t* scales8, int bq8_offset, uint8_t sc[4]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    const uint32_t a0 = ((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi);
    const uint32_t a1 = ((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi);
    sc[0] = (uint8_t) (a0 & 0xffu);
    sc[1] = (uint8_t) ((a0 >> 8) & 0xffu);
    sc[2] = (uint8_t) (a1 & 0xffu);
    sc[3] = (uint8_t) ((a1 >> 8) & 0xffu);
}

// four 6-bit codes (0..63, one per byte) minus 32, bytewise: no borrow across bytes
inline int sub32_4bytes(uint32_t u) { return (int) (((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u); }

// ---------------------------------------------------------------------------------------------------------------------
// the five row kernels' lane bodies.  run<NC, P>: this lane's blocks of the row (P = 1: all of the row's K-steps; P = 2:
// every second step, `part` 0 or 1), into tmp[0..NC-1].  kDiv = values a block holds, kBytes = bytes a block takes in a
// row; `x` the first q8_1 block of column 0, `xs` the q8_1 blocks of a column.
// ---------------------------------------------------------------------------------------------------------------------
struct FmtQ8 {
    static constexpr int kDiv = 32, kBytes = 34;
    // 16 lanes = 4 blocks a step, 4 lanes (8 weight bytes each) a block
    template <int NC, int P>
    static inline void run(const uint8_t* row, int bpr, const Q81Block* x, int xs, int lane, int part, float (&tmp)[NC]) {
        constexpr int kStep = 4 * P;
        const int blk_in = lane >> 2, pair = lane & 3;
        const int kbx0 = part * 4 + blk_in;
        const uint8_t* qs_p = row + size_t(kbx0) * 32 + pair * 8;   // the row is only 4-byte aligned: two int loads
        const sycl::half* d_p = reinterpret_cast<const sycl::half*>(row + size_t(bpr) * 32) + kbx0;
        const Q81Block* xp[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) xp[j] = x + size_t(j) * xs + kbx0;
        for (int kbx = kbx0; kbx < bpr; kbx += kStep) {
            const int w0 = load_i32(qs_p, 0), w1 = load_i32(qs_p, 1);
            const float dw = (float) (*d_p);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int x0 = load_i32(xp[j]->qs, pair * 2), x1 = load_i32(xp[j]->qs, pair * 2 + 1);
                const float dx = (float) xp[j]->ds[0];
                const int sumi = dot4x8(w0, x0, dot4x8(w1, x1, 0));
                tmp[j] += dw * dx * float(sumi);
                xp[j] += kStep;
            }
            qs_p += kStep * 32;
            d_p += kStep;
        }
    }
};

// One half (64 ql bytes, 32 qh bytes, 8 scales, 128 values) of a Q6_K block for one sub-group of 16 lanes: lane = 8 s + sub
// (s 0..1 picks the ql 32-byte quarter pair, so the 16 lanes' ql loads are one contiguous 64 B).  Only two decoded weight
// words and two scales are live.  `xh[j]`: column j's q8_1 block of this half's first 32 values.
template <int NC>
inline void q6_half(const uint8_t* ql_h, const uint8_t* qh_h, const int8_t* sc_h, const sycl::half* d_p,
                    const Q81Block* const (&xh)[NC], int lane, float (&tmp)[NC]) {
    const int s = lane >> 3, sub = lane & 7, sc_off = 2 * s + (sub >> 2);
    const uint32_t ql_w = load_u32(ql_h, lane);
    const uint32_t qh_w = load_u32(qh_h, sub) >> (2 * s);
    const int w0 = sub32_4bytes((ql_w & 0x0F0F0F0Fu) | ((qh_w << 4) & 0x30303030u));
    const int w1 = sub32_4bytes(((ql_w >> 4) & 0x0F0F0F0Fu) | (qh_w & 0x30303030u));
    const int s0 = sc_h[sc_off], s1 = sc_h[sc_off + 4];
    const float dw = (float) (*d_p);
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const Q81Block* xb = xh[j] + s;
        tmp[j] += dw * ((float) xb[0].ds[0] * float(dot4x8(w0, load_i32(xb[0].qs, sub), 0) * s0) +
                        (float) xb[2].ds[0] * float(dot4x8(w1, load_i32(xb[2].qs, sub), 0) * s1));
    }
}

struct FmtQ6 {
    static constexpr int kDiv = 256, kBytes = 210;
    // P = 1: one sub-group does both halves of every block (outer block, inner half).  P >= 2: sub-group `part` takes half
    // part & 1 of the blocks kbx = (part >> 1), +P/2, +2 P/2, ...  (P = 2: half `part` of every block).
    template <int NC, int P>
    static inline void run(const uint8_t* row, int bpr, const Q81Block* x, int xs, int lane, int part, float (&tmp)[NC]) {
        if constexpr (P == 1) {
            const uint8_t* ql_p = row;
            const uint8_t* qh_p = row + size_t(bpr) * 128;
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(row + size_t(bpr) * 192);
            const sycl::half* d_p = reinterpret_cast<const sycl::half*>(row + size_t(bpr) * 208);
            const Q81Block* xp[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) xp[j] = x + size_t(j) * xs;
            for (int kbx = 0; kbx < bpr; ++kbx) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const Q81Block* xh[NC];
#pragma unroll
                    for (int j = 0; j < NC; ++j) xh[j] = xp[j] + h * 4;
                    q6_half<NC>(ql_p + h * 64, qh_p + h * 32, sc_p + h * 8, d_p, xh, lane, tmp);
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) xp[j] += 8;
                ql_p += 128;
                qh_p += 64;
                sc_p += 16;
                d_p += 1;
            }
        } else {
            constexpr int kStep = P / 2;
            const int h = part & 1, kbx0 = part >> 1;
            const uint8_t* ql_p = row + size_t(h) * 64 + size_t(kbx0) * 128;
            const uint8_t* qh_p = row + size_t(bpr) * 128 + size_t(h) * 32 + size_t(kbx0) * 64;
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(row + size_t(bpr) * 192) + h * 8 + kbx0 * 16;
            const sycl::half* d_p = reinterpret_cast<const sycl::half*>(row + size_t(bpr) * 208) + kbx0;
            const Q81Block* xp[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) xp[j] = x + size_t(j) * xs + size_t(h) * 4 + size_t(kbx0) * 8;
            for (int kbx = kbx0; kbx < bpr; kbx += kStep) {
                q6_half<NC>(ql_p, qh_p, sc_p, d_p, xp, lane, tmp);
#pragma unroll
                for (int j = 0; j < NC; ++j) xp[j] += kStep * 8;
                ql_p += kStep * 128;
                qh_p += kStep * 64;
                sc_p += kStep * 16;
                d_p += kStep;
            }
        }
    }
};

struct FmtQ4K {
    static constexpr int kDiv = 256, kBytes = 144;
    // 16 lanes = one block a step: lane (g, sub) takes the 8 weight bytes at 32 g + 4 sub (and +16) for Q8_1 blocks 2g, 2g+1
    template <int NC, int P>
    static inline void run(const uint8_t* row, int bpr, const Q81Block* x, int xs, int lane, int part, float (&tmp)[NC]) {
        const int g = lane >> 2, sub = lane & 3, bq8 = 2 * g;
        const Q4KBlock* bp = reinterpret_cast<const Q4KBlock*>(row) + part;
        const Q81Block* xp[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) xp[j] = x + size_t(j) * xs + size_t(part) * 8;
        for (int kbx = part; kbx < bpr; kbx += P) {
            const uint8_t* ql = bp->qs + 32 * g + 4 * sub;
            const uint32_t ql0 = load_u32(ql, 0), ql4 = load_u32(ql, 4);   // the nibbles are unpacked per column (ALU, no GRF)
            uint8_t sc[4];
            unpack_k_scales_b70(bp->scales, bq8, sc);
            const float d4 = (float) bp->dm[0], m4 = (float) bp->dm[1];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int v00 = (int) (ql0 & 0x0F0F0F0Fu), v10 = (int) (ql4 & 0x0F0F0F0Fu);
                const int v01 = (int) ((ql0 >> 4) & 0x0F0F0F0Fu), v11 = (int) ((ql4 >> 4) & 0x0F0F0F0Fu);
                const Q81Block* xa = xp[j] + bq8;
                const Q81Block* xb = xa + 1;
                const int u0 = load_i32(xa->qs, sub), u1 = load_i32(xa->qs, sub + 4);
                const int u2 = load_i32(xb->qs, sub), u3 = load_i32(xb->qs, sub + 4);
                const float dx0 = (float) xa->ds[0], dx1 = (float) xb->ds[0];
                const int dot1a = dot4x8(v10, u1, dot4x8(v00, u0, 0));
                const int dot2a = dot4x8(0x01010101, u1, dot4x8(0x01010101, u0, 0));
                const int dot1b = dot4x8(v11, u3, dot4x8(v01, u2, 0));
                const int dot2b = dot4x8(0x01010101, u3, dot4x8(0x01010101, u2, 0));
                const float sumf_d = dx0 * float(dot1a * (int) sc[0]) + dx1 * float(dot1b * (int) sc[1]);
                const float sumf_m = dx0 * float(dot2a * (int) sc[2]) + dx1 * float(dot2b * (int) sc[3]);
                tmp[j] += d4 * sumf_d - m4 * sumf_m;
                xp[j] += P * 8;
            }
            bp += P;
        }
    }
};

struct FmtQ5K {
    static constexpr int kDiv = 256, kBytes = 176;
    template <int NC, int P>
    static inline void run(const uint8_t* row, int bpr, const Q81Block* x, int xs, int lane, int part, float (&tmp)[NC]) {
        const int g = lane >> 2, sub = lane & 3, bq8 = 2 * g;
        const Q5KBlock* bp = reinterpret_cast<const Q5KBlock*>(row) + part;
        const Q81Block* xp[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) xp[j] = x + size_t(j) * xs + size_t(part) * 8;
        for (int kbx = part; kbx < bpr; kbx += P) {
            const uint8_t* ql = bp->qs + 32 * g + 4 * sub;
            const uint8_t* qh = bp->qh + 4 * sub;
            const uint32_t ql0 = load_u32(ql, 0), ql4 = load_u32(ql, 4);
            const uint32_t qh0 = load_u32(qh, 0) >> bq8, qh4 = load_u32(qh, 4) >> bq8;
            uint8_t sc[4];
            unpack_k_scales_b70(bp->scales, bq8, sc);
            const float d5 = (float) bp->dm[0], m5 = (float) bp->dm[1];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int v00 = (int) ((ql0 & 0x0F0F0F0Fu) | (((qh0 >> 0) << 4) & 0x10101010u));
                const int v10 = (int) ((ql4 & 0x0F0F0F0Fu) | (((qh4 >> 0) << 4) & 0x10101010u));
                const int v01 = (int) (((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 1) << 4) & 0x10101010u));
                const int v11 = (int) (((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> 1) << 4) & 0x10101010u));
                const Q81Block* xa = xp[j] + bq8;
                const Q81Block* xb = xa + 1;
                const int u0 = load_i32(xa->qs, sub), u1 = load_i32(xa->qs, sub + 4);
                const int u2 = load_i32(xb->qs, sub), u3 = load_i32(xb->qs, sub + 4);
                const float dx0 = (float) xa->ds[0], dx1 = (float) xb->ds[0];
                const int dot1a = dot4x8(v00, u0, dot4x8(v10, u1, 0));
                const int dot2a = dot4x8(0x01010101, u0, dot4x8(0x01010101, u1, 0));
                const int dot1b = dot4x8(v01, u2, dot4x8(v11, u3, 0));
                const int dot2b = dot4x8(0x01010101, u2, dot4x8(0x01010101, u3, 0));
                const float sumf_d = dx0 * float(dot1a * (int) sc[0]) + dx1 * float(dot1b * (int) sc[1]);
                const float sumf_m = dx0 * float(dot2a * (int) sc[2]) + dx1 * float(dot2b * (int) sc[3]);
                tmp[j] += d5 * sumf_d - m5 * sumf_m;
                xp[j] += P * 8;
            }
            bp += P;
        }
    }
};

struct FmtIQ4XS {
    static constexpr int kDiv = 256, kBytes = 136;
    // 16 lanes = 2 blocks a step, 8 lanes (one 32-value sub-block each) a block
    template <int NC, int P>
    static inline void run(const uint8_t* row, int bpr, const Q81Block* x, int xs, int lane, int part, float (&tmp)[NC]) {
        constexpr int kStep = 2 * P;
        const int blk_off = lane >> 3, sb = lane & 7;
        const int kbx0 = part * 2 + blk_off;
        const IQ4XSBlock* bp = reinterpret_cast<const IQ4XSBlock*>(row) + kbx0;   // dereferenced only inside the loop
        const Q81Block* xp[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) xp[j] = x + size_t(j) * xs + size_t(kbx0) * 8;
        for (int kbx = kbx0; kbx < bpr; kbx += kStep) {
            const uint8_t* qs = bp->qs + 16 * sb;
            Int2 v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) v[u] = iq4_lut_pair(load_u32(qs, u));
            const int ls = ((bp->scales_l[sb / 2] >> (4 * (sb & 1))) & 0x0F) | (((bp->scales_h >> (2 * sb)) & 0x03) << 4);
            const float dw = (float) bp->d;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const Q81Block* xb = xp[j] + sb;
                const float dx = (float) xb->ds[0];
                int sumi = 0;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    sumi = dot4x8(v[u].x, load_i32(xb->qs, u), sumi);
                    sumi = dot4x8(v[u].y, load_i32(xb->qs, u + 4), sumi);
                }
                sumi *= ls - 32;
                tmp[j] += dw * dx * float(sumi);
                xp[j] += kStep * 8;
            }
            bp += kStep;
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// the launch
// ---------------------------------------------------------------------------------------------------------------------
// P sub-groups a row.  P = 1: RPG rows a work-group (RPG 4: 64 work-items, RPG 8: 128), no SLM, no barrier.  P >= 2 (split-K):
// P = 2: two rows a work-group (64); P = 4: one row (64); P = 8: one row (128); the parts 1..P-1 put their sub-group sums in
// SLM, one barrier, part 0 adds them in part order.
template <class F, int NC, int P, int RPG>
inline void launch_kernel(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                          const void* weights2, float* y2) {
    constexpr int kRowsWg = P == 1 ? RPG : (P == 2 ? 2 : 1);   // rows a work-group
    constexpr int kWg = P == 1 ? RPG * kLanes : P * kLanes * kRowsWg;
    const int rows_all = weights2 ? 2 * n_out : n_out;
    const size_t groups = (size_t(rows_all) + kRowsWg - 1) / kRowsWg;
    const int bpr = n_in / F::kDiv;
    const size_t row_bytes = size_t(bpr) * F::kBytes;
    const int xs = n_in / 32;
    const auto* w1 = static_cast<const uint8_t*>(weights);
    const auto* w2 = static_cast<const uint8_t*>(weights2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if constexpr (P == 1) {
        q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            int row = (int) it.get_group(0) * kRowsWg + (int) sg.get_group_linear_id();
            if (row >= rows_all) return;   // whole sub-groups only, and no barrier follows
            const uint8_t* wb = w1;
            float* yd = y;
            if (row >= n_out) {            // the second matrix
                row -= n_out;
                wb = w2;
                yd = y2;
            }
            float tmp[NC] = {};
            F::template run<NC, 1>(wb + size_t(row) * row_bytes, bpr, x, xs, lane, 0, tmp);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float s = reduce16(sg, tmp[j]);
                if (lane == 0) yd[size_t(j) * n_out + row] = s;
            }
        });
    } else {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(kRowsWg * P * NC), h);   // [row in group][part][column]
            h.parallel_for(sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int lane = (int) sg.get_local_linear_id();
                const int sgid = (int) sg.get_group_linear_id();
                const int pr = sgid / P, part = sgid % P;
                int row = (int) it.get_group(0) * kRowsWg + pr;
                const bool act = row < rows_all;
                const uint8_t* wb = w1;
                float* yd = y;
                float tmp[NC] = {};
                if (act) {
                    if (row >= n_out) {
                        row -= n_out;
                        wb = w2;
                        yd = y2;
                    }
                    F::template run<NC, P>(wb + size_t(row) * row_bytes, bpr, x, xs, lane, part, tmp);
                }
                float s[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) s[j] = reduce16(sg, tmp[j]);
                if (part != 0 && lane == 0) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) slm[(pr * P + part) * NC + j] = s[j];
                }
                sycl::group_barrier(it.get_group());   // every work-item reaches it, rows past the end included
                if (act && part == 0 && lane == 0) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        float acc = s[j];
                        for (int p = 1; p < P; ++p) acc += slm[(pr * P + p) * NC + j];
                        yd[size_t(j) * n_out + row] = acc;
                    }
                }
            });
        });
    }
}

// launch configurations (what a variant picks per format and n_in)
enum Cfg { kP1R4 = 0, kP1R8, kP2, kP4, kP8 };

template <class F, int NC>
inline void launch_var(sycl::queue& q, const void* w, const void* x, float* y, int n_in, int n_out, int cfg,
                       const void* w2, float* y2) {
    switch (cfg) {
    case kP1R8: launch_kernel<F, NC, 1, 8>(q, w, x, y, n_in, n_out, w2, y2); break;
    case kP2: launch_kernel<F, NC, 2, 0>(q, w, x, y, n_in, n_out, w2, y2); break;
    case kP4: launch_kernel<F, NC, 4, 0>(q, w, x, y, n_in, n_out, w2, y2); break;
    case kP8: launch_kernel<F, NC, 8, 0>(q, w, x, y, n_in, n_out, w2, y2); break;
    default: launch_kernel<F, NC, 1, 4>(q, w, x, y, n_in, n_out, w2, y2); break;
    }
}

// Q4 (opt-in): ARCHI_Q4_MMVQ_2048_CFG = p4 | p1r4 | p1r8 | p8 | p2 forces the launch configuration of Q8 rows ONLY with
// n_in == 2048 and n_out < 65536.  The original's n_in == 2560 default (kP1R4, B70 micro-bench -15.5% .. -24.2%) was measured at 2560
// only, so at 2048 there is NO default override until it is measured (Q6_K is never overridden).  Unset / empty / unknown = -1 = no override (pick_cfg unchanged).  Read once.
inline int cfg_2048_override() {
    static const int v = [] {
        const char* e = archi::env::get("ARCHI_Q4_MMVQ_2048_CFG");
        if (e == nullptr || e[0] == 0) return -1;   // Q4: unmeasured at n_in = 2048, so no default override (the 2560 winner was kP1R4)
        if (std::strcmp(e, "p4") == 0) return (int) kP4;
        if (std::strcmp(e, "p1r4") == 0) return (int) kP1R4;
        if (std::strcmp(e, "p1r8") == 0) return (int) kP1R8;
        if (std::strcmp(e, "p8") == 0) return (int) kP8;
        if (std::strcmp(e, "p2") == 0) return (int) kP2;
        return -1;
    }();
    return v;
}

// ArcHitecture M14 (D3): ARCHI_M14_MMVQ_PAIR (default ON unless "0"): launch_pair_mixed also fuses the pairs it used to split into two
// launches (every mix of Q4_K / Q5_K / IQ4_XS, and Q6_K rows with each of them) - a work-group of 64 runs ITS matrix's own
// configuration, so every row is bit for bit the single launch's.  Only ncols 1..6 are fused (the --spec 4 / --spec 6 windows);
// more columns keep the two launches.  Read once.
inline bool m14_mmvq_pair_on() {
    static const bool on = [] { const char* v = archi::env::get("ARCHI_M14_MMVQ_PAIR"); return !(v != nullptr && v[0] == '0' && v[1] == 0); }();
    return on;
}

// the configuration of variant `var` for a format (m43 B70 tuning), n_in >= 4096 being "long"
inline int pick_cfg(int ggml_type, int var, int n_in, int n_out) {
    if (n_in == 2048 && n_out < 65536 && ggml_type == kTypeQ8Rows) {
        const int ov = cfg_2048_override();
        if (ov >= 0) return ov;
    }
    const bool lng = n_in >= 4096;
    switch (ggml_type) {
    case kTypeIQ4XS:
        if (var == 1) return lng ? kP2 : kP1R4;
        if (var == 2) return lng ? kP4 : kP1R8;
        return lng ? kP4 : kP1R4;
    case kTypeQ8Rows:
        if (var == 1) return lng ? kP8 : kP1R4;
        if (var == 2) return lng ? kP8 : kP1R4;
        return lng ? kP4 : (n_out >= 65536 ? kP1R4 : kP2);
    case kTypeQ6KRows:
        if (var == 1) return lng ? kP8 : kP2;
        if (var == 2) return lng ? kP8 : kP1R4;
        return lng ? kP4 : kP2;
    case kTypeQ5K:
        if (var == 1) return lng ? kP4 : kP2;
        if (var == 2) return lng ? kP8 : kP1R4;
        return lng ? kP4 : kP1R4;
    default:   // Q4_K
        if (var == 1) return lng ? kP4 : kP1R4;
        if (var == 2) return lng ? kP8 : kP1R4;
        return kP1R4;
    }
}

template <class F>
inline void launch_cols(sycl::queue& q, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, int cfg,
                        const void* w2, float* y2) {
    switch (ncols) {
    case 1: launch_var<F, 1>(q, w, x, y, n_in, n_out, cfg, w2, y2); break;
    case 2: launch_var<F, 2>(q, w, x, y, n_in, n_out, cfg, w2, y2); break;
    case 3: launch_var<F, 3>(q, w, x, y, n_in, n_out, cfg, w2, y2); break;
    case 4: launch_var<F, 4>(q, w, x, y, n_in, n_out, cfg, w2, y2); break;
    case 5: launch_var<F, 5>(q, w, x, y, n_in, n_out, cfg, w2, y2); break;
    case 6: launch_var<F, 6>(q, w, x, y, n_in, n_out, cfg, w2, y2); break;
    case 7: launch_var<F, 7>(q, w, x, y, n_in, n_out, cfg, w2, y2); break;
    default: launch_var<F, 8>(q, w, x, y, n_in, n_out, cfg, w2, y2); break;
    }
}

/// One product (and with weights2 / y2 a second one, same type and shape, in the same launch) on `q`.  Returns false,
/// launching nothing, for a type or shape it does not take (the caller keeps the engine's kernel): ggml_type one of the
/// five above, n_in a multiple of 64 (Q8 rows), 512 (Q6_K rows) or 256 (the others), 1 <= ncols <= 8, n_out > 0.
/// Pointers 4-byte aligned, the weights as the type's layout above.  var outside 0..kVariants-1 runs 0; each variant picks its
/// sub-groups a row per format and n_in (pick_cfg).
inline bool launch(sycl::queue& q, int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                   int ncols, int var, const void* weights2 = nullptr, float* y2 = nullptr) {
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || (weights2 == nullptr) != (y2 == nullptr)) return false;
    if (n_in <= 0 || n_out <= 0 || ncols < 1 || ncols > kMaxCols) return false;
    if (var < 0 || var >= kVariants) var = 0;
    const int cfg = pick_cfg(ggml_type, var, n_in, n_out);
    switch (ggml_type) {
    case kTypeQ8Rows:
        if (n_in % 64 != 0) return false;
        launch_cols<FmtQ8>(q, weights, x_q8_1, y, n_in, n_out, ncols, cfg, weights2, y2);
        return true;
    case kTypeQ6KRows:
        if (n_in % 512 != 0) return false;
        launch_cols<FmtQ6>(q, weights, x_q8_1, y, n_in, n_out, ncols, cfg, weights2, y2);
        return true;
    case kTypeQ4K:
        if (n_in % 256 != 0) return false;
        launch_cols<FmtQ4K>(q, weights, x_q8_1, y, n_in, n_out, ncols, cfg, weights2, y2);
        return true;
    case kTypeQ5K:
        if (n_in % 256 != 0) return false;
        launch_cols<FmtQ5K>(q, weights, x_q8_1, y, n_in, n_out, ncols, cfg, weights2, y2);
        return true;
    case kTypeIQ4XS:
        if (n_in % 256 != 0) return false;
        launch_cols<FmtIQ4XS>(q, weights, x_q8_1, y, n_in, n_out, ncols, cfg, weights2, y2);
        return true;
    default: return false;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// M9 pairs of different shapes (and types) in one launch.  Rows 0 .. n_out1 - 1 are matrix 1 (type1, y1, column stride
// n_out1), rows n_out1 .. n_out1 + n_out2 - 1 matrix 2 (type2, y2, stride n_out2).  Each row runs exactly the arithmetic
// of the single launch with the same Cfg, so the pair is bitwise two single launches *when both would pick that Cfg*;
// where the two picks differ (or a type is not one of the fused ones) the two launches are done one by one instead.
// ---------------------------------------------------------------------------------------------------------------------
template <class F1, class F2, int NC, int P>
inline void pair_row(const uint8_t* w1, const uint8_t* w2, int row, int n_out1, size_t rb1, size_t rb2, int bpr1, int bpr2,
                     const Q81Block* x, int xs, int lane, int part, float (&tmp)[NC]) {
    if constexpr (std::is_same_v<F1, F2>) {
        const uint8_t* wb = row < n_out1 ? w1 + size_t(row) * rb1 : w2 + size_t(row - n_out1) * rb1;
        F1::template run<NC, P>(wb, bpr1, x, xs, lane, part, tmp);
    } else {
        if (row < n_out1) F1::template run<NC, P>(w1 + size_t(row) * rb1, bpr1, x, xs, lane, part, tmp);
        else F2::template run<NC, P>(w2 + size_t(row - n_out1) * rb2, bpr2, x, xs, lane, part, tmp);
    }
}

template <class F1, class F2, int NC, int P, int RPG>
inline void launch_kernel_pair(sycl::queue& q, const void* weights1, float* y1, int n_out1, const void* weights2, float* y2,
                               int n_out2, const void* x_q8_1, int n_in) {
    constexpr int kRowsWg = P == 1 ? RPG : (P == 2 ? 2 : 1);
    constexpr int kWg = P == 1 ? RPG * kLanes : P * kLanes * kRowsWg;
    const int rows_all = n_out1 + n_out2;
    const size_t groups = (size_t(rows_all) + kRowsWg - 1) / kRowsWg;
    const int bpr1 = n_in / F1::kDiv, bpr2 = n_in / F2::kDiv;
    const size_t rb1 = size_t(bpr1) * F1::kBytes, rb2 = size_t(bpr2) * F2::kBytes;
    const int xs = n_in / 32;
    const auto* w1 = static_cast<const uint8_t*>(weights1);
    const auto* w2 = static_cast<const uint8_t*>(weights2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if constexpr (P == 1) {
        q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int row = (int) it.get_group(0) * kRowsWg + (int) sg.get_group_linear_id();
            if (row >= rows_all) return;
            float tmp[NC] = {};
            pair_row<F1, F2, NC, 1>(w1, w2, row, n_out1, rb1, rb2, bpr1, bpr2, x, xs, lane, 0, tmp);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float s = reduce16(sg, tmp[j]);
                if (lane == 0) {
                    if (row < n_out1) y1[size_t(j) * n_out1 + row] = s;
                    else y2[size_t(j) * n_out2 + (row - n_out1)] = s;
                }
            }
        });
    } else {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(kRowsWg * P * NC), h);
            h.parallel_for(sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int lane = (int) sg.get_local_linear_id();
                const int sgid = (int) sg.get_group_linear_id();
                const int pr = sgid / P, part = sgid % P;
                const int row = (int) it.get_group(0) * kRowsWg + pr;
                const bool act = row < rows_all;
                float tmp[NC] = {};
                if (act) pair_row<F1, F2, NC, P>(w1, w2, row, n_out1, rb1, rb2, bpr1, bpr2, x, xs, lane, part, tmp);
                float s[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) s[j] = reduce16(sg, tmp[j]);
                if (part != 0 && lane == 0) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) slm[(pr * P + part) * NC + j] = s[j];
                }
                sycl::group_barrier(it.get_group());
                if (act && part == 0 && lane == 0) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        float acc = s[j];
                        for (int p = 1; p < P; ++p) acc += slm[(pr * P + p) * NC + j];
                        if (row < n_out1) y1[size_t(j) * n_out1 + row] = acc;
                        else y2[size_t(j) * n_out2 + (row - n_out1)] = acc;
                    }
                }
            });
        });
    }
}

template <class F1, class F2, int NC>
inline void launch_var_pair(sycl::queue& q, const void* w1, float* y1, int n1, const void* w2, float* y2, int n2, const void* x,
                            int n_in, int cfg) {
    switch (cfg) {
    case kP1R8: launch_kernel_pair<F1, F2, NC, 1, 8>(q, w1, y1, n1, w2, y2, n2, x, n_in); break;
    case kP2: launch_kernel_pair<F1, F2, NC, 2, 0>(q, w1, y1, n1, w2, y2, n2, x, n_in); break;
    case kP4: launch_kernel_pair<F1, F2, NC, 4, 0>(q, w1, y1, n1, w2, y2, n2, x, n_in); break;
    case kP8: launch_kernel_pair<F1, F2, NC, 8, 0>(q, w1, y1, n1, w2, y2, n2, x, n_in); break;
    default: launch_kernel_pair<F1, F2, NC, 1, 4>(q, w1, y1, n1, w2, y2, n2, x, n_in); break;
    }
}

template <class F1, class F2>
inline void launch_cols_pair(sycl::queue& q, const void* w1, float* y1, int n1, const void* w2, float* y2, int n2, const void* x,
                             int n_in, int ncols, int cfg) {
    switch (ncols) {
    case 1: launch_var_pair<F1, F2, 1>(q, w1, y1, n1, w2, y2, n2, x, n_in, cfg); break;
    case 2: launch_var_pair<F1, F2, 2>(q, w1, y1, n1, w2, y2, n2, x, n_in, cfg); break;
    case 3: launch_var_pair<F1, F2, 3>(q, w1, y1, n1, w2, y2, n2, x, n_in, cfg); break;
    case 4: launch_var_pair<F1, F2, 4>(q, w1, y1, n1, w2, y2, n2, x, n_in, cfg); break;
    case 5: launch_var_pair<F1, F2, 5>(q, w1, y1, n1, w2, y2, n2, x, n_in, cfg); break;
    case 6: launch_var_pair<F1, F2, 6>(q, w1, y1, n1, w2, y2, n2, x, n_in, cfg); break;
    case 7: launch_var_pair<F1, F2, 7>(q, w1, y1, n1, w2, y2, n2, x, n_in, cfg); break;
    default: launch_var_pair<F1, F2, 8>(q, w1, y1, n1, w2, y2, n2, x, n_in, cfg); break;
    }
}

// the type's shape rule of launch(): n_in a multiple of 64 (Q8 rows), 512 (Q6_K rows) or 256 (the others)
inline bool shape_ok(int ggml_type, int n_in) {
    switch (ggml_type) {
    case kTypeQ8Rows: return n_in > 0 && n_in % 64 == 0;
    case kTypeQ6KRows: return n_in > 0 && n_in % 512 == 0;
    case kTypeQ4K: case kTypeQ5K: case kTypeIQ4XS: return n_in > 0 && n_in % 256 == 0;
    default: return false;
    }
}

/// Two matrices of one type with different row counts over the same activations: one launch (rows_all = n_out1 + n_out2) when
/// both would pick one Cfg as single launches, else two launches; every output the single launches' bits.  False (nothing
/// launched) for a type or shape launch() does not take.
inline bool launch_pair_asym(sycl::queue& q, int ggml_type, const void* w1, float* y1, int n_out1, const void* w2, float* y2,
                             int n_out2, const void* x_q8_1, int n_in, int ncols, int var) {
    if (!w1 || !w2 || !y1 || !y2 || !x_q8_1 || n_out1 <= 0 || n_out2 <= 0 || ncols < 1 || ncols > kMaxCols) return false;
    if (!shape_ok(ggml_type, n_in)) return false;
    if (var < 0 || var >= kVariants) var = 0;
    const int c1 = pick_cfg(ggml_type, var, n_in, n_out1), c2 = pick_cfg(ggml_type, var, n_in, n_out2);
    if (c1 != c2)
        return launch(q, ggml_type, w1, x_q8_1, y1, n_in, n_out1, ncols, var) &&
               launch(q, ggml_type, w2, x_q8_1, y2, n_in, n_out2, ncols, var);
    switch (ggml_type) {
    case kTypeQ8Rows: launch_cols_pair<FmtQ8, FmtQ8>(q, w1, y1, n_out1, w2, y2, n_out2, x_q8_1, n_in, ncols, c1); return true;
    case kTypeQ6KRows: launch_cols_pair<FmtQ6, FmtQ6>(q, w1, y1, n_out1, w2, y2, n_out2, x_q8_1, n_in, ncols, c1); return true;
    case kTypeQ4K: launch_cols_pair<FmtQ4K, FmtQ4K>(q, w1, y1, n_out1, w2, y2, n_out2, x_q8_1, n_in, ncols, c1); return true;
    case kTypeQ5K: launch_cols_pair<FmtQ5K, FmtQ5K>(q, w1, y1, n_out1, w2, y2, n_out2, x_q8_1, n_in, ncols, c1); return true;
    case kTypeIQ4XS: launch_cols_pair<FmtIQ4XS, FmtIQ4XS>(q, w1, y1, n_out1, w2, y2, n_out2, x_q8_1, n_in, ncols, c1); return true;
    default: return false;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// M14 D3: two matrices of different types AND different configurations in one launch.  kP1R4 (4 rows of 16 lanes), kP2 (2 rows x 2
// sub-groups) and kP4 (1 row x 4 sub-groups) all use a work-group of 64, so the grid is g1 work-groups for matrix 1 followed by g2 for
// matrix 2: `wg < g1` is uniform over a work-group, each work-group runs its own matrix's configuration exactly as launch_kernel
// does (same per-lane order, same xor butterfly, same split-K sum order), and its barrier (P >= 2) is reached by the whole group.
// ---------------------------------------------------------------------------------------------------------------------
template <int P>
inline constexpr int rows_per_wg() { return P == 1 ? 4 : (P == 2 ? 2 : 1); }

template <class F, int NC, int P, class A>
inline void wg_matrix(const sycl::nd_item<1>& it, const A& slm, size_t wg, const uint8_t* wb, size_t rb, int bpr, const Q81Block* x,
                      int xs, int n_out, float* yd) {
    constexpr int kRowsWg = rows_per_wg<P>();
    const sycl::sub_group sg = it.get_sub_group();
    const int lane = (int) sg.get_local_linear_id();
    const int sgid = (int) sg.get_group_linear_id();
    if constexpr (P == 1) {
        const int row = (int) wg * kRowsWg + sgid;
        if (row >= n_out) return;   // whole sub-groups only, and no barrier follows
        float tmp[NC] = {};
        F::template run<NC, 1>(wb + size_t(row) * rb, bpr, x, xs, lane, 0, tmp);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float s = reduce16(sg, tmp[j]);
            if (lane == 0) yd[size_t(j) * n_out + row] = s;
        }
    } else {
        const int pr = sgid / P, part = sgid % P;
        const int row = (int) wg * kRowsWg + pr;
        const bool act = row < n_out;
        float tmp[NC] = {};
        if (act) F::template run<NC, P>(wb + size_t(row) * rb, bpr, x, xs, lane, part, tmp);
        float s[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) s[j] = reduce16(sg, tmp[j]);
        if (part != 0 && lane == 0) {
#pragma unroll
            for (int j = 0; j < NC; ++j) slm[(pr * P + part) * NC + j] = s[j];
        }
        sycl::group_barrier(it.get_group());   // every work-item reaches it, rows past the end included
        if (act && part == 0 && lane == 0) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                float acc = s[j];
                for (int p = 1; p < P; ++p) acc += slm[(pr * P + p) * NC + j];
                yd[size_t(j) * n_out + row] = acc;
            }
        }
    }
}

template <class F1, class F2, int NC, int P1, int P2>
inline void launch_kernel_pair_dc(sycl::queue& q, const void* weights1, float* y1, int n_out1, const void* weights2, float* y2,
                                  int n_out2, const void* x_q8_1, int n_in) {
    constexpr int kWg = 64;
    static_assert(P1 * kLanes * rows_per_wg<P1>() == kWg && P2 * kLanes * rows_per_wg<P2>() == kWg,
                  "both configurations use a work-group of 64 (kP1R4: 4 rows x 16, kP2: 2 x 2 x 16, kP4: 4 x 16)");
    const size_t g1 = (size_t(n_out1) + rows_per_wg<P1>() - 1) / rows_per_wg<P1>();
    const size_t g2 = (size_t(n_out2) + rows_per_wg<P2>() - 1) / rows_per_wg<P2>();
    const int bpr1 = n_in / F1::kDiv, bpr2 = n_in / F2::kDiv;
    const size_t rb1 = size_t(bpr1) * F1::kBytes, rb2 = size_t(bpr2) * F2::kBytes;
    const int xs = n_in / 32;
    const auto* w1 = static_cast<const uint8_t*>(weights1);
    const auto* w2 = static_cast<const uint8_t*>(weights2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(4 * NC), h);   // kRowsWg * P * NC = 4 * NC for P = 2 and P = 4
        h.parallel_for(sycl::nd_range<1>((g1 + g2) * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t wg = it.get_group(0);
            if (wg < g1) wg_matrix<F1, NC, P1>(it, slm, wg, w1, rb1, bpr1, x, xs, n_out1, y1);
            else wg_matrix<F2, NC, P2>(it, slm, wg - g1, w2, rb2, bpr2, x, xs, n_out2, y2);
        });
    });
}

// the (c1, c2) pairs of {kP1R4, kP2, kP4} that the production variant can produce for two different formats; others: two launches
inline bool dc_cfgs_ok(int c1, int c2) {
    return (c1 == kP1R4 && c2 == kP1R4) || (c1 == kP4 && c2 == kP4) || (c1 == kP2 && c2 == kP1R4) || (c1 == kP1R4 && c2 == kP2) ||
           (c1 == kP4 && c2 == kP1R4) || (c1 == kP1R4 && c2 == kP4);
}

template <class F1, class F2, int NC>
inline void launch_dc_nc(sycl::queue& q, const void* w1, float* y1, int n1, const void* w2, float* y2, int n2, const void* x,
                         int n_in, int c1, int c2) {
    if (c1 == kP4 && c2 == kP4) launch_kernel_pair_dc<F1, F2, NC, 4, 4>(q, w1, y1, n1, w2, y2, n2, x, n_in);
    else if (c1 == kP2) launch_kernel_pair_dc<F1, F2, NC, 2, 1>(q, w1, y1, n1, w2, y2, n2, x, n_in);
    else if (c2 == kP2) launch_kernel_pair_dc<F1, F2, NC, 1, 2>(q, w1, y1, n1, w2, y2, n2, x, n_in);
    else if (c1 == kP4) launch_kernel_pair_dc<F1, F2, NC, 4, 1>(q, w1, y1, n1, w2, y2, n2, x, n_in);
    else if (c2 == kP4) launch_kernel_pair_dc<F1, F2, NC, 1, 4>(q, w1, y1, n1, w2, y2, n2, x, n_in);
    else launch_kernel_pair_dc<F1, F2, NC, 1, 1>(q, w1, y1, n1, w2, y2, n2, x, n_in);
}

constexpr int kDcMaxCols = 6;   // production windows (--spec 4, suffix --spec 6) are T = 1..6; wider ones: two launches

template <class F1, class F2>
inline void launch_dc_cols(sycl::queue& q, const void* w1, float* y1, int n1, const void* w2, float* y2, int n2, const void* x,
                           int n_in, int ncols, int c1, int c2) {
    switch (ncols) {
    case 1: launch_dc_nc<F1, F2, 1>(q, w1, y1, n1, w2, y2, n2, x, n_in, c1, c2); break;
    case 2: launch_dc_nc<F1, F2, 2>(q, w1, y1, n1, w2, y2, n2, x, n_in, c1, c2); break;
    case 3: launch_dc_nc<F1, F2, 3>(q, w1, y1, n1, w2, y2, n2, x, n_in, c1, c2); break;
    case 4: launch_dc_nc<F1, F2, 4>(q, w1, y1, n1, w2, y2, n2, x, n_in, c1, c2); break;
    case 5: launch_dc_nc<F1, F2, 5>(q, w1, y1, n1, w2, y2, n2, x, n_in, c1, c2); break;
    case 6: launch_dc_nc<F1, F2, 6>(q, w1, y1, n1, w2, y2, n2, x, n_in, c1, c2); break;
    default: break;   // launch_pair_m14 admits ncols 1..kDcMaxCols only
    }
}

template <class F1>
inline bool dc_second(sycl::queue& q, int type2, const void* w1, float* y1, int n1, const void* w2, float* y2, int n2, const void* x,
                      int n_in, int ncols, int c1, int c2) {
    switch (type2) {
    case kTypeQ4K:
        if constexpr (!std::is_same_v<F1, FmtQ4K>) { launch_dc_cols<F1, FmtQ4K>(q, w1, y1, n1, w2, y2, n2, x, n_in, ncols, c1, c2); return true; }
        return false;
    case kTypeQ5K:
        if constexpr (!std::is_same_v<F1, FmtQ5K>) { launch_dc_cols<F1, FmtQ5K>(q, w1, y1, n1, w2, y2, n2, x, n_in, ncols, c1, c2); return true; }
        return false;
    case kTypeIQ4XS:
        if constexpr (!std::is_same_v<F1, FmtIQ4XS>) { launch_dc_cols<F1, FmtIQ4XS>(q, w1, y1, n1, w2, y2, n2, x, n_in, ncols, c1, c2); return true; }
        return false;
    case kTypeQ6KRows:
        if constexpr (!std::is_same_v<F1, FmtQ6>) { launch_dc_cols<F1, FmtQ6>(q, w1, y1, n1, w2, y2, n2, x, n_in, ncols, c1, c2); return true; }
        return false;
    default: return false;
    }
}

// M14 D3: the fused pairs among {Q4_K, Q5_K, IQ4_XS, Q6_K rows} (either order, any configurations of dc_cfgs_ok); false = nothing launched
inline bool launch_pair_m14(sycl::queue& q, int type1, const void* w1, float* y1, int n1, int type2, const void* w2, float* y2,
                            int n2, const void* x, int n_in, int ncols, int c1, int c2) {
    if (ncols < 1 || ncols > kDcMaxCols || !dc_cfgs_ok(c1, c2)) return false;
    switch (type1) {
    case kTypeQ4K: return dc_second<FmtQ4K>(q, type2, w1, y1, n1, w2, y2, n2, x, n_in, ncols, c1, c2);
    case kTypeQ5K: return dc_second<FmtQ5K>(q, type2, w1, y1, n1, w2, y2, n2, x, n_in, ncols, c1, c2);
    case kTypeIQ4XS: return dc_second<FmtIQ4XS>(q, type2, w1, y1, n1, w2, y2, n2, x, n_in, ncols, c1, c2);
    case kTypeQ6KRows: return dc_second<FmtQ6>(q, type2, w1, y1, n1, w2, y2, n2, x, n_in, ncols, c1, c2);
    default: return false;
    }
}

/// As launch_pair_asym for two types.  Equal types go there.  Different types: one launch for the pairs (Q8 rows, Q6_K rows)
/// and (Q4_K, Q5_K), either order, when both pick one Cfg; every other pair of supported types (Q8 rows, Q6_K rows, Q5_K,
/// Q4_K, IQ4_XS) is two launches.  False (nothing launched) if a type or the shape is not supported.
inline bool launch_pair_mixed(sycl::queue& q, int type1, const void* w1, float* y1, int n_out1, int type2, const void* w2,
                              float* y2, int n_out2, const void* x_q8_1, int n_in, int ncols, int var) {
    if (type1 == type2) return launch_pair_asym(q, type1, w1, y1, n_out1, w2, y2, n_out2, x_q8_1, n_in, ncols, var);
    if (!w1 || !w2 || !y1 || !y2 || !x_q8_1 || n_out1 <= 0 || n_out2 <= 0 || ncols < 1 || ncols > kMaxCols) return false;
    if (!shape_ok(type1, n_in) || !shape_ok(type2, n_in)) return false;
    if (var < 0 || var >= kVariants) var = 0;
    const int c1 = pick_cfg(type1, var, n_in, n_out1), c2 = pick_cfg(type2, var, n_in, n_out2);
    if (c1 == c2) {
        if (type1 == kTypeQ8Rows && type2 == kTypeQ6KRows) {
            launch_cols_pair<FmtQ8, FmtQ6>(q, w1, y1, n_out1, w2, y2, n_out2, x_q8_1, n_in, ncols, c1);
            return true;
        }
        if (type1 == kTypeQ6KRows && type2 == kTypeQ8Rows) {
            launch_cols_pair<FmtQ6, FmtQ8>(q, w1, y1, n_out1, w2, y2, n_out2, x_q8_1, n_in, ncols, c1);
            return true;
        }
        if (type1 == kTypeQ4K && type2 == kTypeQ5K) {
            launch_cols_pair<FmtQ4K, FmtQ5K>(q, w1, y1, n_out1, w2, y2, n_out2, x_q8_1, n_in, ncols, c1);
            return true;
        }
        if (type1 == kTypeQ5K && type2 == kTypeQ4K) {
            launch_cols_pair<FmtQ5K, FmtQ4K>(q, w1, y1, n_out1, w2, y2, n_out2, x_q8_1, n_in, ncols, c1);
            return true;
        }
    }
    // M14 D3 (ARCHI_M14_MMVQ_PAIR): (Q4_K | Q5_K | IQ4_XS | Q6_K rows) mixes, one launch even when the two pick different configurations
    if (m14_mmvq_pair_on() && launch_pair_m14(q, type1, w1, y1, n_out1, type2, w2, y2, n_out2, x_q8_1, n_in, ncols, c1, c2)) return true;
    return launch(q, type1, w1, x_q8_1, y1, n_in, n_out1, ncols, var) &&
           launch(q, type2, w2, x_q8_1, y2, n_in, n_out2, ncols, var);
}

}  // namespace own::mmvq_b70
