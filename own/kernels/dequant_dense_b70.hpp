// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/dequant_dense_b70.hpp - ArcHitecture M5-2: the dense-weight dequantizers for the Arc Pro B70 (Xe2).
// Header only (SYCL 2020).  Every output element is computed with the same expression, in the same order, as the
// engine's kernels (src/kernels/xe/dequant_bf16.cpp, fused_gr_q8_rows_to_bf16 in src/kernels/xe/fused_gr.cpp), so the
// results are the same bits (0 ULP, NaN scales stay quiet NaNs); what changes is the launch shape:
//   dequant_{bf16,f16,f32}_b70   one work-item per 32-element group as the engine's, but an explicit nd_range with
//                                work-group 256 and sub-group 16, 32-bit index arithmetic whenever the slice has
//                                fewer than 2^32 groups, and 16-byte vector stores when the output is 16-byte aligned
//   q8_rows_to_bf16_b70          kNativeQ8Rows -> BF16, 8 elements per work-item (the group's FP16 scale is read once
//                                for them, the int8 values as two 32-bit words, the BF16 result as one 16-byte store)
// Covered types: Q4_0 (2), Q5_0 (6), Q5_1 (7), Q8_0 (8), Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14),
// IQ4_NL (20), IQ4_XS (23), BF16 (30), Q2_0 (42), kNativeQ6KRows and kNativeQ8Rows.  The other i-quants are not here.
// Nothing in this file depends on a value measured on one card: sizes follow from the arguments.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "b70_float_bits.hpp"
#include "b70_kernel_abi_types.hpp"

namespace own::dequant_dense_b70 {

constexpr int kWg = 256;   // work-group size
constexpr int kSg = 16;    // sub-group size

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

namespace detail {

inline float h2f(const uint8_t* p) { return archi::kernels::f32_from_f16((uint16_t) (p[0] | (p[1] << 8))); }
// round to nearest even; a NaN stays a quiet NaN (as ggml and the engine bf16 conversion)
inline uint16_t f2bf(float f) {
    uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

struct H16 { uint16_t v; };   // an FP16 output element (distinct from the BF16 uint16_t for put())

inline void put(uint16_t* o, int i, float v) { o[i] = f2bf(v); }
inline void put(H16* o, int i, float v) { o[i].v = archi::kernels::f16_from_f32(v); }
inline void put(float* o, int i, float v) { o[i] = v; }

inline uint32_t word(uint16_t v) { return v; }
inline uint32_t word(H16 v) { return v.v; }
inline uint32_t word(float v) { return sycl::bit_cast<uint32_t>(v); }

inline constexpr int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// One 32-element group `gi_in_row` of a row; `out` points at that group's 32 outputs.  Q4_K and both Q6_K layouts take
// [l0, l1) of the 32 (out[0 .. l1 - l0) then): the kernel streams them 8 at a time, with no 32-element register array.
template <int TYPE, typename T>
inline void group32(const uint8_t* row_blocks, int gi_in_row, int groups_per_row, T* out, int l0 = 0, int l1 = 32) {
    if constexpr (TYPE == 42) {                                    // Q2_0: 64 per block of 18 B
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 2) * 18;
        const float d = h2f(b);
        const int e0 = (gi_in_row % 2) * 32;
        for (int j = 0; j < 32; ++j) {
            const int e = e0 + j;
            const int q = (b[2 + e / 4] >> ((e % 4) * 2)) & 3;
            put(out, j, (float) (q - 1) * d);
        }
    } else if constexpr (TYPE == 2) {                              // Q4_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        for (int j = 0; j < 16; ++j) {
            put(out, j, (float) ((b[2 + j] & 0x0F) - 8) * d);
            put(out, j + 16, (float) ((b[2 + j] >> 4) - 8) * d);
        }
    } else if constexpr (TYPE == 6) {                              // Q5_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 22;
        const float d = h2f(b);
        const uint32_t qh = (uint32_t) b[2] | ((uint32_t) b[3] << 8) | ((uint32_t) b[4] << 16) | ((uint32_t) b[5] << 24);
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) << 4) & 0x10;
            const int xh1 = (qh >> (j + 12)) & 0x10;
            put(out, j, (float) (((b[6 + j] & 0x0F) | xh0) - 16) * d);
            put(out, j + 16, (float) (((b[6 + j] >> 4) | xh1) - 16) * d);
        }
    } else if constexpr (TYPE == 7) {                              // Q5_1
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 24;
        const float d = h2f(b), m = h2f(b + 2);
        const uint32_t qh = (uint32_t) b[4] | ((uint32_t) b[5] << 8) | ((uint32_t) b[6] << 16) | ((uint32_t) b[7] << 24);
        for (int j = 0; j < 16; ++j) {
            const int xh0 = (int) ((qh >> j) & 1) << 4;
            const int xh1 = (int) ((qh >> (j + 16)) & 1) << 4;
            put(out, j, (float) ((b[8 + j] & 15) | xh0) * d + m);
            put(out, j + 16, (float) ((b[8 + j] >> 4) | xh1) * d + m);
        }
    } else if constexpr (TYPE == 8) {                              // Q8_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 34;
        const float d = h2f(b);
        for (int j = 0; j < 32; ++j) put(out, j, (float) (int8_t) b[2 + j] * d);
    } else if constexpr (TYPE == archi::kernels::kNativeQ8Rows) {   // Q8_0 split by row
        const uint8_t* qs = row_blocks + (size_t) gi_in_row * 32;
        const float d = h2f(row_blocks + (size_t) groups_per_row * 32 + (size_t) gi_in_row * 2);
        for (int j = 0; j < 32; ++j) put(out, j, (float) (int8_t) qs[j] * d);
    } else if constexpr (TYPE == 20) {                             // IQ4_NL
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        for (int j = 0; j < 16; ++j) {
            put(out, j, d * (float) kIq4nl[b[2 + j] & 0xf]);
            put(out, j + 16, d * (float) kIq4nl[b[2 + j] >> 4]);
        }
    } else if constexpr (TYPE == 11) {                             // Q3_K: hmask[32] qs[64] scales[12] d
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 110;
        const int gi = gi_in_row % 8, n = gi / 4, jj = gi % 4;
        const uint8_t* hm = b;
        const uint8_t* q = b + 32 + n * 32;
        const uint8_t* sc = b + 96;
        const float d_all = h2f(b + 108);
        uint32_t aux[4];
        std::memcpy(aux, sc, 12);
        const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu, tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
        const int shift = 2 * jj;
        const uint8_t m = (uint8_t) (1u << (n * 4 + jj));
        for (int t = 0; t < 32; ++t) {
            const int is = n * 8 + jj * 2 + (t >= 16 ? 1 : 0);
            const float dl = d_all * (float) (scales[is] - 32);
            put(out, t, dl * (float) ((int) ((q[t] >> shift) & 3) - ((hm[t] & m) ? 0 : 4)));
        }
    } else if constexpr (TYPE == 12) {                             // Q4_K: d dmin scales[12] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 144;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* q = b + 16 + 32 * j64;
        for (int l = l0; l < l1; ++l) put(out, l - l0, d1 * (float) (hi ? (q[l] >> 4) : (q[l] & 0xF)) - m1);
    } else if constexpr (TYPE == 13) {                             // Q5_K: d dmin scales[12] qh[32] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 176;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + 32 * j64;
        const uint8_t u = (uint8_t) (1u << (2 * j64 + hi));
        for (int l = 0; l < 32; ++l) {
            const int nib = hi ? (ql[l] >> 4) : (ql[l] & 0xF);
            put(out, l, d1 * (float) (nib + ((qh[l] & u) ? 16 : 0)) - m1);
        }
    } else if constexpr (TYPE == 14) {                             // Q6_K: ql[128] qh[64] scales[16] d
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 210;
        const int gi = gi_in_row % 8, n = gi / 4, qu = gi % 4;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f(b + 208);
        for (int l = l0; l < l1; ++l) {
            const int is = l / 16;
            int q;
            if (qu == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (qu == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (qu == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            put(out, l - l0, d * (float) sc[is + 2 * qu] * (float) (q - 32));
        }
    } else if constexpr (TYPE == 10) {                             // Q2_K: scales[16] qs[64] d dmin
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 84;
        const int gi = gi_in_row % 8, n = gi / 4, j = gi % 4;      // the 128-value half, the 2-bit plane
        const float d = h2f(b + 80), dmin = h2f(b + 82);
        const uint8_t* q = b + 16 + 32 * (ptrdiff_t) n;
        for (int l = 0; l < 32; ++l) {
            const int sc = b[8 * n + 2 * j + l / 16];
            const float dl = d * (float) (sc & 0xF), ml = dmin * (float) (sc >> 4);
            put(out, l, dl * (float) ((q[l] >> (2 * j)) & 3) - ml);
        }
    } else if constexpr (TYPE == 30) {                             // BF16: 32 values of 2 B, a "block" of 64 B
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 64;
        for (int l = 0; l < 32; ++l)
            put(out, l, sycl::bit_cast<float>((uint32_t) (b[2 * (ptrdiff_t) l] | (b[2 * (ptrdiff_t) l + 1] << 8)) << 16));
    } else if constexpr (TYPE == archi::kernels::kNativeQ6KRows) {   // Q6_K split by row
        const size_t bpr = (size_t) groups_per_row / 8, blk = (size_t) (gi_in_row / 8);
        const int gi = gi_in_row % 8, n = gi / 4, qu = gi % 4;
        const uint8_t* ql = row_blocks + blk * 128 + (size_t) 64 * n;
        const uint8_t* qh = row_blocks + bpr * 128 + blk * 64 + (size_t) 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(row_blocks + bpr * 192 + blk * 16) + (size_t) 8 * n;
        const float d = h2f(row_blocks + bpr * 208 + blk * 2);
        for (int l = l0; l < l1; ++l) {
            const int is = l / 16;
            int q;
            if (qu == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (qu == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (qu == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            put(out, l - l0, d * (float) sc[is + 2 * qu] * (float) (q - 32));
        }
    } else if constexpr (TYPE == 23) {                             // IQ4_XS: d scales_h scales_l[4] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 136;
        const int ib = gi_in_row % 8;
        const float d = h2f(b);
        const uint16_t scales_h = (uint16_t) (b[2] | (b[3] << 8));
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            put(out, j, dl * (float) kIq4nl[qs[j] & 0xf]);
            put(out, j + 16, dl * (float) kIq4nl[qs[j] >> 4]);
        }
    }
}

// One work-item per 32-element group; its 32 values go out as eight (FP32) or four (16-bit) 16-byte stores when `out`
// is 16-byte aligned (every group then is: 32 elements are a multiple of 64 bytes), else one element at a time.
// A slice of fewer than 2^32 groups takes 32-bit group / row arithmetic (no 64-bit division).
template <int TYPE, typename T>
sycl::event dequant_kernel(sycl::queue& q, const uint8_t* blocks, int64_t row_bytes, int64_t row0, int64_t rows,
                           int64_t groups_per_row, T* out) {
    const uint64_t total = (uint64_t) rows * (uint64_t) groups_per_row;
    const size_t global = (size_t) ((total + kWg - 1) / kWg) * kWg;
    const bool aligned = reinterpret_cast<uintptr_t>(out) % 16 == 0;
    const bool narrow = total <= 0xFFFFFFFFull;
    return q.parallel_for(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
        const uint64_t g = (uint64_t) it.get_global_id(0);
        if (g >= total) return;
        uint64_t r, gi;
        if (narrow) {
            const uint32_t g32 = (uint32_t) g, gpr32 = (uint32_t) groups_per_row;
            const uint32_t r32 = g32 / gpr32;
            r = r32;
            gi = g32 - r32 * gpr32;
        } else {
            r = g / (uint64_t) groups_per_row;
            gi = g % (uint64_t) groups_per_row;
        }
        const uint8_t* rb = blocks + (row0 + (int64_t) r) * row_bytes;
        T* dst = out + (int64_t) r * groups_per_row * 32 + (int64_t) gi * 32;
        if constexpr (sizeof(T) == 2 && (TYPE == 12 || TYPE == 14 || TYPE == archi::kernels::kNativeQ6KRows)) {
            if (aligned) {   // four chunks of 8, each stored as soon as it is built: a quarter of the registers
                u32x4* o = reinterpret_cast<u32x4*>(dst);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    T v[8];
                    group32<TYPE>(rb, (int) gi, (int) groups_per_row, v, 8 * c, 8 * c + 8);
                    o[c] = u32x4{word(v[0]) | word(v[1]) << 16, word(v[2]) | word(v[3]) << 16,
                                 word(v[4]) | word(v[5]) << 16, word(v[6]) | word(v[7]) << 16};
                }
                return;
            }
        }
        T v[32];
        group32<TYPE>(rb, (int) gi, (int) groups_per_row, v);
        if (aligned) {
            u32x4* o = reinterpret_cast<u32x4*>(dst);
            if constexpr (sizeof(T) == 4) {
                for (int i = 0; i < 8; ++i)
                    o[i] = u32x4{word(v[4 * i]), word(v[4 * i + 1]), word(v[4 * i + 2]), word(v[4 * i + 3])};
            } else {
                for (int i = 0; i < 4; ++i)
                    o[i] = u32x4{word(v[8 * i]) | word(v[8 * i + 1]) << 16, word(v[8 * i + 2]) | word(v[8 * i + 3]) << 16,
                                 word(v[8 * i + 4]) | word(v[8 * i + 5]) << 16, word(v[8 * i + 6]) | word(v[8 * i + 7]) << 16};
            }
        } else {
            for (int i = 0; i < 32; ++i) dst[i] = v[i];
        }
    });
}

// the elements and bytes of one block of `type` (the engine's geometry())
inline bool geometry(int type, int& block_elems, int& block_bytes) {
    switch (type) {
    case 2: block_elems = 32; block_bytes = 18; return true;
    case 6: block_elems = 32; block_bytes = 22; return true;
    case 7: block_elems = 32; block_bytes = 24; return true;
    case 8: block_elems = 32; block_bytes = 34; return true;
    case 20: block_elems = 32; block_bytes = 18; return true;
    case 10: block_elems = 256; block_bytes = 84; return true;
    case 11: block_elems = 256; block_bytes = 110; return true;
    case 12: block_elems = 256; block_bytes = 144; return true;
    case 13: block_elems = 256; block_bytes = 176; return true;
    case 14: block_elems = 256; block_bytes = 210; return true;
    case archi::kernels::kNativeQ6KRows: block_elems = 512; block_bytes = 420; return true;
    case archi::kernels::kNativeQ8Rows: block_elems = 64; block_bytes = 68; return true;
    case 23: block_elems = 256; block_bytes = 136; return true;
    case 42: block_elems = 64; block_bytes = 18; return true;
    case 30: block_elems = 32; block_bytes = 64; return true;   // BF16, in 32-value pieces
    default: return false;
    }
}

template <typename T>
sycl::event launch(sycl::queue& q, int type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, T* out) {
    using namespace archi::kernels;
    int be = 0, bb = 0;
    if (!geometry(type, be, bb) || cols % be != 0 || rows <= 0) {
        throw std::invalid_argument("dequant_dense_b70: unsupported type " + std::to_string(type) + " or shape " +
                                    std::to_string(rows) + " x " + std::to_string(cols));
    }
    const int64_t row_bytes = cols / be * bb, gpr = cols / 32;
    const uint8_t* p = (const uint8_t*) blocks;
    switch (type) {
    case 2: return dequant_kernel<2, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 6: return dequant_kernel<6, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 7: return dequant_kernel<7, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 8: return dequant_kernel<8, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 10: return dequant_kernel<10, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 11: return dequant_kernel<11, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 12: return dequant_kernel<12, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 13: return dequant_kernel<13, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 14: return dequant_kernel<14, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 20: return dequant_kernel<20, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 23: return dequant_kernel<23, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 30: return dequant_kernel<30, T>(q, p, row_bytes, row0, rows, gpr, out);
    case 42: return dequant_kernel<42, T>(q, p, row_bytes, row0, rows, gpr, out);
    default: break;
    }
    if (type == kNativeQ6KRows) return dequant_kernel<kNativeQ6KRows, T>(q, p, row_bytes, row0, rows, gpr, out);
    return dequant_kernel<kNativeQ8Rows, T>(q, p, row_bytes, row0, rows, gpr, out);   // geometry() admitted no other
}

}  // namespace detail

// Whether `ggml_type` is one of the 15 types above.
inline bool dequant_supported_b70(int ggml_type) noexcept {
    int a = 0, b = 0;
    return detail::geometry(ggml_type, a, b);
}

// `rows` rows of `cols` weights from row `row0` of the matrix at `blocks` (the whole matrix's first block), into out
// (rows x cols, dense).  Throws std::invalid_argument for an unsupported type or a `cols` that is not whole blocks.
// Returns the kernel's event; the caller waits.
inline sycl::event dequant_bf16_b70(sycl::queue& q, int ggml_type, const void* blocks, int64_t row0, int64_t rows,
                                    int64_t cols, uint16_t* out) {
    return detail::launch<uint16_t>(q, ggml_type, blocks, row0, rows, cols, out);
}
inline sycl::event dequant_f16_b70(sycl::queue& q, int ggml_type, const void* blocks, int64_t row0, int64_t rows,
                                   int64_t cols, uint16_t* out) {
    return detail::launch<detail::H16>(q, ggml_type, blocks, row0, rows, cols, reinterpret_cast<detail::H16*>(out));
}
inline sycl::event dequant_f32_b70(sycl::queue& q, int ggml_type, const void* blocks, int64_t row0, int64_t rows,
                                   int64_t cols, float* out) {
    return detail::launch<float>(q, ggml_type, blocks, row0, rows, cols, out);
}

// kNativeQ8Rows -> BF16 (the engine's fused_gr_q8_rows_to_bf16): `ne1` rows of `ne0` int8 values followed by their
// ne0 / 32 FP16 scales (row_bytes = ne0 + ne0 / 32 * 2), to dst (ne1 x ne0 BF16).  A work-item takes 8 consecutive
// values of one 32-value block: its scale once, the 8 int8 as two 32-bit words (when the rows are 4-byte aligned, else
// bytes), one 16-byte store (when dst is 16-byte aligned, else 2-byte stores).  The row index is a 32-bit division
// when ne1 * ne0 / 8 < 2^32.  Throws std::invalid_argument when ne0 is not whole Q8_0 blocks.
inline sycl::event q8_rows_to_bf16_b70(sycl::queue& q, const uint8_t* q8, uint16_t* dst, int64_t ne0, int64_t ne1) {
    if (ne0 <= 0 || ne1 <= 0) return sycl::event();
    if (ne0 % 32 != 0) throw std::invalid_argument("q8_rows_to_bf16_b70: a row is not whole Q8_0 blocks");
    const uint64_t row_bytes = (uint64_t) ne0 + (uint64_t) ne0 / 32 * 2;
    const uint64_t cpr = (uint64_t) ne0 / 8;   // 8-element chunks per row
    const uint64_t total = (uint64_t) ne1 * cpr;
    const size_t global = (size_t) ((total + kWg - 1) / kWg) * kWg;
    const bool src_aligned = reinterpret_cast<uintptr_t>(q8) % 4 == 0 && row_bytes % 4 == 0;
    const bool dst_aligned = reinterpret_cast<uintptr_t>(dst) % 16 == 0;
    const bool narrow = total <= 0xFFFFFFFFull;
    const uint64_t ne0u = (uint64_t) ne0;
    return q.parallel_for(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
        const uint64_t g = (uint64_t) it.get_global_id(0);
        if (g >= total) return;
        uint64_t r, c;
        if (narrow) {
            const uint32_t g32 = (uint32_t) g, cpr32 = (uint32_t) cpr;
            const uint32_t r32 = g32 / cpr32;
            r = r32;
            c = g32 - r32 * cpr32;
        } else {
            r = g / cpr;
            c = g % cpr;
        }
        const uint8_t* row = q8 + r * row_bytes;
        const uint64_t e0 = c * 8;                       // first element of the chunk
        const uint8_t* sp = row + ne0u + (e0 >> 5) * 2;  // the block's FP16 scale
        const uint16_t d = (uint16_t) (sp[0] | (sp[1] << 8));
        const float df = (float) sycl::bit_cast<sycl::half>(d);
        uint8_t b[8];
        if (src_aligned) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(row + e0);
            const uint32_t w0 = w[0], w1 = w[1];
            for (int k = 0; k < 4; ++k) {
                b[k] = (uint8_t) (w0 >> (8 * k));
                b[4 + k] = (uint8_t) (w1 >> (8 * k));
            }
        } else {
            for (int k = 0; k < 8; ++k) b[k] = row[e0 + k];
        }
        uint16_t o[8];
        for (int k = 0; k < 8; ++k) o[k] = detail::f2bf(df * (float) (int8_t) b[k]);
        uint16_t* out = dst + r * ne0u + e0;
        if (dst_aligned) {
            *reinterpret_cast<u32x4*>(out) = u32x4{(uint32_t) o[0] | (uint32_t) o[1] << 16, (uint32_t) o[2] | (uint32_t) o[3] << 16,
                                                   (uint32_t) o[4] | (uint32_t) o[5] << 16, (uint32_t) o[6] | (uint32_t) o[7] << 16};
        } else {
            for (int k = 0; k < 8; ++k) out[k] = o[k];
        }
    });
}

}  // namespace own::dequant_dense_b70
