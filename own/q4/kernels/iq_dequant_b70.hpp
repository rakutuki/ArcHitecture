// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/iq_dequant_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// Derived from llama.cpp's vecdotq.cuh / dequantize.cuh / quantize.cu (MIT, (c) 2023-2026 The ggml authors) through the
// engine's Xe port; the block layouts and codebooks are own/kernels/iq_ggml_grids_mit.hpp's.
//
// own/kernels/iq_dequant_b70.hpp - ArcHitecture Phase 15 Track 1: the 24-type dequantizers of src/kernels/xe/iq_kernels.cpp
// (dq_*, dq_dispatch, dq_one<TYPE>, Collect, ToGlobal), the flat FP16 / FP32 dequant launcher, the embedding-row gather, and
// the prompt path's gate/up and expert FP16 dequant launches.  Header only (SYCL 2020); no strata includes.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#include "iq_dot_b70.hpp"

namespace own::iq_dequant_b70 {

using namespace own::iq_ggml;
using namespace own::iq_prim;
using own::iq_dot_b70::TqInfo;
using own::iq_dot_b70::tq_h2f;
using own::iq_dot_b70::tq_states4;

// ---------------------------------------------------------------- dequant (dequantize.cuh)
// The dequantizers hand their values to an output, runs of 4 or 8 at an offset in the 256-value piece they decode:
// ToGlobal stores them to memory, iq_gemm_f16_b70's policy (Collect) keeps them in registers.
template<typename dst_t> inline dst_t cvt(float v);
template<> inline float cvt<float>(float v) { return v; }
template<> inline sycl::half cvt<sycl::half>(float v) { return sycl::half(v); }
// N consecutive values in one vector store instead of N scalar ones (y is aligned to N values in every caller): the
// dequant's fp16 writes were 128-163 GB/s with one 2-byte store per value (the 2026-10-02-xe-decode-gpu record).
template<int N, typename dst_t>
inline void store(dst_t* y, const float* v) {
    sycl::vec<dst_t, N> o;
    for (int j = 0; j < N; ++j) o[j] = cvt<dst_t>(v[j]);
    *reinterpret_cast<sycl::vec<dst_t, N>*>(y) = o;
}

template<typename dst_t>
struct ToGlobal {
    dst_t* y;
    template<int N> void put(int off, const float* v) const { store<N>(y + off, v); }
};

template<typename Out>
inline void dq_iq2_xxs(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_iq2_xxs* x = (const block_iq2_xxs*) vx;
    const int64_t il = tid % 4, ib = tid / 4;          // neighbours in one sub-block: contiguous writes
    const int y = (int) (32 * ib + 8 * il);
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t aux8 = (uint8_t) (q2[il / 2] >> (8 * (il % 2)));
    const uint64_t grid = iq2xxs_grid[aux8];   // whole, and the signs computed: as dq_iq3_xxs
    const uint32_t aux32 = q2[2] | ((uint32_t) q2[3] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint32_t signs = ksigns_byte((uint8_t) ((aux32 >> 7 * il) & 127));
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = d * (int) (uint8_t) (grid >> (8 * j)) * (signs & (1u << j) ? -1.f : 1.f);
    o.template put<8>(y, v);
}
template<typename Out>
inline void dq_iq2_xs(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_iq2_xs* x = (const block_iq2_xs*) vx;
    const int64_t il = tid % 4, ib = tid / 4;          // neighbours in one sub-block: contiguous writes
    const int y = (int) (32 * ib + 8 * il);
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint64_t grid = iq2xs_grid[q2[il] & 511];   // whole, and the signs computed: as dq_iq3_xxs
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint32_t signs = ksigns_byte((uint8_t) (q2[il] >> 9));
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = d * (int) (uint8_t) (grid >> (8 * j)) * (signs & (1u << j) ? -1.f : 1.f);
    o.template put<8>(y, v);
}
template<typename Out>
inline void dq_iq2_s(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_iq2_s* x = (const block_iq2_s*) vx;
    const int64_t il = tid % 4, ib = tid / 4;          // neighbours in one sub-block: contiguous writes
    const int y = (int) (32 * ib + 8 * il);
    const uint64_t grid = iq2s_grid[x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)];   // whole
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint32_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = d * (int) (uint8_t) (grid >> (8 * j)) * (signs & (1u << j) ? -1.f : 1.f);
    o.template put<8>(y, v);
}
template<typename Out>
inline void dq_iq3_xxs(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
    const int64_t il = tid % 4, ib = tid / 4;          // neighbours in one sub-block: contiguous writes
    const int y = (int) (32 * ib + 8 * il);
    const uint8_t* q3 = x[ibs].qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
    // the grid words whole and the signs computed (ksigns_byte is ksigns_iq2xs): a load a byte of the grid and the
    // tables' lookups made the dequant wait on loads (Arc A380: IQ3_XXS 16 experts 2.69 ms)
    const uint32_t grid1 = iq3xxs_grid[q3[2 * il + 0]];
    const uint32_t grid2 = iq3xxs_grid[q3[2 * il + 1]];
    const uint32_t aux32 = gas[0] | ((uint32_t) gas[1] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint32_t signs = ksigns_byte((uint8_t) ((aux32 >> 7 * il) & 127));
    float v[8];
    for (int j = 0; j < 4; ++j) {
        v[j + 0] = d * (int) byte_of(grid1, j) * (signs & (1u << j) ? -1.f : 1.f);
        v[j + 4] = d * (int) byte_of(grid2, j) * (signs & (1u << (j + 4)) ? -1.f : 1.f);
    }
    o.template put<8>(y, v);
}
template<typename Out>
inline void dq_iq3_s(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_iq3_s* x = (const block_iq3_s*) vx;
    const int64_t il = tid % 4, ib = tid / 4;          // neighbours in one sub-block: contiguous writes
    const int y = (int) (32 * ib + 8 * il);
    const uint8_t* qs = x[ibs].qs + 8 * ib;
    const uint32_t grid1 = iq3s_grid[qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)];   // whole words
    const uint32_t grid2 = iq3s_grid[qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)];
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint32_t signs = x[ibs].signs[4 * ib + il];
    float v[8];
    for (int j = 0; j < 4; ++j) {
        v[j + 0] = d * (int) byte_of(grid1, j) * (signs & (1u << j) ? -1.f : 1.f);
        v[j + 4] = d * (int) byte_of(grid2, j) * (signs & (1u << (j + 4)) ? -1.f : 1.f);
    }
    o.template put<8>(y, v);
}
template<typename Out>
inline void dq_iq1_s(const void* vx, int64_t ibs, const Out& o, int tid) {   // ggml-cuda's dequantize_block_iq1_s
    const block_iq1_s* x = (const block_iq1_s*) vx;
    const int64_t il = tid % 4, ib = tid / 4;          // neighbours in one sub-block: contiguous writes
    const int y = (int) (32 * ib + 8 * il);
    const int qh = x[ibs].qh[ib];
    const float d = (float) x[ibs].d * (float) (2 * ((qh >> 12) & 7) + 1);
    const float delta = qh & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const uint32_t g = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((qh >> 3 * il) & 7) << 8)];
    const uint32_t grid32[2] = {g & 0x0f0f0f0f, (g >> 4) & 0x0f0f0f0f};
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = d * ((float) (int8_t) byte_of(grid32[j / 4], j % 4) + delta);
    o.template put<8>(y, v);
}
template<typename Out>
inline void dq_iq1_m(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_iq1_m* x = (const block_iq1_m*) vx;
    const int64_t il = tid % 4, ib = tid / 4;          // neighbours in one sub-block: contiguous writes
    const int y = (int) (32 * ib + 8 * il);
    const uint16_t* sc = (const uint16_t*) x[ibs].scales;
    const int64_t ib16 = 2 * ib + il / 2;
    const float d = iq1m_scale(sc) * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    const uint32_t g = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    const uint32_t grid32[2] = {g & 0x0f0f0f0f, (g >> 4) & 0x0f0f0f0f};
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = d * ((float) (int8_t) byte_of(grid32[j / 4], j % 4) + delta);
    o.template put<8>(y, v);
}
template<typename Out>
inline void dq_iq4_nl(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_iq4_nl* x = (const block_iq4_nl*) vx + ibs * (QK_K / QK4_NL);
    // four neighbouring work-items share a block, so a sub-group writes whole runs (one block each was 64 bytes
    // apart: IQ4_NL's down matrix dequantized at 156 GB/s against Q2_0's 1 TB/s)
    const int64_t il = tid % 4, ib = tid / 4;
    const int y = (int) (32 * ib + 4 * il);
    // the codebook for all eight nibbles at once, as the dot product reads it, instead of eight table loads
    const Int2 v = get_int_iq4nl(get_int_b2(x[ib].qs, (int) il), kvalues_iq4nl);
    const float d = (float) x[ib].d;
    float lo[4], hi[4];
    for (int j = 0; j < 4; ++j) {
        lo[j] = d * (int8_t) byte_of((uint32_t) v.x, j);
        hi[j] = d * (int8_t) byte_of((uint32_t) v.y, j);
    }
    o.template put<4>(y, lo);
    o.template put<4>(y + 16, hi);
}
// Q3_K (the Q2_0 file's token_embd): llama.cpp's dequantize_block_q3_K, its 64 threads folded onto 32
template<typename Out>
inline void dq_q3_k(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_q3_K* x = (const block_q3_K*) vx + ibs;
    for (int tt = tid; tt < 64; tt += 32) {
        const int r = tt / 4, t2 = r / 2, is0 = r % 2;
        const int l0 = 16 * is0 + 4 * (tt % 4);
        const int n = t2 / 4, j = t2 - 4 * n;
        const uint8_t m = (uint8_t) (1 << (4 * n + j));
        const int is = 8 * n + 2 * j + is0;
        const int shift = 2 * j;
        const int8_t us = is < 4  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 8] >> 0) & 3) << 4)) :
                          is < 8  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 4] >> 2) & 3) << 4)) :
                          is < 12 ? (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is + 0] >> 4) & 3) << 4)) :
                                    (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is - 4] >> 6) & 3) << 4));
        const float dl = (float) x->d * (us - 32);
        const uint8_t* q = x->qs + 32 * n;
        const uint8_t* hm = x->hmask;
        float v[4];
        for (int l = l0; l < l0 + 4; ++l)
            v[l - l0] = dl * (float) ((int8_t) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
        o.template put<4>(128 * n + 32 * j + l0, v);
    }
}
// Q2_K (Ornith-1.5's GSQ-RCO experts): llama.cpp's dequantize_block_q2_K, 8 consecutive values a work-item - value
// 128 n + 32 k + l is plane k (bits 2k) of qs[32 n + l], under scale byte 8 n + 2 k + l / 16
template<typename Out>
inline void dq_q2_k(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_q2_K* x = (const block_q2_K*) vx + ibs;
    const int n = tid / 16, k = (tid % 16) / 4, l0 = 8 * (tid % 4);
    const uint8_t sc = x->scales[8 * n + 2 * k + l0 / 16];
    const float dl = (float) x->dm[0] * (float) (sc & 0xF), ml = (float) x->dm[1] * (float) (sc >> 4);
    const uint8_t* q = x->qs + 32 * (ptrdiff_t) n;
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = dl * (float) ((int8_t) ((q[l0 + j] >> (2 * k)) & 3)) - ml;
    o.template put<8>(128 * n + 32 * k + l0, v);
}
template<typename Out>
inline void dq_iq4_xs(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_iq4_xs* x = (const block_iq4_xs*) vx + ibs;
    const int il = tid % 4, ib = tid / 4;              // neighbours in one sub-block, as dq_iq4_nl
    const int y = (int) (32 * ib + 4 * il);
    const uint8_t* q4 = x->qs + 16 * ib + 4 * il;
    const float d = (float) x->d * ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
    float lo[4], hi[4];
    for (int j = 0; j < 4; ++j) {
        lo[j] = d * kvalues_iq4nl[q4[j] & 0xf];
        hi[j] = d * kvalues_iq4nl[q4[j] >> 4];
    }
    o.template put<4>(y, lo);
    o.template put<4>(y + 16, hi);
}
template<typename Out>
inline void dq_q2_0(const void* vx, int64_t ibs, const Out& o, int tid) {
    // one "superblock" = 256 values = 4 blocks of 64; thread tid writes 8 values
    const block_q2_0_64* x = (const block_q2_0_64*) vx + ibs * 4;
    const int b = tid / 8, part = tid % 8;          // block 0..3, 8 values each
    const float d = (float) x[b].d;
    const uint32_t codes = ((const uint16_t*) x[b].qs)[part];   // the 8 values' 2-bit codes, the lowest first
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = d * (float) ((int) ((codes >> (2 * j)) & 3) - 1);
    o.template put<8>(b * 64 + part * 8, v);
}

// UD-Q4_K_XL's formats (upstream efeffd8): llama.cpp's dequantize_block_q4_K / q5_K and dequantize_q5_1 / q8_0, one
// 256-value piece a 32-work-item call like the others (Q5_1 and Q8_0: eight 32-value blocks).
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}
template<typename Out>
inline void dq_q4_k(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_q4_K* x = (const block_q4_K*) vx + ibs;
    const int il = tid / 8, ir = tid % 8, is = 2 * il;
    const float dall = (float) x->dm[0], dmin = (float) x->dm[1];
    const uint8_t* q = x->qs + (size_t) (32 * il + 4 * ir);
    uint8_t sc, m;
    get_scale_min_k4(is + 0, x->scales, sc, m);
    const float d1 = dall * (float) sc, m1 = dmin * (float) m;
    get_scale_min_k4(is + 1, x->scales, sc, m);
    const float d2 = dall * (float) sc, m2 = dmin * (float) m;
    float lo[4], hi[4];
    for (int l = 0; l < 4; ++l) {
        lo[l] = d1 * (float) (q[l] & 0xF) - m1;
        hi[l] = d2 * (float) (q[l] >> 4) - m2;
    }
    o.template put<4>(64 * il + 4 * ir, lo);
    o.template put<4>(64 * il + 4 * ir + 32, hi);
}
template<typename Out>
inline void dq_q5_k(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_q5_K* x = (const block_q5_K*) vx + ibs;
    for (int tt = tid; tt < 64; tt += 32) {
        const int il = tt / 16, ir = tt % 16, is = 2 * il;
        const float dall = (float) x->dm[0], dmin = (float) x->dm[1];
        const uint8_t* ql = x->qs + (size_t) (32 * il + 2 * ir);
        const uint8_t* qh = x->qh + (size_t) (2 * ir);
        uint8_t sc, m;
        get_scale_min_k4(is + 0, x->scales, sc, m);
        const float d1 = dall * (float) sc, m1 = dmin * (float) m;
        get_scale_min_k4(is + 1, x->scales, sc, m);
        const float d2 = dall * (float) sc, m2 = dmin * (float) m;
        uint8_t hm = (uint8_t) (1 << (2 * il));
        float lo[2], hi[2];
        lo[0] = d1 * (float) ((ql[0] & 0xF) + (qh[0] & hm ? 16 : 0)) - m1;
        lo[1] = d1 * (float) ((ql[1] & 0xF) + (qh[1] & hm ? 16 : 0)) - m1;
        hm = (uint8_t) (hm << 1);
        hi[0] = d2 * (float) ((ql[0] >> 4) + (qh[0] & hm ? 16 : 0)) - m2;
        hi[1] = d2 * (float) ((ql[1] >> 4) + (qh[1] & hm ? 16 : 0)) - m2;
        o.template put<2>(64 * il + 2 * ir, lo);
        o.template put<2>(64 * il + 2 * ir + 32, hi);
    }
}
template<typename Out>
inline void dq_q5_1(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_q5_1* x = (const block_q5_1*) vx + ibs * (QK_K / QK5_1);
    const int ib = tid % 8, il = tid / 8;
    const float d = (float) x[ib].dm[0], m = (float) x[ib].dm[1];
    uint32_t qh;
    std::memcpy(&qh, x[ib].qh, sizeof(qh));
    float lo[4], hi[4];
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;                   // llama.cpp's dequantize_q5_1 for value pairs iqs, iqs + 16
        const int xh_0 = (int) ((qh >> (iqs + 0)) << 4) & 0x10;
        const int xh_1 = (int) (qh >> (iqs + 12)) & 0x10;
        lo[j] = (float) ((x[ib].qs[iqs] & 0xf) | xh_0) * d + m;
        hi[j] = (float) ((x[ib].qs[iqs] >> 4) | xh_1) * d + m;
    }
    o.template put<4>(32 * ib + 4 * il, lo);
    o.template put<4>(32 * ib + 4 * il + 16, hi);
}
template<typename Out>
inline void dq_q5_0(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_q5_0* x = (const block_q5_0*) vx + ibs * (QK_K / QK5_0);
    const int ib = tid % 8, il = tid / 8;
    const float d = (float) x[ib].d;
    uint32_t qh;
    std::memcpy(&qh, x[ib].qh, sizeof(qh));
    float lo[4], hi[4];
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;                   // llama.cpp's dequantize_q5_0 for value pairs iqs, iqs + 16
        const int xh_0 = (int) ((qh >> (iqs + 0)) << 4) & 0x10;
        const int xh_1 = (int) (qh >> (iqs + 12)) & 0x10;
        lo[j] = (float) (((x[ib].qs[iqs] & 0xf) | xh_0) - 16) * d;
        hi[j] = (float) (((x[ib].qs[iqs] >> 4) | xh_1) - 16) * d;
    }
    o.template put<4>(32 * ib + 4 * il, lo);
    o.template put<4>(32 * ib + 4 * il + 16, hi);
}
template<typename Out>
inline void dq_q4_0(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_q4_0* x = (const block_q4_0*) vx + ibs * (QK_K / QK4_0);
    const int ib = tid % 8, il = tid / 8;
    const float d = (float) x[ib].d;
    float lo[4], hi[4];
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;                   // llama.cpp's dequantize_q4_0 for value pairs iqs, iqs + 16
        lo[j] = ((float) (x[ib].qs[iqs] & 0xf) - 8.0f) * d;
        hi[j] = ((float) (x[ib].qs[iqs] >> 4) - 8.0f) * d;
    }
    o.template put<4>(32 * ib + 4 * il, lo);
    o.template put<4>(32 * ib + 4 * il + 16, hi);
}
template<typename Out>
inline void dq_q4_1(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_q4_1* x = (const block_q4_1*) vx + ibs * (QK_K / QK4_1);
    const int ib = tid % 8, il = tid / 8;
    const float d = (float) x[ib].dm[0], m = (float) x[ib].dm[1];
    float lo[4], hi[4];
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;                   // llama.cpp's dequantize_q4_1 for value pairs iqs, iqs + 16
        lo[j] = (float) (x[ib].qs[iqs] & 0xf) * d + m;
        hi[j] = (float) (x[ib].qs[iqs] >> 4) * d + m;
    }
    o.template put<4>(32 * ib + 4 * il, lo);
    o.template put<4>(32 * ib + 4 * il + 16, hi);
}
// llama.cpp's dequantize_q6_K (dequantize.cuh, written for 64 threads) folded onto 32 work-items: each of the 64 roles
// runs at tid and tid + 32, its four values 32 apart
template<typename Out>
inline void dq_q6_k(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_q6_K* x = (const block_q6_K*) vx + ibs;
    const float d = (float) x->d;
    for (int tt = tid; tt < 64; tt += 32) {
        const int ip = tt / 32, il = tt - 32 * ip, is = 8 * ip + il / 16;
        const uint8_t* ql = x->ql + (ptrdiff_t) 64 * ip + il;
        const uint8_t qh = x->qh[32 * ip + il];
        const int8_t* sc = x->scales + is;
        const float v[4] = {d * (float) sc[0] * (float) ((int8_t) ((ql[0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32),
                            d * (float) sc[2] * (float) ((int8_t) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32),
                            d * (float) sc[4] * (float) ((int8_t) ((ql[0] >> 4) | (((qh >> 4) & 3) << 4)) - 32),
                            d * (float) sc[6] * (float) ((int8_t) ((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32)};
        for (int k = 0; k < 4; ++k) o.template put<1>(128 * ip + il + 32 * k, v + k);
    }
}
template<typename Out>
inline void dq_q8_0(const void* vx, int64_t ibs, const Out& o, int tid) {
    const block_q8_0* x = (const block_q8_0*) vx + ibs * (QK_K / QK8_0);
    const int ib = tid % 8, il = tid / 8;
    const float d = (float) x[ib].d;
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = (float) x[ib].qs[8 * il + j] * d;
    o.template put<8>(32 * ib + 8 * il, v);
}

// BF16 (the token embedding as the checkpoint ships it, tools/embd_bf16_pack.py; upstream c627d51): 8 values a
// work-item, widened exactly
template<typename Out>
inline void dq_bf16(const void* vx, int64_t ibs, const Out& o, int tid) {
    const uint16_t* x = (const uint16_t*) vx + ibs * 256 + (int64_t) tid * 8;
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = sycl::bit_cast<float>((uint32_t) x[j] << 16);
    o.template put<8>(tid * 8, v);
}

// the trellis types: one 256-value call is two 128-value blocks; work-item tid decodes block tid / 16, lane
// (tid / 2) % 8, steps 2 (tid % 2) .. 2 (tid % 2) + 1 (8 values), through the fp16 codebook (ggml's to_float)
template<int TY, typename Out>
inline void dq_tq(const void* vx, int64_t ibs, const Out& o, int tid) {
    const int blk = tid >> 4, l = (tid >> 1) & 7, half = tid & 1;
    const auto* b = (const typename TqInfo<TY>::block_t*) vx + 2 * ibs + blk;
    const float d = tq_h2f(b->d);
    uint32_t s[4];
    tq_states4<TY>(b->qs, l, s);
    const uint32_t* lut = (const uint32_t*) tq_lut_f16;
    float v[8];
    for (int i = 0; i < 2; ++i) {
        const uint32_t x = (s[2 * half + i] & TQ_STATE_MASK) * 0x9e3779b1u;
        const uint32_t pa = lut[x >> 21], pb = lut[(x >> 10) & 2047u];
        v[4 * i + 0] = d * tq_h2f(pa & 0xFFFFu);
        v[4 * i + 1] = d * tq_h2f(pa >> 16);
        v[4 * i + 2] = d * tq_h2f(pb & 0xFFFFu);
        v[4 * i + 3] = d * tq_h2f(pb >> 16);
    }
    o.template put<8>(blk * 128 + 16 * l + 8 * half, v);
}

template<typename Out>
inline void dq_dispatch(int ty, const void* vx, int64_t ibs, const Out& o, int tid) {
    switch (ty) {
        case 16: dq_iq2_xxs(vx, ibs, o, tid); break;
        case 17: dq_iq2_xs(vx, ibs, o, tid); break;
        case 18: dq_iq3_xxs(vx, ibs, o, tid); break;
        case 20: dq_iq4_nl(vx, ibs, o, tid); break;
        case 21: dq_iq3_s(vx, ibs, o, tid); break;
        case 22: dq_iq2_s(vx, ibs, o, tid); break;
        case 29: dq_iq1_m(vx, ibs, o, tid); break;
        case 19: dq_iq1_s(vx, ibs, o, tid); break;
        case 23: dq_iq4_xs(vx, ibs, o, tid); break;
        case 11: dq_q3_k(vx, ibs, o, tid); break;
        case 10: dq_q2_k(vx, ibs, o, tid); break;
        case 42: dq_q2_0(vx, ibs, o, tid); break;
        case 30: dq_bf16(vx, ibs, o, tid); break;   // the token embedding only (embed_type_supported)
        case 12: dq_q4_k(vx, ibs, o, tid); break;
        case 13: dq_q5_k(vx, ibs, o, tid); break;
        case 7: dq_q5_1(vx, ibs, o, tid); break;
        case 8: dq_q8_0(vx, ibs, o, tid); break;
        case 6: dq_q5_0(vx, ibs, o, tid); break;
        case 2: dq_q4_0(vx, ibs, o, tid); break;
        case 3: dq_q4_1(vx, ibs, o, tid); break;
        case 14: dq_q6_k(vx, ibs, o, tid); break;
        case 144: dq_tq<144>(vx, ibs, o, tid); break;
        case 145: dq_tq<145>(vx, ibs, o, tid); break;
        case 146: dq_tq<146>(vx, ibs, o, tid); break;
        default: break;
    }
}

// flat: superblock i -> y + 256 i
template<typename dst_t>
sycl::event launch_dequant_flat(sycl::queue& q, int ty, const void* vx, int64_t n, dst_t* y) {
    // eight superblocks a work-group (one each was 32 work-items, too few to keep the GPU busy)
    const int64_t nsb = n / QK_K;
    return q.parallel_for(sycl::nd_range<1>((size_t) (nsb + 7) / 8 * 256, 256), [=](sycl::nd_item<1> it) {
        const int64_t i = (int64_t) (it.get_global_linear_id() / 32);
        if (i >= nsb) return;
        dq_dispatch(ty, vx, i, ToGlobal<dst_t>{y + i * QK_K}, (int) (it.get_local_id(0) % 32));
    });
}

// The 8 values a dequantizer hands one work-item, kept in registers: one run of 8, or two runs of 4 that are 16 apart
// (the IQ4 formats), with their offsets in the 256-value piece.
struct Collect {
    float* v;   // [8]
    int* off;   // [2]: where v[0..3] and v[4..7] go
    template<int N> void put(int o, const float* x) const {
        if constexpr (N == 8) {
            for (int j = 0; j < 8; ++j) v[j] = x[j];
            off[0] = o;
            off[1] = o + 4;
        } else {
            const int h = (o / 16) & 1;
            for (int j = 0; j < 4; ++j) v[4 * h + j] = x[j];
            off[h] = o;
        }
    }
};

template<int TYPE, typename Out>
inline void dq_one(const void* vx, int64_t ibs, const Out& o, int tid) {
    if constexpr (TYPE == 16) dq_iq2_xxs(vx, ibs, o, tid);
    else if constexpr (TYPE == 17) dq_iq2_xs(vx, ibs, o, tid);
    else if constexpr (TYPE == 18) dq_iq3_xxs(vx, ibs, o, tid);
    else if constexpr (TYPE == 20) dq_iq4_nl(vx, ibs, o, tid);
    else if constexpr (TYPE == 21) dq_iq3_s(vx, ibs, o, tid);
    else if constexpr (TYPE == 22) dq_iq2_s(vx, ibs, o, tid);
    else if constexpr (TYPE == 23) dq_iq4_xs(vx, ibs, o, tid);
    else if constexpr (TYPE == 29) dq_iq1_m(vx, ibs, o, tid);
    else if constexpr (TYPE == 19) dq_iq1_s(vx, ibs, o, tid);
    else if constexpr (TYPE == 42) dq_q2_0(vx, ibs, o, tid);
    else if constexpr (TYPE == 144 || TYPE == 145 || TYPE == 146) dq_tq<TYPE>(vx, ibs, o, tid);
    else static_assert(TYPE == 16, "iq_gemm: type");
}

// ---------------------------------------------------------------- the launches
/// A row of `n_embd` values per token, gathered from `table` (the fallback types of iq_embed_rows).
inline sycl::event launch_embed_rows(sycl::queue& q, int t, const void* table, size_t row_bytes, const int32_t* tokens,
                                     int64_t n_tok, int64_t n_embd, float* out) {
    const auto* tab = (const uint8_t*) table;
    return q.parallel_for(
        sycl::nd_range<2>({(size_t) n_tok, (size_t) (n_embd / 256) * 32}, {1, 32}), [=](sycl::nd_item<2> it) {
            const int64_t tok = (int64_t) it.get_group(0), b = (int64_t) it.get_group(1);
            const uint8_t* row = tab + (size_t) tokens[tok] * row_bytes;
            dq_dispatch(t, row, b, ToGlobal<float>{out + (size_t) tok * n_embd + b * QK_K}, (int) it.get_local_id(1));
        });
}

/// gate and up matrices (n_ff rows of n_embd) interleaved row by row into one FP16 matrix.
inline sycl::event launch_dequant_gu_f16(sycl::queue& q, int t, const void* gate, const void* up, int64_t n_ff,
                                         int64_t n_embd, sycl::half* y) {
    const int64_t per_row = n_embd / 256;
    const int64_t nsb = n_ff * per_row;   // superblocks per matrix, eight a work-group
    return q.parallel_for(
        sycl::nd_range<2>({2, (size_t) (nsb + 7) / 8 * 256}, {1, 256}), [=](sycl::nd_item<2> it) {
            const int64_t i = (int64_t) (it.get_global_id(1) / 32);
            if (i >= nsb) return;
            const int parity = (int) it.get_group(0);
            const int64_t r = i / per_row, c = i % per_row;
            dq_dispatch(t, parity ? up : gate, i, ToGlobal<sycl::half>{y + ((2 * r + parity) * per_row + c) * QK_K},
                        (int) (it.get_local_id(1) % 32));
        });
}

/// gate/up (interleaved, type t) and down (type dt) of one expert in FP16, one launch.
inline sycl::event launch_dequant_expert_f16(sycl::queue& q, int t, const void* gate, const void* up, int64_t n_ff,
                                             int64_t n_embd, sycl::half* y, int dt, const void* down, sycl::half* yd) {
    const int64_t per_row = n_embd / 256;
    const int64_t nsb = n_ff * per_row;   // superblocks per matrix (the down matrix has as many), eight a work-group
    return q.parallel_for(
        sycl::nd_range<2>({3, (size_t) (nsb + 7) / 8 * 256}, {1, 256}), [=](sycl::nd_item<2> it) {
            const int64_t i = (int64_t) (it.get_global_id(1) / 32);
            if (i >= nsb) return;
            const int part = (int) it.get_group(0);   // 0 gate, 1 up, 2 down
            const int lane = (int) (it.get_local_id(1) % 32);
            if (part == 2) {
                dq_dispatch(dt, down, i, ToGlobal<sycl::half>{yd + i * QK_K}, lane);
                return;
            }
            const int64_t r = i / per_row, c = i % per_row;
            dq_dispatch(t, part ? up : gate, i, ToGlobal<sycl::half>{y + ((2 * r + part) * per_row + c) * QK_K}, lane);
        });
}

}  // namespace own::iq_dequant_b70
