// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/iq_mmq_b70.hpp - ArcHitecture M5-1: the prompt path's int8 expert products (iq_mmq.hpp) written for the B70
// alone (Xe2, XMX 8 x 16 x 32 int8, sub-group 16, 256 GRF).  Header only (SYCL 2020); included by
// engine/kernels/xe/iq_mmq.cpp after iq_ggml_grids_mit.hpp (the GGUF spec grids and block layouts, own::iq_ggml).
//
// Same numbers as the engine's intel_body (IS == 1): the decoders below are the engine's Dec<TY> word for word, and each
// output accumulates fma(ws * xs, (float) int-sum, acc) block by block in the same order, so the product is bit-identical.
//
// What is new against the engine's Kernel<..., IS = 1>:
//   * no local memory the XMX path never reads: the engine's tile for the other GPUs' matrix engines (ST_OFF, NSG * 1 KiB
//     per sub-group pair) and the B tile's row padding (LDB = KC + 16) are gone: B is the VNNI tile WN x KC and nothing
//     else (16 KiB, the engine's 18 KiB plus the 8 - 16 KiB ST_OFF), so more work-groups fit a Xe-core;
//   * barriers: none before the first load nor after the last step (load -> barrier -> compute -> barrier only if
//     another step follows);
//   * a sub-group whose rows all lie past the expert's takes part in the loads and in the barrier but skips its XMX
//     loop (the condition depends on the sub-group, never on a barrier);
//   * variants 0..kVariants-1 (0 is the default):
//       0: max_rows <= 16: WM 16 (128 lanes, the decoder reads neighbouring blocks of one output); mean_rows > 64 and the
//          kernel takes 512 lanes: WM 128; else WM 64
//       1: as 0, but 16 < max_rows <= 32 and mean_rows <= 32: WM 32 (256 lanes: 2 row groups x 2 tiles of 8 rows)
//       2: as 0, WM 64 decodes by block as well and the B tiles of the whole step are loaded ahead of the products
//   A variant outside 0..kVariants - 1 runs 0.
//   * the activations are quantized by a sub-group a block of 32 (launch_quantize, launch_quantize_scatter), 0 ULP from
//     the engine's: the same amax, rounding and sums, written as 32 contiguous bytes.
//
// B70 rules the kernels follow: functors (not lambdas) with grf_size<256> + sub_group_size<16> (the matrix products), no
// joint_matrix_load_checked on a col_major B tile, no joint_matrix_prefetch (both lose the device), group_barrier only on
// paths every work-item of the group takes.
#pragma once

#include "b70_kernel_abi_types.hpp"

#include "kernels/iq_ggml_grids_mit.hpp"
#include "kernels/xe_bit_ops_b70.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>

#ifndef STRATA_DEVICE_NOT_INTEL
#define STRATA_DEVICE_NOT_INTEL 0
#endif
#ifndef STRATA_SUB_GROUP
#define STRATA_SUB_GROUP(SG) (STRATA_DEVICE_NOT_INTEL ? 32 : (SG))
#endif

namespace own::iq_mmq_b70 {

constexpr int kVariants = 3;

namespace detail {
namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using namespace own::xe_bits::iq;
using namespace ::own::iq_ggml;
inline Int2 get_int_iq4nl(int q4, const int8_t* table) { return get_int_from_table_16(q4, table); }
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));   // one 16-byte access
constexpr int kQ6KRows = archi::kernels::kNativeQ6KRows;
constexpr int kQ8Rows = archi::kernels::kNativeQ8Rows;

// ---------------------------------------------------------------- the weights' blocks of 32 values
// v[j]: values 4j .. 4j + 3 as signed bytes; s0, s1: the scales of values 0-15 and 16-31.
struct Sub {
    uint32_t v[8];
    float s0, s1;
    float m = 0.0f;   // the K-quants' min term: the block's values less m (Q4_K, Q5_K)
};
// the grid bytes (below 128) negated where m is 0xFF
inline uint32_t signed_bytes(uint32_t g, uint32_t m) { return (g ^ m) + (m & 0x01010101u); }

template<int TY> struct Dec;
template<> struct Dec<16> {   // IQ2_XXS: d (0.5 + ls) / 4
    static constexpr int QK = 256, BSZ = (int) sizeof(block_iq2_xxs);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_iq2_xxs* b = reinterpret_cast<const block_iq2_xxs*>(row) + sb / 8;
        const int ib = sb % 8;
        const uint32_t q2 = (uint32_t) get_int_b2(b->qs, 2 * ib), aux = (uint32_t) get_int_b2(b->qs, 2 * ib + 1);
        Sub r;
        for (int k = 0; k < 8; k += 2) {
            const Int2 gp = grid_pair(iq2xxs_grid, byte_of(q2, k / 2));
            const uint32_t s8 = ksigns_byte((uint8_t) (aux >> (7 * k / 2)));
            r.v[k] = signed_bytes((uint32_t) gp.x, sign_mask(s8));
            r.v[k + 1] = signed_bytes((uint32_t) gp.y, sign_mask(s8 >> 4));
        }
        r.s0 = r.s1 = (float) b->d * (float) (2 * (aux >> 28) + 1) * 0.125f;
        return r;
    }
};
template<> struct Dec<18> {   // IQ3_XXS: d (0.5 + ls) / 2
    static constexpr int QK = 256, BSZ = (int) sizeof(block_iq3_xxs);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_iq3_xxs* b = reinterpret_cast<const block_iq3_xxs*>(row) + sb / 8;
        const int ib = sb % 8;
        const U2 pk = get_int2_b2(b->qs, 2 * ib);
        const uint32_t packed[2] = {pk.x, pk.y};
        const uint32_t aux = (uint32_t) get_int_b2(b->qs, QK_K / 16 + ib);
        Sub r;
        for (int l = 0; l < 8; l += 2) {
            const uint32_t s8 = ksigns_byte((uint8_t) (aux >> (7 * l / 2)));
            r.v[l] = signed_bytes(iq3xxs_grid[byte_of(packed[l / 4], l % 4)], sign_mask(s8));
            r.v[l + 1] = signed_bytes(iq3xxs_grid[byte_of(packed[l / 4], (l + 1) % 4)], sign_mask(s8 >> 4));
        }
        r.s0 = r.s1 = (float) b->d * (float) (2 * (aux >> 28) + 1) * 0.25f;
        return r;
    }
};
template<> struct Dec<21> {   // IQ3_S: d (1 + 2 ls)
    static constexpr int QK = 256, BSZ = (int) sizeof(block_iq3_s);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_iq3_s* b = reinterpret_cast<const block_iq3_s*>(row) + sb / 8;
        const int ib = sb % 8;
        const U2 pk = get_int2_b2(b->qs, 2 * ib);
        const uint32_t packed[2] = {pk.x, pk.y};
        const int qh = b->qh[ib];
        const uint32_t signs = (uint32_t) get_int_b2(b->signs, ib);
        Sub r;
        for (int l = 0; l < 8; l += 2) {
            const uint32_t s8 = byte_of(signs, l / 2);
            r.v[l] = signed_bytes(iq3s_grid[byte_of(packed[l / 4], l % 4) | ((qh << (8 - l)) & 0x100)], sign_mask(s8));
            r.v[l + 1] = signed_bytes(iq3s_grid[byte_of(packed[l / 4], (l + 1) % 4) | ((qh << (7 - l)) & 0x100)],
                                      sign_mask(s8 >> 4));
        }
        r.s0 = r.s1 = (float) b->d * (float) (1 + 2 * ((b->scales[ib / 2] >> (4 * (ib & 1))) & 0x0F));
        return r;
    }
};
template<> struct Dec<17> {   // IQ2_XS: d (0.5 + ls) / 4, a scale per 16
    static constexpr int QK = 256, BSZ = (int) sizeof(block_iq2_xs);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_iq2_xs* b = reinterpret_cast<const block_iq2_xs*>(row) + sb / 8;
        const int ib = sb % 8;
        const U2 pk = get_int2_b2(b->qs, 2 * ib);
        const uint32_t packed[2] = {pk.x, pk.y};
        Sub r;
        for (int l = 0; l < 8; l += 2) {
            const uint16_t q2 = half_of(packed[l / 4], (l / 2) % 2);
            const Int2 gp = grid_pair(iq2xs_grid, q2 & 0x1FF);
            const uint32_t s8 = ksigns_byte((uint8_t) (q2 >> 9));
            r.v[l] = signed_bytes((uint32_t) gp.x, sign_mask(s8));
            r.v[l + 1] = signed_bytes((uint32_t) gp.y, sign_mask(s8 >> 4));
        }
        const float d = (float) b->d;
        r.s0 = d * (float) (2 * (b->scales[ib] & 0x0F) + 1) * 0.125f;
        r.s1 = d * (float) (2 * (b->scales[ib] >> 4) + 1) * 0.125f;
        return r;
    }
};
template<> struct Dec<22> {   // IQ2_S: d (0.5 + ls) / 4, a scale per 16
    static constexpr int QK = 256, BSZ = (int) sizeof(block_iq2_s);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_iq2_s* b = reinterpret_cast<const block_iq2_s*>(row) + sb / 8;
        const int ib = sb % 8;
        const uint32_t qs = (uint32_t) get_int_b2(b->qs, ib);
        const int qh = b->qh[ib];
        const uint32_t signs = (uint32_t) get_int_b2(b->qs, QK_K / 32 + ib);
        Sub r;
        for (int l = 0; l < 8; l += 2) {
            const Int2 gp = grid_pair(iq2s_grid, byte_of(qs, l / 2) | ((qh << (8 - l)) & 0x300));
            const uint32_t s8 = byte_of(signs, l / 2);
            r.v[l] = signed_bytes((uint32_t) gp.x, sign_mask(s8));
            r.v[l + 1] = signed_bytes((uint32_t) gp.y, sign_mask(s8 >> 4));
        }
        const float d = (float) b->d;
        r.s0 = d * (float) (2 * (b->scales[ib] & 0x0F) + 1) * 0.125f;
        r.s1 = d * (float) (2 * (b->scales[ib] >> 4) + 1) * 0.125f;
        return r;
    }
};
template<> struct Dec<20> {   // IQ4_NL: d
    static constexpr int QK = 32, BSZ = (int) sizeof(block_iq4_nl);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_iq4_nl* b = reinterpret_cast<const block_iq4_nl*>(row) + sb;
        Sub r;
        for (int j = 0; j < 4; ++j) {
            const Int2 t = get_int_iq4nl(get_int_b2(b->qs, j), kvalues_iq4nl);
            r.v[j] = (uint32_t) t.x;
            r.v[4 + j] = (uint32_t) t.y;
        }
        r.s0 = r.s1 = (float) b->d;
        return r;
    }
};
template<> struct Dec<23> {   // IQ4_XS: d (ls - 32)
    static constexpr int QK = 256, BSZ = (int) sizeof(block_iq4_xs);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(row) + sb / 8;
        const int ib = sb % 8;
        Sub r;
        for (int j = 0; j < 4; ++j) {
            const Int2 t = get_int_iq4nl(get_int_b4(b->qs, 4 * ib + j), kvalues_iq4nl);
            r.v[j] = (uint32_t) t.x;
            r.v[4 + j] = (uint32_t) t.y;
        }
        const int ls = (((b->scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) | (((b->scales_h >> (2 * ib)) & 0x03) << 4)) - 32;
        r.s0 = r.s1 = (float) b->d * (float) ls;
        return r;
    }
};
template<> struct Dec<42> {   // Q2_0: d (code - 1), 64 values a block
    static constexpr int QK = 64, BSZ = (int) sizeof(block_q2_0);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_q2_0* b = reinterpret_cast<const block_q2_0*>(row) + sb / 2;
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(b->qs) + (ptrdiff_t) (sb % 2) * 4;
        Sub r;
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = qs[j];
            const int k = 2 * j;
            r.v[k] = q2_0_bytes(q & 0xFFu);
            r.v[k + 1] = q2_0_bytes(q >> 8);
        }
        r.s0 = r.s1 = (float) b->d;
        return r;
    }
};

template<> struct Dec<19> {   // IQ1_S: d (2 ls + 1) (grid +- 1/8), one scale and one delta a 32 (dequantize_row_iq1_s)
    static constexpr int QK = 256, BSZ = (int) sizeof(block_iq1_s);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_iq1_s* b = reinterpret_cast<const block_iq1_s*>(row) + sb / 8;
        const int ib = sb % 8;
        const int qh = b->qh[ib];
        // as IQ1_M's: the grid's nibbles (the value + 1) as 8 (value +- 1/8), the delta's sign from bit 15
        const uint32_t c = qh & 0x8000 ? 0x07070707u : 0x09090909u;
        Sub r;
        for (int k = 0; k < 8; k += 2) {
            const int l = k / 2;
            const uint32_t g = iq1s_grid_gpu[b->qs[4 * ib + l] | (((qh >> 3 * l) & 0x07) << 8)];
            r.v[k] = (((((g & 0x0F0F0F0Fu) << 3) + c) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
            r.v[k + 1] = ((((((g >> 4) & 0x0F0F0F0Fu) << 3) + c) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        }
        r.s0 = r.s1 = (float) b->d * 0.125f * (float) (2 * ((qh >> 12) & 0x07) + 1);
        return r;
    }
};

template<> struct Dec<29> {   // IQ1_M: d (2 ls + 1) (grid +- 1/8), a scale per 16
    static constexpr int QK = 256, BSZ = (int) sizeof(block_iq1_m);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_iq1_m* b = reinterpret_cast<const block_iq1_m*>(row) + sb / 8;
        const int ib = sb % 8;
        Sub r;
        for (int k = 0; k < 8; k += 2) {
            const int l = k / 2;
            const int qh = b->qh[2 * ib + l / 2] >> (4 * (l % 2));
            const uint32_t g = iq1s_grid_gpu[b->qs[4 * ib + l] | ((qh & 0x07) << 8)];
            // the grid's nibbles (0 .. 2, the value + 1) as 8 (value +- 1/8): 8 nibble + 9 or 7, then 16 off each
            // byte without a borrow crossing bytes (as q2_0_bytes)
            const uint32_t c = qh & 0x08 ? 0x07070707u : 0x09090909u;
            r.v[k] = (((((g & 0x0F0F0F0Fu) << 3) + c) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
            r.v[k + 1] = ((((((g >> 4) & 0x0F0F0F0Fu) << 3) + c) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        }
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(b->scales);
        const float d = iq1m_scale(sc) * 0.125f;
        const int ls = sc[ib / 2] >> (6 * (ib % 2));
        r.s0 = d * (float) (2 * (ls & 0x07) + 1);
        r.s1 = d * (float) (2 * ((ls >> 3) & 0x07) + 1);
        return r;
    }
};

template<> struct Dec<8> {   // Q8_0: d
    static constexpr int QK = 32, BSZ = (int) sizeof(block_q8_0);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_q8_0* b = reinterpret_cast<const block_q8_0*>(row) + sb;
        Sub r;
        for (int j = 0; j < 8; ++j) r.v[j] = (uint32_t) get_int_b2(b->qs, j);
        r.s0 = r.s1 = (float) b->d;
        return r;
    }
};
template<> struct Dec<14> {   // Q6_K: d scale (6-bit value - 32), a scale per 16
    static constexpr int QK = 256, BSZ = (int) sizeof(block_q6_K);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_q6_K* b = reinterpret_cast<const block_q6_K*>(row) + sb / 8;
        // block of 32 ib: half n of the 256 (ql, qh and the scales 64, 32 and 8 bytes on), quarter j of the half: the
        // low nibbles (j 0, 1) or high ones (j 2, 3) of ql's first or second 32 bytes, and qh's 2 bits at 2 j
        const int ib = sb % 8, n = ib / 4, j = ib % 4;
        Sub r;
        for (int k = 0; k < 8; ++k) {
            const uint32_t ql = (uint32_t) get_int_b2(b->ql, 16 * n + 8 * (j & 1) + k);
            const uint32_t qh = (uint32_t) get_int_b2(b->qh, 8 * n + k);
            const uint32_t v = ((ql >> (4 * (j >> 1))) & 0x0F0F0F0Fu) | (((qh >> (2 * j)) & 0x03030303u) << 4);
            r.v[k] = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;   // less 32 in each byte, no borrow across
        }
        const float d = (float) b->d;
        r.s0 = d * (float) b->scales[8 * n + 2 * j];
        r.s1 = d * (float) b->scales[8 * n + 2 * j + 1];
        return r;
    }
};

template<> struct Dec<6> {   // Q5_0: d ((5-bit value) - 16), the high bits in qh
    static constexpr int QK = 32, BSZ = (int) sizeof(block_q5_0);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_q5_0* b = reinterpret_cast<const block_q5_0*>(row) + sb;
        const uint32_t qh = (uint32_t) get_int_b2(b->qh, 0);
        Sub r;
        for (int k = 0; k < 4; ++k) {   // values 4k .. 4k + 3 in the low nibbles, 16 + 4k .. in the high ones
            const uint32_t ql = (uint32_t) get_int_b2(b->qs, k);
            uint32_t h0 = 0, h1 = 0;
            for (int t = 0; t < 4; ++t) {
                h0 |= ((qh >> (4 * k + t)) & 1u) << (8 * t + 4);
                h1 |= ((qh >> (4 * k + t + 16)) & 1u) << (8 * t + 4);
            }
            r.v[k] = ((((ql & 0x0F0F0F0Fu) | h0) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
            r.v[4 + k] = (((((ql >> 4) & 0x0F0F0F0Fu) | h1) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        }
        r.s0 = r.s1 = (float) b->d;
        return r;
    }
};
// Q4_K and Q5_K's 6-bit scale and min of block j (get_scale_min_k4)
inline void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
template<> struct Dec<12> {   // Q4_K: d sc value - dmin m, block ib the low (even ib) or high nibbles of qs[32 (ib / 2)..]
    static constexpr int QK = 256, BSZ = (int) sizeof(block_q4_K);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_q4_K* b = reinterpret_cast<const block_q4_K*>(row) + sb / 8;
        const int ib = sb % 8;
        Sub r;
        for (int k = 0; k < 8; ++k)
            r.v[k] = ((uint32_t) get_int_b4(b->qs, 8 * (ib / 2) + k) >> (4 * (ib & 1))) & 0x0F0F0F0Fu;
        int sc, mn;
        scale_min_k4(ib, b->scales, sc, mn);
        r.s0 = r.s1 = (float) b->dm[0] * (float) sc;
        r.m = (float) b->dm[1] * (float) mn;
        return r;
    }
};
template<> struct Dec<13> {   // Q5_K: Q4_K's nibbles with bit ib of qh as the fifth
    static constexpr int QK = 256, BSZ = (int) sizeof(block_q5_K);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_q5_K* b = reinterpret_cast<const block_q5_K*>(row) + sb / 8;
        const int ib = sb % 8;
        Sub r;
        for (int k = 0; k < 8; ++k) {
            const uint32_t ql = (uint32_t) get_int_b4(b->qs, 8 * (ib / 2) + k) >> (4 * (ib & 1));
            const uint32_t qh = (uint32_t) get_int_b4(b->qh, k) >> ib;
            r.v[k] = (ql & 0x0F0F0F0Fu) | ((qh & 0x01010101u) << 4);
        }
        int sc, mn;
        scale_min_k4(ib, b->scales, sc, mn);
        r.s0 = r.s1 = (float) b->dm[0] * (float) sc;
        r.m = (float) b->dm[1] * (float) mn;
        return r;
    }
};

template<> struct Dec<11> {   // Q3_K: d (6-bit scale - 32) ((2-bit value | high bit << 2) - 4), a scale per 16
    static constexpr int QK = 256, BSZ = (int) sizeof(block_q3_K);
    // scale `is` of 16 (dequantize_row_q3_K's aux unpacking): its low nibble from bytes 0-7, its high bits from 8-11
    static int scale(const uint8_t* s, int is) {
        const int lo = is < 8 ? s[is] & 0x0F : s[is - 8] >> 4;
        const int hi = (s[8 + (is & 3)] >> (2 * (is >> 2))) & 0x03;
        return (lo | (hi << 4)) - 32;
    }
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const block_q3_K* b = reinterpret_cast<const block_q3_K*>(row) + sb / 8;
        const int ib = sb % 8, n = ib / 4, j = ib % 4;   // 128-value half n, its 2-bit field j
        Sub r;
        for (int k = 0; k < 8; ++k) {   // values 0-15 from qs[32n..] and hmask[0..], 16-31 from qs[32n + 16..]
            const int l = k < 4 ? 4 * k : 16 + 4 * (k - 4);
            const uint32_t q = ((uint32_t) get_int_b2(b->qs + 32 * n, l / 4) >> (2 * j)) & 0x03030303u;
            const uint32_t h = ((uint32_t) get_int_b2(b->hmask, l / 4) >> (4 * n + j)) & 0x01010101u;
            r.v[k] = (((q | (h << 2)) | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
        }
        const float d = (float) b->d;
        r.s0 = d * (float) scale(b->scales, 8 * n + 2 * j);
        r.s1 = d * (float) scale(b->scales, 8 * n + 2 * j + 1);
        return r;
    }
};
// Q2_K: d sc value - dmin m, sc and m a pair per 16 values.  The products have one min a block of 32, so a Q2_K row
// is read as twice its length: block 2 i is its sub-block i's values (scales d sc), block 2 i + 1 ones scaled by
// -dmin m, against activations whose blocks come twice each (iq_mmq_quantize's dup).  QK: 256 values per 512 read.
template<> struct Dec<10> {
    static constexpr int QK = 512, BSZ = (int) sizeof(block_q2_K);
    static Sub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const int rb = sb / 2;
        const block_q2_K* b = reinterpret_cast<const block_q2_K*>(row) + rb / 8;
        const int ib = rb % 8, n = ib / 4, j = ib % 4;
        const int sc0 = b->scales[8 * n + 2 * j], sc1 = b->scales[8 * n + 2 * j + 1];
        Sub r;
        if (sb % 2 == 0) {
            for (int k = 0; k < 8; ++k) {
                const int l = k < 4 ? 4 * k : 16 + 4 * (k - 4);
                r.v[k] = ((uint32_t) get_int_b4(b->qs + 32 * n, l / 4) >> (2 * j)) & 0x03030303u;
            }
            const float d = (float) b->dm[0];
            r.s0 = d * (float) (sc0 & 0x0F);
            r.s1 = d * (float) (sc1 & 0x0F);
        } else {
            for (int k = 0; k < 8; ++k) r.v[k] = 0x01010101u;
            const float dmin = (float) b->dm[1];
            r.s0 = -dmin * (float) (sc0 >> 4);
            r.s1 = -dmin * (float) (sc1 >> 4);
        }
        return r;
    }
};

template<> struct Dec<kQ6KRows> {   // Q6_K split by row (native_mmvq.hpp): a row's ql, then qh, scales and d
    static constexpr int QK = 256, BSZ = (int) sizeof(block_q6_K);
    static Sub get(const uint8_t* row, int sb, size_t row_bytes) {
        const size_t bpr = row_bytes / BSZ, blk = (size_t) sb / 8;
        const int ib = sb % 8, n = ib / 4, j = ib % 4;
        const uint8_t* ql = row + blk * 128 + (size_t) 64 * n;
        const uint8_t* qh = row + bpr * 128 + blk * 64 + (size_t) 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(row + bpr * 192 + blk * 16) + (size_t) 8 * n;
        Sub r;
        for (int k = 0; k < 8; ++k) {
            const uint32_t l = (uint32_t) get_int_b2(ql + 32 * (ptrdiff_t) (j & 1), k), h = (uint32_t) get_int_b2(qh, k);
            const uint32_t v = ((l >> (4 * (j >> 1))) & 0x0F0F0F0Fu) | (((h >> (2 * j)) & 0x03030303u) << 4);
            r.v[k] = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        const float d = (float) *reinterpret_cast<const sycl::half*>(row + bpr * 208 + blk * 2);
        r.s0 = d * (float) sc[2 * (ptrdiff_t) j];
        r.s1 = d * (float) sc[2 * j + 1];
        return r;
    }
};

template<> struct Dec<kQ8Rows> {   // Q8_0 split by row (native_mmvq.hpp): a row's qs, then its d
    static constexpr int QK = 32, BSZ = (int) sizeof(block_q8_0);
    static Sub get(const uint8_t* row, int sb, size_t row_bytes) {
        const size_t bpr = row_bytes / BSZ;
        const uint8_t* qs = row + (size_t) sb * 32;
        Sub r;
        for (int j = 0; j < 8; ++j) r.v[j] = (uint32_t) get_int_b4(qs, j);
        r.s0 = r.s1 = (float) *reinterpret_cast<const sycl::half*>(row + bpr * 32 + (size_t) sb * 2);
        return r;
    }
};

template<int TY>
constexpr bool half_scales() { return TY == 17 || TY == 22 || TY == 29 || TY == 14 || TY == kQ6KRows || TY == 10 || TY == 11; }
template<int TY>
constexpr bool has_min() { return TY == 12 || TY == 13; }

// ---------------------------------------------------------------- the products
template<typename T>
inline auto local_as(sycl::multi_ptr<uint8_t, sycl::access::address_space::local_space, sycl::access::decorated::no> p) {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(V(p));
}
constexpr int up128(int b) { return (b + 127) / 128 * 128; }
constexpr int kStepK = 128;   // K a step: four blocks of 32

// WM_ rows by 128 outputs a work-group of WG_ lanes (WG_ / 16 sub-groups of 16: NT = 8 of them across the 128 outputs, RG
// row groups of TPS tiles of 8 rows).  Local memory, one buffer carved at 128-byte boundaries: the step's activations
// (A_N copies of WM x KC int8, row stride LDA: a type with a scale per 16 keeps two, each with the other half of every
// block zeroed), the weights in VNNI order [K / 4][output] (WN x KC bytes, no padding), the activations' scales
// [block][row], the weights' [block][half][output], and for the K-quants' min term the block sums and the weights' mins.
// BY_BLOCK: neighbouring work-items decode neighbouring blocks of one output (reads of the weights side by side), else
// neighbouring outputs (their stores in local memory side by side).  PRE: the step's four B tiles are loaded before the
// products.
template<int TY, int WM_, int WG_, bool TAIL, bool BY_BLOCK, bool PRE>
struct GroupedKernel {
    static constexpr int IM = 8, IK = 32, IN = 16, WN = 128, KC = kStepK, NB = KC / 32, LDA = KC + 16;
    static constexpr int WM = WM_, WG = WG_;
    static constexpr bool HALF = half_scales<TY>();
    static constexpr bool MIN = has_min<TY>();
    static constexpr int A_N = HALF ? 2 : 1;
    static constexpr int NSUB = WG / IN, NT = WN / IN, RG = NSUB / NT, TPS = WM / IM / RG;
    static_assert(NSUB % NT == 0 && (WM / IM) % RG == 0 && TPS >= 1, "the tiles split evenly over the sub-groups");
    static constexpr int LDBV = WN * 4;   // a VNNI row: 4 K values of every output
    static constexpr int A_OFF = 0, B_OFF = up128(A_OFF + A_N * WM * LDA), XS_OFF = up128(B_OFF + WN * KC),
                         WS_OFF = up128(XS_OFF + NB * WM * 4), XU_OFF = up128(WS_OFF + 2 * NB * WN * 4),
                         WM_OFF = up128(XU_OFF + NB * WM * 4), LOCAL = MIN ? up128(WM_OFF + NB * WN * 4) : XU_OFF;
    const uint8_t* w;
    const uint8_t* const* wtab;   // expert e's weights at wtab[e] + woff when set, else at w + e expert_bytes
    size_t woff, expert_bytes, row_bytes;
    const int8_t* xq;
    const float* xs;
    const float* xu;   // the activations' block sums (d times the int8 values' sum), MIN
    int64_t K;
    const int32_t* bounds;
    const int32_t* ids;
    float* dst;
    int64_t ld_dst, tiles_m, tiles_n;
    sycl::local_accessor<uint8_t, 1> lm;

    void operator()(sycl::nd_item<1> it) const {
#if !STRATA_DEVICE_NOT_INTEL
        const int64_t g = (int64_t) it.get_group(0), per = tiles_m * tiles_n, e = g / per, r = g % per;
        const int64_t m0 = r % tiles_m * WM, n0 = r / tiles_m * WN;
        const int64_t row0 = bounds[e], rows = bounds[e + 1] - row0;
        if (m0 >= rows) return;   // the whole work-group: this expert has fewer rows than the launch
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_linear_id(), lid = (int) it.get_local_id(0);
        const int lane = (int) sg.get_local_linear_id();
        const int rs = sgid / NT * TPS * IM, cs = sgid % NT * IN;   // the sub-group's first row and column in the tile
        // a sub-group whose rows are all past the expert's still loads and meets the barriers, and skips the products
        const bool active_sg = (m0 + rs < rows);
        const uint8_t* wx = wtab != nullptr ? wtab[e] + woff : w + (size_t) e * expert_bytes;
        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        const auto ap = local_as<int8_t>(base + A_OFF);
        const auto bp = local_as<int8_t>(base + B_OFF);
        int8_t* al = ap.get();
        uint32_t* bw = local_as<uint32_t>(base + B_OFF).get();
        float* xsl = local_as<float>(base + XS_OFF).get();
        [[maybe_unused]] float* xul = local_as<float>(base + XU_OFF).get();
        [[maybe_unused]] float* wml = local_as<float>(base + WM_OFF).get();
        float* wsl = local_as<float>(base + WS_OFF).get();

        float acc[TPS][IM];
        for (int t = 0; t < TPS; ++t)
            for (int i = 0; i < IM; ++i) acc[t][i] = 0.0f;
        mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, IN> ci;
        mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, IN, mx::layout::ext_intel_packed> bms[PRE ? NB : 1];

        const int64_t kb = K / 32;   // activation scales a row
        for (int64_t k0 = 0; k0 < K; k0 += KC) {
            const bool last = TAIL && k0 + KC > K;   // TAIL: a last step past K, zeros past it
            for (int v = lid; v < WM * (KC / 16); v += WG) {
                const int rr = v / (KC / 16), c = v % (KC / 16) * 16;
                const int64_t row = m0 + rr;
                u32x4 val = {0u, 0u, 0u, 0u};
                if (row < rows && (!last || k0 + c < K)) val = *reinterpret_cast<const u32x4*>(xq + (row0 + row) * K + k0 + c);
                if constexpr (HALF) {   // copy h keeps the half h of each block, zeros in the other
                    const u32x4 z = {0u, 0u, 0u, 0u};
                    const bool hi = c % 32 >= 16;
                    *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(rr) * LDA + c) = hi ? z : val;
                    *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(WM + rr) * LDA + c) = hi ? val : z;
                } else {
                    *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(rr) * LDA + c) = val;
                }
            }
            for (int v = lid; v < WM * NB; v += WG) {
                const int b = v / WM, rr = v % WM;
                const int64_t row = m0 + rr;
                xsl[v] = row < rows && (!last || k0 / 32 + b < kb) ? xs[(row0 + row) * kb + k0 / 32 + b] : 0.0f;
                if constexpr (MIN) xul[v] = row < rows && (!last || k0 / 32 + b < kb) ? xu[(row0 + row) * kb + k0 / 32 + b] : 0.0f;
            }
            for (int v = lid; v < WN * NB; v += WG) {
                const int nn = BY_BLOCK ? v / NB : v % WN, b = BY_BLOCK ? v % NB : v / WN;
                const Sub d = !last || k0 / 32 + b < kb ? Dec<TY>::get(wx + (size_t) (n0 + nn) * row_bytes, (int) (k0 / 32) + b, row_bytes)
                                                        : Sub{{}, 0.0f, 0.0f, 0.0f};   // past K: zeros
                for (int j = 0; j < 8; ++j) bw[(b * 8 + j) * WN + nn] = d.v[j];
                wsl[(2 * b) * WN + nn] = d.s0;
                wsl[(2 * b + 1) * WN + nn] = d.s1;
                if constexpr (MIN) wml[b * WN + nn] = d.m;
            }
            sycl::group_barrier(it.get_group());   // the step's tiles are written (every work-item reaches it)
            if (active_sg) {
                if constexpr (PRE) {
#pragma unroll
                    for (int b = 0; b < NB; ++b)
                        mx::joint_matrix_load(sg, bms[b], bp + static_cast<int>(b * 8 * LDBV + cs * 4), LDBV);
                }
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if constexpr (!PRE) mx::joint_matrix_load(sg, bms[0], bp + static_cast<int>(b * 8 * LDBV + cs * 4), LDBV);
                    for (int h = 0; h < (HALF ? 2 : 1); ++h) {
                        const float ws = wsl[(2 * b + h) * WN + cs + lane];   // this lane's column's
                        for (int t = 0; t < TPS; ++t) {
                            mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> a;
                            mx::joint_matrix_load(sg, a, ap + static_cast<int>((h * WM + rs + t * IM) * LDA + b * 32), LDA);
                            mx::joint_matrix_fill(sg, ci, 0);
                            mx::joint_matrix_mad(sg, ci, a, bms[PRE ? b : 0], ci);
                            const float* xr = xsl + static_cast<ptrdiff_t>(b * WM + rs + t * IM);
                            int i = 0;
                            mx::joint_matrix_apply(sg, ci, [&](int32_t& c) {
                                acc[t][i] = sycl::fma(ws * xr[i], static_cast<float>(c), acc[t][i]);
                                ++i;
                            });
                        }
                    }
                    if constexpr (MIN) {   // less the weights' min of the lane's column times each row's sum
                        const float wmn = wml[b * WN + cs + lane];
                        for (int t = 0; t < TPS; ++t)
                            for (int i = 0; i < IM; ++i) acc[t][i] -= wmn * xul[b * WM + rs + t * IM + i];
                    }
                }
            }
            // the tiles are read before the next step overwrites them; after the last step nothing follows
            if (k0 + KC < K) sycl::group_barrier(it.get_group());
        }
        for (int t = 0; t < TPS; ++t)
            for (int i = 0; i < IM; ++i) {
                const int64_t row = m0 + rs + (int64_t) t * IM + i;
                if (row < rows) dst[(int64_t) ids[row0 + row] * ld_dst + n0 + cs + lane] = acc[t][i];
            }
#else
        (void) it;
#endif
    }
    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(16)>,
                                  sycl::ext::intel::experimental::grf_size<256>};
    }
};

template<int TY, int WM, int WG, bool TAIL, bool BY_BLOCK, bool PRE>
sycl::event launch(sycl::queue& q, const void* w, const uint8_t* const* wtab, size_t woff, size_t expert_bytes,
                   int64_t w_rows, int64_t w_cols, int n, const void* xq, int64_t total_rows, const int32_t* bounds,
                   int64_t max_rows, const int32_t* ids, float* dst, int64_t ld_dst) {
    using KT = GroupedKernel<TY, WM, WG, TAIL, BY_BLOCK, PRE>;
    const int64_t tiles_m = (max_rows + KT::WM - 1) / KT::WM, tiles_n = w_rows / KT::WN;
    const size_t row_bytes = (size_t) (w_cols / Dec<TY>::QK) * (size_t) Dec<TY>::BSZ;
    const auto* x8 = static_cast<const int8_t*>(xq);
    const auto* xs = reinterpret_cast<const float*>(x8 + total_rows * w_cols);
    const auto* xu = xs + total_rows * (w_cols / 32);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>((size_t) KT::LOCAL), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n * (size_t) (tiles_m * tiles_n) * (size_t) WG, (size_t) WG),
                       KT{static_cast<const uint8_t*>(w), wtab, woff, expert_bytes, row_bytes, x8, xs, xu, w_cols,
                          bounds, ids, dst, ld_dst, tiles_m, tiles_n, lm});
    });
}

// Whether the GPU runs kernel KT with its full work-group and its local memory, asked once a GPU (the 512-lane tile:
// the large register file halves the work-group's limit).
template<class KT>
bool takes_work_group(sycl::queue& q) {
    static archi::kernels::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] {
        if ((uint64_t) KT::LOCAL > q.get_device().get_info<sycl::info::device::local_mem_size>()) return false;
        try {
            const sycl::kernel_id id = sycl::get_kernel_id<KT>();
            const auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {q.get_device()}, {id});
            const size_t most = kb.get_kernel(id).template get_info<sycl::info::kernel_device_specific::work_group_size>(q.get_device());
            return most >= (size_t) KT::WG;
        } catch (const std::exception&) {
            return false;
        }
    });
}

template<int TY, bool TAIL>
sycl::event pick(sycl::queue& q, const void* w, const uint8_t* const* wtab, size_t woff, size_t expert_bytes,
                 int64_t w_rows, int64_t w_cols, int n, const void* xq, int64_t total_rows, const int32_t* bounds,
                 int64_t max_rows, const int32_t* ids, float* dst, int64_t ld_dst, int64_t mean_rows, int variant) {
#define OWN_MMQ_LAUNCH(WM, WG, BB, PRE)                                                                            \
    launch<TY, WM, WG, TAIL, BB, PRE>(q, w, wtab, woff, expert_bytes, w_rows, w_cols, n, xq, total_rows, bounds, \
                                      max_rows, ids, dst, ld_dst)
    constexpr bool kSuperBlock = (Dec<TY>::QK >= 256);
    if (max_rows <= 16) return OWN_MMQ_LAUNCH(16, 128, true, false);
    if (max_rows <= 32 && mean_rows <= 32) {
        // M5-1a B70 measured winners: WM=32 gives +34% on QK=32 (IQ4_NL); BY_BLOCK+PRE gives +16% on QK>=256 (IQ3_S).
        // Variant 1 tests WM=32 + BY_BLOCK + PRE for super-block types.
        if constexpr (!kSuperBlock) return OWN_MMQ_LAUNCH(32, 256, false, false);
        else if (variant == 1) return OWN_MMQ_LAUNCH(64, 256, true, true);
        else return OWN_MMQ_LAUNCH(32, 256, true, true);
    }
    if (mean_rows > 64 && takes_work_group<GroupedKernel<TY, 128, 512, TAIL, false, false>>(q))
        return OWN_MMQ_LAUNCH(128, 512, false, false);
    if constexpr (kSuperBlock) {
        // M5-1a B70 measured winner: BY_BLOCK+PRE gives +10% on 64-row IQ3_S.
        if (variant == 2) return OWN_MMQ_LAUNCH(64, 256, false, false);
        return OWN_MMQ_LAUNCH(64, 256, true, true);
    } else {
        if (variant == 2) return OWN_MMQ_LAUNCH(64, 256, true, true);
        return OWN_MMQ_LAUNCH(64, 256, false, false);
    }
#undef OWN_MMQ_LAUNCH
}

template<int TY>
sycl::event by_rows(sycl::queue& q, const void* w, const uint8_t* const* wtab, size_t woff, size_t expert_bytes,
                    int64_t w_rows, int64_t w_cols, int n, const void* xq, int64_t total_rows, const int32_t* bounds,
                    int64_t max_rows, const int32_t* ids, float* dst, int64_t ld_dst, int64_t rows, int variant) {
    const int64_t mean_rows = rows / std::max(n, 1);
    // the K-tail form only for a K that is no multiple of the step, so that the others keep their loads unguarded
    if (w_cols % kStepK != 0)
        return pick<TY, true>(q, w, wtab, woff, expert_bytes, w_rows, w_cols, n, xq, total_rows, bounds, max_rows, ids,
                              dst, ld_dst, mean_rows, variant);
    return pick<TY, false>(q, w, wtab, woff, expert_bytes, w_rows, w_cols, n, xq, total_rows, bounds, max_rows, ids, dst,
                           ld_dst, mean_rows, variant);
}

// ---------------------------------------------------------------- the activations
// One block of 32 values by a sub-group of 16: lane l takes values 2 l and 2 l + 1.  The block's amax (a butterfly of
// fmax, which like the engine's loop passes over a NaN and starts from 0), its scale d = amax / 127, the values rounded
// as the engine's (int) round (v / d), their sum, and the block's 32 bytes as 8 words: lane 2 j holds word j (its two
// values and the next lane's two).
// One block of 32 values per work-item (WG=256): 8 x 128-bit float4 loads, 2 x 128-bit u32x4 stores per output block
// (minimizes scattered write transactions in quantize_scatter; bit-identical to the engine's quantizer).
struct QBlock32 {
    u32x4 p0, p1;
    float d, su;
};
inline QBlock32 quant_block32(const float* xr) {
    sycl::float4 vf[8];
    float amax = 0.0f;
    if ((reinterpret_cast<uintptr_t>(xr) & 15) == 0) {
        const auto* x4 = reinterpret_cast<const sycl::float4*>(xr);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            vf[j] = x4[j];
            amax = sycl::fmax(amax, sycl::fabs(vf[j].x()));
            amax = sycl::fmax(amax, sycl::fabs(vf[j].y()));
            amax = sycl::fmax(amax, sycl::fabs(vf[j].z()));
            amax = sycl::fmax(amax, sycl::fabs(vf[j].w()));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            vf[j] = sycl::float4(xr[4 * j], xr[4 * j + 1], xr[4 * j + 2], xr[4 * j + 3]);
            amax = sycl::fmax(amax, sycl::fabs(vf[j].x()));
            amax = sycl::fmax(amax, sycl::fabs(vf[j].y()));
            amax = sycl::fmax(amax, sycl::fabs(vf[j].z()));
            amax = sycl::fmax(amax, sycl::fabs(vf[j].w()));
        }
    }
    const float d = amax / 127.0f, id = amax > 0.0f ? 1.0f / d : 0.0f;
    uint32_t p[8];
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q0 = (int) sycl::round(vf[j].x() * id);
        const int q1 = (int) sycl::round(vf[j].y() * id);
        const int q2 = (int) sycl::round(vf[j].z() * id);
        const int q3 = (int) sycl::round(vf[j].w() * id);
        sum += q0 + q1 + q2 + q3;
        p[j] = (uint32_t) (uint8_t) (int8_t) q0 | ((uint32_t) (uint8_t) (int8_t) q1 << 8) |
               ((uint32_t) (uint8_t) (int8_t) q2 << 16) | ((uint32_t) (uint8_t) (int8_t) q3 << 24);
    }
    return {u32x4{p[0], p[1], p[2], p[3]}, u32x4{p[4], p[5], p[6], p[7]}, d, d * (float) sum};
}

struct QuantKernel {
    const float* x;
    const int32_t* ids;
    int8_t* x8;
    float* xs;
    float* xu;
    int64_t ld, nb, onb, oc, rep, total;
    bool sums;
    void operator()(sycl::nd_item<1> it) const {
        const int64_t i = (int64_t) it.get_global_id(0);
        if (i >= total) return;
        const int64_t r = i / nb, b = i % nb;
        const QBlock32 qb = quant_block32(x + (int64_t) (ids ? ids[r] : r) * ld + b * 32);
        for (int64_t c = 0; c < rep; ++c) {
            const int64_t ob = b * rep + c;
            auto* o = reinterpret_cast<u32x4*>(x8 + r * oc + ob * 32);
            o[0] = qb.p0;
            o[1] = qb.p1;
            xs[r * onb + ob] = qb.d;
            if (sums) xu[r * onb + ob] = qb.su;
        }
    }
};

struct QuantScatterKernel {
    const float* x;
    const int32_t* slot;
    int8_t* x8;
    float* xs;
    float* xu;
    int64_t ld, nb, onb, oc, rep, total;
    int k_used;
    bool sums;
    void operator()(sycl::nd_item<1> it) const {
        const int64_t i = (int64_t) it.get_global_id(0);
        if (i >= total) return;
        const int64_t t = i / nb, b = i % nb;
        const QBlock32 qb = quant_block32(x + t * ld + b * 32);
        for (int k = 0; k < k_used; ++k) {
            const int64_t r = slot[t * k_used + k];
            for (int64_t c = 0; c < rep; ++c) {
                const int64_t ob = b * rep + c;
                auto* o = reinterpret_cast<u32x4*>(x8 + r * oc + ob * 32);
                o[0] = qb.p0;
                o[1] = qb.p1;
                xs[r * onb + ob] = qb.d;
                if (sums) xu[r * onb + ob] = qb.su;
            }
        }
    }
};
}  // namespace detail

/// The grouped product (iq_mmq_grouped's contract) on Xe2's 8 x 16 x 32 int8 XMX; `rows`: the experts' rows together
/// (0: total_rows).  Types as iq_mmq_type_ok; another type returns an empty event (nothing launched).
inline sycl::event launch_grouped(sycl::queue& q, int t, const void* w, const uint8_t* const* wtab, size_t woff,
                                  size_t expert_bytes, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                                  int64_t total_rows, const int32_t* bounds, int64_t max_rows, const int32_t* ids,
                                  float* dst, int64_t ld_dst, int64_t rows, int variant) {
    if (variant < 0 || variant >= kVariants) variant = 0;
    if (rows <= 0) rows = total_rows;
#define OWN_MMQ_CASE(TY)                                                                                        \
    case TY:                                                                                                    \
        return detail::by_rows<TY>(q, w, wtab, woff, expert_bytes, w_rows, w_cols, n, xq, total_rows, bounds, \
                                   max_rows, ids, dst, ld_dst, rows, variant)
    switch (t) {
        OWN_MMQ_CASE(6);
        OWN_MMQ_CASE(8);
        OWN_MMQ_CASE(10);
        OWN_MMQ_CASE(11);
        OWN_MMQ_CASE(12);
        OWN_MMQ_CASE(13);
        OWN_MMQ_CASE(14);
        OWN_MMQ_CASE(detail::kQ6KRows);
        OWN_MMQ_CASE(detail::kQ8Rows);
        OWN_MMQ_CASE(16);
        OWN_MMQ_CASE(17);
        OWN_MMQ_CASE(18);
        OWN_MMQ_CASE(19);
        OWN_MMQ_CASE(20);
        OWN_MMQ_CASE(21);
        OWN_MMQ_CASE(22);
        OWN_MMQ_CASE(23);
        OWN_MMQ_CASE(29);
        OWN_MMQ_CASE(42);
        default: return {};
    }
#undef OWN_MMQ_CASE
}

/// iq_mmq_quantize's contract: row i of xq from row ids[i] of x (row i when ids is null); a block a sub-group of 16.
inline sycl::event launch_quantize(sycl::queue& q, const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld,
                                   int64_t rows, bool sums, bool dup) {
    const int64_t oc = dup ? 2 * cols : cols, rep = dup ? 2 : 1, nb = cols / 32, onb = oc / 32, total = rows * nb;
    auto* x8 = static_cast<int8_t*>(xq);
    auto* xs = reinterpret_cast<float*>(x8 + rows * oc);
    const detail::QuantKernel k{x, ids, x8, xs, xs + rows * onb, ld, nb, onb, oc, rep, total, sums};
    const size_t groups = (size_t) ((total + 255) / 256);
    return q.parallel_for(sycl::nd_range<1>(groups * 256, 256), k);
}

/// iq_mmq_quantize_scatter's contract: token t's blocks quantized once, stored at rows slot[t * k_used + k].
inline sycl::event launch_quantize_scatter(sycl::queue& q, const float* x, const int32_t* slot, void* xq, int64_t cols,
                                           int64_t ld, int64_t tokens, int k_used, bool sums, bool dup) {
    const int64_t rows = tokens * k_used, oc = dup ? 2 * cols : cols, rep = dup ? 2 : 1, nb = cols / 32, onb = oc / 32,
                  total = tokens * nb;
    auto* x8 = static_cast<int8_t*>(xq);
    auto* xs = reinterpret_cast<float*>(x8 + rows * oc);
    const detail::QuantScatterKernel k{x, slot, x8, xs, xs + rows * onb, ld, nb, onb, oc, rep, total, k_used, sums};
    const size_t groups = (size_t) ((total + 255) / 256);
    return q.parallel_for(sycl::nd_range<1>(groups * 256, 256), k);
}

}  // namespace own::iq_mmq_b70
