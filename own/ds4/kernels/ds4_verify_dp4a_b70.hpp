// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/ds4_verify_dp4a_b70.hpp - Phase XT-9B:
//   Zero-Weight-SLM Q8_1 SoA INT8 dp4a Verify kernels (M = 2..8) for ArcHitecture-X (`dense_trunk` & `DSpark`).
//
// Architecture (adapted from Phase MG-5 / MG-5.1 for DS4 Q6_K / Q5_K / Q8_0):
//   * Zero weight SLM writes (weights read directly from global L2/VRAM into registers and fed into INT8 dp4a).
//   * Activations X[M, K] quantized once per op into tiny Q8_1 SoA scratch (< 300 KiB, aliased inside Ds4XmxScratch).
//   * 2D M-Split: M in [2..4] -> 1 M-chunk (4 tokens padded); M in [5..8] -> 2 M-chunks (0..3 and 4..7) in parallel.
//   * Large-N (N >= 4096): 1-SG WG=16 Zero-WG-Barrier (0 B SLM, 0 sycl::group_barrier, GRF-128).
//   * Small/Mid-N (N < 4096): 2D M-Split + Split-K (P=4, WG=64 = 4 SG, 0 inner-loop barriers, 64 B final reduction)
//     to saturate all 32 Xe2 cores (256 XVE) on Intel Arc Pro B70.
//   * Covers Single GEMM, Fused Gate+Up+SwiGLU, and Grouped GEMM (`attn_output_a`) for Q6_K(14), Q5_K(13), Q8_0(8).
//   * Includes a zero-quantization-error FP32 1-SG WG=16 fallback kernel for sensitive projections (e.g. LM head).
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0, NoContraction == 0) and zero `h.depends_on`.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>

#include "../../kernels/iq_dequant_b70.hpp"

#ifndef ARCHI_DEVICE_NOT_INTEL
#define ARCHI_DEVICE_NOT_INTEL 0
#endif

namespace archi_own::ds4_dp4a {

namespace detail_dp4a {

namespace syclex = sycl::ext::oneapi::experimental;

inline int ds4_dot4x8(int a, int b, int c) noexcept {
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

inline uint32_t load_u32_unaligned(const void* p) noexcept {
    const auto* b = reinterpret_cast<const uint8_t*>(p);
    return (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
}

/// Subtract 32 from each of 4 packed unsigned 6-bit values (0..63 -> signed int8 -32..+31) with zero cross-byte borrow.
inline int q6_sub32_i8x4(uint32_t u6_x4) noexcept {
    const uint32_t lo = ((u6_x4 & 0x00FF00FFu) + 0x00E000E0u) & 0x00FF00FFu;
    const uint32_t hi = ((((u6_x4 >> 8) & 0x00FF00FFu) + 0x00E000E0u) & 0x00FF00FFu) << 8;
    return static_cast<int>(lo | hi);
}

inline void get_q5k_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/// Quantize FP32 X[M, K] (with arbitrary x_stride >= K) into Q8_1 SoA:
///   dst_qs [M_pad, K] int8_t  (M_pad = multiple of 4; padded rows zeroed)
///   dst_ds [M_pad, K/32] sycl::half2 (x = d, y = d * sum(q))
struct Ds4QuantizeF32ToQ81SoaKernel {
    const float* X;
    int8_t* dst_qs;
    sycl::half2* dst_ds;
    uint32_t M;
    uint32_t M_pad;
    uint32_t K;
    uint32_t x_stride;
    uint32_t nb_per_tok;  // K / 32

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t gblk = (uint32_t) (it.get_global_id(0) / 16u);
        if (gblk >= M_pad * nb_per_tok) return;

        const uint32_t t = gblk / nb_per_tok;
        const uint32_t b = gblk - t * nb_per_tok;
        int8_t* qp = dst_qs + (size_t) gblk * 32u;
        if (t >= M) {
            qp[lane]       = 0;
            qp[lane + 16u] = 0;
            if (lane == 0u) dst_ds[gblk] = sycl::half2(sycl::half(0.0f), sycl::half(0.0f));
            return;
        }

        const float* xp = X + (size_t) t * x_stride + (size_t) b * 32u;
        const float v0 = xp[lane];
        const float v1 = xp[lane + 16u];
        float amax = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 8));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 4));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));

        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = sycl::clamp((int) sycl::rint(v0 * inv_d), -127, 127);
        const int q1 = sycl::clamp((int) sycl::rint(v1 * inv_d), -127, 127);
        int qsum = q0 + q1;
        qsum += sycl::permute_group_by_xor(sg, qsum, 8);
        qsum += sycl::permute_group_by_xor(sg, qsum, 4);
        qsum += sycl::permute_group_by_xor(sg, qsum, 2);
        qsum += sycl::permute_group_by_xor(sg, qsum, 1);

        qp[lane]       = static_cast<int8_t>(q0);
        qp[lane + 16u] = static_cast<int8_t>(q1);
        if (lane == 0u) {
            dst_ds[gblk] = sycl::half2(static_cast<sycl::half>(d), static_cast<sycl::half>(d * (float) qsum));
        }
    }
};

/// Accumulate 4-token chunk `t0..t0+3` for one Q6_K superblock into `acc` (lane 0..3 hold tokens t0..t0+3).
inline void accum_q6k_sb_4tok(const sycl::sub_group& sg, uint32_t lane,
                              const own::iq_ggml::block_q6_K* blk, uint32_t sb,
                              const int8_t* X_qs, const sycl::half2* X_ds,
                              uint32_t K, uint32_t kb, uint32_t t0, float& acc) noexcept {
    const uint32_t g = lane >> 2;    // 0..3 (4x 32-elem sub-chunks within 128-elem half)
    const uint32_t sub = lane & 3u;  // 0..3 (4x 4-elem packs = 16 elems)
    const float d = (float) blk->d;
    const uint32_t sb32_base = sb * 8u;
    const uint32_t t_my = t0 + sub;

#pragma unroll
    for (uint32_t ip = 0u; ip < 2u; ++ip) {
        const uint8_t* ql_base = blk->ql + (size_t) ip * 64u;
        const uint8_t* qh_base = blk->qh + (size_t) ip * 32u;
        const int8_t* sc_base = blk->scales + ip * 8u;
        const uint32_t q_off_g = (g & 1u) * 32u;
        const uint32_t qh_sh = 2u * g;
        const uint32_t sb32 = sb32_base + ip * 4u + g;
        const float x_d = (float) X_ds[(size_t) t_my * kb + sb32].x();
        const uint32_t k_half_base = sb * 256u + ip * 128u + g * 32u;

#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t il = h * 16u + sub * 4u;
            const uint32_t ql_u = load_u32_unaligned(ql_base + q_off_g + il);
            const uint32_t qh_u = load_u32_unaligned(qh_base + il);
            const uint32_t lo4 = (g < 2u) ? (ql_u & 0x0F0F0F0Fu) : ((ql_u >> 4) & 0x0F0F0F0Fu);
            const uint32_t hi2 = ((qh_u >> qh_sh) & 0x03030303u) << 4;
            const int w_i8 = q6_sub32_i8x4(lo4 | hi2);

            int pack = 0;
            const size_t k_pos = (size_t) k_half_base + (size_t) il;
#pragma unroll
            for (uint32_t dt = 0u; dt < 4u; ++dt) {
                const int x_i8 = *reinterpret_cast<const int*>(X_qs + (size_t) (t0 + dt) * K + k_pos);
                int dot = ds4_dot4x8(w_i8, x_i8, 0);
                dot += sycl::permute_group_by_xor(sg, dot, 1);
                dot += sycl::permute_group_by_xor(sg, dot, 2);
                if (sub == dt) pack = dot;
            }
            const float ws = d * (float) sc_base[2u * g + h] * x_d;
            const float c0 = (float) pack;
            const float p1 = sycl::permute_group_by_xor(sg, ws, 4),  c1 = sycl::permute_group_by_xor(sg, c0, 4);
            const float p2 = sycl::permute_group_by_xor(sg, ws, 8),  c2 = sycl::permute_group_by_xor(sg, c0, 8);
            const float p3 = sycl::permute_group_by_xor(sg, ws, 12), c3 = sycl::permute_group_by_xor(sg, c0, 12);
            if (lane < 4u) {
                acc = sycl::fma(ws, c0, acc);
                acc = sycl::fma(p1, c1, acc);
                acc = sycl::fma(p2, c2, acc);
                acc = sycl::fma(p3, c3, acc);
            }
        }
    }
}

/// Accumulate 4-token chunk `t0..t0+3` for one Q5_K superblock into `acc` (lane 0..3 hold tokens t0..t0+3).
inline void accum_q5k_sb_4tok(const sycl::sub_group& sg, uint32_t lane,
                              const own::iq_ggml::block_q5_K* blk, uint32_t sb,
                              const int8_t* X_qs, const sycl::half2* X_ds,
                              uint32_t K, uint32_t kb, uint32_t t0, float& acc) noexcept {
    const uint32_t g = lane >> 2;    // 0..3 (4 chunks x 64 elems = 256 elems)
    const uint32_t sub = lane & 3u;  // 0..3 (8 elems per lane in each 32-elem subblock)
    const float dall = (float) blk->dm[0];
    const float dmin = (float) blk->dm[1];
    uint8_t s_lo, m_lo, s_hi, m_hi;
    get_q5k_scale_min((int) (g * 2u), blk->scales, s_lo, m_lo);
    get_q5k_scale_min((int) (g * 2u + 1u), blk->scales, s_hi, m_hi);
    const float wsa = dall * (float) s_lo;
    const float wsb = dall * (float) s_hi;
    const float wma = dmin * (float) m_lo;
    const float wmb = dmin * (float) m_hi;

    const uint8_t* qp = blk->qs + (size_t) g * 32u + (size_t) sub * 8u;
    const uint8_t* hp = blk->qh + (size_t) sub * 8u;
    const uint32_t ql0 = load_u32_unaligned(qp);
    const uint32_t ql1 = load_u32_unaligned(qp + 4u);
    const uint32_t qh0 = load_u32_unaligned(hp);
    const uint32_t qh1 = load_u32_unaligned(hp + 4u);
    const uint32_t sh_lo = g * 2u;
    const uint32_t sh_hi = sh_lo + 1u;
    const int v00 = static_cast<int>((ql0 & 0x0F0F0F0Fu) | (((qh0 >> sh_lo) & 0x01010101u) << 4));
    const int v10 = static_cast<int>((ql1 & 0x0F0F0F0Fu) | (((qh1 >> sh_lo) & 0x01010101u) << 4));
    const int v01 = static_cast<int>(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> sh_hi) & 0x01010101u) << 4));
    const int v11 = static_cast<int>(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> sh_hi) & 0x01010101u) << 4));

    const uint32_t sb0 = sb * 8u;
    const uint32_t bq8 = g * 2u;
    const size_t k_base = (size_t) (sb0 + bq8) * 32u;
    int pack_a = 0, pack_b = 0;
#pragma unroll
    for (uint32_t dt = 0u; dt < 4u; ++dt) {
        const int8_t* xp = X_qs + (size_t) (t0 + dt) * K + k_base;
        const sycl::int2 qa2 = reinterpret_cast<const sycl::int2*>(xp)[sub];
        const sycl::int2 qb2 = reinterpret_cast<const sycl::int2*>(xp + 32u)[sub];
        int d1a = ds4_dot4x8(v10, qa2.y(), ds4_dot4x8(v00, qa2.x(), 0));
        int d1b = ds4_dot4x8(v11, qb2.y(), ds4_dot4x8(v01, qb2.x(), 0));
        d1a += sycl::permute_group_by_xor(sg, d1a, 1);
        d1a += sycl::permute_group_by_xor(sg, d1a, 2);
        d1b += sycl::permute_group_by_xor(sg, d1b, 1);
        d1b += sycl::permute_group_by_xor(sg, d1b, 2);
        if (sub == dt) {
            pack_a = d1a;
            pack_b = d1b;
        }
    }

    const uint32_t t_my = t0 + sub;
    const sycl::half2 dsa = X_ds[(size_t) t_my * kb + sb0 + bq8];
    const sycl::half2 dsb = X_ds[(size_t) t_my * kb + sb0 + bq8 + 1u];
    const float pa = wsa * (float) dsa.x(), pb = wsb * (float) dsb.x();
    const float ca = (float) pack_a,        cb = (float) pack_b;
    const float ua = (float) dsa.y(),       ub = (float) dsb.y();

    const float ma1 = sycl::permute_group_by_xor(sg, wma, 4),  ua1 = sycl::permute_group_by_xor(sg, ua, 4);
    const float ma2 = sycl::permute_group_by_xor(sg, wma, 8),  ua2 = sycl::permute_group_by_xor(sg, ua, 8);
    const float ma3 = sycl::permute_group_by_xor(sg, wma, 12), ua3 = sycl::permute_group_by_xor(sg, ua, 12);
    const float mb1 = sycl::permute_group_by_xor(sg, wmb, 4),  ub1 = sycl::permute_group_by_xor(sg, ub, 4);
    const float mb2 = sycl::permute_group_by_xor(sg, wmb, 8),  ub2 = sycl::permute_group_by_xor(sg, ub, 8);
    const float mb3 = sycl::permute_group_by_xor(sg, wmb, 12), ub3 = sycl::permute_group_by_xor(sg, ub, 12);

    const float pa1 = sycl::permute_group_by_xor(sg, pa, 4),  ca1 = sycl::permute_group_by_xor(sg, ca, 4);
    const float pb1 = sycl::permute_group_by_xor(sg, pb, 4),  cb1 = sycl::permute_group_by_xor(sg, cb, 4);
    const float pa2 = sycl::permute_group_by_xor(sg, pa, 8),  ca2 = sycl::permute_group_by_xor(sg, ca, 8);
    const float pb2 = sycl::permute_group_by_xor(sg, pb, 8),  cb2 = sycl::permute_group_by_xor(sg, cb, 8);
    const float pa3 = sycl::permute_group_by_xor(sg, pa, 12), ca3 = sycl::permute_group_by_xor(sg, ca, 12);
    const float pb3 = sycl::permute_group_by_xor(sg, pb, 12), cb3 = sycl::permute_group_by_xor(sg, cb, 12);

    if (lane < 4u) {
        acc = sycl::fma(pa,  ca,  sycl::fma(-wma, ua,  acc));
        acc = sycl::fma(pb,  cb,  sycl::fma(-wmb, ub,  acc));
        acc = sycl::fma(pa1, ca1, sycl::fma(-ma1, ua1, acc));
        acc = sycl::fma(pb1, cb1, sycl::fma(-mb1, ub1, acc));
        acc = sycl::fma(pa2, ca2, sycl::fma(-ma2, ua2, acc));
        acc = sycl::fma(pb2, cb2, sycl::fma(-mb2, ub2, acc));
        acc = sycl::fma(pa3, ca3, sycl::fma(-ma3, ua3, acc));
        acc = sycl::fma(pb3, cb3, sycl::fma(-mb3, ub3, acc));
    }
}

/// Accumulate 4-token chunk `t0..t0+3` for 4 Q8_0 blocks (128 elems, starting at `blk0`) into `acc`.
inline void accum_q80_4blk_4tok(const sycl::sub_group& sg, uint32_t lane,
                                const own::iq_ggml::block_q8_0* blks, uint32_t blk0, uint32_t n_blks,
                                const int8_t* X_qs, const sycl::half2* X_ds,
                                uint32_t K, uint32_t kb, uint32_t t0, float& acc) noexcept {
    const uint32_t g = lane >> 2;    // 0..3 (4 Q8_0 blocks = 128 elems)
    const uint32_t sub = lane & 3u;  // 0..3 (8 elems per lane)
    const uint32_t bi = blk0 + g;
    const bool valid_b = (bi < n_blks);
    float wd = 0.0f;
    int v0 = 0, v1 = 0;
    if (valid_b) {
        const auto* b = blks + bi;
        wd = (float) b->d;
        v0 = static_cast<int>(load_u32_unaligned(b->qs + sub * 8u));
        v1 = static_cast<int>(load_u32_unaligned(b->qs + sub * 8u + 4u));
    }
    int pack = 0;
    const size_t k_base = (size_t) bi * 32u;
#pragma unroll
    for (uint32_t dt = 0u; dt < 4u; ++dt) {
        int d1 = 0;
        if (valid_b) {
            const sycl::int2 x2 = reinterpret_cast<const sycl::int2*>(X_qs + (size_t) (t0 + dt) * K + k_base)[sub];
            d1 = ds4_dot4x8(v1, x2.y(), ds4_dot4x8(v0, x2.x(), 0));
        }
        d1 += sycl::permute_group_by_xor(sg, d1, 1);
        d1 += sycl::permute_group_by_xor(sg, d1, 2);
        if (sub == dt) pack = d1;
    }
    const uint32_t t_my = t0 + sub;
    const float xd = valid_b ? (float) X_ds[(size_t) t_my * kb + bi].x() : 0.0f;
    const float p0 = wd * xd;
    const float c0 = (float) pack;
    const float p1 = sycl::permute_group_by_xor(sg, p0, 4),  c1 = sycl::permute_group_by_xor(sg, c0, 4);
    const float p2 = sycl::permute_group_by_xor(sg, p0, 8),  c2 = sycl::permute_group_by_xor(sg, c0, 8);
    const float p3 = sycl::permute_group_by_xor(sg, p0, 12), c3 = sycl::permute_group_by_xor(sg, c0, 12);
    if (lane < 4u) {
        acc = sycl::fma(p0, c0, acc);
        acc = sycl::fma(p1, c1, acc);
        acc = sycl::fma(p2, c2, acc);
        acc = sycl::fma(p3, c3, acc);
    }
}

// =========================================================================
// Kernel 1A: 1-SG WG=16 Zero-WG-Barrier Verify GEMM (Large N >= 4096, 0 B SLM)
//   2D M-Split: group(0) = row r in [0, N), group(1) = m_chunk in [0, (M+3)/4)
// =========================================================================
template <int TYPE>
struct Ds4VerifyDp4aSg16ZeroBarrierKernel {
    const uint8_t* W;
    size_t row_bytes;
    const int8_t* X_qs;
    const sycl::half2* X_ds;
    float* Y;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t y_stride;
    int32_t accumulate;

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t m_chunk = (uint32_t) it.get_group(0);
        const uint32_t r = (uint32_t) it.get_group(1);
        if (r >= N) return;

        const uint32_t t0 = m_chunk * 4u;
        const uint32_t kb = K >> 5;
        float acc = 0.0f;

        if constexpr (TYPE == 14) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                accum_q6k_sb_4tok(sg, lane, blks + sb, sb, X_qs, X_ds, K, kb, t0, acc);
            }
        } else if constexpr (TYPE == 13) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                accum_q5k_sb_4tok(sg, lane, blks + sb, sb, X_qs, X_ds, K, kb, t0, acc);
            }
        } else if constexpr (TYPE == 8) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) r * row_bytes);
            for (uint32_t blk0 = 0u; blk0 < kb; blk0 += 4u) {
                accum_q80_4blk_4tok(sg, lane, blks, blk0, kb, X_qs, X_ds, K, kb, t0, acc);
            }
        }

        if (lane < 4u) {
            const uint32_t row_t = t0 + lane;
            if (row_t < M) {
                float& dst = Y[(size_t) row_t * y_stride + r];
                dst = accumulate ? (dst + acc) : acc;
            }
        }
    }
};

// =========================================================================
// Kernel 1B: 2D M-Split + Split-K (P=4, WG=64) Verify GEMM (Small/Mid N < 4096)
//   Zero inner-loop barriers; 64 B SLM final reduction across 4 SGs.
// =========================================================================
template <int TYPE>
struct Ds4VerifyDp4aSplitK4Kernel {
    static constexpr uint32_t P = 4u;
    const uint8_t* W;
    size_t row_bytes;
    const int8_t* X_qs;
    const sycl::half2* X_ds;
    float* Y;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> sm_red;  // [P * 4] = 16 floats = 64 B

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t part = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t m_chunk = (uint32_t) it.get_group(0);
        const uint32_t r = (uint32_t) it.get_group(1);
        if (r >= N) return;

        const uint32_t t0 = m_chunk * 4u;
        const uint32_t kb = K >> 5;
        float acc = 0.0f;

        if constexpr (TYPE == 14) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            for (uint32_t sb = part; sb < nsb; sb += P) {
                accum_q6k_sb_4tok(sg, lane, blks + sb, sb, X_qs, X_ds, K, kb, t0, acc);
            }
        } else if constexpr (TYPE == 13) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            for (uint32_t sb = part; sb < nsb; sb += P) {
                accum_q5k_sb_4tok(sg, lane, blks + sb, sb, X_qs, X_ds, K, kb, t0, acc);
            }
        } else if constexpr (TYPE == 8) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) r * row_bytes);
            for (uint32_t blk0 = part * 4u; blk0 < kb; blk0 += P * 4u) {
                accum_q80_4blk_4tok(sg, lane, blks, blk0, kb, X_qs, X_ds, K, kb, t0, acc);
            }
        }

        if (lane < 4u) {
            sm_red[part * 4u + lane] = acc;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane < 4u) {
            const uint32_t row_t = t0 + lane;
            if (row_t < M) {
                const float tot = sm_red[0u * 4u + lane] + sm_red[1u * 4u + lane] +
                                  sm_red[2u * 4u + lane] + sm_red[3u * 4u + lane];
                float& dst = Y[(size_t) row_t * y_stride + r];
                dst = accumulate ? (dst + tot) : tot;
            }
        }
    }
};

// =========================================================================
// Kernel 2: Fused Gate + Up + Asymmetric SwiGLU (Q6_K / Q5_K / Q8_0, M = 2..8)
//   Large N >= 4096: 1-SG WG=16 Zero-WG-Barrier; Small/Mid N < 4096: Split-K P=4.
// =========================================================================
template <int TYPE, bool SPLIT_K>
struct Ds4FusedGateUpSwigluVerifyDp4aKernel {
    static constexpr uint32_t P = SPLIT_K ? 4u : 1u;
    const uint8_t* Wg;
    const uint8_t* Wu;
    size_t row_bytes;
    const int8_t* X_qs;
    const sycl::half2* X_ds;
    float* Y;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t y_stride;
    float clamp_val;
    sycl::local_accessor<float, 1> sm_red;  // SPLIT_K: [2 * P * 4], else [1]

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t part = SPLIT_K ? (uint32_t) sg.get_group_linear_id() : 0u;
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t m_chunk = (uint32_t) it.get_group(0);
        const uint32_t r = (uint32_t) it.get_group(1);
        if (r >= N) return;

        const uint32_t t0 = m_chunk * 4u;
        const uint32_t kb = K >> 5;
        float acc_g = 0.0f, acc_u = 0.0f;

        if constexpr (TYPE == 14) {
            const auto* bg = reinterpret_cast<const own::iq_ggml::block_q6_K*>(Wg + (size_t) r * row_bytes);
            const auto* bu = reinterpret_cast<const own::iq_ggml::block_q6_K*>(Wu + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            for (uint32_t sb = part; sb < nsb; sb += P) {
                accum_q6k_sb_4tok(sg, lane, bg + sb, sb, X_qs, X_ds, K, kb, t0, acc_g);
                accum_q6k_sb_4tok(sg, lane, bu + sb, sb, X_qs, X_ds, K, kb, t0, acc_u);
            }
        } else if constexpr (TYPE == 13) {
            const auto* bg = reinterpret_cast<const own::iq_ggml::block_q5_K*>(Wg + (size_t) r * row_bytes);
            const auto* bu = reinterpret_cast<const own::iq_ggml::block_q5_K*>(Wu + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            for (uint32_t sb = part; sb < nsb; sb += P) {
                accum_q5k_sb_4tok(sg, lane, bg + sb, sb, X_qs, X_ds, K, kb, t0, acc_g);
                accum_q5k_sb_4tok(sg, lane, bu + sb, sb, X_qs, X_ds, K, kb, t0, acc_u);
            }
        } else if constexpr (TYPE == 8) {
            const auto* bg = reinterpret_cast<const own::iq_ggml::block_q8_0*>(Wg + (size_t) r * row_bytes);
            const auto* bu = reinterpret_cast<const own::iq_ggml::block_q8_0*>(Wu + (size_t) r * row_bytes);
            for (uint32_t blk0 = part * 4u; blk0 < kb; blk0 += P * 4u) {
                accum_q80_4blk_4tok(sg, lane, bg, blk0, kb, X_qs, X_ds, K, kb, t0, acc_g);
                accum_q80_4blk_4tok(sg, lane, bu, blk0, kb, X_qs, X_ds, K, kb, t0, acc_u);
            }
        }

        if constexpr (SPLIT_K) {
            if (lane < 4u) {
                sm_red[part * 4u + lane] = acc_g;
                sm_red[(P + part) * 4u + lane] = acc_u;
            }
            sycl::group_barrier(it.get_group());
            if (part == 0u && lane < 4u) {
                const uint32_t row_t = t0 + lane;
                if (row_t < M) {
                    float g = sm_red[0u * 4u + lane] + sm_red[1u * 4u + lane] +
                              sm_red[2u * 4u + lane] + sm_red[3u * 4u + lane];
                    float u = sm_red[4u * 4u + lane] + sm_red[5u * 4u + lane] +
                              sm_red[6u * 4u + lane] + sm_red[7u * 4u + lane];
                    if (g > clamp_val) g = clamp_val;
                    if (u > clamp_val) u = clamp_val;
                    if (u < -clamp_val) u = -clamp_val;
                    Y[(size_t) row_t * y_stride + r] = (g / (1.0f + sycl::exp(-g))) * u;
                }
            }
        } else {
            if (lane < 4u) {
                const uint32_t row_t = t0 + lane;
                if (row_t < M) {
                    float g = acc_g;
                    float u = acc_u;
                    if (g > clamp_val) g = clamp_val;
                    if (u > clamp_val) u = clamp_val;
                    if (u < -clamp_val) u = -clamp_val;
                    Y[(size_t) row_t * y_stride + r] = (g / (1.0f + sycl::exp(-g))) * u;
                }
            }
        }
    }
};

// =========================================================================
// Kernel 3: Grouped GEMM (`attn_output_a`, G groups x [N_g, K_g], M = 2..8)
//   X_qs [M_pad, G * K_g], X_ds [M_pad, G * K_g / 32] quantized once upfront.
//   2D M-Split + Split-K (P=4) for full Xe2 occupancy.
// =========================================================================
template <int TYPE>
struct Ds4GroupedVerifyDp4aSplitK4Kernel {
    static constexpr uint32_t P = 4u;
    const uint8_t* W;
    size_t row_bytes;
    const int8_t* X_qs;
    const sycl::half2* X_ds;
    float* Y;
    uint32_t M;
    uint32_t G;
    uint32_t N_g;
    uint32_t K_g;
    uint32_t K_total;   // G * K_g
    uint32_t y_stride;
    sycl::local_accessor<float, 1> sm_red;  // [P * 4]

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t part = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t m_chunk = (uint32_t) it.get_group(0);
        const uint32_t gr = (uint32_t) it.get_group(1);
        const uint32_t g_idx = gr / N_g;
        const uint32_t r = gr - g_idx * N_g;
        if (g_idx >= G || r >= N_g) return;

        const uint32_t t0 = m_chunk * 4u;
        const uint32_t kb_total = K_total >> 5;
        const uint32_t kb_g = K_g >> 5;
        const int8_t* Xg_qs = X_qs + (size_t) g_idx * K_g;
        const sycl::half2* Xg_ds = X_ds + (size_t) g_idx * kb_g;
        float acc = 0.0f;

        if constexpr (TYPE == 14) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q6_K*>(
                W + ((size_t) g_idx * N_g + r) * row_bytes);
            const uint32_t nsb = K_g >> 8;
            for (uint32_t sb = part; sb < nsb; sb += P) {
                accum_q6k_sb_4tok(sg, lane, blks + sb, sb, Xg_qs, Xg_ds, K_total, kb_total, t0, acc);
            }
        } else if constexpr (TYPE == 13) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q5_K*>(
                W + ((size_t) g_idx * N_g + r) * row_bytes);
            const uint32_t nsb = K_g >> 8;
            for (uint32_t sb = part; sb < nsb; sb += P) {
                accum_q5k_sb_4tok(sg, lane, blks + sb, sb, Xg_qs, Xg_ds, K_total, kb_total, t0, acc);
            }
        } else if constexpr (TYPE == 8) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q8_0*>(
                W + ((size_t) g_idx * N_g + r) * row_bytes);
            for (uint32_t blk0 = part * 4u; blk0 < kb_g; blk0 += P * 4u) {
                accum_q80_4blk_4tok(sg, lane, blks, blk0, kb_g, Xg_qs, Xg_ds, K_total, kb_total, t0, acc);
            }
        }

        if (lane < 4u) {
            sm_red[part * 4u + lane] = acc;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane < 4u) {
            const uint32_t row_t = t0 + lane;
            if (row_t < M) {
                const float tot = sm_red[0u * 4u + lane] + sm_red[1u * 4u + lane] +
                                  sm_red[2u * 4u + lane] + sm_red[3u * 4u + lane];
                Y[(size_t) row_t * y_stride + (size_t) g_idx * N_g + r] = tot;
            }
        }
    }
};

// =========================================================================
// Kernel 4: Zero-Quant-Error FP32 1-SG WG=16 Zero-Barrier / 2D M-Split Kernels
//   (Q6_K / Q5_K / Q8_0 Single GEMM & Fused Gate+Up+SwiGLU)
//   0 B SLM, 0 group_barrier, GRF-128, M_tile=4 2D M-Split -> 100% FP32 activation fidelity!
// =========================================================================
template <int TYPE>
struct Ds4VerifyFp32Sg16ZeroBarrierKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t m_chunk = (uint32_t) it.get_group(0);
        const uint32_t r = (uint32_t) it.get_group(1);
        if (r >= N) return;

        const uint32_t t0 = m_chunk * 4u;
        const uint32_t t_cnt = (M > t0) ? ((M - t0 < 4u) ? (M - t0) : 4u) : 0u;
        if (t_cnt == 0u) return;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (TYPE == 14) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const own::iq_ggml::block_q6_K* x = blks + sb;
                const float d = (float) x->d;
                const size_t k0 = (size_t) sb * 256u;
#pragma unroll
                for (int ip = 0; ip < 2; ++ip) {
                    const uint8_t* ql_base = x->ql + (ptrdiff_t) 64 * ip;
                    const uint8_t* qh_base = x->qh + (ptrdiff_t) 32 * ip;
                    const int8_t* sc0 = x->scales + 8 * ip;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int il = (int) lane + 16 * h;
                        const uint8_t ql0 = ql_base[il];
                        const uint8_t ql1 = ql_base[il + 32];
                        const uint8_t qh = qh_base[il];
                        const int8_t* sc = sc0 + h;
                        const float w0 = d * (float) sc[0] * (float) ((int) ((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32);
                        const float w1 = d * (float) sc[2] * (float) ((int) ((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32);
                        const float w2 = d * (float) sc[4] * (float) ((int) ((ql0 >> 4)    | (((qh >> 4) & 3u) << 4)) - 32);
                        const float w3 = d * (float) sc[6] * (float) ((int) ((ql1 >> 4)    | (((qh >> 6) & 3u) << 4)) - 32);
                        const size_t base = k0 + (size_t) (128 * ip + il);
#pragma unroll
                        for (uint32_t dt = 0u; dt < 4u; ++dt) {
                            if (dt < t_cnt) {
                                const float* xc = X + (size_t) (t0 + dt) * x_stride + base;
                                float s = acc[dt];
                                s = sycl::fma(w0, xc[0], s);
                                s = sycl::fma(w1, xc[32], s);
                                s = sycl::fma(w2, xc[64], s);
                                s = sycl::fma(w3, xc[96], s);
                                acc[dt] = s;
                            }
                        }
                    }
                }
            }
        } else if constexpr (TYPE == 13) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            const uint32_t j = lane >> 3;
            const uint32_t l0 = (lane & 7u) * 4u;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const own::iq_ggml::block_q5_K* b = blks + sb;
                const float dall = (float) b->dm[0];
                const float dmin = (float) b->dm[1];
                const size_t k0 = (size_t) sb * 256u;
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t chunk = j * 2u + p;
                    const int is = (int) (chunk * 2u);
                    uint8_t sc0, m0s, sc1, m1s;
                    get_q5k_scale_min(is, b->scales, sc0, m0s);
                    get_q5k_scale_min(is + 1, b->scales, sc1, m1s);
                    const float d0 = dall * (float) sc0, mn0 = dmin * (float) m0s;
                    const float d1 = dall * (float) sc1, mn1 = dmin * (float) m1s;
                    const uint8_t* q = b->qs + chunk * 32u + l0;
                    const uint8_t* hm = b->qh + l0;
                    const uint8_t u0 = (uint8_t) (1u << (chunk * 2u));
                    const uint8_t u1 = (uint8_t) (2u << (chunk * 2u));
                    float wlo[4], whi[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = q[k];
                        const uint8_t hb = hm[k];
                        wlo[k] = d0 * (float) ((qb & 0x0Fu) + ((hb & u0) ? 16u : 0u)) - mn0;
                        whi[k] = d1 * (float) ((qb >> 4)    + ((hb & u1) ? 16u : 0u)) - mn1;
                    }
                    const size_t off_lo = k0 + (size_t) (chunk * 64u + l0);
                    const size_t off_hi = off_lo + 32u;
#pragma unroll
                    for (uint32_t dt = 0u; dt < 4u; ++dt) {
                        if (dt < t_cnt) {
                            const float* xlo = X + (size_t) (t0 + dt) * x_stride + off_lo;
                            const float* xhi = X + (size_t) (t0 + dt) * x_stride + off_hi;
                            float s = acc[dt];
                            s = sycl::fma(wlo[0], xlo[0], s); s = sycl::fma(wlo[1], xlo[1], s);
                            s = sycl::fma(wlo[2], xlo[2], s); s = sycl::fma(wlo[3], xlo[3], s);
                            s = sycl::fma(whi[0], xhi[0], s); s = sycl::fma(whi[1], xhi[1], s);
                            s = sycl::fma(whi[2], xhi[2], s); s = sycl::fma(whi[3], xhi[3], s);
                            acc[dt] = s;
                        }
                    }
                }
            }
        } else if constexpr (TYPE == 12) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q4_K*>(W + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            const uint32_t j = lane >> 3;
            const uint32_t l0 = (lane & 7u) * 4u;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const own::iq_ggml::block_q4_K* b = blks + sb;
                const float dall = (float) b->dm[0];
                const float dmin = (float) b->dm[1];
                const size_t k0 = (size_t) sb * 256u;
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t chunk = j * 2u + p;
                    const int is = (int) (chunk * 2u);
                    uint8_t sc0, m0s, sc1, m1s;
                    get_q5k_scale_min(is, b->scales, sc0, m0s);
                    get_q5k_scale_min(is + 1, b->scales, sc1, m1s);
                    const float d0 = dall * (float) sc0, mn0 = dmin * (float) m0s;
                    const float d1 = dall * (float) sc1, mn1 = dmin * (float) m1s;
                    const uint8_t* q = b->qs + chunk * 32u + l0;
                    float wlo[4], whi[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = q[k];
                        wlo[k] = d0 * (float) (qb & 0x0Fu) - mn0;
                        whi[k] = d1 * (float) (qb >> 4)    - mn1;
                    }
                    const size_t off_lo = k0 + (size_t) (chunk * 64u + l0);
                    const size_t off_hi = off_lo + 32u;
#pragma unroll
                    for (uint32_t dt = 0u; dt < 4u; ++dt) {
                        if (dt < t_cnt) {
                            const float* xlo = X + (size_t) (t0 + dt) * x_stride + off_lo;
                            const float* xhi = X + (size_t) (t0 + dt) * x_stride + off_hi;
                            float s = acc[dt];
                            s = sycl::fma(wlo[0], xlo[0], s); s = sycl::fma(wlo[1], xlo[1], s);
                            s = sycl::fma(wlo[2], xlo[2], s); s = sycl::fma(wlo[3], xlo[3], s);
                            s = sycl::fma(whi[0], xhi[0], s); s = sycl::fma(whi[1], xhi[1], s);
                            s = sycl::fma(whi[2], xhi[2], s); s = sycl::fma(whi[3], xhi[3], s);
                            acc[dt] = s;
                        }
                    }
                }
            }
        } else if constexpr (TYPE == 8) {
            const auto* blks = reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) r * row_bytes);
            const uint32_t nb = K >> 5;
            for (uint32_t bi = 0u; bi < nb; ++bi) {
                const auto* b = blks + bi;
                const float d = (float) b->d;
                const float q0 = d * (float) b->qs[lane];
                const float q1 = d * (float) b->qs[lane + 16u];
                const size_t xoff = (size_t) bi * 32u + lane;
#pragma unroll
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    if (dt < t_cnt) {
                        const float* xc = X + (size_t) (t0 + dt) * x_stride + xoff;
                        acc[dt] = sycl::fma(q1, xc[16], sycl::fma(q0, xc[0], acc[dt]));
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t dt = 0u; dt < 4u; ++dt) {
            if (dt < t_cnt) {
                const float s = sycl::reduce_over_group(sg, acc[dt], sycl::plus<float>());
        if (lane == 0u) {
            float& dst = Y[(size_t) (t0 + dt) * y_stride + r];
            dst = accumulate ? (dst + s) : s;
        }
            }
        }
    }
};

// =========================================================================
// Phase XT-10D Kernel 4b: Zero-Quant-Error FP32 1-SG WG=16 RPerSg=2 Zero-Barrier GEMM
//   Processes 2 consecutive output rows (r0 = 2*gid, r1 = r0+1) per subgroup, halving X cache loads!
//   0 B SLM, 0 group_barrier, GRF-128, M_tile=4 2D M-Split, strict FP32 FMA (0-ULP vs RPerSg=1).
// =========================================================================
template <int TYPE>
struct Ds4VerifyFp32Sg16R2ZeroBarrierKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t m_chunk = (uint32_t) it.get_group(0);
        const uint32_t r0 = (uint32_t) it.get_group(1) * 2u;
        if (r0 >= N) return;
        const uint32_t r1 = r0 + 1u;
        const bool has_r1 = (r1 < N);

        const uint32_t t0 = m_chunk * 4u;
        const uint32_t t_cnt = (M > t0) ? ((M - t0 < 4u) ? (M - t0) : 4u) : 0u;
        if (t_cnt == 0u) return;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (TYPE == 14) {
            const auto* blks0 = reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) r0 * row_bytes);
            const auto* blks1 = reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) (has_r1 ? r1 : r0) * row_bytes);
            const uint32_t nsb = K >> 8;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const own::iq_ggml::block_q6_K* b0 = blks0 + sb;
                const own::iq_ggml::block_q6_K* b1 = blks1 + sb;
                const float d0 = (float) b0->d;
                const float d1 = (float) b1->d;
                const size_t k0 = (size_t) sb * 256u;
#pragma unroll
                for (int ip = 0; ip < 2; ++ip) {
                    const uint8_t* ql0_base = b0->ql + (ptrdiff_t) 64 * ip;
                    const uint8_t* qh0_base = b0->qh + (ptrdiff_t) 32 * ip;
                    const int8_t*  sc0_base = b0->scales + 8 * ip;
                    const uint8_t* ql1_base = b1->ql + (ptrdiff_t) 64 * ip;
                    const uint8_t* qh1_base = b1->qh + (ptrdiff_t) 32 * ip;
                    const int8_t*  sc1_base = b1->scales + 8 * ip;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int il = (int) lane + 16 * h;
                        const size_t base = k0 + (size_t) (128 * ip + il);

                        const uint8_t a_ql0 = ql0_base[il];
                        const uint8_t a_ql1 = ql0_base[il + 32];
                        const uint8_t a_qh  = qh0_base[il];
                        const int8_t* a_sc  = sc0_base + h;
                        const float aw0 = d0 * (float) a_sc[0] * (float) ((int) ((a_ql0 & 0x0Fu) | (((a_qh >> 0) & 3u) << 4)) - 32);
                        const float aw1 = d0 * (float) a_sc[2] * (float) ((int) ((a_ql1 & 0x0Fu) | (((a_qh >> 2) & 3u) << 4)) - 32);
                        const float aw2 = d0 * (float) a_sc[4] * (float) ((int) ((a_ql0 >> 4)    | (((a_qh >> 4) & 3u) << 4)) - 32);
                        const float aw3 = d0 * (float) a_sc[6] * (float) ((int) ((a_ql1 >> 4)    | (((a_qh >> 6) & 3u) << 4)) - 32);

                        const uint8_t c_ql0 = ql1_base[il];
                        const uint8_t c_ql1 = ql1_base[il + 32];
                        const uint8_t c_qh  = qh1_base[il];
                        const int8_t* c_sc  = sc1_base + h;
                        const float cw0 = d1 * (float) c_sc[0] * (float) ((int) ((c_ql0 & 0x0Fu) | (((c_qh >> 0) & 3u) << 4)) - 32);
                        const float cw1 = d1 * (float) c_sc[2] * (float) ((int) ((c_ql1 & 0x0Fu) | (((c_qh >> 2) & 3u) << 4)) - 32);
                        const float cw2 = d1 * (float) c_sc[4] * (float) ((int) ((c_ql0 >> 4)    | (((c_qh >> 4) & 3u) << 4)) - 32);
                        const float cw3 = d1 * (float) c_sc[6] * (float) ((int) ((c_ql1 >> 4)    | (((c_qh >> 6) & 3u) << 4)) - 32);

#pragma unroll
                        for (uint32_t dt = 0u; dt < 4u; ++dt) {
                            if (dt < t_cnt) {
                                const float* xc = X + (size_t) (t0 + dt) * x_stride + base;
                                const float x0 = xc[0];
                                const float x1 = xc[32];
                                const float x2 = xc[64];
                                const float x3 = xc[96];
                                acc0[dt] = sycl::fma(aw3, x3, sycl::fma(aw2, x2, sycl::fma(aw1, x1, sycl::fma(aw0, x0, acc0[dt]))));
                                acc1[dt] = sycl::fma(cw3, x3, sycl::fma(cw2, x2, sycl::fma(cw1, x1, sycl::fma(cw0, x0, acc1[dt]))));
                            }
                        }
                    }
                }
            }
        } else if constexpr (TYPE == 13) {
            const auto* blks0 = reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + (size_t) r0 * row_bytes);
            const auto* blks1 = reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + (size_t) (has_r1 ? r1 : r0) * row_bytes);
            const uint32_t nsb = K >> 8;
            const uint32_t j = lane >> 3;
            const uint32_t l0 = (lane & 7u) * 4u;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const own::iq_ggml::block_q5_K* b0 = blks0 + sb;
                const own::iq_ggml::block_q5_K* b1 = blks1 + sb;
                const float dall0 = (float) b0->dm[0], dmin0 = (float) b0->dm[1];
                const float dall1 = (float) b1->dm[0], dmin1 = (float) b1->dm[1];
                const size_t k0 = (size_t) sb * 256u;
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t chunk = j * 2u + p;
                    const int is = (int) (chunk * 2u);
                    const uint8_t u0 = (uint8_t) (1u << (chunk * 2u));
                    const uint8_t u1 = (uint8_t) (2u << (chunk * 2u));
                    const size_t off_lo = k0 + (size_t) (chunk * 64u + l0);
                    const size_t off_hi = off_lo + 32u;

                    // Dequant row 0
                    uint8_t sc0a, m0a, sc1a, m1a;
                    get_q5k_scale_min(is, b0->scales, sc0a, m0a);
                    get_q5k_scale_min(is + 1, b0->scales, sc1a, m1a);
                    const float d0a = dall0 * (float) sc0a, mn0a = dmin0 * (float) m0a;
                    const float d1a = dall0 * (float) sc1a, mn1a = dmin0 * (float) m1a;
                    const uint8_t* qa = b0->qs + chunk * 32u + l0;
                    const uint8_t* hma = b0->qh + l0;
                    float wlo0[4], whi0[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = qa[k], hb = hma[k];
                        wlo0[k] = d0a * (float) ((qb & 0x0Fu) + ((hb & u0) ? 16u : 0u)) - mn0a;
                        whi0[k] = d1a * (float) ((qb >> 4)    + ((hb & u1) ? 16u : 0u)) - mn1a;
                    }

                    // Dequant row 1
                    uint8_t sc0b, m0b, sc1b, m1b;
                    get_q5k_scale_min(is, b1->scales, sc0b, m0b);
                    get_q5k_scale_min(is + 1, b1->scales, sc1b, m1b);
                    const float d0b = dall1 * (float) sc0b, mn0b = dmin1 * (float) m0b;
                    const float d1b = dall1 * (float) sc1b, mn1b = dmin1 * (float) m1b;
                    const uint8_t* qb_p = b1->qs + chunk * 32u + l0;
                    const uint8_t* hmb  = b1->qh + l0;
                    float wlo1[4], whi1[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = qb_p[k], hb = hmb[k];
                        wlo1[k] = d0b * (float) ((qb & 0x0Fu) + ((hb & u0) ? 16u : 0u)) - mn0b;
                        whi1[k] = d1b * (float) ((qb >> 4)    + ((hb & u1) ? 16u : 0u)) - mn1b;
                    }

#pragma unroll
                    for (uint32_t dt = 0u; dt < 4u; ++dt) {
                        if (dt < t_cnt) {
                            const float* xlo = X + (size_t) (t0 + dt) * x_stride + off_lo;
                            const float* xhi = X + (size_t) (t0 + dt) * x_stride + off_hi;
                            const float xl0 = xlo[0], xl1 = xlo[1], xl2 = xlo[2], xl3 = xlo[3];
                            const float xh0 = xhi[0], xh1 = xhi[1], xh2 = xhi[2], xh3 = xhi[3];
                            float s0 = acc0[dt];
                            s0 = sycl::fma(wlo0[0], xl0, s0); s0 = sycl::fma(wlo0[1], xl1, s0);
                            s0 = sycl::fma(wlo0[2], xl2, s0); s0 = sycl::fma(wlo0[3], xl3, s0);
                            s0 = sycl::fma(whi0[0], xh0, s0); s0 = sycl::fma(whi0[1], xh1, s0);
                            s0 = sycl::fma(whi0[2], xh2, s0); s0 = sycl::fma(whi0[3], xh3, s0);
                            acc0[dt] = s0;
                            float s1 = acc1[dt];
                            s1 = sycl::fma(wlo1[0], xl0, s1); s1 = sycl::fma(wlo1[1], xl1, s1);
                            s1 = sycl::fma(wlo1[2], xl2, s1); s1 = sycl::fma(wlo1[3], xl3, s1);
                            s1 = sycl::fma(whi1[0], xh0, s1); s1 = sycl::fma(whi1[1], xh1, s1);
                            s1 = sycl::fma(whi1[2], xh2, s1); s1 = sycl::fma(whi1[3], xh3, s1);
                            acc1[dt] = s1;
                        }
                    }
                }
            }
        } else if constexpr (TYPE == 12) {
            const auto* blks0 = reinterpret_cast<const own::iq_ggml::block_q4_K*>(W + (size_t) r0 * row_bytes);
            const auto* blks1 = reinterpret_cast<const own::iq_ggml::block_q4_K*>(W + (size_t) (has_r1 ? r1 : r0) * row_bytes);
            const uint32_t nsb = K >> 8;
            const uint32_t j = lane >> 3;
            const uint32_t l0 = (lane & 7u) * 4u;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const own::iq_ggml::block_q4_K* b0 = blks0 + sb;
                const own::iq_ggml::block_q4_K* b1 = blks1 + sb;
                const float dall0 = (float) b0->dm[0], dmin0 = (float) b0->dm[1];
                const float dall1 = (float) b1->dm[0], dmin1 = (float) b1->dm[1];
                const size_t k0 = (size_t) sb * 256u;
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t chunk = j * 2u + p;
                    const int is = (int) (chunk * 2u);
                    const size_t off_lo = k0 + (size_t) (chunk * 64u + l0);
                    const size_t off_hi = off_lo + 32u;

                    uint8_t sc0a, m0a, sc1a, m1a;
                    get_q5k_scale_min(is, b0->scales, sc0a, m0a);
                    get_q5k_scale_min(is + 1, b0->scales, sc1a, m1a);
                    const float d0a = dall0 * (float) sc0a, mn0a = dmin0 * (float) m0a;
                    const float d1a = dall0 * (float) sc1a, mn1a = dmin0 * (float) m1a;
                    const uint8_t* qa = b0->qs + chunk * 32u + l0;
                    float wlo0[4], whi0[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = qa[k];
                        wlo0[k] = d0a * (float) (qb & 0x0Fu) - mn0a;
                        whi0[k] = d1a * (float) (qb >> 4)    - mn1a;
                    }

                    uint8_t sc0b, m0b, sc1b, m1b;
                    get_q5k_scale_min(is, b1->scales, sc0b, m0b);
                    get_q5k_scale_min(is + 1, b1->scales, sc1b, m1b);
                    const float d0b = dall1 * (float) sc0b, mn0b = dmin1 * (float) m0b;
                    const float d1b = dall1 * (float) sc1b, mn1b = dmin1 * (float) m1b;
                    const uint8_t* qb_p = b1->qs + chunk * 32u + l0;
                    float wlo1[4], whi1[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = qb_p[k];
                        wlo1[k] = d0b * (float) (qb & 0x0Fu) - mn0b;
                        whi1[k] = d1b * (float) (qb >> 4)    - mn1b;
                    }

#pragma unroll
                    for (uint32_t dt = 0u; dt < 4u; ++dt) {
                        if (dt < t_cnt) {
                            const float* xlo = X + (size_t) (t0 + dt) * x_stride + off_lo;
                            const float* xhi = X + (size_t) (t0 + dt) * x_stride + off_hi;
                            const float xl0 = xlo[0], xl1 = xlo[1], xl2 = xlo[2], xl3 = xlo[3];
                            const float xh0 = xhi[0], xh1 = xhi[1], xh2 = xhi[2], xh3 = xhi[3];
                            float s0 = acc0[dt];
                            s0 = sycl::fma(wlo0[0], xl0, s0); s0 = sycl::fma(wlo0[1], xl1, s0);
                            s0 = sycl::fma(wlo0[2], xl2, s0); s0 = sycl::fma(wlo0[3], xl3, s0);
                            s0 = sycl::fma(whi0[0], xh0, s0); s0 = sycl::fma(whi0[1], xh1, s0);
                            s0 = sycl::fma(whi0[2], xh2, s0); s0 = sycl::fma(whi0[3], xh3, s0);
                            acc0[dt] = s0;
                            float s1 = acc1[dt];
                            s1 = sycl::fma(wlo1[0], xl0, s1); s1 = sycl::fma(wlo1[1], xl1, s1);
                            s1 = sycl::fma(wlo1[2], xl2, s1); s1 = sycl::fma(wlo1[3], xl3, s1);
                            s1 = sycl::fma(whi1[0], xh0, s1); s1 = sycl::fma(whi1[1], xh1, s1);
                            s1 = sycl::fma(whi1[2], xh2, s1); s1 = sycl::fma(whi1[3], xh3, s1);
                            acc1[dt] = s1;
                        }
                    }
                }
            }
        } else if constexpr (TYPE == 8) {
            const auto* blks0 = reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) r0 * row_bytes);
            const auto* blks1 = reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) (has_r1 ? r1 : r0) * row_bytes);
            const uint32_t nb = K >> 5;
            for (uint32_t bi = 0u; bi < nb; ++bi) {
                const auto* b0 = blks0 + bi;
                const auto* b1 = blks1 + bi;
                const float d0 = (float) b0->d;
                const float d1 = (float) b1->d;
                const float a0 = d0 * (float) b0->qs[lane];
                const float a1 = d0 * (float) b0->qs[lane + 16u];
                const float c0 = d1 * (float) b1->qs[lane];
                const float c1 = d1 * (float) b1->qs[lane + 16u];
                const size_t xoff = (size_t) bi * 32u + lane;
#pragma unroll
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    if (dt < t_cnt) {
                        const float* xc = X + (size_t) (t0 + dt) * x_stride + xoff;
                        const float x0 = xc[0];
                        const float x1 = xc[16];
                        acc0[dt] = sycl::fma(a1, x1, sycl::fma(a0, x0, acc0[dt]));
                        acc1[dt] = sycl::fma(c1, x1, sycl::fma(c0, x0, acc1[dt]));
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t dt = 0u; dt < 4u; ++dt) {
            if (dt < t_cnt) {
                const float s0 = sycl::reduce_over_group(sg, acc0[dt], sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, acc1[dt], sycl::plus<float>());
                if (lane == 0u) {
                    float& dst0 = Y[(size_t) (t0 + dt) * y_stride + r0];
                    dst0 = accumulate ? (dst0 + s0) : s0;
                    if (has_r1) {
                        float& dst1 = Y[(size_t) (t0 + dt) * y_stride + r1];
                        dst1 = accumulate ? (dst1 + s1) : s1;
                    }
                }
            }
        }
    }
};

// =========================================================================
// Phase XT-10D Kernel 5: Zero-Quant-Error FP32 1-SG WG=16 Fused Gate + Up + Asymmetric SwiGLU
//   Covers Q6_K(14), Q5_K(13), Q8_0(8), M = 2..8 (eliminates T=7..8 3-kernel fallback!).
//   0 B SLM, 0 group_barrier, GRF-128, shares X loads between Gate and Up, exact P0-4 SwiGLU.
// =========================================================================
template <int TYPE>
struct Ds4FusedGateUpSwigluFp32Sg16ZeroBarrierKernel {
    const uint8_t* Wg;
    const uint8_t* Wu;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    float clamp_val;

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t m_chunk = (uint32_t) it.get_group(0);
        const uint32_t r = (uint32_t) it.get_group(1);
        if (r >= N) return;

        const uint32_t t0 = m_chunk * 4u;
        const uint32_t t_cnt = (M > t0) ? ((M - t0 < 4u) ? (M - t0) : 4u) : 0u;
        if (t_cnt == 0u) return;

        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (TYPE == 14) {
            const auto* blks_g = reinterpret_cast<const own::iq_ggml::block_q6_K*>(Wg + (size_t) r * row_bytes);
            const auto* blks_u = reinterpret_cast<const own::iq_ggml::block_q6_K*>(Wu + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const own::iq_ggml::block_q6_K* bg = blks_g + sb;
                const own::iq_ggml::block_q6_K* bu = blks_u + sb;
                const float dg = (float) bg->d;
                const float du = (float) bu->d;
                const size_t k0 = (size_t) sb * 256u;
#pragma unroll
                for (int ip = 0; ip < 2; ++ip) {
                    const uint8_t* qlg_base = bg->ql + (ptrdiff_t) 64 * ip;
                    const uint8_t* qhg_base = bg->qh + (ptrdiff_t) 32 * ip;
                    const int8_t*  scg_base = bg->scales + 8 * ip;
                    const uint8_t* qlu_base = bu->ql + (ptrdiff_t) 64 * ip;
                    const uint8_t* qhu_base = bu->qh + (ptrdiff_t) 32 * ip;
                    const int8_t*  scu_base = bu->scales + 8 * ip;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int il = (int) lane + 16 * h;
                        const size_t base = k0 + (size_t) (128 * ip + il);

                        const uint8_t gql0 = qlg_base[il], gql1 = qlg_base[il + 32], gqh = qhg_base[il];
                        const int8_t* gsc = scg_base + h;
                        const float gw0 = dg * (float) gsc[0] * (float) ((int) ((gql0 & 0x0Fu) | (((gqh >> 0) & 3u) << 4)) - 32);
                        const float gw1 = dg * (float) gsc[2] * (float) ((int) ((gql1 & 0x0Fu) | (((gqh >> 2) & 3u) << 4)) - 32);
                        const float gw2 = dg * (float) gsc[4] * (float) ((int) ((gql0 >> 4)    | (((gqh >> 4) & 3u) << 4)) - 32);
                        const float gw3 = dg * (float) gsc[6] * (float) ((int) ((gql1 >> 4)    | (((gqh >> 6) & 3u) << 4)) - 32);

                        const uint8_t uql0 = qlu_base[il], uql1 = qlu_base[il + 32], uqh = qhu_base[il];
                        const int8_t* usc = scu_base + h;
                        const float uw0 = du * (float) usc[0] * (float) ((int) ((uql0 & 0x0Fu) | (((uqh >> 0) & 3u) << 4)) - 32);
                        const float uw1 = du * (float) usc[2] * (float) ((int) ((uql1 & 0x0Fu) | (((uqh >> 2) & 3u) << 4)) - 32);
                        const float uw2 = du * (float) usc[4] * (float) ((int) ((uql0 >> 4)    | (((uqh >> 4) & 3u) << 4)) - 32);
                        const float uw3 = du * (float) usc[6] * (float) ((int) ((uql1 >> 4)    | (((uqh >> 6) & 3u) << 4)) - 32);

#pragma unroll
                        for (uint32_t dt = 0u; dt < 4u; ++dt) {
                            if (dt < t_cnt) {
                                const float* xc = X + (size_t) (t0 + dt) * x_stride + base;
                                const float x0 = xc[0], x1 = xc[32], x2 = xc[64], x3 = xc[96];
                                acc_g[dt] = sycl::fma(gw3, x3, sycl::fma(gw2, x2, sycl::fma(gw1, x1, sycl::fma(gw0, x0, acc_g[dt]))));
                                acc_u[dt] = sycl::fma(uw3, x3, sycl::fma(uw2, x2, sycl::fma(uw1, x1, sycl::fma(uw0, x0, acc_u[dt]))));
                            }
                        }
                    }
                }
            }
        } else if constexpr (TYPE == 13) {
            const auto* blks_g = reinterpret_cast<const own::iq_ggml::block_q5_K*>(Wg + (size_t) r * row_bytes);
            const auto* blks_u = reinterpret_cast<const own::iq_ggml::block_q5_K*>(Wu + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            const uint32_t j = lane >> 3;
            const uint32_t l0 = (lane & 7u) * 4u;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const own::iq_ggml::block_q5_K* bg = blks_g + sb;
                const own::iq_ggml::block_q5_K* bu = blks_u + sb;
                const float dall_g = (float) bg->dm[0], dmin_g = (float) bg->dm[1];
                const float dall_u = (float) bu->dm[0], dmin_u = (float) bu->dm[1];
                const size_t k0 = (size_t) sb * 256u;
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t chunk = j * 2u + p;
                    const int is = (int) (chunk * 2u);
                    const uint8_t u0 = (uint8_t) (1u << (chunk * 2u));
                    const uint8_t u1 = (uint8_t) (2u << (chunk * 2u));
                    const size_t off_lo = k0 + (size_t) (chunk * 64u + l0);
                    const size_t off_hi = off_lo + 32u;

                    uint8_t sc0g, m0g, sc1g, m1g;
                    get_q5k_scale_min(is, bg->scales, sc0g, m0g);
                    get_q5k_scale_min(is + 1, bg->scales, sc1g, m1g);
                    const float d0g = dall_g * (float) sc0g, mn0g = dmin_g * (float) m0g;
                    const float d1g = dall_g * (float) sc1g, mn1g = dmin_g * (float) m1g;
                    const uint8_t* qg = bg->qs + chunk * 32u + l0;
                    const uint8_t* hmg = bg->qh + l0;
                    float wlo_g[4], whi_g[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = qg[k], hb = hmg[k];
                        wlo_g[k] = d0g * (float) ((qb & 0x0Fu) + ((hb & u0) ? 16u : 0u)) - mn0g;
                        whi_g[k] = d1g * (float) ((qb >> 4)    + ((hb & u1) ? 16u : 0u)) - mn1g;
                    }

                    uint8_t sc0u, m0u, sc1u, m1u;
                    get_q5k_scale_min(is, bu->scales, sc0u, m0u);
                    get_q5k_scale_min(is + 1, bu->scales, sc1u, m1u);
                    const float d0u = dall_u * (float) sc0u, mn0u = dmin_u * (float) m0u;
                    const float d1u = dall_u * (float) sc1u, mn1u = dmin_u * (float) m1u;
                    const uint8_t* qu = bu->qs + chunk * 32u + l0;
                    const uint8_t* hmu = bu->qh + l0;
                    float wlo_u[4], whi_u[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = qu[k], hb = hmu[k];
                        wlo_u[k] = d0u * (float) ((qb & 0x0Fu) + ((hb & u0) ? 16u : 0u)) - mn0u;
                        whi_u[k] = d1u * (float) ((qb >> 4)    + ((hb & u1) ? 16u : 0u)) - mn1u;
                    }

#pragma unroll
                    for (uint32_t dt = 0u; dt < 4u; ++dt) {
                        if (dt < t_cnt) {
                            const float* xlo = X + (size_t) (t0 + dt) * x_stride + off_lo;
                            const float* xhi = X + (size_t) (t0 + dt) * x_stride + off_hi;
                            const float xl0 = xlo[0], xl1 = xlo[1], xl2 = xlo[2], xl3 = xlo[3];
                            const float xh0 = xhi[0], xh1 = xhi[1], xh2 = xhi[2], xh3 = xhi[3];
                            float sg_a = acc_g[dt];
                            sg_a = sycl::fma(wlo_g[0], xl0, sg_a); sg_a = sycl::fma(wlo_g[1], xl1, sg_a);
                            sg_a = sycl::fma(wlo_g[2], xl2, sg_a); sg_a = sycl::fma(wlo_g[3], xl3, sg_a);
                            sg_a = sycl::fma(whi_g[0], xh0, sg_a); sg_a = sycl::fma(whi_g[1], xh1, sg_a);
                            sg_a = sycl::fma(whi_g[2], xh2, sg_a); sg_a = sycl::fma(whi_g[3], xh3, sg_a);
                            acc_g[dt] = sg_a;
                            float su_a = acc_u[dt];
                            su_a = sycl::fma(wlo_u[0], xl0, su_a); su_a = sycl::fma(wlo_u[1], xl1, su_a);
                            su_a = sycl::fma(wlo_u[2], xl2, su_a); su_a = sycl::fma(wlo_u[3], xl3, su_a);
                            su_a = sycl::fma(whi_u[0], xh0, su_a); su_a = sycl::fma(whi_u[1], xh1, su_a);
                            su_a = sycl::fma(whi_u[2], xh2, su_a); su_a = sycl::fma(whi_u[3], xh3, su_a);
                            acc_u[dt] = su_a;
                        }
                    }
                }
            }
        } else if constexpr (TYPE == 12) {
            const auto* blks_g = reinterpret_cast<const own::iq_ggml::block_q4_K*>(Wg + (size_t) r * row_bytes);
            const auto* blks_u = reinterpret_cast<const own::iq_ggml::block_q4_K*>(Wu + (size_t) r * row_bytes);
            const uint32_t nsb = K >> 8;
            const uint32_t j = lane >> 3;
            const uint32_t l0 = (lane & 7u) * 4u;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const own::iq_ggml::block_q4_K* bg = blks_g + sb;
                const own::iq_ggml::block_q4_K* bu = blks_u + sb;
                const float dall_g = (float) bg->dm[0], dmin_g = (float) bg->dm[1];
                const float dall_u = (float) bu->dm[0], dmin_u = (float) bu->dm[1];
                const size_t k0 = (size_t) sb * 256u;
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t chunk = j * 2u + p;
                    const int is = (int) (chunk * 2u);
                    const size_t off_lo = k0 + (size_t) (chunk * 64u + l0);
                    const size_t off_hi = off_lo + 32u;

                    uint8_t sc0g, m0g, sc1g, m1g;
                    get_q5k_scale_min(is, bg->scales, sc0g, m0g);
                    get_q5k_scale_min(is + 1, bg->scales, sc1g, m1g);
                    const float d0g = dall_g * (float) sc0g, mn0g = dmin_g * (float) m0g;
                    const float d1g = dall_g * (float) sc1g, mn1g = dmin_g * (float) m1g;
                    const uint8_t* qg = bg->qs + chunk * 32u + l0;
                    float wlo_g[4], whi_g[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = qg[k];
                        wlo_g[k] = d0g * (float) (qb & 0x0Fu) - mn0g;
                        whi_g[k] = d1g * (float) (qb >> 4)    - mn1g;
                    }

                    uint8_t sc0u, m0u, sc1u, m1u;
                    get_q5k_scale_min(is, bu->scales, sc0u, m0u);
                    get_q5k_scale_min(is + 1, bu->scales, sc1u, m1u);
                    const float d0u = dall_u * (float) sc0u, mn0u = dmin_u * (float) m0u;
                    const float d1u = dall_u * (float) sc1u, mn1u = dmin_u * (float) m1u;
                    const uint8_t* qu = bu->qs + chunk * 32u + l0;
                    float wlo_u[4], whi_u[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = qu[k];
                        wlo_u[k] = d0u * (float) (qb & 0x0Fu) - mn0u;
                        whi_u[k] = d1u * (float) (qb >> 4)    - mn1u;
                    }

#pragma unroll
                    for (uint32_t dt = 0u; dt < 4u; ++dt) {
                        if (dt < t_cnt) {
                            const float* xlo = X + (size_t) (t0 + dt) * x_stride + off_lo;
                            const float* xhi = X + (size_t) (t0 + dt) * x_stride + off_hi;
                            const float xl0 = xlo[0], xl1 = xlo[1], xl2 = xlo[2], xl3 = xlo[3];
                            const float xh0 = xhi[0], xh1 = xhi[1], xh2 = xhi[2], xh3 = xhi[3];
                            float sg_a = acc_g[dt];
                            sg_a = sycl::fma(wlo_g[0], xl0, sg_a); sg_a = sycl::fma(wlo_g[1], xl1, sg_a);
                            sg_a = sycl::fma(wlo_g[2], xl2, sg_a); sg_a = sycl::fma(wlo_g[3], xl3, sg_a);
                            sg_a = sycl::fma(whi_g[0], xh0, sg_a); sg_a = sycl::fma(whi_g[1], xh1, sg_a);
                            sg_a = sycl::fma(whi_g[2], xh2, sg_a); sg_a = sycl::fma(whi_g[3], xh3, sg_a);
                            acc_g[dt] = sg_a;
                            float su_a = acc_u[dt];
                            su_a = sycl::fma(wlo_u[0], xl0, su_a); su_a = sycl::fma(wlo_u[1], xl1, su_a);
                            su_a = sycl::fma(wlo_u[2], xl2, su_a); su_a = sycl::fma(wlo_u[3], xl3, su_a);
                            su_a = sycl::fma(whi_u[0], xh0, su_a); su_a = sycl::fma(whi_u[1], xh1, su_a);
                            su_a = sycl::fma(whi_u[2], xh2, su_a); su_a = sycl::fma(whi_u[3], xh3, su_a);
                            acc_u[dt] = su_a;
                        }
                    }
                }
            }
        } else if constexpr (TYPE == 8) {
            const auto* blks_g = reinterpret_cast<const own::iq_ggml::block_q8_0*>(Wg + (size_t) r * row_bytes);
            const auto* blks_u = reinterpret_cast<const own::iq_ggml::block_q8_0*>(Wu + (size_t) r * row_bytes);
            const uint32_t nb = K >> 5;
            for (uint32_t bi = 0u; bi < nb; ++bi) {
                const auto* bg = blks_g + bi;
                const auto* bu = blks_u + bi;
                const float dg = (float) bg->d;
                const float du = (float) bu->d;
                const float g0 = dg * (float) bg->qs[lane];
                const float g1 = dg * (float) bg->qs[lane + 16u];
                const float u0 = du * (float) bu->qs[lane];
                const float u1 = du * (float) bu->qs[lane + 16u];
                const size_t xoff = (size_t) bi * 32u + lane;
#pragma unroll
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    if (dt < t_cnt) {
                        const float* xc = X + (size_t) (t0 + dt) * x_stride + xoff;
                        const float x0 = xc[0], x1 = xc[16];
                        acc_g[dt] = sycl::fma(g1, x1, sycl::fma(g0, x0, acc_g[dt]));
                        acc_u[dt] = sycl::fma(u1, x1, sycl::fma(u0, x0, acc_u[dt]));
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t dt = 0u; dt < 4u; ++dt) {
            if (dt < t_cnt) {
                float gv = sycl::reduce_over_group(sg, acc_g[dt], sycl::plus<float>());
                float uv = sycl::reduce_over_group(sg, acc_u[dt], sycl::plus<float>());
                if (lane == 0u) {
                    if (gv > clamp_val) gv = clamp_val;
                    if (uv > clamp_val) uv = clamp_val;
                    if (uv < -clamp_val) uv = -clamp_val;
                    const float silu_g = gv / (1.0f + sycl::exp(-gv));
                    Y[(size_t) (t0 + dt) * y_stride + r] = silu_g * uv;
                }
            }
        }
    }
};

inline void quantize_f32_to_q81_soa(sycl::queue& q, const float* X, int8_t* dst_qs, sycl::half2* dst_ds,
                                    uint32_t M, uint32_t M_pad, uint32_t K, uint32_t x_stride) {
    const uint32_t nb_per_tok = K >> 5;
    const size_t total_blks = (size_t) M_pad * nb_per_tok;
    const size_t wg = 128u;  // 8 subgroups = 8 blocks per WG
    const size_t gs = ((total_blks * 16u + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       Ds4QuantizeF32ToQ81SoaKernel{X, dst_qs, dst_ds, M, M_pad, K, x_stride, nb_per_tok});
    });
}

template <int TYPE>
inline bool submit_verify_dp4a(sycl::queue& q, const uint8_t* W, size_t row_bytes,
                               const int8_t* X_qs, const sycl::half2* X_ds, float* Y,
                               uint32_t M, uint32_t N, uint32_t K, uint32_t y_stride, bool accumulate) {
    const uint32_t m_chunks = (M + 3u) >> 2;
    const uint32_t n_blocks = (TYPE == 8) ? (K >> 7) : (K >> 8);
    // Large N >= 4096 (or tiny K with < 4 blocks): 1-SG WG=16 Zero-WG-Barrier (0 B SLM)
    if (N >= 4096u || n_blocks < 4u) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * 16u}, {1u, 16u}),
                           Ds4VerifyDp4aSg16ZeroBarrierKernel<TYPE>{
                               W, row_bytes, X_qs, X_ds, Y, M, N, K, y_stride, accumulate ? 1 : 0});
        });
    } else {
        using Kn = Ds4VerifyDp4aSplitK4Kernel<TYPE>;
        const size_t wg = 16u * Kn::P;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red(sycl::range<1>(Kn::P * 4u), h);
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * wg}, {1u, wg}),
                           Kn{W, row_bytes, X_qs, X_ds, Y, M, N, K, y_stride, accumulate ? 1 : 0, sm_red});
        });
    }
    return true;
}

template <int TYPE>
inline bool submit_fused_gu_dp4a(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, size_t row_bytes,
                                 const int8_t* X_qs, const sycl::half2* X_ds, float* Y,
                                 uint32_t M, uint32_t N, uint32_t K, uint32_t y_stride, float clamp_val) {
    const uint32_t m_chunks = (M + 3u) >> 2;
    const uint32_t n_blocks = (TYPE == 8) ? (K >> 7) : (K >> 8);
    if (N >= 4096u || n_blocks < 4u) {
        using Kn = Ds4FusedGateUpSwigluVerifyDp4aKernel<TYPE, false>;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_dummy(sycl::range<1>(1u), h);
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * 16u}, {1u, 16u}),
                           Kn{Wg, Wu, row_bytes, X_qs, X_ds, Y, M, N, K, y_stride, clamp_val, sm_dummy});
        });
    } else {
        using Kn = Ds4FusedGateUpSwigluVerifyDp4aKernel<TYPE, true>;
        const size_t wg = 16u * Kn::P;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red(sycl::range<1>(2u * Kn::P * 4u), h);
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * wg}, {1u, wg}),
                           Kn{Wg, Wu, row_bytes, X_qs, X_ds, Y, M, N, K, y_stride, clamp_val, sm_red});
        });
    }
    return true;
}

template <int TYPE>
inline bool submit_grouped_dp4a(sycl::queue& q, const uint8_t* W, size_t row_bytes,
                                const int8_t* X_qs, const sycl::half2* X_ds, float* Y,
                                uint32_t M, uint32_t G, uint32_t N_g, uint32_t K_g, uint32_t y_stride) {
    using Kn = Ds4GroupedVerifyDp4aSplitK4Kernel<TYPE>;
    const uint32_t m_chunks = (M + 3u) >> 2;
    const size_t wg = 16u * Kn::P;
    const size_t total_gr = (size_t) G * N_g;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_red(sycl::range<1>(Kn::P * 4u), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, total_gr * wg}, {1u, wg}),
                       Kn{W, row_bytes, X_qs, X_ds, Y, M, G, N_g, K_g, G * K_g, y_stride, sm_red});
    });
    return true;
}

}  // namespace detail_dp4a

inline bool ds4_verify_dp4a_type_supported(int32_t ggml_type, uint32_t K) noexcept {
    if (ggml_type == 14 || ggml_type == 13) return (K >= 256u) && ((K % 256u) == 0u);
    if (ggml_type == 8) return (K >= 32u) && ((K % 32u) == 0u);
    return false;
}

inline bool ds4_verify_fp32_type_supported(int32_t ggml_type, uint32_t K) noexcept {
    if (ggml_type == 14 || ggml_type == 13 || ggml_type == 12) return (K >= 256u) && ((K % 256u) == 0u);
    if (ggml_type == 8) return (K >= 32u) && ((K % 32u) == 0u);
    return false;
}

/// Public launcher: Zero-W-SLM Q8_1 SoA INT8 dp4a Verify GEMM for M in [2..8].
inline bool launch_ds4_verify_dp4a_gemm(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                        const float* X, float* Y, uint32_t M, uint32_t N, uint32_t K,
                                        uint32_t x_stride, uint32_t y_stride, bool accumulate,
                                        int8_t* scratch_qs, sycl::half2* scratch_ds) {
#if ARCHI_DEVICE_NOT_INTEL
    (void) q; (void) W; (void) row_bytes; (void) ggml_type; (void) X; (void) Y;
    (void) M; (void) N; (void) K; (void) x_stride; (void) y_stride; (void) accumulate;
    (void) scratch_qs; (void) scratch_ds;
    return false;
#else
    if (M < 2u || M > 8u || N == 0u || !scratch_qs || !scratch_ds) return false;
    if (!ds4_verify_dp4a_type_supported(ggml_type, K)) return false;
    const uint32_t M_pad = (M + 3u) & ~3u;
    detail_dp4a::quantize_f32_to_q81_soa(q, X, scratch_qs, scratch_ds, M, M_pad, K, x_stride);
    switch (ggml_type) {
        case 14: return detail_dp4a::submit_verify_dp4a<14>(q, W, row_bytes, scratch_qs, scratch_ds, Y, M, N, K, y_stride, accumulate);
        case 13: return detail_dp4a::submit_verify_dp4a<13>(q, W, row_bytes, scratch_qs, scratch_ds, Y, M, N, K, y_stride, accumulate);
        case 8:  return detail_dp4a::submit_verify_dp4a<8>(q, W, row_bytes, scratch_qs, scratch_ds, Y, M, N, K, y_stride, accumulate);
        default: return false;
    }
#endif
}

/// Public launcher: Zero-W-SLM Q8_1 SoA INT8 dp4a Fused Gate+Up+SwiGLU for M in [2..8].
inline bool launch_ds4_verify_dp4a_fused_gu(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, size_t row_bytes,
                                            int32_t ggml_type, const float* X, float* Y, uint32_t M, uint32_t N,
                                            uint32_t K, uint32_t x_stride, uint32_t y_stride, float clamp_val,
                                            int8_t* scratch_qs, sycl::half2* scratch_ds) {
#if ARCHI_DEVICE_NOT_INTEL
    (void) q; (void) Wg; (void) Wu; (void) row_bytes; (void) ggml_type; (void) X; (void) Y;
    (void) M; (void) N; (void) K; (void) x_stride; (void) y_stride; (void) clamp_val;
    (void) scratch_qs; (void) scratch_ds;
    return false;
#else
    if (M < 2u || M > 8u || N == 0u || !scratch_qs || !scratch_ds) return false;
    if (!ds4_verify_dp4a_type_supported(ggml_type, K)) return false;
    const uint32_t M_pad = (M + 3u) & ~3u;
    detail_dp4a::quantize_f32_to_q81_soa(q, X, scratch_qs, scratch_ds, M, M_pad, K, x_stride);
    switch (ggml_type) {
        case 14: return detail_dp4a::submit_fused_gu_dp4a<14>(q, Wg, Wu, row_bytes, scratch_qs, scratch_ds, Y, M, N, K, y_stride, clamp_val);
        case 13: return detail_dp4a::submit_fused_gu_dp4a<13>(q, Wg, Wu, row_bytes, scratch_qs, scratch_ds, Y, M, N, K, y_stride, clamp_val);
        case 8:  return detail_dp4a::submit_fused_gu_dp4a<8>(q, Wg, Wu, row_bytes, scratch_qs, scratch_ds, Y, M, N, K, y_stride, clamp_val);
        default: return false;
    }
#endif
}

/// Public launcher: Zero-W-SLM Q8_1 SoA INT8 dp4a Grouped GEMM (`attn_output_a`) for M in [2..8].
inline bool launch_ds4_verify_dp4a_grouped(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                           const float* X, float* Y, uint32_t M, uint32_t G, uint32_t N_g,
                                           uint32_t K_g, uint32_t x_stride, uint32_t y_stride,
                                           int8_t* scratch_qs, sycl::half2* scratch_ds) {
#if ARCHI_DEVICE_NOT_INTEL
    (void) q; (void) W; (void) row_bytes; (void) ggml_type; (void) X; (void) Y;
    (void) M; (void) G; (void) N_g; (void) K_g; (void) x_stride; (void) y_stride;
    (void) scratch_qs; (void) scratch_ds;
    return false;
#else
    if (M < 2u || M > 8u || G == 0u || N_g == 0u || !scratch_qs || !scratch_ds) return false;
    if (!ds4_verify_dp4a_type_supported(ggml_type, K_g)) return false;
    const uint32_t M_pad = (M + 3u) & ~3u;
    const uint32_t K_total = G * K_g;
    detail_dp4a::quantize_f32_to_q81_soa(q, X, scratch_qs, scratch_ds, M, M_pad, K_total, x_stride);
    switch (ggml_type) {
        case 14: return detail_dp4a::submit_grouped_dp4a<14>(q, W, row_bytes, scratch_qs, scratch_ds, Y, M, G, N_g, K_g, y_stride);
        case 13: return detail_dp4a::submit_grouped_dp4a<13>(q, W, row_bytes, scratch_qs, scratch_ds, Y, M, G, N_g, K_g, y_stride);
        case 8:  return detail_dp4a::submit_grouped_dp4a<8>(q, W, row_bytes, scratch_qs, scratch_ds, Y, M, G, N_g, K_g, y_stride);
        default: return false;
    }
#endif
}

/// Public launcher: Zero-quant-error FP32 1-SG WG=16 Zero-Barrier GEMM (Q6_K / Q5_K / Q4_K / Q8_0, M = 2..8).
/// Phase XT-10D/XT-11C: `use_rpersg2=true` dispatches 2-row-per-SG (RPerSg=2) halving X cache loads (0 B SLM, 0 barrier).
inline bool launch_ds4_verify_fp32_sg16(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                        const float* X, float* Y, uint32_t M, uint32_t N, uint32_t K,
                                        uint32_t x_stride, uint32_t y_stride, bool accumulate,
                                        bool use_rpersg2 = true) {
    if (M < 2u || M > 8u || N == 0u) return false;
    if (!ds4_verify_fp32_type_supported(ggml_type, K)) return false;
    const uint32_t m_chunks = (M + 3u) >> 2;
    if (use_rpersg2 && N >= 2u) {
        const uint32_t n_pairs = (N + 1u) >> 1;
        if (ggml_type == 14) {
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) n_pairs * 16u}, {1u, 16u}),
                               detail_dp4a::Ds4VerifyFp32Sg16R2ZeroBarrierKernel<14>{
                                   W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate ? 1 : 0});
            });
            return true;
        }
        if (ggml_type == 13) {
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) n_pairs * 16u}, {1u, 16u}),
                               detail_dp4a::Ds4VerifyFp32Sg16R2ZeroBarrierKernel<13>{
                                   W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate ? 1 : 0});
            });
            return true;
        }
        if (ggml_type == 12) {
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) n_pairs * 16u}, {1u, 16u}),
                               detail_dp4a::Ds4VerifyFp32Sg16R2ZeroBarrierKernel<12>{
                                   W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate ? 1 : 0});
            });
            return true;
        }
        if (ggml_type == 8) {
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) n_pairs * 16u}, {1u, 16u}),
                               detail_dp4a::Ds4VerifyFp32Sg16R2ZeroBarrierKernel<8>{
                                   W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate ? 1 : 0});
            });
            return true;
        }
        return false;
    }
    if (ggml_type == 14) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * 16u}, {1u, 16u}),
                           detail_dp4a::Ds4VerifyFp32Sg16ZeroBarrierKernel<14>{
                               W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate ? 1 : 0});
        });
        return true;
    }
    if (ggml_type == 13) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * 16u}, {1u, 16u}),
                           detail_dp4a::Ds4VerifyFp32Sg16ZeroBarrierKernel<13>{
                               W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate ? 1 : 0});
        });
        return true;
    }
    if (ggml_type == 12) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * 16u}, {1u, 16u}),
                           detail_dp4a::Ds4VerifyFp32Sg16ZeroBarrierKernel<12>{
                               W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate ? 1 : 0});
        });
        return true;
    }
    if (ggml_type == 8) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * 16u}, {1u, 16u}),
                           detail_dp4a::Ds4VerifyFp32Sg16ZeroBarrierKernel<8>{
                               W, row_bytes, X, Y, M, N, K, x_stride, y_stride, accumulate ? 1 : 0});
        });
        return true;
    }
    return false;
}

/// Public launcher: Phase XT-10D/XT-11C Zero-quant-error FP32 1-SG WG=16 Fused Gate+Up+AsymSwiGLU (M = 2..8, Q6_K/Q5_K/Q4_K/Q8_0).
inline bool launch_ds4_verify_fp32_sg16_fused_gu(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu,
                                                 size_t row_bytes, int32_t ggml_type,
                                                 const float* X, float* Y, uint32_t M, uint32_t N, uint32_t K,
                                                 uint32_t x_stride, uint32_t y_stride, float clamp_val = 10.0f) {
    if (M < 2u || M > 8u || N == 0u) return false;
    if (!ds4_verify_fp32_type_supported(ggml_type, K)) return false;
    const uint32_t m_chunks = (M + 3u) >> 2;
    if (ggml_type == 14) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * 16u}, {1u, 16u}),
                           detail_dp4a::Ds4FusedGateUpSwigluFp32Sg16ZeroBarrierKernel<14>{
                               Wg, Wu, row_bytes, X, Y, M, N, K, x_stride, y_stride, clamp_val});
        });
        return true;
    }
    if (ggml_type == 13) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * 16u}, {1u, 16u}),
                           detail_dp4a::Ds4FusedGateUpSwigluFp32Sg16ZeroBarrierKernel<13>{
                               Wg, Wu, row_bytes, X, Y, M, N, K, x_stride, y_stride, clamp_val});
        });
        return true;
    }
    if (ggml_type == 12) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * 16u}, {1u, 16u}),
                           detail_dp4a::Ds4FusedGateUpSwigluFp32Sg16ZeroBarrierKernel<12>{
                               Wg, Wu, row_bytes, X, Y, M, N, K, x_stride, y_stride, clamp_val});
        });
        return true;
    }
    if (ggml_type == 8) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) m_chunks, (size_t) N * 16u}, {1u, 16u}),
                           detail_dp4a::Ds4FusedGateUpSwigluFp32Sg16ZeroBarrierKernel<8>{
                               Wg, Wu, row_bytes, X, Y, M, N, K, x_stride, y_stride, clamp_val});
        });
        return true;
    }
    return false;
}

}  // namespace archi_own::ds4_dp4a
