// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/qsa_select_b70.hpp - ArcHitecture M4-2c: the QSA indexer's block scores and radix top-k tuned for the B70
// (Xe2, SIMD16).  Header only (SYCL 2020).  Layouts are the engine's (qsa_select.hpp): pooled [blocks, 128] fp32, dead
// [128], q_idx [nq, 4, 128], steps int32 [nq][kStepCount], scores [nq, max_blocks], ids [nq, cap].
//
//   launch_scores_dec_b70      nq <= 16 (decode, verify window rows).  One sub-group a block; a lane owns 8 consecutive
//                              dimensions (two float4), the 4 heads' lane partials reduce-scatter in 4 shuffles over the 16
//                              lanes, queries in chunks of 4 so a block's key is read once per chunk.  Not bitwise the
//                              engine's scores (16 lanes x 8, not 32 x 4): the gate is qsa_select_parity (1e-5 relative).
//   launch_scores_prefill_b70  many queries.  FP32 tiled GEMM (32 queries x 4 heads x 64 blocks per work-group, K = 128 in
//                              SLM steps), relu per head summed in registers; the tail block (b == n_bid, the dead
//                              key) is scored by a small second launch (ScoresTailK).  Another summation order than the engine's
//                              warp kernel; the gate is 1e-4 relative.
//   launch_topk_b70            the engine's selection rule (radix threshold over the weighted blocks, ties to the lowest
//                              index, cells ascending) with the same ids, bit for bit.  The blocks of the radix bin that the
//                              threshold lies in are kept in local memory once that bin is small, so the later passes do
//                              not read the scores again.
//
// Variants: scores_dec 0: work-group 128, 1: 256 (nq == 1 runs the lean ScoresDec1K, default GRF); scores_prefill 0: default
// GRF, 1: 256 GRF (K step 32, single-buffered; the tail blocks in a second small launch); topk 0: work-group 1024 for nq < 32,
// 256 from 32, 1: 512.  A variant outside 0..kVariants - 1 runs 0.
//
// ArcHitecture M8-1 (variant 2 of each; opt-in, the callers' ARCHI_M8_QSA_* switches default to off):
//   scores_dec 2      ScoresDecMultiK: a sub-group scores BPG = 8 consecutive blocks with the queries' q_idx and the dead key
//                     loaded once for the 8 (1/8 of the q_idx / dead loads); the same arithmetic as variants 0 and 1, so the
//                     same score bits.  nq == 1 runs the lean ScoresDec1K (measured faster there).
//                     launch_scores_dec_bf16_b70: the same over a BF16 mirror of the pooled keys (half the key bytes; the keys
//                     rounded to BF16, so not the same bits); nq == 1 runs ScoresDec1K<0, true>.
//   scores_prefill 2  ScoresPrefillXMXK: the tile scorer on the matrix engines (FP16 inputs with a 10-bit mantissa, FP32
//                     accumulation; 32 queries x 4 heads x 64 blocks a work-group of 16 sub-groups).  Rounds q_idx and the keys
//                     to FP16 (clamped to +-65504): gated by dnll.
//
// ArcHitecture M9-1 (opt-in; the callers' ARCHI_M9_QSA_* switches default to off):
//   ScoresPrefillXMXBF16K  the variant-2 tile scorer with the keys from the BF16 mirror (ARCHI_M9_QSA_PF_BF16_KEY)
#pragma once

#include <sycl/sycl.hpp>
#include "runtime/env_b70.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifndef ARCHI_DEVICE_NOT_INTEL
#define ARCHI_DEVICE_NOT_INTEL 0
#endif

namespace own::qsa_sel {

constexpr int kVariants = 3;
constexpr int kIdxDim = 128, kIdxHeads = 4, kIdxBlock = 4;
constexpr int kStepPos = 0, kStepNKv = 1, kStepNBid = 2, kStepWidth = 3, kStepCount = 4;   // = strata::kernels::QsaStep
constexpr int kSg = 16;
constexpr int kTopkWg0 = 256, kTopkWg1 = 512;
constexpr int kCandCap = 2048;        // blocks kept in local memory for the last radix passes
constexpr int kCandCells = 8188;      // a radix bin of at most this many cells holds at most kCandCap - 1 blocks

// ArcHitecture M14 kill-switches (default ON unless the variable is exactly "0"; read once).  Every one is 0-ULP: "=1" yields the
// same scores / ids bit for bit as "=0".
inline bool m14_env_on(const char* name) {
    const char* v = archi::env::get(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}
inline bool m14_topk_pf_bm() { static const bool on = m14_env_on("ARCHI_M14_TOPK_PF_BM"); return on; }
inline bool m14_scores_pf_opt() { static const bool on = m14_env_on("ARCHI_M14_SCORES_PF_OPT"); return on; }
inline bool m14_qsa_dec_opt() { static const bool on = m14_env_on("ARCHI_M14_QSA_DEC_OPT"); return on; }

namespace detail {
namespace syclex = sycl::ext::oneapi::experimental;

inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

using local_atomic = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;

// a local accessor's element `off` (row-major) as the multi_ptr joint_matrix loads from and stores to
template <typename A>
inline auto at(const A& a, size_t off) {
    return a.template get_multi_ptr<sycl::access::decorated::no>() + off;
}

// 8 BF16 (four packed 32-bit words, element 2i in the low half) as two float4: a BF16 is the high half of its FP32
inline void bf16x8_to_f32(const sycl::uint4& w, sycl::float4& k0, sycl::float4& k1) {
    auto lo = [](uint32_t u) { return sycl::bit_cast<float>(u << 16); };
    auto hi = [](uint32_t u) { return sycl::bit_cast<float>(u & 0xffff0000u); };
    k0 = sycl::float4(lo(w.x()), hi(w.x()), lo(w.y()), hi(w.y()));
    k1 = sycl::float4(lo(w.z()), hi(w.z()), lo(w.w()), hi(w.w()));
}

// a float as FP16 for the matrix engines: clamped to the finite FP16 range so a large value does not become inf
inline sycl::half clamp_f16(float x) { return sycl::half(sycl::fmin(sycl::fmax(x, -65504.0f), 65504.0f)); }

inline float dot8(const sycl::float4& k0, const sycl::float4& k1, const sycl::float4& q0, const sycl::float4& q1) {
    float a = 0.0f;
    a = sycl::fma(k0.x(), q0.x(), a); a = sycl::fma(k0.y(), q0.y(), a);
    a = sycl::fma(k0.z(), q0.z(), a); a = sycl::fma(k0.w(), q0.w(), a);
    a = sycl::fma(k1.x(), q1.x(), a); a = sycl::fma(k1.y(), q1.y(), a);
    a = sycl::fma(k1.z(), q1.z(), a); a = sycl::fma(k1.w(), q1.w(), a);
    return a;
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 1: decode scores
// ---------------------------------------------------------------------------------------------------------------------
template <int VAR>
struct ScoresDecK {
    static constexpr int SWARPS = VAR == 1 ? 16 : 8;
    static constexpr int WG = SWARPS * kSg;

    const float* pooled;
    const float* dead;
    const float* q_idx;
    const int32_t* steps;
    int64_t nq, max_blocks;
    float* scores;

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<kSg>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t b = (int64_t) it.get_group(0) * SWARPS + (int64_t) sg.get_group_linear_id();
        if (b >= max_blocks) return;   // uniform over the sub-group
        const bool hi8 = (lane & 8) != 0, hi4 = (lane & 4) != 0;
        for (int64_t qbase = 0; qbase < nq; qbase += 4) {
            const int take = (int) (nq - qbase < 4 ? nq - qbase : 4);
            int64_t top = -1;
            for (int qi = 0; qi < take; ++qi) {
                const int64_t nb = steps[(qbase + qi) * kStepCount + kStepNBid];
                top = nb > top ? nb : top;
            }
            if (b > top) continue;   // uniform
            const sycl::float4* dp = reinterpret_cast<const sycl::float4*>(dead + lane * 8);
            const sycl::float4 dk0 = dp[0], dk1 = dp[1];
            sycl::float4 qv[4][kIdxHeads][2];
#pragma unroll
            for (int qi = 0; qi < 4; ++qi)
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h) {
                    if (qi < take) {
                        const sycl::float4* qp =
                            reinterpret_cast<const sycl::float4*>(q_idx + ((qbase + qi) * kIdxHeads + h) * kIdxDim + lane * 8);
                        qv[qi][h][0] = qp[0];
                        qv[qi][h][1] = qp[1];
                    } else {
                        qv[qi][h][0] = sycl::float4(0.0f);
                        qv[qi][h][1] = sycl::float4(0.0f);
                    }
                }
            const sycl::float4* kp = reinterpret_cast<const sycl::float4*>(pooled + b * kIdxDim + lane * 8);
            const sycl::float4 k0 = kp[0], k1 = kp[1];   // once for the chunk's queries
#pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                if (qi >= take) break;
                const int32_t* st = steps + (qbase + qi) * kStepCount;
                const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
                if (b > n_bid) continue;   // uniform over the sub-group
                const bool tail = b == n_bid;
                const sycl::float4& a0 = tail ? dk0 : k0;
                const sycl::float4& a1 = tail ? dk1 : k1;
                float d[kIdxHeads];
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h) d[h] = dot8(a0, a1, qv[qi][h][0], qv[qi][h][1]);
                // reduce-scatter over the 16 lanes: xor 8 leaves heads {0,1} (bit 3 clear) or {2,3}; xor 4 one head per
                // 4 lanes (0..3 head 0, 4..7 head 1, 8..11 head 2, 12..15 head 3); xor 2 and 1 finish the 4 lanes' sum
                float r2[2];
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    r2[i] = (hi8 ? d[i + 2] : d[i]) + sycl::permute_group_by_xor(sg, hi8 ? d[i] : d[i + 2], 8);
                float r = (hi4 ? r2[1] : r2[0]) + sycl::permute_group_by_xor(sg, hi4 ? r2[0] : r2[1], 4);
                r += sycl::permute_group_by_xor(sg, r, 2);
                r += sycl::permute_group_by_xor(sg, r, 1);
                const float s1 = sycl::select_from_group(sg, r, 4u);
                const float s2 = sycl::select_from_group(sg, r, 8u);
                const float s3 = sycl::select_from_group(sg, r, 12u);
                if (lane == 0) {
                    float score = 0.0f;
                    score += r > 0.0f ? r : 0.0f;
                    score += s1 > 0.0f ? s1 : 0.0f;
                    score += s2 > 0.0f ? s2 : 0.0f;
                    score += s3 > 0.0f ? s3 : 0.0f;
                    if (tail && n_kv % kIdxBlock != 0) score += 1e9f;
                    scores[(qbase + qi) * max_blocks + b] = score;
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 1b: decode scores for a single query (nq == 1): lean, default GRF, the key read once
// ---------------------------------------------------------------------------------------------------------------------
template <int VAR, bool BF16 = false>
struct ScoresDec1K {
    static constexpr int SWARPS = VAR == 1 ? 16 : 8;
    static constexpr int WG = SWARPS * kSg;

    const float* pooled;
    const uint16_t* pooled_bf16;   // BF16 only (the keys of blocks below n_bid; the tail block is the FP32 dead)
    const float* dead;
    const float* q_idx;
    const int32_t* steps;
    int64_t nq, max_blocks;
    float* scores;

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<kSg>}; }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t b = (int64_t) it.get_group(0) * SWARPS + (int64_t) sg.get_group_linear_id();
        const int64_t n_kv = steps[kStepNKv], n_bid = steps[kStepNBid];
        if (b > n_bid || b >= max_blocks) return;   // uniform over the sub-group
        const bool hi8 = (lane & 8) != 0, hi4 = (lane & 4) != 0;
        sycl::float4 qv[kIdxHeads][2];
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            const sycl::float4* qp = reinterpret_cast<const sycl::float4*>(q_idx + h * kIdxDim + lane * 8);
            qv[h][0] = qp[0];
            qv[h][1] = qp[1];
        }
        const bool tail = b == n_bid;
        sycl::float4 k0, k1;
        if constexpr (BF16) {
            if (tail) {
                const sycl::float4* kp = reinterpret_cast<const sycl::float4*>(dead + lane * 8);
                k0 = kp[0];
                k1 = kp[1];
            } else {
                bf16x8_to_f32(*reinterpret_cast<const sycl::uint4*>(pooled_bf16 + b * kIdxDim + lane * 8), k0, k1);
            }
        } else {
            const sycl::float4* kp = reinterpret_cast<const sycl::float4*>((tail ? dead : pooled + b * kIdxDim) + lane * 8);
            k0 = kp[0];
            k1 = kp[1];
        }
        float d[kIdxHeads];
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) d[h] = dot8(k0, k1, qv[h][0], qv[h][1]);
        // reduce-scatter over the 16 lanes (see ScoresDecK)
        float r2[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            r2[i] = (hi8 ? d[i + 2] : d[i]) + sycl::permute_group_by_xor(sg, hi8 ? d[i] : d[i + 2], 8);
        float r = (hi4 ? r2[1] : r2[0]) + sycl::permute_group_by_xor(sg, hi4 ? r2[0] : r2[1], 4);
        r += sycl::permute_group_by_xor(sg, r, 2);
        r += sycl::permute_group_by_xor(sg, r, 1);
        const float s1 = sycl::select_from_group(sg, r, 4u);
        const float s2 = sycl::select_from_group(sg, r, 8u);
        const float s3 = sycl::select_from_group(sg, r, 12u);
        if (lane == 0) {
            float score = 0.0f;
            score += r > 0.0f ? r : 0.0f;
            score += s1 > 0.0f ? s1 : 0.0f;
            score += s2 > 0.0f ? s2 : 0.0f;
            score += s3 > 0.0f ? s3 : 0.0f;
            score += (tail && n_kv % kIdxBlock != 0) ? 1e9f : 0.0f;
            scores[b] = score;
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 1c (M8-1, variant 2): decode scores, BPG consecutive blocks a sub-group.  The queries' q_idx slices and the dead key are
// loaded once for the BPG blocks (ScoresDecK reloads them for every block); each block's score is the same expression as
// ScoresDecK's.  BF16: the pooled keys are read from a BF16 mirror (16 bytes a lane instead of 32).  No inter-kernel
// dependencies are declared (the launch is captured in decode graphs).
// ---------------------------------------------------------------------------------------------------------------------
// QCH = queries a chunk (4; M14 D2: 5 scores a 5-query MTP window in ONE pass over the keys instead of 4 + 1 = two passes; 5 x 4 x
// 8 q_idx floats a lane stay in the 256-GRF file).  The score of a (query, block) is the same expression for every QCH.
template <bool BF16, int QCH = 4>
struct ScoresDecMultiK {
    static constexpr int SWARPS = 8, BPG = 8;
    static constexpr int WG = SWARPS * kSg;
    static constexpr int BLOCKS_PER_WG = SWARPS * BPG;

    const float* pooled;
    const uint16_t* pooled_bf16;
    const float* dead;
    const float* q_idx;
    const int32_t* steps;
    int64_t nq, max_blocks;
    float* scores;

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<kSg>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t b_base = ((int64_t) it.get_group(0) * SWARPS + (int64_t) sg.get_group_linear_id()) * BPG;
        if (b_base >= max_blocks) return;   // uniform over the sub-group
        const bool hi8 = (lane & 8) != 0, hi4 = (lane & 4) != 0;
        for (int64_t qbase = 0; qbase < nq; qbase += QCH) {
            const int take = (int) (nq - qbase < QCH ? nq - qbase : QCH);
            int64_t top = -1;
            for (int qi = 0; qi < take; ++qi) {
                const int64_t nb = steps[(qbase + qi) * kStepCount + kStepNBid];
                top = nb > top ? nb : top;
            }
            if (b_base > top) continue;   // uniform
            const sycl::float4* dp = reinterpret_cast<const sycl::float4*>(dead + lane * 8);
            const sycl::float4 dk0 = dp[0], dk1 = dp[1];
            sycl::float4 qv[QCH][kIdxHeads][2];
#pragma unroll
            for (int qi = 0; qi < QCH; ++qi)
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h) {
                    if (qi < take) {
                        const sycl::float4* qp =
                            reinterpret_cast<const sycl::float4*>(q_idx + ((qbase + qi) * kIdxHeads + h) * kIdxDim + lane * 8);
                        qv[qi][h][0] = qp[0];
                        qv[qi][h][1] = qp[1];
                    } else {
                        qv[qi][h][0] = sycl::float4(0.0f);
                        qv[qi][h][1] = sycl::float4(0.0f);
                    }
                }
            for (int bi = 0; bi < BPG; ++bi) {
                const int64_t b = b_base + bi;
                if (b > top || b >= max_blocks) break;   // uniform over the sub-group
                sycl::float4 k0, k1;
                if constexpr (BF16) {
                    const sycl::uint4 w = *reinterpret_cast<const sycl::uint4*>(pooled_bf16 + b * kIdxDim + lane * 8);
                    bf16x8_to_f32(w, k0, k1);
                } else {
                    const sycl::float4* kp = reinterpret_cast<const sycl::float4*>(pooled + b * kIdxDim + lane * 8);
                    k0 = kp[0];
                    k1 = kp[1];
                }
#pragma unroll
                for (int qi = 0; qi < QCH; ++qi) {
                    if (qi >= take) break;
                    const int32_t* st = steps + (qbase + qi) * kStepCount;
                    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
                    if (b > n_bid) continue;   // uniform over the sub-group
                    const bool tail = b == n_bid;
                    const sycl::float4& a0 = tail ? dk0 : k0;
                    const sycl::float4& a1 = tail ? dk1 : k1;
                    float d[kIdxHeads];
#pragma unroll
                    for (int h = 0; h < kIdxHeads; ++h) d[h] = dot8(a0, a1, qv[qi][h][0], qv[qi][h][1]);
                    // reduce-scatter over the 16 lanes (see ScoresDecK)
                    float r2[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i)
                        r2[i] = (hi8 ? d[i + 2] : d[i]) + sycl::permute_group_by_xor(sg, hi8 ? d[i] : d[i + 2], 8);
                    float r = (hi4 ? r2[1] : r2[0]) + sycl::permute_group_by_xor(sg, hi4 ? r2[0] : r2[1], 4);
                    r += sycl::permute_group_by_xor(sg, r, 2);
                    r += sycl::permute_group_by_xor(sg, r, 1);
                    const float s1 = sycl::select_from_group(sg, r, 4u);
                    const float s2 = sycl::select_from_group(sg, r, 8u);
                    const float s3 = sycl::select_from_group(sg, r, 12u);
                    if (lane == 0) {
                        float score = 0.0f;
                        score += r > 0.0f ? r : 0.0f;
                        score += s1 > 0.0f ? s1 : 0.0f;
                        score += s2 > 0.0f ? s2 : 0.0f;
                        score += s3 > 0.0f ? s3 : 0.0f;
                        if (tail && n_kv % kIdxBlock != 0) score += 1e9f;
                        scores[(qbase + qi) * max_blocks + b] = score;
                    }
                }
            }
        }
    }
};
using ScoresDecBF16K = ScoresDecMultiK<true>;

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 2: prefill scores (blocks below n_bid) and the tail blocks
// ---------------------------------------------------------------------------------------------------------------------
template <int VAR>
struct ScoresPrefillK {
    static constexpr int SM_QT = 32, SM_NB = 64, SM_KC = 32, WG = 256;
    static constexpr int SM_QS = SM_QT * kIdxHeads + 4, SM_KS = SM_NB + 4;   // 132, 68 (the transposed tiles' strides)

    const float* pooled;
    const float* q_idx;
    const int32_t* steps;
    int64_t nq, max_blocks, reach;
    float* scores;
    sycl::local_accessor<float, 1> qs;   // [SM_KC * SM_QS]
    sycl::local_accessor<float, 1> ks;   // [SM_KC * SM_KS]

    auto get(syclex::properties_tag) const {
        if constexpr (VAR == 1)
            return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<kSg>};
        else
            return syclex::properties{syclex::sub_group_size<kSg>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int64_t q0 = (int64_t) it.get_group(0) * SM_QT, b0 = (int64_t) it.get_group(1) * SM_NB;
        const int64_t qlast = (q0 + SM_QT < nq ? q0 + SM_QT : nq) - 1;
        // n_bid rises with the position: the whole group is at or past its last query's tail (scored by ScoresTailK)
        if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;
        const int tid = (int) it.get_local_id(1), tx = tid & 15, ty = tid >> 4;

        float acc[8][4] = {};
        for (int kc = 0; kc < kIdxDim; kc += SM_KC) {
            for (int i = 0; i < 4; ++i) {   // the query rows: 128 x 8 float4
                const int idx = tid + i * WG, r = idx >> 3, k4 = idx & 7;
                sycl::float4 v(0.0f);
                if (q0 + (r >> 2) < nq)
                    v = *reinterpret_cast<const sycl::float4*>(q_idx + (q0 * kIdxHeads + r) * kIdxDim + (int64_t) (kc + k4 * 4));
                qs[(k4 * 4 + 0) * SM_QS + r] = v.x(); qs[(k4 * 4 + 1) * SM_QS + r] = v.y();
                qs[(k4 * 4 + 2) * SM_QS + r] = v.z(); qs[(k4 * 4 + 3) * SM_QS + r] = v.w();
            }
            for (int i = 0; i < 2; ++i) {   // the pooled keys: 64 x 8 float4
                const int idx = tid + i * WG, c = idx >> 3, k4 = idx & 7;
                sycl::float4 v(0.0f);
                if (b0 + c < reach) v = *reinterpret_cast<const sycl::float4*>(pooled + (b0 + c) * kIdxDim + (int64_t) (kc + k4 * 4));
                ks[(k4 * 4 + 0) * SM_KS + c] = v.x(); ks[(k4 * 4 + 1) * SM_KS + c] = v.y();
                ks[(k4 * 4 + 2) * SM_KS + c] = v.z(); ks[(k4 * 4 + 3) * SM_KS + c] = v.w();
            }
            it.barrier(sycl::access::fence_space::local_space);
#pragma unroll 8
            for (int k = 0; k < SM_KC; ++k) {
                const sycl::float4 q0v = *reinterpret_cast<const sycl::float4*>(&qs[k * SM_QS + ty * 8]);
                const sycl::float4 q1v = *reinterpret_cast<const sycl::float4*>(&qs[k * SM_QS + ty * 8 + 4]);
                const sycl::float4 kv = *reinterpret_cast<const sycl::float4*>(&ks[k * SM_KS + tx * 4]);
                acc[0][0] = sycl::fma(q0v.x(), kv.x(), acc[0][0]); acc[0][1] = sycl::fma(q0v.x(), kv.y(), acc[0][1]);
                acc[0][2] = sycl::fma(q0v.x(), kv.z(), acc[0][2]); acc[0][3] = sycl::fma(q0v.x(), kv.w(), acc[0][3]);
                acc[1][0] = sycl::fma(q0v.y(), kv.x(), acc[1][0]); acc[1][1] = sycl::fma(q0v.y(), kv.y(), acc[1][1]);
                acc[1][2] = sycl::fma(q0v.y(), kv.z(), acc[1][2]); acc[1][3] = sycl::fma(q0v.y(), kv.w(), acc[1][3]);
                acc[2][0] = sycl::fma(q0v.z(), kv.x(), acc[2][0]); acc[2][1] = sycl::fma(q0v.z(), kv.y(), acc[2][1]);
                acc[2][2] = sycl::fma(q0v.z(), kv.z(), acc[2][2]); acc[2][3] = sycl::fma(q0v.z(), kv.w(), acc[2][3]);
                acc[3][0] = sycl::fma(q0v.w(), kv.x(), acc[3][0]); acc[3][1] = sycl::fma(q0v.w(), kv.y(), acc[3][1]);
                acc[3][2] = sycl::fma(q0v.w(), kv.z(), acc[3][2]); acc[3][3] = sycl::fma(q0v.w(), kv.w(), acc[3][3]);
                acc[4][0] = sycl::fma(q1v.x(), kv.x(), acc[4][0]); acc[4][1] = sycl::fma(q1v.x(), kv.y(), acc[4][1]);
                acc[4][2] = sycl::fma(q1v.x(), kv.z(), acc[4][2]); acc[4][3] = sycl::fma(q1v.x(), kv.w(), acc[4][3]);
                acc[5][0] = sycl::fma(q1v.y(), kv.x(), acc[5][0]); acc[5][1] = sycl::fma(q1v.y(), kv.y(), acc[5][1]);
                acc[5][2] = sycl::fma(q1v.y(), kv.z(), acc[5][2]); acc[5][3] = sycl::fma(q1v.y(), kv.w(), acc[5][3]);
                acc[6][0] = sycl::fma(q1v.z(), kv.x(), acc[6][0]); acc[6][1] = sycl::fma(q1v.z(), kv.y(), acc[6][1]);
                acc[6][2] = sycl::fma(q1v.z(), kv.z(), acc[6][2]); acc[6][3] = sycl::fma(q1v.z(), kv.w(), acc[6][3]);
                acc[7][0] = sycl::fma(q1v.w(), kv.x(), acc[7][0]); acc[7][1] = sycl::fma(q1v.w(), kv.y(), acc[7][1]);
                acc[7][2] = sycl::fma(q1v.w(), kv.z(), acc[7][2]); acc[7][3] = sycl::fma(q1v.w(), kv.w(), acc[7][3]);
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        for (int i = 0; i < 2; ++i) {
            const int64_t qq = q0 + (int64_t) (ty * 2 + i);
            if (qq >= nq) continue;
            const int64_t n_bid = steps[qq * kStepCount + kStepNBid];
            for (int j = 0; j < 4; ++j) {
                const int64_t b = b0 + (int64_t) (tx * 4 + j);
                if (b >= n_bid || b >= max_blocks) continue;
                float sc = 0.0f;
                for (int hh = 0; hh < kIdxHeads; ++hh) {
                    const float d = acc[i * 4 + hh][j];
                    sc += d > 0.0f ? d : 0.0f;
                }
                scores[qq * max_blocks + b] = sc;
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 2b (M8-1, variant 2): prefill scores on the matrix engines.  A work-group of 16 sub-groups scores 32 queries (128 rows
// = 4 heads each) x 64 blocks over K = 128 in 4 steps of 32: q_idx and the pooled keys are rounded to FP16 (clamped to +-65504) into local
// memory (qs row-major [128][40], ks [64][40], read by joint_matrix_load as the A and the col-major B operand), 8 x 16 x 16 FP16
// DPAS with FP32 accumulators.  Sub-group (m, n) = (s / 2, s % 2) owns 16 rows (4 queries) x 32 blocks as 2 x 2 accumulators;
// each accumulator tile goes through the sub-group's own 8 x 16 floats of local memory for the per-head relu sum.  The tail
// block is ScoresTailK's.  Local memory 10 + 5 + 8 KiB.
// ---------------------------------------------------------------------------------------------------------------------
struct ScoresPrefillXMXK {
    static constexpr int SM_QT = 32, SM_NB = 64, SM_KC = 32, WG = 256, NSG = 16;
    static constexpr int SM_ROWS = SM_QT * kIdxHeads;   // 128
    static constexpr int SM_LD = SM_KC + 8;             // 40 FP16 = 80 bytes a row (16-byte aligned rows)
    static constexpr int OUT_FLOATS = 8 * 16;           // one accumulator tile
    using f16 = sycl::half;

    const float* pooled;
    const float* q_idx;
    const int32_t* steps;
    int64_t nq, max_blocks, reach;
    float* scores;
    sycl::local_accessor<f16, 1> qs;      // [SM_ROWS * SM_LD]
    sycl::local_accessor<f16, 1> ks;      // [SM_NB * SM_LD]
    sycl::local_accessor<float, 1> os;    // [NSG * OUT_FLOATS]

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<kSg>};
    }

    void operator()(sycl::nd_item<2> it) const {
#if defined(ARCHI_DEVICE_NOT_INTEL) && ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        const int64_t q0 = (int64_t) it.get_group(0) * SM_QT, b0 = (int64_t) it.get_group(1) * SM_NB;
        const int64_t qlast = (q0 + SM_QT < nq ? q0 + SM_QT : nq) - 1;
        // as ScoresPrefillK: the whole group is at or past its last query's tail (ScoresTailK's)
        if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;
        const sycl::sub_group sg = it.get_sub_group();
        const int tid = (int) it.get_local_id(1), s = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int sg_m = s >> 1, sg_n = s & 1;
        auto wg_barrier = [&]() { it.barrier(sycl::access::fence_space::local_space); };

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> acc[2][2];
        for (int mt = 0; mt < 2; ++mt)
            for (int nt = 0; nt < 2; ++nt) mx::joint_matrix_fill(sg, acc[mt][nt], 0.0f);

        for (int kc = 0; kc < kIdxDim; kc += SM_KC) {
            for (int i = 0; i < 4; ++i) {   // the query rows: 128 x 8 float4
                const int idx = tid + i * WG, r = idx >> 3, k4 = idx & 7;
                sycl::float4 v(0.0f);
                if (q0 + (r >> 2) < nq)
                    v = *reinterpret_cast<const sycl::float4*>(q_idx + (q0 * kIdxHeads + r) * kIdxDim + (int64_t) (kc + k4 * 4));
                f16* d = &qs[r * SM_LD + k4 * 4];
                d[0] = clamp_f16(v.x()); d[1] = clamp_f16(v.y()); d[2] = clamp_f16(v.z()); d[3] = clamp_f16(v.w());
            }
            for (int i = 0; i < 2; ++i) {   // the pooled keys: 64 x 8 float4
                const int idx = tid + i * WG, c = idx >> 3, k4 = idx & 7;
                sycl::float4 v(0.0f);
                if (b0 + c < reach) v = *reinterpret_cast<const sycl::float4*>(pooled + (b0 + c) * kIdxDim + (int64_t) (kc + k4 * 4));
                f16* d = &ks[c * SM_LD + k4 * 4];
                d[0] = clamp_f16(v.x()); d[1] = clamp_f16(v.y()); d[2] = clamp_f16(v.z()); d[3] = clamp_f16(v.w());
            }
            wg_barrier();
            for (int kk = 0; kk < SM_KC; kk += 16) {
                mx::joint_matrix<sycl::sub_group, f16, mx::use::a, 8, 16, mx::layout::row_major> a[2];
                mx::joint_matrix<sycl::sub_group, f16, mx::use::b, 16, 16, mx::layout::col_major> b[2];
                for (int mt = 0; mt < 2; ++mt)
                    mx::joint_matrix_load(sg, a[mt], at(qs, (size_t) (sg_m * 16 + mt * 8) * SM_LD + kk), SM_LD);
                for (int nt = 0; nt < 2; ++nt)
                    mx::joint_matrix_load(sg, b[nt], at(ks, (size_t) (sg_n * 32 + nt * 16) * SM_LD + kk), SM_LD);
                for (int mt = 0; mt < 2; ++mt)
                    for (int nt = 0; nt < 2; ++nt) mx::joint_matrix_mad(sg, acc[mt][nt], a[mt], b[nt], acc[mt][nt]);
            }
            wg_barrier();
        }

        // tile (mt, nt): rows ql * 4 + h of query sg_m * 4 + mt * 2 + ql, lane = the block within the tile's 16
        for (int mt = 0; mt < 2; ++mt)
            for (int nt = 0; nt < 2; ++nt) {
                mx::joint_matrix_store(sg, acc[mt][nt], at(os, (size_t) s * OUT_FLOATS), 16, mx::layout::row_major);
                sycl::group_barrier(sg);
                const int64_t b = b0 + (int64_t) (sg_n * 32 + nt * 16 + lane);
                for (int ql = 0; ql < 2; ++ql) {
                    const int64_t qq = q0 + (int64_t) (sg_m * 4 + mt * 2 + ql);
                    if (qq >= nq) continue;
                    const int64_t n_bid = steps[qq * kStepCount + kStepNBid];
                    if (b >= n_bid || b >= max_blocks) continue;
                    float sc = 0.0f;
                    for (int hh = 0; hh < kIdxHeads; ++hh) {
                        const float d = os[s * OUT_FLOATS + (ql * kIdxHeads + hh) * 16 + lane];
                        sc += d > 0.0f ? d : 0.0f;
                    }
                    scores[qq * max_blocks + b] = sc;
                }
                sycl::group_barrier(sg);
            }
#endif
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 2c (M9-1 P1-A, opt-in ARCHI_M9_QSA_PF_BF16_KEY): ScoresPrefillXMXK with the keys read from the BF16 mirror of the pooled
// keys (idx_pooled_bf16, [blocks, 128] row-major) instead of the FP32 `pooled`: half the key bytes.  The matrix engine stays the
// native FP16 one (8 x 16 x 16 DPAS, FP32 accumulation, SLM 10 + 5 + 8 KiB): each BF16 key is widened to FP32 (exact: the high half
// of the FP32), then clamped and rounded to FP16 exactly as ScoresPrefillXMXK rounds a pooled FP32 key.  A key that is already a
// BF16 value therefore yields the same FP16 as the FP32 kernel would for that value.  The tail block is ScoresTailK's (FP32 dead).
// One work-item loads one 16-byte vector (8 BF16) of a key row per K step: 64 rows x 4 vectors = WG items.  `vec` (set by the
// launcher from the pointer's alignment): 2 = 16-byte (uint4) loads, 1 = 8-byte (uint2), 0 = 2-byte.
// ---------------------------------------------------------------------------------------------------------------------
struct ScoresPrefillXMXBF16K {
    static constexpr int SM_QT = 32, SM_NB = 64, SM_KC = 32, WG = 256, NSG = 16;
    static constexpr int SM_ROWS = SM_QT * kIdxHeads;   // 128
    static constexpr int SM_LD = SM_KC + 8;             // 40 FP16 = 80 bytes a row
    static constexpr int OUT_FLOATS = 8 * 16;
    using f16 = sycl::half;
    static_assert(SM_NB * (SM_KC / 8) == WG, "one 16-byte key vector a work-item per K step");

    const uint16_t* pooled_bf16;
    const float* q_idx;
    const int32_t* steps;
    int64_t nq, max_blocks, reach;
    float* scores;
    int vec;
    sycl::local_accessor<f16, 1> qs;      // [SM_ROWS * SM_LD]
    sycl::local_accessor<f16, 1> ks;      // [SM_NB * SM_LD]
    sycl::local_accessor<float, 1> os;    // [NSG * OUT_FLOATS]

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<kSg>};
    }

    static float bf16_to_f32(uint32_t u) { return sycl::bit_cast<float>((uint32_t) (u & 0xffffu) << 16); }

    void operator()(sycl::nd_item<2> it) const {
#if defined(ARCHI_DEVICE_NOT_INTEL) && ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        const int64_t q0 = (int64_t) it.get_group(0) * SM_QT, b0 = (int64_t) it.get_group(1) * SM_NB;
        const int64_t qlast = (q0 + SM_QT < nq ? q0 + SM_QT : nq) - 1;
        if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;
        const sycl::sub_group sg = it.get_sub_group();
        const int tid = (int) it.get_local_id(1), s = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int sg_m = s >> 1, sg_n = s & 1;
        auto wg_barrier = [&]() { it.barrier(sycl::access::fence_space::local_space); };

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> acc[2][2];
        for (int mt = 0; mt < 2; ++mt)
            for (int nt = 0; nt < 2; ++nt) mx::joint_matrix_fill(sg, acc[mt][nt], 0.0f);

        for (int kc = 0; kc < kIdxDim; kc += SM_KC) {
            for (int i = 0; i < 4; ++i) {   // the query rows: 128 x 8 float4 (as ScoresPrefillXMXK)
                const int idx = tid + i * WG, r = idx >> 3, k4 = idx & 7;
                sycl::float4 v(0.0f);
                if (q0 + (r >> 2) < nq)
                    v = *reinterpret_cast<const sycl::float4*>(q_idx + (q0 * kIdxHeads + r) * kIdxDim + (int64_t) (kc + k4 * 4));
                f16* d = &qs[r * SM_LD + k4 * 4];
                d[0] = clamp_f16(v.x()); d[1] = clamp_f16(v.y()); d[2] = clamp_f16(v.z()); d[3] = clamp_f16(v.w());
            }
            {   // the pooled keys: 64 rows x 4 vectors of 8 BF16
                const int c = tid >> 2, v8 = tid & 3;
                float e[8];
                if (b0 + c < reach) {
                    const uint16_t* src = pooled_bf16 + (b0 + c) * kIdxDim + (int64_t) (kc + v8 * 8);
                    if (vec == 2) {
                        const sycl::uint4 w = *reinterpret_cast<const sycl::uint4*>(src);
                        e[0] = bf16_to_f32(w.x());       e[1] = bf16_to_f32(w.x() >> 16);
                        e[2] = bf16_to_f32(w.y());       e[3] = bf16_to_f32(w.y() >> 16);
                        e[4] = bf16_to_f32(w.z());       e[5] = bf16_to_f32(w.z() >> 16);
                        e[6] = bf16_to_f32(w.w());       e[7] = bf16_to_f32(w.w() >> 16);
                    } else if (vec == 1) {
                        const sycl::uint2 w0 = *reinterpret_cast<const sycl::uint2*>(src);
                        const sycl::uint2 w1 = *reinterpret_cast<const sycl::uint2*>(src + 4);
                        e[0] = bf16_to_f32(w0.x());      e[1] = bf16_to_f32(w0.x() >> 16);
                        e[2] = bf16_to_f32(w0.y());      e[3] = bf16_to_f32(w0.y() >> 16);
                        e[4] = bf16_to_f32(w1.x());      e[5] = bf16_to_f32(w1.x() >> 16);
                        e[6] = bf16_to_f32(w1.y());      e[7] = bf16_to_f32(w1.y() >> 16);
                    } else {
                        for (int j = 0; j < 8; ++j) e[j] = bf16_to_f32((uint32_t) src[j]);
                    }
                } else {
                    for (int j = 0; j < 8; ++j) e[j] = 0.0f;
                }
                f16* d = &ks[c * SM_LD + v8 * 8];
                for (int j = 0; j < 8; ++j) d[j] = clamp_f16(e[j]);
            }
            wg_barrier();
            for (int kk = 0; kk < SM_KC; kk += 16) {
                mx::joint_matrix<sycl::sub_group, f16, mx::use::a, 8, 16, mx::layout::row_major> a[2];
                mx::joint_matrix<sycl::sub_group, f16, mx::use::b, 16, 16, mx::layout::col_major> b[2];
                for (int mt = 0; mt < 2; ++mt)
                    mx::joint_matrix_load(sg, a[mt], at(qs, (size_t) (sg_m * 16 + mt * 8) * SM_LD + kk), SM_LD);
                for (int nt = 0; nt < 2; ++nt)
                    mx::joint_matrix_load(sg, b[nt], at(ks, (size_t) (sg_n * 32 + nt * 16) * SM_LD + kk), SM_LD);
                for (int mt = 0; mt < 2; ++mt)
                    for (int nt = 0; nt < 2; ++nt) mx::joint_matrix_mad(sg, acc[mt][nt], a[mt], b[nt], acc[mt][nt]);
            }
            wg_barrier();
        }

        for (int mt = 0; mt < 2; ++mt)
            for (int nt = 0; nt < 2; ++nt) {
                mx::joint_matrix_store(sg, acc[mt][nt], at(os, (size_t) s * OUT_FLOATS), 16, mx::layout::row_major);
                sycl::group_barrier(sg);
                const int64_t b = b0 + (int64_t) (sg_n * 32 + nt * 16 + lane);
                for (int ql = 0; ql < 2; ++ql) {
                    const int64_t qq = q0 + (int64_t) (sg_m * 4 + mt * 2 + ql);
                    if (qq >= nq) continue;
                    const int64_t n_bid = steps[qq * kStepCount + kStepNBid];
                    if (b >= n_bid || b >= max_blocks) continue;
                    float sc = 0.0f;
                    for (int hh = 0; hh < kIdxHeads; ++hh) {
                        const float d = os[s * OUT_FLOATS + (ql * kIdxHeads + hh) * 16 + lane];
                        sc += d > 0.0f ? d : 0.0f;
                    }
                    scores[qq * max_blocks + b] = sc;
                }
                sycl::group_barrier(sg);
            }
#endif
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 2d (M14 P2, ARCHI_M14_SCORES_PF_OPT): ScoresPrefillXMXBF16K with a 64-query tile.  Per output element the arithmetic is
// the same (FP16 DPAS over K = 128 in the same four steps of 32, FP32 accumulation, relu per head summed in head order), so the
// scores are bit-identical; only the tile is bigger: 64 queries (256 rows) x 64 blocks, so each BF16 key row is read from global
// memory once per 64 queries instead of 32 (half the pooled_bf16 traffic).  Sub-group (m, n) = (s / 2, s % 2) owns 32 rows (8
// queries) x 32 blocks as 4 x 2 accumulators.  The epilogue's per-sub-group 8 x 16 float staging (`os`, 8 KiB for 16 sub-groups)
// ALIASES qs (20 KiB) - qs is dead once the K loop ends - so the local memory is qs 20 KiB + ks 5 KiB = 25 KiB (the old tile
// used 10 + 5 + 8 KiB).  The barrier after the last K step is KEPT: another sub-group may still be loading its A tiles from the
// qs rows this sub-group's os slice overlaps.  No new event dependency, no generic-space pointer merge: qs is one local allocation, ks another.
// ---------------------------------------------------------------------------------------------------------------------
struct ScoresPrefillXMXBF16OptK {
    static constexpr int SM_QT = 64, SM_NB = 64, SM_KC = 32, WG = 256, NSG = 16;
    static constexpr int SM_ROWS = SM_QT * kIdxHeads;   // 256
    static constexpr int SM_LD = SM_KC + 8;             // 40 FP16 = 80 bytes a row
    static constexpr int OUT_FLOATS = 8 * 16;
    static constexpr int QS_FLOATS = SM_ROWS * SM_LD / 2;   // qs as FP32 storage (FP16 view), 5120 floats = 20 KiB
    using f16 = sycl::half;
    static_assert(SM_NB * (SM_KC / 8) == WG, "one 16-byte key vector a work-item per K step");
    static_assert(NSG * OUT_FLOATS <= QS_FLOATS, "os fits into the dead qs");

    const uint16_t* pooled_bf16;
    const float* q_idx;
    const int32_t* steps;
    int64_t nq, max_blocks, reach;
    float* scores;
    int vec;
    sycl::local_accessor<float, 1> qs;    // [QS_FLOATS]: the FP16 query tile [SM_ROWS][SM_LD], then (after the K loop) os
    sycl::local_accessor<f16, 1> ks;      // [SM_NB * SM_LD]

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<kSg>};
    }

    static float bf16_to_f32(uint32_t u) { return sycl::bit_cast<float>((uint32_t) (u & 0xffffu) << 16); }

    void operator()(sycl::nd_item<2> it) const {
#if defined(ARCHI_DEVICE_NOT_INTEL) && ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        constexpr auto kLoc = sycl::access::address_space::local_space;
        constexpr auto kNoDec = sycl::access::decorated::no;
        const int64_t q0 = (int64_t) it.get_group(0) * SM_QT, b0 = (int64_t) it.get_group(1) * SM_NB;
        const int64_t qlast = (q0 + SM_QT < nq ? q0 + SM_QT : nq) - 1;
        if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;
        const sycl::sub_group sg = it.get_sub_group();
        const int tid = (int) it.get_local_id(1), s = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int sg_m = s >> 1, sg_n = s & 1;
        auto wg_barrier = [&]() { it.barrier(sycl::access::fence_space::local_space); };
        // the FP16 view of qs (a pure local-space multi_ptr; never merged with a global pointer)
        const auto qsh = sycl::address_space_cast<kLoc, kNoDec>(reinterpret_cast<f16*>(qs.get_multi_ptr<kNoDec>().get()));
        f16* const qsp = qsh.get();

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> acc[4][2];
        for (int mt = 0; mt < 4; ++mt)
            for (int nt = 0; nt < 2; ++nt) mx::joint_matrix_fill(sg, acc[mt][nt], 0.0f);

        for (int kc = 0; kc < kIdxDim; kc += SM_KC) {
            for (int i = 0; i < 8; ++i) {   // the query rows: 256 x 8 float4
                const int idx = tid + i * WG, r = idx >> 3, k4 = idx & 7;
                sycl::float4 v(0.0f);
                if (q0 + (r >> 2) < nq)
                    v = *reinterpret_cast<const sycl::float4*>(q_idx + (q0 * kIdxHeads + r) * kIdxDim + (int64_t) (kc + k4 * 4));
                f16* d = &qsp[r * SM_LD + k4 * 4];
                d[0] = clamp_f16(v.x()); d[1] = clamp_f16(v.y()); d[2] = clamp_f16(v.z()); d[3] = clamp_f16(v.w());
            }
            {   // the pooled keys: 64 rows x 4 vectors of 8 BF16 (as ScoresPrefillXMXBF16K)
                const int c = tid >> 2, v8 = tid & 3;
                float e[8];
                if (b0 + c < reach) {
                    const uint16_t* src = pooled_bf16 + (b0 + c) * kIdxDim + (int64_t) (kc + v8 * 8);
                    if (vec == 2) {
                        const sycl::uint4 w = *reinterpret_cast<const sycl::uint4*>(src);
                        e[0] = bf16_to_f32(w.x());       e[1] = bf16_to_f32(w.x() >> 16);
                        e[2] = bf16_to_f32(w.y());       e[3] = bf16_to_f32(w.y() >> 16);
                        e[4] = bf16_to_f32(w.z());       e[5] = bf16_to_f32(w.z() >> 16);
                        e[6] = bf16_to_f32(w.w());       e[7] = bf16_to_f32(w.w() >> 16);
                    } else if (vec == 1) {
                        const sycl::uint2 w0 = *reinterpret_cast<const sycl::uint2*>(src);
                        const sycl::uint2 w1 = *reinterpret_cast<const sycl::uint2*>(src + 4);
                        e[0] = bf16_to_f32(w0.x());      e[1] = bf16_to_f32(w0.x() >> 16);
                        e[2] = bf16_to_f32(w0.y());      e[3] = bf16_to_f32(w0.y() >> 16);
                        e[4] = bf16_to_f32(w1.x());      e[5] = bf16_to_f32(w1.x() >> 16);
                        e[6] = bf16_to_f32(w1.y());      e[7] = bf16_to_f32(w1.y() >> 16);
                    } else {
                        for (int j = 0; j < 8; ++j) e[j] = bf16_to_f32((uint32_t) src[j]);
                    }
                } else {
                    for (int j = 0; j < 8; ++j) e[j] = 0.0f;
                }
                f16* d = &ks[c * SM_LD + v8 * 8];
                for (int j = 0; j < 8; ++j) d[j] = clamp_f16(e[j]);
            }
            wg_barrier();
            for (int kk = 0; kk < SM_KC; kk += 16) {
                mx::joint_matrix<sycl::sub_group, f16, mx::use::a, 8, 16, mx::layout::row_major> a[4];
                mx::joint_matrix<sycl::sub_group, f16, mx::use::b, 16, 16, mx::layout::col_major> b[2];
                for (int mt = 0; mt < 4; ++mt)
                    mx::joint_matrix_load(sg, a[mt], qsh + (size_t) (sg_m * 32 + mt * 8) * SM_LD + kk, SM_LD);
                for (int nt = 0; nt < 2; ++nt)
                    mx::joint_matrix_load(sg, b[nt], at(ks, (size_t) (sg_n * 32 + nt * 16) * SM_LD + kk), SM_LD);
                for (int mt = 0; mt < 4; ++mt)
                    for (int nt = 0; nt < 2; ++nt) mx::joint_matrix_mad(sg, acc[mt][nt], a[mt], b[nt], acc[mt][nt]);
            }
            wg_barrier();   // also on the last step: os (below) overwrites the qs rows other sub-groups read
        }

        // os = this sub-group's 8 x 16 floats inside the dead qs.  Tile (mt, nt): rows ql * 4 + h of query sg_m * 8 + mt * 2 + ql,
        // lane = the block within the tile's 16.
        const auto osp = sycl::address_space_cast<kLoc, kNoDec>(qs.get_multi_ptr<kNoDec>().get()) + (size_t) s * OUT_FLOATS;
        for (int mt = 0; mt < 4; ++mt)
            for (int nt = 0; nt < 2; ++nt) {
                mx::joint_matrix_store(sg, acc[mt][nt], osp, 16, mx::layout::row_major);
                sycl::group_barrier(sg);
                const int64_t b = b0 + (int64_t) (sg_n * 32 + nt * 16 + lane);
                for (int ql = 0; ql < 2; ++ql) {
                    const int64_t qq = q0 + (int64_t) (sg_m * 8 + mt * 2 + ql);
                    if (qq >= nq) continue;
                    const int64_t n_bid = steps[qq * kStepCount + kStepNBid];
                    if (b >= n_bid || b >= max_blocks) continue;
                    float sc = 0.0f;
                    for (int hh = 0; hh < kIdxHeads; ++hh) {
                        const float d = osp[(ql * kIdxHeads + hh) * 16 + lane];
                        sc += d > 0.0f ? d : 0.0f;
                    }
                    scores[qq * max_blocks + b] = sc;
                }
                sycl::group_barrier(sg);
            }
#endif
    }
};

// the tail block (b == n_bid, the dead key) of every query: one sub-group a query
struct ScoresTailK {
    const float* dead;
    const float* q_idx;
    const int32_t* steps;
    int64_t max_blocks;
    float* scores;

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<kSg>}; }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t qi = (int64_t) it.get_group(0);
        const int64_t n_kv = steps[qi * kStepCount + kStepNKv], b = steps[qi * kStepCount + kStepNBid];
        if (b >= max_blocks) return;   // uniform
        const bool hi8 = (lane & 8) != 0, hi4 = (lane & 4) != 0;
        const sycl::float4* dp = reinterpret_cast<const sycl::float4*>(dead + lane * 8);
        const sycl::float4 k0 = dp[0], k1 = dp[1];
        float d[kIdxHeads];
#pragma unroll
        for (int hh = 0; hh < kIdxHeads; ++hh) {
            const sycl::float4* qp = reinterpret_cast<const sycl::float4*>(q_idx + (qi * kIdxHeads + hh) * kIdxDim + lane * 8);
            d[hh] = dot8(k0, k1, qp[0], qp[1]);
        }
        float r2[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            r2[i] = (hi8 ? d[i + 2] : d[i]) + sycl::permute_group_by_xor(sg, hi8 ? d[i] : d[i + 2], 8);
        float r = (hi4 ? r2[1] : r2[0]) + sycl::permute_group_by_xor(sg, hi4 ? r2[0] : r2[1], 4);
        r += sycl::permute_group_by_xor(sg, r, 2);
        r += sycl::permute_group_by_xor(sg, r, 1);
        const float s1 = sycl::select_from_group(sg, r, 4u);
        const float s2 = sycl::select_from_group(sg, r, 8u);
        const float s3 = sycl::select_from_group(sg, r, 12u);
        if (lane == 0) {
            float score = 0.0f;
            score += r > 0.0f ? r : 0.0f;
            score += s1 > 0.0f ? s1 : 0.0f;
            score += s2 > 0.0f ? s2 : 0.0f;
            score += s3 > 0.0f ? s3 : 0.0f;
            score += n_kv % kIdxBlock != 0 ? 1e9f : 0.0f;
            scores[qi * max_blocks + b] = score;
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 3: top-k
// ---------------------------------------------------------------------------------------------------------------------
// The radix digit of a pass (the engine's rule): the highest d in 255..1 whose bins from 255 down to d hold `width` cells
// with the `above` already counted, else 0, and the count above it.  `h` is bin 255 - (t & 255).
template <class A>
inline void pick_digit(const sycl::nd_item<1>& it, int t, int h, int above, int64_t width, A& s_digit_above) {
    const auto grp = it.get_group();
    const int v = t < 256 ? h : 0;
    const int incl = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int>());
    const int excl = incl - v;
    if (t < 255) {
        if (above + excl < width && above + incl >= width) {
            s_digit_above[0] = 255 - t;
            s_digit_above[1] = above + excl;
        }
    } else if (t == 255 && above + excl < width) {
        s_digit_above[0] = 0;
        s_digit_above[1] = above + excl;
    }
    it.barrier(sycl::access::fence_space::local_space);
}

// M11-2 D3_BM (default ON for <1024,16>; ARCHI_M11_TOPK_BM=0 restores AD-432): the count pass records gt/tied blocks in
// the idle `hist` SLM array (2 x 2048 words, +0 B SLM/VRAM, nb <= 65536) so emit reads no global scores.  0-ULP ids exact.
template <int WG_VAL, int N_HIST, bool BM = false>
struct TopkK {
    static constexpr int WG = WG_VAL;
    static constexpr int NSG = WG_VAL / kSg;

    const float* scores;
    const int32_t* steps;
    int64_t max_blocks, cap;
    int32_t* ids;
    sycl::local_accessor<int, 2> hist;                // [N_HIST][256]: sub-group w counts into row w & (N_HIST - 1)
    sycl::local_accessor<uint32_t, 1> cand_k;         // [kCandCap] keys of the blocks in the threshold's bin
    sycl::local_accessor<uint8_t, 1> cand_w;          // [kCandCap] their weights
    sycl::local_accessor<int, 1> s_cnt;               // [0] candidates counted, [1] overflow
    sycl::local_accessor<int, 1> s_gt;                // [NSG]
    sycl::local_accessor<int, 1> s_eq;                // [NSG]
    sycl::local_accessor<int, 1> s_digit_above;       // [2]

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<kSg>}; }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t qi = (int64_t) it.get_group(0);
        const int32_t* st = steps + qi * kStepCount;
        const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
        int32_t* out = ids + qi * cap;
        const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
        if (n_kv <= width) {   // everything is selected: the identity, ascending (uniform)
            for (int64_t j = t; j < n_kv; j += WG) out[j] = (int32_t) j;
            return;
        }
        auto wg_barrier = [&]() { it.barrier(sycl::access::fence_space::local_space); };
        const float* sc = scores + qi * max_blocks;
        const int64_t nb = n_bid + 1;
        const int64_t per = (nb + WG - 1) / WG;   // rows of kSg blocks per sub-group in the final passes
        auto weight = [&](int64_t b) -> int { return b < n_bid ? kIdxBlock : (int) (n_kv - n_bid * kIdxBlock); };
        const int hrow = warp & (N_HIST - 1);

        uint32_t prefix = 0;
        int above = 0;
        bool compacted = false;
        int last_bin_cells = 1 << 30, ccount = 0;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            // after the first pass, a threshold bin of few enough blocks is gathered during this pass's scan
            const bool collect = !compacted && pass > 0 && last_bin_cells <= kCandCells;
            for (int i = t; i < N_HIST * 256; i += WG) hist[i >> 8][i & 255] = 0;
            if (collect && t == 0) { s_cnt[0] = 0; s_cnt[1] = 0; }
            wg_barrier();
            const uint32_t hi_mask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
            if (compacted) {
                for (int i = t; i < ccount; i += WG) {
                    const uint32_t k = cand_k[i];
                    if ((k & hi_mask) == (prefix & hi_mask))
                        local_atomic(hist[hrow][(k >> shift) & 255]).fetch_add((int) cand_w[i]);
                }
            } else {
                for (int64_t b = t; b < nb; b += WG) {
                    const int w = weight(b);
                    if (w == 0) continue;
                    const uint32_t k = order_key(sc[b]);
                    if ((k & hi_mask) == (prefix & hi_mask)) {
                        local_atomic(hist[hrow][(k >> shift) & 255]).fetch_add(w);
                        if (collect) {
                            const int pos = local_atomic(s_cnt[0]).fetch_add(1);
                            if (pos < kCandCap) { cand_k[pos] = k; cand_w[pos] = (uint8_t) w; }
                            else local_atomic(s_cnt[1]).store(1);
                        }
                    }
                }
            }
            wg_barrier();
            if (collect) {
                ccount = s_cnt[0];
                compacted = s_cnt[1] == 0;
            }
            for (int i = t; i < 256; i += WG) {   // fold the N_HIST rows into row 0
                int sum = 0;
#pragma unroll
                for (int r = 0; r < N_HIST; ++r) sum += hist[r][i];
                hist[0][i] = sum;
            }
            wg_barrier();
            pick_digit(it, t, hist[0][255 - (t & 255)], above, width, s_digit_above);
            const int d = s_digit_above[0];
            prefix |= uint32_t(d) << shift;
            above = s_digit_above[1];
            last_bin_cells = hist[0][d];
            wg_barrier();
        }

        // the cells: the same count and emit passes as the engine's wide top-k, kSg blocks a row
        const uint32_t thr = prefix;
        const int eq_budget = (int) (width - above);
        const int64_t w0 = (int64_t) warp * kSg * per;
        constexpr bool kBitmap = BM && N_HIST * 256 >= 4096;
        const bool use_bm = kBitmap && nb <= 65536;
        if constexpr (kBitmap) {
            if (use_bm) {
                for (int i = t; i < 4096; i += WG) hist[i >> 8][i & 255] = 0;
                wg_barrier();
            }
        }
        int gt = 0, eq = 0;
        for (int64_t b = w0 + lane; b < nb && b < w0 + kSg * per; b += kSg) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if (k > thr) {
                gt += w;
                if constexpr (kBitmap) {
                    if (use_bm) local_atomic(hist[(int) (b >> 5) >> 8][(int) (b >> 5) & 255]).fetch_or((int) (1u << (b & 31)));
                }
            } else if (k == thr) {
                eq += w;
                if constexpr (kBitmap) {
                    if (use_bm) local_atomic(hist[(8 + ((int) (b >> 5) >> 8))][(int) (b >> 5) & 255]).fetch_or((int) (1u << (b & 31)));
                }
            }
        }
        gt = sycl::reduce_over_group(sg, gt, sycl::plus<int>());
        eq = sycl::reduce_over_group(sg, eq, sycl::plus<int>());
        if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
        wg_barrier();
        if (t == 0) {   // per sub-group: the selected cells and the tied cells before it
            int eb = 0, sb = 0;
            for (int w2 = 0; w2 < NSG; ++w2) {
                const int g2 = s_gt[w2], e2 = s_eq[w2];
                const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
                s_gt[w2] = sb;
                s_eq[w2] = eb;
                sb += g2 + take;
                eb += e2;
            }
        }
        wg_barrier();
        int run_sel = s_gt[warp], run_eq = s_eq[warp];
        if constexpr (kBitmap) {
            if (use_bm) {
                for (int64_t r0 = w0; r0 < nb && r0 < w0 + kSg * per; r0 += kSg) {
                    const int wi = (int) (r0 >> 5), sh = (int) (r0 & 31);
                    const uint32_t gm = ((uint32_t) hist[wi >> 8][wi & 255] >> sh) & 0xFFFFu;
                    const uint32_t em = ((uint32_t) hist[8 + (wi >> 8)][wi & 255] >> sh) & 0xFFFFu;
                    if ((gm | em) == 0u) continue;
                    const int64_t b = r0 + lane;
                    const int w = b < nb ? weight(b) : 0;
                    const int my_gt = ((gm >> lane) & 1u) ? w : 0, my_eq = ((em >> lane) & 1u) ? w : 0;
                    const int pe = sycl::inclusive_scan_over_group(sg, my_eq, sycl::plus<int>());
                    const int left = eq_budget - (run_eq + pe - my_eq);
                    const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
                    const int my_sel = my_gt + take;
                    const int ps = sycl::inclusive_scan_over_group(sg, my_sel, sycl::plus<int>());
                    int32_t* dst = out + run_sel + ps - my_sel;
                    for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * kIdxBlock + c);
                    run_eq += sycl::group_broadcast(sg, pe, kSg - 1);
                    run_sel += sycl::group_broadcast(sg, ps, kSg - 1);
                }
                return;
            }
        }
        for (int64_t r0 = w0; r0 < nb && r0 < w0 + kSg * per; r0 += kSg) {
            const int64_t b = r0 + lane;
            const int w = b < nb ? weight(b) : 0;
            const uint32_t k = w ? order_key(sc[b]) : 0u;
            const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
            if (!sycl::any_of_group(sg, (my_gt | my_eq) != 0)) continue;   // a row without a selected block
            const int pe = sycl::inclusive_scan_over_group(sg, my_eq, sycl::plus<int>());
            const int left = eq_budget - (run_eq + pe - my_eq);
            const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
            const int my_sel = my_gt + take;
            const int ps = sycl::inclusive_scan_over_group(sg, my_sel, sycl::plus<int>());
            int32_t* dst = out + run_sel + ps - my_sel;
            for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * kIdxBlock + c);
            run_eq += sycl::group_broadcast(sg, pe, kSg - 1);
            run_sel += sycl::group_broadcast(sg, ps, kSg - 1);
        }
    }
};

template <bool BF16>
inline sycl::event launch_scores_dec_multi_t(sycl::queue& q, const float* pooled, const uint16_t* pooled_bf16,
                                             const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                                             int64_t max_blocks, int64_t reach, float* scores) {
    if (nq == 1) {   // measured: the lean single-query kernel (default GRF, one block a sub-group) beats the 8-block one
        using K1 = ScoresDec1K<0, BF16>;
        const size_t rg1 = (size_t) ((reach + K1::SWARPS - 1) / K1::SWARPS);
        return q.parallel_for(sycl::nd_range<1>(rg1 * K1::WG, K1::WG),
                              K1{pooled, pooled_bf16, dead, q_idx, steps, nq, max_blocks, scores});
    }
    if (nq == 5 && m14_qsa_dec_opt()) {   // M14 D2 (ARCHI_M14_QSA_DEC_OPT): the MTP window's 5 queries in ONE pass over the keys
        using K5 = ScoresDecMultiK<BF16, 5>;
        const size_t rg5 = (size_t) ((reach + K5::BLOCKS_PER_WG - 1) / K5::BLOCKS_PER_WG);
        return q.parallel_for(sycl::nd_range<1>(rg5 * K5::WG, K5::WG),
                              K5{pooled, pooled_bf16, dead, q_idx, steps, nq, max_blocks, scores});
    }
    using K = ScoresDecMultiK<BF16>;
    const size_t rg = (size_t) ((reach + K::BLOCKS_PER_WG - 1) / K::BLOCKS_PER_WG);
    return q.parallel_for(sycl::nd_range<1>(rg * K::WG, K::WG),
                          K{pooled, pooled_bf16, dead, q_idx, steps, nq, max_blocks, scores});
}

template <int VAR>
inline sycl::event launch_scores_dec_t(sycl::queue& q, const float* pooled, const float* dead, const float* q_idx,
                                       const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t reach, float* scores) {
    if (nq == 1) {   // the lean single-query kernel (default GRF)
        using K1 = ScoresDec1K<VAR>;
        const size_t rg1 = (size_t) ((reach + K1::SWARPS - 1) / K1::SWARPS);
        return q.parallel_for(sycl::nd_range<1>(rg1 * K1::WG, K1::WG), K1{pooled, nullptr, dead, q_idx, steps, nq, max_blocks, scores});
    }
    using K = ScoresDecK<VAR>;
    const size_t rgx = (size_t) ((reach + K::SWARPS - 1) / K::SWARPS);
    return q.parallel_for(sycl::nd_range<1>(rgx * K::WG, K::WG), K{pooled, dead, q_idx, steps, nq, max_blocks, scores});
}

template <int VAR>
inline sycl::event launch_scores_prefill_t(sycl::queue& q, const float* pooled, const float* dead, const float* q_idx,
                                           const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                           float* scores) {
    using K = ScoresPrefillK<VAR>;
    const size_t gb = (size_t) ((reach + K::SM_NB - 1) / K::SM_NB), gq = (size_t) ((nq + K::SM_QT - 1) / K::SM_QT);
    const sycl::event e0 = q.submit([&](sycl::handler& h) {
        K k{pooled, q_idx, steps, nq, max_blocks, reach, scores,
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::SM_KC * K::SM_QS), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::SM_KC * K::SM_KS), h)};
        h.parallel_for(sycl::nd_range<2>({gq, gb * (size_t) K::WG}, {1, (size_t) K::WG}), k);
    });
    return q.submit([&](sycl::handler& h) {   // the tail blocks; disjoint cells, the dependency orders the returned event
        h.depends_on(e0);
        h.parallel_for(sycl::nd_range<1>((size_t) nq * kSg, kSg), ScoresTailK{dead, q_idx, steps, max_blocks, scores});
    });
}

inline sycl::event launch_scores_prefill_xmx(sycl::queue& q, const float* pooled, const float* dead, const float* q_idx,
                                             const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                             float* scores) {
    using K = ScoresPrefillXMXK;
    const size_t gb = (size_t) ((reach + K::SM_NB - 1) / K::SM_NB), gq = (size_t) ((nq + K::SM_QT - 1) / K::SM_QT);
    const sycl::event e0 = q.submit([&](sycl::handler& h) {
        K k{pooled, q_idx, steps, nq, max_blocks, reach, scores,
            sycl::local_accessor<K::f16, 1>(sycl::range<1>((size_t) K::SM_ROWS * K::SM_LD), h),
            sycl::local_accessor<K::f16, 1>(sycl::range<1>((size_t) K::SM_NB * K::SM_LD), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::NSG * K::OUT_FLOATS), h)};
        h.parallel_for(sycl::nd_range<2>({gq, gb * (size_t) K::WG}, {1, (size_t) K::WG}), k);
    });
    return q.submit([&](sycl::handler& h) {   // the tail blocks (not a captured launch); disjoint cells
        h.depends_on(e0);
        h.parallel_for(sycl::nd_range<1>((size_t) nq * kSg, kSg), ScoresTailK{dead, q_idx, steps, max_blocks, scores});
    });
}

template <int WG_VAL, int N_HIST, bool BM = false>
inline sycl::event launch_topk_t(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq,
                                 int64_t max_blocks, int64_t cap, int32_t* ids) {
    using K = TopkK<WG_VAL, N_HIST, BM>;
    return q.submit([&](sycl::handler& h) {
        K k{scores, steps, max_blocks, cap, ids,
            sycl::local_accessor<int, 2>(sycl::range<2>(N_HIST, 256), h),
            sycl::local_accessor<uint32_t, 1>(sycl::range<1>(kCandCap), h),
            sycl::local_accessor<uint8_t, 1>(sycl::range<1>(kCandCap), h),
            sycl::local_accessor<int, 1>(sycl::range<1>(2), h),
            sycl::local_accessor<int, 1>(sycl::range<1>(K::NSG), h),
            sycl::local_accessor<int, 1>(sycl::range<1>(K::NSG), h),
            sycl::local_accessor<int, 1>(sycl::range<1>(2), h)};
        h.parallel_for(sycl::nd_range<1>((size_t) nq * K::WG, K::WG), k);
    });
}

// M9-1 P1-A: the BF16-key XMX scorer + the tail blocks.  `vec` from the key pointer's alignment (see ScoresPrefillXMXBF16K).
// M14 P2: `opt` runs the 64-query tile (ScoresPrefillXMXBF16OptK; the same scores bit for bit).
inline sycl::event launch_scores_prefill_xmx_bf16(sycl::queue& q, const uint16_t* pooled_bf16, const float* dead, const float* q_idx,
                                                  const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                                  float* scores, bool opt) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(pooled_bf16);
    const int vec = (a & 15u) == 0 ? 2 : ((a & 7u) == 0 ? 1 : 0);
    const sycl::event e0 = q.submit([&](sycl::handler& h) {
        if (opt) {
            using K = ScoresPrefillXMXBF16OptK;
            const size_t gb = (size_t) ((reach + K::SM_NB - 1) / K::SM_NB), gq = (size_t) ((nq + K::SM_QT - 1) / K::SM_QT);
            K k{pooled_bf16, q_idx, steps, nq, max_blocks, reach, scores, vec,
                sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::QS_FLOATS), h),
                sycl::local_accessor<K::f16, 1>(sycl::range<1>((size_t) K::SM_NB * K::SM_LD), h)};
            h.parallel_for(sycl::nd_range<2>({gq, gb * (size_t) K::WG}, {1, (size_t) K::WG}), k);
        } else {
            using K = ScoresPrefillXMXBF16K;
            const size_t gb = (size_t) ((reach + K::SM_NB - 1) / K::SM_NB), gq = (size_t) ((nq + K::SM_QT - 1) / K::SM_QT);
            K k{pooled_bf16, q_idx, steps, nq, max_blocks, reach, scores, vec,
                sycl::local_accessor<K::f16, 1>(sycl::range<1>((size_t) K::SM_ROWS * K::SM_LD), h),
                sycl::local_accessor<K::f16, 1>(sycl::range<1>((size_t) K::SM_NB * K::SM_LD), h),
                sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::NSG * K::OUT_FLOATS), h)};
            h.parallel_for(sycl::nd_range<2>({gq, gb * (size_t) K::WG}, {1, (size_t) K::WG}), k);
        }
    });
    return q.submit([&](sycl::handler& h) {   // the tail blocks; disjoint cells
        h.depends_on(e0);
        h.parallel_for(sycl::nd_range<1>((size_t) nq * kSg, kSg), ScoresTailK{dead, q_idx, steps, max_blocks, scores});
    });
}

}  // namespace detail

constexpr int kTopkWg256 = 256, kTopkWg512 = 512, kTopkWg1024 = 1024;
using Topk1024Kernel = detail::TopkK<1024, 16>;   // asked for its work-group size (the caller checks it fits)

/// Scores for nq <= 16 queries (any nq works, in chunks of 4; nq == 1 has its own lean kernel).  `active_blocks` > 0 and below
/// max_blocks limits the grid to that many blocks (the batch's largest n_bid + 1); otherwise max_blocks.  Writes
/// scores[q * max_blocks + b] for b <= n_bid.
inline sycl::event launch_scores_dec_b70(sycl::queue& q, const float* pooled, const float* dead, const float* q_idx,
                                         const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t active_blocks,
                                         float* scores, int variant) {
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    if (variant == 2)   // M8-1: BPG blocks a sub-group (nq == 1 runs the lean ScoresDec1K)
        return detail::launch_scores_dec_multi_t<false>(q, pooled, nullptr, dead, q_idx, steps, nq, max_blocks, reach, scores);
    return variant == 1 ? detail::launch_scores_dec_t<1>(q, pooled, dead, q_idx, steps, nq, max_blocks, reach, scores)
                        : detail::launch_scores_dec_t<0>(q, pooled, dead, q_idx, steps, nq, max_blocks, reach, scores);
}

/// M8-1: the decode scores of ScoresDecMultiK (variant 2; nq == 1: ScoresDec1K<0, true>) over `pooled_bf16`, the pooled keys rounded to BF16 [blocks, 128]
/// (idx_pooled_bf16); the tail block still scores the FP32 `dead`.
inline sycl::event launch_scores_dec_bf16_b70(sycl::queue& q, const uint16_t* pooled_bf16, const float* dead,
                                              const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                              int64_t active_blocks, float* scores) {
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    return detail::launch_scores_dec_multi_t<true>(q, nullptr, pooled_bf16, dead, q_idx, steps, nq, max_blocks, reach, scores);
}

/// Scores for many queries, the tail block included (a second small launch; its event is returned); `active_blocks` must
/// reach every query's n_bid + 1 (or be <= 0).
inline sycl::event launch_scores_prefill_b70(sycl::queue& q, const float* pooled, const float* dead, const float* q_idx,
                                             const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t active_blocks,
                                             float* scores, int variant) {
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    if (variant == 2) return detail::launch_scores_prefill_xmx(q, pooled, dead, q_idx, steps, nq, max_blocks, reach, scores);
    return variant == 1 ? detail::launch_scores_prefill_t<1>(q, pooled, dead, q_idx, steps, nq, max_blocks, reach, scores)
                        : detail::launch_scores_prefill_t<0>(q, pooled, dead, q_idx, steps, nq, max_blocks, reach, scores);
}

/// M9-1 P1-A: scores for many queries on the FP16 XMX scorer with the keys read from `pooled_bf16` ([blocks, 128] BF16, row-major;
/// the tail block scores the FP32 `dead`); `active_blocks` as launch_scores_prefill_b70.  Rounds q_idx and the keys to FP16.
inline sycl::event scores_prefill_xmx_bf16(sycl::queue& q, const uint16_t* pooled_bf16, const float* dead, const float* q_idx,
                                           const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t active_blocks,
                                           float* scores) {
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    return detail::launch_scores_prefill_xmx_bf16(q, pooled_bf16, dead, q_idx, steps, nq, max_blocks, reach, scores,
                                                  m14_scores_pf_opt());   // M14 P2: ARCHI_M14_SCORES_PF_OPT
}

/// The selection for nq queries; ids [nq, cap].  Variant 0: work-group 1024 for nq < 32 (when `allow_1024`, else 512), 256
/// from nq 32.  Variant 1: 512.  The caller checks the device takes the work-group (512 for variant 1 and nq < 32 without
/// allow_1024).
inline bool topk_bm_on() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M11_TOPK_BM");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}
inline sycl::event launch_topk_b70(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                   int64_t cap, int32_t* ids, int variant, bool allow_1024 = true, int bm_override = -1) {
    if (variant == 1) return detail::launch_topk_t<512, 8>(q, scores, steps, nq, max_blocks, cap, ids);
    if (nq < 32) {
        if (!allow_1024) return detail::launch_topk_t<512, 8>(q, scores, steps, nq, max_blocks, cap, ids);
        const bool bm = bm_override >= 0 ? (bm_override != 0) : topk_bm_on();
        return bm ? detail::launch_topk_t<1024, 16, true>(q, scores, steps, nq, max_blocks, cap, ids)
                  : detail::launch_topk_t<1024, 16, false>(q, scores, steps, nq, max_blocks, cap, ids);
    }
    // M14 P2 (ARCHI_M14_TOPK_PF_BM): the prefill window (nq >= 32) with the block bitmap in SLM (16 x 256 words) so the emit
    // pass reads no scores (the 8-row histogram re-read them); SLM ~ 26 KiB (4 work-groups a core); the same ids.
    if (m14_topk_pf_bm()) return detail::launch_topk_t<256, 16, true>(q, scores, steps, nq, max_blocks, cap, ids);
    return detail::launch_topk_t<256, 8>(q, scores, steps, nq, max_blocks, cap, ids);
}

}  // namespace own::qsa_sel
