// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/qsa_select_ext_b70.hpp - ArcHitecture Phase 16 (Track K2): the QSA select kernels of src/kernels/xe/qsa_select.cpp that
// qsa_select_b70.hpp does not cover, moved verbatim from the engine (0-ULP against m16_legacy):
//   launch_topk_ref_b70          the reference radix top-k (256 work-items a query, one shared histogram per digit)
//   launch_scores_rows4_b70      STRATA_QSA_ROWS=1: <= 4 queries in one launch, the four heads reduce-scattered
//   launch_scores_generic_b70    qsa_block_scores for nq > 16 (or with the own/ decode scorer off): one sub-group a block
//   launch_scores_rows_generic_b70  qsa_block_scores_rows for nq > 16: one launch over the max_blocks grid, the rows in a loop
// Header only (SYCL 2020).  Every launch takes the queue, enqueues without waiting and returns the event.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace own::qsa_sel_ext {
namespace detail {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;
constexpr int WARP = 32;
constexpr int kStepNKv = 1, kStepNBid = 2, kStepWidth = 3, kStepCount = 4;   // = strata::kernels::QsaStep (the engine's glue asserts it)

inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

using local_atomic = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;

// The radix digit of a pass: the highest d in 255..1 whose bins from 255 down to d hold `width` cells with the `above`
// already counted, else 0, and the count above it.  The work-items 0..255 scan the bins in descending order (bin
// 255 - t) and the one where the count reaches `width` writes the digit (upstream 6ef23b89: one work-item walked the 255
// bins while the others waited); the same digit and count, so the same ids.  `h` is bin 255 - (t & 255), read by every
// work-item (the scan is over the whole work-group; items 256 and up count 0).
template <class G, class A>
inline void pick_digit(const G& grp, int t, int h, int above, int64_t width, A& s_digit_above) {
    const int v = t < 256 ? h : 0;
    const int incl = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int>());
    const int excl = incl - v;
    if (t < 255) {
        if (above + excl < width && above + incl >= width) {
            s_digit_above[0] = 255 - t;
            s_digit_above[1] = above + excl;
        }
    } else if (t == 255 && above + excl < width) {   // none of 255..1 reaches width: digit 0
        s_digit_above[0] = 0;
        s_digit_above[1] = above + excl;
    }
    sycl::group_barrier(grp);
}

// the reference top-k: 256 work-items, each over a contiguous run of blocks, one shared histogram per digit
sycl::event launch_topk_ref_impl(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                            int64_t cap, int32_t* ids) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> hist(sycl::range<1>(256), h);
        sycl::local_accessor<int, 1> s_digit_above(sycl::range<1>(2), h);
        h.parallel_for(sycl::nd_range<1>(size_t(nq) * TOPK_T, TOPK_T), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int64_t qi = int64_t(it.get_group(0));
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
            int32_t* out = ids + qi * cap;
            const int t = int(it.get_local_id(0));
            if (n_kv <= width) {   // everything is selected: the identity, ascending (uniform)
                for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = int32_t(j);
                return;
            }
            const float* sc = scores + qi * max_blocks;
            const int64_t nb = n_bid + 1;
            const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
            const int64_t b0 = int64_t(t) * per, b1 = (b0 + per < nb) ? b0 + per : nb;
            auto weight = [&](int64_t b) -> int { return b < n_bid ? R : int(n_kv - n_bid * R); };
            uint32_t prefix = 0;
            int above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
                sycl::group_barrier(grp);
                const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                for (int64_t b = b0; b < b1; ++b) {
                    const int w = weight(b);
                    if (w == 0) continue;
                    const uint32_t k = order_key(sc[b]);
                    if ((k & hi_mask) == (prefix & hi_mask)) local_atomic(hist[(k >> shift) & 255]).fetch_add(w);
                }
                sycl::group_barrier(grp);
                pick_digit(grp, t, hist[255 - (t & 255)], above, width, s_digit_above);
                prefix |= uint32_t(s_digit_above[0]) << shift;
                above = s_digit_above[1];
                sycl::group_barrier(grp);
            }
            const uint32_t thr = prefix;
            const int64_t eq_budget = width - above;
            int gt = 0, eq = 0;
            for (int64_t b = b0; b < b1; ++b) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = order_key(sc[b]);
                if (k > thr) gt += w;
                else if (k == thr) eq += w;
            }
            const int64_t eq_before = sycl::exclusive_scan_over_group(grp, eq, sycl::plus<int>());
            int64_t my_eq = eq_budget - eq_before;
            if (my_eq < 0) my_eq = 0;
            if (my_eq > eq) my_eq = eq;
            const int sel = gt + int(my_eq);
            int64_t wpos = sycl::exclusive_scan_over_group(grp, sel, sycl::plus<int>());
            int64_t eq_left = my_eq;
            for (int64_t b = b0; b < b1; ++b) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = order_key(sc[b]);
                if (k > thr) {
                    for (int c = 0; c < w; ++c) out[wpos++] = int32_t(b * R + c);
                } else if (k == thr) {
                    for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = int32_t(b * R + c);
                }
            }
        });
    });
}

}  // namespace detail

inline sycl::event launch_topk_ref_b70(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                       int64_t cap, int32_t* ids) {
    return detail::launch_topk_ref_impl(q, scores, steps, nq, max_blocks, cap, ids);
}

namespace detail {

inline sycl::event scores_rows4(sycl::queue& queue, const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks, float* scores) {
        const size_t rgx = size_t((max_blocks + SCORE_WARPS - 1) / SCORE_WARPS);
        const auto er = queue.parallel_for(
            sycl::nd_range<1>(rgx * SCORE_WARPS * WARP, SCORE_WARPS * WARP),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int lane = int(sg.get_local_linear_id());
                float qv[4][IDX_HEADS][4];
                for (int qi = 0; qi < 4; ++qi)
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float* q4 = q_idx + (qi < nq ? qi : 0) * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4;
                        qv[qi][h][0] = qi < nq ? q4[0] : 0.0f;
                        qv[qi][h][1] = qi < nq ? q4[1] : 0.0f;
                        qv[qi][h][2] = qi < nq ? q4[2] : 0.0f;
                        qv[qi][h][3] = qi < nq ? q4[3] : 0.0f;
                    }
                float dk[4];
                for (int j = 0; j < 4; ++j) dk[j] = dead[lane * 4 + j];
                const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
                int64_t top = 0;
                for (int q = 0; q < nq; ++q) { const int64_t nb = steps[q * kStepCount + kStepNBid]; top = nb > top ? nb : top; }
                const int64_t wstride = int64_t(it.get_group_range(0)) * SCORE_WARPS;
                for (int64_t b = int64_t(it.get_group(0)) * SCORE_WARPS + int64_t(sg.get_group_linear_id());
                     b <= top && b < max_blocks; b += wstride) {
                    const float* kp = pooled + b * IDX_DIM + lane * 4;
                    float kk[4];
                    for (int j = 0; j < 4; ++j) kk[j] = kp[j];
                    for (int qi = 0; qi < nq; ++qi) {
                        const int64_t n_bid = steps[qi * kStepCount + kStepNBid];
                        if (b > n_bid) continue;
                        const bool tail = b == n_bid;
                        float d[IDX_HEADS];
                        for (int h = 0; h < IDX_HEADS; ++h) {
                            const float* k4 = tail ? dk : kk;
                            d[h] = k4[0] * qv[qi][h][0] + k4[1] * qv[qi][h][1] + k4[2] * qv[qi][h][2] + k4[3] * qv[qi][h][3];
                        }
                        // reduce-scatter: after xor 16 the lane keeps heads {0,1} (bit 4 clear) or {2,3}; after xor 8 one head
                        float r2[2];
                        for (int i = 0; i < 2; ++i)
                            r2[i] = (hi16 ? d[i + 2] : d[i]) + sycl::permute_group_by_xor(sg, hi16 ? d[i] : d[i + 2], 16);
                        float r = (hi8 ? r2[1] : r2[0]) + sycl::permute_group_by_xor(sg, hi8 ? r2[0] : r2[1], 8);
                        r += sycl::permute_group_by_xor(sg, r, 4);
                        r += sycl::permute_group_by_xor(sg, r, 2);
                        r += sycl::permute_group_by_xor(sg, r, 1);
                        // lane 8h holds head h's full sum: gather to lane 0 and add the relus in head order, as the warp kernel
                        const float s1 = sycl::select_from_group(sg, r, 8u);
                        const float s2 = sycl::select_from_group(sg, r, 16u);
                        const float s3 = sycl::select_from_group(sg, r, 24u);
                        if (lane == 0) {
                            float score = 0.0f;
                            score += r > 0.0f ? r : 0.0f;
                            score += s1 > 0.0f ? s1 : 0.0f;
                            score += s2 > 0.0f ? s2 : 0.0f;
                            score += s3 > 0.0f ? s3 : 0.0f;
                            if (tail && steps[qi * kStepCount + kStepNKv] % R != 0) score += 1e9f;
                            scores[qi * max_blocks + b] = score;
                        }
                    }
                }
            });
    return er;
}

inline sycl::event scores_generic(sycl::queue& queue, const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t reach, float* scores) {
    const size_t gx = size_t((reach + SCORE_WARPS - 1) / SCORE_WARPS);
    const auto e = queue.parallel_for(
        sycl::nd_range<2>({size_t(nq), gx * SCORE_WARPS * WARP}, {1, SCORE_WARPS * WARP}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = int64_t(it.get_group(0));
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
            const int64_t b = int64_t(it.get_group(1)) * SCORE_WARPS + int64_t(sg.get_group_linear_id());
            if (b > n_bid || b >= max_blocks) return;   // uniform over the sub-group
            const int lane = int(sg.get_local_linear_id());
            const float* key = (b == n_bid) ? dead : pooled + b * IDX_DIM;
            const float* kp = key + lane * 4;
            const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* q4 = q + h * IDX_DIM;
                float d = kp[0] * q4[0] + kp[1] * q4[1] + kp[2] * q4[2] + kp[3] * q4[3];
                for (int o = 16; o > 0; o >>= 1) d += sycl::permute_group_by_xor(sg, d, o);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && n_kv % R != 0) score += 1e9f;
                scores[qi * max_blocks + b] = score;
            }
        });
    return e;
}

inline sycl::event scores_rows_generic(sycl::queue& queue, const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks, float* scores) {
    const size_t gx = size_t((max_blocks + SCORE_WARPS - 1) / SCORE_WARPS);
    const auto e = queue.parallel_for(
        sycl::nd_range<1>(gx * (size_t) (SCORE_WARPS * WARP), (size_t) (SCORE_WARPS * WARP)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t b = int64_t(it.get_group(0)) * SCORE_WARPS + int64_t(sg.get_group_linear_id());
            const int64_t top = steps[(nq - 1) * kStepCount + kStepNBid];   // the last row's: the largest
            if (b > top || b >= max_blocks) return;   // uniform over the sub-group
            const int lane = int(sg.get_local_linear_id());
            const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
            const float* kpool = pooled + b * IDX_DIM + (ptrdiff_t) lane * 4;
            float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
            if (b < top) { k0 = kpool[0]; k1 = kpool[1]; k2 = kpool[2]; k3 = kpool[3]; }   // a completed block's key
            for (int64_t qi = 0; qi < nq; ++qi) {
                const int32_t* st = steps + qi * kStepCount;
                const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
                if (b > n_bid) continue;   // uniform
                float kp0 = k0, kp1 = k1, kp2 = k2, kp3 = k3;
                if (b == n_bid) {   // this row's tail block: the dead key
                    const float* kd = dead + (ptrdiff_t) lane * 4;
                    kp0 = kd[0]; kp1 = kd[1]; kp2 = kd[2]; kp3 = kd[3];
                }
                const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + (ptrdiff_t) lane * 4;
                float d[IDX_HEADS];
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float* q4 = q + (ptrdiff_t) h * IDX_DIM;
                    d[h] = kp0 * q4[0] + kp1 * q4[1] + kp2 * q4[2] + kp3 * q4[3];   // qsa_block_scores' expression
                }
                // qsa_block_scores sums each head over the lanes by xor 16, 8, 4, 2, 1.  The same pairs here, with the
                // heads spread: at 16 the low half keeps heads 0 and 1 and the high half 2 and 3, at 8 one head a
                // lane, then 4, 2, 1 - every partial sum is the same two operands (a + b == b + a), so the same bits
                const float s0 = sycl::permute_group_by_xor(sg, hi16 ? d[0] : d[2], 16);
                const float s1 = sycl::permute_group_by_xor(sg, hi16 ? d[1] : d[3], 16);
                const float a0 = (hi16 ? d[2] : d[0]) + s0, a1 = (hi16 ? d[3] : d[1]) + s1;
                const float s2 = sycl::permute_group_by_xor(sg, hi8 ? a0 : a1, 8);
                float c = (hi8 ? a1 : a0) + s2;   // head (hi16 ? 2 : 0) + (hi8 ? 1 : 0)
                for (int o = 4; o > 0; o >>= 1) c += sycl::permute_group_by_xor(sg, c, o);
                const float e1 = sycl::select_from_group(sg, c, 8), e2 = sycl::select_from_group(sg, c, 16),
                            e3 = sycl::select_from_group(sg, c, 24);
                if (lane == 0) {
                    float score = 0.0f;
                    score += c > 0.0f ? c : 0.0f;
                    score += e1 > 0.0f ? e1 : 0.0f;
                    score += e2 > 0.0f ? e2 : 0.0f;
                    score += e3 > 0.0f ? e3 : 0.0f;
                    if (b == n_bid && n_kv % R != 0) score += 1e9f;
                    scores[qi * max_blocks + b] = score;
                }
            }
        });
    return e;
}

}  // namespace detail

inline sycl::event launch_scores_rows4_b70(sycl::queue& queue, const float* pooled, const float* dead, const float* q_idx,
                                           const int32_t* steps, int64_t nq, int64_t max_blocks, float* scores) {
    return detail::scores_rows4(queue, pooled, dead, q_idx, steps, nq, max_blocks, scores);
}
inline sycl::event launch_scores_generic_b70(sycl::queue& queue, const float* pooled, const float* dead, const float* q_idx,
                                             const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t reach, float* scores) {
    return detail::scores_generic(queue, pooled, dead, q_idx, steps, nq, max_blocks, reach, scores);
}
inline sycl::event launch_scores_rows_generic_b70(sycl::queue& queue, const float* pooled, const float* dead, const float* q_idx,
                                                  const int32_t* steps, int64_t nq, int64_t max_blocks, float* scores) {
    return detail::scores_rows_generic(queue, pooled, dead, q_idx, steps, nq, max_blocks, scores);
}

}  // namespace own::qsa_sel_ext
