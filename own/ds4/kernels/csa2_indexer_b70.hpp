// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/csa2_indexer_b70.hpp - Xe2 SYCL CSA2 Hierarchical Sparse Indexer:
//   * FP4 E2M1 + UE8M0 indexer_k SIMD16 register-shuffle decode (0 B SLM for LUT)
//   * P0-1: NO SWA exclusion mask (n_vis = (pos + 1) / compress_ratio); L20 latest block +1e30f Pin
//   * P0-8: score(j) = sum_{h=0..H-1} max(0, dot(iq[h], ik[j])) * iw[h]
//   * 3-pass (11b + 11b + 10b) exact O(N) GPU-resident radix histogram Top-K in SLM (< 16 KB SLM, 0 host sync)
//   * Supports Full (all visible), Coarse L20 block-8 top-2048, and Reindex/Reuse candidate-block scoring.
//   * Zero `#pragma clang fp contract(off)` and zero `h.depends_on(ev)` (in-order queue).
#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>

#include "fp4_e2m1_common_b70.hpp"
#include "csa2_kv_fp4_b70.hpp"
#include "../memory/ds4_tree_spec.hpp"

namespace archi_own::ds4_sycl {

namespace detail_csa2_idx {

/// Order-preserving bijection from IEEE-754 float32 to uint32 (larger float -> larger uint32).
inline uint32_t f32_to_sortable_u32(float v) noexcept {
    const uint32_t u = sycl::bit_cast<uint32_t>(v);
    const uint32_t mask = (uint32_t) (-((int32_t) (u >> 31))) | 0x80000000u;
    return u ^ mask;
}

/// Compute Indexer scores for all visible entries j in [0, n_vis(t)) for T query tokens.
/// Each SIMD16 subgroup computes 1 entry j for 1 token t:
///   * lane 0..15 loads 8 elements of 128d indexer_k[j] (4 groups x 32 elems -> 2 elems/lane/group)
///   * Register-shuffle E2M1 decode via `select_from_group` (0 B SLM), cached in 8 floats in registers!
///   * Loops over h = 0..H_idx-1 (32 heads): dot(iq[t, h], k_reg), ReLU, multiply by iw[t, h], accumulate.
struct IndexerScoreAllKernel {
    const float* iq;             // [T, H_idx, 128]
    const float* iw;             // [T, H_idx]  (already scaled by 1 / sqrt(H_idx * 128) == 1/64)
    const uint8_t* idx_k_data;   // [max_entries, 64]
    const uint8_t* idx_k_scale;  // [max_entries, 4]
    float* out_scores;           // [T, score_stride]
    uint32_t T;
    uint32_t H_idx;              // 32
    uint32_t score_stride;       // >= max_n_vis
    int32_t pos0;
    int32_t compress_ratio;      // 2 (L02/08/14) or 1 (L20)
    archi_own::ds4_tree::Ds4TreeKvVis kv_vis{};

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t j = (uint32_t) (it.get_global_id(1) / 16u);
        if (t >= T) return;

        bool visible = false;
        if (kv_vis.active != 0u) {
            visible = archi_own::ds4_tree::tree_kv_entry_visible(kv_vis, t, (int32_t) j);
        } else {
            const int32_t n_vis = (pos0 + (int32_t) t + 1) / compress_ratio;
            visible = ((int32_t) j < n_vis);
        }
        if (!visible) {
            if (j < score_stride && lane == 0u) {
                out_scores[(size_t) t * score_stride + j] = -1e30f;
            }
            return;
        }

        // Decode 128d indexer_k[j] into 8 registers per lane (2 elements per group x 4 groups of 32).
        const float lut_val = ds4_fp4::e2m1_lut_lane(lane);
        const uint8_t* kdata = idx_k_data + (size_t) j * 64u;
        const uint8_t* kscale = idx_k_scale + (size_t) j * 4u;
        float k0[4], k1[4];
        for (uint32_t g = 0; g < 4u; ++g) {
            const float sc = ds4_fp4::ue8m0_to_f32(kscale[g]);
            const uint8_t packed = kdata[g * 16u + lane];
            k0[g] = ds4_fp4::e2m1_decode_sg16(sg, lut_val, packed & 0xFu) * sc;
            k1[g] = ds4_fp4::e2m1_decode_sg16(sg, lut_val, (packed >> 4) & 0xFu) * sc;
        }

        const float* iq_t = iq + (size_t) t * H_idx * 128u;
        const float* iw_t = iw + (size_t) t * H_idx;
        float total = 0.0f;
        for (uint32_t h = 0; h < H_idx; ++h) {
            const float* qh = iq_t + (size_t) h * 128u;
            float part = 0.0f;
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t off = g * 32u + 2u * lane;
                part = sycl::fma(qh[off], k0[g], part);
                part = sycl::fma(qh[off + 1u], k1[g], part);
            }
            const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            if (dot > 0.0f) {
                total = sycl::fma(dot, iw_t[h], total);
            }
        }
        if (lane == 0u) {
            out_scores[(size_t) t * score_stride + j] = total;
        }
    }
};

/// Compute Indexer scores only over entries inside candidate blocks `cand_blocks[t, 0..n_cand_blocks-1]`.
/// Produces `out_scores[t, m]` and `out_entry_ids[t, m]` for `m = b_i * block_size + off`.
struct IndexerScoreCandidatesKernel {
    const float* iq;             // [T, H_idx, 128]
    const float* iw;             // [T, H_idx]
    const uint8_t* idx_k_data;   // [max_entries, 64]
    const uint8_t* idx_k_scale;  // [max_entries, 4]
    const int32_t* cand_blocks;  // [T, cand_stride]
    float* out_scores;           // [T, max_cands]
    int32_t* out_entry_ids;      // [T, max_cands]
    uint32_t T;
    uint32_t H_idx;
    uint32_t n_cand_blocks;
    uint32_t cand_stride;
    uint32_t block_size;         // 8
    int32_t pos0;
    int32_t compress_ratio;
    archi_own::ds4_tree::Ds4TreeKvVis kv_vis{};

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t m = (uint32_t) (it.get_global_id(1) / 16u);
        const uint32_t max_cands = n_cand_blocks * block_size;
        if (t >= T || m >= max_cands) return;

        const uint32_t bi = m / block_size;
        const uint32_t bo = m % block_size;
        const int32_t blk = cand_blocks[(size_t) t * cand_stride + bi];
        const int32_t lj = (blk >= 0) ? (blk * (int32_t) block_size + (int32_t) bo) : -1;
        int32_t j = lj;
        bool visible = false;
        if (kv_vis.active != 0u) {
            j = archi_own::ds4_tree::tree_kv_logical_to_phys(kv_vis, t, lj);
            visible = (j >= 0);
        } else {
            const int32_t n_vis = (pos0 + (int32_t) t + 1) / compress_ratio;
            visible = (j >= 0 && j < n_vis);
        }
        if (!visible) {
            if (lane == 0u) {
                out_scores[(size_t) t * max_cands + m] = -1e30f;
                out_entry_ids[(size_t) t * max_cands + m] = -1;
            }
            return;
        }

        const float lut_val = ds4_fp4::e2m1_lut_lane(lane);
        const uint8_t* kdata = idx_k_data + (size_t) j * 64u;
        const uint8_t* kscale = idx_k_scale + (size_t) j * 4u;
        float k0[4], k1[4];
        for (uint32_t g = 0; g < 4u; ++g) {
            const float sc = ds4_fp4::ue8m0_to_f32(kscale[g]);
            const uint8_t packed = kdata[g * 16u + lane];
            k0[g] = ds4_fp4::e2m1_decode_sg16(sg, lut_val, packed & 0xFu) * sc;
            k1[g] = ds4_fp4::e2m1_decode_sg16(sg, lut_val, (packed >> 4) & 0xFu) * sc;
        }

        const float* iq_t = iq + (size_t) t * H_idx * 128u;
        const float* iw_t = iw + (size_t) t * H_idx;
        float total = 0.0f;
        for (uint32_t h = 0; h < H_idx; ++h) {
            const float* qh = iq_t + (size_t) h * 128u;
            float part = 0.0f;
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t off = g * 32u + 2u * lane;
                part = sycl::fma(qh[off], k0[g], part);
                part = sycl::fma(qh[off + 1u], k1[g], part);
            }
            const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            if (dot > 0.0f) {
                total = sycl::fma(dot, iw_t[h], total);
            }
        }
        if (lane == 0u) {
            out_scores[(size_t) t * max_cands + m] = total;
            out_entry_ids[(size_t) t * max_cands + m] = j;
        }
    }
};

/// Compute block-max scores over `block_size` (8) consecutive entries and apply P0-1 latest-block +1e30f Pin.
struct IndexerBlockMaxKernel {
    const float* entry_scores;   // [T, score_stride]
    float* blk_scores;           // [T, blk_stride]
    uint32_t T;
    uint32_t score_stride;
    uint32_t blk_stride;
    uint32_t block_size;         // 8
    int32_t pos0;
    int32_t compress_ratio;      // 1 for L20
    archi_own::ds4_tree::Ds4TreeKvVis kv_vis{};

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t b = (uint32_t) it.get_global_id(1);
        if (t >= T || b >= blk_stride) return;

        const int32_t n_vis = (kv_vis.active != 0u)
                                  ? (archi_own::ds4_tree::tree_kv_max_logical_entry(kv_vis, t) + 1)
                                  : ((pos0 + (int32_t) t + 1) / compress_ratio);
        const int32_t n_blocks = (n_vis > 0) ? ((n_vis + (int32_t) block_size - 1) / (int32_t) block_size) : 0;
        if ((int32_t) b >= n_blocks) {
            blk_scores[(size_t) t * blk_stride + b] = -1e30f;
            return;
        }
        const int32_t j0 = (int32_t) (b * block_size);
        const int32_t j1 = (j0 + (int32_t) block_size < n_vis) ? (j0 + (int32_t) block_size) : n_vis;
        const float* row = entry_scores + (size_t) t * score_stride;
        float mx = -1e30f;
        for (int32_t lj = j0; lj < j1; ++lj) {
            const int32_t phys_j = (kv_vis.active != 0u)
                                       ? archi_own::ds4_tree::tree_kv_logical_to_phys(kv_vis, t, lj)
                                       : lj;
            if (phys_j < 0) continue;
            const float s = row[phys_j];
            if (s > mx) mx = s;
        }
        // P0-1: Latest block Pin (+1e30f) guarantees the newest partially filled block survives coarse pruning.
        if ((int32_t) b == n_blocks - 1) {
            mx += 1e30f;
        }
        blk_scores[(size_t) t * blk_stride + b] = mx;
    }
};

/// Gather precomputed entry scores for coarse-selected blocks (`cand_blocks[t, 0..K_blk-1]`) into contiguous arrays
/// `[T, K_blk * block_size]` for fine Top-K selection (avoids rescoring on L20!).
struct IndexerGatherBlockScoresKernel {
    const float* entry_scores;   // [T, score_stride]
    const int32_t* cand_blocks;  // [T, K_blk]
    float* out_scores;           // [T, K_blk * block_size]
    int32_t* out_entry_ids;      // [T, K_blk * block_size]
    uint32_t T;
    uint32_t score_stride;
    uint32_t K_blk;
    uint32_t block_size;
    int32_t pos0;
    int32_t compress_ratio;
    archi_own::ds4_tree::Ds4TreeKvVis kv_vis{};

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t m = (uint32_t) it.get_global_id(1);
        const uint32_t max_cands = K_blk * block_size;
        if (t >= T || m >= max_cands) return;

        const uint32_t bi = m / block_size;
        const uint32_t bo = m % block_size;
        const int32_t blk = cand_blocks[(size_t) t * K_blk + bi];
        const int32_t lj = (blk >= 0) ? (blk * (int32_t) block_size + (int32_t) bo) : -1;
        int32_t j = lj;
        bool visible = false;
        if (kv_vis.active != 0u) {
            j = archi_own::ds4_tree::tree_kv_logical_to_phys(kv_vis, t, lj);
            visible = (j >= 0);
        } else {
            const int32_t n_vis = (pos0 + (int32_t) t + 1) / compress_ratio;
            visible = (j >= 0 && j < n_vis);
        }
        if (!visible) {
            out_scores[(size_t) t * max_cands + m] = -1e30f;
            out_entry_ids[(size_t) t * max_cands + m] = -1;
        } else {
            out_scores[(size_t) t * max_cands + m] = entry_scores[(size_t) t * score_stride + j];
            out_entry_ids[(size_t) t * max_cands + m] = j;
        }
    }
};

/// Exact O(N) GPU-resident Top-K via 3-pass (11b + 11b + 10b) radix histogram in SLM (8 KB histogram).
///   * 1 work-group (256 work-items) per query row `t`.
///   * Input: `scores[t, 0..N_valid(t)-1]`, optional `in_ids[t, i]` (if nullptr, id == i; if id < 0, skipped).
///   * Output: `out_ids[t, 0..K-1]` and `out_counts[t]` (= min(valid_count, K)).
///   * Tie-breaking: strictly matches CPU `partial_sort` (higher score first; for equal score, lower index i first).
struct RadixTopKGpuKernel {
    const float* scores;         // [T, in_stride]
    const int32_t* in_ids;       // optional [T, in_stride] (nullptr -> identity i)
    int32_t* out_ids;            // [T, K]
    int32_t* out_counts;         // [T]
    uint32_t T;
    uint32_t in_stride;
    uint32_t K;
    int32_t pos0;
    int32_t count_mode;          // 0 = fixed_n; 1 = (pos+1)/ratio; 2 = ceil(((pos+1)/ratio)/block_size)
    int32_t compress_ratio;
    uint32_t block_size;
    uint32_t fixed_n;
    int32_t sort_asc;                        // 1 = sort output IDs ascending via in-SLM Bitonic sort (K <= 2048, power of 2)
    archi_own::ds4_tree::Ds4TreeKvVis kv_vis{};  // Phase XT-7B: when active && count_mode==1, filters identity entries by tree visibility
    sycl::local_accessor<uint32_t, 1> hist;  // [2048] (8 KB; reused as Bitonic sort buffer after Emit!)
    sycl::local_accessor<uint32_t, 1> meta;  // [16]: [0]=b1,[1]=rem1,[2]=b2,[3]=rem2,[4]=thresh,[5]=gt_cnt,[6]=eq_rem,[7]=valid_cnt,[8]=write_pos

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();

        const bool filter_tree_id = (kv_vis.active != 0u && count_mode == 1 && in_ids == nullptr);
        uint32_t N = fixed_n;
        if (count_mode == 1) {
            if (kv_vis.active != 0u) {
                N = kv_vis.base_ent + kv_vis.n_tmp;
            } else {
                const int32_t nv = (pos0 + (int32_t) t + 1) / compress_ratio;
                N = (nv > 0) ? (uint32_t) nv : 0u;
            }
        } else if (count_mode == 2) {
            const int32_t nv = (kv_vis.active != 0u)
                                   ? (archi_own::ds4_tree::tree_kv_max_logical_entry(kv_vis, t) + 1)
                                   : ((pos0 + (int32_t) t + 1) / compress_ratio);
            N = (nv > 0) ? (uint32_t) ((nv + (int32_t) block_size - 1) / (int32_t) block_size) : 0u;
        }
        if (N > in_stride) N = in_stride;

        const float* row_s = scores + (size_t) t * in_stride;
        const int32_t* row_id = (in_ids != nullptr) ? (in_ids + (size_t) t * in_stride) : nullptr;
        int32_t* dst = out_ids + (size_t) t * K;

        // Fast path: if all items fit without pruning (N <= K and no invalid filter needed).
        if (row_id == nullptr && N <= K) {
            if (!filter_tree_id) {
                for (uint32_t i = lid; i < N; i += lsz) dst[i] = (int32_t) i;
                for (uint32_t i = N + lid; i < K; i += lsz) dst[i] = -1;
                if (lid == 0u) out_counts[t] = (int32_t) N;
                return;
            }
            // Tree fast path: emit [0..base_ent-1] in parallel, then visible temporary slots in ascending order.
            const uint32_t be = (kv_vis.base_ent < N) ? kv_vis.base_ent : N;
            for (uint32_t i = lid; i < be; i += lsz) dst[i] = (int32_t) i;
            if (lid == 0u) {
                uint32_t wp = be;
                for (uint32_t k = 0u; k < kv_vis.n_tmp && (be + k) < N; ++k) {
                    if (t < archi_own::ds4_tree::kMaxTreeNodes && ((kv_vis.node_tmp_mask[t] >> k) & 1u) != 0u) {
                        if (wp < K) dst[wp++] = (int32_t) (be + k);
                    }
                }
                meta[0] = wp;
                out_counts[t] = (int32_t) wp;
            }
            sycl::group_barrier(grp);
            const uint32_t wp_tot = meta[0];
            for (uint32_t i = wp_tot + lid; i < K; i += lsz) dst[i] = -1;
            return;
        }

        // Count valid items (skip id < 0 when in_ids != nullptr, or invisible tree entries when filter_tree_id).
        if (lid < 16u) meta[lid] = 0u;
        for (uint32_t b = lid; b < 2048u; b += lsz) hist[b] = 0u;
        sycl::group_barrier(grp);

        // ---- Pass 1: top 11 bits [31..21] ----
        uint32_t local_valid = 0u;
        for (uint32_t i = lid; i < N; i += lsz) {
            if (row_id != nullptr && row_id[i] < 0) continue;
            if (filter_tree_id && !archi_own::ds4_tree::tree_kv_entry_visible(kv_vis, t, (int32_t) i)) continue;
            ++local_valid;
            const uint32_t u = f32_to_sortable_u32(row_s[i]);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>
                ah(hist[u >> 21]);
            ah.fetch_add(1u);
        }
        {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>
                av(meta[7]);
            av.fetch_add(local_valid);
        }
        sycl::group_barrier(grp);

        const uint32_t valid_cnt = meta[7];
        if (valid_cnt <= K) {
            // Copy all valid items directly.
            if (lid == 0u) {
                uint32_t wp = 0u;
                for (uint32_t i = 0u; i < N; ++i) {
                    if (filter_tree_id && !archi_own::ds4_tree::tree_kv_entry_visible(kv_vis, t, (int32_t) i)) continue;
                    const int32_t id = (row_id != nullptr) ? row_id[i] : (int32_t) i;
                    if (id >= 0) dst[wp++] = id;
                }
                while (wp < K) dst[wp++] = -1;
                out_counts[t] = (int32_t) valid_cnt;
            }
            return;
        }

        // Find threshold bucket b1 in Pass 1 (single thread over 2048 buckets: ~2 us in SLM).
        if (lid == 0u) {
            uint32_t acc = 0u;
            uint32_t b1 = 0u;
            for (int32_t b = 2047; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= K) {
                    b1 = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            meta[0] = b1;
            meta[1] = K - acc;  // remaining needed inside bucket b1
        }
        sycl::group_barrier(grp);
        const uint32_t b1 = meta[0];
        const uint32_t rem1 = meta[1];

        // ---- Pass 2: middle 11 bits [20..10] within bucket b1 ----
        for (uint32_t b = lid; b < 2048u; b += lsz) hist[b] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t i = lid; i < N; i += lsz) {
            if (row_id != nullptr && row_id[i] < 0) continue;
            if (filter_tree_id && !archi_own::ds4_tree::tree_kv_entry_visible(kv_vis, t, (int32_t) i)) continue;
            const uint32_t u = f32_to_sortable_u32(row_s[i]);
            if ((u >> 21) == b1) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    ah(hist[(u >> 10) & 0x7FFu]);
                ah.fetch_add(1u);
            }
        }
        sycl::group_barrier(grp);

        if (lid == 0u) {
            uint32_t acc = 0u;
            uint32_t b2 = 0u;
            for (int32_t b = 2047; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= rem1) {
                    b2 = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            meta[2] = b2;
            meta[3] = rem1 - acc;
        }
        sycl::group_barrier(grp);
        const uint32_t b2 = meta[2];
        const uint32_t rem2 = meta[3];
        const uint32_t prefix22 = (b1 << 11) | b2;

        // ---- Pass 3: bottom 10 bits [9..0] within (b1, b2) ----
        for (uint32_t b = lid; b < 1024u; b += lsz) hist[b] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t i = lid; i < N; i += lsz) {
            if (row_id != nullptr && row_id[i] < 0) continue;
            if (filter_tree_id && !archi_own::ds4_tree::tree_kv_entry_visible(kv_vis, t, (int32_t) i)) continue;
            const uint32_t u = f32_to_sortable_u32(row_s[i]);
            if ((u >> 10) == prefix22) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    ah(hist[u & 0x3FFu]);
                ah.fetch_add(1u);
            }
        }
        sycl::group_barrier(grp);

        if (lid == 0u) {
            uint32_t acc = 0u;
            uint32_t b3 = 0u;
            for (int32_t b = 1023; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= rem2) {
                    b3 = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            const uint32_t thresh = (prefix22 << 10) | b3;
            const uint32_t eq_need = rem2 - acc;
            meta[4] = thresh;
            meta[5] = K - eq_need;  // exact count of elements strictly > thresh
            meta[6] = eq_need;      // exact count of elements == thresh to take (lowest index first)
            meta[8] = 0u;           // atomic write cursor for strictly > thresh
            out_counts[t] = (int32_t) K;
        }
        sycl::group_barrier(grp);

        const uint32_t thresh = meta[4];
        const uint32_t gt_cnt = meta[5];
        const uint32_t eq_need = meta[6];

        // ---- Emit pass 1: all elements strictly > thresh in parallel ----
        for (uint32_t i = lid; i < N; i += lsz) {
            if (filter_tree_id && !archi_own::ds4_tree::tree_kv_entry_visible(kv_vis, t, (int32_t) i)) continue;
            const int32_t id = (row_id != nullptr) ? row_id[i] : (int32_t) i;
            if (id < 0) continue;
            const uint32_t u = f32_to_sortable_u32(row_s[i]);
            if (u > thresh) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    aw(meta[8]);
                const uint32_t slot = aw.fetch_add(1u);
                if (slot < K) dst[slot] = id;
            }
        }
        sycl::group_barrier(grp);

        // ---- Emit pass 2: deterministic lowest-index tie-break for elements == thresh ----
        if (lid == 0u && eq_need > 0u) {
            uint32_t wp = gt_cnt;
            uint32_t taken = 0u;
            for (uint32_t i = 0u; i < N && taken < eq_need; ++i) {
                if (filter_tree_id && !archi_own::ds4_tree::tree_kv_entry_visible(kv_vis, t, (int32_t) i)) continue;
                const int32_t id = (row_id != nullptr) ? row_id[i] : (int32_t) i;
                if (id < 0) continue;
                const uint32_t u = f32_to_sortable_u32(row_s[i]);
                if (u == thresh) {
                    if (wp < K) dst[wp++] = id;
                    ++taken;
                }
            }
        }
        sycl::group_barrier(grp);

        // ---- Optional in-SLM Bitonic sort ascending (reuses hist[2048] = 8 KB, 0 extra SLM) ----
        // Guarantees deterministic ascending block/entry ID order across Coarse -> Fine/Reindex tie-breaks
        // (matching CPU partial_sort even under massive ReLU 0.0f ties) and contiguous memory access!
        if (sort_asc != 0 && K > 1u && K <= 2048u) {
            uint32_t P = 1u;
            while (P < K) P <<= 1u;
            for (uint32_t i = lid; i < P; i += lsz) {
                const int32_t v = (i < K) ? dst[i] : -1;
                hist[i] = (v >= 0) ? (uint32_t) v : 0x7FFFFFFFu;
            }
            sycl::group_barrier(grp);
            const uint32_t half_P = P >> 1u;
            for (uint32_t size = 2u; size <= P; size <<= 1u) {
                for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
                    for (uint32_t pair = lid; pair < half_P; pair += lsz) {
                        const uint32_t pos = ((pair / stride) * (stride << 1u)) + (pair % stride);
                        const uint32_t partner = pos + stride;
                        const bool ascending = ((pos & size) == 0u);
                        const uint32_t a = hist[pos];
                        const uint32_t b = hist[partner];
                        if ((a > b) == ascending) {
                            hist[pos] = b;
                            hist[partner] = a;
                        }
                    }
                    sycl::group_barrier(grp);
                }
            }
            for (uint32_t i = lid; i < K; i += lsz) {
                const uint32_t v = hist[i];
                dst[i] = (v == 0x7FFFFFFFu) ? -1 : (int32_t) v;
            }
        }
    }
};

}  // namespace detail_csa2_idx

inline void launch_indexer_score_all(sycl::queue& q, const float* iq, const float* iw,
                                     const Csa2SourceKvCache& cache, float* out_scores,
                                     uint32_t T, uint32_t H_idx, uint32_t score_stride,
                                     int32_t pos0, int32_t compress_ratio,
                                     archi_own::ds4_tree::Ds4TreeKvVis kv_vis = {}) {
    if (T == 0u || score_stride == 0u) return;
    const size_t wg_j = 256;  // 16 subgroups of 16 -> 16 entries per work-group
    const size_t total_j = (size_t) score_stride * 16u;
    const size_t gs_j = (total_j + wg_j - 1u) / wg_j * wg_j;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) T, gs_j}, {1, wg_j}),
                       detail_csa2_idx::IndexerScoreAllKernel{iq, iw, cache.idx_k_data, cache.idx_k_scale,
                                                              out_scores, T, H_idx, score_stride, pos0, compress_ratio,
                                                              kv_vis});
    });
}

inline void launch_indexer_score_candidates(sycl::queue& q, const float* iq, const float* iw,
                                            const Csa2SourceKvCache& cache, const int32_t* cand_blocks,
                                            float* out_scores, int32_t* out_entry_ids,
                                            uint32_t T, uint32_t H_idx, uint32_t n_cand_blocks,
                                            uint32_t cand_stride, uint32_t block_size,
                                            int32_t pos0, int32_t compress_ratio,
                                            archi_own::ds4_tree::Ds4TreeKvVis kv_vis = {}) {
    if (T == 0u || n_cand_blocks == 0u) return;
    const uint32_t max_cands = n_cand_blocks * block_size;
    const size_t wg_j = 256;
    const size_t total_j = (size_t) max_cands * 16u;
    const size_t gs_j = (total_j + wg_j - 1u) / wg_j * wg_j;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) T, gs_j}, {1, wg_j}),
                       detail_csa2_idx::IndexerScoreCandidatesKernel{
                           iq, iw, cache.idx_k_data, cache.idx_k_scale, cand_blocks,
                           out_scores, out_entry_ids, T, H_idx, n_cand_blocks, cand_stride, block_size, pos0, compress_ratio,
                           kv_vis});
    });
}

inline void launch_indexer_block_max(sycl::queue& q, const float* entry_scores, float* blk_scores,
                                     uint32_t T, uint32_t score_stride, uint32_t blk_stride,
                                     uint32_t block_size, int32_t pos0, int32_t compress_ratio,
                                     archi_own::ds4_tree::Ds4TreeKvVis kv_vis = {}) {
    if (T == 0u || blk_stride == 0u) return;
    const size_t wg = 128;
    const size_t gs = ((size_t) blk_stride + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) T, gs}, {1, wg}),
                       detail_csa2_idx::IndexerBlockMaxKernel{entry_scores, blk_scores, T, score_stride, blk_stride,
                                                              block_size, pos0, compress_ratio, kv_vis});
    });
}

inline void launch_indexer_gather_block_scores(sycl::queue& q, const float* entry_scores, const int32_t* cand_blocks,
                                               float* out_scores, int32_t* out_entry_ids,
                                               uint32_t T, uint32_t score_stride, uint32_t K_blk,
                                               uint32_t block_size, int32_t pos0, int32_t compress_ratio,
                                               archi_own::ds4_tree::Ds4TreeKvVis kv_vis = {}) {
    if (T == 0u || K_blk == 0u) return;
    const uint32_t max_cands = K_blk * block_size;
    const size_t wg = 256;
    const size_t gs = ((size_t) max_cands + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) T, gs}, {1, wg}),
                       detail_csa2_idx::IndexerGatherBlockScoresKernel{entry_scores, cand_blocks, out_scores,
                                                                       out_entry_ids, T, score_stride, K_blk,
                                                                       block_size, pos0, compress_ratio, kv_vis});
    });
}

/// GPU-resident O(N) Radix Top-K.
///   * count_mode: 0 = fixed_n; 1 = (pos+1)/ratio; 2 = ceil(((pos+1)/ratio)/block_size).
///   * sort_asc: if true (and K <= 2048), sorts emitted IDs in ascending order via in-SLM Bitonic sort.
inline void launch_radix_topk_gpu(sycl::queue& q, const float* scores, const int32_t* in_ids,
                                  int32_t* out_ids, int32_t* out_counts,
                                  uint32_t T, uint32_t in_stride, uint32_t K,
                                  int32_t pos0, int32_t count_mode, int32_t compress_ratio,
                                  uint32_t block_size, uint32_t fixed_n, bool sort_asc = false,
                                  archi_own::ds4_tree::Ds4TreeKvVis kv_vis = {}) {
    if (T == 0u || K == 0u) return;
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(2048, h);
        sycl::local_accessor<uint32_t, 1> meta(16, h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_csa2_idx::RadixTopKGpuKernel{scores, in_ids, out_ids, out_counts,
                                                           T, in_stride, K, pos0, count_mode,
                                                           compress_ratio, block_size, fixed_n,
                                                           sort_asc ? 1 : 0, kv_vis, hist, meta});
    });
}

}  // namespace archi_own::ds4_sycl
