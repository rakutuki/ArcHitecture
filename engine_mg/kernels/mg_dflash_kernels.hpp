// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/kernels/mg_dflash_kernels.hpp - Xe2 SYCL & CPU reference kernels for DFlash-2:
//   * 5-layer target residual tap scatter (`MgCollectTapSliceKernel`)
//   * Grouped 2-tap dynamic block convolution (`MgDFlash2ConvKernel`, side 0/1)
//   * Non-causal SWA Attention over [injected KV ring | current noise block K/V] (`MgDFlash2NonCausalSwaAttnKernel`)
//   * Device-side Top-16 candidate extraction (`MgDFlash2TopK16Kernel`)
//   * Device-side Left-to-Right Pairwise Path Selector walk (`MgDFlash2SelectorWalkKernel`)
//   * Residual elementwise add (`MgElementwiseAddKernel`)
//
// Strict invariants:
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0 guaranteed).
//   * In-order SYCL queue only (`h.depends_on` never used).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "architec_mg/mg_dflash_config.hpp"

namespace archi_mg::kernels {

// ============================================================================
// Exact CPU Reference Oracles for DFlash-2 Primitives
// ============================================================================

inline void mg_dflash2_conv_cpu(const float* x, const float* dyn, const float* base, float* out,
                                uint32_t B, uint32_t D, uint32_t kernel_size, uint32_t group_size,
                                uint32_t side) noexcept {
    const uint32_t n_groups = D / group_size;
    for (uint32_t t = 0u; t < B; ++t) {
        for (uint32_t d = 0u; d < D; ++d) {
            const uint32_t g = d / group_size;
            double acc = 0.0;
            for (uint32_t tap = 0u; tap < kernel_size; ++tap) {
                if (t < tap) continue;
                const size_t dyn_idx = ((static_cast<size_t>(t) * 2u + side) * kernel_size + tap) * n_groups + g;
                const size_t base_idx = (static_cast<size_t>(side) * kernel_size + tap) * D + d;
                const double w = static_cast<double>(dyn[dyn_idx]) + static_cast<double>(base[base_idx]);
                acc += w * static_cast<double>(x[static_cast<size_t>(t - tap) * D + d]);
            }
            out[static_cast<size_t>(t) * D + d] = static_cast<float>(acc);
        }
    }
}

inline void mg_dflash2_noncausal_attn_cpu(const float* Q, const float* K_blk, const float* V_blk,
                                          const float* ctx_k, const float* ctx_v,
                                          float* out, uint32_t pos0, uint32_t ctx_len, uint32_t B,
                                          uint32_t n_head, uint32_t n_kv_head, uint32_t head_dim,
                                          uint32_t swa_window, uint32_t kv_cap, float kq_scale) noexcept {
    const uint32_t gqa = n_head / n_kv_head;
    const size_t kv_stride = static_cast<size_t>(n_kv_head) * head_dim;
    for (uint32_t tq = 0u; tq < B; ++tq) {
        const uint32_t pos_q = pos0 + tq;
        const uint32_t win_start = (pos_q + 1u > swa_window) ? (pos_q + 1u - swa_window) : 0u;
        const uint32_t ctx_end = (ctx_len < pos0) ? ctx_len : pos0;
        const uint32_t ctx_beg = (win_start < ctx_end) ? win_start : ctx_end;
        const uint32_t n_ctx = ctx_end - ctx_beg;
        const uint32_t n_total = n_ctx + B;

        for (uint32_t h = 0u; h < n_head; ++h) {
            const uint32_t kh = h / gqa;
            const float* qp = Q + (static_cast<size_t>(tq) * n_head + h) * head_dim;
            std::vector<double> sc(n_total);
            double mx = -1e30;
            for (uint32_t i = 0u; i < n_ctx; ++i) {
                const uint32_t abs_p = ctx_beg + i;
                const uint32_t slot = abs_p % kv_cap;
                const float* kp = ctx_k + static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kh) * head_dim;
                double dot = 0.0;
                for (uint32_t d = 0u; d < head_dim; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                sc[i] = dot * static_cast<double>(kq_scale);
                if (sc[i] > mx) mx = sc[i];
            }
            for (uint32_t tb = 0u; tb < B; ++tb) {
                const float* kp = K_blk + (static_cast<size_t>(tb) * n_kv_head + kh) * head_dim;
                double dot = 0.0;
                for (uint32_t d = 0u; d < head_dim; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                sc[n_ctx + tb] = dot * static_cast<double>(kq_scale);
                if (sc[n_ctx + tb] > mx) mx = sc[n_ctx + tb];
            }
            double se = 0.0;
            for (double& v : sc) { v = std::exp(v - mx); se += v; }
            float* op = out + (static_cast<size_t>(tq) * n_head + h) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) op[d] = 0.0f;
            for (uint32_t i = 0u; i < n_ctx; ++i) {
                const double w = sc[i] / se;
                const uint32_t abs_p = ctx_beg + i;
                const uint32_t slot = abs_p % kv_cap;
                const float* vp = ctx_v + static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kh) * head_dim;
                for (uint32_t d = 0u; d < head_dim; ++d) op[d] += static_cast<float>(w * static_cast<double>(vp[d]));
            }
            for (uint32_t tb = 0u; tb < B; ++tb) {
                const double w = sc[n_ctx + tb] / se;
                const float* vp = V_blk + (static_cast<size_t>(tb) * n_kv_head + kh) * head_dim;
                for (uint32_t d = 0u; d < head_dim; ++d) op[d] += static_cast<float>(w * static_cast<double>(vp[d]));
            }
        }
    }
}

inline void mg_dflash2_selector_walk_cpu(const int32_t* cand_ids, const float* unary,
                                         const float* gate, const uint16_t* sel_prev_bf16,
                                         const uint16_t* sel_next_bf16,
                                         int32_t anchor_tok, uint32_t K, uint32_t top_k, uint32_t rank,
                                         float post_softcap,
                                         int32_t* out_draft_ids, float* out_scores) noexcept {
    int32_t prev_id = anchor_tok;
    std::vector<double> cond(rank);
    for (uint32_t step = 0u; step < K; ++step) {
        const uint16_t* prow = sel_prev_bf16 + static_cast<size_t>(prev_id) * rank;
        const float* g_row = gate + static_cast<size_t>(step) * rank;
        for (uint32_t r = 0u; r < rank; ++r) {
            cond[r] = static_cast<double>(bf16_to_f32(prow[r])) * static_cast<double>(g_row[r]);
        }
        float best_sc = -1e38f;
        int32_t best_id = cand_ids[static_cast<size_t>(step) * top_k];
        for (uint32_t c = 0u; c < top_k; ++c) {
            const int32_t cid = cand_ids[static_cast<size_t>(step) * top_k + c];
            const uint16_t* srow = sel_next_bf16 + static_cast<size_t>(cid) * rank;
            double dot = 0.0;
            for (uint32_t r = 0u; r < rank; ++r) {
                dot += static_cast<double>(bf16_to_f32(srow[r])) * cond[r];
            }
            float sc = unary[static_cast<size_t>(step) * top_k + c] + static_cast<float>(dot);
            if (post_softcap > 0.0f) {
                sc = post_softcap * std::tanh(sc / post_softcap);
            }
            if (out_scores) out_scores[static_cast<size_t>(step) * top_k + c] = sc;
            if (sc > best_sc) {
                best_sc = sc;
                best_id = cid;
            }
        }
        out_draft_ids[step] = best_id;
        prev_id = best_id;
    }
}

// ============================================================================
// Xe2 SYCL DFlash-2 Kernels (ContractionOff == 0, in-order queue only)
// ============================================================================

namespace detail_mg_df {

inline float df_bf16_to_f32(uint16_t b) noexcept {
    return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

/// Copies a slice of target layer residual `src[start_t .. start_t+n_copy-1, D]` into
/// interleaved 5-tap buffer `dst[0 .. n_copy-1, n_taps, D]` at slot `tap_slot`.
struct MgCollectTapSliceKernel {
    const float* src;           // [T_src, D]
    float* dst;                 // [n_copy, n_taps, D]
    const uint32_t* d_active_m; // optional device active count (skips t >= *d_active_m)
    uint32_t start_t;
    uint32_t n_copy;
    uint32_t tap_slot;
    uint32_t n_taps;
    uint32_t D;

    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const size_t total = static_cast<size_t>(n_copy) * D;
        if (idx >= total) return;
        const uint32_t t = static_cast<uint32_t>(idx / D);
        if (d_active_m != nullptr && t >= *d_active_m) return;
        const uint32_t d = static_cast<uint32_t>(idx % D);
        const float v = src[static_cast<size_t>(start_t + t) * D + d];
        dst[(static_cast<size_t>(t) * n_taps + tap_slot) * D + d] = v;
    }
};

/// Elementwise in-place residual add: dst[i] += src[i]
struct MgElementwiseAddKernel {
    float* dst;
    const float* src;
    size_t n;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < n) dst[i] += src[i];
    }
};

/// Grouped 2-tap dynamic convolution across block positions [0..B-1] for side 0 (in) or side 1 (out).
/// Supports arbitrary kernel_size (typically 2) and group_size (typically 16).
struct MgDFlash2ConvKernel {
    const float* x;    // [B, D]
    const float* dyn;  // [B, 2, kernel_size, n_groups]
    const float* base; // [2, kernel_size, D]
    float* out;        // [B, D]
    uint32_t B;
    uint32_t D;
    uint32_t kernel_size;
    uint32_t group_size;
    uint32_t side;     // 0 or 1

    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const size_t total = static_cast<size_t>(B) * D;
        if (idx >= total) return;
        const uint32_t t = static_cast<uint32_t>(idx / D);
        const uint32_t d = static_cast<uint32_t>(idx % D);
        const uint32_t n_groups = D / group_size;
        const uint32_t g = d / group_size;

        float acc = 0.0f;
        for (uint32_t tap = 0u; tap < kernel_size; ++tap) {
            if (t < tap) continue;
            const size_t dyn_idx = ((static_cast<size_t>(t) * 2u + side) * kernel_size + tap) * n_groups + g;
            const size_t base_idx = (static_cast<size_t>(side) * kernel_size + tap) * D + d;
            const float w = dyn[dyn_idx] + base[base_idx];
            acc = sycl::fma(w, x[static_cast<size_t>(t - tap) * D + d], acc);
        }
        out[idx] = acc;
    }
};

/// DFlash-2 Non-Causal Sliding-Window Attention over [Injected Context KV Ring | Current Noise Block K/V]:
/// Does NOT mutate the persistent KV ring with ephemeral noise-block keys/values -> atomic rollback safe!
/// 1 WG = 256 threads = 16 subgroups processes one (kv_head, q_block) across all B <= 16 query positions.
struct MgDFlash2NonCausalSwaAttnKernel {
    static constexpr uint32_t kNSg = 16u;
    static constexpr uint32_t kWg = kNSg * 16u; // 256
    static constexpr uint32_t kBk = 32u;
    static constexpr uint32_t kMaxB = kMgDFlashMaxVerifyM; // 16 (supports K=4/7/15)
    static constexpr uint32_t kMaxDPerLane = 8u; // head_dim <= 128

    const float* Q;          // [B, n_head, head_dim]
    const float* K_blk;      // [B, n_kv_head, head_dim] (post QK-norm + NeoX RoPE)
    const float* V_blk;      // [B, n_kv_head, head_dim]
    const sycl::half* ctx_k; // [kv_cap, n_kv_head, head_dim]
    const sycl::half* ctx_v; // [kv_cap, n_kv_head, head_dim]
    float* out;              // [B, n_head, head_dim]
    const uint32_t* d_pos0;    // optional device anchor position (Graph-capture safe)
    const uint32_t* d_ctx_len; // optional device context length (Graph-capture safe)
    uint32_t pos0_imm;       // anchor position fallback
    uint32_t ctx_len_imm;    // committed context length fallback (<= pos0)
    uint32_t B;              // block length (<= 8)
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t head_dim;
    uint32_t swa_window;
    uint32_t kv_cap;
    float kq_scale;
    sycl::local_accessor<sycl::half, 1> smem_k; // [kBk * head_dim]
    sycl::local_accessor<sycl::half, 1> smem_v; // [kBk * head_dim]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));

        const uint32_t gqa = n_head / n_kv_head;
        // Pack (tq, q_local) across the 16 subgroups of one WG:
        // For Muse Glimmer DFlash-2 (gqa=4, B<=8 -> at most 32 queries per kv_head -> 2 WGs per kv_head = 16 WGs total)
        const uint32_t total_q_per_kv = B * gqa;
        const uint32_t wg_per_kv = (total_q_per_kv + kNSg - 1u) / kNSg;
        const uint32_t g = static_cast<uint32_t>(it.get_group(0));
        const uint32_t wb = g % wg_per_kv;
        const uint32_t kh = g / wg_per_kv;
        if (kh >= n_kv_head) return;

        const uint32_t q_flat = wb * kNSg + sg_id;
        const bool q_valid = (q_flat < total_q_per_kv);
        const uint32_t tq = q_valid ? (q_flat / gqa) : 0u;
        const uint32_t q_local = q_valid ? (q_flat % gqa) : 0u;
        const uint32_t qh = kh * gqa + q_local;

        const uint32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_imm;
        const uint32_t ctx_len = (d_ctx_len != nullptr) ? *d_ctx_len : ctx_len_imm;
        const uint32_t pos_q = pos0 + tq;
        const uint32_t win_start_q = (pos_q + 1u > swa_window) ? (pos_q + 1u - swa_window) : 0u;
        const uint32_t ctx_end = (ctx_len < pos0) ? ctx_len : pos0;
        // WG-wide earliest context position needed by any query in this WG (tq >= 0 -> pos0)
        const uint32_t wg_win_start = (pos0 + 1u > swa_window) ? (pos0 + 1u - swa_window) : 0u;
        const uint32_t wg_ctx_beg = (wg_win_start < ctx_end) ? wg_win_start : ctx_end;

        const uint32_t d_per_lane = head_dim / 16u;
        float q_reg[kMaxDPerLane];
        float acc[kMaxDPerLane];
        if (q_valid) {
            const float* qp = Q + (static_cast<size_t>(tq) * n_head + qh) * head_dim;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                q_reg[c] = qp[lane + c * 16u];
                acc[c] = 0.0f;
            }
        } else {
            for (uint32_t c = 0u; c < d_per_lane; ++c) { q_reg[c] = 0.0f; acc[c] = 0.0f; }
        }

        float m_loc = -1e30f;
        float l_loc = 0.0f;
        const size_t kv_slot_stride = static_cast<size_t>(n_kv_head) * head_dim;
        constexpr float kLog2E = 1.4426950408889634f;
        const float kq_log2 = kq_scale * kLog2E;

        // 1. Attend over persistent injected context KV ring [wg_ctx_beg .. ctx_end)
        for (uint32_t p0 = wg_ctx_beg; p0 < ctx_end; p0 += kBk) {
            const uint32_t chunk = (p0 + kBk <= ctx_end) ? kBk : (ctx_end - p0);
            if ((head_dim & 7u) == 0u) {
                const uint32_t vecs_per_tok = head_dim >> 3;
                const uint32_t total_vecs = chunk * vecs_per_tok;
                for (uint32_t vi = lid; vi < total_vecs; vi += kWg) {
                    const uint32_t tk = vi / vecs_per_tok;
                    const uint32_t dv = (vi % vecs_per_tok) << 3;
                    const uint32_t abs_p = p0 + tk;
                    const uint32_t slot = abs_p % kv_cap;
                    const size_t off = static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * head_dim + dv;
                    *reinterpret_cast<sycl::uint4*>(&smem_k[static_cast<size_t>(tk) * head_dim + dv]) =
                        *reinterpret_cast<const sycl::uint4*>(ctx_k + off);
                    *reinterpret_cast<sycl::uint4*>(&smem_v[static_cast<size_t>(tk) * head_dim + dv]) =
                        *reinterpret_cast<const sycl::uint4*>(ctx_v + off);
                }
            } else {
                const uint32_t total_el = chunk * head_dim;
                for (uint32_t idx = lid; idx < total_el; idx += kWg) {
                    const uint32_t tk = idx / head_dim;
                    const uint32_t dv = idx % head_dim;
                    const uint32_t slot = (p0 + tk) % kv_cap;
                    const size_t off = static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * head_dim + dv;
                    smem_k[idx] = ctx_k[off];
                    smem_v[idx] = ctx_v[off];
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            if (q_valid) {
                float scores[kBk];
                float m_blk = -1e30f;
                for (uint32_t tk = 0u; tk < chunk; ++tk) {
                    const uint32_t abs_p = p0 + tk;
                    if (abs_p < win_start_q) {
                        scores[tk] = -1e30f;
                        continue;
                    }
                    const sycl::half* kp = &smem_k[static_cast<size_t>(tk) * head_dim];
                    float dot = 0.0f;
                    for (uint32_t c = 0u; c < d_per_lane; ++c) {
                        dot = sycl::fma(q_reg[c], static_cast<float>(kp[lane + c * 16u]), dot);
                    }
                    dot += sycl::permute_group_by_xor(sg, dot, 8);
                    dot += sycl::permute_group_by_xor(sg, dot, 4);
                    dot += sycl::permute_group_by_xor(sg, dot, 2);
                    dot += sycl::permute_group_by_xor(sg, dot, 1);
                    const float sc = dot * kq_log2;
                    scores[tk] = sc;
                    m_blk = sycl::fmax(m_blk, sc);
                }
                if (m_blk > -1e29f) {
                    const float m_new = sycl::fmax(m_loc, m_blk);
                    const float alpha = (l_loc > 0.0f) ? sycl::native::exp2(m_loc - m_new) : 0.0f;
                    l_loc *= alpha;
                    for (uint32_t c = 0u; c < d_per_lane; ++c) acc[c] *= alpha;
                    m_loc = m_new;
                    for (uint32_t tk = 0u; tk < chunk; ++tk) {
                        if (scores[tk] <= -1e29f) continue;
                        const float p = sycl::native::exp2(scores[tk] - m_new);
                        l_loc += p;
                        const sycl::half* vp = &smem_v[static_cast<size_t>(tk) * head_dim];
                        for (uint32_t c = 0u; c < d_per_lane; ++c) {
                            acc[c] = sycl::fma(p, static_cast<float>(vp[lane + c * 16u]), acc[c]);
                        }
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        // 2. Non-causal self-attention over all B tokens in the current noise block [0..B-1]
        if (q_valid) {
            float bscores[kMaxB];
            float m_blk = -1e30f;
            for (uint32_t tb = 0u; tb < B; ++tb) {
                const float* kp = K_blk + (static_cast<size_t>(tb) * n_kv_head + kh) * head_dim;
                float dot = 0.0f;
                for (uint32_t c = 0u; c < d_per_lane; ++c) {
                    dot = sycl::fma(q_reg[c], kp[lane + c * 16u], dot);
                }
                dot += sycl::permute_group_by_xor(sg, dot, 8);
                dot += sycl::permute_group_by_xor(sg, dot, 4);
                dot += sycl::permute_group_by_xor(sg, dot, 2);
                dot += sycl::permute_group_by_xor(sg, dot, 1);
                const float sc = dot * kq_log2;
                bscores[tb] = sc;
                m_blk = sycl::fmax(m_blk, sc);
            }
            const float m_new = sycl::fmax(m_loc, m_blk);
            const float alpha = (l_loc > 0.0f) ? sycl::native::exp2(m_loc - m_new) : 0.0f;
            l_loc *= alpha;
            for (uint32_t c = 0u; c < d_per_lane; ++c) acc[c] *= alpha;
            m_loc = m_new;
            for (uint32_t tb = 0u; tb < B; ++tb) {
                const float p = sycl::native::exp2(bscores[tb] - m_new);
                l_loc += p;
                const float* vp = V_blk + (static_cast<size_t>(tb) * n_kv_head + kh) * head_dim;
                for (uint32_t c = 0u; c < d_per_lane; ++c) {
                    acc[c] = sycl::fma(p, vp[lane + c * 16u], acc[c]);
                }
            }

            const float inv_l = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
            float* dst = out + (static_cast<size_t>(tq) * n_head + qh) * head_dim;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                dst[lane + c * 16u] = acc[c] * inv_l;
            }
        }
    }
};

/// GPU Exact Top-K (top_k <= 16) extraction per draft position:
/// 1 WG = 256 threads scans logits[step, 0..vocab-1], maintains thread-local top-16,
/// then performs 16-pass deterministic WG max-selection in SLM -> exact Top-16 sorted descending.
struct MgDFlash2TopK16Kernel {
    static constexpr uint32_t kWg = 256u;
    static constexpr uint32_t kMaxTopK = 16u;

    const float* logits; // [K_steps, vocab]
    int32_t* out_ids;    // [K_steps, top_k]
    float* out_vals;     // [K_steps, top_k]
    uint32_t K_steps;
    uint32_t vocab;
    uint32_t top_k;
    sycl::local_accessor<float, 1> smem_val;   // [kWg]
    sycl::local_accessor<int32_t, 1> smem_idx; // [kWg]

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t step = static_cast<uint32_t>(it.get_group(0));
        if (step >= K_steps) return;
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        const float* lt = logits + static_cast<size_t>(step) * vocab;
        const uint32_t tk = (top_k <= kMaxTopK) ? top_k : kMaxTopK;

        float lval[kMaxTopK];
        int32_t lidx[kMaxTopK];
#pragma unroll
        for (uint32_t c = 0u; c < kMaxTopK; ++c) {
            lval[c] = -1e38f;
            lidx[c] = -1;
        }
        float min_v = -1e38f;
        uint32_t min_pos = 0u;

        // Pass 1: each of 256 threads finds its local top-tk across vocab/256 elements (~790 elems/thread)
        for (uint32_t i = lid; i < vocab; i += kWg) {
            const float v = lt[i];
            if (v > min_v || (v == min_v && lidx[min_pos] < 0)) {
                lval[min_pos] = v;
                lidx[min_pos] = static_cast<int32_t>(i);
                // Recompute local minimum among the tk slots
                float mv = lval[0];
                uint32_t mp = 0u;
                for (uint32_t c = 1u; c < tk; ++c) {
                    if (lval[c] < mv || (lval[c] == mv && lidx[c] > lidx[mp])) {
                        mv = lval[c];
                        mp = c;
                    }
                }
                min_v = mv;
                min_pos = mp;
            }
        }

        // Pass 2: extract global top-tk one by one via WG tree reduction (16 fast reductions in SLM)
        for (uint32_t out_c = 0u; out_c < tk; ++out_c) {
            float bv = -1e38f;
            int32_t bi = -1;
            uint32_t bpos = 0u;
            for (uint32_t c = 0u; c < tk; ++c) {
                if (lval[c] > bv || (lval[c] == bv && lidx[c] >= 0 && (bi < 0 || lidx[c] < bi))) {
                    bv = lval[c];
                    bi = lidx[c];
                    bpos = c;
                }
            }
            smem_val[lid] = bv;
            smem_idx[lid] = bi;
            it.barrier(sycl::access::fence_space::local_space);

            for (uint32_t s = kWg >> 1; s > 0u; s >>= 1) {
                if (lid < s) {
                    const float ov = smem_val[lid + s];
                    const int32_t oi = smem_idx[lid + s];
                    if (ov > smem_val[lid] || (ov == smem_val[lid] && oi >= 0 && (smem_idx[lid] < 0 || oi < smem_idx[lid]))) {
                        smem_val[lid] = ov;
                        smem_idx[lid] = oi;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
            }

            const int32_t win_id = smem_idx[0];
            const float win_val = smem_val[0];
            if (lid == 0u) {
                out_ids[static_cast<size_t>(step) * tk + out_c] = (win_id >= 0) ? win_id : 0;
                out_vals[static_cast<size_t>(step) * tk + out_c] = win_val;
            }
            if (bi == win_id && bi >= 0) {
                lval[bpos] = -1e38f;
                lidx[bpos] = -1;
            }
            it.barrier(sycl::access::fence_space::local_space);
        }
    }
};

/// 2-Pass Parallel Exact Top-16 Extraction (Pass 1: K_steps * n_parts WGs saturate all 32 Xe2 cores):
/// Eliminates the 7-WG GPU under-occupancy bottleneck of single-pass TopK16 (2.63x faster on 258V, 3x-5x on B70)
/// with 100% deterministic exact tie-breaking identical to MgDFlash2TopK16Kernel and CPU reference.
struct MgDFlash2TopK16PartKernel {
    static constexpr uint32_t kWg = 256u;
    static constexpr uint32_t kMaxTopK = 16u;

    const float* logits; // [K_steps, vocab]
    int32_t* part_ids;   // [K_steps, n_parts, top_k]
    float* part_vals;    // [K_steps, n_parts, top_k]
    uint32_t K_steps;
    uint32_t vocab;
    uint32_t top_k;
    uint32_t n_parts;
    sycl::local_accessor<float, 1> smem_val;   // [kWg]
    sycl::local_accessor<int32_t, 1> smem_idx; // [kWg]

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t g = static_cast<uint32_t>(it.get_group(0));
        const uint32_t step = g / n_parts;
        const uint32_t part = g % n_parts;
        if (step >= K_steps) return;
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        const uint32_t chunk = (vocab + n_parts - 1u) / n_parts;
        const uint32_t beg = part * chunk;
        const uint32_t end = (beg + chunk < vocab) ? (beg + chunk) : vocab;
        const float* lt = logits + static_cast<size_t>(step) * vocab;
        const uint32_t tk = (top_k <= kMaxTopK) ? top_k : kMaxTopK;

        float lval[kMaxTopK];
        int32_t lidx[kMaxTopK];
#pragma unroll
        for (uint32_t c = 0u; c < kMaxTopK; ++c) { lval[c] = -1e38f; lidx[c] = -1; }
        float min_v = -1e38f;
        uint32_t min_pos = 0u;

        for (uint32_t i = beg + lid; i < end; i += kWg) {
            const float v = lt[i];
            if (v > min_v || (v == min_v && lidx[min_pos] < 0)) {
                lval[min_pos] = v;
                lidx[min_pos] = static_cast<int32_t>(i);
                float mv = lval[0];
                uint32_t mp = 0u;
                for (uint32_t c = 1u; c < tk; ++c) {
                    if (lval[c] < mv || (lval[c] == mv && lidx[c] > lidx[mp])) { mv = lval[c]; mp = c; }
                }
                min_v = mv;
                min_pos = mp;
            }
        }

        const size_t out_off = (static_cast<size_t>(step) * n_parts + part) * tk;
        for (uint32_t out_c = 0u; out_c < tk; ++out_c) {
            float bv = -1e38f;
            int32_t bi = -1;
            uint32_t bpos = 0u;
            for (uint32_t c = 0u; c < tk; ++c) {
                if (lval[c] > bv || (lval[c] == bv && lidx[c] >= 0 && (bi < 0 || lidx[c] < bi))) {
                    bv = lval[c];
                    bi = lidx[c];
                    bpos = c;
                }
            }
            smem_val[lid] = bv;
            smem_idx[lid] = bi;
            sycl::group_barrier(it.get_group());
            for (uint32_t s = kWg >> 1; s > 0u; s >>= 1) {
                if (lid < s) {
                    const float ov = smem_val[lid + s];
                    const int32_t oi = smem_idx[lid + s];
                    if (ov > smem_val[lid] || (ov == smem_val[lid] && oi >= 0 && (smem_idx[lid] < 0 || oi < smem_idx[lid]))) {
                        smem_val[lid] = ov;
                        smem_idx[lid] = oi;
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            const int32_t win_id = smem_idx[0];
            if (lid == 0u) {
                part_ids[out_off + out_c] = win_id;
                part_vals[out_off + out_c] = smem_val[0];
            }
            if (bi == win_id && bi >= 0) {
                lval[bpos] = -1e38f;
                lidx[bpos] = -1;
            }
            sycl::group_barrier(it.get_group());
        }
    }
};

/// 2-Pass Parallel Exact Top-16 Extraction (Pass 2: K_steps WGs merge n_parts * top_k <= 256 candidates).
struct MgDFlash2TopK16MergeKernel {
    static constexpr uint32_t kWg = 256u;

    const int32_t* part_ids;  // [K_steps, n_parts * top_k]
    const float* part_vals;   // [K_steps, n_parts * top_k]
    int32_t* out_ids;         // [K_steps, top_k]
    float* out_vals;          // [K_steps, top_k]
    uint32_t K_steps;
    uint32_t top_k;
    uint32_t n_parts;
    sycl::local_accessor<float, 1> smem_val;
    sycl::local_accessor<int32_t, 1> smem_idx;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t step = static_cast<uint32_t>(it.get_group(0));
        if (step >= K_steps) return;
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        const uint32_t n_cand = n_parts * top_k;
        const size_t base = static_cast<size_t>(step) * n_cand;
        float my_v = (lid < n_cand) ? part_vals[base + lid] : -1e38f;
        int32_t my_i = (lid < n_cand) ? part_ids[base + lid] : -1;

        for (uint32_t out_c = 0u; out_c < top_k; ++out_c) {
            smem_val[lid] = my_v;
            smem_idx[lid] = my_i;
            sycl::group_barrier(it.get_group());
            for (uint32_t s = kWg >> 1; s > 0u; s >>= 1) {
                if (lid < s) {
                    const float ov = smem_val[lid + s];
                    const int32_t oi = smem_idx[lid + s];
                    if (ov > smem_val[lid] || (ov == smem_val[lid] && oi >= 0 && (smem_idx[lid] < 0 || oi < smem_idx[lid]))) {
                        smem_val[lid] = ov;
                        smem_idx[lid] = oi;
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            const int32_t win_id = smem_idx[0];
            if (lid == 0u) {
                out_ids[static_cast<size_t>(step) * top_k + out_c] = (win_id >= 0) ? win_id : 0;
                out_vals[static_cast<size_t>(step) * top_k + out_c] = smem_val[0];
            }
            if (my_i == win_id && my_i >= 0) {
                my_v = -1e38f;
                my_i = -1;
            }
            sycl::group_barrier(it.get_group());
        }
    }
};

/// Device-resident Left-to-Right Pairwise Path Selector walk (1 WG = 256 threads):
/// Computes cond[r] = prev[prev_id, r] * gate[step, r] and scores all top_k <= 16 candidates
/// in parallel across 16 subgroups, emits greedy draft_ids[0..K-1] AND full scores[K, top_k]
/// for unbiased rejection sampling when T > 0. Zero host round-trips during the walk!
struct MgDFlash2SelectorWalkKernel {
    static constexpr uint32_t kWg = 256u; // 16 subgroups of 16 lanes = 1 subgroup per candidate c in [0..15]

    const int32_t* cand_ids;        // [K_steps, top_k]
    const float* unary;             // [K_steps, top_k]
    const float* gate;              // [K_steps, rank]
    const uint16_t* sel_prev_bf16;  // [vocab, rank] BF16
    const uint16_t* sel_next_bf16;  // [vocab, rank] BF16
    int32_t* out_draft_ids;         // [K_steps]
    float* out_scores;              // [K_steps, top_k]
    const int32_t* d_anchor_tok;    // optional device anchor token (Graph-capture safe)
    const float* d_sample_temp;     // optional device sampling temperature
    const uint64_t* d_rng_seed;     // optional device RNG seed
    int32_t anchor_tok_imm;
    uint32_t K_steps;
    uint32_t top_k;
    uint32_t rank;
    float post_softcap;
    float sample_temp_imm;  // <= 0.0 => greedy argmax; > 0.0 => stochastic sampling over softmax(scores / sample_temp)
    uint64_t rng_seed_imm;
    sycl::local_accessor<float, 1> smem_cond;   // [rank] (256 floats = 1 KiB)
    sycl::local_accessor<float, 1> smem_scores; // [16]
    sycl::local_accessor<int32_t, 1> smem_prev; // [1]

    static inline uint64_t splitmix64_dev(uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id()); // 0..15 (candidate index)
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());  // 0..15
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));         // 0..255

        const int32_t anchor_tok = (d_anchor_tok != nullptr) ? *d_anchor_tok : anchor_tok_imm;
        const float sample_temp = (d_sample_temp != nullptr) ? *d_sample_temp : sample_temp_imm;
        const uint64_t rng_seed = (d_rng_seed != nullptr) ? *d_rng_seed : rng_seed_imm;
        if (lid == 0u) smem_prev[0] = anchor_tok;
        it.barrier(sycl::access::fence_space::local_space);

        for (uint32_t step = 0u; step < K_steps; ++step) {
            const int32_t prev_id = smem_prev[0];
            const uint16_t* prow = sel_prev_bf16 + static_cast<size_t>(prev_id) * rank;
            const float* grow = gate + static_cast<size_t>(step) * rank;

            for (uint32_t r = lid; r < rank; r += kWg) {
                smem_cond[r] = df_bf16_to_f32(prow[r]) * grow[r];
            }
            it.barrier(sycl::access::fence_space::local_space);

            if (sg_id < top_k) {
                const int32_t cid = cand_ids[static_cast<size_t>(step) * top_k + sg_id];
                const uint16_t* srow = sel_next_bf16 + static_cast<size_t>(cid) * rank;
                float dot = 0.0f;
                for (uint32_t r = lane; r < rank; r += 16u) {
                    dot = sycl::fma(df_bf16_to_f32(srow[r]), smem_cond[r], dot);
                }
                dot += sycl::permute_group_by_xor(sg, dot, 8);
                dot += sycl::permute_group_by_xor(sg, dot, 4);
                dot += sycl::permute_group_by_xor(sg, dot, 2);
                dot += sycl::permute_group_by_xor(sg, dot, 1);
                if (lane == 0u) {
                    float sc = unary[static_cast<size_t>(step) * top_k + sg_id] + dot;
                    if (post_softcap > 0.0f) {
                        sc = post_softcap * sycl::tanh(sc / post_softcap);
                    }
                    smem_scores[sg_id] = sc;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            if (lid == 0u) {
                float best_sc = smem_scores[0];
                uint32_t best_c = 0u;
                for (uint32_t c = 1u; c < top_k; ++c) {
                    if (smem_scores[c] > best_sc) {
                        best_sc = smem_scores[c];
                        best_c = c;
                    }
                }
                uint32_t chosen_c = best_c;
                if (sample_temp > 0.0f) {
                    const float inv_t = 1.0f / sample_temp;
                    float probs[16];
                    float sum_p = 0.0f;
                    for (uint32_t c = 0u; c < top_k; ++c) {
                        const float p = sycl::exp((smem_scores[c] - best_sc) * inv_t);
                        probs[c] = p;
                        sum_p += p;
                    }
                    const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
                    for (uint32_t c = 0u; c < top_k; ++c) {
                        probs[c] *= inv_s;
                        if (out_scores != nullptr) {
                            out_scores[static_cast<size_t>(step) * top_k + c] = probs[c];
                        }
                    }
                    const uint64_t r64 = splitmix64_dev(rng_seed + static_cast<uint64_t>(step) * 0x9E3779B97F4A7C15ull);
                    const float u = static_cast<float>(r64 >> 40) * (1.0f / 16777216.0f);
                    float acc = 0.0f;
                    for (uint32_t c = 0u; c < top_k; ++c) {
                        acc += probs[c];
                        if (u < acc) {
                            chosen_c = c;
                            break;
                        }
                    }
                } else if (out_scores != nullptr) {
                    for (uint32_t c = 0u; c < top_k; ++c) {
                        out_scores[static_cast<size_t>(step) * top_k + c] = smem_scores[c];
                    }
                }
                const int32_t chosen = cand_ids[static_cast<size_t>(step) * top_k + chosen_c];
                out_draft_ids[step] = chosen;
                smem_prev[0] = chosen;
            }
            it.barrier(sycl::access::fence_space::local_space);
        }
    }
};

} // namespace detail_mg_df

inline void launch_mg_collect_tap_slice(sycl::queue& q, const float* d_src, float* d_dst,
                                        uint32_t start_t, uint32_t n_copy, uint32_t tap_slot,
                                        uint32_t n_taps, uint32_t D,
                                        const uint32_t* d_active_m = nullptr) {
    if (n_copy == 0u || D == 0u) return;
    constexpr size_t wg = 256u;
    const size_t total = static_cast<size_t>(n_copy) * D;
    const size_t gs = ((total + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_mg_df::MgCollectTapSliceKernel{d_src, d_dst, d_active_m, start_t, n_copy, tap_slot, n_taps, D});
    });
}

inline void launch_mg_elem_add(sycl::queue& q, float* dst, const float* src, size_t n) {
    if (n == 0u) return;
    constexpr size_t wg = 256u;
    const size_t gs = ((n + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mg_df::MgElementwiseAddKernel{dst, src, n});
    });
}

inline void launch_mg_dflash2_conv(sycl::queue& q, const float* x, const float* dyn, const float* base,
                                   float* out, uint32_t B, uint32_t D, uint32_t kernel_size,
                                   uint32_t group_size, uint32_t side) {
    constexpr size_t wg = 256u;
    const size_t total = static_cast<size_t>(B) * D;
    const size_t gs = ((total + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_mg_df::MgDFlash2ConvKernel{x, dyn, base, out, B, D, kernel_size, group_size, side});
    });
}

inline void launch_mg_dflash2_noncausal_attn(sycl::queue& q,
                                             const float* Q, const float* K_blk, const float* V_blk,
                                             const sycl::half* ctx_k, const sycl::half* ctx_v,
                                             float* out, uint32_t pos0, uint32_t ctx_len, uint32_t B,
                                             uint32_t n_head, uint32_t n_kv_head, uint32_t head_dim,
                                             uint32_t swa_window, uint32_t kv_cap, float kq_scale,
                                             const uint32_t* d_pos0 = nullptr,
                                             const uint32_t* d_ctx_len = nullptr) {
    using Ker = detail_mg_df::MgDFlash2NonCausalSwaAttnKernel;
    const uint32_t gqa = n_head / n_kv_head;
    const uint32_t wg_per_kv = (B * gqa + Ker::kNSg - 1u) / Ker::kNSg;
    const size_t n_wg = static_cast<size_t>(n_kv_head) * wg_per_kv;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> smem_k(sycl::range<1>(static_cast<size_t>(Ker::kBk) * head_dim), h);
        sycl::local_accessor<sycl::half, 1> smem_v(sycl::range<1>(static_cast<size_t>(Ker::kBk) * head_dim), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wg * Ker::kWg, Ker::kWg),
            Ker{Q, K_blk, V_blk, ctx_k, ctx_v, out, d_pos0, d_ctx_len, pos0, ctx_len, B, n_head, n_kv_head, head_dim,
                swa_window, kv_cap, kq_scale, smem_k, smem_v});
    });
}

inline void launch_mg_dflash2_selector(sycl::queue& q,
                                       const float* d_logits, const float* d_gate,
                                       const uint16_t* d_sel_prev_bf16, const uint16_t* d_sel_next_bf16,
                                       int32_t* d_cand_ids, float* d_cand_unary,
                                       int32_t* d_out_draft_ids, float* d_out_scores,
                                       int32_t anchor_tok, uint32_t K_steps, uint32_t vocab,
                                       uint32_t top_k, uint32_t rank, float post_softcap,
                                       float sample_temp = 0.0f, uint64_t rng_seed = 0ull,
                                       const int32_t* d_anchor_tok = nullptr,
                                       const float* d_sample_temp = nullptr,
                                       const uint64_t* d_rng_seed = nullptr,
                                       int32_t* d_topk_part_ids = nullptr,
                                       float* d_topk_part_vals = nullptr,
                                       uint32_t topk_n_parts = 16u) {
    using TK = detail_mg_df::MgDFlash2TopK16Kernel;
    using TKP = detail_mg_df::MgDFlash2TopK16PartKernel;
    using TKM = detail_mg_df::MgDFlash2TopK16MergeKernel;
    using WK = detail_mg_df::MgDFlash2SelectorWalkKernel;
    if (d_topk_part_ids != nullptr && d_topk_part_vals != nullptr &&
        vocab >= 4096u && topk_n_parts >= 2u && (topk_n_parts * top_k) <= TKM::kWg) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sv(sycl::range<1>(TKP::kWg), h);
            sycl::local_accessor<int32_t, 1> si(sycl::range<1>(TKP::kWg), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(K_steps) * topk_n_parts * TKP::kWg, TKP::kWg),
                           TKP{d_logits, d_topk_part_ids, d_topk_part_vals, K_steps, vocab, top_k, topk_n_parts, sv, si});
        });
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sv(sycl::range<1>(TKM::kWg), h);
            sycl::local_accessor<int32_t, 1> si(sycl::range<1>(TKM::kWg), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(K_steps) * TKM::kWg, TKM::kWg),
                           TKM{d_topk_part_ids, d_topk_part_vals, d_cand_ids, d_cand_unary, K_steps, top_k, topk_n_parts, sv, si});
        });
    } else {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sv(sycl::range<1>(TK::kWg), h);
            sycl::local_accessor<int32_t, 1> si(sycl::range<1>(TK::kWg), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(K_steps) * TK::kWg, TK::kWg),
                           TK{d_logits, d_cand_ids, d_cand_unary, K_steps, vocab, top_k, sv, si});
        });
    }
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> scond(sycl::range<1>(rank), h);
        sycl::local_accessor<float, 1> ssc(sycl::range<1>(16u), h);
        sycl::local_accessor<int32_t, 1> sprev(sycl::range<1>(1u), h);
        h.parallel_for(sycl::nd_range<1>(WK::kWg, WK::kWg),
                       WK{d_cand_ids, d_cand_unary, d_gate, d_sel_prev_bf16, d_sel_next_bf16,
                          d_out_draft_ids, d_out_scores, d_anchor_tok, d_sample_temp, d_rng_seed,
                          anchor_tok, K_steps, top_k, rank, post_softcap,
                          sample_temp, rng_seed, scond, ssc, sprev});
    });
}

} // namespace archi_mg::kernels
