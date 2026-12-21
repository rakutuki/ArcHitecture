// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/kernels/dsa_m5_b70.hpp - Xe2 SYCL & CPU reference kernels for Mistral 5 Nano (NemoChonk)
// DeepSeek-style Sparse Attention (DSA, 8 layers: blk.3,7,12,17,22,27,32,36):
//   * NoPE (no RoPE), n_heads=16, n_kv_heads=1 (MQA), head_dim=256, scale = 1/sqrt(head_dim) = 1/16
//   * FP8 E4M3FN per-vector-scaled KV + Indexer K cache (~652 B/layer/tok = 5.09 KiB/tok across 8 layers)
//   * Lightning Indexer: k_idx = LayerNorm(indexer.attn_k @ x), q_idx = indexer.attn_q_b @ LayerNorm(x),
//     w_idx = (indexer.proj @ x) / sqrt(H_idx * D_idx), score(j) = sum_h max(0, q_idx[h] . k_idx[j]) * w_idx[h]
//   * Reuses unmodified `archi_own::ds4_sycl::launch_radix_topk_gpu` (SLM 3-pass radix Top-K, sort_asc=true)
//     when n_kv > indexer_top_k (2048); full causal dense attention when n_kv <= indexer_top_k.
//
// Strict invariants:
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0).
//   * In-order SYCL queue only (never uses `h.depends_on`).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../../ds4/kernels/fp4_e2m1_common_b70.hpp"
#if defined(SYCL_LANGUAGE_VERSION)
#  include <sycl/sycl.hpp>
#endif

namespace archi_own::m5_sycl {

struct M5DsaLayerKvCache {
    uint8_t* k_fp8 = nullptr;      // [max_ctx, head_dim]
    float* k_scale = nullptr;      // [max_ctx]
    uint8_t* v_fp8 = nullptr;      // [max_ctx, head_dim]
    float* v_scale = nullptr;      // [max_ctx]
    uint8_t* ik_fp8 = nullptr;     // [max_ctx, idx_dim]
    float* ik_scale = nullptr;     // [max_ctx]
    uint32_t max_ctx = 0u;
    uint32_t head_dim = 0u;
    uint32_t idx_dim = 0u;

    size_t total_bytes() const noexcept {
        return (size_t) max_ctx * (head_dim * 2u + idx_dim + 3u * sizeof(float));
    }

#if defined(SYCL_LANGUAGE_VERSION)
    bool alloc(sycl::queue& q, uint32_t ctx, uint32_t hd, uint32_t id) {
        free(q);
        max_ctx = ctx; head_dim = hd; idx_dim = id;
        k_fp8    = sycl::malloc_device<uint8_t>((size_t) ctx * hd, q);
        k_scale  = sycl::malloc_device<float>(ctx, q);
        v_fp8    = sycl::malloc_device<uint8_t>((size_t) ctx * hd, q);
        v_scale  = sycl::malloc_device<float>(ctx, q);
        ik_fp8   = sycl::malloc_device<uint8_t>((size_t) ctx * id, q);
        ik_scale = sycl::malloc_device<float>(ctx, q);
        if (!k_fp8 || !k_scale || !v_fp8 || !v_scale || !ik_fp8 || !ik_scale) {
            free(q);
            return false;
        }
        return true;
    }

    void free(sycl::queue& q) noexcept {
        if (k_fp8)    { sycl::free(k_fp8, q);    k_fp8 = nullptr; }
        if (k_scale)  { sycl::free(k_scale, q);  k_scale = nullptr; }
        if (v_fp8)    { sycl::free(v_fp8, q);    v_fp8 = nullptr; }
        if (v_scale)  { sycl::free(v_scale, q);  v_scale = nullptr; }
        if (ik_fp8)   { sycl::free(ik_fp8, q);   ik_fp8 = nullptr; }
        if (ik_scale) { sycl::free(ik_scale, q); ik_scale = nullptr; }
        max_ctx = head_dim = idx_dim = 0u;
    }
#endif
};

struct M5DsaSplitScratch {
    float* m = nullptr;       // [max_t * max_heads * max_splits]
    float* l = nullptr;       // [max_t * max_heads * max_splits]
    float* acc = nullptr;     // [max_t * max_heads * max_splits * head_dim]
    uint32_t max_t = 0u;
    uint32_t max_heads = 0u;
    uint32_t max_splits = 0u;
    uint32_t head_dim = 0u;

#if defined(SYCL_LANGUAGE_VERSION)
    bool alloc(sycl::queue& q, uint32_t mt, uint32_t mh, uint32_t ms, uint32_t hd) {
        free(q);
        max_t = mt; max_heads = mh; max_splits = ms; head_dim = hd;
        const size_t n_ml = (size_t) mt * mh * ms;
        m = sycl::malloc_device<float>(n_ml, q);
        l = sycl::malloc_device<float>(n_ml, q);
        acc = sycl::malloc_device<float>(n_ml * hd, q);
        if (!m || !l || !acc) {
            free(q);
            return false;
        }
        return true;
    }

    void free(sycl::queue& q) noexcept {
        if (m)   { sycl::free(m, q);   m = nullptr; }
        if (l)   { sycl::free(l, q);   l = nullptr; }
        if (acc) { sycl::free(acc, q); acc = nullptr; }
        max_t = max_heads = max_splits = head_dim = 0u;
    }
#endif
};

// ---- Exact CPU reference implementations ----

inline void m5_fp8_quant_vec_cpu(const float* src, uint8_t* dst, float& out_scale, uint32_t D) noexcept {
    float amax = 0.0f;
    for (uint32_t i = 0; i < D; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv = 1.0f / sc;
    out_scale = sc;
    for (uint32_t i = 0; i < D; ++i) {
        dst[i] = ds4_fp4::f32_to_fp8_e4m3(src[i] * inv);
    }
}

inline void m5_dsa_store_kv_cpu(const float* k_in, const float* v_in, const float* ik_in,
                                uint8_t* k_fp8, float* k_scale,
                                uint8_t* v_fp8, float* v_scale,
                                uint8_t* ik_fp8, float* ik_scale,
                                uint32_t pos0, uint32_t T, uint32_t head_dim, uint32_t idx_dim) noexcept {
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t p = pos0 + t;
        m5_fp8_quant_vec_cpu(k_in + (size_t) t * head_dim, k_fp8 + (size_t) p * head_dim, k_scale[p], head_dim);
        m5_fp8_quant_vec_cpu(v_in + (size_t) t * head_dim, v_fp8 + (size_t) p * head_dim, v_scale[p], head_dim);
        m5_fp8_quant_vec_cpu(ik_in + (size_t) t * idx_dim, ik_fp8 + (size_t) p * idx_dim, ik_scale[p], idx_dim);
    }
}

inline void m5_dsa_attn_cpu(const float* q_in,
                            const uint8_t* k_fp8, const float* k_scale,
                            const uint8_t* v_fp8, const float* v_scale,
                            const float* q_idx, const float* w_idx,
                            const uint8_t* ik_fp8, const float* ik_scale,
                            float* out,
                            uint32_t pos0, uint32_t T, uint32_t n_heads, uint32_t head_dim,
                            uint32_t idx_h, uint32_t idx_d, uint32_t top_k) {
    const float attn_scale = 1.0f / std::sqrt((float) head_dim);
    const float idx_w_scale = 1.0f / std::sqrt((float) (idx_h * idx_d));
    const uint32_t total_kv = pos0 + T;
    const bool use_sparse = (total_kv > top_k);

    std::vector<int32_t> sel_pos;
    std::vector<std::pair<float, int32_t>> scored;
    std::vector<float> logits;

    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t n_vis = pos0 + t + 1u;
        sel_pos.clear();
        if (!use_sparse || n_vis <= top_k) {
            sel_pos.resize(n_vis);
            for (uint32_t j = 0; j < n_vis; ++j) sel_pos[j] = (int32_t) j;
        } else {
            scored.resize(n_vis);
            const float* qt = q_idx + (size_t) t * idx_h * idx_d;
            const float* wt = w_idx + (size_t) t * idx_h;
            for (uint32_t j = 0; j < n_vis; ++j) {
                const uint8_t* kj = ik_fp8 + (size_t) j * idx_d;
                const float ks = ik_scale[j];
                float total_s = 0.0f;
                for (uint32_t h = 0; h < idx_h; ++h) {
                    const float* qh = qt + (size_t) h * idx_d;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < idx_d; ++d) {
                        dot += qh[d] * (ds4_fp4::fp8_e4m3_to_f32(kj[d]) * ks);
                    }
                    if (dot > 0.0f) total_s += dot * (wt[h] * idx_w_scale);
                }
                scored[j] = {total_s, (int32_t) j};
            }
            std::partial_sort(scored.begin(), scored.begin() + top_k, scored.end(),
                              [](const auto& a, const auto& b) {
                                  if (a.first != b.first) return a.first > b.first;
                                  return a.second < b.second;
                              });
            sel_pos.resize(top_k);
            for (uint32_t k = 0; k < top_k; ++k) sel_pos[k] = scored[k].second;
            std::sort(sel_pos.begin(), sel_pos.end());
        }

        const uint32_t M = (uint32_t) sel_pos.size();
        logits.resize(M);
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* qh = q_in + ((size_t) t * n_heads + h) * head_dim;
            float mx = -1e30f;
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t j = (uint32_t) sel_pos[m];
                const uint8_t* kj = k_fp8 + (size_t) j * head_dim;
                const float ks = k_scale[j];
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    dot += qh[d] * (ds4_fp4::fp8_e4m3_to_f32(kj[d]) * ks);
                }
                const float sc = dot * attn_scale;
                logits[m] = sc;
                if (sc > mx) mx = sc;
            }
            float sum_e = 0.0f;
            for (uint32_t m = 0; m < M; ++m) {
                logits[m] = std::exp(logits[m] - mx);
                sum_e += logits[m];
            }
            const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            float* oh = out + ((size_t) t * n_heads + h) * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t j = (uint32_t) sel_pos[m];
                const float p = logits[m] * inv_sum * v_scale[j];
                const uint8_t* vj = v_fp8 + (size_t) j * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    oh[d] += p * ds4_fp4::fp8_e4m3_to_f32(vj[d]);
                }
            }
        }
    }
}

#if defined(SYCL_LANGUAGE_VERSION)

namespace detail_m5_dsa {

struct StoreFp8VecKernel {
    const float* src;    // [T, src_stride]
    uint8_t* dst_fp8;    // [max_ctx, D]
    float* dst_scale;    // [max_ctx]
    uint32_t pos0;
    const uint32_t* d_pos0;  // Optional device USM base pos (non-null => graph-invariant)
    uint32_t T;
    uint32_t D;
    uint32_t src_stride;
    sycl::local_accessor<float, 1> smem;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t base_pos = (d_pos0 != nullptr) ? *d_pos0 : pos0;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        const float* x = src + (size_t) t * src_stride;
        float amax = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            const float a = sycl::fabs(x[d]);
            if (a > amax) amax = a;
        }
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        if (lane == 0u) smem[sg_id] = amax;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float mx = 0.0f;
            for (uint32_t k = 0; k < nsg; ++k) mx = sycl::fmax(mx, smem[k]);
            const float sc = (mx > 1e-12f) ? (mx / 448.0f) : 1.0f;
            smem[0] = sc;
            dst_scale[base_pos + t] = sc;
        }
        sycl::group_barrier(it.get_group());
        const float inv = 1.0f / smem[0];
        uint8_t* out = dst_fp8 + (size_t) (base_pos + t) * D;
        for (uint32_t d = lid; d < D; d += lsz) {
            out[d] = ds4_fp4::f32_to_fp8_e4m3(x[d] * inv);
        }
    }
};

inline float m5_dsa_fp8_to_f32_fast(uint32_t b) noexcept {
    const uint32_t ax = b & 0x7Fu;
    const uint32_t s = (b & 0x80u) << 24;
    const float norm_f = sycl::bit_cast<float>(s | ((ax + 960u) << 20));
    const float sub_f = (norm_f - sycl::bit_cast<float>(s | 0x3C000000u)) * 2.0f;
    const float v = ((b & 0x78u) == 0u) ? sub_f : norm_f;
    return (ax == 0x7Fu) ? 0.0f : v;
}

template <uint32_t NBINS>
inline void m5_find_radix_bucket_desc(const sycl::nd_item<1>& it,
                                      const sycl::local_accessor<uint32_t, 1>& hist,
                                      const sycl::local_accessor<uint32_t, 1>& meta,
                                      uint32_t target_k) {
    constexpr uint32_t kStride = NBINS / 256u;
    auto grp = it.get_group();
    auto sg = it.get_sub_group();
    const uint32_t lid = (uint32_t) it.get_local_id(0);
    const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
    const uint32_t lane = (uint32_t) sg.get_local_linear_id();

    const uint32_t b_hi = (NBINS - 1u) - lid * kStride;
    uint32_t my_sum = 0u;
    for (uint32_t s = 0u; s < kStride; ++s) {
        my_sum += hist[b_hi - s];
    }
    const uint32_t sg_inc = sycl::inclusive_scan_over_group(sg, my_sum, sycl::plus<uint32_t>());
    const uint32_t sg_exc = sg_inc - my_sum;
    if (lane == 15u) meta[16u + sg_id] = sg_inc;
    if (lid == 0u) {
        meta[14] = 0u;
        meta[15] = 0u;
    }
    sycl::group_barrier(grp);

    uint32_t sg_base = 0u;
    for (uint32_t s = 0u; s < sg_id; ++s) sg_base += meta[16u + s];
    const uint32_t before = sg_base + sg_exc;
    const uint32_t after = sg_base + sg_inc;
    if (before < target_k && after >= target_k) {
        uint32_t acc = before;
        uint32_t bf = 0u;
        for (uint32_t s = 0u; s < kStride; ++s) {
            const uint32_t b = b_hi - s;
            const uint32_t c = hist[b];
            if (acc + c >= target_k) {
                bf = b;
                break;
            }
            acc += c;
        }
        meta[14] = bf;
        meta[15] = target_k - acc;
    }
    sycl::group_barrier(grp);
}

inline uint32_t m5_f32_to_sortable_u32(float v) noexcept {
    const uint32_t u = sycl::bit_cast<uint32_t>(v);
    const uint32_t mask = (uint32_t) (-((int32_t) (u >> 31))) | 0x80000000u;
    return u ^ mask;
}

/// Fast SLM-shared Lightning Indexer scorer:
///   * Loads q_idx[t, 0..idx_h-1, 0..idx_d-1] ONCE into SLM per work-group (16 KV positions per WG).
///   * Decodes ik_fp8[j] ONCE into per-lane registers and reuses across all idx_h heads (4x less VRAM traffic!).
struct M5IndexerScoreFp8Kernel {
    const float* q_idx;     // [T, idx_h, idx_d]
    const float* w_idx;     // [T, idx_h] (unscaled; kernel applies 1/sqrt(idx_h*idx_d))
    const uint8_t* ik_fp8;  // [max_ctx, idx_d]
    const float* ik_scale;  // [max_ctx]
    float* out_scores;      // [T, score_stride]
    uint32_t T;
    uint32_t idx_h;
    uint32_t idx_d;
    uint32_t score_stride;
    uint32_t pos0;
    sycl::local_accessor<float, 1> q_slm;  // [idx_h * idx_d]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t lid = (uint32_t) it.get_local_id(1);
        const uint32_t lsz = (uint32_t) it.get_local_range(1);  // 256
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t j = (uint32_t) (it.get_global_id(1) / 16u);
        if (t >= T) return;

        // Cooperative load of q_idx[t] into SLM (2 KB for 4x128)
        const float* qt = q_idx + (size_t) t * idx_h * idx_d;
        const uint32_t q_tot = idx_h * idx_d;
        for (uint32_t idx = lid; idx < q_tot; idx += lsz) q_slm[idx] = qt[idx];
        sycl::group_barrier(grp);

        const uint32_t n_vis = pos0 + t + 1u;
        if (j >= n_vis) {
            if (j < score_stride && lane == 0u) out_scores[(size_t) t * score_stride + j] = -1e30f;
            return;
        }

        const uint8_t* kj = ik_fp8 + (size_t) j * idx_d;
        const float ks = ik_scale[j];
        const float w_scale = sycl::rsqrt((float) (idx_h * idx_d));
        const float* wt = w_idx + (size_t) t * idx_h;

        // Decode ik_fp8[j] ONCE into registers (supports idx_d <= 256; for idx_d=128 -> 8 floats/lane)
        float k_reg[16];
        const uint32_t n_el = (idx_d + 15u) / 16u;
        for (uint32_t c = 0; c < n_el; ++c) {
            const uint32_t d = lane + c * 16u;
            k_reg[c] = (d < idx_d) ? (m5_dsa_fp8_to_f32_fast(kj[d]) * ks) : 0.0f;
        }

        float total = 0.0f;
        for (uint32_t h = 0; h < idx_h; ++h) {
            const uint32_t qoff = h * idx_d;
            float part = 0.0f;
            for (uint32_t c = 0; c < n_el; ++c) {
                const uint32_t d = lane + c * 16u;
                if (d < idx_d) part = sycl::fma(q_slm[qoff + d], k_reg[c], part);
            }
            const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            if (dot > 0.0f) total = sycl::fma(dot, wt[h] * w_scale, total);
        }
        if (lane == 0u) out_scores[(size_t) t * score_stride + j] = total;
    }
};

/// Fast O(N) SLM 2-pass (11b + 11b) Radix Histogram Top-K (with exact lower-10b tie refinement only when needed,
/// and NO Bitonic Sort since Softmax attention is permutation-invariant!). < 0.05 ms at 32K.
struct M5DsaRadixTopK2PassKernel {
    const float* scores;     // [T, score_stride]
    int32_t* out_ids;        // [T, top_k]
    int32_t* out_counts;     // [T]
    uint32_t T;
    uint32_t score_stride;
    uint32_t K;
    uint32_t pos0;
    sycl::local_accessor<uint32_t, 1> hist;  // [2048] (8 KB SLM)
    sycl::local_accessor<uint32_t, 1> meta;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();

        uint32_t N = pos0 + t + 1u;
        if (N > score_stride) N = score_stride;
        const float* row_s = scores + (size_t) t * score_stride;
        int32_t* dst = out_ids + (size_t) t * K;

        if (N <= K) {
            for (uint32_t i = lid; i < N; i += lsz) dst[i] = (int32_t) i;
            for (uint32_t i = N + lid; i < K; i += lsz) dst[i] = -1;
            if (lid == 0u) out_counts[t] = (int32_t) N;
            return;
        }

        // Pass 1: top 11 bits [31..21]
        for (uint32_t b = lid; b < 2048u; b += lsz) hist[b] = 0u;
        if (lid < 16u) meta[lid] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(row_s[i]);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space> ah(hist[u >> 21]);
            ah.fetch_add(1u);
        }
        sycl::group_barrier(grp);

        if (lid == 0u) out_counts[t] = (int32_t) K;
        detail_m5_dsa::m5_find_radix_bucket_desc<2048u>(it, hist, meta, K);
        const uint32_t b1 = meta[14];
        const uint32_t rem1 = meta[15];

        // Pass 2: middle 11 bits [20..10] within bucket b1
        for (uint32_t b = lid; b < 2048u; b += lsz) hist[b] = 0u;
        if (lid == 0u) meta[8] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(row_s[i]);
            if ((u >> 21) == b1) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> ah(hist[(u >> 10) & 0x7FFu]);
                ah.fetch_add(1u);
            }
        }
        sycl::group_barrier(grp);

        detail_m5_dsa::m5_find_radix_bucket_desc<2048u>(it, hist, meta, rem1);
        const uint32_t b2 = meta[14];
        const uint32_t rem2 = meta[15];
        const uint32_t cnt22 = hist[b2];
        const uint32_t prefix22 = (b1 << 11) | b2;

        // Fast 2-pass emit when the entire boundary bucket fits (common case!)
        if (cnt22 == rem2) {
            for (uint32_t i = lid; i < N; i += lsz) {
                const uint32_t u = m5_f32_to_sortable_u32(row_s[i]);
                if ((u >> 10) >= prefix22) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> aw(meta[8]);
                    const uint32_t slot = aw.fetch_add(1u);
                    if (slot < K) dst[slot] = (int32_t) i;
                }
            }
            return;
        }

        // Exact tie-bucket refinement only when cnt22 > rem2 (rare): find exact lower-10b threshold in SLM
        for (uint32_t b = lid; b < 1024u; b += lsz) hist[b] = 0u;
        if (lid == 0u) meta[8] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(row_s[i]);
            if ((u >> 10) == prefix22) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> ah(hist[u & 0x3FFu]);
                ah.fetch_add(1u);
            }
        }
        sycl::group_barrier(grp);

        detail_m5_dsa::m5_find_radix_bucket_desc<1024u>(it, hist, meta, rem2);
        const uint32_t b3 = meta[14];
        const uint32_t eq_need = meta[15];
        const uint32_t thresh = (prefix22 << 10) | b3;
        const uint32_t gt_cnt = K - eq_need;

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(row_s[i]);
            if (u > thresh) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> aw(meta[8]);
                const uint32_t slot = aw.fetch_add(1u);
                if (slot < K) dst[slot] = (int32_t) i;
            }
        }
        sycl::group_barrier(grp);

        if (lid == 0u && eq_need > 0u) {
            uint32_t wp = gt_cnt, taken = 0u;
            for (uint32_t i = 0u; i < N && taken < eq_need; ++i) {
                if (m5_f32_to_sortable_u32(row_s[i]) == thresh) {
                    if (wp < K) dst[wp++] = (int32_t) i;
                    ++taken;
                }
            }
        }
    }
};

/// Specialized MQA (n_kv_heads=1) All-Head (up to 32 heads) SLM-Shared Tiled GQA + Split-K kernel!
///   * 1 WG (256 work-items = 16 SIMD16 subgroups) processes ALL n_heads (16 or 32) for one (t, split).
///   * Each TILE_KV=16 KV positions are cooperatively loaded & FP8-dequantized ONCE into SLM (32 KB)
///     and reused across all 16/32 query heads (32x less K/V VRAM bandwidth, 24x fewer WG barriers!).
///   * For Decode (T <= 4, M >= 256), Split-K (S=8..16) saturates all Xe2 cores across the 2048 KV positions.
struct M5DsaSharedGqaKernel {
    const float* q;          // [T, q_stride]
    const uint8_t* k_fp8;    // [max_ctx, head_dim]
    const float* k_scale;    // [max_ctx]
    const uint8_t* v_fp8;    // [max_ctx, head_dim]
    const float* v_scale;    // [max_ctx]
    const int32_t* topk_ids; // nullptr -> dense causal; else [T, top_k]
    const int32_t* topk_cnt; // nullptr -> dense causal; else [T]
    float* out;              // [T, n_heads, head_dim] (used when n_splits == 1)
    float* split_m;          // [T, n_heads, n_splits] (used when n_splits > 1)
    float* split_l;          // [T, n_heads, n_splits]
    float* split_acc;        // [T, n_heads, n_splits, head_dim]
    uint32_t T;
    uint32_t n_heads;        // <= 32 (NemoChonk uses 16 or 32; supports any 1..32)
    uint32_t head_dim;       // <= 256 (NemoChonk uses 256)
    uint32_t top_k;
    uint32_t pos0;
    const uint32_t* d_pos0;  // Optional device USM base pos (non-null => graph-invariant)
    uint32_t n_splits;
    uint32_t q_stride;
    sycl::local_accessor<float, 1> slm_k;  // [16 * head_dim]
    sycl::local_accessor<float, 1> slm_v;  // [16 * head_dim]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        constexpr uint32_t kTileKv = 16u;
        const uint32_t wg_id = (uint32_t) it.get_group(0);
        const uint32_t t = wg_id / n_splits;
        const uint32_t sp = wg_id % n_splits;
        if (t >= T) return;

        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();  // 0..15
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();   // 0..15

        const uint32_t base_pos = (d_pos0 != nullptr) ? *d_pos0 : pos0;
        const uint32_t M = (topk_ids != nullptr && topk_cnt != nullptr)
                               ? (uint32_t) topk_cnt[t]
                               : (base_pos + t + 1u);
        const int32_t* ids_t = (topk_ids != nullptr) ? (topk_ids + (size_t) t * top_k) : nullptr;
        const uint32_t beg = (uint32_t) ((uint64_t) sp * M / (uint64_t) n_splits);
        const uint32_t end = (uint32_t) ((uint64_t) (sp + 1u) * M / (uint64_t) n_splits);

        const uint32_t h0 = sg_id;
        const uint32_t h1 = sg_id + 16u;
        const bool has_h0 = (h0 < n_heads);
        const bool has_h1 = (h1 < n_heads);
        const uint32_t d_per_lane = (head_dim + 15u) / 16u;  // <= 16 (exact 16 for head_dim=256)
        const float scale = sycl::rsqrt((float) head_dim);

        float q0[16], q1[16], acc0[16], acc1[16];
        const size_t q_base = (size_t) t * q_stride;
        for (uint32_t c = 0; c < d_per_lane; ++c) {
            const uint32_t d = lane + c * 16u;
            q0[c] = (has_h0 && d < head_dim) ? q[q_base + (size_t) h0 * head_dim + d] : 0.0f;
            q1[c] = (has_h1 && d < head_dim) ? q[q_base + (size_t) h1 * head_dim + d] : 0.0f;
            acc0[c] = 0.0f;
            acc1[c] = 0.0f;
        }
        float m0 = -1e30f, l0 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f;

        for (uint32_t base = beg; base < end; base += kTileKv) {
            const uint32_t tile_n = (end - base >= kTileKv) ? kTileKv : (end - base);
            const uint32_t total_el = tile_n * head_dim;

            // Cooperative load & FP8->FP32 dequant of tile_n KV vectors ONCE into SLM (shared by all 32 heads!)
            for (uint32_t idx = lid; idx < total_el; idx += lsz) {
                const uint32_t ti = idx / head_dim;
                const uint32_t d = idx % head_dim;
                const int32_t pos = (ids_t != nullptr) ? ids_t[base + ti] : (int32_t) (base + ti);
                if (pos >= 0) {
                    const float ks = k_scale[pos];
                    const float vs = v_scale[pos];
                    slm_k[idx] = m5_dsa_fp8_to_f32_fast(k_fp8[(size_t) pos * head_dim + d]) * ks;
                    slm_v[idx] = m5_dsa_fp8_to_f32_fast(v_fp8[(size_t) pos * head_dim + d]) * vs;
                } else {
                    slm_k[idx] = 0.0f;
                    slm_v[idx] = 0.0f;
                }
            }
            sycl::group_barrier(grp);

            for (uint32_t ti = 0; ti < tile_n; ++ti) {
                const int32_t pos = (ids_t != nullptr) ? ids_t[base + ti] : (int32_t) (base + ti);
                if (pos < 0) continue;
                const uint32_t row_off = ti * head_dim;
                if (has_h0) {
                    float part = 0.0f;
                    for (uint32_t c = 0; c < d_per_lane; ++c) {
                        const uint32_t d = lane + c * 16u;
                        if (d < head_dim) part = sycl::fma(q0[c], slm_k[row_off + d], part);
                    }
                    const float score = sycl::reduce_over_group(sg, part, sycl::plus<float>()) * scale;
                    const float m_new = sycl::fmax(m0, score);
                    const float alpha = (l0 > 0.0f) ? sycl::exp(m0 - m_new) : 0.0f;
                    const float p = sycl::exp(score - m_new);
                    l0 = l0 * alpha + p;
                    m0 = m_new;
                    for (uint32_t c = 0; c < d_per_lane; ++c) {
                        const uint32_t d = lane + c * 16u;
                        if (d < head_dim) acc0[c] = sycl::fma(p, slm_v[row_off + d], acc0[c] * alpha);
                    }
                }
                if (has_h1) {
                    float part = 0.0f;
                    for (uint32_t c = 0; c < d_per_lane; ++c) {
                        const uint32_t d = lane + c * 16u;
                        if (d < head_dim) part = sycl::fma(q1[c], slm_k[row_off + d], part);
                    }
                    const float score = sycl::reduce_over_group(sg, part, sycl::plus<float>()) * scale;
                    const float m_new = sycl::fmax(m1, score);
                    const float alpha = (l1 > 0.0f) ? sycl::exp(m1 - m_new) : 0.0f;
                    const float p = sycl::exp(score - m_new);
                    l1 = l1 * alpha + p;
                    m1 = m_new;
                    for (uint32_t c = 0; c < d_per_lane; ++c) {
                        const uint32_t d = lane + c * 16u;
                        if (d < head_dim) acc1[c] = sycl::fma(p, slm_v[row_off + d], acc1[c] * alpha);
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        if (n_splits == 1u) {
            if (has_h0) {
                const float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
                float* oh = out + ((size_t) t * n_heads + h0) * head_dim;
                for (uint32_t c = 0; c < d_per_lane; ++c) {
                    const uint32_t d = lane + c * 16u;
                    if (d < head_dim) oh[d] = acc0[c] * inv_l;
                }
            }
            if (has_h1) {
                const float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
                float* oh = out + ((size_t) t * n_heads + h1) * head_dim;
                for (uint32_t c = 0; c < d_per_lane; ++c) {
                    const uint32_t d = lane + c * 16u;
                    if (d < head_dim) oh[d] = acc1[c] * inv_l;
                }
            }
        } else {
            if (has_h0) {
                const size_t idx_ml = ((size_t) t * n_heads + h0) * n_splits + sp;
                if (lane == 0u) { split_m[idx_ml] = m0; split_l[idx_ml] = l0; }
                float* sa = split_acc + idx_ml * head_dim;
                for (uint32_t c = 0; c < d_per_lane; ++c) {
                    const uint32_t d = lane + c * 16u;
                    if (d < head_dim) sa[d] = acc0[c];
                }
            }
            if (has_h1) {
                const size_t idx_ml = ((size_t) t * n_heads + h1) * n_splits + sp;
                if (lane == 0u) { split_m[idx_ml] = m1; split_l[idx_ml] = l1; }
                float* sa = split_acc + idx_ml * head_dim;
                for (uint32_t c = 0; c < d_per_lane; ++c) {
                    const uint32_t d = lane + c * 16u;
                    if (d < head_dim) sa[d] = acc1[c];
                }
            }
        }
    }
};

/// Log-sum-exp merge across Split-K partial results -> final out[T, n_heads, head_dim].
struct M5DsaSplitReduceKernel {
    const float* split_m;
    const float* split_l;
    const float* split_acc;
    float* out;
    uint32_t T;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t n_splits;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t th = (uint32_t) it.get_group(0);
        if (th >= T * n_heads) return;
        const uint32_t d = (uint32_t) it.get_local_id(0);
        if (d >= head_dim) return;

        const size_t base_ml = (size_t) th * n_splits;
        float m_max = -1e30f;
        for (uint32_t s = 0; s < n_splits; ++s) {
            if (split_l[base_ml + s] > 0.0f) {
                m_max = sycl::fmax(m_max, split_m[base_ml + s]);
            }
        }
        float l_sum = 0.0f;
        float v_sum = 0.0f;
        for (uint32_t s = 0; s < n_splits; ++s) {
            const float ls = split_l[base_ml + s];
            if (ls > 0.0f) {
                const float w = sycl::exp(split_m[base_ml + s] - m_max);
                l_sum += ls * w;
                v_sum = sycl::fma(split_acc[(base_ml + s) * head_dim + d], w, v_sum);
            }
        }
        out[(size_t) th * head_dim + d] = (l_sum > 0.0f) ? (v_sum / l_sum) : 0.0f;
    }
};

struct StoreFp8VecT1PosKernel {
    const float* src;    // [D]
    uint8_t* dst_fp8;    // [max_ctx, D]
    float* dst_scale;    // [max_ctx]
    const uint32_t* d_pos;
    uint32_t D;
    sycl::local_accessor<float, 1> smem;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t pos = *d_pos;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        float amax = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            const float a = sycl::fabs(src[d]);
            if (a > amax) amax = a;
        }
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        if (lane == 0u) smem[sg_id] = amax;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float mx = 0.0f;
            for (uint32_t k = 0; k < nsg; ++k) mx = sycl::fmax(mx, smem[k]);
            const float sc = (mx > 1e-12f) ? (mx / 448.0f) : 1.0f;
            smem[0] = sc;
            dst_scale[pos] = sc;
        }
        sycl::group_barrier(it.get_group());
        const float inv = 1.0f / smem[0];
        uint8_t* out = dst_fp8 + (size_t) pos * D;
        for (uint32_t d = lid; d < D; d += lsz) {
            out[d] = ds4_fp4::f32_to_fp8_e4m3(src[d] * inv);
        }
    }
};

struct M5IndexerScoreFp8T1PosKernel {
    const float* q_idx;     // [idx_h, idx_d]
    const float* w_idx;     // [idx_h]
    const uint8_t* ik_fp8;  // [max_ctx, idx_d]
    const float* ik_scale;  // [max_ctx]
    float* out_scores;      // [score_stride]
    uint32_t idx_h;
    uint32_t idx_d;
    const uint32_t* d_pos;
    sycl::local_accessor<float, 1> q_slm;  // [idx_h * idx_d]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        const uint32_t sg_global = (uint32_t) (it.get_global_id(0) / 16u);
        const uint32_t n_sg_tot = (uint32_t) (it.get_global_range(0) / 16u);

        const uint32_t q_tot = idx_h * idx_d;
        for (uint32_t idx = lid; idx < q_tot; idx += lsz) q_slm[idx] = q_idx[idx];
        sycl::group_barrier(grp);

        const uint32_t n_vis = *d_pos + 1u;
        const float w_scale = sycl::rsqrt((float) (idx_h * idx_d));
        const uint32_t n_el = (idx_d + 15u) / 16u;

        for (uint32_t j = sg_global; j < n_vis; j += n_sg_tot) {
            const uint8_t* kj = ik_fp8 + (size_t) j * idx_d;
            const float ks = ik_scale[j];
            float k_reg[16];
            for (uint32_t c = 0u; c < n_el; ++c) {
                const uint32_t d = lane + c * 16u;
                k_reg[c] = (d < idx_d) ? (m5_dsa_fp8_to_f32_fast(kj[d]) * ks) : 0.0f;
            }
            float total = 0.0f;
            for (uint32_t h = 0u; h < idx_h; ++h) {
                const uint32_t qoff = h * idx_d;
                float part = 0.0f;
                for (uint32_t c = 0u; c < n_el; ++c) {
                    const uint32_t d = lane + c * 16u;
                    if (d < idx_d) part = sycl::fma(q_slm[qoff + d], k_reg[c], part);
                }
                const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                if (dot > 0.0f) total = sycl::fma(dot, w_idx[h] * w_scale, total);
            }
            if (lane == 0u) out_scores[j] = total;
        }
    }
};

struct M5DsaRadixTopK2PassT1PosKernel {
    const float* scores;
    int32_t* out_ids;
    int32_t* out_counts;
    uint32_t score_stride;
    uint32_t K;
    const uint32_t* d_pos;
    sycl::local_accessor<uint32_t, 1> hist;
    sycl::local_accessor<uint32_t, 1> meta;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();

        uint32_t N = *d_pos + 1u;
        if (N > score_stride) N = score_stride;

        if (N <= K) {
            for (uint32_t i = lid; i < N; i += lsz) out_ids[i] = (int32_t) i;
            for (uint32_t i = N + lid; i < K; i += lsz) out_ids[i] = -1;
            if (lid == 0u) out_counts[0] = (int32_t) N;
            return;
        }

        for (uint32_t b = lid; b < 2048u; b += lsz) hist[b] = 0u;
        if (lid < 16u) meta[lid] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(scores[i]);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space> ah(hist[u >> 21]);
            ah.fetch_add(1u);
        }
        sycl::group_barrier(grp);

        if (lid == 0u) out_counts[0] = (int32_t) K;
        detail_m5_dsa::m5_find_radix_bucket_desc<2048u>(it, hist, meta, K);
        const uint32_t b1 = meta[14];
        const uint32_t rem1 = meta[15];

        for (uint32_t b = lid; b < 2048u; b += lsz) hist[b] = 0u;
        if (lid == 0u) meta[8] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(scores[i]);
            if ((u >> 21) == b1) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> ah(hist[(u >> 10) & 0x7FFu]);
                ah.fetch_add(1u);
            }
        }
        sycl::group_barrier(grp);

        detail_m5_dsa::m5_find_radix_bucket_desc<2048u>(it, hist, meta, rem1);
        const uint32_t b2 = meta[14];
        const uint32_t rem2 = meta[15];
        const uint32_t cnt22 = hist[b2];
        const uint32_t prefix22 = (b1 << 11) | b2;

        if (cnt22 == rem2) {
            for (uint32_t i = lid; i < N; i += lsz) {
                const uint32_t u = m5_f32_to_sortable_u32(scores[i]);
                if ((u >> 10) >= prefix22) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> aw(meta[8]);
                    const uint32_t slot = aw.fetch_add(1u);
                    if (slot < K) out_ids[slot] = (int32_t) i;
                }
            }
            return;
        }

        for (uint32_t b = lid; b < 1024u; b += lsz) hist[b] = 0u;
        if (lid == 0u) meta[8] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(scores[i]);
            if ((u >> 10) == prefix22) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> ah(hist[u & 0x3FFu]);
                ah.fetch_add(1u);
            }
        }
        sycl::group_barrier(grp);

        detail_m5_dsa::m5_find_radix_bucket_desc<1024u>(it, hist, meta, rem2);
        const uint32_t b3 = meta[14];
        const uint32_t eq_need = meta[15];
        const uint32_t thresh = (prefix22 << 10) | b3;
        const uint32_t gt_cnt = K - eq_need;

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(scores[i]);
            if (u > thresh) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> aw(meta[8]);
                const uint32_t slot = aw.fetch_add(1u);
                if (slot < K) out_ids[slot] = (int32_t) i;
            }
        }
        sycl::group_barrier(grp);

        if (lid == 0u && eq_need > 0u) {
            uint32_t wp = gt_cnt, taken = 0u;
            for (uint32_t i = 0u; i < N && taken < eq_need; ++i) {
                if (m5_f32_to_sortable_u32(scores[i]) == thresh) {
                    if (wp < K) out_ids[wp++] = (int32_t) i;
                    ++taken;
                }
            }
        }
    }
};

struct M5DsaSharedGqaT1PosKernel {
    const float* q;
    const uint8_t* k_fp8;
    const float* k_scale;
    const uint8_t* v_fp8;
    const float* v_scale;
    const int32_t* topk_ids;
    const int32_t* topk_cnt;
    float* split_m;
    float* split_l;
    float* split_acc;
    uint32_t n_heads;
    uint32_t head_dim;
    const uint32_t* d_pos;
    uint32_t n_splits;
    sycl::local_accessor<float, 1> slm_k;
    sycl::local_accessor<float, 1> slm_v;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        constexpr uint32_t kTileKv = 16u;
        const uint32_t sp = (uint32_t) it.get_group(0);
        if (sp >= n_splits) return;

        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const uint32_t M = (topk_ids != nullptr && topk_cnt != nullptr)
                               ? (uint32_t) topk_cnt[0]
                               : (*d_pos + 1u);
        const uint32_t beg = (uint32_t) ((uint64_t) sp * M / (uint64_t) n_splits);
        const uint32_t end = (uint32_t) ((uint64_t) (sp + 1u) * M / (uint64_t) n_splits);

        const uint32_t h0 = sg_id;
        const uint32_t h1 = sg_id + 16u;
        const bool has_h0 = (h0 < n_heads);
        const bool has_h1 = (h1 < n_heads);
        const uint32_t d_per_lane = (head_dim + 15u) / 16u;
        const float scale = sycl::rsqrt((float) head_dim);

        float q0[16], q1[16], acc0[16], acc1[16];
        for (uint32_t c = 0u; c < d_per_lane; ++c) {
            const uint32_t d = lane + c * 16u;
            q0[c] = (has_h0 && d < head_dim) ? q[(size_t) h0 * head_dim + d] : 0.0f;
            q1[c] = (has_h1 && d < head_dim) ? q[(size_t) h1 * head_dim + d] : 0.0f;
            acc0[c] = 0.0f;
            acc1[c] = 0.0f;
        }
        float m0 = -1e30f, l0 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f;

        for (uint32_t base = beg; base < end; base += kTileKv) {
            const uint32_t tile_n = (end - base >= kTileKv) ? kTileKv : (end - base);
            const uint32_t total_el = tile_n * head_dim;
            for (uint32_t idx = lid; idx < total_el; idx += lsz) {
                const uint32_t ti = idx / head_dim;
                const uint32_t d = idx % head_dim;
                const int32_t pos = (topk_ids != nullptr) ? topk_ids[base + ti] : (int32_t) (base + ti);
                if (pos >= 0) {
                    const float ks = k_scale[pos];
                    const float vs = v_scale[pos];
                    slm_k[idx] = m5_dsa_fp8_to_f32_fast(k_fp8[(size_t) pos * head_dim + d]) * ks;
                    slm_v[idx] = m5_dsa_fp8_to_f32_fast(v_fp8[(size_t) pos * head_dim + d]) * vs;
                } else {
                    slm_k[idx] = 0.0f;
                    slm_v[idx] = 0.0f;
                }
            }
            sycl::group_barrier(grp);

            for (uint32_t ti = 0u; ti < tile_n; ++ti) {
                const int32_t pos = (topk_ids != nullptr) ? topk_ids[base + ti] : (int32_t) (base + ti);
                if (pos < 0) continue;
                const uint32_t row_off = ti * head_dim;
                if (has_h0) {
                    float part = 0.0f;
                    for (uint32_t c = 0u; c < d_per_lane; ++c) {
                        const uint32_t d = lane + c * 16u;
                        if (d < head_dim) part = sycl::fma(q0[c], slm_k[row_off + d], part);
                    }
                    const float score = sycl::reduce_over_group(sg, part, sycl::plus<float>()) * scale;
                    const float m_new = sycl::fmax(m0, score);
                    const float alpha = (l0 > 0.0f) ? sycl::exp(m0 - m_new) : 0.0f;
                    const float p = sycl::exp(score - m_new);
                    l0 = l0 * alpha + p;
                    m0 = m_new;
                    for (uint32_t c = 0u; c < d_per_lane; ++c) {
                        const uint32_t d = lane + c * 16u;
                        if (d < head_dim) acc0[c] = sycl::fma(p, slm_v[row_off + d], acc0[c] * alpha);
                    }
                }
                if (has_h1) {
                    float part = 0.0f;
                    for (uint32_t c = 0u; c < d_per_lane; ++c) {
                        const uint32_t d = lane + c * 16u;
                        if (d < head_dim) part = sycl::fma(q1[c], slm_k[row_off + d], part);
                    }
                    const float score = sycl::reduce_over_group(sg, part, sycl::plus<float>()) * scale;
                    const float m_new = sycl::fmax(m1, score);
                    const float alpha = (l1 > 0.0f) ? sycl::exp(m1 - m_new) : 0.0f;
                    const float p = sycl::exp(score - m_new);
                    l1 = l1 * alpha + p;
                    m1 = m_new;
                    for (uint32_t c = 0u; c < d_per_lane; ++c) {
                        const uint32_t d = lane + c * 16u;
                        if (d < head_dim) acc1[c] = sycl::fma(p, slm_v[row_off + d], acc1[c] * alpha);
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        if (has_h0) {
            const size_t idx_ml = (size_t) h0 * n_splits + sp;
            if (lane == 0u) { split_m[idx_ml] = m0; split_l[idx_ml] = l0; }
            float* sa = split_acc + idx_ml * head_dim;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                const uint32_t d = lane + c * 16u;
                if (d < head_dim) sa[d] = acc0[c];
            }
        }
        if (has_h1) {
            const size_t idx_ml = (size_t) h1 * n_splits + sp;
            if (lane == 0u) { split_m[idx_ml] = m1; split_l[idx_ml] = l1; }
            float* sa = split_acc + idx_ml * head_dim;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                const uint32_t d = lane + c * 16u;
                if (d < head_dim) sa[d] = acc1[c];
            }
        }
    }
};

/// Multi-token (T=W) Graph-invariant Lightning Indexer scorer reading base pos from `d_pos0`.
struct M5IndexerScoreFp8MultiPosKernel {
    const float* q_idx;     // [T, idx_h, idx_d]
    const float* w_idx;     // [T, idx_h]
    const uint8_t* ik_fp8;  // [max_ctx, idx_d]
    const float* ik_scale;  // [max_ctx]
    float* out_scores;      // [T, score_stride]
    uint32_t T;
    uint32_t idx_h;
    uint32_t idx_d;
    uint32_t score_stride;
    const uint32_t* d_pos0;
    sycl::local_accessor<float, 1> q_slm;  // [idx_h * idx_d]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t t = (uint32_t) it.get_global_id(0);
        if (t >= T) return;
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t lid = (uint32_t) it.get_local_id(1);
        const uint32_t lsz = (uint32_t) it.get_local_range(1);  // 256
        const uint32_t sg_global = (uint32_t) (it.get_global_id(1) / 16u);
        const uint32_t n_sg_tot = (uint32_t) (it.get_global_range(1) / 16u);

        const float* qt = q_idx + (size_t) t * idx_h * idx_d;
        const float* wt = w_idx + (size_t) t * idx_h;
        float* os = out_scores + (size_t) t * score_stride;
        const uint32_t q_tot = idx_h * idx_d;
        for (uint32_t idx = lid; idx < q_tot; idx += lsz) q_slm[idx] = qt[idx];
        sycl::group_barrier(grp);

        uint32_t n_vis = *d_pos0 + t + 1u;
        if (n_vis > score_stride) n_vis = score_stride;
        const float w_scale = sycl::rsqrt((float) (idx_h * idx_d));
        const uint32_t n_el = (idx_d + 15u) / 16u;

        for (uint32_t j = sg_global; j < n_vis; j += n_sg_tot) {
            const uint8_t* kj = ik_fp8 + (size_t) j * idx_d;
            const float ks = ik_scale[j];
            float k_reg[16];
            for (uint32_t c = 0u; c < n_el; ++c) {
                const uint32_t d = lane + c * 16u;
                k_reg[c] = (d < idx_d) ? (m5_dsa_fp8_to_f32_fast(kj[d]) * ks) : 0.0f;
            }
            float total = 0.0f;
            for (uint32_t h = 0u; h < idx_h; ++h) {
                const uint32_t qoff = h * idx_d;
                float part = 0.0f;
                for (uint32_t c = 0u; c < n_el; ++c) {
                    const uint32_t d = lane + c * 16u;
                    if (d < idx_d) part = sycl::fma(q_slm[qoff + d], k_reg[c], part);
                }
                const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                if (dot > 0.0f) total = sycl::fma(dot, wt[h] * w_scale, total);
            }
            if (lane == 0u) os[j] = total;
        }
    }
};

/// Multi-token (T=W) Graph-invariant 2-pass Radix Top-K reading base pos from `d_pos0`.
struct M5DsaRadixTopK2PassMultiPosKernel {
    const float* scores;     // [T, score_stride]
    int32_t* out_ids;        // [T, K]
    int32_t* out_counts;     // [T]
    uint32_t T;
    uint32_t score_stride;
    uint32_t K;
    const uint32_t* d_pos0;
    sycl::local_accessor<uint32_t, 1> hist;
    sycl::local_accessor<uint32_t, 1> meta;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();

        const float* sc = scores + (size_t) t * score_stride;
        int32_t* oids = out_ids + (size_t) t * K;

        uint32_t N = *d_pos0 + t + 1u;
        if (N > score_stride) N = score_stride;

        if (N <= K) {
            for (uint32_t i = lid; i < N; i += lsz) oids[i] = (int32_t) i;
            for (uint32_t i = N + lid; i < K; i += lsz) oids[i] = -1;
            if (lid == 0u) out_counts[t] = (int32_t) N;
            return;
        }

        for (uint32_t b = lid; b < 2048u; b += lsz) hist[b] = 0u;
        if (lid < 16u) meta[lid] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(sc[i]);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space> ah(hist[u >> 21]);
            ah.fetch_add(1u);
        }
        sycl::group_barrier(grp);

        if (lid == 0u) out_counts[t] = (int32_t) K;
        detail_m5_dsa::m5_find_radix_bucket_desc<2048u>(it, hist, meta, K);
        const uint32_t b1 = meta[14];
        const uint32_t rem1 = meta[15];

        for (uint32_t b = lid; b < 2048u; b += lsz) hist[b] = 0u;
        if (lid == 0u) meta[8] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(sc[i]);
            if ((u >> 21) == b1) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> ah(hist[(u >> 10) & 0x7FFu]);
                ah.fetch_add(1u);
            }
        }
        sycl::group_barrier(grp);

        detail_m5_dsa::m5_find_radix_bucket_desc<2048u>(it, hist, meta, rem1);
        const uint32_t b2 = meta[14];
        const uint32_t rem2 = meta[15];
        const uint32_t cnt22 = hist[b2];
        const uint32_t prefix22 = (b1 << 11) | b2;

        if (cnt22 == rem2) {
            for (uint32_t i = lid; i < N; i += lsz) {
                const uint32_t u = m5_f32_to_sortable_u32(sc[i]);
                if ((u >> 10) >= prefix22) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> aw(meta[8]);
                    const uint32_t slot = aw.fetch_add(1u);
                    if (slot < K) oids[slot] = (int32_t) i;
                }
            }
            return;
        }

        for (uint32_t b = lid; b < 1024u; b += lsz) hist[b] = 0u;
        if (lid == 0u) meta[8] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(sc[i]);
            if ((u >> 10) == prefix22) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> ah(hist[u & 0x3FFu]);
                ah.fetch_add(1u);
            }
        }
        sycl::group_barrier(grp);

        detail_m5_dsa::m5_find_radix_bucket_desc<1024u>(it, hist, meta, rem2);
        const uint32_t b3 = meta[14];
        const uint32_t eq_need = meta[15];
        const uint32_t thresh = (prefix22 << 10) | b3;
        const uint32_t gt_cnt = K - eq_need;

        for (uint32_t i = lid; i < N; i += lsz) {
            const uint32_t u = m5_f32_to_sortable_u32(sc[i]);
            if (u > thresh) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> aw(meta[8]);
                const uint32_t slot = aw.fetch_add(1u);
                if (slot < K) oids[slot] = (int32_t) i;
            }
        }
        sycl::group_barrier(grp);

        if (lid == 0u && eq_need > 0u) {
            uint32_t wp = gt_cnt, taken = 0u;
            for (uint32_t i = 0u; i < N && taken < eq_need; ++i) {
                if (m5_f32_to_sortable_u32(sc[i]) == thresh) {
                    if (wp < K) oids[wp++] = (int32_t) i;
                    ++taken;
                }
            }
        }
    }
};

}  // namespace detail_m5_dsa

inline void launch_m5_dsa_store_kv(sycl::queue& q, const float* k_in, const float* v_in, const float* ik_in,
                                   M5DsaLayerKvCache& cache, uint32_t pos0, uint32_t T,
                                   uint32_t kv_stride = 0u, uint32_t ik_stride = 0u) {
    if (T == 0u) return;
    auto launch_vec = [&](const float* src, uint8_t* dst_fp8, float* dst_scale, uint32_t D, uint32_t stride) {
        const size_t wg = (D <= 128u) ? 128u : 256u;
        const uint32_t eff_stride = (stride > 0u) ? stride : D;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(16u), h);
            h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                           detail_m5_dsa::StoreFp8VecKernel{src, dst_fp8, dst_scale, pos0, nullptr, T, D, eff_stride, smem});
        });
    };
    launch_vec(k_in, cache.k_fp8, cache.k_scale, cache.head_dim, kv_stride);
    launch_vec(v_in, cache.v_fp8, cache.v_scale, cache.head_dim, kv_stride);
    launch_vec(ik_in, cache.ik_fp8, cache.ik_scale, cache.idx_dim, ik_stride);
}

inline void launch_m5_dsa_indexer_topk(sycl::queue& q, const float* q_idx, const float* w_idx,
                                       const M5DsaLayerKvCache& cache,
                                       float* scratch_scores, int32_t* out_ids, int32_t* out_counts,
                                       uint32_t pos0, uint32_t T, uint32_t idx_h, uint32_t top_k) {
    if (T == 0u) return;
    const uint32_t score_stride = pos0 + T;
    const size_t wg_j = 256u;
    const size_t gs_j = ((size_t) score_stride * 16u + wg_j - 1u) / wg_j * wg_j;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> q_slm(sycl::range<1>((size_t) idx_h * cache.idx_dim), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) T, gs_j}, {1u, wg_j}),
                       detail_m5_dsa::M5IndexerScoreFp8Kernel{
                           q_idx, w_idx, cache.ik_fp8, cache.ik_scale,
                           scratch_scores, T, idx_h, cache.idx_dim, score_stride, pos0, q_slm});
    });
    // O(N) SLM 2-pass Radix Histogram Top-K (no Bitonic Sort needed for Softmax attention)
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(2048u), h);
        sycl::local_accessor<uint32_t, 1> meta(sycl::range<1>(32u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * 256u, 256u),
                       detail_m5_dsa::M5DsaRadixTopK2PassKernel{
                           scratch_scores, out_ids, out_counts, T, score_stride, top_k, pos0, hist, meta});
    });
}

inline void launch_m5_dsa_attn(sycl::queue& q, const float* q_in, const M5DsaLayerKvCache& cache,
                               const int32_t* topk_ids, const int32_t* topk_cnt,
                               float* out, uint32_t pos0, uint32_t T,
                               uint32_t n_heads, uint32_t top_k,
                               M5DsaSplitScratch* split_scratch = nullptr,
                               uint32_t q_stride = 0u) {
    if (T == 0u || n_heads == 0u) return;
    const uint32_t eff_q_stride = (q_stride > 0u) ? q_stride : (n_heads * cache.head_dim);
    constexpr size_t wg = 256u;
    const uint32_t max_m = (topk_ids != nullptr) ? top_k : (pos0 + T);
    uint32_t n_splits = 1u;
    if (split_scratch != nullptr && split_scratch->m != nullptr &&
        T <= split_scratch->max_t && n_heads <= split_scratch->max_heads &&
        cache.head_dim <= split_scratch->head_dim && max_m >= 256u) {
        n_splits = (T <= 6u) ? (std::min)(16u, split_scratch->max_splits) : (std::min)(8u, split_scratch->max_splits);
        if (n_splits < 1u) n_splits = 1u;
    }

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_k(sycl::range<1>(16u * cache.head_dim), h);
        sycl::local_accessor<float, 1> slm_v(sycl::range<1>(16u * cache.head_dim), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * n_splits * wg, wg),
                       detail_m5_dsa::M5DsaSharedGqaKernel{
                           q_in, cache.k_fp8, cache.k_scale, cache.v_fp8, cache.v_scale,
                           topk_ids, topk_cnt, out,
                           (n_splits > 1u) ? split_scratch->m : nullptr,
                           (n_splits > 1u) ? split_scratch->l : nullptr,
                           (n_splits > 1u) ? split_scratch->acc : nullptr,
                           T, n_heads, cache.head_dim, top_k, pos0, nullptr, n_splits, eff_q_stride, slm_k, slm_v});
    });

    if (n_splits > 1u) {
        const size_t red_wg = ((size_t) cache.head_dim + 15u) / 16u * 16u;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t) T * n_heads * red_wg, red_wg),
                           detail_m5_dsa::M5DsaSplitReduceKernel{
                               split_scratch->m, split_scratch->l, split_scratch->acc,
                               out, T, n_heads, cache.head_dim, n_splits});
        });
    }
}

/// T==1 Graph-invariant DSA wrappers reading sequence position from device USM `d_pos`.
inline void launch_m5_dsa_store_kv_t1_pos(sycl::queue& q, const float* k_in, const float* v_in, const float* ik_in,
                                          M5DsaLayerKvCache& cache, const uint32_t* d_pos) {
    auto launch_vec = [&](const float* src, uint8_t* dst_fp8, float* dst_scale, uint32_t D) {
        const size_t wg = (D <= 128u) ? 128u : 256u;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(16u), h);
            h.parallel_for(sycl::nd_range<1>(wg, wg),
                           detail_m5_dsa::StoreFp8VecT1PosKernel{src, dst_fp8, dst_scale, d_pos, D, smem});
        });
    };
    launch_vec(k_in, cache.k_fp8, cache.k_scale, cache.head_dim);
    launch_vec(v_in, cache.v_fp8, cache.v_scale, cache.head_dim);
    launch_vec(ik_in, cache.ik_fp8, cache.ik_scale, cache.idx_dim);
}

inline void launch_m5_dsa_indexer_topk_t1_pos(sycl::queue& q, const float* q_idx, const float* w_idx,
                                              const M5DsaLayerKvCache& cache,
                                              float* scratch_scores, int32_t* out_ids, int32_t* out_counts,
                                              const uint32_t* d_pos, uint32_t score_stride,
                                              uint32_t idx_h, uint32_t top_k) {
    constexpr size_t wg = 256u;
    constexpr size_t n_sg_fixed = 512u;  // 32 WGs x 16 sub-groups fixed grid
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> q_slm(sycl::range<1>((size_t) idx_h * cache.idx_dim), h);
        h.parallel_for(sycl::nd_range<1>(n_sg_fixed * 16u, wg),
                       detail_m5_dsa::M5IndexerScoreFp8T1PosKernel{
                           q_idx, w_idx, cache.ik_fp8, cache.ik_scale,
                           scratch_scores, idx_h, cache.idx_dim, d_pos, q_slm});
    });
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(2048u), h);
        sycl::local_accessor<uint32_t, 1> meta(sycl::range<1>(32u), h);
        h.parallel_for(sycl::nd_range<1>(wg, wg),
                       detail_m5_dsa::M5DsaRadixTopK2PassT1PosKernel{
                           scratch_scores, out_ids, out_counts, score_stride, top_k, d_pos, hist, meta});
    });
}

inline void launch_m5_dsa_attn_t1_pos(sycl::queue& q, const float* q_in, const M5DsaLayerKvCache& cache,
                                      const int32_t* topk_ids, const int32_t* topk_cnt,
                                      float* out, const uint32_t* d_pos,
                                      uint32_t n_heads, M5DsaSplitScratch* split_scratch) {
    constexpr size_t wg = 256u;
    const uint32_t n_splits = (std::min)(16u, split_scratch->max_splits);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_k(sycl::range<1>(16u * cache.head_dim), h);
        sycl::local_accessor<float, 1> slm_v(sycl::range<1>(16u * cache.head_dim), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_splits * wg, wg),
                       detail_m5_dsa::M5DsaSharedGqaT1PosKernel{
                           q_in, cache.k_fp8, cache.k_scale, cache.v_fp8, cache.v_scale,
                           topk_ids, topk_cnt,
                           split_scratch->m, split_scratch->l, split_scratch->acc,
                           n_heads, cache.head_dim, d_pos, n_splits, slm_k, slm_v});
    });
    const size_t red_wg = ((size_t) cache.head_dim + 15u) / 16u * 16u;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t) n_heads * red_wg, red_wg),
                       detail_m5_dsa::M5DsaSplitReduceKernel{
                           split_scratch->m, split_scratch->l, split_scratch->acc,
                           out, 1u, n_heads, cache.head_dim, n_splits});
    });
}

/// Multi-token (W in [2..5]) Graph-invariant DSA wrappers reading base sequence pos from `d_pos0`.
inline void launch_m5_dsa_store_kv_multi_pos(sycl::queue& q, const float* k_in, const float* v_in, const float* ik_in,
                                             M5DsaLayerKvCache& cache, const uint32_t* d_pos0, uint32_t T,
                                             uint32_t kv_stride = 0u, uint32_t ik_stride = 0u) {
    if (T == 0u) return;
    auto launch_vec = [&](const float* src, uint8_t* dst_fp8, float* dst_scale, uint32_t D, uint32_t stride) {
        const uint32_t eff_stride = (stride > 0u) ? stride : D;
        const size_t wg = (D <= 128u) ? 128u : 256u;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(16u), h);
            h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                           detail_m5_dsa::StoreFp8VecKernel{src, dst_fp8, dst_scale, 0u, d_pos0, T, D, eff_stride, smem});
        });
    };
    launch_vec(k_in, cache.k_fp8, cache.k_scale, cache.head_dim, kv_stride);
    launch_vec(v_in, cache.v_fp8, cache.v_scale, cache.head_dim, kv_stride);
    launch_vec(ik_in, cache.ik_fp8, cache.ik_scale, cache.idx_dim, ik_stride);
}

inline void launch_m5_dsa_indexer_topk_multi_pos(sycl::queue& q, const float* q_idx, const float* w_idx,
                                                 const M5DsaLayerKvCache& cache,
                                                 float* scratch_scores, int32_t* out_ids, int32_t* out_counts,
                                                 const uint32_t* d_pos0, uint32_t score_stride,
                                                 uint32_t T, uint32_t idx_h, uint32_t top_k) {
    if (T == 0u) return;
    constexpr size_t wg = 256u;
    constexpr size_t n_sg_fixed = 512u;  // 32 WGs x 16 sub-groups fixed grid per token
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> q_slm(sycl::range<1>((size_t) idx_h * cache.idx_dim), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) T, n_sg_fixed * 16u}, {1u, wg}),
                       detail_m5_dsa::M5IndexerScoreFp8MultiPosKernel{
                           q_idx, w_idx, cache.ik_fp8, cache.ik_scale,
                           scratch_scores, T, idx_h, cache.idx_dim, score_stride, d_pos0, q_slm});
    });
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(2048u), h);
        sycl::local_accessor<uint32_t, 1> meta(sycl::range<1>(32u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_m5_dsa::M5DsaRadixTopK2PassMultiPosKernel{
                           scratch_scores, out_ids, out_counts, T, score_stride, top_k, d_pos0, hist, meta});
    });
}

inline void launch_m5_dsa_attn_multi_pos(sycl::queue& q, const float* q_in, const M5DsaLayerKvCache& cache,
                                         const int32_t* topk_ids, const int32_t* topk_cnt,
                                         float* out, const uint32_t* d_pos0, uint32_t T,
                                         uint32_t n_heads, uint32_t top_k,
                                         M5DsaSplitScratch* split_scratch,
                                         uint32_t q_stride = 0u) {
    if (T == 0u || n_heads == 0u) return;
    const uint32_t eff_q_stride = (q_stride > 0u) ? q_stride : (n_heads * cache.head_dim);
    constexpr size_t wg = 256u;
    const uint32_t n_splits = (split_scratch != nullptr && split_scratch->m != nullptr &&
                               T <= split_scratch->max_t && n_heads <= split_scratch->max_heads &&
                               cache.head_dim <= split_scratch->head_dim)
                                  ? (std::max)(1u, (std::min)(16u, split_scratch->max_splits))
                                  : 1u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_k(sycl::range<1>(16u * cache.head_dim), h);
        sycl::local_accessor<float, 1> slm_v(sycl::range<1>(16u * cache.head_dim), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * n_splits * wg, wg),
                       detail_m5_dsa::M5DsaSharedGqaKernel{
                           q_in, cache.k_fp8, cache.k_scale, cache.v_fp8, cache.v_scale,
                           topk_ids, topk_cnt, out,
                           (n_splits > 1u) ? split_scratch->m : nullptr,
                           (n_splits > 1u) ? split_scratch->l : nullptr,
                           (n_splits > 1u) ? split_scratch->acc : nullptr,
                           T, n_heads, cache.head_dim, top_k, 0u, d_pos0, n_splits, eff_q_stride, slm_k, slm_v});
    });
    if (n_splits > 1u) {
        const size_t red_wg = ((size_t) cache.head_dim + 15u) / 16u * 16u;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t) T * n_heads * red_wg, red_wg),
                           detail_m5_dsa::M5DsaSplitReduceKernel{
                               split_scratch->m, split_scratch->l, split_scratch->acc,
                               out, T, n_heads, cache.head_dim, n_splits});
        });
    }
}

#endif  // SYCL_LANGUAGE_VERSION

}  // namespace archi_own::m5_sycl
