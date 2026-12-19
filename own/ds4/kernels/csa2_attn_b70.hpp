// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/csa2_attn_b70.hpp - Xe2 SYCL CSA2 + SWA-128 Flash Attention with:
//   * SWA-128 delayed-commit ring buffer (capacity 144 per layer) + seamless Prefill/Decode unified view
//   * GQA 64:1 KV sharing across 16 heads per work-group via 16 KB SLM tile (8 x 512d KV vectors)
//   * SIMD16 register-shuffle FP4 (E2M1 + E4M3FN) Global KV decode directly into SLM (0 B LUT SLM)
//   * P0-1: Simultaneous concatenation of SWA-128 window and Indexer-selected Global KV (no SWA exclusion)
//   * P0-7: Fused in-register inverse RoPE (De-RoPE) on tail 64d [448..511] right before output write
//   * P0-8: Exact attn_sinks initialization (m = sink[h], l = 1.0f, o = 0.0f) & -1e30f protection
//   * Zero `#pragma clang fp contract(off)` and zero `h.depends_on(ev)` (in-order queue).
#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>

#include "fp4_e2m1_common_b70.hpp"
#include "csa2_kv_fp4_b70.hpp"
#include "../memory/ds4_tree_spec.hpp"

namespace archi_own::ds4_sycl {

constexpr uint32_t kSwaRingCap = 144u;
static_assert(kSwaRingCap >= 128u + 8u, "SWA ring capacity must hold swa_window(128) + max tree window(<=8) without wraparound collision");

/// Per-layer SWA-128 delayed-commit ring buffer in device USM (144 * 512 * 4 B = 294,912 B/layer).
struct SwaRingBuffer {
    float* data = nullptr;  // [kSwaRingCap, 512]
    uint32_t cap = kSwaRingCap;

    bool alloc(sycl::queue& q, uint32_t ring_cap = kSwaRingCap) {
        free(q);
        cap = ring_cap;
        data = sycl::malloc_device<float>((size_t) cap * 512u, q);
        return data != nullptr;
    }

    void free(sycl::queue& q) {
        if (data) { sycl::free(data, q); data = nullptr; }
    }
};

namespace detail_csa2_attn {

/// Commit the last min(T, ring_cap) tokens from `chunk_kv [T, 512]` into `ring [ring_cap, 512]` at `(pos0 + t) % ring_cap`.
struct SwaRingCommitKernel {
    const float* chunk_kv;  // [T, 512]
    float* ring;            // [ring_cap, 512]
    uint32_t T;
    int32_t pos0;
    uint32_t ring_cap;
    const int32_t* pos0_ptr = nullptr;  // Phase XT-8A: Device USM indirect pos0 for SYCL command_graph

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t idx = (uint32_t) it.get_global_id(0);
        const uint32_t d = (uint32_t) it.get_global_id(1);
        const uint32_t n_copy = (T < ring_cap) ? T : ring_cap;
        if (idx >= n_copy || d >= 512u) return;
        const uint32_t t = T - n_copy + idx;
        const int32_t eff_pos0 = (pos0_ptr != nullptr) ? *pos0_ptr : pos0;
        const uint32_t slot = (uint32_t) ((eff_pos0 + (int32_t) t) % (int32_t) ring_cap);
        ring[(size_t) slot * 512u + d] = chunk_kv[(size_t) t * 512u + d];
    }
};

/// Phase XT-7B: Single-launch ascending in-place compaction across up to 64 SWA ring buffers (0 B extra VRAM).
/// For each layer `L` and each `d` in `[1, n_keep-1]` (ascending, relying on topological invariant `path[d] >= d`):
/// if `path[d] != d`, copies slot `(pos0 + path[d]) % ring_cap` -> `(pos0 + d) % ring_cap`.
struct SwaRingCompactTable {
    float* rings[64]{};
    uint32_t path[8]{};
};

struct SwaRingCompactTreeKernel {
    SwaRingCompactTable tbl;
    uint32_t n_layers;
    uint32_t n_keep;
    int32_t pos0;
    uint32_t ring_cap;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t L = (uint32_t) it.get_group(0);
        const uint32_t lid = (uint32_t) it.get_local_id(0);  // 0..255
        if (L >= n_layers) return;
        float* ring = tbl.rings[L];
        if (!ring) return;
        auto grp = it.get_group();
        for (uint32_t d = 1u; d < n_keep; ++d) {
            const uint32_t w = tbl.path[d];
            if (w != d) {
                const uint32_t src_slot = (uint32_t) ((pos0 + (int32_t) w) % (int32_t) ring_cap);
                const uint32_t dst_slot = (uint32_t) ((pos0 + (int32_t) d) % (int32_t) ring_cap);
                const float* src = ring + (size_t) src_slot * 512u;
                float* dst = ring + (size_t) dst_slot * 512u;
                const float v0 = src[lid];
                const float v1 = src[lid + 256u];
                sycl::group_barrier(grp);
                dst[lid] = v0;
                dst[lid + 256u] = v1;
                sycl::group_barrier(grp);
            }
        }
    }
};

/// GQA 64:1 CSA2 + SWA-128 Attention + Fused Tail-64d De-RoPE.
/// Launch grid:
///   * Work-group: 256 work-items = 16 subgroups of SIMD16.
///   * Group 0: token `t` in [0, T)
///   * Group 1: head-block `hb` in [0, n_head / 16)  (4 head-blocks for 64 heads)
///   * Each subgroup `sg_id` handles 1 head `h = hb * 16 + sg_id`.
///   * Within a subgroup, `lane` (0..15) holds 16 adjacent pairs:
///       pair p in [0..15] -> dims (p * 32 + 2 * lane, p * 32 + 2 * lane + 1).
///     Note: tail 64d [448..511] maps cleanly to p = 14 (dims 448..479) and p = 15 (dims 480..511),
///     so each lane holds two adjacent RoPE pairs (even, odd) directly in registers -> 0-shuffle fused De-RoPE!
struct Csa2GqaAttnDeRopeKernel {
    const float* q_all;           // [T, n_head, 512]
    const float* swa_ring;        // [ring_cap, 512] (for s < pos0)
    const float* swa_chunk;       // [T, 512]        (for pos0 <= s < pos0 + T)
    const uint8_t* fp4_kv_data;   // [max_entries, 256] (nullable when global KV disabled)
    const uint8_t* fp4_kv_scale;  // [max_entries, 32]  (nullable)
    const int32_t* selected_ids;  // [T, sel_stride]    (nullable)
    const int32_t* selected_cnt;  // [T]                (nullable)
    const float* attn_sinks;      // [n_head]           (nullable)
    const float* inv_freq;        // [rope_dim / 2]     (32 floats for rope_dim=64)
    float* out_all;               // [T, n_head, 512]
    uint32_t T;
    uint32_t n_head;              // 64
    uint32_t swa_window;          // 128
    uint32_t ring_cap;            // 144
    uint32_t sel_stride;          // top_k (512 or 2048)
    uint32_t rope_dim;            // 64
    int32_t pos0;
    int32_t use_global_kv;        // 0 or 1
    int32_t block_uniform;        // 0 = causal SWA; 1 = DSpark non-causal block_uniform (past [pos0-swa..pos0-1] + full [pos0..pos0+T-1])
    int32_t swa_min_pos;          // Floor position for SWA visibility (non-zero when CED L21..39 prefix pruning skipped earlier tokens)
    float scale;                  // 1 / sqrt(512)
    archi_own::ds4_tree::Ds4TreeMeta tree{};  // Phase XT-7B: pass-by-value tree mask/pos_off (is_tree==0 -> legacy fast path)
    const int32_t* pos0_ptr = nullptr;        // Phase XT-8A: Device USM indirect pos0 for SYCL command_graph
    const int32_t* swa_min_pos_ptr = nullptr; // Phase XT-8A: Device USM indirect swa_min_pos (non-null for L > cand_src)
    const archi_own::ds4_tree::Ds4TreeMeta* tree_ptr = nullptr;  // Phase XT-8A: Device USM indirect tree metadata
    sycl::local_accessor<float, 1> kv_smem;  // [TILE_KV * 512] = 8 * 512 = 4096 floats (16 KB)

    static constexpr uint32_t kTileKv = 8u;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = (uint32_t) it.get_group(0);
        const uint32_t hb = (uint32_t) it.get_group(1);
        if (t >= T) return;

        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_id(0);        // 0..255
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();  // 0..15
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();   // 0..15
        const uint32_t h = hb * 16u + sg_id;
        const bool valid_h = (h < n_head);

        // Load Q[t, h, 0..511] into 32 registers (16 adjacent pairs) per lane.
        float q0[16], q1[16];
        float o0[16], o1[16];
        if (valid_h) {
            const float* qh = q_all + ((size_t) t * n_head + h) * 512u;
            for (uint32_t p = 0; p < 16u; ++p) {
                const uint32_t off = p * 32u + 2u * lane;
                q0[p] = qh[off];
                q1[p] = qh[off + 1u];
                o0[p] = 0.0f;
                o1[p] = 0.0f;
            }
        } else {
            for (uint32_t p = 0; p < 16u; ++p) {
                q0[p] = 0.0f; q1[p] = 0.0f;
                o0[p] = 0.0f; o1[p] = 0.0f;
            }
        }

        // Exact Attention Sink initialization (P0-8).
        float m = (valid_h && attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
        float l = (valid_h && attn_sinks != nullptr) ? 1.0f : 0.0f;

        const int32_t eff_pos0 = (pos0_ptr != nullptr) ? *pos0_ptr : pos0;
        const int32_t eff_swa_min = (swa_min_pos_ptr != nullptr) ? *swa_min_pos_ptr : swa_min_pos;
        const archi_own::ds4_tree::Ds4TreeMeta eff_tree = (tree_ptr != nullptr) ? *tree_ptr : tree;
        const bool tree_on = (eff_tree.is_tree != 0u && block_uniform == 0 && t < archi_own::ds4_tree::kMaxTreeNodes);
        const int32_t pos = tree_on ? (eff_pos0 + (int32_t) eff_tree.pos_off[t]) : (eff_pos0 + (int32_t) t);
        int32_t swa_start = 0;
        int32_t swa_end = 0;
        if (block_uniform != 0) {
            // DSpark (dspark.cpp:42, 766): every query in the block sees the anchor's past SWA window
            // [max(0, eff_pos0 - swa_window), eff_pos0) plus every token in the current block [eff_pos0, eff_pos0 + T).
            swa_start = (eff_pos0 > (int32_t) swa_window) ? (eff_pos0 - (int32_t) swa_window) : 0;
            swa_end = eff_pos0 + (int32_t) T;
        } else {
            // Phase XT-7B: In tree mode, prefix left boundary `swa_start` uses logical position `pos = eff_pos0 + pos_off[t]`,
            // while window scan covers physical `[eff_pos0, eff_pos0 + t + 1)` filtered by `eff_tree.tree_mask[t]`.
            swa_start = (pos + 1 > (int32_t) swa_window) ? (pos + 1 - (int32_t) swa_window) : 0;
            if (swa_start < eff_swa_min) swa_start = eff_swa_min;
            swa_end = tree_on ? (eff_pos0 + (int32_t) t + 1) : (pos + 1);
        }
        const int32_t swa_len = swa_end - swa_start;

        // ---- Phase 1: SWA-128 window (tiled 8 vectors at a time into 16 KB SLM) ----
        for (int32_t base = 0; base < swa_len; base += (int32_t) kTileKv) {
            const uint32_t cur = ((swa_len - base) < (int32_t) kTileKv) ? (uint32_t) (swa_len - base) : kTileKv;
            // Cooperative load: 256 work-items load `cur * 512` floats (2 floats/WI per vector).
            for (uint32_t v = 0; v < cur; ++v) {
                const int32_t s = swa_start + base + (int32_t) v;
                const float* src = (s < eff_pos0)
                                       ? (swa_ring + (size_t) (s % (int32_t) ring_cap) * 512u)
                                       : (swa_chunk + (size_t) (s - eff_pos0) * 512u);
                const uint32_t dst_off = v * 512u;
                kv_smem[dst_off + lid] = src[lid];
                kv_smem[dst_off + lid + 256u] = src[lid + 256u];
            }
            sycl::group_barrier(grp);

            if (valid_h) {
                for (uint32_t v = 0; v < cur; ++v) {
                    if (tree_on) {
                        const int32_t s = swa_start + base + (int32_t) v;
                        if (s >= eff_pos0) {
                            const uint32_t u = (uint32_t) (s - eff_pos0);
                            if (((eff_tree.tree_mask[t] >> u) & 1u) == 0u) continue;
                        }
                    }
                    const uint32_t v_off = v * 512u;
                    float part = 0.0f;
                    for (uint32_t p = 0; p < 16u; ++p) {
                        const uint32_t off = v_off + p * 32u + 2u * lane;
                        part = sycl::fma(q0[p], kv_smem[off], part);
                        part = sycl::fma(q1[p], kv_smem[off + 1u], part);
                    }
                    const float logit = sycl::reduce_over_group(sg, part, sycl::plus<float>()) * scale;
                    if (logit > m) {
                        const float alpha = sycl::exp(m - logit);
                        m = logit;
                        l = sycl::fma(l, alpha, 1.0f);
                        for (uint32_t p = 0; p < 16u; ++p) {
                            const uint32_t off = v_off + p * 32u + 2u * lane;
                            o0[p] = sycl::fma(o0[p], alpha, kv_smem[off]);
                            o1[p] = sycl::fma(o1[p], alpha, kv_smem[off + 1u]);
                        }
                    } else {
                        const float beta = sycl::exp(logit - m);
                        l += beta;
                        for (uint32_t p = 0; p < 16u; ++p) {
                            const uint32_t off = v_off + p * 32u + 2u * lane;
                            o0[p] = sycl::fma(beta, kv_smem[off], o0[p]);
                            o1[p] = sycl::fma(beta, kv_smem[off + 1u], o1[p]);
                        }
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        // ---- Phase 2: Indexer-selected Global KV (FP4 E2M1 + E4M3FN -> SLM tile via SIMD16 register shuffle) ----
        if (use_global_kv != 0 && fp4_kv_data != nullptr && selected_ids != nullptr && selected_cnt != nullptr) {
            const int32_t n_sel = selected_cnt[t];
            const int32_t* sel_row = selected_ids + (size_t) t * sel_stride;
            const float lut_val = ds4_fp4::e2m1_lut_lane(lane);

            for (int32_t base = 0; base < n_sel; base += (int32_t) kTileKv) {
                const uint32_t cur = ((n_sel - base) < (int32_t) kTileKv) ? (uint32_t) (n_sel - base) : kTileKv;

                // Cooperative FP4 decode into SLM:
                // Each vector has 32 groups of 16 elements; 16 subgroups decode 2 groups per vector -> 16 * 16 = 256 elems/pass!
                for (uint32_t v = 0; v < cur; ++v) {
                    const int32_t ent = sel_row[base + (int32_t) v];
                    const uint32_t dst_off = v * 512u;
                    if (ent < 0) {
                        kv_smem[dst_off + lid] = 0.0f;
                        kv_smem[dst_off + lid + 256u] = 0.0f;
                        continue;
                    }
                    const uint8_t* kd = fp4_kv_data + (size_t) ent * 256u;
                    const uint8_t* ks = fp4_kv_scale + (size_t) ent * 32u;
                    // Pass A: groups 0..15 (subgroup `sg_id` decodes group `sg_id`, lane `lane` decodes element `lane`)
                    {
                        const uint32_t g = sg_id;
                        const float sc = ds4_fp4::fp8_e4m3_to_f32(ks[g]);
                        const uint8_t byte_v = kd[g * 8u + (lane >> 1)];
                        const uint32_t nib = (lane & 1u) ? ((byte_v >> 4) & 0xFu) : (byte_v & 0xFu);
                        kv_smem[dst_off + g * 16u + lane] = ds4_fp4::e2m1_decode_sg16(sg, lut_val, nib) * sc;
                    }
                    // Pass B: groups 16..31
                    {
                        const uint32_t g = sg_id + 16u;
                        const float sc = ds4_fp4::fp8_e4m3_to_f32(ks[g]);
                        const uint8_t byte_v = kd[g * 8u + (lane >> 1)];
                        const uint32_t nib = (lane & 1u) ? ((byte_v >> 4) & 0xFu) : (byte_v & 0xFu);
                        kv_smem[dst_off + g * 16u + lane] = ds4_fp4::e2m1_decode_sg16(sg, lut_val, nib) * sc;
                    }
                }
                sycl::group_barrier(grp);

                if (valid_h) {
                    for (uint32_t v = 0; v < cur; ++v) {
                        if (sel_row[base + (int32_t) v] < 0) continue;
                        const uint32_t v_off = v * 512u;
                        float part = 0.0f;
                        for (uint32_t p = 0; p < 16u; ++p) {
                            const uint32_t off = v_off + p * 32u + 2u * lane;
                            part = sycl::fma(q0[p], kv_smem[off], part);
                            part = sycl::fma(q1[p], kv_smem[off + 1u], part);
                        }
                        const float logit = sycl::reduce_over_group(sg, part, sycl::plus<float>()) * scale;
                        if (logit > m) {
                            const float alpha = sycl::exp(m - logit);
                            m = logit;
                            l = sycl::fma(l, alpha, 1.0f);
                            for (uint32_t p = 0; p < 16u; ++p) {
                                const uint32_t off = v_off + p * 32u + 2u * lane;
                                o0[p] = sycl::fma(o0[p], alpha, kv_smem[off]);
                                o1[p] = sycl::fma(o1[p], alpha, kv_smem[off + 1u]);
                            }
                        } else {
                            const float beta = sycl::exp(logit - m);
                            l += beta;
                            for (uint32_t p = 0; p < 16u; ++p) {
                                const uint32_t off = v_off + p * 32u + 2u * lane;
                                o0[p] = sycl::fma(beta, kv_smem[off], o0[p]);
                                o1[p] = sycl::fma(beta, kv_smem[off + 1u], o1[p]);
                            }
                        }
                    }
                }
                sycl::group_barrier(grp);
            }
        }

        if (!valid_h) return;

        // Normalize by 1 / l and apply P0-7 mandatory inverse RoPE (De-RoPE) on tail 64d [448..511] in registers!
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (uint32_t p = 0; p < 16u; ++p) {
            o0[p] *= inv_l;
            o1[p] *= inv_l;
        }
        if (rope_dim == 64u) {
            // p = 14 -> dims [448..479] -> RoPE pair index `lane` (0..15)
            {
                const float theta = (float) pos * inv_freq[lane];
                const float c = sycl::cos(theta);
                const float s = -sycl::sin(theta);  // inverse rotation!
                const float x0 = o0[14], x1 = o1[14];
                o0[14] = x0 * c - x1 * s;
                o1[14] = x0 * s + x1 * c;
            }
            // p = 15 -> dims [480..511] -> RoPE pair index `16 + lane` (16..31)
            {
                const float theta = (float) pos * inv_freq[16u + lane];
                const float c = sycl::cos(theta);
                const float s = -sycl::sin(theta);
                const float x0 = o0[15], x1 = o1[15];
                o0[15] = x0 * c - x1 * s;
                o1[15] = x0 * s + x1 * c;
            }
        }

        float* oh = out_all + ((size_t) t * n_head + h) * 512u;
        for (uint32_t p = 0; p < 16u; ++p) {
            const uint32_t off = p * 32u + 2u * lane;
            oh[off] = o0[p];
            oh[off + 1u] = o1[p];
        }
    }
};

}  // namespace detail_csa2_attn

inline void launch_swa_ring_commit(sycl::queue& q, const float* chunk_kv, SwaRingBuffer& ring,
                                   uint32_t T, int32_t pos0, const int32_t* pos0_ptr = nullptr) {
    if (T == 0u) return;
    const uint32_t n_copy = (T < ring.cap) ? T : ring.cap;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) n_copy, 512}, {1, 256}),
                       detail_csa2_attn::SwaRingCommitKernel{chunk_kv, ring.data, T, pos0, ring.cap, pos0_ptr});
    });
}

inline void launch_swa_ring_compact_tree(sycl::queue& q, const SwaRingBuffer* rings, uint32_t n_layers,
                                         const uint32_t* path, uint32_t n_keep, int32_t pos0) {
    if (n_layers == 0u || n_keep <= 1u || rings == nullptr || path == nullptr) return;
    bool need_move = false;
    for (uint32_t d = 1u; d < n_keep; ++d) {
        if (path[d] != d) { need_move = true; break; }
    }
    if (!need_move) return;
    detail_csa2_attn::SwaRingCompactTable tbl{};
    const uint32_t nl = (n_layers <= 64u) ? n_layers : 64u;
    for (uint32_t L = 0u; L < nl; ++L) tbl.rings[L] = rings[L].data;
    const uint32_t nk = (n_keep <= 8u) ? n_keep : 8u;
    for (uint32_t d = 0u; d < nk; ++d) tbl.path[d] = path[d];
    const uint32_t ring_cap = rings[0].cap;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t) nl * 256u, 256u),
                       detail_csa2_attn::SwaRingCompactTreeKernel{tbl, nl, nk, pos0, ring_cap});
    });
}

inline void launch_csa2_gqa_attn_derope(sycl::queue& q, const float* q_all, const SwaRingBuffer& swa_ring,
                                        const float* swa_chunk, const Csa2SourceKvCache* global_kv,
                                        const int32_t* selected_ids, const int32_t* selected_cnt,
                                        const float* attn_sinks, const float* inv_freq, float* out_all,
                                        uint32_t T, uint32_t n_head, uint32_t swa_window, uint32_t sel_stride,
                                        uint32_t rope_dim, int32_t pos0, bool use_global_kv,
                                        bool block_uniform = false, int32_t swa_min_pos = 0,
                                        archi_own::ds4_tree::Ds4TreeMeta tree = {},
                                        const int32_t* pos0_ptr = nullptr,
                                        const int32_t* swa_min_pos_ptr = nullptr,
                                        const archi_own::ds4_tree::Ds4TreeMeta* tree_ptr = nullptr) {
    if (T == 0u) return;
    const uint32_t n_hb = (n_head + 15u) / 16u;
    const float scale = 1.0f / std::sqrt(512.0f);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv_smem(detail_csa2_attn::Csa2GqaAttnDeRopeKernel::kTileKv * 512u, h);
        h.parallel_for(sycl::nd_range<2>({(size_t) T * 256u, (size_t) n_hb}, {256, 1}),
                       detail_csa2_attn::Csa2GqaAttnDeRopeKernel{
                           q_all, swa_ring.data, swa_chunk,
                           (global_kv != nullptr) ? global_kv->fp4_kv_data : nullptr,
                           (global_kv != nullptr) ? global_kv->fp4_kv_scale : nullptr,
                           selected_ids, selected_cnt, attn_sinks, inv_freq, out_all,
                           T, n_head, swa_window, swa_ring.cap, sel_stride, rope_dim, pos0,
                           (use_global_kv && global_kv != nullptr) ? 1 : 0,
                           block_uniform ? 1 : 0, swa_min_pos, scale, tree,
                           pos0_ptr, swa_min_pos_ptr, tree_ptr, kv_smem});
    });
}

}  // namespace archi_own::ds4_sycl
