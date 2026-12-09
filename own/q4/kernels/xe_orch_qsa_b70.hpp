// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_qsa_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_qsa_b70.hpp - ArcHitecture Phase 18 Batch 2E: the geometry checks, the per-device step scratch and the launches of the QSA
// layer's steps (KV append, indexer scoring, 512-wide top-k, KV gather, attention, indexer key append, gate), which
// src/kernels/xe/qsa.cpp used to hold.  The kernels are own/kernels/qsa_core_b70.hpp.  The engine's shape struct is converted to
// own::qsa_core_b70::Shapes by the shim.  Pure MIT, header only.
#pragma once

#include "../../kernels/xe_device_helpers_b70.hpp"
#include "qsa_core_b70.hpp"
#include "../../kernels/xe_scratch_calc_b70.hpp"
#include "../../kernels/xe_shim_helpers_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace own::xe_orch::qsa {

namespace oq = ::own::qsa_core_b70;
using Shapes = oq::Shapes;

[[noreturn]] inline void fail(const std::string& what) { throw ::own::xe_shim::DeviceError("qsa: " + what); }

/// Throws unless the geometry is usable.
inline void validate(const Shapes& s, const char* who) {
    const std::string err = ::own::xe_scratch_calc::qsa_geom_error(
        {s.n_head, s.n_head_kv, s.head_dim, s.n_rot, s.idx_n_head, s.idx_dim, s.idx_block, s.idx_top_k, s.page_size}, who);
    if (!err.empty()) fail(err);
}

// ---- the device-side step record (pos, n_kv, n_bid, width), one a device -----------------------------------------------------------
inline int32_t* step_scratch(sycl::queue& compute) {
    static ::own::xe_shim::DeviceCache<int32_t*> per_device;
    return per_device.get(compute.get_device(), [&compute] {
        auto* p = static_cast<int32_t*>(
            sycl::malloc_device(sizeof(int32_t) * (size_t) oq::kStepCount, compute.get_device(), compute.get_context()));
        if (!p) fail("step upload: device allocation failed");
        return p;
    });
}
inline void step_upload_raw(sycl::queue& compute, const int32_t* h_step) {
    compute.memcpy(step_scratch(compute), h_step, sizeof(int32_t) * (size_t) oq::kStepCount).wait_and_throw();
}
/// Uploads the filled host step `h` (n_kv_hint >= 0: the n_kv the caller expects in it); the device copy.
inline const int32_t* step_upload(sycl::queue& compute, const int32_t* h, int64_t n_kv_hint) {
    if (n_kv_hint >= 0 && n_kv_hint != (int64_t) h[oq::kStepNKv])
        fail("step upload: n_kv " + std::to_string(n_kv_hint) + " disagrees with pos+1 = " + std::to_string(h[oq::kStepNKv]));
    step_upload_raw(compute, h);
    return step_scratch(compute);
}
/// Uploads a step record that carries only the selection width.
inline const int32_t* step_upload_width(sycl::queue& compute, int64_t width) {
    int32_t h[oq::kStepCount] = {};
    h[oq::kStepWidth] = (int32_t) width;
    step_upload_raw(compute, h);
    return step_scratch(compute);
}

// ---- the steps ---------------------------------------------------------------------------------------------------------------------
inline void kv_append_step(sycl::queue& q, void* stream, uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step,
                           const float* kcur, const float* vcur, const Shapes& s, const oq::HostKvPools& host) {
    validate(s, "kv_append");
    if (step == nullptr) fail("kv_append: step is null");
    ::own::xe_shim::finish_if_sync(stream, oq::kv_append_step(q, k_pool, v_pool, page_table, step, kcur, vcur, s, host));
}

inline void kv_append_steps(sycl::queue& q, void* stream, uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table,
                            const int32_t* step, int step_stride, const float* kcur, const float* vcur, int cur_stride, int n_tok,
                            const Shapes& s) {
    validate(s, "kv_append_steps");
    if (step == nullptr || n_tok < 0) fail("kv_append_steps: step is null or n_tok negative");
    if (n_tok == 0) return;
    ::own::xe_shim::finish_if_sync(
        stream, oq::kv_append_steps(q, k_pool, v_pool, page_table, step, step_stride, kcur, vcur, cur_stride, n_tok, s));
}

inline void index_step(sycl::queue& q, void* stream, const float* pooled, const float* q_idx, const float* bias, const Shapes& s,
                       const int32_t* step, int64_t max_blocks, float* cell_scores) {
    validate(s, "qsa_index");
    if (step == nullptr) fail("qsa_index: step is null");
    if (max_blocks <= 0) fail("qsa_index: max_blocks must be positive");
    ::own::xe_shim::finish_if_sync(
        stream, oq::qsa_index_step(q, ::own::xe_dev::has_fp64(q), pooled, q_idx, bias, s, step, max_blocks, cell_scores));
}

/// `width_max`: the largest possible selection width (qsa_selection_width(kTopkMaxCells, s)).
inline void topk_512_step(sycl::queue& q, void* stream, const float* cell_scores, const Shapes& s, int64_t cap, const int32_t* step,
                          int32_t* ids, int64_t width_max) {
    validate(s, "topk_512");
    if (step == nullptr) fail("topk_512: step is null");
    if (cap < width_max)
        fail("topk_512: cap " + std::to_string(cap) + " < the largest possible selection width " + std::to_string(width_max));
    ::own::xe_shim::finish_if_sync(stream, oq::topk_512_step(q, cell_scores, step, ids));
}

inline void kv_gather_step(sycl::queue& q, void* stream, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                           const int32_t* ids, const int32_t* step, int64_t max_ids, const Shapes& s, uint16_t* k_scratch,
                           uint16_t* v_scratch) {
    validate(s, "kv_gather");
    if (step == nullptr) fail("kv_gather: step is null");
    if (max_ids <= 0) return;
    ::own::xe_shim::finish_if_sync(
        stream, oq::kv_gather_step(q, k_pool, v_pool, page_table, ids, step, max_ids, s, k_scratch, v_scratch));
}

inline void attend_step(sycl::queue& q, void* stream, const float* qv, const uint16_t* k_scratch, const uint16_t* v_scratch,
                        const int32_t* step, int64_t max_ids, const Shapes& s, float* attn, float* weights) {
    validate(s, "qsa_attend");
    if (step == nullptr) fail("qsa_attend: step is null");
    if (max_ids <= 0) fail("qsa_attend: max_ids must be positive");
    const size_t smem = (size_t) (max_ids + 32) * sizeof(float);
    const size_t limit = q.get_device().get_info<sycl::info::device::local_mem_size>();
    if (smem > limit)
        fail("qsa_attend: max_ids " + std::to_string(max_ids) + " needs " + std::to_string(smem) + " B of local memory, over the " +
             std::to_string(limit) + " B limit");
    ::own::xe_shim::finish_if_sync(stream, oq::qsa_attend_step(q, qv, k_scratch, v_scratch, step, max_ids, s, attn, weights));
}

inline void indexer_key_append(sycl::queue& q, void* stream, const float* raw, const int32_t* pos_dev, int32_t pos_base,
                               const float* w_k_norm, float eps, const oq::IndexerBuffers& b, const Shapes& s, const float* cos_tab,
                               const float* sin_tab, const int32_t* mrope_table) {
    validate(s, "indexer_key_append");
    if (pos_dev == nullptr) fail("indexer_key_append: pos_dev is null");
    if (b.tail == nullptr || b.dead == nullptr || b.pooled == nullptr || b.block_pos == nullptr)
        fail("indexer_key_append: the indexer buffers are not all set (tail/dead/pooled/block_pos)");
    ::own::xe_shim::finish_if_sync(stream, oq::indexer_key_append(q, ::own::xe_dev::has_fp64(q), raw, pos_dev, pos_base, w_k_norm, eps, b,
                                                                  s, cos_tab, sin_tab, mrope_table));
}

inline void gate_apply_f32(sycl::queue& q, void* stream, const float* attn, const float* q_full, const Shapes& s, float* out) {
    validate(s, "qsa_gate_apply_f32");
    ::own::xe_shim::finish_if_sync(stream, oq::qsa_gate_apply_f32(q, ::own::xe_dev::has_fp64(q), attn, q_full, s, out));
}

inline void gate_apply(sycl::queue& q, void* stream, const float* attn, const float* q_full, const Shapes& s, uint16_t* out) {
    validate(s, "qsa_gate_apply");
    ::own::xe_shim::finish_if_sync(stream, oq::qsa_gate_apply(q, ::own::xe_dev::has_fp64(q), attn, q_full, s, out));
}

// ---- Phase 20 (Track 2A): the "pos"/"n_kv"-taking entry points (checks, step records, branches) - the engine shim only converts types.
/// The selection stage's single-block limit (the engine's kTopkMaxCells).
inline constexpr int64_t kTopkMaxCells = 32768;
/// `min(n_kv, idx_top_k + idx_block - 1)`: how many cells the selection returns.
inline int64_t selection_width(int64_t n_kv, const Shapes& s) {
    const int64_t w = (int64_t) s.idx_top_k + s.idx_block - 1;
    return n_kv < w ? n_kv : w;
}
/// Fills the host step record of token `pos` (no-op for a null record).
inline void step_fill(int32_t* host_step, int64_t pos, const Shapes& s) {
    if (host_step == nullptr) return;
    if (pos < 0) fail("qsa_step_fill: pos < 0");
    const int64_t n_kv = pos + 1;
    host_step[oq::kStepPos] = (int32_t) pos;
    host_step[oq::kStepNKv] = (int32_t) n_kv;
    host_step[oq::kStepNBid] = (int32_t) (n_kv / s.idx_block);
    host_step[oq::kStepWidth] = (int32_t) selection_width(n_kv, s);
}
/// Fills and uploads the step record of token `pos` (n_kv_hint >= 0: the n_kv the caller expects).
inline const int32_t* step_for_pos(sycl::queue& compute, int64_t pos, int64_t n_kv_hint, const Shapes& s) {
    int32_t h[oq::kStepCount];
    step_fill(h, pos, s);
    return step_upload(compute, h, n_kv_hint);
}
inline void kv_append_pos(sycl::queue& compute, sycl::queue& q, void* stream, uint16_t* k_pool, uint16_t* v_pool,
                          const int32_t* page_table, int64_t pos, const float* kcur, const float* vcur, const Shapes& s) {
    if (pos < 0) { validate(s, "kv_append"); fail("kv_append: pos < 0"); }
    kv_append_step(q, stream, k_pool, v_pool, page_table, step_for_pos(compute, pos, -1, s), kcur, vcur, s, oq::HostKvPools{});
}
inline void index_pos(sycl::queue& compute, sycl::queue& q, void* stream, const float* pooled, int64_t n_bid, const float* q_idx,
                      const float* bias, const Shapes& s, int64_t n_kv, float* cell_scores) {
    validate(s, "qsa_index");
    if (n_bid < 0 || n_kv <= 0) fail("qsa_index: n_bid < 0 or n_kv <= 0");
    if ((n_kv / s.idx_block) != n_bid)
        fail("qsa_index: n_bid " + std::to_string(n_bid) + " is not n_kv " + std::to_string(n_kv) + " / r " + std::to_string(s.idx_block));
    index_step(q, stream, pooled, q_idx, bias, s, step_for_pos(compute, n_kv - 1, n_kv, s), n_bid + 1, cell_scores);
}
inline void topk_512_nkv(sycl::queue& compute, sycl::queue& q, void* stream, const float* cell_scores, int64_t n_kv, const Shapes& s,
                         int64_t cap, int32_t* ids) {
    validate(s, "topk_512");
    if (n_kv <= 0) return;
    if (n_kv > kTopkMaxCells)
        fail("topk_512: n_kv " + std::to_string(n_kv) + " > kTopkMaxCells " + std::to_string(kTopkMaxCells));
    topk_512_step(q, stream, cell_scores, s, cap, step_for_pos(compute, n_kv - 1, n_kv, s), ids, selection_width(kTopkMaxCells, s));
}
inline void kv_gather_n(sycl::queue& compute, sycl::queue& q, void* stream, const uint16_t* k_pool, const uint16_t* v_pool,
                        const int32_t* page_table, const int32_t* ids, int64_t n_ids, const Shapes& s, uint16_t* k_scratch,
                        uint16_t* v_scratch) {
    validate(s, "kv_gather");
    if (n_ids <= 0) return;
    kv_gather_step(q, stream, k_pool, v_pool, page_table, ids, step_upload_width(compute, n_ids), n_ids, s, k_scratch, v_scratch);
}
inline void attend_n(sycl::queue& compute, sycl::queue& q, void* stream, const float* qv, const uint16_t* k_scratch,
                     const uint16_t* v_scratch, int64_t n_ids, const Shapes& s, float* attn, float* weights) {
    validate(s, "qsa_attend");
    if (n_ids < 0) fail("qsa_attend: n_ids < 0");
    const int64_t width = n_ids == 0 ? selection_width(kTopkMaxCells, s) : n_ids;
    attend_step(q, stream, qv, k_scratch, v_scratch, step_upload_width(compute, n_ids), width, s, attn, weights);
}

}  // namespace own::xe_orch::qsa
