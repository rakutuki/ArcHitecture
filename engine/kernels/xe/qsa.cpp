// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/qsa.hpp"
#include "archi/kernels/kv_stream.hpp"
#include "archi/kernels/mrope.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_qsa_b70.hpp"

namespace archi::kernels {
namespace {
namespace orch = ::own::xe_orch::qsa;
namespace oq = ::own::qsa_core_b70;
static_assert(oq::kStepPos == kStepPos && oq::kStepNKv == kStepNKv && oq::kStepNBid == kStepNBid &&
              oq::kStepWidth == kStepWidth && oq::kStepCount == kStepCount, "QsaStep mismatch");
static_assert(orch::kTopkMaxCells == kTopkMaxCells, "kTopkMaxCells mismatch");

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
sycl::queue& compute() { return core::Runtime::get().compute(); }
oq::Shapes to_own(const QsaShapes& s) {
    return oq::Shapes{s.n_head, s.n_head_kv, s.head_dim, s.n_rot, s.idx_n_head, s.idx_dim, s.idx_block, s.idx_top_k, s.page_size};
}
}

void kv_append_step(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step,
                    const float* kcur, const float* vcur, const QsaShapes& s, void* stream, const KvHostPools* host) {
    orch::kv_append_step(queue_for(stream), stream, k_pool, v_pool, page_table, step, kcur, vcur, to_own(s),
                         host ? oq::HostKvPools{host->k_pool, host->v_pool} : oq::HostKvPools{});
}

void kv_append_steps(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step, int step_stride,
                     const float* kcur, const float* vcur, int cur_stride, int n_tok, const QsaShapes& s, void* stream) {
    orch::kv_append_steps(queue_for(stream), stream, k_pool, v_pool, page_table, step, step_stride, kcur, vcur, cur_stride, n_tok,
                          to_own(s));
}

void qsa_index_step(const float* pooled, const float* q_idx, const float* bias, const QsaShapes& s,
                    const int32_t* step, int64_t max_blocks, float* cell_scores, void* stream) {
    orch::index_step(queue_for(stream), stream, pooled, q_idx, bias, to_own(s), step, max_blocks, cell_scores);
}

void topk_512_step(const float* cell_scores, const QsaShapes& s, int64_t cap, const int32_t* step,
                   int32_t* ids, void* stream) {
    orch::topk_512_step(queue_for(stream), stream, cell_scores, to_own(s), cap, step, ids, qsa_selection_width(kTopkMaxCells, s));
}

void kv_gather_step(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                    const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                    uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    orch::kv_gather_step(queue_for(stream), stream, k_pool, v_pool, page_table, ids, step, max_ids, to_own(s), k_scratch, v_scratch);
}

void qsa_attend_step(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch,
                     const int32_t* step, int64_t max_ids, const QsaShapes& s, float* attn, float* weights,
                     void* stream) {
    orch::attend_step(queue_for(stream), stream, q, k_scratch, v_scratch, step, max_ids, to_own(s), attn, weights);
}

void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes& s) { orch::step_fill(host_step, pos, to_own(s)); }

void kv_append(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, int64_t pos,
               const float* kcur, const float* vcur, const QsaShapes& s, void* stream) {
    orch::kv_append_pos(compute(), queue_for(stream), stream, k_pool, v_pool, page_table, pos, kcur, vcur, to_own(s));
}

void indexer_key_append(const float* raw, const int32_t* pos_dev, int32_t pos_base, const float* w_k_norm,
                        float eps, const QsaIndexerBuffers& b, const QsaShapes& s, const float* cos_tab,
                        const float* sin_tab, void* stream) {
    orch::indexer_key_append(queue_for(stream), stream, raw, pos_dev, pos_base, w_k_norm, eps,
                             oq::IndexerBuffers{b.tail, b.dead, b.pooled, b.block_pos}, to_own(s), cos_tab, sin_tab, mrope_table());
}

void qsa_index(const float* pooled, int64_t n_bid, const float* q_idx, const float* bias, const QsaShapes& s,
               int64_t n_kv, float* cell_scores, void* stream) {
    orch::index_pos(compute(), queue_for(stream), stream, pooled, n_bid, q_idx, bias, to_own(s), n_kv, cell_scores);
}

void topk_512(const float* cell_scores, int64_t n_kv, const QsaShapes& s, int64_t cap, int32_t* ids, void* stream) {
    orch::topk_512_nkv(compute(), queue_for(stream), stream, cell_scores, n_kv, to_own(s), cap, ids);
}

void kv_gather(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* ids,
               int64_t n_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    orch::kv_gather_n(compute(), queue_for(stream), stream, k_pool, v_pool, page_table, ids, n_ids, to_own(s), k_scratch, v_scratch);
}

void qsa_attend(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch, int64_t n_ids,
                const QsaShapes& s, float* attn, float* weights, void* stream) {
    orch::attend_n(compute(), queue_for(stream), stream, q, k_scratch, v_scratch, n_ids, to_own(s), attn, weights);
}

void qsa_gate_apply_f32(const float* attn, const float* q_full, const QsaShapes& s, float* out, void* stream) {
    orch::gate_apply_f32(queue_for(stream), stream, attn, q_full, to_own(s), out);
}

void qsa_gate_apply(const float* attn, const float* q_full, const QsaShapes& s, uint16_t* out, void* stream) {
    orch::gate_apply(queue_for(stream), stream, attn, q_full, to_own(s), out);
}

}
