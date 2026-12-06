// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/qsa_select.hpp"
#include "archi/kernels/xmx_gemm.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_qsa_select_b70.hpp"
namespace archi::kernels {
namespace orch = ::own::xe_orch::qsa_select;
static_assert(::own::qsa_sel::kStepWidth == kStepWidth && ::own::qsa_sel::kStepNBid == kStepNBid && ::own::qsa_sel::kStepNKv == kStepNKv &&
              ::own::qsa_sel::kStepCount == kStepCount, "own/ step layout");
namespace { sycl::queue& Q(void* s) { return core::Runtime::get().stream(s); } }
namespace { orch::Geo geo(const QsaShapes& s) { return {s.idx_dim, s.idx_n_head, s.idx_block}; } }
void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                      const QsaShapes& s, float* scores, void* stream, int64_t active_blocks, const uint16_t* pooled_bf16) {
    orch::scores(Q(stream), stream, pooled, dead, q_idx, steps, nq, max_blocks, geo(s), scores, active_blocks, pooled_bf16);
}
void qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                           const QsaShapes& s, float* scores, void* stream, const uint16_t* pooled_bf16) {
    orch::scores_rows(Q(stream), stream, pooled, dead, q_idx, steps, nq, max_blocks, geo(s), scores, pooled_bf16);
}
bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                         const QsaShapes& s, float* scores, void* stream, int64_t active_blocks, const uint16_t* pooled_bf16) {
    return orch::scores_tc(Q(stream), stream, [] { return xmx_available(XmxType::f16); }, pooled, dead, q_idx, steps, nq, max_blocks, geo(s), scores, active_blocks, pooled_bf16);
}
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, void* stream) {
    orch::topk(Q(stream), stream, scores, steps, nq, max_blocks, cap, s.idx_block, qsa_selection_width(kTopkMaxCells, s), ids);
}
}
