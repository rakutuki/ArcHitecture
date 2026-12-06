// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/qsa_decode_attn.hpp"
#include "archi/kernels/kv_q8.hpp"
#include "archi/kernels/kv_q4.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_qsa_decode_attn_b70.hpp"
namespace archi::kernels {
namespace orch = ::own::xe_orch::qsa_decode_attn;
static_assert(::own::qsa_dec::kStepWidth == kStepWidth && ::own::qsa_dec::kStepCount == kStepCount, "own/ step layout");
namespace { sycl::queue& Q(void* s) { return core::Runtime::get().stream(s); } }
namespace { orch::Geo geo(const QsaShapes& s) { return {s.n_head, s.n_head_kv, s.head_dim, s.page_size}; } }
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                           float* scratch, float* attn, int64_t n_q, void* stream) { orch::batch(Q(stream), stream, q, pools, ids, steps, cap, geo(s), scratch, attn, n_q); }
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) { return orch::scratch_floats(cap, geo(s)); }
void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step, int64_t cap, const QsaShapes& s,
                          float* scratch, float* attn, void* stream) { orch::step(Q(stream), stream, q, pools, ids, step, cap, geo(s), scratch, attn); }
void qsa_dense_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* steps, int64_t max_cells, const QsaShapes& s, float* scratch,
                          float* attn, int64_t n_q, void* stream) { orch::dense_batch(Q(stream), stream, q, pools, steps, max_cells, geo(s), scratch, attn, n_q); }
}
