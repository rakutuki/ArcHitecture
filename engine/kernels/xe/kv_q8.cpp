// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/kv_q8.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_kv_q8_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
namespace orch = ::own::xe_orch::kv_q8;
void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table, const int32_t* step,
                        int step_stride, const float* kcur, const float* vcur, int cur_stride, int n_tok, const QsaShapes& s, void* stream, const KvHostPools* host) {
    orch::append_steps_checked<RT>(stream, KV_Q8_GROUP, k_q, v_q, k_scale, v_scale, page_table, step, step_stride, kcur, vcur, cur_stride,
                                   n_tok, s, host ? *host : KvHostPools{});
}
void kv_append_q8_step(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream, const KvHostPools* host) {
    kv_append_q8_steps(k_q, v_q, k_scale, v_scale, page_table, step, 0, kcur, vcur, 0, 1, s, stream, host);
}
void kv_gather_q8_step(const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale, const uint16_t* v_scale, const int32_t* page_table,
                       const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    orch::gather_step_checked<RT>(stream, KV_Q8_GROUP, k_q, v_q, k_scale, v_scale, page_table, ids, step, max_ids, s, k_scratch, v_scratch);
}
}
