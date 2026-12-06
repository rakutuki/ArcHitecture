// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_kv_q8_b70.hpp - ArcHitecture Phase 18 Batch 2E: the host-side orchestration of the INT8 KV append and gather
// (the checks and the launches that src/kernels/xe/kv_q8.cpp used to hold).  Pure MIT, header only; the engine's types stay in the shim.
#pragma once

#include "kv_gather_b70.hpp"
#include "qsa_ops_b70.hpp"
#include "xe_shim_helpers_b70.hpp"
#include "xe_shim_tail_m20_b70.hpp"

#include <cstdint>
#include <string>

namespace own::xe_orch::kv_q8 {

/// head_dim must be a multiple of `group` (the INT8 scale group); the page and the head count must be positive.
inline void validate(int64_t head_dim, int64_t n_head_kv, int64_t page_size, int group, const char* what) {
    if (head_dim % group != 0 || n_head_kv <= 0 || page_size <= 0)
        throw ::own::xe_shim::DeviceError(std::string("kv_q8: ") + what + ": head_dim " + std::to_string(head_dim) +
                                          " must be a multiple of " + std::to_string(group));
}

/// Appends n_tok steps of K and V as INT8 codes with FP16 scales (`Host`: the engine's host-pool struct, read field by field).
template <class Host>
inline void append_steps(sycl::queue& q, void* stream, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                         const int32_t* page_table, const int32_t* step, int step_stride, const float* kcur, const float* vcur,
                         int cur_stride, int n_tok, int kv_heads, int head_dim, int page_size, const Host& host) {
    ::own::xe_shim::finish_if_sync(
        stream, ::own::qsa_ops_b70::kv_append_q8_steps_b70(q, k_q, v_q, k_scale, v_scale, page_table, step, step_stride, kcur, vcur,
                                                           cur_stride, n_tok, kv_heads, head_dim, page_size,
                                                           ::own::qsa_ops_b70::HostPools(host)));
}

/// Gathers the selected cells of the INT8 pools into FP16 scratch.
inline void gather_step(sycl::queue& q, void* stream, const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale,
                        const uint16_t* v_scale, const int32_t* page_table, const int32_t* ids, const int32_t* step,
                        int64_t max_ids, int kv_heads, int head_dim, int page_size, uint16_t* k_scratch, uint16_t* v_scratch) {
    ::own::xe_shim::finish_if_sync(
        stream, ::own::kv_gather_b70::kv_gather_q8_step_b70(q, k_q, v_q, k_scale, v_scale, page_table, ids, step, max_ids, kv_heads,
                                                            head_dim, page_size, k_scratch, v_scratch));
}

/// Checked forms (Phase 20): validate the geometry, then return at once for an empty request; `Shapes`: the engine's QsaShapes.
template <class RT, class Shapes, class Host>
inline void append_steps_checked(void* stream, int group, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                 const int32_t* page_table, const int32_t* step, int step_stride, const float* kcur, const float* vcur,
                                 int cur_stride, int n_tok, const Shapes& s, const Host& host) {
    validate(s.head_dim, s.n_head_kv, s.page_size, group, "kv_append_q8");
    if (n_tok < 1) return;
    append_steps(RT::q(stream), stream, k_q, v_q, k_scale, v_scale, page_table, step, step_stride, kcur, vcur, cur_stride, n_tok,
                 (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, host);
}
template <class RT, class Shapes>
inline void gather_step_checked(void* stream, int group, const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale,
                                const uint16_t* v_scale, const int32_t* page_table, const int32_t* ids, const int32_t* step,
                                int64_t max_ids, const Shapes& s, uint16_t* k_scratch, uint16_t* v_scratch) {
    validate(s.head_dim, s.n_head_kv, s.page_size, group, "kv_gather_q8");
    if (max_ids <= 0) return;
    gather_step(RT::q(stream), stream, k_q, v_q, k_scale, v_scale, page_table, ids, step, max_ids, (int) s.n_head_kv, (int) s.head_dim,
                (int) s.page_size, k_scratch, v_scratch);
}

}  // namespace own::xe_orch::kv_q8
