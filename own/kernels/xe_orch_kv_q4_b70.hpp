// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_kv_q4_b70.hpp - ArcHitecture Phase 18 Batch 2E: the host-side orchestration of the Q4_0 KV storage (the 256-point
// Hadamard rotation, the append and the gather) that src/kernels/xe/kv_q4.cpp used to hold.  Pure MIT, header only.
#pragma once

#include "kv_gather_b70.hpp"
#include "qsa_ops_b70.hpp"
#include "xe_shim_helpers_b70.hpp"

#include <cstdint>
#include <string>

namespace own::xe_orch::kv_q4 {

/// Throws unless head_dim is 256 (the Hadamard transform's size).
inline void need_256(int64_t head_dim, const char* what) {
    if (head_dim != 256)
        throw ::own::xe_shim::DeviceError(std::string(what) + ": head_dim must be 256 (the Hadamard transform's size)");
}

/// The 256-point Walsh-Hadamard transform of n_rows rows.
inline void fwht256(sycl::queue& q, void* stream, const float* src, float* dst, int64_t n_rows) {
    ::own::xe_shim::finish_if_sync(stream, ::own::qsa_ops_b70::fwht256_b70(q, src, dst, n_rows));
}

/// Appends n_steps steps of K and V as Q4_0 (`Host`: the engine's host-pool struct).
template <class Host>
inline void append_steps(sycl::queue& q, void* stream, uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                         int step_stride, int n_steps, const float* kcur, const float* vcur, int kv_heads, int page_size,
                         const Host& host) {
    ::own::xe_shim::finish_if_sync(
        stream, ::own::qsa_ops_b70::kv_append_q4_steps_b70(q, k_q4, v_q4, page_table, step, step_stride, n_steps, kcur, vcur, kv_heads,
                                                           page_size, ::own::qsa_ops_b70::HostPools(host)));
}

/// Appends T prompt tokens from position pos0 (`host`: the host pools, `stage`: the staging pools).
template <class Host>
inline void append_batch(sycl::queue& q, void* stream, uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T,
                         const float* K, const float* V, int kv_heads, int page_size, const Host& host, const Host& stage) {
    ::own::xe_shim::finish_if_sync(
        stream, ::own::qsa_ops_b70::kv_append_q4_b70(q, k_q4, v_q4, page_table, pos0, T, K, V, kv_heads, page_size,
                                                     ::own::qsa_ops_b70::HostPools(host), ::own::qsa_ops_b70::HostPools(stage)));
}

/// Gathers the selected cells of the Q4_0 pools into FP16 scratch.
inline void gather_step(sycl::queue& q, void* stream, const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table,
                        const int32_t* ids, const int32_t* step, int64_t max_ids, int kv_heads, int head_dim, int page_size,
                        uint16_t* k_scratch, uint16_t* v_scratch) {
    ::own::xe_shim::finish_if_sync(
        stream, ::own::kv_gather_b70::kv_gather_q4_step_b70(q, k_q4, v_q4, page_table, ids, step, max_ids, kv_heads, head_dim,
                                                            page_size, k_scratch, v_scratch));
}

// Phase 20 (Track 2 round 2): the guards the shim kept.  `RT`: the shim's tail::Rt<runtime>.
template <class RT>
inline void fwht256(void* stream, const float* src, float* dst, int64_t n_rows) {
    if (n_rows <= 0) return;
    fwht256(RT::q(stream), stream, src, dst, n_rows);
}
template <class RT, class Host>
inline void append_steps(void* stream, uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step, int step_stride,
                         int n_steps, const float* kcur, const float* vcur, int kv_heads, int page_size, int64_t head_dim, const Host& host) {
    if (n_steps <= 0) return;
    need_256(head_dim, "kv_append_q4");
    append_steps(RT::q(stream), stream, k_q4, v_q4, page_table, step, step_stride, n_steps, kcur, vcur, kv_heads, page_size, host);
}
template <class RT, class Host>
inline void append_batch(void* stream, uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                         const float* V, int kv_heads, int page_size, int64_t head_dim, const Host& host, const Host& stage) {
    if (T <= 0) return;
    need_256(head_dim, "kv_append_q4");
    append_batch(RT::q(stream), stream, k_q4, v_q4, page_table, pos0, T, K, V, kv_heads, page_size, host, stage);
}
template <class RT>
inline void gather_step(void* stream, const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                        const int32_t* step, int64_t max_ids, int kv_heads, int head_dim, int page_size, uint16_t* k_scratch,
                        uint16_t* v_scratch) {
    if (max_ids <= 0) return;
    gather_step(RT::q(stream), stream, k_q4, v_q4, page_table, ids, step, max_ids, kv_heads, head_dim, page_size, k_scratch, v_scratch);
}

}  // namespace own::xe_orch::kv_q4
