// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_s2_expert_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_s2_expert_b70.hpp - ArcHitecture Phase 18 Batch 2B: the host-side orchestration of the S2 (Strata Q2 blob) GPU
// expert tier (what the s2_expert_grouped shim held: the per-hit pipelines, per-hit with device counts, grouped by
// expert for a window, and the hit selection, grouping and combination).  Pure MIT, header only.  The engine's Q8_0 quantizer arrives
// as a functor (`QuantFn`, called (queue&, const float* x, uint8_t* blocks, int64_t n)) where the caller has no x_scales.
// Includes exactly the kernel header s2_expert_grouped.cpp included (s2_expert_grouped_b70.hpp), so its device image is unchanged.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>

#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "s2_expert_grouped_b70.hpp"

namespace own::xe_orch::s2 {

namespace oe = ::own::s2_expert_b70;
using ::own::xe_shim::DeviceError;
using ::own::xe_shim::finish_if_sync;

inline uint64_t hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff) { return oe::scratch_bytes(n_hits, n_embd, n_ff); }

template <class QuantFn>
inline void hit_grouped_s2(sycl::queue& q, void* stream, const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                           int64_t n_hits, int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out,
                           const float* x_scales, QuantFn quant) {
    if (n_hits <= 0) return;
    finish_if_sync(stream, oe::hit_pipeline(q, blob_base, slot_index, dst_index, nullptr, n_hits, blob_bytes, x_q8_0, scratch, out,
                                            x_scales, 0, quant));
}

inline void hit_select(sycl::queue& q, void* stream, const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot,
                       int32_t* dst, int32_t* count) {
    if (k < 1 || k > 32) throw DeviceError("moe_hit_select: k must be 1..32");
    finish_if_sync(stream, oe::launch_hit_select(q, ids, res_row, k, n_expert, slot, dst, count));
}

template <class QuantFn>
inline void hit_grouped_s2_dev(sycl::queue& q, void* stream, const uint8_t* blob_base, const int32_t* slot_index,
                               const int32_t* dst_index, const int32_t* d_count, int64_t cap, int64_t blob_bytes,
                               const uint8_t* x_q8_0, void* scratch, float* out, const float* x_scales, QuantFn quant) {
    if (cap <= 0) return;
    finish_if_sync(stream, oe::hit_pipeline(q, blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, scratch, out,
                                            x_scales, 0, quant));
}

inline void hit_select_multi(sycl::queue& q, void* stream, const int32_t* ids, const int32_t* res_row, int n, int n_expert,
                             int32_t* slot, int32_t* dst, int32_t* count) {
    if (n < 1 || n > 128) throw DeviceError("moe_hit_select_multi: n must be 1..128");
    finish_if_sync(stream, oe::launch_hit_select_multi(q, ids, res_row, n, n_expert, slot, dst, count));
}

template <class QuantFn>
inline void hit_grouped_s2_multi(sycl::queue& q, void* stream, const uint8_t* blob_base, const int32_t* slot_index,
                                 const int32_t* dst_index, const int32_t* d_count, int64_t cap, int64_t blob_bytes,
                                 const uint8_t* x_q8_0, const float* x_scales, int k_per_token, void* scratch, float* out,
                                 QuantFn quant) {
    if (cap <= 0) return;
    finish_if_sync(stream, oe::hit_pipeline(q, blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, scratch, out,
                                            x_scales, k_per_token, quant));
}

inline void group_resident(sycl::queue& q, void* stream, const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                           unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst, int32_t* ent_tok) {
    if (n < 1 || n > 128) throw DeviceError("moe_group_resident: n must be 1..128");
    finish_if_sync(stream, oe::launch_group_resident(q, ids, n, k_per_tok, base, blob, grp_ptr, grp_start, counts, ent_dst, ent_tok));
}

template <class QuantFn>
inline void grouped_s2(sycl::queue& q, void* stream, const unsigned long long* grp_ptr, const int32_t* grp_start,
                       const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                       int64_t cap_entries, const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, QuantFn quant) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    finish_if_sync(stream, oe::launch_grouped_s2(q, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_0,
                                                 x_scales, scratch, out, quant));
}

inline void hit_add(sycl::queue& q, void* stream, float* parts, const float* hit_out, const int32_t* dst, const int32_t* count,
                    int64_t cap, int64_t n_embd) {
    if (cap <= 0) return;
    finish_if_sync(stream, oe::launch_hit_add(q, parts, hit_out, dst, count, cap, n_embd));
}

/// The CPU-order variant is experimental; the slim form runs the plain pipeline over fp32 activation scales.
template <class QuantFn>
inline void hit_grouped_s2_cpu_order(sycl::queue& q, void* stream, const uint8_t* blob_base, const int32_t* slot_index,
                                     const int32_t* dst_index, int64_t n_hits, int64_t blob_bytes, const uint8_t* x_q8_0,
                                     void* scratch, float* out, const float* x_scales, QuantFn quant) {
    if (n_hits <= 0) return;
    if (x_scales == nullptr) throw DeviceError("moe_hit_grouped_s2_cpu_order requires fp32 activation scales");
    hit_grouped_s2(q, stream, blob_base, slot_index, dst_index, n_hits, blob_bytes, x_q8_0, scratch, out, x_scales, quant);
}

}  // namespace own::xe_orch::s2
