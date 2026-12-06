// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_prefill_moe_mmq_b70.hpp - ArcHitecture Phase 18 Batch 2E: the launches of the prompt path's MMQ helper steps - the gather
// of the expert blobs into the dequant scratch, SwiGLU and iota - that src/prefill/moe_mmq.cpp used to hold, over
// own/kernels/moe_mmq_ops_b70.hpp.  The engine's gather-group struct is a template parameter, read field by field.  Pure MIT, header only.
#pragma once

#include "moe_mmq_ops_b70.hpp"
#include "xe_shim_helpers_b70.hpp"

#include <cstddef>
#include <cstdint>

namespace own::xe_orch::prefill_moe_mmq {

/// The most blobs one gather group holds.
constexpr int kGatherMax = ::own::moe_mmq_ops_b70::kGatherMax;

/// Gathers one expert's gate / up / down blobs into the contiguous scratch.
inline void gather_native(sycl::queue& q, const void* gate, const void* up, size_t gu_half_bytes, const void* down, size_t d_bytes,
                          void* gu_dst, void* d_dst) {
    ::own::moe_mmq_ops_b70::gather_native(q, gate, up, gu_half_bytes, down, d_bytes, gu_dst, d_dst);
}

/// Gathers a group of experts (`Group`: blob, first, n); false where the kernel does not take the group.
template <class Group>
inline bool gather_native_group(sycl::queue& q, const Group& g, size_t up_off, size_t gu_half_bytes, size_t down_off, size_t d_bytes,
                                void* gu_dst, size_t gu_stride, void* d_dst, size_t d_stride) {
    return ::own::moe_mmq_ops_b70::gather_native_group(q, g.blob, g.first, g.n, up_off, gu_half_bytes, down_off, d_bytes, gu_dst,
                                                       gu_stride, d_dst, d_stride);
}

/// SwiGLU (clamped at `lim`) of `rows` rows of n_ff, from interleaved or split gate / up.
inline void swiglu(sycl::queue& q, const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved, float lim) {
    ::own::moe_mmq_ops_b70::swiglu(q, gu, h, rows, n_ff, interleaved, lim);
}

/// dst[i] = i for i < n.
inline void iota(sycl::queue& q, int32_t* dst, int64_t n) { ::own::moe_mmq_ops_b70::iota(q, dst, n); }

}  // namespace own::xe_orch::prefill_moe_mmq
