// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_ple_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/kernels/xe_orch_ple_b70.hpp - ArcHitecture Phase 18 Batch 2D: the host-side orchestration of the Xe PLE block (the two opt-in
// switches, the history advance with its wait-unless-streamed rule, the block's dispatch over the engine's kernels handed in as
// `Ops`), free of any engine header.  Pure MIT, header only (SYCL 2020).  Includes exactly the kernel header the old ple.cpp did.
#pragma once

#include <sycl/sycl.hpp>

#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "ple_b70.hpp"

#include <cstdint>

namespace own::xe_orch::ple {

namespace own_ple = ::own::ple_b70;
namespace sh = ::own::xe_shim;

using Weights = own_ple::Weights;
using Out = own_ple::Out;
using Bufs = own_ple::Bufs;

inline bool native_bf16 = false;      // the native Q8_1 / BF16 MMVF key projection
inline bool native_postops = false;   // the native post-ops block

inline void history_advance(sycl::queue& q, void* st, float* hist, const float* normalized) {
    sh::finish_if_sync(st, own_ple::history_advance(q, hist, normalized));
}

inline uint64_t scratch_bytes() { return own_ple::scratch_bytes(); }

/// The block over `ops` (the other modules' kernels it calls); nothing here synchronizes (it is captured).
template <class Ops>
inline void block(const Ops& ops, sycl::queue& q, void* st, const float* emb, const float* hidden, const float* hist_rows,
                  const Weights& w, Out& out, void* scratch) {
    own_ple::block(ops, q, st != nullptr, emb, hidden, hist_rows, w, out, scratch, native_bf16, native_postops);
}

}  // namespace own::xe_orch::ple
