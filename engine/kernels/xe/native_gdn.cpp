// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/native_gdn.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_native_gdn_b70.hpp"
namespace archi::kernels {
namespace ox = ::own::xe_orch::native_gdn;
static_assert(ox::kMaxSnaps == kNativeGdnMaxSnaps, "kNativeGdnMaxSnaps mismatch");
void native_gdn_set_enabled(bool value) { ox::enabled.store(value, std::memory_order_relaxed); }
bool native_gdn_enabled() { return ox::enabled.load(std::memory_order_relaxed); }
void native_gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta, float* output, const GdnShapes& shape, void* stream) {
    ox::step(core::Runtime::get().stream(stream), stream != nullptr, state, q, k, v, gate, beta, output, shape.S, shape.h_k, shape.h_v);
}
void native_gdn_step_rows(float* state, const float* h, int64_t h_stride, const float* gate, const float* beta, float* output, int64_t out_stride,
                          int T, float* const* snaps, int n_snaps, const GdnShapes& shape, void* stream) {
    ox::step_rows(core::Runtime::get().stream(stream), stream != nullptr, state, h, h_stride, gate, beta, output, out_stride, T, snaps, n_snaps, shape.S, shape.h_k, shape.h_v);
}
}
