// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_orch_native_gdn_b70.hpp - ArcHitecture Phase 18 Batch 2D: the host-side orchestration of the Xe native GDN step (one
// token, and a window of rows with state snapshots): stream / geometry / span checks, then the launch, free of any engine header.
// Pure MIT, header only (SYCL 2020).  Includes exactly the kernel header the old native_gdn.cpp did.
#pragma once

#include <sycl/sycl.hpp>

#include "kernels/gdn_step_b70.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace own::xe_orch::native_gdn {

namespace gs = ::own::gdn_step_b70;

inline constexpr int S = 128;
inline constexpr int kMaxSnaps = gs::kMaxSnaps;
inline std::atomic<bool> enabled{false};   // the engine's opt-in switch

inline bool valid_span(const void* pointer, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    return pointer && address % sizeof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
inline bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}

inline void step(sycl::queue& queue, bool have_stream, float* state, const float* q, const float* k, const float* v, const float* gate,
                 const float* beta, float* output, int64_t shape_S, int64_t h_k, int64_t h_v) {
    if (!have_stream || shape_S != S || h_k <= 0 || h_v <= 0 || h_v > 65535 || h_v % h_k != 0)
        throw std::invalid_argument("native GDN requires a stream, S=128 and positive divisible head counts <=65535");
    const size_t state_bytes = size_t(S) * S * size_t(h_v) * sizeof(float);
    const size_t qk_bytes = size_t(S) * size_t(h_k) * sizeof(float);
    const size_t output_bytes = size_t(S) * size_t(h_v) * sizeof(float);
    const size_t head_bytes = size_t(h_v) * sizeof(float);
    if (!valid_span(state, state_bytes) || !valid_span(output, output_bytes) || overlap(state, state_bytes, output, output_bytes))
        throw std::invalid_argument("native GDN requires aligned, disjoint state and output spans");
    const void* inputs[] = {q, k, v, gate, beta};
    const size_t bytes[] = {qk_bytes, qk_bytes, output_bytes, head_bytes, head_bytes};
    for (int i = 0; i < 5; ++i) {
        if (!valid_span(inputs[i], bytes[i]) || overlap(state, state_bytes, inputs[i], bytes[i]) ||
            overlap(output, output_bytes, inputs[i], bytes[i]))
            throw std::invalid_argument("native GDN requires aligned input spans disjoint from state and output");
    }
    gs::native_gdn_step(queue, state, q, k, v, gate, beta, output, h_k, h_v);
}

inline void step_rows(sycl::queue& queue, bool have_stream, float* state, const float* h, int64_t h_stride, const float* gate,
                      const float* beta, float* output, int64_t out_stride, int T, float* const* snaps, int n_snaps, int64_t shape_S,
                      int64_t h_k, int64_t h_v) {
    if (!have_stream || shape_S != S || h_k <= 0 || h_v <= 0 || h_v > 65535 || h_v % h_k != 0 || T < 1 || n_snaps < 0 ||
        n_snaps > kMaxSnaps || n_snaps >= T)
        throw std::invalid_argument("native GDN rows: S=128, divisible head counts, 1 <= T, n_snaps < T and <= 8");
    gs::native_gdn_step_rows(queue, state, h, h_stride, gate, beta, output, out_stride, T, snaps, n_snaps, h_k, h_v);
}

}  // namespace own::xe_orch::native_gdn
