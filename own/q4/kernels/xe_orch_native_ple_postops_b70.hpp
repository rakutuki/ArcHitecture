// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_native_ple_postops_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
// own/q4/kernels/xe_orch_native_ple_postops_b70.hpp - ArcHitecture Phase 18 Batch 2D: the host-side orchestration of the Xe native PLE
// post-ops (span validation, the gate / gated-value / conv-residual launches, the batch path), free of any engine header.  The
// per-group RMS norms between the stages are the engine's (native_gr_rms_norm_weighted), called by the shim.  Pure MIT, header only.
#pragma once

#include "ngram_ple_q4.hpp"   // B1: the Q4 PLE / n-gram geometry (own/q4/kernels/ngram_ple_q4.hpp)

#include <sycl/sycl.hpp>

#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "../../kernels/xe_device_helpers_b70.hpp"
#include "../../kernels/m52_m53_flags_b70.hpp"
#include "../../kernels/m16_common_b70.hpp"
#include "ple_postops_single_b70.hpp"
#include "head_embed_ple_b70.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace own::xe_orch::native_ple_postops {

namespace ps = ::own::ple_postops_single_b70;

inline constexpr int N = 2048, H = 4, D = N * H, HISTORY = 9;

struct Span { const void* p; size_t bytes; size_t alignment; };
inline bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y + b.bytes && y < x + a.bytes;
}
inline void validate_span(Span span) {
    const auto p = reinterpret_cast<uintptr_t>(span.p);
    if (!p || p % span.alignment || p > std::numeric_limits<uintptr_t>::max() - span.bytes)
        throw std::invalid_argument("native PLE postops require nonnull aligned bounded spans");
}

/// The argument checks of the single-token path: an explicit stream, nonnull aligned bounded spans, no output over an input.
inline void validate(const void* stream, const float* projected_key, const float* hidden, const float* value, const float* history,
                     const float* norm_key, const float* norm_query, const float* norm_conv, const uint16_t* conv1d_f16,
                     const float* key, const float* query, const float* gate, const float* gated, const float* normalized,
                     const float* conv, const float* result) {
    if (!stream) throw std::invalid_argument("native PLE postops require an explicit stream");
    const Span inputs[] = {{projected_key, D * 4, 4}, {hidden, D * 4, 4}, {value, N * 4, 4}, {history, HISTORY * D * 4, 4},
                           {norm_key, D * 4, 4}, {norm_query, D * 4, 4}, {norm_conv, D * 4, 4}, {conv1d_f16, 4 * D * 2, 2}};
    const Span outputs[] = {{key, D * 4, 4}, {query, D * 4, 4}, {gate, H * 4, 4}, {gated, D * 4, 4}, {normalized, D * 4, 4},
                            {conv, D * 4, 4}, {result, D * 4, 4}};
    for (const auto& span : inputs) validate_span(span);
    for (const auto& span : outputs) validate_span(span);
    for (size_t i = 0; i < 7; ++i) {
        for (size_t j = 0; j < 8; ++j)
            if (!(i == 6 && j == 1 && result == hidden) && overlaps(outputs[i], inputs[j]))
                throw std::invalid_argument("native PLE postops output overlaps an input or weight");
        for (size_t j = i + 1; j < 7; ++j)
            if (!(i == 1 && j == 4 && query == normalized) && overlaps(outputs[i], outputs[j]))
                throw std::invalid_argument("native PLE postops writable spans overlap");
    }
}

/// The per-group gate from the normed key and query, then the gated value (after the shim's two key/query norms).
inline void gate_and_gated(sycl::queue& q, const float* key, const float* query, float* gate, const float* value, float* gated) {
    ps::ple_gate_b70(q, key, query, gate, H, 1.0f / std::sqrt(float(N)));
    ps::ple_gated_value_b70(q, value, gate, gated);
}

/// The dilated convolution and the residual (after the shim's norm of the gated value).
inline void conv_residual(sycl::queue& q, const float* normalized, const float* history, const uint16_t* conv1d_f16, float* conv,
                          float* result, const float* hidden, const float* gated) {
    ps::ple_conv_residual_b70(q, normalized, history, conv1d_f16, conv, result, hidden, gated);
}

inline void batch_snap(sycl::queue& q, bool have_stream, float* key, float* hidden, const float* value, float* history,
                       const float* norm_key, const float* norm_query, const float* norm_conv, const uint16_t* conv1d_f16,
                       float* query_norm, float* gated, float* gate_out, int T, float* snap) {
    if (!have_stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate_out)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");
    if (!(norm_key && norm_query && norm_conv && conv1d_f16))
        throw std::invalid_argument("native PLE postops batch: null weights");
    ::own::head_embed_ple_b70::ple_postops_batch_snap_b70(q, key, hidden, value, history, norm_key, norm_query, norm_conv, conv1d_f16,
                                                          query_norm, gated, gate_out, T, snap);
}

}  // namespace own::xe_orch::native_ple_postops
