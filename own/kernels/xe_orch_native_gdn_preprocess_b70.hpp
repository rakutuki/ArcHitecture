// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_orch_native_gdn_preprocess_b70.hpp - ArcHitecture Phase 18 Batch 2D: the host-side orchestration of the Xe native GDN
// preprocessing (convolution + SiLU, L2 norm, beta gate, decay gate, output norm): stream / count / span-validity / disjointness
// checks, then the launch, free of any engine header.  Pure MIT, header only (SYCL 2020).
#pragma once

#include <sycl/sycl.hpp>

#include "kernels/xe_shim_helpers_b70.hpp"
#include "kernels/gdn_step_b70.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace own::xe_orch::native_gdn_preprocess {

namespace gs = ::own::gdn_step_b70;

inline constexpr int S = 128;

struct Span { const void* pointer; size_t bytes; };
inline void valid(Span span) {
    const auto address = reinterpret_cast<uintptr_t>(span.pointer);
    if (!span.pointer || address % sizeof(float) || span.bytes > UINTPTR_MAX - address)
        throw std::invalid_argument("native GDN preprocessing requires aligned nonnull valid spans");
}
inline void disjoint(Span a, Span b) {
    const auto ap = reinterpret_cast<uintptr_t>(a.pointer), bp = reinterpret_cast<uintptr_t>(b.pointer);
    if (ap < bp + b.bytes && bp < ap + a.bytes) throw std::invalid_argument("native GDN preprocessing requires disjoint writable spans");
}
inline void count_and_stream(int64_t count, void* stream) {
    if (!stream || count <= 0 || count > 65535)
        throw std::invalid_argument("native GDN preprocessing requires a stream and count in [1,65535]");
}
inline void norm_geometry(int64_t rows, int64_t cols, float epsilon, void* stream) {
    count_and_stream(rows, stream);
    if (cols != S || !std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("native GDN norm requires width 128 and finite nonnegative epsilon");
}

inline void conv_silu(sycl::queue& q, void* st, float* history, const float* input, const float* weights, float* raw_output,
                      float* silu_output, int64_t channels, int64_t d_conv) {
    count_and_stream(channels, st);
    if (d_conv != 4) throw std::invalid_argument("native GDN convolution requires four taps");
    const size_t bytes = size_t(channels) * sizeof(float);
    const Span writable[] = {{history, 3 * bytes}, {raw_output, bytes}, {silu_output, bytes}};
    const Span inputs[] = {{input, bytes}, {weights, 4 * bytes}};
    for (auto span : writable) valid(span);
    for (auto span : inputs) valid(span);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < i; ++j) disjoint(writable[i], writable[j]);
        for (auto span : inputs) disjoint(writable[i], span);
    }
    gs::native_gdn_conv_silu(q, history, input, weights, raw_output, silu_output, channels);
}

inline void l2_norm(sycl::queue& q, void* st, float* input, int64_t rows, int64_t cols, float epsilon) {
    norm_geometry(rows, cols, epsilon, st);
    valid({input, size_t(rows) * S * sizeof(float)});
    gs::native_gdn_l2_norm(q, input, rows, epsilon);
}

inline void beta_gate(sycl::queue& q, void* st, float* beta, int64_t heads) {
    count_and_stream(heads, st);
    valid({beta, size_t(heads) * sizeof(float)});
    gs::native_gdn_beta_gate(q, beta, heads);
}

inline void decay_gate(sycl::queue& q, void* st, const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t heads) {
    count_and_stream(heads, st);
    const size_t bytes = size_t(heads) * sizeof(float);
    const Span output{gate, bytes};
    valid(output);
    for (auto input : {Span{alpha, bytes}, Span{dt, bytes}, Span{ssm_a, bytes}}) {
        valid(input);
        disjoint(output, input);
    }
    gs::native_gdn_gate(q, alpha, dt, ssm_a, gate, heads);
}

inline void out_norm(sycl::queue& q, void* st, const float* output, const float* z, const float* gamma, float* destination,
                     int64_t heads, int64_t cols, float epsilon, bool silu_gate) {
    norm_geometry(heads, cols, epsilon, st);
    const size_t bytes = size_t(heads) * S * sizeof(float);
    const Span writable{destination, bytes};
    valid(writable);
    for (auto input : {Span{output, bytes}, Span{z, bytes}, Span{gamma, S * sizeof(float)}}) {
        valid(input);
        disjoint(writable, input);
    }
    gs::native_gdn_out_norm(q, output, z, gamma, destination, heads, epsilon, silu_gate);
}

}  // namespace own::xe_orch::native_gdn_preprocess
