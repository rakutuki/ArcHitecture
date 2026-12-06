// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_native_qsa_b70.hpp - ArcHitecture Phase 18 Batch 2E: the argument checks and the launches of the QSA RMS norm
// (weighted, with a q8_1 side output, grouped) and of the sigmoid output gate.  src/kernels/xe/native_qsa.cpp used to hold them.
// `QueueOf` is a callable returning the stream's sycl::queue&; it is asked only after the checks pass.  Pure MIT, header only.
#pragma once

#include "xe_device_helpers_b70.hpp"   // first: the device-target macros the kernel headers below need
#include "native_qsa_norm_b70.hpp"
#include "qsa_ops_b70.hpp"
#include "xe_shim_helpers_b70.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace own::xe_orch::native_qsa {

namespace detail {
inline std::size_t elements(int cols, int rows) {
    if (cols <= 0 || rows <= 0 || std::uint64_t(cols) * rows > std::uint64_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("native QSA requires positive bounded dimensions");
    return std::size_t(cols) * rows;
}
inline bool valid(const void* ptr, std::size_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(ptr);
    return ptr && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
inline bool overlap(const void* a, std::size_t an, const void* b, std::size_t bn) {
    const auto ap = reinterpret_cast<std::uintptr_t>(a), bp = reinterpret_cast<std::uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
inline void buffers(const float* input, std::size_t in_bytes, const float* weight, std::size_t weight_bytes, float* output,
                    void* stream) {
    if (!stream || !valid(input, in_bytes) || !valid(weight, weight_bytes) || !valid(output, in_bytes) ||
        overlap(input, in_bytes, weight, weight_bytes) || overlap(output, in_bytes, weight, weight_bytes) ||
        (input != output && overlap(input, in_bytes, output, in_bytes)))
        throw std::invalid_argument("native QSA requires a stream, aligned spans, and disjoint buffers or exact input/output alias");
}
inline void check_epsilon(float epsilon) {
    if (!std::isfinite(epsilon) || epsilon < 0.0f) throw std::invalid_argument("native QSA requires finite nonnegative epsilon");
}
// a device that takes no 1024-item work-group (the UHD 770: 512) sums the long rows in another order
inline int norm_wg(const sycl::queue& q, int n_cols) { return n_cols < 1024 ? 256 : ::own::xe_dev::work_group_upto_1024(q); }
}  // namespace detail

/// RMS norm with a per-column weight (one group).
template <class QueueOf>
inline void rms_norm_weighted(QueueOf&& queue_of, const float* input, const float* gamma, float* output, int n_cols, int n_rows,
                              float epsilon, void* stream) {
    const auto count = detail::elements(n_cols, n_rows);
    detail::check_epsilon(epsilon);
    detail::buffers(input, count * 4, gamma, std::size_t(n_cols) * 4, output, stream);
    sycl::queue& q = queue_of();
    ::own::native_qsa_norm_b70::norm_dispatch_b70(q, detail::norm_wg(q, n_cols), input, gamma, output, n_cols, n_rows, epsilon);
}

/// The same, with the q8_1 quantization of the result written to `x_q8_1` (32 | n_cols).
template <class QueueOf>
inline void rms_norm_weighted_q8_1(QueueOf&& queue_of, const float* input, const float* gamma, float* output, void* x_q8_1,
                                   int n_cols, int n_rows, float epsilon, void* stream) {
    const auto count = detail::elements(n_cols, n_rows);
    detail::check_epsilon(epsilon);
    if (n_cols % 32 != 0 || x_q8_1 == nullptr) throw std::invalid_argument("the q8_1 output needs 32 | n_cols");
    detail::buffers(input, count * 4, gamma, std::size_t(n_cols) * 4, output, stream);
    sycl::queue& q = queue_of();
    ::own::native_qsa_norm_b70::norm_dispatch_b70(q, detail::norm_wg(q, n_cols), input, gamma, output, n_cols, n_rows, epsilon, 1,
                                                  x_q8_1);
}

/// RMS norm with `groups` weight rows.
template <class QueueOf>
inline void rms_norm_grouped(QueueOf&& queue_of, const float* input, const float* gamma, float* output, int n_cols, int groups,
                             int n_rows, float epsilon, void* stream) {
    if (groups < 1) throw std::invalid_argument("native QSA requires positive bounded dimensions");
    const auto count = detail::elements(n_cols, n_rows);
    detail::check_epsilon(epsilon);
    detail::buffers(input, count * 4, gamma, std::size_t(n_cols) * groups * 4, output, stream);
    sycl::queue& q = queue_of();
    ::own::native_qsa_norm_b70::norm_dispatch_b70(q, detail::norm_wg(q, n_cols), input, gamma, output, n_cols, n_rows, epsilon, groups);
}

/// The sigmoid output gate: attn * sigmoid(the gate half of q_full).
template <class QueueOf>
inline void gate_apply(QueueOf&& queue_of, const float* attn, const float* q_full, float* output, int n_head, int head_dim,
                       void* stream) {
    const auto count = detail::elements(head_dim, n_head);
    detail::buffers(attn, count * 4, q_full, count * 8, output, stream);
    ::own::qsa_ops_b70::qsa_gate_apply_b70(queue_of(), attn, q_full, output, n_head, head_dim);
}

// Phase 20 (Track 2 round 2): the forms that look the queue up themselves.  `RT`: the shim's tail::Rt<runtime>; the queue is asked only
// after the checks pass, and the checks refuse a null stream first.
template <class RT>
inline void rms_norm_weighted(void* stream, const float* input, const float* gamma, float* output, int n_cols, int n_rows, float epsilon) {
    rms_norm_weighted([stream]() -> sycl::queue& { return RT::q(stream); }, input, gamma, output, n_cols, n_rows, epsilon, stream);
}
template <class RT>
inline void rms_norm_weighted_q8_1(void* stream, const float* input, const float* gamma, float* output, void* x_q8_1, int n_cols,
                                   int n_rows, float epsilon) {
    rms_norm_weighted_q8_1([stream]() -> sycl::queue& { return RT::q(stream); }, input, gamma, output, x_q8_1, n_cols, n_rows, epsilon,
                           stream);
}
template <class RT>
inline void rms_norm_grouped(void* stream, const float* input, const float* gamma, float* output, int n_cols, int groups, int n_rows,
                             float epsilon) {
    rms_norm_grouped([stream]() -> sycl::queue& { return RT::q(stream); }, input, gamma, output, n_cols, groups, n_rows, epsilon, stream);
}
template <class RT>
inline void gate_apply(void* stream, const float* attn, const float* q_full, float* output, int n_head, int head_dim) {
    gate_apply([stream]() -> sycl::queue& { return RT::q(stream); }, attn, q_full, output, n_head, head_dim, stream);
}

}  // namespace own::xe_orch::native_qsa
