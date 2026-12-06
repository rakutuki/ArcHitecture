// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_orch_quantize_act_b70.hpp - ArcHitecture Phase 18 Batch 2C: the orchestration of src/kernels/xe/quantize_act.cpp (size checks, launch) in pure MIT.
// Includes only what that translation unit always had (quantize_act_b70.hpp), so the SPIR-V of the TU does not change.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <optional>
#include <string>

#include "kernels/quantize_act_b70.hpp"
#include "kernels/xe_shim_helpers_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"

namespace own::xe_orch::quantize_act {

/// Each function returns the kernel's event, or nullopt when n <= 0 (nothing launched); the caller waits on the event when it
/// was called without a stream.
namespace qa_detail {
inline void require_multiple(std::int64_t n, int block, const char* what) {
    if (n % block != 0)
        throw xe_shim::DeviceError(std::string(what) + ": n " + std::to_string(n) + " is not a multiple of " + std::to_string(block));
}
}  // namespace qa_detail

inline std::optional<sycl::event> quantize_q8_0(sycl::queue& q, const float* x, std::uint8_t* blocks, std::int64_t n) {
    if (n <= 0) return std::nullopt;
    qa_detail::require_multiple(n, ::own::quantize_act_b70::kQK8_0, "quantize_q8_0");
    return ::own::quantize_act_b70::quantize_q8_0(q, x, blocks, n);
}

inline std::optional<sycl::event> quantize_q8_0_scaled(sycl::queue& q, const float* x, std::uint8_t* blocks, float* scales,
                                                       std::int64_t n) {
    if (n <= 0) return std::nullopt;
    qa_detail::require_multiple(n, ::own::quantize_act_b70::kQK8_0, "quantize_q8_0_scaled");
    if (scales == nullptr) throw xe_shim::DeviceError("quantize_q8_0_scaled: scales is null");
    return ::own::quantize_act_b70::quantize_q8_0_scaled(q, x, blocks, scales, n);
}

inline std::optional<sycl::event> dequant_q8_0(sycl::queue& q, const std::uint8_t* blocks, float* x, std::int64_t n) {
    if (n <= 0) return std::nullopt;
    return ::own::quantize_act_b70::dequant_q8_0(q, blocks, x, n);
}

inline std::optional<sycl::event> quantize_q8_K(sycl::queue& q, const float* x, std::uint8_t* blocks, std::int64_t n) {
    if (n <= 0) return std::nullopt;
    qa_detail::require_multiple(n, ::own::quantize_act_b70::kQK_K, "quantize_q8_K");
    // d is stored as one 4-byte word: the blocks must be 4-byte aligned
    if ((std::uintptr_t) blocks % 4 != 0) throw xe_shim::DeviceError("quantize_q8_K: blocks is not 4-byte aligned");
    return ::own::quantize_act_b70::quantize_q8_K(q, x, blocks, n);
}

inline std::optional<sycl::event> dequant_q8_K(sycl::queue& q, const std::uint8_t* blocks, float* x, std::int64_t n) {
    if (n <= 0) return std::nullopt;
    return ::own::quantize_act_b70::dequant_q8_K(q, blocks, x, n);
}

/// Stream-aware forms (Phase 20): launch, then wait unless a stream was given.
template <class RT>
inline void quantize_q8_0(void* stream, const float* x, std::uint8_t* blocks, std::int64_t n) {
    RT::sync(stream, quantize_q8_0(RT::q(stream), x, blocks, n), "quantize_q8_0");
}
template <class RT>
inline void quantize_q8_0_scaled(void* stream, const float* x, std::uint8_t* blocks, float* scales, std::int64_t n) {
    RT::sync(stream, quantize_q8_0_scaled(RT::q(stream), x, blocks, scales, n), "quantize_q8_0_scaled");
}
template <class RT>
inline void dequant_q8_0(void* stream, const std::uint8_t* blocks, float* x, std::int64_t n) {
    RT::sync(stream, dequant_q8_0(RT::q(stream), blocks, x, n), "dequant_q8_0");
}
template <class RT>
inline void quantize_q8_K(void* stream, const float* x, std::uint8_t* blocks, std::int64_t n) {
    RT::sync(stream, quantize_q8_K(RT::q(stream), x, blocks, n), "quantize_q8_K");
}
template <class RT>
inline void dequant_q8_K(void* stream, const std::uint8_t* blocks, float* x, std::int64_t n) {
    RT::sync(stream, dequant_q8_K(RT::q(stream), blocks, x, n), "dequant_q8_K");
}

}  // namespace own::xe_orch::quantize_act
