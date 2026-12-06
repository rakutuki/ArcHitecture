// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_orch_s2_gemv_b70.hpp - ArcHitecture Phase 18 Batch 2C: the orchestration of src/kernels/xe/s2_gemv.cpp (shape check, launch) in pure MIT.
// Includes only what that translation unit always had (s_gemv_b70.hpp), so the SPIR-V of the TU does not change.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>

#include "kernels/s_gemv_b70.hpp"
#include "kernels/xe_shim_helpers_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"

namespace own::xe_orch::s2_gemv {

/// s2_gemv_q8 on `q`; the caller waits on the returned event when it was called without a stream.
inline sycl::event s2_gemv_q8(sycl::queue& q, const std::uint8_t* act, const std::uint8_t* codes, const float* scales, float* y,
                              std::int64_t n_in, std::int64_t n_out, int threads_per_row) {
    if (n_in % 32 != 0 || n_in % 64 != 0)
        throw xe_shim::DeviceError("s2_gemv_q8: n_in " + std::to_string(n_in) + " must be a multiple of 64");
    return ::own::s_gemv_b70::launch_s2_gemv_q8(q, act, codes, scales, y, n_in, n_out, threads_per_row);
}

/// Stream-aware form (Phase 20): nothing to do for n_in / n_out <= 0; waits unless a stream was given.
template <class RT>
inline void s2_gemv_q8(void* stream, const std::uint8_t* act, const std::uint8_t* codes, const float* scales, float* y, std::int64_t n_in,
                       std::int64_t n_out, int threads_per_row) {
    if (n_in <= 0 || n_out <= 0) return;
    RT::sync(stream, s2_gemv_q8(RT::q(stream), act, codes, scales, y, n_in, n_out, threads_per_row), "s2_gemv_q8");
}

}  // namespace own::xe_orch::s2_gemv
