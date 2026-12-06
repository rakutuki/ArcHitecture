// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_orch_s_gemv_b70.hpp - ArcHitecture Phase 18 Batch 2C: the orchestration of src/kernels/xe/s_gemv.cpp (form checks, launch) in pure MIT.
// Includes only what that translation unit always had (s_gemv_b70.hpp), so the SPIR-V of the TU does not change.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>

#include "kernels/s_gemv_b70.hpp"
#include "kernels/xe_shim_helpers_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"

namespace own::xe_orch::s_gemv {

namespace detail {
/// Any struct with code_bits, code_bias, group_elems, codebook (an enum) and has_offset (the engine's SForm).
template <class SF>
inline ::own::m15::SFormPod to_pod(const SF& f) {
    ::own::m15::SFormPod p;
    p.code_bits = f.code_bits;
    p.code_bias = f.code_bias;
    p.group_elems = f.group_elems;
    p.codebook_id = (int) f.codebook;
    p.has_offset = f.has_offset;
    return p;
}
[[noreturn]] inline void fail(const std::string& msg) { throw xe_shim::DeviceError(msg); }
}  // namespace detail

/// Q8_K activations x split S-form weights; the caller waits on the event when it was called without a stream.
template <class SF>
inline sycl::event s_gemv_q8k_split(sycl::queue& q, const std::uint8_t* x_q8k, const std::uint8_t* codes, const float* scales,
                                    const float* offset, float* y, std::int64_t n_in, std::int64_t n_out, const SF& form) {
    using detail::fail;
    const char* who = "s_gemv_q8k_split";
    if (form.group_elems <= 0 || n_in % form.group_elems != 0)
        fail(std::string(who) + ": n_in " + std::to_string(n_in) + " is not a multiple of group_elems " + std::to_string(form.group_elems));
    if (n_in % 256 != 0)
        fail(std::string(who) + ": n_in " + std::to_string(n_in) + " is not a multiple of the Q8_K block 256");
    const int gs = ::own::s_gemv_b70::shift_of(form.group_elems);
    if ((1 << gs) != form.group_elems)
        fail("s_gemv_q8k_split: group_elems " + std::to_string(form.group_elems) + " is not a power of two");
    if (form.group_elems % 16 != 0)
        fail("s_gemv_q8k_split: group_elems " + std::to_string(form.group_elems) + " is not a multiple of 16");
    if (form.code_bits != 4 && form.code_bits != 8)
        fail("s_gemv_q8k_split: code_bits " + std::to_string(form.code_bits) + " has no Q8_K contract");
    return ::own::s_gemv_b70::launch_q8k_split(q, x_q8k, codes, scales, offset, y, n_in, n_out, detail::to_pod(form));
}

/// Q8_0 activations x split S-form weights; the caller waits on the event when it was called without a stream.
template <class SF>
inline sycl::event s_gemv_q8_0_split(sycl::queue& q, const std::uint8_t* x_q8_0, const std::uint8_t* codes, const float* scales,
                                     const float* offset, float* y, std::int64_t n_in, std::int64_t n_out, const SF& form) {
    using detail::fail;
    if (n_in % 32 != 0) fail("s_gemv_q8_0_split: n_in " + std::to_string(n_in) + " is not a multiple of 32");
    if (form.group_elems <= 0 || (form.group_elems & (form.group_elems - 1)) != 0)
        fail("s_gemv_q8_0_split: group_elems must be a power of two, got " + std::to_string(form.group_elems));
    // sixteen, not four: a lane-iteration takes QE = 16 consecutive elements under one scale, so a group of 4 or 8
    // would read the wrong scale for most of them (upstream 7ed0e90)
    if (form.group_elems % 16 != 0)
        fail("s_gemv_q8_0_split: group_elems " + std::to_string(form.group_elems) + " is not a multiple of 16");
    if (form.code_bits != 4 && form.code_bits != 8)
        fail("s_gemv_q8_0_split: code_bits " + std::to_string(form.code_bits) + " has no Q8_0 contract");
    return ::own::s_gemv_b70::launch_q8_0_split(q, x_q8_0, codes, scales, offset, y, n_in, n_out, detail::to_pod(form));
}

/// Stream-aware forms (Phase 20): nothing to do for n_in / n_out <= 0; waits unless a stream was given.  `RT`: the shim's tail::Rt<runtime>.
template <class RT, class SF>
inline void s_gemv_q8k_split(void* stream, const std::uint8_t* x, const std::uint8_t* codes, const float* scales, const float* offset,
                             float* y, std::int64_t n_in, std::int64_t n_out, const SF& form) {
    if (n_in <= 0 || n_out <= 0) return;
    RT::sync(stream, s_gemv_q8k_split(RT::q(stream), x, codes, scales, offset, y, n_in, n_out, form), "s_gemv_q8k_split");
}
template <class RT, class SF>
inline void s_gemv_q8_0_split(void* stream, const std::uint8_t* x, const std::uint8_t* codes, const float* scales, const float* offset,
                              float* y, std::int64_t n_in, std::int64_t n_out, const SF& form) {
    if (n_in <= 0 || n_out <= 0) return;
    RT::sync(stream, s_gemv_q8_0_split(RT::q(stream), x, codes, scales, offset, y, n_in, n_out, form), "s_gemv_q8_0_split");
}

}  // namespace own::xe_orch::s_gemv
