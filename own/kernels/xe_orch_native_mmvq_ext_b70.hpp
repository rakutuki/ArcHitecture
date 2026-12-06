// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_orch_native_mmvq_ext_b70.hpp - ArcHitecture Phase 18 Batch 2C: the orchestration of src/kernels/xe/native_mmvq_ext.cpp (validation, launch)
// in pure MIT: the Q4_0, Q5_0, Q8_0, Q2_K, Q3_K, Q6_K, IQ4_NL and Q2_0 decode MMVQ (single and pair) and the SwiGLU / row-split kernels.
// Includes only the kernel headers that translation unit always had, so its SPIR-V does not change.  `has_stream` is whether the caller
// gave a stream (the shim already looked up the queue).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <stdexcept>

#include "kernels/m15_common_b70.hpp"
#include "kernels/mmvq_aux_b70.hpp"
#include "kernels/mmvq_extra_b70.hpp"
#include "kernels/xe_host_meta_b70.hpp"

namespace own::xe_orch::native_mmvq_ext {

namespace mmvq_ext_detail {
inline void require_stream(bool has_stream) {
    if (!has_stream) throw std::invalid_argument("native MMVQ requires an explicit stream");
}
inline void require_n_out(int n_out) {
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
}
}  // namespace mmvq_ext_detail

inline bool mmvq_ext_serves(int ggml_type) noexcept { return ::own::mmvq_extra_b70::supports(ggml_type); }

inline void mmvq_ext(sycl::queue& q, bool has_stream, int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                     int ncols, bool multi_exact) {
    namespace xh = ::own::xe_host_meta;
    if (!::own::mmvq_extra_b70::supports(ggml_type)) throw std::invalid_argument("unsupported native MMVQ GGML type");
    xh::validate_shape(n_in, ncols, ::own::mmvq_extra_b70::block_elems(ggml_type));
    mmvq_ext_detail::require_n_out(n_out);
    xh::validate_pointer(weights);
    xh::validate_pointer(x_q8_1);
    xh::validate_pointer(y);
    mmvq_ext_detail::require_stream(has_stream);
    ::own::mmvq_extra_b70::launch(q, ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, multi_exact);
}

/// The pair in one launch; false, launching nothing, for a type this file does not serve or a shape the pair kernel refuses.
inline bool mmvq_ext_pair(sycl::queue& q, bool has_stream, int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1,
                          float* y2, int n_in, int n_out, int ncols, bool multi_exact) {
    namespace xh = ::own::xe_host_meta;
    if (!::own::mmvq_extra_b70::supports(ggml_type)) return false;
    xh::validate_shape(n_in, ncols, ::own::mmvq_extra_b70::block_elems(ggml_type));
    mmvq_ext_detail::require_n_out(n_out);
    xh::validate_pointer(w1);
    xh::validate_pointer(w2);
    xh::validate_pointer(x_q8_1);
    xh::validate_pointer(y1);
    xh::validate_pointer(y2);
    mmvq_ext_detail::require_stream(has_stream);
    return ::own::mmvq_extra_b70::launch_pair(q, ggml_type, w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, multi_exact);
}

/// out = gate / (1 + exp(-gate)) * up in FP32; `out` may be `gate`.
inline void swiglu_f32(sycl::queue& q, bool has_stream, const float* gate, const float* up, float* out, int n_in, int ncols) {
    namespace xh = ::own::xe_host_meta;
    xh::validate_shape(n_in, ncols);
    xh::validate_pointer(gate);
    xh::validate_pointer(up);
    xh::validate_pointer(out);
    mmvq_ext_detail::require_stream(has_stream);
    ::own::mmvq_aux_b70::swiglu_f32_b70(q, gate, up, out, n_in, ncols);
}

/// Repacks Q8_0 (resp. Q6_K) weights in place to the row-split layout.
inline void q8_0_to_rows(sycl::queue& q, bool has_stream, void* weights, int n_in, int n_out) {
    namespace xh = ::own::xe_host_meta;
    if (!xh::q8_0_rows_ok(n_in)) throw std::invalid_argument("Q8_0 rows need an even number of blocks per row");
    mmvq_ext_detail::require_n_out(n_out);
    xh::validate_pointer(weights);
    mmvq_ext_detail::require_stream(has_stream);
    ::own::mmvq_aux_b70::q8_0_to_rows_b70(q, weights, weights, n_in, n_out);
}
inline void q6_k_to_rows(sycl::queue& q, bool has_stream, void* weights, int n_in, int n_out) {
    namespace xh = ::own::xe_host_meta;
    if (!xh::q6_k_rows_ok(n_in)) throw std::invalid_argument("Q6_K rows need an even number of blocks per row");
    mmvq_ext_detail::require_n_out(n_out);
    xh::validate_pointer(weights);
    mmvq_ext_detail::require_stream(has_stream);
    ::own::mmvq_aux_b70::q6_k_to_rows_b70(q, weights, weights, n_in, n_out);
}

}  // namespace own::xe_orch::native_mmvq_ext
