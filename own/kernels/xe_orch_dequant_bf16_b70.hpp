// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_orch_dequant_bf16_b70.hpp - ArcHitecture Phase 18 Batch 2C: the orchestration of src/kernels/xe/dequant_bf16.cpp (type / shape check, launch)
// in pure MIT.  Includes only what that translation unit always had (dequant_dense_b70.hpp), so the SPIR-V of the TU does not change.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>

#include "kernels/dequant_dense_b70.hpp"
#include "kernels/xe_shim_helpers_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"

namespace own::xe_orch::dequant_bf16 {

inline bool dequant_supported(int ggml_type) noexcept { return ::own::dequant_dense_b70::dequant_supported_b70(ggml_type); }

/// The i-quant formats, which the engine's iq_kernels dequantize (not here).
inline bool dequant_iq_only(int t) noexcept { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29; }

namespace dq_detail {
inline void check(int type, std::int64_t rows, std::int64_t cols) {
    int be = 0, bb = 0;
    if (!::own::dequant_dense_b70::detail::geometry(type, be, bb) || cols % be != 0 || rows <= 0 || !dequant_supported(type))
        throw xe_shim::DeviceError("dequant: unsupported type " + std::to_string(type) + " or shape " + std::to_string(rows) + " x " +
                                   std::to_string(cols));
}
}  // namespace dq_detail

/// `rows` rows of `cols` weights from row `row0` into out; the caller waits on the event when it was called without a stream.
inline sycl::event dequant_bf16(sycl::queue& q, int type, const void* blocks, std::int64_t row0, std::int64_t rows, std::int64_t cols,
                                std::uint16_t* out) {
    dq_detail::check(type, rows, cols);
    return ::own::dequant_dense_b70::dequant_bf16_b70(q, type, blocks, row0, rows, cols, out);
}
inline sycl::event dequant_f16(sycl::queue& q, int type, const void* blocks, std::int64_t row0, std::int64_t rows, std::int64_t cols,
                               std::uint16_t* out) {
    dq_detail::check(type, rows, cols);
    return ::own::dequant_dense_b70::dequant_f16_b70(q, type, blocks, row0, rows, cols, out);
}
inline sycl::event dequant_f32(sycl::queue& q, int type, const void* blocks, std::int64_t row0, std::int64_t rows, std::int64_t cols,
                               float* out) {
    dq_detail::check(type, rows, cols);
    return ::own::dequant_dense_b70::dequant_f32_b70(q, type, blocks, row0, rows, cols, out);
}

/// Stream-aware forms (Phase 20): wait unless a stream was given.  The FP16 / FP32 forms call `iq()` instead for the i-quant formats.
template <class RT>
inline void dequant_bf16(void* stream, int type, const void* blocks, std::int64_t row0, std::int64_t rows, std::int64_t cols,
                         std::uint16_t* out) {
    RT::sync(stream, dequant_bf16(RT::q(stream), type, blocks, row0, rows, cols, out), "dequant (own)");
}
template <class RT, class Iq>
inline void dequant_f16(void* stream, int type, const void* blocks, std::int64_t row0, std::int64_t rows, std::int64_t cols,
                        std::uint16_t* out, Iq&& iq) {
    if (dequant_iq_only(type)) return iq();
    RT::sync(stream, dequant_f16(RT::q(stream), type, blocks, row0, rows, cols, out), "dequant (own)");
}
template <class RT, class Iq>
inline void dequant_f32(void* stream, int type, const void* blocks, std::int64_t row0, std::int64_t rows, std::int64_t cols, float* out,
                        Iq&& iq) {
    if (dequant_iq_only(type)) return iq();
    RT::sync(stream, dequant_f32(RT::q(stream), type, blocks, row0, rows, cols, out), "dequant (own)");
}

}  // namespace own::xe_orch::dequant_bf16
