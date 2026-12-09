// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_native_mmvq_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/kernels/xe_orch_native_mmvq_b70.hpp - ArcHitecture Phase 18 Batch 2C: the orchestration of src/kernels/xe/native_mmvq.cpp (validation, the
// five own::mmvq_b70 formats and their pairs, Phase 14 D3's mixed pair, the Q8_1 quantizer and the SwiGLU quantizer) in pure MIT.
// Includes only the kernel headers that translation unit always had, so its SPIR-V does not change.  `has_stream` is whether the
// caller gave a stream (the shim already looked up the queue).  The eight other formats are xe_orch_native_mmvq_ext_b70.hpp's.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "decode_ops_b70.hpp"
#include "mmvq_b70.hpp"
#include "../../kernels/xe_host_meta_b70.hpp"
#include "../../kernels/xe_shim_helpers_b70.hpp"

namespace own::xe_orch::native_mmvq {

namespace mmvq_detail {
namespace xh = ::own::xe_host_meta;
static_assert(xh::kQ81Bytes == sizeof(::own::mmvq_b70::Q81Block), "block_q8_1 is 36 bytes");
static_assert(xh::kTypeQ6KRows == ::own::mmvq_b70::kTypeQ6KRows && xh::kTypeQ8Rows == ::own::mmvq_b70::kTypeQ8Rows, "own/ type ids");

// ARCHI_MMVQ_OWN (unset or empty = 1) and ARCHI_MMVQ_OWN_VAR (0..kVariants-1, else 0), read at each call
inline bool own_on() { return xh::MmvqOverride{}.own_on(); }
inline int own_var() { return xh::MmvqOverride{}.own_var(::own::mmvq_b70::kVariants); }
inline void require_stream(bool has_stream) {
    if (!has_stream) throw std::invalid_argument("native MMVQ requires an explicit stream");
}
inline void require_n_out(int n_out) {
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
}
}  // namespace mmvq_detail

/// Whether ARCHI_MMVQ_OWN leaves the K-quants' and mixed pairs to own/.
inline bool mmvq_own_on() { return mmvq_detail::own_on(); }

/// One of the five own::mmvq_b70 formats (Q8_0 rows, Q6_K rows, Q4_K, Q5_K, IQ4_XS).
inline void mmvq5(sycl::queue& q, bool has_stream, int type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                  int ncols) {
    using namespace mmvq_detail;
    xh::validate_shape(n_in, ncols, xh::own5_div(type));
    require_n_out(n_out);
    xh::validate_pointer(weights);
    xh::validate_pointer(x_q8_1);
    xh::validate_pointer(y);
    require_stream(has_stream);
    if (!::own::mmvq_b70::launch(q, type, weights, x_q8_1, y, n_in, n_out, ncols, own_var()))
        throw xe_shim::DeviceError("native_mmvq: own::mmvq_b70 rejected shape");
}

/// The pair in one launch; false, launching nothing, when own/ refuses it (the caller then runs the two products one by one).
inline bool mmvq5_pair(sycl::queue& q, bool has_stream, int type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                       int n_in, int n_out, int ncols) {
    using namespace mmvq_detail;
    xh::validate_shape(n_in, ncols, xh::own5_div(type));
    require_n_out(n_out);
    xh::validate_pointer(w1);
    xh::validate_pointer(w2);
    xh::validate_pointer(x_q8_1);
    xh::validate_pointer(y1);
    xh::validate_pointer(y2);
    require_stream(has_stream);
    return ::own::mmvq_b70::launch(q, type, w1, x_q8_1, y1, n_in, n_out, ncols, own_var(), w2, y2);
}

/// Phase 14 D3: two products of different own5 types and row counts over the same activations in one launch; false (nothing launched)
/// for another type or when ARCHI_MMVQ_OWN = 0 or own/ declines.
inline bool mmvq_pair2(sycl::queue& q, bool has_stream, int type1, const void* w1, int n_out1, int type2, const void* w2, int n_out2,
                       const void* x_q8_1, float* y1, float* y2, int n_in, int ncols) {
    using namespace mmvq_detail;
    if (!xh::is_own5(type1) || !xh::is_own5(type2) || n_out1 <= 0 || n_out2 <= 0) return false;
    if (!own_on()) return false;
    xh::validate_shape(n_in, ncols, 64);
    xh::validate_pointer(w1);
    xh::validate_pointer(w2);
    xh::validate_pointer(x_q8_1);
    xh::validate_pointer(y1);
    xh::validate_pointer(y2);
    require_stream(has_stream);
    return ::own::mmvq_b70::launch_pair_mixed(q, type1, w1, y1, n_out1, type2, w2, y2, n_out2, x_q8_1, n_in, ncols, own_var());
}

/// The checks of native_mmvq_f32-style compositions (quantize x, then the product), before the first launch.
inline void validate_f32_args(bool has_stream, int n_in, int block_elems, int n_out, int ncols, const void* weights, const void* x,
                              const void* scratch_q8_1, const void* y) {
    using namespace mmvq_detail;
    xh::validate_shape(n_in, ncols, block_elems);
    require_n_out(n_out);
    xh::validate_pointer(weights);
    xh::validate_pointer(x);
    xh::validate_pointer(scratch_q8_1);
    xh::validate_pointer(y);
    require_stream(has_stream);
}

/// `rows` columns of n_in floats to q8_1 blocks (36 bytes a 32 values).
inline void quantize_q8_1_rows(sycl::queue& q, bool has_stream, const float* x, void* x_q8_1, int n_in, std::int64_t rows) {
    using namespace mmvq_detail;
    if (n_in <= 0 || n_in % xh::kMmvqBlock != 0 || rows < 1 || (std::int64_t) n_in * rows > INT32_MAX)
        throw std::invalid_argument("native Q8_1 rows require n_in > 0 and divisible by 32, and 1 <= rows");
    xh::validate_pointer(x);
    xh::validate_pointer(x_q8_1);
    require_stream(has_stream);
    ::own::decode_ops_b70::native_quantize_q8_1_rows_b70(q, x, x_q8_1, n_in, rows);
}

inline void quantize_q8_1(sycl::queue& q, bool has_stream, const float* x, void* x_q8_1, int n_in, int ncols) {
    mmvq_detail::xh::validate_shape(n_in, ncols);
    quantize_q8_1_rows(q, has_stream, x, x_q8_1, n_in, ncols);
}

/// native_quantize_q8_1 of gate / (1 + exp(-gate)) * up (the shared expert's SwiGLU) in one launch.
inline void swiglu_q8_1(sycl::queue& q, bool has_stream, const float* gate, const float* up, void* x_q8_1, int n_in, int ncols) {
    using namespace mmvq_detail;
    xh::validate_shape(n_in, ncols);
    xh::validate_pointer(gate);
    xh::validate_pointer(up);
    xh::validate_pointer(x_q8_1);
    require_stream(has_stream);
    ::own::decode_ops_b70::native_swiglu_q8_1_b70(q, gate, up, x_q8_1, n_in, ncols);
}

// Phase 20 (Track 2 round 2): the type dispatch the shim kept.  `Api` supplies ext / ext_pair (the eight other formats), mmvq5 / pair5
// (the five own formats, queue looked up by the shim) and iq (the IQ kernels), all over (type, ..., n_in, n_out, ncols, stream).
/// Pair of products of one type in one launch; false (nothing launched) when the type or shape wants two launches.
template <class Api>
inline bool dispatch_pair(int type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out,
                          int ncols, void* stream) {
    namespace xh = mmvq_detail::xh;
    switch (type) {
    case 2: case 6: case 8: case 20: case 14: return Api::ext_pair(type, w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream);
    case xh::kTypeQ6KRows: return xh::q6_k_rows_ok(n_in) && Api::pair5(type, w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream);
    case xh::kTypeQ8Rows: return xh::q8_0_rows_ok(n_in) && Api::pair5(type, w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream);
    case 23: return Api::pair5(type, w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream);
    // M4-3a: the K-quants' pair only through own/'s kernel
    case 12: case 13: return mmvq_own_on() && Api::pair5(type, w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream);
    default: return false;   // the other formats: two launches
    }
}

/// The product of any supported type; throws std::invalid_argument for an unsupported type or a row length the rows formats refuse.
template <class Api>
inline void dispatch(int type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    namespace xh = mmvq_detail::xh;
    switch (type) {
    case 2: case 6: case 8: case 20: case 10: case 11: case 14: case 42: Api::ext(type, w, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: case 13: case 23: Api::mmvq5(type, w, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case xh::kTypeQ6KRows:
        if (!xh::q6_k_rows_ok(n_in)) throw std::invalid_argument("Q6_K rows need an even number of blocks per row");
        Api::mmvq5(type, w, x_q8_1, y, n_in, n_out, ncols, stream);
        break;
    case xh::kTypeQ8Rows:
        if (!xh::q8_0_rows_ok(n_in)) throw std::invalid_argument("Q8_0 rows need an even number of blocks per row");
        Api::mmvq5(type, w, x_q8_1, y, n_in, n_out, ncols, stream);
        break;
    case 7: case 16: case 17: case 18: case 19: case 21: case 22: case 29: Api::iq(type, w, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}

}  // namespace own::xe_orch::native_mmvq
