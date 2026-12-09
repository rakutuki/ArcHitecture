// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_bf16_gemv_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/kernels/xe_orch_bf16_gemv_b70.hpp - ArcHitecture Phase 18 Batch 2C: the orchestration of src/kernels/xe/bf16_gemv.cpp (argument checks, the
// warp / naive / split-tree choice, the router GEMV hand-off, launch) in pure MIT.  Includes only what that translation unit always
// had, so the SPIR-V of the TU does not change.  The caller (the shim) looked up the queue and waits where noted.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "bf16_gemv_b70.hpp"
#include "../../kernels/bf16_gemv_ext_b70.hpp"
#include "../../kernels/router_gemv_bf16.hpp"
#include "../../kernels/xe_shim_helpers_b70.hpp"

namespace own::xe_orch::bf16_gemv {

/// A launched kernel and the name the host wait reports it under.
struct Launch {
    sycl::event ev;
    const char* what;
};

namespace bf16_detail {
// what own/kernels/bf16_gemv_b70.hpp's checks need beyond the callers' (else the shim cannot run the product)
inline bool mmvf_ok(const std::uint16_t* w, std::int64_t n_in, std::int64_t n_out) {
    return (reinterpret_cast<std::uintptr_t>(w) & 3u) == 0 && n_in <= std::numeric_limits<int>::max() &&
           n_out <= std::numeric_limits<int>::max();
}
}  // namespace bf16_detail

/// BF16 x BF16 GEMV, warp-per-row when there are enough rows to fill the machine.  nullopt-free: the caller returns early for n <= 0.
inline Launch bf16_gemv(sycl::queue& q, const std::uint16_t* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out) {
    if (n_out >= 64) return {::own::bf16_gemv_ext_b70::launch_warp_b70(q, x, w, y, n_in, n_out), "bf16_gemv(warp)"};
    return {::own::bf16_gemv_ext_b70::launch_naive_b70(q, x, w, y, n_in, n_out), "bf16_gemv"};
}

inline Launch bf16_gemv_split(sycl::queue& q, const std::uint16_t* x, const std::uint16_t* w, float* y, std::int64_t n_in,
                              std::int64_t n_out, int threads_per_row) {
    if (threads_per_row == 32) return {::own::bf16_gemv_ext_b70::launch_warp_b70(q, x, w, y, n_in, n_out), "bf16_gemv_split(warp)"};
    if (threads_per_row <= 0 || (threads_per_row & (threads_per_row - 1)) != 0)
        throw xe_shim::DeviceError("bf16_gemv_split: threads_per_row " + std::to_string(threads_per_row) +
                                   " must be a power of two (32 selects the warp-per-row path)");
    return {::own::bf16_gemv_ext_b70::launch_split_tree_b70(q, x, w, y, n_in, n_out, threads_per_row), "bf16_gemv_split"};
}

/// FP32 x BF16 mmvf, one row; the caller finishes the queue when it was called without a stream.
inline void bf16_gemv_fp32_mmvf(sycl::queue& q, const float* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() || n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr || (reinterpret_cast<std::uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(w) & 3u) != 0 || (reinterpret_cast<std::uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    ::own::bf16_gemv_b70::bf16_gemv_fp32_mmvf_b70(q, x, w, y, n_in, n_out);
}

/// FP32 x BF16 mmvf over 1..8 rows; the caller finishes the queue when it was called without a stream.
inline void bf16_gemv_fp32_mmvf_multi(sycl::queue& q, const float* x, std::int64_t ldx, const std::uint16_t* w, float* y, std::int64_t ldy,
                                      std::int64_t n_in, std::int64_t n_out, int n_tok) {
    if (n_tok == 1 && ldy >= n_out) return bf16_gemv_fp32_mmvf(q, x, w, y, n_in, n_out);
    if (n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || x == nullptr || w == nullptr ||
        y == nullptr || (reinterpret_cast<std::uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..8 rows, even n_in/ldx, aligned pointers");
    if (!bf16_detail::mmvf_ok(w, n_in, n_out))
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: own::bf16_gemv_b70 rejected the shape (legacy fallback disabled)");
    ::own::bf16_gemv_b70::bf16_gemv_fp32_mmvf_multi_b70(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
}

/// The rows and one extra row in one launch.  `router_mode` is ARCHI_ROUTER_OWN (xe_orch_router_b70.hpp's router_own_mode()); with
/// it set the router GEMV (own/kernels/router_gemv_bf16.hpp, the same order of sums) takes the launch.  False, launching nothing,
/// when own/ refused the pointers or the shape: the caller then runs the two products one by one.
inline bool bf16_gemv_fp32_mmvf_multi_aux(sycl::queue& q, int router_mode, const float* x, std::int64_t ldx, const std::uint16_t* w, float* y,
                                          std::int64_t ldy, std::int64_t n_in, std::int64_t n_out, int n_tok, const std::uint16_t* w_aux,
                                          float* y_aux, std::int64_t ldy_aux) {
    if (n_tok < 2 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_out < 1 || (ldx & 1) != 0 || x == nullptr || w == nullptr ||
        y == nullptr || w_aux == nullptr || y_aux == nullptr || (reinterpret_cast<std::uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(w_aux) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi_aux: 2..8 rows, even n_in/ldx, aligned pointers");
    if (router_mode != 0 && n_in <= std::numeric_limits<int>::max() && n_out < std::numeric_limits<int>::max()) {
        archi_own::RouterGemvArgs a;
        a.x = x; a.ldx = ldx; a.w = w; a.y = y; a.ldy = ldy; a.n_in = (int) n_in; a.n_out = (int) n_out;
        a.w_extra = w_aux; a.y_extra = y_aux; a.ldy_extra = ldy_aux; a.n_tok = n_tok;
        a.vthreads = ::own::bf16_gemv_ext_b70::mmvf_block_size(n_in); a.zero_bits = 0u;
        if (archi_own::router_gemv_supported(a)) {
            archi_own::router_gemv_bf16(q, a, router_mode % 10);
            return true;
        }
    }
    if (bf16_detail::mmvf_ok(w, n_in, n_out) && n_out < std::numeric_limits<int>::max()) {
        ::own::bf16_gemv_b70::bf16_gemv_fp32_mmvf_multi_aux_b70(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, w_aux, y_aux, ldy_aux);
        return true;
    }
    return false;
}

/// FP32 x FP32 over 1..8 rows (up to 8 columns of x); the caller finishes the queue when it was called without a stream.
inline void f32_gemv_fp32_mmvf_multi(sycl::queue& q, const float* x, std::int64_t ldx, const float* w, float* y, std::int64_t ldy,
                                     std::int64_t n_in, std::int64_t n_out, int n_tok) {
    if (n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() || n_out <= 0 ||
        n_out > std::numeric_limits<int>::max() || (ldx & 1) != 0 || x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<std::uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<std::uintptr_t>(w) & 7u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("f32_gemv_fp32_mmvf_multi: 1..8 rows, even n_in/ldx, aligned pointers");
    ::own::bf16_gemv_ext_b70::f32_mmvf_dispatch_b70<8>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok);
}

/// FP32 GEMM over n_tok rows; the caller finishes the queue when it was called without a stream.  False when n <= 0 (nothing launched).
inline bool f32_gemm_rows(sycl::queue& q, const float* x, std::int64_t ldx, const float* w, float* y, std::int64_t ldy, std::int64_t n_in,
                          std::int64_t n_out, std::int64_t n_tok) {
    if (n_in <= 0 || n_out <= 0 || n_tok <= 0) return false;
    if (x == nullptr || w == nullptr || y == nullptr) throw std::invalid_argument("f32_gemm_rows: null pointer");
    ::own::bf16_gemv_ext_b70::f32_gemm_rows_b70(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
    return true;
}

// Phase 20 (Track 2 round 2): stream-aware forms.  `RT`: the shim's tail::Rt<runtime> (queue lookup, wait / finish unless a stream was given).
template <class RT>
inline void bf16_gemv(void* stream, const std::uint16_t* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out) {
    if (n_in <= 0 || n_out <= 0) return;
    const Launch l = bf16_gemv(RT::q(stream), x, w, y, n_in, n_out);
    RT::sync(stream, l.ev, l.what);
}
template <class RT>
inline void bf16_gemv_split(void* stream, const std::uint16_t* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out,
                            int threads_per_row) {
    if (n_in <= 0 || n_out <= 0) return;
    const Launch l = bf16_gemv_split(RT::q(stream), x, w, y, n_in, n_out, threads_per_row);
    RT::sync(stream, l.ev, l.what);
}
template <class RT>
inline void bf16_gemv_fp32_mmvf_multi(void* stream, const float* x, std::int64_t ldx, const std::uint16_t* w, float* y, std::int64_t ldy,
                                      std::int64_t n_in, std::int64_t n_out, int n_tok) {
    sycl::queue& q = RT::q(stream);
    bf16_gemv_fp32_mmvf_multi(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
    RT::finish(stream, q);
}
template <class RT>
inline void bf16_gemv_fp32_mmvf(void* stream, const float* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out) {
    sycl::queue& q = RT::q(stream);
    bf16_gemv_fp32_mmvf(q, x, w, y, n_in, n_out);
    RT::finish(stream, q);
}
template <class RT>
inline void f32_gemm_rows(void* stream, const float* x, std::int64_t ldx, const float* w, float* y, std::int64_t ldy, std::int64_t n_in,
                          std::int64_t n_out, std::int64_t n_tok) {
    sycl::queue& q = RT::q(stream);
    if (f32_gemm_rows(q, x, ldx, w, y, ldy, n_in, n_out, n_tok)) RT::finish(stream, q);
}
template <class RT>
inline void f32_gemv_fp32_mmvf_multi(void* stream, const float* x, std::int64_t ldx, const float* w, float* y, std::int64_t ldy,
                                     std::int64_t n_in, std::int64_t n_out, int n_tok) {
    sycl::queue& q = RT::q(stream);
    f32_gemv_fp32_mmvf_multi(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
    RT::finish(stream, q);
}

}  // namespace own::xe_orch::bf16_gemv
