// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/prefill_gemm_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
#pragma once

#include "../../runtime/hcw_driver_b70.hpp"
#include "prefill_dispatch_b70.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace archi_own::prefill_gemm_driver_b70 {

namespace pd = archi_own::prefill_dispatch_b70;
namespace hd = archi_own::hcw_driver_b70;

inline const char* format_path_tls(const char* raw_path) {
    static thread_local std::string text;
    text = pd::format_gemm_path(raw_path);
    return text.c_str();
}

template <class FreeFn>
inline void destroy_buffers(bool external, uint16_t* scratch, uint16_t* tc_w, uint16_t* tc_x, FreeFn&& free_fn) {
    if (!external && scratch) free_fn(scratch);
    if (tc_w) free_fn(tc_w);
    if (tc_x) free_fn(tc_x);
}

template <class AllocFn>
inline bool init_scratch(void*& stream_field, void* stream, uint16_t*& scratch, int64_t& scratch_elems,
                         int64_t want_elems, std::string& err, AllocFn&& alloc_fn) {
    stream_field = stream;
    if (want_elems > 0 && !alloc_fn(&scratch, pd::gemm_scratch_bytes(want_elems))) {
        err = pd::format_gemm_scratch_alloc_error(want_elems);
        return false;
    }
    scratch_elems = want_elems;
    return true;
}

template <class Ops>
inline bool run_bf16_through_f16(bool disabled_env, bool f16_only_engines,
                                 uint16_t*& tc_w, int64_t& tc_w_elems, uint16_t*& tc_x, int64_t& tc_x_elems,
                                 const uint16_t* X, const uint16_t* W, float* Y,
                                 int64_t T, int64_t N, int64_t K, int64_t ldy, const Ops& ops) {
    if (!pd::bf16_through_f16_shape_ok(disabled_env, N, K) || !f16_only_engines) return false;
    const pd::Bf16ThroughF16Plan plan = pd::plan_bf16_through_f16(disabled_env, true, T, N, K);
    return hd::gemm_bf16_through_f16_run(
        tc_w, tc_w_elems, tc_x, tc_x_elems, plan.w_elems, plan.x_elems, plan.x_rows,
        X, W, Y, T, N, K, ldy, ops);
}

template <class TryBf16ThroughF16Fn, class XmxOkFn, class XmxGemmFn, class GemmRowsFn>
inline void run_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                     int64_t T, int64_t N, int64_t K, int64_t ldy, bool accumulate,
                     TryBf16ThroughF16Fn&& try_through_f16, XmxOkFn&& xmx_ok,
                     XmxGemmFn&& xmx_gemm, GemmRowsFn&& gemm_rows) {
    if (pd::gemm_is_empty(T, N)) return;
    ldy = pd::normalize_gemm_ldy(ldy, N);
    if (!accumulate && try_through_f16(X, W, Y, T, N, K, ldy)) return;
    if (pd::select_dense_gemm_kernel(xmx_ok(X, W, Y, N, K, ldy)) == pd::DenseGemmKernel::xmx_gemm)
        xmx_gemm(X, W, Y, T, N, K, ldy, accumulate);
    else
        gemm_rows(X, W, Y, T, N, K, ldy, accumulate);
}

template <class XmxOkFn, class XmxGemmFn, class GemmRowsFn>
inline void run_f16(const uint16_t* X, const uint16_t* W, float* Y,
                    int64_t T, int64_t N, int64_t K, int64_t ldy,
                    XmxOkFn&& xmx_ok, XmxGemmFn&& xmx_gemm, GemmRowsFn&& gemm_rows) {
    if (pd::gemm_is_empty(T, N)) return;
    ldy = pd::normalize_gemm_ldy(ldy, N);
    if (pd::select_dense_gemm_kernel(xmx_ok(X, W, Y, N, K, ldy)) == pd::DenseGemmKernel::xmx_gemm)
        xmx_gemm(X, W, Y, T, N, K, ldy);
    else
        gemm_rows(X, W, Y, T, N, K, ldy);
}

inline void abort_scratch_too_small(int64_t k) {
    std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", static_cast<long long>(k));
    std::exit(1);
}

template <class Ops>
inline void run_native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y,
                       int64_t T, int64_t N, int64_t K, int64_t ldy,
                       uint16_t* scratch, int64_t scratch_elems, const Ops& ops) {
    const pd::NativeGemmSlicePlan plan = pd::plan_native_gemm_slices(N, K, ldy, scratch_elems);
    hd::gemm_native_run(X, ggml_type, W_blocks, Y, T, N, K, ldy, scratch,
                        plan.needs_slicing, plan.scratch_too_small, plan.slice_rows, plan.effective_ldy, ops);
}

} // namespace archi_own::prefill_gemm_driver_b70
