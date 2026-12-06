// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/bf16_gemv.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_bf16_gemv_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
#include "archi/kernels/native_router.hpp"
namespace archi::kernels {
namespace {
namespace xo = ::own::xe_orch::bf16_gemv;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
}
void bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream) { xo::bf16_gemv<RT>(stream, x, w, y, n_in, n_out); }
void bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int threads_per_row, void* stream) {
    xo::bf16_gemv_split<RT>(stream, x, w, y, n_in, n_out, threads_per_row);
}
void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    xo::bf16_gemv_fp32_mmvf_multi<RT>(stream, x, ldx, w, y, ldy, n_in, n_out, n_tok);
}
bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out, int n_tok,
                                   const uint16_t* w_aux, float* y_aux, int64_t ldy_aux, void* stream) {
    return xo::bf16_gemv_fp32_mmvf_multi_aux(RT::q(stream), router_own_mode(), x, ldx, w, y, ldy, n_in, n_out, n_tok, w_aux, y_aux, ldy_aux);
}

void bf16_gemv_fp32_mmvf_multi_tune(int64_t, int64_t, void*) {}
void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream) { xo::bf16_gemv_fp32_mmvf<RT>(stream, x, w, y, n_in, n_out); }
void f32_gemm_rows(const float* x, int64_t ldx, const float* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out, int64_t n_tok, void* stream) {
    xo::f32_gemm_rows<RT>(stream, x, ldx, w, y, ldy, n_in, n_out, n_tok);
}
void f32_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const float* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    xo::f32_gemv_fp32_mmvf_multi<RT>(stream, x, ldx, w, y, ldy, n_in, n_out, n_tok);
}
}
