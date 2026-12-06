// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/native_mmvq.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_native_mmvq_ext_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
namespace { using RT = ::own::xe_orch::tail::Rt<core::Runtime>; }
namespace m15_mmvq_ext {
bool serves(int ggml_type) noexcept { return ::own::xe_orch::native_mmvq_ext::mmvq_ext_serves(ggml_type); }
void mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, bool multi_exact, void* stream) {
    ::own::xe_orch::native_mmvq_ext::mmvq_ext(RT::q(stream), stream != nullptr, ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, multi_exact); }
bool mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out, int ncols, bool multi_exact, void* stream) {
    return ::own::xe_orch::native_mmvq_ext::mmvq_ext_pair(RT::q(stream), stream != nullptr, ggml_type, w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, multi_exact); }
}

void native_swiglu_f32(const float* gate, const float* up, float* out, int n_in, int ncols, void* stream) {
    ::own::xe_orch::native_mmvq_ext::swiglu_f32(RT::q(stream), stream != nullptr, gate, up, out, n_in, ncols); }
void native_q8_0_to_rows(void* weights, int n_in, int n_out, void* stream) { ::own::xe_orch::native_mmvq_ext::q8_0_to_rows(RT::q(stream), stream != nullptr, weights, n_in, n_out); }
void native_q6_k_to_rows(void* weights, int n_in, int n_out, void* stream) { ::own::xe_orch::native_mmvq_ext::q6_k_to_rows(RT::q(stream), stream != nullptr, weights, n_in, n_out); }
}
