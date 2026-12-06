// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/gr.hpp"
#include "archi/kernels/bf16_gemv.hpp"
#include "archi/kernels/native_gr_norm.hpp"
#include "archi/kernels/native_gr_postops.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_gr_b70.hpp"

namespace archi::kernels {
namespace {
namespace orch = ::own::xe_orch::gr;
sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
const auto kFinish = [](sycl::queue& q) { core::Runtime::get().finish(q); };
}

void native_gr_rms_norm_weighted(const float* input, const float* gamma, float* output, int n_cols, int n_rows, float epsilon,
                                 void* stream) {
    orch::native_gr_rms_norm_weighted(queue_for(stream), !stream, kFinish, input, gamma, output, n_cols, n_rows, epsilon);
}

void native_gr_down_silu(float* lo, int hc_lr, int hc, void* stream) {
    orch::native_gr_down_silu(queue_for(stream), !stream, kFinish, lo, hc_lr, hc);
}

void native_gr_pre_gated(const float* xn, float* gate, float* mixed, int n_embd, int hc, bool fused_layer, void* stream) {
    orch::native_gr_pre_gated(queue_for(stream), !stream, kFinish, xn, gate, mixed, n_embd, hc, fused_layer);
}

void native_gr_post(const float* residual, const float* block_out, const float* inject, float* output, int n_embd, int hc,
                    void* stream) {
    orch::native_gr_post(queue_for(stream), !stream, kFinish, residual, block_out, inject, output, n_embd, hc);
}

void native_gr_post_multi(const float* residual, const float* block_out, const float* inject, float* output, int n_embd, int hc,
                          int n_tok, void* stream) {
    orch::native_gr_post_multi(queue_for(stream), !stream, kFinish, residual, block_out, inject, output, n_embd, hc, n_tok);
}

void gr_set_fp32_activations(bool enabled) { orch::fp32_activations_cell() = enabled; }
void gr_set_native_mmvf(bool enabled) { orch::native_mmvf_cell() = enabled; }

size_t gr_workspace_init(const GrShapes& s, void* base, GrWorkspace& out) { return orch::gr_workspace_init(s, base, out); }

void gr_read(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up, const uint16_t* w_inject,
             float eps, const GrShapes& s, const GrWorkspace& ws, float* mixed, float* inject, void* stream) {
    auto& q = queue_for(stream);
    void* st = &q;
    const auto mmvf = [st](const float* x, const uint16_t* w, float* y, int n_in, int n_out) {
        bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, st);
    };
    ARCHI_XE_TRY(core::DeviceError, orch::gr_read(q, !stream, kFinish, mmvf, R, w_norm, w_down, w_up, w_inject, eps, s, ws, mixed, inject);)
}

void gr_write_multi(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out, int n_tok,
                    void* stream) {
    orch::gr_write_multi(queue_for(stream), !stream, kFinish, R, block_out, inject, s, R_out, n_tok);
}

void gr_write(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out, void* stream) {
    orch::gr_write(queue_for(stream), !stream, kFinish, R, block_out, inject, s, R_out);
}

}
