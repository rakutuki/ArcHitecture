// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/fused_gdn.hpp"
#include "archi/kernels/gdn.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_fused_gdn_b70.hpp"
namespace archi::kernels {
namespace ox = ::own::xe_orch::fused_gdn;
namespace { sycl::queue& Q(void* s) { return core::Runtime::get().stream(s); } }
void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads, float eps, void* stream) {
    ox::conv_l2(Q(stream), stream, history, qkv, conv_w, h, channels, qk_heads, eps);
}
void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta,
                  int n_embd, int h_v, void* stream) { ox::ab(Q(stream), stream, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v); }
void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta, const float* z,
                         const float* gamma, float eps, float* y, int h_k, int h_v, void* stream) { ox::step_norm(Q(stream), stream, state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, gdn_silu_gate()); }
}
