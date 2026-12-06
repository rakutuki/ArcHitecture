// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/native_gdn_preprocess.hpp"
#include "archi/kernels/gdn.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_native_gdn_preprocess_b70.hpp"
namespace archi::kernels {
namespace ox = ::own::xe_orch::native_gdn_preprocess;
namespace { sycl::queue& Q(void* s) { return core::Runtime::get().stream(s); } }
void native_gdn_conv_silu(float* history, const float* input, const float* weights, float* raw_output, float* silu_output, int64_t channels, int64_t d_conv, void* stream) {
    ox::conv_silu(Q(stream), stream, history, input, weights, raw_output, silu_output, channels, d_conv);
}
void native_gdn_l2_norm(float* input, int64_t rows, int64_t cols, float epsilon, void* stream) { ox::l2_norm(Q(stream), stream, input, rows, cols, epsilon); }
void native_gdn_beta_gate(float* beta, int64_t heads, void* stream) { ox::beta_gate(Q(stream), stream, beta, heads); }
void native_gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t heads, void* stream) { ox::decay_gate(Q(stream), stream, alpha, dt, ssm_a, gate, heads); }
void native_gdn_out_norm(const float* output, const float* z, const float* gamma, float* destination, int64_t heads, int64_t cols, float epsilon, void* stream) {
    ox::out_norm(Q(stream), stream, output, z, gamma, destination, heads, cols, epsilon, gdn_silu_gate());
}
}
