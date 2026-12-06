// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/gdn.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_gdn_b70.hpp"
namespace archi::kernels {
namespace ox = ::own::xe_orch::gdn;
namespace { sycl::queue& Q(void* s) { return core::Runtime::get().stream(s); } }
void gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta, float* o, const GdnShapes& s, void* stream) {
    ox::step(Q(stream), stream, state, q, k, v, gate, beta, o, s.S, s.h_k, s.h_v);
}
void gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out, int64_t channels, int64_t d_conv, void* stream) { ox::conv_step(Q(stream), stream, conv_state, x, kW, out, channels, d_conv); }
void gdn_l2_norm(float* x, int64_t rows, int64_t cols, float eps, void* stream) { ox::l2_norm(Q(stream), stream, x, rows, cols, eps); }
void gdn_beta_gate(float* beta, int64_t h_v, void* stream) { ox::beta_gate(Q(stream), stream, beta, h_v); }
void gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int64_t h_v, int64_t S, float eps, void* stream) { ox::out_norm(Q(stream), stream, o, z, ssm_norm, y, h_v, S, eps); }
void gdn_set_silu_gate(bool silu) { ox::silu_gate.store(silu); }
bool gdn_silu_gate() { return ox::silu_gate.load(); }
}
