// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/native_qsa.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_native_qsa_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
#include <atomic>
namespace archi::kernels {
namespace {
namespace orch = ::own::xe_orch::native_qsa;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
std::atomic<bool> enabled{false};
}
void native_qsa_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_qsa_rms_norm_weighted(const float* input, const float* gamma, float* output, int n_cols, int n_rows, float epsilon, void* stream) {
    orch::rms_norm_weighted<RT>(stream, input, gamma, output, n_cols, n_rows, epsilon);
}
void native_qsa_rms_norm_weighted_q8_1(const float* input, const float* gamma, float* output, void* x_q8_1, int n_cols, int n_rows, float epsilon, void* stream) {
    orch::rms_norm_weighted_q8_1<RT>(stream, input, gamma, output, x_q8_1, n_cols, n_rows, epsilon);
}
void native_qsa_rms_norm_grouped(const float* input, const float* gamma, float* output, int n_cols, int groups, int n_rows, float epsilon, void* stream) {
    orch::rms_norm_grouped<RT>(stream, input, gamma, output, n_cols, groups, n_rows, epsilon);
}
void native_qsa_gate_apply(const float* attn, const float* q_full, float* output, int n_head, int head_dim, void* stream) {
    orch::gate_apply<RT>(stream, attn, q_full, output, n_head, head_dim);
}
}
