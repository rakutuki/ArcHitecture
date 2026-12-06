// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/shared_expert.hpp"
#include "archi/kernels/bf16_gemv.hpp"
#include "archi/kernels/bf16_bits.hpp"
#include "archi/kernels/quantize_act.hpp"
#include "archi/kernels/s2_gemv_q8.hpp"
#include "archi/kernels/s_gemv.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_shared_expert_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
#include <utility>
namespace archi::kernels {
namespace {
namespace oe = ::own::xe_orch::shared_expert;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;

#define STRATA_FWD(name) template <class... A> static decltype(auto) name(A&&... a) { return ::archi::kernels::name(std::forward<A>(a)...); }
struct Api {
    STRATA_FWD(native_quantize_q8_1) STRATA_FWD(native_mmvq) STRATA_FWD(native_mmvq_pair) STRATA_FWD(native_mmvq_pair2) STRATA_FWD(native_mmvq_supported)
    STRATA_FWD(native_mmvq_weight_bytes) STRATA_FWD(native_swiglu_q8_1) STRATA_FWD(bf16_gemv_fp32_mmvf) STRATA_FWD(bf16_gemv_fp32_mmvf_multi)
    STRATA_FWD(s2_gemv_q8) STRATA_FWD(s_gemv_q8k_split) STRATA_FWD(s_gemv_q8_0_split) STRATA_FWD(quantize_q8_K) STRATA_FWD(quantize_q8_0)
};
#undef STRATA_FWD
}
void shared_expert_set_native_bf16(bool enabled) { oe::native_bf16() = enabled; }
bool shared_expert_native_bf16() { return oe::native_bf16(); }
bool shared_expert_multi(int n_tok, const float* x, const uint16_t* x_bf16, const NativeSharedWeights& nw, const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd, int64_t n_ff, void* stream, bool gate_later, bool g_ready, const void* x_q8_1) {
    return oe::shared_expert_multi<Api>(RT::q(stream), n_tok, x, x_bf16, nw, gate_inp_bf16, gate, up, g, out, n_embd, n_ff, stream, gate_later, g_ready, x_q8_1); }
uint64_t shared_expert_scratch_bytes(int64_t n_ff) { return oe::scratch_bytes(n_ff); }
void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16, const SForm& gate_form, const uint8_t* gate_codes, const float* gate_scales, const float* gate_off, const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off, const SForm& down_form, const uint8_t* down_codes, const float* down_scales, const float* down_off, const uint16_t* gate_inp_bf16, float* scratch, float* out, int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float* x_f32, const NativeSharedWeights* native) {
    oe::shared_expert<Api>(RT::q(stream), x_q8_0, x_q8k, x_bf16, gate_form, gate_codes, gate_scales, gate_off, up_form, up_codes, up_scales, up_off, down_form, down_codes, down_scales, down_off, gate_inp_bf16, scratch, out, n_embd, n_ff, tpr, stream, x_f32, native); }
void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd, int64_t k, void* stream) {
    oe::moe_combine(RT::q(stream), stream, parts, weights, shared, y, n_embd, k); }
}
