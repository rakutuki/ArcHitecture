// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/quantize_act.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_quantize_act_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
namespace xo = ::own::xe_orch::quantize_act;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
void quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, void* stream) { xo::quantize_q8_0<RT>(stream, x, blocks, n); }
void quantize_q8_0_scaled(const float* x, uint8_t* blocks, float* scales, int64_t n, void* stream) { xo::quantize_q8_0_scaled<RT>(stream, x, blocks, scales, n); }
void dequant_q8_0(const uint8_t* blocks, float* x, int64_t n, void* stream) { xo::dequant_q8_0<RT>(stream, blocks, x, n); }
void quantize_q8_K(const float* x, uint8_t* blocks, int64_t n, void* stream) { xo::quantize_q8_K<RT>(stream, x, blocks, n); }
void dequant_q8_K(const uint8_t* blocks, float* x, int64_t n, void* stream) { xo::dequant_q8_K<RT>(stream, blocks, x, n); }
}
