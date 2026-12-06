// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/s_gemv.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_s_gemv_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
void s_gemv_q8k_split(const uint8_t* x, const uint8_t* codes, const float* scales, const float* offset, float* y, int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    ::own::xe_orch::s_gemv::s_gemv_q8k_split<RT>(stream, x, codes, scales, offset, y, n_in, n_out, form);
}
void s_gemv_q8_0_split(const uint8_t* x, const uint8_t* codes, const float* scales, const float* offset, float* y, int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    ::own::xe_orch::s_gemv::s_gemv_q8_0_split<RT>(stream, x, codes, scales, offset, y, n_in, n_out, form);
}
}
