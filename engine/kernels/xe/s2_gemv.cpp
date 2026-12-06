// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/s2_gemv_q8.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_s2_gemv_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
void s2_gemv_q8(const uint8_t* act, const uint8_t* codes, const float* scales, float* y, int64_t n_in, int64_t n_out, int threads_per_row, void* stream) {
    ::own::xe_orch::s2_gemv::s2_gemv_q8<::own::xe_orch::tail::Rt<core::Runtime>>(stream, act, codes, scales, y, n_in, n_out, threads_per_row);
}
}
