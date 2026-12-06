// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/qsa_prompt_attn.hpp"
#include "archi/kernels/f16_bits.hpp"
#include "archi/kernels/kv_q4.hpp"
#include "archi/kernels/kv_q8.hpp"
#include "archi/kernels/qsa.hpp"
#include "archi/kernels/xmx_gemm.hpp"
#include "archi/core/runtime.hpp"
#include "archi/core/per_device.hpp"
#include "kernels/xe_device_helpers_b70.hpp"
#include "kernels/xe_orch_qsa_prompt_attn_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
static_assert(::own::qsa_pf::kStepWidth == kStepWidth && ::own::qsa_pf::kStepCount == kStepCount, "own/ step layout");
bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                           const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    return ::own::xe_orch::qsa_prompt_attn::run_on<::own::xe_orch::tail::Rt<core::Runtime>>(
        stream, [] { return xmx_available(XmxType::f16); }, q, pools, ids, steps, cap, s.head_dim, s.n_head, s.n_head_kv, s.page_size, attn, n_q);
}
}
