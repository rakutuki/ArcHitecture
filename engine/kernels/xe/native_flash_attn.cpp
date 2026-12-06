// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/native_flash_attn.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_native_flash_attn_b70.hpp"
namespace archi::kernels {
static_assert(::own::qsa_core_b70::kNativeFlashAttnSuccess == kNativeFlashAttnSuccess &&
              ::own::qsa_core_b70::kNativeFlashAttnUnsupportedStep == kNativeFlashAttnUnsupportedStep, "status mismatch");
void native_flash_attn_short_step(const float* q, const uint16_t* k, const uint16_t* v, const int32_t* step, int64_t capacity, int max_context,
                                  const QsaShapes& shapes, float* out, int32_t* status, const uint16_t* mask, void* stream) {
    ::own::xe_orch::native_flash_attn::short_step(core::Runtime::get().stream(stream), q, k, v, step, capacity, max_context, shapes.n_head,
                                                  shapes.n_head_kv, shapes.head_dim, shapes.idx_block, shapes.idx_top_k, kStepCount, out, status, mask, stream != nullptr);
}
}
