// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once
#include "archi/kernels/qsa.hpp"

namespace archi::kernels {

enum NativeFlashAttnStatus : int32_t {
    kNativeFlashAttnSuccess = 0,
    kNativeFlashAttnUnsupportedStep = 1,
};

void native_flash_attn_short_step(const float* q, const uint16_t* k, const uint16_t* v,
                                  const int32_t* step, int64_t capacity, int max_context,
                                  const QsaShapes& shapes, float* output, int32_t* status,
                                  const uint16_t* mask, void* stream);

}
