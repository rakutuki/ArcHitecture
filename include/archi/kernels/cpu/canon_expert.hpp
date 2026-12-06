// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/kernels/cpu/native_expert.hpp"

#include <cstdint>

namespace archi::kernels::cpu {

bool canon_layer(const NativeFmt& f);

enum class CanonOrder { plain, q2_planes, iq4nl_calls };

void canon_quant(const float* x, int64_t n, int group, void* dst, CanonOrder order = CanonOrder::plain);

void canon_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                   int r1);

void canon_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                     int r1);

}
