// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once
#include "archi/kernels/gdn.hpp"

namespace archi::kernels {

void native_gdn_set_enabled(bool enabled);
bool native_gdn_enabled();

void native_gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* output,
                     const GdnShapes& shapes, void* stream);

inline constexpr int kNativeGdnMaxSnaps = 8;
void native_gdn_step_rows(float* state, const float* h, int64_t h_stride, const float* gate, const float* beta,
                          float* output, int64_t out_stride, int T, float* const* snaps, int n_snaps,
                          const GdnShapes& shapes, void* stream);

}
