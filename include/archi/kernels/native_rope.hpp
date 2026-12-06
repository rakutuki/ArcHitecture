// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/kernels/rope_scaling.hpp"

namespace archi::kernels {
void native_rope_set_enabled(bool enabled);
bool native_rope_enabled();

void native_rope_apply(const float* x, float* out, int rows, int head_dim,
                       int n_rot, const RopeScaling& scaling, const int* positions, void* stream);

void native_qsa_rms_norm_rope(const float* x, int in_stride, const float* gamma, float* out, int rows, int head_dim,
                              int n_rot, float epsilon, const RopeScaling& scaling, const int* positions, void* stream);

bool native_norm_rope_usable(int head_dim, int n_rot);
}
