// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/kernels/rope_scaling.hpp"

#include <cstddef>
#include <cstdint>

#include "kernels/b70_rope_math.hpp"

namespace archi::kernels {

void mrope_table_set(const int32_t* device_table);
const int32_t* mrope_table();


void rope_table_set(const float* cos_tab, const float* sin_tab, int max_pos, const RopeScaling& scaling);

void rope_table_release(const float* cos_tab);

RopeTab rope_table_for(const RopeScaling& scaling);

}
