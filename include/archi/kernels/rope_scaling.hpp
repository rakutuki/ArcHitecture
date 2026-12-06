// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "kernels/b70_rope_math.hpp"

namespace archi::kernels {

#if defined(SYCL_LANGUAGE_VERSION)
#endif

void rope_scaling_set(const RopeScaling& scaling);
const RopeScaling& rope_scaling();

}
