// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cmath>

#include "kernels/kernel_iface_helpers_b70.hpp"

namespace archi::kernels {

inline std::atomic<float> g_expert_swiglu_limit{0.0f};

inline void expert_swiglu_set_limit(float limit) {
    g_expert_swiglu_limit.store(limit > 0.0f ? limit : 0.0f, std::memory_order_relaxed);
}
inline float expert_swiglu_limit() { return g_expert_swiglu_limit.load(std::memory_order_relaxed); }

}
