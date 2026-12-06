// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/prefill_m18_b70.hpp - ArcHitecture Phase 18 Wave 2 (Track H1): the process-wide prefill settings
// (cpu-share / pinned-share / ring override / expert group / group cap) and the f16 debug accumulator that
// src/prefill/prefill.cpp kept as file-scope globals (zero strata/, zero SYCL).
#pragma once

#include <cstdint>

namespace archi_own::prefill_m18_b70 {

struct Config {
    double cpu_share_fixed = -1.0;   // < 0: from the environment / default
    double pinned_share = 1.0;
    int ring_override = 0;
    int expert_group = 16;
    bool group_cap = false;
};

inline Config& config() {
    static Config c;
    return c;
}

struct F16Dbg {
    float* pooled16 = nullptr;
    float* dead16 = nullptr;
    int32_t* ids16 = nullptr;
    double shared = 0, cells = 0;
    long long queries = 0, same = 0, sel_queries = 0;
};

inline F16Dbg& f16_dbg() {
    static F16Dbg d;
    return d;
}

}  // namespace archi_own::prefill_m18_b70
