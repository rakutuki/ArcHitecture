// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/kernels/sampler.hpp"
#include "runtime/env_b70.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "runtime/host_iface_helpers_b70.hpp"

#ifdef __CUDACC__
#define ARCHI_COUPLED_HD __host__ __device__
#else
#ifdef __HIPCC__
#define ARCHI_COUPLED_HD __host__ __device__
#else
#define ARCHI_COUPLED_HD
#endif
#endif

namespace archi::core {

inline constexpr int kCoupledHistCap = 4096;

inline bool& coupled_draft_state() {
    static bool on = [] {
        const char* e = archi::env::get("ARCHI_SPEC_COUPLED");
        return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

inline bool coupled_draft_env() {
    return coupled_draft_state();
}

inline void set_coupled_draft(bool on) {
    coupled_draft_state() = on;
}

ARCHI_COUPLED_HD inline int64_t coupled_draft_cell(int64_t p, int a, int j) { return p + a + j; }

ARCHI_COUPLED_HD inline uint64_t coupled_draft_counter(int64_t cell) { return (uint64_t) (cell + 1); }

ARCHI_COUPLED_HD inline int coupled_hist_len(int penalty_last_n, int cap) {
    return penalty_last_n <= 0 ? 0 : (penalty_last_n < cap ? penalty_last_n : cap);
}

ARCHI_COUPLED_HD inline int coupled_hist_start(int cap, int j, int h) { return cap + j - h; }

inline void coupled_hist_base(const int32_t* tail, int64_t n_tail, int32_t next, int h, int32_t* out) {
    archi::runtime::coupled_hist_base_fill(tail, n_tail, next, h, out);
}

}
