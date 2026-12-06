// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/m16_common_b70.hpp - ArcHitecture Phase 16 common MIT kill-switches
// (default ON = 1, 0 = legacy fallback in strata_kernels_legacy) and small helpers.
// Zero strata/* or src/* includes. Zero #pragma clang fp. Zero h.depends_on / queue wait.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace own::m16 {

inline bool read_env_default_on(const char* name) {
#if defined(_WIN32)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return true;
    const bool on = !(buf[0] == '0' && buf[1] == '\0');
    std::free(buf);
    return on;
#else
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
#endif
}

inline bool master_own_on() {
    static const bool on = read_env_default_on("STRATA_M16_OWN");
    return on;
}

template <int TrackId>
struct TrackSwitch {
    static std::atomic<int>& override_cell() {
        static std::atomic<int> cell{-1};
        return cell;
    }
    static void set_override(int mode) { override_cell().store(mode, std::memory_order_relaxed); }
    static bool enabled(const char* env_name) {
        const int ov = override_cell().load(std::memory_order_relaxed);
        if (ov >= 0) return ov != 0;
        static const bool env_val = read_env_default_on(env_name);
        return master_own_on() && env_val;
    }
};

// Track K1: verify_kernels / elementwise / fused_gr / native_ple_postops
inline bool k1_own_on() { return TrackSwitch<1>::enabled("STRATA_M16_K1_OWN"); }
inline void set_k1_override(int mode) { TrackSwitch<1>::set_override(mode); }

// Track K2: qsa_prompt_attn / qsa_decode_attn / qsa_select
inline bool k2_own_on() { return TrackSwitch<2>::enabled("STRATA_M16_K2_OWN"); }
inline void set_k2_override(int mode) { TrackSwitch<2>::set_override(mode); }

// Track K3: rope / native_qsa / kv_q4 / kv_q8 / bf16_gemv / iq_mmq_probe
inline bool k3_own_on() { return TrackSwitch<3>::enabled("STRATA_M16_K3_OWN"); }
inline void set_k3_override(int mode) { TrackSwitch<3>::set_override(mode); }

}  // namespace own::m16