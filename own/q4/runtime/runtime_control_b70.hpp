// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/runtime/runtime_control_b70.hpp (Q4 overlay, Wave 3b-2: + ctx_bias_scale in reserved[0]) - Phase 26: R3 (Language Guard) / R2 (Control Vector)
// shared runtime control contract. Pure MIT, header-only C++20, zero sycl/ or external dependency.
#pragma once

#include <atomic>
#include "runtime/env_b70.hpp"
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <type_traits>

namespace archi_own::rt_ctl {

inline constexpr uint32_t kFlagBiasActive  = 1u << 0;
inline constexpr uint32_t kFlagCvecActive  = 1u << 1;
inline constexpr uint32_t kFlagCvecModeAdd = 1u << 2;
inline constexpr uint32_t kFlagCtxBiasActive = 1u << 3;

// Single 64-byte cache-line control block shared by host-mapped USM and captured GPU graphs.
// Allocated lazily only when R3 or R2 is first activated (0 B additional VRAM when OFF).
struct alignas(64) RuntimeControlState {
    float    bias_scale   = 0.0f;  // R3: 0.0f = disabled, 1.0f = active
    float    cvec_scale   = 0.0f;  // R2: 0.0f = disabled, >0 = active scale (Phase 27)
    uint32_t flags        = 0u;    // kFlag* bitmask
    uint32_t generation   = 0u;    // monotonic update counter
    float    ctx_bias_scale = 0.0f;  // Wave 3b-2: context-dependent penalty (e.g. -3.0f / -4.5f), 0.0f when inactive
    float    cvec_scale2    = 0.0f;  // Wave 10: Rank-2 2nd-axis continuous scale (host-mapped USM)
    float    reserved[10]   = {};    // reserved for future runtime control extensions
};

static_assert(sizeof(RuntimeControlState) == 64, "RuntimeControlState must be 64 bytes");
static_assert(alignof(RuntimeControlState) == 64, "RuntimeControlState must be 64-byte aligned");
static_assert(std::is_trivially_copyable_v<RuntimeControlState>, "RuntimeControlState must be trivially copyable");

namespace detail {

inline bool is_zero_or_false(const char* v) {
    if (v == nullptr || *v == '\0') return false;
    std::string_view sv(v);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    if (sv == "0") return true;
    auto eq_ci = [](std::string_view a, std::string_view b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
                return false;
        }
        return true;
    };
    return eq_ci(sv, "false") || eq_ci(sv, "off") || eq_ci(sv, "no");
}

}  // namespace detail

// Layer-1 Kill-Switch checks (testable string-arg overloads + process env helpers).
inline bool lang_guard_kill_switched_str(const char* env_val) {
    return detail::is_zero_or_false(env_val);
}

inline bool lang_guard_kill_switched() {
    // ARCHI_LANG_GUARD wins; ARCH_LANG_GUARD is a fallback only when the canonical name is unset.
    const char* v = archi::env::get("ARCHI_LANG_GUARD");
    if (v == nullptr) v = std::getenv("ARCH_LANG_GUARD");
    return lang_guard_kill_switched_str(v);
}

// Either value disabling the control vector kills it (signature kept for tests: legacy value, canonical value).
inline bool cvec_kill_switched_str(const char* legacy_env, const char* archi_env) {
    return detail::is_zero_or_false(legacy_env) || detail::is_zero_or_false(archi_env);
}

// archi::env::get resolves ARCHI_CVEC_ENABLE first and falls back to legacy STRATA_CVEC_ENABLE only when it is unset,
// so ARCHI_CVEC_ENABLE=1 overrides STRATA_CVEC_ENABLE=0.
inline bool cvec_kill_switched() {
    return cvec_kill_switched_str(nullptr, archi::env::get("ARCHI_CVEC_ENABLE"));
}

// Host-side 4-byte scalar update before launching a captured GPU graph (in-order queue, no h.depends_on).
inline void set_bias_scale(RuntimeControlState* st, float scale) {
    if (st == nullptr) return;
    st->bias_scale = scale;
    if (scale != 0.0f) st->flags |= kFlagBiasActive;
    else               st->flags &= ~kFlagBiasActive;
    ++st->generation;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline void set_ctx_bias_scale(RuntimeControlState* st, float scale) {
    if (st == nullptr) return;
    st->ctx_bias_scale = scale;
    if (scale != 0.0f) st->flags |= kFlagCtxBiasActive;
    else               st->flags &= ~kFlagCtxBiasActive;
    ++st->generation;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline void set_cvec_scale(RuntimeControlState* st, float scale, bool mode_add = false) {
    if (st == nullptr) return;
    st->cvec_scale = scale;
    st->cvec_scale2 = scale;
    if (scale != 0.0f) st->flags |= kFlagCvecActive;
    else               st->flags &= ~kFlagCvecActive;
    if (mode_add) st->flags |= kFlagCvecModeAdd;
    else          st->flags &= ~kFlagCvecModeAdd;
    ++st->generation;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline void set_cvec_scales(RuntimeControlState* st, float scale1, float scale2, bool mode_add = false) {
    if (st == nullptr) return;
    st->cvec_scale = scale1;
    st->cvec_scale2 = scale2;
    if (scale1 != 0.0f || scale2 != 0.0f) st->flags |= kFlagCvecActive;
    else                                   st->flags &= ~kFlagCvecActive;
    if (mode_add) st->flags |= kFlagCvecModeAdd;
    else          st->flags &= ~kFlagCvecModeAdd;
    ++st->generation;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

}  // namespace archi_own::rt_ctl
