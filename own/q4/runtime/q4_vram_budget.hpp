// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/runtime/q4_vram_budget.hpp - Wave 3b (Package B1): continuous VRAM budget control, pure MIT, header only.
//
// One number - the VRAM budget in MiB - decides how much of the device the engine may treat as its own: the Expert Cache
// auto-allocation and the pin plan are handed `effective_free_bytes` instead of the raw free VRAM.  That lets one build
// serve every Intel Arc B / Arc Pro B card (10 / 12 / 16 / 24 / 32 GB) and lets a big card (a B70) simulate a small one
// (a 10 GB B570) by clamping.  No engine, SYCL or OS include.
//
// Source of the budget: `--vram-budget-mib N` (CLI) > environment ARCHI_VRAM_BUDGET_MIB > 0 (unlimited).
//
// The accounting: `start_free_b` is the device's free VRAM when the process started (before any allocation of ours);
// `current_free_b` is the free VRAM now (after the fixed footprint - dense weights, KV, state, workspace - is in).  The
// fixed footprint is their difference.  The budget covers fixed + cache, so the cache may use at most
// `budget - fixed` bytes, and never more than what is really free.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>

namespace archi_own::q4_vram {

inline constexpr const char* kBudgetEnvName = "ARCHI_VRAM_BUDGET_MIB";
inline constexpr const char* kBudgetCliFlag = "--vram-budget-mib";

/// Cards at or below this budget are the "low-VRAM band" (10 / 12 GB: B570 / B580 / Pro B50 class): headroom is tight.
inline constexpr int64_t kLowVramBandMiB = 12288;
/// Upper bound accepted for a budget (1 TiB in MiB): anything above is a typo, taken as unlimited (0).
inline constexpr int64_t kMaxBudgetMiB = 1ll << 20;

/// Safety reserve the cache must leave untouched, by budget band (driver / compositor / allocator slack, MiB).
inline constexpr int64_t kReserveLowMiB = 768;    // budget <= 12 GB
inline constexpr int64_t kReserveMidMiB = 512;    // 12 GB < budget <= 24 GB
inline constexpr int64_t kReserveHighMiB = 384;   // budget > 24 GB or unlimited

struct VramBudgetResult {
    int64_t budget_mib = 0;              ///< the effective budget in MiB; 0 = unlimited
    uint64_t fixed_used_bytes = 0;       ///< what the fixed footprint took: start_free - current_free (0 if free grew)
    uint64_t effective_free_bytes = 0;   ///< the (clamped) VRAM the Expert Cache auto-allocation and the pin plan may use
    bool clamped = false;                ///< the budget limited effective_free below the real free VRAM
};

namespace detail {
/// A plain decimal non-negative integer (surrounding blanks allowed), or -1.  Rejects empty text, signs, "12abc", overflow.
inline int64_t parse_nonneg(const char* s) {
    if (s == nullptr) return -1;
    while (*s == ' ' || *s == '\t') ++s;
    if (*s < '0' || *s > '9') return -1;
    int64_t v = 0;
    for (; *s >= '0' && *s <= '9'; ++s) {
        if (v > (INT64_MAX - (*s - '0')) / 10) return -1;
        v = v * 10 + (*s - '0');
    }
    while (*s == ' ' || *s == '\t') ++s;
    return *s == 0 ? v : -1;
}
}  // namespace detail

/// CLI (`--vram-budget-mib`, > 0 wins) > environment ARCHI_VRAM_BUDGET_MIB (`env_val`, may be null) > 0 (unlimited).
/// A negative CLI value means "not given".  A malformed, negative or absurd (> 1 TiB) environment value is 0.
inline int64_t resolve_vram_budget_mib(int64_t cli_budget_mib, const char* env_val) {
    if (cli_budget_mib > 0) return cli_budget_mib > kMaxBudgetMiB ? 0 : cli_budget_mib;
    const int64_t e = detail::parse_nonneg(env_val);
    return (e > 0 && e <= kMaxBudgetMiB) ? e : 0;
}

/// `resolve_vram_budget_mib` reading the process environment.
inline int64_t resolve_vram_budget_mib_env(int64_t cli_budget_mib) {
    return resolve_vram_budget_mib(cli_budget_mib, std::getenv(kBudgetEnvName));
}

inline VramBudgetResult apply_vram_budget(uint64_t start_free_b, uint64_t current_free_b, int64_t budget_mib) {
    VramBudgetResult r;
    r.budget_mib = budget_mib > 0 ? budget_mib : 0;
    r.fixed_used_bytes = start_free_b > current_free_b ? start_free_b - current_free_b : 0;
    if (budget_mib <= 0) {
        r.effective_free_bytes = current_free_b;
        r.clamped = false;
        return r;
    }
    const uint64_t budget_b = (uint64_t) budget_mib << 20;
    const uint64_t remain = budget_b > r.fixed_used_bytes ? budget_b - r.fixed_used_bytes : 0;
    r.effective_free_bytes = std::min(current_free_b, remain);
    r.clamped = r.effective_free_bytes < current_free_b;
    return r;
}

/// The low-VRAM band: a budget in (0, 12288] MiB.  Unlimited (0) is not low.
inline bool is_low_vram_band(int64_t budget_mib) { return budget_mib > 0 && budget_mib <= kLowVramBandMiB; }

/// Safety reserve in bytes for a budget (see kReserve*MiB): larger on the tight band.
inline uint64_t safety_reserve_bytes(int64_t budget_mib) {
    const int64_t mib = is_low_vram_band(budget_mib) ? kReserveLowMiB
                        : (budget_mib > 0 && budget_mib <= 24576) ? kReserveMidMiB
                                                                  : kReserveHighMiB;
    return (uint64_t) mib << 20;
}

/// What the Expert Cache may actually take: `effective_free_bytes` less the safety reserve (0 when it does not cover it).
inline uint64_t cache_budget_bytes(const VramBudgetResult& r) {
    const uint64_t reserve = safety_reserve_bytes(r.budget_mib);
    return r.effective_free_bytes > reserve ? r.effective_free_bytes - reserve : 0;
}

/// Headroom check for the low-VRAM band: true when `needed_bytes` (e.g. one expert slot x the minimum slot count, plus any
/// transient) fits in the cache budget.  Outside the band (a larger budget, or unlimited) the reserve still applies.
inline bool has_headroom(const VramBudgetResult& r, uint64_t needed_bytes) {
    return cache_budget_bytes(r) >= needed_bytes;
}

/// Convenience: the whole decision in one call (resolve, clamp), for a caller that has the CLI value and the two free readings.
inline VramBudgetResult plan_vram_budget(int64_t cli_budget_mib, const char* env_val, uint64_t start_free_b,
                                         uint64_t current_free_b) {
    return apply_vram_budget(start_free_b, current_free_b, resolve_vram_budget_mib(cli_budget_mib, env_val));
}

}  // namespace archi_own::q4_vram
