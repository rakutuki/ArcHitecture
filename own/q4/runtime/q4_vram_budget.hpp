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
#include <cstring>

#include "runtime/env_b70.hpp"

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

// ---- Wave 4a (Package A): MTP admission against the VRAM budget (appended; nothing above is changed) ----

/// After the MTP drafter is housed, the Expert Cache must still keep at least this much (1.5 GiB).
inline constexpr uint64_t kDefaultMtpMinCacheBytes = 1536ull << 20;

struct MtpAdmissionResult {
    bool admit = false;
    uint64_t mtp_est_bytes = 0;
    uint64_t remaining_cache_bytes = 0;
    const char* reason = "ok";
};

/// Estimate of the embedded blk.40 MTP drafter's VRAM: weights (default 606 MiB = dense 51 + experts 528 + align/head 27)
/// + the one-layer QSA KV cache (n_head_kv 2 x head_dim 256: F16 2048 B/cell, INT8 1056 B/cell; a window <= 0 counts as
/// 65536 cells) + workspace / head logits (max_t x 248320 x 4 B + 24 MiB).
inline uint64_t estimate_mtp_vram_bytes(int64_t kv_window_cells, bool kv_int8, int max_t = 5,
                                        uint64_t weights_bytes = 606ull << 20) {
    const uint64_t cells = kv_window_cells > 0 ? (uint64_t) kv_window_cells : 65536ull;
    const uint64_t kv = cells * (kv_int8 ? 1056ull : 2048ull);
    const uint64_t t = max_t > 0 ? (uint64_t) max_t : 0ull;
    const uint64_t work = t * 248320ull * 4ull + (24ull << 20);
    return weights_bytes + kv + work;
}

/// Admit the MTP drafter only when the cache budget covers it AND leaves `min_cache_bytes` for the Expert Cache; otherwise
/// the caller falls back to no-MTP (OOM guard).
inline MtpAdmissionResult plan_mtp_admission(int64_t budget_mib, uint64_t start_free_b, uint64_t current_free_b,
                                             uint64_t mtp_est_bytes,
                                             uint64_t min_cache_bytes = kDefaultMtpMinCacheBytes) {
    MtpAdmissionResult r;
    r.mtp_est_bytes = mtp_est_bytes;
    const VramBudgetResult br = apply_vram_budget(start_free_b, current_free_b, budget_mib);
    const uint64_t avail = cache_budget_bytes(br);
    if (avail < mtp_est_bytes + min_cache_bytes) {
        r.admit = false;
        r.remaining_cache_bytes = avail > mtp_est_bytes ? avail - mtp_est_bytes : 0;
        r.reason = "insufficient_vram_budget_for_mtp";
        return r;
    }
    r.admit = true;
    r.remaining_cache_bytes = avail - mtp_est_bytes;
    r.reason = "ok";
    return r;
}

// ---- Wave 3c (Track A): continuous VRAM budget batch admission (appended; nothing above is changed) ----

/// `--batch auto` never admits more than this many slots (2^4 - 1 = 15 graph layouts, 2 rows x 4 slots = kVerifyMaxT 8).
inline constexpr int kDefaultAutoMaxBatch = 4;
/// Headroom kept for the SYCL batch graphs and the WDDM (1.25 GiB) once every expert is resident.
inline constexpr uint64_t kBatchGraphAndWddmReserveBytes = 1280ull << 20;
/// Per-slot Language Guard reserve (the lazy 970 KiB bias vector, rounded up).
inline constexpr uint64_t kSlotLangGuardReserveBytes = 4ull << 20;
/// Conservative per-slot `slot_mtp` estimate (32K INT8 KV + arena + logits + queues).
inline constexpr uint64_t kDefaultSlotMtpBytes = 112ull << 20;

/// ARCHI_BATCH_DISABLE set to anything but "" / "0" forces the single-slot path.
inline bool batch_kill_switched() {
    const char* v = archi::env::get("ARCHI_BATCH_DISABLE");
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
}

struct BatchAdmissionPlan {
    int admitted_slots = 0;        ///< 0 = 1-slot serial mode; >= 2 = parallel slots
    int max_fit_slots = 0;
    uint64_t surplus_bytes = 0;
    uint64_t per_slot_bytes = 0;
    const char* reason = "ok";
};

/// Decide how many batch slots fit WITHOUT taking a single Expert Cache slot: every expert must stay resident, the
/// batch graphs + WDDM reserve and the safety reserve must still fit, and only the surplus pays for slots.
inline BatchAdmissionPlan plan_batch_admission(int64_t budget_mib, uint64_t start_free_bytes, uint64_t current_free_bytes,
                                               uint64_t total_expert_bytes, uint64_t slot_session_bytes,
                                               uint64_t slot_mtp_bytes, uint64_t mtp_bind_bytes, int requested_batch,
                                               bool batch_auto, bool want_batch_mtp, int verify_max_t = 8,
                                               int max_auto_slots = kDefaultAutoMaxBatch) {
    BatchAdmissionPlan r;
    if (batch_kill_switched()) { r.reason = "kill_switch"; return r; }
    if (!batch_auto && requested_batch < 2) { r.reason = "disabled"; return r; }
    const uint64_t effective_free =
        apply_vram_budget(start_free_bytes, current_free_bytes, budget_mib).effective_free_bytes;
    const uint64_t safety = safety_reserve_bytes(budget_mib);
    const uint64_t need_full = total_expert_bytes + safety + kBatchGraphAndWddmReserveBytes + mtp_bind_bytes;
    r.surplus_bytes = effective_free > need_full ? effective_free - need_full : 0;
    r.per_slot_bytes = slot_session_bytes + (want_batch_mtp ? slot_mtp_bytes : 0) + kSlotLangGuardReserveBytes;
    r.max_fit_slots = r.per_slot_bytes > 0 && verify_max_t > 0
                          ? (int) std::min<uint64_t>((uint64_t) verify_max_t, r.surplus_bytes / r.per_slot_bytes)
                          : 0;
    if (r.max_fit_slots < 2) { r.reason = "insufficient_vram_for_full_experts_and_batch"; return r; }
    const int target = batch_auto ? std::min(max_auto_slots, verify_max_t) : std::min(requested_batch, verify_max_t);
    r.admitted_slots = std::min(target, r.max_fit_slots);
    r.reason = (r.admitted_slots < target && !batch_auto) ? "clamped_by_vram_budget" : "ok";
    return r;
}

/// A batch slot's own drafter VRAM (a 32K window unless given): KV + head logits + arena / queues / staging.
inline uint64_t estimate_slot_mtp_vram_bytes(int64_t kv_window_cells, bool kv_int8, int max_t = 5) {
    const uint64_t cells = kv_window_cells > 0 ? (uint64_t) kv_window_cells : 32768ull;
    const uint64_t kv_bytes = cells * (kv_int8 ? 1056ull : 2048ull);
    const uint64_t logits_bytes = (uint64_t) (max_t > 0 ? max_t : 0) * 248320ull * 4ull;
    return kv_bytes + logits_bytes + (48ull << 20);
}

// ---- Wave 5a: Intel Arc B / Arc Pro B full lineup virtual presets (10 / 12 / 16 / 24 / 32 GB x 32 / 64 GB RAM) ----

enum class ArcBGpuBand {
    B570_10GB = 0,       ///< 10 GB (Intel Arc B570)
    B580_12GB = 1,       ///< 12 GB (Intel Arc B580)
    ProB50_16GB = 2,     ///< 16 GB (Intel Arc Pro B50)
    ProB60_24GB = 3,     ///< 24 GB (Intel Arc Pro B60)
    ProB65_B70_32GB = 4, ///< 32 GB (Intel Arc Pro B65 / B70)
};

struct ArcBSafePreset {
    ArcBGpuBand band = ArcBGpuBand::ProB65_B70_32GB;
    const char* band_id = "pro-b70-32gb";
    int64_t recommended_vram_budget_mib = 0;   ///< 0 = unlimited (32 GB class)
    int64_t recommended_max_context = 65536;   ///< safe context default for this VRAM x RAM band
    int recommended_batch_slots = 0;           ///< 0 = single-slot serial; >0 = auto upper bound
    bool recommend_mtp = true;                 ///< embedded blk.40 MTP (682 MiB) fits all >= 10 GB cards
    bool require_ple_direct = true;            ///< --ple-io direct keeps PLE RAM WS ~1.5 GiB
    const char* recommended_model = "qwen4-35b-a3b";
};

inline ArcBGpuBand classify_arc_b_band(int64_t total_vram_mib) {
    if (total_vram_mib > 0 && total_vram_mib <= 10752) return ArcBGpuBand::B570_10GB;
    if (total_vram_mib > 0 && total_vram_mib <= 13312) return ArcBGpuBand::B580_12GB;
    if (total_vram_mib > 0 && total_vram_mib <= 18432) return ArcBGpuBand::ProB50_16GB;
    if (total_vram_mib > 0 && total_vram_mib <= 26624) return ArcBGpuBand::ProB60_24GB;
    return ArcBGpuBand::ProB65_B70_32GB;
}

/// Safe default preset across Intel Arc B / Arc Pro B (10..32 GB VRAM) x host RAM (32 / 64 GB).
inline ArcBSafePreset recommend_arc_b_preset(int64_t total_vram_mib, int64_t total_ram_gib) {
    const bool low_ram = (total_ram_gib > 0 && total_ram_gib <= 40);
    switch (classify_arc_b_band(total_vram_mib)) {
        case ArcBGpuBand::B570_10GB:
            return {ArcBGpuBand::B570_10GB, "b570-10gb", 9728, 65536, 0, true, true, "qwen4-35b-a3b"};
        case ArcBGpuBand::B580_12GB:
            return {ArcBGpuBand::B580_12GB, "b580-12gb", 11520, 65536, 0, true, true, "qwen4-35b-a3b"};
        case ArcBGpuBand::ProB50_16GB:
            return {ArcBGpuBand::ProB50_16GB, "pro-b50-16gb", 15360, 65536, 0, true, true, "qwen4-35b-a3b"};
        case ArcBGpuBand::ProB60_24GB:
            return {ArcBGpuBand::ProB60_24GB, "pro-b60-24gb", 23552, 65536, 0, true, true, "qwen4-35b-a3b"};
        case ArcBGpuBand::ProB65_B70_32GB:
        default:
            return {ArcBGpuBand::ProB65_B70_32GB, "pro-b70-32gb", 0, low_ram ? 131072 : 262144,
                    kDefaultAutoMaxBatch, true, low_ram, low_ram ? "gyro-m" : "ud-iq4-xs"};
    }
}

}  // namespace archi_own::q4_vram
