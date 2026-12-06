// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/host_iface_helpers_b70.hpp - the small branching helpers behind the thin include/strata/{program,
// core,prefill} headers (draft-KV plan, CPU-share memory verdict, helper-GPU lookups, device scope, progress hook,
// pinned-arena stats, KV format pick, coupled-draft history base).  Pure MIT, header only, no engine types.
#pragma once

#include "kernels/kernel_iface_helpers_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace archi::runtime {

// ---- program/draft_kv_plan.hpp ----------------------------------------------------------------------------------
/// `STRATA_SPLIT_MTP_BATCH`'s value: `0` turns it off; unset, empty, any other whole number and text that is not a
/// number leave it on.
inline bool draft_kv_split_env_on(const char* value) {
    char* end = nullptr;
    const long v = value == nullptr ? 0L : std::strtol(value, &end, 10);
    return value == nullptr || end == value || v != 0;
}

struct DraftKvPlan {
    bool try_batched = false;      ///< call Prefill::draft_kv for this chunk
    const char* why = nullptr;     ///< when `try_batched` is false only because of a missing prerequisite
};

inline DraftKvPlan draft_kv_plan(bool use_mtp, bool multi_gpu, bool split_env, bool has_native_embed) {
    DraftKvPlan p;
    p.try_batched = use_mtp && (!multi_gpu || (split_env && has_native_embed));
    p.why = (use_mtp && multi_gpu && split_env && !has_native_embed)
                ? "the split's last stage has no GGUF-form token embedding table (not --native)"
                : nullptr;
    return p;
}

// ---- prefill/share_rules.hpp ------------------------------------------------------------------------------------
inline constexpr uint64_t kShareRamMarginBytes = 3ull << 30;
inline constexpr uint64_t kShareUnknownBytes = ~uint64_t{0};

/// Whether the default CPU prefill share is armed for this memory state; `why` is set when it is not.
inline bool share_memory_arm(uint64_t avail_ram, uint64_t buffer_bytes, uint64_t inplace_bytes, std::string& why) {
    const double gib = 1073741824.0;
    char buf[300];
    buf[0] = '\0';
    const bool low_ram = avail_ram != kShareUnknownBytes && avail_ram < buffer_bytes + kShareRamMarginBytes;
    const bool low_pages = !low_ram && inplace_bytes > 0 && avail_ram != kShareUnknownBytes &&
                           inplace_bytes + kShareRamMarginBytes > avail_ram;
    low_ram ? (void) std::snprintf(buf, sizeof buf,
                                   "only %.1f GiB of RAM is free (the share needs %.2f GiB and %.1f GiB left over)",
                                   (double) avail_ram / gib, (double) buffer_bytes / gib,
                                   (double) kShareRamMarginBytes / gib)
            : (void) 0;
    low_pages ? (void) std::snprintf(buf, sizeof buf,
                                     "the experts it would read are %.1f GiB of file pages and only %.1f GiB of RAM is free to keep them",
                                     (double) inplace_bytes / gib, (double) avail_ram / gib)
              : (void) 0;
    why = buf;
    return !(low_ram || low_pages);
}

// ---- core/remote_experts.hpp ------------------------------------------------------------------------------------
/// Whether any helper in `helpers` (pointers) holds (layer, expert).
template <class Helpers>
inline bool any_helper_holds(const Helpers& helpers, int64_t layer, int32_t expert) {
    bool any = false;
    for (const auto* h : helpers) any = any || h->holds(layer, expert);
    return any;
}

/// hit[0..n) = 0 (a helper that never opened holds nothing).
inline void zero_hits(uint8_t* hit, size_t n) {
    for (size_t i = 0; i < n; ++i) hit[i] = 0;
}

// ---- core/pinned.hpp --------------------------------------------------------------------------------------------
/// Whether a (device, registrations) list names `device`.
template <class Pairs>
inline bool device_registered(const Pairs& list, int device) {
    bool found = false;
    for (const auto& o : list) found = found || o.first == device;
    return found;
}

/// Aggregate read rate: `bytes` over the mean per-thread read time; 0 when nothing was read.
inline double read_gib_per_second(uint64_t bytes, double read_seconds, int threads) {
    const bool ok = !(read_seconds <= 0.0 || threads < 1);
    return ok ? (double) bytes / (1024.0 * 1024 * 1024) / (read_seconds / (double) (ok ? threads : 1)) : 0.0;
}

// ---- core/layer.hpp ---------------------------------------------------------------------------------------------
/// The KV format id of a QSA state: hybrid first, then Q4, then INT8, else F16.
inline int kv_format_pick(bool hybrid, bool q4, bool int8, int f_hybrid, int f_q4, int f_int8, int f_f16) {
    return hybrid ? f_hybrid : (q4 ? f_q4 : (int8 ? f_int8 : f_f16));
}

// ---- core/runtime.hpp -------------------------------------------------------------------------------------------
/// Joins `t` when it is joinable.
template <class Thread>
inline void join_if_joinable(Thread& t) {
    t.joinable() ? t.join() : void();
}

// ---- core/on_device.hpp -----------------------------------------------------------------------------------------
/// Calls f(device) when device >= 0 (a negative device keeps the current one).
template <class F>
inline void apply_if_device(int device, F&& f) {
    device >= 0 ? f(device) : void();
}

// ---- core/progress.hpp ------------------------------------------------------------------------------------------
/// Calls fn(arg) when fn is set.
template <class Fn, class Arg>
inline void call_if_set(Fn fn, Arg arg) {
    fn ? fn(arg) : void();
}

// ---- core/coupled_draft.hpp -------------------------------------------------------------------------------------
/// The coupled ring's base on the host: the last `h` tokens of (tail[0..n_tail), next), -1 padded in front, into
/// out[0..h); nothing written when h <= 0.
inline void coupled_hist_base_fill(const int32_t* tail, int64_t n_tail, int32_t next, int h, int32_t* out) {
    (h > 0) ? archi::kernels::penalty_rows(tail, n_tail, &next, 1, h, out) : void();
}

}  // namespace archi::runtime
