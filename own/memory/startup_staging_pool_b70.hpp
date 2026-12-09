// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/startup_staging_pool_b70.hpp - ArcHitecture M7-7 (Track A-1): ONE startup-only pinned staging slab and ONE
// reusable event pool, shared by wt / hc_load / dense_load / mtp_load / head_load / xcache_prefill instead of six
// separate alloc_host + free_host and event_create + event_destroy cycles (each pinned allocation is a WDDM pin /
// unpin round trip).  Header only, C++20, zero strata/ or sycl/ dependency: every device call goes through PoolOps.
//
// Ownership: StartupStagingPool OWNS the slab and the events.  Loaders receive a BorrowedStagingView (plain pointers) and
// must never call free_host / event_destroy on them - they only wait on / sync their own in-flight work before the next
// borrower (or release()) touches the memory.  Borrowers run one after another (startup is sequential): the pool is
// not a concurrent allocator and does no sub-allocation bookkeeping.
#pragma once

#include <cstddef>
#include "runtime/env_b70.hpp"
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace archi_own::startup_staging_pool_b70 {

/// The device / allocator calls the pool makes.  `ctx` is the last argument of each.
struct PoolOps {
    void* (*alloc_host)(size_t bytes, void* ctx) = nullptr;   ///< pinned; null result: refused
    void (*free_host)(void* ptr, void* ctx) = nullptr;
    void* (*event_create)(void* ctx) = nullptr;               ///< null result: failed
    void (*event_destroy)(void* ev, void* ctx) = nullptr;
    bool (*stream_sync)(void* ctx) = nullptr;                 ///< optional: drained once before the memory is freed
    void* ctx = nullptr;
};

/// A non-owning window onto the pool (or any caller-owned staging).  Plain data: copy freely.  A borrower must not free
/// the slab or destroy the events; it only has to finish (wait on) its own in-flight copies before handing it on.
struct BorrowedStagingView {
    void* slab = nullptr;
    size_t slab_bytes = 0;
    void* const* events = nullptr;
    size_t event_count = 0;
};

/// ARCHI_OWN_STAGING_POOL=0 disables the pool (every loader then allocates its own staging, as before M7-7).
inline bool pool_enabled() {
    const char* v = archi::env::get("ARCHI_OWN_STAGING_POOL");
    return !(v != nullptr && v[0] == '0' && v[1] == 0);
}

/// M7-9 (Track A2): integer env override, `lo..hi` inclusive (out-of-range values are clamped; unset / unparsable /
/// empty -> `def`, so an unset environment is exactly the pre-M7-9 behavior).
inline size_t env_size_in_range(const char* name, size_t def, size_t lo, size_t hi) {
    const char* v = archi::env::get(name);
    if (v == nullptr || *v == 0) return def;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || n < 0) return def;
    const size_t u = (size_t) n;
    return u < lo ? lo : (u > hi ? hi : u);
}

/// ARCHI_STARTUP_POOL_MIB (64..256): the slab size in MiB that replaces the caller's `slab_bytes`.  Unset: `def_bytes`.
inline size_t pool_slab_bytes_from_env(size_t def_bytes) {
    const char* v = archi::env::get("ARCHI_STARTUP_POOL_MIB");
    if (v == nullptr || *v == 0) return def_bytes;
    return env_size_in_range("ARCHI_STARTUP_POOL_MIB", def_bytes >> 20, 64, 256) << 20;
}

/// ARCHI_STARTUP_POOL_EVENTS (16..128): the event count that replaces the caller's `event_count`.  Unset: `def_count`.
inline size_t pool_event_count_from_env(size_t def_count) {
    return env_size_in_range("ARCHI_STARTUP_POOL_EVENTS", def_count, 16, 128);
}

class StartupStagingPool {
public:
    StartupStagingPool() = default;
    StartupStagingPool(const StartupStagingPool&) = delete;
    StartupStagingPool& operator=(const StartupStagingPool&) = delete;
    StartupStagingPool(StartupStagingPool&&) = delete;
    StartupStagingPool& operator=(StartupStagingPool&&) = delete;
    ~StartupStagingPool() { release(); }

    /// One pinned slab of `slab_bytes` (e.g. 96 MiB) and `event_count` (e.g. 32) events.  False - with nothing held, nothing
    /// leaked - when disabled by env, when an op / size is missing, when the slab is refused, or when an event is refused
    /// (the callers then simply allocate their own staging).  A second init() on a live pool is refused (returns false).
    bool init(size_t slab_bytes, size_t event_count, const PoolOps& ops) {
        if (slab_ != nullptr) return false;
        if (!pool_enabled()) return false;
        // M7-9 (Track A2): ARCHI_STARTUP_POOL_MIB (64..256) / ARCHI_STARTUP_POOL_EVENTS (16..128) override the caller's
        // sizes; both unset (the default) leaves `slab_bytes` / `event_count` untouched.
        slab_bytes = pool_slab_bytes_from_env(slab_bytes);
        event_count = pool_event_count_from_env(event_count);
        if (slab_bytes == 0 || ops.alloc_host == nullptr || ops.free_host == nullptr) return false;
        if (event_count != 0 && (ops.event_create == nullptr || ops.event_destroy == nullptr)) return false;
        ops_ = ops;
        void* p = ops_.alloc_host(slab_bytes, ops_.ctx);
        if (p == nullptr) {
            ops_ = PoolOps{};
            return false;
        }
        slab_ = p;
        slab_bytes_ = slab_bytes;
        events_.reserve(event_count);
        for (size_t i = 0; i < event_count; ++i) {
            void* ev = ops_.event_create(ops_.ctx);
            if (ev == nullptr) {
                // nothing was queued yet: no stream_sync needed - undo exactly what was made
                for (void* made : events_) ops_.event_destroy(made, ops_.ctx);
                events_.clear();
                ops_.free_host(slab_, ops_.ctx);
                slab_ = nullptr;
                slab_bytes_ = 0;
                ops_ = PoolOps{};
                return false;
            }
            events_.push_back(ev);
        }
        return true;
    }

    void* slab() const { return slab_; }
    size_t slab_bytes() const { return slab_bytes_; }
    const std::vector<void*>& events() const { return events_; }
    size_t event_count() const { return events_.size(); }
    bool ready() const { return slab_ != nullptr; }

    /// The borrow handle (valid until release()).  Empty when not ready.
    BorrowedStagingView view() const {
        BorrowedStagingView v;
        if (slab_ == nullptr) return v;
        v.slab = slab_;
        v.slab_bytes = slab_bytes_;
        v.events = events_.empty() ? nullptr : events_.data();
        v.event_count = events_.size();
        return v;
    }

    /// stream_sync (when set), destroy every event, free the slab, reset.  Idempotent.
    void release() {
        if (slab_ == nullptr) return;
        if (ops_.stream_sync != nullptr) (void) ops_.stream_sync(ops_.ctx);   // no queued copy may still read the slab
        for (void* ev : events_)
            if (ev != nullptr && ops_.event_destroy != nullptr) ops_.event_destroy(ev, ops_.ctx);
        events_.clear();
        if (ops_.free_host != nullptr) ops_.free_host(slab_, ops_.ctx);
        slab_ = nullptr;
        slab_bytes_ = 0;
        ops_ = PoolOps{};
    }

private:
    PoolOps ops_;
    void* slab_ = nullptr;
    size_t slab_bytes_ = 0;
    std::vector<void*> events_;
};

}  // namespace archi_own::startup_staging_pool_b70
