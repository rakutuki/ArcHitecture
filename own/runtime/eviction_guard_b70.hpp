// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/eviction_guard_b70.hpp - ArcHitecture Phase E1-B / E2-B: the common runtime defence against the B70 VRAM
// eviction (the driver moves device memory to DRAM after an idle spell and, at worst, the PC dies with an OOM).
// Header only, C++20, no SYCL.  Two threads with disjoint duties:
//   archi-keepwarm-touch  the ONLY thread that touches the GPU: a synchronous 64 B memset into its own device USM block
//                         every touch_interval_ms while idle.  Silent (no stdout / stderr).
//   archi-oom-breaker     the ONLY thread that may kill the process.  It calls NO GPU driver API (Level Zero / DXGI /
//                         SYCL): the driver blocks for 654 ms (2 GiB case, Phase E0) while it evicts.  Pure Win32 only:
//                         GetTickCount64, K32GetProcessMemoryInfo (WorkingSetSize), GlobalMemoryStatusEx.
// Triggers (independent OR):  1-A dead-man (no GPU activity for deadman_ms) / 1-B early eviction (own working set
// jumps while the free physical RAM drops) / 2 system commit exhausted.  Stage 1 (soft): give cold L2 pins back first.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <thread>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOGDI
#    define NOGDI
#  endif
#  ifndef PSAPI_VERSION
#    define PSAPI_VERSION 2   // K32GetProcessMemoryInfo lives in kernel32.dll: no psapi.lib
#  endif
#  pragma push_macro("near")
#  pragma push_macro("far")
#  pragma push_macro("ERROR")
#  include <windows.h>
#  include <psapi.h>
#  ifdef near
#    undef near
#  endif
#  ifdef far
#    undef far
#  endif
#  ifdef ERROR
#    undef ERROR
#  endif
#  pragma pop_macro("ERROR")
#  pragma pop_macro("far")
#  pragma pop_macro("near")
#else
#  include <unistd.h>
#endif

namespace archi_own::eviction_guard_b70 {

// ---- console quick edit -------------------------------------------------------------------------------------------
// A click into a console window with QuickEdit on freezes stdout and the engine with it (no GPU activity -> eviction).
constexpr uint32_t kEnableQuickEditMode = 0x0040u;
constexpr uint32_t kEnableExtendedFlags = 0x0080u;

inline uint32_t compute_cleared_console_mode(uint32_t mode) noexcept {
    return (mode & ~kEnableQuickEditMode) | kEnableExtendedFlags;
}

/// Turns QuickEdit off on the console input.  A safe no-op (false) without a console (pipe, file, non-Windows).
inline bool disable_console_quick_edit() noexcept {
#if defined(_WIN32)
    const HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    if (h == nullptr || h == INVALID_HANDLE_VALUE) return false;
    DWORD mode = 0;
    if (!GetConsoleMode(h, &mode)) return false;
    return SetConsoleMode(h, (DWORD) compute_cleared_console_mode((uint32_t) mode)) != 0;
#else
    return false;
#endif
}

// ---- configuration ------------------------------------------------------------------------------------------------
namespace detail {
inline bool parse_u64(const char* s, uint64_t& out) noexcept {
    if (s == nullptr || *s == 0) return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != 0) return false;
    out = (uint64_t) v;
    return true;
}
inline const char* getenv_safe(const char* name) noexcept {
#if defined(_MSC_VER)
#  pragma warning(suppress : 4996)
#endif
    return std::getenv(name);
}
}  // namespace detail

struct EvictionGuardConfig {
    bool enabled = true;                                  // ARCHI_EVICT_GUARD=0 off, =1 on even for a UMA device
    uint64_t touch_interval_ms = 25000;                   // ARCHI_EVICT_TOUCH_S
    uint64_t touch_retry_ms = 5000;
    uint64_t deadman_ms = 55000;                          // 1-A; ARCHI_EVICT_DEADMAN_S (0 = off)
    uint64_t ws_spike_bytes = 1536ULL << 20;              // 1-B: 1.5 GiB
    uint64_t ws_spike_instant_bytes = 2048ULL << 20;      // 2.0 GiB: one sample is enough
    uint64_t avail_drop_confirm_bytes = 512ULL << 20;     // 1-B: ullAvailPhys fell by this much as well
    uint32_t ws_spike_consecutive = 2;                    // 200 ms
    uint64_t soft_avail_phys_bytes = 2560ULL << 20;       // Stage 1 below 2.5 GiB free
    uint64_t stage1_yield_chunk_bytes = 4096ULL << 20;    // given back per Stage 1 step
    uint64_t stage1_cooldown_ms = 2000;
    uint64_t hard_avail_phys_bytes = 768ULL << 20;        // 2
    uint64_t hard_avail_pagefile_bytes = 4096ULL << 20;   // 2
    uint32_t hard_commit_consecutive = 3;                 // 300 ms
    uint32_t poll_interval_ms = 100;
    uint32_t exit_code = 0xE000004Du;

    static EvictionGuardConfig from_env(bool is_integrated_gpu) {
        EvictionGuardConfig c;
#if defined(_WIN32)
        c.enabled = !is_integrated_gpu;
#else
        c.enabled = false;
        (void) is_integrated_gpu;
#endif
        uint64_t v = 0;
        if (const char* g = detail::getenv_safe("ARCHI_EVICT_GUARD"); g != nullptr && g[0] != 0 && g[1] == 0) {
            if (g[0] == '0') c.enabled = false;
            else if (g[0] == '1') c.enabled = true;
        }
        if (detail::parse_u64(detail::getenv_safe("ARCHI_EVICT_TOUCH_S"), v) && v > 0 && v < 100000) c.touch_interval_ms = v * 1000;
        if (detail::parse_u64(detail::getenv_safe("ARCHI_EVICT_DEADMAN_S"), v) && v < 100000) c.deadman_ms = v * 1000;
        return c;
    }
};

struct MemSnapshot {
    uint64_t proc_ws = 0, avail_phys = 0, avail_pagefile = 0;
    bool ok = false;
};

namespace detail {
inline uint64_t default_now_ms(void*) {
#if defined(_WIN32)
    return (uint64_t) ::GetTickCount64();
#else
    return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}
inline MemSnapshot default_sample_mem(void*) {
    MemSnapshot s;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof pmc;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (K32GetProcessMemoryInfo(::GetCurrentProcess(), &pmc, sizeof pmc) && ::GlobalMemoryStatusEx(&ms)) {
        s.proc_ws = (uint64_t) pmc.WorkingSetSize;
        s.avail_phys = (uint64_t) ms.ullAvailPhys;
        s.avail_pagefile = (uint64_t) ms.ullAvailPageFile;
        s.ok = true;
    }
#endif
    return s;
}
inline bool default_trim_working_set(void*) {
#if defined(_WIN32)
    return ::SetProcessWorkingSetSizeEx(::GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1, 0) != 0;
#else
    return false;
#endif
}
inline void default_terminate(void*, uint32_t code) {
#if defined(_WIN32)
    ::TerminateProcess(::GetCurrentProcess(), (UINT) code);
    for (;;) ::Sleep(1000);   // not reached
#else
    (void) code;
    ::_Exit(137);
#endif
}
inline size_t append_cstr(char* dst, size_t pos, size_t cap, const char* s) noexcept {
    if (s == nullptr) return pos;
    while (*s != '\0' && pos + 1 < cap) dst[pos++] = *s++;
    dst[pos] = '\0';
    return pos;
}
inline size_t append_u64(char* dst, size_t pos, size_t cap, uint64_t v) noexcept {
    char tmp[24];
    size_t n = 0;
    do {
        tmp[n++] = (char) ('0' + (v % 10));
        v /= 10;
    } while (v != 0 && n < sizeof tmp);
    while (n > 0 && pos + 1 < cap) dst[pos++] = tmp[--n];
    dst[pos] = '\0';
    return pos;
}
inline size_t append_hex32(char* dst, size_t pos, size_t cap, uint32_t v) noexcept {
    static constexpr char kHex[] = "0123456789ABCDEF";
    pos = append_cstr(dst, pos, cap, "0x");
    for (int shift = 28; shift >= 0 && pos + 1 < cap; shift -= 4) dst[pos++] = kHex[(v >> shift) & 0xFu];
    dst[pos] = '\0';
    return pos;
}
inline void write_stderr_raw(const char* buf, size_t len) noexcept {
    if (buf == nullptr || len == 0) return;
#if defined(_WIN32)
    const HANDLE h = ::GetStdHandle(STD_ERROR_HANDLE);
    if (h != nullptr && h != INVALID_HANDLE_VALUE) {
        DWORD written = 0;
        ::WriteFile(h, buf, (DWORD) len, &written, nullptr);
    }
#else
    const auto r = ::write(2, buf, len);
    (void) r;
#endif
}
}  // namespace detail

/// Everything the guard asks of the outside; fully injectable.  The defaults are pure Win32 (no GPU API).
struct GuardOsOps {
    uint64_t (*now_ms)(void*) = &detail::default_now_ms;
    MemSnapshot (*sample_mem)(void*) = &detail::default_sample_mem;
    void (*terminate)(void*, uint32_t code) = &detail::default_terminate;
    bool (*trim_working_set)(void*) = &detail::default_trim_working_set;  // releases clean mapped WS pages (VirtualLock pins stay)
    bool (*gpu_touch)(void*) = nullptr;                                // touch thread only, never the breaker
    uint64_t (*stage1_yield)(void*, uint64_t target_bytes) = nullptr;  // gives cold L2 pins back, returns the bytes freed
    uint64_t (*intentional_pin_bytes)(void*) = nullptr;                // pure atomic read
    uint64_t (*progress_beats)(void*) = nullptr;                       // pure atomic read
    bool (*engine_busy)(void*) = nullptr;                              // pure atomic read (covers --batch decode too)
    void* ctx = nullptr;
};

enum class TriggerReason { None = 0, DeadmanTimeout = 1, EarlyEvictionWsSpike = 2, SystemCommitExhausted = 3 };

inline const char* trigger_reason_name(TriggerReason r) noexcept {
    switch (r) {
        case TriggerReason::DeadmanTimeout:        return "DeadmanTimeout";
        case TriggerReason::EarlyEvictionWsSpike:  return "EarlyEvictionWsSpike";
        case TriggerReason::SystemCommitExhausted: return "SystemCommitExhausted";
        default:                                   return "None";
    }
}

/// Lock-free, allocation-free one-line diagnostic formatter (safe to call from breaker_loop right before TerminateProcess).
inline size_t format_trigger_diag(char* buf, size_t cap, TriggerReason r, uint32_t exit_code,
                                  uint64_t proc_ws_bytes, uint64_t avail_phys_bytes, uint64_t avail_pf_bytes,
                                  uint64_t stage1_yields, uint64_t ws_trims, bool busy) noexcept {
    if (buf == nullptr || cap == 0) return 0;
    size_t p = 0;
    buf[0] = '\0';
    p = detail::append_cstr(buf, p, cap, "architec eviction_guard: TERMINATE reason=");
    p = detail::append_cstr(buf, p, cap, trigger_reason_name(r));
    p = detail::append_cstr(buf, p, cap, " code=");
    p = detail::append_hex32(buf, p, cap, exit_code);
    p = detail::append_cstr(buf, p, cap, " proc_ws_mib=");
    p = detail::append_u64(buf, p, cap, proc_ws_bytes >> 20);
    p = detail::append_cstr(buf, p, cap, " avail_phys_mib=");
    p = detail::append_u64(buf, p, cap, avail_phys_bytes >> 20);
    p = detail::append_cstr(buf, p, cap, " avail_pf_mib=");
    p = detail::append_u64(buf, p, cap, avail_pf_bytes >> 20);
    p = detail::append_cstr(buf, p, cap, " stage1_yields=");
    p = detail::append_u64(buf, p, cap, stage1_yields);
    p = detail::append_cstr(buf, p, cap, " ws_trims=");
    p = detail::append_u64(buf, p, cap, ws_trims);
    p = detail::append_cstr(buf, p, cap, " busy=");
    p = detail::append_u64(buf, p, cap, busy ? 1 : 0);
    p = detail::append_cstr(buf, p, cap, "\n");
    return p;
}

class EvictionGuard {
public:
    EvictionGuard(const EvictionGuardConfig& cfg, const GuardOsOps& ops) : cfg_(cfg), ops_(ops) {
#if defined(_WIN32)
        void* p = ::VirtualAlloc(nullptr, sizeof(LockedState), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (p != nullptr) {
            ::VirtualLock(p, sizeof(LockedState));   // best effort: the breaker must not page-fault under pressure
            st_ = new (p) LockedState();
            win_alloc_ = true;
        }
#endif
        if (st_ == nullptr) st_ = new LockedState();
    }
    ~EvictionGuard() {
        disarm_and_stop();
#if defined(_WIN32)
        if (win_alloc_) {
            st_->~LockedState();
            ::VirtualUnlock(st_, sizeof(LockedState));
            ::VirtualFree(st_, 0, MEM_RELEASE);
            return;
        }
#endif
        delete st_;
    }
    EvictionGuard(const EvictionGuard&) = delete;
    EvictionGuard& operator=(const EvictionGuard&) = delete;

    /// Once, after the model is loaded (READY).  start_threads=false lets a test step evaluate_once() by hand.
    void arm(bool start_threads = true) {
        if (st_->armed.load()) return;
        const uint64_t now = ops_.now_ms(ops_.ctx);
        st_->last_gpu_done_ms.store(now);
        st_->last_touch_attempt_ms.store(now);
        st_->last_stage1_ms.store(0);
        st_->last_beats.store(ops_.progress_beats != nullptr ? ops_.progress_beats(ops_.ctx) : 0);
        st_->touch_failed.store(false);
        st_->ws_spike_streak.store(0);
        st_->commit_streak.store(0);
        st_->hard_trim_tried.store(false);
        sync_expected_proc_ws();
        { std::lock_guard<std::mutex> lk(stop_mu_); st_->stop.store(false); }
        st_->armed.store(true);
        if (!start_threads) return;
        try {
            if (ops_.gpu_touch != nullptr) touch_thread_ = std::thread([this] { touch_loop(); });
            breaker_thread_ = std::thread([this] { breaker_loop(); });
        } catch (...) {
            // no thread: the guard stays armed but passive (evaluate_once() still works)
        }
    }

    void disarm_and_stop() {
        { std::lock_guard<std::mutex> lk(stop_mu_); st_->stop.store(true); st_->armed.store(false); }
        stop_cv_.notify_all();
        if (touch_thread_.joinable() && touch_thread_.get_id() != std::this_thread::get_id()) touch_thread_.join();
        if (breaker_thread_.joinable() && breaker_thread_.get_id() != std::this_thread::get_id()) breaker_thread_.join();
    }

    void mark_gpu_activity() { st_->last_gpu_done_ms.store(ops_.now_ms(ops_.ctx)); }

    void mark_request_begin() {
        st_->in_request.store(true);
        { std::lock_guard<std::mutex> lk(gpu_touch_mu_); }   // waits for a 64 B touch in flight
        mark_gpu_activity();
    }
    void mark_request_end() {
        mark_gpu_activity();
        sync_expected_proc_ws();
        st_->in_request.store(false);
    }

    /// P2: covers the full lifetime of --batch decoding (including inter-window gaps where progress.busy dips).
    /// false -> true waits for any in-flight 64 B touch; true -> false re-bases expected_proc_ws before clearing busy.
    void notify_batch_work_state(bool active) {
        if (active) {
            if (!st_->batch_active.exchange(true)) {
                { std::lock_guard<std::mutex> lk(gpu_touch_mu_); }
                mark_gpu_activity();
            }
        } else {
            if (st_->batch_active.load()) {
                mark_gpu_activity();
                sync_expected_proc_ws();
                st_->batch_active.store(false);
            }
        }
    }

    /// P2: protects out-of-BusyScope GPU/memory ops (drain_for_request, adapt_drain, VRAM command) against touch_loop.
    void begin_aux_gpu_op() {
        st_->aux_gpu_inflight.fetch_add(1);
        { std::lock_guard<std::mutex> lk(gpu_touch_mu_); }
        mark_gpu_activity();
    }
    void end_aux_gpu_op() {
        mark_gpu_activity();
        sync_expected_proc_ws();
        if (st_->aux_gpu_inflight.load() > 0) st_->aux_gpu_inflight.fetch_sub(1);
    }
    class ScopedAuxGpuOp {
    public:
        explicit ScopedAuxGpuOp(EvictionGuard& g) : g_(g) { g_.begin_aux_gpu_op(); }
        ~ScopedAuxGpuOp() { g_.end_aux_gpu_op(); }
        ScopedAuxGpuOp(const ScopedAuxGpuOp&) = delete;
        ScopedAuxGpuOp& operator=(const ScopedAuxGpuOp&) = delete;
    private:
        EvictionGuard& g_;
    };

    void begin_host_alloc() { st_->host_alloc_inflight.fetch_add(1); }
    void end_host_alloc() {
        if (st_->host_alloc_inflight.load() > 0) st_->host_alloc_inflight.fetch_sub(1);
        sync_expected_proc_ws();
    }
    class ScopedHostAlloc {
    public:
        explicit ScopedHostAlloc(EvictionGuard& g) : g_(g) { g_.begin_host_alloc(); }
        ~ScopedHostAlloc() { g_.end_host_alloc(); }
        ScopedHostAlloc(const ScopedHostAlloc&) = delete;
        ScopedHostAlloc& operator=(const ScopedHostAlloc&) = delete;
    private:
        EvictionGuard& g_;
    };

    /// Takes the current working set, free RAM and own pins as the new normal and clears the spike streak.
    void sync_expected_proc_ws() {
        const MemSnapshot m = ops_.sample_mem(ops_.ctx);
        if (m.ok) {
            st_->expected_proc_ws.store(m.proc_ws);
            st_->ref_avail_phys.store(m.avail_phys);
        }
        st_->ref_pin_bytes.store(ops_.intentional_pin_bytes != nullptr ? ops_.intentional_pin_bytes(ops_.ctx) : 0);
        st_->ws_spike_streak.store(0);
    }

    /// One 100 ms decision (pure Win32 inputs).  Callable from tests; the breaker thread calls it in a loop.
    TriggerReason evaluate_once() {
        if (!st_->armed.load()) return TriggerReason::None;
        const uint64_t now = ops_.now_ms(ops_.ctx);

        const uint64_t beats = ops_.progress_beats != nullptr ? ops_.progress_beats(ops_.ctx) : 0;
        if (beats != st_->last_beats.load()) {
            if (is_busy_now()) st_->last_gpu_done_ms.store(now);
            st_->last_beats.store(beats);
        }

        // 1-A: dead-man.  Independent of the working set.
        const uint64_t last = st_->last_gpu_done_ms.load();
        if (cfg_.deadman_ms > 0 && now >= last && (now - last) >= cfg_.deadman_ms) return TriggerReason::DeadmanTimeout;

        const MemSnapshot m = ops_.sample_mem(ops_.ctx);
        if (!m.ok) return TriggerReason::None;
        st_->last_sample_ws.store(m.proc_ws);
        st_->last_sample_avail_phys.store(m.avail_phys);
        st_->last_sample_avail_pf.store(m.avail_pagefile);

        const uint64_t cur_pin = ops_.intentional_pin_bytes != nullptr ? ops_.intentional_pin_bytes(ops_.ctx) : 0;
        uint64_t ref_pin = st_->ref_pin_bytes.load();
        const uint64_t pin_delta = cur_pin > ref_pin ? cur_pin - ref_pin : 0;
        if (cur_pin < ref_pin) st_->ref_pin_bytes.store(cur_pin);
        const uint64_t effective_expected_ws = st_->expected_proc_ws.load() + pin_delta;
        const uint64_t ref_avail = st_->ref_avail_phys.load();

        // 1-B: early forced eviction (idle only: GPU-active requests / --batch / aux ops may legitimately page in
        // unpinned MapViewOfFile regions or park conversations; their new working set is synced on completion)
        if (!is_busy_now() && st_->host_alloc_inflight.load() == 0 &&
            m.proc_ws >= effective_expected_ws + cfg_.ws_spike_bytes &&
            m.avail_phys + cfg_.avail_drop_confirm_bytes <= ref_avail) {
            const uint32_t streak = st_->ws_spike_streak.fetch_add(1) + 1;
            if (m.proc_ws >= effective_expected_ws + cfg_.ws_spike_instant_bytes || streak >= cfg_.ws_spike_consecutive)
                return TriggerReason::EarlyEvictionWsSpike;
        } else {
            st_->ws_spike_streak.store(0);
        }

        // Stage 1 (soft): hand cold L2 pins back AND trim clean mapped WS pages to the OS standby list
        // before anything is killed.  VirtualLock-ed pages are preserved by SetProcessWorkingSetSizeEx(-1, -1).
        const uint64_t last_s1 = st_->last_stage1_ms.load();
        if (m.avail_phys < cfg_.soft_avail_phys_bytes &&
            (ops_.stage1_yield != nullptr || ops_.trim_working_set != nullptr) &&
            (last_s1 == 0 || (now >= last_s1 && (now - last_s1) >= cfg_.stage1_cooldown_ms))) {
            st_->last_stage1_ms.store(now);
            uint64_t freed = 0;
            if (ops_.stage1_yield != nullptr) {
                freed = ops_.stage1_yield(ops_.ctx, cfg_.stage1_yield_chunk_bytes);
                if (freed > 0) {
                    st_->stage1_yield_count.fetch_add(1);
                    st_->stage1_freed_bytes.fetch_add(freed);
                }
            }
            bool trimmed = false;
            if (ops_.trim_working_set != nullptr) {
                trimmed = ops_.trim_working_set(ops_.ctx);
                if (trimmed) st_->stage1_ws_trim_count.fetch_add(1);
            }
            if (freed > 0 || trimmed) {
                sync_expected_proc_ws();
                const MemSnapshot after = ops_.sample_mem(ops_.ctx);
                if (after.ok) {
                    st_->last_sample_ws.store(after.proc_ws);
                    st_->last_sample_avail_phys.store(after.avail_phys);
                    st_->last_sample_avail_pf.store(after.avail_pagefile);
                }
                const bool recovered =
                    after.ok && after.avail_phys >= cfg_.hard_avail_phys_bytes &&
                    after.avail_pagefile >= cfg_.hard_avail_pagefile_bytes;
                if (freed > 0 || recovered) {
                    st_->commit_streak.store(0);
                    st_->hard_trim_tried.store(false);
                    return TriggerReason::None;
                }
            }
        }

        // 2: the system's commit is nearly gone
        if (m.avail_phys < cfg_.hard_avail_phys_bytes || m.avail_pagefile < cfg_.hard_avail_pagefile_bytes) {
            const uint32_t streak = st_->commit_streak.fetch_add(1) + 1;
            if (streak >= cfg_.hard_commit_consecutive) {
                // Before terminating on physical-RAM pressure alone (while pagefile commit is still healthy),
                // bypass Stage-1 cooldown ONCE to reclaim clean read-only file-mapped WS pages (e.g. experts.bin
                // paged in during long prefill).  If avail_phys stays below the hard floor, terminate immediately.
                if (m.avail_pagefile >= cfg_.hard_avail_pagefile_bytes &&
                    !st_->hard_trim_tried.exchange(true) &&
                    (ops_.stage1_yield != nullptr || ops_.trim_working_set != nullptr)) {
                    st_->last_stage1_ms.store(now);
                    if (ops_.stage1_yield != nullptr) {
                        const uint64_t freed = ops_.stage1_yield(ops_.ctx, cfg_.stage1_yield_chunk_bytes);
                        if (freed > 0) {
                            st_->stage1_yield_count.fetch_add(1);
                            st_->stage1_freed_bytes.fetch_add(freed);
                        }
                    }
                    if (ops_.trim_working_set != nullptr && ops_.trim_working_set(ops_.ctx)) {
                        st_->stage1_ws_trim_count.fetch_add(1);
                    }
                    sync_expected_proc_ws();
                    const MemSnapshot after = ops_.sample_mem(ops_.ctx);
                    if (after.ok) {
                        st_->last_sample_ws.store(after.proc_ws);
                        st_->last_sample_avail_phys.store(after.avail_phys);
                        st_->last_sample_avail_pf.store(after.avail_pagefile);
                        if (after.avail_phys >= cfg_.hard_avail_phys_bytes &&
                            after.avail_pagefile >= cfg_.hard_avail_pagefile_bytes) {
                            st_->commit_streak.store(0);
                            st_->hard_trim_tried.store(false);
                            return TriggerReason::None;
                        }
                    }
                }
                return TriggerReason::SystemCommitExhausted;
            }
        } else {
            st_->commit_streak.store(0);
            st_->hard_trim_tried.store(false);
        }
        return TriggerReason::None;
    }

    // observers (tests, diagnostics)
    TriggerReason fired_reason() const { return (TriggerReason) st_->fired.load(); }
    uint64_t stage1_yield_count() const { return st_->stage1_yield_count.load(); }
    uint64_t stage1_freed_bytes() const { return st_->stage1_freed_bytes.load(); }
    uint64_t stage1_ws_trim_count() const { return st_->stage1_ws_trim_count.load(); }
    uint64_t expected_proc_ws() const { return st_->expected_proc_ws.load(); }
    uint64_t ref_avail_phys() const { return st_->ref_avail_phys.load(); }
    uint32_t ws_spike_streak() const { return st_->ws_spike_streak.load(); }
    uint32_t commit_streak() const { return st_->commit_streak.load(); }
    bool armed() const { return st_->armed.load(); }
    bool batch_active() const { return st_->batch_active.load(); }
    uint32_t aux_gpu_inflight() const { return st_->aux_gpu_inflight.load(); }
    bool is_busy_now() const {
        return st_->in_request.load() || st_->batch_active.load() || st_->aux_gpu_inflight.load() > 0 ||
               (ops_.engine_busy != nullptr && ops_.engine_busy(ops_.ctx));
    }
    const EvictionGuardConfig& config() const { return cfg_; }

private:
    // Everything the breaker reads or writes lives here, in one VirtualLock-ed page (Windows).
    struct LockedState {
        std::atomic<bool> armed{false}, stop{false}, in_request{false}, batch_active{false}, touch_failed{false},
                          hard_trim_tried{false};
        std::atomic<uint32_t> host_alloc_inflight{0}, aux_gpu_inflight{0}, ws_spike_streak{0}, commit_streak{0};
        std::atomic<int> fired{0};
        std::atomic<uint64_t> last_gpu_done_ms{0}, last_touch_attempt_ms{0}, last_stage1_ms{0}, last_beats{0};
        std::atomic<uint64_t> expected_proc_ws{0}, ref_avail_phys{0}, ref_pin_bytes{0};
        std::atomic<uint64_t> stage1_yield_count{0}, stage1_freed_bytes{0}, stage1_ws_trim_count{0};
        std::atomic<uint64_t> last_sample_ws{0}, last_sample_avail_phys{0}, last_sample_avail_pf{0};
    };

    bool wait_stop(uint64_t ms) {
        std::unique_lock<std::mutex> lk(stop_mu_);
        stop_cv_.wait_for(lk, std::chrono::milliseconds(ms), [this] { return st_->stop.load(); });
        return !st_->stop.load();
    }

    void touch_loop() {
        while (wait_stop(50)) {
            if (!st_->armed.load() || is_busy_now()) continue;
            const uint64_t now = ops_.now_ms(ops_.ctx);
            const bool failed = st_->touch_failed.load();
            const uint64_t ref = failed ? st_->last_touch_attempt_ms.load() : st_->last_gpu_done_ms.load();
            const uint64_t need = failed ? cfg_.touch_retry_ms : cfg_.touch_interval_ms;
            if (now >= ref && now - ref < need) continue;
            std::unique_lock<std::mutex> lk(gpu_touch_mu_, std::try_to_lock);
            if (!lk.owns_lock() || is_busy_now()) continue;
            st_->last_touch_attempt_ms.store(now);
            if (ops_.gpu_touch(ops_.ctx)) {
                st_->touch_failed.store(false);
                st_->last_gpu_done_ms.store(ops_.now_ms(ops_.ctx));
            } else {
                st_->touch_failed.store(true);
            }
        }
    }

    void breaker_loop() {
#if defined(_WIN32)
        ::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
        const uint64_t poll = std::max<uint64_t>(1, cfg_.poll_interval_ms);
        while (wait_stop(poll)) {
            const TriggerReason r = evaluate_once();
            if (r != TriggerReason::None) {
                st_->fired.store((int) r);
                if (ops_.terminate == &detail::default_terminate) {
                    char diag[256];
                    const size_t n = format_trigger_diag(
                        diag, sizeof diag, r, cfg_.exit_code,
                        st_->last_sample_ws.load(), st_->last_sample_avail_phys.load(), st_->last_sample_avail_pf.load(),
                        st_->stage1_yield_count.load(), st_->stage1_ws_trim_count.load(), is_busy_now());
                    detail::write_stderr_raw(diag, n);
                }
                ops_.terminate(ops_.ctx, cfg_.exit_code);
                return;   // a test's terminate() returns; the real one does not
            }
        }
    }

    EvictionGuardConfig cfg_;
    GuardOsOps ops_;
    LockedState* st_ = nullptr;
    bool win_alloc_ = false;
    std::mutex gpu_touch_mu_, stop_mu_;
    std::condition_variable stop_cv_;
    std::thread touch_thread_, breaker_thread_;
};

/// Engine glue (no SYCL here: O supplies gpu_alloc_device / gpu_memset / gpu_free / progress).  RAII: disarms and
/// frees the 64 B touch block on every way out of run_serve_mode.  Inactive (all calls no-ops) when disabled.
template <class O, class ArenaSrc>
class ServeEvictionGuard {
public:
    ServeEvictionGuard(ArenaSrc& arena, bool integrated_gpu) : arena_(arena) {
        const EvictionGuardConfig cfg = EvictionGuardConfig::from_env(integrated_gpu);
        if (!cfg.enabled) return;
        if (!O::gpu_alloc_device(&touch_ptr_, 64)) touch_ptr_ = nullptr;
        GuardOsOps ops;
        ops.ctx = this;
        ops.gpu_touch = [](void* c) -> bool {
            auto* s = static_cast<ServeEvictionGuard*>(c);
            return s->touch_ptr_ != nullptr && O::gpu_memset(s->touch_ptr_, 0, 64);
        };
        ops.stage1_yield = [](void* c, uint64_t target) -> uint64_t {
            return static_cast<ServeEvictionGuard*>(c)->arena_.yield_cold_host_pin_bytes(target);
        };
        ops.intentional_pin_bytes = [](void* c) -> uint64_t {
            return static_cast<ServeEvictionGuard*>(c)->arena_.host_pin_locked_bytes();
        };
        ops.progress_beats = [](void*) -> uint64_t { return (uint64_t) O::progress().beats.load(); };
        ops.engine_busy = [](void*) -> bool { return O::progress().busy.load(); };
        guard_ = std::make_unique<EvictionGuard>(cfg, ops);
        guard_->arm();
    }
    ~ServeEvictionGuard() {
        if (guard_) guard_->disarm_and_stop();
        guard_.reset();
        if (touch_ptr_ != nullptr) O::gpu_free(touch_ptr_);
    }
    ServeEvictionGuard(const ServeEvictionGuard&) = delete;
    ServeEvictionGuard& operator=(const ServeEvictionGuard&) = delete;

    void request_begin() { if (guard_) guard_->mark_request_begin(); }
    void request_end() { if (guard_) guard_->mark_request_end(); }
    void notify_batch_work_state(bool active) { if (guard_) guard_->notify_batch_work_state(active); }
    void mark_gpu_activity() { if (guard_) guard_->mark_gpu_activity(); }
    class ScopedAuxGpuOp {
    public:
        explicit ScopedAuxGpuOp(ServeEvictionGuard* s) : g_(s != nullptr ? s->guard_.get() : nullptr) {
            if (g_ != nullptr) g_->begin_aux_gpu_op();
        }
        ~ScopedAuxGpuOp() {
            if (g_ != nullptr) g_->end_aux_gpu_op();
        }
        ScopedAuxGpuOp(const ScopedAuxGpuOp&) = delete;
        ScopedAuxGpuOp& operator=(const ScopedAuxGpuOp&) = delete;
    private:
        EvictionGuard* g_;
    };
    bool active() const { return guard_ != nullptr; }

private:
    ArenaSrc& arena_;
    void* touch_ptr_ = nullptr;
    std::unique_ptr<EvictionGuard> guard_;
};

}  // namespace archi_own::eviction_guard_b70
