// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/host_arena_pager.hpp - ArcHitecture M3-1: the expert arena as a read-only file mapping whose hottest
// non-VRAM ranges are prefetched and locked into RAM under an explicit budget.  Header only, C++20.
//   Windows: CreateFileW(FILE_FLAG_RANDOM_ACCESS) + CreateFileMappingW(PAGE_READONLY) + MapViewOfFile(FILE_MAP_READ),
//            PrefetchVirtualMemory (resolved at run time), SetProcessWorkingSetSizeEx, VirtualLock.
//   POSIX:   mmap(PROT_READ) + madvise(WILLNEED) + mlock (so the logic is testable off Windows).
// M7-4 (A4) & M7-5 (A1): apply_pin_budget_async runs plan_pin(), raise_working_set() and the 4 MiB sub-chunk
// prefetch+lock loop completely on pin_thread_ so the caller returns in < 1 ms without blocking on Windows working-set
// management.  stop_ and paused_ are mutated under pin_mu_ and notified after unlock so wait_runnable() can never miss
// a wake-up; stop_async_pin() joins WITHOUT pin_mu_.  wait_runnable() gates plan_pin(), raise_working_set(), every
// batch prefetch and every 4 MiB lock so BusyScope immediately pauses background work.
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOGDI
#    define NOGDI   // wingdi.h's ERROR
#  endif
#  pragma push_macro("near")
#  pragma push_macro("far")
#  pragma push_macro("ERROR")
#  include <windows.h>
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
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace archi_own {

// Phase 31b: process-wide trim-working-set mode set by the low-RAM profile.
// -1 = legacy (sync trims, async does not; AD-456), 0 = never, 1 = always.
inline std::atomic<int>& host_arena_trim_mode() { static std::atomic<int> m{-1}; return m; }

struct PinStats {
    uint64_t requested_bytes = 0, locked_bytes = 0, os_avail_before = 0, os_avail_after = 0, ranges_locked = 0;
    bool trimmed_ws = false, truncated_by_os = false;
    std::string note;
};

class HostArenaPager {
public:
    using Range = std::pair<uint64_t, uint64_t>;   // (offset, length) in bytes

    HostArenaPager() = default;
    ~HostArenaPager() {
        stop_async_pin();   // first: the thread reads base_ and writes locks_
        close();
    }
    HostArenaPager(const HostArenaPager&) = delete;
    HostArenaPager& operator=(const HostArenaPager&) = delete;

    /// Maps `path` read-only.  The file must be exactly `expected_bytes` or `expected_bytes + max_blob_bytes`.
    bool open(const std::string& path, uint64_t expected_bytes, uint64_t max_blob_bytes, std::string& err) {
        close();
        uint64_t size = 0;
#if defined(_WIN32)
        const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wn <= 0) { err = "HostArenaPager: bad path " + path; return false; }
        std::wstring wpath((size_t) wn, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wn);
        // M7-7 A-1: ARCHI_OWN_ARENA_SEQ_OPEN=1 omits FILE_FLAG_RANDOM_ACCESS (A/B for xcache_prefill); default keeps it.
        DWORD open_flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS;
        {
            const char* seq = archi::env::get("ARCHI_OWN_ARENA_SEQ_OPEN");
            if (seq != nullptr && seq[0] == '1' && seq[1] == 0) open_flags = FILE_ATTRIBUTE_NORMAL;
        }
        HANDLE f = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, open_flags, nullptr);
        if (f == INVALID_HANDLE_VALUE) { err = "HostArenaPager: cannot open " + path; return false; }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(f, &li)) { CloseHandle(f); err = "HostArenaPager: cannot size " + path; return false; }
        size = (uint64_t) li.QuadPart;
        if (!size_ok(size, expected_bytes, max_blob_bytes, path, err)) { CloseHandle(f); return false; }
        HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(f);   // the mapping keeps the file alive
        if (m == nullptr) { err = "HostArenaPager: CreateFileMapping failed for " + path; return false; }
        void* v = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(m);   // the view keeps the section alive
        if (v == nullptr) { err = "HostArenaPager: MapViewOfFile failed for " + path; return false; }
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "HostArenaPager: cannot open " + path; return false; }
        struct stat sb{};
        if (fstat(fd, &sb) != 0) { ::close(fd); err = "HostArenaPager: cannot size " + path; return false; }
        size = (uint64_t) sb.st_size;
        if (!size_ok(size, expected_bytes, max_blob_bytes, path, err)) { ::close(fd); return false; }
        void* v = mmap(nullptr, (size_t) size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (v == MAP_FAILED) { err = "HostArenaPager: mmap failed for " + path; return false; }
#endif
        base_ = static_cast<const uint8_t*>(v);
        bytes_ = size;
        return true;
    }

    const uint8_t* base() const { return base_; }
    uint64_t mapped_bytes() const { return bytes_; }
    bool is_open() const { return base_ != nullptr; }

    /// A pointer into the view, or nullptr when [off, off+len) is not inside it.
    const uint8_t* at(uint64_t off, uint64_t len) const {
        if (base_ == nullptr || off > bytes_ || len > bytes_ - off) return nullptr;
        return base_ + off;
    }

    /// Asks the OS to read the ranges in (coalesced to 4 KiB pages).  Advisory: failures are ignored.
    void prefetch_ranges(const std::vector<Range>& ranges) const {
        if (base_ == nullptr) return;
        const std::vector<Range> merged = merge_pages(ranges, bytes_);
        prefetch_merged(merged);
    }

    /// Windows: empties this process's working set so clean mapped pages move to the standby list.
    bool trim_working_set() const {
#if defined(_WIN32)
        return SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1, 0) != 0;
#else
        return false;
#endif
    }

    /// Prefetches and locks the ranked ranges (hottest first) until `budget_bytes` or the OS's room is reached.
    bool apply_pin_budget(const std::vector<Range>& ranked_non_vram, uint64_t budget_bytes,
                          uint64_t min_os_headroom_bytes, bool trim_ws, PinStats& stats) {
        stats = PinStats{};
        if (base_ == nullptr) { stats.note = "not open"; return false; }
        unlock_all();
        if (host_arena_trim_mode().load(std::memory_order_relaxed) == 0) trim_ws = false;   // Phase 31b override
        if (trim_ws) stats.trimmed_ws = trim_working_set();

        std::vector<Range> merged;
        if (!plan_pin(ranked_non_vram, budget_bytes, min_os_headroom_bytes, stats, merged)) return true;
        prefetch_merged(merged);
        raise_working_set(stats.requested_bytes + (256ull << 20));

        constexpr uint64_t kChunk = 1ull << 30;
        for (const Range& r : merged) {
            for (uint64_t o = 0; o < r.second; o += kChunk) {
                const uint64_t n = std::min(kChunk, r.second - o);
                const uint8_t* p = base_ + r.first + o;
                if (!lock_pages(p, n)) { stats.truncated_by_os = true; goto done; }
                {
                    std::lock_guard<std::mutex> lk(pin_mu_);
                    locks_.emplace_back(p, n);
                }
                total_locked_bytes_.fetch_add(n, std::memory_order_acq_rel);
                stats.locked_bytes += n;
                ++stats.ranges_locked;
            }
        }
    done:
        stats.os_avail_after = os_available_bytes();
        stats.note = stats.truncated_by_os ? "stopped: the OS refused a lock" : "ok";
        return true;
    }

    /// M7-5 (A1): runs plan_pin(), raise_working_set() and the 4 MiB sub-chunk lock loop entirely on pin_thread_.
    /// Returns in < 1 ms with stats.note = "async started" (or an immediate note when budget == 0 / empty ranges).
    bool apply_pin_budget_async(const std::vector<Range>& ranked_non_vram, uint64_t budget_bytes,
                                uint64_t min_os_headroom_bytes, PinStats& stats) {
        stats = PinStats{};
        if (base_ == nullptr) { stats.note = "not open"; return false; }
        bool was_paused = false;
        {
            std::lock_guard<std::mutex> lk(pin_mu_);
            was_paused = paused_.load(std::memory_order_relaxed);
        }
        unlock_all();   // stops any previous async pin first (joins without pin_mu_)
        if (host_arena_trim_mode().load(std::memory_order_relaxed) == 1) stats.trimmed_ws = trim_working_set();   // Phase 31b low-RAM
        if (budget_bytes == 0 || ranked_non_vram.empty()) {
            stats.os_avail_before = os_available_bytes();
            stats.os_avail_after = stats.os_avail_before;
            stats.note = budget_bytes == 0 ? "budget is 0 (OS headroom or budget)" : "no ranges";
            return true;
        }
        stats.requested_bytes = budget_bytes;
        stats.os_avail_before = os_available_bytes();
        {
            std::lock_guard<std::mutex> lk(pin_mu_);
            paused_.store(was_paused, std::memory_order_release);
            stop_.store(false, std::memory_order_release);
        }
        async_requested_bytes_.store(0, std::memory_order_relaxed);
        async_locked_bytes_.store(0, std::memory_order_relaxed);
        async_ranges_locked_.store(0, std::memory_order_relaxed);
        pin_done_.store(false, std::memory_order_release);
        std::vector<Range> ranked_copy = ranked_non_vram;
        try {
            pin_thread_ = std::thread([this, ranked = std::move(ranked_copy), budget_bytes, min_os_headroom_bytes]() mutable {
                pin_worker_entry(std::move(ranked), budget_bytes, min_os_headroom_bytes);
            });
        } catch (const std::system_error&) {
            // no thread: run inline on this thread as a safe fallback
            pin_worker_entry(std::move(ranked_copy), budget_bytes, min_os_headroom_bytes);
            stats.requested_bytes = async_requested_bytes_.load(std::memory_order_relaxed);
            stats.locked_bytes = async_locked_bytes_.load(std::memory_order_relaxed);
            stats.ranges_locked = async_ranges_locked_.load(std::memory_order_relaxed);
            stats.note = "async unavailable: pinned inline";
            stats.os_avail_after = os_available_bytes();
            return true;
        }
        stats.note = "async started";
        return true;
    }

    /// Pauses (true) or resumes (false) the background pin between its steps.
    /// Mutated under pin_mu_ and notified after unlock to prevent lost wake-ups with wait_runnable().
    void set_paused(bool p) {
        {
            std::lock_guard<std::mutex> lk(pin_mu_);
            paused_.store(p, std::memory_order_release);
        }
        if (!p) pin_cv_.notify_all();
    }
    bool is_pin_done() const { return pin_done_.load(std::memory_order_acquire); }
    uint64_t async_requested_bytes() const { return async_requested_bytes_.load(std::memory_order_acquire); }
    uint64_t async_locked_bytes() const { return async_locked_bytes_.load(std::memory_order_acquire); }
    uint64_t async_ranges_locked() const { return async_ranges_locked_.load(std::memory_order_acquire); }

    /// Ends the background pin (no-op when none runs).  Deadlock-free: stop_ and paused_ are updated under pin_mu_,
    /// then notified after unlock, then joined WITHOUT pin_mu_.
    void stop_async_pin() {
        {
            std::lock_guard<std::mutex> lk(pin_mu_);
            stop_.store(true, std::memory_order_release);
            paused_.store(false, std::memory_order_release);
        }
        pin_cv_.notify_all();
        if (pin_thread_.joinable()) pin_thread_.join();
    }

    void unlock_all() {
        stop_async_pin();   // before locks_ is touched
        std::vector<std::pair<const uint8_t*, uint64_t>> taken;
        {
            std::lock_guard<std::mutex> lk(pin_mu_);
            taken.swap(locks_);
            total_locked_bytes_.store(0, std::memory_order_release);
        }
        for (const auto& l : taken) unlock_pages(l.first, l.second);
    }

    /// Phase E1-B: bytes currently VirtualLock-ed by this pager (pure atomic read, safe from any thread).
    uint64_t total_locked_bytes() const noexcept { return total_locked_bytes_.load(std::memory_order_acquire); }

    /// Phase E1-B Stage 1: releases locks from the cold end (last locked = lowest rank) until >= target_bytes are freed.
    /// Never joins the pin thread: it only raises stop_ (no new locks) and edits locks_ under pin_mu_.
    /// Returns the bytes actually unlocked.
    uint64_t yield_cold_locked_bytes(uint64_t target_bytes) {
        if (target_bytes == 0 || base_ == nullptr) return 0;
        {
            std::lock_guard<std::mutex> lk(pin_mu_);
            if (!pin_done_.load(std::memory_order_acquire)) stop_.store(true, std::memory_order_release);
        }
        pin_cv_.notify_all();
        uint64_t freed = 0;
        while (freed < target_bytes) {
            std::pair<const uint8_t*, uint64_t> l{nullptr, 0};
            {
                std::lock_guard<std::mutex> lk(pin_mu_);
                if (locks_.empty()) break;
                l = locks_.back();
                locks_.pop_back();
                total_locked_bytes_.fetch_sub(std::min<uint64_t>(l.second, total_locked_bytes_.load(std::memory_order_relaxed)),
                                              std::memory_order_acq_rel);
            }
            unlock_pages(l.first, l.second);
            freed += l.second;
        }
        return freed;
    }

    void close() {
        stop_async_pin();   // before the view goes
        unlock_all();
        if (base_ != nullptr) {
#if defined(_WIN32)
            UnmapViewOfFile(base_);
#else
            munmap(const_cast<uint8_t*>(base_), (size_t) bytes_);
#endif
        }
        base_ = nullptr;
        bytes_ = 0;
    }

    /// Sorts, page-aligns (4 KiB, clipped to `limit`) and merges touching or overlapping ranges.
    static std::vector<Range> merge_pages(const std::vector<Range>& in, uint64_t limit) {
        constexpr uint64_t kPage = 4096;
        std::vector<Range> iv;   // [begin, end)
        iv.reserve(in.size());
        for (const Range& r : in) {
            if (r.second == 0 || r.first >= limit) continue;
            const uint64_t b = r.first & ~(kPage - 1);
            uint64_t e = std::min(r.first + std::min(r.second, limit - r.first), limit);
            e = (e + kPage - 1) & ~(kPage - 1);
            iv.emplace_back(b, std::min(e, (limit + kPage - 1) & ~(kPage - 1)));
        }
        std::sort(iv.begin(), iv.end());
        std::vector<Range> out;
        for (const Range& r : iv) {
            if (!out.empty() && r.first <= out.back().second) out.back().second = std::max(out.back().second, r.second);
            else out.push_back(r);
        }
        for (Range& r : out) r.second -= r.first;   // back to (offset, length)
        return out;
    }

private:
    /// The budget and the ranges both pins share: fills stats (os_avail_before, requested_bytes) and `merged`.  False
    /// when there is nothing to pin (stats.note says why).
    bool plan_pin(const std::vector<Range>& ranked_non_vram, uint64_t budget_bytes, uint64_t min_os_headroom_bytes,
                  PinStats& stats, std::vector<Range>& merged) const {
        const uint64_t avail = os_available_bytes();
        stats.os_avail_before = avail;
        const uint64_t os_room = avail > min_os_headroom_bytes ? avail - min_os_headroom_bytes : 0;
        const uint64_t budget = std::min(budget_bytes, os_room);

        // take ranges in rank order until the budget is reached (the last one is clipped)
        std::vector<Range> picked;
        uint64_t sum = 0;
        for (const Range& r : ranked_non_vram) {
            if (sum >= budget) break;
            if (r.second == 0 || r.first >= bytes_) continue;
            const uint64_t len = std::min(r.second, bytes_ - r.first);
            const uint64_t take = std::min(len, budget - sum);
            picked.emplace_back(r.first, take);
            sum += take;
        }
        merged = merge_pages(picked, bytes_);
        for (const Range& r : merged) stats.requested_bytes += r.second;

        if (merged.empty()) {
            stats.note = budget == 0 ? "budget is 0 (OS headroom or budget)" : "no ranges";
            stats.os_avail_after = os_available_bytes();
            return false;
        }
        return true;
    }

    /// False when the pin must end (stop_); blocks while paused_ (until resumed or stopped).
    bool wait_runnable() {
        std::unique_lock<std::mutex> lk(pin_mu_);
        pin_cv_.wait(lk, [this] {
            return !paused_.load(std::memory_order_relaxed) || stop_.load(std::memory_order_relaxed);
        });
        return !stop_.load(std::memory_order_relaxed);
    }

#if defined(_WIN32)
    /// THREAD_MODE_BACKGROUND_* for the pin thread (low CPU, I/O and memory priority); BELOW_NORMAL when refused.
    struct BackgroundMode {
        bool background = false, below = false;
        int prior = 0;
        BackgroundMode() {
            if (SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN)) {
                background = true;
            } else {
                prior = GetThreadPriority(GetCurrentThread());
                below = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) != 0;
            }
        }
        ~BackgroundMode() {
            if (background) SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END);
            else if (below) SetThreadPriority(GetCurrentThread(), prior);
        }
    };
#else
    struct BackgroundMode {};
#endif

    /// M7-5 (A1): background entry point.  Checks wait_runnable() before plan_pin(), before raise_working_set(), and
    /// before every prefetch and VirtualLock step so BusyScope pauses immediately without TOCTOU races.
    void pin_worker_entry(std::vector<Range> ranked_non_vram, uint64_t budget_bytes, uint64_t min_os_headroom_bytes) {
        try {
            BackgroundMode bg;
            if (!wait_runnable()) {
                pin_done_.store(true, std::memory_order_release);
                return;
            }
            PinStats plan_stats{};
            std::vector<Range> merged;
            if (!plan_pin(ranked_non_vram, budget_bytes, min_os_headroom_bytes, plan_stats, merged)) {
                pin_done_.store(true, std::memory_order_release);
                return;
            }
            async_requested_bytes_.store(plan_stats.requested_bytes, std::memory_order_release);
            if (!wait_runnable()) {
                pin_done_.store(true, std::memory_order_release);
                return;
            }
            raise_working_set(plan_stats.requested_bytes + (256ull << 20));

            constexpr uint64_t kSubChunk = 4ull << 20;
            std::vector<Range> subs;
            for (const Range& r : merged)
                for (uint64_t o = 0; o < r.second; o += kSubChunk)
                    subs.emplace_back(r.first + o, std::min(kSubChunk, r.second - o));

            constexpr size_t kBatchMax = 8;
            constexpr uint64_t kBatchBytes = 8ull << 20;
            size_t i = 0;
            bool refused = false;
            while (i < subs.size() && !refused) {
                if (!wait_runnable()) break;
                size_t j = i;
                uint64_t sum = 0;
                while (j < subs.size() && (j - i) < kBatchMax && (j == i || sum + subs[j].second <= kBatchBytes)) {
                    sum += subs[j].second;
                    ++j;
                }
                const std::vector<Range> batch(subs.begin() + (std::ptrdiff_t) i, subs.begin() + (std::ptrdiff_t) j);
                prefetch_merged(batch);
                if (!wait_runnable()) break;   // between the prefetch and the locks
                bool stopped = false;
                for (const Range& r : batch) {
                    if (!wait_runnable()) { stopped = true; break; }
                    const uint8_t* p = base_ + r.first;
                    if (!lock_pages(p, r.second)) { refused = true; break; }   // e.g. ERROR_WORKING_SET_QUOTA
                    {
                        std::lock_guard<std::mutex> lk(pin_mu_);
                        locks_.emplace_back(p, r.second);
                    }
                    total_locked_bytes_.fetch_add(r.second, std::memory_order_acq_rel);
                    async_locked_bytes_.fetch_add(r.second, std::memory_order_acq_rel);
                    async_ranges_locked_.fetch_add(1, std::memory_order_acq_rel);
                }
                if (stopped) break;
                i = j;
            }
        } catch (...) {
            // an allocation failure ends the pin; what is locked stays recorded in locks_
        }
        pin_done_.store(true, std::memory_order_release);
    }

    static bool size_ok(uint64_t got, uint64_t expected, uint64_t max_blob, const std::string& path, std::string& err) {
        if (got == expected || got == expected + max_blob) return true;
        char buf[320];
        std::snprintf(buf, sizeof buf, "HostArenaPager: %s is %llu B, expected %llu B or %llu B", path.c_str(),
                      (unsigned long long) got, (unsigned long long) expected,
                      (unsigned long long) (expected + max_blob));
        err = buf;
        return false;
    }

    static uint64_t os_available_bytes() {
#if defined(_WIN32)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        return GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullAvailPhys : 0;
#else
        const long pages = sysconf(_SC_AVPHYS_PAGES), ps = sysconf(_SC_PAGESIZE);
        return pages > 0 && ps > 0 ? (uint64_t) pages * (uint64_t) ps : 0;
#endif
    }

    void prefetch_merged(const std::vector<Range>& merged) const {
        if (merged.empty()) return;
#if defined(_WIN32)
        struct RangeEntry { PVOID VirtualAddress; SIZE_T NumberOfBytes; };   // WIN32_MEMORY_RANGE_ENTRY
        using Fn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, RangeEntry*, ULONG);
        static const Fn fn = [] {
            HMODULE k = GetModuleHandleW(L"kernel32.dll");
            return k ? reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(k, "PrefetchVirtualMemory")))
                     : nullptr;
        }();
        if (fn == nullptr) return;
        std::vector<RangeEntry> e;
        e.reserve(merged.size());
        for (const Range& r : merged)
            e.push_back({const_cast<uint8_t*>(base_) + r.first, (SIZE_T) r.second});
        // the call takes a count (ULONG): feed it in slices
        for (size_t i = 0; i < e.size(); i += 4096)
            fn(GetCurrentProcess(), (ULONG_PTR) std::min<size_t>(4096, e.size() - i), e.data() + i, 0);
#else
        for (const Range& r : merged) madvise(const_cast<uint8_t*>(base_) + r.first, (size_t) r.second, MADV_WILLNEED);
#endif
    }

    // Only ever raises the minimum working set monotonically (and the maximum with it); never enables hard max.
    static void raise_working_set(uint64_t extra) {
#if defined(_WIN32)
        SIZE_T mn = 0, mx = 0;
        DWORD fl = 0;
        if (!GetProcessWorkingSetSizeEx(GetCurrentProcess(), &mn, &mx, &fl)) return;
        const SIZE_T req = (SIZE_T) extra;
        if (req == 0) return;
        const SIZE_T want_min = (mn > (SIZE_T) -1 - req) ? mn : std::max<SIZE_T>(mn, mn + req);
        if (want_min <= mn) return;
        const SIZE_T want_max = std::max<SIZE_T>(mx, want_min + ((SIZE_T) 64 << 20));
        SetProcessWorkingSetSizeEx(GetCurrentProcess(), want_min, want_max,
                                   QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
#else
        (void) extra;
#endif
    }

    static bool lock_pages(const uint8_t* p, uint64_t n) {
#if defined(_WIN32)
        return VirtualLock(const_cast<uint8_t*>(p), (SIZE_T) n) != 0;
#else
        return mlock(p, (size_t) n) == 0;
#endif
    }
    static void unlock_pages(const uint8_t* p, uint64_t n) {
#if defined(_WIN32)
        VirtualUnlock(const_cast<uint8_t*>(p), (SIZE_T) n);
#else
        munlock(p, (size_t) n);
#endif
    }

    const uint8_t* base_ = nullptr;
    uint64_t bytes_ = 0;
    std::vector<std::pair<const uint8_t*, uint64_t>> locks_;   // under pin_mu_ while the pin thread runs

    // the background pin (M7-4 A4 / M7-5 A1)
    std::atomic<bool> paused_{false};
    std::atomic<bool> stop_{false};
    std::mutex pin_mu_;
    std::condition_variable pin_cv_;
    std::thread pin_thread_;
    std::atomic<bool> pin_done_{true};
    std::atomic<uint64_t> async_requested_bytes_{0};
    std::atomic<uint64_t> async_locked_bytes_{0};
    std::atomic<uint64_t> async_ranges_locked_{0};
    std::atomic<uint64_t> total_locked_bytes_{0};   // Phase E1-B: all currently locked bytes (sync + async)
};

}  // namespace archi_own
