// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/same_view_prefetch_b70.hpp - ArcHitecture M7-7 (Track A-1): prefetch experts.bin pages on the CALLER'S
// existing MapViewOfFile view (e.g. HostArenaPager::base() + mapped_bytes()) while the NVMe is idle (xcache_alloc, ~425 ms).
// No second MapViewOfFile, no UnmapViewOfFile (so no TLB shootdown), and no PTE mismatch with the view that arena_src reads
// later: the very pages the prefetch brings in are the ones the loader then touches.  The view is BORROWED: this class
// never maps, unmaps or writes it, and the caller must keep it mapped until stop() has returned.
// Header only, C++20, zero strata/ dependency.  Non-Windows: start() returns false (a no-op).
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef NOGDI
#    define NOGDI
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
#endif

namespace archi_own::same_view_prefetch_b70 {

/// A byte range of the file (= of the view: the view maps the file from offset 0).
struct Span {
    uint64_t offset = 0;
    size_t bytes = 0;
};

/// ARCHI_OWN_SAME_VIEW_PREFETCH: default ON; only "0" turns it off.
inline bool enabled() {
    const char* v = archi::env::get("ARCHI_OWN_SAME_VIEW_PREFETCH");
    return !(v != nullptr && v[0] == '0' && v[1] == 0);
}

namespace detail {

inline constexpr uint64_t kPage = 4096;
inline constexpr uint64_t kMaxRange = 64ull << 20;   ///< one PrefetchVirtualMemory entry never exceeds 64 MiB

/// Layout-identical to WIN32_MEMORY_RANGE_ENTRY (so this header needs no _WIN32_WINNT >= 0x0602 declarations).
struct RangeEntry {
    void* address;
    size_t bytes;
};

struct Range {
    uint64_t begin;   ///< page-aligned, inclusive
    uint64_t end;     ///< exclusive, <= view_bytes
};

/// Spans (ascending by offset) -> page-aligned ranges, adjacent / page-touching / overlapping ones merged, each at most
/// kMaxRange long.  Zero-byte spans add nothing.  `view_bytes` caps the rounded-up end.
inline void coalesce(const Span* spans, size_t n, uint64_t view_bytes, std::vector<Range>& out) {
    out.clear();
    for (size_t i = 0; i < n; ++i) {
        if (spans[i].bytes == 0) continue;
        const uint64_t b = spans[i].offset & ~(kPage - 1);
        const uint64_t raw_end = spans[i].offset + (uint64_t) spans[i].bytes;
        uint64_t e = raw_end > (UINT64_MAX - (kPage - 1)) ? view_bytes : ((raw_end + (kPage - 1)) & ~(kPage - 1));
        if (e > view_bytes) e = view_bytes;
        if (e <= b) continue;
        if (!out.empty() && b <= out.back().end) out.back().end = std::max(out.back().end, e);   // touching / overlapping
        else out.push_back({b, e});
    }
    // cap every range at kMaxRange (split in place, order preserved)
    for (size_t i = 0; i < out.size(); ++i) {
        while (out[i].end - out[i].begin > kMaxRange) {
            const Range tail{out[i].begin + kMaxRange, out[i].end};
            out[i].end = tail.begin;
            out.insert(out.begin() + (std::ptrdiff_t) i + 1, tail);
            ++i;
        }
    }
}

}  // namespace detail

class SameViewPrefetcher {
public:
    SameViewPrefetcher() = default;
    SameViewPrefetcher(const SameViewPrefetcher&) = delete;
    SameViewPrefetcher& operator=(const SameViewPrefetcher&) = delete;
    ~SameViewPrefetcher() { stop(); }

    /// Starts the single background thread.  `view_base` / `view_bytes`: the caller's mapped view (borrowed).  `spans`: any
    /// order (stable-sorted ascending by offset here).  False - and nothing started - when the view is null, `spans` is
    /// empty, a span leaves [0, view_bytes], already started, a thread cannot be made, or the platform is not Windows.
    bool start(const uint8_t* view_base, uint64_t view_bytes, std::vector<Span> spans, size_t batch_spans = 128) {
#ifdef _WIN32
        if (started_.load(std::memory_order_acquire)) return false;
        if (view_base == nullptr || spans.empty() || view_bytes == 0 || view_bytes > (uint64_t) SIZE_MAX) return false;
        for (const Span& s : spans)
            if (s.offset > view_bytes || (uint64_t) s.bytes > view_bytes - s.offset) return false;
        std::stable_sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.offset < b.offset; });
        using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, void*, ULONG);
        HMODULE k32 = ::GetModuleHandleW(L"kernel32.dll");
        PrefetchFn pvm = k32 != nullptr ? reinterpret_cast<PrefetchFn>(::GetProcAddress(k32, "PrefetchVirtualMemory")) : nullptr;
        if (pvm == nullptr) return false;

        base_ = view_base;
        view_bytes_ = view_bytes;
        spans_ = std::move(spans);
        batch_ = std::max<size_t>(1, batch_spans);
        stop_flag_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            pause_depth_ = 0;
        }
        spans_prefetched_.store(0, std::memory_order_relaxed);
        max_prefetched_end_.store(0, std::memory_order_relaxed);
        done_.store(false, std::memory_order_relaxed);
        try {
            thread_ = std::thread([this, pvm]() { run(pvm); });
        } catch (...) {
            spans_.clear();
            return false;
        }
        started_.store(true, std::memory_order_release);
        return true;
#else
        (void) view_base; (void) view_bytes; (void) spans; (void) batch_spans;
        return false;
#endif
    }

    /// Holds the thread BEFORE its next batch (a batch already inside PrefetchVirtualMemory finishes).  Nestable.
    void pause() {
        std::lock_guard<std::mutex> lk(mu_);
        ++pause_depth_;
    }
    void resume() {
        bool wake = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (pause_depth_ > 0) { --pause_depth_; wake = (pause_depth_ == 0); }
        }
        if (wake) cv_.notify_all();   // notified after the lock is released
    }

    /// RAII pause (e.g. around the foreground reads of xcache_prefill that want the NVMe to themselves).
    class ScopedPause {
    public:
        explicit ScopedPause(SameViewPrefetcher& p) : p_(&p) { p_->pause(); }
        ScopedPause(const ScopedPause&) = delete;
        ScopedPause& operator=(const ScopedPause&) = delete;
        ~ScopedPause() { p_->resume(); }
    private:
        SameViewPrefetcher* p_;
    };

    /// Stops and JOINS the thread.  Never unmaps (the view is the caller's).  Idempotent; call from the owning thread.
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_flag_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        started_.store(false, std::memory_order_release);
        base_ = nullptr;
    }

    bool started() const { return started_.load(std::memory_order_acquire); }
    bool done() const { return done_.load(std::memory_order_acquire); }   ///< every span was handed to the OS
    size_t spans_total() const { return spans_.size(); }
    size_t spans_prefetched() const { return spans_prefetched_.load(std::memory_order_acquire); }
    /// End offset (exclusive) of the highest span prefetched so far; 0 = none yet.
    uint64_t max_prefetched_offset() const { return max_prefetched_end_.load(std::memory_order_acquire); }

private:
#ifdef _WIN32
    void run(BOOL(WINAPI* pvm)(HANDLE, ULONG_PTR, void*, ULONG)) noexcept {
        try {
            HANDLE proc = ::GetCurrentProcess();
            std::vector<detail::Range> ranges;
            std::vector<detail::RangeEntry> entries;
            size_t cursor = 0;
            while (cursor < spans_.size() && !stop_flag_.load(std::memory_order_acquire)) {
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [this] { return stop_flag_.load(std::memory_order_acquire) || pause_depth_ == 0; });
                }
                if (stop_flag_.load(std::memory_order_acquire)) break;
                const size_t n = std::min(batch_, spans_.size() - cursor);
                detail::coalesce(spans_.data() + cursor, n, view_bytes_, ranges);
                entries.clear();
                for (const detail::Range& r : ranges)
                    entries.push_back({const_cast<uint8_t*>(base_) + r.begin, (size_t) (r.end - r.begin)});
                if (!entries.empty() && !pvm(proc, (ULONG_PTR) entries.size(), entries.data(), 0)) break;   // Audit #4: never advance on failure
                uint64_t hi = 0;
                for (size_t i = 0; i < n; ++i) hi = std::max(hi, spans_[cursor + i].offset + (uint64_t) spans_[cursor + i].bytes);
                uint64_t seen = max_prefetched_end_.load(std::memory_order_relaxed);
                while (hi > seen && !max_prefetched_end_.compare_exchange_weak(seen, hi, std::memory_order_release,
                                                                               std::memory_order_relaxed)) {
                }
                cursor += n;
                spans_prefetched_.store(cursor, std::memory_order_release);
            }
            if (cursor >= spans_.size()) done_.store(true, std::memory_order_release);
        } catch (...) {
            // a hint thread must never terminate the process
        }
    }
#endif

    const uint8_t* base_ = nullptr;   ///< borrowed
    uint64_t view_bytes_ = 0;
    std::vector<Span> spans_;         ///< sorted; read only by the worker after start()
    size_t batch_ = 128;
    std::atomic<bool> started_{false};
    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> done_{false};
    std::atomic<size_t> spans_prefetched_{0};
    std::atomic<uint64_t> max_prefetched_end_{0};
    int pause_depth_ = 0;             ///< guarded by mu_
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread thread_;
};

}  // namespace archi_own::same_view_prefetch_b70
