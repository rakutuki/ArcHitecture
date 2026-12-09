// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/startup_prefetch_b70.hpp - ArcHitecture M7-6 (A1): an early background pre-warmer of the OS page cache for
// the expert file.  Header only, C++20, zero strata/ dependency, no mutable statics.
//
// The start-up has phases in which the NVMe is idle (the GPU context and kernels, the session, the expert cache's
// allocation: ~1.4 s) and phases in which it is saturated by the dense loads (the weight table, the hyper-connection
// table, the native dense matrices, the drafter, the head).  One background thread walks the profiled expert spans in
// ascending FILE OFFSET order (the order expert_cache_loader_b70 reads them in) and asks the OS for each batch with
// PrefetchVirtualMemory on a read-only view of the file.  It yields (pause/resume, ScopedPause) for the dense loads, so
// they keep the whole NVMe, and runs at full speed in between.  It only ever issues a hint: no byte of the engine's
// state depends on it, and a failure at any point just leaves the pages to be read by the loader as before.
//
// After stop(), max_prefetched_offset() is the end offset of the highest span asked for; the cache loader skips its own
// prefetch requests below it (LoaderConfig::prewarmed_upto_offset).
//
// ARCHI_OWN_STARTUP_PREFETCH=0 disables it (start() returns false).  Non-Windows: start() returns false, the rest are
// no-ops.
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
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

namespace archi_own::startup_prefetch_b70 {

/// One byte range of the file.
struct Span {
    uint64_t offset = 0;
    size_t bytes = 0;
};

/// ARCHI_OWN_STARTUP_PREFETCH unset or anything but "0": on.
inline bool enabled() {
    const char* v = archi::env::get("ARCHI_OWN_STARTUP_PREFETCH");
    return !(v != nullptr && v[0] == '0');
}

class StartupPrefetcher {
public:
    StartupPrefetcher() = default;
    StartupPrefetcher(const StartupPrefetcher&) = delete;
    StartupPrefetcher& operator=(const StartupPrefetcher&) = delete;
    ~StartupPrefetcher() { stop(); }

    /// Maps `file_path` read-only, validates and sorts `spans` (ascending offset, ties keep their order), and starts the
    /// thread.  False (nothing started, nothing held): disabled, no spans, a bad span, the file cannot be opened or
    /// mapped, the thread cannot start, or not Windows.  `batch_spans` spans per PrefetchVirtualMemory call (64 of the
    /// 1.4 MB expert blobs: ~90 MiB).
    bool start(const std::string& file_path, std::vector<Span> spans, size_t batch_spans = 64) {
        stop();
        if (!enabled() || spans.empty() || file_path.empty()) return false;
#ifdef _WIN32
        if (batch_spans == 0) batch_spans = 64;
        std::wstring wide;
        if (!utf8_to_wide(file_path, wide)) return false;
        HANDLE file = ::CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER size{};
        if (!::GetFileSizeEx(file, &size) || size.QuadPart <= 0) { ::CloseHandle(file); return false; }
        const uint64_t file_bytes = (uint64_t) size.QuadPart;
        for (const Span& s : spans)
            if (s.bytes == 0 || s.offset > file_bytes || (uint64_t) s.bytes > file_bytes - s.offset) {
                ::CloseHandle(file);
                return false;
            }
        HANDLE mapping = ::CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping == nullptr) { ::CloseHandle(file); return false; }
        void* view = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        if (view == nullptr) { ::CloseHandle(mapping); ::CloseHandle(file); return false; }
        HMODULE k32 = ::GetModuleHandleW(L"kernel32.dll");
        prefetch_fn_ = k32 != nullptr ? reinterpret_cast<PrefetchFn>(reinterpret_cast<void*>(
                                            ::GetProcAddress(k32, "PrefetchVirtualMemory")))
                                      : nullptr;
        if (prefetch_fn_ == nullptr) {
            ::UnmapViewOfFile(view);
            ::CloseHandle(mapping);
            ::CloseHandle(file);
            return false;
        }
        file_ = file;
        mapping_ = mapping;
        view_ = view;
        std::stable_sort(spans.begin(), spans.end(),
                         [](const Span& a, const Span& b) { return a.offset < b.offset; });
        spans_ = std::move(spans);
        batch_ = batch_spans;
        stop_flag_.store(false);
        max_prefetched_offset_.store(0);
        spans_prefetched_.store(0);
        try {
            thread_ = std::thread([this]() { run(); });
        } catch (...) {
            release();
            spans_.clear();
            return false;
        }
        started_ = true;
        return true;
#else
        (void) batch_spans;
        (void) spans;
        return false;
#endif
    }

    /// The thread yields from its next batch on while the depth is above zero.  Nestable; cheap when not started.
    void pause() { pause_depth_.fetch_add(1, std::memory_order_acq_rel); }
    void resume() {
        int cur = pause_depth_.load(std::memory_order_acquire);
        while (cur > 0 && !pause_depth_.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) {}
        if (cur <= 1) {
            { std::lock_guard<std::mutex> lk(mu_); }   // no wake-up lost between the thread's check and its wait
            cv_.notify_all();
        }
    }

    /// The NVMe is exclusively the caller's for the scope (a dense load).
    struct ScopedPause {
        explicit ScopedPause(StartupPrefetcher& p) : p_(p) { p_.pause(); }
        ScopedPause(const ScopedPause&) = delete;
        ScopedPause& operator=(const ScopedPause&) = delete;
        ~ScopedPause() { p_.resume(); }
    private:
        StartupPrefetcher& p_;
    };

    /// Stops and joins the prefetch worker ONLY (sub-ms; keeps mapping alive so UnmapViewOfFile TLB shootdown
    /// does not stall xcache_prefill).  Safe to call multiple times.
    void stop_thread() {
        stop_flag_.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(mu_); }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        started_ = false;
    }

    /// Unmaps the file asynchronously on a joined helper thread (call after startup READY to keep TLB shootdown
    /// off the critical path).  Falls back to synchronous release() if thread spawn fails.
    void release_async() {
        stop_thread();
        if (release_thread_.joinable()) release_thread_.join();
#ifdef _WIN32
        void* v = view_;
        HANDLE m = mapping_;
        HANDLE f = file_;
        view_ = nullptr;
        mapping_ = nullptr;
        file_ = INVALID_HANDLE_VALUE;
        if (v == nullptr && m == nullptr && f == INVALID_HANDLE_VALUE) return;
        try {
            release_thread_ = std::thread([v, m, f]() {
                if (v != nullptr) ::UnmapViewOfFile(v);
                if (m != nullptr) ::CloseHandle(m);
                if (f != INVALID_HANDLE_VALUE) ::CloseHandle(f);
            });
        } catch (...) {
            if (v != nullptr) ::UnmapViewOfFile(v);
            if (m != nullptr) ::CloseHandle(m);
            if (f != INVALID_HANDLE_VALUE) ::CloseHandle(f);
        }
#endif
    }

    /// Ends the thread (after the call it is in), unmaps the file.  Safe to call again, and from the destructor.
    void stop() {
        stop_thread();
        if (release_thread_.joinable()) release_thread_.join();
        release();
    }

    bool started() const { return started_; }
    /// The end offset (offset + bytes) of the highest span handed to the OS so far (spans go in ascending order).
    uint64_t max_prefetched_offset() const { return max_prefetched_offset_.load(std::memory_order_acquire); }
    size_t spans_prefetched() const { return spans_prefetched_.load(std::memory_order_acquire); }
    size_t spans_total() const { return spans_.size(); }

private:
#ifdef _WIN32
    struct RangeEntry { PVOID VirtualAddress; SIZE_T NumberOfBytes; };   // WIN32_MEMORY_RANGE_ENTRY
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, RangeEntry*, ULONG);

    static bool utf8_to_wide(const std::string& s, std::wstring& out) {
        out.clear();
        if (s.empty() || s.size() > (size_t) 0x7fffffff) return false;
        const int n = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
        if (n <= 0) return false;
        out.resize((size_t) n);
        return ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), &out[0], n) == n;
    }

    void run() {
        try {
            std::vector<RangeEntry> entries;
            entries.reserve(std::min(batch_, spans_.size()));
            size_t i = 0;
            while (i < spans_.size() && !stop_flag_.load(std::memory_order_acquire)) {
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [this] {
                        return stop_flag_.load(std::memory_order_acquire) ||
                               pause_depth_.load(std::memory_order_acquire) <= 0;
                    });
                }
                if (stop_flag_.load(std::memory_order_acquire)) break;
                const size_t n = std::min(batch_, spans_.size() - i);
                entries.clear();
                uint64_t batch_end = 0;
                for (size_t j = 0; j < n; ++j) {
                    const Span& s = spans_[i + j];
                    entries.push_back({static_cast<uint8_t*>(view_) + s.offset, (SIZE_T) s.bytes});
                    batch_end = std::max<uint64_t>(batch_end, s.offset + (uint64_t) s.bytes);
                }
                // a hint: a failure (not supported, out of resources) ends the thread, the loader reads what is missing
                if (!prefetch_fn_(::GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) break;
                max_prefetched_offset_.store(std::max(max_prefetched_offset_.load(std::memory_order_relaxed), batch_end),
                                             std::memory_order_release);
                spans_prefetched_.fetch_add(n, std::memory_order_acq_rel);
                i += n;
            }
        } catch (...) {
            // background hint thread must never terminate the process
        }
    }

    void release() {
        if (view_ != nullptr) { ::UnmapViewOfFile(view_); view_ = nullptr; }
        if (mapping_ != nullptr) { ::CloseHandle(mapping_); mapping_ = nullptr; }
        if (file_ != INVALID_HANDLE_VALUE) { ::CloseHandle(file_); file_ = INVALID_HANDLE_VALUE; }
    }

    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
    void* view_ = nullptr;
    PrefetchFn prefetch_fn_ = nullptr;
#else
    void release() {}
#endif

    std::vector<Span> spans_;
    size_t batch_ = 64;
    std::thread thread_;
    std::thread release_thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<int> pause_depth_{0};
    std::atomic<bool> stop_flag_{false};
    std::atomic<uint64_t> max_prefetched_offset_{0};
    std::atomic<size_t> spans_prefetched_{0};
    bool started_ = false;
};

}  // namespace archi_own::startup_prefetch_b70
