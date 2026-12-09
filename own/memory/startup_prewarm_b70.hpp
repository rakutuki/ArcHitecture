// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/startup_prewarm_b70.hpp - ArcHitecture M7-8 (Track A3): two startup helpers that put otherwise idle wall
// time to work.  Header only, C++20, host code only: NO strata/ or sycl/ include and no GPU call - the workers do plain
// file reads (Windows: synchronous handles + positional OVERLAPPED ReadFile, one handle per worker and file; elsewhere
// std::ifstream), so they cannot take the runtime's lock or touch the Level Zero context.
//
// FilePrewarmer     - reads a few pack files (dense.bin, the MTP files) into the OS cache during gpu_init (~0.7-0.9 s of
//                     CPU / driver work with an idle NVMe).  Per-worker 2 MiB scratch (heap, freed on worker exit); the data
//                     is discarded, only the cache pages matter.  stop() ends it at once.  ARCHI_OWN_STARTUP_PREWARM=0 off,
//                     ARCHI_OWN_PREWARM_WORKERS (1..16, default 8).
// XcacheEarlyPreloader
//                   - during the expert cache's device allocation (xcache_alloc ~0.4 s) reads the FIRST pairs of the profile
//                     fill straight into the leading slots of the borrowed staging slab, in exactly the layout
//                     expert_cache_loader_b70's CachedReadFile path uses (file_offset order, stride = align_up(max_blob, 64),
//                     stage base = slab aligned to 64), and pre-reads the rest into scratch so the OS cache is warm.
//                     stop() joins the workers and reports the largest contiguous prefix P of slots that are complete;
//                     the loader (LoaderConfig::preloaded_*) then starts its workers at chunk P.
//                     ARCHI_OWN_XCACHE_PRELOAD=0 off; ARCHI_OWN_XCACHE_PRELOAD_PHASE2=1 enables opt-in phase-2 scratch warm (default off).
//
// Thread safety: start / stop / the getters are for ONE owning thread.  The destructor calls stop(), so declare an instance
// AFTER the object that owns the slab (reverse destruction joins the workers before the slab is freed).
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI
#endif
#include <windows.h>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#ifdef ERROR
#undef ERROR
#endif
#endif

namespace archi_own::startup_prewarm_b70 {

// ---- env switches --------------------------------------------------------------------------------------------------

/// ARCHI_OWN_STARTUP_PREWARM: opt-in ("1" = on, default off).
/// Measured in P7-8 4-arm E2E (own-serve-m3 sync Vision): prewarming 2.25 GiB during gpu_init contends with
/// concurrent strata-vision.exe startup, pushing vision load from 1.6s to 3.3-4.8s and stalling xcache_prefill by +470ms.
inline bool prewarm_enabled() {
    const char* v = archi::env::get("ARCHI_OWN_STARTUP_PREWARM");
    return v != nullptr && v[0] == '1';
}
/// ARCHI_OWN_PREWARM_WORKERS: 1..16, default 8.
inline int prewarm_workers() {
    const char* v = archi::env::get("ARCHI_OWN_PREWARM_WORKERS");
    if (v == nullptr || *v == 0) return 8;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || n < 1) return 8;
    return (int) std::min<long long>(n, 16);
}
/// ARCHI_OWN_XCACHE_PRELOAD: opt-in ("1" = on, default off).
/// Measured in P7-8 4-arm E2E & sweep: overlapping 48-slot (0.42%) preload with sycl::malloc_device adds +25ms to
/// xcache_alloc (~7ms prefill gain), net +18-22ms slower than pure CachedReadFile.
inline bool xcache_preload_enabled() {
    const char* v = archi::env::get("ARCHI_OWN_XCACHE_PRELOAD");
    return v != nullptr && v[0] == '1';
}
/// ARCHI_OWN_XCACHE_PRELOAD_PHASE2: opt-in ("1" = on, default off).
/// Measured on Arc Pro B70 / WDDM (P7-8 sweep): reading 10+ GiB into scratch concurrently with sycl::malloc_device
/// stalls xcache_alloc by +150-170 ms, whereas Phase 1 alone (48 slots ~96 MiB into the borrowed slab) has 0 overhead.
inline bool xcache_preload_phase2_enabled() {
    const char* v = archi::env::get("ARCHI_OWN_XCACHE_PRELOAD_PHASE2");
    return v != nullptr && v[0] == '1';
}

namespace detail {

/// UTF-8 -> a filesystem path (Windows: through UTF-16, so non-ASCII pack paths work; no deprecated u8path).
inline std::filesystem::path to_path(const std::string& utf8) {
#ifdef _WIN32
    if (utf8.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int) utf8.size(), nullptr, 0);
    if (n <= 0) return std::filesystem::path(utf8);
    std::wstring w((size_t) n, L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int) utf8.size(), w.data(), n);
    return std::filesystem::path(w);
#else
    return std::filesystem::path(utf8);
#endif
}

/// One worker's handle on one file; the handle is the worker's own (a synchronous Windows handle is never shared).
class FileReader {
public:
    FileReader() = default;
    FileReader(const FileReader&) = delete;
    FileReader& operator=(const FileReader&) = delete;
    ~FileReader() { close(); }

    bool open(const std::string& path) {
        close();
#ifdef _WIN32
        if (path.empty()) return false;
        const int n = ::MultiByteToWideChar(CP_UTF8, 0, path.data(), (int) path.size(), nullptr, 0);
        if (n <= 0) return false;
        std::wstring w((size_t) n, L'\0');
        if (::MultiByteToWideChar(CP_UTF8, 0, path.data(), (int) path.size(), w.data(), n) != n) return false;
        h_ = ::CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        return h_ != INVALID_HANDLE_VALUE;
#else
        f_.open(to_path(path), std::ios::binary);
        return f_.is_open();
#endif
    }
    void close() {
#ifdef _WIN32
        if (h_ != INVALID_HANDLE_VALUE) ::CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
#else
        if (f_.is_open()) f_.close();
#endif
    }
    /// Exactly `bytes` bytes at `offset` into `dst`; false on any short read or error.
    bool read_at(uint64_t offset, size_t bytes, uint8_t* dst) {
#ifdef _WIN32
        size_t done = 0;
        while (done < bytes) {
            OVERLAPPED ov{};
            const uint64_t pos = offset + (uint64_t) done;
            ov.Offset = (DWORD) (pos & 0xFFFFFFFFull);
            ov.OffsetHigh = (DWORD) (pos >> 32);
            const DWORD want = (DWORD) std::min<size_t>(bytes - done, (size_t) 32 << 20);
            DWORD got = 0;
            if (!::ReadFile(h_, dst + done, want, &got, &ov) || got == 0) return false;
            done += got;
        }
        return true;
#else
        f_.clear();
        f_.seekg((std::streamoff) offset);
        if (!f_) return false;
        f_.read(reinterpret_cast<char*>(dst), (std::streamsize) bytes);
        return (size_t) f_.gcount() == bytes;
#endif
    }

private:
#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    std::ifstream f_;
#endif
};

}  // namespace detail

// ---- FilePrewarmer -------------------------------------------------------------------------------------------------

struct PrewarmRange {
    std::string path;       ///< UTF-8
    uint64_t offset = 0;
    uint64_t bytes = 0;     ///< 0 = from `offset` to the end of the file
};

class FilePrewarmer {
public:
    static constexpr size_t kChunk = (size_t) 2 << 20;

    FilePrewarmer() = default;
    FilePrewarmer(const FilePrewarmer&) = delete;
    FilePrewarmer& operator=(const FilePrewarmer&) = delete;
    ~FilePrewarmer() { stop(); }

    /// Starts the workers.  False (nothing started) when disabled by env, when no range names a readable file, or when no
    /// thread could be created.  A range whose file is missing is skipped silently: the real load reports it.
    bool start(const std::vector<PrewarmRange>& ranges, int workers = 0) {
        stop();
        if (!prewarm_enabled()) return false;
        files_.clear();
        chunks_.clear();
        for (const PrewarmRange& r : ranges) {
            if (r.path.empty()) continue;
            std::error_code ec;
            const uint64_t size = (uint64_t) std::filesystem::file_size(detail::to_path(r.path), ec);
            if (ec || r.offset >= size) continue;
            uint64_t len = r.bytes == 0 ? size - r.offset : std::min<uint64_t>(r.bytes, size - r.offset);
            if (len == 0) continue;
            const uint32_t fi = (uint32_t) files_.size();
            files_.push_back(r.path);
            for (uint64_t at = 0; at < len; at += kChunk)
                chunks_.push_back({fi, r.offset + at, (size_t) std::min<uint64_t>(kChunk, len - at)});
        }
        if (chunks_.empty()) return false;
        const int W = std::clamp(workers > 0 ? workers : prewarm_workers(), 1, 16);
        stop_.store(false, std::memory_order_relaxed);
        next_.store(0, std::memory_order_relaxed);
        bytes_.store(0, std::memory_order_relaxed);
        t0_ = std::chrono::steady_clock::now();
        elapsed_ms_ = 0.0;
        try {
            const size_t nw = std::min<size_t>((size_t) W, chunks_.size());
            for (size_t w = 0; w < nw; ++w) threads_.emplace_back([this] { run(); });
        } catch (...) {
            // fewer workers than asked for still make progress
        }
        if (threads_.empty()) return false;
        started_ = true;
        return true;
    }

    /// Ends the workers at once (each finishes the 2 MiB read it is in) and joins them.  Idempotent.
    void stop() {
        stop_.store(true, std::memory_order_release);
        for (std::thread& t : threads_)
            if (t.joinable()) t.join();
        threads_.clear();
        if (started_) {
            elapsed_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count();
            started_ = false;
        }
    }

    bool running() const { return started_; }
    uint64_t bytes_warmed() const { return bytes_.load(std::memory_order_acquire); }
    double elapsed_ms() const { return elapsed_ms_; }
    size_t chunks_total() const { return chunks_.size(); }

private:
    struct Chunk {
        uint32_t file;
        uint64_t offset;
        size_t bytes;
    };
    void run() {
        try {
            std::unique_ptr<uint8_t[]> scratch(new uint8_t[kChunk]);   // per worker, freed on exit
            std::vector<detail::FileReader> readers(files_.size());
            std::vector<char> tried(files_.size(), 0), ok(files_.size(), 0);
            for (;;) {
                if (stop_.load(std::memory_order_acquire)) return;
                const size_t k = next_.fetch_add(1, std::memory_order_relaxed);
                if (k >= chunks_.size()) return;
                const Chunk& c = chunks_[k];
                if (!tried[c.file]) {
                    tried[c.file] = 1;
                    ok[c.file] = readers[c.file].open(files_[c.file]) ? 1 : 0;
                }
                if (!ok[c.file]) continue;
                if (readers[c.file].read_at(c.offset, c.bytes, scratch.get()))
                    bytes_.fetch_add(c.bytes, std::memory_order_release);
            }
        } catch (...) {
            // a hint only
        }
    }

    std::vector<std::string> files_;
    std::vector<Chunk> chunks_;
    std::vector<std::thread> threads_;
    std::atomic<bool> stop_{true};
    std::atomic<size_t> next_{0};
    std::atomic<uint64_t> bytes_{0};
    std::chrono::steady_clock::time_point t0_{};
    double elapsed_ms_ = 0.0;
    bool started_ = false;
};

// ---- XcacheEarlyPreloader -----------------------------------------------------------------------------------------

struct PreloadSpan {
    uint64_t file_offset = 0;
    size_t bytes = 0;
};

/// FNV-1a over (file_offset, bytes) of the first `n` entries of `order` (indices into `spans`).  The SAME function is in
/// expert_cache_loader_b70.hpp (detail::order_fingerprint) - the loader only trusts preloaded slots whose fingerprint it
/// can recompute from its own items.
inline uint64_t span_fingerprint(const std::vector<PreloadSpan>& spans, const std::vector<size_t>& order, size_t n) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xFFu;
            h *= 1099511628211ull;
        }
    };
    for (size_t i = 0; i < n && i < order.size(); ++i) {
        mix(spans[order[i]].file_offset);
        mix((uint64_t) spans[order[i]].bytes);
    }
    return h;
}

/// What stop() hands to the loader (LoaderConfig::preloaded_*).  prefix == 0: nothing to reuse.
struct PreloadResult {
    size_t prefix = 0;            ///< leading slots [0, prefix) hold order[0 .. prefix-1], complete
    size_t stride = 0;
    size_t total_items = 0;
    const uint8_t* stage_base = nullptr;
    uint64_t fingerprint = 0;     ///< span_fingerprint over the first `prefix` entries of the file_offset order
};

class XcacheEarlyPreloader {
public:
    XcacheEarlyPreloader() = default;
    XcacheEarlyPreloader(const XcacheEarlyPreloader&) = delete;
    XcacheEarlyPreloader& operator=(const XcacheEarlyPreloader&) = delete;
    ~XcacheEarlyPreloader() { stop(); }

    /// `spans` in the caller's (profile) order; the preloader sorts them by file offset (stable) exactly as the loader does.
    /// `slab` / `slab_bytes`: the borrowed pinned slab (host memory the workers fill; never freed here).  `max_slots`: the
    /// loader's stage_slots (48).  False (nothing started) when disabled, nothing fits, or no thread could be created.
    bool start(const std::string& path, std::vector<PreloadSpan> spans, uint8_t* slab, size_t slab_bytes,
               size_t max_slots = 48, int workers = 16) {
        stop();
        result_ = PreloadResult{};
        if (!xcache_preload_enabled() || path.empty() || spans.empty() || slab == nullptr) return false;
        spans_ = std::move(spans);
        order_.resize(spans_.size());
        std::iota(order_.begin(), order_.end(), size_t{0});
        std::stable_sort(order_.begin(), order_.end(),
                         [&](size_t a, size_t b) { return spans_[a].file_offset < spans_[b].file_offset; });
        size_t max_blob = 64;
        for (const PreloadSpan& s : spans_) max_blob = std::max(max_blob, s.bytes);
        stride_ = (max_blob + 63) & ~size_t{63};
        max_blob_ = max_blob;
        stage_base_ = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(slab) + 63) & ~(uintptr_t) 63);
        const size_t head_pad = (size_t) (stage_base_ - slab);
        if (slab_bytes < head_pad + 64 + stride_) return false;
        size_t S = std::min(max_slots, (slab_bytes - 64) / stride_);   // the loader needs S * stride + 64 <= slab_bytes
        if (S < 1) return false;
        K_ = std::min(S, spans_.size());
        phase2_ = xcache_preload_phase2_enabled();
        path_ = path;
        done_.reset(new std::atomic<uint8_t>[K_]);
        for (size_t k = 0; k < K_; ++k) done_[k].store(0, std::memory_order_relaxed);
        stop_.store(false, std::memory_order_relaxed);
        error_.store(false, std::memory_order_relaxed);
        next_.store(0, std::memory_order_relaxed);
        const size_t N = spans_.size();
        const size_t W = std::min<size_t>((size_t) std::clamp(workers, 1, 16), N);
        try {
            for (size_t w = 0; w < W; ++w) threads_.emplace_back([this] { run(); });
        } catch (...) {
        }
        if (threads_.empty()) return false;
        started_ = true;
        return true;
    }

    /// Joins the workers (each finishes the item it is in) and computes the contiguous completed prefix.  Idempotent.
    void stop() {
        stop_.store(true, std::memory_order_release);
        for (std::thread& t : threads_)
            if (t.joinable()) t.join();
        threads_.clear();
        if (started_) {
            started_ = false;
            size_t P = 0;   // a failed read only leaves its own slot undone: the prefix stops there
            while (P < K_ && done_[P].load(std::memory_order_acquire) != 0) ++P;
            result_.prefix = P;
            result_.stride = stride_;
            result_.total_items = spans_.size();
            result_.stage_base = stage_base_;
            result_.fingerprint = P > 0 ? span_fingerprint(spans_, order_, P) : 0;
        }
    }

    bool running() const { return started_; }
    /// Valid after stop().
    const PreloadResult& result() const { return result_; }
    size_t prefix_count() const { return result_.prefix; }
    size_t slots_planned() const { return K_; }
    uint64_t scratch_bytes_read() const { return scratch_bytes_.load(std::memory_order_acquire); }

private:
    void run() {
        try {
            detail::FileReader file;
            if (!file.open(path_)) {
                error_.store(true, std::memory_order_release);
                return;
            }
            std::unique_ptr<uint8_t[]> scratch;   // phase 2 only
            const size_t N = spans_.size();
            for (;;) {
                if (stop_.load(std::memory_order_acquire)) return;
                const size_t k = next_.fetch_add(1, std::memory_order_relaxed);
                if (k >= N) return;
                const PreloadSpan& sp = spans_[order_[k]];
                if (k < K_) {
                    if (!file.read_at(sp.file_offset, sp.bytes, stage_base_ + k * stride_)) {
                        error_.store(true, std::memory_order_release);
                        return;
                    }
                    done_[k].store(1, std::memory_order_release);
                } else {
                    if (!phase2_) return;
                    if (!scratch) scratch.reset(new uint8_t[max_blob_]);
                    if (file.read_at(sp.file_offset, sp.bytes, scratch.get()))
                        scratch_bytes_.fetch_add(sp.bytes, std::memory_order_relaxed);
                }
            }
        } catch (...) {
            error_.store(true, std::memory_order_release);
        }
    }

    std::string path_;
    std::vector<PreloadSpan> spans_;
    std::vector<size_t> order_;
    std::vector<std::thread> threads_;
    std::unique_ptr<std::atomic<uint8_t>[]> done_;
    uint8_t* stage_base_ = nullptr;
    size_t stride_ = 0;
    size_t max_blob_ = 0;
    size_t K_ = 0;
    bool phase2_ = false;
    std::atomic<bool> stop_{true};
    std::atomic<bool> error_{false};
    std::atomic<size_t> next_{0};
    std::atomic<uint64_t> scratch_bytes_{0};
    bool started_ = false;
    PreloadResult result_{};
};

}  // namespace archi_own::startup_prewarm_b70
