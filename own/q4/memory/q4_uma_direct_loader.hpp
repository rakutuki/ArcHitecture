// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/memory/q4_uma_direct_loader.hpp - Wave 6 Stage S1: Direct I/O (FILE_FLAG_NO_BUFFERING) 1x loader
// straight into a 4 KiB-aligned USM host slab (zero OS page-cache copy, zero H2D DMA copy) plus a thread-safe
// DirectColdReader for unbuffered cold expert reads without WorkingSet/Standby bloat.
// Pure MIT, header-only, zero SYCL or engine dependency.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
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

namespace archi_own::q4_uma_io {

inline constexpr size_t kMinSectorAlign = 4096;

struct DirectSlabItem {
    uint64_t file_offset = 0;   ///< byte offset in experts.bin
    size_t bytes = 0;           ///< exact payload length
    uint8_t* dst_ptr = nullptr; ///< destination inside host-accessible USM slab
};

struct DirectSlabStats {
    size_t items_loaded = 0;
    uint64_t bytes_loaded = 0;
    size_t direct_zero_copy_items = 0;   ///< items read straight into dst_ptr without bounce copy
    size_t bounce_items = 0;             ///< items requiring sector-aligned bounce buffer
    size_t sector_bytes = kMinSectorAlign;
    int workers = 0;
    double elapsed_s = 0.0;
};

namespace detail {

inline size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }
inline uint64_t align_down_u64(uint64_t v, uint64_t a) { return v & ~(a - 1); }
inline bool is_aligned_ptr(const void* p, size_t a) { return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0; }

#ifdef _WIN32
inline std::wstring widen_utf8(const std::string& utf8) {
    if (utf8.empty() || utf8.size() > (size_t) 0x7fffffff) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), (int) utf8.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t) n, L'\0');
    if (::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), (int) utf8.size(), w.data(), n) != n)
        return {};
    return w;
}

inline HANDLE open_direct_handle(const std::wstring& wpath, bool random_access = false) {
    const DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING |
                        (random_access ? FILE_FLAG_RANDOM_ACCESS : FILE_FLAG_SEQUENTIAL_SCAN);
    HANDLE h = ::CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, flags, nullptr);
    return h == INVALID_HANDLE_VALUE ? nullptr : h;
}

struct ScopedHandle {
    HANDLE h = nullptr;
    ScopedHandle() = default;
    explicit ScopedHandle(HANDLE x) : h(x) {}
    ScopedHandle(const ScopedHandle&) = delete;
    ScopedHandle& operator=(const ScopedHandle&) = delete;
    ~ScopedHandle() {
        if (h != nullptr) ::CloseHandle(h);
    }
};

inline size_t query_sector_bytes(HANDLE h) {
    size_t sector = kMinSectorAlign;
#  if defined(_WIN32_WINNT) && (_WIN32_WINNT >= 0x0602)
    FILE_STORAGE_INFO si{};
    if (::GetFileInformationByHandleEx(h, FileStorageInfo, &si, sizeof(si)) && si.LogicalBytesPerSector > sector) {
        const size_t ls = (size_t) si.LogicalBytesPerSector;
        if ((ls & (ls - 1)) == 0) sector = ls;
    }
#  else
    (void) h;
#  endif
    return sector;
}

inline bool read_unbuffered_span(HANDLE h, uint64_t aligned_off, size_t aligned_len, size_t need_bytes, uint8_t* dst) {
    LARGE_INTEGER pos;
    pos.QuadPart = (LONGLONG) aligned_off;
    if (!::SetFilePointerEx(h, pos, nullptr, FILE_BEGIN)) return false;
    constexpr size_t kChunk = (size_t) 32 << 20;
    size_t done = 0;
    while (done < aligned_len) {
        const DWORD want = (DWORD) std::min<size_t>(aligned_len - done, kChunk);
        DWORD got = 0;
        if (!::ReadFile(h, dst + done, want, &got, nullptr)) return false;
        if (got == 0) return done >= need_bytes;
        done += (size_t) got;
        if (got < want) break;   // EOF short read on final sector
    }
    return done >= need_bytes;
}

struct AlignedBounceBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    AlignedBounceBuf() = default;
    AlignedBounceBuf(const AlignedBounceBuf&) = delete;
    AlignedBounceBuf& operator=(const AlignedBounceBuf&) = delete;
    ~AlignedBounceBuf() {
        if (ptr != nullptr) ::VirtualFree(ptr, 0, MEM_RELEASE);
    }
    bool ensure(size_t bytes) {
        if (bytes <= cap) return true;
        if (ptr != nullptr) { ::VirtualFree(ptr, 0, MEM_RELEASE); ptr = nullptr; cap = 0; }
        const size_t alloc_b = align_up(bytes, 65536);
        void* p = ::VirtualAlloc(nullptr, alloc_b, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (p == nullptr) return false;
        ptr = static_cast<uint8_t*>(p);
        cap = alloc_b;
        return true;
    }
};
#endif

}  // namespace detail

/// Load `items` from `file_path` directly into host-accessible destinations (e.g. `sycl::aligned_alloc_host(4096)`
/// USM slab) using `FILE_FLAG_NO_BUFFERING` (zero OS page-cache copy, zero H2D DMA).
///
/// Items whose `file_offset`, `dst_ptr`, and `bytes` are all sector-aligned are read straight into `dst_ptr` (true
/// 0-copy); non-aligned offsets/tails transparently use a per-worker VirtualAlloc bounce buffer so every byte matches
/// bit-for-bit regardless of blob alignment or non-4KiB EOF.
inline bool load_direct_to_host_slab(const std::string& file_path, const std::vector<DirectSlabItem>& items,
                                     int workers, DirectSlabStats& stats, std::string& err) {
    stats = DirectSlabStats{};
    if (items.empty()) return true;
#ifndef _WIN32
    (void) file_path; (void) workers;
    err = "q4_uma_io: direct slab loader requires Windows FILE_FLAG_NO_BUFFERING";
    return false;
#else
    const auto t0 = std::chrono::steady_clock::now();
    const std::wstring wpath = detail::widen_utf8(file_path);
    if (wpath.empty()) { err = "q4_uma_io: invalid UTF-8 file path"; return false; }

    detail::ScopedHandle probe(detail::open_direct_handle(wpath, false));
    if (probe.h == nullptr) {
        err = "q4_uma_io: CreateFileW(NO_BUFFERING) failed for " + file_path;
        return false;
    }
    LARGE_INTEGER fsz{};
    if (!::GetFileSizeEx(probe.h, &fsz) || fsz.QuadPart <= 0) {
        err = "q4_uma_io: cannot query file size for " + file_path;
        return false;
    }
    const uint64_t file_size = (uint64_t) fsz.QuadPart;
    const size_t sector = detail::query_sector_bytes(probe.h);
    stats.sector_bytes = sector;

    size_t max_blob = 0;
    for (const DirectSlabItem& it : items) {
        if (it.bytes == 0) continue;
        if (it.dst_ptr == nullptr) { err = "q4_uma_io: null dst_ptr"; return false; }
        if (it.file_offset > file_size || it.bytes > file_size - it.file_offset) {
            err = "q4_uma_io: item span exceeds file size";
            return false;
        }
        max_blob = std::max(max_blob, it.bytes);
    }

    // Read in ascending file-offset order for optimal sequential NVMe throughput.
    std::vector<size_t> order(items.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return items[a].file_offset < items[b].file_offset; });

    const int W = std::clamp(workers > 0 ? workers : 4, 1, 8);
    const int eff_w = (int) std::min<size_t>((size_t) W, items.size());
    stats.workers = eff_w;

    std::atomic<size_t> next_idx{0};
    std::atomic<bool> failed{false};
    std::atomic<size_t> zc_cnt{0};
    std::atomic<size_t> bn_cnt{0};
    std::mutex err_mu;
    std::string first_err;

    auto set_err = [&](const std::string& msg) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (first_err.empty()) first_err = msg;
        failed.store(true, std::memory_order_release);
    };

    auto worker_fn = [&]() {
        detail::ScopedHandle fh(detail::open_direct_handle(wpath, false));
        if (fh.h == nullptr) { set_err("q4_uma_io: worker open failed"); return; }
        detail::AlignedBounceBuf bounce;
        const size_t n = order.size();
        for (;;) {
            if (failed.load(std::memory_order_acquire)) break;
            const size_t k = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (k >= n) break;
            const DirectSlabItem& it = items[order[k]];
            if (it.bytes == 0) continue;

            const bool off_al = (it.file_offset & (uint64_t) (sector - 1)) == 0;
            const bool len_al = (it.bytes & (sector - 1)) == 0;
            const bool dst_al = detail::is_aligned_ptr(it.dst_ptr, sector);

            if (off_al && len_al && dst_al) {
                // Fast zero-copy direct read straight into dst_ptr (e.g. usm_host)
                if (detail::read_unbuffered_span(fh.h, it.file_offset, it.bytes, it.bytes, it.dst_ptr)) {
                    zc_cnt.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                // Fallback to bounce if ReadFile rejects a specific buffer type (e.g. non-directable memory)
            }

            const uint64_t a_off = detail::align_down_u64(it.file_offset, (uint64_t) sector);
            const size_t head = (size_t) (it.file_offset - a_off);
            const size_t need = head + it.bytes;
            const size_t a_len = detail::align_up(need, sector);
            if (!bounce.ensure(a_len)) {
                set_err("q4_uma_io: bounce VirtualAlloc failed");
                return;
            }
            if (!detail::read_unbuffered_span(fh.h, a_off, a_len, need, bounce.ptr)) {
                set_err("q4_uma_io: unbuffered ReadFile failed at offset " + std::to_string(it.file_offset));
                return;
            }
            std::memcpy(it.dst_ptr, bounce.ptr + head, it.bytes);
            bn_cnt.fetch_add(1, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> threads;
    threads.reserve((size_t) eff_w);
    for (int w = 0; w < eff_w; ++w) threads.emplace_back(worker_fn);
    for (auto& t : threads)
        if (t.joinable()) t.join();

    if (failed.load(std::memory_order_acquire)) {
        err = first_err.empty() ? "q4_uma_io: direct load failed" : first_err;
        return false;
    }

    stats.items_loaded = items.size();
    for (const DirectSlabItem& it : items) stats.bytes_loaded += (uint64_t) it.bytes;
    stats.direct_zero_copy_items = zc_cnt.load(std::memory_order_relaxed);
    stats.bounce_items = bn_cnt.load(std::memory_order_relaxed);
    stats.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
#endif
}

/// Thread-safe unbuffered single-blob reader for cold expert fetches on UMA (avoids OS file-cache / WS bloat).
class DirectColdReader {
public:
    DirectColdReader() = default;
    DirectColdReader(const DirectColdReader&) = delete;
    DirectColdReader& operator=(const DirectColdReader&) = delete;
    ~DirectColdReader() { close(); }

    bool open(const std::string& file_path, std::string& err) {
        close();
#ifndef _WIN32
        (void) file_path;
        err = "DirectColdReader requires Windows";
        return false;
#else
        const std::wstring wpath = detail::widen_utf8(file_path);
        if (wpath.empty()) { err = "DirectColdReader: invalid UTF-8 path"; return false; }
        HANDLE h = detail::open_direct_handle(wpath, true);
        if (h == nullptr) { err = "DirectColdReader: CreateFileW(NO_BUFFERING) failed"; return false; }
        LARGE_INTEGER fsz{};
        if (!::GetFileSizeEx(h, &fsz) || fsz.QuadPart <= 0) {
            ::CloseHandle(h);
            err = "DirectColdReader: GetFileSizeEx failed";
            return false;
        }
        // Optional overlapped handle for zero-thread NVMe queue-depth parallelism on multi-miss layers.
        HANDLE ho = ::CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
                                  nullptr);
        if (ho == INVALID_HANDLE_VALUE) ho = nullptr;
        h_ = h;
        h_ov_ = ho;
        file_size_ = (uint64_t) fsz.QuadPart;
        sector_ = detail::query_sector_bytes(h);
        return true;
#endif
    }

    void close() {
#ifdef _WIN32
        if (h_ov_ != nullptr) {
            ::CloseHandle(h_ov_);
            h_ov_ = nullptr;
        }
        for (HANDLE ev : ov_events_) {
            if (ev != nullptr) ::CloseHandle(ev);
        }
        ov_events_.clear();
        if (h_ != nullptr) {
            ::CloseHandle(h_);
            h_ = nullptr;
        }
#endif
        clear_l2_cache();
        file_size_ = 0;
        sector_ = kMinSectorAlign;
    }

    /// Enable an in-process bounded non-WDDM L2 LRU/Victim RAM cache (ordinary host RAM, invisible to WDDM GPU
    /// residency limits, strictly capped at `max_bytes` so WorkingSet and avail_phys remain flat forever).
    void enable_l2_cache(size_t max_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        l2_cap_bytes_ = max_bytes;
        l2_evict_to_cap_locked();
    }

    void clear_l2_cache() {
        std::lock_guard<std::mutex> lk(mu_);
        l2_map_.clear();
        l2_lru_.clear();
        l2_used_bytes_ = 0;
        l2_hits_ = 0;
        l2_misses_ = 0;
    }

    size_t l2_capacity_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return l2_cap_bytes_;
    }
    size_t l2_used_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return l2_used_bytes_;
    }
    uint64_t l2_hits() const {
        std::lock_guard<std::mutex> lk(mu_);
        return l2_hits_;
    }
    uint64_t l2_misses() const {
        std::lock_guard<std::mutex> lk(mu_);
        return l2_misses_;
    }

    /// Insert an evicted L1 GPU slab expert into L2 Victim cache (avoids NVMe round-trip if re-routed).
    void put_victim(uint64_t file_offset, size_t bytes, const uint8_t* src) const {
        if (bytes == 0 || src == nullptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (l2_cap_bytes_ == 0 || bytes > l2_cap_bytes_) return;
        l2_put_locked(file_offset, bytes, src);
    }

    /// Non-blocking L2 Victim cache insertion for the background async L1 hot-swap thread: skips immediately if the
    /// critical-path Verifier currently holds `mu_`, avoiding any lock contention during an active Verify window.
    bool try_put_victim(uint64_t file_offset, size_t bytes, const uint8_t* src) const {
        if (bytes == 0 || src == nullptr) return false;
        std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
        if (!lk.owns_lock()) return false;
        if (l2_cap_bytes_ == 0 || bytes > l2_cap_bytes_) return false;
        l2_put_locked(file_offset, bytes, src);
        return true;
    }

    /// Read an expert blob directly into a target `usm_host` L1 slot on the background async hot-swap thread:
    ///   1. Fast RAM-only L2 lookup (~15-20 us) under `mu_` (never holds `mu_` across disk I/O).
    ///   2. On L2 miss, lock-free thread-local `FILE_FLAG_NO_BUFFERING` NVMe read (`read_at_tls`, 0 OS page cache / 0 WS bloat).
    bool read_for_async_hotswap(const std::string& file_path, uint64_t file_offset, size_t bytes, uint8_t* dst) const {
        if (bytes == 0) return true;
        if (dst == nullptr || file_offset > file_size_ || bytes > file_size_ - file_offset) return false;
#ifndef _WIN32
        (void) file_path;
        return false;
#else
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (l2_cap_bytes_ > 0 && l2_get_locked(file_offset, bytes, dst)) {
                ++l2_hits_;
                return true;
            }
            if (l2_cap_bytes_ > 0) ++l2_misses_;
        }
        return read_at_tls(file_path, file_offset, bytes, dst);
#endif
    }

    bool is_open() const {
#ifdef _WIN32
        return h_ != nullptr;
#else
        return false;
#endif
    }

    size_t sector_bytes() const { return sector_; }
    uint64_t file_size() const { return file_size_; }

    /// Read `bytes` from `file_offset` into `dst` without polluting OS page cache.
    bool read_at(uint64_t file_offset, size_t bytes, uint8_t* dst) const {
        if (bytes == 0) return true;
        if (dst == nullptr || file_offset > file_size_ || bytes > file_size_ - file_offset) return false;
#ifndef _WIN32
        return false;
#else
        if (h_ == nullptr) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (l2_cap_bytes_ > 0 && l2_get_locked(file_offset, bytes, dst)) {
            ++l2_hits_;
            return true;
        }
        if (l2_cap_bytes_ > 0) ++l2_misses_;
        const uint64_t a_off = detail::align_down_u64(file_offset, (uint64_t) sector_);
        const size_t head = (size_t) (file_offset - a_off);
        const size_t need = head + bytes;
        const size_t a_len = detail::align_up(need, sector_);
        bool ok = false;
        if (head == 0 && a_len == bytes && detail::is_aligned_ptr(dst, sector_)) {
            ok = detail::read_unbuffered_span(h_, a_off, a_len, need, dst);
        }
        if (!ok) {
            if (!bounce_.ensure(a_len)) return false;
            if (!detail::read_unbuffered_span(h_, a_off, a_len, need, bounce_.ptr)) return false;
            std::memcpy(dst, bounce_.ptr + head, bytes);
        }
        if (l2_cap_bytes_ > 0 && bytes <= l2_cap_bytes_) {
            l2_put_locked(file_offset, bytes, dst);
        }
        return true;
#endif
    }

    /// Read `n` blobs in parallel via Windows OVERLAPPED NVMe queue depth (zero threads, zero OS page cache).
    /// Checks bounded in-process L2 LRU/Victim RAM cache first; only L2 misses touch NVMe.
    bool read_batch(const uint64_t* file_offsets, const size_t* bytes_arr, uint8_t* const* dsts, int n) const {
        if (n <= 0) return true;
        if (n == 1) return read_at(file_offsets[0], bytes_arr[0], dsts[0]);
#ifndef _WIN32
        return false;
#else
        if (h_ == nullptr) return false;
        if (h_ov_ == nullptr) {
            for (int i = 0; i < n; ++i)
                if (!read_at(file_offsets[i], bytes_arr[i], dsts[i])) return false;
            return true;
        }
        std::lock_guard<std::mutex> lk(mu_);
        // Validate every batch element BEFORE issuing any asynchronous OVERLAPPED ReadFile so no early
        // return can ever abandon in-flight kernel I/O pointing at stack-allocated OVERLAPPED structs.
        for (int i = 0; i < n; ++i) {
            if (bytes_arr[i] == 0) continue;
            if (dsts[i] == nullptr || file_offsets[i] > file_size_ || bytes_arr[i] > file_size_ - file_offsets[i]) {
                return false;
            }
        }
        constexpr int kMaxOv = 32;
        if (n > kMaxOv) {
            for (int i = 0; i < n; ++i) {
                if (bytes_arr[i] == 0) continue;
                if (l2_cap_bytes_ > 0 && l2_get_locked(file_offsets[i], bytes_arr[i], dsts[i])) {
                    ++l2_hits_;
                    continue;
                }
                if (l2_cap_bytes_ > 0) ++l2_misses_;
                const uint64_t a_off = detail::align_down_u64(file_offsets[i], (uint64_t) sector_);
                const size_t head = (size_t) (file_offsets[i] - a_off);
                const size_t need = head + bytes_arr[i];
                const size_t a_len = detail::align_up(need, sector_);
                bool ok = false;
                if (head == 0 && a_len == bytes_arr[i] && detail::is_aligned_ptr(dsts[i], sector_)) {
                    ok = detail::read_unbuffered_span(h_, a_off, a_len, need, dsts[i]);
                }
                if (!ok) {
                    if (!bounce_.ensure(a_len)) return false;
                    if (!detail::read_unbuffered_span(h_, a_off, a_len, need, bounce_.ptr)) return false;
                    std::memcpy(dsts[i], bounce_.ptr + head, bytes_arr[i]);
                }
                if (l2_cap_bytes_ > 0 && bytes_arr[i] <= l2_cap_bytes_) {
                    l2_put_locked(file_offsets[i], bytes_arr[i], dsts[i]);
                }
            }
            return true;
        }
        while ((int) ov_events_.size() < n) {
            HANDLE ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ev == nullptr) return false;
            ov_events_.push_back(ev);
        }
        OVERLAPPED ovs[kMaxOv]{};
        HANDLE wait_hs[kMaxOv]{};
        int wait_idx[kMaxOv]{};
        int n_wait = 0;
        int fallback_idx[kMaxOv]{};
        int n_fb = 0;
        int loaded_idx[kMaxOv]{};
        int n_loaded = 0;
        for (int i = 0; i < n; ++i) {
            if (bytes_arr[i] == 0) continue;
            if (l2_cap_bytes_ > 0 && l2_get_locked(file_offsets[i], bytes_arr[i], dsts[i])) {
                ++l2_hits_;
                continue;
            }
            if (l2_cap_bytes_ > 0) ++l2_misses_;
            loaded_idx[n_loaded++] = i;
            const bool aligned = ((file_offsets[i] & (uint64_t) (sector_ - 1)) == 0) &&
                                 ((bytes_arr[i] & (sector_ - 1)) == 0) &&
                                 detail::is_aligned_ptr(dsts[i], sector_) &&
                                 bytes_arr[i] <= (size_t) (32u << 20);
            if (!aligned) {
                fallback_idx[n_fb++] = i;
                continue;
            }
            ::ResetEvent(ov_events_[(size_t) i]);
            ovs[i].Offset = (DWORD) (file_offsets[i] & 0xFFFFFFFFull);
            ovs[i].OffsetHigh = (DWORD) (file_offsets[i] >> 32);
            ovs[i].hEvent = ov_events_[(size_t) i];
            DWORD got = 0;
            const BOOL ok = ::ReadFile(h_ov_, dsts[i], (DWORD) bytes_arr[i], &got, &ovs[i]);
            if (!ok) {
                const DWORD gle = ::GetLastError();
                if (gle == ERROR_IO_PENDING) {
                    wait_hs[n_wait] = ov_events_[(size_t) i];
                    wait_idx[n_wait] = i;
                    ++n_wait;
                } else {
                    fallback_idx[n_fb++] = i;
                }
            } else if ((size_t) got < bytes_arr[i]) {
                fallback_idx[n_fb++] = i;
            }
        }
        // Drain every in-flight OVERLAPPED request before leaving scope (cancel + synchronous drain on WAIT_FAILED).
        if (n_wait > 0) {
            const DWORD wr = ::WaitForMultipleObjects((DWORD) n_wait, wait_hs, TRUE, INFINITE);
            if (wr == WAIT_FAILED) {
                ::CancelIoEx(h_ov_, nullptr);
            }
            for (int w = 0; w < n_wait; ++w) {
                const int i = wait_idx[w];
                DWORD got = 0;
                const BOOL ok = ::GetOverlappedResult(h_ov_, &ovs[i], &got, TRUE);
                if (!ok || (size_t) got < bytes_arr[i]) {
                    fallback_idx[n_fb++] = i;
                }
            }
        }
        for (int f = 0; f < n_fb; ++f) {
            const int i = fallback_idx[f];
            const uint64_t a_off = detail::align_down_u64(file_offsets[i], (uint64_t) sector_);
            const size_t head = (size_t) (file_offsets[i] - a_off);
            const size_t need = head + bytes_arr[i];
            const size_t a_len = detail::align_up(need, sector_);
            if (!bounce_.ensure(a_len)) return false;
            if (!detail::read_unbuffered_span(h_, a_off, a_len, need, bounce_.ptr)) return false;
            std::memcpy(dsts[i], bounce_.ptr + head, bytes_arr[i]);
        }
        if (l2_cap_bytes_ > 0) {
            for (int k = 0; k < n_loaded; ++k) {
                const int i = loaded_idx[k];
                if (bytes_arr[i] <= l2_cap_bytes_) {
                    l2_put_locked(file_offsets[i], bytes_arr[i], dsts[i]);
                }
            }
        }
        return true;
#endif
    }

    /// Lock-free thread-local unbuffered read for multi-threaded prefill stagers (zero OS page cache, zero mutex).
    static bool read_at_tls(const std::string& file_path, uint64_t file_offset, size_t bytes, uint8_t* dst) {
        if (bytes == 0) return true;
        if (dst == nullptr || file_path.empty()) return false;
#ifndef _WIN32
        (void) file_offset;
        return false;
#else
        struct TlsReader {
            std::string path;
            HANDLE h = nullptr;
            uint64_t file_size = 0;
            size_t sector = kMinSectorAlign;
            detail::AlignedBounceBuf bounce;
            ~TlsReader() {
                if (h != nullptr) ::CloseHandle(h);
            }
            bool ensure(const std::string& p) {
                if (h != nullptr && path == p) return true;
                if (h != nullptr) { ::CloseHandle(h); h = nullptr; }
                path.clear();
                file_size = 0;
                const std::wstring wp = detail::widen_utf8(p);
                if (wp.empty()) return false;
                HANDLE nh = detail::open_direct_handle(wp, true);
                if (nh == nullptr) return false;
                LARGE_INTEGER fsz{};
                if (!::GetFileSizeEx(nh, &fsz) || fsz.QuadPart <= 0) {
                    ::CloseHandle(nh);
                    return false;
                }
                h = nh;
                path = p;
                file_size = (uint64_t) fsz.QuadPart;
                sector = detail::query_sector_bytes(nh);
                return true;
            }
        };
        thread_local TlsReader tls;
        if (!tls.ensure(file_path)) return false;
        if (file_offset > tls.file_size || bytes > tls.file_size - file_offset) return false;
        const uint64_t a_off = detail::align_down_u64(file_offset, (uint64_t) tls.sector);
        const size_t head = (size_t) (file_offset - a_off);
        const size_t need = head + bytes;
        const size_t a_len = detail::align_up(need, tls.sector);
        if (head == 0 && a_len == bytes && detail::is_aligned_ptr(dst, tls.sector)) {
            if (detail::read_unbuffered_span(tls.h, a_off, a_len, need, dst)) return true;
        }
        if (!tls.bounce.ensure(a_len)) return false;
        if (!detail::read_unbuffered_span(tls.h, a_off, a_len, need, tls.bounce.ptr)) return false;
        std::memcpy(dst, tls.bounce.ptr + head, bytes);
        return true;
#endif
    }

private:
    struct L2Entry {
        uint64_t offset = 0;
        std::vector<uint8_t> data;
    };

    bool l2_get_locked(uint64_t offset, size_t bytes, uint8_t* dst) const {
        auto it = l2_map_.find(offset);
        if (it == l2_map_.end() || it->second->data.size() != bytes) return false;
        l2_lru_.splice(l2_lru_.begin(), l2_lru_, it->second);
        std::memcpy(dst, it->second->data.data(), bytes);
        return true;
    }

    void l2_evict_to_cap_locked() const {
        while (l2_used_bytes_ > l2_cap_bytes_ && !l2_lru_.empty()) {
            const auto& back = l2_lru_.back();
            l2_used_bytes_ -= back.data.size();
            l2_map_.erase(back.offset);
            l2_lru_.pop_back();
        }
    }

    void l2_put_locked(uint64_t offset, size_t bytes, const uint8_t* src) const {
        if (l2_cap_bytes_ == 0 || bytes == 0 || bytes > l2_cap_bytes_) return;
        auto it = l2_map_.find(offset);
        if (it != l2_map_.end()) {
            l2_used_bytes_ -= it->second->data.size();
            it->second->data.assign(src, src + bytes);
            l2_used_bytes_ += bytes;
            l2_lru_.splice(l2_lru_.begin(), l2_lru_, it->second);
            l2_evict_to_cap_locked();
            return;
        }
        while (l2_used_bytes_ + bytes > l2_cap_bytes_ && !l2_lru_.empty()) {
            auto victim = std::prev(l2_lru_.end());
            if (l2_used_bytes_ - victim->data.size() + bytes <= l2_cap_bytes_) {
                l2_used_bytes_ -= victim->data.size();
                l2_map_.erase(victim->offset);
                victim->offset = offset;
                victim->data.resize(bytes);
                std::memcpy(victim->data.data(), src, bytes);
                l2_used_bytes_ += bytes;
                l2_lru_.splice(l2_lru_.begin(), l2_lru_, victim);
                l2_map_[offset] = victim;
                return;
            }
            l2_used_bytes_ -= victim->data.size();
            l2_map_.erase(victim->offset);
            l2_lru_.pop_back();
        }
        l2_lru_.emplace_front(L2Entry{offset, std::vector<uint8_t>(src, src + bytes)});
        l2_map_[offset] = l2_lru_.begin();
        l2_used_bytes_ += bytes;
    }

#ifdef _WIN32
    HANDLE h_ = nullptr;
    HANDLE h_ov_ = nullptr;
    mutable std::vector<HANDLE> ov_events_;
    mutable detail::AlignedBounceBuf bounce_;
#endif
    mutable std::mutex mu_;
    size_t l2_cap_bytes_ = 0;
    mutable size_t l2_used_bytes_ = 0;
    mutable uint64_t l2_hits_ = 0;
    mutable uint64_t l2_misses_ = 0;
    mutable std::list<L2Entry> l2_lru_;
    mutable std::unordered_map<uint64_t, std::list<L2Entry>::iterator> l2_map_;
    uint64_t file_size_ = 0;
    size_t sector_ = kMinSectorAlign;
};

}  // namespace archi_own::q4_uma_io
