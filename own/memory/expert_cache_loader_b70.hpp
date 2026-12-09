// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/expert_cache_loader_b70.hpp - ArcHitecture M7-1 (B1) / M7-4 (A3) / M7-5 (A2): the startup fill of the
// GPU expert cache from the learned profile, as a pipeline.  Header only, C++20, zero strata/ dependency.
//
// Three I/O paths (all bit-identical in VRAM because the caller admits every pair in profile order first):
//   1. io=overlapped (M7-5 A2, Windows): one dedicated IOCP I/O thread issuing up to QD=32 concurrent
//      FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING ReadFile calls straight into a 48-slot sector-aligned pinned
//      staging ring, while the main thread submits up to F=12 in-flight SYCL H2D copies.  Zero page-cache copy, zero
//      OS working-set bloat, true NVMe queue depth.
//      Win32 IOCP guardrails (Gemini 4 Neon audit):
//        * Never sets FILE_SKIP_COMPLETION_PORT_ON_SUCCESS: ReadFile()==TRUE and ERROR_IO_PENDING both enqueue an IOCP
//          completion packet, so completion accounting is unified in GetQueuedCompletionStatus (no double-complete UAF).
//        * OVERLAPPED is zero-initialized before every ReadFile.
//        * On abort/DMA error, main thread only sets abort_flag and posts a wake key; the I/O thread stops issuing,
//          calls CancelIoEx(hFile, nullptr) itself, and drains ALL pending_io to 0 before returning, so the kernel
//          never touches freed OVERLAPPED or staging buffers.
//        * Sector alignment queried via FileStorageInfo (floor 4096 B), stride = align_up(max_blob + 2*sector, sector).
//   2. io=mmap (improved M7-5 A2): dedicated background prefetch thread calling prefetch_pairs (PrefetchVirtualMemory)
//      ahead of W=6 AVX-512 NT copy workers over S=24 pinned slots with F=16 in-flight H2D DMAs (S >= F + W).
//   3. io=direct (M7-4 A3): per-worker synchronous FILE_FLAG_NO_BUFFERING ReadFile (kept for A/B diagnostics).
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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

#include "prefill_stager_b70.hpp"

namespace archi_own::cache_loader_b70 {

struct LoadItem {
    int32_t slot = -1;
    int32_t layer = 0;
    int32_t expert = 0;
    uint64_t file_offset = 0;
    size_t bytes = 0;
    const uint8_t* src_ptr = nullptr;
    uint8_t* dst_ptr = nullptr;
};

enum class IoMode { Auto, Overlapped, Mmap, Direct, CachedReadFile };

struct LoaderConfig {
    int stage_slots = 48;         ///< M7-7c winner S=48: fits 132 MiB pool (48*2.66 MiB) and S >= F + B + W (48 >= 24 + 4 + 16)
    int max_inflight = 24;        ///< M7-7c winning in-flight H2D DMAs (F=24)
    int workers = 16;             ///< M7-7c winning W=16 Zen 5 parallel OS-cached ReadFile workers (13.98 GB/s)
    int prefetch_ahead = 512;     ///< M7-5b winning pairs ahead for the dedicated prefetch thread (mmap fallback)
    int prefetch_batch = 64;      ///< M7-5b winning PrefetchVirtualMemory batch (pairs, mmap fallback)
    /// M7-7 A-1: one completion event per `sync_batch` H2D copies (needs LoaderOps::copy_async_nodone and an in-order
    /// queue).  Slots are released a whole batch at a time, so S >= F + B (deadlock bound) and S >= F + B + W (throughput).
    int sync_batch = 8;               ///< M7-9b winner: 1 completion event per 8 copies on the in-order queue
    bool use_nt = true;
    std::string file_path;        ///< UTF-8 path of experts.bin; empty -> mmap only
    bool use_direct_io = false;   ///< legacy bool compatibility (honored when io_mode == Auto && use_direct_io)
    IoMode io_mode = IoMode::Auto;///< Auto: dedicated-prefetch Mmap (W=6 S=24 F=16); Overlapped/Direct opt-in via env
    int overlapped_slots = 48;    ///< IOCP staging slots (S >= QD + F: 48 >= 32 + 12)
    int overlapped_qd = 32;       ///< IOCP max concurrent ReadFile requests
    int overlapped_inflight = 12; ///< IOCP max in-flight SYCL H2D DMAs
    /// M7-6 (A1): every file byte below this offset was already asked of the OS by startup_prefetch_b70 (spans in
    /// ascending offset order): the mmap prefetch thread starts at the first item that reaches past it.  0 = none.
    uint64_t prewarmed_upto_offset = 0;
    /// M7-7 A-1: borrowed startup staging (see startup_staging_pool_b70.hpp).  Never allocated / freed / destroyed here;
    /// used only when large enough (slab >= stage_bytes, events >= S) - otherwise the loader allocates its own.
    void* borrowed_slab = nullptr;
    size_t borrowed_slab_bytes = 0;
    void* const* borrowed_events = nullptr;
    size_t borrowed_event_count = 0;
    /// M7-8 A3: leading slots [0, P) of the borrowed slab were already filled (startup_prewarm_b70::XcacheEarlyPreloader)
    /// with order[0 .. P-1] of the SAME file_offset-sorted plan.  Used only on the CachedReadFile path, with the borrowed slab,
    /// and only when ALL of these agree with what this call computes itself (otherwise ignored, P = 0): the stride, the
    /// item count (same sort order), the slab's aligned stage base, and the (file_offset, bytes) fingerprint of the first P
    /// planned items.  The caller must have stop()ped the preloader (workers joined) before the call.
    size_t preloaded_prefix_count = 0;
    size_t preloaded_stride = 0;          ///< must match the computed stride
    size_t preloaded_total_items = 0;     ///< must match items.size()
    const void* preloaded_stage_base = nullptr;   ///< must equal the aligned stage base this call derives from the slab
    uint64_t preloaded_fingerprint = 0;   ///< order_fingerprint of the first preloaded_prefix_count planned items
    /// M7-9 (Track A2): coalesce contiguous file_offset runs up to coalesce_bytes (0 = disabled; ARCHI_XCACHE_COALESCE_MIB).
    size_t coalesce_bytes = 0;
    /// M7-9 (Track A2): use copy_async_nodone + event_record instead of copy_async_done (ARCHI_XCACHE_BARRIER_EV=1).
    bool use_barrier_ev = false;
};

namespace detail {
/// FNV-1a over (file_offset, bytes) of the first n planned items; the same algorithm as
/// startup_prewarm_b70::span_fingerprint (a unit test pins them together).
template <class Items>
inline uint64_t order_fingerprint(const Items& items, const std::vector<size_t>& order, size_t n) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xFFu;
            h *= 1099511628211ull;
        }
    };
    for (size_t i = 0; i < n && i < order.size(); ++i) {
        mix(items[order[i]].file_offset);
        mix((uint64_t) items[order[i]].bytes);
    }
    return h;
}
}  // namespace detail

inline void apply_env(LoaderConfig& cfg) {
    auto number = [](const char* name, int lo, int hi, int& out) {
        const char* v = archi::env::get(name);
        if (v == nullptr || *v == 0) return;
        char* end = nullptr;
        const long long n = std::strtoll(v, &end, 10);
        if (end != v && n >= lo) out = (int) std::min<long long>(n, hi);
    };
    number("ARCHI_OWN_CACHE_LOADER_WORKERS", 1, 16, cfg.workers);
    number("ARCHI_OWN_CACHE_LOADER_INFLIGHT", 1, 64, cfg.max_inflight);
    number("ARCHI_OWN_CACHE_LOADER_SLOTS", 4, 128, cfg.stage_slots);
    number("ARCHI_OWN_CACHE_LOADER_QD", 1, 64, cfg.overlapped_qd);
    number("ARCHI_OWN_CACHE_LOADER_OV_SLOTS", 8, 128, cfg.overlapped_slots);
    number("ARCHI_OWN_CACHE_LOADER_OV_INFLIGHT", 1, 64, cfg.overlapped_inflight);
    number("ARCHI_OWN_CACHE_LOADER_PREFETCH_AHEAD", 0, 4096, cfg.prefetch_ahead);
    number("ARCHI_OWN_CACHE_LOADER_PREFETCH_BATCH", 16, 512, cfg.prefetch_batch);
    number("ARCHI_OWN_CACHE_LOADER_SYNC_BATCH", 1, 16, cfg.sync_batch);
    if (const char* nt = archi::env::get("ARCHI_OWN_CACHE_LOADER_NT")) {
        if (*nt == '0') cfg.use_nt = false;
        else if (*nt == '1') cfg.use_nt = true;
    }
    if (const char* io = archi::env::get("ARCHI_OWN_CACHE_LOADER_IO")) {
        const std::string_view sv(io);
        if (sv == "mmap") { cfg.io_mode = IoMode::Mmap; cfg.use_direct_io = false; }
        else if (sv == "direct") { cfg.io_mode = IoMode::Direct; cfg.use_direct_io = true; }
        else if (sv == "overlapped" || sv == "iocp") { cfg.io_mode = IoMode::Overlapped; cfg.use_direct_io = true; }
        else if (sv == "cached_rf" || sv == "rf") { cfg.io_mode = IoMode::CachedReadFile; cfg.use_direct_io = false; }
    }
    if (const char* cv = archi::env::get("ARCHI_XCACHE_COALESCE_MIB"); cv != nullptr && *cv != 0) {
        int coal_mib = 0;
        number("ARCHI_XCACHE_COALESCE_MIB", 0, 32, coal_mib);
        cfg.coalesce_bytes = (size_t) std::max(0, coal_mib) << 20;
    }
    if (const char* bev = archi::env::get("ARCHI_XCACHE_BARRIER_EV")) {
        if (*bev == '0') cfg.use_barrier_ev = false;
        else if (*bev == '1') cfg.use_barrier_ev = true;
    }
}

struct LoaderStats {
    size_t items_loaded = 0;
    uint64_t bytes_loaded = 0;
    double elapsed_s = 0.0;
    bool used_pipeline = false;
    bool fell_back_sync = false;
    int workers = 0;
    int stage_slots = 0;
    bool used_direct_io = false;
    bool used_overlapped_io = false;
    int sync_batch = 1;           ///< M7-7: effective event batch (b=4 in logs); 1 = one event per copy
    bool used_borrowed_slab = false;
    bool used_borrowed_events = false;
    size_t preloaded_slots = 0;   ///< M7-8: leading slots reused from the early preloader
    size_t read_calls = 0;        ///< M7-9 (A2): ReadFile / stage fill count
    size_t h2d_calls = 0;         ///< M7-9 (A2): H2D async copy submission count
    size_t coalesced_groups = 0;  ///< M7-9 (A2): groups with >= 2 contiguous items merged
    std::string io_mode_tag = "mmap";
};

enum class LoadStatus { Ok, FallbackSync, Error };

struct LoaderOps {
    void* (*alloc_host)(size_t bytes, void* ctx) = nullptr;
    void (*free_host)(void* ptr, void* ctx) = nullptr;
    void* (*event_create)(void* ctx) = nullptr;
    void (*event_destroy)(void* ev, void* ctx) = nullptr;
    bool (*event_sync)(void* ev, void* ctx) = nullptr;
    bool (*copy_async_done)(void* dst, const void* src, size_t bytes, void* done_ev, void* ctx) = nullptr;
    /// M7-7 A-1 (optional): the same H2D copy on the same IN-ORDER queue, but records no event.  With it and
    /// sync_batch > 1 only the last copy of a batch carries an event; its completion implies the earlier copies'.
    bool (*copy_async_nodone)(void* dst, const void* src, size_t bytes, void* ctx) = nullptr;
    /// M7-9 (A2, optional): record event on the same in-order queue after copy_async_nodone (avoids queue.submit in copy_async_after).
    bool (*event_record)(void* ev, void* ctx) = nullptr;
    bool (*stream_sync)(void* ctx) = nullptr;
    void (*prefetch_pairs)(const std::pair<int32_t, int32_t>* pairs, size_t n, void* ctx) = nullptr;
    void* ctx = nullptr;
};

namespace detail {

struct Resources {
    const LoaderOps& ops;
    void* stage_raw = nullptr;
    std::vector<void*> events;
    bool dma_issued = false;
    bool owns_stage = true;     ///< false: stage_raw is borrowed (never freed here)
    bool owns_events = true;    ///< false: events are borrowed (never destroyed here)
    explicit Resources(const LoaderOps& o) : ops(o) {}
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;
    ~Resources() {
        if (dma_issued && ops.stream_sync != nullptr) (void) ops.stream_sync(ops.ctx);
        if (owns_events)
            for (void* e : events)
                if (e != nullptr) ops.event_destroy(e, ops.ctx);
        if (owns_stage && stage_raw != nullptr) ops.free_host(stage_raw, ops.ctx);
    }
};

/// M7-6 Audit #1: declared LAST (after all shared sync state / OVERLAPPED SlotIo) so reverse stack unwinding
/// ALWAYS joins all worker/IOCP/prefetch threads BEFORE shared state and staging buffers are destroyed.
struct ThreadGuard {
    std::vector<std::thread> threads;
    std::atomic<bool>* abort_flag = nullptr;
    void (*wake_io)(void*) = nullptr;
    void* wake_ctx = nullptr;
    ThreadGuard() = default;
    ThreadGuard(const ThreadGuard&) = delete;
    ThreadGuard& operator=(const ThreadGuard&) = delete;
    void join_workers() {
        if (abort_flag != nullptr) abort_flag->store(true, std::memory_order_release);
        if (wake_io != nullptr) wake_io(wake_ctx);
        for (std::thread& t : threads)
            if (t.joinable()) t.join();
        threads.clear();
    }
    ~ThreadGuard() { join_workers(); }
};

inline constexpr size_t kDirectAlign = 4096;

#ifdef _WIN32
inline std::wstring widen_strict(const std::string& utf8) {
    if (utf8.empty() || utf8.size() > (size_t) 0x7fffffff) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), (int) utf8.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t) n, L'\0');
    if (::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), (int) utf8.size(), w.data(), n) != n) return {};
    return w;
}

inline HANDLE open_cached_read(const std::wstring& wpath) {
    HANDLE h = ::CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    return h == INVALID_HANDLE_VALUE ? nullptr : h;
}

inline bool read_cached_at(HANDLE h, uint64_t offset, size_t bytes, uint8_t* dst) {
    size_t done = 0;
    while (done < bytes) {
        OVERLAPPED ov{};
        const uint64_t pos = offset + (uint64_t) done;
        ov.Offset = (DWORD) (pos & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD) (pos >> 32);
        const DWORD want = (DWORD) std::min<size_t>(bytes - done, (size_t) 32 << 20);
        DWORD got = 0;
        if (!::ReadFile(h, dst + done, want, &got, &ov)) return false;
        if (got == 0) return false;
        done += got;
    }
    return true;
}

inline HANDLE open_unbuffered(const std::wstring& w, bool overlapped = false) {
    const DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | (overlapped ? FILE_FLAG_OVERLAPPED : 0);
    HANDLE h = ::CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                             OPEN_EXISTING, flags, nullptr);
    return h == INVALID_HANDLE_VALUE ? nullptr : h;
}

struct OwnedHandle {
    HANDLE h = nullptr;
    OwnedHandle() = default;
    explicit OwnedHandle(HANDLE x) : h(x) {}
    OwnedHandle(const OwnedHandle&) = delete;
    OwnedHandle& operator=(const OwnedHandle&) = delete;
    ~OwnedHandle() {
        if (h != nullptr) ::CloseHandle(h);
    }
};

inline size_t query_sector_align(HANDLE h) {
    size_t sector = kDirectAlign;
#  if defined(_WIN32_WINNT) && (_WIN32_WINNT >= 0x0602)
    FILE_STORAGE_INFO si{};
    if (::GetFileInformationByHandleEx(h, FileStorageInfo, &si, sizeof si) && si.LogicalBytesPerSector > sector) {
        const size_t ls = (size_t) si.LogicalBytesPerSector;
        if ((ls & (ls - 1)) == 0) sector = ls;
    }
#  else
    (void) h;
#  endif
    return sector;
}

inline bool read_aligned(HANDLE h, uint64_t aligned_off, size_t aligned_len, size_t need, uint8_t* dst) {
    LARGE_INTEGER at;
    at.QuadPart = (LONGLONG) aligned_off;
    if (!::SetFilePointerEx(h, at, nullptr, FILE_BEGIN)) return false;
    constexpr size_t kChunk = (size_t) 32 << 20;
    size_t done = 0;
    while (done < aligned_len) {
        const DWORD want = (DWORD) std::min<size_t>(aligned_len - done, kChunk);
        DWORD got = 0;
        if (!::ReadFile(h, dst + done, want, &got, nullptr)) return false;
        if (got == 0) return done >= need;
        done += got;
        if (got < want) break;
    }
    return done >= need;
}

inline bool direct_io_usable(const std::string& path, const std::vector<LoadItem>& items, size_t* sector_out = nullptr) {
    const std::wstring w = widen_strict(path);
    if (w.empty()) return false;
    OwnedHandle probe(open_unbuffered(w, false));
    if (probe.h == nullptr) return false;
    LARGE_INTEGER size;
    if (!::GetFileSizeEx(probe.h, &size) || size.QuadPart <= 0) return false;
    for (const LoadItem& it : items)
        if (it.file_offset > (uint64_t) size.QuadPart || it.bytes > (uint64_t) size.QuadPart - it.file_offset) return false;
    if (sector_out != nullptr) *sector_out = query_sector_align(probe.h);
    return true;
}

/// IOCP Overlapped Direct I/O pipeline (M7-5 A2).  Returns Ok / Error / FallbackSync (when IOCP setup fails before
/// any DMA is issued, letting the caller fall back seamlessly to the mmap path).
inline LoadStatus run_overlapped_iocp(const std::vector<LoadItem>& items, const std::vector<size_t>& order,
                                      const std::wstring& wpath, size_t sector, size_t max_blob,
                                      const LoaderConfig& cfg, const LoaderOps& ops, LoaderStats& stats,
                                      std::chrono::steady_clock::time_point t0) {
    const int64_t N = (int64_t) items.size();
    const int F = std::clamp(cfg.overlapped_inflight, 1, 64);
    const int QD = std::clamp(cfg.overlapped_qd, 1, 64);
    const int S = std::max(cfg.overlapped_slots, QD + F);   // guarantee S >= QD + F

    OwnedHandle file(open_unbuffered(wpath, true));
    if (file.h == nullptr) return LoadStatus::FallbackSync;
    OwnedHandle iocp(::CreateIoCompletionPort(file.h, nullptr, 1, 1));
    if (iocp.h == nullptr) return LoadStatus::FallbackSync;

    const size_t stride = (max_blob + 2 * sector + sector - 1) & ~(sector - 1);
    const size_t stage_bytes = (size_t) S * stride + sector;

    Resources res(ops);
    res.stage_raw = ops.alloc_host(stage_bytes, ops.ctx);
    if (res.stage_raw == nullptr) return LoadStatus::FallbackSync;

    uint8_t* const stage_base = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(res.stage_raw) + sector - 1) & ~(sector - 1));
    res.events.assign((size_t) S, nullptr);
    for (int s = 0; s < S; ++s) {
        res.events[(size_t) s] = ops.event_create(ops.ctx);
        if (res.events[(size_t) s] == nullptr) return LoadStatus::FallbackSync;
    }

    constexpr ULONG_PTR kWakeKey = 2;
    struct WakeCtx { HANDLE port; };
    WakeCtx wake_ctx{iocp.h};
    std::atomic<bool> abort_flag{false};

    struct SlotIo {
        OVERLAPPED ov{};
        int64_t k = -1;
        int slot = 0;
        uint64_t aligned_off = 0;
        size_t aligned_len = 0;
        size_t head = 0;
        size_t need = 0;
        size_t done = 0;
    };
    std::vector<SlotIo> slot_io((size_t) S);
    for (int s = 0; s < S; ++s) slot_io[(size_t) s].slot = s;

    std::vector<std::atomic<int64_t>> slot_ticket((size_t) S);
    std::vector<std::atomic<int64_t>> slot_copied((size_t) S);
    for (int s = 0; s < S; ++s) {
        slot_ticket[(size_t) s].store(s, std::memory_order_relaxed);
        slot_copied[(size_t) s].store(-1, std::memory_order_relaxed);
    }
    std::vector<size_t> slot_head((size_t) S, 0);
    std::atomic<bool> io_failed{false};

    auto issue_chunk = [&](SlotIo& sio) -> bool {
        constexpr size_t kChunk = (size_t) 32 << 20;
        const size_t rem = sio.aligned_len - sio.done;
        const DWORD want = (DWORD) std::min<size_t>(rem, kChunk);
        const uint64_t off = sio.aligned_off + sio.done;
        std::memset(&sio.ov, 0, sizeof sio.ov);
        sio.ov.Offset = (DWORD) (off & 0xFFFFFFFFull);
        sio.ov.OffsetHigh = (DWORD) (off >> 32);
        uint8_t* dst = stage_base + (size_t) sio.slot * stride + sio.done;
        // Never use FILE_SKIP_COMPLETION_PORT_ON_SUCCESS: both TRUE and ERROR_IO_PENDING enqueue an IOCP packet.
        const BOOL ok = ::ReadFile(file.h, dst, want, nullptr, &sio.ov);
        if (ok) return true;
        return ::GetLastError() == ERROR_IO_PENDING;
    };

    auto io_thread_fn = [&]() {
        int64_t issue_k = 0;
        int pending_io = 0;
        bool err = false;

        auto handle_completion = [&](BOOL gqcs_ok, DWORD got, ULONG_PTR key, LPOVERLAPPED pov) {
            if (pov == nullptr) return;   // wake packet or timeout; never dereference
            --pending_io;
            if (err || abort_flag.load(std::memory_order_acquire)) return;
            auto* sio = reinterpret_cast<SlotIo*>(pov);   // ov is first member of SlotIo
            if (!gqcs_ok) {
                const DWORD gle = ::GetLastError();
                if (gle == ERROR_HANDLE_EOF && sio->done + got >= sio->need) {
                    slot_head[(size_t) sio->slot] = sio->head;
                    slot_copied[(size_t) sio->slot].store(sio->k, std::memory_order_release);
                    return;
                }
                err = true;
                io_failed.store(true, std::memory_order_release);
                abort_flag.store(true, std::memory_order_release);
                return;
            }
            sio->done += (size_t) got;
            if (sio->done >= sio->need) {
                slot_head[(size_t) sio->slot] = sio->head;
                slot_copied[(size_t) sio->slot].store(sio->k, std::memory_order_release);
            } else if (got == 0) {
                err = true;
                io_failed.store(true, std::memory_order_release);
                abort_flag.store(true, std::memory_order_release);
            } else {
                // Multi-chunk (> 32 MiB) continuation
                if (issue_chunk(*sio)) {
                    ++pending_io;
                } else {
                    err = true;
                    io_failed.store(true, std::memory_order_release);
                    abort_flag.store(true, std::memory_order_release);
                }
            }
            (void) key;
        };

        while ((issue_k < N || pending_io > 0) && !err && !abort_flag.load(std::memory_order_acquire)) {
            // Issue as many queued reads as QD and slot_ticket allow
            while (issue_k < N && pending_io < QD && !err && !abort_flag.load(std::memory_order_acquire)) {
                const int s = (int) (issue_k % S);
                if (slot_ticket[(size_t) s].load(std::memory_order_acquire) != issue_k) break;
                const LoadItem& it = items[order[(size_t) issue_k]];
                SlotIo& sio = slot_io[(size_t) s];
                sio.k = issue_k;
                sio.aligned_off = it.file_offset & ~(uint64_t) (sector - 1);
                sio.head = (size_t) (it.file_offset - sio.aligned_off);
                sio.need = sio.head + it.bytes;
                sio.aligned_len = (sio.need + sector - 1) & ~(sector - 1);
                sio.done = 0;
                if (sio.aligned_len == 0) {
                    slot_head[(size_t) s] = 0;
                    slot_copied[(size_t) s].store(issue_k, std::memory_order_release);
                    ++issue_k;
                    continue;
                }
                if (issue_chunk(sio)) {
                    ++pending_io;
                    ++issue_k;
                } else {
                    err = true;
                    io_failed.store(true, std::memory_order_release);
                    abort_flag.store(true, std::memory_order_release);
                    break;
                }
            }
            if (err || abort_flag.load(std::memory_order_acquire)) break;
            if (pending_io > 0) {
                DWORD got = 0;
                ULONG_PTR key = 0;
                LPOVERLAPPED pov = nullptr;
                const DWORD wait_ms = (issue_k < N && pending_io < QD) ? 1u : 5u;
                BOOL ok = ::GetQueuedCompletionStatus(iocp.h, &got, &key, &pov, wait_ms);
                if (pov != nullptr) {
                    handle_completion(ok, got, key, pov);
                    // Drain any additional ready packets without blocking
                    while (pending_io > 0 && !err && !abort_flag.load(std::memory_order_acquire)) {
                        got = 0; key = 0; pov = nullptr;
                        ok = ::GetQueuedCompletionStatus(iocp.h, &got, &key, &pov, 0);
                        if (pov == nullptr) break;
                        handle_completion(ok, got, key, pov);
                    }
                }
            } else if (issue_k < N) {
                std::this_thread::yield();
            }
        }

        // Safe cancellation: only this thread ever calls CancelIoEx, after it has completely stopped issuing new reads.
        // Drain every pending OVERLAPPED packet to 0 BEFORE returning so the kernel never writes into freed memory.
        if (pending_io > 0) {
            (void) ::CancelIoEx(file.h, nullptr);
            while (pending_io > 0) {
                DWORD got = 0;
                ULONG_PTR key = 0;
                LPOVERLAPPED pov = nullptr;
                const BOOL ok = ::GetQueuedCompletionStatus(iocp.h, &got, &key, &pov, INFINITE);
                if (pov != nullptr) {
                    --pending_io;
                } else if (!ok) {
                    break;   // port closed unexpectedly
                }
            }
        }
    };

    ThreadGuard tg;
    tg.abort_flag = &abort_flag;
    tg.wake_ctx = &wake_ctx;
    tg.wake_io = [](void* p) {
        auto* w = static_cast<WakeCtx*>(p);
        if (w != nullptr && w->port != nullptr) ::PostQueuedCompletionStatus(w->port, 0, kWakeKey, nullptr);
    };
    try {
        tg.threads.emplace_back(io_thread_fn);
    } catch (...) {
        tg.join_workers();
        return LoadStatus::FallbackSync;
    }

    bool failed = false;
    for (int64_t k = 0; k < N; ++k) {
        const int s = (int) (k % S);
        for (unsigned spin = 0; slot_copied[(size_t) s].load(std::memory_order_acquire) != k; ++spin) {
            if (abort_flag.load(std::memory_order_acquire)) break;
#if defined(__x86_64__) || defined(_M_X64)
            if (spin < 64) _mm_pause(); else
#endif
            std::this_thread::yield();
        }
        if (slot_copied[(size_t) s].load(std::memory_order_acquire) != k) {
            failed = true;
            break;
        }
        const LoadItem& it = items[order[(size_t) k]];
        res.dma_issued = true;
        if (!ops.copy_async_done(it.dst_ptr, stage_base + (size_t) s * stride + slot_head[(size_t) s], it.bytes,
                                 res.events[(size_t) s], ops.ctx)) {
            failed = true;
            break;
        }
        if (k + 1 >= F) {
            const int64_t done_k = k + 1 - F;
            const int done_s = (int) (done_k % S);
            if (!ops.event_sync(res.events[(size_t) done_s], ops.ctx)) {
                failed = true;
                break;
            }
            slot_ticket[(size_t) done_s].store(done_k + S, std::memory_order_release);
        }
    }

    if (failed) {
        abort_flag.store(true, std::memory_order_release);
        tg.join_workers();
        // If no DMA was ever issued (e.g., ERROR_INVALID_USER_BUFFER on first ReadFile into host USM), allow mmap fallback.
        if (!res.dma_issued && io_failed.load(std::memory_order_acquire)) return LoadStatus::FallbackSync;
        return LoadStatus::Error;
    }
    if (!ops.stream_sync(ops.ctx)) {
        abort_flag.store(true, std::memory_order_release);
        tg.join_workers();
        return LoadStatus::Error;
    }
    res.dma_issued = false;
    tg.join_workers();

    stats.items_loaded = items.size();
    for (const LoadItem& it : items) stats.bytes_loaded += it.bytes;
    stats.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    stats.used_pipeline = true;
    stats.workers = QD;
    stats.stage_slots = S;
    stats.used_direct_io = true;
    stats.used_overlapped_io = true;
    stats.io_mode_tag = "overlapped";
    return LoadStatus::Ok;
}
#endif

/// M7-9 (Track A2): plan contiguous file_offset runs into ReadGroups up to group_cap bytes each. Pure (unit-testable).
struct ReadGroup {
    uint64_t file_offset = 0;
    size_t total_bytes = 0;
    size_t item_begin = 0;
    size_t item_count = 0;
};

inline std::vector<ReadGroup> build_coalesced_groups(const std::vector<LoadItem>& items,
                                                     const std::vector<size_t>& order,
                                                     size_t group_cap) {
    std::vector<ReadGroup> groups;
    const size_t n = order.size();
    size_t i = 0;
    while (i < n) {
        const LoadItem& first = items[order[i]];
        ReadGroup g;
        g.file_offset = first.file_offset;
        g.total_bytes = first.bytes;
        g.item_begin = i;
        g.item_count = 1;
        uint64_t end_off = first.file_offset + (uint64_t) first.bytes;
        ++i;
        while (i < n) {
            const LoadItem& nxt = items[order[i]];
            if (nxt.file_offset != end_off) break;
            if (g.total_bytes + nxt.bytes > group_cap) break;
            g.total_bytes += nxt.bytes;
            end_off += (uint64_t) nxt.bytes;
            ++g.item_count;
            ++i;
        }
        groups.push_back(g);
    }
    return groups;
}

/// M7-9 (Track A2): issue coalesced H2D copies for one ReadGroup. Contiguous dst_ptr spans merge into one DMA copy.
inline bool submit_group_h2d(const std::vector<LoadItem>& items, const std::vector<size_t>& order,
                             const ReadGroup& grp, const uint8_t* stage_buf, bool is_tail_group,
                             void* done_ev, bool use_barrier_ev, const LoaderOps& ops, size_t& h2d_calls_out) {
    size_t i = grp.item_begin;
    const size_t end = grp.item_begin + grp.item_count;
    size_t src_off = 0;
    const bool can_nodone = (ops.copy_async_nodone != nullptr);
    const bool can_barrier = (use_barrier_ev && can_nodone && ops.event_record != nullptr);
    while (i < end) {
        const LoadItem& first = items[order[i]];
        uint8_t* const run_dst = static_cast<uint8_t*>(first.dst_ptr);
        const size_t run_src_off = src_off;
        size_t run_bytes = first.bytes;
        src_off += first.bytes;
        ++i;
        while (i < end) {
            const LoadItem& nxt = items[order[i]];
            if (static_cast<uint8_t*>(nxt.dst_ptr) != run_dst + run_bytes) break;
            run_bytes += nxt.bytes;
            src_off += nxt.bytes;
            ++i;
        }
        const bool is_last = (i == end);
        const bool want_ev = is_last && is_tail_group;
        bool ok = false;
        if (want_ev) {
            if (can_barrier) {
                ok = ops.copy_async_nodone(run_dst, stage_buf + run_src_off, run_bytes, ops.ctx) &&
                     ops.event_record(done_ev, ops.ctx);
            } else {
                ok = ops.copy_async_done(run_dst, stage_buf + run_src_off, run_bytes, done_ev, ops.ctx);
            }
        } else if (can_nodone) {
            ok = ops.copy_async_nodone(run_dst, stage_buf + run_src_off, run_bytes, ops.ctx);
        } else {
            ok = ops.copy_async_done(run_dst, stage_buf + run_src_off, run_bytes, done_ev, ops.ctx);
        }
        ++h2d_calls_out;
        if (!ok) return false;
    }
    return true;
}

#ifdef _WIN32
/// M7-9 (Track A2): Coalesced CachedReadFile + automatic contiguous H2D pipeline.
inline LoadStatus run_coalesced_cached_rf(const std::vector<LoadItem>& items, const std::vector<size_t>& order,
                                          const std::wstring& wpath, size_t max_blob, const LoaderConfig& cfg,
                                          const LoaderOps& ops, LoaderStats& stats,
                                          std::chrono::steady_clock::time_point t0) {
    size_t group_cap = std::max(max_blob, cfg.coalesce_bytes);
    size_t group_stride = (group_cap + 63) & ~size_t{63};
    int S = cfg.stage_slots;
    if (cfg.borrowed_slab != nullptr && cfg.borrowed_slab_bytes > 64) {
        while (group_cap > max_blob && (cfg.borrowed_slab_bytes - 64) / group_stride < 8) {
            group_cap = std::max(max_blob, group_cap / 2);
            group_stride = (group_cap + 63) & ~size_t{63};
        }
        const size_t max_slots = (cfg.borrowed_slab_bytes - 64) / group_stride;
        if (max_slots < 4) return LoadStatus::FallbackSync;
        S = std::min<int>(S, (int) max_slots);
    } else {
        S = std::clamp(S, 4, 32);
    }
    if (cfg.borrowed_events != nullptr && cfg.borrowed_event_count >= 4)
        S = std::min<int>(S, (int) cfg.borrowed_event_count);
    if (S < 4) return LoadStatus::FallbackSync;

    const std::vector<ReadGroup> groups = build_coalesced_groups(items, order, group_cap);
    const int64_t G = (int64_t) groups.size();
    if (G <= 0) return LoadStatus::Ok;

    int W = std::clamp(cfg.workers, 1, std::max(1, std::min(16, S - 2)));
    if (G < 32) W = std::min(W, 2);
    int F = std::clamp(cfg.max_inflight, 1, std::max(1, S - 1));
    int B = (ops.copy_async_nodone != nullptr) ? std::clamp(cfg.sync_batch, 1, std::max(1, F)) : 1;
    if (S >= W + B + 2) {
        F = std::min(F, S - W - B);
    } else {
        W = std::max(1, S / 3);
        F = std::max(1, S - W - 1);
        B = 1;
    }
    B = std::min(B, std::max(1, F));
    if (S < F + B) { B = 1; F = std::max(1, S - 1); }

    const size_t stage_bytes = (size_t) S * group_stride + 64;
    Resources res(ops);
    if (cfg.borrowed_slab != nullptr && cfg.borrowed_slab_bytes >= stage_bytes) {
        res.stage_raw = cfg.borrowed_slab;
        res.owns_stage = false;
        stats.used_borrowed_slab = true;
    } else {
        res.stage_raw = ops.alloc_host(stage_bytes, ops.ctx);
    }
    if (res.stage_raw == nullptr) return LoadStatus::FallbackSync;
    uint8_t* const stage_base = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(res.stage_raw) + 63) & ~uintptr_t{63});

    res.events.assign((size_t) S, nullptr);
    bool borrowed_ev_ok = (cfg.borrowed_events != nullptr && cfg.borrowed_event_count >= (size_t) S);
    if (borrowed_ev_ok) {
        for (int s = 0; s < S; ++s)
            if (cfg.borrowed_events[s] == nullptr) { borrowed_ev_ok = false; break; }
    }
    if (borrowed_ev_ok) {
        for (int s = 0; s < S; ++s) res.events[(size_t) s] = cfg.borrowed_events[s];
        res.owns_events = false;
        stats.used_borrowed_events = true;
    } else {
        for (int s = 0; s < S; ++s) {
            res.events[(size_t) s] = ops.event_create(ops.ctx);
            if (res.events[(size_t) s] == nullptr) return LoadStatus::FallbackSync;
        }
    }

    std::vector<std::atomic<int64_t>> slot_ticket((size_t) S);
    std::vector<std::atomic<int64_t>> slot_copied((size_t) S);
    for (int s = 0; s < S; ++s) {
        slot_ticket[(size_t) s].store(s, std::memory_order_relaxed);
        slot_copied[(size_t) s].store(-1, std::memory_order_relaxed);
    }
    std::atomic<bool> abort_flag{false};
    std::atomic<int64_t> next_g{0};

    ThreadGuard tg;
    tg.abort_flag = &abort_flag;
    auto worker = [&]() {
        OwnedHandle file(open_cached_read(wpath));
        if (file.h == nullptr) {
            abort_flag.store(true, std::memory_order_release);
            return;
        }
        for (;;) {
            const int64_t g = next_g.fetch_add(1, std::memory_order_relaxed);
            if (g >= G || abort_flag.load(std::memory_order_acquire)) break;
            const int s = (int) (g % S);
            for (unsigned spin = 0; slot_ticket[(size_t) s].load(std::memory_order_acquire) != g; ++spin) {
                if (abort_flag.load(std::memory_order_acquire)) return;
#if defined(__x86_64__) || defined(_M_X64)
                if (spin < 64) _mm_pause(); else
#endif
                std::this_thread::yield();
            }
            const ReadGroup& grp = groups[(size_t) g];
            uint8_t* const dst_stage = stage_base + (size_t) s * group_stride;
            if (!read_cached_at(file.h, grp.file_offset, grp.total_bytes, dst_stage)) {
                abort_flag.store(true, std::memory_order_release);
                return;
            }
            slot_copied[(size_t) s].store(g, std::memory_order_release);
        }
    };
    try {
        for (int w = 0; w < W; ++w) tg.threads.emplace_back(worker);
    } catch (...) {
        tg.join_workers();
        return LoadStatus::FallbackSync;
    }

    bool failed = false;
    int64_t next_rel = 0;
    size_t h2d_calls = 0;
    for (int64_t g = 0; g < G; ++g) {
        const int s = (int) (g % S);
        for (unsigned spin = 0; slot_copied[(size_t) s].load(std::memory_order_acquire) != g; ++spin) {
            if (abort_flag.load(std::memory_order_acquire)) break;
#if defined(__x86_64__) || defined(_M_X64)
            if (spin < 64) _mm_pause(); else
#endif
            std::this_thread::yield();
        }
        if (slot_copied[(size_t) s].load(std::memory_order_acquire) != g) {
            failed = true;
            break;
        }
        res.dma_issued = true;
        const bool is_tail = (B == 1) || (g % B == B - 1) || (g == G - 1);
        const uint8_t* const src_buf = stage_base + (size_t) s * group_stride;
        if (!submit_group_h2d(items, order, groups[(size_t) g], src_buf, is_tail, res.events[(size_t) s],
                              cfg.use_barrier_ev, ops, h2d_calls)) {
            failed = true;
            break;
        }
        if (g + 1 >= F) {
            const int64_t done_g = g + 1 - F;
            while (next_rel <= G - 1) {
                const int64_t tail_g = std::min<int64_t>(next_rel - next_rel % B + B - 1, G - 1);
                if (tail_g > done_g) break;
                if (!ops.event_sync(res.events[(size_t) (tail_g % S)], ops.ctx)) {
                    failed = true;
                    break;
                }
                for (int64_t j = next_rel; j <= tail_g; ++j)
                    slot_ticket[(size_t) (j % S)].store(j + S, std::memory_order_release);
                next_rel = tail_g + 1;
            }
            if (failed) break;
        }
    }
    if (failed) {
        abort_flag.store(true, std::memory_order_release);
        tg.join_workers();
        return LoadStatus::Error;
    }
    if (!ops.stream_sync(ops.ctx)) {
        abort_flag.store(true, std::memory_order_release);
        tg.join_workers();
        return LoadStatus::Error;
    }
    res.dma_issued = false;
    tg.join_workers();

    size_t merged = 0;
    for (const ReadGroup& grp : groups)
        if (grp.item_count >= 2) ++merged;
    stats.sync_batch = B;
    stats.items_loaded = items.size();
    for (const LoadItem& it : items) stats.bytes_loaded += it.bytes;
    stats.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    stats.used_pipeline = true;
    stats.workers = W;
    stats.stage_slots = S;
    stats.used_direct_io = false;
    stats.used_overlapped_io = false;
    stats.read_calls = groups.size();
    stats.h2d_calls = h2d_calls;
    stats.coalesced_groups = merged;
    stats.io_mode_tag = "cached_rf_coal";
    return LoadStatus::Ok;
}
#endif

}  // namespace detail

inline LoadStatus load_expert_cache(const std::vector<LoadItem>& items, const LoaderConfig& cfg_in, const LoaderOps& ops,
                                    LoaderStats& stats) {
    stats = LoaderStats{};
    LoaderConfig cfg = cfg_in;
    apply_env(cfg);
    if (items.empty()) return LoadStatus::Ok;
    const auto t0 = std::chrono::steady_clock::now();
    if (ops.alloc_host == nullptr || ops.free_host == nullptr || ops.event_create == nullptr ||
        ops.event_destroy == nullptr || ops.event_sync == nullptr || ops.copy_async_done == nullptr ||
        ops.stream_sync == nullptr || cfg.stage_slots < 2) {
        stats.fell_back_sync = true;
        return LoadStatus::FallbackSync;
    }
    const int64_t N = (int64_t) items.size();

    // read order: ascending file offset, ties by the caller's order (stable)
    std::vector<size_t> order(items.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return items[a].file_offset < items[b].file_offset; });

    size_t max_blob = 64;
    for (const LoadItem& it : items) max_blob = std::max(max_blob, it.bytes);

    IoMode mode = cfg.io_mode;
    if (mode == IoMode::Auto) {
        if (cfg.use_direct_io) {
            mode = IoMode::Direct;
        } else {
#ifdef _WIN32
            // M7-7c winner: OS-cached parallel ReadFile (OVERLAPPED offset, 0 page faults, 13.98 GB/s vs 9.59 GB/s mmap)
            mode = !cfg.file_path.empty() ? IoMode::CachedReadFile : IoMode::Mmap;
#else
            mode = IoMode::Mmap;
#endif
        }
    }

#ifdef _WIN32
    if (mode == IoMode::CachedReadFile && cfg.coalesce_bytes > 0 && !cfg.file_path.empty()) {
        const std::wstring wpath = detail::widen_strict(cfg.file_path);
        if (!wpath.empty()) {
            const LoadStatus cst =
                detail::run_coalesced_cached_rf(items, order, wpath, max_blob, cfg, ops, stats, t0);
            if (cst == LoadStatus::Ok || cst == LoadStatus::Error) return cst;
            // FallbackSync (no DMA issued, e.g. slab too small): fall through to standard CachedReadFile path
        }
    }
    if (mode == IoMode::Overlapped && !cfg.file_path.empty()) {
        size_t sector = detail::kDirectAlign;
        if (detail::direct_io_usable(cfg.file_path, items, &sector)) {
            const std::wstring wpath = detail::widen_strict(cfg.file_path);
            if (!wpath.empty()) {
                const LoadStatus ov_st =
                    detail::run_overlapped_iocp(items, order, wpath, sector, max_blob, cfg, ops, stats, t0);
                if (ov_st == LoadStatus::Ok || ov_st == LoadStatus::Error) return ov_st;
                // FallbackSync (no DMA issued, e.g., host USM unbuffered refusal): fall through cleanly to mmap path
                mode = IoMode::Mmap;
            }
        } else {
            mode = IoMode::Mmap;
        }
    }
#else
    if (mode == IoMode::Overlapped || mode == IoMode::Direct || mode == IoMode::CachedReadFile) mode = IoMode::Mmap;
#endif

    // ---- mmap + dedicated prefetch thread OR legacy synchronous direct path ----
    int W = std::clamp(cfg.workers, 1, 16);
    if (N < 64) W = std::min(W, 2);
    int S = cfg.stage_slots;
    int F = std::clamp(cfg.max_inflight, 1, std::max(1, S - 1));
    // M7-7 A-1 batched completion events.  Batch b = [b*B, min(b*B+B, N)); only its LAST copy records an event, and the
    // whole batch's slots are released together once that event was waited on (in-order queue: tail done => all done).
    // Deadlock bound: main, blocked on chunk m, needs the release of m - S.  That slot's batch tail t <= m - S + B - 1
    // is waited on after issuing t + F - 1 <= m - S + B + F - 2 < m, i.e. it suffices that S >= F + B - 1.  (The N-1
    // tail only helps.)  We enforce the stricter S >= F + B + W so the W workers also keep S - F - B slots of lead.
    int B = 1;
    if (ops.copy_async_nodone != nullptr) B = std::clamp(cfg.sync_batch, 1, std::max(1, F));
    if (B > 1 && S < F + B + W) {
        if (S >= W + B + 2) F = std::min(F, S - W - B);   // Audit #9: keep F >= 2 when B > 1, else drop B to 1
        else B = 1;
        B = std::min(B, std::max(1, F));
    }
    if (B == 1 && S < F + W && S >= 4) {
        F = std::max(1, S - W);
    }
    if (S < F + B) B = 1;   // hard invariant (cannot trigger after the clamps above; kept as a cheap guard)

    bool direct = false;
    bool cached_rf = false;
    std::wstring direct_path;
    size_t sector = detail::kDirectAlign;
#ifdef _WIN32
    if (mode == IoMode::Direct && !cfg.file_path.empty() && detail::direct_io_usable(cfg.file_path, items, &sector)) {
        direct_path = detail::widen_strict(cfg.file_path);
        direct = !direct_path.empty();
    } else if (mode == IoMode::CachedReadFile && !cfg.file_path.empty()) {
        direct_path = detail::widen_strict(cfg.file_path);
        cached_rf = !direct_path.empty();
    }
#endif
    const size_t stride = direct ? ((max_blob + 2 * sector + sector - 1) & ~(sector - 1)) : ((max_blob + 63) & ~size_t{63});
    const size_t stage_bytes = (size_t) S * stride + (direct ? sector : 64);

    detail::Resources res(ops);
    if (cfg.borrowed_slab != nullptr && cfg.borrowed_slab_bytes >= stage_bytes) {
        res.stage_raw = cfg.borrowed_slab;   // M7-7: borrowed pinned slab - never freed here
        res.owns_stage = false;
        stats.used_borrowed_slab = true;
    } else {
        res.stage_raw = ops.alloc_host(stage_bytes, ops.ctx);
    }
    if (res.stage_raw == nullptr) {
        stats.fell_back_sync = true;
        return LoadStatus::FallbackSync;
    }
    const uintptr_t stage_align = direct ? sector : 64;
    uint8_t* const stage_base = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(res.stage_raw) + stage_align - 1) & ~(stage_align - 1));
    res.events.assign((size_t) S, nullptr);
    bool borrowed_ev_ok = (cfg.borrowed_events != nullptr && cfg.borrowed_event_count >= (size_t) S);
    if (borrowed_ev_ok) {
        for (int s = 0; s < S; ++s)
            if (cfg.borrowed_events[s] == nullptr) { borrowed_ev_ok = false; break; }
    }
    if (borrowed_ev_ok) {
        for (int s = 0; s < S; ++s) res.events[(size_t) s] = cfg.borrowed_events[s];   // M7-7: borrowed, never destroyed
        res.owns_events = false;
        stats.used_borrowed_events = true;
    } else {
        for (int s = 0; s < S; ++s) {
            res.events[(size_t) s] = ops.event_create(ops.ctx);
            if (res.events[(size_t) s] == nullptr) {
                stats.fell_back_sync = true;
                return LoadStatus::FallbackSync;
            }
        }
    }

    std::vector<std::atomic<int64_t>> slot_ticket((size_t) S);
    std::vector<std::atomic<int64_t>> slot_copied((size_t) S);
    for (int s = 0; s < S; ++s) {
        slot_ticket[(size_t) s].store(s, std::memory_order_relaxed);
        slot_copied[(size_t) s].store(-1, std::memory_order_relaxed);
    }
    std::vector<size_t> slot_head((size_t) S, 0);
    std::atomic<bool> abort_flag{false};
    std::atomic<int64_t> next_k{0};
    // M7-8 A3: the early preloader's complete leading slots.  Slot k < P already holds chunk k (ticket k is its first turn,
    // so no worker touches it before main released it); the workers start at P.
    {
        const size_t P = cfg.preloaded_prefix_count;
        if (P > 0 && cached_rf && stats.used_borrowed_slab && P <= (size_t) S && (int64_t) P <= N &&
            cfg.preloaded_stride == stride && cfg.preloaded_total_items == items.size() &&
            cfg.preloaded_stage_base == static_cast<const void*>(stage_base) &&
            cfg.preloaded_fingerprint == detail::order_fingerprint(items, order, P)) {
            for (size_t k = 0; k < P; ++k) {
                slot_head[k] = 0;
                slot_copied[k].store((int64_t) k, std::memory_order_relaxed);
            }
            next_k.store((int64_t) P, std::memory_order_relaxed);
            stats.preloaded_slots = P;
        }
    }

    // M7-5 (A2): dedicated prefetch thread for mmap path so PrefetchVirtualMemory never blocks main's H2D submission.
    std::atomic<int64_t> main_k{0};
    std::mutex pf_mu;
    std::condition_variable pf_cv;
    struct PfWake { std::mutex* mu; std::condition_variable* cv; };
    PfWake pf_wake{&pf_mu, &pf_cv};

    // M7-6 Audit #1: declared after all shared sync state so threads always join before shared objects unwind.
    detail::ThreadGuard tg;
    tg.abort_flag = &abort_flag;
    tg.wake_ctx = &pf_wake;
    tg.wake_io = [](void* p) {
        auto* w = static_cast<PfWake*>(p);
        if (w != nullptr) { { std::lock_guard<std::mutex> lk(*w->mu); } w->cv->notify_all(); }
    };

    const bool use_prefetch_thread = (!direct && !cached_rf && ops.prefetch_pairs != nullptr && cfg.prefetch_ahead > 0);
    if (use_prefetch_thread) {
        const int64_t pf_ahead = (int64_t) cfg.prefetch_ahead;
        const int64_t pf_batch = std::max<int64_t>(1, cfg.prefetch_batch);
        try {
            tg.threads.emplace_back([&, pf_ahead, pf_batch]() {
                try {
                    int64_t pf_cursor = 0;
                    // M7-6 (A1 + Audit #8): overflow-safe skip of leading items already prewarmed by StartupPrefetcher
                    if (cfg.prewarmed_upto_offset > 0)
                        while (pf_cursor < N) {
                            const LoadItem& lead = items[order[(size_t) pf_cursor]];
                            if (lead.file_offset > cfg.prewarmed_upto_offset ||
                                (uint64_t) lead.bytes > cfg.prewarmed_upto_offset - lead.file_offset)
                                break;
                            ++pf_cursor;
                        }
                    std::vector<std::pair<int32_t, int32_t>> pf_buf;
                    pf_buf.reserve((size_t) std::min<int64_t>(pf_batch, N));
                    while (pf_cursor < N && !abort_flag.load(std::memory_order_acquire)) {
                        const int64_t cur = main_k.load(std::memory_order_acquire);
                        const int64_t upto = std::min(N, cur + pf_ahead);
                        if (pf_cursor >= upto) {
                            std::unique_lock<std::mutex> lk(pf_mu);
                            pf_cv.wait_for(lk, std::chrono::milliseconds(2), [&] {
                                return abort_flag.load(std::memory_order_acquire) ||
                                       main_k.load(std::memory_order_acquire) + pf_ahead > pf_cursor;
                            });
                            continue;
                        }
                        while (pf_cursor < upto && !abort_flag.load(std::memory_order_acquire)) {
                            const int64_t n = std::min(pf_batch, upto - pf_cursor);
                            pf_buf.clear();
                            for (int64_t i = 0; i < n; ++i) {
                                const LoadItem& it = items[order[(size_t) (pf_cursor + i)]];
                                pf_buf.emplace_back(it.layer, it.expert);
                            }
                            ops.prefetch_pairs(pf_buf.data(), pf_buf.size(), ops.ctx);
                            pf_cursor += n;
                        }
                    }
                } catch (...) {
                    // hint thread failure must never terminate the process
                }
            });
        } catch (...) {
            // proceed without background prefetch thread
        }
    }

    auto worker = [&]() {
#ifdef _WIN32
        detail::OwnedHandle file;
        if (direct) {
            file.h = detail::open_unbuffered(direct_path, false);
            if (file.h == nullptr) {
                abort_flag.store(true, std::memory_order_release);
                return;
            }
        } else if (cached_rf) {
            file.h = detail::open_cached_read(direct_path);
            if (file.h == nullptr) {
                abort_flag.store(true, std::memory_order_release);
                return;
            }
        }
#endif
        for (;;) {
            const int64_t k = next_k.fetch_add(1, std::memory_order_relaxed);
            if (k >= N || abort_flag.load(std::memory_order_acquire)) break;
            const int s = (int) (k % S);
            for (unsigned spin = 0; slot_ticket[(size_t) s].load(std::memory_order_acquire) != k; ++spin) {
                if (abort_flag.load(std::memory_order_acquire)) return;
#if defined(__x86_64__) || defined(_M_X64)
                if (spin < 64) _mm_pause(); else
#endif
                std::this_thread::yield();
            }
            const LoadItem& it = items[order[(size_t) k]];
            uint8_t* const dst_stage = stage_base + (size_t) s * stride;
#ifdef _WIN32
            if (direct) {
                const uint64_t aligned_off = it.file_offset & ~(uint64_t) (sector - 1);
                const size_t head = (size_t) (it.file_offset - aligned_off);
                const size_t aligned_len = (head + it.bytes + sector - 1) & ~(sector - 1);
                if (!detail::read_aligned(file.h, aligned_off, aligned_len, head + it.bytes, dst_stage)) {
                    abort_flag.store(true, std::memory_order_release);
                    return;
                }
                slot_head[(size_t) s] = head;
            } else if (cached_rf) {
                if (!detail::read_cached_at(file.h, it.file_offset, it.bytes, dst_stage)) {
                    abort_flag.store(true, std::memory_order_release);
                    return;
                }
                slot_head[(size_t) s] = 0;
            } else
#endif
            {
                archi_own::prefill_stager_b70::copy_to_pinned_b70(dst_stage, it.src_ptr, it.bytes, cfg.use_nt);
            }
            slot_copied[(size_t) s].store(k, std::memory_order_release);
        }
    };
    try {
        for (int w = 0; w < W; ++w) tg.threads.emplace_back(worker);
    } catch (...) {
        tg.join_workers();
        stats.fell_back_sync = true;
        return LoadStatus::FallbackSync;
    }

    const int64_t notify_step = std::max<int64_t>(1, cfg.prefetch_batch);
    bool failed = false;
    int64_t next_rel = 0;   // first slot index not yet released (always a batch start)
    for (int64_t k = 0; k < N; ++k) {
        if (use_prefetch_thread && (k % notify_step == 0)) {
            main_k.store(k, std::memory_order_release);
            pf_cv.notify_one();
        }
        const int s = (int) (k % S);
        for (unsigned spin = 0; slot_copied[(size_t) s].load(std::memory_order_acquire) != k; ++spin) {
            if (abort_flag.load(std::memory_order_acquire)) break;
#if defined(__x86_64__) || defined(_M_X64)
            if (spin < 64) _mm_pause(); else
#endif
            std::this_thread::yield();
        }
        if (slot_copied[(size_t) s].load(std::memory_order_acquire) != k) {
            failed = true;
            break;
        }
        const LoadItem& it = items[order[(size_t) k]];
        res.dma_issued = true;
        const bool is_tail = (B == 1) || (k % B == B - 1) || (k == N - 1);
        const void* const copy_src = stage_base + (size_t) s * stride + slot_head[(size_t) s];
        const bool can_barrier = (cfg.use_barrier_ev && ops.copy_async_nodone != nullptr && ops.event_record != nullptr);
        const bool copy_ok = is_tail
            ? (can_barrier
                   ? (ops.copy_async_nodone(it.dst_ptr, copy_src, it.bytes, ops.ctx) &&
                      ops.event_record(res.events[(size_t) s], ops.ctx))
                   : ops.copy_async_done(it.dst_ptr, copy_src, it.bytes, res.events[(size_t) s], ops.ctx))
            : ops.copy_async_nodone(it.dst_ptr, copy_src, it.bytes, ops.ctx);   // B > 1 implies copy_async_nodone != null
        if (!copy_ok) {
            failed = true;
            break;
        }
        if (k + 1 >= F) {
            // release every COMPLETE batch whose tail is <= done_k (B == 1: exactly the old one-slot release)
            const int64_t done_k = k + 1 - F;
            while (next_rel <= N - 1) {
                const int64_t tail_k = std::min<int64_t>(next_rel - next_rel % B + B - 1, N - 1);
                if (tail_k > done_k) break;
                if (!ops.event_sync(res.events[(size_t) (tail_k % S)], ops.ctx)) {
                    failed = true;
                    break;
                }
                for (int64_t j = next_rel; j <= tail_k; ++j)
                    slot_ticket[(size_t) (j % S)].store(j + S, std::memory_order_release);
                next_rel = tail_k + 1;
            }
            if (failed) break;
        }
    }
    if (failed) {
        abort_flag.store(true, std::memory_order_release);
        tg.join_workers();
        return LoadStatus::Error;
    }
    if (!ops.stream_sync(ops.ctx)) {
        abort_flag.store(true, std::memory_order_release);
        tg.join_workers();
        return LoadStatus::Error;
    }
    res.dma_issued = false;
    tg.join_workers();
    stats.sync_batch = B;
    stats.items_loaded = items.size();
    for (const LoadItem& it : items) stats.bytes_loaded += it.bytes;
    stats.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    stats.used_pipeline = true;
    stats.workers = W;
    stats.stage_slots = S;
    stats.used_direct_io = direct;
    stats.used_overlapped_io = false;
    stats.read_calls = items.size();
    stats.h2d_calls = items.size();
    stats.coalesced_groups = 0;
    stats.io_mode_tag = cached_rf ? "cached_rf" : (direct ? "direct" : "mmap");
    return LoadStatus::Ok;
}

}  // namespace archi_own::cache_loader_b70
