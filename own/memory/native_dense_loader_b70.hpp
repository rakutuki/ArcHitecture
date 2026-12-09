// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/native_dense_loader_b70.hpp - ArcHitecture M7-3 (Track A): the startup upload of the native dense
// projections (GDN / QSA / shared-expert matrices, the Q8_0 hyper-connection copies) as a parallel pipeline.
// Header only, C++20.  Host code only: every GPU / allocator call goes through DenseLoaderOps, so the tests drive it
// with mocks and the engine passes strata::gpu.  No engine header is included.
//
// Part 1 - pure planning helpers (names and layer numbers), the same rules native_dense.cpp had inline.
// Part 2 - run_parallel_load.  What is the same as the serial upload: WHICH bytes land WHERE (the caller allocated every
// destination on its own thread, in the GGUF scan order, before this runs) and the post-op (the Q6_K / Q8_0 row
// rewrite) that follows a tensor's last byte on the same in-order queue.  Only the reads and the host->device copies
// are pipelined, so the VRAM contents are bit-identical.
//
// Protocol (lock-free, cannot deadlock): chunks are numbered in (shard, file offset) order and never cross a tensor.
// S pinned staging slots; chunk k uses slot k % S.  Worker threads (each with its own file handle per shard on
// Windows: a synchronous handle is never shared) fill slot k % S once its ticket reads k and publish filled[s] = k.
// The main thread - the only one that touches the GPU API - issues the copy of chunk k (with an event kept on the slot),
// decrements the tensor's remaining-chunk count, enqueues the post-op when it reaches zero, and then, F <= S-1 chunks
// behind, waits ONLY on the event of the slot it hands back (ticket = k + S).  A worker holding chunk j waits on the
// release of j - S, which main does after issuing chunk j - S + F - 1 < j, so by induction nothing waits forever.
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI   // wingdi.h's ERROR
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

#include "prefill_stager_b70.hpp"

namespace archi_own::dense_loader_b70 {

// ---- Part 1: planning helpers --------------------------------------------------------------------------------------

inline bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/// The block index of "blk.N.<rest>"; -1 when `name` is not a block tensor (no number after "blk.").
inline long layer_index_of(std::string_view name) {
    if (name.substr(0, 4) != "blk." || name.size() <= 4 || name[4] < '0' || name[4] > '9') return -1;
    long l = 0;
    for (size_t i = 4; i < name.size() && name[i] >= '0' && name[i] <= '9'; ++i) {
        l = l * 10 + (name[i] - '0');
        if (l > 1000000) return -1;
    }
    return l;
}

/// set_layer_range: every non-block tensor is in range; -1 bounds mean every layer.
inline bool in_layer_range(std::string_view name, int lb, int le) {
    if (lb < 0 || name.substr(0, 4) != "blk.") return true;
    const long l = layer_index_of(name);
    return l >= lb && l < le;
}

/// The layers' hyper-connection down / up projections ("blk.N.hc_{attn,ffn}_{down,up}.weight").
inline bool hc_side_tensor_name(std::string_view name) {
    if (name.substr(0, 4) != "blk.") return false;
    for (std::string_view suffix : {std::string_view(".hc_attn_down.weight"), std::string_view(".hc_attn_up.weight"),
                                    std::string_view(".hc_ffn_down.weight"), std::string_view(".hc_ffn_up.weight")})
        if (ends_with(name, suffix)) return true;
    return false;
}

/// ARCHI_HC_Q8's tensors: the side names plus the final mixer's.
inline bool hc_q8_tensor_name(std::string_view name) {
    return name == "output_hc_down.weight" || name == "output_hc_up.weight" || hc_side_tensor_name(name);
}

/// The dense projections the native kernels serve, by name and GGUF type: the GDN / QSA / shared-expert matrices, and
/// blk.1.ple_key.weight (Q2_0, IQ3_XXS, IQ4_XS or Q8_0) when `include_ple_key`.  The kernel's own support for the type
/// is a separate question (servable_dense_tensor).
inline bool eligible_dense_tensor(std::string_view name, int gguf_type, bool include_ple_key) {
    if (name.substr(0, 4) != "blk.") return false;
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (gguf_type == 42 || gguf_type == 18 || gguf_type == 23 || gguf_type == 8);
    for (std::string_view suffix :
         {std::string_view(".attn_qkv.weight"), std::string_view(".attn_gate.weight"),
          std::string_view(".ssm_out.weight"), std::string_view(".attn_q.weight"), std::string_view(".attn_k.weight"),
          std::string_view(".attn_v.weight"), std::string_view(".attn_output.weight"),
          std::string_view(".ffn_gate_shexp.weight"), std::string_view(".ffn_up_shexp.weight"),
          std::string_view(".ffn_down_shexp.weight")})
        if (ends_with(name, suffix)) return true;
    return false;
}

/// eligible and the native kernel reads this GGUF type (`native_mmvq_ok` = native_mmvq_supported(type)).
inline bool servable_dense_tensor(std::string_view name, int gguf_type, bool native_mmvq_ok, bool include_ple_key) {
    return native_mmvq_ok && eligible_dense_tensor(name, gguf_type, include_ple_key);
}

// ---- Part 2: the parallel loader -----------------------------------------------------------------------------------

struct ShardFile {
    std::string path;                    ///< UTF-8
    const uint8_t* mmap_base = nullptr;  ///< the shard's mapping (the fallback source)
    size_t mmap_size = 0;
};

struct DenseLoadJob {
    uint32_t job_index = 0;    ///< the caller's id, passed back to enqueue_post_op
    uint32_t shard_id = 0;     ///< index into the ShardFile vector
    uint64_t file_offset = 0;  ///< absolute offset of the tensor's bytes in the shard file
    uint64_t bytes = 0;
    void* dst_dev = nullptr;   ///< the tensor's device allocation, made by the caller
    uint8_t post_op = 0;       ///< 0 none, 1 Q6_K rows, 2 Q8_0 rows (meaning is the caller's; != 0 triggers the callback)
};

struct DenseLoaderConfig {
    size_t chunk_bytes = 4 * 1024 * 1024;
    size_t ring_slots = 16;
    size_t num_workers = 4;
    /// M7-6d: ReadFile (4 MiB sequential NVMe bursts) beats mmap by -378 ms on GGUF dense weights when experts.bin
    /// evicts GGUF pages from OS Standby List; ARCHI_DENSE_LOADER_IO=mmap remains selectable.
    bool prefer_direct_readfile = true;
    bool use_nt_copy = true;
    /// M7-4 (A5b): FILE_FLAG_NO_BUFFERING reads (4 KiB-aligned offset / length / 4 KiB-aligned slot, the head bytes skipped)
    /// instead of the cached sequential-scan reads.  Off unless the caller asks; a failed open or read falls back to mmap.
    bool unbuffered = false;
    /// M7-6d: inline post-op overlaps GPU row rewrites with ReadFile I/O of subsequent chunks (faster than end-batching).
    bool batch_post_ops_at_end = false;
    /// M7-6c: issue Windows PrefetchVirtualMemory ahead of mmap workers when mmap path is chosen.
    bool prefetch_mmap = true;
    /// M7-6d: allocate all S staging slots in one contiguous pinned slab (1 WDDM pin instead of S; opt-in by engine callers).
    bool contiguous_slab = false;
    /// M7-7 A-1: one completion event per `sync_batch` copies (needs ops.copy_h2d_async_nodone + the event pool; the queue
    /// is in-order).  1 = one event per copy (unchanged).  Clamped so that F + B - 1 <= S (see run_parallel_load).
    /// ARCHI_DENSE_LOADER_SYNC_BATCH (1..8) overrides.
    int sync_batch = 1;
    /// M7-8 A1: copies in flight (F).  0 = automatic (S/2 for S >= 8, else S-2).  Clamped to 1..S-1; the sync batch is then
    /// clamped so that F + B - 1 <= S.  ARCHI_DENSE_LOADER_INFLIGHT (1..64) overrides.
    size_t max_inflight = 0;
    /// M7-8 A1 kill-switches: false / true restore the M7-7 behaviour (SetFilePointerEx + SEQUENTIAL_SCAN handle; 20 us
    /// sleeps in the spin loops).  ARCHI_DENSE_LOADER_POSREAD=0, ARCHI_DENSE_LOADER_SPIN_SLEEP=1.
    bool positional_read = true;
    bool spin_sleep = false;
    /// M7-7 A-1: borrowed startup staging (startup_staging_pool_b70).  Used only when large enough and never
    /// freed / destroyed here.  slab >= S * slot_stride + slot_align; events >= S (needs ops.copy_h2d_async_ev).
    void* borrowed_slab = nullptr;
    size_t borrowed_slab_bytes = 0;
    const uint64_t* borrowed_events = nullptr;
    size_t borrowed_event_count = 0;
};

/// ARCHI_DENSE_LOADER_WORKERS, _SLOTS, _CHUNK_MIB (1..16), _SYNC_BATCH (1..8), _IO=readfile|mmap over `cfg`.
inline void apply_env(DenseLoaderConfig& cfg) {
    auto number = [](const char* name, size_t lo, size_t hi, size_t& out) {
        const char* v = archi::env::get(name);
        if (v == nullptr || *v == 0) return;
        char* end = nullptr;
        const long long n = std::strtoll(v, &end, 10);
        if (end != v && n >= (long long) lo) out = (size_t) std::min<long long>(n, (long long) hi);
    };
    number("ARCHI_DENSE_LOADER_WORKERS", 1, 16, cfg.num_workers);
    number("ARCHI_DENSE_LOADER_INFLIGHT", 1, 64, cfg.max_inflight);
    number("ARCHI_DENSE_LOADER_SLOTS", 2, 64, cfg.ring_slots);
    {
        size_t mib = 0, sb = 0;
        number("ARCHI_DENSE_LOADER_CHUNK_MIB", 1, 16, mib);
        if (mib != 0) cfg.chunk_bytes = mib * 1024 * 1024;
        number("ARCHI_DENSE_LOADER_SYNC_BATCH", 1, 8, sb);
        if (sb != 0) cfg.sync_batch = (int) sb;
    }
    if (const char* v = archi::env::get("ARCHI_DENSE_LOADER_POSREAD")) {
        if (*v == '0') cfg.positional_read = false;
        else if (*v == '1') cfg.positional_read = true;
    }
    if (const char* v = archi::env::get("ARCHI_DENSE_LOADER_SPIN_SLEEP")) {
        if (*v == '0') cfg.spin_sleep = false;
        else if (*v == '1') cfg.spin_sleep = true;
    }
    if (const char* ub = archi::env::get("ARCHI_DENSE_LOADER_UNBUF")) {
        if (*ub == '0') cfg.unbuffered = false;
        else if (*ub == '1') cfg.unbuffered = true;
    }
    if (const char* io = archi::env::get("ARCHI_DENSE_LOADER_IO")) {
        if (std::string_view(io) == "mmap") cfg.prefer_direct_readfile = false;
        else if (std::string_view(io) == "readfile") cfg.prefer_direct_readfile = true;
    }
}

/// The calls the loader makes outside host memory.  `ctx` is the first argument of each.  Only the calling thread uses
/// them (the workers never do).
struct DenseLoaderOps {
    void* (*alloc_host)(void* ctx, size_t bytes) = nullptr;   ///< pinned; null: failed
    void (*free_host)(void* ctx, void* ptr) = nullptr;
    /// Queues host->device on the in-order compute queue and records an event marking it.
    bool (*copy_h2d_async)(void* ctx, void* dst_dev, const void* src_host, size_t bytes, uint64_t* out_event_handle) = nullptr;
    bool (*wait_event)(void* ctx, uint64_t event_handle) = nullptr;
    void (*release_event)(void* ctx, uint64_t event_handle) = nullptr;
    /// After the job's last chunk copy was queued, on the same queue (so it sees all of the job's bytes).
    bool (*enqueue_post_op)(void* ctx, uint32_t job_index) = nullptr;
    bool (*wait_queue)(void* ctx) = nullptr;
    /// M7-6c optional reusable event pool (eliminates per-chunk zeEventCreate/zeEventDestroy syscalls).
    /// When all three are non-null, S events are allocated once up front and reused across every chunk.
    uint64_t (*event_create)(void* ctx) = nullptr;
    void (*event_destroy)(void* ctx, uint64_t event_handle) = nullptr;
    bool (*copy_h2d_async_ev)(void* ctx, void* dst_dev, const void* src_host, size_t bytes, uint64_t event_handle) = nullptr;
    /// M7-7 A-1 (optional): the same copy on the same in-order queue without recording any event.
    bool (*copy_h2d_async_nodone)(void* ctx, void* dst_dev, const void* src_host, size_t bytes) = nullptr;
    void* ctx = nullptr;
};

struct DenseLoadStats {
    size_t jobs_loaded = 0;
    size_t chunks_loaded = 0;
    uint64_t total_bytes = 0;
    double elapsed_s = 0.0;
    bool used_readfile = false;
    size_t workers = 0;
    size_t slots = 0;
    int sync_batch = 1;            ///< M7-7: effective event batch
    size_t max_inflight = 0;       ///< M7-8: effective copies in flight (F)
    bool used_borrowed_slab = false;
    bool used_borrowed_events = false;
};

/// M7-8 A1: run_parallel_load ends with ops.wait_queue on the in-order compute queue, so a caller's own trailing
/// compute.wait() is redundant after an Ok run that moved chunks.  ARCHI_DENSE_LOADER_KEEP_WAIT=1 keeps it (kill-switch).
inline bool skip_redundant_wait(const DenseLoadStats& st) {
    const char* v = archi::env::get("ARCHI_DENSE_LOADER_KEEP_WAIT");
    if (v != nullptr && *v == '1') return false;
    return st.chunks_loaded > 0;
}


/// Ok: every job is in VRAM (post-ops queued, the queue drained).  Fallback: nothing that matters was started (bad
/// input, no staging memory, no threads); Error: a copy / wait failed - some destinations may be written, and the
/// caller redoes ALL jobs with its serial path (which rewrites each destination from the file).
enum class DenseLoadStatus { Ok, Fallback, Error };

namespace detail {

struct Chunk {
    uint32_t pos;          ///< index of the job in the caller's vector
    uint32_t shard;
    uint64_t file_offset;
    uint64_t dst_offset;
    uint64_t len;
};

#ifdef _WIN32
inline std::wstring widen(const std::string& utf8) {
    if (utf8.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int) utf8.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t) n, L'\0');
    if (::MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int) utf8.size(), w.data(), n) != n) return {};
    return w;
}
#endif

/// One worker's own handles, one per shard it touched (opened lazily, closed on every exit path).  Elsewhere than
/// Windows (or with the direct read off) it holds nothing and read() reports "use the mapping".
struct WorkerFiles {
#ifdef _WIN32
    const std::vector<ShardFile>& shards;
    std::vector<HANDLE> handles;
    std::vector<char> tried;
    bool unbuffered;
    bool positional;
    WorkerFiles(const std::vector<ShardFile>& s, bool direct, bool unbuf = false, bool posread = true)
        : shards(s), handles(direct ? s.size() : 0, INVALID_HANDLE_VALUE), tried(direct ? s.size() : 0, 0),
          unbuffered(unbuf), positional(posread) {}
    ~WorkerFiles() {
        for (HANDLE h : handles)
            if (h != INVALID_HANDLE_VALUE) ::CloseHandle(h);
    }
    /// Unbuffered: reads [offset rounded down to 4 KiB, ...) into `dst` (4 KiB-aligned, room for len + 8 KiB); the chunk's
    /// bytes start `head` bytes into `dst`.  A short read at the end of the file is complete once head + len are in.
    static bool read_unbuffered(HANDLE h, uint64_t offset, uint8_t* dst, size_t len, size_t& head) {
        const uint64_t aligned_off = offset & ~uint64_t{4095};
        head = (size_t) (offset - aligned_off);
        const size_t need = head + len;
        const size_t aligned_len = (need + 4095) & ~size_t{4095};
        LARGE_INTEGER at;
        at.QuadPart = (LONGLONG) aligned_off;
        if (!::SetFilePointerEx(h, at, nullptr, FILE_BEGIN)) return false;
        size_t done = 0;
        while (done < aligned_len) {
            const DWORD want = (DWORD) (std::min<size_t>)(aligned_len - done, (size_t) 32 << 20);
            DWORD got = 0;
            if (!::ReadFile(h, dst + done, want, &got, nullptr)) return false;
            if (got == 0) return done >= need;   // never loop on a zero-byte read
            done += got;
            if (got < want) break;               // the end of the file
        }
        return done >= need;
    }
    bool read(uint32_t shard, uint64_t offset, uint8_t* dst, size_t len, size_t& head) {
        head = 0;
        if (shard >= handles.size()) return false;
        if (!tried[shard]) {
            tried[shard] = 1;
            const std::wstring w = widen(shards[shard].path);
            if (!w.empty())
                handles[shard] = unbuffered
                    ? ::CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr)
                    // M7-8: no SEQUENTIAL_SCAN (it thrashes the cache manager across parallel handles)
                    : positional
                        ? ::CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)
                        : ::CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        }
        HANDLE h = handles[shard];
        if (h == INVALID_HANDLE_VALUE) return false;
        if (unbuffered) return read_unbuffered(h, offset, dst, len, head);
        if (!positional) {   // M7-7 behaviour (kill-switch)
            LARGE_INTEGER at;
            at.QuadPart = (LONGLONG) offset;
            if (!::SetFilePointerEx(h, at, nullptr, FILE_BEGIN)) return false;
            size_t done = 0;
            while (done < len) {
                const DWORD want = (DWORD) (std::min<size_t>)(len - done, (size_t) 1u << 30);
                DWORD got = 0;
                if (!::ReadFile(h, dst + done, want, &got, nullptr) || got == 0) return false;
                done += got;
            }
            return true;
        }
        size_t done = 0;
        while (done < len) {   // a short read is not the end: read until every byte of the chunk is here
            const DWORD want = (DWORD) (std::min<size_t>)(len - done, (size_t) 1u << 30);
            DWORD got = 0;
            // M7-8: positional read on a synchronous handle (OVERLAPPED carries only the offset; no SetFilePointerEx)
            const uint64_t at = offset + done;
            OVERLAPPED ov{};
            ov.Offset = (DWORD) (at & 0xFFFFFFFFu);
            ov.OffsetHigh = (DWORD) (at >> 32);
            if (!::ReadFile(h, dst + done, want, &got, &ov) || got == 0) return false;
            done += got;
        }
        return true;
    }
#else
    WorkerFiles(const std::vector<ShardFile>&, bool, bool = false, bool = true) {}
    bool read(uint32_t, uint64_t, uint8_t*, size_t, size_t& head) { head = 0; return false; }
#endif
};

inline void cpu_pause_hint() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

struct Slot {
    void* raw = nullptr;
    uint8_t* ptr = nullptr;
    bool has_event = false;
    bool has_pool_event = false;
    uint64_t event = 0;
    uint64_t pool_event = 0;
    size_t head = 0;   ///< the chunk's first byte is ptr + head (unbuffered reads); written before filled[], read after
};

/// Pinned staging buffers and their in-flight copy events: freed ONLY after all workers have joined (WorkerGuard is
/// declared after the shared atomics and after SlotResources, so C++ reverse destruction runs ~WorkerGuard() first,
/// then destroys the shared ticket/filled/atomics, then ~SlotResources() drains events/queue and frees pinned RAM).
struct SlotResources {
    const DenseLoaderOps& ops;
    void* slab_raw = nullptr;   // M7-6d: single contiguous pinned slab for all S slots (1 alloc_host instead of S)
    bool owns_pool_events = true;   // M7-7: false when the pool events are borrowed (never destroyed here)
    std::vector<Slot> slots;
    explicit SlotResources(const DenseLoaderOps& o) : ops(o) {}
    SlotResources(const SlotResources&) = delete;
    SlotResources& operator=(const SlotResources&) = delete;
    ~SlotResources() {
        for (Slot& s : slots) {
            if (s.has_event) {
                (void) ops.wait_event(ops.ctx, s.event);
                if (!s.has_pool_event && ops.release_event != nullptr) ops.release_event(ops.ctx, s.event);
                s.has_event = false;
            }
        }
        (void) ops.wait_queue(ops.ctx);   // a copy still reading a staging buffer must end before it is freed
        for (Slot& s : slots) {
            if (s.has_pool_event && owns_pool_events && ops.event_destroy != nullptr) {
                ops.event_destroy(ops.ctx, s.pool_event);
            }
            s.has_pool_event = false;
            s.pool_event = 0;
            if (s.raw != nullptr) ops.free_host(ops.ctx, s.raw);
        }
        if (slab_raw != nullptr) {
            ops.free_host(ops.ctx, slab_raw);
            slab_raw = nullptr;
        }
    }
};

struct WorkerGuard {
    std::atomic<bool>& stop;
    std::vector<std::thread> threads;
    explicit WorkerGuard(std::atomic<bool>& s) : stop(s) {}
    WorkerGuard(const WorkerGuard&) = delete;
    WorkerGuard& operator=(const WorkerGuard&) = delete;
    void join_all() {
        stop.store(true, std::memory_order_release);
        for (std::thread& t : threads)
            if (t.joinable()) t.join();
        threads.clear();
    }
    ~WorkerGuard() { join_all(); }
};

}  // namespace detail

inline DenseLoadStatus run_parallel_load(const std::vector<ShardFile>& shards, const std::vector<DenseLoadJob>& jobs,
                                         const DenseLoaderConfig& cfg, const DenseLoaderOps& ops, DenseLoadStats& stats,
                                         std::string* why = nullptr) {
    stats = DenseLoadStats{};
    auto fallback = [&](const char* m) {
        if (why != nullptr) *why = m;
        return DenseLoadStatus::Fallback;
    };
    const auto t0 = std::chrono::steady_clock::now();
    if (jobs.empty()) return DenseLoadStatus::Ok;
    const bool borrowed_ev_given = (cfg.borrowed_events != nullptr && cfg.borrowed_event_count >= 2 &&
                                    ops.copy_h2d_async_ev != nullptr);
    const bool use_event_pool =
        ((ops.event_create != nullptr && ops.event_destroy != nullptr && ops.copy_h2d_async_ev != nullptr) ||
         borrowed_ev_given);
    const bool has_legacy_copy = (ops.copy_h2d_async != nullptr && ops.release_event != nullptr);
    if (ops.alloc_host == nullptr || ops.free_host == nullptr || ops.wait_event == nullptr || ops.wait_queue == nullptr ||
        (!use_event_pool && !has_legacy_copy))
        return fallback("incomplete ops");

    // validate before anything starts: the shard, the span inside the shard, the destination.
    // Shards with mmap_base == nullptr (e.g. MTP raw files) require direct ReadFile; mmap shards follow cfg.
    bool any_missing_mmap = false;
    uint64_t max_bytes = 0, total_bytes = 0;
    for (const DenseLoadJob& j : jobs) {
        if (j.bytes == 0) continue;
        if (j.shard_id >= shards.size() || j.dst_dev == nullptr ||
            j.file_offset > shards[j.shard_id].mmap_size || j.bytes > shards[j.shard_id].mmap_size - j.file_offset)
            return fallback("a job lies outside its shard");
        if (shards[j.shard_id].mmap_base == nullptr) {
            if (shards[j.shard_id].path.empty()) return fallback("a job has neither mmap nor file path");
            any_missing_mmap = true;
        }
        if (j.post_op != 0 && ops.enqueue_post_op == nullptr) return fallback("post-op without a callback");
        max_bytes = std::max(max_bytes, j.bytes);
        total_bytes += j.bytes;
    }
    const bool direct = cfg.prefer_direct_readfile || any_missing_mmap;

    // chunk size: no bigger than the biggest tensor (rounded to 4 KiB), never under 64 KiB
    size_t chunk = std::max<size_t>(cfg.chunk_bytes, 64 * 1024);
    chunk = (chunk + 4095) & ~size_t{4095};
    if (max_bytes != 0 && max_bytes < chunk) chunk = (size_t) ((max_bytes + 4095) & ~uint64_t{4095});

    // the plan: (shard, file offset) order, each tensor cut inside its own bounds
    std::vector<uint32_t> order;
    for (uint32_t i = 0; i < jobs.size(); ++i)
        if (jobs[i].bytes != 0) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (jobs[a].shard_id != jobs[b].shard_id) return jobs[a].shard_id < jobs[b].shard_id;
        return jobs[a].file_offset < jobs[b].file_offset;
    });
    std::vector<detail::Chunk> chunks;
    std::vector<uint64_t> remaining(jobs.size(), 0);
    for (uint32_t pos : order) {
        const DenseLoadJob& j = jobs[pos];
        for (uint64_t at = 0; at < j.bytes; at += chunk) {
            const uint64_t len = std::min<uint64_t>(chunk, j.bytes - at);
            chunks.push_back({pos, j.shard_id, j.file_offset + at, at, len});
            ++remaining[pos];
        }
    }
    const int64_t N = (int64_t) chunks.size();
    if (N == 0) {   // only empty tensors
        stats.jobs_loaded = jobs.size();
        return DenseLoadStatus::Ok;
    }

    detail::SlotResources sres(ops);
    size_t S = std::clamp<size_t>(cfg.ring_slots, 2, 64);
    S = std::min<size_t>(S, (size_t) std::max<int64_t>(N, 2));
    sres.slots.resize(S);
    size_t made = 0;
    // unbuffered reads: each slot is 4 KiB-aligned and has room for the head (< 4 KiB) and the rounded-up tail
    const bool unbuf = direct && cfg.unbuffered;
    const size_t slot_align = unbuf ? 4096 : 64;
    const size_t slot_extra = unbuf ? 2 * 4096 : 0;
    const size_t slot_stride = (chunk + slot_extra + slot_align - 1) & ~(slot_align - 1);
    // M7-7: a borrowed slab that is big enough replaces every allocation here (never freed by this function)
    bool slab_borrowed = false;
    if (cfg.borrowed_slab != nullptr && S >= 2 && slot_stride <= ((size_t) -1 - slot_align) / S &&
        cfg.borrowed_slab_bytes >= S * slot_stride + slot_align) {
        uint8_t* base = reinterpret_cast<uint8_t*>(
            (reinterpret_cast<uintptr_t>(cfg.borrowed_slab) + slot_align - 1) & ~(uintptr_t) (slot_align - 1));
        for (size_t i = 0; i < S; ++i) sres.slots[i].ptr = base + i * slot_stride;
        made = S;
        slab_borrowed = true;
        stats.used_borrowed_slab = true;
    }
    // M7-6d: allocate all S staging slots in a single pinned slab (1 WDDM pin instead of S); fall back per-slot if refused
    if (made == 0 && cfg.contiguous_slab && S >= 2 && slot_stride <= ((size_t) -1 - slot_align) / S) {
        void* slab = ops.alloc_host(ops.ctx, S * slot_stride + slot_align);
        if (slab != nullptr) {
            sres.slab_raw = slab;
            uint8_t* base = reinterpret_cast<uint8_t*>(
                (reinterpret_cast<uintptr_t>(slab) + slot_align - 1) & ~(uintptr_t) (slot_align - 1));
            for (size_t i = 0; i < S; ++i) sres.slots[i].ptr = base + i * slot_stride;
            made = S;
        }
    }
    if (made == 0) {
        const size_t per_extra = unbuf ? 2 * 4096 + 4096 : 64;
        for (; made < S; ++made) {
            void* raw = ops.alloc_host(ops.ctx, chunk + per_extra);
            if (raw == nullptr) break;
            sres.slots[made].raw = raw;
            sres.slots[made].ptr = reinterpret_cast<uint8_t*>(
                (reinterpret_cast<uintptr_t>(raw) + slot_align - 1) & ~(uintptr_t) (slot_align - 1));
        }
    }
    if (made < 2) return fallback("no pinned staging memory");   // ~SlotResources frees what was made
    S = made;
    sres.slots.resize(S);
    (void) slab_borrowed;
    bool pool_ready = false;
    if (use_event_pool) {
        pool_ready = true;
        if (borrowed_ev_given && cfg.borrowed_event_count >= S) {
            // M7-7: borrowed events (never destroyed here); a zero handle makes the table unusable -> own events
            sres.owns_pool_events = false;
            for (size_t s = 0; s < S; ++s) {
                if (cfg.borrowed_events[s] == 0) {
                    pool_ready = false;
                    break;
                }
                sres.slots[s].pool_event = cfg.borrowed_events[s];
                sres.slots[s].has_pool_event = true;
            }
            if (pool_ready) stats.used_borrowed_events = true;
            else {
                for (size_t s = 0; s < S; ++s) {
                    sres.slots[s].has_pool_event = false;
                    sres.slots[s].pool_event = 0;
                }
                sres.owns_pool_events = true;
                pool_ready = true;
            }
        }
        if (!stats.used_borrowed_events) {
            if (ops.event_create == nullptr || ops.event_destroy == nullptr) {
                pool_ready = false;
            } else {
                for (size_t s = 0; s < S; ++s) {
                    const uint64_t ev = ops.event_create(ops.ctx);
                    if (ev == 0) {
                        pool_ready = false;
                        break;
                    }
                    sres.slots[s].pool_event = ev;
                    sres.slots[s].has_pool_event = true;
                }
            }
        }
        if (!pool_ready) {
            for (size_t s = 0; s < S; ++s) {
                if (sres.slots[s].has_pool_event) {
                    if (sres.owns_pool_events && ops.event_destroy != nullptr)
                        ops.event_destroy(ops.ctx, sres.slots[s].pool_event);
                    sres.slots[s].has_pool_event = false;
                    sres.slots[s].pool_event = 0;
                }
            }
            if (!has_legacy_copy) return fallback("cannot allocate reusable events");
        }
    }
    if (!pool_ready && !has_legacy_copy) return fallback("no copy events available");   // Audit #5
    // copies in flight; F <= S-1 (M7-8: configurable; the automatic value leaves slots for the workers)
    const int64_t F = (cfg.max_inflight > 0)
                          ? std::clamp<int64_t>((int64_t) cfg.max_inflight, 1, (int64_t) S - 1)
                          : ((S >= 8) ? std::clamp<int64_t>((int64_t) S / 2, 2, (int64_t) S - 2)
                                      : std::max<int64_t>(1, (int64_t) S - 2));
    stats.max_inflight = (size_t) F;
    // M7-7 A-1 batched events.  Chunk batch b = [b*B, min(b*B+B, N)); only the LAST copy of a batch records the pool event
    // (the others go through copy_h2d_async_nodone) and a whole batch's slots are handed back together after that one
    // event was waited on (in-order queue: the tail is done => every earlier copy is).  Deadlock bound (same induction as
    // the header): main, blocked on chunk m, needs the release of m - S, whose tail t <= m - S + B - 1 is waited on
    // after issuing t + F - 1 <= m - S + B + F - 2 < m  <=>  F + B - 1 <= S.  With F = S - 2 this allows B <= 3.
    int64_t B = 1;
    if (pool_ready && ops.copy_h2d_async_nodone != nullptr)
        B = std::clamp<int64_t>((int64_t) cfg.sync_batch, 1, std::min<int64_t>(F, (int64_t) S - F + 1));
    stats.sync_batch = (int) B;

    std::vector<std::atomic<int64_t>> ticket(S), filled(S);
    for (size_t s = 0; s < S; ++s) {
        ticket[s].store((int64_t) s, std::memory_order_relaxed);
        filled[s].store(-1, std::memory_order_relaxed);
    }
    std::atomic<bool> stop{false};
    std::atomic<int64_t> next_k{0};
    std::atomic<size_t> direct_chunks{0};
    std::atomic<bool> read_failed{false};
    const int64_t Si = (int64_t) S;

    // Declared AFTER all shared atomics/vectors & SlotResources so ~WorkerGuard() joins every worker BEFORE anything
    // captured by reference is destroyed (zero UAF on normal return, error return, or exception).
    detail::WorkerGuard wguard(stop);
#ifdef _WIN32
    // M7-6c: dedicated PrefetchVirtualMemory helper for mmap path (coalesces contiguous chunks into batches).
    if (!direct && cfg.prefetch_mmap) {
        using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
        HMODULE k32 = ::GetModuleHandleW(L"kernel32.dll");
        auto pvm = k32 ? reinterpret_cast<PrefetchFn>(::GetProcAddress(k32, "PrefetchVirtualMemory")) : nullptr;
        if (pvm != nullptr) {
            try {
                wguard.threads.emplace_back([&, pvm]() {
                    try {
                        HANDLE proc = ::GetCurrentProcess();
                        std::vector<WIN32_MEMORY_RANGE_ENTRY> batch;
                        batch.reserve(64);
                        for (int64_t k = 0; k < N && !stop.load(std::memory_order_acquire);) {
                            batch.clear();
                            while (k < N && batch.size() < 64 && !stop.load(std::memory_order_acquire)) {
                                const detail::Chunk& c = chunks[(size_t) k];
                                const ShardFile& sh = shards[c.shard];
                                if (sh.mmap_base != nullptr && c.file_offset <= sh.mmap_size &&
                                    c.len <= sh.mmap_size - c.file_offset) {
                                    uint8_t* addr = const_cast<uint8_t*>(sh.mmap_base + c.file_offset);
                                    size_t len = (size_t) c.len;
                                    // coalesce adjacent chunks in the same shard
                                    while (k + 1 < N) {
                                        const detail::Chunk& nx = chunks[(size_t) (k + 1)];
                                        if (nx.shard != c.shard || nx.file_offset != c.file_offset + len ||
                                            len + nx.len > (64u << 20))
                                            break;
                                        len += (size_t) nx.len;
                                        ++k;
                                    }
                                    batch.push_back(WIN32_MEMORY_RANGE_ENTRY{addr, len});
                                }
                                ++k;
                            }
                            if (!batch.empty() && !stop.load(std::memory_order_acquire))
                                (void) pvm(proc, (ULONG_PTR) batch.size(), batch.data(), 0);
                        }
                    } catch (...) {
                    }
                });
            } catch (...) {
            }
        }
    }
#endif
    auto worker = [&]() {
      try {
        detail::WorkerFiles files(shards, direct, unbuf, cfg.positional_read);
        for (;;) {
            const int64_t k = next_k.fetch_add(1, std::memory_order_relaxed);
            if (k >= N || stop.load(std::memory_order_acquire)) return;
            const size_t s = (size_t) (k % Si);
            for (unsigned spin = 0; ticket[s].load(std::memory_order_acquire) != k; ++spin) {
                if (stop.load(std::memory_order_acquire)) return;
                if (spin < 64) detail::cpu_pause_hint();
                else if (spin < 256 || !cfg.spin_sleep) std::this_thread::yield();   // M7-8: no sleep_for by default
                else std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            const detail::Chunk& c = chunks[(size_t) k];
            uint8_t* dst = sres.slots[s].ptr;
            size_t head = 0;
            if (direct && files.read(c.shard, c.file_offset, dst, (size_t) c.len, head)) {
                direct_chunks.fetch_add(1, std::memory_order_relaxed);
                sres.slots[s].head = head;
            } else {
                // no handle, or a failed read: the same bytes from the mapping
                sres.slots[s].head = 0;
                const ShardFile& sh = shards[c.shard];
                if (sh.mmap_base == nullptr || c.file_offset + c.len > sh.mmap_size) {
                    read_failed.store(true, std::memory_order_release);
                    return;
                }
                archi_own::prefill_stager_b70::copy_to_pinned_b70(dst, sh.mmap_base + c.file_offset, (size_t) c.len,
                                                                  cfg.use_nt_copy);
            }
            filled[s].store(k, std::memory_order_release);
        }
      } catch (...) {
        read_failed.store(true, std::memory_order_release);   // the main thread reports it
      }
    };
    size_t W = std::clamp<size_t>(cfg.num_workers, 1, 16);
    W = std::min<size_t>(W, (size_t) N);
    size_t started_workers = 0;
    try {
        for (size_t w = 0; w < W; ++w) {
            wguard.threads.emplace_back(worker);
            ++started_workers;
        }
    } catch (...) {
        if (started_workers == 0) return fallback("cannot start workers");
    }

    auto fail = [&](const char* m) {
        if (why != nullptr) *why = m;
        return DenseLoadStatus::Error;   // ~WorkerGuard joins, then ~SlotResources drains events + queue + frees
    };
    // hands chunk kk's slot back: waits only for that slot's own copy (B == 1; slots without an event just hand back)
    auto release_slot = [&](int64_t kk, bool give) {
        detail::Slot& sl = sres.slots[(size_t) (kk % Si)];
        bool ok = true;
        if (sl.has_event) {
            ok = ops.wait_event(ops.ctx, sl.event);
            if (!sl.has_pool_event) ops.release_event(ops.ctx, sl.event);
            sl.has_event = false;
        }
        if (ok && give) ticket[(size_t) (kk % Si)].store(kk + Si, std::memory_order_release);
        return ok;
    };

    int64_t next_rel = 0;   // first chunk whose slot has not been handed back (always a batch start when B > 1)
    std::vector<uint32_t> deferred_post_ops;
    if (cfg.batch_post_ops_at_end) deferred_post_ops.reserve(jobs.size());

    for (int64_t k = 0; k < N; ++k) {
        const size_t s = (size_t) (k % Si);
        for (unsigned spin = 0; filled[s].load(std::memory_order_acquire) != k; ++spin) {
            if (read_failed.load(std::memory_order_acquire)) return fail("a shard could not be read");
            if (spin < 64) detail::cpu_pause_hint();
            else if (spin < 256 || !cfg.spin_sleep) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        const detail::Chunk& c = chunks[(size_t) k];
        const DenseLoadJob& j = jobs[c.pos];
        detail::Slot& sl = sres.slots[s];
        if (pool_ready) {
            const bool is_tail = (B == 1) || (k % B == B - 1) || (k == N - 1);
            if (is_tail) {
                if (!ops.copy_h2d_async_ev(ops.ctx, static_cast<uint8_t*>(j.dst_dev) + c.dst_offset, sl.ptr + sl.head,
                                           (size_t) c.len, sl.pool_event))
                    return fail("host->device copy failed");
                sl.has_event = true;
                sl.event = sl.pool_event;
            } else if (!ops.copy_h2d_async_nodone(ops.ctx, static_cast<uint8_t*>(j.dst_dev) + c.dst_offset,
                                                  sl.ptr + sl.head, (size_t) c.len)) {
                return fail("host->device copy failed");
            }
        } else {
            uint64_t ev = 0;
            if (!ops.copy_h2d_async(ops.ctx, static_cast<uint8_t*>(j.dst_dev) + c.dst_offset, sl.ptr + sl.head,
                                    (size_t) c.len, &ev))
                return fail("host->device copy failed");
            sl.has_event = true;
            sl.event = ev;
        }
        // only this thread counts: the chunks were read out of order, but they are queued in order
        if (--remaining[c.pos] == 0 && j.post_op != 0) {
            if (cfg.batch_post_ops_at_end) deferred_post_ops.push_back(j.job_index);
            else if (!ops.enqueue_post_op(ops.ctx, j.job_index)) return fail("post-op failed");
        }
        if (k + 1 >= F) {
            const int64_t done_k = k + 1 - F;
            if (B == 1) {
                if (!release_slot(done_k, true)) return fail("copy event failed");
                next_rel = done_k + 1;
            } else {
                // every complete batch whose tail is <= done_k: ONE event wait, then all its slots go back
                while (next_rel <= N - 1) {
                    const int64_t tail_k = std::min<int64_t>(next_rel - next_rel % B + B - 1, N - 1);
                    if (tail_k > done_k) break;
                    if (!release_slot(tail_k, false)) return fail("copy event failed");
                    for (int64_t jj = next_rel; jj <= tail_k; ++jj) ticket[(size_t) (jj % Si)].store(jj + Si, std::memory_order_release);
                    next_rel = tail_k + 1;
                }
            }
        }
    }
    // the copies not yet handed back (their events, if any, are waited on before the queue drain; nothing is reused)
    for (int64_t kk = std::max<int64_t>(0, next_rel); kk < N; ++kk)
        if (!release_slot(kk, false)) return fail("copy event failed");
    for (uint32_t jidx : deferred_post_ops)
        if (!ops.enqueue_post_op(ops.ctx, jidx)) return fail("post-op failed");
    if (!ops.wait_queue(ops.ctx)) return fail("queue wait failed");

    const size_t actual_workers = started_workers;
    wguard.join_all();
    stats.jobs_loaded = jobs.size();
    stats.chunks_loaded = (size_t) N;
    stats.total_bytes = total_bytes;
    stats.used_readfile = direct_chunks.load() != 0;
    stats.workers = actual_workers;
    stats.slots = S;
    stats.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return DenseLoadStatus::Ok;
}

}  // namespace archi_own::dense_loader_b70
