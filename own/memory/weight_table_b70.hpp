// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/weight_table_b70.hpp - ArcHitecture M7-4 (Track B2 + A2): the dense-weight loader's host side.
// Header only, C++20.  No engine header is included: the device and the pinned allocator are reached through
// WeightMemOps (function pointers plus `void* ctx`, copied by value), so the tests drive it with mocks and the
// engine passes strata::gpu.
//
// B2 - what the loader does, unchanged: the pool size and one row's code_bits from `<pack>/index.txt` (readable
//      without loading), the strict 19-field index parser, the skip-set compaction (a skipped row keeps its
//      metadata with data = nullptr and resident = false), the 3-plane segment split (codes | scales | offset) with
//      its bounds checks, and the chunked conversions Copy / Bf16High / ToF16 / WidenF16 - the f32 -> f16 one a real
//      IEEE round-to-nearest-even, the widening exact.  The result is a list of TableEntry; make_weight_ref builds
//      the engine's WeightRef from one (the type is a template parameter: this file cannot name it).
//
// A2 - double-buffered asynchronous H2D.  Two staging pairs (read buffer + converted buffer, 4096-aligned, pinned),
//      one event each.  While the converted chunk of pair s travels to the device (copy_h2d_async + event_record),
//      the CPU reads and converts the next chunk into pair s^1; a pair is reused only after its event was waited
//      on.  Before the buffers are freed, and before load() returns - on BOTH the normal and every error path (an
//      RAII guard) - both events are waited on and the stream and the device are synchronised, so every byte (the
//      BF16 hc weights NativeDense quantizes next, in particular) is visible when the caller continues.
//      ARCHI_OWN_WEIGHT_ASYNC=0 selects the old synchronous copy; a missing async / event op does so on its own.
//
// M7-6 (A3) - parallel read + convert (Windows).  With the async ops, >= 32 MiB of resident source and
//      ARCHI_OWN_WEIGHT_PARALLEL != 0, the load first tries a pipeline: the rows are cut into 4 MiB chunk jobs (same
//      element-boundary rules, same conversions, same destination bytes as the sequential loop), 4 worker threads
//      (an independent read handle per worker and file) read + convert chunk k into ring slot k % 8, and the calling
//      thread alone submits the copies and the events in chunk order (4 in flight) and recycles a slot after its event
//      was waited on.  Everything is drained (events, stream, device) before the ring is freed.  ANY failure - the
//      planning, an open, a read, an allocation - falls back to the sequential loop below, which redoes every byte
//      (the chunks are idempotent) and reports the error exactly as before.
//
// M7-7 (A-1) - LoadOptions (optional, a second load() overload; the original signature is untouched):
//      skip_final_device_sync - drops ONLY the trailing device_sync().  Every staging event is still waited on and the
//      stream is still synchronised before any staging buffer is freed or reused (Staging::drain / ParRing::drain), so the
//      pinned memory is safe; the caller promises that the next consumer is queued on the same in-order stream.
//      borrowed_slab / borrowed_events - the parallel ring uses a caller-owned pinned slab (needs
//      par_slab_bytes(chunk) = 8 slots * 3 * chunk + 4096 bytes) and >= 8 events instead of its own alloc_host /
//      event_create; they are never freed / destroyed here.  Too small: the ring allocates its own, as before.
//      ARCHI_OWN_WEIGHT_WORKERS (1..16, default 8) and ARCHI_OWN_WEIGHT_CHUNK_MIB (1..16, default 4) tune the pipeline.
//
// M7-8 (A2) - (a) the Windows reads are cached positional reads (FILE_ATTRIBUTE_NORMAL, an OVERLAPPED offset on a
//      synchronous handle, no SetFilePointerEx, no SEQUENTIAL_SCAN); ARCHI_OWN_WEIGHT_POSREAD=0 restores the M7-7 reads.
//      (b) when EVERY chunk is Conv::Copy (hc_wt's BF16 pack) the ring needs no conversion buffer: run_parallel_copy_only
//      uses 24 slots of 1 x chunk (96 MiB at 4 MiB, the same slab as the 8 x 3 x chunk ring), 12 workers, 10 copies in
//      flight, lock-free tickets (no mutex / condvar).  Same bytes to the same destinations.
//      ARCHI_OWN_WEIGHT_COPY_FAST=0 selects run_parallel again.
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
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

namespace archi_own::weight_table_b70 {

/// Source / engine form of a tensor, as tools/pack_index.py writes it (the values of strata::core::WeightKind).
inline constexpr int kKindVerbatim = 0;
inline constexpr int kKindBf16InF32 = 1;
inline constexpr int kKindF32 = 2;
inline constexpr int kKindF16InF32 = 3;

inline constexpr uint64_t kChunk = 8ull << 20;        ///< 8 MiB of SOURCE per staging round
inline constexpr uintptr_t kStageAlign = 4096;         ///< the staging buffers' alignment

/// The host side.  Every pointer receives `ctx` as its LAST argument.  Null async / event ops = synchronous load.
struct WeightMemOps {
    void* (*alloc_host)(size_t bytes, void* ctx) = nullptr;            ///< pinned; null result: refused
    void (*free_host)(void* p, void* ctx) = nullptr;
    bool (*copy_h2d)(void* dst, const void* src, size_t bytes, void* ctx) = nullptr;         ///< blocking
    bool (*copy_h2d_async)(void* dst, const void* src, size_t bytes, void* ctx) = nullptr;   ///< queued, same order as copy_h2d
    void* (*event_create)(void* ctx) = nullptr;                        ///< null result: failed
    void (*event_destroy)(void* ev, void* ctx) = nullptr;
    bool (*event_record)(void* ev, void* ctx) = nullptr;               ///< after the last queued copy
    bool (*event_sync)(void* ev, void* ctx) = nullptr;
    bool (*stream_sync)(void* ctx) = nullptr;
    bool (*device_sync)(void* ctx) = nullptr;
    const char* (*last_error)(void* ctx) = nullptr;
    /// Optional (non-Windows): ask the OS for `fd`'s bytes [off, off + bytes) ahead of the reads.
    void (*advise_willneed)(int fd, uint64_t off, uint64_t bytes, void* ctx) = nullptr;
    void* ctx = nullptr;
};

/// One tensor of the table, in the loader's own terms (the adapter turns it into the engine's WeightRef).
struct TableEntry {
    std::string name;
    bool resident = true;          ///< false: skipped, no bytes in the arena
    uint64_t dst_off = 0;          ///< offset in the arena (meaningful when resident)
    uint64_t bytes = 0;
    int64_t ne0 = 0, ne1 = 0, elements = 0;
    int kind = kKindVerbatim;
    int code_bits = 0, code_bias = 0, group_elems = 0;
    bool codebook_iq4nl = false, has_offset = false;
    uint64_t codes_bytes = 0, scales_bytes = 0, offset_bytes = 0;
    uint64_t src_off = 0, src_bytes = 0;
    int file_id = 0;
    bool scales_fp16 = false;
    int act_kind = 0;
};

struct LoadStats {
    bool started = false;          ///< the table was reset (the point after which the old one no longer stands)
    size_t tensors = 0;
    uint64_t arena_bytes = 0;
    size_t re_rounded = 0;
    uint64_t bytes_saved = 0;
    double read_ms = 0.0;
    double upload_ms = 0.0;
};

/// M7-7 (A-1) optional load() knobs; default-constructed = exactly the old behaviour.
struct LoadOptions {
    /// Skip ONLY the trailing device_sync().  Staging events and the stream are still drained before any staging memory
    /// is freed / reused.  Set it only when the next consumer is queued on the same in-order stream.
    bool skip_final_device_sync = false;
    /// Borrowed pinned staging for the parallel ring (startup_staging_pool_b70): >= par_slab_bytes(chunk) bytes / >= 8
    /// events, else the ring allocates its own.  Never freed / destroyed by load().
    void* borrowed_slab = nullptr;
    size_t borrowed_slab_bytes = 0;
    void* const* borrowed_events = nullptr;
    size_t borrowed_event_count = 0;
};

/// WeightRefT / KindT: the engine's types (fields data, bytes, ne0, ne1, elements, kind, code_bits, code_bias,
/// group_elems, codebook_iq4nl, has_offset, codes_bytes, scales_bytes, offset_bytes, src_off, src_bytes, file_id,
/// scales_fp16, act_kind, resident).  `dst_base` is the arena's base.
template <class WeightRefT, class KindT>
inline WeightRefT make_weight_ref(const TableEntry& e, const uint8_t* dst_base) {
    WeightRefT wr;
    wr.data = e.resident ? static_cast<const void*>(dst_base + e.dst_off) : nullptr;
    wr.resident = e.resident;
    wr.bytes = e.bytes;
    wr.ne0 = e.ne0;
    wr.ne1 = e.ne1;
    wr.elements = e.elements;
    wr.kind = static_cast<KindT>(e.kind);
    wr.code_bits = e.code_bits;
    wr.code_bias = e.code_bias;
    wr.group_elems = e.group_elems;
    wr.codebook_iq4nl = e.codebook_iq4nl;
    wr.has_offset = e.has_offset;
    wr.codes_bytes = e.codes_bytes;
    wr.scales_bytes = e.scales_bytes;
    wr.offset_bytes = e.offset_bytes;
    wr.src_off = e.src_off;
    wr.src_bytes = e.src_bytes;
    wr.file_id = e.file_id;
    wr.scales_fp16 = e.scales_fp16;
    wr.act_kind = e.act_kind;
    return wr;
}

// ---- exact half-precision conversions ---------------------------------------------------------------------------

/// Round-to-nearest-even f32 -> fp16 bits.  A finite value too large for fp16 saturates to inf; inf / NaN stay so.
inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    int exp = (int) rawexp - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return (uint16_t) (sign | 0x7C00u | (man ? 0x200u : 0u));   // inf, or a quiet NaN
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);                             // finite overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;                                // underflows to a signed zero
        man |= 0x800000u;                                                     // restore the implicit 1
        const uint32_t sh = (uint32_t) (14 - exp);
        uint32_t h = (man >> sh) & 0x3FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    uint16_t h = (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;                   // the carry may bump the exponent
    return h;
}

/// Exact fp16 bits -> f32, subnormals included.
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++s; }
            out = sign | ((uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

namespace detail {

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct IndexRow {
    std::string name;
    int file = 0;
    int kind = kKindVerbatim;
    uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
    int64_t ne0 = 0, ne1 = 0;
    int code_bits = 0, code_bias = 0, group_elems = 0, codebook = 0, has_offset = 0;
    uint64_t codes_bytes = 0, scales_bytes = 0, offset_bytes = 0;
    int scales_fp16 = 0;
    int act_kind = 0;
    bool raw16 = false;   ///< plan v0.3 P6: already 16-bit in the file (kinds 4/5)
};

/// How a segment's bytes are transformed on the way from the pack to the arena.
enum class Conv : int {
    Copy = 0,      ///< the bytes are already the engine form
    Bf16High = 1,  ///< f32 container holding a bf16 value: take the high 16 bits
    ToF16 = 2,     ///< f32 container holding an f16 value: a real round-to-nearest-even conversion
    WidenF16 = 3,  ///< fp16 bits to be held as f32: exact
};

/// One contiguous run of a tensor's source span with a single destination range and one transform.
struct Seg {
    uint64_t src_off = 0;   ///< relative to the row's src_off
    uint64_t src_bytes = 0;
    uint64_t dst_off = 0;   ///< relative to the row's dst_off
    uint64_t dst_bytes = 0;
    Conv conv = Conv::Copy;
};

inline const char* file_name(int id) {
    switch (id) {
        case 0: return "dense.bin";
        case 1: return "embd.bin";
        case 2: return "experts.bin";
        case 3: return "extra.bin";   // plan v0.3 P6: a native pack's float tensors that the base pack quantized
        default: return nullptr;
    }
}

/// A 64-bit seek (never the 32-bit fseek) and a full read.
inline bool read_at(std::FILE* f, uint64_t off, void* dst, size_t n, std::string& err, const char* what) {
#if defined(_WIN32)
    if (_fseeki64(f, (long long) off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
#else
    if (fseeko(f, (off_t) off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
#endif
    if (std::fread(dst, 1, n, f) != n) { err = std::string(what) + ": short read"; return false; }
    return true;
}

inline const char* lasterr(const WeightMemOps& o) { return o.last_error != nullptr ? o.last_error(o.ctx) : ""; }

/// A pack file, closed on every exit path.
struct FileGuard {
    std::FILE* f = nullptr;
    FileGuard() = default;
    FileGuard(const FileGuard&) = delete;
    FileGuard& operator=(const FileGuard&) = delete;
    ~FileGuard() { close(); }
    void close() { if (f != nullptr) { std::fclose(f); f = nullptr; } }
};

/// The two staging pairs and their events.  The destructor drains whatever is in flight BEFORE freeing the pinned
/// memory, so no exit path can free a buffer a copy is still reading.
struct Staging {
    WeightMemOps ops;          // by value
    bool async = false;
    bool issued = false;       // a queued copy was issued: the stream / device sync is owed
    bool skip_device_sync = false;   // M7-7: events + stream are still waited on; only device_sync is skipped
    void* raw[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* in[2] = {nullptr, nullptr};
    uint8_t* out[2] = {nullptr, nullptr};
    void* ev[2] = {nullptr, nullptr};
    bool inflight[2] = {false, false};

    explicit Staging(const WeightMemOps& o) : ops(o) {}
    Staging(const Staging&) = delete;
    Staging& operator=(const Staging&) = delete;
    ~Staging() { release(); }

    uint8_t* alloc_aligned(int k, size_t bytes) {
        void* p = ops.alloc_host(bytes + (size_t) kStageAlign, ops.ctx);
        raw[k] = p;
        if (p == nullptr) return nullptr;
        return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p) + (kStageAlign - 1)) & ~(kStageAlign - 1));
    }

    /// Waits for both events (when in flight), then the stream and the device.  Sets `err` for the first failure.
    bool drain(std::string* err) {
        bool ok = true;
        for (int s = 0; s < 2; ++s) {
            if (!inflight[s]) continue;
            inflight[s] = false;
            if (ops.event_sync != nullptr && !ops.event_sync(ev[s], ops.ctx)) {
                if (ok && err != nullptr) *err = std::string("event sync of a weight upload failed: ") + lasterr(ops);
                ok = false;
            }
        }
        if (issued) {
            if (ops.stream_sync != nullptr && !ops.stream_sync(ops.ctx)) {
                if (ok && err != nullptr) *err = std::string("stream sync of the weight upload failed: ") + lasterr(ops);
                ok = false;
            }
            if (!skip_device_sync && ops.device_sync != nullptr && !ops.device_sync(ops.ctx)) {
                if (ok && err != nullptr) *err = std::string("device sync of the weight upload failed: ") + lasterr(ops);
                ok = false;
            }
            issued = false;
        }
        return ok;
    }

    void release() {
        drain(nullptr);
        for (int s = 0; s < 2; ++s) {
            if (ev[s] != nullptr && ops.event_destroy != nullptr) ops.event_destroy(ev[s], ops.ctx);
            ev[s] = nullptr;
        }
        for (int k = 0; k < 4; ++k) {
            if (raw[k] != nullptr && ops.free_host != nullptr) ops.free_host(raw[k], ops.ctx);
            raw[k] = nullptr;
        }
        in[0] = in[1] = out[0] = out[1] = nullptr;
    }
};

/// The index, strictly parsed.  A malformed row is a wrong byte offset waiting to happen: refuse, never skip.
inline bool parse_index(const std::string& path, std::vector<IndexRow>& rows, uint64_t& pool, int& align,
                        std::string& err) {
    std::FILE* idx = std::fopen(path.c_str(), "rb");
    if (!idx) { err = "cannot open " + path + " (run tools/pack_index.py)"; return false; }
    FileGuard g;
    g.f = idx;
    char line[1024];
    while (std::fgets(line, sizeof line, idx)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, t = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &t) == 3) { pool = p; align = a; }
            continue;
        }
        IndexRow r;
        char name[256] = {0};
        int kind = 0;
        const int n = std::sscanf(line,
                                  "%255s %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNd64 " %" SCNd64
                                  " %d %d %d %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %d %d",
                                  name, &r.file, &kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes,
                                  &r.ne0, &r.ne1, &r.code_bits, &r.code_bias, &r.group_elems, &r.codebook,
                                  &r.has_offset, &r.codes_bytes, &r.scales_bytes, &r.offset_bytes,
                                  &r.scales_fp16, &r.act_kind);
        if (n != 19) {
            err = "index.txt: could not parse a row (" + std::to_string(n) + " of 19 fields)";
            return false;
        }
        r.name = name;
        // plan v0.3 P6: a standalone native pack stores 16-bit floats as they are in the GGUF: index kinds 4 (BF16)
        // and 5 (F16) are copied and take the engine forms of kinds 1 and 3
        if (kind == 4 || kind == 5) {
            r.raw16 = true;
            kind = kind == 4 ? kKindBf16InF32 : kKindF16InF32;
        }
        r.kind = kind;
        rows.push_back(r);
    }
    return true;
}

inline void fill_entry(TableEntry& e, const IndexRow& r, bool resident) {
    e.name = r.name;
    e.resident = resident;
    e.dst_off = r.dst_off;
    e.bytes = r.dst_bytes;
    e.ne0 = r.ne0;
    e.ne1 = r.ne1;
    e.elements = r.ne0 * (r.ne1 > 0 ? r.ne1 : 1);
    e.kind = r.kind;
    e.code_bits = r.code_bits;
    e.code_bias = r.code_bias;
    e.group_elems = r.group_elems;
    e.codebook_iq4nl = r.codebook != 0;
    e.has_offset = r.has_offset != 0;
    e.codes_bytes = r.codes_bytes;
    e.scales_bytes = r.scales_bytes;
    e.offset_bytes = r.offset_bytes;
    e.src_off = r.src_off;
    e.src_bytes = r.src_bytes;
    e.file_id = r.file;
    e.scales_fp16 = r.scales_fp16 != 0;
    e.act_kind = r.act_kind;
}

/// The segment list of one row: what its bytes are, plane by plane, in both forms.  False (and `err`) when the row's
/// numbers do not describe a layout this loader knows - the sequential loop's checks, shared with the parallel planner.
inline bool build_segments(const IndexRow& r, Seg segs[3], int& n_segs, std::string& err) {
    n_segs = 0;
    bool bad = false;
    uint64_t sum_src = 0, sum_dst = 0;
    if (r.codes_bytes != 0) {
        // A quantized tensor: codes, then scales, then the optional offset plane, each contiguous in the
        // source span in that order (pack_index.py verifies the contiguity and refuses otherwise).
        segs[n_segs++] = Seg{0, r.codes_bytes, 0, r.codes_bytes, Conv::Copy};
        if (r.scales_bytes) {
            const uint64_t src_scale_bytes = r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes;
            if (r.scales_fp16 && (r.scales_bytes % 2 || src_scale_bytes * 2 != r.scales_bytes)) {
                err = r.name + ": an fp16 scale plane of an odd byte count";
                bad = true;
            }
            segs[n_segs++] = Seg{r.codes_bytes, src_scale_bytes, r.codes_bytes, r.scales_bytes,
                                 r.scales_fp16 ? Conv::WidenF16 : Conv::Copy};
        }
        if (r.offset_bytes) {
            const uint64_t after = r.codes_bytes + (r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes);
            segs[n_segs++] = Seg{after, r.offset_bytes, r.codes_bytes + r.scales_bytes, r.offset_bytes, Conv::Copy};
        }
    } else {
        // Everything else is one run whose transform is the row's kind.  The two promoted types shrink
        // 4 B/elem to 2; the rest are already the engine form.
        Conv c = Conv::Copy;
        if (r.raw16) c = Conv::Copy;
        else if (r.kind == kKindBf16InF32) c = Conv::Bf16High;
        else if (r.kind == kKindF16InF32) c = Conv::ToF16;
        const uint64_t elems = (uint64_t) r.ne0 * (uint64_t) (r.ne1 > 0 ? r.ne1 : 1);
        if (c != Conv::Copy && (r.src_bytes != elems * 4 || r.dst_bytes != elems * 2)) {
            char buf[320];
            std::snprintf(buf, sizeof buf,
                          "%s: a promoted tensor of %llu elements is %llu B in and %llu B out, not %llu/%llu",
                          r.name.c_str(), (unsigned long long) elems, (unsigned long long) r.src_bytes,
                          (unsigned long long) r.dst_bytes, (unsigned long long) (elems * 4),
                          (unsigned long long) (elems * 2));
            err = buf;
            bad = true;
        }
        segs[n_segs++] = Seg{0, r.src_bytes, 0, r.dst_bytes, c};
    }
    for (int i = 0; i < n_segs; ++i) { sum_src += segs[i].src_bytes; sum_dst += segs[i].dst_bytes; }
    // The segment list is this loop's own idea of the layout and the ONLY thing standing between a mis-sized
    // plane and a wrong byte offset: it is checked against both recorded totals, not trusted.
    if (!bad && (sum_src != r.src_bytes || sum_dst != r.dst_bytes)) {
        char buf[360];
        std::snprintf(buf, sizeof buf,
                      "%s: the segments cover %llu/%llu B but the index says %llu/%llu - the plane layout "
                      "this loader built is not the one the index describes",
                      r.name.c_str(), (unsigned long long) sum_src, (unsigned long long) sum_dst,
                      (unsigned long long) r.src_bytes, (unsigned long long) r.dst_bytes);
        err = buf;
        bad = true;
    }
    return !bad;
}

/// ARCHI_OWN_WEIGHT_PARALLEL unset or anything but "0": on (given the async ops and >= 32 MiB).
inline bool parallel_wanted() {
    const char* v = archi::env::get("ARCHI_OWN_WEIGHT_PARALLEL");
    return !(v != nullptr && v[0] == '0');
}

inline constexpr uint64_t kParChunk = 4ull << 20;        ///< SOURCE bytes of one parallel chunk
inline constexpr size_t kParSlots = 8;                   ///< the ring
inline constexpr size_t kParInflight = 4;                ///< copies queued before the oldest one is waited on
inline constexpr int kParWorkers = 8;   // M7-8: 4 -> 8
inline constexpr size_t kCopySlots = 24;        ///< M7-8: copy-only ring (1 x chunk per slot)
inline constexpr size_t kCopyInflight = 10;
inline constexpr int kCopyWorkers = 12;
inline constexpr uint64_t kParChunkMaxMib = 16;

inline long par_env_number(const char* name, long lo, long hi, long dflt) {
    const char* v = archi::env::get(name);
    if (v == nullptr || *v == 0) return dflt;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || n < lo) return dflt;
    return (long) std::min<long long>(n, hi);
}
/// ARCHI_OWN_WEIGHT_WORKERS: 1..16, default kParWorkers.
inline int par_workers() { return (int) par_env_number("ARCHI_OWN_WEIGHT_WORKERS", 1, 16, kParWorkers); }
/// The copy-only ring's workers: the same variable, default kCopyWorkers.
inline int par_copy_workers() { return (int) par_env_number("ARCHI_OWN_WEIGHT_WORKERS", 1, 16, kCopyWorkers); }
/// ARCHI_OWN_WEIGHT_COPY_FAST != 0 (default on): the all-Copy job list takes run_parallel_copy_only.
inline bool copy_fast_wanted() {
    const char* v = archi::env::get("ARCHI_OWN_WEIGHT_COPY_FAST");
    return !(v != nullptr && v[0] == '0');
}
/// ARCHI_OWN_WEIGHT_POSREAD != 0 (default on): positional ReadFile on NORMAL handles.
inline bool posread_wanted() {
    const char* v = archi::env::get("ARCHI_OWN_WEIGHT_POSREAD");
    return !(v != nullptr && v[0] == '0');
}
/// ARCHI_OWN_WEIGHT_CHUNK_MIB: 1..16 MiB of SOURCE per parallel chunk, default 4 (a multiple of 4096: element-safe).
inline uint64_t par_chunk_bytes() {
    return (uint64_t) par_env_number("ARCHI_OWN_WEIGHT_CHUNK_MIB", 1, (long) kParChunkMaxMib, (long) (kParChunk >> 20)) << 20;
}
/// Pinned bytes a borrowed slab must hold for the parallel ring with `chunk` source bytes per slot.
inline size_t par_slab_bytes(uint64_t chunk) { return (size_t) kParSlots * 3 * (size_t) chunk + (size_t) kStageAlign; }
inline constexpr uint64_t kParMinBytes = 32ull << 20;    ///< below this the sequential loop is as fast

/// One chunk of the flat job list: where to read, how to convert, where to put it.
struct ChunkJob {
    int file_id = 0;
    uint64_t file_off = 0;
    size_t src_bytes = 0;
    uint64_t dst_off = 0;      ///< from the arena base
    size_t out_bytes = 0;
    Conv conv = Conv::Copy;
};

/// The conversions of the sequential loop, applied to one chunk of `n` source bytes: the same loops, the same bits.
inline void convert_chunk(Conv conv, const uint8_t* src, uint64_t n, uint8_t* sout) {
    switch (conv) {
        case Conv::Copy:
            break;
        case Conv::Bf16High: {
            const uint64_t elems = n / 4;   // THE HIGH 16 BITS ARE THE BF16 ENCODING, exactly - not a rounding
            for (uint64_t i = 0; i < elems; ++i) {
                uint32_t v;
                std::memcpy(&v, src + i * 4, 4);
                const uint16_t h = (uint16_t) (v >> 16);
                std::memcpy(sout + i * 2, &h, 2);
            }
            break;
        }
        case Conv::ToF16: {
            const uint64_t elems = n / 4;
            for (uint64_t i = 0; i < elems; ++i) {
                float v;
                std::memcpy(&v, src + i * 4, 4);
                const uint16_t h = f32_to_f16(v);
                std::memcpy(sout + i * 2, &h, 2);
            }
            break;
        }
        case Conv::WidenF16: {
            const uint64_t elems = n / 2;   // fp16 bits -> f32, EXACT
            for (uint64_t i = 0; i < elems; ++i) {
                uint16_t h;
                std::memcpy(&h, src + i * 2, 2);
                const float f = f16_to_f32(h);
                std::memcpy(sout + i * 4, &f, 4);
            }
            break;
        }
    }
}

/// The flat chunk list of every resident row, in index order (the sequential loop's order), plus the TableEntries.
/// False: a row the sequential loop would refuse, an unknown file, or nothing to do - the caller falls back.
inline bool plan_parallel(const std::vector<IndexRow>& rows, const std::vector<bool>& skipped,
                          std::vector<ChunkJob>& jobs, std::vector<TableEntry>& entries, LoadStats& stats,
                          uint64_t& total_src, bool (&file_used)[4], uint64_t chunk_bytes = kParChunk) {
    std::string ignore;
    total_src = 0;
    for (size_t row_i = 0; row_i < rows.size(); ++row_i) {
        const IndexRow& r = rows[row_i];
        TableEntry e;
        if (skipped[row_i]) {
            fill_entry(e, r, false);
            entries.push_back(std::move(e));
            ++stats.tensors;
            continue;
        }
        if (r.code_bits != 0 && r.dst_bytes == 0) return false;
        if (file_name(r.file) == nullptr || r.file < 0 || r.file > 3) return false;
        file_used[r.file] = true;
        Seg segs[3];
        int n_segs = 0;
        if (!build_segments(r, segs, n_segs, ignore)) return false;
        for (int si = 0; si < n_segs; ++si) {
            const Seg& s = segs[si];
            const bool widening = (s.conv == Conv::WidenF16);
            if (widening && (s.src_bytes & 1ull)) return false;
            uint64_t done = 0;
            while (done < s.src_bytes) {
                uint64_t n = std::min(chunk_bytes, s.src_bytes - done);
                // WIDENING NEVER SPLITS AN ELEMENT: the tail of a plane whose length is odd would.
                if (widening && (n & 1ull)) {
                    if (n == 1) return false;
                    n -= 1;
                }
                uint64_t out_bytes = n;
                uint64_t out_at = s.dst_off + done;
                switch (s.conv) {
                    case Conv::Copy: break;
                    case Conv::Bf16High:
                    case Conv::ToF16: out_bytes = (n / 4) * 2; out_at = s.dst_off + done / 2; break;
                    case Conv::WidenF16: out_bytes = (n / 2) * 4; out_at = s.dst_off + done * 2; break;
                }
                if (out_bytes != 0) {   // never a zero-byte copy
                    ChunkJob j;
                    j.file_id = r.file;
                    j.file_off = r.src_off + s.src_off + done;
                    j.src_bytes = (size_t) n;
                    j.dst_off = r.dst_off + out_at;
                    j.out_bytes = (size_t) out_bytes;
                    j.conv = s.conv;
                    jobs.push_back(j);
                }
                done += n;
            }
        }
        total_src += r.src_bytes;
        fill_entry(e, r, true);
        entries.push_back(std::move(e));
        ++stats.tensors;
        if ((r.kind == kKindBf16InF32 || r.kind == kKindF16InF32) && !r.raw16) {
            ++stats.re_rounded;
            stats.bytes_saved += r.src_bytes - r.dst_bytes;
        }
    }
    return !jobs.empty();
}

#if defined(_WIN32)
/// UTF-8 -> UTF-16, strict (an invalid sequence is a failure, not a replacement character).
inline bool utf8_to_wide(const std::string& s, std::wstring& out) {
    out.clear();
    if (s.empty()) return true;
    if (s.size() > (size_t) 0x7fffffff) return false;
    const int n = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return false;
    out.resize((size_t) n);
    return ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), &out[0], n) == n;
}

/// One worker's read handles, one per pack file, opened on first use and closed on every exit path.
struct ReadHandles {
    HANDLE h[4] = {INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE};
    bool legacy = false;   ///< ARCHI_OWN_WEIGHT_POSREAD=0: the M7-7 flags
    ReadHandles() = default;
    explicit ReadHandles(bool legacy_io) : legacy(legacy_io) {}
    ReadHandles(const ReadHandles&) = delete;
    ReadHandles& operator=(const ReadHandles&) = delete;
    ~ReadHandles() { for (HANDLE x : h) if (x != INVALID_HANDLE_VALUE) ::CloseHandle(x); }
    HANDLE get(int file_id, const std::wstring (&paths)[4]) {
        if (file_id < 0 || file_id > 3) return INVALID_HANDLE_VALUE;
        if (h[file_id] == INVALID_HANDLE_VALUE)
            h[file_id] = ::CreateFileW(paths[file_id].c_str(), GENERIC_READ,
                                       legacy ? (FILE_SHARE_READ | FILE_SHARE_WRITE)
                                              : (FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE),
                                       nullptr, OPEN_EXISTING,
                                       legacy ? (FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN) : FILE_ATTRIBUTE_NORMAL,
                                       nullptr);
        return h[file_id];
    }
};

/// M7-8: positional read on a synchronous handle (the OVERLAPPED only carries the offset).  `legacy`: SetFilePointerEx.
inline bool read_exact(HANDLE h, uint64_t off, uint8_t* dst, size_t n, bool legacy = false) {
    if (legacy) {
        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG) off;
        if (!::SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) return false;
    }
    size_t got = 0;
    while (got < n) {
        const DWORD want = (DWORD) std::min<size_t>(n - got, 1u << 30);
        DWORD r = 0;
        BOOL ok;
        if (legacy) {
            ok = ::ReadFile(h, dst + got, want, &r, nullptr);
        } else {
            const uint64_t at = off + got;
            OVERLAPPED ov{};
            ov.Offset = (DWORD) (at & 0xFFFFFFFFu);
            ov.OffsetHigh = (DWORD) (at >> 32);
            ok = ::ReadFile(h, dst + got, want, &r, &ov);
        }
        if (!ok || r == 0) return false;
        got += r;
    }
    return true;
}

/// The ring: kParSlots pinned (read buffer, converted buffer) pairs and one event each.  Its destructor drains the
/// queued copies BEFORE the pinned memory is freed.  (The worker threads are joined by the caller's own guard, which is
/// declared after - so destroyed before - this object.)
struct ParRing {
    WeightMemOps ops;
    void* raw_in[kParSlots] = {};
    void* raw_out[kParSlots] = {};
    uint8_t* in[kParSlots] = {};
    uint8_t* out[kParSlots] = {};
    void* ev[kParSlots] = {};
    std::deque<uint64_t> inflight;   // chunk numbers whose copy is queued and not yet waited on
    bool issued = false;
    uint64_t chunk = kParChunk;          ///< SOURCE bytes per slot (the converted buffer is twice that)
    bool skip_device_sync = false;       ///< M7-7: drain() still waits every event + the stream, only device_sync is skipped
    bool borrowed_slab = false;          ///< in/out point into a caller-owned slab: never freed here
    bool borrowed_events = false;        ///< ev[] are caller-owned: never destroyed here

    explicit ParRing(const WeightMemOps& o) : ops(o) {}
    ParRing(const ParRing&) = delete;
    ParRing& operator=(const ParRing&) = delete;
    ~ParRing() { drain(); release(); }

    static uint8_t* align_up(void* p) {
        return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p) + (kStageAlign - 1)) & ~(kStageAlign - 1));
    }
    bool allocate(void* slab = nullptr, size_t slab_bytes = 0, void* const* events = nullptr, size_t event_count = 0) {
        if (slab != nullptr && slab_bytes >= par_slab_bytes(chunk)) {
            // M7-7: carve [in | out(2x)] per slot out of the borrowed slab (chunk is a multiple of 4096)
            uint8_t* base = align_up(slab);
            for (size_t s = 0; s < kParSlots; ++s) {
                in[s] = base + s * 3 * (size_t) chunk;
                out[s] = in[s] + (size_t) chunk;
            }
            borrowed_slab = true;
        }
        if (events != nullptr && event_count >= kParSlots) {
            bool whole = true;
            for (size_t s = 0; s < kParSlots; ++s) whole = whole && events[s] != nullptr;
            if (whole) {
                for (size_t s = 0; s < kParSlots; ++s) ev[s] = events[s];
                borrowed_events = true;
            }
        }
        for (size_t s = 0; s < kParSlots; ++s) {
            if (!borrowed_slab) {
                raw_in[s] = ops.alloc_host((size_t) chunk + (size_t) kStageAlign, ops.ctx);
                if (raw_in[s] == nullptr) return false;
                in[s] = align_up(raw_in[s]);
                raw_out[s] = ops.alloc_host((size_t) chunk * 2 + (size_t) kStageAlign, ops.ctx);
                if (raw_out[s] == nullptr) return false;
                out[s] = align_up(raw_out[s]);
            }
            if (!borrowed_events) {
                ev[s] = ops.event_create(ops.ctx);
                if (ev[s] == nullptr) return false;
            }
        }
        return true;
    }
    /// Waits for every queued copy, then the stream and the device.
    bool drain() {
        bool ok = true;
        while (!inflight.empty()) {
            const uint64_t k = inflight.front();
            inflight.pop_front();
            if (ops.event_sync != nullptr && !ops.event_sync(ev[k % kParSlots], ops.ctx)) ok = false;
        }
        if (issued) {
            if (ops.stream_sync != nullptr && !ops.stream_sync(ops.ctx)) ok = false;
            if (!skip_device_sync && ops.device_sync != nullptr && !ops.device_sync(ops.ctx)) ok = false;
            issued = false;
        }
        return ok;
    }
    void release() {
        for (size_t s = 0; s < kParSlots; ++s) {
            if (!borrowed_events && ev[s] != nullptr && ops.event_destroy != nullptr) ops.event_destroy(ev[s], ops.ctx);
            ev[s] = nullptr;
            if (raw_in[s] != nullptr && ops.free_host != nullptr) ops.free_host(raw_in[s], ops.ctx);
            if (raw_out[s] != nullptr && ops.free_host != nullptr) ops.free_host(raw_out[s], ops.ctx);
            raw_in[s] = raw_out[s] = nullptr;
            in[s] = out[s] = nullptr;
        }
    }
};

/// State shared by the workers and the submitting thread.
struct ParShared {
    std::mutex m;
    std::condition_variable cv_worker;   // a slot was freed (or abort)
    std::condition_variable cv_main;     // a slot was filled (or abort)
    int64_t ready[kParSlots];            // the chunk number last filled into the slot
    int64_t freed[kParSlots];            // the chunk number whose copy was last waited on (the slot may be refilled)
    std::atomic<uint64_t> next{0};
    std::atomic<bool> abort{false};
    ParShared() {
        for (size_t s = 0; s < kParSlots; ++s) { ready[s] = -1; freed[s] = (int64_t) s - (int64_t) kParSlots; }
    }
    void fail() {
        abort.store(true);
        { std::lock_guard<std::mutex> lk(m); }
        cv_worker.notify_all();
        cv_main.notify_all();
    }
};

/// Joins the workers on every exit path (after telling them to stop).
struct ParThreads {
    ParShared& sh;
    std::vector<std::thread> th;
    explicit ParThreads(ParShared& s) : sh(s) {}
    ~ParThreads() { stop(); }
    void stop() {
        sh.fail();
        for (auto& t : th) if (t.joinable()) t.join();
        th.clear();
    }
};

/// The pipeline.  True: every chunk is in VRAM and the queue is drained.  False: nothing is promised about the
/// destination bytes (the caller redoes them sequentially); every queued copy has been waited on either way.
inline bool run_parallel(const std::string& pack_dir, uint8_t* dst_base, const WeightMemOps& ops,
                         const std::vector<ChunkJob>& jobs, const bool (&file_used)[4], double& upload_ms,
                         uint64_t chunk_bytes = kParChunk, bool skip_device_sync = false, void* borrowed_slab = nullptr,
                         size_t borrowed_slab_bytes = 0, void* const* borrowed_events = nullptr,
                         size_t borrowed_event_count = 0, int workers = kParWorkers) {
    std::wstring paths[4];
    for (int f = 0; f < 4; ++f) {
        if (!file_used[f]) continue;
        if (!utf8_to_wide(pack_dir + "/" + file_name(f), paths[f])) return false;
        // every file this load reads must open: a failure here is the sequential loop's to report
        HANDLE probe = ::CreateFileW(paths[f].c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (probe == INVALID_HANDLE_VALUE) return false;
        ::CloseHandle(probe);
    }
    ParRing ring(ops);
    ring.chunk = chunk_bytes;
    ring.skip_device_sync = skip_device_sync;
    if (!ring.allocate(borrowed_slab, borrowed_slab_bytes, borrowed_events, borrowed_event_count)) return false;
    ParShared sh;
    const uint64_t n_jobs = jobs.size();
    const bool legacy_io = !posread_wanted();
    ParThreads threads(sh);   // declared after `ring`: joined before the ring is drained and freed
    try {
        for (int w = 0; w < workers; ++w) {
            threads.th.emplace_back([&sh, &jobs, &ring, &paths, n_jobs, legacy_io]() {
                try {
                    ReadHandles handles(legacy_io);
                    for (;;) {
                        const uint64_t k = sh.next.fetch_add(1);
                        if (k >= n_jobs || sh.abort.load()) return;
                        const size_t s = (size_t) (k % kParSlots);
                        {
                            std::unique_lock<std::mutex> lk(sh.m);
                            sh.cv_worker.wait(lk, [&] {
                                return sh.abort.load() || sh.freed[s] >= (int64_t) k - (int64_t) kParSlots;
                            });
                            if (sh.abort.load()) return;
                        }
                        const ChunkJob& c = jobs[(size_t) k];
                        HANDLE h = handles.get(c.file_id, paths);
                        if (h == INVALID_HANDLE_VALUE || !read_exact(h, c.file_off, ring.in[s], c.src_bytes, legacy_io)) {
                            sh.fail();
                            return;
                        }
                        if (c.conv != Conv::Copy) convert_chunk(c.conv, ring.in[s], c.src_bytes, ring.out[s]);
                        {
                            std::lock_guard<std::mutex> lk(sh.m);
                            sh.ready[s] = (int64_t) k;
                        }
                        sh.cv_main.notify_all();
                    }
                } catch (...) {
                    sh.fail();
                }
            });
        }
    } catch (...) {
        // fewer workers than asked for still make progress (the chunks are taken by ticket); none: give up
        if (threads.th.empty()) return false;
    }

    bool ok = true;
    const auto now = [] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto release_oldest = [&]() -> bool {
        const uint64_t j = ring.inflight.front();
        ring.inflight.pop_front();
        const size_t sj = (size_t) (j % kParSlots);
        const double w0 = now();
        const bool synced = ops.event_sync(ring.ev[sj], ops.ctx);
        upload_ms += now() - w0;
        if (!synced) return false;
        {
            std::lock_guard<std::mutex> lk(sh.m);
            sh.freed[sj] = (int64_t) j;
        }
        sh.cv_worker.notify_all();
        return true;
    };
    for (uint64_t k = 0; k < n_jobs && ok; ++k) {
        const size_t s = (size_t) (k % kParSlots);
        {
            std::unique_lock<std::mutex> lk(sh.m);
            sh.cv_main.wait(lk, [&] { return sh.abort.load() || sh.ready[s] == (int64_t) k; });
            if (sh.ready[s] != (int64_t) k) { ok = false; break; }
        }
        const ChunkJob& c = jobs[(size_t) k];
        const void* host_src = c.conv == Conv::Copy ? static_cast<const void*>(ring.in[s])
                                                    : static_cast<const void*>(ring.out[s]);
        ring.issued = true;
        const double u0 = now();
        if (!ops.copy_h2d_async(dst_base + c.dst_off, host_src, c.out_bytes, ops.ctx) ||
            !ops.event_record(ring.ev[s], ops.ctx)) {
            ok = false;
            break;
        }
        upload_ms += now() - u0;
        ring.inflight.push_back(k);
        while (ok && ring.inflight.size() > kParInflight) ok = release_oldest();
    }
    if (sh.abort.load()) ok = false;   // a worker failed (read, open, conversion): its chunk never arrived
    // stop the workers (they may be waiting on a slot), then wait for every queued copy
    threads.stop();
    if (!ring.drain()) ok = false;
    return ok;
}

/// M7-8 (A2): the copy-only ring.  Every chunk is Conv::Copy, so a slot is ONE chunk (the read buffer is the copy's
/// source) and S = 24 slots take the same 96 MiB as the 8 x 3 x chunk ring.  Same drain-before-free contract as ParRing.
struct CopyRing {
    WeightMemOps ops;
    size_t S = 0;
    uint64_t chunk = kParChunk;
    bool skip_device_sync = false;
    void* slab_raw = nullptr;          ///< our own pinned slab (never when borrowed)
    uint8_t* base = nullptr;           ///< slot s = base + s * chunk
    std::vector<void*> ev;
    bool borrowed_events = false;
    std::deque<uint64_t> inflight;
    bool issued = false;

    explicit CopyRing(const WeightMemOps& o) : ops(o) {}
    CopyRing(const CopyRing&) = delete;
    CopyRing& operator=(const CopyRing&) = delete;
    ~CopyRing() { drain(); release(); }

    uint8_t* slot(size_t s) const { return base + s * (size_t) chunk; }
    bool allocate(size_t want_slots, void* slab, size_t slab_bytes, void* const* events, size_t event_count) {
        S = want_slots;
        if (slab != nullptr && slab_bytes >= (size_t) kStageAlign) {
            const size_t fit = (slab_bytes - (size_t) kStageAlign) / (size_t) chunk;
            S = std::min(S, fit);
        }
        if (events != nullptr) {
            size_t usable = 0;
            while (usable < event_count && events[usable] != nullptr) ++usable;
            if (usable >= 4) { S = std::min(S, usable); borrowed_events = true; }
        }
        if (S < 4) return false;
        if (slab != nullptr && slab_bytes >= S * (size_t) chunk + (size_t) kStageAlign) {
            base = ParRing::align_up(slab);
        } else {
            slab_raw = ops.alloc_host(S * (size_t) chunk + (size_t) kStageAlign, ops.ctx);
            if (slab_raw == nullptr) return false;
            base = ParRing::align_up(slab_raw);
        }
        ev.assign(S, nullptr);
        for (size_t s = 0; s < S; ++s) {
            if (borrowed_events) ev[s] = events[s];
            else {
                ev[s] = ops.event_create(ops.ctx);
                if (ev[s] == nullptr) return false;
            }
        }
        return true;
    }
    bool drain() {
        bool ok = true;
        while (!inflight.empty()) {
            const uint64_t k = inflight.front();
            inflight.pop_front();
            if (ops.event_sync != nullptr && !ops.event_sync(ev[k % S], ops.ctx)) ok = false;
        }
        if (issued) {
            if (ops.stream_sync != nullptr && !ops.stream_sync(ops.ctx)) ok = false;
            if (!skip_device_sync && ops.device_sync != nullptr && !ops.device_sync(ops.ctx)) ok = false;
            issued = false;
        }
        return ok;
    }
    void release() {
        for (void*& e : ev) {
            if (!borrowed_events && e != nullptr && ops.event_destroy != nullptr) ops.event_destroy(e, ops.ctx);
            e = nullptr;
        }
        if (slab_raw != nullptr && ops.free_host != nullptr) ops.free_host(slab_raw, ops.ctx);
        slab_raw = nullptr;
        base = nullptr;
    }
};

inline void par_spin_wait(unsigned spin) {
#if defined(__x86_64__) || defined(_M_X64)
    if (spin < 64) { _mm_pause(); return; }
#endif
    std::this_thread::yield();
}

/// All-Copy fast path.  `attempted` is false when nothing was started (a precondition failed: the caller may run the
/// general run_parallel); true + false result = the same contract as run_parallel's false (the caller redoes
/// everything sequentially; every queued copy has been waited on).
inline bool run_parallel_copy_only(const std::string& pack_dir, uint8_t* dst_base, const WeightMemOps& ops,
                                   const std::vector<ChunkJob>& jobs, const bool (&file_used)[4], double& upload_ms,
                                   uint64_t chunk_bytes, bool skip_device_sync, void* borrowed_slab,
                                   size_t borrowed_slab_bytes, void* const* borrowed_events,
                                   size_t borrowed_event_count, int workers, bool& attempted) {
    attempted = false;
    if (jobs.empty()) return false;
    for (const ChunkJob& c : jobs)
        if (c.conv != Conv::Copy || c.out_bytes != c.src_bytes || c.src_bytes > chunk_bytes) return false;
    std::wstring paths[4];
    for (int f = 0; f < 4; ++f) {
        if (!file_used[f]) continue;
        if (!utf8_to_wide(pack_dir + "/" + file_name(f), paths[f])) return false;
        HANDLE probe = ::CreateFileW(paths[f].c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (probe == INVALID_HANDLE_VALUE) return false;
        ::CloseHandle(probe);
    }
    CopyRing ring(ops);
    ring.chunk = chunk_bytes;
    ring.skip_device_sync = skip_device_sync;
    if (!ring.allocate(kCopySlots, borrowed_slab, borrowed_slab_bytes, borrowed_events, borrowed_event_count))
        return false;   // ~CopyRing frees what was made; nothing was started
    attempted = true;
    const size_t S = ring.S;
    const int64_t Si = (int64_t) S;
    const int64_t F = (int64_t) std::min<size_t>(kCopyInflight, S - 1);
    const uint64_t n_jobs = jobs.size();
    const bool legacy_io = !posread_wanted();

    std::vector<std::atomic<int64_t>> ticket(S), filled(S);
    for (size_t s = 0; s < S; ++s) {
        ticket[s].store((int64_t) s, std::memory_order_relaxed);
        filled[s].store(-1, std::memory_order_relaxed);
    }
    std::atomic<uint64_t> next{0};
    std::atomic<bool> abort{false};
    // joins every worker on every exit path BEFORE the atomics / ring above are destroyed
    struct Joiner {
        std::atomic<bool>& ab;
        std::vector<std::thread> th;
        explicit Joiner(std::atomic<bool>& a) : ab(a) {}
        void stop() {
            ab.store(true, std::memory_order_release);
            for (auto& t : th) if (t.joinable()) t.join();
            th.clear();
        }
        ~Joiner() { stop(); }
    } joiner(abort);
    auto worker = [&]() {
        try {
            ReadHandles handles(legacy_io);
            for (;;) {
                const uint64_t k = next.fetch_add(1, std::memory_order_relaxed);
                if (k >= n_jobs || abort.load(std::memory_order_acquire)) return;
                const size_t s = (size_t) (k % S);
                for (unsigned spin = 0; ticket[s].load(std::memory_order_acquire) != (int64_t) k; ++spin) {
                    if (abort.load(std::memory_order_acquire)) return;
                    par_spin_wait(spin);
                }
                const ChunkJob& c = jobs[(size_t) k];
                HANDLE h = handles.get(c.file_id, paths);
                if (h == INVALID_HANDLE_VALUE || !read_exact(h, c.file_off, ring.slot(s), c.src_bytes, legacy_io)) {
                    abort.store(true, std::memory_order_release);
                    return;
                }
                filled[s].store((int64_t) k, std::memory_order_release);
            }
        } catch (...) {
            abort.store(true, std::memory_order_release);
        }
    };
    try {
        const size_t W = std::min<size_t>((size_t) std::clamp(workers, 1, 16), (size_t) n_jobs);
        for (size_t w = 0; w < W; ++w) joiner.th.emplace_back(worker);
    } catch (...) {
        if (joiner.th.empty()) return false;
    }

    bool ok = true;
    const auto now = [] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto release_oldest = [&]() -> bool {
        const uint64_t j = ring.inflight.front();
        ring.inflight.pop_front();
        const size_t sj = (size_t) (j % S);
        const double w0 = now();
        const bool synced = ops.event_sync(ring.ev[sj], ops.ctx);
        upload_ms += now() - w0;
        if (!synced) return false;
        ticket[sj].store((int64_t) j + Si, std::memory_order_release);
        return true;
    };
    for (uint64_t k = 0; k < n_jobs && ok; ++k) {
        const size_t s = (size_t) (k % S);
        for (unsigned spin = 0; filled[s].load(std::memory_order_acquire) != (int64_t) k; ++spin) {
            if (abort.load(std::memory_order_acquire)) { ok = false; break; }
            par_spin_wait(spin);
        }
        if (!ok) break;
        const ChunkJob& c = jobs[(size_t) k];
        ring.issued = true;
        const double u0 = now();
        if (!ops.copy_h2d_async(dst_base + c.dst_off, ring.slot(s), c.out_bytes, ops.ctx) ||
            !ops.event_record(ring.ev[s], ops.ctx)) {
            ok = false;
            break;
        }
        upload_ms += now() - u0;
        ring.inflight.push_back(k);
        while (ok && (int64_t) ring.inflight.size() > F) ok = release_oldest();
    }
    if (abort.load(std::memory_order_acquire)) ok = false;
    joiner.stop();
    if (!ring.drain()) ok = false;
    return ok;
}
#endif  // _WIN32

/// The parallel path.  True: done (`out`, `stats` filled as the sequential loop leaves them).  False: nothing was
/// published; the sequential loop runs.
inline bool try_parallel_load(const std::string& pack_dir, void* arena_base, uint64_t pool,
                              const std::vector<IndexRow>& rows, const std::vector<bool>& skipped,
                              const WeightMemOps& ops, std::vector<TableEntry>& out, LoadStats& stats,
                              const LoadOptions& opt = LoadOptions{}) {
#if defined(_WIN32)
    if (!parallel_wanted()) return false;
    const uint64_t chunk_bytes = par_chunk_bytes();
    std::vector<ChunkJob> jobs;
    std::vector<TableEntry> entries;
    LoadStats st;
    uint64_t total_src = 0;
    bool file_used[4] = {false, false, false, false};
    if (!plan_parallel(rows, skipped, jobs, entries, st, total_src, file_used, chunk_bytes)) return false;
    if (total_src < kParMinBytes) return false;
    const double t0 = now_ms();
    double upload_ms = 0;
    bool done = false;
    if (copy_fast_wanted()) {   // M7-8: all-Copy job list (BF16 hc_wt): the lock-free 1 x chunk ring
        bool attempted = false;
        const bool r = run_parallel_copy_only(pack_dir, static_cast<uint8_t*>(arena_base), ops, jobs, file_used, upload_ms,
                                              chunk_bytes, opt.skip_final_device_sync, opt.borrowed_slab,
                                              opt.borrowed_slab_bytes, opt.borrowed_events, opt.borrowed_event_count,
                                              par_copy_workers(), attempted);
        if (attempted) {
            if (!r) return false;
            done = true;
        }
    }
    if (!done && !run_parallel(pack_dir, static_cast<uint8_t*>(arena_base), ops, jobs, file_used, upload_ms, chunk_bytes,
                               opt.skip_final_device_sync, opt.borrowed_slab, opt.borrowed_slab_bytes,
                               opt.borrowed_events, opt.borrowed_event_count, par_workers()))
        return false;
    st.started = true;
    st.arena_bytes = pool;
    st.read_ms = std::max(0.0, now_ms() - t0 - upload_ms);
    st.upload_ms = upload_ms;
    out = std::move(entries);
    stats = st;
    return true;
#else
    (void) pack_dir; (void) arena_base; (void) pool; (void) rows; (void) skipped; (void) ops; (void) out; (void) stats;
    (void) opt;
    return false;
#endif
}

inline bool async_wanted(const WeightMemOps& o) {
    const char* v = archi::env::get("ARCHI_OWN_WEIGHT_ASYNC");
    if (v != nullptr && v[0] == '0') return false;
    return o.copy_h2d_async != nullptr && o.event_create != nullptr && o.event_destroy != nullptr &&
           o.event_record != nullptr && o.event_sync != nullptr && o.stream_sync != nullptr;
}

}  // namespace detail

// ---- readable without loading ------------------------------------------------------------------------------------

/// The arena size the index asks for.  With `skip`, the size of the compacted arena that holds every tensor EXCEPT
/// the named ones.
inline bool pool_bytes(const std::string& pack_dir, uint64_t& out, std::string& err,
                       const std::set<std::string>* skip = nullptr) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char line[1024];
    out = 0;
    uint64_t pool = 0, compact = 0;
    int align = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, tensors = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &tensors) == 3) { pool = p; align = a; }
            continue;
        }
        if (skip == nullptr) continue;
        char name[256] = {0};
        unsigned long long dst_bytes = 0, dummy = 0;
        int i1 = 0, i2 = 0;
        if (std::sscanf(line, "%255s %d %d %llu %llu %llu %llu", name, &i1, &i2, &dummy, &dummy, &dummy, &dst_bytes) != 7)
            continue;
        if (skip->count(name)) continue;
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        compact += (dst_bytes + a - 1) / a * a;
    }
    std::fclose(f);
    if (pool == 0) { err = "no '# align ... pool ...' header in " + path; return false; }
    out = skip ? compact : pool;
    return true;
}

/// The `code_bits` field of one row (0 = stored unquantized, -1 = no such row).
inline bool index_code_bits(const std::string& pack_dir, const std::string& name, int& code_bits, std::string& err) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char line[1024];
    code_bits = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        std::string row;
        uint64_t dummy = 0;
        int64_t ne = 0;
        int file = 0, kind = 0, bits = 0;
        std::istringstream fields(line);
        if (!(fields >> row >> file >> kind >> dummy >> dummy >> dummy >> dummy >> ne >> ne >> bits)) continue;
        if (name == row) { code_bits = bits; break; }
    }
    std::fclose(f);
    return true;
}

// ---- the load ----------------------------------------------------------------------------------------------------

/// Loads every tensor of `<pack_dir>/index.txt` into `arena_base` (a device pointer) and appends one TableEntry per
/// row, in index order, to `out` (cleared once `stats.started` turns true).  Returns false with `err` on failure;
/// even then every queued copy has completed and the staging memory is freed.
inline bool load(const std::string& pack_dir, void* arena_base, uint64_t arena_bytes, std::string& err,
                 const std::set<std::string>* skip, const WeightMemOps& ops_in, std::vector<TableEntry>& out,
                 LoadStats& stats, const LoadOptions& opt) {
    using namespace detail;
    const WeightMemOps ops = ops_in;   // by value
    if (ops.alloc_host == nullptr || ops.free_host == nullptr || ops.copy_h2d == nullptr) {
        err = "weight load: the host ops are not set";
        return false;
    }

    uint64_t pool = 0;
    int align = 0;
    std::vector<IndexRow> rows;
    if (!parse_index(pack_dir + "/index.txt", rows, pool, align, err)) return false;
    if (pool == 0 || rows.empty()) { err = "index.txt has no header or no rows"; return false; }

    // Plan v0.3 P1: a skip set compacts the arena.  Kept rows are re-placed in index order at the index's
    // alignment; skipped rows keep their metadata and get no bytes.
    std::vector<bool> skipped(rows.size(), false);
    if (skip != nullptr) {
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        uint64_t at = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (skip->count(rows[i].name)) { skipped[i] = true; continue; }
            rows[i].dst_off = at;
            at += (rows[i].dst_bytes + a - 1) / a * a;
        }
        pool = at;
    }
    if (arena_bytes < pool) {
        err = "arena is " + std::to_string(arena_bytes) + " B but the index needs " + std::to_string(pool);
        return false;
    }

    // M7-6 (A3): the parallel read + convert pipeline first (async ops, Windows, >= 32 MiB, not disabled); on any failure
    // it leaves nothing promised and the sequential loop below redoes every byte
    if (async_wanted(ops)) {
        if (try_parallel_load(pack_dir, arena_base, pool, rows, skipped, ops, out, stats, opt)) {
            if (!opt.skip_final_device_sync && ops.device_sync != nullptr && !ops.device_sync(ops.ctx)) {
                err = std::string("device sync after the load failed: ") + lasterr(ops);
                return false;
            }
            return true;
        }
    }

    // Pinned staging pairs.  Converted data goes to a host buffer and crosses the bus once (a host write to a
    // device address is undefined).  The converted buffer is TWICE the read buffer because a conversion can GROW:
    // widening an fp16 scale plane to f32 doubles it.  With the async path two pairs exist and alternate; if the
    // second pair or the events cannot be had, the load runs on the first pair alone, synchronously.
    Staging st(ops);
    st.skip_device_sync = opt.skip_final_device_sync;
    st.in[0] = st.alloc_aligned(0, kChunk);
    st.out[0] = st.in[0] != nullptr ? st.alloc_aligned(1, kChunk * 2) : nullptr;
    if (st.in[0] == nullptr || st.out[0] == nullptr) {
        err = std::string("host allocation for the staging buffers failed: ") + lasterr(ops);
        return false;
    }
    if (async_wanted(ops)) {
        st.in[1] = st.alloc_aligned(2, kChunk);
        st.out[1] = st.in[1] != nullptr ? st.alloc_aligned(3, kChunk * 2) : nullptr;
        st.ev[0] = ops.event_create(ops.ctx);
        st.ev[1] = st.ev[0] != nullptr ? ops.event_create(ops.ctx) : nullptr;
        st.async = st.in[1] != nullptr && st.out[1] != nullptr && st.ev[0] != nullptr && st.ev[1] != nullptr;
        if (!st.async) {   // fall back to the synchronous path on the first pair
            for (int s = 0; s < 2; ++s) {
                if (st.ev[s] != nullptr) ops.event_destroy(st.ev[s], ops.ctx);
                st.ev[s] = nullptr;
            }
            for (int k = 2; k < 4; ++k) {
                if (st.raw[k] != nullptr) ops.free_host(st.raw[k], ops.ctx);
                st.raw[k] = nullptr;
            }
            st.in[1] = st.out[1] = nullptr;
        }
    }

    uint8_t* dst_base = (uint8_t*) arena_base;
    FileGuard cur;
    int cur_file = -1;
    out.clear();
    stats = LoadStats{};
    stats.started = true;
    int slot = 0;   // the pair the next chunk uses

    const double t_read0 = now_ms();
    double upload_ms = 0;
    for (size_t row_i = 0; row_i < rows.size(); ++row_i) {
        const IndexRow& r = rows[row_i];
        if (skipped[row_i]) {
            TableEntry e;
            fill_entry(e, r, false);
            out.push_back(std::move(e));
            ++stats.tensors;
            continue;
        }
        if (r.code_bits != 0 && r.dst_bytes == 0) {
            // plan v0.3 P6: a native pack's row that carries a shape only - the GGUF form must serve it
            err = r.name + ": this pack holds the tensor only in its GGUF form (run with --native SHARD1)";
            return false;
        }
        if (r.file != cur_file) {
            cur.close();
            const char* fn = file_name(r.file);
            const std::string p = pack_dir + "/" + (fn ? fn : "?");
            cur.f = std::fopen(p.c_str(), "rb");
            if (!cur.f) { err = "cannot open " + p; return false; }
            std::setvbuf(cur.f, nullptr, _IONBF, 0);   // 8 MiB reads: the C buffer would only add a copy
            cur_file = r.file;
#if !defined(_WIN32)
            // ask for this file's remaining rows up front so their reads overlap
            if (ops.advise_willneed != nullptr)
                for (size_t j = row_i; j < rows.size(); ++j)
                    if (rows[j].file == r.file && !skipped[j])
                        ops.advise_willneed(fileno(cur.f), rows[j].src_off, rows[j].src_bytes, ops.ctx);
#endif
        }

        // ---- the segment list: what this tensor's bytes are, plane by plane, in both forms
        Seg segs[3];
        int n_segs = 0;
        if (!build_segments(r, segs, n_segs, err)) return false;

        for (int si = 0; si < n_segs; ++si) {
            const Seg& s = segs[si];
            const bool widening = (s.conv == Conv::WidenF16);
            if (widening && (s.src_bytes & 1ull)) {
                err = r.name + ": an fp16 plane with an odd source byte count";
                return false;
            }
            uint64_t done = 0;
            while (done < s.src_bytes) {
                uint64_t n = std::min(kChunk, s.src_bytes - done);
                // WIDENING NEVER SPLITS AN ELEMENT: the tail of a plane whose length is odd would.
                if (widening && (n & 1ull)) {
                    if (n == 1) { err = r.name + ": an fp16 plane ending on a half element"; return false; }
                    n -= 1;
                }
                // A pair is reused only after the copy that read it has completed.
                if (st.async && st.inflight[slot]) {
                    const double w0 = now_ms();
                    st.inflight[slot] = false;
                    if (!ops.event_sync(st.ev[slot], ops.ctx)) {
                        err = "device copy failed for " + r.name + ": " + lasterr(ops);
                        return false;
                    }
                    upload_ms += now_ms() - w0;
                }
                uint8_t* const sin = st.in[slot];
                uint8_t* const sout = st.out[slot];
                if (!read_at(cur.f, r.src_off + s.src_off + done, sin, (size_t) n, err, r.name.c_str())) return false;
                const uint8_t* src = sin;
                const void* host_src = src;
                uint64_t out_bytes = n;
                uint64_t out_at = s.dst_off + done;

                switch (s.conv) {
                    case Conv::Copy:
                        break;
                    case Conv::Bf16High: {
                        // THE HIGH 16 BITS ARE THE BF16 ENCODING, exactly - not a rounding.
                        const uint64_t elems = n / 4;
                        out_bytes = elems * 2;
                        for (uint64_t i = 0; i < elems; ++i) {
                            uint32_t v;
                            std::memcpy(&v, src + i * 4, 4);
                            const uint16_t h = (uint16_t) (v >> 16);
                            std::memcpy(sout + i * 2, &h, 2);
                        }
                        host_src = sout;
                        out_at = s.dst_off + done / 2;
                        break;
                    }
                    case Conv::ToF16: {
                        const uint64_t elems = n / 4;
                        out_bytes = elems * 2;
                        for (uint64_t i = 0; i < elems; ++i) {
                            float v;
                            std::memcpy(&v, src + i * 4, 4);
                            const uint16_t h = f32_to_f16(v);
                            std::memcpy(sout + i * 2, &h, 2);
                        }
                        host_src = sout;
                        out_at = s.dst_off + done / 2;
                        break;
                    }
                    case Conv::WidenF16: {
                        // fp16 bits -> f32, EXACT: every fp16 value is an f32 value, subnormals included.
                        const uint64_t elems = n / 2;
                        out_bytes = elems * 4;
                        for (uint64_t i = 0; i < elems; ++i) {
                            uint16_t h;
                            std::memcpy(&h, src + i * 2, 2);
                            const float f = f16_to_f32(h);
                            std::memcpy(sout + i * 4, &f, 4);
                        }
                        host_src = sout;
                        out_at = s.dst_off + done * 2;
                        break;
                    }
                }

                if (out_bytes != 0) {   // never a zero-byte copy
                    const double u0 = now_ms();
                    bool ok;
                    if (st.async) {
                        st.issued = true;
                        ok = ops.copy_h2d_async(dst_base + r.dst_off + out_at, host_src, (size_t) out_bytes, ops.ctx);
                        if (ok) {
                            ok = ops.event_record(st.ev[slot], ops.ctx);
                            st.inflight[slot] = ok;
                        }
                        if (ok) slot ^= 1;
                    } else {
                        ok = ops.copy_h2d(dst_base + r.dst_off + out_at, host_src, (size_t) out_bytes, ops.ctx);
                    }
                    if (!ok) {
                        err = "device copy failed for " + r.name + ": " + lasterr(ops);
                        return false;
                    }
                    upload_ms += now_ms() - u0;
                }
                done += n;
            }
        }

        TableEntry e;
        fill_entry(e, r, true);
        out.push_back(std::move(e));
        ++stats.tensors;
        if ((r.kind == kKindBf16InF32 || r.kind == kKindF16InF32) && !r.raw16) {
            ++stats.re_rounded;
            stats.bytes_saved += r.src_bytes - r.dst_bytes;
        }
    }
    cur.close();

    // Every queued copy must have landed, and the staging memory must not be freed under one: both events, the
    // stream and the device, BEFORE load() returns (NativeDense quantizes the BF16 hc weights from the arena next).
    if (!st.drain(&err)) return false;
    st.release();

    stats.arena_bytes = pool;
    stats.read_ms = now_ms() - t_read0 - upload_ms;
    stats.upload_ms = upload_ms;
    if (!opt.skip_final_device_sync && ops.device_sync != nullptr && !ops.device_sync(ops.ctx)) {
        err = std::string("device sync after the load failed: ") + lasterr(ops);
        return false;
    }
    return true;
}

/// The original signature, unchanged: LoadOptions{} (no skipped sync, no borrowed staging).
inline bool load(const std::string& pack_dir, void* arena_base, uint64_t arena_bytes, std::string& err,
                 const std::set<std::string>* skip, const WeightMemOps& ops_in, std::vector<TableEntry>& out,
                 LoadStats& stats) {
    return load(pack_dir, arena_base, arena_bytes, err, skip, ops_in, out, stats, LoadOptions{});
}

}  // namespace archi_own::weight_table_b70
