// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)

#pragma once

// M7-8 B4a: the host orchestration of FileExpertSource (src/core/expert_source.cpp) as header-only, engine-free code.
// Every function is a move of the former member body; nothing here changes what is read, in which order, or when.
//
//   `R` (TierRefs): references to the owner's private state (maps, descriptors, counters, the stage ring, the queue).
//        The owner builds it in each member function, so the private members stay private.
//   `O` (ops): the engine's few calls - read_direct(const BlobFill*, n) -> bool; name_thread(); read_ahead() -> bool;
//        willneed(const void*, uint64_t); zc_layer(layer) -> bool (the layout allows a zero-copy read of the layer).

#include "file_expert_source_b70.hpp"
#include "runtime/env_b70.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace archi_own::expert_source_driver_b70 {

namespace es = archi_own::expert_source_b70;
namespace fe = archi_own::file_expert_source_b70;
using fe::BlobFill;
using fe::FileSpan;

/// The entry type a queue's `pop_newest` fills (edp::IoPrefetchEntry), deduced so own/ stays free of the owner's type.
template <class Q>
struct QueueEntry;
template <class Q, class E>
struct QueueEntry<bool (Q::*)(E&)> { using type = E; };
template <class Q>
struct QueueEntryOf { using type = typename QueueEntry<decltype(&Q::pop_newest)>::type; };

/// The decode gate's thread mark: whether this thread reads for the decode (the dispatch's thread, and the fetch
/// threads it starts).
inline thread_local bool tl_decode = false;

constexpr auto rx = std::memory_order_relaxed;
using Clock = std::chrono::steady_clock;
inline double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

/// References to FileExpertSource's private state (all bound by the owner; nothing is copied).
template <class Core, class Queue, class Map>
struct TierRefs {
    Core& core;
    fe::IoStats& io;
    fe::DecodeGate& gate;
    fe::StageRing& ring;
    Queue& queue;
    std::vector<std::string>& paths;
    std::vector<void*>& direct;
    std::vector<int>& role_file;
    std::vector<Map>& maps;
    std::vector<const uint8_t*>& role_ptr;
    std::vector<uint64_t>& role_bytes;
    std::vector<int64_t>& zc_keys;
    std::atomic<int64_t>& zc_count;
    bool& io_pf;
    bool& io_fill;
    bool& io_ahead;
    bool& io_stats;
    int& io_threads;
    std::vector<std::thread>& io_workers;
    std::unique_ptr<std::atomic<uint8_t>[]>& pf_mark;
    std::vector<int>& io_fds;
    std::string& bin_path;
    int& fetch_threads;
    std::atomic<uint64_t>& file_blob_bytes;
    std::atomic<uint64_t>& file_us;
    std::atomic<uint64_t>& file_read_bytes;
    std::unique_ptr<std::atomic<uint32_t>[]>& warm_stamp;
    std::atomic<int64_t>& warm_hits;
    std::atomic<int64_t>& warm_count;
    std::atomic<int64_t>& ram_reads;
    std::atomic<int64_t>& file_reads;
    int64_t& reads;
    int64_t& blobs;
    int& fd;
    const uint8_t*& base;
    int64_t& n_layers;
    int64_t& n_expert;
    uint64_t& mapped_bytes;
    std::vector<uint64_t>& layer_offsets;
    std::vector<uint64_t>& layer_blob_bytes;

    /// blobs assembled in the stage buffers (`blob` hands those out): the GGUF in place, or any unbuffered source
    bool staged() const { return !role_ptr.empty() || !direct.empty(); }
    bool in_range(int64_t layer, int64_t expert) const {
        return layer >= 0 && expert >= 0 && layer < n_layers && expert < n_expert;
    }
    size_t index_of(int64_t layer, int64_t expert) const { return (size_t) layer * (size_t) n_expert + (size_t) expert; }
};

#if defined(__linux__)
/// Bytes of [p, p + n) in the page cache (fe::resident_in with this thread's scratch).
inline uint64_t resident_exact(const uint8_t* p, uint64_t n) {
    static thread_local std::vector<unsigned char> vec;
    return fe::resident_in(p, n, vec);
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// where a blob is
// ---------------------------------------------------------------------------------------------------------------

template <class R>
inline const uint8_t* mapped_blob(const R& r, int64_t layer, int64_t expert) {
    if (!r.role_ptr.empty()) return nullptr;   // the GGUF in place: no contiguous blob in any file
    if (r.base == nullptr || !r.in_range(layer, expert)) return nullptr;
    const size_t i = (size_t) layer;
    if (i >= r.layer_offsets.size() || i >= r.layer_blob_bytes.size()) return nullptr;
    return es::mapped_blob_ptr(r.base, r.mapped_bytes, r.layer_offsets[i], (uint64_t) expert, r.layer_blob_bytes[i]);
}

/// The (up to 3) file ranges of a blob (`Span`: p, n, fd, off, at - the owner's or fe::FileSpan).
template <class Span, class R>
inline int spans(const R& r, int64_t layer, int64_t expert, Span* out) {
    if (!r.in_range(layer, expert)) return 0;
    if (!r.role_ptr.empty()) {
        uint64_t at = 0;
        for (int k = 0; k < 3; ++k) {
            const size_t i = (size_t) (3 * layer + k);
            const uint64_t per = r.role_bytes[i];
            const uint8_t* p = r.role_ptr[i] + (size_t) ((uint64_t) expert * per);
            const size_t f = (size_t) r.role_file[i];
            out[k] = {p, per, f < r.io_fds.size() ? r.io_fds[f] : -1, (uint64_t) (p - r.maps[f].base), at};
            at += per;
        }
        return 3;
    }
    const uint8_t* b = mapped_blob(r, layer, expert);
    if (b == nullptr) return 0;
    out[0] = {b, r.layer_blob_bytes[(size_t) layer], r.io_fds.empty() ? -1 : r.io_fds[0], (uint64_t) (b - r.base), 0};
    return 1;
}

/// Bytes of the blob's pages in the page cache (mincore); `total` the blob's bytes.  `exact` false: four sampled pages.
template <class R>
inline uint64_t cached_bytes(const R& r, int64_t layer, int64_t expert, uint64_t& total, bool exact) {
    total = 0;
#if defined(__linux__)
    FileSpan sp[3];
    const int ns = spans(r, layer, expert, sp);
    uint64_t res = 0;
    for (int i = 0; i < ns; ++i) {
        total += sp[i].n;
        res += exact ? resident_exact(sp[i].p, sp[i].n) : fe::resident_sampled(sp[i].p, sp[i].n);
    }
    return res;
#else
    (void) r; (void) layer; (void) expert; (void) exact;
    return 0;
#endif
}

template <class R>
inline uint64_t expert_bytes(const R& r) {
    uint64_t total = 0;
    for (uint64_t b : r.layer_blob_bytes) total += b * (uint64_t) r.n_expert;
    return total;
}

/// The page cache's room (see the gate) over the experts' bytes; 0 when unknown.
template <class R>
inline double cache_room_ratio(const R& r) {
#if defined(__linux__)
    const uint64_t total = expert_bytes(r), room = fe::gate_cache_room();
    return total == 0 || room == 0 ? 0.0 : (double) room / (double) total;
#else
    (void) r;
    return 0.0;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// the decode gate
// ---------------------------------------------------------------------------------------------------------------

template <class R>
inline bool gate_open(const R& r) { return !r.gate.on || r.gate.open.load(rx); }

/// Every 16 decode windows: the page cache's room for the experts, and whether the read-ahead pays (the share of its
/// bytes a layer then used, 64 MB at least read ahead to judge).  Closed for not paying, the gate opens again for a
/// probe every 256 windows.
template <class R>
inline void gate_capacity(R& r) {
#if defined(__linux__)
    r.gate.capacity(r.io.pf_bytes.load(rx), r.io.pf_used_bytes.load(rx), [&r] { return expert_bytes(r); },
                    [] { return fe::gate_cache_room(); });
#else
    (void) r;
#endif
}

/// A layer is about to be computed: advances the stage buffers' age; once a decode window, the gate's two ticks.
template <class R>
inline void begin_layer(R& r, int64_t layer) {
    if (!r.staged() && !r.io_pf) return;
    const bool new_window = r.ring.begin_layer(layer);
    if (new_window && r.gate.on && tl_decode) { gate_capacity(r); r.gate.tick(); }
}

// ---------------------------------------------------------------------------------------------------------------
// reading a blob
// ---------------------------------------------------------------------------------------------------------------

/// A blob's bytes from the mapped file(s) into `dst`: one read of each role slice (pread, through the I/O path's own
/// descriptor when there is one) or a copy from the mapping.
template <class R, class O>
inline bool copy_from_files(const R& r, const O& o, int64_t layer, int64_t expert, uint8_t* dst) {
    if (dst == nullptr || !r.in_range(layer, expert)) return false;
    if (!r.direct.empty()) {   // #286: from the drive; a failed read falls back to the mapping below
        const BlobFill f{0, layer, expert, dst};
        if (o.read_direct(&f, 1)) return true;
    }
#if defined(__linux__)
    if (r.io_stats) {   // what the page cache held of the blob (and, in the decode, for the gate)
        FileSpan sp[3];
        const int ns = spans(r, layer, expert, sp);
        for (int i = 0; i < ns; ++i) {
            const uint64_t res = resident_exact(sp[i].p, sp[i].n);
            r.io.cached.fetch_add(res, rx);
            r.io.uncached.fetch_add(sp[i].n - res, rx);
            if (r.gate.on && tl_decode) {
                r.gate.c.fetch_add(res, rx);
                r.gate.u.fetch_add(sp[i].n - res, rx);
            }
        }
    }
#endif
    if (!r.role_ptr.empty()) {
        uint64_t at = 0;
        for (int k = 0; k < 3; ++k) {
            const size_t i = (size_t) (3 * layer + k);
            const uint64_t per = r.role_bytes[i];
            const uint8_t* src = r.role_ptr[i] + (size_t) ((uint64_t) expert * per);
#if !defined(_WIN32)
            // read, not copied from the mapping: a slice of megabytes in one request instead of a fault a page (the
            // resident copy of GLM-5.3-Flash's 88 GiB from the drive: 0.65 GB/s through the mapping, 2026-10-19)
            // with the I/O path on, through its own descriptor: POSIX_FADV_RANDOM reads exactly the slice, where the
            // mapping's descriptor would read ahead past it (and that read-ahead advice is the mapping's as well)
            const auto& m = r.maps[(size_t) r.role_file[i]];
            const int fd = (size_t) r.role_file[i] < r.io_fds.size() ? r.io_fds[(size_t) r.role_file[i]] : m.fd;
            if (fd >= 0) {
                uint64_t done = 0;
                while (done < per) {
                    const ssize_t n = ::pread(fd, dst + at + done, (size_t) (per - done),
                                              (off_t) ((uint64_t) (src - m.base) + done));
                    if (n <= 0) break;
                    done += (uint64_t) n;
                }
                if (done == per) { at += per; continue; }
            }
#endif
            std::memcpy(dst + at, src, (size_t) per);
            at += per;
        }
        return true;
    }
    const uint8_t* b = mapped_blob(r, layer, expert);
    if (b == nullptr) return false;
    std::memcpy(dst, b, (size_t) r.layer_blob_bytes[(size_t) layer]);
    return true;
}

// A blob assembled from the three role slices.  The buffer of a (layer, expert) is reused for another only once its
// blob has not been asked for during `kStageAge` layers (begin_layer) or 256 assemblies, whichever comes first, and
// never while it is being filled: the pool computes a layer's misses before it starts the next, and a fill (the GPU
// cache at startup, an adaptive swap, a helper GPU) copies the blob right away.
//
// `claim_stage` finds or reserves the buffer of `key` (ring.mu held): true when the blob is already there (or being
// filled by another thread - the caller then waits), false when the caller must fill buffer `v`.
template <class R>
inline bool claim_stage(R& r, int64_t key, size_t& v, bool& fill, bool ahead = false) {
    return r.ring.claim(r.io, r.layer_blob_bytes, r.n_expert, key, v, fill, ahead);
}

template <class R>
inline void publish_stage(R& r, size_t v, int64_t layer, bool ok, double us) {
    r.file_us.fetch_add((uint64_t) us, rx);
    if (ok) {
        r.file_read_bytes.fetch_add(r.layer_blob_bytes[(size_t) layer], rx);
        r.file_blob_bytes.fetch_add(r.layer_blob_bytes[(size_t) layer], rx);
    }
    r.ring.release(v, ok, /*drop_pf=*/false);
}

/// Fills buffer `v` (reserved by claim_stage) outside the lock, then publishes it.
template <class R, class O>
inline bool fill_stage(R& r, const O& o, size_t v, int64_t layer, int64_t expert, uint8_t* dst) {
    const auto t0 = Clock::now();
    const bool ok = copy_from_files(r, o, layer, expert, dst);
    publish_stage(r, v, layer, ok, us_since(t0));
    return ok;
}

/// The claimed buffers' blobs: one overlapped batch when unbuffered, else the fetch threads' mapped copies.
template <class R, class O>
inline void fill_many(R& r, const O& o, const std::vector<BlobFill>& todo) {
    if (todo.empty()) return;
    if (!r.direct.empty()) {
        // #286: overlapped batches - every role window of 16 blobs in flight at once; a big batch (the profile
        // fill) on up to 4 threads, a decode layer's few misses on this one
        std::atomic<size_t> next{0};
        auto work = [&] {
            for (size_t at; (at = next.fetch_add(16)) < todo.size();) {
                const size_t k = std::min<size_t>(16, todo.size() - at);
                const auto t0 = Clock::now();
                const bool ok = o.read_direct(todo.data() + at, k);
                const double us = us_since(t0);
                for (size_t i = at; i < at + k; ++i) {
                    const BlobFill& f = todo[i];
                    // a failed batch: each blob again on its own (copy_from_files falls back to the mapping)
                    if (ok) publish_stage(r, f.v, f.layer, true, us / (double) k);
                    else (void) fill_stage(r, o, f.v, f.layer, f.e, f.dst);
                }
            }
        };
        const size_t nt = std::min<size_t>(4, (todo.size() + 15) / 16);
        std::vector<std::thread> th;
        for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
        work();
        for (auto& t : th) t.join();
        return;
    }
    // the page faults of a mapped read are one outstanding request each: several threads keep the SSD's queue full
    std::atomic<size_t> next{0};
    const bool dec = tl_decode;   // the decode gate counts the reads of the threads a decode layer starts
    auto work = [&] {
        tl_decode = dec;
        for (size_t i; (i = next.fetch_add(1)) < todo.size();)
            (void) fill_stage(r, o, todo[i].v, todo[i].layer, todo[i].e, todo[i].dst);
    };
    const size_t nt = std::min<size_t>(todo.size(), (size_t) r.fetch_threads);
    std::vector<std::thread> th;
    for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

template <class R, class O>
inline const uint8_t* staged_blob(R& r, const O& o, int64_t layer, int64_t expert) {
    const int64_t key = layer * r.n_expert + expert;
    size_t v = 0;
    bool fill = false;
    uint8_t* dst = nullptr;
    const auto t0 = Clock::now();
    auto crit = [&] {
        if (!r.io_pf) return;
        r.io.crit_us.fetch_add((uint64_t) us_since(t0), rx);
        r.io.crit_n.fetch_add(1, rx);
    };
    {
        std::unique_lock<std::mutex> lk(r.ring.mu);
        const bool have = claim_stage(r, key, v, fill);
        if (!have && !fill) return nullptr;
        dst = r.ring.buf[v].get();
        if (have) {
            // another thread (a prefetch, a read ahead, the adaptive tier) is filling it: wait for that
            r.ring.cv.wait(lk, [&] { return !r.ring.busy[v] || r.ring.key[v] != key; });
            if (r.ring.key[v] != key) return nullptr;   // its fill failed
            lk.unlock();
            crit();
            return dst;
        }
    }
    const bool ok = fill_stage(r, o, v, layer, expert, dst);
    crit();
    return ok ? dst : nullptr;
}

/// The blob's bytes into `dst` (the prompt path's copies): the RAM copy's or exchange buffer's if held, else the files.
template <class R, class O>
inline bool copy_blob(R& r, const O& o, int64_t layer, int64_t expert, uint8_t* dst) {
    if (r.base == nullptr || dst == nullptr || !r.in_range(layer, expert)) return false;
    const uint64_t bytes = r.layer_blob_bytes[(size_t) layer];
    if (const uint8_t* held = r.core.held_blob(r.index_of(layer, expert)); held != nullptr) {
        std::memcpy(dst, held, (size_t) bytes);
        return true;
    }
    const auto t0 = Clock::now();
    if (!copy_from_files(r, o, layer, expert, dst)) return false;
    r.file_us.fetch_add((uint64_t) us_since(t0), rx);
    r.file_read_bytes.fetch_add(bytes, rx);
    return true;
}

/// `ExpertSource::blob`: the RAM copy's blob, else an exchange buffer's, else the files (staged or mapped).
template <class R, class O>
inline const uint8_t* blob(R& r, const O& o, int64_t layer, int64_t expert) {
    if (r.base == nullptr || !r.in_range(layer, expert)) return nullptr;
    const size_t index = r.index_of(layer, expert);
    const uint8_t* result = nullptr;
    bool from_files = true;
    const auto& core = r.core;
    if (core.ready()) {
        result = core.resident_blob(index);
        if (result != nullptr) {
            r.ram_reads.fetch_add(1, rx);
            from_files = false;
        } else if (const uint8_t* ov = core.override_blob(index); ov != nullptr) {
            result = ov;
            from_files = false;
        }
    }
    if (from_files) {
        if (r.staged()) {
            result = staged_blob(r, o, layer, expert);          // counts its bytes
        } else {
            result = mapped_blob(r, layer, expert);
            if (result != nullptr) {
                r.file_read_bytes.fetch_add(r.layer_blob_bytes[(size_t) layer], rx);
#if defined(__linux__)
                if (r.io_stats) {   // what the page cache held when the kernels were handed the mapping
                    uint64_t total = 0;
                    const uint64_t c = cached_bytes(r, layer, expert, total, false);
                    r.io.cached.fetch_add(c, rx);
                    r.io.uncached.fetch_add(total - c, rx);
                    if (r.gate.on && tl_decode) {
                        r.gate.c.fetch_add(c, rx);
                        r.gate.u.fetch_add(total - c, rx);
                    }
                }
#endif
            }
        }
        if (core.ready() && result != nullptr) r.file_reads.fetch_add(1, rx);
    }
    if (result != nullptr) ++r.reads;
    return result;
}

template <class R>
inline bool transient(const R& r, int64_t layer, int64_t expert) {
    if (!r.staged() || !r.in_range(layer, expert)) return false;
    return r.core.held_blob(r.index_of(layer, expert)) == nullptr;
}

template <class R>
inline double cached_share(const R& r, int64_t samples) {
#if defined(__linux__)
    return fe::sampled_cached_share(r.n_layers, r.n_expert, samples, r.role_ptr, r.role_bytes,
                                    [&r](int64_t l, int64_t e) { return transient(r, l, e); });
#else
    (void) r; (void) samples;
    return -1.0;   // no cheap residency query for a file mapping here: the caller keeps its SSD assumption
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// prefetch
// ---------------------------------------------------------------------------------------------------------------

/// The claim half of `prefetch` (the blobs this call must fill); `zc`: leave the experts the page cache holds whole in
/// the mapping (their keys in zc_keys) - upstream 149, ARCHI_COLD_OVERLAP=4, decided before the lock.
template <class R, class O>
inline void claim_todo(R& r, const O& o, int64_t layer, const int64_t* experts, int64_t n, std::vector<BlobFill>& todo,
                       bool zc) {
    r.zc_keys.clear();
    std::vector<char> zc_ok;
    if (zc && !r.role_ptr.empty() && r.direct.empty() && o.zc_layer(layer)) {
        zc_ok.assign((size_t) n, 0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= r.n_expert) continue;
            if (r.core.held_blob(r.index_of(layer, e)) != nullptr) continue;   // in the RAM copy or exchange buffer
            uint64_t total = 0;
            const uint64_t c = cached_bytes(r, layer, e, total, true);
            zc_ok[(size_t) i] = total > 0 && c >= total ? 1 : 0;   // no residency query (not Linux): never
        }
    }
    std::lock_guard<std::mutex> lk(r.ring.mu);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t e = experts[i];
        if (e < 0 || e >= r.n_expert) continue;
        const size_t index = r.index_of(layer, e);
        if (r.core.held_blob(index) != nullptr) continue;   // in the RAM copy or exchange buffer
        if (!zc_ok.empty() && zc_ok[(size_t) i] && r.ring.of.find(layer * r.n_expert + e) == r.ring.of.end()) {
            r.zc_keys.push_back(layer * r.n_expert + e);   // read from the mapping by the kernels themselves
            continue;
        }
        size_t v = 0;
        bool fill = false;
        if (!claim_stage(r, layer * r.n_expert + e, v, fill) && fill) {
            todo.push_back({v, layer, e, r.ring.buf[v].get()});
            if (r.warm_stamp) {
                const uint32_t s = r.warm_stamp[index].load(rx);
                if (s != 0 && (uint64_t) s + 3 >= r.ring.epoch + 1) r.warm_hits.fetch_add(1, rx);
            }
        }
    }
}

/// claim + fill, the decode's wait counted (`crit`)
template <class R, class O>
inline void claim_and_fill(R& r, const O& o, int64_t layer, const int64_t* experts, int64_t n, bool zc) {
    std::vector<BlobFill> todo;
    const auto t0 = Clock::now();
    claim_todo(r, o, layer, experts, n, todo, zc);
    fill_many(r, o, todo);
    if (r.io_pf && !todo.empty()) {
        r.io.crit_us.fetch_add((uint64_t) us_since(t0), rx);
        r.io.crit_n.fetch_add(1, rx);
    }
}

template <class R, class O>
inline void prefetch(R& r, const O& o, int64_t layer, const int64_t* experts, int64_t n) {
    if (n <= 0 || layer < 0 || layer >= r.n_layers) return;
    if (r.io_fill && r.io_pf && r.direct.empty()) {   // experts.bin: the layer's uncached blobs go to the I/O threads; the
        for (int64_t i = 0; i < n; ++i) {             // kernels that reach one before it lands wait on its pages
            const int64_t e = experts[i];
            if (e < 0 || e >= r.n_expert) continue;
            const size_t index = r.index_of(layer, e);
            if (r.pf_mark && r.pf_mark[index].exchange(0, rx)) {   // read ahead, now asked for
                r.io.pf_used.fetch_add(1, rx);
                r.io.pf_used_bytes.fetch_add(r.layer_blob_bytes[(size_t) layer], rx);
            }
            if (r.core.held_blob(index) != nullptr) continue;
            uint64_t total = 0;
            if (cached_bytes(r, layer, e, total, false) >= total) continue;
            r.io.pf_demand.fetch_add(1, rx);
            r.queue.enqueue(layer, e, false);
        }
        return;
    }
    if (!r.staged()) return;
    claim_and_fill(r, o, layer, experts, n, false);
}

template <class R, class O>
inline int64_t prefetch_begin(R& r, const O& o, int64_t layer, const int64_t* experts, int64_t n) {
    if (n <= 0 || layer < 0 || layer >= r.n_layers) return 0;
    if (!r.staged() || (r.io_fill && r.io_pf)) {
        prefetch(r, o, layer, experts, n);
        return 0;
    }
    claim_and_fill(r, o, layer, experts, n, true);
    return 0;
}

template <class R>
inline bool zc_roles(R& r, int64_t layer, int64_t expert, const uint8_t** p) {
    const int64_t key = layer * r.n_expert + expert;
    if (std::find(r.zc_keys.begin(), r.zc_keys.end(), key) == r.zc_keys.end()) return false;
    for (int k = 0; k < 3; ++k) {
        const size_t i = (size_t) (3 * layer + k);
        p[k] = r.role_ptr[i] + (size_t) ((uint64_t) expert * r.role_bytes[i]);
    }
    const uint64_t bytes = r.layer_blob_bytes[(size_t) layer];
    r.file_read_bytes.fetch_add(bytes, rx);
    if (r.core.ready()) r.file_reads.fetch_add(1, rx);
    ++r.reads;
    r.zc_count.fetch_add(1, rx);
    if (r.io_stats) r.io.cached.fetch_add(bytes, rx);
    if (r.gate.on && tl_decode) r.gate.c.fetch_add(bytes, rx);
    return true;
}

template <class R, class O>
inline void prefetch_pairs(R& r, const O& o, const std::pair<int32_t, int32_t>* pairs, int64_t n) {
    if (r.direct.empty() || pairs == nullptr || n <= 0) return;   // unbuffered only: the mapped fill stays as it was
    std::vector<BlobFill> todo;
    {
        std::lock_guard<std::mutex> lk(r.ring.mu);
        for (int64_t i = 0; i < std::min<int64_t>(n, 64); ++i) {
            const int64_t l = pairs[i].first, e = pairs[i].second;
            if (!r.in_range(l, e)) continue;
            size_t v = 0;
            bool fill = false;
            if (!claim_stage(r, l * r.n_expert + e, v, fill) && fill) todo.push_back({v, l, e, r.ring.buf[v].get()});
        }
    }
    fill_many(r, o, todo);
}

/// Mapped reads: asks the OS for these pairs' blobs ahead.  False when unbuffered, when read-ahead is off, or before open.
template <class R, class O>
inline bool advise_pairs(const R& r, const O& o, const std::pair<int32_t, int32_t>* pairs, int64_t n) {
    if (r.base == nullptr || !r.direct.empty() || !o.read_ahead()) return false;
    for (int64_t i = 0; pairs != nullptr && i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (!r.in_range(l, e)) continue;
        if (r.role_ptr.empty()) {   // experts.bin: the blob is one contiguous range
            if (const uint8_t* b = mapped_blob(r, l, e)) o.willneed(b, r.layer_blob_bytes[(size_t) l]);
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            const size_t i3 = (size_t) (3 * l + k);
            o.willneed(r.role_ptr[i3] + (size_t) ((uint64_t) e * r.role_bytes[i3]), r.role_bytes[i3]);
        }
    }
    return true;
}

/// The GGUF in place asks the OS for the predicted experts' pages, or the I/O threads read them ahead.
template <class R, class O>
inline void warm(R& r, const O& o, int64_t layer, const int64_t* experts, int64_t n) {
    if ((r.role_ptr.empty() && !r.io_pf) || n <= 0 || layer < 0 || layer >= r.n_layers) return;
    uint32_t stamp;
    {
        std::lock_guard<std::mutex> lk(r.ring.mu);
        stamp = (uint32_t) r.ring.epoch + 1;
    }
    for (int64_t j = 0; j < n; ++j) {
        const int64_t e = experts[j];
        if (e < 0 || e >= r.n_expert) continue;
        const size_t index = r.index_of(layer, e);
        if (r.core.ready() && r.core.resident_blob(index) != nullptr) continue;   // in the RAM copy
        if (r.warm_stamp) r.warm_stamp[index].store(stamp, rx);
        r.warm_count.fetch_add(1, rx);
        if (r.io_pf && r.direct.empty() && gate_open(r)) {   // read it ahead on the I/O threads (instead of an madvise hint)
            if (r.io_ahead) r.queue.enqueue(layer, e, true);
            continue;
        }
        if (r.role_ptr.empty()) continue;
        for (int k = 0; k < 3; ++k) {
            const size_t i = (size_t) (3 * layer + k);
            o.willneed(r.role_ptr[i] + (size_t) ((uint64_t) e * r.role_bytes[i]), r.role_bytes[i]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the Linux I/O path (set_io_prefetch)
// ---------------------------------------------------------------------------------------------------------------

/// An I/O thread: takes a (layer, expert), the newest first, and skips it when its pages are cached or it is already
/// staged.  The GGUF in place reads the whole blob into a stage buffer (copy_from_files); experts.bin reads what is not
/// cached into a scratch buffer, so its pages are cached when the kernels read the mapping.
template <class R, class O>
inline void io_worker(const R& rc, const O& o) {
    R& r = const_cast<R&>(rc);
    o.name_thread();
    typename QueueEntryOf<std::remove_reference_t<decltype(r.queue)>>::type job;
    while (r.queue.pop_newest(job)) {   // the newest first: it is the layer that comes next
        const int32_t layer = job.layer, expert = job.expert;
        const bool ahead = job.ahead;
        r.io.pf_jobs.fetch_add(1, rx);
        const size_t index = r.index_of(layer, expert);
        if (r.core.held_blob(index) != nullptr) continue;
#if defined(__linux__)
        if (r.io_fill) {
            static thread_local std::vector<uint8_t> scratch;
            FileSpan sp[3];
            const int ns = spans(r, layer, expert, sp);
            uint64_t got = 0;
            for (int i = 0; i < ns; ++i) {
                if (sp[i].fd < 0 || fe::resident_sampled(sp[i].p, sp[i].n) >= sp[i].n) continue;
                if (scratch.size() < sp[i].n) scratch.resize((size_t) sp[i].n);
                const auto t0 = Clock::now();
                if (fe::pread_full(sp[i].fd, scratch.data(), sp[i].n, sp[i].off)) {
                    r.io.pread_bytes.fetch_add(sp[i].n, rx);
                    r.io.pread_us.fetch_add((uint64_t) us_since(t0), rx);
                    r.io.pread_n.fetch_add(1, rx);
                    got += sp[i].n;
                }
            }
            if (got > 0) {
                r.io.pf_blobs.fetch_add(1, rx);
                r.io.pf_bytes.fetch_add(got, rx);
                if (r.pf_mark && ahead) r.pf_mark[index].store(1, rx);   // scored at the demand
            } else {
                r.io.pf_skips.fetch_add(1, rx);
            }
            continue;
        }
#endif
        uint64_t total = 0;
        if (cached_bytes(r, layer, expert, total, false) >= total) {
            r.io.pf_skips.fetch_add(1, rx);
            continue;
        }
        size_t v = 0;
        bool fill = false;
        uint8_t* dst = nullptr;
        {
            std::lock_guard<std::mutex> lk(r.ring.mu);
            if (r.ring.blob == 0) continue;
            const bool have = claim_stage(r, (int64_t) layer * r.n_expert + expert, v, fill, /*ahead=*/true);
            if (have || !fill) continue;   // already staged or being read, or no buffer
            r.ring.pf[v] = ahead ? 1 : 0;
            dst = r.ring.buf[v].get();
        }
        const bool ok = copy_from_files(r, o, layer, expert, dst);
        r.io.pf_blobs.fetch_add(1, rx);
        if (ok) {
            r.file_read_bytes.fetch_add(r.layer_blob_bytes[(size_t) layer], rx);
            r.io.pf_bytes.fetch_add(r.layer_blob_bytes[(size_t) layer], rx);
        }
        r.ring.release(v, ok, /*drop_pf=*/true);
    }
}

template <class R>
inline void io_stop(R& r) {
    r.queue.request_stop();
    for (std::thread& t : r.io_workers)
        if (t.joinable()) t.join();
    r.io_workers.clear();
#if defined(__linux__)
    for (int f : r.io_fds) ::close(f);
#endif
    r.io_fds.clear();
    r.io_pf = false;
    {
        std::lock_guard<std::mutex> lk(r.queue.mu);
        r.queue.quit = false;
    }
}

/// The Linux I/O path of the mapped file tier: plain descriptors (POSIX_FADV_RANDOM) for the preads, the decode gate,
/// the I/O threads.  No effect elsewhere.
template <class R, class O>
inline void set_io_prefetch(R& r, const O& o, bool on, int threads) {
    io_stop(r);
#if defined(__linux__)
    if (!on) return;
    if (r.base == nullptr || !r.direct.empty()) return;   // unbuffered readers batch their own reads
    std::vector<std::string> paths = r.paths;
    if (paths.empty()) {
        if (r.bin_path.empty()) return;
        paths.push_back(r.bin_path);
    }
    std::vector<int> fds;
    for (const std::string& path : paths) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            for (int f : fds) ::close(f);
            return;
        }
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);   // read exactly the range asked for, no read-ahead beyond it
        fds.push_back(fd);
    }
    r.io_fds = std::move(fds);
    {
        std::lock_guard<std::mutex> lk(r.ring.mu);
        for (uint64_t b : r.layer_blob_bytes) r.ring.blob = std::max(r.ring.blob, b);
    }
    if (!r.warm_stamp) r.warm_stamp.reset(new std::atomic<uint32_t>[(size_t) (r.n_layers * r.n_expert)]());
    r.io_threads = threads > 0 ? threads : 8;
    if (const char* v = archi::env::get("ARCHI_IO_PF_AHEAD")) r.io_ahead = std::strtol(v, nullptr, 10) != 0;
    r.io_fill = r.role_ptr.empty();   // experts.bin: fill the page cache, the kernels read the mapping
    // the decode gate comes with io prefetch; ARCHI_IO_PF_GATE=0 turns it off
    r.gate.configure(archi::env::get("ARCHI_IO_PF_GATE"), archi::env::get("ARCHI_IO_PF_GATE_LO"),
                     archi::env::get("ARCHI_IO_PF_GATE_HI"), archi::env::get("ARCHI_IO_PF_GATE_USEFUL"));
    if (r.io_fill && !r.pf_mark) {
        r.pf_mark.reset(new std::atomic<uint8_t>[(size_t) (r.n_layers * r.n_expert)]);
        for (int64_t i = 0; i < r.n_layers * r.n_expert; ++i) r.pf_mark[(size_t) i].store(0, rx);
    }
    r.io_pf = true;
    r.io_stats = true;
    for (int i = 0; i < r.io_threads; ++i) r.io_workers.emplace_back([r, o] { io_worker(r, o); });
#else
    (void) o; (void) on; (void) threads;
    (void) r.io_threads;   // the Linux path's setting
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// open / close of the mapped files
// ---------------------------------------------------------------------------------------------------------------

/// CS-T: a native pack without experts.bin - every file native_experts.txt names is mapped (no flag - the same
/// retention argument as experts.bin), and an expert's blob [gate rows | up rows | down rows] is three slices of three
/// tensors, possibly in two shards (UD-Q4_K_XL's layer 11).  Nothing is read at open; a blob is assembled when it is
/// asked for (`blob`, into a small pool of buffers) or copied where it is needed (`copy_blob`).
/// `check`: `bool(std::string& err)` - the layout against the GGUF (check_experts_gguf).
template <class R, class Layout, class Check>
inline bool open_gguf(R& r, const Layout& lay, const std::string& gguf, Check&& check, std::string& err) {
    using Map = typename std::remove_reference_t<decltype(r.maps)>::value_type;
    if (!check(err)) { err = "FileExpertSource: " + err; return false; }
    const size_t cut = gguf.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1);
    std::map<std::string, size_t> index;
    r.role_ptr.assign((size_t) (3 * r.n_layers), nullptr);
    r.role_bytes.assign((size_t) (3 * r.n_layers), 0);
    r.role_file.assign((size_t) (3 * r.n_layers), 0);
    for (int64_t l = 0; l < r.n_layers; ++l) {
        const auto& fm = lay.fmt[(size_t) l];
        const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, lay.bytes[(size_t) l] - fm.down_off};
        for (int k = 0; k < 3; ++k) {
            const size_t i = (size_t) (3 * l + k);
            const std::string path = lay.gguf_file.size() > i && !lay.gguf_file[i].empty() ? dir + lay.gguf_file[i]
                                                                                            : gguf;
            auto it = index.find(path);
            if (it == index.end()) {
                Map m;
                const int fd = es::open_read_only(path);
                uint64_t size = 0;
                if (fd < 0 || !es::file_bytes(fd, size) || size == 0) {
                    if (fd >= 0) es::close_file(fd);
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                const uint8_t* view = es::map_read_only(fd, size);
                if (view == nullptr) { es::close_file(fd); err = "FileExpertSource: cannot map " + path; return false; }
                m.fd = fd;
                m.bytes = size;
                m.base = view;
                r.maps.push_back(m);
                r.paths.push_back(path);
                it = index.emplace(path, r.maps.size() - 1).first;
            }
            const Map& m = r.maps[it->second];
            r.role_file[i] = (int) it->second;
            const uint64_t at = lay.gguf_off[i], bytes = per[k] * (uint64_t) r.n_expert;
            if (at > m.bytes || bytes > m.bytes - at) {   // check_experts_gguf proved it; the mapping must agree
                err = "FileExpertSource: an expert span runs past the end of " + path;
                return false;
            }
            r.role_ptr[i] = m.base + (size_t) at;
            r.role_bytes[i] = per[k];
        }
    }
    r.base = r.maps.front().base;       // "opened"; mapped_blob answers nullptr in this mode
    r.warm_stamp.reset(new std::atomic<uint32_t>[(size_t) (r.n_layers * r.n_expert)]());
    for (uint64_t b : r.layer_blob_bytes) r.ring.blob = std::max(r.ring.blob, b);
    return true;
}

/// `FileExpertSource::open`: the pack's geometry, then the GGUF shards in place (no experts.bin, a native layout) or the
/// mapped experts.bin checked against the layout's size.  `close`: `void()`, the owner's close() (a failed GGUF map);
/// `check`: see open_gguf.  `from_gguf` out: which of the two was opened.  False with `err` set.
template <class R, class Layout, class Close, class Check>
inline bool open_pack(R& r, const Layout& layout, uint64_t canonical_blob, const std::string& pack_dir,
                      const std::string& gguf, int64_t n_layers, int64_t n_expert, Close&& close, Check&& check,
                      bool& from_gguf, std::string& path, std::string& err) {
    std::vector<uint64_t> layer_offsets, layer_blob_bytes;
    uint64_t blob_count = 0;
    if (!fe::plan_layer_geometry(layout, n_layers, n_expert, canonical_blob, layer_offsets, layer_blob_bytes, blob_count,
                                 err))
        return false;
    const uint64_t want = layout.total;
    path = pack_dir + "/experts.bin";
    from_gguf = layout.native && !gguf.empty() && !std::filesystem::exists(path);
    if (from_gguf) {   // CS-T: no experts.bin - the model's GGUF shards, read in place
        r.blobs = (int64_t) blob_count;
        r.n_layers = n_layers;
        r.n_expert = n_expert;
        r.layer_offsets = std::move(layer_offsets);
        r.layer_blob_bytes = std::move(layer_blob_bytes);
        if (!open_gguf(r, layout, gguf, check, err)) { close(); return false; }
        r.core.set_geometry(r.n_layers, r.n_expert, r.layer_blob_bytes);
        return true;
    }
    const int fd = es::open_read_only(path);
    if (fd < 0) { err = "FileExpertSource: cannot open " + path; return false; }
    uint64_t have = 0;
    if (!es::file_bytes(fd, have)) { es::close_file(fd); err = "FileExpertSource: cannot stat " + path; return false; }
    if (have != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) have, (unsigned long long) want);
        es::close_file(fd);
        err = buf;
        return false;
    }
    const uint8_t* view = es::map_read_only(fd, want);
    if (view == nullptr) { es::close_file(fd); err = "FileExpertSource: mmap failed on " + path; return false; }
    r.fd = fd;
    r.bin_path = path;
    r.base = view;
    r.blobs = (int64_t) blob_count;
    r.n_layers = n_layers;
    r.n_expert = n_expert;
    r.mapped_bytes = want;
    r.layer_offsets = std::move(layer_offsets);
    r.layer_blob_bytes = std::move(layer_blob_bytes);
    r.core.set_geometry(r.n_layers, r.n_expert, r.layer_blob_bytes);
    return true;
}

/// The file tier's half of close(): the mappings, the counters, the stage ring, the geometry.
template <class R>
inline void close_files(R& r) {
    r.file_reads.store(0);
    if (!r.maps.empty()) {
        for (auto& m : r.maps) {
            if (m.base != nullptr) es::unmap_read_only(m.base, m.bytes);
            if (m.fd >= 0) es::close_file(m.fd);
        }
        r.maps.clear();
        r.base = nullptr;   // one of the views above
    }
    r.role_ptr.clear();
    r.role_bytes.clear();
    r.role_file.clear();
    r.paths.clear();
    r.direct.clear();
    r.ring.reset();
    r.ram_reads.store(0);
    r.warm_stamp.reset();
    r.warm_hits.store(0);
    r.warm_count.store(0);
    r.pf_mark.reset();
    r.zc_keys.clear();
    r.zc_count.store(0);
    r.bin_path.clear();
    r.io_fill = false;
    r.io_stats = false;
    r.io_ahead = true;
    r.io.clear();
    r.queue.dropped.store(0);
    r.gate.reset();
    r.file_read_bytes.store(0);
    r.file_blob_bytes.store(0);
    r.file_us.store(0);
    if (r.base != nullptr) es::unmap_read_only(r.base, r.mapped_bytes);
    if (r.fd >= 0) es::close_file(r.fd);
    r.fd = -1;
    r.base = nullptr;
    r.blobs = 0;
    r.n_layers = 0;
    r.n_expert = 0;
    r.mapped_bytes = 0;
    r.layer_offsets.clear();
    r.layer_blob_bytes.clear();
    r.reads = 0;
}

}  // namespace archi_own::expert_source_driver_b70
