// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/expert_cache_b70.hpp - ArcHitecture M7-4 (Track B2): the host-side state and algorithms of the VRAM
// expert tier (slot arena, residency table, segmented / pieced / uniform allocation, slot fill and verify).
// Header only, C++20.  No engine header is included: every GPU / virtual-memory call goes through CacheMemOps (a
// table of function pointers plus a `void* ctx`, copied by value), so the tests can drive it with mocks and the
// engine passes strata::gpu.
//
// WHY A REFERENCE BUNDLE.  The engine's public class (include/strata/core/expert_cache.hpp) keeps its state in
// private members that its inline accessors (valid(), slots(), slot_offsets(), ...) read directly.  The core
// therefore does not own a second copy of that state: it is constructed, per call, over references to the
// caller's fields (ExpertCacheRefs) and works on them in place.  Nothing is mirrored, so nothing can drift.
//
// The elastic K/V arena (set_vmm, --kv-grow) stays behind the elastic_* ops: its VmmRange is part of the engine's
// public API (ExpertCache::vmm_range()), so the adapter owns it and the core only asks to open / close it.
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::expert_cache_b70 {

inline constexpr int32_t kNotResident = -1;

/// The device side, injected.  Every pointer receives `ctx` as its LAST argument.  A null pointer marks an op the
/// caller does not offer: the core refuses (open*, fill*) or skips (mem_info) as noted per field.
struct CacheMemOps {
    /// free / total VRAM.  Null: no pre-check (the allocation itself decides).
    bool (*mem_info)(size_t* free_bytes, size_t* total_bytes, void* ctx) = nullptr;
    void* (*alloc_device)(size_t bytes, void* ctx) = nullptr;          ///< null result: refused
    void (*free_device)(void* p, void* ctx) = nullptr;                 ///< null p is a no-op
    bool (*memset_device)(void* dst, int value, size_t bytes, void* ctx) = nullptr;
    bool (*copy_h2d)(void* dst, const void* src, size_t bytes, void* ctx) = nullptr;   ///< blocking, compute-queue order
    bool (*copy_d2h)(void* dst, const void* src, size_t bytes, void* ctx) = nullptr;   ///< blocking
    bool (*copy_h2d_async)(void* dst, const void* src, size_t bytes, void* stream, void* ctx) = nullptr;
    bool (*stream_sync)(void* stream, void* ctx) = nullptr;
    bool (*device_sync)(void* ctx) = nullptr;
    const char* (*last_error)(void* ctx) = nullptr;
    uint64_t (*max_alloc_bytes)(void* ctx) = nullptr;                  ///< the device's largest single allocation

    // ---- segmented arena (--vram-elastic): one reserved address range backed by physical segments
    bool (*vmm_available)(void* ctx) = nullptr;                        ///< the runtime offers virtual memory
    uint64_t (*vmm_granularity)(void* ctx) = nullptr;                  ///< 0: unreadable
    void* (*vmm_reserve)(size_t bytes, void* ctx) = nullptr;           ///< null: refused
    void (*vmm_release)(void* va, size_t bytes, void* ctx) = nullptr;  ///< gives the address range back
    void* (*vmm_map)(void* va, size_t bytes, void* ctx) = nullptr;     ///< backs [va, va+bytes); null: no memory; else the segment
    void (*vmm_unmap)(void* va, size_t bytes, void* seg, void* ctx) = nullptr;
    /// A physical chunk on its own and its release (for adapters and mocks; the core's segmented path maps through
    /// vmm_map, which allocates and attaches in one step).
    void* (*vmm_alloc_phys)(size_t bytes, void* ctx) = nullptr;
    void (*vmm_free_phys)(void* chunk, void* ctx) = nullptr;

    // ---- elastic K/V arena (set_vmm): owned by the adapter (the engine's VmmRange is public API)
    bool (*elastic_available)(void* ctx) = nullptr;
    bool (*elastic_open)(uint64_t want_bytes, uint8_t** base, void* ctx) = nullptr;  ///< reserve + map every chunk
    void (*elastic_close)(void* ctx) = nullptr;
    bool (*elastic_active)(void* ctx) = nullptr;

    void* ctx = nullptr;
};

namespace detail {

inline const char* lasterr(const CacheMemOps& o) { return o.last_error != nullptr ? o.last_error(o.ctx) : ""; }

inline bool env_countdown(const char* name) {
    const char* v = archi::env::get(name);
    char* end = nullptr;
    const long n = v != nullptr ? std::strtol(v, &end, 10) : 0;
    if (n <= 0 || end == v) return false;
    char one[8] = "1";
    std::snprintf(one, sizeof one, "%ld", n - 1);   // counts down, so a test can stage several cases
#if defined(_WIN32)
    _putenv_s(name, one);
#else
    ::setenv(name, one, 1);
#endif
    return true;
}

/// ARCHI_TEST_ALLOC_FAIL=N: the first N single allocations of the cache fail as a refused allocation does.
inline bool fake_alloc_fail() { return env_countdown("ARCHI_TEST_ALLOC_FAIL"); }

/// ARCHI_TEST_PIECE_FAIL=N: the first N piece allocations from the second piece on fail (never the first).
inline bool fake_piece_fail(bool first) { return first ? false : env_countdown("ARCHI_TEST_PIECE_FAIL"); }

}  // namespace detail

/// References to the caller's state (the engine's ExpertCache members), by the names the algorithms use.
template <class SegT>
struct ExpertCacheRefs {
    uint8_t*& base;
    int64_t& live_slots;
    int64_t& seg_req;
    int64_t& seg;
    uint64_t& reserved;
    std::vector<SegT*>& segs;
    std::vector<int64_t>& seg_size;
    int64_t& mapped_segs;
    std::vector<int32_t>& residency;
    int64_t& slots;
    int64_t& n_layers;
    int64_t& n_expert;
    int64_t& blob;
    int64_t& next_free;
    int64_t& fills;
    bool& per_layer;
    std::vector<int32_t>& layer_next;
    std::vector<uint64_t>& off;
    int64_t& admitted;
    uint64_t& piece_max;
    bool& alloc_refused;
    std::vector<void*>& pieces;
    std::vector<uint64_t>& size_off;
    int64_t& last_piece_first;
};

template <class SegT>
class ExpertCacheCore {
public:
    /// `elastic_vmm`: the adapter's set_vmm flag as of this call.  `ops` is copied (never keep a pointer to it).
    ExpertCacheCore(const ExpertCacheRefs<SegT>& r, const CacheMemOps& ops, bool elastic_vmm, bool skip_initial_zero = false)
        : base_(r.base), live_slots_(r.live_slots), seg_req_(r.seg_req), seg_(r.seg), reserved_(r.reserved),
          segs_(r.segs), seg_size_(r.seg_size), mapped_segs_(r.mapped_segs), residency_(r.residency),
          slots_(r.slots), n_layers_(r.n_layers), n_expert_(r.n_expert), blob_(r.blob), next_free_(r.next_free),
          fills_(r.fills), per_layer_(r.per_layer), layer_next_(r.layer_next), off_(r.off), admitted_(r.admitted),
          piece_max_(r.piece_max), alloc_refused_(r.alloc_refused), pieces_(r.pieces), size_off_(r.size_off),
          last_piece_first_(r.last_piece_first), ops_(ops), elastic_vmm_(elastic_vmm), skip_initial_zero_(skip_initial_zero) {}

    // ---- sizes ------------------------------------------------------------------------------------------------
    int64_t slot_end(int64_t n) const {
        return !size_off_.empty() ? (int64_t) size_off_[(size_t) n] : off_.empty() ? n * blob_ : (int64_t) off_[(size_t) n];
    }
    int64_t full_bytes() const { return slot_end(slots_); }

    // ---- segmented arena (#533) -------------------------------------------------------------------------------
    bool open_segmented(uint64_t want, std::string& err) {
        if (ops_.vmm_available == nullptr || !ops_.vmm_available(ops_.ctx) || ops_.vmm_granularity == nullptr ||
            ops_.vmm_reserve == nullptr || ops_.vmm_map == nullptr) {
            err = "ExpertCache: --vram-elastic needs virtual memory (sycl_ext_oneapi_virtual_mem), which this GPU's "
                  "runtime does not offer";
            return false;
        }
        const uint64_t gran = ops_.vmm_granularity(ops_.ctx);
        if (gran == 0) {
            err = std::string("ExpertCache: cannot read the allocation granularity: ") + detail::lasterr(ops_);
            return false;
        }
        // a whole number of 2 MiB pages as well: Level Zero reports 64 KiB but refused a 0.49 GiB segment of 64 KiB
        // pages (UR_RESULT_ERROR_INVALID_VALUE, the B70), and CUDA's granularity is 2 MiB
        const uint64_t g = std::lcm(gran, (uint64_t) 2 << 20);
        const uint64_t total = (want + g - 1) / g * g;
        seg_ = (int64_t) (((uint64_t) seg_req_ + g - 1) / g * g);
        void* va = ops_.vmm_reserve((size_t) total, ops_.ctx);
        if (va == nullptr) {
            err = std::string("ExpertCache: cannot reserve the segmented cache's address range: ") + detail::lasterr(ops_);
            return false;
        }
        base_ = static_cast<uint8_t*>(va);
        reserved_ = total;
        for (uint64_t at = 0; at < total; at += (uint64_t) seg_) {
            segs_.push_back(nullptr);
            seg_size_.push_back((int64_t) std::min<uint64_t>((uint64_t) seg_, total - at));
        }
        for (size_t i = 0; i < segs_.size(); ++i) {
            segs_[i] = static_cast<SegT*>(ops_.vmm_map(base_ + (size_t) i * (size_t) seg_, (size_t) seg_size_[i], ops_.ctx));
            if (segs_[i] == nullptr) {
                char buf[240];
                std::snprintf(buf, sizeof buf, "ExpertCache: device allocation failed: segment %zu of %zu (%.2f GiB) of "
                              "the segmented cache could not be backed: %s", i + 1, segs_.size(),
                              (double) seg_size_[i] / 1073741824.0, detail::lasterr(ops_));
                err = buf;
                release_segmented();
                return false;
            }
            mapped_segs_ = (int64_t) i + 1;
        }
        return true;
    }

    void release_segmented() {
        if (base_ != nullptr && ops_.device_sync != nullptr) ops_.device_sync(ops_.ctx);
        for (size_t i = 0; i < segs_.size(); ++i)
            if (segs_[i] != nullptr && ops_.vmm_unmap != nullptr)
                ops_.vmm_unmap(base_ + (size_t) i * (size_t) seg_, (size_t) seg_size_[i], static_cast<void*>(segs_[i]), ops_.ctx);
        if (base_ != nullptr && reserved_ > 0 && ops_.vmm_release != nullptr) ops_.vmm_release(base_, (size_t) reserved_, ops_.ctx);
        segs_.clear();
        seg_size_.clear();
        mapped_segs_ = 0;
        reserved_ = 0;
        base_ = nullptr;
    }

    int64_t mapped_bytes() const {
        if (segs_.empty()) return base_ != nullptr ? full_bytes() : 0;
        int64_t b = 0;
        for (int64_t i = 0; i < mapped_segs_; ++i) b += seg_size_[(size_t) i];
        return b;
    }

    int64_t slots_within(int64_t bytes) const {
        if (bytes >= full_bytes()) return slots_;
        if (bytes <= 0) return 0;
        if (off_.empty()) return blob_ > 0 ? bytes / blob_ : 0;
        // off_[i + 1] is slot i's end: count the slots whose end is at most `bytes`
        return (int64_t) (std::upper_bound(off_.begin() + 1, off_.end(), (uint64_t) bytes) - (off_.begin() + 1));
    }

    bool shrink(int64_t keep_bytes, std::string& err) {
        if (segs_.empty()) {
            err = "the expert cache is not segmented (the engine needs --vram-elastic)";
            return false;
        }
        int64_t keep = 0, at = 0;   // the segments [0, keep) hold the first keep_bytes
        while (keep < (int64_t) segs_.size() && at < keep_bytes) at += seg_size_[(size_t) keep++];
        if (keep >= mapped_segs_) return true;
        if (ops_.device_sync == nullptr || !ops_.device_sync(ops_.ctx)) {
            err = std::string("the device failed before the cache shrank: ") + detail::lasterr(ops_);
            return false;
        }
        for (int64_t i = mapped_segs_ - 1; i >= keep; --i) {
            ops_.vmm_unmap(base_ + (size_t) i * (size_t) seg_, (size_t) seg_size_[(size_t) i],
                           static_cast<void*>(segs_[(size_t) i]), ops_.ctx);
            segs_[(size_t) i] = nullptr;
            mapped_segs_ = i;
        }
        live_slots_ = slots_within(mapped_bytes());
        return true;
    }

    bool grow(int64_t want_bytes, std::string& err) {
        if (segs_.empty()) {
            err = "the expert cache is not segmented (the engine needs --vram-elastic)";
            return false;
        }
        int64_t at = mapped_bytes();
        while (mapped_segs_ < (int64_t) segs_.size() && at + seg_size_[(size_t) mapped_segs_] <= want_bytes) {
            const size_t i = (size_t) mapped_segs_;
            segs_[i] = static_cast<SegT*>(ops_.vmm_map(base_ + i * (size_t) seg_, (size_t) seg_size_[i], ops_.ctx));
            if (segs_[i] == nullptr) {
                err = std::string("the device has no memory for another expert-cache segment: ") + detail::lasterr(ops_);
                live_slots_ = slots_within(mapped_bytes());
                return false;
            }
            at += seg_size_[i];
            ++mapped_segs_;
        }
        live_slots_ = slots_within(mapped_bytes());
        return true;
    }

    // ---- uniform arena ----------------------------------------------------------------------------------------
    bool open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err) {
        close();
        if (!ops_complete()) {
            err = "ExpertCache: the device memory ops are not set";
            return false;
        }
        if (n_slots <= 0) {
            err = "ExpertCache: n_slots must be positive";
            return false;
        }
        if (n_layers <= 0 || n_expert <= 0 || blob_bytes <= 0) {
            err = "ExpertCache: n_layers, n_expert and blob_bytes must all be positive";
            return false;
        }

        const uint64_t want = (uint64_t) n_slots * (uint64_t) blob_bytes;
        alloc_refused_ = false;

        // The allocation is checked against the card, not against the request: the free-VRAM figure is read and
        // compared BEFORE the allocation, and the two numbers are named in the refusal.
        size_t free_b = 0, total_b = 0;
        if (ops_.mem_info != nullptr && ops_.mem_info(&free_b, &total_b, ops_.ctx)) {
            if ((uint64_t) free_b < want) {
                err = "ExpertCache: " + std::to_string(n_slots) + " slots of " +
                      std::to_string((long long) (blob_bytes >> 20)) + " MiB = " +
                      std::to_string((long long) (want >> 20)) + " MiB, but only " +
                      std::to_string((long long) (free_b >> 20)) + " MiB of VRAM is free (" +
                      std::to_string((long long) ((total_b - free_b) >> 20)) + " MiB of " +
                      std::to_string((long long) (total_b >> 20)) + " MiB total). Lower --expert-cache.";
                return false;
            }
        }

        if (seg_req_ > 0) {   // #533: --vram-elastic: physical segments behind one address range (zeroed below)
            if (!open_segmented(want, err)) return false;
        } else if (elastic_ok()) {
            // the elastic K/V: every chunk mapped now; the K/V may later take some of them (and give them back)
            uint8_t* b = nullptr;
            if (!ops_.elastic_open(want, &b, ops_.ctx)) {
                char buf[256];
                std::snprintf(buf, sizeof buf, "ExpertCache: mapping %.2f GiB of VRAM failed: out of memory",
                              (double) want / 1073741824.0);
                err = buf;
                return false;
            }
            base_ = b;
        } else {
            void* taken = ops_.alloc_device((size_t) want, ops_.ctx);
            bool got = taken != nullptr;
            if (got && detail::fake_alloc_fail()) {
                ops_.free_device(taken, ops_.ctx);
                taken = nullptr;
                got = false;
            }
            if (!got) {
                alloc_refused_ = true;
                // The one allocation was refused.  A driver can refuse one large allocation while smaller ones fit
                // (the B70's xe driver, 2026-10-22: 25.5 GiB refused with 26.4 GiB reported free).  Take the cache
                // in pieces instead - an eighth of it at most each - and keep the prefix the device gives;
                // `blob_bytes > 1` keeps open_sized's byte-sized route out (it builds its own pieces).
                const uint64_t piece = std::min(std::max<uint64_t>(want / 8, 256u << 20), max_alloc());
                int64_t fitted = 0;
                if (want > piece && blob_bytes > 1) {
                    std::vector<uint64_t> off((size_t) n_slots + 1, 0);
                    for (size_t i = 0; i < (size_t) n_slots; ++i) off[i + 1] = off[i] + (uint64_t) blob_bytes;
                    if (alloc_pieces(off, piece, true, &fitted, err)) {
                        std::fprintf(stderr, "architec: expert cache: the one allocation of %lld MiB was refused; %lld slots "
                                             "(%lld MiB) taken in pieces instead\n",
                                     (long long) (want >> 20), (long long) fitted,
                                     (long long) (slot_end(fitted) >> 20));
                        start_tables(fitted, n_layers, n_expert, blob_bytes);
                        return true;
                    }
                }
                base_ = nullptr;
                err = "ExpertCache: device allocation of " + std::to_string((long long) (want >> 20)) + " MiB failed: " +
                      detail::lasterr(ops_);
                return false;
            }
            base_ = static_cast<uint8_t*>(taken);
        }
        // Zeroed so a slot read before it is filled is a DETERMINISTIC wrong answer rather than whatever the
        // allocator handed back.
        if (!skip_initial_zero_) {
            if (!ops_.memset_device(base_, 0, (size_t) want, ops_.ctx)) {
                err = std::string("ExpertCache: zeroing the slot arena failed: ") + detail::lasterr(ops_);
                close();
                return false;
            }
        }

        start_tables(n_slots, n_layers, n_expert, blob_bytes);
        return true;
    }

    void start_tables(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes) {
        residency_.assign((size_t) (n_layers * n_expert), kNotResident);
        slots_ = n_slots;
        live_slots_ = n_slots;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        blob_ = blob_bytes;
        next_free_ = 0;
        fills_ = 0;
        admitted_ = 0;
        // R4.2g: each layer starts at the bottom of its own range.  Built here rather than lazily so `admit`
        // stays allocation-free on the token path.
        seed_layer_cursors(n_layers);
    }

    // ---- sized arena (pieces) ---------------------------------------------------------------------------------
    // The slots in runs of at most piece_max bytes, taken from the end so the last run (the prompt path's loan) is
    // the largest; each run one allocation.  off_ gets each slot's address relative to slot 0's (modulo 2^64: the
    // kernels add it to slot 0's address), size_off_ the offsets by size.
    bool alloc_pieces(const std::vector<uint64_t>& size_off, uint64_t piece_max, bool best_effort, int64_t* fitted,
                      std::string& err) {
        const size_t n = size_off.size() - 1;
        const uint64_t want = size_off.back();
        if (!best_effort) {
            size_t free_b = 0, total_b = 0;
            if (ops_.mem_info != nullptr && ops_.mem_info(&free_b, &total_b, ops_.ctx) && (uint64_t) free_b < want) {
                err = "ExpertCache: " + std::to_string((long long) (want >> 20)) + " MiB of slots, but only " +
                      std::to_string((long long) (free_b >> 20)) + " MiB of VRAM is free";
                return false;
            }
        }
        std::vector<size_t> first;   // each run's first slot, from the last run back
        for (size_t end = n; end > 0;) {
            size_t b = end;
            while (b > 0 && size_off[end] - size_off[b - 1] <= piece_max) --b;
            if (b == end) { err = "ExpertCache: a slot is larger than the device's largest allocation"; return false; }
            first.push_back(b);
            end = b;
        }
        std::reverse(first.begin(), first.end());
        std::vector<uint64_t> addr(n + 1, 0);
        size_t done = 0;   // pieces actually allocated (a best-effort stop leaves the tail unallocated)
        for (size_t r = 0; r < first.size(); ++r) {
            const size_t lo = first[r], hi = r + 1 < first.size() ? first[r + 1] : n;
            const uint64_t bytes = size_off[hi] - size_off[lo];
            void* p = ops_.alloc_device((size_t) bytes, ops_.ctx);
            bool got = p != nullptr;
            if (got && detail::fake_piece_fail(r == 0)) {
                ops_.free_device(p, ops_.ctx);
                p = nullptr;
                got = false;
            }
            if (!got || (!skip_initial_zero_ && !ops_.memset_device(p, 0, (size_t) bytes, ops_.ctx))) {
                if (p != nullptr) ops_.free_device(p, ops_.ctx);
                // best effort: the pieces before this one stay, the slots they cover are the cache
                if (best_effort && r > 0) {
                    if (fitted != nullptr) *fitted = (int64_t) first[r];
                    break;
                }
                err = "ExpertCache: device allocation of " + std::to_string((long long) (bytes >> 20)) + " MiB (a piece of " +
                      std::to_string((long long) (want >> 20)) + " MiB) failed: " + detail::lasterr(ops_);
                close();
                return false;
            }
            if (r == 0) base_ = static_cast<uint8_t*>(p);
            else pieces_.push_back(p);
            const uint64_t at = (uint64_t) (uintptr_t) p - (uint64_t) (uintptr_t) base_;
            for (size_t i = lo; i <= hi; ++i) addr[i] = at + (size_off[i] - size_off[lo]);
            if (best_effort && fitted != nullptr) *fitted = (int64_t) hi;   // slots [0, hi) are covered
            ++done;
        }
        if (best_effort && fitted != nullptr && *fitted <= 0) {
            err = "ExpertCache: not even one piece of the cache could be allocated";
            close();
            return false;
        }
        // the last ALLOCATED piece's first slot: the slots from it lie back to back (a best-effort stop takes pieces
        // [0, done), and `first.back()` would name an unallocated one)
        last_piece_first_ = done > 1 ? (int64_t) first[done - 1] : 0;
        off_ = std::move(addr);
        size_off_ = size_off;
        return true;
    }

    bool open_pieces(const std::vector<uint64_t>& size_off, std::string& err) {
        return alloc_pieces(size_off, piece_max_, false, nullptr, err);
    }

    bool zero_arena() {
        if (base_ == nullptr) return true;
        if (!pieces_.empty()) {
            // If pieces were opened with skip_initial_zero_, zero each live slot explicitly.
            if (skip_initial_zero_) {
                for (int32_t s = 0; s < (int32_t) live_slots_; ++s)
                    if (!zero_slot(s)) return false;
            }
            return true;
        }
        return ops_.memset_device(base_, 0, (size_t) std::max<int64_t>(mapped_bytes(), 0), ops_.ctx);
    }

    /// M7-5 (A3): zeroes a single slot (used as fail-safe for any slot left unfilled when skip_initial_zero is active).
    bool zero_slot(int32_t slot) {
        uint8_t* dst = device_slot(slot);
        if (dst == nullptr || ops_.memset_device == nullptr) return false;
        const int64_t n = slot_end((int64_t) slot + 1) - slot_end((int64_t) slot);
        if (n <= 0) return true;
        return ops_.memset_device(dst, 0, (size_t) n, ops_.ctx);
    }

    bool open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert, std::string& err) {
        if (slot_bytes.empty()) { err = "ExpertCache: no slots"; return false; }
        int64_t mx = 0;
        std::vector<uint64_t> off(slot_bytes.size() + 1, 0);
        for (size_t i = 0; i < slot_bytes.size(); ++i) {
            // 256-byte aligned slots, so every blob starts where the kernels' vector loads expect it
            off[i + 1] = off[i] + ((uint64_t) slot_bytes[i] + 255) / 256 * 256;
            mx = slot_bytes[i] > mx ? slot_bytes[i] : mx;
        }
        if (piece_max_ > 0 && off.back() > piece_max_ && seg_req_ == 0 && !elastic_ok()) {
            close();
            if (!open_pieces(off, err)) return false;
            start_tables((int64_t) slot_bytes.size(), n_layers, n_expert, mx);
            return true;   // start_tables seeded the cursors on these slots: nothing below to redo
        }
        // one allocation of the summed size, through the uniform path's checks: n "slots" of 1 byte
        if (!open((int64_t) off.back(), n_layers, n_expert, 1, err)) {
            // The one allocation was refused (`alloc_refused_` says the allocation, not the pre-check, was what
            // failed): try the same arena in pieces of an eighth (at least 256 MiB, at most the device's largest
            // allocation), keeping the prefix the device gives.
            const uint64_t want = off.back();
            const uint64_t piece = std::min(std::max<uint64_t>(want / 8, 256u << 20), max_alloc());
            int64_t fitted = 0;
            if (alloc_refused_ && want > piece && alloc_pieces(off, piece, true, &fitted, err)) {
                std::fprintf(stderr, "architec: expert cache: the one allocation of %lld MiB was refused; %lld slots "
                                     "(%lld MiB) taken in pieces instead\n",
                             (long long) (want >> 20), (long long) fitted, (long long) (slot_end(fitted) >> 20));
                start_tables(fitted, n_layers, n_expert, mx);   // seeds the layers' cursors on these slots (#369)
                return true;
            }
            return false;
        }
        slots_ = (int64_t) slot_bytes.size();
        live_slots_ = slots_;
        blob_ = mx;
        off_ = std::move(off);
        // #369: each layer's cursor at the bottom of its own range, as open() seeds it - open() above ran on
        // byte-sized "slots", so its seeds are not slot indices
        seed_layer_cursors(n_layers);
        return true;
    }

    void close() {
        off_.clear();
        size_off_.clear();
        last_piece_first_ = 0;
        for (void* p : pieces_)
            if (ops_.free_device != nullptr) ops_.free_device(p, ops_.ctx);
        pieces_.clear();
        if (!segs_.empty()) {
            release_segmented();
        } else if (ops_.elastic_active != nullptr && ops_.elastic_active(ops_.ctx)) {
            if (ops_.elastic_close != nullptr) ops_.elastic_close(ops_.ctx);   // unmaps and frees every chunk it still holds
            base_ = nullptr;
        } else if (base_ != nullptr) {
            if (ops_.free_device != nullptr) ops_.free_device(base_, ops_.ctx);
            base_ = nullptr;
        }
        residency_.clear();
        slots_ = 0;
        live_slots_ = 0;
        n_layers_ = 0;
        n_expert_ = 0;
        blob_ = 0;
        next_free_ = 0;
        fills_ = 0;
        admitted_ = 0;
        layer_next_.clear();
    }

    // ---- lookup / admission -----------------------------------------------------------------------------------
    /// Layer `l` owns `[l*q, (l+1)*q)` with `q = slots_ / n_layers_`; the LAST layer takes whatever is left over.
    void layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const {
        lo = 0;
        hi = 0;
        if (n_layers_ <= 0 || slots_ <= 0 || layer < 0 || layer >= n_layers_) return;
        const int64_t q = slots_ / n_layers_;
        lo = layer * q;
        hi = (layer == n_layers_ - 1) ? slots_ : (layer + 1) * q;
    }

    int32_t slot_of(int64_t layer, int64_t expert) const {
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
        return residency_[(size_t) (layer * n_expert_ + expert)];
    }

    int32_t admit(int64_t layer, int64_t expert) {
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
        const size_t at = (size_t) (layer * n_expert_ + expert);
        if (residency_[at] != kNotResident) return residency_[at];
        // R4.2g: THE PER-LAYER PATH.  Same "no eviction" rule, but the ceiling is this layer's own range rather
        // than one counter shared by all layers.
        if (per_layer_) {
            if (layer_next_.empty()) return kNotResident;
            int64_t lo = 0, hi = 0;
            layer_slot_range(layer, lo, hi);
            if ((int64_t) layer_next_[(size_t) layer] >= hi) return kNotResident;   // this layer's quota is full
            residency_[at] = layer_next_[(size_t) layer]++;
            ++admitted_;
            return residency_[at];
        }
        if (next_free_ >= live_slots_) return kNotResident;   // full: no eviction, deliberately
        residency_[at] = (int32_t) next_free_;
        return (int32_t) next_free_++;
    }

    uint8_t* device_slot(int32_t slot) const {
        if (slot < 0 || slot >= slots_) return nullptr;
        if (!off_.empty()) return base_ + off_[(size_t) slot];
        return base_ + (size_t) slot * (size_t) blob_;
    }

    // ---- fill / verify ----------------------------------------------------------------------------------------
    /// Asynchronous on `stream` (the caller orders it).  `bytes` 0 = the whole slot.
    bool fill_slot_async(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes) {
        const size_t n = fill_size(bytes);
        uint8_t* dst = device_slot(slot);
        if (dst == nullptr) {
            err = "ExpertCache::fill_slot: slot " + std::to_string(slot) + " is outside 0.." +
                  std::to_string(slots_ - 1);
            return false;
        }
        if (host_blob == nullptr) {
            err = "ExpertCache::fill_slot: the host blob is null";
            return false;
        }
        if (!ops_.copy_h2d_async(dst, host_blob, n, stream, ops_.ctx)) {
            err = std::string("ExpertCache::fill_slot: ") + detail::lasterr(ops_);
            return false;
        }
        ++fills_;
        return true;
    }

    /// Blocking (the startup profile fill: no stream order to lean on).
    bool fill_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
        const size_t n = fill_size(bytes);
        uint8_t* dst = device_slot(slot);
        if (dst == nullptr) {
            err = "ExpertCache::fill_slot_blocking: slot outside the arena";
            return false;
        }
        if (host_blob == nullptr) {
            err = "ExpertCache::fill_slot_blocking: the host blob is null";
            return false;
        }
        if (!ops_.copy_h2d(dst, host_blob, n, ops_.ctx)) {
            err = std::string("ExpertCache::fill_slot_blocking: ") + detail::lasterr(ops_);
            return false;
        }
        ++fills_;
        return true;
    }

    /// The blocking copy's stream and ordering, queued: many slots, one `sync_queued` at the end.
    bool fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
        const size_t n = fill_size(bytes);
        uint8_t* dst = device_slot(slot);
        if (dst == nullptr || host_blob == nullptr) {
            err = dst == nullptr ? "ExpertCache::fill_slot_queued: slot outside the arena"
                                 : "ExpertCache::fill_slot_queued: the host blob is null";
            return false;
        }
        if (!ops_.copy_h2d_async(dst, host_blob, n, nullptr, ops_.ctx)) {
            err = std::string("ExpertCache::fill_slot_queued: ") + detail::lasterr(ops_);
            return false;
        }
        ++fills_;
        return true;
    }

    bool sync_queued(std::string& err) {
        if (!ops_.stream_sync(nullptr, ops_.ctx)) {
            err = std::string("ExpertCache::sync_queued: ") + detail::lasterr(ops_);
            return false;
        }
        return true;
    }

    bool verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
        const int64_t nb = bytes > 0 && bytes <= blob_ ? bytes : blob_;
        const uint8_t* src = device_slot(slot);
        if (src == nullptr) {
            err = "ExpertCache::verify_slot: slot outside the arena";
            return false;
        }
        // A blocking read-back: this is a startup check, and a check that can be read before it has happened is
        // not a check.  It also synchronises the fills queued before it.
        std::vector<uint8_t> got((size_t) nb);
        if (!ops_.copy_d2h(got.data(), src, (size_t) nb, ops_.ctx)) {
            err = std::string("ExpertCache::verify_slot: ") + detail::lasterr(ops_);
            return false;
        }
        if (std::memcmp(got.data(), host_blob, (size_t) nb) != 0) {
            size_t first = 0;
            while (first < (size_t) nb && got[first] == host_blob[first]) ++first;
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "ExpertCache::verify_slot: slot %d differs from the arena at byte %llu (of %lld)",
                          (int) slot, (unsigned long long) first, (long long) blob_);
            err = buf;
            return false;
        }
        return true;
    }

private:
    bool ops_complete() const {
        return ops_.alloc_device != nullptr && ops_.free_device != nullptr && ops_.memset_device != nullptr &&
               ops_.copy_h2d != nullptr && ops_.copy_d2h != nullptr && ops_.copy_h2d_async != nullptr &&
               ops_.stream_sync != nullptr && ops_.device_sync != nullptr;
    }
    bool elastic_ok() const {
        return elastic_vmm_ && ops_.elastic_available != nullptr && ops_.elastic_open != nullptr &&
               ops_.elastic_available(ops_.ctx);
    }
    uint64_t max_alloc() const { return ops_.max_alloc_bytes != nullptr ? ops_.max_alloc_bytes(ops_.ctx) : ~uint64_t{0}; }
    size_t fill_size(int64_t bytes) const { return (size_t) (bytes > 0 && bytes <= blob_ ? bytes : blob_); }
    void seed_layer_cursors(int64_t n_layers) {
        layer_next_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
        for (int64_t l = 0; l < n_layers; ++l) {
            int64_t lo = 0, hi = 0;
            layer_slot_range(l, lo, hi);
            layer_next_[(size_t) l] = (int32_t) lo;
        }
    }

    uint8_t*& base_;
    int64_t& live_slots_;
    int64_t& seg_req_;
    int64_t& seg_;
    uint64_t& reserved_;
    std::vector<SegT*>& segs_;
    std::vector<int64_t>& seg_size_;
    int64_t& mapped_segs_;
    std::vector<int32_t>& residency_;
    int64_t& slots_;
    int64_t& n_layers_;
    int64_t& n_expert_;
    int64_t& blob_;
    int64_t& next_free_;
    int64_t& fills_;
    bool& per_layer_;
    std::vector<int32_t>& layer_next_;
    std::vector<uint64_t>& off_;
    int64_t& admitted_;
    uint64_t& piece_max_;
    bool& alloc_refused_;
    std::vector<void*>& pieces_;
    std::vector<uint64_t>& size_off_;
    int64_t& last_piece_first_;
    CacheMemOps ops_;          // by value: never a pointer to the caller's (possibly temporary) table
    bool elastic_vmm_;
    bool skip_initial_zero_ = false;
};

}  // namespace archi_own::expert_cache_b70
