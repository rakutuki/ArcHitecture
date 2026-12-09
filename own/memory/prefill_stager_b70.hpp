// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/prefill_stager_b70.hpp - ArcHitecture M6-W2: prefill "wait copy" reduction.
// Header only, C++20.  Pure host code (no GPU): the stager's pinned-buffer copy with non-temporal AVX-512 stores
// (the destination is read next by the GPU's PCIe DMA, so a read-for-ownership and L3 pollution are wasted), and the
// prefill ring / stager-ring depth rules.
#pragma once

#include "pinned_copy_hook.hpp"
#include "runtime/env_b70.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace archi_own::prefill_stager_b70 {

// ArcHitecture-H: the AVX-512 NT copy of a generic x86-64-v3 build lives in its own TU (engine/platform/
// pinned_copy_avx512.cpp, compiled with -mavx512f) and registers itself in pinned_copy_hook.hpp.  This header never
// executes a 512-bit instruction unless the CPU and the OS run them (CPUID + XCR0 checked at run time).
#if defined(__AVX512F__)
inline constexpr bool kHaveAvx512 = true;      // compile-time AVX-512 build (zen5-b70-native)
#else
inline constexpr bool kHaveAvx512 = false;
#endif

namespace isa_detail {
inline bool env_is_one(const char* name) {
    const char* v = archi::env::get(name);
    return v != nullptr && v[0] == '1';
}
// CPU + OS run AVX-512F: OSXSAVE (1.0:ECX[27]), XCR0 & 0xE6 == 0xE6, AVX512F (7.0:EBX[16]).
inline bool cpu_avx512f_raw() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int x[4] = {0, 0, 0, 0};
    __cpuidex(x, 0, 0);
    if (x[0] < 7) return false;
    __cpuidex(x, 1, 0);
    if (!(((unsigned) x[2] >> 27) & 1u)) return false;
    if ((_xgetbv(0) & 0xE6) != 0xE6) return false;
    __cpuidex(x, 7, 0);
    return (((unsigned) x[1] >> 16) & 1u) != 0;
#elif defined(__x86_64__) || defined(__i386__)
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(0, 0, a, b, c, d);
    if (a < 7) return false;
    __cpuid_count(1, 0, a, b, c, d);
    if (!((c >> 27) & 1u)) return false;
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 0xE6u) != 0xE6u) return false;
    __cpuid_count(7, 0, a, b, c, d);
    return ((b >> 16) & 1u) != 0;
#else
    return false;
#endif
}
}  // namespace isa_detail

/// The CPU and the OS run AVX-512F.  ARCHI_FORCE_AVX2=1 (legacy STRATA_FORCE_AVX2=1 as fallback) answers false (read on
/// every call, so a test can flip it; the CPUID part is cached).
inline bool runtime_avx512f_ok() {
    if (isa_detail::env_is_one("ARCHI_FORCE_AVX2")) return false;
    static const bool hw = isa_detail::cpu_avx512f_raw();
    return hw;
}

/// An AVX-512 NT copy is available now: built in (AVX-512 build) or registered by pinned_copy_avx512.cpp, and the CPU
/// and the OS run it.
inline bool have_avx512_runtime() {
#if defined(__AVX512F__)
    return runtime_avx512f_ok();
#else
    return avx512_nt_fn_slot().load(std::memory_order_acquire) != nullptr && runtime_avx512f_ok();
#endif
}

// dst: host pinned memory.  NT path (use_nt, bytes >= 4096): AVX-512 when the CPU runs it and dst is 64-byte aligned,
// else AVX2 (dst 32-byte aligned), else std::memcpy.  The stores need the alignment to stay full-line write-combining.
// The sfence makes the stores globally visible before the caller publishes the job (ready.store(release)) and the DMA
// is queued.
inline void copy_to_pinned_b70(void* dst, const void* src, size_t bytes, bool use_nt) {
    if (bytes == 0) return;
    if (use_nt && bytes >= 4096 && (reinterpret_cast<uintptr_t>(dst) & 63u) == 0 && have_avx512_runtime()) {
#if defined(__AVX512F__)
        uint8_t* d = static_cast<uint8_t*>(dst);
        const uint8_t* s = static_cast<const uint8_t*>(src);
        size_t i = 0;
        for (; i + 256 <= bytes; i += 256) {
            const __m512i a = _mm512_loadu_si512(static_cast<const void*>(s + i));
            const __m512i b = _mm512_loadu_si512(static_cast<const void*>(s + i + 64));
            const __m512i c = _mm512_loadu_si512(static_cast<const void*>(s + i + 128));
            const __m512i e = _mm512_loadu_si512(static_cast<const void*>(s + i + 192));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i), a);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i + 64), b);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i + 128), c);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i + 192), e);
        }
        for (; i + 64 <= bytes; i += 64)
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i), _mm512_loadu_si512(static_cast<const void*>(s + i)));
        if (i < bytes) std::memcpy(d + i, s + i, bytes - i);
        _mm_sfence();   // flush the write-combining buffers
        return;
#else
        if (CopyNtFn fn = avx512_nt_fn_slot().load(std::memory_order_acquire)) {
            fn(dst, src, bytes);
            return;
        }
#endif
    }
#if defined(__AVX2__)
    if (use_nt && bytes >= 4096 && (reinterpret_cast<uintptr_t>(dst) & 31u) == 0) {
        uint8_t* d = static_cast<uint8_t*>(dst);
        const uint8_t* s = static_cast<const uint8_t*>(src);
        size_t i = 0;
        for (; i + 128 <= bytes; i += 128) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 32));
            const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 64));
            const __m256i e = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 96));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i), a);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 32), b);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 64), c);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 96), e);
        }
        for (; i + 32 <= bytes; i += 32)
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i)));
        if (i < bytes) std::memcpy(d + i, s + i, bytes - i);
        _mm_sfence();
        return;
    }
#endif
    (void) use_nt;
    std::memcpy(dst, src, bytes);
}

// The streamed expert ring's slot count (the caller's `T >= STREAM_ALL_MIN ? big : STAGE` stays outside).
// ring_override > 0 wins (generate.cpp's set_ring_override(96) fallback contract).  A 24 GiB+ card with T >= 8192 takes
// target_slots whatever pinned_share is; others keep the earlier rule (384..512 pinned, else 96).
inline int ring_slots_b70(size_t T, uint64_t blob_bytes, uint64_t dev_total_bytes, double pinned_share,
                          int ring_override, int ring_max, int target_slots = 384) {
    const uint64_t blob = std::max<uint64_t>(blob_bytes, 1);
    int r;
    if (ring_override > 0) {
        r = ring_override;
    } else if (T >= 8192 && dev_total_bytes >= (24ull << 30)) {
        r = target_slots;
    } else {
        const int pinned = T >= 8192 ? (int) std::clamp<uint64_t>((800ull << 20) / blob, 384, 512) : 384;
        r = pinned_share >= 0.9 ? pinned : 96;
    }
    r = (int) std::min<uint64_t>((uint64_t) r, dev_total_bytes / 8 / blob);
    return std::clamp<int>(r, 16, ring_max);
}

// The stager's pinned host ring: the RAM profile (!files) 32 deep (was 16; +16 blobs of pinned RAM), the SSD profile as is.
inline int stager_k_ring_b70(int default_k_ring, bool files) { return files ? default_k_ring : 32; }

// ---------------------------------------------------------------------------------------------------------------------
// ArcHitecture M7-4 (Wave 2, B4): the prefill path's host layers, GPU-free.  The engine supplies the device calls as
// plain function tables copied BY VALUE (no pointers to stack temporaries, no engine types here).  A device event is
// never passed as a heap handle: the tables take a fixed `uint32_t slot` and the engine-side adapter keeps the events
// in a fixed array it owns (RAII), so no event is allocated per chunk.
// ---------------------------------------------------------------------------------------------------------------------

/// Pinned host allocation.  `force_pageable`: every pinned allocation is refused (ARCHI_TEST_PAGEABLE).
struct HostAllocOps {
    void* ctx = nullptr;
    bool (*alloc_host)(void* ctx, void** out, size_t bytes) = nullptr;
    void (*free_host)(void* ctx, void* p) = nullptr;
    bool force_pageable = false;
    bool try_alloc(void** out, size_t bytes) const {
        if (force_pageable || alloc_host == nullptr) return false;
        return alloc_host(ctx, out, bytes) && *out != nullptr;
    }
    void release(void* p) const { if (p != nullptr && free_host != nullptr) free_host(ctx, p); }
};

/// A host table the GPU reads or writes every layer: pinned when it can be, else a std::vector (pageable, copied).
/// resize keeps no contents.  The device copies (to_device / from_device) are the engine's; `pinned()` says which kind.
template <class T> class HostVec {
public:
    HostVec() = default;
    explicit HostVec(const HostAllocOps& ops) : ops_(ops) {}
    HostVec(const HostVec&) = delete;
    HostVec& operator=(const HostVec&) = delete;
    ~HostVec() { release(); }
    void bind(const HostAllocOps& ops) { ops_ = ops; }
    void resize(size_t n) {
        if (n > cap_) {
            release();
            void* p = nullptr;
            if (ops_.try_alloc(&p, n * sizeof(T))) { pinned_ = static_cast<T*>(p); cap_ = n; }
            else { pinned_ = nullptr; fallback_.resize(n); cap_ = n; }
        }
        n_ = n;
    }
    T* data() { return pinned_ != nullptr ? pinned_ : fallback_.data(); }
    size_t size() const { return n_; }
    bool pinned() const { return pinned_ != nullptr; }
    T& operator[](size_t i) { return data()[i]; }
private:
    void release() {
        if (pinned_ != nullptr) ops_.release(pinned_);
        pinned_ = nullptr;
        fallback_.clear();
        cap_ = n_ = 0;
    }
    HostAllocOps ops_;
    T* pinned_ = nullptr;
    std::vector<T> fallback_;
    size_t cap_ = 0, n_ = 0;
};

/// The copy / event calls of PinnedUpload and StagerCore.  `slot` names an event in the adapter's fixed array.
struct CopyEventOps {
    void* ctx = nullptr;
    bool (*event_create)(void* ctx, uint32_t slot) = nullptr;
    void (*event_destroy)(void* ctx, uint32_t slot) = nullptr;
    bool (*event_sync)(void* ctx, uint32_t slot) = nullptr;                      // never recorded: returns at once
    bool (*event_record)(void* ctx, uint32_t slot, void* stream) = nullptr;
    bool (*copy_h2d_async)(void* ctx, void* dst, const void* src, size_t bytes, void* stream) = nullptr;
    bool (*stream_sync)(void* ctx, void* stream) = nullptr;
};

/// #1712 (upstream b97a36a4): a chunk's small int32 tables go up from a pinned buffer; the event (fixed `slot`) holds
/// the next upload back until the last one has left the buffer.  No pinned RAM (or a table larger than the buffer): the
/// copy is made from the caller's memory and the stream is waited for.
class PinnedUpload {
public:
    PinnedUpload() = default;
    PinnedUpload(const PinnedUpload&) = delete;
    PinnedUpload& operator=(const PinnedUpload&) = delete;
    ~PinnedUpload() { release(); }
    void bind(const HostAllocOps& host, const CopyEventOps& ev, uint32_t slot) { host_ = host; ev_ = ev; slot_ = slot; }
    void init(size_t count) {   // at least `count` ints; a larger count takes a larger buffer once the last copy is out
        if (host_.force_pageable || (p_ && count <= n_)) return;
        if (p_) {
            if (live_ && !ev_.event_sync(ev_.ctx, slot_)) return;   // keep the old buffer: begin() then falls back
            release();
        }
        void* q = nullptr;
        if (!host_.try_alloc(&q, count * sizeof(int32_t))) { p_ = nullptr; return; }
        p_ = static_cast<int32_t*>(q);
        n_ = count;
        if (!ev_.event_create(ev_.ctx, slot_)) { host_.release(p_); p_ = nullptr; n_ = 0; live_ = false; }
        else live_ = true;
    }
    bool upload(void* dst, const int32_t* src, size_t count, void* stream) {
        const size_t bytes = count * sizeof(int32_t);
        if (!p_ || count > n_) return ev_.copy_h2d_async(ev_.ctx, dst, src, bytes, stream) && ev_.stream_sync(ev_.ctx, stream);
        if (!ev_.event_sync(ev_.ctx, slot_)) return false;   // the previous upload is out of the buffer
        std::memcpy(p_, src, bytes);
        return ev_.copy_h2d_async(ev_.ctx, dst, p_, bytes, stream) && ev_.event_record(ev_.ctx, slot_, stream);
    }
    /// For several copies out of one buffer: the pinned buffer once the last upload has left it (nullptr: none of
    /// `count` ints, so copy from the source and wait for the stream), then end() once the copies are queued.
    int32_t* begin(size_t count) { return p_ && count <= n_ && ev_.event_sync(ev_.ctx, slot_) ? p_ : nullptr; }
    bool end(void* stream) { return ev_.event_record(ev_.ctx, slot_, stream); }
    void release() {
        if (live_) ev_.event_destroy(ev_.ctx, slot_);
        if (p_) host_.release(p_);
        p_ = nullptr;
        n_ = 0;
        live_ = false;
    }
private:
    HostAllocOps host_;
    CopyEventOps ev_;
    uint32_t slot_ = 0;
    int32_t* p_ = nullptr;
    size_t n_ = 0;
    bool live_ = false;
};

/// ARCHI_HANDOFF_PIPE: rows [r0, r0 + nr) of piece i of a T-row chunk in P pieces (both sides of a hand-off).
inline void handoff_piece_b70(int64_t T, int P, int i, int64_t& r0, int64_t& nr) {
    const int64_t per = (T + P - 1) / P;
    r0 = std::min<int64_t>(T, (int64_t) i * per);
    nr = std::min<int64_t>(T, r0 + per) - r0;
}
/// ARCHI_HANDOFF_PIPE=P: 2..pieces_max -> P, anything else (0 / 1) -> 0 (the one copy).  `env` null: `dflt`.
inline int handoff_pipe_pieces_b70(const char* env, int dflt, int pieces_max) {
    const int p = env ? (int) std::strtol(env, nullptr, 10) : dflt;
    return p >= 2 ? std::min(p, pieces_max) : 0;
}

/// The stager: worker threads copy the unpinned experts' blobs into a ring of pinned buffers, ahead of the launching
/// thread.  Job j (a layer's j-th unpinned expert, in launch order) lands in buffer j % kRing, free again once the DMA of
/// job j - kRing (`issued_one`) is done.  head = gen(16) << 48 | n(24) << 24 | next index(24): a claim is a CAS on the
/// generation the thread woke for, so a thread late from the previous layer can never take a job of this one.  The
/// ring's events are fixed slots 0..kRing-1 of the adapter; no per-chunk allocation but the job vector handed in.
class StagerCore {
public:
    struct Job { const uint8_t* src; size_t bytes; void* from = nullptr; int32_t l = 0, e = 0; };
    struct Ops {
        HostAllocOps host;
        CopyEventOps ev;                                   // the ring's dma_done events (slots 0..kRing-1)
        // copies job `jb`'s blob into `dst` (a transient source's own copy, or the pinned / NT memcpy); false = failed
        bool (*copy_job)(void* ctx, const Job& jb, uint8_t* dst) = nullptr;
        void* copy_ctx = nullptr;
        // runs  as a worker thread's whole life, inside the engine's per-thread scope (CPU affinity, GPU)
        void (*thread_run)(void* ctx, void (*body)(void*), void* arg) = nullptr;
        void* thread_ctx = nullptr;
        bool sleep_wait = true;                            // ARCHI_STAGER_SLEEP
    };
    int kRing = 16;
    std::atomic<bool> failed{false};

    StagerCore() = default;
    StagerCore(const StagerCore&) = delete;
    StagerCore& operator=(const StagerCore&) = delete;
    bool init(const Ops& ops, size_t blob_bytes, int nthreads) {
        ops_ = ops;
        buf_.assign((size_t) kRing, nullptr);
        pinned_.assign((size_t) kRing, 0);
        pageable_.resize((size_t) kRing);
        created_.assign((size_t) kRing, 0);
        // M7-7 A-1: ONE contiguous pinned slab for the whole ring (1 WDDM pin instead of kRing); each buffer keeps its
        // 64-byte alignment (the NT copy needs it).  Refused / overflow: the per-slot allocations below, as before.
        slab_ = nullptr;
        slab_stride_ = 0;
        if (kRing > 0 && blob_bytes != 0 && blob_bytes <= ((size_t) -1 - 64) / 2) {
            const size_t stride = (blob_bytes + 63) & ~(size_t) 63;
            if (stride <= ((size_t) -1 - 64) / (size_t) kRing) {
                void* sp = nullptr;
                if (ops_.host.try_alloc(&sp, (size_t) kRing * stride + 64)) {
                    slab_ = sp;
                    slab_stride_ = stride;
                }
            }
        }
        uint8_t* const slab_base = slab_ != nullptr
            ? reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(slab_) + 63) & ~(uintptr_t) 63) : nullptr;
        for (int i = 0; i < kRing; ++i) {
            void* p = nullptr;
            if (slab_base != nullptr) {
                pinned_[(size_t) i] = 1;
                buf_[(size_t) i] = slab_base + (size_t) i * slab_stride_;
            } else {
                pinned_[(size_t) i] = (char) ops_.host.try_alloc(&p, blob_bytes);
                if (pinned_[(size_t) i]) buf_[(size_t) i] = static_cast<uint8_t*>(p);
                else { pageable_[(size_t) i].resize(blob_bytes); buf_[(size_t) i] = pageable_[(size_t) i].data(); }
            }
            if (!ops_.ev.event_create(ops_.ev.ctx, (uint32_t) i)) return false;
            created_[(size_t) i] = 1;
        }
        for (int t = 0; t < nthreads; ++t)
            threads_.emplace_back([this] {
                if (ops_.thread_run) ops_.thread_run(ops_.thread_ctx, [](void* self) { static_cast<StagerCore*>(self)->work(); }, this);
                else work();
            });
        return true;
    }
    ~StagerCore() {
        finish();
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
        cv_.notify_all();
        for (auto& t : threads_) t.join();
        for (size_t i = 0; i < created_.size(); ++i) {
            if (created_[i]) ops_.ev.event_destroy(ops_.ev.ctx, (uint32_t) i);
            if (slab_ == nullptr && buf_[i] && pinned_[i]) ops_.host.release(buf_[i]);
        }
        if (slab_ != nullptr) { ops_.host.release(slab_); slab_ = nullptr; }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        if (js.size() > 0xffffffu) { failed.store(true, std::memory_order_release); return; }   // 24-bit n
        std::lock_guard<std::mutex> lk(mu_);
        jobs_ = std::move(js);
        if (ready_cap_ < jobs_.size()) {
            ready_cap_ = jobs_.size() * 2;
            ready_.reset(new std::atomic<int>[ready_cap_]);
        }
        for (size_t i = 0; i < jobs_.size(); ++i) ready_[i].store(0, std::memory_order_relaxed);
        issued_.store(0);
        ++gen_;
        head_.store(((uint64_t) (gen_ & 0xffffu) << 48) | ((uint64_t) jobs_.size() << 24), std::memory_order_release);
        cv_.notify_all();
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).  A failed copy leaves `failed` set.
    const uint8_t* wait(int j) {
        while (!ready_[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
        return buf_[(size_t) (j % kRing)];
    }
    /// The launching thread queued job j's DMA on `copy_stream`: its buffer is free once that is done.
    void issued_one(int j, void* copy_stream) {
        ops_.ev.event_record(ops_.ev.ctx, (uint32_t) (j % kRing), copy_stream);
        issued_.store(j + 1, std::memory_order_release);
        issued_.notify_all();
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head_.store((uint64_t) (gen_ & 0xffffu) << 48, std::memory_order_release);   // n = 0: nothing more to claim
        issued_.store(1 << 30, std::memory_order_release);
        issued_.notify_all();
        while (active_.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
    /// The 16-bit-generation CAS claim: the next job index, or -1 (another generation, or none left).
    int claim(uint32_t g) {
        uint64_t cur = head_.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) ((cur >> 48) & 0xffffu) != (g & 0xffffu)) return -1;
            const int n = (int) ((cur >> 24) & 0xffffffu), j = (int) (cur & 0xffffffu);
            if (j >= n) return -1;
            if (head_.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
        }
    }
private:
    void work() {
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || gen_ != seen; });
                if (quit_) return;
                seen = gen_;
            }
            for (;;) {
                active_.fetch_add(1, std::memory_order_acq_rel);
                const int j = claim(seen);
                if (j < 0) { active_.fetch_sub(1, std::memory_order_acq_rel); break; }
                const int b = j % kRing;
                if (j >= kRing)   // job j - kRing's DMA from this buffer is queued: sleep until it is
                    for (int v = issued_.load(std::memory_order_acquire); v <= j - kRing;
                         v = issued_.load(std::memory_order_acquire)) {
                        if (ops_.sleep_wait) issued_.wait(v, std::memory_order_acquire);
                        else std::this_thread::yield();
                    }
                // and done: a generation's first kRing jobs wait for the previous generation's last DMA from the buffer
                ops_.ev.event_sync(ops_.ev.ctx, (uint32_t) b);
                if (!ops_.copy_job(ops_.copy_ctx, jobs_[(size_t) j], buf_[(size_t) b]))
                    failed.store(true, std::memory_order_release);
                ready_[(size_t) j].store(1, std::memory_order_release);
                active_.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    Ops ops_;
    std::vector<uint8_t*> buf_;
    void* slab_ = nullptr;        ///< M7-7: the ring's single pinned slab (nullptr: per-slot buffers)
    size_t slab_stride_ = 0;
    std::vector<char> pinned_, created_;
    std::vector<std::vector<uint8_t>> pageable_;
    std::vector<Job> jobs_;
    std::unique_ptr<std::atomic<int>[]> ready_;
    size_t ready_cap_ = 0;
    std::atomic<uint64_t> head_{0};
    std::atomic<int> issued_{0}, active_{0};
    uint32_t gen_ = 0;
    bool quit_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> threads_;
};

}  // namespace archi_own::prefill_stager_b70
