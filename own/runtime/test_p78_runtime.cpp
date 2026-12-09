// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

// Track B MIT headers: verify standalone C++20 compilation with zero strata/ or sycl/ includes
#include "runtime/layer_exec_driver_b70.hpp"
#include "runtime/verify_window_driver_b70.hpp"
#include "runtime/serve_subsystem_driver_b70.hpp"

// Phase 7-8 Track A memory/loader headers
#include "memory/expert_cache_loader_b70.hpp"
#include "memory/native_dense_loader_b70.hpp"
#include "memory/startup_prewarm_b70.hpp"
#include "memory/weight_table_b70.hpp"

namespace {

int g_passed = 0;
int g_failed = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
    }
}

#define CHECK(cond) check_impl(static_cast<bool>(cond), #cond, __LINE__)

unsigned long long current_pid() {
#ifdef _WIN32
    return static_cast<unsigned long long>(_getpid());
#else
    return static_cast<unsigned long long>(getpid());
#endif
}

class EnvGuard {
public:
    EnvGuard(const char* name, const char* value) : name_(name) {
        const char* old = archi::env::get(name);
        if (old != nullptr) {
            had_old_ = true;
            old_val_ = old;
        }
        set_raw(name_.c_str(), value);
    }
    ~EnvGuard() {
        if (had_old_) set_raw(name_.c_str(), old_val_.c_str());
        else set_raw(name_.c_str(), nullptr);
    }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;

private:
    static void set_raw(const char* k, const char* v) {
#ifdef _WIN32
        _putenv_s(k, v != nullptr ? v : "");
#else
        if (v != nullptr) setenv(k, v, 1);
        else unsetenv(k);
#endif
    }

    std::string name_;
    bool had_old_ = false;
    std::string old_val_;
};

class TempDirGuard {
public:
    TempDirGuard() {
        const auto tick = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const std::string tag = "archi_p78_runtime_test_" + std::to_string(current_pid()) + "_" + std::to_string(tick);
        path_ = std::filesystem::temp_directory_path() / tag;
        std::error_code ec;
        std::filesystem::create_directories(path_, ec);
    }
    ~TempDirGuard() { cleanup(); }
    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;

    const std::filesystem::path& path() const { return path_; }

    void cleanup() {
        if (!cleaned_) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
            cleaned_ = true;
        }
    }

private:
    std::filesystem::path path_;
    bool cleaned_ = false;
};

void fill_pattern(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed ^ 0x9E3779B97F4A7C15ull;
    const size_t n = buf.size();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const uint64_t v = x * 0x2545F4914F6CDD1Dull;
        std::memcpy(buf.data() + i, &v, 8);
    }
    for (; i < n; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        buf[i] = static_cast<uint8_t>((x * 0x2545F4914F6CDD1Dull) & 0xFFu);
    }
}

bool write_binary_file(const std::filesystem::path& p, const uint8_t* data, size_t bytes) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (bytes > 0) {
        f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    }
    f.flush();
    return static_cast<bool>(f);
}

bool write_text_file(const std::filesystem::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    f.flush();
    return static_cast<bool>(f);
}

// ---- Mock ops for native_dense_loader_b70 --------------------------------------------------------------------------

struct MockDenseCtx {
    std::atomic<size_t> allocs{0};
    std::atomic<size_t> frees{0};
    std::atomic<size_t> events_created{0};
    std::atomic<size_t> events_destroyed{0};
    std::atomic<size_t> copy_ev_calls{0};
    std::atomic<size_t> copy_nodone_calls{0};
    std::atomic<size_t> copy_legacy_calls{0};
    std::atomic<size_t> wait_event_calls{0};
    std::atomic<size_t> wait_queue_calls{0};
    std::atomic<uint64_t> next_ev{100};
    std::vector<uint32_t> post_op_counts;

    static void* alloc_host(void* c, size_t bytes) {
        auto* self = static_cast<MockDenseCtx*>(c);
        self->allocs.fetch_add(1, std::memory_order_relaxed);
        return std::malloc(bytes);
    }
    static void free_host(void* c, void* ptr) {
        auto* self = static_cast<MockDenseCtx*>(c);
        self->frees.fetch_add(1, std::memory_order_relaxed);
        std::free(ptr);
    }
    static bool copy_h2d_async(void* c, void* dst, const void* src, size_t bytes, uint64_t* out_ev) {
        auto* self = static_cast<MockDenseCtx*>(c);
        if (dst == nullptr || src == nullptr || out_ev == nullptr) return false;
        std::memcpy(dst, src, bytes);
        *out_ev = self->next_ev.fetch_add(1, std::memory_order_relaxed);
        self->copy_legacy_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static bool wait_event(void* c, uint64_t ev) {
        auto* self = static_cast<MockDenseCtx*>(c);
        self->wait_event_calls.fetch_add(1, std::memory_order_relaxed);
        return ev != 0;
    }
    static void release_event(void*, uint64_t) {}
    static bool enqueue_post_op(void* c, uint32_t job_index) {
        auto* self = static_cast<MockDenseCtx*>(c);
        if (job_index >= self->post_op_counts.size()) return false;
        ++self->post_op_counts[job_index];
        return true;
    }
    static bool wait_queue(void* c) {
        auto* self = static_cast<MockDenseCtx*>(c);
        self->wait_queue_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static uint64_t event_create(void* c) {
        auto* self = static_cast<MockDenseCtx*>(c);
        self->events_created.fetch_add(1, std::memory_order_relaxed);
        return self->next_ev.fetch_add(1, std::memory_order_relaxed);
    }
    static void event_destroy(void* c, uint64_t ev) {
        auto* self = static_cast<MockDenseCtx*>(c);
        if (ev != 0) self->events_destroyed.fetch_add(1, std::memory_order_relaxed);
    }
    static bool copy_h2d_async_ev(void* c, void* dst, const void* src, size_t bytes, uint64_t ev) {
        auto* self = static_cast<MockDenseCtx*>(c);
        if (dst == nullptr || src == nullptr || ev == 0) return false;
        std::memcpy(dst, src, bytes);
        self->copy_ev_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static bool copy_h2d_async_nodone(void* c, void* dst, const void* src, size_t bytes) {
        auto* self = static_cast<MockDenseCtx*>(c);
        if (dst == nullptr || src == nullptr) return false;
        std::memcpy(dst, src, bytes);
        self->copy_nodone_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    archi_own::dense_loader_b70::DenseLoaderOps make_ops() {
        archi_own::dense_loader_b70::DenseLoaderOps ops;
        ops.alloc_host = &alloc_host;
        ops.free_host = &free_host;
        ops.copy_h2d_async = &copy_h2d_async;
        ops.wait_event = &wait_event;
        ops.release_event = &release_event;
        ops.enqueue_post_op = &enqueue_post_op;
        ops.wait_queue = &wait_queue;
        ops.event_create = &event_create;
        ops.event_destroy = &event_destroy;
        ops.copy_h2d_async_ev = &copy_h2d_async_ev;
        ops.copy_h2d_async_nodone = &copy_h2d_async_nodone;
        ops.ctx = this;
        return ops;
    }
};

// ---- Mock ops for weight_table_b70 ---------------------------------------------------------------------------------

struct MockWeightCtx {
    std::atomic<size_t> allocs{0};
    std::atomic<size_t> frees{0};
    std::atomic<size_t> ev_created{0};
    std::atomic<size_t> ev_destroyed{0};
    std::atomic<size_t> copy_sync_calls{0};
    std::atomic<size_t> copy_async_calls{0};
    std::atomic<size_t> stream_sync_calls{0};
    std::atomic<size_t> device_sync_calls{0};

    static void* alloc_host(size_t bytes, void* c) {
        auto* self = static_cast<MockWeightCtx*>(c);
        self->allocs.fetch_add(1, std::memory_order_relaxed);
        return std::malloc(bytes);
    }
    static void free_host(void* p, void* c) {
        auto* self = static_cast<MockWeightCtx*>(c);
        self->frees.fetch_add(1, std::memory_order_relaxed);
        std::free(p);
    }
    static bool copy_h2d(void* dst, const void* src, size_t bytes, void* c) {
        auto* self = static_cast<MockWeightCtx*>(c);
        if (dst == nullptr || src == nullptr) return false;
        std::memcpy(dst, src, bytes);
        self->copy_sync_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static bool copy_h2d_async(void* dst, const void* src, size_t bytes, void* c) {
        auto* self = static_cast<MockWeightCtx*>(c);
        if (dst == nullptr || src == nullptr) return false;
        std::memcpy(dst, src, bytes);
        self->copy_async_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static void* event_create(void* c) {
        auto* self = static_cast<MockWeightCtx*>(c);
        self->ev_created.fetch_add(1, std::memory_order_relaxed);
        return new int(1);
    }
    static void event_destroy(void* ev, void* c) {
        auto* self = static_cast<MockWeightCtx*>(c);
        self->ev_destroyed.fetch_add(1, std::memory_order_relaxed);
        delete static_cast<int*>(ev);
    }
    static bool event_record(void* ev, void*) { return ev != nullptr; }
    static bool event_sync(void* ev, void*) { return ev != nullptr; }
    static bool stream_sync(void* c) {
        auto* self = static_cast<MockWeightCtx*>(c);
        self->stream_sync_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static bool device_sync(void* c) {
        auto* self = static_cast<MockWeightCtx*>(c);
        self->device_sync_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static const char* last_error(void*) { return ""; }

    archi_own::weight_table_b70::WeightMemOps make_ops() {
        archi_own::weight_table_b70::WeightMemOps ops;
        ops.alloc_host = &alloc_host;
        ops.free_host = &free_host;
        ops.copy_h2d = &copy_h2d;
        ops.copy_h2d_async = &copy_h2d_async;
        ops.event_create = &event_create;
        ops.event_destroy = &event_destroy;
        ops.event_record = &event_record;
        ops.event_sync = &event_sync;
        ops.stream_sync = &stream_sync;
        ops.device_sync = &device_sync;
        ops.last_error = &last_error;
        ops.ctx = this;
        return ops;
    }
};

// ---- Mock ops for expert_cache_loader_b70 --------------------------------------------------------------------------

struct MockCacheCtx {
    std::atomic<size_t> allocs{0};
    std::atomic<size_t> frees{0};
    std::atomic<size_t> ev_created{0};
    std::atomic<size_t> ev_destroyed{0};
    std::atomic<size_t> copy_done_calls{0};
    std::atomic<size_t> copy_nodone_calls{0};
    std::atomic<size_t> event_sync_calls{0};
    std::atomic<size_t> stream_sync_calls{0};

    static void* alloc_host(size_t bytes, void* c) {
        auto* self = static_cast<MockCacheCtx*>(c);
        self->allocs.fetch_add(1, std::memory_order_relaxed);
        return std::malloc(bytes);
    }
    static void free_host(void* ptr, void* c) {
        auto* self = static_cast<MockCacheCtx*>(c);
        self->frees.fetch_add(1, std::memory_order_relaxed);
        std::free(ptr);
    }
    static void* event_create(void* c) {
        auto* self = static_cast<MockCacheCtx*>(c);
        self->ev_created.fetch_add(1, std::memory_order_relaxed);
        return new int(1);
    }
    static void event_destroy(void* ev, void* c) {
        auto* self = static_cast<MockCacheCtx*>(c);
        self->ev_destroyed.fetch_add(1, std::memory_order_relaxed);
        delete static_cast<int*>(ev);
    }
    static bool event_sync(void* ev, void* c) {
        auto* self = static_cast<MockCacheCtx*>(c);
        self->event_sync_calls.fetch_add(1, std::memory_order_relaxed);
        return ev != nullptr;
    }
    static bool copy_async_done(void* dst, const void* src, size_t bytes, void* done_ev, void* c) {
        auto* self = static_cast<MockCacheCtx*>(c);
        if (dst == nullptr || src == nullptr || done_ev == nullptr) return false;
        std::memcpy(dst, src, bytes);
        self->copy_done_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static bool copy_async_nodone(void* dst, const void* src, size_t bytes, void* c) {
        auto* self = static_cast<MockCacheCtx*>(c);
        if (dst == nullptr || src == nullptr) return false;
        std::memcpy(dst, src, bytes);
        self->copy_nodone_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static bool stream_sync(void* c) {
        auto* self = static_cast<MockCacheCtx*>(c);
        self->stream_sync_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    archi_own::cache_loader_b70::LoaderOps make_ops() {
        archi_own::cache_loader_b70::LoaderOps ops;
        ops.alloc_host = &alloc_host;
        ops.free_host = &free_host;
        ops.event_create = &event_create;
        ops.event_destroy = &event_destroy;
        ops.event_sync = &event_sync;
        ops.copy_async_done = &copy_async_done;
        ops.copy_async_nodone = &copy_async_nodone;
        ops.stream_sync = &stream_sync;
        ops.ctx = this;
        return ops;
    }
};

// ---- Test 1: native_dense_loader_b70 -------------------------------------------------------------------------------

void test_native_dense_loader(const std::filesystem::path& tmp) {
    using namespace archi_own::dense_loader_b70;

    // Build 2 shard files with varied, odd, and multi-chunk regions (> 36 chunks at 64 KiB)
    std::vector<uint8_t> shard0_data(1700000);
    std::vector<uint8_t> shard1_data(1500000);
    fill_pattern(shard0_data, 0x1111222233334444ull);
    fill_pattern(shard1_data, 0x5555666677778888ull);

    const auto p0 = tmp / "dense_shard0.bin";
    const auto p1 = tmp / "dense_shard1.bin";
    CHECK(write_binary_file(p0, shard0_data.data(), shard0_data.size()));
    CHECK(write_binary_file(p1, shard1_data.data(), shard1_data.size()));

    struct JobSpec {
        uint32_t shard;
        uint64_t offset;
        uint64_t bytes;
        uint8_t post_op;
    };
    const std::vector<JobSpec> specs = {
        {0, 17,       196613, 1},   // odd offset, multi-chunk (>3 chunks), post_op=1
        {1, 4099,     262145, 2},   // 4KiB-unaligned, 5 chunks, post_op=2
        {0, 210000,   65537,  0},   // 2 chunks, no post_op
        {1, 300003,   393219, 1},   // 7 chunks, post_op=1
        {0, 300000,   12345,  2},   // small odd (<1 chunk), post_op=2
        {1, 710000,   131072, 0},   // exact 2 chunks, no post_op
        {0, 350007,   458753, 1},   // 8 chunks, post_op=1
        {1, 860005,   222221, 2},   // 4 chunks, post_op=2
        {0, 900000,   327680, 0},   // exact 5 chunks, no post_op
        {1, 1100011,  311111, 1},   // 5 chunks, post_op=1
    };

    std::vector<ShardFile> shards(2);
    shards[0].path = p0.string();
    shards[0].mmap_base = shard0_data.data();
    shards[0].mmap_size = shard0_data.size();
    shards[1].path = p1.string();
    shards[1].mmap_base = shard1_data.data();
    shards[1].mmap_size = shard1_data.size();

    uint64_t total_vram = 0;
    std::vector<uint64_t> job_vram_off(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        job_vram_off[i] = total_vram;
        total_vram += specs[i].bytes + 32;  // 32-byte guard gap between destinations
    }

    auto build_jobs = [&](std::vector<uint8_t>& vram) {
        std::vector<DenseLoadJob> jobs(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            jobs[i].job_index = static_cast<uint32_t>(i);
            jobs[i].shard_id = specs[i].shard;
            jobs[i].file_offset = specs[i].offset;
            jobs[i].bytes = specs[i].bytes;
            jobs[i].dst_dev = vram.data() + job_vram_off[i];
            jobs[i].post_op = specs[i].post_op;
        }
        return jobs;
    };

    auto verify_vram = [&](const std::vector<uint8_t>& vram) -> bool {
        for (size_t i = 0; i < specs.size(); ++i) {
            const auto& src_vec = (specs[i].shard == 0) ? shard0_data : shard1_data;
            const uint8_t* expected = src_vec.data() + specs[i].offset;
            const uint8_t* actual = vram.data() + job_vram_off[i];
            if (std::memcmp(actual, expected, static_cast<size_t>(specs[i].bytes)) != 0) return false;
            // Verify guard bytes were not overwritten
            for (size_t g = 0; g < 32; ++g) {
                if (vram[static_cast<size_t>(job_vram_off[i] + specs[i].bytes) + g] != 0xA5) return false;
            }
        }
        return true;
    };

    // 1a. Primary Phase 7-8 config: W=16, S=32, max_inflight=12, sync_batch=2, chunk_bytes=64*1024, borrowed slab & events
    {
        std::vector<uint8_t> vram(static_cast<size_t>(total_vram), 0xA5);
        auto jobs = build_jobs(vram);

        constexpr size_t kChunk = 64 * 1024;
        constexpr size_t kSlots = 32;
        std::vector<uint8_t> borrowed_slab(kSlots * kChunk + 4096, 0);
        std::vector<uint64_t> borrowed_events(kSlots);
        for (size_t s = 0; s < kSlots; ++s) borrowed_events[s] = 1000u + s;

        DenseLoaderConfig cfg;
        cfg.chunk_bytes = kChunk;
        cfg.ring_slots = kSlots;
        cfg.num_workers = 16;
        cfg.max_inflight = 12;
        cfg.sync_batch = 2;
        cfg.prefer_direct_readfile = true;
        cfg.positional_read = true;
        cfg.spin_sleep = false;
        cfg.borrowed_slab = borrowed_slab.data();
        cfg.borrowed_slab_bytes = borrowed_slab.size();
        cfg.borrowed_events = borrowed_events.data();
        cfg.borrowed_event_count = borrowed_events.size();

        MockDenseCtx ctx;
        ctx.post_op_counts.assign(specs.size(), 0);
        DenseLoadStats st;
        std::string why;
        const DenseLoadStatus status = run_parallel_load(shards, jobs, cfg, ctx.make_ops(), st, &why);
        CHECK(status == DenseLoadStatus::Ok);
        CHECK(verify_vram(vram));
        CHECK(st.jobs_loaded == specs.size());
        CHECK(st.chunks_loaded >= kSlots);
        CHECK(st.workers == std::min<size_t>(16, st.chunks_loaded));
        CHECK(st.slots == kSlots);
        CHECK(st.max_inflight == 12);
        CHECK(st.sync_batch == 2);
        CHECK(st.used_borrowed_slab);
        CHECK(st.used_borrowed_events);
        CHECK(ctx.allocs.load() == 0);
        CHECK(ctx.frees.load() == 0);
        CHECK(ctx.events_created.load() == 0);
        CHECK(ctx.events_destroyed.load() == 0);
        CHECK(ctx.copy_nodone_calls.load() > 0);
        CHECK(ctx.copy_ev_calls.load() > 0);
        CHECK(ctx.wait_queue_calls.load() >= 1);
#ifdef _WIN32
        CHECK(st.used_readfile);
#endif
        for (size_t i = 0; i < specs.size(); ++i) {
            const uint32_t want = specs[i].post_op != 0 ? 1u : 0u;
            CHECK(ctx.post_op_counts[i] == want);
        }

        // skip_redundant_wait checks
        {
            EnvGuard g_keep("ARCHI_DENSE_LOADER_KEEP_WAIT", nullptr);
            CHECK(skip_redundant_wait(st));
            DenseLoadStats empty_st{};
            empty_st.chunks_loaded = 0;
            CHECK(!skip_redundant_wait(empty_st));
        }
        {
            EnvGuard g_keep("ARCHI_DENSE_LOADER_KEEP_WAIT", "1");
            CHECK(!skip_redundant_wait(st));
        }
    }

    // 1b. Matrix of max_inflight (0=auto, 1, S-1) x sync_batch (1, 2, 3, 4): no deadlock, exact byte identity
    {
        constexpr size_t kSlots = 16;
        const size_t inflights[] = {0, 1, kSlots - 1};
        const int batches[] = {1, 2, 3, 4};
        for (size_t inf : inflights) {
            for (int sb : batches) {
                std::vector<uint8_t> vram(static_cast<size_t>(total_vram), 0xA5);
                auto jobs = build_jobs(vram);
                DenseLoaderConfig cfg;
                cfg.chunk_bytes = 64 * 1024;
                cfg.ring_slots = kSlots;
                cfg.num_workers = 8;
                cfg.max_inflight = inf;
                cfg.sync_batch = sb;
                cfg.contiguous_slab = true;
                cfg.prefer_direct_readfile = true;

                MockDenseCtx ctx;
                ctx.post_op_counts.assign(specs.size(), 0);
                DenseLoadStats st;
                const DenseLoadStatus status = run_parallel_load(shards, jobs, cfg, ctx.make_ops(), st);
                CHECK(status == DenseLoadStatus::Ok);
                CHECK(verify_vram(vram));
                CHECK(ctx.allocs.load() == ctx.frees.load());
                CHECK(ctx.events_created.load() == ctx.events_destroyed.load());
                if (inf == 1) CHECK(st.max_inflight == 1);
                if (inf == kSlots - 1) CHECK(st.max_inflight == kSlots - 1);
                if (inf == 0) CHECK(st.max_inflight == kSlots / 2);
                CHECK(static_cast<size_t>(st.max_inflight) + static_cast<size_t>(st.sync_batch) - 1 <= st.slots);
                for (size_t i = 0; i < specs.size(); ++i) {
                    CHECK(ctx.post_op_counts[i] == (specs[i].post_op != 0 ? 1u : 0u));
                }
            }
        }
    }

    // 1c. Windows positional ReadFile (unbuffered=false, positional=true/false) and unbuffered=true on 4KiB-unaligned offsets
    {
        std::vector<ShardFile> rf_shards = shards;
#ifdef _WIN32
        // Clear mmap_base to force ReadFile without silent mmap fallback on Windows
        rf_shards[0].mmap_base = nullptr;
        rf_shards[1].mmap_base = nullptr;
#endif
        // positional_read = true, unbuffered = false
        {
            std::vector<uint8_t> vram(static_cast<size_t>(total_vram), 0xA5);
            auto jobs = build_jobs(vram);
            DenseLoaderConfig cfg;
            cfg.chunk_bytes = 64 * 1024;
            cfg.ring_slots = 16;
            cfg.num_workers = 8;
            cfg.prefer_direct_readfile = true;
            cfg.positional_read = true;
            cfg.unbuffered = false;
            MockDenseCtx ctx;
            ctx.post_op_counts.assign(specs.size(), 0);
            DenseLoadStats st;
            CHECK(run_parallel_load(rf_shards, jobs, cfg, ctx.make_ops(), st) == DenseLoadStatus::Ok);
            CHECK(verify_vram(vram));
#ifdef _WIN32
            CHECK(st.used_readfile);
#endif
        }
        // positional_read = false (M7-7 kill-switch), unbuffered = false
        {
            std::vector<uint8_t> vram(static_cast<size_t>(total_vram), 0xA5);
            auto jobs = build_jobs(vram);
            DenseLoaderConfig cfg;
            cfg.chunk_bytes = 64 * 1024;
            cfg.ring_slots = 16;
            cfg.num_workers = 4;
            cfg.prefer_direct_readfile = true;
            cfg.positional_read = false;
            cfg.unbuffered = false;
            MockDenseCtx ctx;
            ctx.post_op_counts.assign(specs.size(), 0);
            DenseLoadStats st;
            CHECK(run_parallel_load(rf_shards, jobs, cfg, ctx.make_ops(), st) == DenseLoadStatus::Ok);
            CHECK(verify_vram(vram));
#ifdef _WIN32
            CHECK(st.used_readfile);
#endif
        }
        // unbuffered = true on 4KiB-unaligned offsets (e.g. 17, 4099, 300003, 350007, 860005, 1100011)
        {
            std::vector<uint8_t> vram(static_cast<size_t>(total_vram), 0xA5);
            auto jobs = build_jobs(vram);
            DenseLoaderConfig cfg;
            cfg.chunk_bytes = 64 * 1024;
            cfg.ring_slots = 16;
            cfg.num_workers = 4;
            cfg.prefer_direct_readfile = true;
            cfg.unbuffered = true;
            MockDenseCtx ctx;
            ctx.post_op_counts.assign(specs.size(), 0);
            DenseLoadStats st;
            // Use shards with mmap_base intact in case a virtual filesystem refuses FILE_FLAG_NO_BUFFERING,
            // while still checking st.used_readfile on Windows NTFS.
            CHECK(run_parallel_load(shards, jobs, cfg, ctx.make_ops(), st) == DenseLoadStatus::Ok);
            CHECK(verify_vram(vram));
            CHECK(ctx.allocs.load() == ctx.frees.load());
#ifdef _WIN32
            CHECK(st.used_readfile);
#endif
        }
    }
}

// ---- Test 2: weight_table_b70 --------------------------------------------------------------------------------------

void test_weight_table(const std::filesystem::path& tmp) {
    using namespace archi_own::weight_table_b70;

    EnvGuard g_async("ARCHI_OWN_WEIGHT_ASYNC", nullptr);
    EnvGuard g_par("ARCHI_OWN_WEIGHT_PARALLEL", nullptr);
    EnvGuard g_fast("ARCHI_OWN_WEIGHT_COPY_FAST", nullptr);
    EnvGuard g_pos("ARCHI_OWN_WEIGHT_POSREAD", nullptr);
    EnvGuard g_w("ARCHI_OWN_WEIGHT_WORKERS", nullptr);
    EnvGuard g_cmib("ARCHI_OWN_WEIGHT_CHUNK_MIB", nullptr);

    // 2a. Copy-only pack >= 32 MiB (34 MiB total) to exercise run_parallel_copy_only vs run_parallel vs sequential sync
    {
        const auto pack_dir = tmp / "pack_copy_only";
        std::error_code ec;
        std::filesystem::create_directories(pack_dir, ec);

        constexpr uint64_t kAlign = 256;
        const std::vector<uint64_t> sizes = {
            8ull << 20,              // 8 MiB
            (7ull << 20) + 128,      // 7 MiB + 128 B
            9ull << 20,              // 9 MiB
            6ull << 20,              // 6 MiB
            (4ull << 20) + 64,       // 4 MiB + 64 B -> total > 34 MiB >= 32 MiB threshold
        };
        uint64_t total_src = 0;
        for (uint64_t sz : sizes) total_src += sz;

        std::vector<uint8_t> dense_bin(static_cast<size_t>(total_src));
        fill_pattern(dense_bin, 0xCAFEBABE12345678ull);
        CHECK(write_binary_file(pack_dir / "dense.bin", dense_bin.data(), dense_bin.size()));

        uint64_t src_off = 0;
        uint64_t dst_off = 0;
        std::vector<uint64_t> src_offs, dst_offs;
        for (uint64_t sz : sizes) {
            src_offs.push_back(src_off);
            dst_offs.push_back(dst_off);
            src_off += sz;
            dst_off += (sz + kAlign - 1) / kAlign * kAlign;
        }
        const uint64_t pool = dst_off;

        std::string idx = "# align 256 pool " + std::to_string(pool) + " tensors " + std::to_string(sizes.size()) + "\n";
        for (size_t i = 0; i < sizes.size(); ++i) {
            char row[512];
            std::snprintf(row, sizeof row,
                          "blk.%zu.hc_attn_down.weight 0 0 %llu %llu %llu %llu %lld 1 0 0 0 0 0 0 0 0 0 0\n",
                          i,
                          static_cast<unsigned long long>(src_offs[i]),
                          static_cast<unsigned long long>(sizes[i]),
                          static_cast<unsigned long long>(dst_offs[i]),
                          static_cast<unsigned long long>(sizes[i]),
                          static_cast<long long>(sizes[i] / 2));
            idx += row;
        }
        CHECK(write_text_file(pack_dir / "index.txt", idx));

        // Verify metadata readers
        uint64_t probed_pool = 0;
        std::string err;
        CHECK(pool_bytes(pack_dir.string(), probed_pool, err) && probed_pool == pool);
        int cb = -99;
        CHECK(index_code_bits(pack_dir.string(), "blk.0.hc_attn_down.weight", cb, err) && cb == 0);
        CHECK(index_code_bits(pack_dir.string(), "nonexistent.tensor", cb, err) && cb == -1);

        // Borrowed slab (96 MiB + 4 KiB) and 24 borrowed events for run_parallel_copy_only
        const size_t slab_bytes = detail::par_slab_bytes(detail::kParChunk);
        std::vector<uint8_t> borrowed_slab(slab_bytes, 0);
        int ev_store[24] = {};
        void* ev_ptrs[24] = {};
        for (int i = 0; i < 24; ++i) {
            ev_store[i] = i + 1;
            ev_ptrs[i] = &ev_store[i];
        }

        // (1) Copy-only fast parallel path with borrowed slab + events + skip_final_device_sync = true
        std::vector<uint8_t> arena_fast(static_cast<size_t>(pool), 0xCC);
        std::vector<TableEntry> entries_fast;
        LoadStats stats_fast;
        {
            MockWeightCtx ctx;
            LoadOptions opt;
            opt.skip_final_device_sync = true;
            opt.borrowed_slab = borrowed_slab.data();
            opt.borrowed_slab_bytes = borrowed_slab.size();
            opt.borrowed_events = ev_ptrs;
            opt.borrowed_event_count = 24;
            CHECK(load(pack_dir.string(), arena_fast.data(), arena_fast.size(), err, nullptr,
                       ctx.make_ops(), entries_fast, stats_fast, opt));
            CHECK(entries_fast.size() == sizes.size());
            CHECK(stats_fast.started);
            CHECK(stats_fast.arena_bytes == pool);
            CHECK(ctx.allocs.load() == ctx.frees.load());
            CHECK(ctx.ev_created.load() == ctx.ev_destroyed.load());
            CHECK(ctx.device_sync_calls.load() == 0);
            CHECK(ctx.stream_sync_calls.load() >= 1);
#ifdef _WIN32
            CHECK(ctx.allocs.load() == 0);
            CHECK(ctx.ev_created.load() == 0);
            CHECK(ctx.copy_async_calls.load() > 0);
#endif
        }

        // Verify exact bytes against dense.bin
        for (size_t i = 0; i < sizes.size(); ++i) {
            CHECK(std::memcmp(arena_fast.data() + dst_offs[i], dense_bin.data() + src_offs[i],
                              static_cast<size_t>(sizes[i])) == 0);
        }

        // (2) Standard parallel path (ARCHI_OWN_WEIGHT_COPY_FAST=0) + skip_final_device_sync = false
        std::vector<uint8_t> arena_par(static_cast<size_t>(pool), 0xCC);
        std::vector<TableEntry> entries_par;
        LoadStats stats_par;
        {
            EnvGuard g_cf("ARCHI_OWN_WEIGHT_COPY_FAST", "0");
            MockWeightCtx ctx;
            LoadOptions opt;
            opt.skip_final_device_sync = false;
            opt.borrowed_slab = borrowed_slab.data();
            opt.borrowed_slab_bytes = borrowed_slab.size();
            opt.borrowed_events = ev_ptrs;
            opt.borrowed_event_count = 24;
            CHECK(load(pack_dir.string(), arena_par.data(), arena_par.size(), err, nullptr,
                       ctx.make_ops(), entries_par, stats_par, opt));
            CHECK(ctx.allocs.load() == ctx.frees.load());
            CHECK(ctx.ev_created.load() == ctx.ev_destroyed.load());
            CHECK(ctx.device_sync_calls.load() >= 1);
        }
        CHECK(arena_fast == arena_par);

        // (3) Sequential sync path (ARCHI_OWN_WEIGHT_ASYNC=0)
        std::vector<uint8_t> arena_seq(static_cast<size_t>(pool), 0xCC);
        std::vector<TableEntry> entries_seq;
        LoadStats stats_seq;
        {
            EnvGuard g_as("ARCHI_OWN_WEIGHT_ASYNC", "0");
            MockWeightCtx ctx;
            CHECK(load(pack_dir.string(), arena_seq.data(), arena_seq.size(), err, nullptr,
                       ctx.make_ops(), entries_seq, stats_seq));
            CHECK(ctx.copy_sync_calls.load() > 0);
            CHECK(ctx.copy_async_calls.load() == 0);
            CHECK(ctx.allocs.load() == ctx.frees.load());
        }
        CHECK(arena_fast == arena_seq);

        // (4) Legacy non-positional ReadFile (ARCHI_OWN_WEIGHT_POSREAD=0)
        std::vector<uint8_t> arena_leg(static_cast<size_t>(pool), 0xCC);
        std::vector<TableEntry> entries_leg;
        LoadStats stats_leg;
        {
            EnvGuard g_pr("ARCHI_OWN_WEIGHT_POSREAD", "0");
            MockWeightCtx ctx;
            LoadOptions opt;
            opt.skip_final_device_sync = true;
            opt.borrowed_slab = borrowed_slab.data();
            opt.borrowed_slab_bytes = borrowed_slab.size();
            opt.borrowed_events = ev_ptrs;
            opt.borrowed_event_count = 24;
            CHECK(load(pack_dir.string(), arena_leg.data(), arena_leg.size(), err, nullptr,
                       ctx.make_ops(), entries_leg, stats_leg, opt));
            CHECK(ctx.allocs.load() == ctx.frees.load());
        }
        CHECK(arena_fast == arena_leg);
    }

    // 2b. Mixed conversions pack (Copy + Bf16High + ToF16 + WidenF16) >= 32 MiB so run_parallel runs,
    //     verified against exact IEEE/BF16/FP16 reference AND sequential load.
    {
        const auto pack_dir = tmp / "pack_mixed_conv";
        std::error_code ec;
        std::filesystem::create_directories(pack_dir, ec);

        constexpr uint64_t kAlign = 256;
        auto align_up = [](uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; };

        // Tensor 0: 32 MiB verbatim Copy (pushes total_src >= 32 MiB so parallel path engages)
        const uint64_t t0_bytes = 32ull << 20;
        // Tensor 1: Conv::Bf16High (kind=1), 4096 f32 -> 4096 bf16
        const uint64_t t1_elems = 4096;
        const uint64_t t1_src_bytes = t1_elems * 4;
        const uint64_t t1_dst_bytes = t1_elems * 2;
        // Tensor 2: Conv::ToF16 (kind=3), 4096 f32 -> 4096 fp16 (includes edge cases)
        const uint64_t t2_elems = 4096;
        const uint64_t t2_src_bytes = t2_elems * 4;
        const uint64_t t2_dst_bytes = t2_elems * 2;
        // Tensor 3: Quantized 3-plane with Conv::WidenF16 scales (codes=4096, scales_fp16=512 elems -> 1024 src / 2048 dst, offset=512)
        const uint64_t t3_codes = 4096;
        const uint64_t t3_scale_elems = 512;
        const uint64_t t3_scales_src = t3_scale_elems * 2;
        const uint64_t t3_scales_dst = t3_scale_elems * 4;
        const uint64_t t3_offset = 512;
        const uint64_t t3_src_bytes = t3_codes + t3_scales_src + t3_offset;
        const uint64_t t3_dst_bytes = t3_codes + t3_scales_dst + t3_offset;

        const uint64_t s0 = 0;
        const uint64_t s1 = s0 + t0_bytes;
        const uint64_t s2 = s1 + t1_src_bytes;
        const uint64_t s3 = s2 + t2_src_bytes;
        const uint64_t total_src = s3 + t3_src_bytes;

        const uint64_t d0 = 0;
        const uint64_t d1 = align_up(d0 + t0_bytes);
        const uint64_t d2 = align_up(d1 + t1_dst_bytes);
        const uint64_t d3 = align_up(d2 + t2_dst_bytes);
        const uint64_t pool = align_up(d3 + t3_dst_bytes);

        std::vector<uint8_t> dense_bin(static_cast<size_t>(total_src), 0);
        // Fill t0
        {
            std::vector<uint8_t> tmp0(static_cast<size_t>(t0_bytes));
            fill_pattern(tmp0, 0xABCDEF0123456789ull);
            std::memcpy(dense_bin.data() + s0, tmp0.data(), tmp0.size());
        }
        // Fill t1 (f32 bit patterns for Bf16High)
        std::vector<uint32_t> bf16_src_bits(static_cast<size_t>(t1_elems));
        for (size_t i = 0; i < t1_elems; ++i) {
            bf16_src_bits[i] = static_cast<uint32_t>((i * 2654435761u) ^ 0x3F800001u);
        }
        bf16_src_bits[0] = 0x00000000u;
        bf16_src_bits[1] = 0x80000000u;
        bf16_src_bits[2] = 0x7F800000u;
        bf16_src_bits[3] = 0x3F80FFFFu;  // high 16 bits must be 0x3F80 (exact truncation, not rounding)
        std::memcpy(dense_bin.data() + s1, bf16_src_bits.data(), static_cast<size_t>(t1_src_bytes));

        // Fill t2 (f32 values for ToF16, including IEEE round-to-nearest-even ties & boundaries)
        std::vector<float> f16_src(static_cast<size_t>(t2_elems));
        for (size_t i = 0; i < t2_elems; ++i) {
            f16_src[i] = (static_cast<float>(static_cast<int>(i) - 2048) * 0.03125f) + 0.0001220703125f;
        }
        auto set_bits = [&](size_t idx, uint32_t bits) {
            float v = 0.0f;
            std::memcpy(&v, &bits, 4);
            f16_src[idx] = v;
        };
        f16_src[0] = 0.0f;
        f16_src[1] = -0.0f;
        f16_src[2] = 1.0f;
        f16_src[3] = -1.0f;
        f16_src[4] = 65504.0f;                                   // max finite fp16 -> 0x7BFF
        f16_src[5] = 65520.0f;                                   // overflow -> +inf 0x7C00
        f16_src[6] = -100000.0f;                                 // overflow -> -inf 0xFC00
        f16_src[7] = 6.103515625e-5f;                            // min normal fp16 -> 0x0400
        f16_src[8] = 5.9604644775390625e-8f;                     // min subnormal fp16 -> 0x0001
        f16_src[9] = 1e-10f;                                     // underflow -> +0.0
        f16_src[10] = -1e-10f;                                   // underflow -> -0.0
        set_bits(11, 0x3F801000u);                               // exact tie -> even 0x3C00
        set_bits(12, 0x3F803000u);                               // exact tie -> even 0x3C02
        f16_src[13] = std::numeric_limits<float>::infinity();
        f16_src[14] = -std::numeric_limits<float>::infinity();
        f16_src[15] = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(dense_bin.data() + s2, f16_src.data(), static_cast<size_t>(t2_src_bytes));

        // Sanity-check f32_to_f16 directly on critical ties/boundaries
        CHECK(f32_to_f16(f16_src[4]) == 0x7BFFu);
        CHECK(f32_to_f16(f16_src[5]) == 0x7C00u);
        CHECK(f32_to_f16(f16_src[6]) == 0xFC00u);
        CHECK(f32_to_f16(f16_src[7]) == 0x0400u);
        CHECK(f32_to_f16(f16_src[8]) == 0x0001u);
        CHECK(f32_to_f16(f16_src[9]) == 0x0000u);
        CHECK(f32_to_f16(f16_src[10]) == 0x8000u);
        CHECK(f32_to_f16(f16_src[11]) == 0x3C00u);
        CHECK(f32_to_f16(f16_src[12]) == 0x3C02u);

        // Fill t3 (codes + fp16 scales + offset)
        std::vector<uint8_t> t3_codes_buf(static_cast<size_t>(t3_codes));
        fill_pattern(t3_codes_buf, 0x77771111ull);
        std::vector<uint16_t> t3_scales_h(static_cast<size_t>(t3_scale_elems));
        for (size_t i = 0; i < t3_scale_elems; ++i) {
            t3_scales_h[i] = static_cast<uint16_t>((i * 127u) & 0x7BFFu);
        }
        t3_scales_h[0] = 0x0000u;
        t3_scales_h[1] = 0x8000u;
        t3_scales_h[2] = 0x0001u;  // subnormal
        t3_scales_h[3] = 0x3C00u;  // 1.0
        t3_scales_h[4] = 0xBC00u;  // -1.0
        std::vector<uint8_t> t3_off_buf(static_cast<size_t>(t3_offset));
        fill_pattern(t3_off_buf, 0x99993333ull);

        std::memcpy(dense_bin.data() + s3, t3_codes_buf.data(), t3_codes_buf.size());
        std::memcpy(dense_bin.data() + s3 + t3_codes, t3_scales_h.data(), static_cast<size_t>(t3_scales_src));
        std::memcpy(dense_bin.data() + s3 + t3_codes + t3_scales_src, t3_off_buf.data(), t3_off_buf.size());

        CHECK(write_binary_file(pack_dir / "dense.bin", dense_bin.data(), dense_bin.size()));

        std::string idx = "# align 256 pool " + std::to_string(pool) + " tensors 4\n";
        char row[512];
        std::snprintf(row, sizeof row, "t_copy 0 0 %llu %llu %llu %llu %lld 1 0 0 0 0 0 0 0 0 0 0\n",
                      static_cast<unsigned long long>(s0), static_cast<unsigned long long>(t0_bytes),
                      static_cast<unsigned long long>(d0), static_cast<unsigned long long>(t0_bytes),
                      static_cast<long long>(t0_bytes));
        idx += row;
        std::snprintf(row, sizeof row, "t_bf16 0 1 %llu %llu %llu %llu %lld 1 0 0 0 0 0 0 0 0 0 0\n",
                      static_cast<unsigned long long>(s1), static_cast<unsigned long long>(t1_src_bytes),
                      static_cast<unsigned long long>(d1), static_cast<unsigned long long>(t1_dst_bytes),
                      static_cast<long long>(t1_elems));
        idx += row;
        std::snprintf(row, sizeof row, "t_f16 0 3 %llu %llu %llu %llu %lld 1 0 0 0 0 0 0 0 0 0 0\n",
                      static_cast<unsigned long long>(s2), static_cast<unsigned long long>(t2_src_bytes),
                      static_cast<unsigned long long>(d2), static_cast<unsigned long long>(t2_dst_bytes),
                      static_cast<long long>(t2_elems));
        idx += row;
        std::snprintf(row, sizeof row, "t_quant 0 0 %llu %llu %llu %llu 8192 1 4 0 32 0 1 %llu %llu %llu 1 0\n",
                      static_cast<unsigned long long>(s3), static_cast<unsigned long long>(t3_src_bytes),
                      static_cast<unsigned long long>(d3), static_cast<unsigned long long>(t3_dst_bytes),
                      static_cast<unsigned long long>(t3_codes), static_cast<unsigned long long>(t3_scales_dst),
                      static_cast<unsigned long long>(t3_offset));
        idx += row;
        CHECK(write_text_file(pack_dir / "index.txt", idx));

        std::vector<uint8_t> arena_par(static_cast<size_t>(pool), 0x55);
        std::vector<TableEntry> entries_par;
        LoadStats st_par;
        std::string err;
        {
            MockWeightCtx ctx;
            CHECK(load(pack_dir.string(), arena_par.data(), arena_par.size(), err, nullptr,
                       ctx.make_ops(), entries_par, st_par));
            CHECK(st_par.re_rounded == 2);
            CHECK(st_par.bytes_saved == (t1_src_bytes - t1_dst_bytes) + (t2_src_bytes - t2_dst_bytes));
            CHECK(ctx.allocs.load() == ctx.frees.load());
            CHECK(ctx.ev_created.load() == ctx.ev_destroyed.load());
        }

        // Verify Bf16High exact bits
        bool bf16_ok = true;
        for (size_t i = 0; i < t1_elems; ++i) {
            uint16_t got = 0;
            std::memcpy(&got, arena_par.data() + d1 + i * 2, 2);
            const uint16_t want = static_cast<uint16_t>(bf16_src_bits[i] >> 16);
            if (got != want) { bf16_ok = false; break; }
        }
        CHECK(bf16_ok);

        // Verify ToF16 exact bits
        bool f16_ok = true;
        for (size_t i = 0; i < t2_elems; ++i) {
            uint16_t got = 0;
            std::memcpy(&got, arena_par.data() + d2 + i * 2, 2);
            const uint16_t want = f32_to_f16(f16_src[i]);
            if (got != want) { f16_ok = false; break; }
        }
        CHECK(f16_ok);

        // Verify 3-plane quantized tensor with WidenF16 scales
        CHECK(std::memcmp(arena_par.data() + d3, t3_codes_buf.data(), t3_codes_buf.size()) == 0);
        bool widen_ok = true;
        for (size_t i = 0; i < t3_scale_elems; ++i) {
            uint32_t got_bits = 0, want_bits = 0;
            const float want_f = f16_to_f32(t3_scales_h[i]);
            std::memcpy(&got_bits, arena_par.data() + d3 + t3_codes + i * 4, 4);
            std::memcpy(&want_bits, &want_f, 4);
            if (got_bits != want_bits) { widen_ok = false; break; }
        }
        CHECK(widen_ok);
        CHECK(std::memcmp(arena_par.data() + d3 + t3_codes + t3_scales_dst, t3_off_buf.data(), t3_off_buf.size()) == 0);

        // Compare bit-for-bit against sequential load
        std::vector<uint8_t> arena_seq(static_cast<size_t>(pool), 0x55);
        std::vector<TableEntry> entries_seq;
        LoadStats st_seq;
        {
            EnvGuard g_as("ARCHI_OWN_WEIGHT_ASYNC", "0");
            MockWeightCtx ctx;
            CHECK(load(pack_dir.string(), arena_seq.data(), arena_seq.size(), err, nullptr,
                       ctx.make_ops(), entries_seq, st_seq));
        }
        CHECK(arena_par == arena_seq);
    }
}

// ---- Test 3: FilePrewarmer -----------------------------------------------------------------------------------------

void test_file_prewarmer(const std::filesystem::path& tmp) {
    using namespace archi_own::startup_prewarm_b70;

    {
        EnvGuard g_en_def("ARCHI_OWN_STARTUP_PREWARM", nullptr);
        CHECK(!prewarm_enabled());
    }
    EnvGuard g_en("ARCHI_OWN_STARTUP_PREWARM", "1");
    EnvGuard g_w("ARCHI_OWN_PREWARM_WORKERS", nullptr);

    // Empty ranges -> false
    {
        FilePrewarmer pw;
        CHECK(!pw.start({}));
        CHECK(!pw.running());
        pw.stop();  // idempotent
    }

    // Missing file only -> false
    {
        FilePrewarmer pw;
        const std::vector<PrewarmRange> ranges = {{(tmp / "does_not_exist_12345.bin").string(), 0, 0}};
        CHECK(!pw.start(ranges));
        CHECK(!pw.running());
    }

    // Two temp files (5 MiB + 3 MiB = 8 MiB) + one missing file (skipped silently)
    std::vector<uint8_t> f1(5u << 20);
    std::vector<uint8_t> f2(3u << 20);
    fill_pattern(f1, 0x1020304050607080ull);
    fill_pattern(f2, 0x8070605040302010ull);
    const auto p1 = tmp / "prewarm_a.bin";
    const auto p2 = tmp / "prewarm_b.bin";
    CHECK(write_binary_file(p1, f1.data(), f1.size()));
    CHECK(write_binary_file(p2, f2.data(), f2.size()));

    const uint64_t expected_bytes = static_cast<uint64_t>(f1.size() + f2.size());
    const std::vector<PrewarmRange> ranges = {
        {p1.string(), 0, 0},
        {(tmp / "missing_ignored.bin").string(), 0, 0},
        {p2.string(), 0, 0},
    };

    {
        FilePrewarmer pw;
        CHECK(pw.start(ranges, 4));
        CHECK(pw.running());
        CHECK(pw.chunks_total() == 5);  // ceil(5/2)=3 + ceil(3/2)=2

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (pw.bytes_warmed() < expected_bytes && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        pw.stop();
        CHECK(!pw.running());
        CHECK(pw.bytes_warmed() > 0);
        CHECK(pw.bytes_warmed() == expected_bytes);
        const double first_ms = pw.elapsed_ms();
        // Idempotent second stop
        pw.stop();
        CHECK(!pw.running());
        CHECK(pw.bytes_warmed() == expected_bytes);
        CHECK(pw.elapsed_ms() == first_ms);
    }

    // Disabled via env -> false
    {
        EnvGuard g_off("ARCHI_OWN_STARTUP_PREWARM", "0");
        FilePrewarmer pw;
        CHECK(!pw.start(ranges, 4));
        CHECK(!pw.running());
    }
}

// ---- Test 4: XcacheEarlyPreloader + expert_cache_loader_b70 --------------------------------------------------------

void test_xcache_early_preloader_and_loader(const std::filesystem::path& tmp) {
    using namespace archi_own::startup_prewarm_b70;
    using namespace archi_own::cache_loader_b70;

    {
        EnvGuard g_xp_def("ARCHI_OWN_XCACHE_PRELOAD", nullptr);
        CHECK(!xcache_preload_enabled());
    }
    EnvGuard g_xp("ARCHI_OWN_XCACHE_PRELOAD", "1");
    EnvGuard g_xp2("ARCHI_OWN_XCACHE_PRELOAD_PHASE2", nullptr);
    EnvGuard g_io("ARCHI_OWN_CACHE_LOADER_IO", nullptr);
    EnvGuard g_w("ARCHI_OWN_CACHE_LOADER_WORKERS", nullptr);
    EnvGuard g_inf("ARCHI_OWN_CACHE_LOADER_INFLIGHT", nullptr);
    EnvGuard g_sl("ARCHI_OWN_CACHE_LOADER_SLOTS", nullptr);
    EnvGuard g_sb("ARCHI_OWN_CACHE_LOADER_SYNC_BATCH", nullptr);

    // Build synthetic experts.bin with 80 items of varying sizes (8 KiB .. 32 KiB, including odd sizes)
    constexpr size_t kItems = 80;
    constexpr size_t kSlots = 16;

    std::vector<uint64_t> file_offs(kItems);
    std::vector<size_t> item_sizes(kItems);
    uint64_t cur_off = 128;
    for (size_t i = 0; i < kItems; ++i) {
        // Sizes ranging from 8192 to 32768 with odd variations
        const size_t sz = 8192 + ((i * 7919u) % 24576u);
        file_offs[i] = cur_off;
        item_sizes[i] = sz;
        cur_off += sz + ((i % 5) * 37);  // small gaps between items
    }
    const size_t file_total = static_cast<size_t>(cur_off + 256);
    std::vector<uint8_t> experts_bin(file_total);
    fill_pattern(experts_bin, 0xFEEDFACECAFEBEEFull);

    const auto experts_path = tmp / "experts.bin";
    CHECK(write_binary_file(experts_path, experts_bin.data(), experts_bin.size()));

    // Deterministic out-of-order profile permutation
    std::vector<size_t> perm(kItems);
    std::iota(perm.begin(), perm.end(), size_t{0});
    uint64_t rng = 0x123456789ABCDEF0ull;
    for (size_t i = kItems - 1; i > 0; --i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const size_t j = static_cast<size_t>((rng >> 16) % (i + 1));
        std::swap(perm[i], perm[j]);
    }

    size_t max_blob = 64;
    size_t total_vram = 0;
    std::vector<size_t> vram_offs(kItems);
    for (size_t i = 0; i < kItems; ++i) {
        const size_t idx = perm[i];
        max_blob = std::max(max_blob, item_sizes[idx]);
        vram_offs[i] = total_vram;
        total_vram += item_sizes[idx];
    }
    const size_t stride = (max_blob + 63) & ~size_t{63};

    // Allocate borrowed slab BEFORE XcacheEarlyPreloader (reverse destruction guarantees join before slab free)
    std::vector<uint8_t> slab(kSlots * stride + 128, 0);
    int ev_store[kSlots] = {};
    void* ev_ptrs[kSlots] = {};
    for (size_t s = 0; s < kSlots; ++s) {
        ev_store[s] = static_cast<int>(s + 1);
        ev_ptrs[s] = &ev_store[s];
    }

    std::vector<PreloadSpan> spans(kItems);
    for (size_t i = 0; i < kItems; ++i) {
        const size_t idx = perm[i];
        spans[i].file_offset = file_offs[idx];
        spans[i].bytes = item_sizes[idx];
    }

    PreloadResult preload_res;
    {
        XcacheEarlyPreloader preloader;
        CHECK(preloader.start(experts_path.string(), spans, slab.data(), slab.size(), kSlots, 4));
        CHECK(preloader.running());
        CHECK(preloader.slots_planned() == kSlots);

        CHECK(!xcache_preload_phase2_enabled());
        // Phase 2 is off by default: workers finish the leading K slots and exit quickly without scratch reads.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        preloader.stop();
        CHECK(!preloader.running());
        CHECK(preloader.scratch_bytes_read() == 0);
        preload_res = preloader.result();
        // Idempotent stop
        preloader.stop();
        CHECK(preloader.result().prefix == preload_res.prefix);
    }
    {
        // Opt-in Phase 2 (ARCHI_OWN_XCACHE_PRELOAD_PHASE2=1) warms items beyond K into scratch.
        EnvGuard g_xp2_on("ARCHI_OWN_XCACHE_PRELOAD_PHASE2", "1");
        CHECK(xcache_preload_phase2_enabled());
        std::vector<uint8_t> slab2(kSlots * stride + 128, 0);
        XcacheEarlyPreloader preloader2;
        CHECK(preloader2.start(experts_path.string(), spans, slab2.data(), slab2.size(), kSlots, 4));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (preloader2.scratch_bytes_read() == 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        preloader2.stop();
        CHECK(preloader2.scratch_bytes_read() > 0);
        CHECK(preloader2.result().prefix == kSlots);
    }

    CHECK(preload_res.prefix > 0 && preload_res.prefix <= kSlots);
    CHECK(preload_res.stride == stride);
    CHECK(preload_res.total_items == kItems);
    CHECK(preload_res.stage_base != nullptr);

    // Build LoadItems in the exact same profile order
    std::vector<uint8_t> mock_vram(total_vram, 0xEE);
    std::vector<LoadItem> items(kItems);
    for (size_t i = 0; i < kItems; ++i) {
        const size_t idx = perm[i];
        items[i].slot = static_cast<int32_t>(i);
        items[i].layer = static_cast<int32_t>(i / 8);
        items[i].expert = static_cast<int32_t>(i % 8);
        items[i].file_offset = file_offs[idx];
        items[i].bytes = item_sizes[idx];
        items[i].src_ptr = experts_bin.data() + file_offs[idx];
        items[i].dst_ptr = mock_vram.data() + vram_offs[i];
    }

    // Verify fingerprint agreement between startup_prewarm_b70 and expert_cache_loader_b70
    std::vector<size_t> order(kItems);
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return items[a].file_offset < items[b].file_offset; });
    const uint64_t expected_fp = archi_own::cache_loader_b70::detail::order_fingerprint(items, order, preload_res.prefix);
    CHECK(preload_res.fingerprint == expected_fp);

    auto verify_vram = [&](const std::vector<uint8_t>& vram) -> bool {
        for (size_t i = 0; i < kItems; ++i) {
            const size_t idx = perm[i];
            if (std::memcmp(vram.data() + vram_offs[i], experts_bin.data() + file_offs[idx], item_sizes[idx]) != 0)
                return false;
        }
        return true;
    };

    // 4a. End-to-end load_expert_cache reusing the preloaded prefix
    {
        LoaderConfig cfg;
        cfg.io_mode = IoMode::CachedReadFile;
        cfg.file_path = experts_path.string();
        cfg.stage_slots = static_cast<int>(kSlots);
        cfg.max_inflight = 8;
        cfg.workers = 4;
        cfg.sync_batch = 2;
        cfg.borrowed_slab = slab.data();
        cfg.borrowed_slab_bytes = slab.size();
        cfg.borrowed_events = ev_ptrs;
        cfg.borrowed_event_count = kSlots;
        cfg.preloaded_prefix_count = preload_res.prefix;
        cfg.preloaded_stride = preload_res.stride;
        cfg.preloaded_total_items = preload_res.total_items;
        cfg.preloaded_stage_base = preload_res.stage_base;
        cfg.preloaded_fingerprint = preload_res.fingerprint;

        MockCacheCtx ctx;
        LoaderStats stats;
        const LoadStatus st = load_expert_cache(items, cfg, ctx.make_ops(), stats);
        CHECK(st == LoadStatus::Ok);
        CHECK(stats.items_loaded == kItems);
        CHECK(stats.used_borrowed_slab);
        CHECK(stats.used_borrowed_events);
        CHECK(stats.sync_batch == 2);
        CHECK(ctx.allocs.load() == 0);
        CHECK(ctx.frees.load() == 0);
        CHECK(ctx.ev_created.load() == 0);
        CHECK(ctx.ev_destroyed.load() == 0);
#ifdef _WIN32
        CHECK(stats.io_mode_tag == "cached_rf");
        CHECK(stats.preloaded_slots == preload_res.prefix);
#endif
        CHECK(verify_vram(mock_vram));
    }

    // 4b. Safety rejection: corrupted fingerprint / total_items / stride / stage_base must reject preloaded slots
    //     (stats.preloaded_slots == 0) AND still load every single byte 100% bit-identically!
    auto run_rejection_case = [&](auto mutate_cfg) {
        // Poison the borrowed slab with garbage first so any accidental reuse of preloaded slots would corrupt VRAM!
        std::memset(slab.data(), 0xBD, slab.size());
        std::fill(mock_vram.begin(), mock_vram.end(), static_cast<uint8_t>(0x33));

        LoaderConfig cfg;
        cfg.io_mode = IoMode::CachedReadFile;
        cfg.file_path = experts_path.string();
        cfg.stage_slots = static_cast<int>(kSlots);
        cfg.max_inflight = 8;
        cfg.workers = 4;
        cfg.sync_batch = 2;
        cfg.borrowed_slab = slab.data();
        cfg.borrowed_slab_bytes = slab.size();
        cfg.borrowed_events = ev_ptrs;
        cfg.borrowed_event_count = kSlots;
        cfg.preloaded_prefix_count = preload_res.prefix;
        cfg.preloaded_stride = preload_res.stride;
        cfg.preloaded_total_items = preload_res.total_items;
        cfg.preloaded_stage_base = preload_res.stage_base;
        cfg.preloaded_fingerprint = preload_res.fingerprint;
        mutate_cfg(cfg);

        MockCacheCtx ctx;
        LoaderStats stats;
        const LoadStatus st = load_expert_cache(items, cfg, ctx.make_ops(), stats);
        CHECK(st == LoadStatus::Ok);
        CHECK(stats.preloaded_slots == 0);
        CHECK(verify_vram(mock_vram));
    };

    run_rejection_case([](LoaderConfig& c) { c.preloaded_fingerprint ^= 1ull; });
    run_rejection_case([](LoaderConfig& c) { c.preloaded_total_items += 1; });
    run_rejection_case([](LoaderConfig& c) { c.preloaded_stride += 64; });
    run_rejection_case([](LoaderConfig& c) {
        c.preloaded_stage_base = static_cast<const uint8_t*>(c.preloaded_stage_base) + 64;
    });
}

}  // namespace

int main() {
    TempDirGuard tmp;
    CHECK(std::filesystem::exists(tmp.path()));

    test_native_dense_loader(tmp.path());
    test_weight_table(tmp.path());
    test_file_prewarmer(tmp.path());
    test_xcache_early_preloader_and_loader(tmp.path());

    tmp.cleanup();
    CHECK(!std::filesystem::exists(tmp.path()));

    const int total = g_passed + g_failed;
    if (g_failed == 0) {
        std::cout << "PASS: " << g_passed << "/" << total << "\n";
        return 0;
    }
    std::cerr << "FAIL: " << g_passed << "/" << total << " (" << g_failed << " failed)\n";
    return 1;
}
