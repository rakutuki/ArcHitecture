// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/test_p77_runtime.cpp - Unit tests for Phase 7-7 Track A (StartupStagingPool, SameViewPrefetcher,
// batched event sync, borrowed staging in expert_cache_loader / native_dense_loader / weight_table, contiguous slab
// in prefill_stager) and Track B (MIT host/runtime headers standalone compile + logic).

#include "memory/startup_staging_pool_b70.hpp"
#include "memory/same_view_prefetch_b70.hpp"
#include "memory/expert_cache_loader_b70.hpp"
#include "memory/native_dense_loader_b70.hpp"
#include "memory/weight_table_b70.hpp"
#include "memory/prefill_stager_b70.hpp"
#include "memory/arena_source_driver_b70.hpp"
#include "runtime/verify_driver_b70.hpp"
#include "runtime/serve_session_io_b70.hpp"
#include "runtime/serve_request_driver_b70.hpp"
#include "runtime/cli_exec_driver_b70.hpp"
#include "runtime/prefill_driver_b70.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val && *val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

// ============================================================================
// 1. StartupStagingPool tests
// ============================================================================
struct MockPoolCtx {
    std::atomic<int> allocs{0};
    std::atomic<int> frees{0};
    std::atomic<int> ev_created{0};
    std::atomic<int> ev_destroyed{0};
    std::atomic<int> syncs{0};
    int fail_alloc_on = -1;
    int fail_ev_on = -1;
    std::atomic<uintptr_t> next_ev{1000};
};

void test_startup_staging_pool() {
    namespace sp = archi_own::startup_staging_pool_b70;
    MockPoolCtx ctx;
    sp::PoolOps ops;
    ops.ctx = &ctx;
    ops.alloc_host = [](size_t n, void* c) -> void* {
        auto* m = static_cast<MockPoolCtx*>(c);
        int k = m->allocs.fetch_add(1);
        if (m->fail_alloc_on == k) return nullptr;
        return std::malloc(n);
    };
    ops.free_host = [](void* p, void* c) {
        auto* m = static_cast<MockPoolCtx*>(c);
        m->frees.fetch_add(1);
        std::free(p);
    };
    ops.event_create = [](void* c) -> void* {
        auto* m = static_cast<MockPoolCtx*>(c);
        int k = m->ev_created.fetch_add(1);
        if (m->fail_ev_on == k) return nullptr;
        return reinterpret_cast<void*>(m->next_ev.fetch_add(1));
    };
    ops.event_destroy = [](void*, void* c) {
        static_cast<MockPoolCtx*>(c)->ev_destroyed.fetch_add(1);
    };
    ops.stream_sync = [](void* c) -> bool {
        static_cast<MockPoolCtx*>(c)->syncs.fetch_add(1);
        return true;
    };

    // Normal lifecycle
    {
        sp::StartupStagingPool pool;
        check(!pool.ready(), "pool initially not ready");
        check(pool.view().slab == nullptr, "empty view initially");
        check(pool.init(4096, 8, ops), "pool init succeeds");
        check(pool.ready(), "pool ready after init");
        check(!pool.init(4096, 8, ops), "second init refused");
        auto v = pool.view();
        check(v.slab == pool.slab() && v.slab_bytes == 4096 && v.event_count == 8 && v.events != nullptr,
              "pool view matches");
        pool.release();
        check(!pool.ready(), "pool not ready after release");
        pool.release();  // idempotent
        check(ctx.syncs.load() == 1, "stream_sync called once on release");
        check(ctx.frees.load() == 1, "slab freed once");
        check(ctx.ev_destroyed.load() == 8, "all 8 events destroyed");
    }

    // Partial event failure rolls back cleanly without leaks
    {
        MockPoolCtx ctx2;
        ctx2.fail_ev_on = 3;
        sp::PoolOps ops2 = ops;
        ops2.ctx = &ctx2;
        sp::StartupStagingPool pool;
        check(!pool.init(4096, 8, ops2), "init fails when 4th event fails");
        check(!pool.ready(), "pool not ready on rollback");
        check(ctx2.frees.load() == 1, "slab freed on partial event failure");
        check(ctx2.ev_destroyed.load() == 3, "3 created events destroyed on rollback");
        check(ctx2.syncs.load() == 0, "no stream_sync needed on init rollback");
    }

    // Env disable
    set_env_var("STRATA_OWN_STAGING_POOL", "0");
    {
        sp::StartupStagingPool pool;
        check(!sp::pool_enabled(), "pool_enabled false when env=0");
        check(!pool.init(4096, 4, ops), "init refused when env=0");
    }
    set_env_var("STRATA_OWN_STAGING_POOL", "");
    check(sp::pool_enabled(), "pool_enabled true after clearing env");
}

// ============================================================================
// 2. SameViewPrefetcher tests (including LOW #7 overflow & Windows map)
// ============================================================================
void test_same_view_prefetcher() {
    namespace sv = archi_own::same_view_prefetch_b70;
    std::vector<sv::detail::Range> out;

    // Coalesce adjacent + overlapping + 0-byte
    std::vector<sv::Span> s1 = {
        {0, 0},
        {100, 5000},
        {8192, 4096},
        {20000, 100},
    };
    sv::detail::coalesce(s1.data(), s1.size(), 65536, out);
    check(out.size() == 2, "coalesce merges touching pages into 2 ranges");
    check(out[0].begin == 0 && out[0].end == 12288, "first coalesced range [0, 12288)");
    check(out[1].begin == 16384 && out[1].end == 20480, "second coalesced range [16384, 20480)");

    // LOW #7: UINT64_MAX overflow protection in coalesce
    std::vector<sv::Span> s_ovf = {
        {UINT64_MAX - 1000, 1000},
    };
    sv::detail::coalesce(s_ovf.data(), s_ovf.size(), UINT64_MAX, out);
    check(out.size() == 1 && out[0].end == UINT64_MAX, "coalesce handles UINT64_MAX without wrap");

    // 64 MiB split
    std::vector<sv::Span> s_big = {{0, (size_t) (130ull << 20)}};
    sv::detail::coalesce(s_big.data(), s_big.size(), (130ull << 20), out);
    check(out.size() == 3, "130 MiB split into 3 ranges <= 64 MiB");
    check(out[0].end - out[0].begin == sv::detail::kMaxRange, "first split == 64 MiB");

    // Validation failures
    sv::SameViewPrefetcher bad;
    uint8_t dummy[4096] = {};
    check(!bad.start(nullptr, 4096, {{0, 4096}}), "null view rejected");
    check(!bad.start(dummy, 4096, {}), "empty spans rejected");
    check(!bad.start(dummy, 4096, {{4096, 1}}), "out-of-bounds span rejected");
    check(!bad.start(dummy, 4096, {{0, 8192}}), "oversized span rejected");

#ifdef _WIN32
    const auto tmp = std::filesystem::temp_directory_path() / "p77_same_view_test.bin";
    {
        std::ofstream f(tmp, std::ios::binary);
        std::vector<uint8_t> buf(256 * 1024, 0x3C);
        f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize) buf.size());
    }
    HANDLE fh = ::CreateFileW(tmp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    check(fh != INVALID_HANDLE_VALUE, "temp file opened for MapViewOfFile");
    HANDLE mh = ::CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    check(mh != nullptr, "file mapping created");
    const auto* view = static_cast<const uint8_t*>(::MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0));
    check(view != nullptr, "MapViewOfFile succeeded");
    if (view != nullptr) {
        sv::SameViewPrefetcher pf;
        std::vector<sv::Span> spans;
        for (uint64_t i = 0; i < 32; ++i) spans.push_back({(31 - i) * 8192ull, 8192});
        check(pf.start(view, 256 * 1024ull, spans, 8), "SameViewPrefetcher starts on mapped view");
        {
            sv::SameViewPrefetcher::ScopedPause p1(pf);
            sv::SameViewPrefetcher::ScopedPause p2(pf);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        pf.stop();
        pf.stop();  // idempotent
        check(pf.spans_total() == 32, "spans_total == 32");
        check(pf.spans_prefetched() <= 32, "spans_prefetched <= 32");
        check(pf.max_prefetched_offset() <= 256 * 1024ull, "max_prefetched_offset bounded");
        ::UnmapViewOfFile(view);
    }
    if (mh) ::CloseHandle(mh);
    if (fh != INVALID_HANDLE_VALUE) ::CloseHandle(fh);
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
#endif
}

// ============================================================================
// 3. expert_cache_loader_b70 sync_batch + borrowed slab/events + edge cases
// ============================================================================
struct MockCacheGpu {
    std::vector<uint8_t> vram;
    std::atomic<int> allocs{0};
    std::atomic<int> frees{0};
    std::atomic<int> ev_created{0};
    std::atomic<int> ev_destroyed{0};
    std::atomic<int> copy_ev_calls{0};
    std::atomic<int> copy_nodone_calls{0};
    std::atomic<int> ev_syncs{0};
    std::atomic<int> stream_syncs{0};
    std::atomic<uintptr_t> next_ev{2000};
};

void run_cache_loader_case(const char* label, int n_items, int W, int S, int F, int B, bool use_borrowed,
                           bool inject_null_ev) {
    namespace cl = archi_own::cache_loader_b70;
    const size_t blob_sz = 4096;
    std::vector<uint8_t> arena((size_t) n_items * blob_sz);
    for (size_t i = 0; i < arena.size(); ++i) arena[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);

    MockCacheGpu gpu;
    gpu.vram.assign((size_t) n_items * blob_sz, 0);

    std::vector<cl::LoadItem> items;
    items.reserve((size_t) n_items);
    for (int i = 0; i < n_items; ++i) {
        const int idx = (i * 7) % n_items;
        cl::LoadItem it;
        it.slot = i;
        it.layer = i / 16;
        it.expert = i % 16;
        it.file_offset = (uint64_t) idx * blob_sz;
        it.bytes = blob_sz;
        it.src_ptr = arena.data() + (size_t) idx * blob_sz;
        it.dst_ptr = gpu.vram.data() + (size_t) i * blob_sz;
        items.push_back(it);
    }

    cl::LoaderOps ops;
    ops.ctx = &gpu;
    ops.alloc_host = [](size_t n, void* c) -> void* {
        static_cast<MockCacheGpu*>(c)->allocs.fetch_add(1);
        return std::malloc(n);
    };
    ops.free_host = [](void* p, void* c) {
        static_cast<MockCacheGpu*>(c)->frees.fetch_add(1);
        std::free(p);
    };
    ops.event_create = [](void* c) -> void* {
        auto* g = static_cast<MockCacheGpu*>(c);
        g->ev_created.fetch_add(1);
        return reinterpret_cast<void*>(g->next_ev.fetch_add(1));
    };
    ops.event_destroy = [](void*, void* c) {
        static_cast<MockCacheGpu*>(c)->ev_destroyed.fetch_add(1);
    };
    ops.copy_async_done = [](void* dst, const void* src, size_t n, void*, void* c) -> bool {
        auto* g = static_cast<MockCacheGpu*>(c);
        g->copy_ev_calls.fetch_add(1);
        std::memcpy(dst, src, n);
        return true;
    };
    ops.copy_async_nodone = [](void* dst, const void* src, size_t n, void* c) -> bool {
        auto* g = static_cast<MockCacheGpu*>(c);
        g->copy_nodone_calls.fetch_add(1);
        std::memcpy(dst, src, n);
        return true;
    };
    ops.event_sync = [](void*, void* c) -> bool {
        static_cast<MockCacheGpu*>(c)->ev_syncs.fetch_add(1);
        return true;
    };
    ops.stream_sync = [](void* c) -> bool {
        static_cast<MockCacheGpu*>(c)->stream_syncs.fetch_add(1);
        return true;
    };

    cl::LoaderConfig cfg;
    cfg.workers = W;
    cfg.stage_slots = S;
    cfg.max_inflight = F;
    cfg.sync_batch = B;
    cfg.prefetch_ahead = 0;

    std::vector<uint8_t> borrowed_slab;
    std::vector<void*> borrowed_evs;
    if (use_borrowed) {
        borrowed_slab.resize((size_t) std::max(S, 32) * (blob_sz + 4096) + 4096);
        borrowed_evs.resize((size_t) std::max(S, 32));
        for (size_t i = 0; i < borrowed_evs.size(); ++i)
            borrowed_evs[i] = reinterpret_cast<void*>(uintptr_t(9000 + i));
        if (inject_null_ev && borrowed_evs.size() > 1) borrowed_evs[1] = nullptr;
        cfg.borrowed_slab = borrowed_slab.data();
        cfg.borrowed_slab_bytes = borrowed_slab.size();
        cfg.borrowed_events = borrowed_evs.data();
        cfg.borrowed_event_count = borrowed_evs.size();
    }

    cl::LoaderStats st;
    auto rc = cl::load_expert_cache(items, cfg, ops, st);
    std::string msg = std::string("cache_loader ") + label;
    check(rc == cl::LoadStatus::Ok, (msg + " status Ok").c_str());
    check(st.items_loaded == (size_t) n_items, (msg + " items_loaded").c_str());
    check(st.bytes_loaded == (uint64_t) n_items * blob_sz, (msg + " bytes_loaded").c_str());

    bool payload_ok = true;
    for (int i = 0; i < n_items; ++i) {
        if (std::memcmp(items[(size_t) i].src_ptr, items[(size_t) i].dst_ptr, blob_sz) != 0) {
            payload_ok = false;
            break;
        }
    }
    check(payload_ok, (msg + " bit-exact payload").c_str());

    if (use_borrowed && !inject_null_ev) {
        check(gpu.allocs.load() == 0 && gpu.frees.load() == 0, (msg + " borrowed slab not alloc/freed").c_str());
        check(gpu.ev_created.load() == 0 && gpu.ev_destroyed.load() == 0, (msg + " borrowed events not created/destroyed").c_str());
        check(st.used_borrowed_slab && st.used_borrowed_events, (msg + " stats report borrowed").c_str());
    } else if (use_borrowed && inject_null_ev) {
        check(gpu.ev_created.load() > 0 && gpu.ev_created.load() == gpu.ev_destroyed.load(),
              (msg + " null borrowed event falls back to own events cleanly").c_str());
        check(!st.used_borrowed_events, (msg + " stats report own events on null hole").c_str());
    } else {
        check(gpu.allocs.load() == gpu.frees.load(), (msg + " own slab balanced").c_str());
        check(gpu.ev_created.load() == gpu.ev_destroyed.load(), (msg + " own events balanced").c_str());
    }

    if (B > 1 && n_items >= B * 2 && st.sync_batch > 1) {
        check(gpu.copy_nodone_calls.load() > 0, (msg + " used copy_async_nodone").c_str());
        check(gpu.ev_syncs.load() < n_items, (msg + " reduced event_sync count").c_str());
    }
}

void test_expert_cache_loader_p77() {
    run_cache_loader_case("B=1", 40, 4, 16, 8, 1, false, false);
    run_cache_loader_case("B=2 borrowed", 45, 4, 24, 12, 2, true, false);
    run_cache_loader_case("B=4 borrowed", 63, 6, 32, 20, 4, true, false);
    run_cache_loader_case("B=8 borrowed", 70, 4, 32, 16, 8, true, false);
    run_cache_loader_case("LOW#10 null borrowed ev", 30, 4, 16, 8, 4, true, true);
    run_cache_loader_case("LOW#9 S=W+B+1 edge", 35, 4, 9, 4, 4, false, false);
    run_cache_loader_case("N=1 tail", 1, 4, 16, 8, 4, true, false);
    run_cache_loader_case("N=3 < F tail", 3, 4, 16, 8, 4, true, false);

    // M7-7b: IoMode::CachedReadFile (OS-cached parallel ReadFile w/ OVERLAPPED offset, 0 page faults)
    {
        namespace cl = archi_own::cache_loader_b70;
        const auto tmp = std::filesystem::temp_directory_path() / "p77_cached_rf_test.bin";
        const int n_items = 48;
        const size_t blob_sz = 4096;
        std::vector<uint8_t> arena((size_t) n_items * blob_sz);
        for (size_t i = 0; i < arena.size(); ++i) arena[i] = static_cast<uint8_t>((i * 73 + 29) & 0xFF);
        {
            std::ofstream f(tmp, std::ios::binary);
            f.write(reinterpret_cast<const char*>(arena.data()), (std::streamsize) arena.size());
        }
        MockCacheGpu gpu;
        gpu.vram.assign((size_t) n_items * blob_sz, 0);
        std::vector<cl::LoadItem> items;
        for (int i = 0; i < n_items; ++i) {
            const int idx = (i * 11) % n_items;
            cl::LoadItem it;
            it.slot = i;
            it.layer = i / 8;
            it.expert = i % 8;
            it.file_offset = (uint64_t) idx * blob_sz;
            it.bytes = blob_sz;
            it.src_ptr = arena.data() + (size_t) idx * blob_sz;
            it.dst_ptr = gpu.vram.data() + (size_t) i * blob_sz;
            items.push_back(it);
        }
        cl::LoaderOps ops;
        ops.ctx = &gpu;
        ops.alloc_host = [](size_t n, void* c) -> void* { static_cast<MockCacheGpu*>(c)->allocs.fetch_add(1); return std::malloc(n); };
        ops.free_host = [](void* p, void* c) { static_cast<MockCacheGpu*>(c)->frees.fetch_add(1); std::free(p); };
        ops.event_create = [](void* c) -> void* { auto* g = static_cast<MockCacheGpu*>(c); g->ev_created.fetch_add(1); return reinterpret_cast<void*>(g->next_ev.fetch_add(1)); };
        ops.event_destroy = [](void*, void* c) { static_cast<MockCacheGpu*>(c)->ev_destroyed.fetch_add(1); };
        ops.copy_async_done = [](void* d, const void* s, size_t n, void*, void* c) -> bool { static_cast<MockCacheGpu*>(c)->copy_ev_calls.fetch_add(1); std::memcpy(d, s, n); return true; };
        ops.copy_async_nodone = [](void* d, const void* s, size_t n, void* c) -> bool { static_cast<MockCacheGpu*>(c)->copy_nodone_calls.fetch_add(1); std::memcpy(d, s, n); return true; };
        ops.event_sync = [](void*, void* c) -> bool { static_cast<MockCacheGpu*>(c)->ev_syncs.fetch_add(1); return true; };
        ops.stream_sync = [](void* c) -> bool { static_cast<MockCacheGpu*>(c)->stream_syncs.fetch_add(1); return true; };
        cl::LoaderConfig cfg;   // M7-7c defaults: Auto -> CachedReadFile on Windows, W=16 S=48 F=24 B=4
        cfg.file_path = tmp.string();
        cl::LoaderStats st;
        auto rc = cl::load_expert_cache(items, cfg, ops, st);
        check(rc == cl::LoadStatus::Ok, "cached_rf status Ok");
        bool ok_bytes = true;
        for (int i = 0; i < n_items; ++i)
            if (std::memcmp(items[(size_t) i].src_ptr, items[(size_t) i].dst_ptr, blob_sz) != 0) { ok_bytes = false; break; }
        check(ok_bytes, "cached_rf bit-exact payload");
#ifdef _WIN32
        check(st.io_mode_tag == "cached_rf", "cached_rf io_mode_tag");
#endif
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
    }
}

// ============================================================================
// 4. native_dense_loader_b70 2-shard combined + sync_batch + MEDIUM #5
// ============================================================================
struct MockDenseGpu {
    std::atomic<int> allocs{0};
    std::atomic<int> frees{0};
    std::atomic<int> copy_ev{0};
    std::atomic<int> copy_nodone{0};
    std::atomic<int> wait_ev{0};
    std::atomic<int> post_calls{0};
};

void test_native_dense_loader_p77() {
    namespace dl = archi_own::dense_loader_b70;
    const auto f0 = std::filesystem::temp_directory_path() / "p77_dense_s0.bin";
    const auto f1 = std::filesystem::temp_directory_path() / "p77_dense_s1.bin";
    const size_t sz0 = 150000;
    const size_t sz1 = 230000;
    std::vector<uint8_t> src0(sz0), src1(sz1);
    for (size_t i = 0; i < sz0; ++i) src0[i] = static_cast<uint8_t>((i * 37 + 3) & 0xFF);
    for (size_t i = 0; i < sz1; ++i) src1[i] = static_cast<uint8_t>((i * 53 + 11) & 0xFF);
    {
        std::ofstream o0(f0, std::ios::binary);
        o0.write(reinterpret_cast<const char*>(src0.data()), (std::streamsize) sz0);
        std::ofstream o1(f1, std::ios::binary);
        o1.write(reinterpret_cast<const char*>(src1.data()), (std::streamsize) sz1);
    }

    for (int B : {1, 2, 3}) {
        std::vector<uint8_t> dst0(sz0, 0), dst1(sz1, 0);
        MockDenseGpu g;
        std::vector<uint8_t> bslab(12 * 40960 + 4096);
        std::vector<uint64_t> bevs(12);
        for (size_t i = 0; i < bevs.size(); ++i) bevs[i] = 5000 + i;

        std::vector<dl::ShardFile> shards = {
            {f0.string(), nullptr, sz0},
            {f1.string(), nullptr, sz1},
        };
        std::vector<dl::DenseLoadJob> jobs = {
            {0, 0, 0, sz0, dst0.data(), 1},
            {1, 1, 0, sz1, dst1.data(), 0},
        };
        dl::DenseLoaderConfig cfg;
        cfg.unbuffered = false;
        cfg.num_workers = 3;
        cfg.ring_slots = 12;
        cfg.chunk_bytes = 32768;
        cfg.sync_batch = B;
        cfg.borrowed_slab = bslab.data();
        cfg.borrowed_slab_bytes = bslab.size();
        cfg.borrowed_events = bevs.data();
        cfg.borrowed_event_count = bevs.size();

        dl::DenseLoaderOps ops;
        ops.ctx = &g;
        ops.alloc_host = [](void* c, size_t n) -> void* {
            static_cast<MockDenseGpu*>(c)->allocs.fetch_add(1);
            return std::malloc(n);
        };
        ops.free_host = [](void* c, void* p) {
            static_cast<MockDenseGpu*>(c)->frees.fetch_add(1);
            std::free(p);
        };
        ops.copy_h2d_async_ev = [](void* c, void* dst, const void* src, size_t n, uint64_t) -> bool {
            static_cast<MockDenseGpu*>(c)->copy_ev.fetch_add(1);
            std::memcpy(dst, src, n);
            return true;
        };
        ops.copy_h2d_async_nodone = [](void* c, void* dst, const void* src, size_t n) -> bool {
            static_cast<MockDenseGpu*>(c)->copy_nodone.fetch_add(1);
            std::memcpy(dst, src, n);
            return true;
        };
        ops.wait_event = [](void* c, uint64_t) -> bool {
            static_cast<MockDenseGpu*>(c)->wait_ev.fetch_add(1);
            return true;
        };
        ops.wait_queue = [](void*) -> bool { return true; };
        ops.enqueue_post_op = [](void* c, uint32_t job_idx) -> bool {
            if (job_idx == 0) static_cast<MockDenseGpu*>(c)->post_calls.fetch_add(1);
            return true;
        };

        dl::DenseLoadStats st;
        auto rc = dl::run_parallel_load(shards, jobs, cfg, ops, st);
        std::string pfx = "dense_loader B=" + std::to_string(B);
        check(rc == dl::DenseLoadStatus::Ok, (pfx + " ok").c_str());
        check(dst0 == src0 && dst1 == src1, (pfx + " 2-shard bit-exact").c_str());
        check(g.post_calls.load() == 1, (pfx + " job-0 post_op called once").c_str());
        check(g.allocs.load() == 0 && g.frees.load() == 0, (pfx + " borrowed slab untouched").c_str());
        check(st.used_borrowed_slab && st.used_borrowed_events, (pfx + " stats report borrowed").c_str());
        if (B > 1) check(g.copy_nodone.load() > 0, (pfx + " used copy_h2d_async_nodone").c_str());
    }

    // MEDIUM #5: !pool_ready && !has_legacy_copy must return Fallback cleanly without dereferencing null copy_h2d_async
    {
        std::vector<uint8_t> dst0(sz0, 0);
        MockDenseGpu g;
        std::vector<dl::ShardFile> shards = {{f0.string(), nullptr, sz0}};
        std::vector<dl::DenseLoadJob> jobs = {{0, 0, 0, sz0, dst0.data(), 0}};
        dl::DenseLoaderConfig cfg;
        cfg.unbuffered = false;
        cfg.num_workers = 2;
        cfg.ring_slots = 4;
        cfg.chunk_bytes = 32768;
        dl::DenseLoaderOps ops;
        ops.ctx = &g;
        ops.alloc_host = [](void*, size_t n) -> void* { return std::malloc(n); };
        ops.free_host = [](void*, void* p) { std::free(p); };
        ops.event_create = [](void*) -> uint64_t { return 0; };  // forces pool_ready = false
        ops.event_destroy = [](void*, uint64_t) {};
        ops.copy_h2d_async_ev = [](void*, void* d, const void* s, size_t n, uint64_t) -> bool {
            std::memcpy(d, s, n);
            return true;
        };
        ops.wait_event = [](void*, uint64_t) -> bool { return true; };
        ops.wait_queue = [](void*) -> bool { return true; };
        // copy_h2d_async is intentionally nullptr -> must fall back safely (not crash)
        dl::DenseLoadStats st;
        std::string why;
        auto rc = dl::run_parallel_load(shards, jobs, cfg, ops, st, &why);
        check(rc == dl::DenseLoadStatus::Fallback, "MEDIUM#5 !pool_ready && !has_legacy_copy returns Fallback cleanly");
    }

    std::error_code ec;
    std::filesystem::remove(f0, ec);
    std::filesystem::remove(f1, ec);
}

// ============================================================================
// 5. weight_table_b70 par_slab_bytes & LoadOptions
// ============================================================================
void test_weight_table_p77() {
    namespace wt = archi_own::weight_table_b70;
    const size_t sb = wt::detail::par_slab_bytes(4ull << 20);
    check(sb >= (96ull << 20) && sb <= (100ull << 20), "weight_table par_slab_bytes fits in 100 MiB pool");

    wt::LoadOptions lo;
    check(!lo.skip_final_device_sync && lo.borrowed_slab == nullptr && lo.borrowed_event_count == 0,
          "LoadOptions defaults clean");
}

// ============================================================================
// 6. prefill_stager_b70 contiguous slab + per-slot fallback
// ============================================================================
struct MockStagerAlloc {
    std::atomic<int> allocs{0};
    std::atomic<int> frees{0};
    bool fail_first = false;
};

void test_prefill_stager_p77() {
    namespace ps = archi_own::prefill_stager_b70;
    auto make_ops = [](MockStagerAlloc* a) {
        ps::StagerCore::Ops ops;
        ops.host.ctx = a;
        ops.host.alloc_host = [](void* c, void** p, size_t n) -> bool {
            auto* m = static_cast<MockStagerAlloc*>(c);
            int k = m->allocs.fetch_add(1);
            if (m->fail_first && k == 0) { *p = nullptr; return false; }
            *p = std::malloc(n);
            return *p != nullptr;
        };
        ops.host.free_host = [](void* c, void* p) {
            static_cast<MockStagerAlloc*>(c)->frees.fetch_add(1);
            std::free(p);
        };
        ops.ev.ctx = a;
        ops.ev.event_create = [](void*, uint32_t) -> bool { return true; };
        ops.ev.event_destroy = [](void*, uint32_t) {};
        ops.ev.event_sync = [](void*, uint32_t) -> bool { return true; };
        ops.copy_job = [](void*, const ps::StagerCore::Job& jb, uint8_t* dst) -> bool {
            std::memcpy(dst, jb.src, jb.bytes);
            return true;
        };
        return ops;
    };
    // Contiguous slab path (1 alloc, 1 free)
    {
        MockStagerAlloc a;
        {
            ps::StagerCore core;
            core.kRing = 8;
            check(core.init(make_ops(&a), 65536, 2), "StagerCore contiguous slab init ok");
            check(a.allocs.load() == 1, "StagerCore contiguous slab did 1 alloc_host");
        }
        check(a.frees.load() == 1, "StagerCore contiguous slab did 1 free_host");
    }
    // Fallback to per-slot alloc when first contiguous alloc fails
    {
        MockStagerAlloc a;
        a.fail_first = true;
        {
            ps::StagerCore core;
            core.kRing = 4;
            check(core.init(make_ops(&a), 4096, 1), "StagerCore per-slot fallback init ok");
            check(a.allocs.load() == 5, "1 failed slab + 4 per-slot allocs");
        }
        check(a.frees.load() == 4, "4 per-slot frees on destroy");
    }
}

// ============================================================================
// 7. Track B logic tests (verify_driver_b70, arena_source_driver_b70)
// ============================================================================
void test_track_b_drivers() {
    namespace vd = archi_own::verify_driver_b70;
    std::string err;
    check(vd::init_check_window(4, 8, 8, err), "verify init_check_window ok");
    check(!vd::init_check_window(1, 8, 8, err), "verify init_check_window rejects <2");
    check(vd::init_check_expert_tier(true, err), "verify init_check_expert_tier ok");
    check(!vd::init_check_expert_tier(false, err), "verify init_check_expert_tier rejects false");

    int64_t le = -1;
    check(vd::init_check_stage(0, le, 61, false, false, err) && le == 61, "verify init_check_stage full");
    le = 30;
    check(!vd::init_check_stage(0, le, 61, false, false, err), "verify init_check_stage needs out hand-off");

    int rows[8] = {};
    vd::fill_slot_rows(rows, 4, 2);
    check(vd::format_row_list(rows, 4) == "2,3,4,5", "fill_slot_rows + format_row_list");

    int grp_rows[5] = {0, 0, 2, 2, 2};
    std::vector<std::pair<int, int>> grps;
    vd::for_each_row_group(grp_rows, 5, [&](int f, int e) { grps.push_back({f, e}); });
    check(grps.size() == 2 && grps[0].first == 0 && grps[0].second == 2 && grps[1].first == 2 && grps[1].second == 5,
          "for_each_row_group splits consecutive groups");

    // LRU admit_batch_layout
    std::map<int, int> exec_m = {{1, 10}, {2, 20}};
    std::map<int, int> commit_m = {{1, 100}, {2, 200}};
    std::map<int, uint64_t> used_m = {{1, 5}, {2, 10}};
    uint64_t tick = 10;
    int destroyed = 0, noted = 0;
    check(vd::admit_batch_layout(
              exec_m, commit_m, used_m, tick, 2, 3,
              [] { return true; },
              [&](int) { ++destroyed; },
              [&](size_t, size_t) { ++noted; }),
          "admit_batch_layout evicts oldest");
    check(exec_m.find(1) == exec_m.end() && commit_m.find(1) == commit_m.end() && destroyed == 2 && noted == 1,
          "admit_batch_layout evicted key 1 from exec & commit");

    // prestaged_matches
    const int32_t t_a[3] = {10, 20, 30};
    const int32_t p_a[2] = {1, 2};
    const int32_t p_b[2] = {1, 3};
    check(vd::prestaged_matches(true, 3, 3, 100, 100, t_a, t_a, true, p_a, p_a), "prestaged_matches true");
    check(!vd::prestaged_matches(true, 3, 3, 100, 100, t_a, t_a, true, p_a, p_b), "prestaged_matches ple mismatch");

    // arena_source_driver_b70
    namespace asd = archi_own::arena_source_driver_b70;
    check(asd::layout_geometry_ok({1, 2}, 64, 2048, 768, err), "layout_geometry_ok valid");
    check(!asd::layout_geometry_ok({}, 64, 2048, 768, err), "layout_geometry_ok empty rejected");

    struct MockFmt { uint64_t up_off = 0, up_row = 0, down_off = 0, bytes = 0; };
    struct MockLayout {
        bool native = false;
        int64_t n_layers = 0, n_expert = 0;
        std::vector<int64_t> block;
        std::vector<MockFmt> fmt;
        std::vector<uint64_t> offset, bytes, gguf_off;
        std::vector<std::string> gguf_file;
        uint64_t max_blob = 0, total = 0;
    };
    struct MockHadEnv {
        bool hadamard() { return true; }
        bool tensor(const std::string&, asd::TensorFacts&) { return false; }
        uint64_t payload_bytes(const std::string&) { return 0; }
        bool native_fmt(int, int, int64_t, int64_t, MockFmt&, std::string&, int) { return false; }
        void set_layout(const MockLayout&) {}
    } had_env;
    check(!asd::build_layout_from_gguf<MockLayout>(had_env, {1}, 8, 256, 128, err),
          "build_layout_from_gguf rejects hadamard GGUF");
}

}  // namespace

int main() {
    test_startup_staging_pool();
    test_same_view_prefetcher();
    test_expert_cache_loader_p77();
    test_native_dense_loader_p77();
    test_weight_table_p77();
    test_prefill_stager_p77();
    test_track_b_drivers();
    std::printf("p77_runtime_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
