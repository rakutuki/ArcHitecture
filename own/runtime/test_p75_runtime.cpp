// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/test_p75_runtime.cpp - Phase 7-5 MIT host unit test suite covering all 13 Track A & Track B modules:
//   - A1:    memory/host_arena_pager.hpp (apply_pin_budget_async, BusyScope pause/resume, stop_async_pin)
//   - A2:    memory/expert_cache_loader_b70.hpp (Overlapped/Mmap/Direct on unaligned + EOF file, mid-batch cancel)
//   - A3:    memory/expert_cache_b70.hpp (skip_initial_zero, zero_slot, admit/fill/verify)
//   - A4/A5: runtime/b70_startup_policy.hpp (skip_probe_kernel_policy, ple_probe_policy, StartupChrono)
//   - B1:    runtime/watchdog_b70.hpp, runtime/cli_bench_diag_b70.hpp, runtime/layer_split_planner_b70.hpp
//   - B2:    runtime/kv_grow_b70.hpp, runtime/cli_runner_b70.hpp
//   - B3:    runtime/verify_planner_b70.hpp, runtime/mtp_planner_b70.hpp
//   - B4:    runtime/expert_dispatch_planner_b70.hpp, runtime/layer_layout_b70.hpp

#include "memory/expert_cache_b70.hpp"
#include "memory/expert_cache_loader_b70.hpp"
#include "memory/host_arena_pager.hpp"
#include "runtime/b70_startup_policy.hpp"
#include "runtime/cli_bench_diag_b70.hpp"
#include "runtime/cli_runner_b70.hpp"
#include "runtime/expert_dispatch_planner_b70.hpp"
#include "runtime/kv_grow_b70.hpp"
#include "runtime/layer_layout_b70.hpp"
#include "runtime/layer_split_planner_b70.hpp"
#include "runtime/mtp_planner_b70.hpp"
#include "runtime/verify_planner_b70.hpp"
#include "runtime/watchdog_b70.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

#define CHK(cond, msg)                                                                        \
    do {                                                                                      \
        ++g_checks;                                                                           \
        if (!(cond)) {                                                                        \
            ++g_fails;                                                                        \
            std::fprintf(stderr, "FAIL L%d: %s\n", __LINE__, (msg));                          \
        }                                                                                     \
    } while (0)

std::filesystem::path make_temp_path(const char* name) {
    return std::filesystem::temp_directory_path() / name;
}

// -----------------------------------------------------------------------------
// 1. A1: memory/host_arena_pager.hpp
// -----------------------------------------------------------------------------
struct PagerBusyScope {
    archi_own::HostArenaPager& pager;
    explicit PagerBusyScope(archi_own::HostArenaPager& p) : pager(p) { pager.set_paused(true); }
    ~PagerBusyScope() { pager.set_paused(false); }
    PagerBusyScope(const PagerBusyScope&) = delete;
    PagerBusyScope& operator=(const PagerBusyScope&) = delete;
};

void test_host_arena_pager() {
    using namespace archi_own;
    const std::filesystem::path tmp = make_temp_path("archi_p75_pager_test.bin");
    constexpr uint64_t kFileBytes = 128ull << 10;
    {
        std::vector<uint8_t> data(kFileBytes, 0xA5);
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }

    {
        HostArenaPager pager;
        std::string err;
        const bool opened = pager.open(tmp.string(), kFileBytes, 0, err);
        CHK(opened, "HostArenaPager::open should map temp file");

        const std::vector<HostArenaPager::Range> ranges = {{0, 32768}, {32768, 32768}, {65536, 32768}};

        // BusyScope held across apply_pin_budget_async must pause background worker before pinning
        {
            PagerBusyScope busy(pager);
            PinStats stats{};
            const auto t0 = std::chrono::steady_clock::now();
            const bool started = pager.apply_pin_budget_async(ranges, 65536, 0, stats);
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            CHK(started, "apply_pin_budget_async should succeed");
            CHK(elapsed_ms < 100.0, "apply_pin_budget_async must return rapidly (< 100 ms)");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            CHK(!pager.is_pin_done(), "BusyScope must hold background pin paused before completion");
        }

        const auto wait_start = std::chrono::steady_clock::now();
        while (!pager.is_pin_done() &&
               std::chrono::steady_clock::now() - wait_start < std::chrono::milliseconds(500)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHK(pager.is_pin_done(), "releasing BusyScope must resume and complete async pin");

        // Pause again and verify repeated stop_async_pin() + destructor is deadlock-free
        pager.set_paused(true);
        PinStats stats2{};
        const bool started2 = pager.apply_pin_budget_async(ranges, 65536, 0, stats2);
        CHK(started2, "second apply_pin_budget_async should succeed");
        pager.stop_async_pin();
        pager.stop_async_pin();
        CHK(pager.is_pin_done(), "stop_async_pin() while paused must terminate worker cleanly");
        pager.close();
        CHK(!pager.is_open(), "HostArenaPager::close should unmap view");
    }

    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

// -----------------------------------------------------------------------------
// 2. A2: memory/expert_cache_loader_b70.hpp
// -----------------------------------------------------------------------------
struct MockLoaderCtx {
    std::atomic<int> copy_calls{0};
    int fail_after_calls = -1;
    std::atomic<int> prefetch_calls{0};
};

void* mock_alloc_host(size_t bytes, void*) {
    return std::malloc(bytes);
}

void mock_free_host(void* ptr, void*) {
    std::free(ptr);
}

void* mock_event_create(void*) {
    return new int(0);
}

void mock_event_destroy(void* ev, void*) {
    delete static_cast<int*>(ev);
}

bool mock_event_sync(void*, void*) {
    return true;
}

bool mock_copy_async_done(void* dst, const void* src, size_t bytes, void*, void* ctx) {
    auto* m = static_cast<MockLoaderCtx*>(ctx);
    const int n = m->copy_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (m->fail_after_calls > 0 && n > m->fail_after_calls) {
        return false;
    }
    std::memcpy(dst, src, bytes);
    return true;
}

bool mock_stream_sync(void*) {
    return true;
}

void mock_prefetch_pairs(const std::pair<int32_t, int32_t>*, size_t n, void* ctx) {
    auto* m = static_cast<MockLoaderCtx*>(ctx);
    m->prefetch_calls.fetch_add(static_cast<int>(n), std::memory_order_relaxed);
}

void test_cache_loader() {
    using namespace archi_own::cache_loader_b70;
    const std::filesystem::path tmp = make_temp_path("archi_p75_loader_test.bin");

    // Non-4KiB-aligned total file size: 256 KiB + 777 B
    constexpr size_t kFileSize = (256u << 10) + 777u;
    std::vector<uint8_t> ground_truth(kFileSize);
    for (size_t i = 0; i < kFileSize; ++i) {
        ground_truth[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char*>(ground_truth.data()), static_cast<std::streamsize>(ground_truth.size()));
    }

    struct Spec {
        uint64_t off;
        size_t len;
    };
    std::vector<Spec> specs;
    // Unaligned offsets & sizes spanning sector boundaries + exact-EOF item
    for (int i = 0; i < 24; ++i) {
        const uint64_t off = static_cast<uint64_t>(i) * 9001u + 13u;
        const size_t len = 1500u + static_cast<size_t>((i * 313) % 4500);
        specs.push_back({off, len});
    }
    // Exact-EOF unaligned item
    specs.push_back({static_cast<uint64_t>(kFileSize - 1379u), 1379u});

    auto run_mode = [&](IoMode mode, const char* label) {
        std::vector<std::vector<uint8_t>> dst_bufs(specs.size());
        std::vector<LoadItem> items(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            dst_bufs[i].assign(specs[i].len, 0u);
            items[i].slot = static_cast<int32_t>(i);
            items[i].layer = static_cast<int32_t>(i % 4);
            items[i].expert = static_cast<int32_t>(i);
            items[i].file_offset = specs[i].off;
            items[i].bytes = specs[i].len;
            items[i].src_ptr = ground_truth.data() + specs[i].off;
            items[i].dst_ptr = dst_bufs[i].data();
        }

        MockLoaderCtx mctx;
        LoaderConfig cfg;
        cfg.file_path = tmp.string();
        cfg.io_mode = mode;
        cfg.use_nt = false;
        cfg.stage_slots = 12;
        cfg.max_inflight = 4;
        cfg.workers = 2;
        cfg.overlapped_slots = 16;
        cfg.overlapped_qd = 8;
        cfg.overlapped_inflight = 4;

        LoaderOps ops;
        ops.alloc_host = mock_alloc_host;
        ops.free_host = mock_free_host;
        ops.event_create = mock_event_create;
        ops.event_destroy = mock_event_destroy;
        ops.event_sync = mock_event_sync;
        ops.copy_async_done = mock_copy_async_done;
        ops.stream_sync = mock_stream_sync;
        ops.prefetch_pairs = mock_prefetch_pairs;
        ops.ctx = &mctx;

        LoaderStats stats{};
        const LoadStatus st = load_expert_cache(items, cfg, ops, stats);
        CHK(st == LoadStatus::Ok, label);
        CHK(stats.items_loaded == items.size(), label);

        bool all_match = true;
        for (size_t i = 0; i < specs.size(); ++i) {
            if (std::memcmp(dst_bufs[i].data(), ground_truth.data() + specs[i].off, specs[i].len) != 0) {
                all_match = false;
                break;
            }
        }
        CHK(all_match, "loaded bytes must match ground truth byte-for-byte including exact EOF");
        return stats;
    };

    const LoaderStats st_ov = run_mode(IoMode::Overlapped, "IoMode::Overlapped should succeed");
    const LoaderStats st_mm = run_mode(IoMode::Mmap, "IoMode::Mmap should succeed");
    const LoaderStats st_dr = run_mode(IoMode::Direct, "IoMode::Direct should succeed");
    CHK(st_mm.io_mode_tag == "mmap", "Mmap stats tag should be mmap");
#ifdef _WIN32
    CHK(st_ov.used_overlapped_io && st_ov.io_mode_tag == "overlapped", "Overlapped stats tag on Windows");
    CHK(st_dr.used_direct_io && st_dr.io_mode_tag == "direct", "Direct stats tag on Windows");
#else
    (void) st_ov;
    (void) st_dr;
#endif

    // Mid-batch copy failure under IoMode::Overlapped: CancelIoEx drains pending I/O and returns Error
    {
        std::vector<std::vector<uint8_t>> dst_bufs(specs.size());
        std::vector<LoadItem> items(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            dst_bufs[i].assign(specs[i].len, 0u);
            items[i].slot = static_cast<int32_t>(i);
            items[i].file_offset = specs[i].off;
            items[i].bytes = specs[i].len;
            items[i].src_ptr = ground_truth.data() + specs[i].off;
            items[i].dst_ptr = dst_bufs[i].data();
        }
        MockLoaderCtx mctx;
        mctx.fail_after_calls = 3;
        LoaderConfig cfg;
        cfg.file_path = tmp.string();
        cfg.io_mode = IoMode::Overlapped;
        cfg.use_nt = false;
        cfg.overlapped_slots = 16;
        cfg.overlapped_qd = 8;
        cfg.overlapped_inflight = 4;

        LoaderOps ops;
        ops.alloc_host = mock_alloc_host;
        ops.free_host = mock_free_host;
        ops.event_create = mock_event_create;
        ops.event_destroy = mock_event_destroy;
        ops.event_sync = mock_event_sync;
        ops.copy_async_done = mock_copy_async_done;
        ops.stream_sync = mock_stream_sync;
        ops.ctx = &mctx;

        LoaderStats stats{};
        const LoadStatus st = load_expert_cache(items, cfg, ops, stats);
        CHK(st == LoadStatus::Error, "mid-batch copy failure under Overlapped must drain cleanly and return Error");
        CHK(mctx.copy_calls.load() == 4, "copy_async_done should have failed at the 4th item");
    }

    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

// -----------------------------------------------------------------------------
// 3. A3: memory/expert_cache_b70.hpp
// -----------------------------------------------------------------------------
struct MockCacheState {
    uint8_t* base = nullptr;
    int64_t live_slots = 0;
    int64_t seg_req = 0;
    int64_t seg = 0;
    uint64_t reserved = 0;
    std::vector<int*> segs;
    std::vector<int64_t> seg_size;
    int64_t mapped_segs = 0;
    std::vector<int32_t> residency;
    int64_t slots = 0;
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    int64_t blob = 0;
    int64_t next_free = 0;
    int64_t fills = 0;
    bool per_layer = false;
    std::vector<int32_t> layer_next;
    std::vector<uint64_t> off;
    int64_t admitted = 0;
    uint64_t piece_max = 0;
    bool alloc_refused = false;
    std::vector<void*> pieces;
    std::vector<uint64_t> size_off;
    int64_t last_piece_first = 0;

    archi_own::expert_cache_b70::ExpertCacheRefs<int> refs() {
        return {base,      live_slots, seg_req,    seg,       reserved,   segs,     seg_size,
                mapped_segs, residency, slots,     n_layers,  n_expert,   blob,     next_free,
                fills,     per_layer,  layer_next, off,       admitted,   piece_max, alloc_refused,
                pieces,    size_off,   last_piece_first};
    }
};

struct MockDeviceMemCtx {
    int memset_calls = 0;
    void* last_memset_dst = nullptr;
    int last_memset_val = -1;
    size_t last_memset_bytes = 0;
    uint8_t fill_pattern = 0xCC;
};

bool mock_mem_info(size_t* free_b, size_t* total_b, void*) {
    *free_b = 512ull << 20;
    *total_b = 1024ull << 20;
    return true;
}

void* mock_dev_alloc(size_t bytes, void* ctx) {
    auto* m = static_cast<MockDeviceMemCtx*>(ctx);
    auto* p = static_cast<uint8_t*>(std::malloc(bytes));
    if (p != nullptr) std::memset(p, m->fill_pattern, bytes);
    return p;
}

void mock_dev_free(void* p, void*) {
    std::free(p);
}

bool mock_dev_memset(void* dst, int value, size_t bytes, void* ctx) {
    auto* m = static_cast<MockDeviceMemCtx*>(ctx);
    ++m->memset_calls;
    m->last_memset_dst = dst;
    m->last_memset_val = value;
    m->last_memset_bytes = bytes;
    std::memset(dst, value, bytes);
    return true;
}

bool mock_h2d(void* dst, const void* src, size_t bytes, void*) {
    std::memcpy(dst, src, bytes);
    return true;
}

bool mock_d2h(void* dst, const void* src, size_t bytes, void*) {
    std::memcpy(dst, src, bytes);
    return true;
}

bool mock_h2d_async(void* dst, const void* src, size_t bytes, void*, void*) {
    std::memcpy(dst, src, bytes);
    return true;
}

bool mock_dev_sync(void*, void*) {
    return true;
}

bool mock_dev_sync_only(void*) {
    return true;
}

void test_expert_cache() {
    using namespace archi_own::expert_cache_b70;
    auto make_ops = [](MockDeviceMemCtx& mctx) {
        CacheMemOps ops;
        ops.mem_info = mock_mem_info;
        ops.alloc_device = mock_dev_alloc;
        ops.free_device = mock_dev_free;
        ops.memset_device = mock_dev_memset;
        ops.copy_h2d = mock_h2d;
        ops.copy_d2h = mock_d2h;
        ops.copy_h2d_async = mock_h2d_async;
        ops.stream_sync = mock_dev_sync;
        ops.device_sync = mock_dev_sync_only;
        ops.ctx = &mctx;
        return ops;
    };

    // Case 1: skip_initial_zero = false zeroes entire arena on open()
    {
        MockCacheState st;
        MockDeviceMemCtx mctx;
        ExpertCacheCore<int> core(st.refs(), make_ops(mctx), false, false);
        std::string err;
        CHK(core.open(4, 2, 4, 256, err), "ExpertCacheCore::open default should succeed");
        CHK(mctx.memset_calls == 1 && mctx.last_memset_bytes == 1024, "default open must memset entire arena");
        core.close();
    }

    // Case 2: skip_initial_zero = true skips memset_device in open(), and zero_slot() zeroes only that slot
    {
        MockCacheState st;
        MockDeviceMemCtx mctx;
        ExpertCacheCore<int> core(st.refs(), make_ops(mctx), false, true);
        std::string err;
        CHK(core.open(4, 2, 4, 256, err), "ExpertCacheCore::open with skip_initial_zero=true should succeed");
        CHK(mctx.memset_calls == 0, "skip_initial_zero=true must skip memset_device in open()");
        CHK(st.base[0] == 0xCC && st.base[512] == 0xCC, "unzeroed device memory retains initial pattern");

        CHK(core.zero_slot(2), "zero_slot(2) should succeed");
        CHK(mctx.memset_calls == 1, "zero_slot(2) must invoke memset_device once");
        CHK(mctx.last_memset_dst == st.base + 2 * 256 && mctx.last_memset_bytes == 256,
            "zero_slot(2) must target slot 2's exact pointer and byte range");
        CHK(st.base[512] == 0 && st.base[767] == 0 && st.base[256] == 0xCC,
            "zero_slot(2) must zero slot 2 without touching adjacent slots");

        const int32_t slot = core.admit(1, 3);
        CHK(slot == 0 && core.slot_of(1, 3) == 0, "admit should assign slot 0");
        std::vector<uint8_t> blob(256, 0x5A);
        CHK(core.fill_slot(slot, blob.data(), err, 256), "fill_slot should succeed");
        CHK(core.verify_slot(slot, blob.data(), err, 256), "verify_slot should match filled bytes");
        core.close();
    }
}

// -----------------------------------------------------------------------------
// 4. A4/A5: runtime/b70_startup_policy.hpp
// -----------------------------------------------------------------------------
void test_startup_policy() {
    using namespace archi_own::b70_startup;
    const std::string b70 = "Intel(R) Arc(TM) Pro B70 Graphics";
    const std::string other = "NVIDIA GeForce RTX 4090";

    CHK(skip_probe_kernel_policy(b70, true, true, 160, 24ull << 30, false),
        "B70 Level Zero GPU with valid HW metadata should skip probe kernel");
    CHK(!skip_probe_kernel_policy(b70, true, true, 160, 24ull << 30, true),
        "env_force_probe must disable skip_probe_kernel_policy");
    CHK(!skip_probe_kernel_policy(b70, false, true, 160, 24ull << 30, false),
        "non-Level-Zero backend must not skip probe kernel");
    CHK(!skip_probe_kernel_policy(b70, true, true, 0, 24ull << 30, false),
        "zero compute_units must not skip probe kernel");
    CHK(!skip_probe_kernel_policy(other, true, true, 160, 24ull << 30, false),
        "non-B70 GPU must not skip probe kernel");

    const auto ple1 = ple_probe_policy(b70, false);
    CHK(ple1.has_value() && *ple1 == 150000.0, "ple_probe_policy on B70 should return 150000.0");
    const auto ple2 = ple_probe_policy(b70, true);
    CHK(!ple2.has_value(), "env_force_probe must return nullopt for ple_probe_policy");
    const auto ple3 = ple_probe_policy(other, false);
    CHK(!ple3.has_value(), "non-B70 must return nullopt for ple_probe_policy");

    StartupChrono sc;
    sc.begin_phase();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    sc.end_phase("probe");
    sc.mark("load");
    CHK(sc.total_ms() >= 0.0, "StartupChrono total_ms must be non-negative");
}

// -----------------------------------------------------------------------------
// 5. B1: watchdog_b70.hpp, cli_bench_diag_b70.hpp, layer_split_planner_b70.hpp
// -----------------------------------------------------------------------------
void test_watchdog_bench_split() {
    // watchdog_b70
    {
        using namespace archi_own::watchdog_b70;
        const MemSample ms = sample_process_memory();
        CHK(ms.avail_mib > 0 || ms.rss_mib > 0, "sample_process_memory must read process/OS memory");

        const std::string st = format_stage_text("prefill", 64, 128);
        CHK(st.find("prefill 64") != std::string::npos && st.find("128") != std::string::npos,
            "format_stage_text must include stage, detail, and chunk");

        char bits[16]{};
        format_pipeline_bits(0x3F, bits);
        CHK(std::strcmp(bits, "RLFCSV") == 0, "format_pipeline_bits(0x3F) must format RLFCSV");

        const std::filesystem::path tmp = make_temp_path("archi_p75_stall.log");
        std::FILE* fp = std::fopen(tmp.string().c_str(), "w");
        CHK(fp != nullptr, "open stall log file");
        int diag_calls = 0;
        StallReportOps ops;
        ops.version = "test-75";
        ops.where = "verify";
        ops.detail = 3;
        ops.chunk = 0;
        ops.elapsed_s = 12;
        ops.req_vram_free_mib = 1024;
        ops.layers_during = 0;
        ops.sleep_between_passes_ms = 1;
        ops.ctx = &diag_calls;
        ops.diag_pool = [](std::FILE*, void* c) { ++(*static_cast<int*>(c)); };
        ops.diag_pipeline = [](std::FILE* f, void*) {
            PipelineDiagSnapshot snap{};
            snap.iters = 5;
            snap.a_bits = 7;
            print_pipeline_diag_header(f, snap);
        };
        if (fp != nullptr) {
            emit_stall_report(fp, ops);
            std::fclose(fp);
        }
        CHK(diag_calls == 2, "emit_stall_report must execute both diagnostic passes");
        CHK(std::strstr(fatal_signal_name(SIGSEGV), "SIGSEGV") != nullptr, "fatal_signal_name(SIGSEGV)");
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
    }

    // cli_bench_diag_b70
    {
        using namespace archi_own::cli_bench_diag_b70;
        CHK(std::fabs(pcie_frac_for_gbps(25.0, 0.4) - 0.4) < 1e-9, "pcie_frac_for_gbps >= 20 GB/s keeps base");
        CHK(std::fabs(pcie_frac_for_gbps(10.0, 0.4) - 0.2) < 1e-9, "pcie_frac_for_gbps 10 GB/s scales to 0.5*base");
        CHK(std::fabs(pcie_frac_for_gbps(0.0, 0.4) - 0.4) < 1e-9, "pcie_frac_for_gbps <= 0 falls back to base");

        HwBenchOps ops;
        ops.alloc_host = [](void** out, size_t bytes, void*) {
            *out = std::malloc(bytes);
            return *out != nullptr;
        };
        ops.alloc_device = [](void** out, size_t bytes, void*) {
            *out = std::malloc(bytes);
            return *out != nullptr;
        };
        ops.free_gpu = [](void* p, void*) { std::free(p); };
        ops.copy = [](void* d, const void* s, size_t n, void*) {
            std::memcpy(d, s, n);
            return true;
        };
        const double lat = probe_copy_latency_ms(ops, 4096);
        CHK(lat >= 0.0, "probe_copy_latency_ms with mock ops returns non-negative median");
    }

    // layer_split_planner_b70
    {
        using namespace archi_own::layer_split_b70;
        CHK(restriction_possible(12, 2) && !restriction_possible(4, 2), "restriction_possible checks ns*3");
        CHK(smallest_stage({4, 9}, 16) == 4, "smallest_stage({4,9}, 16) == 4");

        struct MockSplitCtx {
            int64_t prompt_min = 4;
        } sctx;

        SplitAutoInput in;
        in.ns = 2;
        in.L = 16;
        in.Ka = 2;
        in.ord = {0, 1};
        in.dev_ids = {0, 1};
        in.bw = {400.0, 300.0};
        in.link_gbps = {20.0, 16.0};
        in.copy_ms = {0.02, 0.03};
        in.link_scale = {1.0, 1.25};
        in.cpu_bw = 40.0;
        in.canon_all = 64LL << 20;
        in.nat_all = 64LL << 20;
        in.head_bytes = 16LL << 20;
        in.handoff_bytes = 64LL << 10;
        in.prompt_min = 4;
        in.layer_blob_bytes.assign(16, 4LL << 20);
        in.layer_slot_cost.assign(16, 1);
        for (int l = 0; l < 16; ++l) {
            for (int e = 0; e < 4; ++e) in.prof.emplace_back(l, e);
        }
        in.cap_raw_fn = [](int stage, int64_t lo, int64_t hi, bool, void*) -> int64_t {
            const int64_t layers = hi < 0 ? 16 : (hi - lo);
            return stage == 0 ? 32 + layers : 24 + layers;
        };
        in.helper_cap_fn = [](int, void*) -> int64_t { return 20; };
        in.ctx = &sctx;
        in.log_file = nullptr;

        const SplitAutoResult res = plan_layer_split_auto(in);
        CHK(res.ok, "plan_layer_split_auto should find valid 2-GPU placement");
        CHK(res.best_at.size() == 1 && res.best_at[0] >= kMinStageLayers && res.best_at[0] <= in.L - kMinStageLayers,
            "plan_layer_split_auto cut respects minimum stage layers");
        CHK(res.best_ms > 0.0 && res.best_held > 0, "plan_layer_split_auto predicts positive ms and held experts");
    }
}

// -----------------------------------------------------------------------------
// 6. B2: kv_grow_b70.hpp, cli_runner_b70.hpp
// -----------------------------------------------------------------------------
struct MockKvVmmCtx {
    int64_t cells = 8192;
    int64_t step = 8192;
    uint64_t granularity = 4096;
    std::vector<bool> mapped;
    std::vector<uint64_t> kv_chunks;
    uint64_t next_fresh_id = 5000;
    int copies = 0;
    int refills = 0;
    int uploads = 0;
};

void test_kv_grow_and_runner() {
    // parse_control_vector_spec
    {
        using namespace archi_own::kv_grow_b70;
        ControlVecSpec sp;
        std::string err;
        CHK(parse_control_vector_spec("C:\\foo.gguf", sp, err) && sp.path == "C:\\foo.gguf" && sp.scale == 1.0f,
            "parse_control_vector_spec Windows drive path without scale");
        CHK(parse_control_vector_spec("C:\\foo.gguf:0.5", sp, err) && sp.path == "C:\\foo.gguf" &&
                std::fabs(sp.scale - 0.5f) < 1e-6f,
            "parse_control_vector_spec Windows drive path with :0.5 scale");
        CHK(parse_control_vector_spec("C:/dir/vec.gguf:-1.25", sp, err) && sp.path == "C:/dir/vec.gguf" &&
                std::fabs(sp.scale + 1.25f) < 1e-6f,
            "parse_control_vector_spec forward slash Windows drive with negative scale");
        CHK(!parse_control_vector_spec("C:\\foo.gguf:bad_scale", sp, err),
            "parse_control_vector_spec rejects invalid scale");
        CHK(!parse_control_vector_spec("", sp, err), "parse_control_vector_spec rejects empty spec");
    }

    // KvGrowState start / ensure_cells / trim_to_cells
    {
        using namespace archi_own::kv_grow_b70;
        constexpr int64_t kSlots = 256;
        constexpr int64_t kLayers = 2;
        constexpr int64_t kExperts = 128;
        constexpr int64_t kMaxCtx = 32768;

        MockKvVmmCtx vmm;
        vmm.mapped.assign(kSlots, true);
        vmm.kv_chunks.push_back(1);

        std::vector<int32_t> host_res(kLayers * kExperts, -1);
        for (int64_t i = 0; i < kSlots; ++i) host_res[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        std::vector<float> usage(kLayers * kExperts, 0.0f);
        std::vector<KvGrowProfileEntry> prof;
        for (int64_t l = 0; l < kLayers; ++l)
            for (int64_t e = 0; e < kExperts; ++e) prof.push_back({l, e});

        KvGrowOps ops;
        ops.kv_elastic_enabled = [](void*) { return true; };
        ops.has_vmm_range = [](void*) { return true; };
        ops.kv_elastic_cells = [](void* c) { return static_cast<MockKvVmmCtx*>(c)->cells; };
        ops.kv_elastic_mapped_bytes = [](void* c) {
            return static_cast<uint64_t>(static_cast<MockKvVmmCtx*>(c)->kv_chunks.size()) * 4096ull;
        };
        ops.kv_elastic_full_bytes = [](void*) { return 4ull * 4096ull; };
        ops.kv_elastic_need = [](int64_t target, void* c) -> int64_t {
            auto* m = static_cast<MockKvVmmCtx*>(c);
            return target > m->cells ? (target - m->cells + m->step - 1) / m->step : 0;
        };
        ops.kv_elastic_grow = [](int64_t target, uint64_t (*next_chunk)(void*), void* cc, void* c) {
            auto* m = static_cast<MockKvVmmCtx*>(c);
            const int64_t need = (target - m->cells + m->step - 1) / m->step;
            for (int64_t i = 0; i < need; ++i) {
                uint64_t h = next_chunk(cc);
                if (h == 0) h = m->next_fresh_id++;
                m->kv_chunks.push_back(h);
            }
            m->cells = target;
            return true;
        };
        ops.kv_elastic_shrink = [](int64_t target, void (*give_chunk)(uint64_t, void*), void* cc, void* c) {
            auto* m = static_cast<MockKvVmmCtx*>(c);
            const size_t keep = static_cast<size_t>(std::max<int64_t>(1, target / m->step));
            while (m->kv_chunks.size() > keep) {
                give_chunk(m->kv_chunks.back(), cc);
                m->kv_chunks.pop_back();
            }
            m->cells = target;
        };
        ops.vmm_granularity = [](void* c) { return static_cast<MockKvVmmCtx*>(c)->granularity; };
        ops.slot_offset = [](int64_t slot, void*) { return static_cast<uint64_t>(slot) * 4096ull; };
        ops.vmm_mapped = [](int64_t chunk, void* c) -> bool {
            return static_cast<MockKvVmmCtx*>(c)->mapped[static_cast<size_t>(chunk)];
        };
        ops.vmm_unmap = [](int64_t chunk, void* c) -> uint64_t {
            auto* m = static_cast<MockKvVmmCtx*>(c);
            m->mapped[static_cast<size_t>(chunk)] = false;
            return static_cast<uint64_t>(chunk + 1000);
        };
        ops.vmm_map_range = [](int64_t c0, int64_t cend, uint64_t (*next_chunk)(void*), void* cc, void* c) {
            auto* m = static_cast<MockKvVmmCtx*>(c);
            for (int64_t k = c0; k < cend; ++k) {
                (void) next_chunk(cc);
                m->mapped[static_cast<size_t>(k)] = true;
            }
            return true;
        };
        ops.blob_bytes = [](int64_t, void*) -> uint64_t { return 4096ull; };
        ops.copy_slot = [](int32_t, int32_t, size_t, void* c) {
            ++static_cast<MockKvVmmCtx*>(c)->copies;
            return true;
        };
        ops.refill_slot = [](int32_t, int64_t, int64_t, void* c) {
            ++static_cast<MockKvVmmCtx*>(c)->refills;
            return true;
        };
        ops.device_sync = [](void*) { return true; };
        ops.upload_res = [](const int32_t*, size_t, void* c) {
            ++static_cast<MockKvVmmCtx*>(c)->uploads;
            return true;
        };
        ops.ctx = &vmm;

        KvGrowState kvg;
        start(kvg, kSlots, kMaxCtx, kSlots, true, true, true, ops);
        CHK(kvg.on && kvg.cells == 8192 && kvg.lo == 256, "KvGrowState::start initializes elastic KV state");

        const bool g_ok = ensure_cells(kvg, 24576, kMaxCtx, kSlots, kExperts, host_res, usage,
                                       prof.data(), prof.size(), ops);
        CHK(g_ok && kvg.cells == 24576 && kvg.lo == 254 && kvg.evicted == 2 && kvg.grows == 1,
            "ensure_cells loans 2 chunks from expert cache to grow KV to 24576 cells");

        const bool t_ok = trim_to_cells(kvg, 8192, 0, kSlots, kExperts, host_res, prof.data(), prof.size(), ops);
        CHK(t_ok && kvg.cells == 8192 && kvg.lo == 256 && kvg.refilled == 2 && kvg.trims == 1,
            "trim_to_cells returns 2 chunks to expert cache and refills 2 experts");
    }

    // cli_runner_b70 helpers
    {
        using namespace archi_own::cli_runner_b70;
        const std::vector<int64_t> eos = {151643, 151645};
        CHK(is_eos_token(eos, 151645) && !is_eos_token(eos, 42), "is_eos_token matches EOS IDs");
        CHK(!spec_loop_runs(kSpecNotStarted, 0, 10, false), "spec_loop_runs false when not started");
        CHK(!spec_loop_runs(16, 4, 10, true), "spec_loop_runs false when ended");
        CHK(!spec_loop_runs(16, 10, 10, false), "spec_loop_runs false at max_new");
        CHK(spec_loop_runs(16, 4, 10, false), "spec_loop_runs true when active");
        CHK(default_logit_selected(5, {2, 5, 9}, 1) && !default_logit_selected(3, {2, 5, 9}, 1),
            "default_logit_selected with explicit positions");
        CHK(default_logit_selected(8, {}, 4) && !default_logit_selected(7, {}, 4),
            "default_logit_selected with stride");
    }
}

// -----------------------------------------------------------------------------
// 7. B3: verify_planner_b70.hpp, mtp_planner_b70.hpp
// -----------------------------------------------------------------------------
void test_verify_and_mtp_planner() {
    // verify_planner_b70
    {
        using namespace archi_own::verify_planner_b70;

        // compute_window_logprobs exact numerical check
        const float logits[3] = {0.0f, std::log(2.0f), std::log(7.0f)};
        const int32_t targets[1] = {1};
        const std::string tsv = compute_window_logprobs(logits, 3, targets, 1, 100, 0, 2);
        long long pos_out = -1, top_out = -1;
        int tgt_out = -1, match_out = -1, k0 = -1, k1 = -1;
        double lp = 0.0, top_lp = 0.0, extra_lp = 0.0, without_lp = 0.0, klp0 = 0.0, klp1 = 0.0;
        const int parsed = std::sscanf(tsv.c_str(), "%lld\t%d\t%lf\t%lld\t%lf\t%d\t%lf\t%lf\t%d:%lf\t%d:%lf",
                                       &pos_out, &tgt_out, &lp, &top_out, &top_lp, &match_out, &extra_lp,
                                       &without_lp, &k0, &klp0, &k1, &klp1);
        CHK(parsed == 12, "compute_window_logprobs TSV format has all expected fields");
        CHK(pos_out == 100 && tgt_out == 1 && top_out == 2 && match_out == 0, "logprobs ids & match");
        CHK(std::fabs(lp - std::log(0.2)) < 1e-6, "exact target logprob log(2/10)");
        CHK(std::fabs(top_lp - std::log(0.7)) < 1e-6, "exact top logprob log(7/10)");
        CHK(std::fabs(extra_lp - std::log(0.1)) < 1e-6, "exact extra token logprob log(1/10)");
        CHK(std::fabs(without_lp - std::log(2.0 / 9.0)) < 1e-6, "exact logprob without extra token log(2/9)");
        CHK(k0 == 2 && k1 == 1 && std::fabs(klp0 - std::log(0.7)) < 1e-6, "top-k ordering");

        // VerifyProfileAcc accumulation & report
        VerifyProfileAcc acc1, acc2;
        acc1.ms_wait = 1.5;
        acc2.ms_wait = 2.5;
        constexpr int64_t kLayers = 2;
        std::vector<unsigned long long> stamps(static_cast<size_t>(kLayers * kVerifyProfPer + 4), 0ULL);
        for (int64_t l = 0; l < kLayers; ++l) {
            unsigned long long t = 1000ULL + static_cast<unsigned long long>(l) * 50000ULL;
            for (int i = 0; i <= 24; ++i) {
                stamps[static_cast<size_t>(l * kVerifyProfPer + i)] = t;
                t += 1000ULL;
            }
        }
        stamps[static_cast<size_t>(kLayers * kVerifyProfPer + 0)] = 200000ULL;
        stamps[static_cast<size_t>(kLayers * kVerifyProfPer + 1)] = 205000ULL;

        auto is_qsa = [](int64_t l, void*) { return l == 1; };
        accumulate_profile(acc1, stamps.data(), kLayers, 0, kLayers, is_qsa);
        accumulate_profile(acc2, stamps.data(), kLayers, 0, kLayers, is_qsa);
        absorb_stats(acc1, acc2);
        CHK(acc1.prof_windows == 2 && std::fabs(acc1.ms_wait - 4.0) < 1e-9,
            "VerifyProfileAcc accumulate + absorb_stats");
        const std::string rep = format_profile_report(acc1, true, true);
        CHK(rep.find("GDN layers:") != std::string::npos && rep.find("QSA layers:") != std::string::npos &&
                rep.find("over 2 windows") != std::string::npos,
            "format_profile_report includes GDN, QSA, and window count");
        CHK(acc1.prof_windows == 0, "format_profile_report resets accumulators");

        // evaluate_nonfinite
        const int64_t pos_b[4] = {10, 11, 12, 13};
        uint32_t nf[4 * 2] = {};
        std::atomic<long long> wctr{0};
        const NanInjectConfig inj = parse_nan_inject_list("2");
        const NonfiniteEvalResult r1 = evaluate_nonfinite(nf, 4, 4, 2, true, true, pos_b, 10, inj, wctr);
        CHK(r1.nf_row == -1 && !r1.injected, "evaluate_nonfinite clean window 1");
        const NonfiniteEvalResult r2 = evaluate_nonfinite(nf, 4, 4, 2, true, true, pos_b, 10, inj, wctr);
        CHK(r2.injected && r2.injected_window == 2 && r2.nf_row == 0 && r2.nf_pos == 10,
            "evaluate_nonfinite injects on window 2");
        nf[2 * 2 + 1] = 1u;
        const NonfiniteEvalResult r3 = evaluate_nonfinite(nf, 4, 4, 2, true, true, pos_b, 10, inj, wctr);
        CHK(r3.nf_row == 2 && r3.nf_pos == 12 && r3.nf_mask == (1u << 2),
            "evaluate_nonfinite detects hardware NaN flag at row 2");
    }

    // mtp_planner_b70
    {
        using namespace archi_own::mtp_planner_b70;
        const std::filesystem::path dpath = make_temp_path("archi_p75_dense.txt");
        {
            std::ofstream os(dpath, std::ios::trunc);
            os << "# comment line\n";
            os << "fc_embedding.weight Q8_0 256 512 4096 144\n";
            os << "norm.weight 8192 512 F32 256 1\n";
        }
        std::vector<MtpTensorDesc> descs;
        std::string err;
        CHK(parse_dense_txt(dpath.string(), descs, err) && descs.size() == 2,
            "parse_dense_txt parses both manifest line formats");
        CHK(descs[0].name == "fc_embedding.weight" && descs[0].kind == "Q8_0" && descs[0].rows == 256 &&
                descs[0].cols == 512 && descs[0].off == 4096 && descs[0].bytes == 144,
            "parse_dense_txt format A fields");
        CHK(descs[1].name == "norm.weight" && descs[1].kind == "F32" && descs[1].off == 8192 &&
                descs[1].bytes == 512 && descs[1].rows == 256 && descs[1].cols == 1,
            "parse_dense_txt format B fields");
        std::error_code ec;
        std::filesystem::remove(dpath, ec);

        // MtpArenaLayout alignment & non-overlap
        MtpArenaConfig acfg;
        acfg.max_t = 8;
        acfg.max_cells = 4096;
        acfg.window = 512;
        acfg.n_embd = 256;
        acfg.hc = 4;
        acfg.hc_lr = 16;
        acfg.k = 4;
        acfg.n_head = 8;
        acfg.n_head_kv = 2;
        acfg.head_dim = 64;
        acfg.n_expert = 64;
        acfg.attn_scratch_floats = 1024;
        acfg.xq_bytes = 512;
        acfg.gr_workspace_bytes = 512;
        acfg.hit_scratch_bytes = 512;
        acfg.sh_scratch_bytes = 512;
        const MtpArenaLayout lay = compute_mtp_arena_layout(acfg);
        const uint64_t offs[] = {
            lay.off_tok,        lay.off_step,     lay.off_pos,        lay.off_row,        lay.off_ident,
            lay.off_Rin,        lay.off_R,        lay.off_emb,        lay.off_en,         lay.off_e2,
            lay.off_hn,         lay.off_h2,       lay.off_mixed,      lay.off_inj,        lay.off_inj2,
            lay.off_lo,         lay.off_rs,       lay.off_bo,         lay.off_xn,         lay.off_xq,
            lay.off_qfull,      lay.off_qcur,     lay.off_kcur,       lay.off_vcur,       lay.off_attn,
            lay.off_attn32,     lay.off_attn_scratch, lay.off_logits, lay.off_w,          lay.off_ids,
            lay.off_shared,     lay.off_parts,    lay.off_y,          lay.off_sample,     lay.off_gr_mem,
            lay.off_hit_slot,   lay.off_hit_dst,  lay.off_hit_count,  lay.off_grp_ptr,    lay.off_grp_start,
            lay.off_grp_counts, lay.off_hit_xq,   lay.off_hit_xs,     lay.off_hit_scratch, lay.off_sh_scratch,
            lay.off_x_bf16,     lay.off_out_ids,  lay.off_probs,      lay.off_dummy_inj};
        bool aligned_and_strict = true;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) {
            if ((offs[i] & 255ull) != 0) aligned_and_strict = false;
            if (i > 0 && offs[i] <= offs[i - 1]) aligned_and_strict = false;
        }
        CHK(aligned_and_strict && lay.off_dummy_inj < lay.total_bytes,
            "MtpArenaLayout offsets must be 256B-aligned and strictly non-overlapping");

        // fill_step_pos_records
        int32_t step[12]{};
        int32_t pos[6]{};
        int32_t tok[3]{};
        const int32_t next_tok[3] = {101, 202, 303};
        fill_step_pos_records(10, 3, 2, step, pos, next_tok, tok, 5);
        CHK(tok[0] == 101 && tok[2] == 303, "fill_step_pos_records copies tokens");
        CHK(step[0] == 10 && step[1] == 11 && step[2] == 2 && step[3] == 11 && step[8] == 12 && step[10] == 3,
            "fill_step_pos_records populates 4-tuple step records");
        CHK(pos[0] == 15 && pos[1] == 15 && pos[4] == 17 && pos[5] == 17,
            "fill_step_pos_records populates pos records across heads");
    }
}

// -----------------------------------------------------------------------------
// 8. B4: expert_dispatch_planner_b70.hpp, layer_layout_b70.hpp
// -----------------------------------------------------------------------------
void test_dispatch_and_layer_layout() {
    // expert_dispatch_planner_b70
    {
        using namespace archi_own::expert_dispatch_b70;
        constexpr int64_t kLayer = 1;
        constexpr int64_t kNExpert = 16;
        constexpr int64_t kTok = 2;
        constexpr int64_t kK = 4;

        // Distinct in order: 0(hit slot 2), 1(miss), 2(miss), 3(miss), 4(hit slot 5), 5(miss->PCIe), 6(miss->PCIe)
        const int32_t ids[kTok * kK] = {0, 1, 2, 3, 0, 4, 5, 6};
        std::vector<int32_t> host_res(2 * kNExpert, -1);
        host_res[kLayer * kNExpert + 0] = 2;
        host_res[kLayer * kNExpert + 4] = 5;

        unsigned long long ptr[16]{};
        int32_t start[17]{};
        int32_t dst[16]{};
        int32_t tok[16]{};
        unsigned long long ptr2[16]{};
        int32_t start2[17]{};
        int32_t counts[4]{};

        struct SinkCtx {
            int publishes = 0;
            int fetches = 0;
            int fetched_n = 0;
        } sctx;

        GpuPlanSink sink{};
        sink.cap = 16;
        sink.staging_cap = 8;
        sink.pcie_mode = 0;
        sink.staging = 0x200000ULL;
        sink.ptr = ptr;
        sink.start = start;
        sink.dst = dst;
        sink.tok = tok;
        sink.ptr2 = ptr2;
        sink.start2 = start2;
        sink.counts = counts;
        sink.ctx = &sctx;
        sink.publish = [](void* c) { ++static_cast<SinkCtx*>(c)->publishes; };
        sink.fetch = [](void* c, const uint8_t* const*, int n, size_t) {
            auto* s = static_cast<SinkCtx*>(c);
            ++s->fetches;
            s->fetched_n = n;
        };

        const uint8_t dummy_blobs[16][16] = {};
        DispatchMultiInput in;
        in.layer = kLayer;
        in.n_expert = kNExpert;
        in.n_tok = kTok;
        in.k = kK;
        in.ids = ids;
        in.host_res = host_res.data();
        in.pcie_num = 128;   // 5 misses * 128 >> 8 == 2 PCIe misses
        in.pcie_layer_ok = true;
        in.cache_base = 0x100000ULL;
        in.cache_blob = 1024;
        in.layer_blob_bytes = 1024;
        in.plan = &sink;

        DispatchMultiOps ops;
        ops.ctx = const_cast<uint8_t(*)[16]>(dummy_blobs);
        ops.pinned = [](int64_t, int32_t, void*) { return true; };
        ops.blob = [](int64_t, int32_t e, void* c) -> const uint8_t* {
            return static_cast<const uint8_t(*)[16]>(c)[e];
        };

        const DispatchMultiPlan plan = build_dispatch_multi_plan(in, ops);
        CHK(!plan.failed && plan.used_gpu_plan, "build_dispatch_multi_plan succeeds on GPU plan path");
        CHK(plan.nd == 7 && plan.nmiss == 5 && plan.m == 2 && plan.fetches == 2 && plan.groups == 2 && plan.entries == 5,
            "hit/miss/PCIe split counts match (7 distinct, 5 misses, 2 PCIe, 2 VRAM groups, 5 GPU entries)");
        CHK(plan.kind[0] == 0 && plan.kind[4] == 0 && plan.kind[5] == 0, "resident entries marked kind==0");
        CHK(plan.kind[1] == -1 && plan.kind[2] == -1 && plan.kind[3] == -1, "CPU miss entries marked kind==-1");
        CHK(plan.kind[6] == 1 && plan.kind[7] == 1, "last 2 distinct misses split to PCIe kind==1");
        CHK(ptr[0] == 0x100000ULL + 2 * 1024ULL && ptr[1] == 0x100000ULL + 5 * 1024ULL,
            "VRAM slot pointers resolved accurately");
        CHK(ptr2[0] == 0x200000ULL && ptr2[1] == 0x200000ULL + 1024ULL && sctx.publishes == 1 && sctx.fetches == 1 &&
                sctx.fetched_n == 2,
            "PCIe staging pointers and publish/fetch callbacks match");
    }

    // layer_layout_b70
    {
        using namespace archi_own::layer_layout_b70;
        LayerGeometry g{};
        g.n_embd = 256;
        g.n_ff = 512;
        g.n_layers = 8;
        g.n_head = 8;
        g.n_head_kv = 2;
        g.head_dim = 64;
        g.n_expert = 16;
        g.hc = 4;
        g.hc_lr = 16;
        g.ssm_conv_channels = 128;
        g.ssm_value_dim = 256;
        g.ssm_v_heads = 4;
        g.ssm_state_size = 32;
        g.ssm_d_conv = 4;
        g.idx_q_heads = 4;
        g.idx_key_dim = 64;
        g.qsa_interval = 4;

        BufferKernelOps bops{};
        bops.shared_expert_scratch_bytes = [](int64_t n_ff, void*) { return static_cast<uint64_t>(n_ff) * 8ull; };
        bops.gr_workspace_bytes = [](int64_t n_embd, int64_t, int64_t, void*) {
            return static_cast<uint64_t>(n_embd) * 4ull;
        };

        auto check_aligned_ordered = [](const uint64_t* offs, size_t n, uint64_t align, uint64_t limit) {
            for (size_t i = 0; i < n; ++i) {
                if ((offs[i] % align) != 0) return false;
                if (i > 0 && offs[i] <= offs[i - 1]) return false;
            }
            return offs[n - 1] < limit;
        };

        const GdnBuffersLayout gdn = compute_gdn_buffers_layout(g, bops);
        const uint64_t gdn_offs[] = {gdn.x_q8k,  gdn.x_q8_0, gdn.x_bf16, gdn.qkv,   gdn.conv_out, gdn.h,
                                     gdn.alpha,  gdn.beta,   gdn.gate,   gdn.o,     gdn.z,        gdn.y,
                                     gdn.y_q8k,  gdn.y_q8_0, gdn.state,  gdn.conv_state};
        CHK(check_aligned_ordered(gdn_offs, 16, 16, gdn.total_bytes),
            "GdnBuffersLayout 16B-aligned and non-overlapping");

        const MoeBuffersLayout moe = compute_moe_buffers_layout(g, 4, bops);
        const uint64_t moe_offs[] = {moe.x_bf16, moe.x_f16,    moe.logits, moe.ids, moe.weights,
                                     moe.shared, moe.sh_scratch, moe.x_q8_0, moe.x_q8k};
        CHK(check_aligned_ordered(moe_offs, 9, 16, moe.total_bytes),
            "MoeBuffersLayout 16B-aligned and non-overlapping");

        QsaLayoutShapes qsh{};
        qsh.n_rot = 64;
        qsh.idx_block = 64;
        qsh.idx_top_k = 8;
        qsh.page_size = 16;

        QsaKernelOps qops{};
        qops.topk_max_cells = 512;
        qops.qsa_selection_width = [](int64_t cap, const QsaLayoutShapes&, void*) -> int64_t { return cap; };
        qops.qsa_decode_attn_scratch_floats = [](int64_t cap, const QsaLayoutShapes& s, void*) -> uint64_t {
            return static_cast<uint64_t>(cap) * static_cast<uint64_t>(s.n_head);
        };
        qops.qsa_step_bytes = [](void*) -> uint64_t { return 64ull; };

        const QsaBuffersLayout qsa = compute_qsa_buffers_layout(g, 512, qsh, qops);
        const uint64_t qsa_offs[] = {qsa.x_q8k,     qsa.x_q8_0,    qsa.x_bf16, qsa.q_full,  qsa.qcur,
                                     qsa.kcur,      qsa.vcur,      qsa.idx_raw, qsa.q_idx,  qsa.cell_scores,
                                     qsa.ids,       qsa.k_scratch, qsa.v_scratch, qsa.attn, qsa.attn16,
                                     qsa.attn32,    qsa.attn_q8k,  qsa.attn_scratch};
        CHK(check_aligned_ordered(qsa_offs, 18, 16, qsa.init_used_bytes) && qsa.init_used_bytes <= qsa.alloc_bytes,
            "QsaBuffersLayout 16B-aligned, non-overlapping, fits alloc_bytes");

        const BlockBuffersLayout blk = compute_block_buffers_layout(g, bops);
        const uint64_t blk_offs[] = {blk.R,      blk.mixed,   blk.block_out, blk.inject,
                                     blk.inject2, blk.gr_rs,  blk.head_q8k,  blk.gr_workspace};
        CHK(check_aligned_ordered(blk_offs, 8, 16, blk.init_used_bytes) && blk.init_used_bytes <= blk.alloc_bytes,
            "BlockBuffersLayout 16B-aligned, non-overlapping, fits alloc_bytes");

        SessionLayoutOps sops{};
        sops.buf_ops = bops;
        sops.qsa_ops = qops;
        sops.qsa_shapes = qsh;
        sops.ng_hist = 4;
        sops.ng_hc_dim = 16;
        const SessionLayout sess = compute_session_layout(g, 512, 4, 0, 8, sops);
        const uint64_t sess_offs[] = {sess.gdn_buf_off,  sess.gdn_state_off, sess.qsa_state_arena_off,
                                      sess.qsa_buf_arena_off, sess.moe_arena_off, sess.block_arena_off,
                                      sess.ple_hist_off};
        CHK(check_aligned_ordered(sess_offs, 7, SESSION_STATE_ALIGN, sess.init_used_bytes) &&
                sess.init_used_bytes <= sess.alloc_bytes,
            "SessionLayout 256B-aligned, non-overlapping, fits alloc_bytes");
        CHK(sess.qsa_alloc == 2 && sess.gdn_alloc == 6 && compute_gdn_ordinal(g, 3) == -1 &&
                compute_gdn_ordinal(g, 4) == 3,
            "SessionLayout layer ordinal counts for 6 GDN + 2 QSA layers");
    }
}

}  // namespace

int main() {
    test_host_arena_pager();
    test_cache_loader();
    test_expert_cache();
    test_startup_policy();
    test_watchdog_bench_split();
    test_kv_grow_and_runner();
    test_verify_and_mtp_planner();
    test_dispatch_and_layer_layout();

    const int passed = g_checks - g_fails;
    std::printf("p75_runtime_test: %d/%d checks passed\n", passed, g_checks);
    return g_fails == 0 ? 0 : 1;
}
