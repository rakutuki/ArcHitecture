// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Unit tests for Phase 7-9 MIT modules: Track A1 (StartupSubChrono, skip_pcie_probe_policy,
// skip_non_target_probe_policy), Track A2 (StartupStagingPool env overrides, Coalesced ReadFile,
// Coalesced H2D, barrier_ev), and Track B1 (expert_source_adapter_b70).

#include "memory/expert_cache_loader_b70.hpp"
#include "memory/startup_staging_pool_b70.hpp"
#include "runtime/b70_startup_policy.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
static void set_env_var(const char* k, const char* v) { _putenv_s(k, v ? v : ""); }
#else
static void set_env_var(const char* k, const char* v) {
    if (v && *v) setenv(k, v, 1);
    else unsetenv(k);
}
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); } \
} while (0)

static void test_a1_policies() {
    namespace sp = archi_own::b70_startup;
    const std::string b70 = "Intel(R) Arc(TM) Pro B70 Graphics";
    const std::string other = "Intel(R) UHD Graphics 770";

    set_env_var("STRATA_OWN_STARTUP_POLICY", "");
    auto p1 = sp::skip_pcie_probe_policy(b70, false, false);
    CHECK(p1.has_value() && std::fabs(*p1 - 0.55) < 1e-9);
    CHECK(!sp::skip_pcie_probe_policy(b70, true, false).has_value());
    CHECK(!sp::skip_pcie_probe_policy(b70, false, true).has_value());
    CHECK(!sp::skip_pcie_probe_policy(other, false, false).has_value());

    set_env_var("STRATA_OWN_STARTUP_POLICY", "0");
    CHECK(!sp::skip_pcie_probe_policy(b70, false, false).has_value());
    set_env_var("STRATA_OWN_STARTUP_POLICY", "");

    // skip_xmx_probe_policy (M7-9b)
    CHECK(sp::skip_xmx_probe_policy(b70, true, false) == true);
    CHECK(sp::skip_xmx_probe_policy(b70, false, false) == false);
    CHECK(sp::skip_xmx_probe_policy(b70, true, true) == false);
    CHECK(sp::skip_xmx_probe_policy(other, true, false) == false);
    set_env_var("STRATA_OWN_STARTUP_POLICY", "0");
    CHECK(sp::skip_xmx_probe_policy(b70, true, false) == false);
    set_env_var("STRATA_OWN_STARTUP_POLICY", "");

    // skip_non_target_probe_policy
    CHECK(sp::skip_non_target_probe_policy(true, false, true, false, nullptr) == true);
    CHECK(sp::skip_non_target_probe_policy(false, true, false, false, nullptr) == true);
    CHECK(sp::skip_non_target_probe_policy(false, true, true, false, nullptr) == false);
    CHECK(sp::skip_non_target_probe_policy(false, false, true, false, nullptr) == false);
    CHECK(sp::skip_non_target_probe_policy(true, false, true, true, nullptr) == false);
    CHECK(sp::skip_non_target_probe_policy(true, false, true, false, "0") == false);
    CHECK(sp::skip_non_target_probe_policy(true, false, true, false, "1") == true);

    // subchrono_enabled & StartupSubChrono
    set_env_var("STRATA_STARTUP_SUBCHRONO", "");
    CHECK(sp::subchrono_enabled() == true);
    set_env_var("STRATA_STARTUP_SUBCHRONO", "0");
    CHECK(sp::subchrono_enabled() == false);
    set_env_var("STRATA_STARTUP_SUBCHRONO", "1");
    CHECK(sp::subchrono_enabled() == true);
    set_env_var("STRATA_STARTUP_SUBCHRONO", "");

    sp::StartupSubChrono sc;
    sc.mark("cli_parse");
    sc.mark("sycl_mem_info");
    sc.mark("wt_arena_alloc");
    const std::string line = sc.format_line("architec: gpu_init_detail_ms:");
    CHECK(line.find("architec: gpu_init_detail_ms:") == 0);
    CHECK(line.find("cli_parse=") != std::string::npos);
    CHECK(line.find("sycl_mem_info=") != std::string::npos);
    CHECK(line.find("wt_arena_alloc=") != std::string::npos);
    CHECK(line.find("total=") != std::string::npos);
}

static void test_a2_pool_env() {
    namespace pool = archi_own::startup_staging_pool_b70;
    set_env_var("STRATA_STARTUP_POOL_MIB", "");
    set_env_var("STRATA_STARTUP_POOL_EVENTS", "");
    CHECK(pool::pool_slab_bytes_from_env(132ull << 20) == (132ull << 20));
    CHECK(pool::pool_event_count_from_env(48) == 48);

    set_env_var("STRATA_STARTUP_POOL_MIB", "192");
    CHECK(pool::pool_slab_bytes_from_env(132ull << 20) == (192ull << 20));
    set_env_var("STRATA_STARTUP_POOL_MIB", "999");
    CHECK(pool::pool_slab_bytes_from_env(132ull << 20) == (256ull << 20));
    set_env_var("STRATA_STARTUP_POOL_MIB", "10");
    CHECK(pool::pool_slab_bytes_from_env(132ull << 20) == (64ull << 20));
    set_env_var("STRATA_STARTUP_POOL_MIB", "abc");
    CHECK(pool::pool_slab_bytes_from_env(132ull << 20) == (132ull << 20));

    set_env_var("STRATA_STARTUP_POOL_EVENTS", "64");
    CHECK(pool::pool_event_count_from_env(48) == 64);
    set_env_var("STRATA_STARTUP_POOL_EVENTS", "500");
    CHECK(pool::pool_event_count_from_env(48) == 128);
    set_env_var("STRATA_STARTUP_POOL_EVENTS", "2");
    CHECK(pool::pool_event_count_from_env(48) == 16);

    set_env_var("STRATA_STARTUP_POOL_MIB", "");
    set_env_var("STRATA_STARTUP_POOL_EVENTS", "");
}

static void test_a2_coalesced_grouping() {
    namespace cl = archi_own::cache_loader_b70;
    // 6 items: [0..2] contiguous (1000 each = 3000), gap, [3..5] contiguous (2000 each = 6000)
    std::vector<cl::LoadItem> items(6);
    items[0].file_offset = 0;    items[0].bytes = 1000;
    items[1].file_offset = 1000; items[1].bytes = 1000;
    items[2].file_offset = 2000; items[2].bytes = 1000;
    items[3].file_offset = 5000; items[3].bytes = 2000;
    items[4].file_offset = 7000; items[4].bytes = 2000;
    items[5].file_offset = 9000; items[5].bytes = 2000;
    std::vector<size_t> order{0, 1, 2, 3, 4, 5};

    // cap = 4500 -> group0=[0,1,2] (3000), group1=[3,4] (4000), group2=[5] (2000)
    auto gs = cl::detail::build_coalesced_groups(items, order, 4500);
    CHECK(gs.size() == 3);
    CHECK(gs[0].file_offset == 0 && gs[0].total_bytes == 3000 && gs[0].item_begin == 0 && gs[0].item_count == 3);
    CHECK(gs[1].file_offset == 5000 && gs[1].total_bytes == 4000 && gs[1].item_begin == 3 && gs[1].item_count == 2);
    CHECK(gs[2].file_offset == 9000 && gs[2].total_bytes == 2000 && gs[2].item_begin == 5 && gs[2].item_count == 1);

    // cap = 10000 -> group0=[0,1,2] (3000), group1=[3,4,5] (6000)
    auto gs2 = cl::detail::build_coalesced_groups(items, order, 10000);
    CHECK(gs2.size() == 2);
    CHECK(gs2[0].item_count == 3 && gs2[1].item_count == 3);
}

struct MockH2dCtx {
    size_t done_calls = 0;
    size_t nodone_calls = 0;
    size_t ev_record_calls = 0;
    size_t ev_sync_calls = 0;
    size_t stream_sync_calls = 0;
};

static void test_a2_submit_group_h2d() {
    namespace cl = archi_own::cache_loader_b70;
    std::vector<uint8_t> stage(4096);
    for (size_t i = 0; i < stage.size(); ++i) stage[i] = (uint8_t) ((i * 37 + 11) & 0xFF);

    // Case 1: 4 items strictly contiguous in dst -> 1 H2D call!
    std::vector<uint8_t> dst_contig(4096, 0);
    std::vector<cl::LoadItem> items(4);
    for (size_t i = 0; i < 4; ++i) {
        items[i].file_offset = i * 1024;
        items[i].bytes = 1024;
        items[i].dst_ptr = dst_contig.data() + i * 1024;
    }
    std::vector<size_t> order{0, 1, 2, 3};
    cl::detail::ReadGroup grp{0, 4096, 0, 4};

    MockH2dCtx ctx;
    cl::LoaderOps ops;
    ops.ctx = &ctx;
    ops.copy_async_done = [](void* d, const void* s, size_t n, void*, void* c) {
        static_cast<MockH2dCtx*>(c)->done_calls++;
        std::memcpy(d, s, n);
        return true;
    };
    ops.copy_async_nodone = [](void* d, const void* s, size_t n, void* c) {
        static_cast<MockH2dCtx*>(c)->nodone_calls++;
        std::memcpy(d, s, n);
        return true;
    };
    ops.event_record = [](void*, void* c) {
        static_cast<MockH2dCtx*>(c)->ev_record_calls++;
        return true;
    };

    size_t h2d = 0;
    int dummy_ev = 1;
    CHECK(cl::detail::submit_group_h2d(items, order, grp, stage.data(), true, &dummy_ev, false, ops, h2d));
    CHECK(h2d == 1);
    CHECK(ctx.done_calls == 1 && ctx.nodone_calls == 0 && ctx.ev_record_calls == 0);
    CHECK(std::memcmp(dst_contig.data(), stage.data(), 4096) == 0);

    // Case 2: barrier_ev = true -> nodone + event_record
    std::fill(dst_contig.begin(), dst_contig.end(), 0);
    ctx = MockH2dCtx{};
    h2d = 0;
    CHECK(cl::detail::submit_group_h2d(items, order, grp, stage.data(), true, &dummy_ev, true, ops, h2d));
    CHECK(h2d == 1);
    CHECK(ctx.done_calls == 0 && ctx.nodone_calls == 1 && ctx.ev_record_calls == 1);
    CHECK(std::memcmp(dst_contig.data(), stage.data(), 4096) == 0);

    // Case 3: dst has a gap between [0,1] and [2,3] -> 2 H2D calls, exact bytes
    std::vector<uint8_t> dst_split(8192, 0);
    items[0].dst_ptr = dst_split.data() + 0;
    items[1].dst_ptr = dst_split.data() + 1024;
    items[2].dst_ptr = dst_split.data() + 4096;
    items[3].dst_ptr = dst_split.data() + 5120;
    ctx = MockH2dCtx{};
    h2d = 0;
    CHECK(cl::detail::submit_group_h2d(items, order, grp, stage.data(), true, &dummy_ev, true, ops, h2d));
    CHECK(h2d == 2);
    CHECK(ctx.nodone_calls == 2 && ctx.ev_record_calls == 1);
    CHECK(std::memcmp(dst_split.data() + 0, stage.data() + 0, 2048) == 0);
    CHECK(std::memcmp(dst_split.data() + 4096, stage.data() + 2048, 2048) == 0);
}

static void test_a2_end_to_end_coalesced_file() {
    namespace cl = archi_own::cache_loader_b70;
    const auto tmp = std::filesystem::temp_directory_path() / "archi_p79_coal_test.bin";
    constexpr size_t kBlob = 65536; // 64 KiB each
    constexpr size_t kTotal = 80;
    std::vector<uint8_t> file_data(kTotal * kBlob);
    for (size_t i = 0; i < file_data.size(); ++i) file_data[i] = (uint8_t) ((i * 131 + (i >> 8)) & 0xFF);
    {
        std::ofstream ofs(tmp, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(file_data.data()), (std::streamsize) file_data.size());
        CHECK(ofs.good());
    }

    // Pick 40 items: [0..19] contiguous, gap [20..29], [30..49] contiguous
    std::vector<size_t> picked;
    for (size_t i = 0; i < 20; ++i) picked.push_back(i);
    for (size_t i = 30; i < 50; ++i) picked.push_back(i);

    std::vector<uint8_t> dst_arena(picked.size() * kBlob, 0);
    std::vector<cl::LoadItem> items(picked.size());
    for (size_t i = 0; i < picked.size(); ++i) {
        items[i].slot = (int32_t) i;
        items[i].layer = 0;
        items[i].expert = (int32_t) picked[i];
        items[i].file_offset = picked[i] * kBlob;
        items[i].bytes = kBlob;
        items[i].src_ptr = file_data.data() + picked[i] * kBlob;
        items[i].dst_ptr = dst_arena.data() + i * kBlob; // contiguous in VRAM!
    }

    MockH2dCtx ctx;
    cl::LoaderOps ops;
    ops.ctx = &ctx;
    ops.alloc_host = [](size_t n, void*) -> void* { return std::malloc(n); };
    ops.free_host = [](void* p, void*) { std::free(p); };
    ops.event_create = [](void*) -> void* { return new int(1); };
    ops.event_destroy = [](void* e, void*) { delete static_cast<int*>(e); };
    ops.event_sync = [](void*, void* c) { static_cast<MockH2dCtx*>(c)->ev_sync_calls++; return true; };
    ops.copy_async_done = [](void* d, const void* s, size_t n, void*, void* c) {
        static_cast<MockH2dCtx*>(c)->done_calls++;
        std::memcpy(d, s, n);
        return true;
    };
    ops.copy_async_nodone = [](void* d, const void* s, size_t n, void* c) {
        static_cast<MockH2dCtx*>(c)->nodone_calls++;
        std::memcpy(d, s, n);
        return true;
    };
    ops.event_record = [](void*, void* c) {
        static_cast<MockH2dCtx*>(c)->ev_record_calls++;
        return true;
    };
    ops.stream_sync = [](void* c) { static_cast<MockH2dCtx*>(c)->stream_sync_calls++; return true; };

    set_env_var("STRATA_XCACHE_COALESCE_MIB", "");
    set_env_var("STRATA_XCACHE_BARRIER_EV", "");

    cl::LoaderConfig cfg;
    cfg.file_path = tmp.string();
    cfg.io_mode = cl::IoMode::CachedReadFile;
    cfg.workers = 4;
    cfg.stage_slots = 16;
    cfg.max_inflight = 6;
    cfg.sync_batch = 2;
    cfg.coalesce_bytes = 256 * 1024; // 4 blobs per ReadGroup -> 10 groups total
    cfg.use_barrier_ev = true;

    std::vector<uint8_t> slab(8 * 1024 * 1024);
    cfg.borrowed_slab = slab.data();
    cfg.borrowed_slab_bytes = slab.size();

    cl::LoaderStats st;
    const auto rc = cl::load_expert_cache(items, cfg, ops, st);
    CHECK(rc == cl::LoadStatus::Ok);
    CHECK(st.items_loaded == picked.size());
    CHECK(st.bytes_loaded == picked.size() * kBlob);
#ifdef _WIN32
    CHECK(st.io_mode_tag == "cached_rf_coal");
    CHECK(st.read_calls == 10);
    CHECK(st.h2d_calls == 10);
    CHECK(st.coalesced_groups == 10);
    CHECK(ctx.done_calls == 0 && ctx.nodone_calls == 10 && ctx.ev_record_calls > 0);
#endif
    for (size_t i = 0; i < picked.size(); ++i) {
        CHECK(std::memcmp(dst_arena.data() + i * kBlob, file_data.data() + picked[i] * kBlob, kBlob) == 0);
    }

    // Re-test with scrambled VRAM dst -> read_calls stays 10, h2d_calls becomes 40, bytes still exact!
    std::vector<uint8_t> dst_scrambled(picked.size() * kBlob, 0);
    for (size_t i = 0; i < picked.size(); ++i) {
        size_t perm = (i * 7 + 3) % picked.size();
        items[i].dst_ptr = dst_scrambled.data() + perm * kBlob;
    }
    ctx = MockH2dCtx{};
    cl::LoaderStats st2;
    CHECK(cl::load_expert_cache(items, cfg, ops, st2) == cl::LoadStatus::Ok);
#ifdef _WIN32
    CHECK(st2.read_calls == 10);
    CHECK(st2.h2d_calls == 40);
#endif
    for (size_t i = 0; i < picked.size(); ++i) {
        size_t perm = (i * 7 + 3) % picked.size();
        CHECK(std::memcmp(dst_scrambled.data() + perm * kBlob, file_data.data() + picked[i] * kBlob, kBlob) == 0);
    }

    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

int main() {
    test_a1_policies();
    test_a2_pool_env();
    test_a2_coalesced_grouping();
    test_a2_submit_group_h2d();
    test_a2_end_to_end_coalesced_file();
    std::printf("p79_runtime_test: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
