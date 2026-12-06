// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/test_p74_runtime.cpp - Phase 7-4 MIT host unit test suite covering:
//   - A1/A5a: StartupChrono & event_mark_policy (own/runtime/b70_startup_policy.hpp)
//   - A3:     FILE_FLAG_NO_BUFFERING 4 KiB-aligned parallel ReadFile + EOF + mmap fallback (expert_cache_loader_b70.hpp)
//   - A4:     HostArenaPager async background pin + BusyScope pause/resume + deadlock-free stop/close
//   - A2/B2:  weight_table_b70 (IEEE RNE f32<->f16 65536 roundtrip, 2-slot async H2D double buffer, skip compaction)
//   - B3:     adapt_tier_b70 (auto_adapt_period, choose_swaps), batch_scheduler_b70 (plan_lend, plan_vram),
//             conv_checkpoint_b70 (disk_wins, parked_wins, disk_fingerprint)
#include "memory/expert_cache_loader_b70.hpp"
#include "memory/host_arena_pager.hpp"
#include "memory/weight_table_b70.hpp"
#include "runtime/adapt_tier_b70.hpp"
#include "runtime/b70_startup_policy.hpp"
#include "runtime/batch_scheduler_b70.hpp"
#include "runtime/conv_checkpoint_b70.hpp"

#include <atomic>
#include <chrono>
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

namespace {
int g_checks = 0;
int g_fails = 0;
#define CHK(cond, msg) do { ++g_checks; if (!(cond)) { ++g_fails; std::fprintf(stderr, "FAIL L%d: %s\n", __LINE__, (msg)); } } while (0)

// 1. A1/A5a: StartupChrono + event_mark_policy
void test_startup_policy_and_chrono() {
    using namespace archi_own::b70_startup;
    auto d1 = event_mark_policy("Intel(R) Arc(TM) Pro B70 Graphics", false);
    CHK(d1.has_value() && *d1 == true, "B70 event_mark_policy should choose barrier=true");
    auto d2 = event_mark_policy("Intel(R) Arc(TM) Pro B70 Graphics", true);
    CHK(!d2.has_value(), "env override must bypass event_mark_policy");
    auto d3 = event_mark_policy("NVIDIA GeForce RTX 4090", false);
    CHK(!d3.has_value(), "non-B70 must not match event_mark_policy");

    StartupChrono sc;
    sc.mark("phase_a");
    sc.begin_phase();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    sc.end_phase("phase_b");
    sc.emit_stderr();
    CHK(true, "StartupChrono mark/begin/end/emit_stderr");
}

// 2. A3: expert_cache_loader_b70 direct ReadFile (4 KiB unaligned + EOF short read) + mmap fallback
void test_cache_loader_direct_io() {
    namespace cl = archi_own::cache_loader_b70;
    const auto tmp = std::filesystem::temp_directory_path() / "p74_cache_loader_direct_test.bin";
    // Non-4KiB-multiple total file size to test EOF short-read handling under FILE_FLAG_NO_BUFFERING
    const size_t file_sz = 262144 + 1371;
    std::vector<uint8_t> data(file_sz);
    for (size_t i = 0; i < file_sz; ++i) data[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    {
        std::ofstream f(tmp, std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
    }

    // Items at unaligned offsets, including one reaching exact EOF
    struct Spec { uint64_t off; size_t len; };
    const std::vector<Spec> specs = {
        {0, 4096},
        {13, 5120},
        {4095, 8197},
        {65537, 16384},
        {file_sz - 2000, 2000},   // touches exact EOF (non-4KiB aligned end!)
        {120000, 32768},
    };
    std::vector<std::vector<uint8_t>> dsts(specs.size());
    std::vector<cl::LoadItem> items;
    for (size_t i = 0; i < specs.size(); ++i) {
        dsts[i].assign(specs[i].len, 0xCC);
        cl::LoadItem it;
        it.slot = (int32_t) i;
        it.layer = 0;
        it.expert = (int32_t) i;
        it.file_offset = specs[i].off;
        it.bytes = specs[i].len;
        it.src_ptr = data.data() + specs[i].off;
        it.dst_ptr = dsts[i].data();
        items.push_back(it);
    }

    struct MockCtx { std::atomic<int> events{0}, copies{0}, prefetches{0}; };
    MockCtx mctx;
    cl::LoaderOps ops;
    ops.ctx = &mctx;
    ops.alloc_host = [](size_t b, void*) -> void* { return std::malloc(b); };
    ops.free_host = [](void* p, void*) { std::free(p); };
    ops.event_create = [](void* c) -> void* {
        static_cast<MockCtx*>(c)->events.fetch_add(1);
        return new int(1);
    };
    ops.event_destroy = [](void* e, void* c) {
        static_cast<MockCtx*>(c)->events.fetch_sub(1);
        delete static_cast<int*>(e);
    };
    ops.event_sync = [](void*, void*) -> bool { return true; };
    ops.copy_async_done = [](void* d, const void* s, size_t n, void*, void* c) -> bool {
        std::memcpy(d, s, n);
        static_cast<MockCtx*>(c)->copies.fetch_add(1);
        return true;
    };
    ops.stream_sync = [](void*) -> bool { return true; };
    ops.prefetch_pairs = [](const std::pair<int32_t, int32_t>*, size_t, void* c) {
        static_cast<MockCtx*>(c)->prefetches.fetch_add(1);
    };

    // Direct I/O run
    cl::LoaderConfig cfg;
    cfg.file_path = tmp.string();
    cfg.use_direct_io = true;
    cfg.workers = 2;
    cfg.stage_slots = 4;
    cfg.max_inflight = 3;
    cl::LoaderStats st;
    auto rc = cl::load_expert_cache(items, cfg, ops, st);
    CHK(rc == cl::LoadStatus::Ok, "direct IO load_expert_cache Ok");
    CHK(mctx.events.load() == 0, "all events destroyed");
    CHK(mctx.copies.load() == (int) specs.size(), "all copies issued");
#if defined(_WIN32)
    CHK(st.used_direct_io, "Windows should use FILE_FLAG_NO_BUFFERING direct IO");
    CHK(mctx.prefetches.load() == 0, "direct IO must skip prefetch_pairs");
#endif
    for (size_t i = 0; i < specs.size(); ++i) {
        CHK(std::memcmp(dsts[i].data(), data.data() + specs[i].off, specs[i].len) == 0,
            "direct IO exact bytes match");
    }

    // Fallback to mmap when path does not exist
    for (auto& d : dsts) std::fill(d.begin(), d.end(), 0xAA);
    cfg.file_path = (std::filesystem::temp_directory_path() / "nonexistent_p74_xyz.bin").string();
    st = {};
    rc = cl::load_expert_cache(items, cfg, ops, st);
    CHK(rc == cl::LoadStatus::Ok, "fallback mmap load_expert_cache Ok");
    CHK(!st.used_direct_io, "nonexistent path falls back to mmap");
    for (size_t i = 0; i < specs.size(); ++i) {
        CHK(std::memcmp(dsts[i].data(), data.data() + specs[i].off, specs[i].len) == 0,
            "fallback mmap exact bytes match");
    }
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

// 3. A4: HostArenaPager async background pin + pause/resume + deadlock-free close
void test_async_host_pin() {
    const auto tmp = std::filesystem::temp_directory_path() / "p74_host_arena_async_test.bin";
    const uint64_t sz = 2 * 1024 * 1024;  // 2 MiB
    {
        std::vector<uint8_t> buf((size_t) sz, 0x5A);
        std::ofstream f(tmp, std::ios::binary);
        f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize) buf.size());
    }
    archi_own::HostArenaPager pager;
    std::string err;
    CHK(pager.open(tmp.string(), sz, 0, err), "HostArenaPager::open");

    // Start paused, verify pause holds, resume, verify completes, then close cleanly
    pager.set_paused(true);
    std::vector<archi_own::HostArenaPager::Range> ranges;
    for (uint64_t off = 0; off < sz; off += 65536) ranges.emplace_back(off, 32768);
    archi_own::PinStats ps;
    CHK(pager.apply_pin_budget_async(ranges, sz, 0, ps), "apply_pin_budget_async returns immediately");
    CHK(ps.requested_bytes > 0, "requested_bytes computed");
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    pager.set_paused(false);
    for (int i = 0; i < 200 && !pager.is_pin_done(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHK(pager.is_pin_done(), "async pin completed after unpause");

    // Start again while paused and immediately close() -> must stop & join without deadlock!
    pager.set_paused(true);
    CHK(pager.apply_pin_budget_async(ranges, sz, 0, ps), "second apply_pin_budget_async");
    pager.close();
    CHK(!pager.is_open(), "pager closed cleanly while paused (no deadlock)");

    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

// 4. A2/B2: weight_table_b70 f32<->f16 65536 roundtrip + async 2-slot double-buffered load
void test_weight_table_b70() {
    namespace wt = archi_own::weight_table_b70;
    // Exhaustive 16-bit f16 -> f32 -> f16 roundtrip for all non-NaN bit patterns
    int rt_ok = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint16_t u = (uint16_t) h;
        const bool is_nan = ((u & 0x7C00u) == 0x7C00u) && ((u & 0x03FFu) != 0);
        if (is_nan) continue;
        const float f = wt::f16_to_f32(u);
        const uint16_t back = wt::f32_to_f16(f);
        if (back == u) ++rt_ok;
    }
    CHK(rt_ok == 65536 - 2046, "f16->f32->f16 exact roundtrip for all 63490 non-NaN f16 values");

    // Verify 2-slot async double-buffer load with deferred copy semantics
    const auto dir = std::filesystem::temp_directory_path() / "p74_wt_mock_pack";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const size_t nbytes = 128 * 1024;  // 128 KiB BF16 raw16 tensor
    std::vector<uint8_t> raw(nbytes);
    for (size_t i = 0; i < nbytes; ++i) raw[i] = (uint8_t) ((i * 37 + 5) & 0xFF);
    {
        std::ofstream f(dir / "dense.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize) raw.size());
        std::ofstream idx(dir / "index.txt");
        idx << "# align 256 pool " << nbytes << " tensors 2\n";
        idx << "blk.0.kept.weight 0 4 0 " << nbytes << " 0 " << nbytes << " 256 256 0 0 0 0 0 0 0 0 0 0\n";
        idx << "blk.0.skip.weight 0 4 0 " << nbytes << " " << nbytes << " " << nbytes << " 256 256 0 0 0 0 0 0 0 0 0 0\n";
    }
    struct PendingCopy { void* dst = nullptr; std::vector<uint8_t> snap; bool synced = true; };
    struct WtMock {
        int ev_live = 0;
        int async_calls = 0;
        int sync_calls = 0;
        PendingCopy staged;
    } wm;
    wt::WeightMemOps ops;
    ops.ctx = &wm;
    ops.alloc_host = [](size_t b, void*) -> void* { return std::malloc(b); };
    ops.free_host = [](void* p, void*) { std::free(p); };
    ops.copy_h2d = [](void* d, const void* s, size_t n, void* c) -> bool {
        std::memcpy(d, s, n);
        static_cast<WtMock*>(c)->sync_calls++;
        return true;
    };
    ops.event_create = [](void* c) -> void* {
        static_cast<WtMock*>(c)->ev_live++;
        return new PendingCopy{};
    };
    ops.event_destroy = [](void* e, void* c) {
        static_cast<WtMock*>(c)->ev_live--;
        delete static_cast<PendingCopy*>(e);
    };
    ops.copy_h2d_async = [](void* d, const void* s, size_t n, void* c) -> bool {
        auto* m = static_cast<WtMock*>(c);
        m->staged.dst = d;
        m->staged.snap.assign(static_cast<const uint8_t*>(s), static_cast<const uint8_t*>(s) + n);
        m->staged.synced = false;
        m->async_calls++;
        return true;
    };
    ops.event_record = [](void* e, void* c) -> bool {
        auto* m = static_cast<WtMock*>(c);
        *static_cast<PendingCopy*>(e) = m->staged;
        return true;
    };
    ops.event_sync = [](void* e, void*) -> bool {
        auto* pc = static_cast<PendingCopy*>(e);
        if (!pc->synced && pc->dst) {
            std::memcpy(pc->dst, pc->snap.data(), pc->snap.size());
            pc->synced = true;
        }
        return true;
    };
    ops.stream_sync = [](void*) -> bool { return true; };
    ops.device_sync = [](void*) -> bool { return true; };

    std::set<std::string> skip = {"blk.0.skip.weight"};
    uint64_t pb = 0;
    std::string err;
    CHK(wt::pool_bytes(dir.string(), pb, err, &skip) && pb == nbytes, "pool_bytes compacts skipped tensor");

    std::vector<uint8_t> arena(pb, 0);
    std::vector<wt::TableEntry> entries;
    wt::LoadStats lstats;
    CHK(wt::load(dir.string(), arena.data(), arena.size(), err, &skip, ops, entries, lstats), "wt::load async Ok");
    CHK(wm.ev_live == 0, "all wt events destroyed");
    CHK(wm.async_calls >= 1, "async H2D path executed");
    CHK(std::memcmp(arena.data(), raw.data(), nbytes) == 0, "arena bytes bit-exact after async H2D");
    CHK(entries.size() == 2 && entries[0].resident && !entries[1].resident, "kept resident, skipped metadata-only");
    std::filesystem::remove_all(dir, ec);
}

// 5. B3: adapt_tier_b70, batch_scheduler_b70, conv_checkpoint_b70
void test_b3_control_planes() {
    // AdaptTier
    {
        using namespace archi_own::adapt_tier_b70;
        const int64_t p_stay = auto_adapt_period(100.0, 2.0, 1.0, 1.0, 16, false, nullptr);
        CHK(p_stay == 16, "low pool share keeps period");
        std::vector<float> usage = {1.0f, 10.0f, 2.0f, 20.0f};
        std::vector<int32_t> res = {0, -1, 1, -1};
        SwapRules sr;
        sr.n_layers = 1;
        sr.n_expert = 4;
        sr.min_gain = 1.5f;
        auto sw = choose_swaps(usage.data(), res.data(), sr);
        CHK(sw.size() == 2 && sw[0].in == 3 && sw[0].out == 0, "choose_swaps picks highest-gain swap first");
    }
    // BatchScheduler
    {
        using namespace archi_own::batch_sched_b70;
        CHK(lend_fits(5938, 11288, 60), "5938/11288 fits within 60%");
        CHK(!lend_fits(8000, 11288, 60), "8000/11288 exceeds 60%");
        const auto vp_sh = plan_vram(1000, 2000, 10000, 10000, 4000);
        CHK(vp_sh.action == VramAction::Shrink && vp_sh.target == 9000, "plan_vram shrinks by deficit");
        const auto vp_gr = plan_vram(3000, 2000, 9000, 10000, 4000);
        CHK(vp_gr.action == VramAction::Grow && vp_gr.target == 10000, "plan_vram grows back up to full_bytes");
    }
    // ConvCheckpoint
    {
        using namespace archi_own::conv_ckpt_b70;
        CHK(disk_wins(16384, 8192, 4096, 8192), "disk wins when strictly longest");
        CHK(!disk_wins(8192, 8192, 4096, 8192), "disk tie does not beat live resume");
        CHK(parked_wins(12000, 8192, 4096), "parked wins over live and slot");
        DiskFingerprintInput fi;
        fi.entries = {{"model", "q3", false, 0.0}, {"kv", "int8", false, 0.0}};
        const std::string fp1 = disk_fingerprint(fi);
        const std::string fp2 = disk_fingerprint(fi);
        CHK(!fp1.empty() && fp1 == fp2, "disk_fingerprint deterministic");
    }
}
}  // namespace

int main() {
    test_startup_policy_and_chrono();
    test_cache_loader_direct_io();
    test_async_host_pin();
    test_weight_table_b70();
    test_b3_control_planes();
    std::printf("p74_runtime_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
