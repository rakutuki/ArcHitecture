// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_q4_uma_test.cpp - Wave 6 Stage S1 unit tests for q4_uma_policy_q4.hpp and q4_uma_direct_loader.hpp.
// Pure MIT C++20, zero SYCL dependency: verifies discrete-GPU invariance, kill-switch, real-time OS RAM budget
// clamping, window minimization, CPU worker cap, and FILE_FLAG_NO_BUFFERING direct I/O parity (including unaligned
// offsets and non-4KiB EOF).

#include "runtime/q4_uma_policy_q4.hpp"
#include "runtime/q4_ephemeral_q4.hpp"
#include "runtime/cli_options_b70.hpp"
#include "memory/q4_uma_direct_loader.hpp"
#include "memory/native_dense_plan_b70.hpp"
#include "runtime/b70_startup_policy.hpp"
#include "runtime/q4_draft_vocab_util.hpp"
#include "runtime/verify_ext_b70.hpp"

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

int g_pass = 0;
int g_fail = 0;

void chk(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_dgpu_invariance_and_kill_switch() {
    namespace u = archi_own::q4_uma;
    // Discrete GPU (e.g. Arc Pro B70): uma_active must ALWAYS be false when ARCHI_UMA_FORCE is unset.
    chk(!u::uma_active(false, nullptr, nullptr), "dGPU default uma_active == false");
    chk(!u::uma_active(false, "0", "0"), "dGPU explicit 0 uma_active == false");
    chk(u::uma_active(false, nullptr, "1"), "dGPU ARCHI_UMA_FORCE=1 activates UMA");
    chk(!u::uma_active(false, "1", "1"), "ARCHI_UMA_DISABLE=1 overrides ARCHI_UMA_FORCE=1");

    // Integrated GPU (e.g. Arc 140V): active by default, kill-switch disables completely.
    chk(u::uma_active(true, nullptr, nullptr), "iGPU default uma_active == true");
    chk(u::uma_active(true, "0", nullptr), "iGPU ARCHI_UMA_DISABLE=0 keeps UMA active");
    chk(!u::uma_active(true, "1", nullptr), "iGPU ARCHI_UMA_DISABLE=1 disables UMA");
    chk(!u::uma_active(true, "true", nullptr), "iGPU ARCHI_UMA_DISABLE=true disables UMA");

    // Discrete GPU preset must leave every field 100% untouched.
    u::UmaPresetInput in;
    in.device_is_integrated = false;
    in.pool_workers = 0;
    in.pcie_frac = -1.0;
    in.spec = 7;
    in.spec_raw = 5;
    in.suffix_draft = 3;
    in.lookup_chain = 2;
    in.vram_reserve_mib = 700;
    const auto d = u::resolve_uma_preset(in, nullptr, nullptr, nullptr, nullptr, nullptr);
    chk(!d.active, "dGPU preset active == false");
    chk(d.pool_workers == 0, "dGPU pool_workers untouched");
    chk(d.pcie_frac < 0.0, "dGPU pcie_frac untouched");
    chk(d.spec == 7 && d.suffix_draft == 3 && d.lookup_chain == 2, "dGPU spec/suffix/chain untouched");
    chk(!d.use_direct_io_loader && !d.suppress_os_cache_prewarm, "dGPU loader/prewarm untouched");
    chk(d.vram_reserve_mib == 700, "dGPU vram_reserve_mib untouched");

    // Segmented & solo_res_with_ple on dGPU must match legacy behavior.
    chk(!u::resolve_uma_segmented_default(false, nullptr, true, nullptr, nullptr), "dGPU doorbell visible -> segmented=false");
    chk(u::resolve_uma_segmented_default(false, nullptr, false, nullptr, nullptr), "dGPU doorbell hidden -> segmented=true");
    chk(!u::prefer_solo_res_graph_with_ple(false, nullptr, nullptr, nullptr), "dGPU solo_res_with_ple default false");
    chk(u::prefer_solo_res_graph_with_ple(false, "1", nullptr, nullptr), "dGPU solo_res_with_ple env=1 true");

    // Profile name check
    chk(std::strcmp(archi_own::b70_startup::gpu_profile_name("Intel(R) Arc(TM) Pro B70 Graphics", false), "b70-fast") == 0,
        "B70 profile stays b70-fast");
    chk(std::strcmp(archi_own::b70_startup::gpu_profile_name("Intel(R) Arc(TM) 140V GPU (16GB)", true), "igpu-uma") == 0,
        "Arc 140V UMA profile is igpu-uma");
    chk(std::strcmp(archi_own::b70_startup::gpu_profile_name("Intel(R) Arc(TM) 140V GPU (16GB)", false), "generic-probe") == 0,
        "Arc 140V with UMA off falls back to generic-probe");
}

void test_igpu_uma_preset_and_cli_override() {
    namespace u = archi_own::q4_uma;
    // Case 1: iGPU default (unexpanded CLI defaults, --spec 5 expanded to 7 by default suffix_draft=3)
    u::UmaPresetInput in;
    in.device_is_integrated = true;
    in.pool_workers = 0;
    in.pool_workers_given = false;
    in.pcie_frac = -1.0;
    in.pcie_given = false;
    in.spec = 7;
    in.spec_raw = 4;
    in.spec_given = true;
    in.suffix_draft = 3;
    in.suffix_draft_given = false;
    in.lookup_chain = 0;
    in.lookup_chain_given = false;
    in.mtp_max_t = 4;
    in.vram_reserve_mib = 700;
    in.vram_reserve_given = false;

    const auto d = u::resolve_uma_preset(in, nullptr, nullptr, nullptr, nullptr, nullptr);
    chk(d.active, "iGPU preset active");
    chk(d.pool_workers == 3 && d.pool_workers_adjusted, "iGPU pool_workers capped to 3 (4T)");
    chk(std::fabs(d.pcie_frac - 1.00) < 1e-9 && d.pcie_frac_adjusted, "iGPU pcie_frac defaults to 1.00");
    chk(d.suffix_draft == 0 && d.lookup_chain == 0 && d.spec == 4 && d.mtp_max_t == 0 && d.windows_minimized,
        "iGPU minimizes implicit suffix_draft expansion back to spec=4");
    chk(d.vram_reserve_mib == 512 && d.vram_reserve_adjusted, "iGPU default vram_reserve lowered to 512");
    chk(d.use_direct_io_loader && d.suppress_os_cache_prewarm, "iGPU enables Direct I/O and suppresses OS prewarm");
    chk(d.prefer_segmented_on_doorbell && d.prefer_solo_res_graph, "iGPU prefers segmented doorbell + solo res graph");
    chk(d.os_safety_reserve_mib == 3072, "iGPU OS safety reserve default 3072 MiB");

    // Case 2: Explicit CLI overrides MUST win over UMA defaults
    u::UmaPresetInput in2 = in;
    in2.pool_workers = 2;
    in2.pool_workers_given = true;
    in2.pcie_frac = 0.50;
    in2.pcie_given = true;
    in2.suffix_draft = 3;
    in2.suffix_draft_given = true;
    in2.spec = 6;
    in2.spec_raw = 4;
    in2.vram_reserve_mib = 900;
    in2.vram_reserve_given = true;
    const auto d2 = u::resolve_uma_preset(in2, nullptr, nullptr, "4096", nullptr, nullptr);
    chk(d2.active, "iGPU preset active with CLI overrides");
    chk(d2.pool_workers == 2 && !d2.pool_workers_adjusted, "explicit --pool-workers respected");
    chk(std::fabs(d2.pcie_frac - 0.50) < 1e-9 && !d2.pcie_frac_adjusted, "explicit --pcie-frac respected");
    chk(d2.suffix_draft == 3 && d2.spec == 6, "explicit --suffix-draft respected");
    chk(d2.vram_reserve_mib == 900 && !d2.vram_reserve_adjusted, "explicit --vram-reserve-mib respected");
    chk(d2.os_safety_reserve_mib == 4096, "ARCHI_UMA_RESERVE_MIB=4096 respected");

    // Case 3: Kill-switch restores legacy defaults on iGPU
    const auto d3 = u::resolve_uma_preset(in, "1", nullptr, nullptr, nullptr, nullptr);
    chk(!d3.active && d3.pool_workers == 0 && d3.pcie_frac < 0.0 && d3.spec == 7 && d3.suffix_draft == 3,
        "ARCHI_UMA_DISABLE=1 completely reverts iGPU preset");

    // Segmented & solo_res_with_ple on iGPU
    chk(u::resolve_uma_segmented_default(true, nullptr, true, nullptr, nullptr), "iGPU segmented default true");
    chk(!u::resolve_uma_segmented_default(true, "0", true, nullptr, nullptr), "iGPU explicit SEGMENTED=0 wins");
    chk(!u::resolve_uma_segmented_default(true, nullptr, true, "1", nullptr), "iGPU kill-switch reverts segmented");
    chk(u::prefer_solo_res_graph_with_ple(true, nullptr, nullptr, nullptr), "iGPU solo_res_with_ple default true");
    chk(!u::prefer_solo_res_graph_with_ple(true, "0", nullptr, nullptr), "iGPU explicit SOLO_RES=0 wins");
    chk(!u::prefer_solo_res_graph_with_ple(true, nullptr, "1", nullptr), "iGPU kill-switch reverts solo_res_with_ple");
}

void test_uma_budget_clamping() {
    namespace u = archi_own::q4_uma;
    constexpr uint64_t GiB = 1024ull << 20;
    constexpr uint64_t MiB = 1ull << 20;

    // SYCL reports 19 GiB free (22.08 - 3.08 fixed), but OS avail_phys is only 15 GiB.
    // With OS reserve 3 GiB + graph reserve 1 GiB (4 GiB total), phys_cache_cap = 11 GiB.
    // With vram_reserve = 512 MiB, effective_free = 11 GiB + 512 MiB = 11.5 GiB < 19 GiB -> clamped!
    const auto b1 = u::plan_uma_cache_budget(
        22 * GiB, 19 * GiB, 15 * GiB, true,
        /*explicit_budget_mib=*/0, 512 * MiB,
        /*os_reserve_mib=*/3072, /*graph_reserve_mib=*/1024);
    chk(b1.uma_clamped, "UMA budget clamps SYCL over-report against real-time OS avail_phys");
    chk(b1.phys_cache_cap_bytes == 11 * GiB, "phys_cache_cap == 15 - 3 - 1 = 11 GiB");
    chk(b1.effective_free_bytes == 11 * GiB + 512 * MiB, "effective_free adds back vram_reserve to avoid double deduction");

    // Explicit --vram-budget-mib 10240 (10 GiB) tighter than OS avail_phys (15 GiB): explicit budget wins
    // Fixed used = 22 - 19 = 3 GiB -> explicit remain = 10 - 3 = 7 GiB < 11.5 GiB -> not uma_clamped
    const auto b2 = u::plan_uma_cache_budget(
        22 * GiB, 19 * GiB, 15 * GiB, true,
        /*explicit_budget_mib=*/10240, 512 * MiB,
        /*os_reserve_mib=*/3072, /*graph_reserve_mib=*/1024);
    chk(!b2.uma_clamped, "tighter explicit --vram-budget-mib is not overridden by looser OS avail");
    chk(b2.effective_free_bytes == 7 * GiB, "explicit budget remain == 7 GiB");

    // Low OS avail_phys (3.5 GiB < 3 + 1 GiB): phys_cache_cap floors safely at 0 (no underflow)
    const auto b3 = u::plan_uma_cache_budget(
        22 * GiB, 19 * GiB, 3584 * MiB, true,
        0, 512 * MiB, 3072, 1024);
    chk(b3.uma_clamped && b3.phys_cache_cap_bytes == 0, "no unsigned underflow when avail_phys < reserve+graph");
    chk(b3.effective_free_bytes == 512 * MiB, "effective_free leaves 0 for cache when avail_phys < reserve+graph");

    // Stage S1-2: usm_host zero-copy slab bypasses legacy 50% WDDM sycl_free clamp (11.4 GiB) when OS avail_phys (21 GiB)
    // and device max_alloc (22.08 GiB) allow full 16.25 GiB residency with 3.0 GiB OS reserve + 1.0 GiB graph reserve.
    const auto b4 = u::plan_uma_cache_budget(
        15 * GiB, 11 * GiB, 21 * GiB, true,
        0, 512 * MiB, 3072, 1024,
        /*use_usm_host_slab=*/true, /*device_max_alloc_b=*/22 * GiB);
    chk(b4.phys_cache_cap_bytes == 17 * GiB, "usm_host slab unlocks 17 GiB (> 16.25 GiB full UD-IQ4_XS) past 50% sycl_free");
    chk(b4.effective_free_bytes == 17 * GiB + 512 * MiB, "usm_host slab effective_free == 17.5 GiB");
    chk(u::uma_zerocopy_slab_enabled(true, nullptr, nullptr, nullptr), "iGPU zero-copy slab default ON");
    chk(!u::uma_zerocopy_slab_enabled(false, nullptr, nullptr, nullptr), "dGPU zero-copy slab always OFF");
    chk(!u::uma_zerocopy_slab_enabled(true, "0", nullptr, nullptr), "ARCHI_UMA_ZEROCOPY_SLAB=0 disables slab");
    chk(!u::uma_zerocopy_slab_enabled(true, nullptr, "1", nullptr), "ARCHI_UMA_DISABLE=1 disables slab");
    chk(u::uma_direct_cold_enabled(true, nullptr, nullptr, nullptr), "iGPU direct cold reader default ON");
    chk(!u::uma_direct_cold_enabled(false, nullptr, nullptr, nullptr), "dGPU direct cold reader always OFF");
    chk(!u::uma_direct_cold_enabled(true, "0", nullptr, nullptr), "ARCHI_UMA_DIRECT_COLD=0 disables cold reader");

    // Wave 6.5: --vision sidecar reserve in L1 & L2 budget keeps OS avail_phys >= 3.0 GiB when architec-vision.exe spawns
    const auto bv = u::plan_uma_cache_budget(
        17 * GiB, 13 * GiB, 15 * GiB, true,
        0, 512 * MiB, 3072, 1024,
        /*use_usm_host_slab=*/true, /*device_max_alloc_b=*/22 * GiB,
        /*total_phys_bytes=*/0, /*wddm_cap_env=*/nullptr,
        /*vision_reserve_mib=*/u::kDefaultUmaVisionSidecarReserveMiB);
    chk(bv.phys_cache_cap_bytes == 10 * GiB, "vision reserve subtracts 1 GiB from phys_cache_cap when OS RAM binds");
    chk(u::plan_uma_l2_cache_mib(6062 * MiB, true, /*vision_enabled=*/false, "") == 2048,
        "L2 cache caps at 2048 MiB when vision is disabled (6062 - 3584 = 2478 -> 2048)");
    chk(u::plan_uma_l2_cache_mib(6062 * MiB, true, /*vision_enabled=*/true, "") == 1070,
        "L2 cache reserves +1408 MiB when --vision is enabled (6062 - 4992 = 1070 MiB -> keeps >= 3.0 GiB after vision)");
    chk(u::plan_uma_l2_cache_mib(4500 * MiB, true, /*vision_enabled=*/true, "") == 0,
        "L2 cache floors at 0 MiB when OS avail_phys <= 4992 MiB with --vision");
    chk(u::plan_uma_l2_cache_mib(4500 * MiB, true, /*vision_enabled=*/true, "512") == 512,
        "explicit ARCHI_UMA_L2_MIB=512 overrides automatic vision floor");

    // OS query sanity on Windows
#ifdef _WIN32
    const auto osm = u::query_os_memory();
    chk(osm.valid && osm.total_phys_bytes > 0 && osm.avail_phys_bytes <= osm.total_phys_bytes,
        "Windows GlobalMemoryStatusEx snapshot valid");
#endif
}

void test_direct_io_loader_and_cold_reader() {
    namespace uio = archi_own::q4_uma_io;
    // Create a temporary binary file with non-4KiB-aligned total length (300,007 bytes)
    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "archi_q4_uma_direct_test.bin";
    const size_t total_sz = 300007;
    std::vector<uint8_t> golden(total_sz);
    for (size_t i = 0; i < total_sz; ++i) {
        golden[i] = (uint8_t) ((i * 131u + (i >> 8) * 17u + 0x5Au) & 0xFFu);
    }
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(golden.data()), (std::streamsize) golden.size());
        chk(ofs.good(), "wrote temporary test binary file");
    }

#ifdef _WIN32
    // Allocate 4 KiB-aligned destination slab via VirtualAlloc
    const size_t slab_cap = 512 * 1024;
    uint8_t* slab = static_cast<uint8_t*>(::VirtualAlloc(nullptr, slab_cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    chk(slab != nullptr, "VirtualAlloc destination slab");
    if (slab != nullptr) {
        std::memset(slab, 0xCC, slab_cap);
        // Mix of:
        //   0: sector-aligned offset 0, sector-aligned len 16384, sector-aligned dst (true 0-copy!)
        //   1: unaligned offset 17777, unaligned len 31111, unaligned dst (bounce)
        //   2: sector-aligned offset 65536, sector-aligned len 32768, sector-aligned dst (true 0-copy!)
        //   3: EOF tail spanning last non-4KiB bytes (offset 250000, len 50007)
        std::vector<uio::DirectSlabItem> items = {
            {0, 16384, slab + 0},
            {17777, 31111, slab + 20003},
            {65536, 32768, slab + 65536},
            {250000, total_sz - 250000, slab + 131072 + 19},
        };
        uio::DirectSlabStats st;
        std::string err;
        const bool ok = uio::load_direct_to_host_slab(tmp.string(), items, /*workers=*/4, st, err);
        chk(ok, "load_direct_to_host_slab succeeded");
        if (!ok) std::fprintf(stderr, "  err: %s\n", err.c_str());
        chk(st.items_loaded == 4, "all 4 items loaded");
        chk(st.direct_zero_copy_items == 2, "2 sector-aligned items used direct zero-copy");
        chk(st.bounce_items == 2, "2 unaligned/EOF items used bounce safely");
        for (size_t i = 0; i < items.size(); ++i) {
            const bool eq = std::memcmp(items[i].dst_ptr, golden.data() + items[i].file_offset, items[i].bytes) == 0;
            chk(eq, "direct slab item bit-exact match");
        }

        // DirectColdReader verification
        uio::DirectColdReader reader;
        std::string rerr;
        chk(reader.open(tmp.string(), rerr), "DirectColdReader open succeeded");
        chk(reader.is_open() && reader.file_size() == total_sz, "DirectColdReader file_size matches");

        std::vector<uint8_t> buf(60000, 0xEE);
        chk(reader.read_at(12345, 45678, buf.data()), "DirectColdReader mid-file unaligned read");
        chk(std::memcmp(buf.data(), golden.data() + 12345, 45678) == 0, "DirectColdReader mid-file bit-exact");

        const size_t tail_len = total_sz - 290000;
        chk(reader.read_at(290000, tail_len, buf.data()), "DirectColdReader EOF tail read");
        chk(std::memcmp(buf.data(), golden.data() + 290000, tail_len) == 0, "DirectColdReader EOF bit-exact");

        // Out-of-bounds read must fail cleanly
        chk(!reader.read_at(total_sz - 10, 20, buf.data()), "DirectColdReader rejects out-of-bounds");

        // Wave 6 Stage S1-2: OVERLAPPED parallel read_batch verification (aligned + unaligned + EOF mix)
        uint8_t* bdst0 = slab + 262144;
        uint8_t* bdst1 = slab + 262144 + 16384;
        uint8_t* bdst2 = slab + 262144 + 65536 + 7;  // intentionally unaligned dst
        uint8_t* bdst3 = slab + 262144 + 131072;
        std::memset(bdst0, 0xAA, 196608);
        const uint64_t boffs[4] = {0, 32768, 12345, 290000};
        const size_t bszs[4] = {16384, 32768, 19999, tail_len};
        uint8_t* bdsts[4] = {bdst0, bdst1, bdst2, bdst3};
        chk(reader.read_batch(boffs, bszs, bdsts, 4), "DirectColdReader read_batch(4) succeeded");
        for (int bi = 0; bi < 4; ++bi) {
            chk(std::memcmp(bdsts[bi], golden.data() + boffs[bi], bszs[bi]) == 0,
                "DirectColdReader read_batch item bit-exact");
        }

        // Wave 6 Stage S1-2: bounded non-WDDM L2 LRU/Victim RAM cache verification
        reader.enable_l2_cache(48000);   // holds at most ~2x 16KiB items (strict cap)
        std::vector<uint8_t> l2buf(16384, 0);
        chk(reader.read_at(0, 16384, l2buf.data()), "L2 cold miss 1");
        chk(reader.l2_misses() == 1 && reader.l2_hits() == 0, "L2 miss recorded");
        chk(reader.read_at(0, 16384, l2buf.data()), "L2 warm hit 1");
        chk(reader.l2_hits() == 1 && std::memcmp(l2buf.data(), golden.data(), 16384) == 0, "L2 hit bit-exact");
        // Put victim and evict past capacity: l2_used_bytes must never exceed 48000
        reader.put_victim(32768, 16384, golden.data() + 32768);
        reader.put_victim(65536, 16384, golden.data() + 65536);
        chk(reader.l2_used_bytes() <= 48000, "L2 strictly obeys capacity ceiling");
        chk(reader.read_at(65536, 16384, l2buf.data()), "L2 victim hit");
        chk(reader.l2_hits() == 2 && std::memcmp(l2buf.data(), golden.data() + 65536, 16384) == 0,
            "L2 victim hit bit-exact");

        // P1-3A: Mixed valid + out-of-bounds / nullptr read_batch must fail cleanly BEFORE issuing any OVERLAPPED I/O
        const uint64_t bad_offs[3] = {0, 32768, total_sz - 16};
        const size_t bad_szs[3] = {16384, 16384, 4096};  // item[2] exceeds file_size
        uint8_t* bad_dsts[3] = {bdst0, bdst1, bdst3};
        chk(!reader.read_batch(bad_offs, bad_szs, bad_dsts, 3),
            "read_batch rejects mixed valid+OOB batch safely before async I/O");
        uint8_t* null_dsts[2] = {bdst0, nullptr};
        const uint64_t ok_offs2[2] = {0, 32768};
        const size_t ok_szs2[2] = {16384, 16384};
        chk(!reader.read_batch(ok_offs2, ok_szs2, null_dsts, 2),
            "read_batch rejects nullptr dst safely before async I/O");
        // Verify reader stays completely healthy after rejected batches
        std::memset(bdst0, 0x55, 16384);
        std::memset(bdst1, 0x55, 16384);
        uint8_t* ok_dsts2[2] = {bdst0, bdst1};
        chk(reader.read_batch(ok_offs2, ok_szs2, ok_dsts2, 2),
            "read_batch stays healthy after rejected invalid batches");
        chk(std::memcmp(bdst0, golden.data(), 16384) == 0 &&
            std::memcmp(bdst1, golden.data() + 32768, 16384) == 0,
            "post-reject read_batch bit-exact");

        // P1-3A: Concurrent L2 access (put_victim / read_at / stats getters) must be race-free
        {
            std::atomic<int> race_err{0};
            std::vector<std::thread> ths;
            for (int t = 0; t < 4; ++t) {
                ths.emplace_back([&, t]() {
                    std::vector<uint8_t> tbuf(16384, 0);
                    for (int iter = 0; iter < 30; ++iter) {
                        const uint64_t off = (uint64_t) (((t + iter) % 4) * 16384);
                        if ((iter & 1) == 0) {
                            reader.put_victim(off, 16384, golden.data() + off);
                        } else {
                            if (!reader.read_at(off, 16384, tbuf.data()) ||
                                std::memcmp(tbuf.data(), golden.data() + off, 16384) != 0) {
                                race_err.fetch_add(1);
                            }
                        }
                        if (reader.l2_used_bytes() > reader.l2_capacity_bytes()) {
                            race_err.fetch_add(1);
                        }
                        (void) reader.l2_hits();
                        (void) reader.l2_misses();
                    }
                });
            }
            for (auto& th : ths) th.join();
            chk(race_err.load() == 0, "concurrent L2 read_at/put_victim/getters race-free and bit-exact");
        }

        // try_put_victim + read_for_async_hotswap (L2 hit & lock-free TLS Direct I/O cold miss)
        {
            chk(!reader.try_put_victim(0, 0, golden.data()) && !reader.try_put_victim(0, 16384, nullptr),
                "try_put_victim rejects zero-byte and nullptr inputs");
            chk(reader.try_put_victim(98304, 16384, golden.data() + 98304),
                "try_put_victim stashes evicted L1 slot in L2 Victim RAM");
            std::vector<uint8_t> hs_buf(16384, 0xCC);
            const uint64_t h0 = reader.l2_hits();
            chk(reader.read_for_async_hotswap(tmp.string(), 98304, 16384, hs_buf.data()),
                "read_for_async_hotswap L2 Victim RAM hit succeeded");
            chk(reader.l2_hits() == h0 + 1 && std::memcmp(hs_buf.data(), golden.data() + 98304, 16384) == 0,
                "read_for_async_hotswap L2 hit bit-exact");

            // Uncached offset (147456) must take the lock-free read_at_tls Direct I/O NVMe path without touching WS
            std::memset(hs_buf.data(), 0x33, hs_buf.size());
            const uint64_t m0 = reader.l2_misses();
            chk(reader.read_for_async_hotswap(tmp.string(), 147456, 16384, hs_buf.data()),
                "read_for_async_hotswap TLS Direct I/O cold miss succeeded");
            chk(reader.l2_misses() == m0 + 1 && std::memcmp(hs_buf.data(), golden.data() + 147456, 16384) == 0,
                "read_for_async_hotswap TLS Direct I/O cold miss bit-exact");
            chk(!reader.read_for_async_hotswap(tmp.string(), total_sz - 100, 1024, hs_buf.data()),
                "read_for_async_hotswap rejects out-of-bounds offset cleanly");
        }
        reader.close();
        ::VirtualFree(slab, 0, MEM_RELEASE);
    }
#endif

    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

void test_draft_vocab_validation_and_resolution() {
    namespace me = archi_own::mtp_exec_b70;
    auto pack_ids = [](const std::vector<int32_t>& ids) {
        std::vector<uint8_t> raw(ids.size() * sizeof(int32_t));
        if (!ids.empty()) std::memcpy(raw.data(), ids.data(), raw.size());
        return raw;
    };

    std::vector<int32_t> out;
    std::string err;

    // Valid subset
    chk(me::validate_draft_vocab_raw(pack_ids({0, 5, 99}), 100, out, err) && out.size() == 3 && out[2] == 99,
        "draft_vocab accepts valid in-range unique IDs");
    // Empty file
    chk(!me::validate_draft_vocab_raw({}, 100, out, err) && !err.empty(),
        "draft_vocab rejects empty buffer");
    // Non-multiple of 4 bytes
    chk(!me::validate_draft_vocab_raw({1, 2, 3, 4, 5}, 100, out, err),
        "draft_vocab rejects non-multiple-of-4 byte length");
    // Count > n_vocab
    chk(!me::validate_draft_vocab_raw(pack_ids({0, 1, 2, 3}), 3, out, err),
        "draft_vocab rejects count > n_vocab");
    // Negative token ID
    chk(!me::validate_draft_vocab_raw(pack_ids({0, -1, 2}), 100, out, err),
        "draft_vocab rejects negative token ID");
    // Token ID >= n_vocab (prevents GPU gather_rows OOB read)
    chk(!me::validate_draft_vocab_raw(pack_ids({0, 100}), 100, out, err),
        "draft_vocab rejects token ID >= n_vocab");
    // Duplicate token ID
    chk(!me::validate_draft_vocab_raw(pack_ids({1, 7, 1}), 100, out, err),
        "draft_vocab rejects duplicate token ID");

    // Path resolution: explicit CLI override vs off vs implicit
    const std::string saved_cli = me::cli_draft_vocab_override();
    bool exp = false;
    me::cli_draft_vocab_override() = "custom_dv.bin";
    chk(me::resolve_draft_vocab_path("model.gguf", exp) == "custom_dv.bin" && exp,
        "resolve_draft_vocab_path marks explicit CLI path as explicit");
    me::cli_draft_vocab_override() = "off";
    chk(me::resolve_draft_vocab_path("rt_dir", exp).empty() && !exp,
        "resolve_draft_vocab_path disables on CLI 'off'");
    me::cli_draft_vocab_override().clear();
    chk(me::resolve_draft_vocab_path("rt_dir", exp) == "rt_dir/draft_vocab.bin" && !exp,
        "resolve_draft_vocab_path marks default rt_dir path as implicit");
    chk(me::resolve_draft_vocab_path("model.gguf", exp).empty() && !exp,
        "resolve_draft_vocab_path returns empty for GGUF without explicit override");
    me::cli_draft_vocab_override() = saved_cli;
}

void test_wddm_residency_cap() {
    namespace u = archi_own::q4_uma;
    constexpr uint64_t GiB = 1024ull << 20;
    // 258V 32 GiB host: total_phys=31.52 GiB -> wddm_total = 15.76 + 1.0 = 16.76 GiB.
    // With 4.3 GiB fixed GPU allocations + 0.5 GiB post-cache headroom -> wddm_cache_cap ~= 11.96 GiB.
    const uint64_t start_free = 16600ull << 20;
    const uint64_t cur_free = 12300ull << 20;   // fixed_used = 4300 MiB
    const uint64_t total_32g = 32276ull << 20;  // 31.52 GiB
    const auto r32 = u::plan_uma_cache_budget(start_free, cur_free, 18400ull << 20, true, 0,
                                              512ull << 20, 3072, 1152, true, 22610ull << 20, total_32g, nullptr);
    chk(r32.wddm_cache_cap_bytes > 11 * GiB && r32.wddm_cache_cap_bytes < 13 * GiB,
        "32GB WDDM residency cap bounds cache safely around 12 GiB");
    chk(r32.phys_cache_cap_bytes <= r32.wddm_cache_cap_bytes, "32GB cache cap respects WDDM ceiling");

    // 64 GiB UMA host: total_phys=64 GiB -> wddm_total = 33 GiB -> fits full 16.25 GiB all-resident slab!
    const auto r64 = u::plan_uma_cache_budget(32000ull << 20, 27700ull << 20, 40000ull << 20, true, 0,
                                              512ull << 20, 3072, 1152, true, 48000ull << 20, 65536ull << 20, nullptr);
    chk(r64.phys_cache_cap_bytes > 20 * GiB, "64GB UMA host allows full 16.25 GiB all-resident zero-doorbell slab");

    // Explicit ARCHI_UMA_WDDM_CAP_MIB=0 disables the WDDM cap
    const auto r_off = u::plan_uma_cache_budget(start_free, cur_free, 18400ull << 20, true, 0,
                                                512ull << 20, 3072, 1152, true, 22610ull << 20, total_32g, "0");
    chk(r_off.wddm_cache_cap_bytes == 0 && r_off.phys_cache_cap_bytes > 13 * GiB,
        "ARCHI_UMA_WDDM_CAP_MIB=0 disables WDDM residency cap");
}

void test_w7_3_l1_hotswap_policy() {
    namespace u = archi_own::q4_uma;
    // Discrete GPU (B70 / B580 / B570) must NEVER enable UMA L1 hot-swap unless ARCHI_UMA_FORCE=1
    chk(!u::uma_l1_hotswap_enabled(/*integrated=*/false, nullptr, nullptr, nullptr, nullptr),
        "dGPU keeps uma_l1_hotswap_enabled=false by default");
    chk(!u::uma_l1_hotswap_enabled(/*integrated=*/false, "1", nullptr, nullptr, nullptr),
        "dGPU keeps uma_l1_hotswap_enabled=false even if ARCHI_UMA_L1_HOTSWAP=1 without ARCHI_UMA_FORCE=1");
    // Integrated UMA iGPU (Arc 140V) enables L1 hot-swap by default, and respects all kill-switches
    chk(u::uma_l1_hotswap_enabled(/*integrated=*/true, nullptr, nullptr, nullptr, nullptr),
        "UMA iGPU enables uma_l1_hotswap_enabled=true by default");
    chk(!u::uma_l1_hotswap_enabled(/*integrated=*/true, "0", nullptr, nullptr, nullptr),
        "ARCHI_UMA_L1_HOTSWAP=0 kill-switch disables L1 hot-swap");
    chk(!u::uma_l1_hotswap_enabled(/*integrated=*/true, nullptr, "0", nullptr, nullptr),
        "ARCHI_UMA_ZEROCOPY_SLAB=0 disables L1 hot-swap");
    chk(!u::uma_l1_hotswap_enabled(/*integrated=*/true, nullptr, nullptr, "1", nullptr),
        "ARCHI_UMA_DISABLE=1 disables L1 hot-swap");

    // Cap, cadence, and EMA decay half-life preservation
    chk(u::resolve_uma_hotswap_cap(96, nullptr) == 24 && u::kDefaultUmaHotswapCap == 24,
        "resolve_uma_hotswap_cap defaults to kDefaultUmaHotswapCap (24)");
    chk(u::resolve_uma_hotswap_cap(8, nullptr) == 8,
        "resolve_uma_hotswap_cap clamps to cli_swaps ceiling");
    chk(u::resolve_uma_hotswap_cap(96, "32") == 32,
        "resolve_uma_hotswap_cap honors ARCHI_UMA_HOTSWAP_CAP");
    chk(u::resolve_uma_hotswap_every(4, /*given=*/false, nullptr) == 4,
        "resolve_uma_hotswap_every defaults to every=4 windows when --adapt-every was omitted");
    chk(u::resolve_uma_hotswap_min_gain(1.5f, nullptr) == 2.5f &&
        u::resolve_uma_hotswap_min_gain(3.0f, nullptr) == 3.0f &&
        u::resolve_uma_hotswap_min_gain(1.5f, "1.8") == 1.8f,
        "resolve_uma_hotswap_min_gain enforces 2.5f floor and honors CLI/env overrides");
    chk(u::resolve_uma_hotswap_every(4, /*given=*/true, nullptr) == 4,
        "resolve_uma_hotswap_every honors explicit --adapt-every CLI flag");
    chk(u::resolve_uma_hotswap_every(4, /*given=*/true, "3") == 3,
        "resolve_uma_hotswap_every honors ARCHI_UMA_HOTSWAP_EVERY override");
    const float d2 = u::resolve_uma_hotswap_decay(0.7f, 4, 2);
    chk(std::abs(d2 * d2 - 0.7f) < 1e-5f && u::resolve_uma_hotswap_decay(0.7f, 4, 4) == 0.7f,
        "resolve_uma_hotswap_decay preserves 4-window EMA half-life across 2-window ticks");
}

void test_w7_4_ephemeral_confidential_mode() {
    namespace ep = archi_own::q4_ephemeral;
    namespace cli = archi_own::cli;

    chk(!ep::parse_ephemeral_env(nullptr) && !ep::parse_ephemeral_env("") &&
        !ep::parse_ephemeral_env("0") && !ep::parse_ephemeral_env("off"),
        "ARCHI_EPHEMERAL defaults to OFF and treats 0/off as disabled");
    chk(ep::parse_ephemeral_env("1") && ep::parse_ephemeral_env("true"),
        "ARCHI_EPHEMERAL recognizes 1/true");

    cli::Options o;
    bool have_tok = false, have_ls = false;
    const char* argv_ephem[] = {
        "architec-q4", "--serve",
        "--conversation-save", "data/conv", "--conversation-save-compress",
        "--expert-profile-save", "data/learned.bin",
        "--dump-routing", "route.bin", "--dump-logits", "logits.bin",
        "--ephemeral",
        "--dump-layers", "layers.bin", "--window-hashes", "wh.txt"
    };
    const auto pr = cli::parse_cli_args((int)(sizeof(argv_ephem) / sizeof(argv_ephem[0])), argv_ephem, o, have_tok, have_ls);
    chk(pr.status == archi_own::cli::ParseResult::Status::ok && o.ephemeral && ep::runtime_ephemeral_active(),
        "--ephemeral parses cleanly and latches runtime_ephemeral_active()");
    chk(o.conversation_save.empty() && o.conversation_save_checkpoints == 0 && !o.conversation_save_compress &&
        o.expert_profile_save.empty() && o.dump_routing.empty() && o.dump_logits.empty() &&
        o.dump_layers.empty() && o.window_hashes.empty(),
        "--ephemeral scrubs every disk save and diagnostic dump option to empty");

    cli::Options o2;
    const char* argv_no[] = {"architec-q4", "--ephemeral", "--no-ephemeral", "--conversation-save", "data/conv"};
    const auto pr2 = cli::parse_cli_args(5, argv_no, o2, have_tok, have_ls);
    chk(pr2.status == archi_own::cli::ParseResult::Status::ok && !o2.ephemeral && !ep::runtime_ephemeral_active() && o2.conversation_save == "data/conv",
        "--no-ephemeral restores normal persistence options");

    std::vector<int32_t> secret_toks = {101, 202, 303, 404};
    const int32_t* raw_ptr = secret_toks.data();
    ep::secure_zero_vector(secret_toks);
    chk(secret_toks.empty() && raw_ptr[0] == 0 && raw_ptr[1] == 0 && raw_ptr[2] == 0 && raw_ptr[3] == 0,
        "secure_zero_vector zeroes underlying volatile token buffer before clear()");
    std::string secret_str = "CONFIDENTIAL_PROMPT_PAYLOAD";
    ep::secure_zero_string(secret_str);
    chk(secret_str.empty(), "secure_zero_string wipes and empties string");
}

void test_quma1_dxgi_shared_cap_and_all_resident() {
    namespace u = archi_own::q4_uma;
    namespace ndp = archi_own::native_dense_plan_b70;
    constexpr uint64_t GiB = 1024ull << 20;
    constexpr uint64_t MiB = 1ull << 20;
    const uint64_t total_32g = 32276ull << 20;  // 31.52 GiB (Core Ultra 7 258V)

    // 1. Dynamic DXGI SharedSystemMemory resolution (24 GB cap vs 18 GB cap vs default 50% vs fallback vs env override)
    bool dxgi_used = false;
    const uint64_t dxgi_24g = 24533ull << 20;   // 23.958 GiB measured on 258V 24 GB override
    const uint64_t bud_24g  = 23765ull << 20;   // 23.208 GiB QVMI LOCAL.Budget
    const int64_t cap24 = u::resolve_uma_wddm_total_mib(total_32g, nullptr, dxgi_24g, bud_24g, &dxgi_used);
    chk(dxgi_used && cap24 == 23509, "24GB DXGI cap resolves to shared - 1024 MiB = 23509 MiB (22.96 GiB)");

    // Tighter QVMI budget caps below shared - 1024 MiB safely
    const int64_t cap24_bud = u::resolve_uma_wddm_total_mib(total_32g, nullptr, dxgi_24g, 22800ull << 20, &dxgi_used);
    chk(dxgi_used && cap24_bud == 22800, "tighter QVMI budget bounds WDDM ceiling safely");

    // 18 GB cap: 18432 - 1024 = 17408 MiB > legacy 17162 MiB
    const int64_t cap18 = u::resolve_uma_wddm_total_mib(total_32g, nullptr, 18432ull << 20, 17664ull << 20, &dxgi_used);
    chk(dxgi_used && cap18 == 17408, "18GB DXGI cap resolves to 17408 MiB");

    // Default 50% cap (15.76 GiB): keeps legacy 17162 MiB floor (no regression on default hosts)
    const int64_t cap50 = u::resolve_uma_wddm_total_mib(total_32g, nullptr, 16138ull << 20, 15370ull << 20, &dxgi_used);
    chk(!dxgi_used && cap50 == (int64_t) ((total_32g >> 20) / 2) + 1024,
        "default 50% DXGI cap preserves legacy total_phys/2 + 1024 MiB floor");

    // DXGI probe unavailable (0) -> legacy fallback
    const int64_t cap_fb = u::resolve_uma_wddm_total_mib(total_32g, nullptr, 0, 0, &dxgi_used);
    chk(!dxgi_used && cap_fb == (int64_t) ((total_32g >> 20) / 2) + 1024, "DXGI unavailable falls back cleanly");

    // Explicit ARCHI_UMA_WDDM_CAP_MIB always wins over DXGI
    chk(u::resolve_uma_wddm_total_mib(total_32g, "20480", dxgi_24g, bud_24g, &dxgi_used) == 20480 && !dxgi_used,
        "explicit ARCHI_UMA_WDDM_CAP_MIB overrides DXGI");
    chk(u::resolve_uma_wddm_total_mib(total_32g, "0", dxgi_24g, bud_24g, &dxgi_used) == 0 && !dxgi_used,
        "explicit ARCHI_UMA_WDDM_CAP_MIB=0 disables cap even with DXGI");

    // 2. All-resident reserve pre-check (4-Layer Safety): strict 2048 + 1024 = 3072 MiB required (tight tier removed!)
    const uint64_t all_exp_b = 16640ull * MiB;  // 10,240 UD-IQ4_XS experts = 16.25 GiB
    const uint64_t mtp_bind_b = 56ull * MiB;
    const uint64_t start_f = 19115ull * MiB;
    const uint64_t cur_f = 15281ull * MiB;      // fixed_gpu = 3834 MiB
    // Sufficient RAM: 16640 + 56 + 3072 = 19768 MiB -> 21425 MiB qualifies!
    const auto ar_ok = u::plan_uma_all_resident_reserves(
        all_exp_b, mtp_bind_b, start_f, cur_f, 21425ull * MiB, true,
        0, 22610ull * MiB, total_32g, 3072, 3072, 0, dxgi_24g, bud_24g, nullptr, nullptr, nullptr);
    chk(ar_ok.eligible && ar_ok.shared_cap_sufficient && ar_ok.ram_sufficient && ar_ok.missing_ram_mib == 0,
        "24GB DXGI + 20.9 GiB avail_phys (>= 16.25G + mtp + 3.0G) unlocks all-resident exec_res_");
    chk(ar_ok.eff_os_reserve_mib == 2048 && ar_ok.eff_graph_reserve_mib == 1024,
        "all-resident mode applies strict 2048 MiB OS + 1024 MiB graph reserves (3072 MiB total)");

    // 2b. Tight RAM (18,526 MiB < 19,768 MiB) MUST NOT unlock all-resident (tight tier removed!)
    const auto ar_no_tight = u::plan_uma_all_resident_reserves(
        all_exp_b, mtp_bind_b, start_f, cur_f, 18526ull * MiB, true,
        0, 22610ull * MiB, total_32g, 3072, 3072, 0, dxgi_24g, bud_24g, nullptr, nullptr, nullptr);
    chk(!ar_no_tight.eligible && ar_no_tight.shared_cap_sufficient && !ar_no_tight.ram_sufficient &&
            ar_no_tight.missing_ram_mib == (19768 - 18526),
        "tight tier removed: 18,526 MiB falls back safely to partial residency");
    chk(ar_no_tight.eff_os_reserve_mib == 3072 && ar_no_tight.eff_graph_reserve_mib == 3072,
        "partial fallback keeps 3072 MiB OS + 3072 MiB segmented graph(W=4) reserves");

    // 2c. Layer 1: partial-resident fallback MUST NOT use 24GB DXGI cap -> caps at legacy total_phys/2 + 1024 MiB
    const auto bud_partial = u::plan_uma_cache_budget(
        start_f, cur_f, 18526ull * MiB, true, 0, 512 * MiB,
        ar_no_tight.eff_os_reserve_mib, ar_no_tight.eff_graph_reserve_mib,
        true, 22610ull * MiB, total_32g, nullptr, 0, dxgi_24g, bud_24g,
        /*allow_dxgi_extended_cap=*/false);
    chk(!bud_partial.dxgi_cap_used && bud_partial.wddm_total_mib == (int64_t) ((total_32g >> 20) / 2) + 1024,
        "partial fallback caps at legacy total_phys/2 + 1024 MiB instead of 24GB DXGI cap");
    chk(u::estimate_uma_graph_reserve_mib(4, nullptr) == 3072,
        "partial-resident segmented graph_reserve(W=4) is raised to 3072 MiB");

    const auto bud_ok = u::plan_uma_cache_budget(
        start_f, cur_f, 21425ull * MiB, true, 0, 512 * MiB,
        ar_ok.eff_os_reserve_mib, ar_ok.eff_graph_reserve_mib,
        true, 22610ull * MiB, total_32g, nullptr, 0, dxgi_24g, bud_24g,
        /*allow_dxgi_extended_cap=*/true);
    chk(bud_ok.dxgi_cap_used && bud_ok.phys_cache_cap_bytes >= all_exp_b + mtp_bind_b,
        "plan_uma_cache_budget with 24GB DXGI (all-resident eligible) grants >= 16.25 GiB + draft head");

    // 3. 24 GB cap but tight free RAM (15.0 GiB): safely falls back to partial residency & reports exact missing RAM
    const auto ar_low_ram = u::plan_uma_all_resident_reserves(
        all_exp_b, mtp_bind_b, start_f, cur_f, 15 * GiB, true,
        0, 22610ull * MiB, total_32g, 3072, 3072, 0, dxgi_24g, bud_24g, nullptr, nullptr, nullptr);
    chk(!ar_low_ram.eligible && ar_low_ram.shared_cap_sufficient && !ar_low_ram.ram_sufficient &&
            ar_low_ram.missing_ram_mib > 4000,
        "low avail_phys falls back safely to partial residency and reports remaining RAM needed");
    chk(ar_low_ram.eff_os_reserve_mib == 3072 && ar_low_ram.eff_graph_reserve_mib == 3072,
        "partial fallback keeps conservative 3072 + 3072 MiB reserves");

    // 3b. Layer 3 runtime physical RAM guards: startup < 3.0 GiB, capture < 2.0 GiB, decode < 1.5 GiB / < 768 MiB
    chk(!u::uma_startup_ram_ok(2900 * MiB, true) && u::uma_startup_ram_ok(3072 * MiB, true),
        "Layer 3A: startup hard stop triggers below 3.0 GiB");
    chk(!u::uma_graph_capture_ram_ok(2000 * MiB, true) && u::uma_graph_capture_ram_ok(2048 * MiB, true),
        "Layer 3B: pre-capture guard triggers below 2.0 GiB");
    chk(u::evaluate_uma_ram_pressure(2048 * MiB, true) == u::UmaRamPressure::Ok,
        "Layer 3C: >= 1.5 GiB -> Ok");
    chk(u::evaluate_uma_ram_pressure(1200 * MiB, true) == u::UmaRamPressure::DropL2,
        "Layer 3C: < 1.5 GiB and >= 768 MiB -> DropL2");
    chk(u::evaluate_uma_ram_pressure(700 * MiB, true) == u::UmaRamPressure::AbortRequest,
        "Layer 3C: < 768 MiB -> AbortRequest");

    // 3c. Verify window_fits_check integration with UmaGraphCaptureGuardFn
    {
        namespace ve = archi_own::verify_ext_b70;
        const auto saved_guard = ve::get_uma_graph_capture_guard();
        ve::set_uma_graph_capture_guard([]() -> bool { return false; });
        // Uncaptured T=4 must return false even when graph_bytes_max == 0; already-captured T=2 and T=1 stay true!
        chk(!ve::window_fits_check(4, 4, 0, [](int t) { return t == 2; }, [](size_t*, size_t*) { return true; }),
            "window_fits_check blocks uncaptured T=4 when UMA avail_phys < 2.0 GiB");
        chk(ve::window_fits_check(2, 4, 0, [](int t) { return t == 2; }, [](size_t*, size_t*) { return true; }),
            "window_fits_check still permits already-captured T=2 under UMA guard");
        chk(ve::window_fits_check(1, 4, 0, [](int) { return false; }, [](size_t*, size_t*) { return true; }),
            "window_fits_check always permits T=1 fallback");
        ve::set_uma_graph_capture_guard(saved_guard);
    }

    // 4. 18 GB cap -> shared_cap_sufficient == false, partial fallback
    const auto ar_18g = u::plan_uma_all_resident_reserves(
        all_exp_b, mtp_bind_b, start_f, cur_f, 21425ull * MiB, true,
        0, 22610ull * MiB, total_32g, 3072, 1152, 0, 18432ull * MiB, 17664ull * MiB, nullptr, nullptr, nullptr);
    chk(!ar_18g.eligible && !ar_18g.shared_cap_sufficient && ar_18g.missing_wddm_mib > 0,
        "18GB shared cap stays in partial residency safely");

    // 5. Explicit reserve env var respected even when all-resident eligible
    const auto ar_env = u::plan_uma_all_resident_reserves(
        all_exp_b, mtp_bind_b, start_f, cur_f, 22000ull * MiB, true,
        0, 22610ull * MiB, total_32g, 2048, 1152, 0, dxgi_24g, bud_24g, "2048", nullptr, nullptr);
    chk(ar_env.env_overridden && ar_env.eff_os_reserve_mib == 2048,
        "explicit ARCHI_UMA_RESERVE_MIB takes priority over automatic all-resident reserve");

    // 6. Residency-aware hot-swap auto-disables on all-resident unless explicitly forced
    chk(!u::uma_l1_hotswap_enabled_for_residency(true, /*all_resident=*/true, nullptr, nullptr, nullptr, nullptr),
        "all-resident UMA auto-disables L1 hot-swap when ARCHI_UMA_L1_HOTSWAP is unset");
    chk(u::uma_l1_hotswap_enabled_for_residency(true, /*all_resident=*/true, "1", nullptr, nullptr, nullptr),
        "explicit ARCHI_UMA_L1_HOTSWAP=1 overrides all-resident auto-disable");
    chk(u::uma_l1_hotswap_enabled_for_residency(true, /*all_resident=*/false, nullptr, nullptr, nullptr, nullptr),
        "partial-resident UMA keeps L1 hot-swap ON by default");

    // 7. UMA auto HC_Q8 toggle & live Windows DXGI probe sanity
    const bool prev_hc = ndp::uma_auto_hc_q8();
    ndp::set_uma_auto_hc_q8(true);
    chk(ndp::uma_auto_hc_q8(), "set_uma_auto_hc_q8(true) enables UMA HC_Q8 auto-free");
    ndp::set_uma_auto_hc_q8(prev_hc);

#ifdef _WIN32
    const auto live_dxgi = u::query_uma_dxgi_shared_cap();
    chk(live_dxgi.valid && live_dxgi.shared_system_bytes > 0,
        "dynamic LoadLibraryW(dxgi.dll) query_uma_dxgi_shared_cap() succeeds with zero static import");
#endif
}

}  // namespace

int main() {
    test_dgpu_invariance_and_kill_switch();
    test_igpu_uma_preset_and_cli_override();
    test_uma_budget_clamping();
    test_direct_io_loader_and_cold_reader();
    test_draft_vocab_validation_and_resolution();
    test_wddm_residency_cap();
    test_w7_3_l1_hotswap_policy();
    test_w7_4_ephemeral_confidential_mode();
    test_quma1_dxgi_shared_cap_and_all_resident();
    std::printf("archi_q4_uma_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
