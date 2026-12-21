// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_eviction_guard_test.cpp - Phase E1-B / E2-B: the eviction guard (pure MIT, no SYCL, no GPU).
// Fake clock + fake memory drive evaluate_once() step by step; tests 8-9 run the real threads / a real child process.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "memory/host_arena_pager.hpp"
#include "runtime/eviction_guard_b70.hpp"

#if defined(_WIN32)
#  include <windows.h>
#endif

using namespace archi_own::eviction_guard_b70;

static int g_fail = 0;
#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) { std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); ++g_fail; }     \
    } while (0)

constexpr uint64_t MiB = 1ULL << 20, GiB = 1ULL << 30;

struct Fake {
    std::atomic<uint64_t> now{100000}, ws{4 * GiB}, avail{16 * GiB}, pagefile{32 * GiB}, pin{0}, beats{0};
    std::atomic<int> terminated{0};
    std::atomic<uint32_t> term_code{0};
    std::atomic<int> yields{0};
    std::atomic<int> trims{0};
    uint64_t yield_ret = 0;      // bytes the fake stage-1 reports
    uint64_t yield_avail_gain = 0;  // how much free RAM the fake yield returns to the OS
    uint64_t trim_ws_drop = 0;      // clean mapped WS bytes returned to standby by fake trim_working_set
    uint64_t trim_avail_gain = 0;   // avail_phys gained from fake trim_working_set
    bool trim_ok = true;
    std::atomic<uint64_t> terminate_ms{0};
    std::atomic<int> touches{0};
    int touch_block_ms = 0;
};

static GuardOsOps make_ops(Fake& f, bool with_yield = false) {
    GuardOsOps o;
    o.ctx = &f;
    o.now_ms = [](void* c) { return static_cast<Fake*>(c)->now.load(); };
    o.sample_mem = [](void* c) {
        auto* f = static_cast<Fake*>(c);
        MemSnapshot m;
        m.proc_ws = f->ws.load(); m.avail_phys = f->avail.load(); m.avail_pagefile = f->pagefile.load(); m.ok = true;
        return m;
    };
    o.terminate = [](void* c, uint32_t code) {
        auto* f = static_cast<Fake*>(c);
        f->term_code.store(code);
        f->terminate_ms.store((uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch()).count());
        f->terminated.fetch_add(1);
    };
    o.intentional_pin_bytes = [](void* c) { return static_cast<Fake*>(c)->pin.load(); };
    o.progress_beats = [](void* c) { return static_cast<Fake*>(c)->beats.load(); };
    o.trim_working_set = [](void* c) -> bool {
        auto* f = static_cast<Fake*>(c);
        f->trims.fetch_add(1);
        if (!f->trim_ok) return false;
        const uint64_t cur_ws = f->ws.load();
        const uint64_t drop = std::min(cur_ws, f->trim_ws_drop);
        f->ws.store(cur_ws - drop);
        f->avail.fetch_add(f->trim_avail_gain);
        return true;
    };
    if (with_yield) {
        o.stage1_yield = [](void* c, uint64_t) -> uint64_t {
            auto* f = static_cast<Fake*>(c);
            f->yields.fetch_add(1);
            f->avail.fetch_add(f->yield_avail_gain);
            return f->yield_ret;
        };
    }
    return o;
}

static void test1_console() {
    std::puts("[1] console quick edit bits");
    CHECK(compute_cleared_console_mode(0x0040u) == 0x0080u);
    CHECK(compute_cleared_console_mode(0x0040u | 0x0001u | 0x0004u) == (0x0001u | 0x0004u | 0x0080u));
    CHECK(compute_cleared_console_mode(0u) == 0x0080u);
    const bool r = disable_console_quick_edit();   // no console under CTest: false; with a console: true.  Never crashes.
    CHECK(r == true || r == false);
}

static void test2_unarmed() {
    std::puts("[2] unarmed: no trigger while loading");
    Fake f;
    EvictionGuard g(EvictionGuardConfig{}, make_ops(f, true));
    f.now += 60000; f.ws += 3 * GiB; f.avail.store(256 * MiB);
    for (int i = 0; i < 10; ++i) CHECK(g.evaluate_once() == TriggerReason::None);
    CHECK(f.terminated.load() == 0);
}

static void test3_deadman() {
    std::puts("[3] 1-A dead-man at 55 s, working set unchanged");
    Fake f;
    EvictionGuard g(EvictionGuardConfig{}, make_ops(f));
    g.arm(false);
    f.now += 54900;
    CHECK(g.evaluate_once() == TriggerReason::None);
    f.now += 100;   // 55000 exactly
    CHECK(g.evaluate_once() == TriggerReason::DeadmanTimeout);
    // activity resets it
    Fake f2;
    EvictionGuard g2(EvictionGuardConfig{}, make_ops(f2));
    g2.arm(false);
    f2.now += 50000; g2.mark_gpu_activity(); f2.now += 50000;
    CHECK(g2.evaluate_once() == TriggerReason::None);
    // progress beats during a request keep it alive
    Fake f3;
    EvictionGuard g3(EvictionGuardConfig{}, make_ops(f3));
    g3.arm(false);
    g3.mark_request_begin();
    for (int i = 0; i < 20; ++i) { f3.now += 10000; f3.beats += 1; CHECK(g3.evaluate_once() == TriggerReason::None); }
    f3.now += 56000;   // no beats any more
    CHECK(g3.evaluate_once() == TriggerReason::DeadmanTimeout);
    // deadman 0 disables 1-A
    EvictionGuardConfig c; c.deadman_ms = 0;
    Fake f4;
    EvictionGuard g4(c, make_ops(f4));
    g4.arm(false);
    f4.now += 1000000;
    CHECK(g4.evaluate_once() == TriggerReason::None);
}

static void test4_ws_spike() {
    std::puts("[4] 1-B early eviction (< 55 s)");
    {
        Fake f;
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f));
        g.arm(false);
        f.now += 10000;
        f.ws += 1536 * MiB; f.avail.store(16 * GiB - 512 * MiB);
        CHECK(g.evaluate_once() == TriggerReason::None);                       // 1st sample: streak 1
        CHECK(g.evaluate_once() == TriggerReason::EarlyEvictionWsSpike);       // 2nd sample (200 ms)
    }
    {
        Fake f;
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f));
        g.arm(false);
        f.now += 10000;
        f.ws += 2 * GiB; f.avail.store(16 * GiB - 512 * MiB);
        CHECK(g.evaluate_once() == TriggerReason::EarlyEvictionWsSpike);       // instant
    }
    {
        Fake f;   // the working set grows but the free RAM does not fall: not an eviction
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f));
        g.arm(false);
        f.now += 10000; f.ws += 3 * GiB;
        for (int i = 0; i < 10; ++i) CHECK(g.evaluate_once() == TriggerReason::None);
    }
    {
        Fake f;   // a one-sample blip resets the streak
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f));
        g.arm(false);
        f.now += 10000;
        f.ws += 1536 * MiB; f.avail.store(16 * GiB - 512 * MiB);
        CHECK(g.evaluate_once() == TriggerReason::None);
        f.ws -= 1536 * MiB; f.avail.store(16 * GiB);
        CHECK(g.evaluate_once() == TriggerReason::None);
        CHECK(g.ws_spike_streak() == 0);
    }
}

static void test5_no_false_positive() {
    std::puts("[5] G-EVICT-2: an outside agent eats 6 GiB; our working set is unchanged");
    Fake f;
    f.avail.store(8 * GiB);
    f.yield_ret = 4 * GiB; f.yield_avail_gain = 2 * GiB;
    EvictionGuard g(EvictionGuardConfig{}, make_ops(f, true));
    g.arm(false);
    f.now += 3000;
    f.avail.store(2 * GiB);   // -6 GiB
    CHECK(g.evaluate_once() == TriggerReason::None);
    CHECK(g.stage1_yield_count() == 1);
    CHECK(g.stage1_freed_bytes() == 4 * GiB);
    CHECK(g.ws_spike_streak() == 0);
    CHECK(g.ref_avail_phys() == 4 * GiB);   // re-based after the yield
    for (int i = 0; i < 30; ++i) { f.now += 100; g.mark_gpu_activity(); CHECK(g.evaluate_once() == TriggerReason::None); }
    CHECK(f.terminated.load() == 0);
}

static void test6_lifecycle() {
    std::puts("[6] lifecycle sync: host alloc and background pin do not trip 1-B");
    {
        Fake f;
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f));
        g.arm(false);
        f.now += 5000;
        {
            EvictionGuard::ScopedHostAlloc sc(g);
            f.ws += 2560 * MiB; f.avail.fetch_sub(2560 * MiB);
            for (int i = 0; i < 5; ++i) CHECK(g.evaluate_once() == TriggerReason::None);
            CHECK(g.ws_spike_streak() == 0);
        }
        CHECK(g.expected_proc_ws() == f.ws.load());   // synced on exit
        CHECK(g.ref_avail_phys() == f.avail.load());
        for (int i = 0; i < 5; ++i) CHECK(g.evaluate_once() == TriggerReason::None);
    }
    {
        Fake f;
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f));
        g.arm(false);
        f.now += 5000;
        f.pin += 2560 * MiB; f.ws += 2560 * MiB; f.avail.fetch_sub(2560 * MiB);   // background pin grows
        for (int i = 0; i < 5; ++i) CHECK(g.evaluate_once() == TriggerReason::None);
        g.mark_request_begin(); g.mark_request_end();   // sync
        CHECK(g.expected_proc_ws() == f.ws.load());
        f.pin.store(0); f.ws -= 2560 * MiB; f.avail.fetch_add(2560 * MiB);   // pins released
        for (int i = 0; i < 5; ++i) { f.now += 100; g.mark_gpu_activity(); CHECK(g.evaluate_once() == TriggerReason::None); }
        g.mark_request_begin(); g.mark_request_end();   // the request boundary re-bases the (lower) normal
        // an eviction on top of that is still seen
        f.ws += 2 * GiB; f.avail.fetch_sub(1 * GiB);
        CHECK(g.evaluate_once() == TriggerReason::EarlyEvictionWsSpike);
    }
}

static void test7_commit() {
    std::puts("[7] 2: system commit exhausted (300 ms)");
    {
        Fake f;   // stage 1 has nothing left to give
        f.yield_ret = 0;
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f, true));
        g.arm(false);
        f.avail.store(600 * MiB);
        CHECK(g.evaluate_once() == TriggerReason::None);
        f.now += 100; CHECK(g.evaluate_once() == TriggerReason::None);
        f.now += 100; CHECK(g.evaluate_once() == TriggerReason::SystemCommitExhausted);
    }
    {
        Fake f;
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f));
        g.arm(false);
        f.pagefile.store(3 * GiB);
        CHECK(g.evaluate_once() == TriggerReason::None);
        f.now += 100; CHECK(g.evaluate_once() == TriggerReason::None);
        f.now += 100; CHECK(g.evaluate_once() == TriggerReason::SystemCommitExhausted);
    }
    {
        Fake f;   // recovery resets the streak
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f));
        g.arm(false);
        f.pagefile.store(3 * GiB);
        CHECK(g.evaluate_once() == TriggerReason::None);
        CHECK(g.evaluate_once() == TriggerReason::None);
        f.pagefile.store(32 * GiB);
        CHECK(g.evaluate_once() == TriggerReason::None);
        CHECK(g.commit_streak() == 0);
        f.pagefile.store(3 * GiB);
        CHECK(g.evaluate_once() == TriggerReason::None);
        CHECK(g.evaluate_once() == TriggerReason::None);
    }
}

static uint64_t steady_ms() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void test8_touch_independence() {
    std::puts("[8] a blocked GPU touch does not delay the breaker");
    Fake f;
    EvictionGuardConfig c;
    c.deadman_ms = 250; c.touch_interval_ms = 50; c.touch_retry_ms = 50;
    GuardOsOps o = make_ops(f);
    o.now_ms = [](void*) { return steady_ms(); };   // the real clock; memory stays fake and healthy
    o.gpu_touch = [](void* ctx) {
        auto* ff = static_cast<Fake*>(ctx);
        ff->touches.fetch_add(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));   // the driver is evicting
        return true;
    };
    EvictionGuard g(c, o);
    const uint64_t t0 = steady_ms();
    g.arm();
    while (f.terminated.load() == 0 && steady_ms() - t0 < 1400) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const uint64_t dt = f.terminated.load() ? f.terminate_ms.load() - t0 : 99999;
    std::printf("  terminate after %llu ms (touch blocked 1500 ms)\n", (unsigned long long) dt);
    CHECK(f.terminated.load() == 1);
    CHECK(f.touches.load() >= 1);
    CHECK(dt < 500);
    CHECK(f.term_code.load() == 0xE000004Du);
    CHECK(g.fired_reason() == TriggerReason::DeadmanTimeout);
    g.disarm_and_stop();
}

#if defined(_WIN32)
static int child_deadman(const char* out_path) {
    EvictionGuardConfig c;
    c.deadman_ms = 250;
    GuardOsOps o;   // real now_ms and real TerminateProcess; healthy fake memory so the box's real load cannot interfere
    o.sample_mem = [](void*) { MemSnapshot m; m.proc_ws = 1 * GiB; m.avail_phys = 16 * GiB; m.avail_pagefile = 32 * GiB; m.ok = true; return m; };
    const uint64_t armed_at = (uint64_t) GetTickCount64();
    {
        std::ofstream out(out_path, std::ios::trunc);
        out << armed_at << "\n";
        out.flush();
    }
    EvictionGuard g(c, o);
    g.arm();
    Sleep(10000);   // never reached: the breaker kills this process
    return 0;
}

static void test9_real_terminate() {
    std::puts("[9] G-EVICT-3: a real child is reclaimed by TerminateProcess");
    char exe[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    const std::string tmp = (std::filesystem::temp_directory_path() / "archi_evict_child_tick.txt").string();
    std::remove(tmp.c_str());
    std::string cmd = std::string("\"") + exe + "\" --child-deadman \"" + tmp + "\"";
    STARTUPINFOA si{}; si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    std::vector<char> buf(cmd.begin(), cmd.end()); buf.push_back(0);
    if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        std::puts("  FAIL CreateProcess"); ++g_fail; return;
    }
    const DWORD w = WaitForSingleObject(pi.hProcess, 15000);
    const uint64_t seen = (uint64_t) GetTickCount64();
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    CHECK(w == WAIT_OBJECT_0);
    CHECK(code == 0xE000004Du);
    uint64_t armed_at = 0;
    { std::ifstream in(tmp); in >> armed_at; }
    std::remove(tmp.c_str());
    CHECK(armed_at != 0);
    const uint64_t dt = (armed_at != 0 && seen >= armed_at) ? seen - armed_at : 0;
    std::printf("  exit code 0x%08lX, armed -> reclaimed %llu ms (deadman 250 ms + poll 100 ms)\n", (unsigned long) code,
                (unsigned long long) dt);
    CHECK(dt >= 240);
    CHECK(dt <= 250 + 100 + 50 + 200);   // poll jitter + reclaim + scheduling slack on a loaded box
}
#else
static void test9_real_terminate() { std::puts("[9] skipped (not Windows)"); }
#endif

static void test10_pager_yield() {
    std::puts("[10] HostArenaPager::yield_cold_locked_bytes");
    using archi_own::HostArenaPager;
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "archi_evict_guard_arena.bin";
    const uint64_t size = 16 * MiB;
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        std::vector<char> z(1 << 20, 0);
        for (int i = 0; i < 16; ++i) out.write(z.data(), (std::streamsize) z.size());
    }
    {
        HostArenaPager p;
        std::string err;
        CHECK(p.open(path.string(), size, 0, err));
        CHECK(p.total_locked_bytes() == 0);
        CHECK(p.yield_cold_locked_bytes(1 * MiB) == 0);   // nothing locked
        const std::vector<HostArenaPager::Range> ranges{{0, MiB}, {4 * MiB, MiB}, {8 * MiB, MiB}, {12 * MiB, MiB}};
        archi_own::PinStats st;
        CHECK(p.apply_pin_budget(ranges, size, 0, false, st));
        if (st.locked_bytes == 0) {
            std::puts("  note: the OS refused every lock here; yield arithmetic not exercised");
        } else {
            const uint64_t n = st.ranges_locked;
            CHECK(st.locked_bytes == n * MiB);
            CHECK(p.total_locked_bytes() == st.locked_bytes);
            CHECK(p.yield_cold_locked_bytes(0) == 0);
            CHECK(p.yield_cold_locked_bytes(1) == 1 * MiB);    // one lock from the cold end
            CHECK(p.total_locked_bytes() == (n - 1) * MiB);
            if (n >= 3) {
                CHECK(p.yield_cold_locked_bytes(2 * MiB) == 2 * MiB);
                CHECK(p.total_locked_bytes() == (n - 3) * MiB);
            }
            const uint64_t left = p.total_locked_bytes();
            CHECK(p.yield_cold_locked_bytes(1ULL << 40) == left);   // more than there is: all of the rest
            CHECK(p.total_locked_bytes() == 0);
            CHECK(p.yield_cold_locked_bytes(1 * MiB) == 0);
            // a second pin after a yield works and unlock_all resets the counter
            archi_own::PinStats st2;
            CHECK(p.apply_pin_budget(ranges, size, 0, false, st2));
            CHECK(p.total_locked_bytes() == st2.locked_bytes);
            p.unlock_all();
            CHECK(p.total_locked_bytes() == 0);
        }
        p.close();
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test11_busy_ws_growth_and_active_guards() {
    std::puts("[11] P1: busy MapViewOfFile/ParkStage ws growth does not trip 1-B; Stage 1 / 2 / 1-A remain active");
    {
        // Unpinned page-in (+3 GiB ws, -3 GiB avail) during a busy request must NOT trip 1-B,
        // while Stage 1 yield and condition 2 still fire during the same busy request.
        Fake f;
        f.avail.store(10 * GiB);
        f.yield_ret = 4 * GiB;
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f, true));
        g.arm(false);
        g.mark_request_begin();
        CHECK(g.is_busy_now());
        f.now += 1000;
        f.ws += 3 * GiB;
        f.avail.fetch_sub(3 * GiB);
        for (int i = 0; i < 5; ++i) {
            f.now += 100;
            f.beats.fetch_add(1);
            CHECK(g.evaluate_once() == TriggerReason::None);
        }
        CHECK(g.ws_spike_streak() == 0);

        // Stage 1 soft yield still fires while busy if avail_phys drops below 2.5 GiB
        f.now += 3000;
        f.avail.store(2000 * MiB);
        CHECK(g.evaluate_once() == TriggerReason::None);
        CHECK(g.stage1_yield_count() == 1);
        CHECK(g.stage1_freed_bytes() == 4 * GiB);

        // Condition 2 still fires while busy if Stage 1 has nothing left and avail < 768 MiB for 300 ms
        f.yield_ret = 0;
        f.now += 3000;
        f.avail.store(600 * MiB);
        CHECK(g.evaluate_once() == TriggerReason::None);
        f.now += 100; CHECK(g.evaluate_once() == TriggerReason::None);
        f.now += 100; CHECK(g.evaluate_once() == TriggerReason::SystemCommitExhausted);

        // Recover memory, end request -> re-bases to the +3 GiB working set; subsequent idle +2 GiB eviction trips 1-B
        f.avail.store(7 * GiB);
        g.mark_request_end();
        CHECK(!g.is_busy_now());
        CHECK(g.expected_proc_ws() == f.ws.load());
        f.now += 100;
        CHECK(g.evaluate_once() == TriggerReason::None);
        f.ws += 2 * GiB;
        f.avail.fetch_sub(1 * GiB);
        CHECK(g.evaluate_once() == TriggerReason::EarlyEvictionWsSpike);
    }
    {
        // Condition 1-A (55.0 s dead-man) still fires during a busy request if progress_beats stops advancing
        Fake f;
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f));
        g.arm(false);
        g.mark_request_begin();
        f.now += 30000;
        f.beats.fetch_add(1);   // GPU made progress at 30 s
        CHECK(g.evaluate_once() == TriggerReason::None);
        f.now += 54900;         // 54.9 s without beats
        CHECK(g.evaluate_once() == TriggerReason::None);
        f.now += 100;           // 55.0 s without beats -> DeadmanTimeout
        CHECK(g.evaluate_once() == TriggerReason::DeadmanTimeout);
    }
}

static void test12_batch_and_aux_gpu_sync() {
    std::puts("[12] P2: --batch inter-window busy hold, re-base on finish, and zero touch during batch/aux GPU ops");
    {
        // Deterministic state machine check: BGEN admit -> BusyScope -> exit -> batch decode (+2.5 GiB ws) -> finish
        Fake f;
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f));
        g.arm(false);
        g.notify_batch_work_state(true);   // loop_ops.admit
        CHECK(g.batch_active());
        CHECK(g.is_busy_now());
        g.mark_request_begin();            // BGEN BusyScope enter
        g.mark_request_end();              // BGEN BusyScope leave -> batch_active must stay true (no idle gap)
        CHECK(g.batch_active());
        CHECK(g.is_busy_now());
        f.now += 5000;
        f.ws += 2560 * MiB;
        f.avail.fetch_sub(2560 * MiB);
        for (int i = 0; i < 5; ++i) {
            f.now += 100;
            g.mark_gpu_activity();
            CHECK(g.evaluate_once() == TriggerReason::None);
        }
        CHECK(g.ws_spike_streak() == 0);
        // All batch slots finish -> re-bases expected_proc_ws and clears batch_active
        g.notify_batch_work_state(false);
        CHECK(!g.batch_active());
        CHECK(!g.is_busy_now());
        CHECK(g.expected_proc_ws() == f.ws.load());
        // Idle eviction right after batch finish is caught immediately
        f.ws += 2 * GiB;
        f.avail.fetch_sub(1 * GiB);
        CHECK(g.evaluate_once() == TriggerReason::EarlyEvictionWsSpike);
    }
    {
        // Real touch thread must emit 0 gpu_touch calls while batch_active or ScopedAuxGpuOp is held,
        // and resume touching once idle.
        Fake f;
        EvictionGuardConfig c;
        c.touch_interval_ms = 60;
        c.touch_retry_ms = 60;
        c.deadman_ms = 0;   // keep alive while testing touch suppression
        GuardOsOps o = make_ops(f);
        o.now_ms = [](void*) { return steady_ms(); };
        o.gpu_touch = [](void* ctx) {
            static_cast<Fake*>(ctx)->touches.fetch_add(1);
            return true;
        };
        EvictionGuard g(c, o);
        g.notify_batch_work_state(true);
        g.arm(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(220));
        CHECK(f.touches.load() == 0);   // suppressed while batch_active

        {
            EvictionGuard::ScopedAuxGpuOp aux(g);
            g.notify_batch_work_state(false);   // batch ended, aux still holds busy
            CHECK(g.aux_gpu_inflight() == 1);
            CHECK(g.is_busy_now());
            std::this_thread::sleep_for(std::chrono::milliseconds(220));
            CHECK(f.touches.load() == 0);   // still suppressed during ScopedAuxGpuOp
        }
        CHECK(g.aux_gpu_inflight() == 0);
        CHECK(!g.is_busy_now());
        // Once truly idle, autonomous touch fires
        const uint64_t t0 = steady_ms();
        while (f.touches.load() == 0 && steady_ms() - t0 < 600) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(f.touches.load() >= 1);
        g.disarm_and_stop();
    }
}

static void test13_stage1_ws_trim_recovery() {
    std::puts("[13] Stage 1 WS trim reclaims clean mapped pages even with 0 locked pins");
    Fake f;
    f.ws.store(47 * GiB);
    f.avail.store(1500 * MiB);   // below 2.5 GiB soft threshold (long prefill MapViewOfFile expansion)
    f.pagefile.store(31 * GiB);  // commit healthy
    f.yield_ret = 0;             // no locked pins left to yield
    f.trim_ws_drop = 30 * GiB;
    f.trim_avail_gain = 30 * GiB;
    EvictionGuard g(EvictionGuardConfig{}, make_ops(f, true));
    g.arm(false);
    g.mark_request_begin();
    f.now += 1000;
    CHECK(g.evaluate_once() == TriggerReason::None);
    CHECK(f.trims.load() == 1);
    CHECK(g.stage1_ws_trim_count() == 1);
    CHECK(g.commit_streak() == 0);
    CHECK(f.ws.load() == 17 * GiB);
    CHECK(g.expected_proc_ws() == 17 * GiB);
    CHECK(f.avail.load() >= 31 * GiB);
    CHECK(f.terminated.load() == 0);
}

static void test14_hard_bypass_emergency_trim_and_true_oom() {
    std::puts("[14] Hard-threshold emergency WS trim prevents clean-map false positive while keeping true OOM kill");
    {
        // Clean mapped WS spikes below 768 MiB during Stage-1 cooldown -> emergency trim at 3rd sample recovers it
        Fake f;
        f.ws.store(48 * GiB);
        f.avail.store(3 * GiB);
        f.pagefile.store(31 * GiB);
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f, true));
        g.arm(false);
        // Trigger initial Stage 1 (starts 2000 ms cooldown) without dropping WS yet
        f.now += 100;
        f.avail.store(2000 * MiB);
        CHECK(g.evaluate_once() == TriggerReason::None);
        CHECK(f.trims.load() == 1);
        // 500 ms later (still inside 2000 ms Stage-1 cooldown!), rapid prefill pushes avail_phys to 600 MiB
        f.now += 500;
        f.avail.store(600 * MiB);
        f.trim_ws_drop = 25 * GiB;
        f.trim_avail_gain = 25 * GiB;
        CHECK(g.evaluate_once() == TriggerReason::None);   // streak 1
        f.now += 100;
        CHECK(g.evaluate_once() == TriggerReason::None);   // streak 2
        f.now += 100;
        // streak 3 -> bypasses cooldown ONCE, trims clean WS, recovers > 768 MiB -> stays alive!
        CHECK(g.evaluate_once() == TriggerReason::None);
        CHECK(f.trims.load() == 2);
        CHECK(g.stage1_ws_trim_count() == 2);
        CHECK(g.commit_streak() == 0);
        CHECK(f.ws.load() == 23 * GiB);
        CHECK(f.avail.load() >= 25 * GiB);
    }
    {
        // True OOM (dirty / driver eviction): emergency trim reclaims 0 bytes -> kills on 3rd sample immediately
        Fake f;
        f.ws.store(48 * GiB);
        f.avail.store(600 * MiB);
        f.pagefile.store(31 * GiB);
        f.trim_ws_drop = 0;
        f.trim_avail_gain = 0;
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f, true));
        g.arm(false);
        f.now += 100;
        CHECK(g.evaluate_once() == TriggerReason::None);   // Stage-1 trim fails to recover -> streak 1
        f.now += 100;
        CHECK(g.evaluate_once() == TriggerReason::None);   // streak 2
        f.now += 100;
        CHECK(g.evaluate_once() == TriggerReason::SystemCommitExhausted);   // emergency trim fails -> kill!
    }
    {
        // True pagefile exhaustion (< 4 GiB): never bypassed by WS trim, kills cleanly on 3rd sample
        Fake f;
        f.avail.store(10 * GiB);
        f.pagefile.store(2 * GiB);
        f.trim_avail_gain = 20 * GiB;
        EvictionGuard g(EvictionGuardConfig{}, make_ops(f, true));
        g.arm(false);
        CHECK(g.evaluate_once() == TriggerReason::None);
        f.now += 100; CHECK(g.evaluate_once() == TriggerReason::None);
        f.now += 100; CHECK(g.evaluate_once() == TriggerReason::SystemCommitExhausted);
        CHECK(f.trims.load() == 0);
    }
}

static void test15_trigger_diag_format() {
    std::puts("[15] Lock-free diagnostic line formatting");
    char buf[256] = {};
    const size_t n = format_trigger_diag(buf, sizeof buf, TriggerReason::SystemCommitExhausted, 0xE000004Du,
                                         47966ULL * MiB, 612ULL * MiB, 31060ULL * MiB, 3, 2, true);
    CHECK(n > 0 && n < sizeof buf);
    const std::string s(buf, n);
    CHECK(s.find("reason=SystemCommitExhausted") != std::string::npos);
    CHECK(s.find("code=0xE000004D") != std::string::npos);
    CHECK(s.find("proc_ws_mib=47966") != std::string::npos);
    CHECK(s.find("avail_phys_mib=612") != std::string::npos);
    CHECK(s.find("avail_pf_mib=31060") != std::string::npos);
    CHECK(s.find("stage1_yields=3") != std::string::npos);
    CHECK(s.find("ws_trims=2") != std::string::npos);
    CHECK(s.find("busy=1\n") != std::string::npos);
}

int main(int argc, char** argv) {
#if defined(_WIN32)
    if (argc >= 3 && std::strcmp(argv[1], "--child-deadman") == 0) return child_deadman(argv[2]);
#else
    (void) argc; (void) argv;
#endif
    test1_console();
    test2_unarmed();
    test3_deadman();
    test4_ws_spike();
    test5_no_false_positive();
    test6_lifecycle();
    test7_commit();
    test8_touch_independence();
    test9_real_terminate();
    test10_pager_yield();
    test11_busy_ws_growth_and_active_guards();
    test12_batch_and_aux_gpu_sync();
    test13_stage1_ws_trim_recovery();
    test14_hard_bypass_emergency_trim_and_true_oom();
    test15_trigger_diag_format();
    if (g_fail != 0) { std::printf("archi_eviction_guard_test: %d FAILED\n", g_fail); return 1; }
    std::puts("archi_eviction_guard_test: all 15 tests passed");
    return 0;
}
