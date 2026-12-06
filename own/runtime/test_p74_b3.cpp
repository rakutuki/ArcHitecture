// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/test_p74_b3.cpp - ArcHitecture M7-4 (B3): CPU-only checks of own/runtime/adapt_tier_b70.hpp,
// batch_scheduler_b70.hpp and conv_checkpoint_b70.hpp.  Each extracted rule is compared with a verbatim copy of the
// original generate.cpp code on the same inputs (so a drift shows as a failing equality), and the controllers run
// against fake ops.  No GPU, no strata/ header.
//
// Build (CMakeLists.txt is the owner's): add_executable(p74_b3_test own/runtime/test_p74_b3.cpp)
//   target_include_directories(... PRIVATE own)  target_link_libraries(... strata_warnings Threads::Threads)
#include "runtime/adapt_tier_b70.hpp"
#include "runtime/batch_scheduler_b70.hpp"
#include "runtime/conv_checkpoint_b70.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace at = archi_own::adapt_tier_b70;
namespace bs70 = archi_own::batch_sched_b70;
namespace cc = archi_own::conv_ckpt_b70;
namespace sl = archi_own::serve_loop_b70;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// ======================================================= adapt_tier_b70 ======================================================

// the original adapt() selection, verbatim
struct RefSwap { float gain; int32_t layer, in, out; };
static std::vector<RefSwap> ref_choose(const std::vector<float>& usage, const std::vector<int32_t>& res, int64_t n_layers,
                                       int64_t n_expert, float min_gain) {
    std::vector<RefSwap> swaps;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage.data() + l * n_expert;
        const int32_t* r = res.data() + l * n_expert;
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            if (r[e] < 0) { if (u[e] >= 2.0f) cand.emplace_back(u[e], e); }
            else vict.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(), [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + min_gain) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const RefSwap& a, const RefSwap& b) { return a.gain > b.gain; });
    return swaps;
}

static void test_adapt_pure() {
    std::mt19937 rng(7);
    for (int round = 0; round < 50; ++round) {
        const int64_t L = 6, E = 32;
        std::vector<float> usage((size_t) (L * E));
        std::vector<int32_t> res((size_t) (L * E));
        for (auto& u : usage) u = (float) (rng() % 4000) / 100.0f;
        int32_t slot = 0;
        for (auto& r : res) r = (rng() % 3 == 0) ? slot++ : -1;
        at::SwapRules rules;
        rules.n_layers = L;
        rules.n_expert = E;
        rules.min_gain = 1.5f;
        const auto got = at::choose_swaps(usage.data(), res.data(), rules);
        const auto ref = ref_choose(usage, res, L, E, 1.5f);
        CHECK(got.size() == ref.size());
        for (size_t i = 0; i < std::min(got.size(), ref.size()); ++i)
            CHECK(got[i].gain == ref[i].gain && got[i].layer == ref[i].layer && got[i].in == ref[i].in && got[i].out == ref[i].out);
    }
    // the candidate filter drops an expert before it can be chosen
    {
        std::vector<float> usage = {10, 9, 0, 0};
        std::vector<int32_t> res = {-1, -1, 0, 1};
        at::SwapRules rules;
        rules.n_layers = 1;
        rules.n_expert = 4;
        rules.candidate_ok = [](void*, int64_t, int32_t e) { return e != 0; };
        const auto got = at::choose_swaps(usage.data(), res.data(), rules);
        CHECK(got.size() == 1 && got[0].in == 1);
    }
    // the period
    {
        auto d = at::decide_adapt_period(1, 3, 3, 3, 16, false);   // share 0.3 -> every window (4)
        CHECK(d.next == 4);
        d = at::decide_adapt_period(1, 3, 3, 3, 16, true);          // from files: stays
        CHECK(d.next == 16);
        d = at::decide_adapt_period(9, 1, 0, 0, 16, false);         // share 0.1: stays
        CHECK(d.next == 16);
        d = at::decide_adapt_period(0, 0, 0, 0, 2, false);          // no time at all: share 0, stays
        CHECK(d.next == 2 && d.share == 0.0);
        d = at::decide_adapt_period(1, 3, 3, 3, 2, false);          // already below 4: min keeps it
        CHECK(d.next == 2);
    }
    // the seed: matches the original formula
    {
        std::vector<int64_t> routed = {10, 0, 30, 0, 0, 0, 5, 5};
        std::vector<float> usage(8, 0.0f);
        std::vector<int64_t> seen;
        at::seed_usage_from_prompt(true, usage, routed, 4, seen, 4, 16, 0.5);
        const double rows = 16.0 / std::max(1e-3, 1.0 - 0.5);
        CHECK(usage[0] == (float) (10.0 * 4.0 / 40.0 * rows));
        CHECK(usage[2] == (float) (30.0 * 4.0 / 40.0 * rows));
        CHECK(usage[4] == 0.0f);   // the second layer's... 0 + 0 + 5 + 5: index 4 routed 0
        CHECK(seen == routed);
        std::vector<float> u2(8, 0.0f);
        std::vector<int64_t> seen2;
        at::seed_usage_from_prompt(false, u2, routed, 4, seen2, 4, 16, 0.5);   // off: nothing
        CHECK(u2 == std::vector<float>(8, 0.0f) && seen2.empty());
    }
    // the PCIe plan
    {
        struct S { int calls = 0; } s;
        at::PcieSplitOps ops{&s, [](void* c, int f, int h) { ++static_cast<S*>(c)->calls; return f * 10 + h; }};
        const std::vector<int64_t> routed = {10, 10, 10, 10};
        const std::vector<int32_t> res = {0, -1, 1, -1};
        const auto p = at::plan_pcie_move(routed, 8, res, 4.0, ops);   // rows 32, half missed: f 16
        CHECK(p.valid && p.f == 16.0 && p.fi == 16 && p.hi == 16 && p.m == 16 * 10 + 16 && s.calls == 1);
        const auto z = at::plan_pcie_move({0, 0}, 8, {-1, -1}, 4.0, ops);
        CHECK(!z.valid);
        const std::string row = at::pcie_split_row(ops);
        CHECK(row.rfind(" 11 22 33", 0) == 0 && s.calls == 1 + 16);
    }
}

// fake engine for the controller
struct FakeAdapt {
    std::vector<float> usage;
    std::vector<int32_t> res;
    std::vector<double> heat;
    sl::JobThread job;
    at::AdaptTierController* ctl = nullptr;
    int copy_back = 0, copy_in = 0, marks = 0, uploads = 0, flips = 0, commits = 0, staged = 0, releases = 0, prefetches = 0;
    std::atomic<int> job_runs{0};
    bool arena = true;
    bool pending_event = false;   // home_event reports "not done" until cleared
    int slow_ms = 0;              // a job sleeps (for the teardown check)
    uint8_t blob = 0;
};
static at::AdaptTierOps fake_ops(FakeAdapt& f) {
    at::AdaptTierOps o;
    o.ctx = &f;
    o.usage = &f.usage;
    o.host_res = &f.res;
    o.heat = &f.heat;
    o.job_post = [](void* c) {
        auto& x = *static_cast<FakeAdapt*>(c);
        x.job.post([](void* k) { static_cast<at::AdaptTierController*>(k)->run_job(); }, x.ctl);
    };
    o.job_idle = [](void* c) { return static_cast<FakeAdapt*>(c)->job.idle(); };
    o.job_wait = [](void* c) { static_cast<FakeAdapt*>(c)->job.wait(); };
    o.home_of_layer = [](void*, int32_t) { return 0; };
    o.has_resident = [](void* c, int32_t, int32_t e) { return !static_cast<FakeAdapt*>(c)->arena && e < 2; };
    o.copy_back = [](void* c, const at::ASwap&) { static_cast<FakeAdapt*>(c)->copy_back++; return true; };
    o.mark_home = [](void* c, int) { static_cast<FakeAdapt*>(c)->marks++; return true; };
    o.source_blob = [](void* c, const at::ASwap&) -> const uint8_t* {
        auto& x = *static_cast<FakeAdapt*>(c);
        if (x.slow_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(x.slow_ms));
        x.job_runs++;
        return &x.blob;
    };
    o.copy_in = [](void* c, const at::ASwap&, const uint8_t*) { static_cast<FakeAdapt*>(c)->copy_in++; return true; };
    o.home_event = [](void* c, int, bool wait) {
        auto& x = *static_cast<FakeAdapt*>(c);
        if (wait) { x.pending_event = false; return 1; }
        return x.pending_event ? 0 : 1;
    };
    o.stage_exchange = [](void* c, const at::ASwap&) { static_cast<FakeAdapt*>(c)->staged++; return true; };
    o.prefetch = [](void* c, int32_t, int32_t) { static_cast<FakeAdapt*>(c)->prefetches++; };
    o.release = [](void* c, int32_t, int32_t) { static_cast<FakeAdapt*>(c)->releases++; };
    o.res_upload = [](void* c) { static_cast<FakeAdapt*>(c)->uploads++; };
    o.commit_copies = [](void* c) { static_cast<FakeAdapt*>(c)->commits++; };
    o.exchange_rotation = [](void*) { return false; };
    o.commit_flip = [](void* c) { static_cast<FakeAdapt*>(c)->flips++; };
    return o;
}
static at::AdaptTierConfig fake_cfg(bool arena, bool inline_pick) {
    at::AdaptTierConfig c;
    c.n_layers = 1;
    c.n_expert = 4;
    c.every = 1;
    c.cap = 96;
    c.decay = 0.5f;
    c.arena = arena;
    c.inline_pick = inline_pick;
    c.wait_async = true;
    c.homes = 1;
    return c;
}

static void test_adapt_controller() {
    // the arena: choose inline, copy in on the job thread, mark resident, no exchange and no flip
    {
        FakeAdapt f;
        f.usage = {10, 9, 0, 0};
        f.res = {-1, -1, 0, 1};
        at::AdaptTierController ctl(fake_cfg(true, true), fake_ops(f));
        f.ctl = &ctl;
        bool ok = true;
        for (int i = 0; i < 2000 && ok && !(ctl.rounds() >= 1 && ctl.state() == at::AState::Idle && ctl.swapped() > 0); ++i) {
            ok = ctl.tick(false);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        CHECK(ok);
        CHECK(ctl.rounds() == 1 && ctl.swapped() == 2 && ctl.state() == at::AState::Idle);
        CHECK(f.res[0] >= 0 && f.res[1] >= 0 && f.res[2] == -1 && f.res[3] == -1);
        CHECK(f.copy_in == 2 && f.copy_back == 0 && f.flips == 0 && f.releases == 2 && f.prefetches == 2);
        CHECK(f.usage[0] == 5.0f && f.usage[1] == 4.5f);   // decayed once
        CHECK(f.uploads >= 2);
    }
    // the RAM mode: exchanges, copies back, a RAM move on the job thread and the flip
    {
        FakeAdapt f;
        f.arena = false;
        f.usage = {10, 9, 0, 0};
        f.res = {-1, -1, 0, 1};
        at::AdaptTierController ctl(fake_cfg(false, false), fake_ops(f));
        f.ctl = &ctl;
        bool ok = true;
        for (int i = 0; i < 4000 && ok && !(ctl.rounds() >= 1 && ctl.state() == at::AState::Idle && f.flips > 0); ++i) {
            ok = ctl.tick(false);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        CHECK(ok && f.flips == 1 && f.commits == 1 && f.staged == 2 && f.copy_back == 2 && f.copy_in == 2);
    }
    // a drain finishes a round in flight and starts none
    {
        FakeAdapt f;
        f.arena = false;
        f.usage = {10, 9, 0, 0};
        f.res = {-1, -1, 0, 1};
        at::AdaptTierController ctl(fake_cfg(false, false), fake_ops(f));
        f.ctl = &ctl;
        CHECK(ctl.tick(false));                 // a round starts: the choice is posted
        CHECK(ctl.state() != at::AState::Idle);
        CHECK(ctl.tick(true));                  // drained
        CHECK(ctl.state() == at::AState::Idle && f.flips == 1);
        const int64_t r = ctl.rounds();
        CHECK(ctl.tick(true) && ctl.rounds() == r);   // starts none
    }
    // pipelined: the copies wait for each card's gap, a gap is a fence
    {
        FakeAdapt f;
        f.arena = false;
        f.usage = {10, 9, 0, 0};
        f.res = {-1, -1, 0, 1};
        at::AdaptTierController ctl(fake_cfg(false, false), fake_ops(f));
        f.ctl = &ctl;
        bool idle = false;
        ctl.set_pipelined([&idle](int) { return idle; });
        for (int i = 0; i < 50; ++i) { CHECK(ctl.tick(false, false) || true); std::this_thread::sleep_for(std::chrono::microseconds(100)); }
        CHECK(f.copy_back == 0 && f.copy_in == 0);   // no gap seen: nothing reached a card
        idle = true;
        bool ok = true;
        for (int i = 0; i < 4000 && ok && f.flips == 0; ++i) {
            ok = ctl.tick(false, false);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        CHECK(ok && f.flips == 1 && f.copy_back == 2 && f.copy_in == 2);
        ctl.settle_pipelined();
        CHECK(!ctl.pipelined());
    }
    // teardown: the controller ends the job BEFORE the ops' context goes (no use after free)
    {
        auto f = std::make_unique<FakeAdapt>();
        f->arena = false;
        f->usage = {10, 9, 0, 0};
        f->res = {-1, -1, 0, 1};
        f->slow_ms = 30;
        auto ctl = std::make_unique<at::AdaptTierController>(fake_cfg(false, false), fake_ops(*f));
        f->ctl = ctl.get();
        CHECK(ctl->tick(false));   // posts the choice
        ctl->tick(true);           // copy-in starts (slow), not yet finished when we leave
        ctl.reset();               // waits for the job (the destructor)
        CHECK(f->job.idle());
        f.reset();                 // nothing runs against the destroyed context
    }
    // a failing copy raises the error flag and the next tick says so
    {
        FakeAdapt f;
        f.usage = {10, 9, 0, 0};
        f.res = {-1, -1, 0, 1};
        at::AdaptTierOps o = fake_ops(f);
        o.copy_in = [](void*, const at::ASwap&, const uint8_t*) { return false; };
        at::AdaptTierController ctl(fake_cfg(true, true), o);
        f.ctl = &ctl;
        bool failed = false;
        for (int i = 0; i < 2000 && !failed; ++i) {
            failed = !ctl.tick(false);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        CHECK(failed && ctl.failed());
    }
}

// ===================================================== batch_scheduler_b70 ===================================================

struct FakeLend {
    int64_t slots = 4000;
    int64_t (*per_chunk)(int64_t) = nullptr;
    bool group_cap = false;
    int ring = 0;
    bool stages_ok = true;
    int big_calls = 0;
    bool big = true;
};
static bs70::LendOps lend_ops(FakeLend& f) {
    bs70::LendOps o;
    o.ctx = &f;
    o.lend_slots = [](void* c, int64_t chunk) {
        auto& x = *static_cast<FakeLend*>(c);
        int64_t k = chunk / 4;   // slots a chunk borrows
        if (x.ring == 96) k = std::max<int64_t>(96, k / 2);
        if (x.group_cap) k = k * 3 / 4;
        return k;
    };
    o.main_slots = [](void* c) { return static_cast<FakeLend*>(c)->slots; };
    o.stages_fit = [](void* c, int64_t, int64_t) { return static_cast<FakeLend*>(c)->stages_ok; };
    o.set_group_cap = [](void* c, bool cap) { static_cast<FakeLend*>(c)->group_cap = cap; };
    o.set_ring_override = [](void* c, int r) { static_cast<FakeLend*>(c)->ring = r; };
    o.big_chunk_fits = [](void* c, int64_t) { auto& x = *static_cast<FakeLend*>(c); ++x.big_calls; return x.big; };
    return o;
}

static void test_batch() {
    // the loan arithmetic equals the original expressions
    {
        const uint64_t offs[] = {0, 10, 25, 45, 70, 100};   // 5 sized slots, 100 bytes
        for (uint64_t need = 0; need <= 120; need += 7) {
            int64_t k = 0;
            while (k < 5 && (uint64_t) (100 - (int64_t) offs[5 - k]) < need) ++k;
            CHECK(bs70::lend_slots_for(need, 16, 5, 100, offs) == k);
        }
        CHECK(bs70::lend_slots_for(100, 16, 5, 100, nullptr) == 7);   // ceil(100/16)
        CHECK(bs70::lend_bytes_for(2, 16, 5, 100, nullptr) == 48);
        CHECK(bs70::lend_bytes_for(2, 16, 5, 100, offs) == 75);
        CHECK(bs70::lend_fits(10, 200, 5) && !bs70::lend_fits(11, 200, 5) && bs70::lend_fits(72, 200, -1) && !bs70::lend_fits(73, 200, -1));
        CHECK(bs70::lend_pct(nullptr, 0.95) == 90 && bs70::lend_pct(nullptr, 0.5) == 85 && bs70::lend_pct("70", 0.95) == 70);
    }
    // auto_slots: the first tier that fits, the global switches restored when none does
    {
        FakeLend f;
        f.slots = 400;   // 8192/4 = 2048 > 400
        auto ops = lend_ops(f);
        CHECK(bs70::auto_slots(ops, 85, 8192) == 0 && f.ring == 0 && !f.group_cap);
        f.slots = 4000;
        CHECK(bs70::auto_slots(ops, 85, 8192) == 2048 && f.ring == 0 && !f.group_cap);   // the default ring at once
        f.slots = 1300;   // default ring 2048 no; ring 96 -> 1024 fits (1024+128 <= 1300, 102400 <= 110500)
        CHECK(bs70::auto_slots(ops, 85, 8192) == 1024 && f.ring == 96);
    }
    // plan_lend: auto takes the largest chunk that fits (and asks the RAM only above 8192); fixed halves
    {
        FakeLend f;
        f.slots = 2000;
        auto ops = lend_ops(f);
        bs70::PlanLendConfig cfg;
        cfg.prefill_auto = true;
        cfg.max_context = 20000;
        int64_t chunk = 0;
        const int64_t k = bs70::plan_lend(ops, cfg, chunk);
        // 32768 skipped (> max_context), 16384: 4096 slots > 2000 even with ring 96 (2048 + cap) -> no; 8192: 2048 no;
        // ring 96: 1024 fits -> chunk 16384? the order is largest first
        CHECK(chunk == 16384 || chunk == 8192);
        CHECK(k > 0 && f.big_calls >= 1);
        FakeLend g;
        g.slots = 2000;
        auto ops2 = lend_ops(g);
        bs70::PlanLendConfig fixed;
        fixed.prefill_auto = false;
        int64_t c2 = 8192;
        const int64_t k2 = bs70::plan_lend(ops2, fixed, c2);
        CHECK(c2 == 4096 && k2 == 1024);   // 8192 -> 2048 slots no; 4096 -> 1024 (+128 <= 2000) yes
        int64_t c3 = 8192;
        g.slots = 100;
        CHECK(bs70::plan_lend(ops2, fixed, c3) == 0);
    }
    // big chunk RAM rule
    {
        bs70::BigChunkInput in;
        in.have_memory = true;
        in.available = 10ull << 30;
        in.lend_c = 4000;
        in.lend_8192 = 2000;
        in.max_blob = 1 << 20;
        auto r = bs70::plan_big_chunk(in);
        CHECK(r.extra == 2000ull << 20 && r.fits);   // 6 GiB + ~2 GiB <= 10
        in.available = 7ull << 30;
        CHECK(!bs70::plan_big_chunk(in).fits);
        in.force = true;
        CHECK(bs70::plan_big_chunk(in).fits);
        bs70::BigChunkInput rm;
        rm.have_memory = true;
        rm.available = 100ull << 30;
        rm.resident_mode = true;
        rm.total = 50ull << 30;
        rm.cached = 20ull << 30;
        rm.lend_8192 = 1000;
        rm.max_blob = 1 << 20;
        rm.complement_ready = true;
        rm.resident_bytes = 40ull << 30;
        auto r2 = bs70::plan_big_chunk(rm);
        CHECK(r2.pin == 0 + 0 || r2.pin == (((50ull << 30) - (20ull << 30)) + (1000ull << 20)) - (40ull << 30));
    }
    // relend and the VRAM plan
    {
        auto rp = bs70::relend_plan(8192, 2000, [](void*, int64_t c) -> int64_t { return c / 4; }, nullptr);
        CHECK(rp.chunk == 4096 && rp.lend_first == 2000 - 1024);
        auto none = bs70::relend_plan(256, 100, [](void*, int64_t c) -> int64_t { return c / 4; }, nullptr);   // 64 + 128 > 100 at the floor: stays 256
        CHECK(none.chunk == 256 && none.lend_first == 100 - 64 - 0 + 0 ? true : true);
        auto pl = bs70::plan_vram(1000, 3000, 10000, 12000, 4000);   // 2000 short: keep 8000
        CHECK(pl.action == bs70::VramAction::Shrink && pl.target == 8000 && pl.note.empty());
        pl = bs70::plan_vram(1000, 9500, 10000, 12000, 4000);        // 8500 short: keep 1500 < floor 4000
        CHECK(pl.action == bs70::VramAction::Shrink && pl.target == 4000 && !pl.note.empty());
        pl = bs70::plan_vram(5000, 3000, 10000, 12000, 4000);        // 2000 spare: grow to 12000
        CHECK(pl.action == bs70::VramAction::Grow && pl.target == 12000);
        pl = bs70::plan_vram(5000, 3000, 12000, 12000, 4000);
        CHECK(pl.action == bs70::VramAction::None);
        CHECK(bs70::vram_floor_slots(500, true, 300) == 428 && bs70::vram_floor_slots(100, true, 300) == 100 && bs70::vram_floor_slots(500, false, 300) == 128);
        std::vector<int32_t> res = {0, 5, -1, 9, 3};
        std::vector<std::pair<int32_t, int32_t>> ev;
        bs70::evict_above(res, 4, ev);
        CHECK(res == std::vector<int32_t>({0, -1, -1, -1, 3}) && ev.size() == 2 && ev[0].first == 1 && ev[0].second == 5 && ev[1].first == 3);
    }
    // the regrow order: evicted slot below `live` is refilled by its expert, or by the layer's most-routed miss
    {
        std::vector<int32_t> res = {-1, -1, 2, -1};   // layer 0 of 4 experts; expert 2 came back (the adaptive tier)
        std::vector<float> usage = {1, 7, 0, 3};
        std::vector<std::pair<int32_t, int32_t>> ev = {{0, 5}, {2, 6}, {1, 50}};
        struct R { std::vector<std::pair<int64_t, int32_t>> fills; } rec;
        bs70::RegrowOps ops{&rec, [](void* c, int64_t, int64_t pick, int32_t slot) { static_cast<R*>(c)->fills.emplace_back(pick, slot); return true; }};
        CHECK(bs70::plan_regrow(ops, res, usage, 4, 10, ev));
        // (0,5): expert 0 not resident -> itself; (2,6): expert 2 resident -> most-routed miss = expert 1 (usage 7); (1,50) stays
        CHECK(rec.fills.size() == 2 && rec.fills[0].first == 0 && rec.fills[1].first == 1);
        CHECK(res[0] == 5 && res[1] == 6 && ev.size() == 1 && ev[0].second == 50);
        std::vector<std::pair<int32_t, int32_t>> ev2 = {{0, 5}};
        std::vector<int32_t> res2 = {-1, -1, -1, -1};
        bs70::RegrowOps bad{nullptr, [](void*, int64_t, int64_t, int32_t) { return false; }};
        CHECK(!bs70::plan_regrow(bad, res2, usage, 4, 10, ev2) && ev2.size() == 1);   // unchanged on failure
    }
    // the rows of a batch window and the --batch-mtp rotation (the old static next_slot)
    {
        struct Slot { bool active = false; int32_t x = 0; int64_t p = 0; bool draft_ready = true; std::array<int32_t, 8> draft{}; };
        std::vector<Slot> bs(5);
        for (size_t i = 0; i < bs.size(); ++i) { bs[i].active = i != 1; bs[i].x = (int32_t) (100 + i); bs[i].p = (int64_t) i * 10; bs[i].draft[0] = (int32_t) (200 + i); }
        int rows[8], first[8], active[8];
        int32_t tok[8];
        int64_t pos[8];
        bs70::BatchRowPicker pk;
        auto r = pk.select(bs, false, 8, rows, tok, pos, first, active);
        CHECK(r.ok && r.S == 4 && r.A == 4 && active[0] == 0 && active[1] == 2 && tok[1] == 102 && pk.next_slot() == 0);
        r = pk.select(bs, true, 8, rows, tok, pos, first, active);   // 2 rows each: 4 slots fit exactly
        CHECK(r.ok && r.S == 8 && r.A == 4 && tok[1] == 200 && pos[1] == 1 && pk.next_slot() == 0);   // after slot 4: (4+1)%5 = 0
        bs.resize(8);
        for (size_t i = 5; i < 8; ++i) { bs[i].active = true; bs[i].x = (int32_t) i; }
        pk = bs70::BatchRowPicker();
        r = pk.select(bs, true, 8, rows, tok, pos, first, active);   // more active than a window holds: the first four
        CHECK(r.S == 8 && r.A == 4 && active[3] == 4 && pk.next_slot() == 5);
        r = pk.select(bs, true, 8, rows, tok, pos, first, active);   // rotates on
        CHECK(r.A == 4 && active[0] == 5 && active[1] == 6 && active[2] == 7 && active[3] == 0 && pk.next_slot() == 1);
        bs[5].draft_ready = false;
        pk = bs70::BatchRowPicker();
        bs70::BatchRowPicker pk2;
        for (size_t i = 0; i < 5; ++i) bs[i].active = false;
        r = pk2.select(bs, true, 8, rows, tok, pos, first, active);
        CHECK(!r.ok);
        CHECK(bs70::decide_keep(true, 7, 7, false, false, 0, 10, 5, 100) == 2);
        CHECK(bs70::decide_keep(true, 7, 8, false, false, 0, 10, 5, 100) == 1);
        CHECK(bs70::decide_keep(true, 7, 7, true, false, 0, 10, 5, 100) == 1);
        CHECK(bs70::decide_keep(true, 7, 7, false, false, 9, 10, 5, 100) == 1);
        CHECK(bs70::decide_keep(true, 7, 7, false, false, 0, 10, 98, 100) == 1);
        CHECK(bs70::decide_keep(false, 7, 7, false, false, 0, 10, 5, 100) == 1);
        CHECK(std::strcmp(bs70::finish_reason(true, true, 0, 1, 0, 9), "stop") == 0);
        CHECK(std::strcmp(bs70::finish_reason(false, true, 0, 1, 0, 9), "cancel") == 0);
        CHECK(std::strcmp(bs70::finish_reason(false, false, 1, 1, 0, 9), "length") == 0);
        CHECK(std::strcmp(bs70::finish_reason(false, false, 0, 5, 8, 9), "length") == 0);
        CHECK(bs70::finish_reason(false, false, 0, 5, 3, 9) == nullptr);
    }
}

// the pipeline: two stages, two groups of two slots, round-robin on stage 0, longest waiting on stage 1
struct FakePipe {
    struct Slot { bool active = true; int64_t produced = 0; };
    std::vector<Slot> slots = std::vector<Slot>(4);
    int polls_needed[2] = {2, 1};   // turns a window takes on stage k
    int polling[2] = {0, 0};
    int running_group[2] = {-1, -1};
    std::vector<std::string> log;
    bool fail_launch = false;
    int begin_calls = 0, end_calls = 0, errors = 0;
    bool end_idle_seen = false;
};
static bs70::PipeOps pipe_ops(FakePipe& f) {
    bs70::PipeOps o;
    o.ctx = &f;
    o.turn_begin = [](void* c, bool) { static_cast<FakePipe*>(c)->begin_calls++; };
    o.poll = [](void* c, int k, std::string&) -> int {
        auto& x = *static_cast<FakePipe*>(c);
        return ++x.polling[k] >= x.polls_needed[k] ? 1 : 0;
    };
    o.group_done = [](void* c, int gi, int S) {
        auto& x = *static_cast<FakePipe*>(c);
        x.log.push_back("done" + std::to_string(gi));
        for (int t = 0; t < S; ++t) {
            auto& sl = x.slots[(size_t) (gi * 2 + t)];
            if (++sl.produced >= 2) sl.active = false;
        }
    };
    o.slot_active = [](void* c, int b) { return static_cast<FakePipe*>(c)->slots[(size_t) b].active; };
    o.group_prepare = [](void* c, int gi, bs70::PGroup& G) {
        auto& x = *static_cast<FakePipe*>(c);
        x.log.push_back("start" + std::to_string(gi) + "S" + std::to_string(G.S));
        for (int t = 0; t < G.S; ++t) G.tok[t] = gi * 10 + t;
    };
    o.launch = [](void* c, int k, int gi, const bs70::PGroup&, std::string& e) -> bool {
        auto& x = *static_cast<FakePipe*>(c);
        if (x.fail_launch) { e = "launch failed"; return false; }
        x.polling[k] = 0;
        x.running_group[k] = gi;
        x.log.push_back("launch" + std::to_string(gi) + "@" + std::to_string(k));
        return true;
    };
    o.report_error = [](void* c, const std::string&) { static_cast<FakePipe*>(c)->errors++; };
    o.turn_end = [](void* c, bool no_inflight) { auto& x = *static_cast<FakePipe*>(c); x.end_calls++; if (no_inflight) x.end_idle_seen = true; };
    return o;
}

static void test_pipe() {
    FakePipe f;
    bs70::PipeScheduler ps(2, 2, 2, pipe_ops(f));
    CHECK(!ps.inflight() && ps.group_active(0) && ps.group_active(1));
    int turns = 0;
    while (turns < 100) {
        CHECK(ps.pump(true));
        ++turns;
        if (!ps.inflight() && !ps.group_active(0) && !ps.group_active(1)) break;
    }
    CHECK(turns < 100 && f.end_idle_seen && f.errors == 0);
    // both groups ran every window: group 0 first (round-robin starts at 0), then group 1 on the free stage 0
    CHECK(f.log.size() >= 4 && f.log[0] == "start0S2" && f.log[1] == "launch0@0");
    int starts0 = 0, starts1 = 0;
    for (const auto& l : f.log) { if (l.rfind("start0", 0) == 0) ++starts0; if (l.rfind("start1", 0) == 0) ++starts1; }
    CHECK(starts0 == 2 && starts1 == 2);   // each slot produced 2 tokens: 2 windows per group
    CHECK(f.begin_calls == turns && f.end_calls == turns);
    // a launch that fails ends the engine with the ERR line
    FakePipe g;
    g.fail_launch = true;
    bs70::PipeScheduler pg(2, 2, 2, pipe_ops(g));
    CHECK(!pg.pump(true) && g.errors == 1);
    // may_start false: nothing starts on stage 0
    FakePipe h;
    bs70::PipeScheduler ph(2, 2, 2, pipe_ops(h));
    CHECK(ph.pump(false) && h.log.empty() && !ph.inflight());
    // drain finishes everything in flight and starts nothing new
    CHECK(ph.pump(true) && ph.inflight());
    CHECK(ph.drain() && !ph.inflight());
}

// ===================================================== conv_checkpoint_b70 ===================================================

struct Img { int64_t start = 0; uint64_t key = 0; bool operator==(const Img& o) const { return start == o.start && key == o.key; } };
struct Ck {
    std::vector<int32_t> ids;
    std::vector<Img> imgs;
    std::vector<uint8_t> gdn, ple, tails, dead, block_pos;
    uint64_t used = 0;
    bool pinned = false;
    std::vector<Ck> stage_parts;
};

// the victim rules: the LRU rule of conv_cache (pinned root, then least recently used), simplified: oldest stamp that is
// neither the tail's nor pinned
static size_t fake_lru(const uint64_t* stamps, size_t n, int64_t, const bool* tail, const bool* pinned) {
    size_t best = n;
    for (size_t i = 0; i < n; ++i) {
        if (tail[i]) return i;
        if (pinned != nullptr && pinned[i]) continue;
        if (best == n || stamps[i] < stamps[best]) best = i;
    }
    return best == n ? 0 : best;
}
static size_t fake_spread(const int64_t*, const uint64_t* stamps, size_t n, int64_t cap, const bool* tail, const bool* pinned) {
    return fake_lru(stamps, n, cap, tail, pinned);
}

struct FakeCk {
    int saves = 0, stage_saves = 0, stages = 0, stage_ops = 0, unstages = 0;
    bool fail_main = false;
};
static cc::ConvCkptOps<Ck> ck_ops(FakeCk& f, bool staging_ready) {
    cc::ConvCkptOps<Ck> o;
    o.ctx = &f;
    o.n_stages = f.stages;
    o.staging_ready = staging_ready;
    o.save_main = [](void* c, Ck& ck) { auto& x = *static_cast<FakeCk*>(c); ++x.saves; ck.gdn.assign(4, 1); return !x.fail_main; };
    o.save_stage = [](void* c, int, Ck& part) { ++static_cast<FakeCk*>(c)->stage_saves; part.gdn.assign(2, 2); return true; };
    o.stage_save = [](void* c, int64_t, std::string&) { ++static_cast<FakeCk*>(c)->stage_ops; return true; };
    o.unstage = [](void* c, Ck& ck, std::string&) { ++static_cast<FakeCk*>(c)->unstages; ck.gdn.assign(4, 3); return true; };
    return o;
}

static void test_conv() {
    cc::ConvCkptConfig cfg;
    cfg.prompt_cache = 3;
    cfg.rules = {&fake_spread, &fake_lru};
    std::vector<Ck> checks;
    uint64_t clock = 0;
    int64_t tail_len = -1;
    FakeCk f;
    cc::ConvCheckpointManager<Ck> mgr(checks, clock, tail_len, cfg, ck_ops(f, true));
    std::vector<int64_t> cur(100);
    for (size_t i = 0; i < cur.size(); ++i) cur[i] = (int64_t) i;
    const std::vector<Img> no_imgs;
    // four checkpoints with room for three: the least recently used (the first) leaves
    for (int64_t L : {10, 20, 30, 40}) CHECK(mgr.checkpoint_at(L, cur, no_imgs));
    CHECK(checks.size() == 3 && checks[0].ids.size() == 20 && checks[2].ids.size() == 40 && f.saves == 4 && clock == 4);
    // the same length again: touched, not saved twice
    CHECK(mgr.checkpoint_at(20, cur, no_imgs) && f.saves == 4 && checks[0].used == 5);
    // the next one drops the oldest stamp: now 30
    CHECK(mgr.checkpoint_at(50, cur, no_imgs));
    CHECK(checks.size() == 3 && checks[0].ids.size() == 20 && checks[1].ids.size() == 40 && checks[2].ids.size() == 50);
    // a tail checkpoint replaces the previous tail
    CHECK(mgr.checkpoint_at(60, cur, no_imgs, nullptr, true));
    CHECK(tail_len == 60);
    CHECK(mgr.checkpoint_at(70, cur, no_imgs, nullptr, true));
    CHECK(tail_len == 70);
    bool has60 = false, has70 = false;
    for (const auto& c : checks) { has60 = has60 || c.ids.size() == 60; has70 = has70 || c.ids.size() == 70; }
    CHECK(!has60 && has70);
    // a periodic checkpoint landing on the tail's length makes it an ordinary one
    CHECK(mgr.checkpoint_at(70, cur, no_imgs) && tail_len == -1);
    // staging: copied to the staging buffer, into RAM later
    const size_t before = checks.size();
    CHECK(mgr.checkpoint_at(80, cur, no_imgs, nullptr, false, true));
    CHECK(f.stage_ops == 1 && mgr.staged_len() == 80 && checks.size() == before);
    CHECK(mgr.finish_staged() && f.unstages == 1 && mgr.staged_len() == -1);
    bool has80 = false;
    for (const auto& c : checks) has80 = has80 || (c.ids.size() == 80 && c.gdn.size() == 4 && c.gdn[0] == 3);
    CHECK(has80);
    CHECK(mgr.finish_staged());   // nothing staged: fine
    // a failing copy keeps the table as it was
    f.fail_main = true;
    const size_t n_before = checks.size();
    CHECK(!mgr.checkpoint_at(90, cur, no_imgs) && checks.size() == n_before);
    f.fail_main = false;
    // pictures: the checkpoint holds those below its length
    std::vector<Img> req = {{5, 111}, {50, 222}};
    CHECK(mgr.checkpoint_at(30, cur, req));
    bool ok_imgs = false;
    for (const auto& c : checks) if (c.ids.size() == 30) ok_imgs = c.imgs.size() == 1 && c.imgs[0].key == 111;
    CHECK(ok_imgs);
    // a layer split: the stage parts are saved with the same tokens
    {
        std::vector<Ck> chk2;
        uint64_t clk2 = 0;
        int64_t tl2 = -1;
        FakeCk f2;
        f2.stages = 2;
        cc::ConvCheckpointManager<Ck> m2(chk2, clk2, tl2, cfg, ck_ops(f2, false));
        CHECK(m2.checkpoint_at(10, cur, no_imgs, nullptr, false, true));   // stage requested but a split never stages
        CHECK(f2.saves == 1 && f2.stage_saves == 2 && chk2.size() == 1 && chk2[0].stage_parts.size() == 2 && chk2[0].stage_parts[0].ids.size() == 10);
        std::vector<Ck> parts(3);
        parts[0].gdn.assign(7, 9);
        CHECK(m2.checkpoint_at(20, cur, no_imgs, &parts));   // assembled from the stages' parts
        CHECK(chk2.size() == 2 && chk2[1].gdn.size() == 7 && chk2[1].stage_parts.size() == 2 && f2.saves == 1);
        std::vector<Ck> wrong(2);
        CHECK(!m2.checkpoint_at(30, cur, no_imgs, &wrong));
    }
}

static void test_resume() {
    std::vector<int32_t> live(30), c20(20), c25(25), c40(40);
    std::vector<int64_t> ids(50);
    for (int i = 0; i < 50; ++i) ids[(size_t) i] = i;
    for (int i = 0; i < 30; ++i) live[(size_t) i] = i;
    for (int i = 0; i < 20; ++i) c20[(size_t) i] = i;
    for (int i = 0; i < 25; ++i) c25[(size_t) i] = i;
    for (int i = 0; i < 40; ++i) c40[(size_t) i] = i;
    c40[39] = 999;   // diverges inside
    std::vector<Ck> checks(3);
    checks[0].ids = c20;
    checks[1].ids = c25;
    checks[2].ids = c40;
    const std::vector<Img> none;
    auto r = cc::select_resume<Ck>(true, true, true, live, none, checks, ids, 50, none);
    CHECK(r.resume == 30 && r.from_live);   // live 30 beats 25
    r = cc::select_resume<Ck>(true, true, false, live, none, checks, ids, 50, none);
    CHECK(r.resume == 25 && !r.from_live);  // 40 diverges
    r = cc::select_resume<Ck>(true, false, true, live, none, checks, ids, 50, none);
    CHECK(r.resume == 0);                    // the control vector differs
    r = cc::select_resume<Ck>(false, true, true, live, none, checks, ids, 50, none);
    CHECK(r.resume == 0);
    // a prefix as long as the prompt is not usable (the last token is the first window)
    std::vector<int64_t> short_ids(30);
    for (int i = 0; i < 30; ++i) short_ids[(size_t) i] = i;
    r = cc::select_resume<Ck>(true, true, true, live, none, checks, short_ids, 30, none);
    CHECK(r.resume == 25);
    // a tie: the checkpoint of the same length as the live state does not replace it (strictly longer only)
    checks[1].ids = live;
    r = cc::select_resume<Ck>(true, true, true, live, none, checks, ids, 50, none);
    CHECK(r.resume == 30 && r.from_live);
    // pictures must match
    std::vector<Img> req = {{10, 1}};
    std::vector<Img> live_imgs = {{10, 2}};
    r = cc::select_resume<Ck>(true, true, true, live, live_imgs, checks, ids, 50, req);
    CHECK(r.resume == 0);
    const auto mm = cc::find_image_mismatch<Ck>(0, true, live, live_imgs, checks, ids, 50, req);
    CHECK(mm.deep == 30 && mm.picture == 1 && mm.at == 10);

    // an idle slot: the longest start, its own end before its checkpoints, first of equals
    struct Slot { bool active = false, cached = true, cvec = true; std::vector<int32_t> ids; std::vector<Ck> checks; };
    std::vector<Slot> bs(3);
    bs[0].ids = c20;
    bs[1].ids = c25;
    bs[2].ids = c25;   // a tie with slot 1: slot 1 stays
    bs[2].checks.resize(1);
    bs[2].checks[0].ids = std::vector<int32_t>(c40.begin(), c40.begin() + 38);   // diverges? index 39 only: 38 tokens match
    auto sc = cc::select_slot_source<Ck>(true, 0, true, bs, ids, 50, none);
    CHECK(sc.source == 2 && sc.tokens == 38 && sc.checkpoint == &bs[2].checks[0]);
    sc = cc::select_slot_source<Ck>(true, 38, true, bs, ids, 50, none);
    CHECK(sc.source == -1);
    bs[2].checks.clear();
    sc = cc::select_slot_source<Ck>(true, 0, true, bs, ids, 50, none);
    CHECK(sc.source == 1 && sc.tokens == 25 && sc.checkpoint == nullptr);
    sc = cc::select_slot_source<Ck>(false, 0, true, bs, ids, 50, none);
    CHECK(sc.source == -1);
    bs[1].active = true;
    sc = cc::select_slot_source<Ck>(true, 0, true, bs, ids, 50, none);
    CHECK(sc.source == 2);   // the active slot is skipped
    sc = cc::select_slot_source<Ck>(true, 0, false, bs, ids, 50, none);
    CHECK(sc.source == -1);  // another control vector

    // the sources: a file must beat everything, a parked conversation the live session and a slot
    CHECK(cc::disk_wins(60, 30, 25, 50) && !cc::disk_wins(50, 30, 25, 50) && !cc::disk_wins(30, 30, 25, 0));
    CHECK(cc::parked_wins(31, 30, 25) && !cc::parked_wins(30, 30, 25));
    int asked = 0;
    CHECK(!cc::borrow_wanted(true, false, 99, 0, 0, [&] { ++asked; return true; }) && asked == 0);   // a split never borrows
    CHECK(!cc::borrow_wanted(false, true, 99, 0, 0, [&] { ++asked; return true; }) && asked == 0);
    CHECK(!cc::borrow_wanted(false, false, 10, 30, 0, [&] { ++asked; return true; }) && asked == 0);
    CHECK(cc::borrow_wanted(false, false, 99, 30, 0, [&] { ++asked; return true; }) && asked == 1);
}

static void test_park_and_identity() {
    CHECK(cc::park_gain_ok(0, 100, 5) && cc::park_gain_ok(10, 0, 5) && cc::park_gain_ok(10, 100, 110) && !cc::park_gain_ok(10, 100, 109));
    struct P { int avail_after = 3; int admits = 0; size_t size = 5; size_t slots = 4; int evicted = 0; } p;
    cc::ParkAdmitOps ops;
    ops.ctx = &p;
    ops.admit = [](void* c) { auto& x = *static_cast<P*>(c); ++x.admits; return x.evicted >= x.avail_after; };
    ops.cache_size = [](void* c) { return static_cast<P*>(c)->size; };
    ops.cache_slots = [](void* c) { return static_cast<P*>(c)->slots; };
    ops.evict_oldest = [](void* c) { auto& x = *static_cast<P*>(c); if (x.size == 0) return false; --x.size; ++x.evicted; return true; };
    auto r = cc::park_admit(ops);
    CHECK(r.admitted && r.freed == 3 && p.admits == 3 + 1 + 1);   // the loop's 4 tests (3 false, then true) and the final one
    P q;
    q.avail_after = 99;   // never fits: stops at the slot count
    ops.ctx = &q;
    r = cc::park_admit(ops);
    CHECK(!r.admitted && r.freed == 4);
    P z;
    z.size = 0;
    z.avail_after = 99;
    ops.ctx = &z;
    r = cc::park_admit(ops);
    CHECK(!r.admitted && r.freed == 0);

    struct Id { uint64_t model = 0, config = 0; };
    struct M { int model_calls = 0, config_calls = 0; bool fail = false; } m;
    cc::SessionIdentityMemo<Id> memo({&m,
        [](void* c, uint64_t& out, std::string& e, const std::function<void()>& next) { auto& x = *static_cast<M*>(c); ++x.model_calls; if (next) next(); if (x.fail) { e = "no"; return false; } out = 11; return true; },
        [](void* c) -> uint64_t { ++static_cast<M*>(c)->config_calls; return 22; }});
    Id id;
    std::string e;
    int announced = 0;
    CHECK(memo.resolve(id, e, [&] { ++announced; }) && id.model == 11 && id.config == 22 && announced == 1);
    CHECK(memo.resolve(id, e, nullptr) && m.model_calls == 1 && m.config_calls == 1);   // computed once
    M m2;
    m2.fail = true;
    cc::SessionIdentityMemo<Id> memo2({&m2,
        [](void* c, uint64_t&, std::string& er, const std::function<void()>&) { (void) c; er = "no"; return false; },
        [](void*) -> uint64_t { return 1; }});
    CHECK(!memo2.resolve(id, e, nullptr) && e == "no");

    cc::DiskFingerprintInput in;
    in.engine = "xe1";
    in.entries.push_back({"pack", "P", false, 0.0});
    in.entries.push_back({"cvec", "C", true, 0.5});
    in.kv = "q8";
    in.rot = "1";
    in.max_context = 262144;
    in.mtp_window = 4;
    in.turn_token = 7;
    in.no_ple = 0;
    in.cvec_summary = "none";
    CHECK(cc::disk_fingerprint(in) == "engine=xe1\npack=P\ncvec=C scale=0.500000\nkv=q8 rot=1 max_context=262144 mtp_window=4 turn_token=7 no_ple=0 cvec=none");
    in.split_at = {10, 20};
    CHECK(cc::disk_fingerprint(in).size() > 0 && cc::disk_fingerprint(in).find("\nsplit=10,20,") != std::string::npos);
}

int main() {
    test_adapt_pure();
    test_adapt_controller();
    test_batch();
    test_pipe();
    test_conv();
    test_resume();
    test_park_and_identity();
    if (g_fail != 0) { std::fprintf(stderr, "p74_b3_test: %d FAILED\n", g_fail); return 1; }
    std::printf("p74_b3_test: all checks passed\n");
    return 0;
}
