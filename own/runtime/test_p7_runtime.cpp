// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/test_p7_runtime.cpp - ArcHitecture M7-1: unit test of the Phase 7-1 own/ modules (CTest p7_runtime_test):
// the pipelined expert cache loader, the B70 start-up policy, the learned-profile file I/O, the conversation-memory
// guard and the serve protocol's parsing and reply lines.  Host only, no GPU, no model; the loader runs against mocks
// of the GPU calls.  Exit 0 = all checks passed.
#include "memory/expert_cache_loader_b70.hpp"
#include "runtime/b70_startup_policy.hpp"
#include "runtime/conversation_memory_win.hpp"
#include "runtime/cli_options_b70.hpp"
#include "runtime/expert_profile_io.hpp"
#include "runtime/serve_protocol_b70.hpp"
#include "runtime/verify_planner_b70.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;
int g_checks = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_fail;                                                                                \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                              \
        }                                                                                            \
    } while (0)

namespace fs = std::filesystem;
namespace cl = archi_own::cache_loader_b70;
using Pair = std::pair<int32_t, int32_t>;

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");   // an empty value removes the variable
#else
    if (value != nullptr) setenv(name, value, 1); else unsetenv(name);
#endif
}

// ---- 1. expert_cache_loader_b70 -------------------------------------------------------------------------------------

// A mock of the GPU calls.  The DMA is DEFERRED: copy_async_done queues the job and the bytes move only when its event
// (or the stream) is synced, so a staging slot overwritten too early shows up as wrong bytes in the destination.
struct Mock {
    std::vector<void*> allocs;
    int n_alloc = 0, n_free = 0, n_ev_create = 0, n_ev_destroy = 0, n_stream_sync = 0;
    int fail_alloc = 0;            // alloc_host returns null
    int fail_event_at = 0;         // the Nth event_create returns null (1-based); 0 = never
    int fail_copy_at = 0;          // the Nth copy_async_done returns false (1-based); 0 = never
    int copies = 0;
    struct Job { void* dst; const void* src; size_t bytes; };
    std::map<void*, Job> pending;  // event -> its queued copy
    int max_pending = 0;
    bool reused_pending_event = false;
    std::vector<const void*> issue_src;   // the src of each DMA, in issue order (staging pointers)
    std::vector<size_t> issue_bytes;
    std::vector<std::vector<Pair>> prefetch_calls;
    std::vector<char> ev_pool = std::vector<char>(64);
    std::set<void*> live_events;
    cl::LoaderOps ops;

    Mock() {
        ops.ctx = this;
        ops.alloc_host = [](size_t bytes, void* c) -> void* {
            Mock* m = static_cast<Mock*>(c);
            if (m->fail_alloc) return nullptr;
            void* p = std::malloc(bytes);
            m->allocs.push_back(p);
            ++m->n_alloc;
            return p;
        };
        ops.free_host = [](void* p, void* c) {
            Mock* m = static_cast<Mock*>(c);
            ++m->n_free;
            auto it = std::find(m->allocs.begin(), m->allocs.end(), p);
            if (it != m->allocs.end()) m->allocs.erase(it);
            std::free(p);
        };
        ops.event_create = [](void* c) -> void* {
            Mock* m = static_cast<Mock*>(c);
            if (m->fail_event_at != 0 && m->n_ev_create + 1 == m->fail_event_at) { ++m->n_ev_create; return nullptr; }
            void* e = &m->ev_pool[(size_t) m->n_ev_create];
            ++m->n_ev_create;
            m->live_events.insert(e);
            return e;
        };
        ops.event_destroy = [](void* e, void* c) {
            Mock* m = static_cast<Mock*>(c);
            ++m->n_ev_destroy;
            m->live_events.erase(e);
        };
        ops.event_sync = [](void* e, void* c) {
            Mock* m = static_cast<Mock*>(c);
            auto it = m->pending.find(e);
            if (it != m->pending.end()) {
                std::memcpy(it->second.dst, it->second.src, it->second.bytes);
                m->pending.erase(it);
            }
            return true;
        };
        ops.copy_async_done = [](void* dst, const void* src, size_t bytes, void* ev, void* c) {
            Mock* m = static_cast<Mock*>(c);
            ++m->copies;
            if (m->fail_copy_at != 0 && m->copies == m->fail_copy_at) return false;
            if (m->pending.count(ev) != 0) m->reused_pending_event = true;   // reused before its event was synced
            m->pending[ev] = Job{dst, src, bytes};
            m->max_pending = std::max(m->max_pending, (int) m->pending.size());
            m->issue_src.push_back(src);
            m->issue_bytes.push_back(bytes);
            return true;
        };
        ops.stream_sync = [](void* c) {
            Mock* m = static_cast<Mock*>(c);
            ++m->n_stream_sync;
            for (auto& kv : m->pending) std::memcpy(kv.second.dst, kv.second.src, kv.second.bytes);
            m->pending.clear();
            return true;
        };
        ops.prefetch_pairs = [](const Pair* pr, size_t n, void* c) {
            static_cast<Mock*>(c)->prefetch_calls.emplace_back(pr, pr + n);
        };
    }
};

// A synthetic arena of `n` blobs and the destination "VRAM" they are to land in.
struct Fixture {
    std::vector<uint8_t> arena, vram;
    std::vector<cl::LoadItem> items;
    std::vector<uint64_t> arena_off;
};

Fixture make_fixture(int n, unsigned seed, bool shuffled_offsets, size_t lo, size_t hi) {
    std::mt19937 rng(seed);
    Fixture f;
    std::vector<size_t> sizes((size_t) n), offs((size_t) n);
    size_t total = 0;
    for (int i = 0; i < n; ++i) {
        sizes[(size_t) i] = lo + rng() % (hi - lo + 1);
        offs[(size_t) i] = total;
        total += (sizes[(size_t) i] + 63) & ~size_t{63};
    }
    f.arena.resize(total);
    for (auto& b : f.arena) b = (uint8_t) rng();
    f.vram.assign(total, 0);
    std::vector<int> pos((size_t) n);
    for (int i = 0; i < n; ++i) pos[(size_t) i] = i;
    if (shuffled_offsets) std::shuffle(pos.begin(), pos.end(), rng);   // the profile order is not the file order
    size_t dst_at = 0;   // slot i's place in VRAM: laid out in profile order, so it has nothing to do with the file offset
    for (int i = 0; i < n; ++i) {
        cl::LoadItem it;
        const int j = pos[(size_t) i];
        it.slot = i;
        it.layer = j / 16;
        it.expert = j % 16;
        it.file_offset = offs[(size_t) j];
        it.bytes = sizes[(size_t) j];
        it.src_ptr = f.arena.data() + offs[(size_t) j];
        it.dst_ptr = f.vram.data() + dst_at;
        dst_at += (sizes[(size_t) j] + 63) & ~size_t{63};
        f.items.push_back(it);
    }
    return f;
}

bool all_bytes_match(const Fixture& f) {
    for (const cl::LoadItem& it : f.items)
        if (std::memcmp(it.dst_ptr, it.src_ptr, it.bytes) != 0) return false;
    return true;
}

void test_loader() {
    // 512 slots, odd sizes (not a multiple of 64), random profile order, 8 staging slots, 4 in flight, 4 workers
    {
        Fixture f = make_fixture(512, 1, true, 4097, 40001);
        Mock m;
        cl::LoaderConfig cfg;
        cfg.stage_slots = 8; cfg.max_inflight = 4; cfg.workers = 4; cfg.prefetch_ahead = 128; cfg.prefetch_batch = 32;
        cl::LoaderStats st;
        const cl::LoadStatus rc = cl::load_expert_cache(f.items, cfg, m.ops, st);
        CHECK(rc == cl::LoadStatus::Ok);
        CHECK(all_bytes_match(f));
        CHECK(st.used_pipeline && !st.fell_back_sync);
        CHECK(st.items_loaded == 512);
        uint64_t sum = 0;
        for (const auto& it : f.items) sum += it.bytes;
        CHECK(st.bytes_loaded == sum);
        CHECK(st.workers == 4 && st.stage_slots == 8);
        // DMAs were issued in ascending file offset: the staging slot k%8 and the blob size say which item it was; check
        // the sizes follow the offset-sorted item order
        std::vector<size_t> sorted_bytes;
        {
            std::vector<const cl::LoadItem*> p;
            for (const auto& it : f.items) p.push_back(&it);
            std::stable_sort(p.begin(), p.end(), [](auto* a, auto* b) { return a->file_offset < b->file_offset; });
            for (auto* x : p) sorted_bytes.push_back(x->bytes);
        }
        CHECK(m.issue_bytes == sorted_bytes);
        CHECK(m.n_ev_create == 8 && m.n_ev_destroy == 8 && m.live_events.empty());   // events made once, reused, freed
        CHECK(!m.reused_pending_event);
        CHECK(m.max_pending <= 4);
        CHECK(m.n_alloc == 1 && m.n_free == 1 && m.allocs.empty());
        CHECK(m.n_stream_sync == 1);
        // sliding read-ahead: every pair once, in read order, at most `batch` a call; 4 calls first (128 / 32), then one
        // each time k reaches a multiple of 32
        size_t total = 0;
        bool small_calls = true;
        std::vector<Pair> flat;
        for (const auto& c : m.prefetch_calls) {
            total += c.size();
            small_calls = small_calls && c.size() <= 32 && !c.empty();
            flat.insert(flat.end(), c.begin(), c.end());
        }
        CHECK(total == 512 && small_calls);
        CHECK(m.prefetch_calls.size() == 16);
        std::vector<Pair> want;
        {
            std::vector<const cl::LoadItem*> p;
            for (const auto& it : f.items) p.push_back(&it);
            std::stable_sort(p.begin(), p.end(), [](auto* a, auto* b) { return a->file_offset < b->file_offset; });
            for (auto* x : p) want.emplace_back(x->layer, x->expert);
        }
        CHECK(flat == want);
        CHECK(m.prefetch_calls.size() >= 4 && m.prefetch_calls[0].size() == 32);
    }
    // the same with the plain memcpy path, the engine's default shape, and more rounds (races show up over repeats)
    for (int round = 0; round < 6; ++round) {
        Fixture f = make_fixture(300, 100 + (unsigned) round, round % 2 == 0, 1000, 70000);
        Mock m;
        cl::LoaderConfig cfg;   // 16 / 12 / 4 (M7-4: the default depth is 12 of 16 slots)
        cfg.use_nt = round % 3 != 0;
        cl::LoaderStats st;
        CHECK(cl::load_expert_cache(f.items, cfg, m.ops, st) == cl::LoadStatus::Ok);
        CHECK(all_bytes_match(f));
        CHECK(!m.reused_pending_event && m.max_pending <= (size_t) cfg.max_inflight);
        CHECK(m.n_alloc == m.n_free && m.n_ev_create == m.n_ev_destroy);
    }
    // a tie in file_offset keeps the caller's order (stable); fewer than 64 items use at most 2 workers
    {
        Fixture f = make_fixture(20, 7, false, 5000, 9000);
        for (size_t i = 0; i < f.items.size(); ++i) f.items[i].file_offset = i < 10 ? 0 : 1;
        Mock m;
        cl::LoaderConfig cfg;
        cfg.workers = 8;
        cl::LoaderStats st;
        CHECK(cl::load_expert_cache(f.items, cfg, m.ops, st) == cl::LoadStatus::Ok);
        CHECK(all_bytes_match(f));
        CHECK(st.workers <= 2);
        std::vector<size_t> want;
        for (const auto& it : f.items) want.push_back(it.bytes);   // already offset 0 x10 then 1 x10: caller order
        CHECK(m.issue_bytes == want);
    }
    // fewer items than the in-flight depth, one item, none
    {
        Fixture f = make_fixture(3, 9, true, 100, 300);
        Mock m;
        cl::LoaderStats st;
        CHECK(cl::load_expert_cache(f.items, cl::LoaderConfig{}, m.ops, st) == cl::LoadStatus::Ok);
        CHECK(all_bytes_match(f));
        Fixture g = make_fixture(1, 10, false, 64, 64);
        Mock m2;
        CHECK(cl::load_expert_cache(g.items, cl::LoaderConfig{}, m2.ops, st) == cl::LoadStatus::Ok);
        CHECK(all_bytes_match(g));
        Mock m3;
        const std::vector<cl::LoadItem> none;
        CHECK(cl::load_expert_cache(none, cl::LoaderConfig{}, m3.ops, st) == cl::LoadStatus::Ok);
        CHECK(m3.n_alloc == 0 && m3.copies == 0);
    }
    // alloc_host fails: the caller is told to use the blocking fill, nothing was touched
    {
        Fixture f = make_fixture(40, 11, true, 2000, 4000);
        Mock m;
        m.fail_alloc = 1;
        cl::LoaderStats st;
        CHECK(cl::load_expert_cache(f.items, cl::LoaderConfig{}, m.ops, st) == cl::LoadStatus::FallbackSync);
        CHECK(st.fell_back_sync && !st.used_pipeline);
        CHECK(m.n_ev_create == 0 && m.copies == 0 && m.n_alloc == 0);
        bool untouched = true;
        for (uint8_t b : f.vram) untouched = untouched && b == 0;
        CHECK(untouched);
    }
    // an event cannot be made: everything made so far is released, FallbackSync
    {
        Fixture f = make_fixture(40, 12, true, 2000, 4000);
        Mock m;
        m.fail_event_at = 5;
        cl::LoaderStats st;
        CHECK(cl::load_expert_cache(f.items, cl::LoaderConfig{}, m.ops, st) == cl::LoadStatus::FallbackSync);
        CHECK(m.n_alloc == 1 && m.n_free == 1 && m.allocs.empty());
        CHECK(m.n_ev_destroy == 4 && m.live_events.empty());   // the four made before the failed one
        CHECK(m.copies == 0);
    }
    // a DMA fails midway: Error, the workers end, nothing leaks (several fail points, incl. the first copy and one while
    // the ring is full)
    for (int fail_at : {1, 2, 9, 17, 100, 499}) {
        Fixture f = make_fixture(500, 13, true, 3000, 20000);
        Mock m;
        m.fail_copy_at = fail_at;
        cl::LoaderConfig cfg;
        cfg.stage_slots = 8; cfg.max_inflight = 4; cfg.workers = 4;
        cl::LoaderStats st;
        CHECK(cl::load_expert_cache(f.items, cfg, m.ops, st) == cl::LoadStatus::Error);
        CHECK(!st.used_pipeline);
        CHECK(m.n_alloc == 1 && m.n_free == 1 && m.allocs.empty());
        CHECK(m.n_ev_create == m.n_ev_destroy && m.live_events.empty());
        CHECK(m.copies == fail_at);
    }
}

// ---- 2. b70_startup_policy ------------------------------------------------------------------------------------------

void test_startup_policy() {
    namespace sp = archi_own::b70_startup;
    set_env("ARCHI_OWN_STARTUP_POLICY", nullptr);
    CHECK(sp::enabled());
    set_env("ARCHI_OWN_STARTUP_POLICY", "1");
    CHECK(sp::enabled());
    set_env("ARCHI_OWN_STARTUP_POLICY", "0");
    CHECK(!sp::enabled());
    set_env("ARCHI_OWN_STARTUP_POLICY", nullptr);

    CHECK(sp::is_arc_pro_b70("Intel(R) Arc(TM) Pro B70 Graphics"));
    CHECK(sp::is_arc_pro_b70("INTEL ARC PRO b70"));
    CHECK(!sp::is_arc_pro_b70("Intel(R) Arc(TM) A770 Graphics"));
    CHECK(!sp::is_arc_pro_b70("NVIDIA GeForce RTX 4070"));
    CHECK(!sp::is_arc_pro_b70("B70 something"));   // not Intel
    CHECK(!sp::is_arc_pro_b70(""));

    const char* b70 = "Intel(R) Arc(TM) Pro B70 Graphics";
    const char* rtx = "NVIDIA GeForce RTX 4070";
    auto hc = sp::hc_q8_policy(b70, false, false);
    CHECK(hc && hc->use_q8 && hc->fuse_q8_1);
    CHECK(!sp::hc_q8_policy(rtx, false, false));
    CHECK(!sp::hc_q8_policy(b70, true, false));    // ARCHI_HC_Q8 set: the operator's
    CHECK(!sp::hc_q8_policy(b70, false, true));    // ARCHI_HC_Q8_FUSE set
    CHECK(sp::fetch_blobs_wg_policy(b70, false) && *sp::fetch_blobs_wg_policy(b70, false) == 18);
    CHECK(!sp::fetch_blobs_wg_policy(b70, true));
    CHECK(!sp::fetch_blobs_wg_policy(rtx, false));
    CHECK(sp::graph_branch_policy(b70, false) && *sp::graph_branch_policy(b70, false) == false);
    CHECK(!sp::graph_branch_policy(b70, true));
    CHECK(!sp::graph_branch_policy(rtx, false));
    // the qwen4exp IQ3_S shape: 362; another shape / type / device / env override: time it
    auto r = sp::mmq_int8_rows_below_policy(b70, 21, 23, 2560, 640, false);
    CHECK(r && *r == 362);
    CHECK(sp::mmq_int8_rows_below_policy(b70, 18, 18, 2560, 640, false));       // the IQ3_XXS pack, same shape
    CHECK(!sp::mmq_int8_rows_below_policy(b70, 21, 23, 2048, 640, false));      // other n_embd
    CHECK(!sp::mmq_int8_rows_below_policy(b70, 21, 23, 2560, 512, false));      // other n_ff
    CHECK(!sp::mmq_int8_rows_below_policy(b70, 10, 23, 2560, 640, false));      // Q2_K gate/up
    CHECK(!sp::mmq_int8_rows_below_policy(b70, 21, 12, 2560, 640, false));      // Q4_K down
    CHECK(!sp::mmq_int8_rows_below_policy(b70, 21, 23, 2560, 640, true));       // ARCHI_PREFILL_MMQ set
    CHECK(!sp::mmq_int8_rows_below_policy(rtx, 21, 23, 2560, 640, false));
    // ARCHI_OWN_STARTUP_POLICY=0 turns every one off
    set_env("ARCHI_OWN_STARTUP_POLICY", "0");
    CHECK(!sp::hc_q8_policy(b70, false, false));
    CHECK(!sp::fetch_blobs_wg_policy(b70, false));
    CHECK(!sp::graph_branch_policy(b70, false));
    CHECK(!sp::mmq_int8_rows_below_policy(b70, 21, 23, 2560, 640, false));
    set_env("ARCHI_OWN_STARTUP_POLICY", nullptr);
}

// ---- 3. expert_profile_io -------------------------------------------------------------------------------------------

std::string temp_file(const char* tag) {
    static int n = 0;
    return (fs::temp_directory_path() / ("p7_runtime_test_" + std::string(tag) + "_" + std::to_string(++n) + "_" +
                                          std::to_string((unsigned long long) std::random_device{}()) + ".tmp")).string();
}

std::vector<char> slurp(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
void spit(const std::string& p, const std::vector<char>& b) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(b.data(), (std::streamsize) b.size());
}

void test_profile_io() {
    namespace ep = archi_own::expert_profile;
    const int64_t NL = 6, NE = 8;
    ep::Ranked ranked = {{2, 3}, {0, 0}, {5, 7}, {1, 4}, {3, 3}};
    const std::string path = temp_file("prof");
    std::string err;
    CHECK(ep::write(path, NL, NE, ranked, err));
    CHECK(!fs::exists(path + ".tmp"));   // renamed, not left behind
    ep::Ranked back;
    int64_t slots = 0;
    CHECK(ep::read(path, NL, NE, back, slots, err));
    CHECK(back == ranked && slots == (int64_t) ranked.size());

    // wrong version
    {
        std::vector<char> b = slurp(path);
        b[4] = 2;
        const std::string p2 = temp_file("ver");
        spit(p2, b);
        ep::Ranked r2;
        err.clear();
        CHECK(!ep::read(p2, NL, NE, r2, slots, err));
        CHECK(err.find("read_expert_profile:") == 0 && err.find("version 2") != std::string::npos);
        fs::remove(p2);
    }
    // wrong magic
    {
        std::vector<char> b = slurp(path);
        b[0] = 'X';
        const std::string p2 = temp_file("magic");
        spit(p2, b);
        ep::Ranked r2;
        err.clear();
        CHECK(!ep::read(p2, NL, NE, r2, slots, err) && err.find("does not start with STRP") != std::string::npos);
        fs::remove(p2);
    }
    // another model's shape
    {
        ep::Ranked r2;
        err.clear();
        CHECK(!ep::read(path, NL + 1, NE, r2, slots, err));
        CHECK(err.find("different artifact") != std::string::npos);
        err.clear();
        CHECK(!ep::read(path, NL, NE * 2, r2, slots, err));
    }
    // truncated: inside the header, and inside the ranked list
    {
        std::vector<char> b = slurp(path);
        const std::string p2 = temp_file("trunc");
        spit(p2, std::vector<char>(b.begin(), b.begin() + 10));
        ep::Ranked r2;
        err.clear();
        CHECK(!ep::read(p2, NL, NE, r2, slots, err) && err.find("too short") != std::string::npos);
        spit(p2, std::vector<char>(b.begin(), b.begin() + 24 + 2 * 4));   // header 24 bytes + 2 of 5 pairs' 4 bytes
        err.clear();
        CHECK(!ep::read(p2, NL, NE, r2, slots, err) && err.find("truncated") != std::string::npos);
        fs::remove(p2);
    }
    CHECK(!ep::read(path + ".missing", NL, NE, back, slots, err) && err.find("cannot open") != std::string::npos);
    // a pair out of range is refused on write
    {
        ep::Ranked bad = {{0, 0}, {NL, 0}};
        err.clear();
        CHECK(!ep::write(temp_file("bad"), NL, NE, bad, err) && err.find("out of range") != std::string::npos);
        CHECK(!ep::write(temp_file("bad"), 70000, NE, ranked, err));
    }
    fs::remove(path);

    // rank_learned: resident first, then hotter, then earlier in `prior`, then by index; every pair once
    {
        const int64_t L = 2, E = 4;   // pairs 0..7 = (layer*4 + expert)
        std::vector<uint8_t> resident = {0, 0, 1, 0, 0, 0, 0, 1};     // 2 and 7 resident
        std::vector<double> heat = {5, 5, 1, 9, 0, 0, 0, 2};          // 0 and 1 tie at 5; 3 is hottest non-resident
        ep::Ranked prior = {{1, 0}, {0, 1}};                           // (1,0)=idx4 earlier than (0,1)=idx1
        const ep::Ranked out = ep::rank_learned(L, E, resident, heat, prior);
        CHECK(out.size() == 8);
        auto idx = [&](size_t r) { return (int64_t) out[r].first * E + out[r].second; };
        // resident: 7 (heat 2) and 2 (heat 1): hotter first -> 7, 2; then 3 (9); then 0 vs 1 tie at 5: prior ranks (0,1)
        // (rank 1) after (1,0) only for idx 4, so between idx 0 and 1: 1 is in prior, 0 is not -> 1 first; then 0;
        // then heat 0: idx 4 (in prior) before 5, 6
        CHECK(idx(0) == 7 && idx(1) == 2 && idx(2) == 3 && idx(3) == 1 && idx(4) == 0 && idx(5) == 4);
        CHECK(idx(6) == 5 && idx(7) == 6);
        std::set<int64_t> seen;
        for (size_t r = 0; r < out.size(); ++r) seen.insert(idx(r));
        CHECK(seen.size() == 8);
        // shorter resident / heat vectors count as 0; with nothing known the order is the index order (stable)
        const ep::Ranked flat = ep::rank_learned(L, E, {}, {}, {});
        bool in_order = true;
        for (size_t r = 0; r < flat.size(); ++r) in_order = in_order && (int64_t) flat[r].first * E + flat[r].second == (int64_t) r;
        CHECK(in_order);
        // a duplicate / out-of-range prior entry does not break it: the first listing wins
        const ep::Ranked dup = ep::rank_learned(L, E, {}, {}, {{1, 1}, {1, 1}, {9, 9}, {0, 3}});
        CHECK(dup.size() == 8 && dup[0] == Pair(1, 1) && dup[1] == Pair(0, 3));
    }
}

// ---- 4. conversation_memory_win -------------------------------------------------------------------------------------

void test_conversation_memory() {
    namespace cm = archi_own::conv_mem;
    // the operator's cap
    int64_t mib = -1;
    std::string err;
    CHECK(cm::parse_limit_mib(nullptr, mib, err) && mib == 0);
    CHECK(cm::parse_limit_mib("", mib, err) && mib == 0);
    CHECK(cm::parse_limit_mib("0", mib, err) && mib == 0);
    CHECK(cm::parse_limit_mib("65536", mib, err) && mib == 65536);
    CHECK(!cm::parse_limit_mib("-1", mib, err) && err.find("ARCHI_MEMORY_LIMIT_MIB") != std::string::npos);
    CHECK(!cm::parse_limit_mib("12x", mib, err));
    CHECK(!cm::parse_limit_mib("abc", mib, err));
    CHECK(!cm::parse_limit_mib(" 5", mib, err));
    CHECK(!cm::parse_limit_mib("9223372036854775807", mib, err));   // MiB that overflow bytes
    cm::set_limit_bytes(123);
    CHECK(cm::limit_bytes() == 123);
    cm::set_limit_bytes(0);

    // admission: unknown telemetry is never admitted; no overflow
    CHECK(!cm::admit(std::nullopt, 0, 0));
    CHECK(cm::admit(1000, 400, 600));
    CHECK(!cm::admit(1000, 401, 600));
    CHECK(!cm::admit(500, 0, 600));                       // below the floor already
    CHECK(!cm::admit(1000, UINT64_MAX, 1));
    CHECK(cm::admit(UINT64_MAX, UINT64_MAX - 1, 1));
    CHECK(cm::admit(0, 0, 0));

    // Windows combination (pure)
    cm::WinStatus w;
    w.avail_phys = 8ull << 30; w.total_phys = 16ull << 30; w.avail_commit = 20ull << 30; w.total_commit = 40ull << 30;
    auto r = cm::combine_windows(w, 0);
    CHECK(r && r->available == (8ull << 30) && r->source == cm::Source::meminfo && r->current == (8ull << 30));
    r = cm::combine_windows(w, 12ull << 30);              // cap 12, in use 8 -> room 4
    CHECK(r && r->available == (4ull << 30) && r->source == cm::Source::flag && r->limit == (12ull << 30));
    r = cm::combine_windows(w, 100ull << 30);             // a cap far above: not the smallest term
    CHECK(r && r->available == (8ull << 30) && r->source == cm::Source::meminfo);
    r = cm::combine_windows(w, 4ull << 30);               // cap below use: no room
    CHECK(r && r->available == 0 && r->source == cm::Source::flag);
    r = cm::combine_windows(w, 16ull << 30);              // cap 16, room 8 == available: a tie goes to the cap
    CHECK(r && r->source == cm::Source::flag && r->available == (8ull << 30));
    w.avail_commit = 3ull << 30;                           // the commit limit runs out first
    r = cm::combine_windows(w, 0);
    CHECK(r && r->available == (3ull << 30) && r->limit == w.total_commit && r->current == (37ull << 30));
    w.total_phys = 1; w.avail_phys = 2;                    // not a sample we can trust
    CHECK(!cm::combine_windows(w, 0));

    // fixtures: /proc/meminfo text through the same parser the Linux path uses
    {
        std::istringstream ok("MemTotal:       16000000 kB\nMemFree: 1 kB\nMemAvailable:    8000000 kB\n");
        auto v = cm::parse_mem_available(ok);
        CHECK(v && *v == 8000000ull * 1024);
        std::istringstream missing("MemTotal: 16000000 kB\n");
        CHECK(!cm::parse_mem_available(missing));
        std::istringstream dup("MemAvailable: 1 kB\nMemAvailable: 2 kB\n");
        CHECK(!cm::parse_mem_available(dup));
        std::istringstream extra("MemAvailable: 1 kB extra\n");
        CHECK(!cm::parse_mem_available(extra));
        std::istringstream unit("MemAvailable: 1 MB\n");
        CHECK(!cm::parse_mem_available(unit));
        std::istringstream big("MemAvailable: 18446744073709551615 kB\n");
        CHECK(!cm::parse_mem_available(big));
        std::istringstream bad("MemAvailable: x kB\n");
        CHECK(!cm::parse_mem_available(bad));
    }
    {   // a fixture directory: meminfo only (no cgroup mount) -> MemAvailable; with a cap -> the cap's room
        const fs::path dir = fs::temp_directory_path() / ("p7_runtime_test_dir_" + std::to_string((unsigned long long) std::random_device{}()));
        fs::create_directories(dir);
        {
            std::ofstream mi(dir / "meminfo");
            mi << "MemTotal:       16777216 kB\nMemAvailable:    8388608 kB\n";   // 16 GiB / 8 GiB
        }
        cm::ProbePaths paths;
        paths.meminfo = (dir / "meminfo").string();
        paths.self_cgroup = (dir / "no_such_cgroup_file").string();
        paths.cgroup_root = (dir / "no_such_root").string();
        auto s = cm::sample_from_files(paths, 0);
        CHECK(s && s->available == (8ull << 30) && s->source == cm::Source::meminfo && s->limit == (16ull << 30));
        s = cm::sample_from_files(paths, 12ull << 30);   // in use 8 GiB, cap 12 -> 4 GiB
        CHECK(s && s->available == (4ull << 30) && s->source == cm::Source::flag);
        s = cm::sample_from_files(paths, 64ull << 30);
        CHECK(s && s->available == (8ull << 30) && s->source == cm::Source::meminfo);
        paths.meminfo = (dir / "absent").string();
        CHECK(!cm::sample_from_files(paths, 0));
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
}

// ---- 5. serve_protocol_b70 ------------------------------------------------------------------------------------------

void test_serve_protocol() {
    namespace sv = archi_own::serve_proto;
    std::vector<int32_t> ids;
    std::string err;
    CHECK(sv::parse_token_ids("1,2,3", ids, err) && ids == std::vector<int32_t>({1, 2, 3}));
    CHECK(sv::parse_token_ids("1 2\t3\n4", ids, err) && ids == std::vector<int32_t>({1, 2, 3, 4}));
    CHECK(sv::parse_token_ids(" , 7 ,, 8, ", ids, err) && ids == std::vector<int32_t>({7, 8}));
    CHECK(sv::parse_token_ids("0,2147483647", ids, err) && ids.size() == 2 && ids[1] == 2147483647);
    CHECK(!sv::parse_token_ids("", ids, err) && err == "token list was empty" && ids.empty());
    CHECK(!sv::parse_token_ids(" ,\t, ", ids, err) && err == "token list was empty");
    CHECK(!sv::parse_token_ids("1,-2,3", ids, err) && ids.empty() && err.find("invalid token id") == 0);
    CHECK(!sv::parse_token_ids("2147483648", ids, err));                 // overflow of int32
    CHECK(!sv::parse_token_ids("99999999999999999999", ids, err));
    CHECK(!sv::parse_token_ids("1,2x,3", ids, err) && ids.empty());
    CHECK(!sv::parse_token_ids("+5", ids, err));
    CHECK(!sv::parse_token_ids("1.5", ids, err));
    std::vector<int64_t> wide;
    CHECK(sv::parse_token_ids("5,6", wide, err) && wide == std::vector<int64_t>({5, 6}));

    // keys
    sv::SamplingSpec sp;
    CHECK(sp.temperature == 0.0f && sp.top_k == 20 && sp.ckpt == 1 && sp.cvec == 1 && sp.logprobs == -1);
    CHECK(sv::parse_sampling_kv("temperature", "0.7", sp, err) && sp.temperature > 0.69f && sp.temperature < 0.71f);
    CHECK(sv::parse_sampling_kv("top_p", "0.9", sp, err) && sp.top_p > 0.89f && sp.top_p < 0.91f);
    CHECK(sv::parse_sampling_kv("top_k", "40", sp, err) && sp.top_k == 40);
    CHECK(sv::parse_sampling_kv("min_p", "0.05", sp, err) && sp.min_p > 0.049f && sp.min_p < 0.051f);
    CHECK(sv::parse_sampling_kv("penalty_repeat", "1.1", sp, err) && sp.penalty_repeat > 1.09f);
    CHECK(sv::parse_sampling_kv("penalty_freq", "0.5", sp, err) && sp.penalty_freq == 0.5f);
    CHECK(sv::parse_sampling_kv("penalty_present", "0.25", sp, err) && sp.penalty_present == 0.25f);
    CHECK(sv::parse_sampling_kv("penalty_last_n", "64", sp, err) && sp.penalty_last_n == 64);
    CHECK(sv::parse_sampling_kv("seed", "18446744073709551615", sp, err) && sp.seed == 18446744073709551615ull);
    CHECK(sv::parse_sampling_kv("ckpt", "0", sp, err) && sp.ckpt == 0);
    CHECK(sv::parse_sampling_kv("ckpt", "7", sp, err) && sp.ckpt == 1);
    CHECK(sv::parse_sampling_kv("cvec", "0", sp, err) && sp.cvec == 0);
    CHECK(sv::parse_sampling_kv("pin", "-5", sp, err) && sp.pin == 0);   // never negative
    CHECK(sv::parse_sampling_kv("pin", "128", sp, err) && sp.pin == 128);
    CHECK(sv::parse_sampling_kv("logprobs", "99", sp, err) && sp.logprobs == 20);   // clamped to 0..20
    CHECK(sv::parse_sampling_kv("logprobs", "-9", sp, err) && sp.logprobs == -1);
    CHECK(sv::parse_sampling_kv("logprobs", "5", sp, err) && sp.logprobs == 5);
    CHECK(sv::parse_sampling_kv("pcie_frac", "1.5", sp, err) && sp.pcie_frac == 1.0 && sp.pcie_set);
    CHECK(sv::parse_sampling_kv("pcie_frac", "-0.5", sp, err) && sp.pcie_frac == 0.0);
    CHECK(sv::parse_sampling_kv("spec_min_p", "2", sp, err) && sp.spec_min_p == 1.0 && sp.minp_rule);
    CHECK(sv::parse_sampling_kv("aux_cpus", "5", sp, err) && sp.aux_cpus == 1);
    CHECK(sv::parse_sampling_kv("aux_cpus", "0", sp, err) && sp.aux_cpus == 0);
    CHECK(sv::parse_sampling_kv("logit_bias", "5:1.5", sp, err) && sp.logit_bias == "5:1.5" && sp.logit_bias_present);
    CHECK(sv::parse_sampling_kv("img_keys", "ff,10", sp, err) && sp.img_keys == std::vector<uint64_t>({255, 16}));
    CHECK(sv::parse_sampling_kv("img_keys", "ff,zz", sp, err) && sp.img_keys.empty());   // any bad entry empties the list
    err.clear();
    CHECK(!sv::parse_sampling_kv("no_such_key", "1", sp, err) && err == "unknown key: no_such_key");

    // a request line's keys: stops at the first token without '=', unknown keys skipped
    {
        sv::SamplingSpec s2;
        const char* line = "temperature=0.5 bogus=1 top_k=8 1,2,3";
        const char* rest = sv::parse_request_keys(line, s2);
        CHECK(s2.top_k == 8 && s2.temperature > 0.49f && s2.temperature < 0.51f);
        CHECK(std::strcmp(rest, "1,2,3") == 0);
        sv::SamplingSpec s3;
        const char* end = sv::parse_request_keys("  seed=9  ", s3);
        CHECK(s3.seed == 9 && *end == '\0');
    }

    // reply lines
    CHECK(sv::format_ready(262144) == "READY 262144 stop\n");
    CHECK(sv::format_resume(42) == "RESUME 42\n");
    CHECK(sv::format_pp(512, 1024, 250.0, 0) == "PP 512 1024 250 2048.0\n");
    CHECK(sv::format_pp(10, 20, 0.0, 0) == "PP 10 20 0 0.0\n");
    {
        sv::DoneFields d;
        d.generated = 100; d.prompt = 200; d.prompt_ms = 12.34; d.decode_ms = 567.89; d.finish = "stop";
        d.draft_accepted = 3; d.draft_offered = 5; d.reused = 7; d.hits = 11; d.lookups = 13;
        d.ram_blobs = 17; d.file_blobs = 19; d.file_mb = 2.5; d.prompt_read = 23; d.offloaded = 29;
        CHECK(sv::format_done_line(d) == "DONE 100 200 12.3 567.9 stop 3 5 7 11 13 17 19 2.5 23 29\n");
        d.with_chain = true;
        d.chain_accepted = 1; d.chain_offered = 2; d.suffix_accepted = 3; d.suffix_offered = 4; d.windows = 5;
        CHECK(sv::format_done_line(d) == "DONE 100 200 12.3 567.9 stop 3 5 7 11 13 17 19 2.5 23 29 1 2 3 4 5\n");
        sv::DoneFields z;
        CHECK(sv::format_done_line(z) == "DONE 0 0 0.0 0.0 length 0 0 0 0 0 0 0 0.0 0 0\n");
    }
}

void test_qgear2_h_cli_and_committed_routing() {
    // 1. ArcHitecture-H CLI `--mtp-adaptive-window auto|on|off|b70` parsing & rejection
    namespace cli = archi_own::cli;
    {
        cli::Options o;
        bool ht = false, hl = false;
        const char* argv_def[] = {"architec", "--serve"};
        CHECK(cli::parse_cli_args(2, argv_def, o, ht, hl).status == cli::ParseResult::Status::ok);
        CHECK(o.mtp_adaptive_window == "auto");
    }
    for (const auto& [arg, exp] : std::vector<std::pair<const char*, const char*>>{
             {"auto", "auto"}, {"on", "on"}, {"1", "on"}, {"off", "off"}, {"0", "off"}, {"b70", "b70"}}) {
        cli::Options o;
        bool ht = false, hl = false;
        const char* argv[] = {"architec", "--mtp-adaptive-window", arg};
        CHECK(cli::parse_cli_args(3, argv, o, ht, hl).status == cli::ParseResult::Status::ok);
        CHECK(o.mtp_adaptive_window == exp);
    }
    {
        cli::Options o;
        bool ht = false, hl = false;
        const char* argv_bad[] = {"architec", "--mtp-adaptive-window", "invalid_mode"};
        CHECK(cli::parse_cli_args(3, argv_bad, o, ht, hl).status == cli::ParseResult::Status::error);
    }

    // 2. Committed-only L1 routing invariance: `add_routing_counts(..., rows = a + 1)` must never count rejected drafts
    namespace vp = archi_own::verify_planner_b70;
    constexpr int64_t kNL = 2, kNE = 16, kK = 2;
    constexpr int kMaxT = 4, kLastT = 4;
    std::vector<int32_t> h_route((size_t) (kNL * kMaxT * kK), 0);
    // Layer 0: committed rows 0,1 route experts {1,2} & {3,4}; rejected rows 2,3 route {10,11} & {12,13}
    auto set_row = [&](int64_t l, int t, int32_t e0, int32_t e1) {
        const size_t base = ((size_t) l * (size_t) kMaxT + (size_t) t) * (size_t) kK;
        h_route[base + 0] = e0;
        h_route[base + 1] = e1;
    };
    set_row(0, 0, 1, 2);
    set_row(0, 1, 3, 4);
    set_row(0, 2, 10, 11);
    set_row(0, 3, 12, 13);
    set_row(1, 0, 5, 6);
    set_row(1, 1, 5, 7);
    set_row(1, 2, 14, 15);
    set_row(1, 3, 14, 15);

    std::vector<float> usage((size_t) (kNL * kNE), 0.0f);
    const int accepted = 1;  // a = 1 -> committed rows = a + 1 = 2 (rows 0 and 1 only)
    vp::add_routing_counts(h_route.data(), true, 0, kNL, kMaxT, kK, kLastT, usage.data(), kNE, accepted + 1);
    CHECK(usage[1] == 1.0f && usage[2] == 1.0f && usage[3] == 1.0f && usage[4] == 1.0f);
    CHECK(usage[10] == 0.0f && usage[11] == 0.0f && usage[12] == 0.0f && usage[13] == 0.0f);
    CHECK(usage[kNE + 5] == 2.0f && usage[kNE + 6] == 1.0f && usage[kNE + 7] == 1.0f);
    CHECK(usage[kNE + 14] == 0.0f && usage[kNE + 15] == 0.0f);
}

}  // namespace

int main() {
    test_loader();
    test_startup_policy();
    test_profile_io();
    test_conversation_memory();
    test_serve_protocol();
    test_qgear2_h_cli_and_committed_routing();
    std::printf("p7_runtime_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
