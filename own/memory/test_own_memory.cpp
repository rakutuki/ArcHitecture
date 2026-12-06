// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/test_own_memory.cpp - ArcHitecture M3-1: unit test of HostArenaPager and the expert cache planner.
// Host only, no GPU, no model: a temp file stands in for experts.bin.  Exit 0 = all checks passed.
#include "memory/expert_cache_planner.hpp"
#include "memory/host_arena_pager.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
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

using archi_own::HostArenaPager;
using archi_own::PlannerInput;
using archi_own::PlannerResult;
using Pair = std::pair<int32_t, int32_t>;
using Range = HostArenaPager::Range;

std::string temp_path() {
    static int n = 0;
    return (std::filesystem::temp_directory_path() / ("own_memory_test_" + std::to_string(++n) + ".bin")).string();
}

bool write_file(const std::string& path, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    std::vector<char> buf(bytes);
    for (size_t i = 0; i < bytes; ++i) buf[i] = (char) (uint8_t) (i * 31u + 7u);
    f.write(buf.data(), (std::streamsize) bytes);
    return (bool) f;
}

// ---- HostArenaPager ----------------------------------------------------------------------------------------------------

void test_pager() {
    constexpr uint64_t kExpected = 1u << 20;   // 1 MiB of "experts"
    constexpr uint64_t kMaxBlob = 4096;
    const std::string path = temp_path();
    CHECK(write_file(path, (size_t) kExpected));

    {   // open / size validation
        HostArenaPager p;
        std::string err;
        CHECK(!p.is_open());
        CHECK(p.at(0, 1) == nullptr);
        CHECK(p.open(path, kExpected, kMaxBlob, err));
        CHECK(p.is_open());
        CHECK(p.mapped_bytes() == kExpected);
        CHECK(p.base() != nullptr);
        CHECK(p.base()[0] == 7 && p.base()[1] == (uint8_t) (31 + 7));

        // at(): bounds
        CHECK(p.at(0, kExpected) == p.base());
        CHECK(p.at(kExpected - 16, 16) == p.base() + kExpected - 16);
        CHECK(p.at(kExpected - 16, 17) == nullptr);
        CHECK(p.at(kExpected, 0) == p.base() + kExpected);
        CHECK(p.at(kExpected + 1, 0) == nullptr);
        CHECK(p.at(~0ull, 2) == nullptr);              // off + len must not wrap
        CHECK(p.at(8, ~0ull) == nullptr);

        // prefetch_ranges: advisory, must not crash on odd input (empty, past the end, zero length, overlapping)
        p.prefetch_ranges({});
        p.prefetch_ranges({Range{0, 100}, Range{50, 100}, Range{kExpected - 10, 1000}, Range{kExpected * 2, 5}, Range{7, 0}});

        // apply_pin_budget: a small budget of ranked ranges
        archi_own::PinStats st;
        const std::vector<Range> ranked = {Range{0, 8192}, Range{65536, 8192}, Range{kExpected * 2, 4096}};
        CHECK(p.apply_pin_budget(ranked, 12288, 0, true, st));
        CHECK(st.requested_bytes > 0 && st.requested_bytes <= 12288 + 2 * 4096);   // clipped to the budget, whole pages
        CHECK(st.locked_bytes <= st.requested_bytes);
        CHECK(st.os_avail_before > 0);
        if (st.locked_bytes > 0) CHECK(st.ranges_locked >= 1);
        // budget 0: nothing locked, still ok (the working set is trimmed on request)
        CHECK(p.apply_pin_budget(ranked, 0, 0, true, st));
        CHECK(st.requested_bytes == 0 && st.locked_bytes == 0 && st.ranges_locked == 0);
        // an OS headroom no machine has: the same
        CHECK(p.apply_pin_budget(ranked, 1u << 20, ~0ull / 2, false, st));
        CHECK(st.locked_bytes == 0);
        CHECK(!st.trimmed_ws);
        // empty ranking
        CHECK(p.apply_pin_budget({}, 1u << 20, 0, false, st));
        CHECK(st.requested_bytes == 0);

        p.close();
        CHECK(!p.is_open());
        CHECK(p.base() == nullptr);
        CHECK(p.mapped_bytes() == 0);
        CHECK(p.at(0, 1) == nullptr);
        archi_own::PinStats st2;
        CHECK(!p.apply_pin_budget(ranked, 4096, 0, false, st2));   // not open
        p.close();                                                  // twice is harmless
    }
    {   // the expected size or expected + one blob is accepted; any other size is refused
        HostArenaPager p;
        std::string err;
        CHECK(!p.open(path, kExpected + 1, kMaxBlob, err));
        CHECK(!err.empty());
        CHECK(!p.is_open());
        CHECK(!p.open(path, kExpected * 2, kMaxBlob, err));
        CHECK(p.open(path, kExpected - kMaxBlob, kMaxBlob, err));   // file == expected + max_blob
        CHECK(p.mapped_bytes() == kExpected);
        CHECK(!p.open(path + ".missing", kExpected, kMaxBlob, err));
        CHECK(!p.is_open());
    }

    // merge_pages: sort, 4 KiB alignment, merge touching and overlapping ranges, clip to the limit
    {
        const auto m = HostArenaPager::merge_pages({Range{8192, 100}, Range{0, 10}, Range{4000, 200}, Range{100, 5}}, 1u << 20);
        // [0,10) + [100,105) + [4000,4200) -> pages [0,8192); [8192,8292) -> page [8192,12288): all touching -> one run
        CHECK(m.size() == 1);
        CHECK(m.size() == 1 && m[0].first == 0 && m[0].second == 12288);
        const auto g = HostArenaPager::merge_pages({Range{0, 1}, Range{16384, 1}}, 1u << 20);
        CHECK(g.size() == 2);
        CHECK(g.size() == 2 && g[0] == Range(0, 4096) && g[1] == Range(16384, 4096));
        const auto c = HostArenaPager::merge_pages({Range{5000, 1u << 20}, Range{2u << 20, 10}, Range{9, 0}}, 8192);
        CHECK(c.size() == 1);
        CHECK(c.size() == 1 && c[0].first == 4096 && c[0].second == 4096);   // clipped to the limit, the others dropped
        CHECK(HostArenaPager::merge_pages({}, 4096).empty());
    }
    std::filesystem::remove(path);
}

// ---- ExpertCachePlanner ------------------------------------------------------------------------------------------------

PlannerInput make_input() {
    PlannerInput in;
    in.n_expert = 8;
    in.layer_blob_bytes = {1000, 2000, 3000};   // 3 layers; aligned to 256: 1024, 2048, 3072
    for (int e = 0; e < 8; ++e)
        for (int l = 0; l < 3; ++l) in.profile.emplace_back(l, e);   // 24 pairs, hottest first
    in.free_vram_bytes = 170000;   // cap = 170000 - 102400 - 51200 = 16400 B: 8 of the 24 pairs
    in.vram_reserve_bytes = 100 * 1024;
    in.min_headroom_bytes = 50 * 1024;
    in.requested_budget_bytes = 1u << 30;
    return in;
}

void test_planner() {
    {   // headroom math: predicted free VRAM stays at or above reserve + headroom
        PlannerInput in = make_input();
        PlannerResult r = archi_own::plan_expert_cache(in);
        std::string err;
        CHECK(archi_own::verify_plan(in, r, err));
        CHECK(r.clamped_by_vram);
        CHECK(r.cap_bytes == in.free_vram_bytes - in.vram_reserve_bytes - in.min_headroom_bytes);
        CHECK(r.planned_vram_bytes <= r.cap_bytes);
        CHECK(r.predicted_free_bytes >= in.vram_reserve_bytes + in.min_headroom_bytes);
        CHECK(r.predicted_free_bytes == in.free_vram_bytes - r.planned_vram_bytes);
        CHECK(r.vram_pairs.size() == 8 && r.non_vram_ranked.size() == 16);
        CHECK(r.sized_slots.size() == r.vram_pairs.size());
        CHECK(r.vram_pairs.size() + r.non_vram_ranked.size() == 24);
        // slots are the unaligned blob of the pair's layer, in rank order
        for (size_t i = 0; i < r.vram_pairs.size(); ++i)
            CHECK(r.sized_slots[i] == (int64_t) in.layer_blob_bytes[(size_t) r.vram_pairs[i].first]);
        CHECK(r.vram_pairs.front() == Pair(0, 0));
        // the rank order is kept: the first pair that does not fit ends the VRAM share
        const Pair last_vram = r.vram_pairs.back();
        const Pair first_non = r.non_vram_ranked.front();
        size_t rv = 0, rn = 0;
        for (size_t i = 0; i < in.profile.size(); ++i) {
            if (in.profile[i] == last_vram) rv = i;
            if (in.profile[i] == first_non) rn = i;
        }
        CHECK(rn == rv + 1);
    }
    {   // a larger headroom plans fewer slots; headroom 0 allows the whole free VRAM beyond the reserve
        PlannerInput a = make_input(), b = make_input();
        b.min_headroom_bytes = 60000;   // cap 7600 B: 4 pairs
        a.min_headroom_bytes = 0;
        const PlannerResult ra = archi_own::plan_expert_cache(a), rb = archi_own::plan_expert_cache(b);
        CHECK(ra.vram_pairs.size() == 24 && rb.vram_pairs.size() == 4);
        CHECK(rb.predicted_free_bytes >= b.vram_reserve_bytes + b.min_headroom_bytes);
        CHECK(ra.predicted_free_bytes >= a.vram_reserve_bytes);
    }
    {   // the requested budget caps below the VRAM: not clamped by VRAM
        PlannerInput in = make_input();
        in.requested_budget_bytes = 5000;   // 1024 + 2048 fit (3072); + 3072 would make 6144
        const PlannerResult r = archi_own::plan_expert_cache(in);
        std::string err;
        CHECK(archi_own::verify_plan(in, r, err));
        CHECK(!r.clamped_by_vram);
        CHECK(r.vram_pairs.size() == 2);
        CHECK(r.planned_vram_bytes == 1024 + 2048);
        CHECK(r.non_vram_ranked.size() == 22);
    }
    {   // free VRAM below reserve + headroom: nothing in VRAM, everything ranked for the host
        PlannerInput in = make_input();
        in.free_vram_bytes = in.vram_reserve_bytes;
        const PlannerResult r = archi_own::plan_expert_cache(in);
        std::string err;
        CHECK(archi_own::verify_plan(in, r, err));
        CHECK(r.cap_bytes == 0 && r.vram_pairs.empty() && r.sized_slots.empty());
        CHECK(r.non_vram_ranked.size() == 24);
        CHECK(r.predicted_free_bytes == in.free_vram_bytes);
    }
    {   // duplicates and out-of-range pairs are dropped; vram_pairs and non_vram_ranked stay disjoint
        PlannerInput in = make_input();
        in.profile = {Pair(0, 0), Pair(0, 0), Pair(-1, 0), Pair(3, 0), Pair(0, 8), Pair(0, -1), Pair(1, 1), Pair(1, 1), Pair(2, 7)};
        in.requested_budget_bytes = 4000;   // (0,0)=1024, (1,1)=2048 fit; (2,7)=3072 does not
        const PlannerResult r = archi_own::plan_expert_cache(in);
        std::string err;
        CHECK(archi_own::verify_plan(in, r, err));
        CHECK(r.vram_pairs.size() == 2);
        CHECK(r.vram_pairs.size() == 2 && r.vram_pairs[0] == Pair(0, 0) && r.vram_pairs[1] == Pair(1, 1));
        CHECK(r.non_vram_ranked.size() == 1);
        CHECK(r.non_vram_ranked.size() == 1 && r.non_vram_ranked[0] == Pair(2, 7));
        std::set<Pair> v(r.vram_pairs.begin(), r.vram_pairs.end());
        bool disjoint = true;
        for (const Pair& p : r.non_vram_ranked) disjoint = disjoint && v.count(p) == 0;
        CHECK(disjoint);
    }
    {   // verify_plan rejects broken plans
        PlannerInput in = make_input();
        const PlannerResult good = archi_own::plan_expert_cache(in);
        std::string err;
        PlannerResult bad = good;
        bad.vram_pairs.push_back(bad.vram_pairs.front());
        bad.sized_slots.push_back(bad.sized_slots.front());
        CHECK(!archi_own::verify_plan(in, bad, err));
        CHECK(!err.empty());
        bad = good;
        bad.non_vram_ranked.push_back(bad.vram_pairs.front());
        CHECK(!archi_own::verify_plan(in, bad, err));
        bad = good;
        bad.non_vram_ranked.push_back(bad.non_vram_ranked.front());
        CHECK(!archi_own::verify_plan(in, bad, err));
        bad = good;
        bad.planned_vram_bytes = bad.cap_bytes + 1;
        CHECK(!archi_own::verify_plan(in, bad, err));
        bad = good;
        bad.sized_slots.pop_back();
        CHECK(!archi_own::verify_plan(in, bad, err));
        CHECK(archi_own::verify_plan(in, good, err));
    }
    {   // an empty profile and a zero budget are plans too
        PlannerInput in = make_input();
        in.profile.clear();
        PlannerResult r = archi_own::plan_expert_cache(in);
        std::string err;
        CHECK(archi_own::verify_plan(in, r, err) && r.vram_pairs.empty() && r.non_vram_ranked.empty());
        in = make_input();
        in.requested_budget_bytes = 0;
        r = archi_own::plan_expert_cache(in);
        CHECK(archi_own::verify_plan(in, r, err) && r.vram_pairs.empty() && r.non_vram_ranked.size() == 24);
    }
}

}  // namespace

int main() {
    test_pager();
    test_planner();
    std::printf("own_memory_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
