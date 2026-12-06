// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/expert_cache_planner.hpp - ArcHitecture M3-1: which ranked (layer, expert) pairs the VRAM expert cache
// holds under a byte cap, and which go to host memory.  Pure arithmetic, header only, C++20.
#pragma once

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace archi_own {

struct PlannerInput {
    uint64_t free_vram_bytes = 0;
    uint64_t vram_reserve_bytes = 0;
    uint64_t min_headroom_bytes = 0;
    uint64_t requested_budget_bytes = 0;
    std::vector<std::pair<int32_t, int32_t>> profile;   // ranked (layer, expert), hottest first
    std::vector<uint64_t> layer_blob_bytes;
    int64_t n_expert = 0;
};

struct PlannerResult {
    std::vector<int64_t> sized_slots;
    std::vector<std::pair<int32_t, int32_t>> vram_pairs;
    std::vector<std::pair<int32_t, int32_t>> non_vram_ranked;
    uint64_t cap_bytes = 0;
    uint64_t planned_vram_bytes = 0;
    uint64_t predicted_free_bytes = 0;
    bool clamped_by_vram = false;
};

namespace detail {
inline uint64_t align256(uint64_t b) { return (b + 255) / 256 * 256; }
inline bool pair_valid(const PlannerInput& in, const std::pair<int32_t, int32_t>& p) {
    return p.first >= 0 && (size_t) p.first < in.layer_blob_bytes.size() && p.second >= 0 && p.second < in.n_expert;
}
}  // namespace detail

/// Walks the ranking in order; the first pair that does not fit ends the VRAM share (rank order is kept: a colder,
/// smaller pair never jumps ahead).  Duplicate and out-of-range pairs are dropped.
inline PlannerResult plan_expert_cache(const PlannerInput& in) {
    PlannerResult r;
    const uint64_t reserve = in.vram_reserve_bytes + in.min_headroom_bytes;
    const uint64_t avail = in.free_vram_bytes > reserve ? in.free_vram_bytes - reserve : 0;
    r.cap_bytes = std::min(in.requested_budget_bytes, avail);
    r.clamped_by_vram = avail < in.requested_budget_bytes;

    std::set<std::pair<int32_t, int32_t>> seen;
    uint64_t used = 0;
    bool full = false;
    for (const auto& p : in.profile) {
        if (!detail::pair_valid(in, p) || !seen.insert(p).second) continue;
        const uint64_t blob = in.layer_blob_bytes[(size_t) p.first];
        const uint64_t b = detail::align256(blob);
        if (!full && used + b <= r.cap_bytes) {
            r.sized_slots.push_back((int64_t) blob);
            r.vram_pairs.push_back(p);
            used += b;
        } else {
            full = true;
            r.non_vram_ranked.push_back(p);
        }
    }
    r.planned_vram_bytes = used;
    r.predicted_free_bytes = in.free_vram_bytes > used ? in.free_vram_bytes - used : 0;
    return r;
}

inline bool verify_plan(const PlannerInput& in, const PlannerResult& res, std::string& err) {
    (void) in;
    std::set<std::pair<int32_t, int32_t>> v;
    for (const auto& p : res.vram_pairs)
        if (!v.insert(p).second) { err = "duplicate pair in vram_pairs"; return false; }
    std::set<std::pair<int32_t, int32_t>> n;
    for (const auto& p : res.non_vram_ranked) {
        if (!n.insert(p).second) { err = "duplicate pair in non_vram_ranked"; return false; }
        if (v.count(p)) { err = "pair in both vram_pairs and non_vram_ranked"; return false; }
    }
    if (res.planned_vram_bytes > res.cap_bytes) { err = "planned_vram_bytes exceeds cap_bytes"; return false; }
    if (res.sized_slots.size() != res.vram_pairs.size()) { err = "sized_slots and vram_pairs differ in length"; return false; }
    return true;
}

}  // namespace archi_own
