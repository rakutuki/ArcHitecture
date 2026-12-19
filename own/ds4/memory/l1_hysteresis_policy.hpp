// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/memory/l1_hysteresis_policy.hpp - Pure C++20 Dynamic L1 promotion hysteresis,
// cooldown, and per-round capped priority selection helpers (zero SYCL / external deps).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace archi_own::ds4_l1_policy {

struct L1HysteresisConfig {
    uint32_t promote_hits = 2u;             // Minimum session hits required to consider promotion
    uint32_t promote_margin = 2u;           // Required cand_hits >= victim_hits + promote_margin (0 = legacy strict >)
    uint32_t max_promotes_per_round = 4u;   // Cap total L1 swaps across all layers per decode/verify round (0 = unlimited)
    uint32_t promote_cooldown_rounds = 16u; // Protect newly promoted L1 slot from eviction for N rounds (0 = disabled)
};

/// Returns true if a dynamically promoted L1 slot is currently protected by its cooldown window.
/// Initial STRP slots have `last_promoted_round == 0` and are not cooldown-protected.
inline bool is_slot_in_cooldown(uint64_t cur_round, uint64_t last_promoted_round,
                                uint32_t cooldown_rounds) noexcept {
    if (cooldown_rounds == 0u || last_promoted_round == 0u) return false;
    return (cur_round >= last_promoted_round) &&
           ((cur_round - last_promoted_round) < (uint64_t) cooldown_rounds);
}

/// Checks whether a candidate with `candidate_hits` clears the hysteresis margin over `victim_hits`.
/// When `promote_margin == 0` (legacy mode):
///   - Pass 1/2 (`victim_hits == 0`): always allowed (as long as `candidate_hits >= promote_hits`).
///   - Pass 3 (`victim_hits > 0`): requires strict `candidate_hits > victim_hits`.
/// When `promote_margin > 0`:
///   - Requires `candidate_hits >= victim_hits + promote_margin` (overflow-safe).
inline bool clears_promote_margin(uint32_t candidate_hits, uint32_t victim_hits,
                                  uint32_t promote_margin, bool pass3_active_victim) noexcept {
    if (promote_margin == 0u) {
        return pass3_active_victim ? (candidate_hits > victim_hits) : true;
    }
    return (candidate_hits >= victim_hits) && ((candidate_hits - victim_hits) >= promote_margin);
}

/// Remaining promotion budget in the current decode/verify round (UINT32_MAX when unlimited).
inline uint32_t remaining_round_budget(uint32_t round_promotions, uint32_t max_promotes_per_round) noexcept {
    if (max_promotes_per_round == 0u) return 0xFFFFFFFFu;
    return (round_promotions < max_promotes_per_round) ? (max_promotes_per_round - round_promotions) : 0u;
}

struct PromoteCandidate {
    int32_t expert = -1;
    uint32_t hits = 0u;
    bool from_l3 = false;
};

/// Selects up to `budget` top candidates ordered by descending `hits` (ties broken by ascending `expert` ID).
/// Returns the selected expert IDs in priority order.
inline std::vector<int32_t> select_top_candidates_for_layer(std::vector<PromoteCandidate> cands,
                                                            uint32_t budget) {
    std::vector<int32_t> selected;
    if (budget == 0u || cands.empty()) return selected;
    std::sort(cands.begin(), cands.end(), [](const PromoteCandidate& a, const PromoteCandidate& b) {
        if (a.hits != b.hits) return a.hits > b.hits;
        return a.expert < b.expert;
    });
    const size_t keep = (budget >= cands.size()) ? cands.size() : (size_t) budget;
    selected.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
        selected.push_back(cands[i].expert);
    }
    return selected;
}

}  // namespace archi_own::ds4_l1_policy
