// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/memory/l1_hysteresis_policy.hpp - Pure C++20 Dynamic L1 promotion hysteresis,
// cooldown, per-layer cap, and fair rotating per-round budget helpers (zero SYCL / external deps).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace archi_own::ds4_l1_policy {

struct L1HysteresisConfig {
    uint32_t promote_hits = 2u;             // Minimum session hits required to consider promotion
    uint32_t promote_margin = 0u;           // Pass-3 only: cand_hits >= victim_hits + promote_margin (0 = legacy strict >)
    uint32_t max_promotes_per_round = 0u;   // Cap total L1 swaps across all layers per decode/verify round (0 = unlimited)
    uint32_t max_promotes_per_layer = 0u;   // Cap L1 swaps per individual layer per round (0 = unlimited)
    uint32_t promote_cooldown_rounds = 0u;  // Protect newly promoted L1 slot from eviction for N rounds (0 = disabled)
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
///   - Pass 1/2 (`pass3_active_victim == false`, 0-hit unreferenced slot): ALWAYS allowed once
///     `candidate_hits >= promote_hits` so initial working-set formation is never blocked by margin.
///   - Pass 3 (`pass3_active_victim == true`, active L2-backed L1 victim):
///       * `promote_margin == 0` (legacy): strict `candidate_hits > victim_hits`.
///       * `promote_margin > 0`: overflow-safe `candidate_hits >= victim_hits + promote_margin`.
inline bool clears_promote_margin(uint32_t candidate_hits, uint32_t victim_hits,
                                  uint32_t promote_margin, bool pass3_active_victim) noexcept {
    if (!pass3_active_victim) {
        return true;
    }
    if (promote_margin == 0u) {
        return candidate_hits > victim_hits;
    }
    return (candidate_hits >= victim_hits) && ((candidate_hits - victim_hits) >= promote_margin);
}

/// Remaining promotion budget in the current decode/verify round (UINT32_MAX when unlimited).
inline uint32_t remaining_round_budget(uint32_t round_promotions, uint32_t max_promotes_per_round) noexcept {
    if (max_promotes_per_round == 0u) return 0xFFFFFFFFu;
    return (round_promotions < max_promotes_per_round) ? (max_promotes_per_round - round_promotions) : 0u;
}

/// Deterministic rotating layer-priority origin for fair cross-layer round-budget distribution.
/// Uses stride 7 (coprime to 40 layers) so every layer receives equal priority across N rounds.
inline uint32_t rotating_layer_origin(uint64_t round_seq, uint32_t n_layers) noexcept {
    if (n_layers == 0u) return 0u;
    return (uint32_t) ((round_seq * 7ull) % (uint64_t) n_layers);
}

/// Computes the fair promotion budget for layer `layer` within `[0, n_layers)` in `round_seq`.
/// - When `max_promotes_per_round == 0`: returns `max_promotes_per_layer` (or UINT32_MAX if also 0).
/// - When `max_promotes_per_round > 0`: pre-allocates the round budget across layers starting at
///   `rot_L0 = (round_seq * 7) % n_layers` and reserves downstream priority shares so shallow
///   layers (L00..L03) can never starve deeper layers, while allowing unused past priority shares
///   to spill forward within each layer's cap.
inline uint32_t compute_layer_promote_budget(uint32_t layer, uint32_t n_layers, uint64_t round_seq,
                                             uint32_t round_promotions, uint32_t max_promotes_per_round,
                                             uint32_t max_promotes_per_layer) noexcept {
    if (max_promotes_per_round == 0u) {
        return (max_promotes_per_layer == 0u) ? 0xFFFFFFFFu : max_promotes_per_layer;
    }
    const uint32_t rem = remaining_round_budget(round_promotions, max_promotes_per_round);
    if (rem == 0u) return 0u;
    if (n_layers == 0u || layer >= n_layers) {
        return (max_promotes_per_layer > 0u) ? (std::min)(rem, max_promotes_per_layer) : rem;
    }

    const uint32_t rot_l0 = rotating_layer_origin(round_seq, n_layers);
    const uint32_t base_share = max_promotes_per_round / n_layers;
    const uint32_t extra = max_promotes_per_round % n_layers;

    auto share_of = [&](uint32_t l) noexcept -> uint32_t {
        const uint32_t dist = (l + n_layers - rot_l0) % n_layers;
        return base_share + ((dist < extra) ? 1u : 0u);
    };

    uint32_t reserved_after = 0u;
    for (uint32_t k = layer + 1u; k < n_layers; ++k) {
        reserved_after += share_of(k);
    }
    if (rem <= reserved_after) return 0u;
    const uint32_t avail = rem - reserved_after;
    const uint32_t my_share = share_of(layer);
    const uint32_t auto_cap = (std::max)(1u, (std::max)(my_share, max_promotes_per_round / 8u));
    const uint32_t layer_cap = (max_promotes_per_layer > 0u) ? max_promotes_per_layer : auto_cap;
    return (std::min)(avail, layer_cap);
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

/// Phase XT-9C: Effective promotion hit threshold when the speculative gear controller has demoted
/// due to low acceptance / cold-expert thrashing. Raises the threshold by +1 while demoted so transient
/// cold experts cannot displace stable hot L1 residents (100% output-invariant).
inline uint32_t effective_promote_hits(uint32_t base_hits, bool gear_demoted) noexcept {
    if (!gear_demoted) return base_hits;
    return (base_hits < 0xFFFFFFFFu) ? (base_hits + 1u) : base_hits;
}

/// Phase XT-9C: Check whether speculative verify token index `tok_idx` lies on the committed accepted
/// prefix path `accepted_path[0..n_keep-1]` so rejected speculative branches never pollute L1 hit counts.
inline bool is_token_on_accepted_path(uint32_t tok_idx, const uint32_t* accepted_path,
                                      uint32_t n_keep) noexcept {
    if (accepted_path == nullptr || n_keep == 0u) return (tok_idx == 0u);
    for (uint32_t d = 0u; d < n_keep; ++d) {
        if (accepted_path[d] == tok_idx) return true;
    }
    return false;
}

}  // namespace archi_own::ds4_l1_policy
