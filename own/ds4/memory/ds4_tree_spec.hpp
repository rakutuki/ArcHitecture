// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/memory/ds4_tree_spec.hpp - Phase XT-7B:
//   Pure C++20 Adaptive Hybrid Chain/Tree Speculative Decoding metadata, topology builders (W <= 6),
//   ancestor-chain N-gram tracer, CSA2 tree KV visibility planner, and in-place compaction invariants.
//   Zero SYCL / external dependencies (shared by SYCL kernels, Ds4Engine, and pure-C++20 unit tests).
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

namespace archi_own::ds4_tree {

static constexpr uint32_t kMaxTreeNodes = 8u;
static constexpr uint32_t kMaxVerifyWindow = 8u;

/// Runtime speculative tree mode (CLI `--dspark-tree-mode`, `--serve SET_OPT tree_mode=...`).
enum class Ds4TreeMode : uint8_t {
    Auto = 0u,
    Off = 1u,
    ForceTree = 2u,
};

/// Runtime multi-gear hysteresis policy (Phase XT-9C: CLI `--dspark-tree-gear-policy dynamic|legacy`).
enum class Ds4TreeGearPolicy : uint8_t {
    Dynamic = 0u,
    Legacy = 1u,
};

inline Ds4TreeGearPolicy parse_tree_gear_policy(std::string_view s) noexcept {
    if (s == "legacy" || s == "LEGACY" || s == "off" || s == "0") return Ds4TreeGearPolicy::Legacy;
    return Ds4TreeGearPolicy::Dynamic;
}

inline const char* tree_gear_policy_name(Ds4TreeGearPolicy p) noexcept {
    return (p == Ds4TreeGearPolicy::Legacy) ? "legacy" : "dynamic";
}

/// Selected topology for a speculative verify round (W <= 6).
enum class Ds4TreeTopology : uint8_t {
    T0_Linear = 0u,
    T1_RootBranch = 1u,
    T2_Depth1Branch = 2u,
};

inline Ds4TreeMode parse_tree_mode(std::string_view s) noexcept {
    if (s == "off" || s == "OFF" || s == "0" || s == "linear") return Ds4TreeMode::Off;
    if (s == "force_tree" || s == "FORCE_TREE" || s == "force" || s == "2") return Ds4TreeMode::ForceTree;
    return Ds4TreeMode::Auto;
}

inline const char* tree_mode_name(Ds4TreeMode m) noexcept {
    switch (m) {
        case Ds4TreeMode::Off: return "off";
        case Ds4TreeMode::ForceTree: return "force_tree";
        case Ds4TreeMode::Auto:
        default: return "auto";
    }
}

/// Tunable thresholds for Adaptive Hybrid Chain/Tree selection (W <= 6, Lean-ROI unconditional gain pruning).
struct Ds4TreeThresholds {
    float conf_linear_hi = 0.48f;     // Root conf >= 0.48 (and weak top2) stays on T0 linear chain
    float conf_depth1_hi = 0.46f;     // Depth-1 conf >= 0.46 (and weak top2) stays on T0 linear chain
    float conf_branch_lo = 0.25f;     // Below 0.25 at root/depth-1 stops drafting (prevents useless union-expert bloat)
    float top2_trigger_prob = 0.22f;  // Top-2 probability >= 0.22 triggers T1/T2 even when conf >= linear_hi
    float p_branch_min = 0.20f;       // Minimum unconditional expected gain E[b] to spawn the 2nd branch node
    float p_extend_min = 0.28f;       // Minimum unconditional expected gain E[c] = E[parent]*conf(c) to extend leaves
};

/// Pass-by-value POD tree attention / position metadata (0 B dynamic USM allocation).
struct Ds4TreeMeta {
    int8_t  parent[8]    = {-1, 0, 1, 2, 3, 4, 5, 6};  // parent[0]=-1; parent[w] in [0, w-1]
    uint8_t pos_off[8]   = {0, 1, 2, 3, 4, 5, 6, 7};   // pos_off[0]=0; pos_off[w] = pos_off[parent[w]] + 1
    uint8_t tree_mask[8] = {0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF};  // bit u set iff u is ancestor of w (or u==w)
    uint8_t is_tree      = 0u;                         // 0 = T0 linear causal fast-path, 1 = tree mask active
};

/// Pass-by-value explicit per-token position offsets for TailRoPE (0 B dynamic USM).
struct Ds4ExplicitPos {
    int32_t pos[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t active = 0u;  // 0 = legacy linear `pos0 + i * pos_stride`, 1 = `pos[i]`
};

/// Pass-by-value CSA2 Global KV temporary entry visibility mask for Indexer kernels (0 B dynamic USM).
/// Entries `[0, base_ent)` are committed history visible to all nodes.
/// Entries `[base_ent, base_ent + n_tmp)` are speculative window entries; node `t` may only attend to
/// `base_ent + k` iff `((node_tmp_mask[t] >> k) & 1u) != 0u`.
struct Ds4TreeKvVis {
    uint32_t base_ent = 0u;
    uint32_t n_tmp = 0u;
    uint8_t  node_tmp_mask[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t  tmp_logical_off[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // logical entry offset from base_ent for tmp slot k
    uint8_t  active = 0u;  // 0 = legacy linear causal visibility, 1 = tree visibility active
};

/// Complete host-side CSA2 Global KV construction plan for one KV source layer (`ratio == 1` or `2`).
struct Ds4TreeKvPlan {
    Ds4TreeKvVis vis{};
    int8_t  src0[8]     = {-1, -1, -1, -1, -1, -1, -1, -1};  // ratio==2: -1 = stage_ckv, >=0 = dev_ckv_[src0]
    int8_t  src1[8]     = {0, 0, 0, 0, 0, 0, 0, 0};          // node index u completing this entry
    int32_t rope_pos[8] = {0, 0, 0, 0, 0, 0, 0, 0};          // RoPE logical position for entry `base_ent + k`
};

/// Per-round tree telemetry counters (accumulated across a generation / benchmark run).
struct Ds4TreeTelemetry {
    uint64_t t0_rounds = 0;
    uint64_t t1_rounds = 0;
    uint64_t t2_rounds = 0;
    uint64_t second_branch_rescues = 0;
    uint64_t total_tree_nodes = 0;
};

inline Ds4TreeMeta make_linear_tree_meta(uint32_t W) noexcept {
    Ds4TreeMeta m{};
    const uint32_t n = (W < kMaxTreeNodes) ? W : kMaxTreeNodes;
    for (uint32_t w = 0u; w < n; ++w) {
        m.parent[w] = (w == 0u) ? (int8_t) -1 : (int8_t) (w - 1u);
        m.pos_off[w] = (uint8_t) w;
        m.tree_mask[w] = (uint8_t) ((1u << (w + 1u)) - 1u);
    }
    m.is_tree = 0u;
    return m;
}

/// Build validated `Ds4TreeMeta` from a topological parent array (`parent[0] == -1`, `0 <= parent[w] < w`).
/// Returns false if topological invariants are violated. Sets `is_tree = 1` whenever any edge is non-linear
/// or `force_tree_flag` is true (useful for Gate 1 verifying tree kernels even on linear shapes).
inline bool build_tree_meta_from_parents(const int8_t* parents, uint32_t W,
                                         Ds4TreeMeta& out, bool force_tree_flag = false) noexcept {
    out = Ds4TreeMeta{};
    if (W == 0u || W > kMaxTreeNodes || parents == nullptr || parents[0] != -1) return false;
    out.parent[0] = -1;
    out.pos_off[0] = 0u;
    out.tree_mask[0] = 0x01u;
    bool non_linear = false;
    for (uint32_t w = 1u; w < W; ++w) {
        const int8_t p = parents[w];
        if (p < 0 || (uint32_t) p >= w) return false;
        if (p != (int8_t) (w - 1u)) non_linear = true;
        out.parent[w] = p;
        out.pos_off[w] = (uint8_t) (out.pos_off[(uint32_t) p] + 1u);
        out.tree_mask[w] = (uint8_t) (out.tree_mask[(uint32_t) p] | (uint8_t) (1u << w));
    }
    out.is_tree = (non_linear || force_tree_flag) ? 1u : 0u;
    return true;
}

/// Build canonical `T1: Root Branch (2+2+1)` metadata (`W <= 6`, topological order).
inline Ds4TreeMeta make_canonical_t1_meta() noexcept {
    static constexpr int8_t kParents[6] = {-1, 0, 0, 1, 2, 3};
    Ds4TreeMeta m{};
    (void) build_tree_meta_from_parents(kParents, 6u, m, true);
    return m;
}

/// Build canonical `T2: Depth-1 Branch (1+2+2)` metadata (`W <= 6`, topological order).
inline Ds4TreeMeta make_canonical_t2_meta() noexcept {
    static constexpr int8_t kParents[6] = {-1, 0, 1, 1, 2, 3};
    Ds4TreeMeta m{};
    (void) build_tree_meta_from_parents(kParents, 6u, m, true);
    return m;
}

/// Trace the exact 3 ancestor tokens `[t-3, t-2, t-1]` (oldest first, -1 before BOS) for node `w` in `tree`
/// by walking `parent[w] -> parent[parent[w]] -> ... -> 0 -> hist_toks[pos0-1] -> hist_toks[pos0-2] -> ...`.
/// Guarantees 100% bit-exact Engram N-gram row hashes across all tree branches (never mixes sibling tokens).
inline void trace_ancestor_prev3(uint32_t w, const Ds4TreeMeta& tree,
                                 const int32_t* win_toks, const uint8_t* win_dead,
                                 const int32_t* hist_toks, const uint8_t* hist_dead,
                                 int32_t pos0,
                                 int32_t out_prev3[3], uint8_t out_dead3[3]) noexcept {
    out_prev3[0] = out_prev3[1] = out_prev3[2] = -1;
    out_dead3[0] = out_dead3[1] = out_dead3[2] = 0u;
    int32_t cur_node = (w < kMaxTreeNodes) ? (int32_t) tree.parent[w] : -1;
    int32_t hist_cursor = pos0 - 1;
    // Fill newest-first: slot 2 = t-1, slot 1 = t-2, slot 0 = t-3.
    for (int s = 2; s >= 0; --s) {
        if (cur_node >= 0) {
            out_prev3[s] = win_toks[cur_node];
            out_dead3[s] = (win_dead != nullptr) ? win_dead[cur_node] : 0u;
            cur_node = (int32_t) tree.parent[cur_node];
        } else if (hist_cursor >= 0) {
            out_prev3[s] = hist_toks[hist_cursor];
            out_dead3[s] = (hist_dead != nullptr) ? hist_dead[hist_cursor] : 0u;
            --hist_cursor;
        } else {
            out_prev3[s] = -1;
            out_dead3[s] = 0u;
        }
    }
}

/// Build the CSA2 Global KV temporary entry plan for a tree verify window (`W <= 6`, `ratio == 1` or `2`).
/// Each node `u` completing an entry at logical position `P_u = pos0 + pos_off[u]` produces one temporary entry
/// at physical slot `base_ent + k`, visible ONLY to descendants `w` with `((tree_mask[w] >> u) & 1) != 0`.
inline Ds4TreeKvPlan build_tree_kv_plan(const Ds4TreeMeta& tree, uint32_t W,
                                        int32_t pos0, int32_t ratio) noexcept {
    Ds4TreeKvPlan plan{};
    const uint32_t r = (ratio > 0) ? (uint32_t) ratio : 1u;
    plan.vis.base_ent = (pos0 > 0) ? ((uint32_t) pos0 / r) : 0u;
    plan.vis.active = (tree.is_tree != 0u) ? 1u : 0u;
    if (tree.is_tree == 0u || W == 0u) return plan;

    const uint32_t n = (W < kMaxTreeNodes) ? W : kMaxTreeNodes;
    uint32_t k = 0u;
    if (r == 1u) {
        for (uint32_t u = 0u; u < n; ++u) {
            plan.src0[k] = -1;
            plan.src1[k] = (int8_t) u;
            plan.rope_pos[k] = pos0 + (int32_t) tree.pos_off[u];
            plan.vis.tmp_logical_off[k] = tree.pos_off[u];
            ++k;
        }
    } else {
        // ratio == 2: node `u` completes a 2-to-1 compressed pair iff logical position `P_u = pos0 + pos_off[u]` is odd.
        // Its pair is `(stage_ckv, u=0)` when `u == 0` (meaning pos0 is odd) or `(parent[u], u)` when `u > 0`.
        for (uint32_t u = 0u; u < n; ++u) {
            const int32_t pu = pos0 + (int32_t) tree.pos_off[u];
            if ((pu & 1) != 0) {
                plan.src0[k] = (u == 0u) ? (int8_t) -1 : tree.parent[u];
                plan.src1[k] = (int8_t) u;
                plan.rope_pos[k] = pu - 1;  // exact match with legacy `entry_idx * 2`!
                const uint32_t log_ent = (uint32_t) (pu / 2);
                plan.vis.tmp_logical_off[k] = (log_ent >= plan.vis.base_ent)
                                                  ? (uint8_t) (log_ent - plan.vis.base_ent)
                                                  : 0u;
                ++k;
            }
        }
    }
    plan.vis.n_tmp = k;
    for (uint32_t w = 0u; w < n; ++w) {
        uint8_t mask = 0u;
        for (uint32_t ei = 0u; ei < k; ++ei) {
            const uint32_t u = (uint32_t) plan.src1[ei];
            if (((tree.tree_mask[w] >> u) & 1u) != 0u) {
                mask |= (uint8_t) (1u << ei);
            }
        }
        plan.vis.node_tmp_mask[w] = mask;
    }
    return plan;
}

/// Check visibility of Global KV physical entry `j` for query node `t` under `Ds4TreeKvVis`.
inline bool tree_kv_entry_visible(const Ds4TreeKvVis& vis, uint32_t t, int32_t j) noexcept {
    if (j < 0) return false;
    if ((uint32_t) j < vis.base_ent) return true;
    const uint32_t k = (uint32_t) j - vis.base_ent;
    if (k >= vis.n_tmp || t >= kMaxTreeNodes) return false;
    return ((vis.node_tmp_mask[t] >> k) & 1u) != 0u;
}

/// Compute exact maximum visible Global KV physical entry index for query node `t` (-1 if none visible).
inline int32_t tree_kv_max_visible_entry(const Ds4TreeKvVis& vis, uint32_t t) noexcept {
    if (t < kMaxTreeNodes && vis.n_tmp > 0u) {
        const uint8_t m = vis.node_tmp_mask[t];
        for (int32_t k = (int32_t) vis.n_tmp - 1; k >= 0; --k) {
            if (((m >> k) & 1u) != 0u) return (int32_t) (vis.base_ent + (uint32_t) k);
        }
    }
    return (vis.base_ent > 0u) ? (int32_t) (vis.base_ent - 1u) : -1;
}

/// Compute exact maximum visible Global KV *logical* entry index for query node `t` (-1 if none visible).
/// Matches the single-token linear entry index `(logical_pos + 1) / ratio - 1` so coarse block boundaries
/// (`block_size`) and latest-block pinning are 100% lossless across branched tree paths.
inline int32_t tree_kv_max_logical_entry(const Ds4TreeKvVis& vis, uint32_t t) noexcept {
    int32_t best = (vis.base_ent > 0u) ? (int32_t) (vis.base_ent - 1u) : -1;
    if (t < kMaxTreeNodes && vis.n_tmp > 0u) {
        const uint8_t m = vis.node_tmp_mask[t];
        for (uint32_t k = 0u; k < vis.n_tmp && k < kMaxTreeNodes; ++k) {
            if (((m >> k) & 1u) != 0u) {
                const int32_t le = (int32_t) (vis.base_ent + (uint32_t) vis.tmp_logical_off[k]);
                if (le > best) best = le;
            }
        }
    }
    return best;
}

/// Compute chunk-wide maximum logical Global KV entry count under `Ds4TreeKvVis`.
inline uint32_t tree_kv_max_logical_entries_chunk(const Ds4TreeKvVis& vis) noexcept {
    uint32_t mx = vis.base_ent;
    for (uint32_t k = 0u; k < vis.n_tmp && k < kMaxTreeNodes; ++k) {
        const uint32_t n = vis.base_ent + (uint32_t) vis.tmp_logical_off[k] + 1u;
        if (n > mx) mx = n;
    }
    return mx;
}

/// Map a logical Global KV entry index `logical_j` to its physical slot for query node `t` (-1 if not visible).
/// Along any single ancestor path of `t`, every visible temporary slot has a distinct logical entry index.
inline int32_t tree_kv_logical_to_phys(const Ds4TreeKvVis& vis, uint32_t t, int32_t logical_j) noexcept {
    if (logical_j < 0) return -1;
    if ((uint32_t) logical_j < vis.base_ent) return logical_j;
    if (t >= kMaxTreeNodes || vis.n_tmp == 0u) return -1;
    const uint32_t target_off = (uint32_t) logical_j - vis.base_ent;
    const uint8_t m = vis.node_tmp_mask[t];
    for (uint32_t k = 0u; k < vis.n_tmp && k < kMaxTreeNodes; ++k) {
        if (((m >> k) & 1u) != 0u && (uint32_t) vis.tmp_logical_off[k] == target_off) {
            return (int32_t) (vis.base_ent + k);
        }
    }
    return -1;
}

/// Verify ascending in-place compaction invariant for an accepted path `path[0..n_keep-1]`:
///   - `path[0] == 0`
///   - `path[d] >= d` (guarantees ascending copy `src=path[d] -> dst=d` never overwrites an unread source!)
///   - `tree.parent[path[d]] == path[d-1]` and `tree.pos_off[path[d]] == d`.
inline bool check_in_place_compaction_invariant(const uint32_t* path, uint32_t n_keep,
                                                const Ds4TreeMeta& tree, uint32_t W) noexcept {
    if (path == nullptr || n_keep == 0u || n_keep > W || W > kMaxTreeNodes) return false;
    if (path[0] != 0u || tree.parent[0] != -1 || tree.pos_off[0] != 0u) return false;
    for (uint32_t d = 1u; d < n_keep; ++d) {
        const uint32_t w = path[d];
        if (w >= W || w < d) return false;
        if ((int32_t) tree.parent[w] != (int32_t) path[d - 1u]) return false;
        if (tree.pos_off[w] != (uint8_t) d) return false;
    }
    return true;
}

// =================================================================================================
// Phase XT-8A: Device USM Indirect Control Blocks & Pinned USM Doorbell Slot (Pure C++20 POD)
// =================================================================================================

inline constexpr uint32_t kDs4MaxDoorbellTc   = 8u;
inline constexpr uint32_t kDs4MaxDoorbellTopK = 8u;
inline constexpr uint32_t kDs4MaxDoorbellD    = 5120u;

// =================================================================================================
// Phase XT-9C: Wall-Clock Cycle-Ratio (`r_g = T_g / T_1`) Multi-Gear Hybrid Tree Hysteresis Controller
// =================================================================================================

/// Decision produced by `Ds4TreeGearController` for the upcoming speculative decode round.
struct Ds4TreeGearDecision {
    uint8_t     gear = 2u;                  // 0=Bypass(M=1), 1=ShortLinear/MiniTree(M=4), 2=MidAuto(M=6), 3=FullTree(M=8)
    uint32_t    max_draft = 5u;             // Max draft tokens requested (window W <= 1 + max_draft)
    Ds4TreeMode mode = Ds4TreeMode::Auto;   // Off for Gear 0, Auto (M<=4 Mini-Tree or M=6..8) for Gear 1..3
    bool        bypass_dspark = false;      // True only on Gear 0 (skip DSpark draft completely, M=1 verify)
    bool        demoted_l1_guard = false;   // True only on Gear 0 bypass (XT-10B: Gear 1 allows accepted-path L1 promotion)
    bool        lean_minitree = false;      // XT-10C: True on Gear 1 (M<=4 1-chunk Lean Mini-Tree with strict top2 gate)
};

/// 4-Gear adaptive speculative tree controller incorporating 320-Expert MoE cold-expert wall-clock cost.
/// Tracks per-gear wall-clock cycle time EMA `T_g` (`T_draft + T_verify + T_inject`) and emitted tokens EMA `E_g`,
/// computes relative cycle cost ratio `r_g = T_g / T_1`, and applies asymmetric hysteresis:
///   - Promote (`g -> g+1`): `E_cand / r_{g+1} > E_g / r_g * 1.06` for 2 consecutive rounds.
///   - Demote  (`g -> g-1`): immediate on `E_g / r_g < E_{g-1} / r_{g-1} * 0.95` or consecutive 0-accept rounds.
///   - Phase XT-10C: Staleness Decay on unobserved gears `k != g` prevents cold-L1 initial telemetry from freezing
///     upper gears permanently, periodic Gear 1 -> Gear 2 probe recovers quickly once L1 warms up, and Gear 1
///     unlocks M <= 4 single-chunk Lean Mini-Tree (same dense_trunk weight bandwidth as linear M = 4).
class Ds4TreeGearController {
public:
    static constexpr uint8_t kNumGears = 4u;

    struct Config {
        float    ema_alpha = 0.25f;          // EMA smoothing factor for cycle_ms, emitted, and acceptance rate
        float    enter_gain_ratio = 1.06f;   // +6% throughput gain required to promote
        float    exit_loss_ratio = 0.95f;    // -5% throughput drop triggers immediate demotion
        uint32_t promote_confirm = 2u;       // Consecutive qualifying rounds needed for promotion
        uint32_t zero_accept_demote = 3u;    // Consecutive 0-accept rounds triggering demotion (Gear 2/3 -> lower)
        uint32_t gear0_zero_demote = 4u;     // Consecutive 0-accept rounds required to drop Gear 1 -> Gear 0 bypass
        float    bypass_alpha_thr = 0.14f;   // Acceptance EMA threshold to drop Gear 1 -> Gear 0 (B70 r_2/r_0 ~= 1.52 -> breakeven ~0.12)
        uint32_t bypass_low_streak = 6u;     // Consecutive low-alpha rounds before Gear 0 bypass
        uint32_t gear0_probe_interval = 4u;  // Probe Gear 1 every N bypass rounds for fast recovery
        uint32_t gear1_probe_interval = 12u; // XT-10C: Probe Gear 2 every N Gear 1 rounds when alpha_ema >= gear1_probe_min_alpha
        double   gear1_probe_min_alpha = 0.50; // XT-10C: Minimum acceptance EMA required to trigger periodic Gear 1 -> 2 probe
        double   stale_cycle_decay = 0.08;   // XT-10C: Per-round decay of unobserved gear cycle_ms_ema toward warm regime
        double   stale_emitted_decay = 0.05; // XT-10C: Per-round decay of unobserved gear emitted_ema toward current alpha_ema
        bool     enable_gear1_minitree = false; // XT-10C opt-in Kill-Switch (B70 empirical winner: false = +0.50 tok/s over true)
        uint32_t max_draft_cap = 7u;         // Upper bound from runtime (e.g., min(cfg.dspark_draft_max, block_size))
    };

    explicit Ds4TreeGearController(uint32_t max_draft_cap = 7u) noexcept {
        cfg_.max_draft_cap = (max_draft_cap > 7u) ? 7u : max_draft_cap;
        reset();
    }

    explicit Ds4TreeGearController(const Config& cfg) noexcept : cfg_(cfg) {
        if (cfg_.max_draft_cap > 7u) cfg_.max_draft_cap = 7u;
        reset();
    }

    void reset() noexcept {
        // Max reachable gear respects runtime `max_draft_cap`.
        max_gear_ = (cfg_.max_draft_cap >= 6u) ? 3u
                  : (cfg_.max_draft_cap >= 4u) ? 2u
                  : (cfg_.max_draft_cap >= 1u) ? 1u
                                               : 0u;
        gear_ = (max_gear_ >= 2u) ? 2u : max_gear_;
        // Priors calibrated from B70 320-Expert MoE real wall-clock profile (M=1 138ms, M=4 185ms, M=6 210ms, M=8 242ms).
        cycle_ms_ema_[0] = 138.0;
        cycle_ms_ema_[1] = 185.0;
        cycle_ms_ema_[2] = 210.0;
        cycle_ms_ema_[3] = 242.0;
        emitted_ema_[0] = 1.0;
        emitted_ema_[1] = 2.15;
        emitted_ema_[2] = 2.85;
        emitted_ema_[3] = 3.60;
        for (uint32_t g = 0u; g < kNumGears; ++g) {
            gear_samples_[g] = 0u;
            gear_rounds_[g] = 0u;
        }
        alpha_ema_ = 0.55;
        promote_streak_ = 0u;
        zero_accept_streak_ = 0u;
        low_alpha_streak_ = 0u;
        gear0_rounds_since_probe_ = 0u;
        gear1_rounds_since_probe_ = 0u;
        demote_cooldown_ = 0u;
        probing_from_gear0_ = false;
        probing_from_gear1_ = false;
    }

    static uint32_t gear_draft_width(uint8_t gear, uint32_t cap) noexcept {
        uint32_t w = 0u;
        switch (gear) {
            case 0u: w = 0u; break;
            case 1u: w = 3u; break;  // M = 4 (1 anchor + 3 short linear / M<=4 Lean Mini-Tree)
            case 2u: w = 5u; break;  // M = 6 (1 anchor + 5 mid linear/depth-1 tree)
            case 3u:
            default: w = 7u; break;  // M = 8 (1 anchor + 7 full hybrid tree)
        }
        return (w < cap) ? w : cap;
    }

    /// Query the active gear and draft parameters for the next round.
    Ds4TreeGearDecision decide() noexcept {
        Ds4TreeGearDecision d{};
        if (gear_ == 0u && max_gear_ >= 1u &&
            cfg_.gear0_probe_interval > 0u &&
            gear0_rounds_since_probe_ >= cfg_.gear0_probe_interval) {
            // Periodic Gear 1 probe to exit bypass once context becomes predictable again.
            probing_from_gear0_ = true;
            probing_from_gear1_ = false;
            d.gear = 1u;
            d.max_draft = gear_draft_width(1u, cfg_.max_draft_cap);
            d.bypass_dspark = (d.max_draft == 0u);
            d.mode = (!d.bypass_dspark && cfg_.enable_gear1_minitree) ? Ds4TreeMode::Auto : Ds4TreeMode::Off;
            d.lean_minitree = (!d.bypass_dspark && cfg_.enable_gear1_minitree);
            d.demoted_l1_guard = true;
            return d;
        }
        if (gear_ == 1u && max_gear_ >= 2u &&
            cfg_.gear1_probe_interval > 0u &&
            gear1_rounds_since_probe_ >= cfg_.gear1_probe_interval &&
            alpha_ema_ >= cfg_.gear1_probe_min_alpha) {
            // Phase XT-10C: Periodic Gear 1 -> Gear 2 upward probe once L1 warms up.
            probing_from_gear0_ = false;
            probing_from_gear1_ = true;
            d.gear = 2u;
            d.max_draft = gear_draft_width(2u, cfg_.max_draft_cap);
            d.bypass_dspark = (d.max_draft == 0u);
            d.mode = d.bypass_dspark ? Ds4TreeMode::Off : Ds4TreeMode::Auto;
            d.lean_minitree = false;
            d.demoted_l1_guard = false;
            return d;
        }
        probing_from_gear0_ = false;
        probing_from_gear1_ = false;
        d.gear = gear_;
        d.max_draft = gear_draft_width(gear_, cfg_.max_draft_cap);
        d.bypass_dspark = (gear_ == 0u || d.max_draft == 0u);
        if (gear_ >= 2u && !d.bypass_dspark) {
            d.mode = Ds4TreeMode::Auto;
            d.lean_minitree = false;
        } else if (gear_ == 1u && !d.bypass_dspark && cfg_.enable_gear1_minitree) {
            d.mode = Ds4TreeMode::Auto;
            d.lean_minitree = true;
        } else {
            d.mode = Ds4TreeMode::Off;
            d.lean_minitree = false;
        }
        // Phase XT-10B: Only engage conservative L1 promotion guard during full Gear 0 bypass;
        // Gear 1 accepted-path (`n_keep`) promotions must never be blocked.
        d.demoted_l1_guard = (gear_ == 0u);
        return d;
    }

    /// Record completed round telemetry and update gear state via real wall-clock cycle ratio `r_g`.
    void observe_round(uint8_t used_gear, uint32_t n_drafted, uint32_t n_accept, double cycle_ms) noexcept {
        const uint8_t g = (used_gear < kNumGears) ? used_gear : (kNumGears - 1u);
        ++gear_rounds_[g];
        if (demote_cooldown_ > 0u) --demote_cooldown_;

        const double clamped_ms = (cycle_ms > 0.5) ? cycle_ms : 0.5;
        const double emitted = 1.0 + (double) n_accept;
        const double a = (double) cfg_.ema_alpha;

        if (gear_samples_[g] == 0u) {
            cycle_ms_ema_[g] = clamped_ms;
            emitted_ema_[g] = emitted;
        } else {
            cycle_ms_ema_[g] = (1.0 - a) * cycle_ms_ema_[g] + a * clamped_ms;
            emitted_ema_[g] = (1.0 - a) * emitted_ema_[g] + a * emitted;
        }
        ++gear_samples_[g];

        // Update alpha_ema_ first so unobserved gear emitted_ema staleness decay sees the latest acceptance rate.
        if (g > 0u && n_drafted > 0u) {
            const double round_alpha = (double) n_accept / (double) n_drafted;
            alpha_ema_ = (1.0 - a) * alpha_ema_ + a * round_alpha;
            if (alpha_ema_ < (double) cfg_.bypass_alpha_thr) {
                ++low_alpha_streak_;
            } else {
                low_alpha_streak_ = 0u;
            }
        }

        // Phase XT-10C: Keep unobserved gears anchored proportionally to the current wall-clock regime, AND
        // apply staleness decay to previously-observed inactive gears `k != g` so cold-L1 initial spikes never
        // lock upper gears out permanently after L1 warms up.
        static constexpr double kPriorRatio[kNumGears] = {0.75, 1.00, 1.14, 1.31};
        const double base_t1 = cycle_ms_ema_[g] / kPriorRatio[g];
        const double d_cyc = (std::max)(0.0, (std::min)(1.0, cfg_.stale_cycle_decay));
        const double d_em  = (std::max)(0.0, (std::min)(1.0, cfg_.stale_emitted_decay));
        const double al_clamped = (std::max)(0.0, (std::min)(0.98, alpha_ema_));
        auto geom_k = [&](uint32_t k_w) noexcept -> double {
            double gv = 1.0;
            double pv = 1.0;
            for (uint32_t i = 0u; i < k_w; ++i) {
                pv *= al_clamped;
                gv += pv;
            }
            return gv;
        };
        for (uint32_t k = 0u; k < kNumGears; ++k) {
            if (k == (uint32_t) g) continue;
            const double target_ms = base_t1 * kPriorRatio[k];
            if (gear_samples_[k] == 0u) {
                cycle_ms_ema_[k] = target_ms;
            } else if (d_cyc > 0.0) {
                cycle_ms_ema_[k] = (1.0 - d_cyc) * cycle_ms_ema_[k] + d_cyc * target_ms;
            }
            if (k >= 1u && gear_samples_[k] > 0u && d_em > 0.0) {
                const double g_est = geom_k(gear_draft_width((uint8_t) k, cfg_.max_draft_cap));
                emitted_ema_[k] = (1.0 - d_em) * emitted_ema_[k] + d_em * g_est;
            }
        }

        // Handle Gear 0 bypass & periodic probe transitions cleanly.
        if (g == 0u) {
            ++gear0_rounds_since_probe_;
            gear1_rounds_since_probe_ = 0u;
            promote_streak_ = 0u;
            return;
        }

        if (probing_from_gear0_) {
            probing_from_gear0_ = false;
            gear0_rounds_since_probe_ = 0u;
            gear1_rounds_since_probe_ = 0u;
            // Exit Gear 0 only if Gear 1 beats Gear 0 wall-clock tok/s with enter hysteresis (or >= 2 accepts).
            if (n_accept >= 1u &&
                effective_score(1u) >= effective_score(0u) * (double) cfg_.enter_gain_ratio) {
                gear_ = 1u;
                zero_accept_streak_ = 0u;
                low_alpha_streak_ = 0u;
                promote_streak_ = 0u;
            } else if (n_accept >= 2u) {
                gear_ = 1u;
                zero_accept_streak_ = 0u;
                low_alpha_streak_ = 0u;
                promote_streak_ = 0u;
            } else {
                gear_ = 0u;
            }
            return;
        }

        if (probing_from_gear1_) {
            probing_from_gear1_ = false;
            gear1_rounds_since_probe_ = 0u;
            // Phase XT-10C: Evaluate the fresh warm probe directly against Gear 1 (avoid stale cold-L1 EMA veto).
            // When the probe beats/matches Gear 1 (>= 0.98x), re-anchor Gear 2 EMAs to the fresh warm measurement
            // so the next round does not immediately ping-pong back to Gear 1 due to stale cold telemetry.
            const double t1_now = (cycle_ms_ema_[1] > 1.0) ? cycle_ms_ema_[1] : clamped_ms;
            const double probe_ratio = clamped_ms / t1_now;
            const double probe_score = (probe_ratio > 1e-6) ? (emitted / probe_ratio) : 0.0;
            if (n_accept >= 1u &&
                (probe_score >= effective_score(1u) * 0.98 || effective_score(2u) >= effective_score(1u) * 0.98)) {
                cycle_ms_ema_[2] = clamped_ms;
                emitted_ema_[2] = emitted;
                gear_ = 2u;
                zero_accept_streak_ = 0u;
                promote_streak_ = 0u;
            } else {
                gear_ = 1u;
                if (n_accept == 0u) ++zero_accept_streak_;
                else zero_accept_streak_ = 0u;
            }
            return;
        }

        if (n_accept == 0u) {
            ++zero_accept_streak_;
            promote_streak_ = 0u;
        } else {
            zero_accept_streak_ = 0u;
        }

        // ---- Immediate Demotion (Exit Hysteresis, B70-calibrated against Gear 0 false-bypass) ----
        bool demote = false;
        if (gear_ >= 2u && zero_accept_streak_ >= cfg_.zero_accept_demote) {
            demote = true;
        } else if (gear_ == 1u &&
                   ((zero_accept_streak_ >= cfg_.gear0_zero_demote) ||
                    (low_alpha_streak_ >= cfg_.bypass_low_streak &&
                     effective_score(1u) < effective_score(0u) * (double) cfg_.exit_loss_ratio))) {
            demote = true;
        } else if (gear_ >= 2u && gear_samples_[gear_] >= 2u) {
            const double cur_score = effective_score(gear_);
            const double low_score = effective_score((uint8_t) (gear_ - 1u));
            const double exit_r = (gear_ == 3u) ? 0.98 : (double) cfg_.exit_loss_ratio;
            if (cur_score < low_score * exit_r) {
                demote = true;
            }
        }

        if (demote) {
            if (gear_ > 0u) --gear_;
            zero_accept_streak_ = 0u;
            promote_streak_ = 0u;
            demote_cooldown_ = 4u;
            gear1_rounds_since_probe_ = 0u;
            if (gear_ == 0u) {
                gear0_rounds_since_probe_ = 0u;
            }
            return;
        }

        // ---- Conservative Promotion (Enter +6% x 2 Consecutive Hysteresis) ----
        if (gear_ < max_gear_ && n_accept > 0u) {
            const uint8_t next_g = (uint8_t) (gear_ + 1u);
            const double cur_score = effective_score(gear_);
            const double cand_emitted = candidate_emitted(next_g);
            const double cand_ratio = cycle_ratio(next_g);
            const double cand_score = (cand_ratio > 1e-6) ? (cand_emitted / cand_ratio) : 0.0;
            const double min_alpha = (next_g == 3u) ? 0.72 : (next_g == 2u ? 0.35 : 0.20);
            if (alpha_ema_ >= min_alpha && cand_score > cur_score * (double) cfg_.enter_gain_ratio) {
                ++promote_streak_;
                if (promote_streak_ >= cfg_.promote_confirm) {
                    gear_ = next_g;
                    promote_streak_ = 0u;
                    gear1_rounds_since_probe_ = 0u;
                    return;
                }
            } else {
                promote_streak_ = 0u;
            }
        } else {
            promote_streak_ = 0u;
        }

        if (gear_ == 1u) {
            ++gear1_rounds_since_probe_;
        } else {
            gear1_rounds_since_probe_ = 0u;
        }
    }

    uint8_t current_gear() const noexcept { return gear_; }
    uint8_t max_gear() const noexcept { return max_gear_; }
    bool is_demoted() const noexcept { return (gear_ <= 1u) || (demote_cooldown_ > 0u); }
    double alpha_ema() const noexcept { return alpha_ema_; }

    /// Real measured cycle cost ratio `r_g = T_g / T_1` relative to Gear 1 baseline.
    double cycle_ratio(uint8_t g) const noexcept {
        const uint8_t idx = (g < kNumGears) ? g : (kNumGears - 1u);
        const double t1 = (cycle_ms_ema_[1] > 1.0) ? cycle_ms_ema_[1] : 1.0;
        return cycle_ms_ema_[idx] / t1;
    }

    double cycle_ms_ema(uint8_t g) const noexcept {
        return cycle_ms_ema_[(g < kNumGears) ? g : (kNumGears - 1u)];
    }

    double emitted_ema(uint8_t g) const noexcept {
        return emitted_ema_[(g < kNumGears) ? g : (kNumGears - 1u)];
    }

    /// Throughput proxy `E_g / r_g` (strictly proportional to real wall-clock tok/s).
    double effective_score(uint8_t g) const noexcept {
        const uint8_t idx = (g < kNumGears) ? g : (kNumGears - 1u);
        const double r = cycle_ratio(idx);
        return (r > 1e-6) ? (emitted_ema_[idx] / r) : 0.0;
    }

    uint64_t gear_rounds(uint8_t g) const noexcept {
        return gear_rounds_[(g < kNumGears) ? g : (kNumGears - 1u)];
    }

private:
    /// Expected emitted tokens `E_cand` for upper gear `next_g`: anchors on empirical `emitted_ema_[gear_]`
    /// plus marginal geometric gain for the additional draft width, blended with empirical `emitted_ema_[next_g]` once observed.
    double candidate_emitted(uint8_t next_g) const noexcept {
        const uint32_t k_cur = gear_draft_width(gear_, cfg_.max_draft_cap);
        const uint32_t k_nxt = gear_draft_width(next_g, cfg_.max_draft_cap);
        const double al = (std::max)(0.0, (std::min)(0.98, alpha_ema_));
        auto geom_k = [&](uint32_t k) -> double {
            double g = 1.0;
            double p = 1.0;
            for (uint32_t i = 0u; i < k; ++i) {
                p *= al;
                g += p;
            }
            return g;
        };
        const double delta_g = (k_nxt > k_cur) ? (geom_k(k_nxt) - geom_k(k_cur)) : 0.0;
        const double tree_bonus = (next_g >= 2u && al >= 0.35) ? (0.20 * al) : 0.0;
        double est = emitted_ema_[gear_] + delta_g + tree_bonus;
        const double cap_e = 1.0 + (double) k_nxt;
        if (est > cap_e) est = cap_e;
        if (gear_samples_[next_g] == 0u) return est;
        return 0.5 * emitted_ema_[next_g] + 0.5 * est;
    }

    Config cfg_{};
    uint8_t max_gear_ = 3u;
    uint8_t gear_ = 2u;
    double cycle_ms_ema_[kNumGears] = {};
    double emitted_ema_[kNumGears] = {};
    uint64_t gear_samples_[kNumGears] = {};
    uint64_t gear_rounds_[kNumGears] = {};
    double alpha_ema_ = 0.55;
    uint32_t promote_streak_ = 0u;
    uint32_t zero_accept_streak_ = 0u;
    uint32_t low_alpha_streak_ = 0u;
    uint32_t gear0_rounds_since_probe_ = 0u;
    uint32_t gear1_rounds_since_probe_ = 0u;
    uint32_t demote_cooldown_ = 0u;
    bool probing_from_gear0_ = false;
    bool probing_from_gear1_ = false;
};

/// Device USM per-round indirect control block for DSpark single Command Graph replay.
struct alignas(64) DsparkStepCtrl {
    int32_t pos0 = 0;
    int32_t anchor_tok = 0;
    uint32_t n_block = 0u;
    uint32_t step_seq = 0u;
    uint32_t _pad[12] = {};
};
static_assert(std::is_trivially_copyable_v<DsparkStepCtrl>, "DsparkStepCtrl must be trivially copyable");
static_assert(sizeof(DsparkStepCtrl) == 64u, "DsparkStepCtrl must be 64 B");

/// Device USM per-round indirect control block for DS4 40-layer Trunk Sub-Graph replay.
/// Holds every per-round varying scalar and XT-7B tree metadata so recorded Command Graphs remain 100% invariant
/// across changing `pos0`, `tree_mode` (`off`/`auto`/`force_tree`), `T1/T2` masks, and `l2_gpu_split` settings.
struct alignas(64) Ds4StepCtrl {
    int32_t pos0 = 0;
    uint32_t step_seq = 0u;
    int32_t swa_min_pos_dec = 0;
    uint32_t need_h_x = 0u;
    float cvec_scale1 = 0.0f;
    float cvec_scale2 = 0.0f;
    uint32_t _pad0[2] = {};
    Ds4TreeMeta tree{};
    uint8_t _pad1[7] = {};
    Ds4ExplicitPos epos{};
};
static_assert(std::is_trivially_copyable_v<Ds4StepCtrl>, "Ds4StepCtrl must be trivially copyable");

/// Pinned Host USM per-layer Doorbell slot for zero-`router_d2h_ev.wait()` overlap between GPU Shared Expert
/// and Host L2 `q_copy_` H2D DMA + L3 Dual-NVMe async prefetch.
struct alignas(64) Ds4DecodeSyncSlot {
    volatile uint32_t route_seq;
    uint32_t tc;
    uint32_t _pad0[14];
    int32_t rids[kDs4MaxDoorbellTc * kDs4MaxDoorbellTopK];
    float   rwts[kDs4MaxDoorbellTc * kDs4MaxDoorbellTopK];
    alignas(64) float h_norm[kDs4MaxDoorbellTc * kDs4MaxDoorbellD];
};
static_assert((alignof(Ds4DecodeSyncSlot) % 64u) == 0u, "Ds4DecodeSyncSlot must be 64-byte aligned");

/// Pure C++20 helper: given a CCD0 L3 logical processor mask and per-physical-core logical masks,
/// pick up to `max_cores` (default 8) distinct physical cores inside `ccd0_mask` (1 logical thread/core, no SMT clash).
inline uint64_t select_single_ccd_physical_mask(uint64_t ccd0_mask,
                                                const uint64_t* core_masks, size_t n_cores,
                                                uint32_t max_cores = 8u,
                                                uint32_t* out_selected_count = nullptr) noexcept {
    uint64_t out_mask = 0ull;
    uint32_t cnt = 0u;
    if (ccd0_mask != 0ull && core_masks != nullptr && n_cores > 0u) {
        for (size_t i = 0u; i < n_cores && cnt < max_cores; ++i) {
            const uint64_t m = core_masks[i] & ccd0_mask;
            if (m == 0ull) continue;
            // Lowest set bit inside this physical core (primary logical CPU, avoids SMT sibling contention).
            const uint64_t lsb = m & (~m + 1ull);
            if ((out_mask & lsb) == 0ull) {
                out_mask |= lsb;
                ++cnt;
            }
        }
    }
    if (out_selected_count != nullptr) *out_selected_count = cnt;
    return out_mask;
}

/// Phase XT-11A: Pure C++20 helper for lossless T>0 DSpark Draft Proposal Temperature Sharpening.
/// When `auto_mode` is true:
///   - T <= 0.15 -> 1.0f (Greedy T=0.0 and ultra-low temperature are bit-identical to legacy)
///   - 0.15 < T < 0.40 -> linear interpolation from 1.0f down to 0.65f
///   - T >= 0.40 -> 0.65f (empirical sweet spot for Japanese + Code lossless rejection sampling)
inline float resolve_dspark_draft_temp_scale(float temperature, bool auto_mode, float fixed_scale) noexcept {
    if (!auto_mode) {
        return (std::isfinite(fixed_scale) && fixed_scale > 0.0f) ? fixed_scale : 1.0f;
    }
    if (!std::isfinite(temperature) || temperature <= 0.15f) return 1.0f;
    if (temperature >= 0.40f) return 0.65f;
    return 1.0f - ((temperature - 0.15f) / 0.25f) * 0.35f;
}

/// Parse `--dspark-draft-temp-scale auto|<float>` or IPC `draft_temp_scale=auto|<float>`.
inline bool parse_dspark_draft_temp_scale(const std::string& val, bool& out_auto, float& out_scale) noexcept {
    if (val == "auto" || val == "AUTO" || val == "Auto") {
        out_auto = true;
        out_scale = 1.0f;
        return true;
    }
    char* endp = nullptr;
    const float f = std::strtof(val.c_str(), &endp);
    if (endp == val.c_str() || !std::isfinite(f) || f <= 0.0f) {
        return false;
    }
    out_auto = false;
    out_scale = f;
    return true;
}

}  // namespace archi_own::ds4_tree
