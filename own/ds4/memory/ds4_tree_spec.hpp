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

namespace archi_own::ds4_tree {

static constexpr uint32_t kMaxTreeNodes = 8u;
static constexpr uint32_t kMaxVerifyWindow = 6u;

/// Runtime speculative tree mode (CLI `--dspark-tree-mode`, `--serve SET_OPT tree_mode=...`).
enum class Ds4TreeMode : uint8_t {
    Auto = 0u,
    Off = 1u,
    ForceTree = 2u,
};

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

}  // namespace archi_own::ds4_tree
