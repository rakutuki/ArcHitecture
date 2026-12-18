// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/memory/m5_vram_planner.hpp - B70 32 GB L1 VRAM & Host RAM placement planner for Mistral 5 Nano (NemoChonk).
//
// Placement strategy (practical, zero-pack, high-throughput):
//   * `token_embd.weight` (~1.50 GiB BF16) lives in Host RAM (1 row lookup per token -> negligible PCIe cost),
//     freeing 1.50 GiB of VRAM for ~1,280 additional L1 MXFP4 expert slots.
//   * All non-routed trunk weights (GDP/DSA/Dense/Shared/Latent/Router/output.weight) live in VRAM.
//   * WDDM safety headroom (default 1.20 GiB) + runtime scratch (default 0.45 GiB) + FP8 KV + GDP/Conv states
//     are deducted before sizing L1 MXFP4 expert slots (~6,650 / 14,336 slots on a 32 GB Arc Pro B70).
//   * Remaining cold MXFP4 experts (~24 GiB) stay in Host RAM (zero-copy mmap or pinned host slab) and run
//     asynchronously on Zen 5 AVX-512 CPU threads overlapped with GPU Attention + Shared Expert.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "m5_gguf_loader.hpp"

namespace archi_own::m5_mem {

struct M5VramBudgetConfig {
    uint64_t total_vram_bytes = 32ull * 1024ull * 1024ull * 1024ull;
    uint64_t wddm_reserve_bytes = 1250ull * 1024ull * 1024ull;        // 1,250 MiB WDDM headroom (>= 1,100 MiB guard + 150 MiB)
    uint64_t scratch_bytes = 256ull * 1024ull * 1024ull;              // ~256 MiB activation scratch
    uint32_t max_ctx = 32768u;
    int32_t l1_slots_override = -1;   // -1 = auto from VRAM budget, >= 0 = explicit slot cap
    bool token_embd_on_host = true;   // Always keep 1.50 GiB token_embd in Host RAM by default
    bool trunk_fp8 = true;            // Quantize eligible 2D BF16 trunk layers to Per-Row FP8 E4M3 on load
    bool trunk_fp8_output = true;     // Also quantize output head (lm_head) to Per-Row FP8 E4M3
    uint32_t min_slots_per_moe_layer = 64u;  // Guaranteed floor per MoE layer for non-uniform profile placement
    bool cvec_enabled = false;
    uint32_t cvec_rank = 2u;
};

struct M5ExpertSlotId {
    uint32_t layer = 0u;
    uint32_t expert = 0u;
};

struct M5PlacementPlan {
    uint64_t trunk_vram_bytes = 0u;
    uint64_t kv_and_state_vram_bytes = 0u;
    uint64_t cvec_vram_bytes = 0u;
    uint64_t scratch_vram_bytes = 0u;
    uint64_t wddm_reserve_bytes = 0u;
    uint64_t available_for_l1_bytes = 0u;

    uint64_t bytes_per_expert = 0u;
    uint32_t total_expert_slots = 0u;
    uint32_t l1_expert_slots = 0u;
    uint32_t host_cold_expert_slots = 0u;
    uint64_t l1_vram_bytes = 0u;
    uint64_t host_cold_bytes = 0u;
    uint64_t host_embd_bytes = 0u;
    uint64_t projected_vram_used_bytes = 0u;
    uint64_t projected_vram_free_bytes = 0u;

    // Flat map: for MoE layer `il` and expert `e`, `slot_table[il * n_expert + e]` is:
    //   >= 0 -> L1 VRAM slot index in [0, l1_expert_slots)
    //   -1   -> Host RAM (cold expert executed via CPU AVX-512 / AVX2)
    std::vector<int32_t> slot_table;
    std::vector<M5ExpertSlotId> l1_slot_owners;  // [l1_expert_slots]
};

inline uint64_t align_up_64(uint64_t v, uint64_t a = 256ull) noexcept {
    return (v + a - 1ull) & ~(a - 1ull);
}

/// Compute DSA FP8 KV + Indexer FP8 K + GDP [h, d_qk, d_v] + Conv [k-1, channels] resident VRAM bytes.
inline uint64_t estimate_m5_kv_and_state_bytes(const m5_io::M5HParams& hp, uint32_t max_ctx) noexcept {
    const uint64_t n_dsa = hp.num_dsa_layers();
    const uint64_t n_gdp = hp.num_gdp_layers();
    // Per DSA layer per token:
    //   K_fp8: head_dim (256 B) + scale (1 * 4 B or per-head/per-block scale -> 8 B)
    //   V_fp8: head_dim (256 B) + scale (8 B)
    //   Idx_K_fp8: indexer_head_dim (128 B) + scale (4 B)
    //   Total ~= 660 B/layer/tok (close to 640 B/layer/tok; allocate exact padded size)
    const uint64_t k_bytes = (uint64_t) hp.head_dim;       // 256 B FP8
    const uint64_t v_bytes = (uint64_t) hp.head_dim;       // 256 B FP8
    const uint64_t ik_bytes = (uint64_t) hp.indexer_head_dim;  // 128 B FP8
    const uint64_t scale_bytes = 16u;                      // 3 FP32 scales + pad
    const uint64_t kv_per_layer = (uint64_t) max_ctx * (k_bytes + v_bytes + ik_bytes + scale_bytes);

    // Per GDP layer:
    //   S [h, d_qk, d_v] FP32 = 24 * 128 * 64 * 4 = 786,432 B (~0.75 MiB/layer -> ~24 MiB for 32 layers)
    //   Conv [conv_k - 1, channels] FP32 = 3 * 16896 * 4 = 202,752 B (~6.2 MiB for 32 layers)
    const uint64_t gdp_state = (uint64_t) hp.ssm_n_group * hp.ssm_d_state * hp.d_v() * sizeof(float);
    const uint64_t conv_state = (uint64_t) (hp.ssm_conv_k - 1u) * hp.gdp_qkv_channels() * sizeof(float);
    return align_up_64(n_dsa * kv_per_layer) + align_up_64(n_gdp * (gdp_state + conv_state));
}

/// Build the deterministic L1 VRAM + Host RAM placement plan for `model`.
/// Optional `priority_order` lists (layer, expert) pairs in descending hotness (e.g., from router profile).
inline M5PlacementPlan build_m5_placement_plan(
    const m5_io::M5GgufModel& model,
    const M5VramBudgetConfig& cfg,
    const std::vector<M5ExpertSlotId>* priority_order = nullptr) {
    M5PlacementPlan plan{};
    const auto& hp = model.hparams();
    plan.wddm_reserve_bytes = cfg.wddm_reserve_bytes;
    plan.scratch_vram_bytes = cfg.scratch_bytes;
    plan.host_embd_bytes = model.tok_embd().nbytes;

    // 1. Sum trunk weights destined for VRAM (everything except token_embd if host-placed, and routed MoE experts).
    uint64_t trunk = 0u;
    auto add_t = [&](const m5_io::M5TensorView& tv) {
        if (tv.valid()) trunk += align_up_64(tv.nbytes);
    };
    auto add_lin = [&](const m5_io::M5TensorView& tv, bool allow_fp8) {
        if (!tv.valid()) return;
        const bool fp8 = cfg.trunk_fp8 && allow_fp8 &&
                         (tv.gtype == m5_io::kGgmlTypeBf16 || tv.gtype == m5_io::kGgmlTypeF16 || tv.gtype == m5_io::kGgmlTypeF32);
        if (fp8) {
            trunk += align_up_64(tv.ne[0] * tv.ne[1]) + align_up_64(tv.ne[1] * sizeof(float));
        } else {
            trunk += align_up_64(tv.nbytes);
        }
    };
    if (!cfg.token_embd_on_host) add_t(model.tok_embd());
    add_t(model.output_norm());
    add_t(model.hc_head_read());
    add_lin(model.output(), cfg.trunk_fp8_output);

    uint64_t expert_bytes = 0u;
    uint32_t n_moe_layers = 0u;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        const auto& l = model.layer(il);
        add_t(l.hc_attn_read); add_t(l.hc_attn_write); add_t(l.hc_attn_mix); add_t(l.attn_norm);
        add_lin(l.wq, true); add_lin(l.wk, true); add_lin(l.wv, true); add_lin(l.wo, true);
        if (l.kind != m5_io::M5BlockKind::DsaMoe) {
            add_lin(l.wg, true); add_t(l.ssm_conv1d); add_t(l.ssm_alpha); add_t(l.ssm_beta);
            add_t(l.ssm_a); add_t(l.ssm_dt_b); add_t(l.ssm_norm);
        } else {
            add_t(l.idx_q_norm); add_t(l.idx_q_norm_b); add_t(l.idx_k_norm); add_t(l.idx_k_norm_b);
            add_lin(l.idx_attn_q_b, true); add_lin(l.idx_attn_k, true); add_t(l.idx_proj);
        }
        if (l.kind == m5_io::M5BlockKind::GdpOnly) continue;
        add_t(l.ffn_norm); add_t(l.hc_ffn_read); add_t(l.hc_ffn_write); add_t(l.hc_ffn_mix);
        if (l.kind == m5_io::M5BlockKind::GdpDense) {
            add_lin(l.ffn_up, true); add_lin(l.ffn_down, true);
        } else {
            add_t(l.hc_moe_read); add_t(l.ffn_pre_exp_norm); add_t(l.ffn_gate_inp);
            add_t(l.ffn_exp_probs_b); add_lin(l.ffn_latent_down, true); add_lin(l.ffn_latent_up, true);
            add_t(l.ffn_routed_norm); add_lin(l.ffn_up_shexp, true); add_lin(l.ffn_down_shexp, true);
            const uint64_t eb = align_up_64(l.expert_up_bytes()) + align_up_64(l.expert_down_bytes());
            if (eb > expert_bytes) expert_bytes = eb;
            ++n_moe_layers;
        }
    }
    plan.trunk_vram_bytes = trunk;
    plan.kv_and_state_vram_bytes = estimate_m5_kv_and_state_bytes(hp, cfg.max_ctx);
    plan.cvec_vram_bytes = cfg.cvec_enabled
                               ? align_up_64((uint64_t) hp.n_layer * hp.n_embd * sizeof(float) * (std::max)(1u, cfg.cvec_rank))
                               : 0u;
    plan.bytes_per_expert = expert_bytes;
    plan.total_expert_slots = n_moe_layers * hp.n_expert;

    const uint64_t fixed_vram = plan.trunk_vram_bytes + plan.kv_and_state_vram_bytes +
                                plan.cvec_vram_bytes + plan.scratch_vram_bytes + plan.wddm_reserve_bytes;
    if (cfg.total_vram_bytes > fixed_vram) {
        plan.available_for_l1_bytes = cfg.total_vram_bytes - fixed_vram;
    } else {
        plan.available_for_l1_bytes = 0u;
    }

    uint32_t max_fit = (expert_bytes > 0u) ? (uint32_t) (plan.available_for_l1_bytes / expert_bytes) : 0u;
    if (max_fit > plan.total_expert_slots) max_fit = plan.total_expert_slots;
    if (cfg.l1_slots_override >= 0) {
        plan.l1_expert_slots = (std::min)(max_fit, (uint32_t) cfg.l1_slots_override);
    } else {
        plan.l1_expert_slots = max_fit;
    }
    plan.host_cold_expert_slots = plan.total_expert_slots - plan.l1_expert_slots;
    plan.l1_vram_bytes = (uint64_t) plan.l1_expert_slots * expert_bytes;
    plan.host_cold_bytes = (uint64_t) plan.host_cold_expert_slots * expert_bytes;
    plan.projected_vram_used_bytes = plan.trunk_vram_bytes + plan.kv_and_state_vram_bytes +
                                     plan.cvec_vram_bytes + plan.scratch_vram_bytes + plan.l1_vram_bytes;
    plan.projected_vram_free_bytes = (cfg.total_vram_bytes > plan.projected_vram_used_bytes)
                                         ? (cfg.total_vram_bytes - plan.projected_vram_used_bytes)
                                         : 0u;

    // 2. Populate slot_table[il * n_expert + e]
    plan.slot_table.assign((size_t) hp.n_layer * hp.n_expert, -1);
    plan.l1_slot_owners.reserve(plan.l1_expert_slots);

    auto assign_slot = [&](uint32_t il, uint32_t e) {
        if (plan.l1_slot_owners.size() >= plan.l1_expert_slots) return;
        if (il >= hp.n_layer || e >= hp.n_expert) return;
        const auto kind = hp.block_kind[il];
        if (kind != m5_io::M5BlockKind::GdpMoe && kind != m5_io::M5BlockKind::DsaMoe) return;
        int32_t& cell = plan.slot_table[(size_t) il * hp.n_expert + e];
        if (cell >= 0) return;
        cell = (int32_t) plan.l1_slot_owners.size();
        plan.l1_slot_owners.push_back(M5ExpertSlotId{il, e});
    };

    // First honor learned priority order if provided, guaranteeing >= min_slots_per_moe_layer per MoE layer.
    if (priority_order != nullptr && !priority_order->empty()) {
        const uint32_t floor_per_layer =
            (n_moe_layers > 0u && plan.l1_expert_slots >= n_moe_layers * cfg.min_slots_per_moe_layer)
                ? (std::min)(cfg.min_slots_per_moe_layer, hp.n_expert)
                : ((n_moe_layers > 0u) ? (plan.l1_expert_slots / n_moe_layers) : 0u);
        if (floor_per_layer > 0u) {
            std::vector<uint32_t> layer_cnt(hp.n_layer, 0u);
            for (const auto& id : *priority_order) {
                if (id.layer < hp.n_layer && layer_cnt[id.layer] < floor_per_layer) {
                    const size_t before = plan.l1_slot_owners.size();
                    assign_slot(id.layer, id.expert);
                    if (plan.l1_slot_owners.size() > before) ++layer_cnt[id.layer];
                }
            }
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                const auto kind = hp.block_kind[il];
                if (kind != m5_io::M5BlockKind::GdpMoe && kind != m5_io::M5BlockKind::DsaMoe) continue;
                for (uint32_t e = 0; e < hp.n_expert && layer_cnt[il] < floor_per_layer; ++e) {
                    const size_t before = plan.l1_slot_owners.size();
                    assign_slot(il, e);
                    if (plan.l1_slot_owners.size() > before) ++layer_cnt[il];
                }
            }
        }
        // Assign all remaining L1 slots by global descending frequency across all 28 MoE layers.
        for (const auto& id : *priority_order) {
            if (plan.l1_slot_owners.size() >= plan.l1_expert_slots) break;
            assign_slot(id.layer, id.expert);
        }
    }
    // Fill remaining L1 slots uniformly round-robin across all MoE layers (balanced initial residency).
    for (uint32_t e = 0; e < hp.n_expert && plan.l1_slot_owners.size() < plan.l1_expert_slots; ++e) {
        for (uint32_t il = 0; il < hp.n_layer && plan.l1_slot_owners.size() < plan.l1_expert_slots; ++il) {
            assign_slot(il, e);
        }
    }
    // Canonicalize L1 slot indices in (layer, expert) ascending order so each layer's L1 experts occupy a
    // single contiguous VRAM range -> enables 1 bulk DMA transfer per layer during startup (4x faster NVMe load!).
    std::sort(plan.l1_slot_owners.begin(), plan.l1_slot_owners.end(),
              [](const M5ExpertSlotId& a, const M5ExpertSlotId& b) {
                  if (a.layer != b.layer) return a.layer < b.layer;
                  return a.expert < b.expert;
              });
    for (size_t s = 0; s < plan.l1_slot_owners.size(); ++s) {
        const auto& own = plan.l1_slot_owners[s];
        plan.slot_table[(size_t) own.layer * hp.n_expert + own.expert] = (int32_t) s;
    }
    return plan;
}

/// Zero-dependency parser for `--expert-profile <json>` produced by `--dump-expert-freq`.
/// Expects `"layers": { "<il>": [c0, c1, ...], ... }` and outputs `(layer, expert)` sorted by global descending count.
inline bool load_m5_expert_profile_json(
    const std::string& path,
    const m5_io::M5HParams& hp,
    std::vector<M5ExpertSlotId>& out_priority,
    std::string& err) {
    std::ifstream f(path);
    if (!f) {
        err = "m5_profile: cannot open expert profile: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();

    const size_t layers_pos = s.find("\"layers\"");
    if (layers_pos == std::string::npos) {
        err = "m5_profile: missing \"layers\" key in " + path;
        return false;
    }
    size_t pos = s.find('{', layers_pos);
    if (pos == std::string::npos) {
        err = "m5_profile: malformed \"layers\" object in " + path;
        return false;
    }
    ++pos;

    struct Entry {
        uint64_t count;
        uint32_t layer;
        uint32_t expert;
    };
    std::vector<Entry> entries;
    entries.reserve((size_t) hp.num_moe_layers() * hp.n_expert);

    auto skip_ws = [&]() {
        while (pos < s.size() && std::isspace((unsigned char) s[pos])) ++pos;
    };

    while (pos < s.size()) {
        skip_ws();
        if (pos >= s.size() || s[pos] == '}') break;
        if (s[pos] == ',') { ++pos; continue; }
        if (s[pos] != '"') {
            err = "m5_profile: expected layer key string in " + path;
            return false;
        }
        ++pos;
        const size_t k0 = pos;
        while (pos < s.size() && s[pos] != '"') ++pos;
        if (pos >= s.size()) {
            err = "m5_profile: unterminated layer key in " + path;
            return false;
        }
        const uint32_t il = (uint32_t) std::strtoul(s.substr(k0, pos - k0).c_str(), nullptr, 10);
        ++pos;
        skip_ws();
        if (pos >= s.size() || s[pos] != ':') {
            err = "m5_profile: expected ':' after layer key in " + path;
            return false;
        }
        ++pos;
        skip_ws();
        if (pos >= s.size() || s[pos] != '[') {
            err = "m5_profile: expected '[' for layer counts in " + path;
            return false;
        }
        ++pos;
        uint32_t eid = 0u;
        while (pos < s.size()) {
            skip_ws();
            if (pos >= s.size()) break;
            if (s[pos] == ']') { ++pos; break; }
            if (s[pos] == ',') { ++pos; continue; }
            char* endp = nullptr;
            const uint64_t cnt = std::strtoull(s.c_str() + pos, &endp, 10);
            if (!endp || endp == s.c_str() + pos) {
                err = "m5_profile: invalid count integer in " + path;
                return false;
            }
            pos = (size_t) (endp - s.c_str());
            if (il < hp.n_layer && eid < hp.n_expert) {
                const auto kind = hp.block_kind[il];
                if (kind == m5_io::M5BlockKind::GdpMoe || kind == m5_io::M5BlockKind::DsaMoe) {
                    entries.push_back(Entry{cnt, il, eid});
                }
            }
            ++eid;
        }
    }

    if (entries.empty()) {
        err = "m5_profile: no valid MoE layer entries found in " + path;
        return false;
    }
    std::stable_sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
    out_priority.clear();
    out_priority.reserve(entries.size());
    for (const auto& e : entries) {
        out_priority.push_back(M5ExpertSlotId{e.layer, e.expert});
    }
    return true;
}

}  // namespace archi_own::m5_mem
