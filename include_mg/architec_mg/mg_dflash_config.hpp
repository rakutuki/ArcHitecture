// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// include_mg/architec_mg/mg_dflash_config.hpp - DFlash-2 (5-layer non-causal block-diffusion
// drafter with grouped 2-tap dynamic conv & Top-16 pairwise path selector) configuration,
// zero-copy GGUF v2/v3 loader, and dynamic 3-gear controller for ArcHitecture-MG.
//
// Verified against Unsloth `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (81 tensors, 1,883,987,232 B):
//   * general.architecture = "dflash", block_count = 5, hidden_size = 6656, ffn = 19968
//   * head_count = 32, head_count_kv = 8, head_dim = 128, causal = False, sliding_window = 2048
//   * rope_theta = 500000.0, NeoX split-half RoPE (LLAMA_ROPE_TYPE_NEOX)
//   * conv_kernel_size = 2, conv_group_size = 16 -> conv_proj_out = 2 * 2 * (6656 / 16) = 1664
//   * selector_rank = 256, selector_top_k = 16, mask_token_id = 201818
//   * target_layers = [2, 14, 26, 38, 50] (0-indexed layer inputs == outputs of layers {1, 13, 25, 37, 49})
//   * Shares target model's token_embd (NO embedding RMSNorm) and lm_head (raw logits into selector).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "mg_config.hpp"
#include "mg_gguf_loader.hpp"

namespace archi_mg {

inline constexpr uint32_t kMgDFlashVerifyM8          = 8u;       // Gear 1/2 fixed M=8 SYCL Graph (1 anchor + up to K=7)
inline constexpr uint32_t kMgDFlashMaxVerifyM        = 16u;      // Max fixed M=16 SYCL Graph (1 anchor + max K=15)
inline constexpr uint32_t kMgDFlashMaxDraftK         = 15u;      // Max draft tokens per cycle (Gear 3)
inline constexpr uint32_t kMgDFlashGear1DraftK       = 4u;       // Gear 1 draft tokens per cycle (M=5 active in M=8 Graph)
inline constexpr uint32_t kMgDFlashGear2DraftK       = 7u;       // Gear 2 draft tokens per cycle (M=8 active in M=8 Graph)
inline constexpr uint32_t kMgDFlashGear3DraftK       = 15u;      // Gear 3 draft tokens per cycle (M=16 active in M=16 Graph)
inline constexpr uint32_t kMgDFlashDefaultLayers     = 5u;
inline constexpr uint32_t kMgDFlashDefaultHeads      = 32u;
inline constexpr uint32_t kMgDFlashDefaultKvHeads    = 8u;
inline constexpr uint32_t kMgDFlashDefaultHeadDim    = 128u;
inline constexpr uint32_t kMgDFlashDefaultSwa        = 2048u;
inline constexpr uint32_t kMgDFlashDefaultConvK      = 2u;
inline constexpr uint32_t kMgDFlashDefaultConvGroup  = 16u;
inline constexpr uint32_t kMgDFlashDefaultSelRank    = 256u;
inline constexpr uint32_t kMgDFlashDefaultSelTopK    = 16u;
inline constexpr int32_t  kMgDFlashDefaultMaskToken  = 201818;

enum class MgDraftGearMode : uint8_t {
    Auto = 0, // Dynamic 4-gear EMA controller (Gear 0 / Gear 1 K=4 / Gear 2 K=7 / Gear 3 K=15)
    Off  = 1, // Force Gear 0 (M=1 single-token Graph, DFlash-2 bypassed)
    K4   = 2, // Force Gear 1 (K=4, M=5 active inside fixed M=8 Graph)
    K7   = 3, // Force Gear 2 (K=7, M=8 full fixed M=8 Graph)
    K15  = 4, // Force Gear 3 (K=15, M=16 full fixed M=16 Graph)
};

inline const char* mg_draft_gear_mode_name(MgDraftGearMode m) noexcept {
    switch (m) {
        case MgDraftGearMode::Off:  return "off";
        case MgDraftGearMode::K4:   return "k4";
        case MgDraftGearMode::K7:   return "k7";
        case MgDraftGearMode::K15:  return "k15";
        case MgDraftGearMode::Auto:
        default:                    return "auto";
    }
}

inline bool parse_mg_draft_gear_mode(std::string_view s, MgDraftGearMode& out) noexcept {
    if (s == "auto" || s == "AUTO" || s == "default") { out = MgDraftGearMode::Auto; return true; }
    if (s == "off"  || s == "OFF"  || s == "gear0" || s == "0") { out = MgDraftGearMode::Off; return true; }
    if (s == "k4"   || s == "K4"   || s == "gear1" || s == "4") { out = MgDraftGearMode::K4; return true; }
    if (s == "k7"   || s == "K7"   || s == "gear2" || s == "7") { out = MgDraftGearMode::K7; return true; }
    if (s == "k15"  || s == "K15"  || s == "gear3" || s == "15") { out = MgDraftGearMode::K15; return true; }
    return false;
}

/// Dynamic 4-gear speculative decoding controller based on recent accepted-length EMA:
///   * Gear 0 (K=0,  M=1 Graph):  EMA < 1.65 (protects Japanese T=1.0 dialogue from > -1.0% regression)
///                                with periodic Gear 1 probe every 48 single-token steps.
///   * Gear 1 (K=4,  M=5 active): reuses fixed M=8 Graph with Straight-Line zero-fill mask.
///   * Gear 2 (K=7,  M=8 active): full M=8 VNNI XMX Graph (optimal for Python coding p~0.70).
///   * Gear 3 (K=15, M=16 active): full M=16 VNNI XMX Graph (Phase MG-5.1 Shared-B SGM=2 HALF128;
///                                 B70 cycle ratio r_new=1.135-1.140 -> break-even p*~0.781, E[7]=3.93, E[15]=4.47;
///                                 enters on EMA >= 4.50 or 2 consecutive 8/8 full accepts, exits on EMA < 4.45).
struct MgDraftGearStats {
    uint64_t total_cycles = 0u;
    uint64_t spec_cycles = 0u;
    uint64_t gear0_steps = 0u;
    uint64_t gear1_cycles = 0u;
    uint64_t gear2_cycles = 0u;
    uint64_t gear3_cycles = 0u;
    uint64_t total_drafted = 0u;
    uint64_t total_accepted_drafts = 0u; // accepted draft tokens excluding anchor/bonus
    uint64_t total_emitted_tokens = 0u;  // total tokens emitted (anchor/bonus + accepted drafts)
    double   ema_accept_len = 2.5;       // EMA of emitted tokens per cycle (1.0 = zero draft accepted)
    uint32_t current_gear = 2u;
    double   draft_ms_total = 0.0;
    double   verify_ms_total = 0.0;
    double   inject_ms_total = 0.0;

    double mean_accept_len() const noexcept {
        return (spec_cycles > 0u)
            ? (static_cast<double>(total_accepted_drafts + spec_cycles) / static_cast<double>(spec_cycles))
            : 1.0;
    }
    double draft_accept_rate() const noexcept {
        return (total_drafted > 0u)
            ? (static_cast<double>(total_accepted_drafts) / static_cast<double>(total_drafted))
            : 0.0;
    }
};

class MgDraftGearController {
public:
    static constexpr double   kGear0ExitThreshold      = 1.65; // below -> drop to Gear 0 (protects T=1.0 dialogue)
    static constexpr double   kGear1DemoteThreshold    = 2.15; // Gear 2 -> Gear 1 hysteresis demotion
    static constexpr double   kGear2EnterThreshold     = 2.55; // Gear 1 -> Gear 2 promotion
    static constexpr double   kGear3EnterThreshold     = 4.50; // Gear 2 -> Gear 3 (K=15) promotion (Phase MG-5.1 calibrated to B70 r_new=1.135-1.140; break-even E[7]=3.93, E[15]=4.47)
    static constexpr double   kGear3ExitThreshold      = 4.45; // Gear 3 -> Gear 2 demotion anchored to Gear-3 break-even E[15](p*)=4.47 (zero false-promotion loss on Coding ~3.4 / Ja ~2.2)
    static constexpr uint32_t kGear2FullStreakForGear3 = 2u;   // 2 consecutive 8/8 full accepts -> fast Gear 3 boost for Tool JSON & Algo Code
    static constexpr double   kEmaAlpha                = 0.25; // ~8-cycle exponential window
    static constexpr uint32_t kProbeInterval           = 48u;  // probe Gear 1 every 48 M=1 steps while in Gear 0
    static constexpr uint32_t kMinWarmupSpecCycles     = 2u;   // observe >=2 spec cycles before dropping to Gear 0

    /// Phase MG-6C: Adapt Gear-3 (K=15/M=16) hysteresis thresholds from measured `r = T(M=16) / T(M=8)`.
    /// Solves geometric break-even E[15](p*) / E[7](p*) = r via bisection so neither B70 (r~1.135)
    /// nor 258V (r~1.18-1.24) suffers false Gear-3 promotion on T=1.0 Japanese dialogue.
    void configure_for_verify_ratio(double r_m16_over_m8) noexcept {
        if (!(r_m16_over_m8 > 1.01 && r_m16_over_m8 < 1.95)) return;
        auto expected_len = [](double p, int k) noexcept -> double {
            if (p <= 0.0) return 1.0;
            if (p >= 0.999999) return static_cast<double>(k + 1);
            return (1.0 - std::pow(p, k + 1)) / (1.0 - p);
        };
        double lo = 0.05, hi = 0.995;
        for (int it = 0; it < 32; ++it) {
            const double mid = 0.5 * (lo + hi);
            const double ratio = expected_len(mid, 15) / expected_len(mid, 7);
            if (ratio < r_m16_over_m8) lo = mid;
            else                       hi = mid;
        }
        const double p_star = 0.5 * (lo + hi);
        const double e15_star = expected_len(p_star, 15);
        gear3_enter_threshold_ = (std::max)(kGear3EnterThreshold, e15_star + 0.03);
        gear3_exit_threshold_  = (std::max)(kGear3ExitThreshold,  e15_star - 0.02);
        // On slower ratio devices (r >= 1.20), require 3 consecutive 8/8 accepts before fast Gear-3 jump
        gear2_full_streak_for_gear3_ = (r_m16_over_m8 >= 1.20) ? 3u : kGear2FullStreakForGear3;
        calibrated_ratio_ = r_m16_over_m8;
    }

    double gear3_enter_threshold() const noexcept { return gear3_enter_threshold_; }
    double gear3_exit_threshold() const noexcept { return gear3_exit_threshold_; }
    uint32_t gear2_full_streak_for_gear3() const noexcept { return gear2_full_streak_for_gear3_; }
    double calibrated_verify_ratio() const noexcept { return calibrated_ratio_; }

    void reset(MgDraftGearMode mode, uint32_t initial_gear_hint = 2u) noexcept {
        mode_ = mode;
        stats_ = MgDraftGearStats{};
        gear0_cooldown_ = 0u;
        gear2_full_streak_ = 0u;
        if (mode == MgDraftGearMode::Off) {
            stats_.current_gear = 0u;
            stats_.ema_accept_len = 1.0;
        } else if (mode == MgDraftGearMode::K4) {
            stats_.current_gear = 1u;
            stats_.ema_accept_len = 1.8;
        } else if (mode == MgDraftGearMode::K7) {
            stats_.current_gear = 2u;
            stats_.ema_accept_len = 3.0;
        } else if (mode == MgDraftGearMode::K15) {
            stats_.current_gear = 3u;
            stats_.ema_accept_len = 5.0;
        } else {
            stats_.current_gear = (initial_gear_hint <= 3u) ? initial_gear_hint : 2u;
            stats_.ema_accept_len = (stats_.current_gear == 3u) ? 4.5
                : ((stats_.current_gear == 2u) ? 2.5 : ((stats_.current_gear == 1u) ? 1.8 : 1.0));
        }
    }

    /// Selects the draft token count K in {0, 4, 7, 15} for the next generation step.
    /// `remaining_budget` is the remaining tokens to generate; `active_parallel_reqs` > 1 forces Gear 0.
    uint32_t select_k(uint32_t remaining_budget, uint32_t active_parallel_reqs = 1u) noexcept {
        if (remaining_budget <= 1u || mode_ == MgDraftGearMode::Off || active_parallel_reqs > 1u) {
            stats_.current_gear = 0u;
            return 0u;
        }
        if (mode_ == MgDraftGearMode::K4) {
            stats_.current_gear = 1u;
            return (std::min)(kMgDFlashGear1DraftK, remaining_budget - 1u);
        }
        if (mode_ == MgDraftGearMode::K7) {
            stats_.current_gear = 2u;
            return (std::min)(kMgDFlashGear2DraftK, remaining_budget - 1u);
        }
        if (mode_ == MgDraftGearMode::K15) {
            stats_.current_gear = 3u;
            return (std::min)(kMgDFlashGear3DraftK, remaining_budget - 1u);
        }

        // Auto 4-gear mode
        if (stats_.current_gear == 0u) {
            if (gear0_cooldown_ >= kProbeInterval) {
                gear0_cooldown_ = 0u;
                stats_.current_gear = 1u;
                return (std::min)(kMgDFlashGear1DraftK, remaining_budget - 1u);
            }
            return 0u;
        }
        if (stats_.current_gear == 1u) {
            return (std::min)(kMgDFlashGear1DraftK, remaining_budget - 1u);
        }
        if (stats_.current_gear == 2u) {
            return (std::min)(kMgDFlashGear2DraftK, remaining_budget - 1u);
        }
        return (std::min)(kMgDFlashGear3DraftK, remaining_budget - 1u);
    }

    /// Records the outcome of one cycle: `k_drafted` in {0..15}, `n_emitted` in {1..k_drafted+1}.
    void observe(uint32_t k_drafted, uint32_t n_emitted) noexcept {
        ++stats_.total_cycles;
        stats_.total_emitted_tokens += n_emitted;
        if (k_drafted == 0u) {
            ++stats_.gear0_steps;
            ++gear0_cooldown_;
            gear2_full_streak_ = 0u;
            return;
        }
        ++stats_.spec_cycles;
        if (k_drafted <= kMgDFlashGear1DraftK) ++stats_.gear1_cycles;
        else if (k_drafted <= kMgDFlashGear2DraftK) ++stats_.gear2_cycles;
        else ++stats_.gear3_cycles;

        stats_.total_drafted += k_drafted;
        const uint32_t acc_drafts = (n_emitted > 0u) ? (n_emitted - 1u) : 0u;
        stats_.total_accepted_drafts += acc_drafts;

        const double obs = static_cast<double>(n_emitted);
        if (stats_.spec_cycles == 1u) {
            stats_.ema_accept_len = obs;
        } else {
            stats_.ema_accept_len = kEmaAlpha * obs + (1.0 - kEmaAlpha) * stats_.ema_accept_len;
        }

        if (k_drafted == kMgDFlashGear2DraftK && n_emitted == kMgDFlashGear2DraftK + 1u) {
            ++gear2_full_streak_;
        } else {
            gear2_full_streak_ = 0u;
        }

        if (mode_ == MgDraftGearMode::Auto) {
            if (stats_.spec_cycles >= kMinWarmupSpecCycles && stats_.ema_accept_len < kGear0ExitThreshold) {
                stats_.current_gear = 0u;
                gear0_cooldown_ = 0u;
                gear2_full_streak_ = 0u;
            } else if (stats_.current_gear == 3u) {
                if (stats_.ema_accept_len < gear3_exit_threshold_) {
                    stats_.current_gear = (stats_.ema_accept_len < kGear1DemoteThreshold) ? 1u : 2u;
                }
            } else if (stats_.current_gear == 2u) {
                if (stats_.ema_accept_len >= gear3_enter_threshold_ || gear2_full_streak_ >= gear2_full_streak_for_gear3_) {
                    stats_.current_gear = 3u;
                    gear2_full_streak_ = 0u;
                } else if (stats_.ema_accept_len < kGear1DemoteThreshold) {
                    stats_.current_gear = 1u;
                }
            } else {
                if (stats_.ema_accept_len >= gear3_enter_threshold_) {
                    stats_.current_gear = 3u;
                } else if (stats_.ema_accept_len >= kGear2EnterThreshold) {
                    stats_.current_gear = 2u;
                } else {
                    stats_.current_gear = 1u;
                }
            }
        }
    }

    void add_cycle_timings(double draft_ms, double verify_ms, double inject_ms) noexcept {
        stats_.draft_ms_total += draft_ms;
        stats_.verify_ms_total += verify_ms;
        stats_.inject_ms_total += inject_ms;
    }

    MgDraftGearMode mode() const noexcept { return mode_; }
    const MgDraftGearStats& stats() const noexcept { return stats_; }

private:
    MgDraftGearMode mode_ = MgDraftGearMode::Auto;
    MgDraftGearStats stats_{};
    uint32_t gear0_cooldown_ = 0u;
    uint32_t gear2_full_streak_ = 0u;
    double gear3_enter_threshold_ = kGear3EnterThreshold;
    double gear3_exit_threshold_  = kGear3ExitThreshold;
    uint32_t gear2_full_streak_for_gear3_ = kGear2FullStreakForGear3;
    double calibrated_ratio_ = 1.135;
};

struct MgDFlashConfig {
    std::string architecture       = "dflash";
    uint32_t num_layers            = kMgDFlashDefaultLayers;
    uint32_t hidden_size           = kMgDefaultHiddenSize;
    uint32_t intermediate_size     = kMgDefaultIntermediateSize;
    uint32_t num_attention_heads   = kMgDFlashDefaultHeads;
    uint32_t num_key_value_heads   = kMgDFlashDefaultKvHeads;
    uint32_t head_dim              = kMgDFlashDefaultHeadDim;
    uint32_t sliding_window        = kMgDFlashDefaultSwa;
    uint32_t block_size            = 16u;
    uint32_t conv_kernel_size      = kMgDFlashDefaultConvK;
    uint32_t conv_group_size       = kMgDFlashDefaultConvGroup;
    uint32_t selector_rank         = kMgDFlashDefaultSelRank;
    uint32_t selector_top_k        = kMgDFlashDefaultSelTopK;
    uint32_t vocab_size            = kMgDefaultVocabSize;
    int32_t  mask_token_id         = kMgDFlashDefaultMaskToken;
    bool     causal                = false;
    float    rms_norm_eps          = kMgDefaultRmsNormEps;
    float    rope_theta            = kMgDefaultRopeTheta;
    float    logit_scale           = 0.0f; // 0 => raw shared lm_head logits (Unsloth DFlash-2 spec)
    float    final_logit_softcap   = 0.0f; // 0 => no softcap on draft logits (Unsloth DFlash-2 spec)
    bool     softcap_post_selector = false;
    std::vector<uint32_t> target_input_layers = {2u, 14u, 26u, 38u, 50u};
    std::vector<uint32_t> tap_output_layers   = {1u, 13u, 25u, 37u, 49u};

    uint32_t n_taps() const noexcept { return static_cast<uint32_t>(tap_output_layers.size()); }
    uint32_t q_dim() const noexcept { return num_attention_heads * head_dim; }
    uint32_t kv_dim() const noexcept { return num_key_value_heads * head_dim; }
    uint32_t conv_n_groups() const noexcept {
        return (conv_group_size > 0u) ? (hidden_size / conv_group_size) : 0u;
    }
    uint32_t conv_proj_dim() const noexcept { return 2u * conv_kernel_size * conv_n_groups(); }
    float attn_kq_scale() const noexcept {
        return (head_dim > 0u) ? (1.0f / std::sqrt(static_cast<float>(head_dim))) : 1.0f;
    }

    bool validate(const MgModelConfig& target, std::string& err) const {
        if (architecture != "dflash") {
            err = "dflash: unexpected general.architecture '" + architecture + "'";
            return false;
        }
        if (num_layers == 0u || hidden_size != target.hidden_size || head_dim == 0u) {
            err = "dflash: hidden_size/layers mismatch with target model";
            return false;
        }
        if (num_attention_heads == 0u || num_key_value_heads == 0u || (num_attention_heads % num_key_value_heads) != 0u) {
            err = "dflash: invalid attention head configuration";
            return false;
        }
        if (conv_kernel_size == 0u || conv_group_size == 0u || (hidden_size % conv_group_size) != 0u) {
            err = "dflash: invalid conv kernel/group configuration";
            return false;
        }
        if (selector_rank == 0u || selector_top_k == 0u || selector_top_k > 32u) {
            err = "dflash: invalid selector_rank/selector_top_k";
            return false;
        }
        if (target_input_layers.empty() || target_input_layers.size() > 8u) {
            err = "dflash: invalid target_layers count";
            return false;
        }
        for (uint32_t tl : target_input_layers) {
            if (tl == 0u || tl > target.num_hidden_layers) {
                err = "dflash: target_layer id out of range [1, target.num_hidden_layers]";
                return false;
            }
        }
        if (mask_token_id < 0 || static_cast<uint32_t>(mask_token_id) >= target.vocab_size) {
            err = "dflash: mask_token_id out of target vocab range";
            return false;
        }
        return true;
    }
};

struct MgDFlashLayerHostViews {
    MgTensorView attn_norm;
    MgTensorView attn_conv_base; // [D, conv_k, 2] F32
    MgTensorView attn_conv_proj; // [D, conv_proj_dim] BF16
    MgTensorView attn_q;
    MgTensorView attn_k;
    MgTensorView attn_v;
    MgTensorView attn_output;
    MgTensorView attn_q_norm;
    MgTensorView attn_k_norm;
    MgTensorView ffn_norm;
    MgTensorView ffn_conv_base;  // [D, conv_k, 2] F32
    MgTensorView ffn_conv_proj;  // [D, conv_proj_dim] BF16
    MgTensorView ffn_gate;
    MgTensorView ffn_up;
    MgTensorView ffn_down;
};

/// Zero-copy GGUF v2/v3 loader for DFlash-2 5-layer drafter models.
class MgDFlashGgufModel {
public:
    bool load(const std::string& path, const MgModelConfig& target_cfg, std::string& err) {
        close();
        if (!file_.open(path, err)) return false;

        const uint8_t* base = file_.data();
        const size_t fsz = file_.size();
        size_t off = 0u;

        auto read_bytes = [&](void* dst, size_t n) -> bool {
            if (off + n > fsz) { err = "dflash GGUF unexpected EOF"; return false; }
            std::memcpy(dst, base + off, n);
            off += n;
            return true;
        };
        auto read_u32 = [&](uint32_t& v) { return read_bytes(&v, 4u); };
        auto read_i32 = [&](int32_t& v) { return read_bytes(&v, 4u); };
        auto read_u64 = [&](uint64_t& v) { return read_bytes(&v, 8u); };
        auto read_f32 = [&](float& v) { return read_bytes(&v, 4u); };
        auto read_str = [&](std::string& s) -> bool {
            uint64_t n = 0u;
            if (!read_u64(n) || n > (64ull << 20) || off + n > fsz) {
                err = "dflash GGUF invalid string";
                return false;
            }
            s.assign(reinterpret_cast<const char*>(base + off), static_cast<size_t>(n));
            off += static_cast<size_t>(n);
            return true;
        };
        auto skip_val = [&](uint32_t vt, auto&& self) -> bool {
            switch (vt) {
                case 0: case 1: case 7: off += 1u; return off <= fsz;
                case 2: case 3:         off += 2u; return off <= fsz;
                case 4: case 5: case 6: off += 4u; return off <= fsz;
                case 10: case 11: case 12: off += 8u; return off <= fsz;
                case 8: { uint64_t n = 0u; if (!read_u64(n) || off + n > fsz) return false; off += static_cast<size_t>(n); return true; }
                case 9: {
                    uint32_t et = 0u; uint64_t cnt = 0u;
                    if (!read_u32(et) || !read_u64(cnt)) return false;
                    for (uint64_t i = 0u; i < cnt; ++i) {
                        if (!self(et, self)) return false;
                    }
                    return true;
                }
                default: return false;
            }
        };

        char magic[4]{};
        uint32_t version = 0u;
        uint64_t n_tensors = 0u, n_kv = 0u;
        if (!read_bytes(magic, 4u) || std::memcmp(magic, "GGUF", 4u) != 0) {
            err = "dflash invalid GGUF magic";
            close();
            return false;
        }
        if (!read_u32(version) || (version != 2u && version != 3u) || !read_u64(n_tensors) || !read_u64(n_kv)) {
            err = "dflash invalid GGUF header";
            close();
            return false;
        }

        cfg_ = MgDFlashConfig{};
        cfg_.vocab_size = target_cfg.vocab_size;
        uint64_t alignment = 32u;

        auto read_int_scalar = [&](uint32_t vt, int64_t& out) -> bool {
            if (vt == 0u) { uint8_t v = 0; if (!read_bytes(&v, 1)) return false; out = v; return true; }
            if (vt == 1u) { int8_t v = 0; if (!read_bytes(&v, 1)) return false; out = v; return true; }
            if (vt == 2u) { uint16_t v = 0; if (!read_bytes(&v, 2)) return false; out = v; return true; }
            if (vt == 3u) { int16_t v = 0; if (!read_bytes(&v, 2)) return false; out = v; return true; }
            if (vt == 4u) { uint32_t v = 0; if (!read_u32(v)) return false; out = v; return true; }
            if (vt == 5u) { int32_t v = 0; if (!read_i32(v)) return false; out = v; return true; }
            if (vt == 10u) { uint64_t v = 0; if (!read_u64(v)) return false; out = static_cast<int64_t>(v); return true; }
            if (vt == 11u) { int64_t v = 0; if (!read_bytes(&v, 8)) return false; out = v; return true; }
            return false;
        };

        for (uint64_t i = 0u; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0u;
            if (!read_str(key) || !read_u32(vt)) { close(); return false; }

            if (key == "general.architecture" && vt == 8u) {
                if (!read_str(cfg_.architecture)) { close(); return false; }
            } else if (key == "general.alignment") {
                int64_t v = 32;
                if (!read_int_scalar(vt, v)) { close(); return false; }
                if (v > 0) alignment = static_cast<uint64_t>(v);
            } else if (key == "dflash.block_count") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.num_layers = static_cast<uint32_t>(v);
            } else if (key == "dflash.embedding_length") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.hidden_size = static_cast<uint32_t>(v);
            } else if (key == "dflash.feed_forward_length") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.intermediate_size = static_cast<uint32_t>(v);
            } else if (key == "dflash.attention.head_count") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.num_attention_heads = static_cast<uint32_t>(v);
            } else if (key == "dflash.attention.head_count_kv") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.num_key_value_heads = static_cast<uint32_t>(v);
            } else if (key == "dflash.attention.key_length") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.head_dim = static_cast<uint32_t>(v);
            } else if (key == "dflash.attention.sliding_window") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.sliding_window = static_cast<uint32_t>(v);
            } else if (key == "dflash.attention.causal" && vt == 7u) {
                uint8_t b = 0; if (!read_bytes(&b, 1)) { close(); return false; }
                cfg_.causal = (b != 0u);
            } else if (key == "dflash.attention.layer_norm_rms_epsilon" && vt == 6u) {
                if (!read_f32(cfg_.rms_norm_eps)) { close(); return false; }
            } else if (key == "dflash.rope.freq_base" && vt == 6u) {
                if (!read_f32(cfg_.rope_theta)) { close(); return false; }
            } else if (key == "dflash.block_size") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.block_size = static_cast<uint32_t>(v);
            } else if (key == "dflash.conv_kernel_size") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.conv_kernel_size = static_cast<uint32_t>(v);
            } else if (key == "dflash.conv_group_size") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.conv_group_size = static_cast<uint32_t>(v);
            } else if (key == "dflash.selector_rank") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.selector_rank = static_cast<uint32_t>(v);
            } else if (key == "dflash.selector_top_k") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.selector_top_k = static_cast<uint32_t>(v);
            } else if (key == "dflash.logit_scale" && vt == 6u) {
                if (!read_f32(cfg_.logit_scale)) { close(); return false; }
            } else if (key == "dflash.final_logit_softcapping" && vt == 6u) {
                if (!read_f32(cfg_.final_logit_softcap)) { close(); return false; }
            } else if (key == "dflash.selector_softcap_after_correction" && vt == 7u) {
                uint8_t b = 0; if (!read_bytes(&b, 1)) { close(); return false; }
                cfg_.softcap_post_selector = (b != 0u);
            } else if (key == "tokenizer.ggml.mask_token_id") {
                int64_t v = 0; if (!read_int_scalar(vt, v)) { close(); return false; }
                cfg_.mask_token_id = static_cast<int32_t>(v);
            } else if (key == "dflash.target_layers" && vt == 9u) {
                uint32_t et = 0u; uint64_t cnt = 0u;
                if (!read_u32(et) || !read_u64(cnt)) { close(); return false; }
                cfg_.target_input_layers.clear();
                cfg_.tap_output_layers.clear();
                for (uint64_t k = 0u; k < cnt; ++k) {
                    int64_t v = 0; if (!read_int_scalar(et, v)) { close(); return false; }
                    if (v > 0) {
                        cfg_.target_input_layers.push_back(static_cast<uint32_t>(v));
                        cfg_.tap_output_layers.push_back(static_cast<uint32_t>(v - 1));
                    }
                }
            } else {
                if (!skip_val(vt, skip_val)) { err = "dflash GGUF skip failed at " + key; close(); return false; }
            }
        }

        struct RawMeta { std::string name; uint32_t nd; uint64_t ne[4]; uint32_t gtype; uint64_t toff; };
        std::vector<RawMeta> rmetas;
        rmetas.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0u; i < n_tensors; ++i) {
            RawMeta m{};
            if (!read_str(m.name) || !read_u32(m.nd) || m.nd == 0u || m.nd > 4u) {
                err = "dflash GGUF invalid tensor meta";
                close();
                return false;
            }
            for (uint32_t d = 0u; d < 4u; ++d) m.ne[d] = 1u;
            for (uint32_t d = 0u; d < m.nd; ++d) {
                if (!read_u64(m.ne[d])) { close(); return false; }
            }
            if (!read_u32(m.gtype) || !read_u64(m.toff)) { close(); return false; }
            rmetas.push_back(std::move(m));
        }

        const size_t data_off = static_cast<size_t>(((off + alignment - 1u) / alignment) * alignment);
        tensors_.clear();
        total_weight_bytes_ = 0u;
        for (const auto& m : rmetas) {
            const size_t rb = mg_ggml_row_bytes(m.gtype, m.ne[0]);
            if (rb == 0u) {
                err = "dflash unsupported ggml type " + std::to_string(m.gtype) + " for " + m.name;
                close();
                return false;
            }
            const size_t rows = static_cast<size_t>(m.ne[1] * m.ne[2] * m.ne[3]);
            const size_t nb = rb * rows;
            if (data_off + m.toff + nb > fsz) {
                err = "dflash tensor out of bounds: " + m.name;
                close();
                return false;
            }
            MgTensorView tv{};
            tv.name = m.name;
            tv.data = base + data_off + m.toff;
            tv.nbytes = nb;
            tv.row_bytes = rb;
            tv.gtype = m.gtype;
            tv.n_dims = m.nd;
            for (int d = 0; d < 4; ++d) tv.ne[d] = m.ne[d];
            total_weight_bytes_ += nb;
            tensors_[m.name] = tv;
        }

        if (!cfg_.validate(target_cfg, err)) { close(); return false; }

        auto req_t = [&](const std::string& nm, MgTensorView& out) -> bool {
            auto it = tensors_.find(nm);
            if (it == tensors_.end()) { err = "dflash missing tensor: " + nm; return false; }
            out = it->second;
            return true;
        };

        if (!req_t("fc.weight", fc_) ||
            !req_t("enc.output_norm.weight", enc_output_norm_) ||
            !req_t("output_norm.weight", output_norm_) ||
            !req_t("selector_hidden.weight", selector_hidden_) ||
            !req_t("selector_predecessor.weight", selector_prev_) ||
            !req_t("selector_successor.weight", selector_next_)) {
            close();
            return false;
        }

        // Validate fc and selector shapes against config
        const uint64_t enc_in_dim = static_cast<uint64_t>(cfg_.n_taps()) * cfg_.hidden_size;
        if (fc_.ne[0] != enc_in_dim || fc_.ne[1] != cfg_.hidden_size) {
            err = "dflash fc.weight shape mismatch";
            close();
            return false;
        }
        if (selector_hidden_.ne[0] != cfg_.hidden_size || selector_hidden_.ne[1] != cfg_.selector_rank) {
            err = "dflash selector_hidden.weight shape mismatch";
            close();
            return false;
        }
        if (selector_prev_.ne[0] != cfg_.selector_rank || selector_prev_.ne[1] != cfg_.vocab_size ||
            selector_next_.ne[0] != cfg_.selector_rank || selector_next_.ne[1] != cfg_.vocab_size) {
            err = "dflash selector_prev/next shape mismatch";
            close();
            return false;
        }

        layers_.clear();
        layers_.resize(cfg_.num_layers);
        for (uint32_t il = 0u; il < cfg_.num_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            auto& L = layers_[il];
            if (!req_t(p + "attn_norm.weight", L.attn_norm) ||
                !req_t(p + "attn_conv_base", L.attn_conv_base) ||
                !req_t(p + "attn_conv_proj.weight", L.attn_conv_proj) ||
                !req_t(p + "attn_q.weight", L.attn_q) ||
                !req_t(p + "attn_k.weight", L.attn_k) ||
                !req_t(p + "attn_v.weight", L.attn_v) ||
                !req_t(p + "attn_output.weight", L.attn_output) ||
                !req_t(p + "attn_q_norm.weight", L.attn_q_norm) ||
                !req_t(p + "attn_k_norm.weight", L.attn_k_norm) ||
                !req_t(p + "ffn_norm.weight", L.ffn_norm) ||
                !req_t(p + "ffn_conv_base", L.ffn_conv_base) ||
                !req_t(p + "ffn_conv_proj.weight", L.ffn_conv_proj) ||
                !req_t(p + "ffn_gate.weight", L.ffn_gate) ||
                !req_t(p + "ffn_up.weight", L.ffn_up) ||
                !req_t(p + "ffn_down.weight", L.ffn_down)) {
                close();
                return false;
            }
        }

        loaded_ = true;
        return true;
    }

    /// Phase MG-6C: Release host file mmap after all DFlash-2 weights have been uploaded to GPU
    /// (keeps `cfg_` & `loaded_` intact so zero OS page-cache double residency remains on UMA).
    void release_mmap_keep_config() noexcept {
        file_.close();
        tensors_.clear();
        layers_.clear();
        fc_ = enc_output_norm_ = output_norm_ = MgTensorView{};
        selector_hidden_ = selector_prev_ = selector_next_ = MgTensorView{};
    }

    size_t mapped_bytes() const noexcept { return file_.mapped_bytes(); }

    void close() noexcept {
        file_.close();
        tensors_.clear();
        layers_.clear();
        fc_ = enc_output_norm_ = output_norm_ = MgTensorView{};
        selector_hidden_ = selector_prev_ = selector_next_ = MgTensorView{};
        total_weight_bytes_ = 0u;
        loaded_ = false;
    }

    bool is_loaded() const noexcept { return loaded_; }
    const MgDFlashConfig& config() const noexcept { return cfg_; }
    const std::vector<MgDFlashLayerHostViews>& layers() const noexcept { return layers_; }
    const MgTensorView& fc() const noexcept { return fc_; }
    const MgTensorView& enc_output_norm() const noexcept { return enc_output_norm_; }
    const MgTensorView& output_norm() const noexcept { return output_norm_; }
    const MgTensorView& selector_hidden() const noexcept { return selector_hidden_; }
    const MgTensorView& selector_prev() const noexcept { return selector_prev_; }
    const MgTensorView& selector_next() const noexcept { return selector_next_; }
    size_t tensor_count() const noexcept { return tensors_.size(); }
    uint64_t total_weight_bytes() const noexcept { return total_weight_bytes_; }

    static bool extract_f32_all(const MgTensorView& tv, std::vector<float>& out) {
        if (!tv.valid()) return false;
        const size_t total = static_cast<size_t>(tv.numel());
        out.resize(total);
        const size_t rows = static_cast<size_t>(tv.ne[1] * tv.ne[2] * tv.ne[3]);
        const uint32_t ne0 = static_cast<uint32_t>(tv.ne[0]);
        for (size_t r = 0u; r < rows; ++r) {
            if (!mg_dequantize_row_cpu(tv.data + r * tv.row_bytes, tv.gtype, ne0, out.data() + r * ne0)) {
                return false;
            }
        }
        return true;
    }

private:
    MgMappedFile file_;
    MgDFlashConfig cfg_{};
    std::unordered_map<std::string, MgTensorView> tensors_;
    std::vector<MgDFlashLayerHostViews> layers_;
    MgTensorView fc_{};
    MgTensorView enc_output_norm_{};
    MgTensorView output_norm_{};
    MgTensorView selector_hidden_{};
    MgTensorView selector_prev_{};
    MgTensorView selector_next_{};
    uint64_t total_weight_bytes_ = 0u;
    bool loaded_ = false;
};

} // namespace archi_mg
