// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/runtime/m5_spec_drafter.hpp - Zero-VRAM Dual-Order LOOK (5/4/3-gram O(1) Suffix Lookup) drafter
// and adaptive draft gear controller for ArcHitecture-M5 lossless speculative decoding.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace archi_own::m5_spec {

enum class M5SpecMode : uint8_t {
    Off = 0,
    Auto = 1,
    Look = 2,
    Mtp = 3,
    DmtpLook = 4,
};

inline const char* m5_spec_mode_name(M5SpecMode m) noexcept {
    switch (m) {
        case M5SpecMode::Off:      return "off";
        case M5SpecMode::Auto:     return "auto";
        case M5SpecMode::Look:     return "look";
        case M5SpecMode::Mtp:      return "mtp";
        case M5SpecMode::DmtpLook: return "dmtp_look";
    }
    return "off";
}

inline bool parse_m5_spec_mode(const std::string& s, M5SpecMode& out) noexcept {
    if (s == "off" || s == "0" || s == "none" || s == "false") { out = M5SpecMode::Off; return true; }
    if (s == "auto") { out = M5SpecMode::Auto; return true; }
    if (s == "look") { out = M5SpecMode::Look; return true; }
    if (s == "mtp" || s == "dmtp") { out = M5SpecMode::Mtp; return true; }
    if (s == "dmtp_look" || s == "mtp_look" || s == "all") { out = M5SpecMode::DmtpLook; return true; }
    return false;
}

enum class M5GearPolicy : uint8_t {
    Legacy = 0,   // v1.16.4 (= v1.16.0 M5 229c49a4) exact compatibility
    Dynamic = 1,  // Phase M5-XT3 B70 cycle-ratio 4-Gear asymmetric hysteresis (default)
};

inline const char* m5_gear_policy_name(M5GearPolicy p) noexcept {
    switch (p) {
        case M5GearPolicy::Legacy:  return "legacy";
        case M5GearPolicy::Dynamic: return "dynamic";
    }
    return "dynamic";
}

inline bool parse_m5_gear_policy(const std::string& s, M5GearPolicy& out) noexcept {
    if (s == "dynamic" || s == "auto" || s == "4gear" || s == "xt") { out = M5GearPolicy::Dynamic; return true; }
    if (s == "legacy" || s == "static" || s == "v1160" || s == "v1164") { out = M5GearPolicy::Legacy; return true; }
    return false;
}

/// Phase M5-XT3: B70 empirical cycle-ratio & asymmetric hysteresis calibration parameters.
/// Calibrated from Desktop Arc Pro B70 Slot 1 (mode2 1-SG WG=16 RPerSg=2):
///   T_1 ~= 30.0 ms, T_vf(W=2) = 25.64..28.13 ms (r2=0.90), T_vf(W=3) = 30.46..33.06 ms (r3=1.06),
///   T_vf(W=4) = 40.20..49.96 ms (r4=1.50, steep +7..19.5 ms cliff), T_vf(W=5) = 43.55 ms (r5=1.45),
///   T_mtp ~= 3.10 ms (r_mtp=0.103).
struct M5GearCalib {
    float r_w2 = 0.90f;           // T_vf(W=2) / T_1 (B70 empirical)
    float r_w3 = 1.06f;           // T_vf(W=3) / T_1 (+4.9 ms over W=2)
    float r_w4 = 1.50f;           // T_vf(W=4) / T_1 (+7.1..19.5 ms cliff on cold MoE)
    float r_w5 = 1.45f;           // T_vf(W=5) / T_1 (LOOK 5-gram exact hit)
    float r_mtp = 0.103f;         // T_mtp / T_1 (~3.1 ms)
    float tau_w2_sunk = 0.08f;    // Min q0 to shoot W=2 in Gear 1 (W=2 is near-free on B70)
    float tau_step1_go = 0.28f;   // Min q0 to launch step-1 MTP (W=2 -> W=3 marginal cost ~8 ms)
    float tau_w3_cum = 0.22f;     // Min q0*q1 to include draft[1] (W=3)
    float tau_step2_go = 0.42f;   // Min q0*q1 to launch step-2 MTP (guards W=3->W=4 cliff!)
    float tau_w4_cum = 0.34f;     // Min q0*q1*q2 to include draft[2] (W=4)
    float tau_floor = 0.15f;      // Per-step minimum q_j floor
    float enter_g3_ema = 2.35f;   // Asymmetric hysteresis: enter Gear 3 (EMA accepted len = 1 + k_acc)
    float exit_g3_ema = 2.05f;    // Asymmetric hysteresis: exit Gear 3 -> Gear 2 (sweet spot W=3)
    float exit_g2_ema = 1.45f;    // Exit Gear 2 -> Gear 1 (sweet spot W=2)
    float enter_g2_ema = 1.60f;   // Recover Gear 1 -> Gear 2
    float cold_hi_ratio = 0.25f;  // Cold MoE ratio above which LOOK 3-gram cap tightens to 2
};

/// Zero-VRAM O(1) Dual-Order (5-gram -> 4-gram -> 3-gram) Suffix Lookup drafter.
/// Recency-biased open-addressed ring hash tables (~768 KiB Host RAM, 0 B VRAM, < 5 us per lookup).
/// Every candidate hit is strictly verified against `history_` to guarantee zero hash-collision false positives.
class M5LookDrafter {
public:
    static constexpr uint32_t kTableSize = 65536u;
    static constexpr uint32_t kTableMask = kTableSize - 1u;

    M5LookDrafter() {
        pos5_.assign(kTableSize, 0u);
        pos4_.assign(kTableSize, 0u);
        pos3_.assign(kTableSize, 0u);
    }

    void reset() {
        history_.clear();
        std::fill(pos5_.begin(), pos5_.end(), 0u);
        std::fill(pos4_.begin(), pos4_.end(), 0u);
        std::fill(pos3_.begin(), pos3_.end(), 0u);
    }

    void observe(int32_t tok) {
        history_.push_back(tok);
        const size_t n = history_.size();
        // Record previous n-gram ONLY AFTER its successor token has arrived (so entry always has >= 1 continuation!)
        if (n >= 4u) {
            const uint32_t h3 = hash_ngram(history_.data() + (n - 4u), 3u);
            pos3_[h3 & kTableMask] = (uint32_t) (n - 1u);  // index of first continuation token
        }
        if (n >= 5u) {
            const uint32_t h4 = hash_ngram(history_.data() + (n - 5u), 4u);
            pos4_[h4 & kTableMask] = (uint32_t) (n - 1u);
        }
        if (n >= 6u) {
            const uint32_t h5 = hash_ngram(history_.data() + (n - 6u), 5u);
            pos5_[h5 & kTableMask] = (uint32_t) (n - 1u);
        }
    }

    void observe_span(const int32_t* toks, size_t n) {
        if (!toks || n == 0u) return;
        history_.reserve(history_.size() + n);
        for (size_t i = 0; i < n; ++i) observe(toks[i]);
    }

    size_t history_size() const noexcept { return history_.size(); }

    /// Propose up to `max_k` continuation tokens (5-gram -> 4-gram -> 3-gram priority).
    /// Returns matched n-gram order (5, 4, 3) or 0 if no exact match found.
    /// Optional `ord4_cap` / `ord3_cap` allow Phase M5-XT3 to tighten 3-gram/4-gram caps under high cold MoE load.
    uint32_t propose(uint32_t max_k, std::vector<int32_t>& out_tokens,
                     uint32_t ord4_cap = 4u, uint32_t ord3_cap = 3u) const {
        out_tokens.clear();
        if (max_k == 0u || history_.size() < 4u) return 0u;

        auto try_order = [&](const std::vector<uint32_t>& tbl, uint32_t order, uint32_t k_cap) -> bool {
            if (k_cap == 0u) return false;
            const size_t n = history_.size();
            if (n < order + 1u) return false;
            const int32_t* tail = history_.data() + (n - order);
            const uint32_t h = hash_ngram(tail, order);
            const uint32_t cont_idx = tbl[h & kTableMask];
            if (cont_idx < order || (size_t) cont_idx >= n) return false;
            // Exact match verification (zero hash-collision false positives)
            const int32_t* prev = history_.data() + ((size_t) cont_idx - order);
            for (uint32_t i = 0; i < order; ++i) {
                if (prev[i] != tail[i]) return false;
            }
            const uint32_t take = (std::min)(max_k, k_cap);
            out_tokens.reserve(take);
            for (uint32_t s = 0; s < take; ++s) {
                const size_t idx = (size_t) cont_idx + s;
                if (idx < n) {
                    out_tokens.push_back(history_[idx]);
                } else {
                    // Self-repeating continuation (periodic patterns / JSON / tables)
                    const size_t wrap = (size_t) cont_idx + (s % (n - (size_t) cont_idx));
                    out_tokens.push_back(history_[wrap]);
                }
            }
            return !out_tokens.empty();
        };

        if (try_order(pos5_, 5u, max_k)) return 5u;
        if (try_order(pos4_, 4u, (std::min)(max_k, ord4_cap))) return 4u;
        if (try_order(pos3_, 3u, (std::min)(max_k, ord3_cap))) return 3u;
        return 0u;
    }

private:
    static inline uint32_t hash_ngram(const int32_t* p, uint32_t order) noexcept {
        uint64_t h = 14695981039346656037ull;
        for (uint32_t i = 0; i < order; ++i) {
            uint64_t v = (uint64_t) (uint32_t) p[i];
            v ^= v >> 16;
            v *= 0x9E3779B97F4A7C15ull;
            h ^= v;
            h *= 1099511628211ull;
        }
        return (uint32_t) (h ^ (h >> 32));
    }

    std::vector<int32_t> history_;
    std::vector<uint32_t> pos5_;
    std::vector<uint32_t> pos4_;
    std::vector<uint32_t> pos3_;
};

/// Adaptive 4-Gear draft controller (`M5GearController` / `M5SpecController`):
/// In `M5GearPolicy::Dynamic` mode (Phase M5-XT3), adjusts target draft depth across 4 gears
/// (Gear 0: T=1 cooldown, Gear 1: K=1/W=2, Gear 2: K=2/W=3, Gear 3: K=3/W=4 [LOOK 5-gram up to W=5])
/// using B70 empirical cycle ratios, cumulative survival probability q_cum = prod(q_j), and rolling Cold MoE ratio.
/// In `M5GearPolicy::Legacy` mode, reproduces v1.16.4 (= v1.16.0 M5) behavior identically.
class M5SpecController {
public:
    static constexpr uint32_t kWin = 16u;
    static constexpr uint32_t kMaxMtpPos = 4u;

    void reset(uint32_t max_k = 4u, float tau_stop = 0.15f, uint32_t mtp_draft_k = 3u,
               M5GearPolicy policy = M5GearPolicy::Dynamic,
               const M5GearCalib& calib = M5GearCalib{}) noexcept {
        max_k_ = (std::max)(1u, (std::min)(max_k, 5u));
        mtp_draft_k_ = (std::max)(1u, (std::min)(mtp_draft_k, 4u));
        tau_stop_ = tau_stop;
        policy_ = policy;
        calib_ = calib;
        gear_ = (std::min)(3u, mtp_draft_k_);
        ema_acc_len_ = 2.35f;
        ema_cold_ratio_ = 0.12f;
        ema_look_hit_ = 0.70f;
        high_acc_streak_ = 0u;
        low_acc_streak_ = 0u;
        gear_rounds_.fill(0u);
        mtp_hist_idx_ = 0u;
        mtp_hist_cnt_ = 0u;
        mtp_acc_win_.fill(0u);
        mtp_zero_streak_ = 0u;
        mtp_cooldown_ = 0u;
        look_miss_streak_ = 0u;
        look_cooldown_ = 0u;
        rounds_ = 0u;
        drafted_ = 0u;
        accepted_ = 0u;
        look_rounds_ = 0u;
        look_accepted_ = 0u;
        mtp_rounds_ = 0u;
        mtp_accepted_ = 0u;
        mtp_pos_drafted_.fill(0u);
        mtp_pos_cond_trials_.fill(0u);
        mtp_pos_accepted_.fill(0u);
        geardown_steps_ = 0u;
    }

    uint32_t max_k() const noexcept { return max_k_; }
    uint32_t mtp_draft_k() const noexcept { return mtp_draft_k_; }
    float tau_stop() const noexcept { return tau_stop_; }
    M5GearPolicy policy() const noexcept { return policy_; }
    const M5GearCalib& calib() const noexcept { return calib_; }
    uint32_t current_gear() const noexcept { return gear_; }
    float ema_acc_len() const noexcept { return ema_acc_len_; }
    float ema_cold_ratio() const noexcept { return ema_cold_ratio_; }
    uint64_t gear_rounds(uint32_t g) const noexcept { return (g < 4u) ? gear_rounds_[g] : 0u; }

    void set_policy(M5GearPolicy p) noexcept { policy_ = p; }
    void set_calib(const M5GearCalib& c) noexcept { calib_ = c; }

    uint32_t look_ord4_cap() const noexcept {
        if (policy_ == M5GearPolicy::Legacy) return 4u;
        return (ema_look_hit_ < 0.35f) ? 3u : 4u;
    }

    uint32_t look_ord3_cap() const noexcept {
        if (policy_ == M5GearPolicy::Legacy) return 3u;
        if (ema_cold_ratio_ >= calib_.cold_hi_ratio || ema_look_hit_ < 0.40f) return 2u;
        return 3u;
    }

    bool in_mtp_cooldown() const noexcept { return mtp_cooldown_ > 0u; }

    bool allow_look() noexcept {
        if (look_cooldown_ > 0u) {
            --look_cooldown_;
            return false;
        }
        return true;
    }

    bool allow_mtp() noexcept {
        if (mtp_cooldown_ > 0u) {
            --mtp_cooldown_;
            ++geardown_steps_;
            if (policy_ == M5GearPolicy::Dynamic && mtp_cooldown_ == 0u && gear_ == 0u) {
                gear_ = 1u;  // Soft recovery into Gear 1 after cooldown
            }
            return false;
        }
        return true;
    }

    /// Target MTP draft depth: fixed `min(max_k, mtp_draft_k)` in Legacy; gear-capped (0..3) in Dynamic.
    uint32_t mtp_target_k() const noexcept {
        const uint32_t cap = (std::min)(max_k_, mtp_draft_k_);
        if (policy_ == M5GearPolicy::Legacy) return cap;
        return (std::min)(cap, gear_);
    }

    /// Dynamic survival-probability gate: whether to include drafted token `step_idx` in Verify batch.
    bool should_keep_mtp_step(uint32_t step_idx, float q_step, float q_cum) const noexcept {
        if (policy_ == M5GearPolicy::Legacy || tau_stop_ <= 0.0f) return true;
        const float cold_adj = (std::max)(0.0f, (std::min)(1.0f, ema_cold_ratio_));
        if (step_idx == 0u) {
            // In Gear 1 (low-confidence / high-cold regime), abort W=2 to fast T=1 if q0 < tau_w2_sunk.
            // In Gear 2/3, keep step-0 draft (already paid step_t1(0)) and gate step 1..2 via q_cum.
            if (gear_ <= 1u) {
                const float th = calib_.tau_w2_sunk + 0.08f * cold_adj;
                return (q_step >= th);
            }
            return true;
        }
        const float floor_q = (std::max)(tau_stop_, calib_.tau_floor);
        if (q_step < floor_q) return false;
        if (step_idx == 1u) {
            const float th_cum = calib_.tau_w3_cum + 0.10f * cold_adj;
            return (q_cum >= th_cum);
        }
        const float th_cum = calib_.tau_w4_cum + 0.25f * cold_adj;
        return (q_cum >= th_cum);
    }

    /// Dynamic lookahead gate: whether to invoke the next `mtp_.step_t1(step_idx + 1)`.
    bool should_continue_mtp_after(uint32_t step_idx, float q_step, float q_cum) const noexcept {
        if (policy_ == M5GearPolicy::Legacy) return (q_step >= tau_stop_);
        if (tau_stop_ <= 0.0f) return true;
        const float cold_adj = (std::max)(0.0f, (std::min)(1.0f, ema_cold_ratio_));
        const float floor_q = (std::max)(tau_stop_, calib_.tau_floor);
        if (q_step < floor_q) return false;
        if (step_idx == 0u) {
            return (q_step >= calib_.tau_step1_go + 0.10f * cold_adj);
        }
        if (step_idx == 1u) {
            return (q_cum >= calib_.tau_step2_go + 0.25f * cold_adj);
        }
        return true;
    }

    /// Record a direct T=1 fallback step (Gear 0).
    void record_t1_fallback(float cold_ratio = 0.0f) noexcept {
        ++gear_rounds_[0];
        if (cold_ratio >= 0.0f && cold_ratio <= 1.0f) {
            ema_cold_ratio_ = 0.75f * ema_cold_ratio_ + 0.25f * cold_ratio;
        }
    }

    void record_round(bool used_look, uint32_t k_drafted, uint32_t k_accepted,
                      uint32_t look_ord = 0u, float cold_ratio = -1.0f) noexcept {
        ++rounds_;
        drafted_ += k_drafted;
        accepted_ += k_accepted;
        const uint32_t g_bucket = (k_drafted >= 3u) ? 3u : k_drafted;
        ++gear_rounds_[g_bucket];

        if (cold_ratio >= 0.0f && cold_ratio <= 1.0f) {
            ema_cold_ratio_ = 0.75f * ema_cold_ratio_ + 0.25f * cold_ratio;
        }

        if (used_look) {
            ++look_rounds_;
            look_accepted_ += k_accepted;
            const float l_rate = (k_drafted > 0u) ? ((float) k_accepted / (float) k_drafted) : 0.0f;
            ema_look_hit_ = 0.75f * ema_look_hit_ + 0.25f * l_rate;
            if (k_accepted == 0u) {
                ++look_miss_streak_;
                if (look_miss_streak_ >= 4u) {
                    look_cooldown_ = 4u;
                    look_miss_streak_ = 0u;
                }
            } else {
                look_miss_streak_ = 0u;
                if (policy_ == M5GearPolicy::Dynamic && look_ord >= 5u) {
                    // LOOK 5-gram exact match hit immediately clears Gear 0 cooldown and restores high gear
                    mtp_cooldown_ = 0u;
                    mtp_zero_streak_ = 0u;
                    if (gear_ < 2u) gear_ = 2u;
                }
            }
            if (policy_ == M5GearPolicy::Dynamic && k_accepted > 0u) {
                const float acc_len = 1.0f + (float) k_accepted;
                ema_acc_len_ = 0.80f * ema_acc_len_ + 0.20f * acc_len;
            }
        } else {
            ++mtp_rounds_;
            mtp_accepted_ += k_accepted;
            mtp_acc_win_[mtp_hist_idx_] = k_accepted;
            mtp_hist_idx_ = (mtp_hist_idx_ + 1u) % kWin;
            if (mtp_hist_cnt_ < kWin) ++mtp_hist_cnt_;

            for (uint32_t p = 0u; p < kMaxMtpPos && p < k_drafted; ++p) {
                ++mtp_pos_drafted_[p];
                if (p == 0u || k_accepted >= p) {
                    ++mtp_pos_cond_trials_[p];
                }
                if (k_accepted > p) {
                    ++mtp_pos_accepted_[p];
                }
            }

            if (policy_ == M5GearPolicy::Legacy) {
                // Stage B5: Only insert a brief 2-token T=1 cooldown after 6 consecutive 0-accept MTP rounds
                if (k_accepted == 0u) {
                    ++mtp_zero_streak_;
                    if (mtp_zero_streak_ >= 6u) {
                        mtp_cooldown_ = 2u;
                        mtp_zero_streak_ = 0u;
                    }
                } else {
                    mtp_zero_streak_ = 0u;
                }
            } else {
                // Phase M5-XT3: Asymmetric 4-Gear hysteresis
                const float acc_len = 1.0f + (float) k_accepted;
                ema_acc_len_ = 0.80f * ema_acc_len_ + 0.20f * acc_len;
                if (k_accepted == 0u) {
                    ++mtp_zero_streak_;
                    ++low_acc_streak_;
                    high_acc_streak_ = 0u;
                } else if (k_accepted == 1u) {
                    mtp_zero_streak_ = 0u;
                    ++low_acc_streak_;
                    high_acc_streak_ = 0u;
                } else {
                    mtp_zero_streak_ = 0u;
                    low_acc_streak_ = 0u;
                    ++high_acc_streak_;
                }

                const uint32_t max_g = (std::min)(3u, mtp_draft_k_);
                if (gear_ == 3u) {
                    if ((ema_acc_len_ < calib_.exit_g3_ema && low_acc_streak_ >= 2u) ||
                        (ema_cold_ratio_ > 0.35f && k_accepted == 0u && low_acc_streak_ >= 2u)) {
                        gear_ = 2u;
                        low_acc_streak_ = 0u;
                    }
                } else if (gear_ == 2u) {
                    if (max_g >= 3u && ema_acc_len_ >= calib_.enter_g3_ema && high_acc_streak_ >= 2u) {
                        gear_ = 3u;
                        high_acc_streak_ = 0u;
                    } else if (ema_acc_len_ < calib_.exit_g2_ema && mtp_zero_streak_ >= 2u) {
                        gear_ = 1u;
                    }
                } else if (gear_ == 1u) {
                    if (k_accepted >= 1u || ema_acc_len_ >= calib_.enter_g2_ema) {
                        gear_ = (std::min)(max_g, 2u);
                    } else if (mtp_zero_streak_ >= 4u && ema_acc_len_ < 1.15f) {
                        gear_ = 0u;
                        mtp_cooldown_ = 2u;
                        mtp_zero_streak_ = 0u;
                    }
                } else {
                    // Gear 0 (recovered externally via LOOK 5-gram or cooldown completion)
                    if (k_accepted >= 1u) gear_ = (std::min)(max_g, 2u);
                }
            }
        }
    }

    double mtp_rolling_avg_accepted() const noexcept {
        if (mtp_hist_cnt_ == 0u) return 1.0;
        uint32_t sum = 0u;
        for (uint32_t i = 0; i < mtp_hist_cnt_; ++i) sum += mtp_acc_win_[i];
        return (double) sum / (double) mtp_hist_cnt_;
    }

    uint64_t rounds() const noexcept { return rounds_; }
    uint64_t drafted() const noexcept { return drafted_; }
    uint64_t accepted() const noexcept { return accepted_; }
    uint64_t look_rounds() const noexcept { return look_rounds_; }
    uint64_t look_accepted() const noexcept { return look_accepted_; }
    uint64_t mtp_rounds() const noexcept { return mtp_rounds_; }
    uint64_t mtp_accepted() const noexcept { return mtp_accepted_; }
    uint64_t mtp_pos_drafted(uint32_t p) const noexcept { return (p < kMaxMtpPos) ? mtp_pos_drafted_[p] : 0u; }
    uint64_t mtp_pos_cond_trials(uint32_t p) const noexcept { return (p < kMaxMtpPos) ? mtp_pos_cond_trials_[p] : 0u; }
    uint64_t mtp_pos_accepted(uint32_t p) const noexcept { return (p < kMaxMtpPos) ? mtp_pos_accepted_[p] : 0u; }
    uint64_t geardown_steps() const noexcept { return geardown_steps_; }
    double mean_accepted_len() const noexcept {
        return (rounds_ > 0u) ? ((double) (accepted_ + rounds_) / (double) rounds_) : 1.0;
    }

private:
    uint32_t max_k_ = 4u;
    uint32_t mtp_draft_k_ = 3u;
    float tau_stop_ = 0.15f;
    M5GearPolicy policy_ = M5GearPolicy::Dynamic;
    M5GearCalib calib_{};
    uint32_t gear_ = 3u;
    float ema_acc_len_ = 2.35f;
    float ema_cold_ratio_ = 0.12f;
    float ema_look_hit_ = 0.70f;
    uint32_t high_acc_streak_ = 0u;
    uint32_t low_acc_streak_ = 0u;
    std::array<uint64_t, 4u> gear_rounds_{};
    std::array<uint32_t, kWin> mtp_acc_win_{};
    uint32_t mtp_hist_idx_ = 0u;
    uint32_t mtp_hist_cnt_ = 0u;
    uint32_t mtp_zero_streak_ = 0u;
    uint32_t mtp_cooldown_ = 0u;
    uint32_t look_miss_streak_ = 0u;
    uint32_t look_cooldown_ = 0u;
    uint64_t rounds_ = 0u;
    uint64_t drafted_ = 0u;
    uint64_t accepted_ = 0u;
    uint64_t look_rounds_ = 0u;
    uint64_t look_accepted_ = 0u;
    uint64_t mtp_rounds_ = 0u;
    uint64_t mtp_accepted_ = 0u;
    std::array<uint64_t, kMaxMtpPos> mtp_pos_drafted_{};
    std::array<uint64_t, kMaxMtpPos> mtp_pos_cond_trials_{};
    std::array<uint64_t, kMaxMtpPos> mtp_pos_accepted_{};
    uint64_t geardown_steps_ = 0u;
};

}  // namespace archi_own::m5_spec
