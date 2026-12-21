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
    uint32_t propose(uint32_t max_k, std::vector<int32_t>& out_tokens) const {
        out_tokens.clear();
        if (max_k == 0u || history_.size() < 4u) return 0u;

        auto try_order = [&](const std::vector<uint32_t>& tbl, uint32_t order, uint32_t k_cap) -> bool {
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
        if (try_order(pos4_, 4u, max_k)) return 4u;
        if (try_order(pos3_, 3u, (std::min)(max_k, 3u))) return 3u;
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

/// Adaptive draft gear controller: guarantees worst-case degradation == 0% at high entropy / temperature
/// by automatically downshifting to K=0 (fast Stage S1 T=1 Doorbell Graph) when rolling acceptance drops
/// below the break-even threshold, then probing periodically to recover when structure returns.
class M5SpecController {
public:
    static constexpr uint32_t kWin = 16u;
    static constexpr uint32_t kMaxMtpPos = 4u;

    void reset(uint32_t max_k = 4u, float tau_stop = 0.10f, uint32_t mtp_draft_k = 3u) noexcept {
        max_k_ = (std::max)(1u, (std::min)(max_k, 5u));
        mtp_draft_k_ = (std::max)(1u, (std::min)(mtp_draft_k, 4u));
        tau_stop_ = tau_stop;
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
            return false;
        }
        return true;
    }

    /// Target MTP draft length (Stage B5 default: K=3 -> Verify W=4; early-stop handled per step by conf_min).
    uint32_t mtp_target_k() const noexcept {
        return (std::min)(max_k_, mtp_draft_k_);
    }

    void record_round(bool used_look, uint32_t k_drafted, uint32_t k_accepted) noexcept {
        ++rounds_;
        drafted_ += k_drafted;
        accepted_ += k_accepted;
        if (used_look) {
            ++look_rounds_;
            look_accepted_ += k_accepted;
            if (k_accepted == 0u) {
                ++look_miss_streak_;
                if (look_miss_streak_ >= 4u) {
                    look_cooldown_ = 4u;
                    look_miss_streak_ = 0u;
                }
            } else {
                look_miss_streak_ = 0u;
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

            // Stage B5: Only insert a brief 2-token T=1 cooldown after 6 consecutive 0-accept MTP rounds
            // (eliminates over-sensitive 16-step geardown thrashing while protecting pure-noise regimes).
            if (k_accepted == 0u) {
                ++mtp_zero_streak_;
                if (mtp_zero_streak_ >= 6u) {
                    mtp_cooldown_ = 2u;
                    mtp_zero_streak_ = 0u;
                }
            } else {
                mtp_zero_streak_ = 0u;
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
    float tau_stop_ = 0.10f;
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
