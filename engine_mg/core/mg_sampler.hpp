// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/core/mg_sampler.hpp - Deterministic & official-profile token sampler for ArcHitecture-MG.
// Defaults follow Meta Muse Glimmer 1.5 official recommendations:
//   temperature = 1.0, top_p = 0.95, top_k = 64 (use temp <= 0.0 for strict T=0.0 greedy parity).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "architec_mg/mg_config.hpp"

namespace archi_mg {

struct MgSamplingParams {
    float temperature = kMgRecommendedTemperature; // 1.0 (use 0.0 for deterministic parity)
    float top_p = kMgRecommendedTopP;              // 0.95
    int32_t top_k = kMgRecommendedTopK;            // 64
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int32_t penalty_last_n = 64;
    uint64_t seed = 0ull;
};

class MgTokenSampler {
public:
    void reset(const MgSamplingParams& p, uint32_t vocab_size) {
        p_ = p;
        vocab_ = vocab_size;
        uint64_t s = (p.seed != 0ull) ? p.seed : 0x9E3779B97F4A7C15ull;
        rng_state_ = splitmix64(s);
        history_.clear();
        cand_.clear();
        cand_.reserve(vocab_size > 4096u ? 4096u : vocab_size);
    }

    void observe(int32_t tok) {
        if (p_.penalty_last_n <= 0) return;
        history_.push_back(tok);
        if (static_cast<int32_t>(history_.size()) > p_.penalty_last_n * 2) {
            history_.erase(history_.begin(), history_.end() - p_.penalty_last_n);
        }
    }

    int32_t sample(const float* logits_in) {
        if (vocab_ == 0u || !logits_in) return 0;

        const bool use_pen = (p_.penalty_last_n > 0) &&
                             (p_.penalty_repeat != 1.0f || p_.penalty_freq != 0.0f || p_.penalty_present != 0.0f);

        // Fast exact greedy path when temp <= 0 and no penalties
        if (p_.temperature <= 0.0f && !use_pen) {
            uint32_t best = 0u;
            float best_v = -1e38f;
            for (uint32_t i = 0u; i < vocab_; ++i) {
                const float v = logits_in[i];
                if (std::isfinite(v) && v > best_v) {
                    best_v = v;
                    best = i;
                }
            }
            return static_cast<int32_t>(best);
        }

        std::vector<float> logits(logits_in, logits_in + vocab_);
        if (use_pen && !history_.empty()) {
            const size_t n = history_.size();
            const size_t start = (n > static_cast<size_t>(p_.penalty_last_n)) ? (n - static_cast<size_t>(p_.penalty_last_n)) : 0u;
            std::vector<std::pair<int32_t, int32_t>> counts;
            counts.reserve(n - start);
            for (size_t i = start; i < n; ++i) {
                const int32_t tid = history_[i];
                if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_) continue;
                bool found = false;
                for (auto& kv : counts) {
                    if (kv.first == tid) { ++kv.second; found = true; break; }
                }
                if (!found) counts.push_back({tid, 1});
            }
            for (const auto& kv : counts) {
                float& lv = logits[static_cast<size_t>(kv.first)];
                if (p_.penalty_repeat != 1.0f) {
                    lv = (lv > 0.0f) ? (lv / p_.penalty_repeat) : (lv * p_.penalty_repeat);
                }
                lv -= static_cast<float>(kv.second) * p_.penalty_freq + p_.penalty_present;
            }
        }

        if (p_.temperature <= 0.0f) {
            uint32_t best = 0u;
            float best_v = -1e38f;
            for (uint32_t i = 0u; i < vocab_; ++i) {
                if (std::isfinite(logits[i]) && logits[i] > best_v) {
                    best_v = logits[i];
                    best = i;
                }
            }
            return static_cast<int32_t>(best);
        }

        cand_.clear();
        float max_l = -1e38f;
        for (uint32_t i = 0u; i < vocab_; ++i) {
            if (std::isfinite(logits[i])) {
                if (logits[i] > max_l) max_l = logits[i];
                cand_.push_back({logits[i], static_cast<int32_t>(i)});
            }
        }
        if (cand_.empty()) return 0;

        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };

        if (p_.top_k > 0 && static_cast<size_t>(p_.top_k) < cand_.size()) {
            std::partial_sort(cand_.begin(), cand_.begin() + p_.top_k, cand_.end(), cmp);
            cand_.resize(static_cast<size_t>(p_.top_k));
        } else {
            std::sort(cand_.begin(), cand_.end(), cmp);
        }

        const float inv_t = 1.0f / p_.temperature;
        double sum_p = 0.0;
        for (auto& c : cand_) {
            const float pr = std::exp((c.first - max_l) * inv_t);
            c.first = pr;
            sum_p += static_cast<double>(pr);
        }
        if (!(sum_p > 0.0)) return cand_[0].second;

        size_t keep = cand_.size();
        if (p_.top_p > 0.0f && p_.top_p < 1.0f) {
            double cum = 0.0;
            const double target = static_cast<double>(p_.top_p) * sum_p;
            keep = 0u;
            for (size_t i = 0u; i < cand_.size(); ++i) {
                cum += static_cast<double>(cand_[i].first);
                ++keep;
                if (cum >= target) break;
            }
            sum_p = cum;
        }

        const double u = next_uniform() * sum_p;
        double acc = 0.0;
        for (size_t i = 0u; i < keep; ++i) {
            acc += static_cast<double>(cand_[i].first);
            if (u <= acc) return cand_[i].second;
        }
        return cand_[keep - 1u].second;
    }

private:
    static uint64_t splitmix64(uint64_t& x) noexcept {
        uint64_t z = (x += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    double next_uniform() noexcept {
        const uint64_t r = splitmix64(rng_state_);
        return static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
    }

    MgSamplingParams p_{};
    uint32_t vocab_ = 0u;
    uint64_t rng_state_ = 0x9E3779B97F4A7C15ull;
    std::vector<int32_t> history_;
    std::vector<std::pair<float, int32_t>> cand_;
};

} // namespace archi_mg
