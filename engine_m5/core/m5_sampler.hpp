// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_m5/core/m5_sampler.hpp - Pure-MIT token sampler for Mistral 5 Nano (NemoChonk).
// Supports exact greedy (temp <= 0), temperature, min_p (default 0.005 recommended for NemoChonk),
// top_k, top_p, top_nsigma, and repetition/frequency/presence penalties with deterministic SplitMix64/xoshiro RNG.
// Language Guard is intentionally NOT supported for M5.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace archi_m5 {

struct M5SamplingParams {
    float temperature = 1.0f;       // NemoChonk recommended default: 1.0
    float top_p = 1.0f;             // NemoChonk recommended default: 1.0 (avoid 0.95 loop trap)
    int32_t top_k = 0;              // 0 = disabled
    float min_p = 0.005f;           // NemoChonk recommended default: 0.005
    float top_nsigma = 0.0f;        // <= 0 = disabled
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int32_t penalty_last_n = 64;
    uint64_t seed = 0ull;
};

class M5TokenSampler {
public:
    void reset(const M5SamplingParams& p, uint32_t vocab_size) {
        p_ = p;
        vocab_ = vocab_size;
        uint64_t s = (p.seed != 0ull) ? p.seed : 0x9E3779B97F4A7C15ull;
        rng_state_ = splitmix64(s);
        history_.clear();
        cand_.clear();
        cand_.reserve(vocab_size);
    }

    void observe(int32_t tok) {
        if (p_.penalty_last_n <= 0) return;
        history_.push_back(tok);
        if ((int32_t) history_.size() > p_.penalty_last_n * 2) {
            history_.erase(history_.begin(), history_.end() - p_.penalty_last_n);
        }
    }

    int32_t sample(const float* logits_in) {
        if (vocab_ == 0u || !logits_in) return 0;
        std::vector<float> logits(logits_in, logits_in + vocab_);

        // 1. Repetition / frequency / presence penalties over last penalty_last_n tokens
        const bool use_pen = (p_.penalty_last_n > 0) &&
                             (p_.penalty_repeat != 1.0f || p_.penalty_freq != 0.0f || p_.penalty_present != 0.0f);
        if (use_pen && !history_.empty()) {
            const size_t n = history_.size();
            const size_t start = (n > (size_t) p_.penalty_last_n) ? (n - (size_t) p_.penalty_last_n) : 0u;
            std::vector<std::pair<int32_t, int32_t>> counts;
            counts.reserve(n - start);
            for (size_t i = start; i < n; ++i) {
                const int32_t tid = history_[i];
                if (tid < 0 || (uint32_t) tid >= vocab_) continue;
                bool found = false;
                for (auto& kv : counts) {
                    if (kv.first == tid) { ++kv.second; found = true; break; }
                }
                if (!found) counts.push_back({tid, 1});
            }
            for (const auto& kv : counts) {
                float& lv = logits[(size_t) kv.first];
                if (p_.penalty_repeat != 1.0f) {
                    lv = (lv > 0.0f) ? (lv / p_.penalty_repeat) : (lv * p_.penalty_repeat);
                }
                lv -= (float) kv.second * p_.penalty_freq + p_.penalty_present;
            }
        }

        // 2. Greedy fast path
        if (p_.temperature <= 0.0f) {
            uint32_t best = 0u;
            float best_v = -1e38f;
            for (uint32_t i = 0; i < vocab_; ++i) {
                const float v = logits[i];
                if (std::isfinite(v) && v > best_v) {
                    best_v = v;
                    best = i;
                }
            }
            return (int32_t) best;
        }

        // 3. Find max logit & optional top_nsigma raw-logit std filter
        float max_l = -1e38f;
        for (uint32_t i = 0; i < vocab_; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > max_l) max_l = logits[i];
        }
        float nsigma_thresh = -1e38f;
        if (p_.top_nsigma > 0.0f) {
            double sum = 0.0, sq = 0.0;
            uint32_t cnt = 0u;
            for (uint32_t i = 0; i < vocab_; ++i) {
                if (std::isfinite(logits[i])) {
                    sum += (double) logits[i];
                    sq += (double) logits[i] * (double) logits[i];
                    ++cnt;
                }
            }
            if (cnt > 1u) {
                const double mean = sum / (double) cnt;
                const double var = std::max(0.0, sq / (double) cnt - mean * mean);
                nsigma_thresh = max_l - p_.top_nsigma * (float) std::sqrt(var);
            }
        }

        // 4. Temperature + min_p pre-filter (in logit space: exp((l - max_l)/T) >= min_p)
        const float inv_t = 1.0f / p_.temperature;
        float minp_logit_thresh = -1e38f;
        if (p_.min_p > 0.0f && p_.min_p < 1.0f) {
            minp_logit_thresh = max_l + p_.temperature * std::log(p_.min_p);
        }
        const float cutoff = std::max(nsigma_thresh, minp_logit_thresh);

        cand_.clear();
        for (uint32_t i = 0; i < vocab_; ++i) {
            const float l = logits[i];
            if (std::isfinite(l) && l >= cutoff) {
                cand_.push_back({l, (int32_t) i});
            }
        }
        if (cand_.empty()) {
            // Fallback to argmax
            uint32_t best = 0u;
            for (uint32_t i = 1; i < vocab_; ++i) {
                if (std::isfinite(logits[i]) && logits[i] > logits[best]) best = i;
            }
            return (int32_t) best;
        }

        // 5. Optional top_k
        if (p_.top_k > 0 && (size_t) p_.top_k < cand_.size()) {
            std::partial_sort(cand_.begin(), cand_.begin() + p_.top_k, cand_.end(),
                              [](const auto& a, const auto& b) {
                                  if (a.first != b.first) return a.first > b.first;
                                  return a.second < b.second;
                              });
            cand_.resize((size_t) p_.top_k);
        } else if (p_.top_p > 0.0f && p_.top_p < 1.0f) {
            std::sort(cand_.begin(), cand_.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
        }

        // 6. Softmax probabilities
        double sum_p = 0.0;
        for (auto& c : cand_) {
            const float p = std::exp((c.first - max_l) * inv_t);
            c.first = p;
            sum_p += (double) p;
        }
        if (!(sum_p > 0.0)) return cand_[0].second;

        // 7. Optional top_p nucleus truncation
        size_t keep = cand_.size();
        if (p_.top_p > 0.0f && p_.top_p < 1.0f) {
            double cum = 0.0;
            const double target = (double) p_.top_p * sum_p;
            keep = 0u;
            for (size_t i = 0; i < cand_.size(); ++i) {
                cum += (double) cand_[i].first;
                ++keep;
                if (cum >= target) break;
            }
            sum_p = cum;
        }

        // 8. Categorical draw
        const double u = next_uniform() * sum_p;
        double acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += (double) cand_[i].first;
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
        return (double) (r >> 11) * (1.0 / 9007199254740992.0);
    }

    M5SamplingParams p_{};
    uint32_t vocab_ = 0u;
    uint64_t rng_state_ = 0x123456789ABCDEF0ull;
    std::vector<int32_t> history_;
    std::vector<std::pair<float, int32_t>> cand_;
};

}  // namespace archi_m5
