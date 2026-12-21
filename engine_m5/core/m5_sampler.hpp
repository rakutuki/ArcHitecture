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

struct M5DraftProposal {
    int32_t token = 0;
    float q_prob = 1.0f;  // Probability of `token` under drafter (1.0f for deterministic LOOK / greedy MTP)
    // Optional sparse draft distribution for stochastic MTP (empty => one-hot delta at `token`).
    std::vector<std::pair<int32_t, float>> q_dist;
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

    const M5SamplingParams& params() const noexcept { return p_; }

    void observe(int32_t tok) {
        if (p_.penalty_last_n <= 0) return;
        history_.push_back(tok);
        if ((int32_t) history_.size() > p_.penalty_last_n * 2) {
            history_.erase(history_.begin(), history_.end() - p_.penalty_last_n);
        }
    }

    /// Apply active repetition / frequency / presence penalties to a scratch copy of logits.
    void apply_penalties(const float* logits_in, std::vector<float>& logits) const {
        logits.assign(logits_in, logits_in + vocab_);
        const bool use_pen = (p_.penalty_last_n > 0) &&
                             (p_.penalty_repeat != 1.0f || p_.penalty_freq != 0.0f || p_.penalty_present != 0.0f);
        if (!use_pen || history_.empty()) return;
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

    /// Build normalized post-filter target probability distribution `(prob, tok_id)` matching `sample()` exactly.
    /// Returns number of active entries `keep` in `cand_[0..keep-1]` with probabilities normalized to sum to 1.0.
    size_t build_filtered_distribution(const float* logits_in, double& out_sum_p) {
        out_sum_p = 0.0;
        if (vocab_ == 0u || !logits_in) return 0u;
        apply_penalties(logits_in, logits_buf_);

        float max_l = -1e38f;
        for (uint32_t i = 0; i < vocab_; ++i) {
            if (std::isfinite(logits_buf_[i]) && logits_buf_[i] > max_l) max_l = logits_buf_[i];
        }
        float nsigma_thresh = -1e38f;
        if (p_.top_nsigma > 0.0f) {
            double sum = 0.0, sq = 0.0;
            uint32_t cnt = 0u;
            for (uint32_t i = 0; i < vocab_; ++i) {
                if (std::isfinite(logits_buf_[i])) {
                    sum += (double) logits_buf_[i];
                    sq += (double) logits_buf_[i] * (double) logits_buf_[i];
                    ++cnt;
                }
            }
            if (cnt > 1u) {
                const double mean = sum / (double) cnt;
                const double var = std::max(0.0, sq / (double) cnt - mean * mean);
                nsigma_thresh = max_l - p_.top_nsigma * (float) std::sqrt(var);
            }
        }

        const float inv_t = 1.0f / p_.temperature;
        float minp_logit_thresh = -1e38f;
        if (p_.min_p > 0.0f && p_.min_p < 1.0f) {
            minp_logit_thresh = max_l + p_.temperature * std::log(p_.min_p);
        }
        const float cutoff = std::max(nsigma_thresh, minp_logit_thresh);

        cand_.clear();
        for (uint32_t i = 0; i < vocab_; ++i) {
            const float l = logits_buf_[i];
            if (std::isfinite(l) && l >= cutoff) {
                cand_.push_back({l, (int32_t) i});
            }
        }
        if (cand_.empty()) {
            uint32_t best = 0u;
            for (uint32_t i = 1; i < vocab_; ++i) {
                if (std::isfinite(logits_buf_[i]) && logits_buf_[i] > logits_buf_[best]) best = i;
            }
            cand_.push_back({1.0f, (int32_t) best});
            out_sum_p = 1.0;
            return 1u;
        }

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

        double sum_p = 0.0;
        for (auto& c : cand_) {
            const float p = std::exp((c.first - max_l) * inv_t);
            c.first = p;
            sum_p += (double) p;
        }
        if (!(sum_p > 0.0)) {
            cand_[0].first = 1.0f;
            out_sum_p = 1.0;
            return 1u;
        }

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
        out_sum_p = sum_p;
        return keep;
    }

    int32_t sample(const float* logits_in) {
        if (vocab_ == 0u || !logits_in) return 0;

        // Greedy fast path (exact argmax after penalties)
        if (p_.temperature <= 0.0f) {
            apply_penalties(logits_in, logits_buf_);
            uint32_t best = 0u;
            float best_v = -1e38f;
            for (uint32_t i = 0; i < vocab_; ++i) {
                const float v = logits_buf_[i];
                if (std::isfinite(v) && v > best_v) {
                    best_v = v;
                    best = i;
                }
            }
            return (int32_t) best;
        }

        double sum_p = 0.0;
        const size_t keep = build_filtered_distribution(logits_in, sum_p);
        if (keep == 0u) return 0;
        if (keep == 1u) return cand_[0].second;

        const double u = next_uniform() * sum_p;
        double acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += (double) cand_[i].first;
            if (u <= acc) return cand_[i].second;
        }
        return cand_[keep - 1u].second;
    }

    /// Lossless speculative verification for a single draft token against `logits_in`:
    ///   * T <= 0 (Greedy): accepts iff argmax(logits_in) == draft.token; returns argmax on reject (100% exact).
    ///   * T > 0  (Stochastic): exact rejection sampling u < min(1, p(x_d)/q(x_d)), with residual draw
    ///     from norm(max(0, p - q)) on reject. Deterministic drafters (LOOK / greedy-MTP) set q_dist empty
    ///     (one-hot q(x_d) = 1.0), which is mathematically 100% lossless!
    bool verify_draft_step(const float* logits_in, const M5DraftProposal& draft, int32_t& out_tok) {
        if (vocab_ == 0u || !logits_in) {
            out_tok = 0;
            return false;
        }
        if (p_.temperature <= 0.0f) {
            const int32_t best = sample(logits_in);
            out_tok = best;
            return (best == draft.token);
        }

        double sum_p = 0.0;
        const size_t keep = build_filtered_distribution(logits_in, sum_p);
        if (keep == 0u || !(sum_p > 0.0)) {
            out_tok = 0;
            return false;
        }

        const double inv_sum = 1.0 / sum_p;
        double p_draft = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            if (cand_[i].second == draft.token) {
                p_draft = (double) cand_[i].first * inv_sum;
                break;
            }
        }
        const double q_draft = draft.q_dist.empty() ? 1.0 : (double) draft.q_prob;
        const double alpha = (q_draft > 0.0) ? std::min(1.0, p_draft / q_draft) : 0.0;

        if (next_uniform() < alpha) {
            out_tok = draft.token;
            return true;
        }

        // Rejected: draw from normalized residual distribution r(x) = max(0, p(x) - q(x))
        double res_sum = 0.0;
        res_buf_.clear();
        res_buf_.reserve(keep);
        if (draft.q_dist.empty()) {
            // One-hot q(x) = 1{x == draft.token}: residual is p(x) for x != draft.token
            for (size_t i = 0; i < keep; ++i) {
                if (cand_[i].second == draft.token) continue;
                const double pv = (double) cand_[i].first * inv_sum;
                if (pv > 0.0) {
                    res_buf_.push_back({pv, cand_[i].second});
                    res_sum += pv;
                }
            }
        } else {
            for (size_t i = 0; i < keep; ++i) {
                const int32_t tid = cand_[i].second;
                const double pv = (double) cand_[i].first * inv_sum;
                double qv = 0.0;
                for (const auto& qp : draft.q_dist) {
                    if (qp.first == tid) { qv = (double) qp.second; break; }
                }
                const double rv = pv - qv;
                if (rv > 0.0) {
                    res_buf_.push_back({rv, tid});
                    res_sum += rv;
                }
            }
        }

        if (!(res_sum > 0.0) || res_buf_.empty()) {
            // Degenerate fallback (e.g. p == q identically): sample from p directly
            const double u = next_uniform() * sum_p;
            double acc = 0.0;
            for (size_t i = 0; i < keep; ++i) {
                acc += (double) cand_[i].first;
                if (u <= acc) { out_tok = cand_[i].second; return false; }
            }
            out_tok = cand_[keep - 1u].second;
            return false;
        }

        const double u = next_uniform() * res_sum;
        double acc = 0.0;
        for (const auto& rv : res_buf_) {
            acc += rv.first;
            if (u <= acc) {
                out_tok = rv.second;
                return false;
            }
        }
        out_tok = res_buf_.back().second;
        return false;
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
    std::vector<float> logits_buf_;
    std::vector<std::pair<float, int32_t>> cand_;
    std::vector<std::pair<double, int32_t>> res_buf_;
};

}  // namespace archi_m5
