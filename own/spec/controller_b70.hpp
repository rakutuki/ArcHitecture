// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/spec/controller_b70.hpp - ArcHitecture M7-4 (B1): which drafter, and how many draft tokens, this step.
//
// Each step the controller maximizes E[tokens committed] / T(step) over none (k = 0) | suffix lookup with
// k <= its proposal | MTP with k <= K_MAX, from running estimates of per-position acceptance and a cost model of a
// (k+1)-token verify pass; it keeps k = 0 unless the best choice beats plain decoding by `min_gain`.  Header-only;
// strata::spec::Controller / CostModel forward to these types (their data members are the same, in the same order).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace archi_own::spec_b70 {

inline constexpr int kKMax = 8;

struct CostModelCore {
    double dense_ms = 11.0;   // one-token dense pass
    std::array<double, kKMax + 1> dense_ratio{1.0, 1.05, 1.3, 1.45, 1.85, 2.2, 2.6, 3.0, 3.3};   // by n = k+1 (index n-1)
    double cpu_all_miss_ms = 15.8;
    double hit_rate = 0.55;   // share of distinct experts served from VRAM
    std::array<double, kKMax + 1> distinct_ratio{1.0, 1.70, 2.31, 2.88, 3.40, 3.89, 4.35, 4.80, 5.2};   // U(n)/U(1)
    double extra_use_cost = 0.25;   // each extra token on an expert, fraction of a read
    double sync_ms = 2.4;
    double mtp_draft_ms = 1.2;   // per MTP draft token
    double lookup_draft_ms = 0.01;

    /// Step time for verifying n = k + 1 tokens, plus drafting k tokens with the given source.
    double step_ms(int k, bool mtp) const {
        const int n = std::clamp(k + 1, 1, kKMax + 1);
        const double dense = dense_ms * dense_ratio[n - 1];
        // CPU misses: distinct experts grow as U(n); each extra token routed to a missed expert adds a fraction of a
        // read. Tokens per distinct expert = n / U(n)-ratio (U measured in units of one token's 10 experts).
        const double u = distinct_ratio[n - 1];
        const double uses_per_expert = (double) n / u;
        const double cpu = (1.0 - hit_rate) * cpu_all_miss_ms * u * (1.0 + extra_use_cost * (uses_per_expert - 1.0));
        const double draft = k * (mtp ? mtp_draft_ms : lookup_draft_ms);
        return dense + cpu + sync_ms + draft;
    }
};

enum class SourceCore { None, Lookup, Mtp };

struct ChoiceCore {
    SourceCore source = SourceCore::None;
    int k = 0;
    double expected_tokens = 1.0;
    double tokens_per_ms = 0.0;
};

class ControllerCore {
public:
    explicit ControllerCore(CostModelCore cost = {}, double min_gain = 0.05, double ema = 0.05)
        : cost_(cost), min_gain_(min_gain), ema_(ema) {
        // Priors: MTP per-position acceptance 0.86 per draft; lookup by match length from the offline replay.
        // Both are then learned per session.
        mtp_p_.fill(0.86);
        lookup_q_ = {0.35, 0.6, 0.8, 0.92};
    }

    ChoiceCore choose(int lookup_available, int lookup_match, bool mtp_ready) const {
        ChoiceCore best;
        best.tokens_per_ms = 1.0 / cost_.step_ms(0, false);
        const double baseline = best.tokens_per_ms;
        auto consider = [&](SourceCore s, int k, double e) {
            const double rate = e / cost_.step_ms(k, s == SourceCore::Mtp);
            if (rate > best.tokens_per_ms) best = ChoiceCore{s, k, e, rate};
        };
        const int lk = std::min(lookup_available, kKMax);
        const double q = lookup_q_[bucket(lookup_match)];
        for (int k = 1; k <= lk; ++k) consider(SourceCore::Lookup, k, expected(&q, k, true));
        if (mtp_ready)
            for (int k = 1; k <= kKMax; ++k) consider(SourceCore::Mtp, k, expected(mtp_p_.data(), k, false));
        if (best.source != SourceCore::None && best.tokens_per_ms < baseline * (1.0 + min_gain_)) {
            ChoiceCore none;
            none.tokens_per_ms = baseline;
            return none;
        }
        return best;
    }

    void observe(const ChoiceCore& c, int accepted, int lookup_match) {
        if (c.source == SourceCore::None || c.k <= 0) return;
        accepted = std::clamp(accepted, 0, c.k);
        // Positions 0..accepted-1 were accepted given their prefix; position `accepted` (if drafted) was rejected.
        const int seen = std::min(c.k, accepted + 1);
        for (int i = 0; i < seen; ++i) {
            const double hit = i < accepted ? 1.0 : 0.0;
            if (c.source == SourceCore::Mtp) mtp_p_[i] += ema_ * (hit - mtp_p_[i]);
            else lookup_q_[bucket(lookup_match)] += ema_ * (hit - lookup_q_[bucket(lookup_match)]);
        }
        // Everything drafted was accepted: the positions beyond the window were never tested, so without this they
        // keep their prior forever and the window can never grow. Pull them toward the deepest observed rate.
        if (c.source == SourceCore::Mtp && accepted == c.k && c.k < kKMax)
            for (int i = c.k; i < kKMax; ++i) mtp_p_[i] += ema_ * (mtp_p_[c.k - 1] - mtp_p_[i]);
    }

    double mtp_accept(int position) const { return mtp_p_[position]; }
    double lookup_accept(int match) const { return lookup_q_[bucket(match)]; }
    const CostModelCore& cost() const { return cost_; }

private:
    static int bucket(int match) { return match >= 16 ? 3 : match >= 8 ? 2 : match >= 5 ? 1 : 0; }

    static double expected(const double* p, int k, bool same) {
        double e = 1.0, run = 1.0;   // the verify pass always commits one token
        for (int i = 0; i < k; ++i) {
            run *= same ? p[0] : p[i];
            e += run;
        }
        return e;
    }

    CostModelCore cost_;
    double min_gain_, ema_;
    std::array<double, kKMax> mtp_p_{};
    std::array<double, 4> lookup_q_{};
};

}  // namespace archi_own::spec_b70
