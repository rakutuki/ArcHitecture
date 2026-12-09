// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/spec/draft_policy_b70.hpp - ArcHitecture M7-4 (B1): the draft policy (MTP window vs lookup window, by expected
// tokens per ms) and the draft-source arbitration, as header-only C++20 with no engine include.  The strata::spec
// classes (DraftPolicy, propose_from_sources) hold one of these and forward; the arithmetic is unchanged, term for
// term, so the policy's picks are bit-identical to the pre-extraction code.
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "window_cost.hpp"

namespace archi_own::spec_b70 {

/// The window sizes that run (a bit mask over 1..kMax; 0 = off = every size).  Same rules as strata::spec::WindowSet.
class WindowSetCore {
public:
    static constexpr int kMax = 8;

    static WindowSetCore from_mask(uint32_t mask) {
        WindowSetCore w;
        w.mask_ = mask;
        return w;
    }
    bool on() const { return mask_ != 0; }
    bool has(int t) const { return !on() || (t >= 1 && t <= kMax && ((mask_ >> t) & 1u) != 0); }
    int up(int t) const {
        if (!on()) return t;
        for (int u = t < 1 ? 1 : t; u <= kMax; ++u)
            if ((mask_ >> u) & 1u) return u;
        return down(kMax);
    }
    int down(int t) const {
        if (!on()) return t;
        for (int u = t > kMax ? kMax : t; u >= 1; --u)
            if ((mask_ >> u) & 1u) return u;
        return 1;
    }
    int next(int t) const {
        if (!on()) return t + 1;
        for (int u = t < 0 ? 1 : t + 1; u <= kMax; ++u)
            if ((mask_ >> u) & 1u) return u;
        return 0;
    }

private:
    uint32_t mask_ = 0;
};

class DraftPolicyCore {
public:
    static constexpr int kMaxT = 8;
    static constexpr int kBuckets = 4;

    struct Pick {
        bool lookup = false;
        int t = 1;
    };

    explicit DraftPolicyCore(int max_t, double margin = 0.03)
        : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin) {
        const char* e = archi::env::get("ARCHI_DRAFT_COST_ROBUST");
        robust_ = e && e[0] == '1';
        const char* o = archi::env::get("ARCHI_POLICY_OWN");
        // unset or empty = 2 (own_ and prices held within 0.3 ms); "0" off, "1" own_ only, "2" own_ + set_dev
        const char mode = o && o[0] != 0 ? o[0] : '2';
        own_ = mode == '1' || mode == '2';
        if (mode == '2') wc_.set_dev(0.3);
    }

    int max_t() const { return max_t_; }
    void set_scale_all(bool on) { scale_all_ = on; }
    void set_window_mask(uint32_t mask) { ws_ = WindowSetCore::from_mask(mask); }
    bool cost_own() const { return own_ && wc_.ready(); }
    double own_dev() const { return wc_.dev(); }
    double own_cost(int t) const { return wc_.cost(t); }
    double own_median(int t) const { return wc_.median(t); }
    int own_count(int t) const { return wc_.count(t); }
    double cost_raw(int t) const { return cost_[(size_t) (t < 1 ? 1 : t > kMaxT ? kMaxT : t)]; }
    double cost_count(int t) const { return cost_n_[(size_t) (t < 1 ? 1 : t > kMaxT ? kMaxT : t)]; }
    static double prior_tokens(int t) { return 1.0 + 0.7 * (t - 1); }

    double lookup_rate(int match) const {
        const int b = bucket(match);
        return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
    }

    double cost_ms(int t) const {
        t = std::clamp(t, 1, kMaxT);
        if (cost_own()) return wc_.cost(t);
        if (cost_n_[t] > 0) return cost_[t];
        // scale from the nearest measured size below
        for (int u = t - 1; u >= 1 && !scale_all_; --u)
            if (cost_n_[u] > 0) return cost_[u] * kShape[t] / kShape[u];
        // none below: scale from the measured sizes, weighting each by how often it was seen
        double num = 0.0, den = 0.0;
        for (int u = 1; u <= kMaxT; ++u)
            if (cost_n_[u] > 0) {
                const double w = std::min(cost_n_[u], 20.0);
                num += w * cost_[u] * kShape[t] / kShape[u];
                den += w;
            }
        return den > 0 ? num / den : kShape[t];
    }

    Pick choose(int t_mtp, int lookup_k, int match) const {
        Pick p;
        p.t = std::clamp(t_mtp, 1, max_t_);
        if (lookup_k <= 0) return p;
        const int bt = ws_.on() ? ws_.up(p.t) : p.t;
        const double base = mtp_tokens(bt) / cost_ms(bt);
        const double q = lookup_rate(match);
        double e = 1.0, qi = 1.0, best = 0.0;
        int best_t = 0;
        for (int k = 1; k <= std::min(lookup_k, max_t_ - 1); ++k) {
            qi *= q;
            e += qi;
            if (ws_.on() && !ws_.has(k + 1)) continue;
            const double r = e / cost_ms(k + 1);
            if (r > best) { best = r; best_t = k + 1; }
        }
        const int t_full = ws_.on() ? ws_.down(std::min(lookup_k, max_t_ - 1) + 1) : std::min(lookup_k, max_t_ - 1) + 1;
        if (best_t > 0 && best > base * (1.0 + margin_)) {
            p.lookup = true;
            p.t = best_t;
            // a wider size whose cost has gone stale is re-measured, so one slow stretch cannot price it out for good
            if (best_t < t_full && q >= 0.85 && stale(t_full)) p.t = t_full;
            return p;
        }
        // a guessed cost can keep the policy from ever measuring a size: it is tried when a confident lookup needs it
        if (t_full > p.t && guessed(t_full) && q >= 0.85) {
            p.lookup = true;
            p.t = t_full;
        }
        return p;
    }

    void observe(bool lookup, int t, int accepted, int match, double round_ms) {
        t = std::clamp(t, 1, kMaxT);
        if (round_ms > 0) put_cost(t, round_ms);
        rounds_ += 1.0;
        if (lookup) {
            const int b = bucket(match);
            ok_[b] = kDecay * ok_[b] + accepted;
            bad_[b] = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
        } else {
            const double got = accepted + 1.0;
            mtp_tok_[t] = mtp_n_[t] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t] + kTokAlpha * got : got;
            mtp_n_[t] += 1.0;
        }
    }

    int mtp_window(const float* probs, int max_t) const {
        max_t = std::clamp(max_t, 1, max_t_);
        if (ws_.on()) return mtp_window_set(probs, max_t);
        int t = 1;
        double held = 1.0, expected = 1.0;
        while (t < max_t) {
            const double q = draft_q(probs[t - 1]);
            if (q <= 0.0 || !mtp_step_pays(t, held, q, expected)) break;
            expected += held * q;
            held *= q;
            ++t;
        }
        return t;
    }

    bool mtp_extend(const float* probs, int n, int max_t) const {
        max_t = std::clamp(max_t, 1, max_t_);
        if (ws_.on()) return mtp_extend_set(probs, n, max_t);
        if (n < 0 || n + 1 >= max_t) return false;
        double held = 1.0, expected = 1.0;
        for (int t = 1; t <= n; ++t) {   // the drafts made must pay first, each at its own probability
            const double q = draft_q(probs[t - 1]);
            if (q <= 0.0 || !mtp_step_pays(t, held, q, expected)) return false;
            expected += held * q;
            held *= q;
        }
        return mtp_step_pays(n + 1, held, draft_q_mean(), expected);
    }

    void observe_mtp_drafts(const float* probs, int t, int accepted) {
        dq_ok_ *= kDecay;
        dq_p_ *= kDecay;
        dq_n_ *= kDecay;
        for (int d = 0; d < t - 1 && d <= accepted; ++d) {   // tested: reached while the drafts before it held
            dq_n_ += 1.0;
            dq_p_ += std::clamp((double) probs[d], 0.0, 1.0);
            dq_ok_ += d < accepted ? 1.0 : 0.0;
        }
    }

    double chain_rate(int match) const {
        // prior: a chained draft is a lookup continuing the MTP's drafts - weaker evidence than a plain match
        constexpr double kChainPrior[kBuckets] = {0.45, 0.65, 0.8, 0.9};
        const int b = bucket(match);
        return (cok_[b] + kPriorN * kChainPrior[b]) / (cok_[b] + cbad_[b] + kPriorN);
    }

    int chain(int t_mtp, double p_mtp, int k_avail, int match) const {
        t_mtp = std::clamp(t_mtp, 1, max_t_);
        const int kmax = std::min(k_avail, max_t_ - t_mtp);
        if (kmax <= 0) return 0;
        // with a set, only totals of the set are run: the longest chain is the largest such total, none = no chain
        const int kfull = ws_.on() ? ws_.down(t_mtp + kmax) - t_mtp : kmax;
        if (kfull <= 0) return 0;
        const int bt = ws_.on() ? ws_.up(t_mtp) : t_mtp;
        const double e0 = mtp_tokens(bt), base = e0 / cost_ms(bt), c = chain_rate(match);
        p_mtp = std::clamp(p_mtp, 0.0, 1.0);
        double gain = 0.0, ci = 1.0, best = 0.0;
        int best_k = 0;
        for (int k = 1; k <= kmax; ++k) {
            ci *= c;
            gain += ci;
            if (ws_.on() && !ws_.has(t_mtp + k)) continue;
            const double r = (e0 + p_mtp * gain) / cost_ms(t_mtp + k);
            if (r > best) { best = r; best_k = k; }
        }
        const int t_full = t_mtp + kfull;
        if (best_k > 0 && best > base * (1.0 + margin_)) {
            if (best_k < kfull && p_mtp * c >= 0.6 && stale(t_full)) return kfull;
            return best_k;
        }
        if (guessed(t_full) && p_mtp * c >= 0.6) return kfull;
        return 0;
    }

    void observe_chain(int t_mtp, int k, int accepted, int match, double round_ms) {
        const int t = std::clamp(t_mtp + k, 1, kMaxT);
        if (round_ms > 0) put_cost(t, round_ms);
        rounds_ += 1.0;
        // the MTP part is an ordinary MTP window as far as its own drafts go
        const int mtp_acc = std::min(accepted, t_mtp - 1);
        const double got = mtp_acc + 1.0;
        mtp_tok_[t_mtp] = mtp_n_[t_mtp] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t_mtp] + kTokAlpha * got : got;
        mtp_n_[t_mtp] += 1.0;
        if (accepted < t_mtp - 1) return;   // the chain was never reached: it says nothing about the lookup
        const int b = bucket(match), ok = accepted - (t_mtp - 1);
        cok_[b] = kDecay * cok_[b] + ok;
        cbad_[b] = kDecay * cbad_[b] + (ok < k ? 1.0 : 0.0);
    }

private:
    // The shape of a round's cost by window size, relative to one token, for sizes not measured yet.
    static constexpr double kShape[kMaxT + 1] = {0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6};
    static constexpr double kCostAlpha = 0.1;   // EMA weight of a new round time
    static constexpr double kTokAlpha = 0.05;   // EMA weight of a new MTP window outcome
    static constexpr double kDecay = 0.97;      // lookup counts: older windows fade
    static constexpr double kPriorQ[kBuckets] = {0.75, 0.88, 0.93, 0.96};
    static constexpr double kPriorN = 4.0;
    static constexpr int kProbes = 3;           // a lookup window size is tried this often before its guessed cost can veto it
    static constexpr double kStaleRounds = 300.0;
    static constexpr double kDraftPrior = 0.7;
    static constexpr double kProbeHeld = 0.5;
    // ARCHI_DRAFT_COST_ROBUST=1: the first kProbes samples set the cost to their minimum; a size priced dearer than a
    // larger measured one is re-measured every kSuspectRounds rounds.
    static constexpr double kSuspectRounds = 20.0;
    static constexpr double kSuspectRatio = 1.05;

    static int bucket(int match) { return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3; }

    double mtp_tokens(int t) const {
        if (mtp_n_[t] > 0) return mtp_tok_[t];
        return prior_tokens(t);
    }

    bool suspect(int t) const {
        if (!robust_ || cost_n_[t] <= 0) return false;
        for (int u = t + 1; u <= kMaxT; ++u)
            if (cost_n_[u] >= kProbes && cost_[t] > cost_[u] * kSuspectRatio) return true;
        return false;
    }

    bool stale(int t) const {
        if (cost_n_[t] <= 0) return false;
        if (cost_own()) return rounds_ - last_[t] > kStaleRounds;   // the own table is ordered; time alone
        if (rounds_ - last_[t] > kStaleRounds) return true;
        return suspect(t) && rounds_ - last_[t] > kSuspectRounds;
    }

    bool guessed(int t) const {
        if (cost_own()) return stale(t);   // every size has a cost; one not measured for long is still re-measured
        return cost_n_[t] < kProbes || stale(t);
    }

    void put_cost(int t, double round_ms) {
        if (cost_n_[t] <= 0)
            cost_[t] = round_ms;
        else if (robust_ && (cost_n_[t] < kProbes || suspect(t)))
            cost_[t] = std::min(cost_[t], round_ms);
        else
            cost_[t] = (1.0 - kCostAlpha) * cost_[t] + kCostAlpha * round_ms;
        cost_n_[t] += 1.0;
        last_[t] = rounds_;
        if (own_) wc_.observe(t, round_ms);
    }

    // The draft layer's probability is not the model's: the calibration is the accepted drafts over the probabilities
    // of the drafts tested.
    double draft_q(float p) const {
        const double calib = (dq_ok_ + kPriorN * kDraftPrior) / (dq_p_ + kPriorN * kDraftPrior);
        return std::clamp((double) p * calib, 0.0, 1.0);
    }
    double draft_q_mean() const { return (dq_ok_ + kPriorN * kDraftPrior) / (dq_n_ + kPriorN); }

    // Does one more draft of acceptance q raise the window's tokens per ms?  A size whose cost is only a guess is
    // measured instead, when likely.
    bool mtp_step_pays(int t, double held, double q, double expected) const {
        if (t + 1 > max_t_) return false;
        const double gain = held * q;
        if (guessed(t + 1)) return gain >= kProbeHeld;
        const double dc = cost_ms(t + 1) - cost_ms(t);
        if (dc <= 0.0) return gain > 0.0;   // measured no dearer: the tokens come free
        return gain / dc > expected / cost_ms(t);
    }

    // The step from window t to window u of the set (u > t): `gain` = the tokens the drafts t..u-1 add, `held_end` =
    // the chance the last of them holds.
    bool mtp_hop_pays(int t, int u, double held_end, double gain, double expected) const {
        if (guessed(u)) return held_end >= kProbeHeld;
        const double dc = cost_ms(u) - cost_ms(t);
        if (dc <= 0.0) return gain > 0.0;
        return gain / dc > expected / cost_ms(t);
    }

    int mtp_window_set(const float* probs, int max_t) const {
        int t = 1;
        double held = 1.0, expected = 1.0;
        while (t < max_t) {
            const int u = ws_.next(t);
            if (u == 0 || u > max_t) break;
            double h = held, gain = 0.0;
            bool dead = false;
            for (int j = t; j < u; ++j) {   // draft j is probs[j - 1]
                const double q = draft_q(probs[j - 1]);
                if (q <= 0.0) { dead = true; break; }
                gain += h * q;
                h *= q;
            }
            if (dead || !mtp_hop_pays(t, u, h, gain, expected)) break;
            expected += gain;
            held = h;
            t = u;
        }
        return t;
    }

    bool mtp_extend_set(const float* probs, int n, int max_t) const {
        if (n < 0 || n + 1 >= max_t) return false;
        int t = 1;
        double held = 1.0, expected = 1.0;
        for (;;) {
            const int u = ws_.next(t);
            if (u == 0 || u > max_t) return false;
            double h = held, gain = 0.0;
            for (int j = t; j < u; ++j) {   // the drafts made at their own probabilities, those still to make at the mean
                const double q = j <= n ? draft_q(probs[j - 1]) : draft_q_mean();
                if (q <= 0.0) return false;
                gain += h * q;
                h *= q;
            }
            if (!mtp_hop_pays(t, u, h, gain, expected)) return false;
            if (u > n + 1) return true;   // this hop reaches past the drafts made and pays: draft on
            expected += gain;
            held = h;
            t = u;
        }
    }

    int max_t_;
    double margin_;
    bool scale_all_ = false;
    bool own_ = false;
    archi_own::WindowCost<kMaxT> wc_;
    bool robust_ = false;
    WindowSetCore ws_;
    std::array<double, kMaxT + 1> cost_{}, cost_n_{};
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};
    std::array<double, kBuckets> ok_{}, bad_{};
    double rounds_ = 0;
    std::array<double, kMaxT + 1> last_{};
    std::array<double, kBuckets> cok_{}, cbad_{};
    double dq_ok_ = 0, dq_p_ = 0, dq_n_ = 0;
};

/// Ask `own` and then every source of `extras`; the proposal with the longest match of at least `min_match` wins (ties
/// keep the earlier source).  `Src::propose(tail, n_tail, n_pending, max_k, out, &match)` returns the count; `extras`
/// iterates pointer-likes to Src (null entries skipped, as the registry allows).  Returns the winner's length (0 = none).
template <class Src, class Extras>
inline int propose_from_sources_b70(Src& own, Extras& extras, const int32_t* tail, int n_tail, int n_pending, int max_k,
                                    int min_match, int32_t* out, int* match, int* source) {
    *match = 0;
    *source = -1;
    if (max_k <= 0) return 0;
    int best = 0;
    std::vector<int32_t> buf((size_t) max_k);
    auto ask = [&](Src& s, int index) {
        int m = 0;
        const int k = s.propose(tail, n_tail, n_pending, max_k, buf.data(), &m);
        if (k <= 0 || m < min_match || m <= *match) return;
        for (int i = 0; i < k && i < max_k; ++i) out[i] = buf[(size_t) i];
        best = k < max_k ? k : max_k;
        *match = m;
        *source = index;
    };
    ask(own, 0);
    int index = 1;
    for (auto& s : extras)
        if (s) ask(*s, index++);
    return best;
}

}  // namespace archi_own::spec_b70
