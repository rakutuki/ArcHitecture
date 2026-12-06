// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors
// own/spec/window_cost.hpp - ArcHitecture P20-4: a verify round's cost by window size, for the draft policy.
//
// Written anew for ArcHitecture (no code from Strata or XeStrata). The draft policy weighs a window size by its
// round time (verify + commit + draft). Measured on the B70 (P18-3, results/P20/policy_p183.txt), the round time
// rises almost on a line with the window size (25.0, 29.4, 32.6, 36.2 ms for 1..4 tokens at 32K), but a table of
// per-size running values could be set by one slow round, or by a guess, and then stay: a size priced above the
// next larger one is never chosen, so never measured again (t3 at 46.5 ms beside t4 at 36 ms for a whole launch).
//
// This estimate cannot freeze that way:
//   - per size, the median of the last kKeep round times (a slow round moves it by one rank, not by its size);
//   - sizes with fewer than kTrust samples (one or two), and sizes never measured, take a line a + b*t fitted to the medians of
//     the measured sizes (weighted by their sample counts, b >= 0, and a >= kFixedShare of the smallest median: a
//     round has a fixed part, so a steep line cannot price the small sizes near zero), not a fixed shape from another
//     machine;
//   - the result is made non-decreasing in t (pool adjacent violators, weighted by the sample counts), so no size
//     is ever priced above a larger one.
// The table is recomputed on each observe() (once a round); cost() is a lookup.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace archi_own {

template <int MaxT>
class WindowCost {
public:
#ifndef ARCHI_WINDOW_COST_KEEP
#define ARCHI_WINDOW_COST_KEEP 21
#endif
    static constexpr int kKeep = ARCHI_WINDOW_COST_KEEP;   // recent round times kept per size (the replay test varies it)
    static constexpr int kMin = 3;      // samples before a size's median enters the line fit
    static constexpr int kTrust = 3;    // samples before a size's own median is used instead of the line (a median
                                        // of 3 is not moved by one slow round)
    // with one size measured: the slope as a share of a one-token round (B70 32K: about 3.7 ms on 25 ms)
    static constexpr double kSlopeShare = 0.15;
    // the line's intercept is at least this share of the smallest measured median (B70 32K: about 21 of 25 ms)
    static constexpr double kFixedShare = 0.5;

    // P20-5 (STRATA_POLICY_OWN=2): the line is fitted on the sizes 1..kLineMax only (the sizes the MTP chooses among;
    // larger windows come from lookups and bend away from the line), and the price of such a size is its median held
    // within +-dev ms of that line. The marginal cost of one more token (the policy's step test) is then the line's
    // slope, give or take 2*dev, not a difference of two noisy medians. dev <= 0: off (P20-4's table).
    static constexpr int kLineMax = 4;
    void set_dev(double dev_ms) { dev_ = dev_ms; }
    double dev() const { return dev_; }

    /// One round of a window of `t` tokens took `ms`.
    void observe(int t, double ms) {
        if (t < 1 || t > MaxT || !(ms > 0.0)) return;
        ring_[t][(size_t) (head_[t] % kKeep)] = ms;
        ++head_[t];
        if (n_[t] < kKeep) ++n_[t];
        rebuild();
    }
    /// The table is usable once some size has kMin samples.
    bool ready() const { return ready_; }
    /// The round time of a window of t tokens (clamped to 1..MaxT); 0 before ready().
    double cost(int t) const { return table_[(size_t) std::clamp(t, 1, MaxT)]; }
    /// Samples held for size t (at most kKeep).
    int count(int t) const { return n_[(size_t) std::clamp(t, 1, MaxT)]; }
    /// The median of size t's samples (0 when none).
    double median(int t) const { return med_[(size_t) std::clamp(t, 1, MaxT)]; }

private:
    void rebuild() {
        std::array<double, kKeep> tmp{};
        double sw = 0, st = 0, sm = 0, stt = 0, stm = 0, mmin = 0;
        double sw4 = 0, st4 = 0, sm4 = 0, stt4 = 0, stm4 = 0;   // the same sums over the sizes 1..kLineMax only
        int sizes4 = 0;
        int sizes = 0, only = 0;
        for (int t = 1; t <= MaxT; ++t) {
            med_[t] = 0.0;
            if (n_[t] <= 0) continue;
            std::copy(ring_[t].begin(), ring_[t].begin() + n_[t], tmp.begin());
            const int h = n_[t] / 2;
            std::nth_element(tmp.begin(), tmp.begin() + h, tmp.begin() + n_[t]);
            double m = tmp[(size_t) h];
            if (n_[t] % 2 == 0) m = 0.5 * (m + *std::max_element(tmp.begin(), tmp.begin() + h));
            med_[t] = m;
            if (n_[t] < kMin) continue;
            const double w = n_[t];
            sw += w; st += w * t; sm += w * m; stt += w * t * t; stm += w * t * m;
            if (t <= kLineMax) { sw4 += w; st4 += w * t; sm4 += w * m; stt4 += w * t * t; stm4 += w * t * m; ++sizes4; }
            ++sizes; only = t;
            mmin = sizes == 1 ? m : std::min(mmin, m);
        }
        ready_ = sizes > 0;
        if (!ready_) return;
        double a, b;
        const double var = stt - st * st / sw;
        if (sizes >= 2 && var > 1e-9) {
            b = std::max(0.0, (stm - st * sm / sw) / var);
            a = (sm - b * st) / sw;
            if (a < kFixedShare * mmin) {   // refit the slope with the intercept held at its floor
                a = kFixedShare * mmin;
                b = std::max(0.0, (stm - a * st) / stt);
            }
        } else {   // one size: its median and a slope from the share of a one-token round
            b = kSlopeShare * med_[only] / (1.0 + kSlopeShare * (only - 1));
            a = med_[only] - b * only;
        }
        // P20-5: the clamp's anchor, a plain weighted line over the measured sizes 1..kLineMax (3 or more of them)
        double a4 = 0.0, b4 = 0.0;
        bool clamp4 = false;
        const double var4 = stt4 - st4 * st4 / sw4;
        if (dev_ > 0.0 && sizes4 >= 3 && var4 > 1e-9) {
            b4 = std::max(0.0, (stm4 - st4 * sm4 / sw4) / var4);
            a4 = (sm4 - b4 * st4) / sw4;
            clamp4 = true;
        }
        std::array<double, MaxT + 1> v{}, w{};
        for (int t = 1; t <= MaxT; ++t) {
            const bool own = n_[t] >= kTrust;
            const double ln = std::max(a + b * t, 1e-3);
            v[t] = !own ? ln : (own && clamp4 && t <= kLineMax ? std::clamp(med_[t], a4 + b4 * t - dev_, a4 + b4 * t + dev_) : med_[t]);
            w[t] = own ? (double) n_[t] : 1.0;
        }
        // pool adjacent violators: the weighted least-squares non-decreasing fit of v over t = 1..MaxT
        std::array<double, MaxT + 1> bv{}, bw{};
        std::array<int, MaxT + 1> bn{};
        int k = 0;
        for (int t = 1; t <= MaxT; ++t) {
            bv[k] = v[t]; bw[k] = w[t]; bn[k] = 1;
            while (k > 0 && bv[k - 1] > bv[k]) {
                const double nw = bw[k - 1] + bw[k];
                bv[k - 1] = (bv[k - 1] * bw[k - 1] + bv[k] * bw[k]) / nw;
                bw[k - 1] = nw; bn[k - 1] += bn[k];
                --k;
            }
            ++k;
        }
        int t = 1;
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < bn[i]; ++j) table_[(size_t) t++] = bv[i];
    }

    std::array<std::array<double, kKeep>, MaxT + 1> ring_{};
    std::array<int, MaxT + 1> n_{}, head_{};
    std::array<double, MaxT + 1> med_{}, table_{};
    bool ready_ = false;
    double dev_ = 0.0;
};

}  // namespace archi_own
