// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <array>

#include "archi/spec/window_set.hpp"
#include "spec/spec_iface_helpers_b70.hpp"
#include "spec/draft_policy_b70.hpp"

namespace archi::spec {

class DraftPolicy {
public:
    static constexpr int kMaxT = archi_own::spec_b70::DraftPolicyCore::kMaxT;
    static constexpr int kBuckets = archi_own::spec_b70::DraftPolicyCore::kBuckets;

    explicit DraftPolicy(int max_t, double margin = 0.03) : core_(max_t, margin), max_t_(core_.max_t()) {}

    struct Pick {
        bool lookup = false;
        int t = 1;
    };

    Pick choose(int t_mtp, int lookup_k, int match) const;

    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    int chain(int t_mtp, double p_mtp, int k_avail, int match) const;

    void observe_chain(int t_mtp, int k, int accepted, int match, double round_ms);
    double chain_rate(int match) const;
    double lookup_rate(int match) const;
    double cost_ms(int t) const;

    double cost_raw(int t) const { return core_.cost_raw(t); }
    double cost_count(int t) const { return core_.cost_count(t); }

    void set_scale_all(bool on) { core_.set_scale_all(on); }

    void set_window_set(const WindowSet& w) {
        ws_ = w.limited(max_t_);
        core_.set_window_mask(archi::spec::window_mask(ws_.on(), WindowSet::kMax, [&](int t) { return ws_.has(t); }));
    }
    const WindowSet& window_set() const { return ws_; }

    bool cost_own() const { return core_.cost_own(); }
    double own_dev() const { return core_.own_dev(); }
    double own_cost(int t) const { return core_.own_cost(t); }
    double own_median(int t) const { return core_.own_median(t); }
    int own_count(int t) const { return core_.own_count(t); }

    static double prior_tokens(int t) { return archi_own::spec_b70::DraftPolicyCore::prior_tokens(t); }

    int mtp_window(const float* probs, int max_t) const;

    bool mtp_extend(const float* probs, int n, int max_t) const;

    void observe_mtp_drafts(const float* probs, int t, int accepted);

private:
    archi_own::spec_b70::DraftPolicyCore core_;
    int max_t_;
    WindowSet ws_;
};

}
