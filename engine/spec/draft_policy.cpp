// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/spec/draft_policy.hpp"

namespace archi::spec {

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match) const {
    const auto p = core_.choose(t_mtp, lookup_k, match);
    return Pick{p.lookup, p.t};
}
void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms) { core_.observe(lookup, t, accepted, match, round_ms); }
int DraftPolicy::chain(int t_mtp, double p_mtp, int k_avail, int match) const { return core_.chain(t_mtp, p_mtp, k_avail, match); }
void DraftPolicy::observe_chain(int t_mtp, int k, int accepted, int match, double round_ms) { core_.observe_chain(t_mtp, k, accepted, match, round_ms); }
double DraftPolicy::chain_rate(int match) const { return core_.chain_rate(match); }
double DraftPolicy::lookup_rate(int match) const { return core_.lookup_rate(match); }
double DraftPolicy::cost_ms(int t) const { return core_.cost_ms(t); }
int DraftPolicy::mtp_window(const float* probs, int max_t) const { return core_.mtp_window(probs, max_t); }
bool DraftPolicy::mtp_extend(const float* probs, int n, int max_t) const { return core_.mtp_extend(probs, n, max_t); }
void DraftPolicy::observe_mtp_drafts(const float* probs, int t, int accepted) { core_.observe_mtp_drafts(probs, t, accepted); }

}
