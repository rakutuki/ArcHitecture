// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/spec/controller.hpp"
#include "runtime/conv_misc_m20_b70.hpp"

namespace archi::spec {
namespace {
namespace mm = archi_own::conv_misc_m20_b70;
using archi_own::spec_b70::ChoiceCore;
using archi_own::spec_b70::CostModelCore;
using archi_own::spec_b70::SourceCore;

CostModelCore to_core(const CostModel& m) { return mm::cost_core<CostModelCore>(m); }
SourceCore to_core(Source s) { return mm::map_source(s, Source::Mtp, SourceCore::Mtp, Source::Lookup, SourceCore::Lookup, SourceCore::None); }
Source from_core(SourceCore s) { return mm::map_source(s, SourceCore::Mtp, Source::Mtp, SourceCore::Lookup, Source::Lookup, Source::None); }
}

double CostModel::step_ms(int k, bool mtp) const { return to_core(*this).step_ms(k, mtp); }
Controller::Controller(CostModel cost, double min_gain, double ema) : cost_(cost), core_(to_core(cost), min_gain, ema) {}
Choice Controller::choose(int lookup_available, int lookup_match, bool mtp_ready) const {
    const ChoiceCore c = core_.choose(lookup_available, lookup_match, mtp_ready);
    return Choice{from_core(c.source), c.k, c.expected_tokens, c.tokens_per_ms};
}
void Controller::observe(const Choice& c, int accepted, int lookup_match) {
    core_.observe(ChoiceCore{to_core(c.source), c.k, c.expected_tokens, c.tokens_per_ms}, accepted, lookup_match);
}

}
