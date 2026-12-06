// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/spec/draft_source.hpp"

#include "spec/draft_policy_b70.hpp"

namespace archi::spec {

std::vector<std::unique_ptr<DraftSource>>& extra_draft_sources() { static std::vector<std::unique_ptr<DraftSource>> sources; return sources; }

int propose_from_sources(DraftSource& own, const int32_t* tail, int n_tail, int n_pending, int max_k, int min_match, int32_t* out, int* match, int* source) {
    return archi_own::spec_b70::propose_from_sources_b70(own, extra_draft_sources(), tail, n_tail, n_pending, max_k, min_match, out, match, source);
}

}
