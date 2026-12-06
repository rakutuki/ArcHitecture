// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/spec/suffix_drafter.hpp"

namespace archi::spec {
SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens) : core_(min_match, max_match, capacity_tokens) {}
void SuffixDrafter::reset() { core_.reset(); }
void SuffixDrafter::append(const int32_t* tokens, size_t n) { core_.append(tokens, n); }
int SuffixDrafter::propose(int max_k, int32_t* out) { return core_.propose(max_k, out); }
int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) { return core_.propose_after(extra, n_extra, max_k, out); }
}
