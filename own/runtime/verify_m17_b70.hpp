// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/verify_m17_b70.hpp - ArcHitecture Phase 17 Wave 2 (Track H1): the pure host helpers that were left in
// src/core/verify.cpp - the device-tune plan and the two stall-diagnostic lines (zero strata/, zero SYCL).
// Kept apart from verify_ext_b70.hpp / verify_planner_b70.hpp on purpose: those are large and stable.
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>

namespace archi_own::verify_m17_b70 {

// The gated-delta-net step tuner needs both head counts (a model without SSM layers has neither).
inline bool gdn_tune_needed(int64_t ssm_v_heads, int64_t ssm_k_heads) { return ssm_v_heads > 0 && ssm_k_heads > 0; }

// Output widths the bf16 multi-row GEMV tuner is run for: router, indexer key, indexer queries, n-gram HC, hidden.
inline std::array<int64_t, 5> bf16_tune_widths(int64_t n_expert, int64_t idx_key_dim, int64_t idx_q_heads,
                                               int64_t ng_hc_dim, int64_t n_embd) {
    return {n_expert, idx_key_dim, idx_q_heads * idx_key_dim, ng_hc_dim, n_embd};
}

// A doorbell/flag word the GPU may be writing: a null pointer reads 0, anything else is read volatile.
inline uint32_t read_flag(const uint32_t* p) { return p != nullptr ? *static_cast<const volatile uint32_t*>(p) : 0u; }

namespace detail {
template <class... A>
inline std::string sformat(const char* fmt, A... a) {
    const int n = std::snprintf(nullptr, 0, fmt, a...);
    if (n <= 0) return {};
    std::string s(static_cast<size_t>(n), '\0');
    std::snprintf(&s[0], s.size() + 1, fmt, a...);
    return s;
}
}  // namespace detail

// "  verify window: ..." - the line the stall report prints for a verifier (`current`: it is the stage the host is in).
inline std::string format_window_diag(bool current, int tokens, long long pos0, unsigned layer_step, uint32_t seq,
                                      uint32_t served, uint32_t plan_a, uint32_t copies_b) {
    return detail::sformat("  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                           "served %u, plan (A) %u, copies (B) %u\n",
                           current ? "" : " (last window, not the current stage)", tokens, pos0, layer_step,
                           (unsigned) seq, (unsigned) served, (unsigned) plan_a, (unsigned) copies_b);
}

// "  <name>: IN FLIGHT|idle ..." - the same for a pipelined window.
inline std::string format_pipelined_diag(const char* name, bool in_flight, int tokens, long long pos0, long long served_k,
                                         long long total, uint32_t seq, uint32_t served, uint32_t plan_a,
                                         uint32_t copies_b, int commit_launched) {
    return detail::sformat("  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; commit launched %d\n",
                           name, in_flight ? "IN FLIGHT" : "idle", tokens, pos0, served_k, total, (unsigned) seq,
                           (unsigned) served, (unsigned) plan_a, (unsigned) copies_b, commit_launched);
}

}  // namespace archi_own::verify_m17_b70
