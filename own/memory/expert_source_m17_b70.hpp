// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/memory/expert_source_m17_b70.hpp - ArcHitecture Phase 17 Wave 2 (Track H1): the small pure helpers that were
// repeated through src/core/expert_source.cpp's adapter structs (zero strata/, zero SYCL).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace archi_own::expert_source_m17_b70 {

// One thread_local scratch string / vector per (Tag, T): the dispatch structs each owned a function-local
// `static thread_local` of their own, and a distinct Tag keeps them distinct.
template <class Tag>
inline std::string& tl_string() {
    static thread_local std::string s;
    return s;
}
template <class Tag, class T>
inline std::vector<T>& tl_vector() {
    static thread_local std::vector<T> v;
    return v;
}

// A verify window's entries (tokens x top-k) have to fit the dispatch tables.
constexpr bool window_entries_fit(int64_t max_tokens, int64_t per_token, int64_t max_entries) {
    return max_tokens * per_token <= max_entries;
}

// A router-lookahead counter read through the (possibly not yet started) opaque core.
template <class Core, class R, class F>
inline R core_or(const Core* core, R dflt, F&& read) {
    return core != nullptr ? static_cast<R>(read(*core)) : dflt;
}

// The lookahead worker's busy time, microseconds to the milliseconds the reports print.
constexpr double busy_ms_from_us(int64_t us) { return static_cast<double>(us) / 1000.0; }

}  // namespace archi_own::expert_source_m17_b70
