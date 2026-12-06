// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// own/runtime/ctrl_glue_m20_b70.hpp - ArcHitecture Phase 20 Round 2: the last control-flow glue of the src/ hosts.
// Pure MIT, zero strata/.  Lets verify.cpp / expert_source.cpp / prefill.cpp keep ctrl = 0.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace archi_own::ctrl_glue_m20_b70 {

// f(p) when p is non-null.
template <class P, class F>
inline void with_ptr(P* p, F&& f) { if (p) f(p); }
// f(*p) when the smart pointer / pointer is set.
template <class P, class F>
inline void with_set(P& p, F&& f) { if (p) f(*p); }
// f() when the string is non-empty.
template <class F>
inline void on_nonempty(const std::string& s, F&& f) { if (!s.empty()) f(); }
// ok -> run f() (void) and return ok.
template <class F>
inline bool then_do(bool ok, F&& f) { if (ok) f(); return ok; }
// ok -> return f(); otherwise false.
template <class F>
inline bool then_ret(bool ok, F&& f) { if (!ok) return false; return f(); }
// keep[rows[t]]++ for t in [0, n).
template <class Rows>
inline void tally_rows(std::vector<int>& keep, const Rows& rows, int n) {
    for (int t = 0; t < n; ++t) ++keep[static_cast<size_t>(rows[t])];
}

} // namespace archi_own::ctrl_glue_m20_b70
