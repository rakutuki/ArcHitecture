// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/spec/spec_iface_helpers_b70.hpp - the small branching helper behind include/strata/spec/draft_policy.hpp
// (the window-size bitmask handed to the policy core).  Pure MIT, header only, no engine types.
#pragma once

#include <cstdint>

namespace archi::spec {

/// Bit t (1..kmax) set for every size t with has(t), when `on`; 0 when the set is off (= every size runs).
template <class Has>
inline uint32_t window_mask(bool on, int kmax, Has&& has) {
    uint32_t mask = 0;
    for (int t = 1; on && t <= kmax; ++t) mask |= has(t) ? (1u << t) : 0u;
    return mask;
}

}  // namespace archi::spec
