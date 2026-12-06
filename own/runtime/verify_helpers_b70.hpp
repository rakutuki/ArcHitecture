// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/verify_helpers_b70.hpp - the small branching helpers of the verify window (layer-split forwarding, slot
// sampling store, non-finite row mask, batch-graph key).  Pure MIT, generic over the engine's types.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace archi::runtime {

/// Calls `f(*next)` when a later stage exists.
template <class Next, class F>
inline void verify_forward_next(Next* next, F&& f) {
    if (next) f(*next);
}

/// slot_sp[slot] = sp when the slot is in range.
template <class Vec, class V>
inline void verify_assign_slot(Vec& slot_sp, int slot, const V& sp) {
    if (slot >= 0 && slot < (int) slot_sp.size()) slot_sp[(size_t) slot] = sp;
}

/// Bit t of the non-finite mask (rows 0..31).
inline bool verify_mask_bit(uint32_t mask, int t) {
    return t >= 0 && t < 32 && ((mask >> t) & 1u) != 0;
}

/// A batch window's graph key: the hand-off base, then every row's slot.
inline std::vector<int> verify_batch_key(const int* rows, int S, int hbase) {
    std::vector<int> k;
    k.reserve((size_t) S + 1);
    k.push_back(hbase);
    for (int t = 0; t < S; ++t) k.push_back(rows[t]);
    return k;
}

}  // namespace archi::runtime
