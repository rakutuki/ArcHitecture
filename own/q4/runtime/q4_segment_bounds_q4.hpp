// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// own/q4/runtime/q4_segment_bounds_q4.hpp - Wave 5a: canonical layer segment boundaries for Qwen4-35B-A3B (L=40).
// Pure C++20, header only, no engine / SYCL / OS include.  Provides the Prelude / Core / Coda layout that Wave 5b's
// 4-subgraph Adaptive Looped execution builds directly on without touching the mainline engine/core/session.cpp.
#pragma once

#include <cstdint>

namespace archi_own::q4_segments {

struct SegmentRange {
    int64_t lo = 0;  ///< inclusive layer index
    int64_t hi = 0;  ///< exclusive layer index
    constexpr int64_t count() const noexcept { return hi > lo ? hi - lo : 0; }
    constexpr bool contains(int64_t layer) const noexcept { return layer >= lo && layer < hi; }
};

struct Q4SegmentBounds {
    int64_t n_layers = 40;
    SegmentRange prelude{0, 12};   ///< L0..11 (L2 PLE executes once here)
    SegmentRange core{12, 28};     ///< L12..27 (12 GDN + 4 QSA, looped in Wave 5b)
    SegmentRange coda{28, 40};     ///< L28..39

    constexpr bool valid() const noexcept {
        return n_layers > 0 && prelude.lo == 0 && prelude.hi == core.lo && core.hi == coda.lo &&
               coda.hi == n_layers && prelude.count() > 0 && core.count() > 0 && coda.count() > 0;
    }
};

inline constexpr Q4SegmentBounds kDefaultQ4Segments{40, {0, 12}, {12, 28}, {28, 40}};
static_assert(kDefaultQ4Segments.valid());
static_assert(kDefaultQ4Segments.prelude.count() == 12);
static_assert(kDefaultQ4Segments.core.count() == 16);
static_assert(kDefaultQ4Segments.coda.count() == 12);

/// Returns true when [layer_lo, layer_hi) is a legal sub-range of [0, n_layers) (or full range when hi <= 0).
inline constexpr bool valid_layer_window(int64_t n_layers, int64_t layer_lo, int64_t layer_hi) noexcept {
    if (n_layers <= 0) return false;
    const int64_t lo = layer_lo < 0 ? 0 : layer_lo;
    const int64_t hi = (layer_hi <= 0 || layer_hi > n_layers) ? n_layers : layer_hi;
    return lo >= 0 && lo < hi && hi <= n_layers;
}

}  // namespace archi_own::q4_segments
