// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/memory/expert_source_m18_b70.hpp - ArcHitecture Phase 18 Wave 2 (Track H1): the expert-layout accessors that
// src/core/expert_source.cpp repeated in SingleOps / MultiOps / HitOps / PlanEnv (zero strata/, zero SYCL).
#pragma once

#include <cstddef>
#include <cstdint>

namespace archi_own::expert_source_m18_b70 {

// Src::layout() -> the live expert layout (native, fmt[], blob_bytes(layer)); Src::kH -> the hidden width.
template <class Src>
struct LayoutOpsT {
    int64_t H() const { return (int64_t) Src::kH; }
    bool native() const { return Src::layout().native; }
    uint64_t blob_bytes(int64_t layer) const { return Src::layout().blob_bytes(layer); }
    const auto& fmt_of(int64_t layer) const { return Src::layout().fmt[(size_t) layer]; }
    int64_t width(int64_t layer) const {
        const auto& lay = Src::layout();
        return lay.native ? (int64_t) lay.fmt[(size_t) layer].n_embd : (int64_t) Src::kH;
    }
};

}  // namespace archi_own::expert_source_m18_b70
