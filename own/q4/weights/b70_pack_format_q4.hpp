// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/weights/b70_pack_format_q4.hpp - Wave 3b (Package B1): the pack format (B70W) for the Q4 geometry.
//
// Based on own/weights/b70_pack_format.hpp (NOT modified).  That file's only geometry references are comments (n_embd
// 2560, n_ff 640, 512 experts); the format itself (header, entries, plane sizes, tiles) is geometry-free.  So this header
// re-uses it and states the Q4 values the pack's header must carry: n_embd 2048, n_ff 512, 256 experts, 40 MoE layers, and the
// canonical Q2_0 expert blob of 884,736 B.
#pragma once

#include <cstdint>

#include "../../weights/b70_pack_format.hpp"

namespace archi_own::q4_pack {

inline constexpr uint32_t kN_EMBD = 2048;             // hidden dim (was 2560)
inline constexpr uint32_t kN_FF = 512;                // FFN intermediate dim (was 640)
inline constexpr uint32_t kN_EXPERT = 256;            // experts per layer (was 512)
inline constexpr uint32_t kN_LAYERS = 40;             // MoE layers in the body (blk.40 is the MTP layer)
inline constexpr uint64_t kCanonBlobBytes = 3ull * ((uint64_t) kN_EMBD * kN_FF * 18 / 64);   // canonical Q2_0 expert: 884,736

static_assert(kCanonBlobBytes == 884736, "Q4 canonical expert blob");

/// True when a pack header describes the Q4 geometry.  (The b70 header's n_layers is "MoE layers in the source model".)
inline bool header_is_q4(const archi_own::B70wHeader& h) {
    return h.n_embd == kN_EMBD && h.n_ff == kN_FF && h.n_expert == kN_EXPERT && h.n_layers == kN_LAYERS;
}

}  // namespace archi_own::q4_pack
