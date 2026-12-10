// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/runtime/state_slot_key_q4.hpp - Wave 4a (Package A): the (layer, pass_slot) key for per-layer recurrent state.
//
// A light, header-only, constexpr abstraction so that a later looped pass (Wave 4c: Open-Channel v4 commit_p1 / isolated) can
// add a `pass_slot` axis to the GDN recurrent state and the QSA KV roll-back without touching every call site.  In Wave 4a
// n_pass_slots = 1 and pass_slot = 0 always: the offsets reduce to the plain per-layer ordinals, no extra VRAM, no run cost.
#pragma once

#include <cstdint>

namespace archi_own::state_slot_q4 {

struct StateSlotKey {
    int32_t layer = 0;
    int32_t pass_slot = 0;
    constexpr bool operator==(const StateSlotKey&) const = default;
};

/// Layer layout of the body: every `qsa_interval`-th layer ((layer + 1) % qsa_interval == 0) is QSA, the others are GDN.
struct LayerSlotLayout {
    int32_t n_layers = 40;
    int32_t qsa_interval = 4;
    int32_t n_pass_slots = 1;

    constexpr bool is_single_pass() const noexcept { return n_pass_slots <= 1; }

    constexpr bool is_qsa_layer(int32_t layer) const noexcept {
        return qsa_interval > 0 && layer >= 0 && layer < n_layers && (layer + 1) % qsa_interval == 0;
    }
    constexpr int32_t qsa_layers_per_pass() const noexcept { return qsa_interval > 0 ? n_layers / qsa_interval : 0; }
    constexpr int32_t gdn_layers_per_pass() const noexcept { return n_layers - qsa_layers_per_pass(); }
    constexpr int32_t total_gdn_slots() const noexcept { return gdn_layers_per_pass() * n_pass_slots; }
    constexpr int32_t total_qsa_slots() const noexcept { return qsa_layers_per_pass() * n_pass_slots; }

    /// Index of a GDN layer among the GDN layers of one pass; -1 for a QSA layer or an out-of-range layer.
    constexpr int32_t gdn_ordinal_in_pass(int32_t layer) const noexcept {
        if (layer < 0 || layer >= n_layers || is_qsa_layer(layer)) return -1;
        return qsa_interval > 0 ? layer - layer / qsa_interval : layer;
    }
    /// Index of a QSA layer among the QSA layers of one pass; -1 for a GDN layer or an out-of-range layer.
    constexpr int32_t qsa_ordinal_in_pass(int32_t layer) const noexcept {
        return is_qsa_layer(layer) ? (layer + 1) / qsa_interval - 1 : -1;
    }

    constexpr bool pass_ok(int32_t pass_slot) const noexcept { return pass_slot >= 0 && pass_slot < n_pass_slots; }

    constexpr int32_t gdn_slot_index(StateSlotKey k) const noexcept {
        const int32_t o = gdn_ordinal_in_pass(k.layer);
        return (o < 0 || !pass_ok(k.pass_slot)) ? -1 : k.pass_slot * gdn_layers_per_pass() + o;
    }
    constexpr int32_t qsa_slot_index(StateSlotKey k) const noexcept {
        const int32_t o = qsa_ordinal_in_pass(k.layer);
        return (o < 0 || !pass_ok(k.pass_slot)) ? -1 : k.pass_slot * qsa_layers_per_pass() + o;
    }

    /// Offset (in floats) of a GDN layer's recurrent state; 0 for an invalid key.
    constexpr uint64_t gdn_state_offset_floats(StateSlotKey k, uint64_t floats_per_layer) const noexcept {
        const int32_t i = gdn_slot_index(k);
        return i < 0 ? 0 : (uint64_t) i * floats_per_layer;
    }
    /// Offset (in elements) of a GDN layer's verify snapshot; 0 for an invalid key.
    constexpr uint64_t verify_gdn_snap_offset(StateSlotKey k, uint64_t elems_per_layer) const noexcept {
        const int32_t i = gdn_slot_index(k);
        return i < 0 ? 0 : (uint64_t) i * elems_per_layer;
    }
    /// Offset (in elements) of a QSA layer's verify snapshot; 0 for an invalid key.
    constexpr uint64_t verify_qsa_snap_offset(StateSlotKey k, uint64_t elems_per_layer) const noexcept {
        const int32_t i = qsa_slot_index(k);
        return i < 0 ? 0 : (uint64_t) i * elems_per_layer;
    }

    static constexpr LayerSlotLayout q4_default(int32_t n_layers = 40, int32_t n_pass_slots = 1) noexcept {
        return LayerSlotLayout{n_layers, 4, n_pass_slots < 1 ? 1 : n_pass_slots};
    }
};

// Wave 4a invariants of the default layout: 30 GDN + 10 QSA layers, one pass, slot index == ordinal.
static_assert(LayerSlotLayout::q4_default().gdn_layers_per_pass() == 30 && LayerSlotLayout::q4_default().qsa_layers_per_pass() == 10);
static_assert(LayerSlotLayout::q4_default().is_single_pass());
static_assert(LayerSlotLayout::q4_default().gdn_ordinal_in_pass(4) == 3 && LayerSlotLayout::q4_default().gdn_ordinal_in_pass(3) == -1);
static_assert(LayerSlotLayout::q4_default().qsa_ordinal_in_pass(39) == 9 && LayerSlotLayout::q4_default().qsa_ordinal_in_pass(38) == -1);
static_assert(LayerSlotLayout::q4_default(40, 2).gdn_slot_index({4, 1}) == 33);
static_assert(LayerSlotLayout::q4_default().gdn_slot_index({4, 1}) == -1);

}  // namespace archi_own::state_slot_q4
