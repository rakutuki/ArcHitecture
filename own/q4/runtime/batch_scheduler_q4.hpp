// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/runtime/batch_scheduler_q4.hpp - Wave 3c (Track A): the Q4 dynamic multi-draft batch scheduler.  Pure C++20,
// header only, no engine / SYCL / OS include (CPU-testable).  own/runtime/batch_scheduler_b70.hpp stays untouched; this is
// its Q4 sibling: a --batch-mtp window gives each active slot `1 + k` rows (its token and k proposals), with k chosen
// from the number of active slots so that the window never holds more than `verify_max_t` rows.
//
//   active slots   drafts k   rows a slot   rows in the window (verify_max_t = 8)
//   1              up to 4    up to 5       up to 5
//   2              up to 3    up to 4       up to 8
//   3, 4, ...      1          2             6, 8 (more slots than fit rotate)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "runtime/env_b70.hpp"

namespace archi_own::batch_sched_q4 {

/// Multi-draft windows are on unless ARCHI_Q4_BATCH_MULTI_DRAFT=0 (then every slot offers one proposal, as before).
inline bool multi_draft_enabled() {
    const char* v = archi::env::get("ARCHI_Q4_BATCH_MULTI_DRAFT");
    return !(v != nullptr && std::strcmp(v, "0") == 0);
}

/// Drafts a slot may offer in its next window, from the number of active slots.
inline int plan_slot_draft_budget(int active_slots, int max_spec, int verify_max_t, bool allow_multi) {
    if (!allow_multi || active_slots <= 0 || max_spec < 2) return 1;
    const int max_k = std::max(1, std::min(max_spec - 1, verify_max_t - 1));
    if (active_slots == 1) return std::min(max_k, 4);
    if (active_slots == 2) return std::min(max_k, std::max(1, (verify_max_t / 2) - 1));
    return 1;
}

struct MultiRowSelect {
    int S = 0;        ///< rows in the window
    int A = 0;        ///< slots in it
    bool ok = true;   ///< false: --batch-mtp and a live slot has no draft
};

/// Chooses the slots and rows of one batch window.  `Slot` has active, x, p, draft_ready, draft_count and draft[].
/// rows / tok / pos hold `verify_max_t` entries; first / span / active hold one per slot of the window.  The slots rotate
/// (`next_slot` is the round-robin cursor) only when more are active than a window can hold.
template <class Slot>
MultiRowSelect select_rows_q4(const std::vector<Slot>& bs, bool batch_mtp, int max_spec, int verify_max_t, bool allow_multi,
                              size_t& next_slot, int* rows, int32_t* tok, int64_t* pos, int* first, int* span, int* active) {
    MultiRowSelect r;
    const size_t n = bs.size();
    if (n == 0) return r;
    int n_active = 0;
    for (const Slot& s : bs) n_active += s.active ? 1 : 0;
    if (n_active == 0) return r;
    const int per = batch_mtp ? 2 : 1;
    const bool rotate = n_active * per > verify_max_t;
    const size_t start = rotate ? next_slot % n : 0;
    const int k_budget = batch_mtp ? plan_slot_draft_budget(n_active, max_spec, verify_max_t, allow_multi) : 0;
    for (size_t off = 0; off < n && r.S + per <= verify_max_t; ++off) {
        const int b = (int) ((start + off) % n);
        const Slot& sl = bs[(size_t) b];
        if (!sl.active) continue;
        const int a = r.A;
        first[a] = r.S;
        active[a] = b;
        rows[r.S] = b;
        tok[r.S] = sl.x;
        pos[r.S] = sl.p;
        ++r.S;
        int k_use = 0;
        if (batch_mtp) {
            if (!sl.draft_ready) {
                if (sl.draft_count == 0) {
                    // Wave 5a (P0-3): explicit per-slot non-MTP degradation (draft_count == 0 && !draft_ready).
                    // Continue this slot as a 1-row plain decode without killing or blocking peer slots.
                    k_use = 0;
                } else {
                    r.ok = false;
                    return r;
                }
            } else {
                k_use = std::min(std::max(1, (int) sl.draft_count), k_budget);
                k_use = std::min(k_use, verify_max_t - r.S);   // S already counts the slot's row 0
                for (int j = 0; j < k_use; ++j) {
                    rows[r.S] = b;
                    tok[r.S] = sl.draft[(size_t) j];
                    pos[r.S] = sl.p + 1 + j;
                    ++r.S;
                }
            }
        }
        span[a] = 1 + k_use;
        ++r.A;
    }
    if (rotate && r.A > 0) next_slot = ((size_t) active[r.A - 1] + 1) % n;
    return r;
}

/// How many of a slot's `span` rows a window keeps (1..span): row j's pick `outb[first + j]` is kept as the next token
/// while it equals the proposal `tok[first + j + 1]` fed to row j + 1.  Row 0 is always kept.  The chain stops at a stop
/// request, an end-of-sequence pick, the `max_new` budget and the context window (so the tokens that follow need no room
/// the slot does not have).
inline int decide_keep_multi(bool batch_mtp, const int32_t* outb, const int32_t* tok, int first, int span,
                             const std::vector<int64_t>& eos_ids, bool stop, int64_t produced, int64_t max_new, int64_t p,
                             int64_t max_context) {
    int keep = 1;
    if (!batch_mtp || span <= 1) return keep;
    for (int j = 0; j + 1 < span; ++j) {
        const int32_t y = outb[first + j];
        if (stop) break;
        if (std::find(eos_ids.begin(), eos_ids.end(), (int64_t) y) != eos_ids.end()) break;
        if (produced + keep >= max_new) break;
        if (p + keep >= max_context) break;
        if (y == tok[first + j + 1]) ++keep;
        else break;
    }
    return keep;
}

}  // namespace archi_own::batch_sched_q4
