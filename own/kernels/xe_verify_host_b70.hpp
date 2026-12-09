// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_verify_host_b70.hpp - Phase 17 Track X2: the host-side pure logic of src/kernels/xe/{verify_kernels,
// fused_gr}.cpp: the env switches and their spellings, the verify scratch element counts, the fused GR override state and
// the profile-time arithmetic.  Standard library only (no SYCL, no strata/ headers).
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "kernels/xe_host_meta_b70.hpp"

namespace own::xe_verify_host {

using own::xe_host_meta::env_int_or;
using own::xe_host_meta::env_nonzero;

// ---- verify_kernels.cpp ---------------------------------------------------------------------------------------------
// ARCHI_DBG_GDN=1 (exactly a leading '1'): the n_keep bounds check kernel runs first
inline bool gdn_dbg_env() {
    const char* e = archi::env::get("ARCHI_DBG_GDN");
    return e && e[0] == '1';
}
// ARCHI_GDN_COMMIT_SPLIT=0: the commit runs the window's form (unset = on)
inline bool gdn_commit_split_env() {
    const char* v = archi::env::get("ARCHI_GDN_COMMIT_SPLIT");
    return v == nullptr || std::strtol(v, nullptr, 10) != 0;
}
// gdn_commit_layers batches only the state-only per-layer commit: COMMIT_SPLIT=0 or DBG_GDN keep the per-layer loop
inline bool gdn_commit_per_layer_env() {
    const char* cs = archi::env::get("ARCHI_GDN_COMMIT_SPLIT");
    return (cs != nullptr && std::strtol(cs, nullptr, 10) == 0) || gdn_dbg_env();
}
// ARCHI_FETCH_GROUPS > 0 pins the fetch grid; else 0 (the device default applies)
inline int fetch_groups_fixed_env() {
    const char* v = archi::env::get("ARCHI_FETCH_GROUPS");
    const long f = v == nullptr ? 0 : std::strtol(v, nullptr, 10);
    return f > 0 ? (int) f : 0;
}
inline int fetch_groups_default(unsigned max_compute_units) { return std::max(16, 2 * (int) max_compute_units); }

// row_top_prob's split over work-groups: the scratch holds 32 partial sums and one completion counter a row
constexpr std::size_t kTopPartPerRow = 32;
inline std::size_t top_scratch_part_elems(std::size_t rows) { return rows * kTopPartPerRow; }
inline std::size_t top_scratch_count_elems(std::size_t rows) { return rows; }
// ARCHI_TOP_PROB_SPLIT=0: one work-group a row (unset = on)
inline bool top_prob_split_env() {
    const char* v = archi::env::get("ARCHI_TOP_PROB_SPLIT");
    return v == nullptr || std::strtol(v, nullptr, 10) != 0;
}
// the split is for the main model's head (248,320 tokens), not for a draft head's subset (40,525)
constexpr int kTopSplitMinVocab = 65536;
inline bool top_prob_split_applies(bool split, int n_rows, int n_vocab, int max_rows) {
    return split && n_rows <= max_rows && n_vocab >= kTopSplitMinVocab;
}

// ---- fused_gr.cpp ---------------------------------------------------------------------------------------------------
// ARCHI_GR_UP_OWN / ARCHI_HC_DOWN_OWN: env_int_or(name, 1) (unset or empty = 1, "0" = off); the cpp keeps the test-hook override
// ARCHI_M52_OWN=0 or ARCHI_DEQUANT_DENSE_OWN=0 turns the own/ dense Q8_0 -> BF16 dequantizer off
inline bool dequant_dense_own_env() {
    const char* m = archi::env::get("ARCHI_M52_OWN");
    const char* e = archi::env::get("ARCHI_DEQUANT_DENSE_OWN");
    return !(m != nullptr && m[0] == '0') && !(e != nullptr && e[0] == '0');
}
inline bool fused_gr_geometry_ok(int64_t n_embd, int64_t hc, int64_t hc_lr, int64_t N, int64_t HC, int64_t LR) {
    return n_embd == N && hc == HC && hc_lr == LR;
}

// profile timings: event command_start / command_end in ns -> us
struct GrProfUs {
    double down_us, fold_us, up_us, span_us;
};
inline GrProfUs gr_prof_us(double d0, double d1, double u0, double u1, bool has_fold, double f0, double f1) {
    GrProfUs t{};
    t.down_us = (d1 - d0) / 1000.0;
    t.up_us = (u1 - u0) / 1000.0;
    t.fold_us = has_fold ? (f1 - f0) / 1000.0 : 0.0;
    t.span_us = (u1 - d0) / 1000.0;
    return t;
}

}  // namespace own::xe_verify_host
