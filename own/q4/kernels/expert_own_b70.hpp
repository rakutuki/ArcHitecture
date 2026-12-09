// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/expert_own_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/expert_own_b70.hpp - ArcHitecture X1 (from src/kernels/xe/expert_own.cpp, P15-1): the engine-independent glue
// between a routed-expert layout and own/'s expert kernels (expert_q81.hpp, expert_down_b70.hpp, prefill_dequant.hpp).
// Header only; the layout type is a template parameter (any struct with gu_type, d_type, up_type, n_embd, n_ff, gu_row,
// d_row, up_off, down_off, had_block), so no engine header is needed.
//   ARCHI_EXPERT_OWN       unset or empty = 1 (own/ where it has the format); "0" = off
//   ARCHI_EXPERT_OWN_DOWN  unset or empty = 1 (B70 down kernel); "0" = the engine's down launch
//   ARCHI_EXPERT_OWN_DOWN_VAR  the down kernel's variant (read at each call; unset or invalid = 0)
//   ARCHI_PF_DQ_OWN_VAR    the prefill dequantizer's variant (read once; out of range -> 0)
#pragma once

#include "../../kernels/expert_down_b70.hpp"
#include "../../runtime/env_b70.hpp"
#include "../../kernels/expert_q81.hpp"
#include "prefill_dequant.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace own::expert_glue {

/// the mode in `name`: unset or empty = 1, else its integer value
inline int env_mode_default1(const char* name) {
    const char* v = archi::env::get(name);
    return v != nullptr && v[0] != 0 ? (int) std::strtol(v, nullptr, 10) : 1;
}

/// own/'s shape of an expert blob; false for Hadamard-folded or mixed gate/up layouts
template <class Layout>
bool shape_of(const Layout& L, archi_own::ExpertShape& s) {
    if (L.had_block > 0 || (L.up_type >= 0 && L.up_type != L.gu_type)) return false;
    s.n_embd = (int) L.n_embd;
    s.n_ff = (int) L.n_ff;
    s.gu_row = L.gu_row;
    s.up_off = L.up_off;
    s.down_off = L.down_off;
    s.down_row = L.d_row;
    return true;
}

/// bit 1: own/ takes the gate/up half, bit 2: the down half
template <class Layout>
int own_parts(const Layout& L) {
    archi_own::ExpertShape s;
    if (!shape_of(L, s)) return 0;
    return (archi_own::expert_gate_up_has(L.gu_type, s) ? 1 : 0) | (archi_own::expert_down_b70_has(L.d_type, s) ? 2 : 0);
}

/// the B70 down kernel's variant: v >= 0 as given, v == -1 the override `ovr` (>= 0) else ARCHI_EXPERT_OWN_DOWN_VAR
inline int down_variant(int v, int ovr) {
    if (v < 0) v = ovr;
    if (v < 0) {
        const char* e = archi::env::get("ARCHI_EXPERT_OWN_DOWN_VAR");
        v = e != nullptr && e[0] != 0 ? std::atoi(e) : 0;
    }
    return v >= 0 && v < archi_own::exd_b70::kVariants ? v : 0;
}

/// ARCHI_PF_DQ_OWN_VAR, read once
inline int pf_variant() {
    static const int v = [] {
        const char* s = archi::env::get("ARCHI_PF_DQ_OWN_VAR");
        const int k = s ? std::atoi(s) : 0;
        return (k >= 0 && k < own::pf::kVariants) ? k : 0;
    }();
    return v;
}

/// mode 8's fused gate/up + SwiGLU + q8_1; false: not handled.  `dots_mode` 2: also write the dots (a test).
template <class Layout>
bool gate_up(sycl::queue& q, const Layout& L, size_t cap_groups, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
             const std::int32_t* n_groups, const std::int32_t* ent_tok, const void* x_q81, void* h_q81, sycl::event& ev,
             float* gate_dbg, float* up_dbg, int dots_mode, float swiglu_limit) {
    archi_own::ExpertShape s;
    if (!shape_of(L, s) || !archi_own::expert_gate_up_has(L.gu_type, s)) return false;
    archi_own::ExpertGroups g{grp_ptr, grp_start, n_groups, cap_groups};
    archi_own::ExpertDots dots;
    if (dots_mode == 2) { dots.gate = gate_dbg; dots.up = up_dbg; }
    ev = archi_own::expert_gate_up(q, L.gu_type, g, s, ent_tok, x_q81, h_q81, swiglu_limit, dots);
    return true;
}

/// the mode-8 down launch; false: not handled
template <class Layout>
bool down(sycl::queue& q, const Layout& L, size_t cap_groups, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
          const std::int32_t* n_groups, const std::int32_t* ent_dst, const void* h_q81, float* out, sycl::event& ev, int variant) {
    archi_own::ExpertShape s;
    if (!shape_of(L, s) || !archi_own::expert_down_b70_has(L.d_type, s)) return false;
    archi_own::ExpertGroups g{grp_ptr, grp_start, n_groups, cap_groups};
    ev = archi_own::expert_down_b70(q, L.d_type, g, s, ent_dst, h_q81, out, variant);
    return true;
}

/// iq_dequant_expert_f16 by own/kernels/prefill_dequant.hpp; false = nothing launched (the pair or the dimensions are not ones it takes).
/// The queue is looked up (get_q) only once the checks pass.
template <class GetQueueFn>
inline bool dequant_expert_f16_lazy(GetQueueFn&& get_q, int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd,
                                    uint16_t* gu_dst, int dt, const void* down, uint16_t* d_dst, int variant) {
    if (!own::pf::supported(t, dt) || (n_embd % 256) != 0 || (n_ff % 64) != 0) return false;
    own::pf::dequant_expert_f16(get_q(), t, gate, up, n_ff, n_embd, (sycl::half*) gu_dst, dt, down, (sycl::half*) d_dst,
                                variant >= 0 && variant < own::pf::kVariants ? variant : pf_variant());
    return true;
}

/// the grouped form over n experts' blobs; false = nothing launched.
template <class GetQueueFn>
inline bool dequant_experts_f16_group_lazy(GetQueueFn&& get_q, int gu_type, int d_type, int n, const void* const* blobs,
                                           int64_t up_off, int64_t down_off, int64_t n_ff, int64_t n_embd, uint16_t* gu_dst,
                                           uint16_t* d_dst, int variant) {
    if (!own::pf::supported(gu_type, d_type) || (n_embd % 256) != 0 || (n_ff % 64) != 0 || n < 1 ||
        n > own::pf::detail::kMaxGroupExperts || variant < 0 || variant > 1)
        return false;
    own::pf::dequant_experts_f16_group(get_q(), gu_type, d_type, n, blobs, up_off, down_off, n_ff, n_embd, (sycl::half*) gu_dst,
                                       (sycl::half*) d_dst, variant);
    return true;
}

/// device time of the timed gate/up and down launches (us); span = gate/up start to down end
struct ProfEv { sycl::event gu, down; };
struct ProfTimes { double gu_us = 0, down_us = 0, span_us = 0; };
inline ProfTimes prof_times(const ProfEv& e) {
    namespace ep = sycl::info::event_profiling;
    const double g0 = (double) e.gu.get_profiling_info<ep::command_start>();
    const double g1 = (double) e.gu.get_profiling_info<ep::command_end>();
    const double d0 = (double) e.down.get_profiling_info<ep::command_start>();
    const double d1 = (double) e.down.get_profiling_info<ep::command_end>();
    return {(g1 - g0) / 1e3, (d1 - d0) / 1e3, (d1 - g0) / 1e3};
}

}  // namespace own::expert_glue
