// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/prefill_shim_m20_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/runtime/prefill_shim_m20_b70.hpp - ArcHitecture Phase 20 (Track 1 Batch 1C): the host-side guards and branch
// choices of the prefill ABI shims (src/prefill/moe_mmq.cpp, kernels.cpp, hcw_write.hpp), as pure templates over the
// callers' launch lambdas.  Host-only: no kernel, no SYCL, no strata/ - the SPIR-V of the launches is untouched.
#pragma once

#include <utility>

namespace archi_own::prefill_shim_m20_b70 {

/// Launch only for a positive extent (quantize rows, swiglu rows, iota n).
template <class F>
inline void if_positive(long long n, F&& launch) {
    if (n > 0) launch();
}
/// quantize_scatter: the gather-quantize path when enabled (it guards its own rows), else the scatter launch for tokens > 0.
template <class Gather, class Scatter>
inline void quantize_dispatch(bool gather, long long tokens, Gather&& via_gather, Scatter&& via_scatter) {
    if (gather) via_gather();
    else if (tokens > 0) via_scatter();
}
/// Context::run: launch the grouped product only when the plan says so.
template <class Plan, class F>
inline void run_plan(const Plan& plan, F&& launch) {
    if (plan.should_run) launch();
}
/// gather_native_group: false without launching when the group bounds are invalid.
template <class F>
inline bool launch_if_valid(bool valid, F&& launch) {
    if (!valid) return false;
    return launch();
}
/// route: the own router handles 256 experts (top-8) only.
inline bool route_native(long long n_expert) { return n_expert == 256; }
template <class Native, class Fallback>
inline void route_dispatch(long long n_expert, Native&& native, Fallback&& fallback) {
    if (route_native(n_expert)) native();
    else fallback();
}
/// hcw_write: the write step norms (gr_write_norm_rs) or not (gr_write).
template <class Norm, class Plain>
inline void hcw_step(bool nm, Norm&& norm, Plain&& plain) {
    if (nm) norm();
    else plain();
}
/// hcw_write: call the injection hook if one is installed.
template <class Hook, class... A>
inline void hcw_inject(const Hook& hook, A&&... a) {
    if (hook) hook(std::forward<A>(a)...);
}

}  // namespace archi_own::prefill_shim_m20_b70
