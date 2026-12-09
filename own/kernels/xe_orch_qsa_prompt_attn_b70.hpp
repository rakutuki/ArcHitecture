// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_qsa_prompt_attn_b70.hpp - ArcHitecture Phase 18 Batch 2E: the checks and the choice of format of the QSA prompt attention
// on Xe's matrix engines (src/kernels/xe/qsa_prompt_attn.cpp used to hold them): the INT8 24/2 x 256 fast path (ARCHI_QSA_PF_ATTN_OWN) or
// the generic F16 / INT8 / Q4_0 kernel.  The engine's pool struct is a template parameter, read field by field.  Pure MIT, header only.
#pragma once

#include "xe_device_helpers_b70.hpp"   // first: the device-target macros the kernel headers below need
#include "qsa_prompt_attn_b70.hpp"       // the INT8 24/2 x 256 kernel
#include "qsa_prompt_attn_gen_b70.hpp"   // the generic F16 / INT8 / Q4_0 kernel
#include "xe_shim_helpers_b70.hpp"
#include "runtime/env_b70.hpp"
#include "xe_shim_tail_m20_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace own::xe_orch::qsa_prompt_attn {

constexpr int HD = 256;   // head_dim
constexpr int G = 12;     // query heads per KV head
// the KV formats of the generic kernel: K and V alike
constexpr int kFmtF16 = ::own::qsa_pf_gen::kFmtF16, kFmtI8 = ::own::qsa_pf_gen::kFmtI8, kFmtQ4 = ::own::qsa_pf_gen::kFmtQ4;

/// ARCHI_QSA_PF_ATTN_OWN (unset or empty = 1: own/'s INT8 kernel; "0" = the generic one), read at each call.
inline int pf_attn_own_mode() {
    const char* v = archi::env::get("ARCHI_QSA_PF_ATTN_OWN");
    return v != nullptr && v[0] != 0 ? std::atoi(v) : 1;
}
/// ARCHI_QSA_PF_ATTN_OWN_VAR (0..kVariants-1, else 0), read at each call.
inline int pf_attn_own_var() {
    const char* e = archi::env::get("ARCHI_QSA_PF_ATTN_OWN_VAR");
    const int v = e != nullptr && e[0] != 0 ? std::atoi(e) : 0;
    return v >= 0 && v < ::own::qsa_pf::kVariants ? v : 0;
}

namespace detail {
template <class Pools>
inline sycl::event launch(sycl::queue& q, int fmt, const float* qv, const Pools& p, const int32_t* ids, const int32_t* steps, int64_t cap,
                          int64_t n_kv, int64_t page_size, float* attn, int64_t n_q) {
    const ::own::qsa_pf_gen::Pools op{p.k_pool, p.v_pool, p.k_q, p.v_q, p.k_scale, p.v_scale, p.k_q4, p.v_q4, p.page_table};
    return ::own::qsa_pf_gen::launch_prompt_attn_gen_b70(q, fmt, qv, op, ids, steps, cap, n_kv, page_size, attn, n_q);
}
}  // namespace detail

/// Runs the prompt attention of n_q queries; false (nothing run) where the matrix engines, the work-group's local memory (26 KiB, 34 KiB with
/// Q4_0 K and V) or the pools do not allow it, and the caller keeps the FP32 kernel.  `xmx_f16()`: whether the device has FP16 matrix engines.
template <class Pools, class XmxF16>
inline bool run(sycl::queue& queue, void* stream, XmxF16&& xmx_f16, const float* q, const Pools& pools, const int32_t* ids,
                const int32_t* steps, int64_t cap, int64_t head_dim, int64_t n_head, int64_t n_head_kv, int64_t page_size, float* attn,
                int64_t n_q) {
    const size_t slm = queue.get_device().get_info<sycl::info::device::local_mem_size>();
    if (head_dim != HD || n_head != (int64_t) G * n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table) return false;
    if (!xmx_f16()) return false;
    // ARCHI_PROMPT_ATTN_Q4=0: Q4_0 K or V (--kv q4_0, --kv k8v4) to the FP32 kernel, as before upstream 778e1f6 (A/B)
    static const bool q4_on = [] {
        const char* v = archi::env::get("ARCHI_PROMPT_ATTN_Q4");
        return v == nullptr || v[0] != '0';
    }();
    const int64_t nkv = n_head_kv, ps = page_size;
    sycl::event e;
    if (pools.k_q4 != nullptr) {   // --kv q4_0
        if (!q4_on || !pools.v_q4 || slm < ::own::qsa_pf_gen::local_bytes_gen_b70(kFmtQ4)) return false;
        e = detail::launch(queue, kFmtQ4, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
    } else if (pools.k_q != nullptr) {
        // --kv k8v4 (INT8 K, Q4_0 V) stays on the FP32 kernel: this one ran it at 0.84x (B70, 32K cells, 2,048 queries; Q4_0 V doubles the p' planes of each chunk)
        if (pools.v_q4 != nullptr) return false;
        if (pf_attn_own_mode() != 0) {
            const ::own::qsa_pf::Int8Pools op{pools.k_q, pools.v_q, pools.k_scale, pools.v_scale, pools.page_table};
            const int var = pf_attn_own_var();
            if (::own::qsa_pf::qsa_prompt_attn_b70_has(head_dim, n_head, n_head_kv, op) &&
                slm >= ::own::qsa_pf::qsa_prompt_attn_b70_local_bytes(var)) {
                e = ::own::qsa_pf::qsa_prompt_attn_b70(queue, q, op, ids, steps, cap, nkv, ps, attn, n_q, var);
                ::own::xe_shim::finish_if_sync(stream, e);
                return true;
            }
        }
        if (!pools.v_q || !pools.k_scale || !pools.v_scale || slm < ::own::qsa_pf_gen::local_bytes_gen_b70(kFmtI8)) return false;
        e = detail::launch(queue, kFmtI8, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
    } else {
        if (!pools.k_pool || !pools.v_pool || slm < ::own::qsa_pf_gen::local_bytes_gen_b70(kFmtF16)) return false;
        e = detail::launch(queue, kFmtF16, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
    }
    ::own::xe_shim::finish_if_sync(stream, e);
    return true;
}

/// Stream-aware form (Phase 20): true (nothing to run) for n_q <= 0.
template <class RT, class Pools, class XmxF16>
inline bool run_on(void* stream, XmxF16&& xmx_f16, const float* q, const Pools& pools, const int32_t* ids, const int32_t* steps,
                   int64_t cap, int64_t head_dim, int64_t n_head, int64_t n_head_kv, int64_t page_size, float* attn, int64_t n_q) {
    if (n_q <= 0) return true;
    return run(RT::q(stream), stream, xmx_f16, q, pools, ids, steps, cap, head_dim, n_head, n_head_kv, page_size, attn, n_q);
}

}  // namespace own::xe_orch::qsa_prompt_attn
