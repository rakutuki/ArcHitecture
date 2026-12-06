// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_qsa_select_b70.hpp - ArcHitecture Phase 18 Batch 2E: the checks and the choice of kernel of the QSA block scores for many
// queries and of the per-query top-k over cells (a radix threshold, ties to the lowest index, the cells written ascending), the
// orchestration src/kernels/xe/qsa_select.cpp used to hold.  Phase 14's winners (STRATA_M14_*) are inside own/kernels/qsa_select_b70.hpp
// and are untouched.  `xmx_f16()` (a callable) tells whether the device has FP16 matrix engines.  Pure MIT, header only.
#pragma once

#include "xe_device_helpers_b70.hpp"
#include "qsa_select_b70.hpp"        // own/ B70 block scores and top-k
#include "xe_scratch_calc_b70.hpp"   // host-side pure logic
#include "qsa_select_ext_b70.hpp"    // the reference top-k and the generic scorers
#include "xe_shim_helpers_b70.hpp"

#include <cstdint>
#include <cstdlib>

namespace own::xe_orch::qsa_select {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;

/// The indexer geometry (the QsaShapes fields these kernels read).
struct Geo {
    int64_t idx_dim = 0, idx_n_head = 0, idx_block = 0;
};

namespace detail {
using ::own::xe_scratch_calc::env_default_on;
// STRATA_QSA_SEL_OWN (unset or empty = 1: own/'s kernels) and STRATA_QSA_SEL_OWN_VAR (0..kVariants-1, else 0), read at each call.
inline bool sel_own_on() { return ::own::xe_scratch_calc::SelOverride{}.own_on(); }
inline int sel_own_var() { return ::own::xe_scratch_calc::SelOverride{}.own_var(::own::qsa_sel::kVariants); }
inline bool geometry_ok(const Geo& g) { return g.idx_dim == IDX_DIM && g.idx_n_head == IDX_HEADS && g.idx_block == R; }
inline sycl::event topk_ref_launch(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                   int32_t* ids) {
    return ::own::qsa_sel_ext::launch_topk_ref_b70(q, scores, steps, nq, max_blocks, cap, ids);
}
// Whether own/'s 1,024-item top-k takes its work-group on q's device (asked of the kernel, once a device).
inline bool topk_1024_fits(sycl::queue& q) {
    static ::own::xe_scratch_calc::DeviceFlagMemo<sycl::device> fits;
    const sycl::device dev = q.get_device();
    return fits.get(dev, [&] {
        if (::own::xe_dev::max_work_group(q) < (size_t) ::own::qsa_sel::kTopkWg1024) return false;
        try {
            const auto id = sycl::get_kernel_id<::own::qsa_sel::Topk1024Kernel>();
            const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev}, {id});
            return bundle.get_kernel(id).get_info<sycl::info::kernel_device_specific::work_group_size>(dev) >=
                   (size_t) ::own::qsa_sel::kTopkWg1024;
        } catch (const sycl::exception&) {
            return false;
        }
    });
}
}  // namespace detail

/// Block scores of nq <= 65535 queries; `active_blocks` > 0 narrows the launch to the batch's largest n_bid.
inline void scores(sycl::queue& q, void* stream, const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                   int64_t nq, int64_t max_blocks, const Geo& g, float* out, int64_t active_blocks, const uint16_t* pooled_bf16) {
    if (nq <= 0) return;
    if (!detail::geometry_ok(g) || nq > 65535) throw ::own::xe_shim::DeviceError("qsa_block_scores: unsupported indexer geometry");
    // a block past a query's n_bid returns at once: the launch need only reach the batch's largest n_bid
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    if (nq <= 16 && detail::sel_own_on()) {   // 16 lanes x 8 dimensions, the key read once for 4 queries
        static const bool m8_bf16 = detail::env_default_on("STRATA_M8_QSA_POOLED_BF16"),
                          m8_multi = detail::env_default_on("STRATA_M8_QSA_DEC_MULTI");
        sycl::event eo;
        if (m8_bf16 && pooled_bf16 != nullptr) {   // 8 blocks a sub-group over the BF16 mirror of the pooled keys
            eo = ::own::qsa_sel::launch_scores_dec_bf16_b70(q, pooled_bf16, dead, q_idx, steps, nq, max_blocks, reach, out);
        } else {
            int var = detail::sel_own_var();
            if (var == 0 && m8_multi) var = 2;   // 8 blocks a sub-group, q_idx and dead loaded once for the 8
            eo = ::own::qsa_sel::launch_scores_dec_b70(q, pooled, dead, q_idx, steps, nq, max_blocks, reach, out, var);
        }
        ::own::xe_shim::finish_if_sync(stream, eo);
        return;
    }
    // QSAROWS (upstream 5b6c9398, STRATA_QSA_ROWS=1 exactly, opt-in): the verify window's <= 4 queries scored in ONE launch, the same score bits
    static const bool rows_on = ::own::xe_scratch_calc::qsa_rows_env();
    if (rows_on && nq <= 4 && active_blocks <= 0) {
        ::own::xe_shim::finish_if_sync(stream, ::own::qsa_sel_ext::launch_scores_rows4_b70(q, pooled, dead, q_idx, steps, nq, max_blocks, out));
        return;
    }
    ::own::xe_shim::finish_if_sync(
        stream, ::own::qsa_sel_ext::launch_scores_generic_b70(q, pooled, dead, q_idx, steps, nq, max_blocks, reach, out));
}

/// Block scores over a captured graph's max_blocks grid (the early exit is on the device).
inline void scores_rows(sycl::queue& q, void* stream, const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                        int64_t nq, int64_t max_blocks, const Geo& g, float* out, const uint16_t* pooled_bf16) {
    if (nq <= 0) return;
    if (!detail::geometry_ok(g)) throw ::own::xe_shim::DeviceError("qsa_block_scores_rows: unsupported indexer geometry");
    if (nq <= 16 && detail::sel_own_on()) {
        static const bool m8_bf16 = detail::env_default_on("STRATA_M8_QSA_POOLED_BF16"),
                          m8_multi = detail::env_default_on("STRATA_M8_QSA_DEC_MULTI");
        sycl::event eo;
        if (m8_bf16 && pooled_bf16 != nullptr) {
            eo = ::own::qsa_sel::launch_scores_dec_bf16_b70(q, pooled_bf16, dead, q_idx, steps, nq, max_blocks, max_blocks, out);
        } else {
            int var = detail::sel_own_var();
            if (var == 0 && m8_multi) var = 2;
            eo = ::own::qsa_sel::launch_scores_dec_b70(q, pooled, dead, q_idx, steps, nq, max_blocks, max_blocks, out, var);
        }
        ::own::xe_shim::finish_if_sync(stream, eo);
        return;
    }
    ::own::xe_shim::finish_if_sync(
        stream, ::own::qsa_sel_ext::launch_scores_rows_generic_b70(q, pooled, dead, q_idx, steps, nq, max_blocks, out));
}

/// The prompt scorer (FP32 tiles or the FP16 XMX one, the tail block fused in); false where it does not run and the caller runs scores().
template <class XmxF16>
inline bool scores_tc(sycl::queue& q, void* stream, XmxF16&& xmx_f16, const float* pooled, const float* dead, const float* q_idx,
                      const int32_t* steps, int64_t nq, int64_t max_blocks, const Geo& g, float* out, int64_t active_blocks,
                      const uint16_t* pooled_bf16) {
    if (nq <= 0) return true;
    // STRATA_SELECT_SIMT=0: refused, and the caller runs scores
    static const bool simt = ::own::xe_scratch_calc::select_simt_env();
    if (!simt || !detail::geometry_ok(g)) return false;
    if (!detail::sel_own_on()) return false;
    static const bool m8_xmx = detail::env_default_on("STRATA_M8_QSA_PF_XMX");
    int var = detail::sel_own_var();
    if (var == 0 && m8_xmx) var = 2;                    // the FP16 XMX scorer
    if (var == 2 && !xmx_f16()) var = 0;                // no FP16 matrix engine: the FP32 tile scorer
    if (var == 2 && m8_xmx && pooled_bf16 != nullptr && detail::env_default_on("STRATA_M9_QSA_PF_BF16_KEY")) {   // keys from the BF16 mirror
        ::own::xe_shim::finish_if_sync(stream, ::own::qsa_sel::scores_prefill_xmx_bf16(q, pooled_bf16, dead, q_idx, steps, nq, max_blocks,
                                                                                     active_blocks, out));
        return true;
    }
    ::own::xe_shim::finish_if_sync(stream, ::own::qsa_sel::launch_scores_prefill_b70(q, pooled, dead, q_idx, steps, nq, max_blocks,
                                                                                     active_blocks, out, var));
    return true;
}

/// The reference radix top-k (any shape the geometry allows).  `min_cap`: the largest possible selection width.
inline void topk_ref(sycl::queue& q, void* stream, const float* scores_in, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                     int64_t idx_block, int64_t min_cap, int32_t* ids) {
    if (nq <= 0) return;
    if (idx_block != R || cap < min_cap) throw ::own::xe_shim::DeviceError("qsa_block_topk: unsupported geometry or cap");
    ::own::xe_shim::finish_if_sync(stream, detail::topk_ref_launch(q, scores_in, steps, nq, max_blocks, cap, ids));
}

/// The per-query top-k over cells: own/'s 512 / 1,024-item kernels where the shape and the device allow, else the reference.
inline void topk(sycl::queue& q, void* stream, const float* scores_in, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                 int64_t idx_block, int64_t min_cap, int32_t* ids) {
    // STRATA_TOPK_OLD=1: the kernel with one shared histogram; the same ids
    static const bool old = ::own::xe_scratch_calc::topk_old_env();
    if (nq <= 0) return;
    // the bin the threshold lies in kept in local memory; variant 1 needs a 512 work-group
    if (!old && detail::sel_own_on() && idx_block == R && cap >= min_cap &&
        ::own::xe_dev::max_work_group(q) >= (size_t) ::own::qsa_sel::kTopkWg0) {
        const int var = detail::sel_own_var() == 1 && ::own::xe_dev::max_work_group(q) >= (size_t) ::own::qsa_sel::kTopkWg1 ? 1 : 0;
        const bool allow_1024 = var == 0 && nq < 32 && detail::topk_1024_fits(q);
        ::own::xe_shim::finish_if_sync(stream, ::own::qsa_sel::launch_topk_b70(q, scores_in, steps, nq, max_blocks, cap, ids, var, allow_1024));
        return;
    }
    topk_ref(q, stream, scores_in, steps, nq, max_blocks, cap, idx_block, min_cap, ids);   // the ref checks the shape
}

}  // namespace own::xe_orch::qsa_select
