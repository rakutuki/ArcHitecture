// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/xe_orch_qsa_decode_attn_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/xe_orch_qsa_decode_attn_b70.hpp - ArcHitecture Phase 18 Batch 2E: the checks, the scratch sizing and the choice of kernel of the
// split-K QSA decode attention (fp16, INT8 and Q4_0 KV) and of the dense attention that reads every cell
// (src/kernels/xe/qsa_decode_attn.cpp used to hold them).  The head size HD and the query heads per KV head G are template parameters:
// (256, 12) is Qwen3.8's QSA, (256, 8) Ornith-1.5's and (128, 10) llm-jp-4.1's full attention.  The engine's pool struct is a template
// parameter, read field by field.  Pure MIT, header only.
#pragma once

#include "qsa_decode_attn_b70.hpp"       // the INT8 16/2 x 256 decode kernel (Q4)
#include "../../kernels/qsa_decode_attn_gen_b70.hpp"   // the generic chunk + merge kernels
#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "../../runtime/env_b70.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace own::xe_orch::qsa_decode_attn {

constexpr int CHUNK = 64;   // cells per work-group

/// The attention geometry (the QsaShapes fields these kernels read).
struct Geo {
    int64_t n_head = 0, n_head_kv = 0, head_dim = 0, page_size = 0;
};

/// ARCHI_QSA_DEC_ATTN_OWN (unset or empty = 1: own/q4's INT8 16/2 x 256 kernel with a selection; "0" = the generic one), read at each call.
inline int own_mode() {
    const char* v = archi::env::get("ARCHI_QSA_DEC_ATTN_OWN");
    return v != nullptr && v[0] != 0 ? std::atoi(v) : 1;
}
/// ARCHI_QSA_DEC_ATTN_OWN_VAR (0..kVariants-1, else 0), read at each call.
inline int own_var() {
    const char* e = archi::env::get("ARCHI_QSA_DEC_ATTN_OWN_VAR");
    const int v = e != nullptr && e[0] != 0 ? std::atoi(e) : 0;
    return v >= 0 && v < ::own::qsa_dec::kVariants ? v : 0;
}
inline bool merge_active_on() {
    static const bool on = [] { const char* e = archi::env::get("ARCHI_ATTN_MERGE_ACTIVE"); return e && e[0] == '1'; }();
    return on;
}

/// The floats of scratch one query's chunks need.
inline uint64_t scratch_floats(int64_t cap, const Geo& g) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) g.n_head * (uint64_t) (g.head_dim + 2) + 64;
}

/// The shapes this is built for: (head_dim, query heads per KV head).  A model with another shape needs its line in run().
inline bool shape_ok(const Geo& g) {
    if (g.n_head_kv <= 0 || g.n_head % g.n_head_kv) return false;
    const int64_t q = g.n_head / g.n_head_kv;
    return (g.head_dim == 256 && (q == 12 || q == 8)) || (g.head_dim == 128 && q == 10);
}
inline std::string shape_name(const Geo& g) {
    return std::to_string(g.n_head) + "/" + std::to_string(g.n_head_kv) + " heads of " + std::to_string(g.head_dim);
}

namespace detail {
/// 0 = fp16, 1 = INT8, 2 = Q4_0, 3 = INT8 K with Q4_0 V.
template <class Pools>
inline int kv_mode_of(const Pools& p) {
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

template <class Pools>
inline bool pools_ok(const Pools& p) {
    const int kv_mode = kv_mode_of(p);
    return kv_mode == 3 ? p.k_scale != nullptr
         : kv_mode == 2 ? p.v_q4 != nullptr
         : kv_mode == 1 ? (p.v_q && p.k_scale && p.v_scale) : (p.k_pool && p.v_pool);
}

template <int HD, int G, class Pools>
inline void run_shape(sycl::queue& queue, void* stream, const float* q, const Pools& pools, const int32_t* ids, const int32_t* steps,
                      int64_t cap, const Geo& g, float* scratch, float* attn, size_t n_q, long long stride) {
    const int kv_mode = kv_mode_of(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const float scale = 1.0f / std::sqrt((float) HD);
    const int nkv = (int) g.n_head_kv, ps = (int) g.page_size;
    if constexpr (HD == 256 && G == 8) {
        if (kv_mode == 1 && ids != nullptr && g.n_head_kv == 2 && pools.v_q && pools.k_scale && pools.v_scale && own_mode() != 0) {
            const ::own::qsa_dec::Int8Pools op{pools.k_q, pools.v_q, pools.k_scale, pools.v_scale, pools.page_table};
            const auto e = ::own::qsa_dec::launch_int8_256_8(queue, q, op, ids, steps, nkv, ps, scale, scratch, n_chunks, n_q,
                                                              (int) cap, stride, merge_active_on(), attn, own_var());
            ::own::xe_shim::finish_if_sync(stream, e);
            return;
        }
    }
    // the generic chunk + merge kernels
    const ::own::qsa_dec_gen::Pools op{pools.k_pool, pools.v_pool, pools.k_q, pools.v_q, pools.k_scale, pools.v_scale,
                                       pools.k_q4, pools.v_q4, pools.page_table};
    const sycl::event e = ::own::qsa_dec_gen::run_decode_attn_gen_b70(queue, HD, G, kv_mode, q, op, ids, steps, cap, g.n_head,
                                                                      g.n_head_kv, g.page_size, scratch, attn, n_q, stride,
                                                                      merge_active_on());
    ::own::xe_shim::finish_if_sync(stream, e);
}

template <class Pools>
inline void run(sycl::queue& queue, void* stream, const float* q, const Pools& pools, const int32_t* ids, const int32_t* steps,
                int64_t cap, const Geo& g, float* scratch, float* attn, size_t n_q, long long stride) {
    const int64_t grp = g.n_head / g.n_head_kv;
    if (g.head_dim == 256 && grp == 12) run_shape<256, 12>(queue, stream, q, pools, ids, steps, cap, g, scratch, attn, n_q, stride);
    else if (g.head_dim == 256 && grp == 8) run_shape<256, 8>(queue, stream, q, pools, ids, steps, cap, g, scratch, attn, n_q, stride);
    else run_shape<128, 10>(queue, stream, q, pools, ids, steps, cap, g, scratch, attn, n_q, stride);
}

[[noreturn]] inline void bad_geometry(const char* who, const Geo& g) {
    throw ::own::xe_shim::DeviceError(std::string(who) + ": unsupported geometry (" + shape_name(g) + ") or missing buffers");
}
}  // namespace detail

/// Decode attention of n_q queries over the selected cells `ids` (per query: [acc: n_chunks*n_head*HD][m][l], one stride).
template <class Pools>
inline void batch(sycl::queue& queue, void* stream, const float* q, const Pools& pools, const int32_t* ids, const int32_t* steps,
                  int64_t cap, const Geo& g, float* scratch, float* attn, int64_t n_q) {
    if (n_q <= 0) return;
    if (!shape_ok(g) || cap <= 0 || !scratch || !ids || !steps || !pools.page_table || n_q > 65535) detail::bad_geometry("qsa_decode_attn_batch", g);
    detail::run(queue, stream, q, pools, ids, steps, cap, g, scratch, attn, (size_t) n_q, (long long) scratch_floats(cap, g));
}

/// Decode attention of one query (`step`: its device-side step record).
template <class Pools>
inline void step(sycl::queue& queue, void* stream, const float* q, const Pools& pools, const int32_t* ids, const int32_t* step_rec,
                 int64_t cap, const Geo& g, float* scratch, float* attn) {
    if (!shape_ok(g) || cap <= 0 || !scratch || !ids || !step_rec || !pools.page_table) detail::bad_geometry("qsa_decode_attn", g);
    if (!detail::pools_ok(pools)) throw ::own::xe_shim::DeviceError("qsa_decode_attn: incomplete KV pools");
    detail::run(queue, stream, q, pools, ids, step_rec, cap, g, scratch, attn, 1, 0);
}

/// Dense attention (no selection: cell c of the cache for slot c) of n_q queries over max_cells cells.
template <class Pools>
inline void dense_batch(sycl::queue& queue, void* stream, const float* q, const Pools& pools, const int32_t* steps, int64_t max_cells,
                        const Geo& g, float* scratch, float* attn, int64_t n_q) {
    if (n_q <= 0) return;
    if (!shape_ok(g) || max_cells <= 0 || !scratch || !steps || !pools.page_table || n_q > 65535)
        detail::bad_geometry("qsa_dense_attn_batch", g);
    if (!detail::pools_ok(pools)) throw ::own::xe_shim::DeviceError("qsa_dense_attn_batch: incomplete KV pools");
    detail::run(queue, stream, q, pools, static_cast<const int32_t*>(nullptr), steps, max_cells, g, scratch, attn, (size_t) n_q,
                (long long) scratch_floats(max_cells, g));
}

}  // namespace own::xe_orch::qsa_decode_attn
