// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_native_qsa_indexer_b70.hpp - ArcHitecture Phase 18 Batch 2E: the geometry checks and the launches of the QSA indexer's
// pooled-key append (one cell, a run of steps, several layers, a batch) and of the BF16 mirror sync.  src/kernels/xe/native_qsa_indexer.cpp
// used to hold them.  The engine's buffer / layer / scaling structs are template parameters (read field by field in qsa_ops_b70.hpp).
// Pure MIT, header only.
#pragma once

#include "qsa_ops_b70.hpp"
#include "xe_shim_helpers_b70.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace own::xe_orch::native_qsa_indexer {

constexpr int D = 128, R = 4, ROT = 64;   // the indexer's fixed geometry: width, cells per block, rotated width

namespace detail {
inline bool geometry_bad(int64_t idx_dim, int64_t idx_block, int64_t n_rot) { return idx_dim != D || idx_block != R || n_rot != ROT; }
inline bool base_bad(int32_t pos_base, int64_t max_cells) {
    return max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R || int64_t(pos_base) + max_cells > INT32_MAX;
}
inline bool epsilon_bad(float epsilon) { return !std::isfinite(epsilon) || epsilon <= 0.0f; }
}  // namespace detail

/// Throws unless a run of steps may be appended (an explicit stream, the fixed geometry, an aligned base, a positive capacity and epsilon).
inline void check_steps(bool has_stream, int64_t idx_dim, int64_t idx_block, int64_t n_rot, int64_t max_cells, int32_t pos_base,
                        float epsilon, bool scaling_invalid) {
    if (!has_stream || detail::geometry_bad(idx_dim, idx_block, n_rot) || detail::base_bad(pos_base, max_cells) ||
        detail::epsilon_bad(epsilon) || scaling_invalid)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, aligned position base, positive capacity/epsilon, valid frequency and explicit stream");
}

/// As check_steps, for the several-layers form (`layers_ok`: 0 < n_layers <= the layer table's capacity).
inline void check_steps_layers(bool has_stream, bool layers_ok, int64_t idx_dim, int64_t idx_block, int64_t n_rot, int64_t max_cells,
                               int32_t pos_base, float epsilon, bool scaling_invalid) {
    if (!has_stream || !layers_ok || detail::geometry_bad(idx_dim, idx_block, n_rot) || detail::base_bad(pos_base, max_cells) ||
        detail::epsilon_bad(epsilon) || scaling_invalid)
        throw std::invalid_argument("native QSA indexer (layers): bad geometry, layer count or parameters");
}

/// As check_steps, for the batch form (n cells from cell p0).
inline void check_batch(bool has_stream, int64_t idx_dim, int64_t idx_block, int64_t n_rot, int64_t n, int64_t p0, int64_t max_cells,
                        int32_t pos_base, float epsilon, bool scaling_invalid) {
    if (!has_stream || detail::geometry_bad(idx_dim, idx_block, n_rot) || p0 < 0 || p0 + n > max_cells || max_cells > INT32_MAX ||
        pos_base < 0 || pos_base % R || int64_t(pos_base) + max_cells > INT32_MAX || detail::epsilon_bad(epsilon) || scaling_invalid)
        throw std::invalid_argument("native QSA indexer (batch): bad geometry, positions or parameters");
}

template <class Buffers, class Scaling>
inline void append_steps(sycl::queue& q, const float* raw, const int32_t* relative_pos_device, int pos_stride, int n_steps,
                         int32_t pos_base, const float* gamma, float epsilon, const Buffers& b, int64_t max_cells,
                         const Scaling& scaling) {
    ::own::qsa_ops_b70::qsa_indexer_append_steps_b70(q, raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma, epsilon, b,
                                                     max_cells, scaling);
}

template <class Layers, class Scaling>
inline void append_steps_layers(sycl::queue& q, const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                int pos_stride, int n_steps, int32_t pos_base, float epsilon, const Layers& L, int n_layers,
                                int64_t max_cells, const Scaling& scaling) {
    ::own::qsa_ops_b70::qsa_indexer_append_steps_layers_b70(q, raw0, raw_stride, relative_pos_device, pos_stride, n_steps, pos_base,
                                                            epsilon, L, n_layers, max_cells, scaling);
}

template <class Buffers, class Scaling>
inline void append_batch(sycl::queue& q, const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma, float epsilon,
                         const Buffers& b, int64_t max_cells, const Scaling& scaling) {
    ::own::qsa_ops_b70::qsa_indexer_append_batch_b70(q, raw, n, p0, pos_base, gamma, epsilon, b, max_cells, scaling);
}

/// Mirrors the pooled keys into BF16; waits when called without a stream.
inline void sync_pooled_bf16(sycl::queue& q, void* stream, const float* pooled, uint16_t* pooled_bf16, int64_t n_floats) {
    ::own::xe_shim::finish_if_sync(stream, ::own::qsa_ops_b70::sync_pooled_bf16_b70(q, pooled, pooled_bf16, n_floats));
}

// Phase 20 (Track 2 round 2): the guards and the checks the shim kept.  `RT`: the shim's tail::Rt<runtime>; `scaling_invalid`: the
// engine's verdict on the scaling; `s`: the engine's shapes (idx_dim, idx_block, n_rot).
template <class RT, class Buffers, class Shapes, class Scaling>
inline void append_steps(void* stream, const float* raw, const int32_t* relative_pos_device, int pos_stride, int n_steps,
                         int32_t pos_base, const float* gamma, float epsilon, const Buffers& b, const Shapes& s, int64_t max_cells,
                         const Scaling& scaling, bool scaling_invalid) {
    if (n_steps <= 0) return;
    check_steps(stream != nullptr, s.idx_dim, s.idx_block, s.n_rot, max_cells, pos_base, epsilon, scaling_invalid);
    append_steps(RT::q(stream), raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma, epsilon, b, max_cells, scaling);
}
template <class RT, class Layers, class Shapes, class Scaling>
inline void append_steps_layers(void* stream, const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device, int pos_stride,
                                int n_steps, int32_t pos_base, float epsilon, const Layers& L, int n_layers, bool layers_ok,
                                const Shapes& s, int64_t max_cells, const Scaling& scaling, bool scaling_invalid) {
    if (n_steps <= 0 || n_layers <= 0) return;
    check_steps_layers(stream != nullptr, layers_ok, s.idx_dim, s.idx_block, s.n_rot, max_cells, pos_base, epsilon, scaling_invalid);
    append_steps_layers(RT::q(stream), raw0, raw_stride, relative_pos_device, pos_stride, n_steps, pos_base, epsilon, L, n_layers,
                        max_cells, scaling);
}
template <class RT, class Buffers, class Shapes, class Scaling>
inline void append_batch(void* stream, const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma, float epsilon,
                         const Buffers& b, const Shapes& s, int64_t max_cells, const Scaling& scaling, bool scaling_invalid) {
    if (n <= 0) return;
    check_batch(stream != nullptr, s.idx_dim, s.idx_block, s.n_rot, n, p0, max_cells, pos_base, epsilon, scaling_invalid);
    append_batch(RT::q(stream), raw, n, p0, pos_base, gamma, epsilon, b, max_cells, scaling);
}
/// The BF16 mirror sync with its guard (nothing for n_floats <= 0 or a null buffer); a null stream is the compute queue and waits.
template <class RT>
inline void sync_pooled_bf16(void* stream, const float* pooled, uint16_t* pooled_bf16, int64_t n_floats) {
    if (n_floats <= 0 || pooled == nullptr || pooled_bf16 == nullptr) return;
    sync_pooled_bf16(RT::q(stream), stream, pooled, pooled_bf16, n_floats);
}

}  // namespace own::xe_orch::native_qsa_indexer
