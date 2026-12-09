// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_rope_b70.hpp - ArcHitecture Phase 18 Batch 2E: the argument checks and the launches of the NEOX partial RoPE, of the
// native (ggml text IMRoPE) RoPE and of the fused QSA RMS norm + RoPE (src/kernels/xe/rope.cpp used to hold them).  The kernels and their
// launch shape are untouched (own/kernels/rope_ops_b70.hpp, qsa_ops_b70.hpp); nothing here changes how the float math is compiled.
// The engine's scaling / kernel-argument / table structs are template parameters, read field by field.  Pure MIT, header only.
#pragma once

#include "qsa_ops_b70.hpp"
#include "runtime/env_b70.hpp"
#include "rope_ops_b70.hpp"
#include "xe_rope_table_b70.hpp"
#include "xe_shim_helpers_b70.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace own::xe_orch::rope {

namespace detail {
inline bool overlaps(const void* a, size_t an, const void* b, size_t bn) {
    auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x < an : x - y < bn;
}
inline bool misaligned4(const void* p) { return reinterpret_cast<uintptr_t>(p) % 4 != 0; }
}  // namespace detail

/// ARCHI_ROPE_TABLE=1: the process's float64 angle table is used (read once).
inline bool rope_table_env_on() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_ROPE_TABLE");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

/// ARCHI_NO_NORM_ROPE (unset or 0 = on) and the shapes the fused norm + RoPE kernel takes.
inline bool norm_rope_usable(int head_dim, int n_rot) {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_NO_NORM_ROPE");
        return v == nullptr || std::strtol(v, nullptr, 10) == 0;
    }();
    return on && (head_dim == 128 || head_dim == 256) && (n_rot == 64 || n_rot == head_dim);
}

/// Throws unless the NEOX rotation is even and within the head.
inline void check_neox(int n_rot, int head_dim) {
    if (n_rot % 2 != 0 || n_rot > head_dim)
        throw ::own::xe_shim::DeviceError("rope_neox_apply: n_rot " + std::to_string(n_rot) + " must be even and <= head_dim " +
                                          std::to_string(head_dim));
}

/// One work-item per row, as in the CUDA kernel: the tail copy and the rotation of a row never race.
inline void neox_apply(sycl::queue& q, void* stream, const float* x, float* out, int64_t rows, int head_dim, int n_rot,
                       const float* cos_tab, const float* sin_tab, const int* pos, const int32_t* mtab) {
    ::own::xe_shim::finish_if_sync(
        stream, ::own::rope_ops_b70::rope_neox_apply_b70(q, x, out, rows, head_dim, n_rot, cos_tab, sin_tab, pos, mtab));
}

/// Throws unless the native RoPE's arguments are valid: aligned F32 rows, width 128/256, rotation 64 or the width, a valid base
/// (`scaling_invalid`), an explicit stream and buffers that do not partly overlap.
inline void check_native(const float* x, const float* out, const int* positions, int rows, int head_dim, int n_rot,
                         bool has_stream, bool scaling_invalid) {
    if (!x || !out || !positions || !has_stream || rows < 1 || rows > 65535 || (head_dim != 128 && head_dim != 256) ||
        (n_rot != 64 && n_rot != head_dim) || scaling_invalid || detail::misaligned4(x) || detail::misaligned4(out) ||
        detail::misaligned4(positions))
        throw std::invalid_argument("native RoPE requires aligned F32 rows, width 128/256, rotation 64 or the width, valid base and explicit stream");
    const size_t bytes = size_t(rows) * head_dim * sizeof(float);
    if ((x != out && detail::overlaps(x, bytes, out, bytes)) || detail::overlaps(positions, size_t(rows) * sizeof(int), out, bytes) ||
        detail::overlaps(positions, size_t(rows) * sizeof(int), x, bytes))
        throw std::invalid_argument("native RoPE buffers partially overlap");
}

/// The native RoPE's launch.  `mtab`: the IMRoPE sections (rotation 64 only), `KArgs` / `Tab`: the engine's kernel arguments and angle table.
template <class KArgs, class Tab>
inline void native_apply(sycl::queue& q, const float* x, float* out, int rows, int head_dim, int n_rot, float freq_base,
                         const int* positions, const int32_t* mtab, bool scaled, const KArgs& ka, const Tab& tab) {
    // Match pinned host-side float powf before device powf/trigonometry.
    const float theta_scale = std::pow(freq_base, -2.0f / (float) n_rot);
    ::own::rope_ops_b70::KernelArgs oka;
    oka.freq_scale = ka.freq_scale; oka.corr_low = ka.corr_low; oka.corr_high = ka.corr_high;
    oka.ext_factor = ka.ext_factor; oka.attn_factor = ka.attn_factor;
    const ::own::rope_ops_b70::Tab otab{tab.cos, tab.sin, tab.max_pos};
    ::own::rope_ops_b70::native_rope_apply_b70(q, x, out, rows, head_dim, n_rot, positions, mtab, theta_scale, scaled, oka, otab);
}

/// Throws unless the fused norm + RoPE's arguments are valid (the RoPE's, plus the norm's stride, weights and epsilon).
inline void check_norm_rope(const float* x, int in_stride, const float* gamma, const float* out, int rows, int head_dim, int n_rot,
                            float epsilon, const int* positions, bool has_stream, bool scaling_invalid) {
    if (!x || !gamma || !out || !positions || !has_stream || rows < 1 || rows > 65535 || (head_dim != 128 && head_dim != 256) ||
        in_stride < head_dim || (n_rot != 64 && n_rot != head_dim) || !std::isfinite(epsilon) || epsilon < 0.0f || scaling_invalid ||
        (x == out && in_stride != head_dim) || detail::misaligned4(x) || detail::misaligned4(gamma) || detail::misaligned4(out) ||
        detail::misaligned4(positions))
        throw std::invalid_argument("native_qsa_rms_norm_rope: invalid arguments");
}

/// Upstream 088e8a82 (#783 PR-f): the QSA RMS norm and the native RoPE in one launch, the pair's bits.  Every item reads its values
/// before the barrier, so out may be x (in_stride == head_dim).
template <class Scaling>
inline void norm_rope(sycl::queue& q, const float* x, int in_stride, const float* gamma, float* out, int rows, int head_dim, int n_rot,
                      float epsilon, const Scaling& scaling, const int* positions) {
    ::own::qsa_ops_b70::qsa_rms_norm_rope_b70(q, x, in_stride, gamma, out, rows, head_dim, n_rot, epsilon, scaling, positions);
}

// Phase 20 (Track 2 round 2): the table and guard logic the shim kept.  `RT`: the shim's tail::Rt<runtime>.
/// Engine device `d` as a slot of the per-device tables (0 <= d < max_devices), else std::runtime_error.
inline int device_slot(int d, int max_devices) {
    if (d < 0 || d >= max_devices) throw std::runtime_error("rope tables: engine device " + std::to_string(d));
    return d;
}

/// Clears every table whose cos pointer is `cos_tab`.
template <class Tabs>
inline void table_release(Tabs& tabs, const float* cos_tab) {
    for (auto& t : tabs)
        if (t.cos == cos_tab) t = typename Tabs::value_type{};
}

/// The current device's table when ARCHI_ROPE_TABLE=1 and its scaling is `same(sc, ...)` as asked for, else an empty table; `dev()` is the device slot (asked only when the env is on).
template <class Tabs, class Scs, class Scaling, class Dev, class Same>
inline typename Tabs::value_type table_for(const Tabs& tabs, const Scs& scs, const Scaling& sc, Dev&& dev, Same&& same) {
    if (!rope_table_env_on()) return typename Tabs::value_type{};
    const int d = dev();
    return same(sc, scs[(size_t) d]) ? tabs[(size_t) d] : typename Tabs::value_type{};
}

/// The cos/sin table: the plain one when `plain` (no scaling), else the scaled one with the engine's YaRN ramp `ramp(lo, hi, i)`.
template <class Scaling, class Ramp>
inline void build_table(int n_rot, const Scaling& sc, bool plain, int max_pos, float* cos_tab, float* sin_tab, Ramp&& ramp) {
    if (plain) {
        ::own::rope_table::build(n_rot, sc.freq_base, max_pos, cos_tab, sin_tab);
        return;
    }
    double cd[2];
    sc.corr_dims(n_rot, cd);
    ::own::rope_table::build_scaled(n_rot, sc.freq_base, sc.freq_scale(), sc.mscale(), sc.ext_factor,
                                    [&](int i) { return ramp((float) cd[0], (float) cd[1], i); }, max_pos, cos_tab, sin_tab);
}

/// The NEOX rotation with its guards: nothing for rows / n_rot <= 0, check_neox, then the launch (`mtab()`: the IMRoPE table, asked after the checks).
template <class RT, class MTab>
inline void neox_apply(void* stream, const float* x, float* out, int64_t rows, int head_dim, int n_rot, const float* cos_tab,
                       const float* sin_tab, const int* pos, MTab&& mtab) {
    if (rows <= 0 || n_rot <= 0) return;
    check_neox(n_rot, head_dim);
    neox_apply(RT::q(stream), stream, x, out, rows, head_dim, n_rot, cos_tab, sin_tab, pos, mtab());
}

}  // namespace own::xe_orch::rope
