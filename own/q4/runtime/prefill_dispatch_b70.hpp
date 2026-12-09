// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/prefill_dispatch_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/prefill_dispatch_b70.hpp - pure host policy, threshold, geometry, and dispatch
// helpers extracted from src/prefill/moe_mmq.cpp and src/prefill/gemm.cpp.
// Header-only C++20, zero strata/ or sycl/ dependencies, no mutable static state.
#pragma once

#include "b70_startup_policy.hpp"
#include "../../runtime/env_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace archi_own::prefill_dispatch_b70 {

// ============================================================================
// B70 startup MMQ int8-vs-FP16 crossover policy (exact delegation & semantics)
// ============================================================================

inline std::optional<int64_t> mmq_int8_rows_below_policy(std::string_view device_name, int gu_type, int d_type,
                                                         int64_t n_embd, int64_t n_ff, bool has_env_override) {
    return archi_own::b70_startup::mmq_int8_rows_below_policy(device_name, gu_type, d_type, n_embd, n_ff,
                                                              has_env_override);
}

inline bool mmq_use_int8_for_rows(int64_t rows, int64_t int8_rows_below) noexcept {
    return rows < int8_rows_below;
}

// ============================================================================
// MoE MMQ host policy & dispatch helpers (from src/prefill/moe_mmq.cpp)
// ============================================================================

inline constexpr size_t kVec16AlignBytes = 16;
inline constexpr int64_t kGatherNativeWgSize = 256;
inline constexpr int64_t kGatherNativeMaxGroups = 1024;
inline constexpr int64_t kGatherGroupMaxGroups = 256;

/// ARCHI_IQ_MMQ_OWN: unset or empty => true (own/ kernels enabled); "0" => false.
inline bool parse_own_mmq_ops_env(const char* env_val) noexcept {
    return (env_val != nullptr && env_val[0] != '\0') ? (std::atoi(env_val) != 0) : true;
}

inline bool own_mmq_ops_env_enabled() noexcept {
    return parse_own_mmq_ops_env(archi::env::get("ARCHI_IQ_MMQ_OWN"));
}

/// ARCHI_QUANT_GATHER: "1" => true; anything else => false.
inline bool parse_quant_gather_env(const char* env_val) noexcept {
    return env_val != nullptr && env_val[0] == '1';
}

inline bool quant_gather_env_enabled() noexcept {
    return parse_quant_gather_env(archi::env::get("ARCHI_QUANT_GATHER"));
}

/// Check whether a device's supported sub-group sizes list includes 16 lanes (Xe2/B70).
inline bool has_subgroup_size_16(const std::vector<size_t>& sub_group_sizes) noexcept {
    for (size_t sg : sub_group_sizes) {
        if (sg == 16u) return true;
    }
    return false;
}

/// Select whether the MMQ prompt path is chosen given native MMQ / DP4A / FP16 matrix engine availability.
inline bool choose_mmq_path(bool mmq_built, bool mmq_dp4a_built, bool has_f16_matrix_engines) noexcept {
    return mmq_built || (mmq_dp4a_built && !has_f16_matrix_engines);
}

inline size_t mmq_matrix_bytes(int64_t rows, size_t row_bytes) noexcept {
    return static_cast<size_t>(rows) * row_bytes;
}

struct MmqRunPlan {
    bool should_run = false;
    int64_t effective_cols = 0;
    int64_t effective_rows = 0;
};

inline MmqRunPlan plan_mmq_run(int64_t n, int64_t max_rows, int64_t w_cols, bool type_dup, int64_t rows,
                               int64_t total_rows) noexcept {
    if (n <= 0 || max_rows <= 0) return {};
    return MmqRunPlan{true, type_dup ? (2 * w_cols) : w_cols, rows > 0 ? rows : total_rows};
}

inline bool is_aligned_16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

struct GatherNativePlan {
    bool use_vec16 = false;
    int64_t h = 0;
    int64_t nd = 0;
    int64_t total = 0;
    size_t groups = 0;
};

inline GatherNativePlan plan_gather_native(const void* gate, const void* up, size_t gu_half_bytes, const void* down,
                                           size_t d_bytes, void* gu_dst, void* d_dst) noexcept {
    if (!is_aligned_16(gate) || !is_aligned_16(up) || !is_aligned_16(down) || !is_aligned_16(gu_dst) ||
        !is_aligned_16(d_dst) || (gu_half_bytes % kVec16AlignBytes) != 0u || (d_bytes % kVec16AlignBytes) != 0u) {
        return {};
    }
    const int64_t h = static_cast<int64_t>(gu_half_bytes / kVec16AlignBytes);
    const int64_t nd = static_cast<int64_t>(d_bytes / kVec16AlignBytes);
    const int64_t total = 2 * h + nd;
    const int64_t raw_groups = (total + (kGatherNativeWgSize - 1)) / kGatherNativeWgSize;
    const int64_t capped_groups = raw_groups < kGatherNativeMaxGroups ? raw_groups : kGatherNativeMaxGroups;
    return GatherNativePlan{true, h, nd, total, static_cast<size_t>(capped_groups)};
}

inline bool gather_group_bounds_valid(int first, int n, int max_group) noexcept {
    return !(first < 0 || n <= first || n > max_group);
}

struct GatherGroupPlan {
    bool valid = false;
    int64_t h = 0;
    int64_t nd = 0;
    int64_t total = 0;
    int64_t up_off = 0;
    int64_t down_off = 0;
    int64_t gu_stride = 0;
    int64_t d_stride = 0;
    size_t ne = 0;
    size_t groups = 0;
};

template <typename BlobPtr>
inline GatherGroupPlan plan_gather_native_group(const BlobPtr* blobs, int first, int n, int max_group, size_t up_off,
                                                size_t gu_half_bytes, size_t down_off, size_t d_bytes, void* gu_dst,
                                                size_t gu_stride, void* d_dst, size_t d_stride) noexcept {
    if (!gather_group_bounds_valid(first, n, max_group)) return {};
    uintptr_t mask = reinterpret_cast<uintptr_t>(gu_dst) | reinterpret_cast<uintptr_t>(d_dst) | up_off |
                     gu_half_bytes | down_off | d_bytes | gu_stride | d_stride;
    for (int q = first; q < n; ++q) {
        mask |= reinterpret_cast<uintptr_t>(blobs[q]);
    }
    if ((mask % kVec16AlignBytes) != 0u) return {};

    const int64_t h = static_cast<int64_t>(gu_half_bytes / kVec16AlignBytes);
    const int64_t nd = static_cast<int64_t>(d_bytes / kVec16AlignBytes);
    const int64_t total = 2 * h + nd;
    const int64_t uo = static_cast<int64_t>(up_off / kVec16AlignBytes);
    const int64_t dof = static_cast<int64_t>(down_off / kVec16AlignBytes);
    const int64_t gs = static_cast<int64_t>(gu_stride / kVec16AlignBytes);
    const int64_t ds = static_cast<int64_t>(d_stride / kVec16AlignBytes);
    const size_t ne = static_cast<size_t>(n - first);
    const int64_t raw_groups = (total + (kGatherNativeWgSize - 1)) / kGatherNativeWgSize;
    const int64_t capped_groups = raw_groups < kGatherGroupMaxGroups ? raw_groups : kGatherGroupMaxGroups;
    return GatherGroupPlan{true, h, nd, total, uo, dof, gs, ds, ne, static_cast<size_t>(capped_groups)};
}

// ============================================================================
// Dense prefill GEMM host policy & slicing helpers (from src/prefill/gemm.cpp)
// ============================================================================

inline constexpr int64_t kBf16ThroughF16XSliceElems = 16ll << 20;   // 32 MiB of FP16 activations per slice
inline constexpr int64_t kNativeSliceRowAlign = 16;

/// ARCHI_BF16_TC: "0" => disabled (true); unset or anything else => enabled (false).
inline bool parse_bf16_tc_disabled_env(const char* env_val) noexcept {
    return env_val != nullptr && env_val[0] == '0';
}

inline bool bf16_tc_disabled_env() noexcept {
    return parse_bf16_tc_disabled_env(archi::env::get("ARCHI_BF16_TC"));
}

inline std::string format_gemm_path(std::string_view kernel_path) {
    std::string out("ArcHitecture's own kernels (");
    out.append(kernel_path);
    out.push_back(')');
    return out;
}

inline size_t gemm_scratch_bytes(int64_t elems) noexcept {
    return static_cast<size_t>(elems) * 2u;
}

inline std::string format_gemm_scratch_alloc_error(int64_t scratch_elems) {
    return "prefill gemm: dequant scratch of " + std::to_string((scratch_elems * 2) >> 20) + " MiB";
}

inline bool gemm_is_empty(int64_t T, int64_t N) noexcept {
    return T <= 0 || N <= 0;
}

inline int64_t normalize_gemm_ldy(int64_t ldy, int64_t N) noexcept {
    return ldy <= 0 ? N : ldy;
}

inline int64_t slice_extent(int64_t max_slice, int64_t total, int64_t offset) noexcept {
    const int64_t remaining = total - offset;
    return max_slice < remaining ? max_slice : remaining;
}

enum class DenseGemmKernel {
    xmx_gemm,
    gemm_rows,
};

inline DenseGemmKernel select_dense_gemm_kernel(bool xmx_ok) noexcept {
    return xmx_ok ? DenseGemmKernel::xmx_gemm : DenseGemmKernel::gemm_rows;
}

inline bool bf16_through_f16_shape_ok(bool env_disabled, int64_t N, int64_t K) noexcept {
    return !env_disabled && N > 1 && K > 0;
}

struct Bf16ThroughF16Plan {
    bool use_f16_path = false;
    int64_t x_rows = 0;
    int64_t w_elems = 0;
    int64_t x_elems = 0;
};

inline Bf16ThroughF16Plan plan_bf16_through_f16(bool env_disabled, bool f16_only_matrix_engines, int64_t T, int64_t N,
                                                int64_t K) noexcept {
    if (!bf16_through_f16_shape_ok(env_disabled, N, K) || !f16_only_matrix_engines) return {};
    const int64_t slice_by_k = kBf16ThroughF16XSliceElems / K;
    const int64_t capped = T < slice_by_k ? T : slice_by_k;
    const int64_t x_rows = capped > 1 ? capped : 1;
    return Bf16ThroughF16Plan{true, x_rows, N * K, x_rows * K};
}

struct NativeGemmSlicePlan {
    bool needs_slicing = false;
    bool scratch_too_small = false;
    int64_t slice_rows = 0;
    int64_t effective_ldy = 0;
};

inline NativeGemmSlicePlan plan_native_gemm_slices(int64_t N, int64_t K, int64_t ldy, int64_t scratch_elems) noexcept {
    if (N * K <= scratch_elems) {
        return NativeGemmSlicePlan{false, false, N, ldy};
    }
    const int64_t rows = (scratch_elems / K / kNativeSliceRowAlign) * kNativeSliceRowAlign;
    if (rows <= 0) {
        return NativeGemmSlicePlan{true, true, 0, ldy};
    }
    return NativeGemmSlicePlan{true, false, rows, normalize_gemm_ldy(ldy, N)};
}

}  // namespace archi_own::prefill_dispatch_b70
