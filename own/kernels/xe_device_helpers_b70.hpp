// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_device_helpers_b70.hpp - ArcHitecture X1: device-target macros, device capability queries and the finite q8_1 scale/quantizer.
// Pure MIT, header only (SYCL 2020), no engine header.  Moved from src/kernels/xe/, whose headers now forward here.
#pragma once

// ---- device_target ----
// device target macros - which device compile a kernel source is in.
//
// ARCHI_DEVICE_NOT_INTEL is 1 in the device compiles for NVIDIA (__NVPTX__) and AMD (__AMDGCN__) GPUs.  The kernels
// written for Intel's matrix engines (joint_matrix with Intel's layouts and checked loads, the large register file)
// compile an empty body there: those compilers have no such code, and the run-time checks that choose them (the
// device's matrix_combinations, its sub-group sizes, the large register file mode) never launch them on such a GPU.
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define ARCHI_DEVICE_NOT_INTEL 1
#else
#define ARCHI_DEVICE_NOT_INTEL 0
#endif

// The NVIDIA architecture a device compile is for (__SYCL_CUDA_ARCH__: 890 for sm_89), 0 in every other compile.  A
// matrix type the architecture's tensor cores lack (int8 before sm_72, BF16 before sm_80) compiles an empty kernel
// body there: the device does not report that combination, so the kernel is never launched on it.
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__)
#define ARCHI_NV_ARCH __SYCL_CUDA_ARCH__
#else
#define ARCHI_NV_ARCH 0
#endif

// A kernel's required sub-group size SG, as the device compile takes it: the compilers for the other GPUs accept 32
// only, and a kernel built for 16 is never launched on them (narrow_sub_group picks 32 there).
#define ARCHI_SUB_GROUP(SG) (ARCHI_DEVICE_NOT_INTEL ? 32 : (SG))

#include <sycl/sycl.hpp>
#include "runtime/env_b70.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace own::xe_dev {

// ---- device_caps ----
// device_caps - what a kernel may ask of the device it runs on.
//
// Kernels written for the B70 launch another instantiation where the device reports less:
// - work-groups of 1024 work-items (the B70 takes 1024, the UHD 770 512);
// - FP64 (the B70 has it; the UHD 770 and the Arc A series do not): a kernel that names `double` anywhere is refused
//   whole on such a device, so the kernels that sum in double take their accumulator type as a parameter, FP32 there.
/// The device's largest work-group, in work-items.
inline size_t max_work_group(const sycl::queue& q) {
    return q.get_device().get_info<sycl::info::device::max_work_group_size>();
}

/// The largest of 1024, 512 and 256 work-items that `q`'s device takes (256 below that: every Intel GPU takes it).
inline int work_group_upto_1024(const sycl::queue& q) {
    const size_t m = max_work_group(q);
    return m >= 1024 ? 1024 : m >= 512 ? 512 : 256;
}

/// Whether `q`'s device runs FP64 kernels.
inline bool has_fp64(const sycl::queue& q) { return q.get_device().has(sycl::aspect::fp64); }


// ---- q8_1_finite ----
// q8_1_finite - #606: the q8_1 activation block's scale and sum, kept finite.
//
// A q8_1 block stores its scale d = amax / 127 and the sum of its 32 raw activations as fp16.  A sum past 65504 (one
// massive-activation dimension among 32 values is enough) rounds to inf, and d does past amax = 8.3M; the dot products
// then read inf * 0 = NaN, and a NaN in the residual ends as one token repeated (ggml-org/llama.cpp#23606 is the same
// defect).  Clamped to the largest finite half, such a block gives an approximate product instead of NaN, and the
// values are held to the int8 range they then exceed.  Every block that was finite before is stored bit for bit as
// before: values in (65504, 65520) round to 65504 anyway, and a finite block's |x / d| is at most 127.  A NaN stays
// NaN (the comparisons are false for it).
constexpr float kHalfMax = 65504.0f;

inline float q8_1_finite(const float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }

/// The block's quantized value of `xi` for the (finite) scale `d`; `amax` = 0 is an all-zero block.
inline int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = sycl::round(xi / d);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// ---- dp4a_gemm / matrix_report helpers (ArcHitecture Phase 18 X1) ----
/// A row count measured on the B70 (256 compute units) as the point where a product has tiles enough to fill it,
/// scaled to `q`'s device by its compute units: the tile choices of xmx_gemm.
inline int64_t fill_rows(const sycl::queue& q, int64_t b70_rows) {
    const int64_t cu = (int64_t) q.get_device().get_info<sycl::info::device::max_compute_units>();
    return std::max<int64_t>(1, b70_rows * cu / 256);
}

/// The sub-group size of the kernels written for 16 lanes: 16 where the device lists it (Intel GPUs), else 32.
/// ARCHI_SUB_GROUP_32=1 takes 32 where 16 is listed too.  Uncached: the caller caches it per device.
inline int narrow_sub_group_query(const sycl::device& d) {
    if (const char* v = archi::env::get("ARCHI_SUB_GROUP_32"); v != nullptr && std::strtol(v, nullptr, 10) != 0)
        return 32;
    const auto s = d.get_info<sycl::info::device::sub_group_sizes>();
    return std::find(s.begin(), s.end(), size_t(16)) != s.end() ? 16 : 32;
}

/// `d`'s matrix_combinations less those with a bf16 operand (when `hide_bf16`) or an int8 operand (when `hide_int8`).
inline std::vector<sycl::ext::oneapi::experimental::matrix::combination> matrix_combinations_filtered(const sycl::device& d,
                                                                                                    bool hide_bf16,
                                                                                                    bool hide_int8) {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace mx = syclex::matrix;
    std::vector<mx::combination> out;
    for (const auto& c : d.get_info<syclex::info::device::matrix_combinations>()) {
        const bool bf16 = c.atype == mx::matrix_type::bf16 || c.btype == mx::matrix_type::bf16;
        const bool int8 = c.atype == mx::matrix_type::sint8 || c.atype == mx::matrix_type::uint8 ||
                          c.btype == mx::matrix_type::sint8 || c.btype == mx::matrix_type::uint8;
        if (!((bf16 && hide_bf16) || (int8 && hide_int8))) out.push_back(c);
    }
    return out;
}


}  // namespace own::xe_dev
