// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_iq_mmq_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_iq_mmq_b70.hpp - ArcHitecture Phase 18 Batch 2B: the host-side orchestration of the quantized-weight matrix
// products (what the iq_mmq shim held: whether the GPU takes Xe2's 8 x 16 x 32 int8 XMX shape, its probes, and the
// activation quantizers and grouped product launches).  Pure MIT, header only.
// Grids and block layouts come from iq_ggml_grids_mit.hpp (GGUF spec constants, namespace own::iq_ggml); iq_mmq_b70.hpp pulls them in.
// Includes exactly the kernel headers iq_mmq.cpp included (iq_mmq_b70.hpp, iq_mmq_probe_b70.hpp), so its device image is unchanged.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../runtime/b70_startup_policy.hpp"
#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "../../kernels/xe_device_helpers_b70.hpp"
#include "../../kernels/iq_mmq_b70.hpp"
#include "../../kernels/iq_mmq_probe_b70.hpp"
#include "../../kernels/xe_host_meta_b70.hpp"

namespace own::xe_orch::iq_mmq {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace xh = ::own::xe_host_meta;
using ::own::xe_shim::DeviceError;

using CombosFn = std::vector<mx::combination> (*)(const sycl::device&);   // the engine's matrix_combinations

// Intel's int8 XMX tiles of 8 x N x 32 on N lanes (the IS bodies) exist only in Intel's device compile
constexpr bool kIntel = (ARCHI_DEVICE_NOT_INTEL == 0);

/// Whether the kernel the products launch builds for this GPU: own/'s 64-row tile of a scale-per-16 type (IQ2_XS) and of a K-quant with
/// a min term (Q4_K), 256 work-items on 16 lanes with the large register file (as iq_mmq_b70::pick takes them).
inline bool intel_fits(sycl::queue& q) {
    const sycl::device d = q.get_device();
    using Big = ::own::iq_mmq_b70::detail::GroupedKernel<17, 64, 256, false, true, true>;
    using Min = ::own::iq_mmq_b70::detail::GroupedKernel<12, 64, 256, false, true, true>;
    const size_t local = std::max<size_t>(Big::LOCAL, Min::LOCAL);
    if (d.get_info<sycl::info::device::local_mem_size>() < local ||
        d.get_info<sycl::info::device::max_work_group_size>() < (size_t) Big::WG)
        return false;
    try {   // the large register file (the kernel's properties)
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {d}, {sycl::get_kernel_id<Big>()});
        return true;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "architec: the int8 XMX products do not build for this GPU (%s)\n", e.what());
        return false;
    }
}

/// The layout probe kernel of own/kernels/iq_mmq_probe_b70.hpp: whether an int32 tile and an FP32 one hold their elements in one order.
inline bool intel_layout_ok(sycl::queue& q) {
    int* out = sycl::malloc_device<int>(1, q);
    if (out == nullptr) return false;
    int res = 0;
    try {
        ::own::iq_mmq_probe_b70::launch_intel_layout_check_b70<1, kIntel, ARCHI_SUB_GROUP(16)>(q, out);
        q.memcpy(&res, out, sizeof(int)).wait();
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "architec: the int8 XMX layout check did not run (%s)\n", e.what());
        res = 0;
    }
    sycl::free(out, q);
    return res == 1;
}

/// 1: the device takes Xe2's 8 x 16 x 32 int8 XMX shape (at 16 lanes, its local memory and work-group size permitting) with its
/// accumulators laid out as the kernels read them; else 0.  ARCHI_NO_XMX=1: 0.  Worked out once for each GPU.
inline int intel_shape_of(sycl::queue& q, CombosFn combos) {
    static ::own::xe_shim::DeviceCache<int> per_device;
    return per_device.get(q.get_device(), [&q, combos] {
        if (xh::no_xmx_env()) return 0;
        const sycl::device d = q.get_device();
        if (::archi_own::b70_startup::skip_xmx_probe_policy(d.get_info<sycl::info::device::name>(),
                                                            d.get_backend() == sycl::backend::ext_oneapi_level_zero,
                                                            xh::force_probe_kernel_env()))
            return 1;
        const auto sgs = d.get_info<sycl::info::device::sub_group_sizes>();
        const size_t n = 16;
        if (std::find(sgs.begin(), sgs.end(), n) == sgs.end()) return 0;
        bool rep = false;
        for (const auto& c : combos(d)) {
            const bool m = xh::int8_xmx_dim_ok(c.msize, c.max_msize, 8);
            const bool nn = xh::int8_xmx_dim_ok(c.nsize, c.max_nsize, n);
            const bool k = xh::int8_xmx_dim_ok(c.ksize, c.max_ksize, 32);
            rep = rep || (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 &&
                          c.ctype == mx::matrix_type::sint32 && c.dtype == mx::matrix_type::sint32 && m && nn && k);
        }
        if (!rep || !intel_fits(q)) return 0;
        if (intel_layout_ok(q)) return 1;
        std::fprintf(stderr, "architec: the GPU's int8 XMX accumulators are laid out otherwise: the experts' prompt "
                             "products do not take them\n");
        return 0;
    });
}

inline bool usable(sycl::queue& q, CombosFn combos) {
    static ::own::xe_shim::DeviceCache<bool> per_device;
    return per_device.get(q.get_device(), [&q, combos] { return !xh::no_xmx_env() && intel_shape_of(q, combos) == 1; });
}

/// Own/'s kernels are the only ones: they run on Xe2's 8 x 16 x 32 int8 XMX shape alone.
inline void own_required(sycl::queue& q, CombosFn combos) {
    if (intel_shape_of(q, combos) != 1)
        throw DeviceError("iq_mmq: own::iq_mmq_b70 needs Xe2's int8 XMX shape; the legacy fallback is disabled");
}

// ARCHI_IQ_MMQ_OWN_VAR (read at each call)
inline int own_var() { return xh::MmqOverride{}.own_var(::own::iq_mmq_b70::kVariants); }

inline sycl::event quantize(sycl::queue& q, CombosFn combos, const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld,
                            int64_t rows, bool sums, bool dup) {
    own_required(q, combos);
    return ::own::iq_mmq_b70::launch_quantize(q, x, ids, xq, cols, ld, rows, sums, dup);
}

inline sycl::event quantize_scatter(sycl::queue& q, CombosFn combos, const float* x, const int32_t* slot, void* xq, int64_t cols,
                                    int64_t ld, int64_t tokens, int k_used, bool sums, bool dup) {
    own_required(q, combos);
    return ::own::iq_mmq_b70::launch_quantize_scatter(q, x, slot, xq, cols, ld, tokens, k_used, sums, dup);
}

/// The grouped product; an empty event for a type the kernels do not take.
inline sycl::event grouped(sycl::queue& q, CombosFn combos, int t, const void* w, size_t expert_bytes, int64_t w_rows, int64_t w_cols,
                           int n, const void* xq, int64_t total_rows, const int32_t* bounds, int64_t max_rows, const int32_t* ids,
                           float* dst, int64_t ld_dst, const uint8_t* const* wtab, size_t woff, int64_t rows) {
    if (!xh::iq_mmq_type_ok(t)) return {};
    own_required(q, combos);
    return ::own::iq_mmq_b70::launch_grouped(q, t, w, wtab, woff, expert_bytes, w_rows, w_cols, n, xq, total_rows, bounds, max_rows,
                                             ids, dst, ld_dst, rows > 0 ? rows : total_rows, own_var());
}

}  // namespace own::xe_orch::iq_mmq
