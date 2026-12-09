// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_xmx_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_xmx_b70.hpp - ArcHitecture Phase 18 Batch 2B: the host-side orchestration of the XMX matrix products (what
// the xmx_gemm shim held: whether the device runs them, the shape checks and the launches of xmx_gemm, xmx_gemm_grouped
// and gemm_rows).  Pure MIT, header only.  The engine's queue lookup and matrix_combinations() stay in the shim: the compute queue
// and the combinations function arrive in `Env`.  Includes exactly the kernel header xmx_gemm.cpp included (xmx_gemm_b70.hpp), so its
// device image is unchanged.  No DP4a path is built: a device without XMX throws (accumulating remainder products go to gemm_rows).
#pragma once

#include <sycl/sycl.hpp>
#include "../../runtime/env_b70.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../runtime/b70_startup_policy.hpp"
#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "../../kernels/xe_device_helpers_b70.hpp"
#include "../../kernels/xmx_gemm_b70.hpp"

namespace own::xe_orch::xmx {

namespace mx = sycl::ext::oneapi::experimental::matrix;
using ::own::xe_shim::DeviceError;
using ::own::xe_shim::finish_if_sync;

constexpr int TM = 8, TN = 16, TK = 16;   // one XMX tile (FP16 and BF16)

using CombosFn = std::vector<mx::combination> (*)(const sycl::device&);   // the engine's matrix_combinations
/// What the products need of the engine: its compute queue (the device whose XMX is asked about) and the combinations it reports.
struct Env {
    sycl::queue& compute;
    CombosFn combos;
};

/// Whether the device runs these kernels: a joint_matrix combination of 8 x 16 x 16 for the input type with FP32 accumulators,
/// and 16-wide sub-groups.  ARCHI_NO_XMX=1 says no.
inline bool device_has_xmx(const sycl::device& d, mx::matrix_type in, CombosFn combos) {
    if (const char* v = archi::env::get("ARCHI_NO_XMX"); v != nullptr && std::strtol(v, nullptr, 10) != 0) return false;
    const auto sg = d.get_info<sycl::info::device::sub_group_sizes>();
    if (std::find(sg.begin(), sg.end(), size_t(16)) == sg.end()) return false;
    for (const auto& c : combos(d)) {
        const bool m = c.msize == TM || (c.msize == 0 && c.max_msize >= TM);
        const bool n = c.nsize == TN || (c.nsize == 0 && c.max_nsize >= TN);
        const bool k = c.ksize == TK || (c.ksize == 0 && c.max_ksize >= TK);
        if (c.atype == in && c.btype == in && c.ctype == mx::matrix_type::fp32 && c.dtype == mx::matrix_type::fp32 && m && n && k)
            return true;
    }
    return false;
}

/// Whether the device builds the kernels' large register file (grf_size<256>): one kernel is asked for once, before any launch.
inline bool large_grf_ok(const sycl::queue& compute, const sycl::device& d) {
    const char* fp = archi::env::get("ARCHI_FORCE_PROBE_KERNEL");
    const bool force_probe = (fp != nullptr && fp[0] == '1' && fp[1] == '\0');
    if (::archi_own::b70_startup::skip_xmx_probe_policy(d.get_info<sycl::info::device::name>(),
                                                        d.get_backend() == sycl::backend::ext_oneapi_level_zero, force_probe))
        return true;
    try {
        // own/'s kernel with the properties dispatch<half> launches for N <= 512 (grf_size<256>, sub-group 16)
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(
            compute.get_context(), {d}, {sycl::get_kernel_id<::own::xmx_gemm_b70::detail::GemmB70<sycl::half, 128, 256, false, 2>>()});
        return true;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "architec: the GPU does not build kernels with the large register file (%s): ArcHitecture's own "
                     "matrix-product kernels take their DP4a form\n", e.what());
        return false;
    }
}

struct XmxUse {
    bool f16, bf16;
};
/// The compute device's XMX for FP16 or BF16 inputs, worked out once for each GPU.
inline bool use_xmx(const Env& env, bool bf16) {
    static ::own::xe_shim::DeviceCache<XmxUse> per_device;
    const XmxUse& u = per_device.get(env.compute.get_device(), [&env] {
        const sycl::device dev = env.compute.get_device();
        const bool grf = (device_has_xmx(dev, mx::matrix_type::fp16, env.combos) || device_has_xmx(dev, mx::matrix_type::bf16, env.combos)) &&
                         large_grf_ok(env.compute, dev);
        return XmxUse{grf && device_has_xmx(dev, mx::matrix_type::fp16, env.combos),
                      grf && device_has_xmx(dev, mx::matrix_type::bf16, env.combos)};
    });
    return bf16 ? u.bf16 : u.f16;
}

inline bool f16_only_matrix_engines(const Env& env) {
    static ::own::xe_shim::DeviceCache<bool> per_device;
    return per_device.get(env.compute.get_device(), [&env] { return use_xmx(env, false) && !use_xmx(env, true); });
}

inline const char* gemm_path(const Env& env, bool bf16) { return use_xmx(env, bf16) ? "XMX" : "DP4a"; }

inline bool xmx_gemm_ok(const void* X, const void* W, const float* Y, int64_t N, int64_t K, int64_t ldy) noexcept {
    const auto al = [](const void* p) { return ((uintptr_t) p & 63) == 0; };
    return N >= 16 && N % 16 == 0 && K >= 32 && K % 32 == 0 && ldy >= N && ldy % 16 == 0 && al(X) && al(W) && al(Y);
}

// ARCHI_XMX_GEMM_OWN_VAR (0..kVariants-1, else clamped), read at each call
inline int own_var() {
    const char* e = archi::env::get("ARCHI_XMX_GEMM_OWN_VAR");
    const int v = e != nullptr && e[0] != 0 ? std::atoi(e) : 0;
    return std::clamp(v, 0, ::own::xmx_gemm_b70::kVariants - 1);
}

/// The products of a few rows (pointer-stepped, butterfly reduction).
inline void gemm_rows(sycl::queue& q, void* stream, bool bf16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                      int64_t K, int64_t ldy, bool accumulate) {
    if (T <= 0 || N <= 0) return;
    finish_if_sync(stream, ::own::xmx_gemm_b70::launch_rows(q, bf16, X, W, Y, T, N, K, ldy, accumulate));
}

inline void xmx_gemm(const Env& env, sycl::queue& q, void* stream, bool bf16, const uint16_t* X, const uint16_t* W, float* Y,
                     int64_t T, int64_t N, int64_t K, int64_t ldy, bool accumulate) {
    if (T <= 0 || N <= 0) return;
    if (!xmx_gemm_ok(X, W, Y, N, K, ldy))
        throw DeviceError("xmx_gemm: shape " + std::to_string(N) + " x " + std::to_string(K) + " not supported");
    if (!use_xmx(env, bf16)) {
        // the remainder products go to gemm_rows: an accumulating kernel beside the others moved the last bits of the default products
        if (!accumulate) throw DeviceError("xmx_gemm: the device has no XMX and the DP4a path is not built");
        gemm_rows(q, stream, bf16, X, W, Y, T, N, K, ldy, true);
        return;
    }
    if (accumulate && !bf16) throw DeviceError("xmx_gemm: accumulate is built for BF16 only");
    finish_if_sync(stream, ::own::xmx_gemm_b70::launch_gemm(q, bf16, X, W, Y, T, N, K, ldy, accumulate, own_var(),
                                                            ::own::xe_dev::fill_rows(q, 4096), ::own::xe_dev::fill_rows(q, 1024)));
}

/// 128-row work-group tiles by `max_rows`; empty experts and out-of-range sub-groups exit early.
inline void xmx_gemm_grouped(const Env& env, sycl::queue& q, void* stream, const uint16_t* X, const uint16_t* W, int64_t w_stride,
                             float* Y, const int32_t* bounds, int G, int64_t max_rows, int64_t N, int64_t K) {
    if (G <= 0 || max_rows <= 0) return;
    if (!xmx_gemm_ok(X, W, Y, N, K, N) || (w_stride * 2) % 64 != 0)
        throw DeviceError("xmx_gemm_grouped: shape " + std::to_string(N) + " x " + std::to_string(K));
    if (!use_xmx(env, false)) throw DeviceError("xmx_gemm_grouped: the device has no XMX and the DP4a path is not built");
    finish_if_sync(stream, ::own::xmx_gemm_b70::launch_grouped(q, X, W, w_stride, Y, bounds, G, max_rows, N, K, own_var()));
}

}  // namespace own::xe_orch::xmx
