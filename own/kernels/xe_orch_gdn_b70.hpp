// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_orch_gdn_b70.hpp - ArcHitecture Phase 18 Batch 2D: the host-side orchestration of the Xe GDN decode step (recurrent
// step, conv step, L2 norm, beta gate, output norm; the process-wide SiLU-gate switch), free of any engine header.  Pure MIT, header
// only (SYCL 2020).  Includes exactly the kernel headers the old gdn.cpp did.
#pragma once

#include <sycl/sycl.hpp>

#include "kernels/xe_shim_helpers_b70.hpp"
#include "kernels/xe_device_helpers_b70.hpp"
#include "kernels/gdn_step_b70.hpp"

#include <atomic>
#include <cstdint>
#include <string>

namespace own::xe_orch::gdn {

namespace gs = ::own::gdn_step_b70;
namespace sh = ::own::xe_shim;

inline std::atomic<bool> silu_gate{false};   // the output norm gates with SiLU (the model's choice)

inline void step(sycl::queue& q, void* st, float* state, const float* qq, const float* k, const float* v, const float* gate,
                 const float* beta, float* o, int64_t S, int64_t h_k, int64_t h_v) {
    if (S <= 0 || h_k <= 0 || h_v <= 0) return;
    if (S > 128) throw sh::DeviceError("gdn_step: S = " + std::to_string(S) + " exceeds the staged 128");
    sh::finish_if_sync(st, gs::gdn_step(q, state, qq, k, v, gate, beta, o, S, h_k, h_v));
}

inline void conv_step(sycl::queue& q, void* st, float* conv_state, const float* x, const float* kW, float* out, int64_t channels,
                      int64_t d_conv) {
    if (channels <= 0 || d_conv < 1) return;
    sh::finish_if_sync(st, gs::gdn_conv_step(q, conv_state, x, kW, out, channels, d_conv));
}

inline void l2_norm(sycl::queue& q, void* st, float* x, int64_t rows, int64_t cols, float eps) {
    if (rows <= 0 || cols <= 0) return;
    if (cols > 1024) throw sh::DeviceError("gdn_l2_norm: cols = " + std::to_string(cols) + " exceeds 1024");
    sh::finish_if_sync(st, gs::gdn_l2_norm(q, x, rows, cols, eps, ::own::xe_dev::has_fp64(q)));
}

inline void beta_gate(sycl::queue& q, void* st, float* beta, int64_t h_v) {
    if (beta == nullptr || h_v <= 0) return;
    sh::finish_if_sync(st, gs::gdn_beta_gate(q, beta, h_v));
}

inline void out_norm(sycl::queue& q, void* st, const float* o, const float* z, const float* ssm_norm, float* y, int64_t h_v, int64_t S,
                     float eps) {
    if (h_v <= 0 || S <= 0) return;
    sh::finish_if_sync(st, gs::gdn_out_norm(q, o, z, ssm_norm, y, h_v, S, eps, silu_gate.load(), ::own::xe_dev::has_fp64(q)));
}

}  // namespace own::xe_orch::gdn
