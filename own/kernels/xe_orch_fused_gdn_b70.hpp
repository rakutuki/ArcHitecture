// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_orch_fused_gdn_b70.hpp - ArcHitecture Phase 18 Batch 2D: the host-side orchestration of the Xe fused GDN kernels
// (convolution + L2 norm, the alpha/beta projections, the step + output norm): argument checks and the wait-unless-streamed rule,
// free of any engine header.  Pure MIT, header only (SYCL 2020).  Includes exactly the kernel header the old fused_gdn.cpp did.
#pragma once

#include <sycl/sycl.hpp>

#include "kernels/xe_shim_helpers_b70.hpp"
#include "kernels/gdn_step_b70.hpp"

#include <cstdint>

namespace own::xe_orch::fused_gdn {

namespace gs = ::own::gdn_step_b70;
namespace sh = ::own::xe_shim;

inline constexpr int S = 128;

inline void conv_l2(sycl::queue& q, void* st, float* history, const float* qkv, const float* conv_w, float* h, int channels,
                    int qk_heads, float eps) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || qk_heads < 0 || qk_heads > channels / S)
        throw sh::DeviceError("fused_gdn_conv_l2: invalid arguments");
    sh::finish_if_sync(st, gs::fused_gdn_conv_l2(q, history, qkv, conv_w, h, channels, qk_heads, eps));
}

inline void ab(sycl::queue& q, void* st, const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt,
               const float* ssm_a, float* gate, float* beta, int n_embd, int h_v) {
    if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta || n_embd % 8 != 0 || h_v <= 0)
        throw sh::DeviceError("fused_gdn_ab: invalid arguments");
    sh::finish_if_sync(st, gs::fused_gdn_ab(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v));
}

inline void step_norm(sycl::queue& q, void* st, float* state, const float* qq, const float* k, const float* v, const float* gate,
                      const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool silu_gate) {
    if (!state || !qq || !k || !v || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k)
        throw sh::DeviceError("fused_gdn_step_norm: invalid arguments");
    sh::finish_if_sync(st, gs::fused_gdn_step_norm(q, state, qq, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, silu_gate));
}

}  // namespace own::xe_orch::fused_gdn
