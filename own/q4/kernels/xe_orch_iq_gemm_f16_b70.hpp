// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_iq_gemm_f16_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_iq_gemm_f16_b70.hpp - ArcHitecture Phase 18 Batch 2B: the host-side orchestration of iq_gemm_grouped_f16 (the
// grouped FP16 product with the weights still in GGUF blocks; what the iq_gemm_f16 shim held).  Pure MIT, header only.
// Kept apart from the other orchestrators because the one kernel with grf_size<256> (iq_gemm_f16_b70.hpp) must be alone in its
// translation unit and must not touch the non-XMX kernels' register allocation: this header includes iq_gemm_f16_b70.hpp and
// iq_dequant_b70.hpp (the dequantizers it reaches) and no other kernel header.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <type_traits>

#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "iq_dequant_b70.hpp"
#include "../../kernels/iq_gemm_f16_b70.hpp"
#include "../../kernels/xe_host_meta_b70.hpp"
#include "../../kernels/xe_shim_tail_m20_b70.hpp"

namespace own::xe_orch::iq_gemm_f16 {

namespace gf = ::own::iq_gemm_f16_b70;
namespace xh = ::own::xe_host_meta;

/// The tile reaches the dequantizers through this policy (the values iq_dequant_f16 writes).  The shim derives its own `Dq` from it
/// (an empty struct in its anonymous namespace), so the kernels keep the names they had when the policy was the shim's.
struct DqBase {
    template <int T>
    static void run(const void* vx, int64_t ibs, float* v, int* off, int tid) {
        ::own::iq_dequant_b70::dq_one<T>(vx, ibs, ::own::iq_dequant_b70::Collect{v, off}, tid);
    }
};

/// The formats iq_gemm_grouped_f16 takes in [N, K] matrices: N and K multiples of 128.
inline bool ok(int t, int64_t N, int64_t K) noexcept {
    return xh::in_iq_gemm(t) && N > 0 && N % 128 == 0 && K > 0 && K % 128 == 0;
}

template <class Dq>
inline sycl::event launch(sycl::queue& q, int t, const sycl::half* x, const uint8_t* const* w, int G, int64_t interleave, float* Y,
                          int64_t ldy, const int32_t* bounds, int64_t max_rows, int64_t N, int64_t K) {
    const auto go = [&](auto type) {
        constexpr int T = decltype(type)::value;
        return gf::launch<T, Dq>(q, x, w, G, interleave, Y, ldy, bounds, max_rows, N, K, xh::iq_row_bytes(T, K));
    };
    switch (t) {
        case 16: return go(std::integral_constant<int, 16>{});
        case 17: return go(std::integral_constant<int, 17>{});
        case 18: return go(std::integral_constant<int, 18>{});
        case 20: return go(std::integral_constant<int, 20>{});
        case 21: return go(std::integral_constant<int, 21>{});
        case 22: return go(std::integral_constant<int, 22>{});
        case 23: return go(std::integral_constant<int, 23>{});
        case 29: return go(std::integral_constant<int, 29>{});
        case 19: return go(std::integral_constant<int, 19>{});
        case 144: return go(std::integral_constant<int, 144>{});
        case 145: return go(std::integral_constant<int, 145>{});
        case 146: return go(std::integral_constant<int, 146>{});
        default: return go(std::integral_constant<int, 42>{});
    }
}

/// G is limited to gf::kMaxGroup (the shim asserts it is the engine's kIqGemmGroup, and gf::kTileRows its kIqGemmTileRows).
template <class Dq>
inline void grouped_f16(sycl::queue& q, void* stream, int t, const uint16_t* X, const void* const* W, int64_t interleave, float* Y,
                        int64_t ldy, const int32_t* bounds, int G, int64_t max_rows, int64_t N, int64_t K) {
    if (G <= 0 || max_rows <= 0) return;
    if (!(ok(t, N, K) && ldy >= N && G <= gf::kMaxGroup && (interleave == 0 || 2 * interleave == N)))
        throw ::own::xe_shim::DeviceError("iq_gemm_grouped_f16: bad arguments");
    const uint8_t* w[gf::kMaxGroup];
    for (int e = 0; e < G; ++e) w[e] = static_cast<const uint8_t*>(W[e]);
    ::own::xe_shim::finish_if_sync(stream, launch<Dq>(q, t, reinterpret_cast<const sycl::half*>(X), w, G, interleave, Y, ldy, bounds,
                                                  max_rows, N, K));
}

/// Stream-aware form (Phase 20): returns before the queue lookup for an empty request.
template <class RT, class Dq>
inline void grouped_f16_on(void* stream, int t, const uint16_t* X, const void* const* W, int64_t interleave, float* Y, int64_t ldy,
                           const int32_t* bounds, int G, int64_t max_rows, int64_t N, int64_t K) {
    if (G <= 0 || max_rows <= 0) return;
    grouped_f16<Dq>(RT::q(stream), stream, t, X, W, interleave, Y, ldy, bounds, G, max_rows, N, K);
}

}  // namespace own::xe_orch::iq_gemm_f16
