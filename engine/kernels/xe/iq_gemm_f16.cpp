// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/iq_kernels.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_iq_gemm_f16_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
namespace {
namespace og = ::own::xe_orch::iq_gemm_f16;
static_assert(og::gf::kMaxGroup == kIqGemmGroup && og::gf::kTileRows == kIqGemmTileRows, "own/'s grouped product takes the engine's group and tile sizes");
struct Dq : og::DqBase {};
}
bool iq_gemm_grouped_ok(int t, int64_t N, int64_t K) noexcept { return og::ok(t, N, K); }
void iq_gemm_grouped_f16(int t, const uint16_t* X, const void* const* W, int64_t interleave, float* Y, int64_t ldy, const int32_t* bounds,
                         int G, int64_t max_rows, int64_t N, int64_t K, void* stream) {
    og::grouped_f16_on<::own::xe_orch::tail::Rt<core::Runtime>, Dq>(stream, t, X, W, interleave, Y, ldy, bounds, G, max_rows, N, K);
}
}
