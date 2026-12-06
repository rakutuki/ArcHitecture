// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/xmx_gemm.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/matrix_report.hpp"
#include "kernels/xe_orch_xmx_b70.hpp"
namespace archi::kernels {
namespace ox = ::own::xe_orch::xmx;
namespace { sycl::queue& Q(void* s) { return core::Runtime::get().stream(s); } }
namespace { ox::Env env() { return ox::Env{core::Runtime::get().compute(), &matrix_combinations}; } }
bool xmx_available(XmxType t) { return ox::use_xmx(env(), t == XmxType::bf16); }
bool f16_matrix_engines() { return ox::use_xmx(env(), false); }
bool f16_only_matrix_engines() { return ox::f16_only_matrix_engines(env()); }
const char* gemm_path(XmxType t) { return ox::gemm_path(env(), t == XmxType::bf16); }
bool xmx_gemm_ok(const void* X, const void* W, const float* Y, int64_t N, int64_t K, int64_t ldy) noexcept { return ox::xmx_gemm_ok(X, W, Y, N, K, ldy); }
void xmx_gemm(XmxType t, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream, bool accumulate) {
    ox::xmx_gemm(env(), Q(stream), stream, t == XmxType::bf16, X, W, Y, T, N, K, ldy, accumulate);
}
void xmx_gemm_grouped(const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y, const int32_t* bounds, int G, int64_t max_rows, int64_t N, int64_t K, void* stream) {
    ox::xmx_gemm_grouped(env(), Q(stream), stream, X, W, w_stride, Y, bounds, G, max_rows, N, K);
}
void gemm_rows(XmxType t, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream, bool accumulate) {
    ox::gemm_rows(Q(stream), stream, t == XmxType::bf16, X, W, Y, T, N, K, ldy, accumulate);
}
}
