// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/native_mmvq.hpp"
#include "archi/kernels/iq_kernels.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_native_mmvq_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"

namespace archi::kernels::m15_mmvq_ext {
void mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, bool multi_exact, void* stream);
bool mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out, int ncols,
               bool multi_exact, void* stream);
}
namespace archi::kernels {
namespace {
namespace xo = ::own::xe_orch::native_mmvq;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
static_assert(::own::xe_host_meta::kTypeQ6KRows == kNativeQ6KRows && ::own::xe_host_meta::kTypeQ8Rows == kNativeQ8Rows, "own/ type ids");
constexpr bool kMultiExact = true;

struct Api {
    static void ext(int t, const void* w, const void* x, float* y, int ni, int no, int nc, void* s) { m15_mmvq_ext::mmvq(t, w, x, y, ni, no, nc, kMultiExact, s); }
    static bool ext_pair(int t, const void* a, const void* b, const void* x, float* y1, float* y2, int ni, int no, int nc, void* s) { return m15_mmvq_ext::mmvq_pair(t, a, b, x, y1, y2, ni, no, nc, kMultiExact, s); }
    static void mmvq5(int t, const void* w, const void* x, float* y, int ni, int no, int nc, void* s) { xo::mmvq5(RT::q(s), s != nullptr, t, w, x, y, ni, no, nc); }
    static bool pair5(int t, const void* a, const void* b, const void* x, float* y1, float* y2, int ni, int no, int nc, void* s) { return xo::mmvq5_pair(RT::q(s), s != nullptr, t, a, b, x, y1, y2, ni, no, nc); }
    static void iq(int t, const void* w, const void* x, float* y, int ni, int no, int nc, void* s) { iq_mmvq(t, w, x, y, ni, no, nc, s); }
};
}
std::size_t native_q8_1_bytes(int n_in, int ncols) { return ::own::xe_host_meta::q8_1_bytes(n_in, ncols); }
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) { xo::quantize_q8_1(RT::q(stream), stream != nullptr, x, x_q8_1, n_in, ncols); }
void native_quantize_q8_1_rows(const float* x, void* x_q8_1, int n_in, int64_t rows, void* stream) { xo::quantize_q8_1_rows(RT::q(stream), stream != nullptr, x, x_q8_1, n_in, rows); }
void native_swiglu_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream) { xo::swiglu_q8_1(RT::q(stream), stream != nullptr, gate, up, x_q8_1, n_in, ncols); }

void native_q5_k_f32(const void* w, const float* x, void* xq, float* y, int n_in, int n_out, int ncols, void* s) {
    xo::validate_f32_args(s != nullptr, n_in, 256, n_out, ncols, w, x, xq, y);
    native_quantize_q8_1(x, xq, n_in, ncols, s);
    native_mmvq(13, w, xq, y, n_in, n_out, ncols, s);
}
bool native_q6_k_rows_ok(int n_in) noexcept { return ::own::xe_host_meta::q6_k_rows_ok(n_in); }
bool native_q8_0_rows_ok(int n_in) noexcept { return ::own::xe_host_meta::q8_0_rows_ok(n_in); }
bool native_mmvq_supported(int ggml_type) noexcept { return ::own::xe_host_meta::mmvq_supported(ggml_type); }
std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) { return ::own::xe_host_meta::mmvq_weight_bytes(ggml_type, n_in, n_out); }
bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out, int ncols, void* stream) {
    return xo::dispatch_pair<Api>(ggml_type, w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream);
}
bool native_mmvq_pair2(int type1, const void* w1, int n_out1, int type2, const void* w2, int n_out2, const void* x_q8_1, float* y1, float* y2, int n_in, int ncols, void* stream) {
    return xo::mmvq_pair2(RT::q(stream), stream != nullptr, type1, w1, n_out1, type2, w2, n_out2, x_q8_1, y1, y2, n_in, ncols);
}
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    xo::dispatch<Api>(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}
}
