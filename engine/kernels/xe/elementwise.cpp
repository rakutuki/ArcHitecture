// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/elementwise.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_elementwise_b70.hpp"
namespace archi::kernels {
namespace ox = ::own::xe_orch::elementwise;
namespace { sycl::queue& Q(void* s) { return core::Runtime::get().stream(s); } }
void embedding_gather(const uint8_t* codes, const float* scales, const float* offsets, int64_t n, int code_bits, int code_bias, int group_elems, float* out, void* stream) {
    ox::embedding_gather(Q(stream), stream, codes, scales, offsets, n, code_bits, code_bias, group_elems, out);
}
void gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t n_tokens, int64_t h_v, void* stream) { ox::gdn_gate(Q(stream), stream, alpha, dt, ssm_a, gate, n_tokens, h_v); }
void scale_inplace(float* x, int64_t n, float s, void* stream) { ox::scale_inplace(Q(stream), stream, x, n, s); }
void silu_inplace(float* x, int64_t n, void* stream) { ox::silu_inplace(Q(stream), stream, x, n); }
void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream) { ox::rms_norm_weighted(Q(stream), stream, x, w, rows, cols, eps); }
void add_inplace(float* dst, const float* src, int64_t n, void* stream) { ox::add_inplace(Q(stream), stream, dst, src, n); }
void f32_to_bf16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) { ox::f32_to_bf16_bulk(Q(stream), stream, x, y, n); }
void doorbell_ring(uint32_t* d_seq, void* stream) { ox::doorbell_ring(Q(stream), stream, d_seq); }
void doorbell_wait(const uint32_t* d_flag, const uint32_t* d_seq, void* stream) { ox::doorbell_wait(Q(stream), d_flag, d_seq); }
void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream) { ox::copy_from_mapped(Q(stream), dst, src, n); }
void concat_rows(float* dst, const float* a, const float* b, int64_t n, int64_t rows, void* stream) { ox::concat_rows(Q(stream), dst, a, b, n, rows); }
void copy_rows_from_mapped(float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows, const int32_t* count, void* stream) {
    ox::copy_rows_from_mapped(Q(stream), dst, src, rows, width, hit_rows, count);
}
void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out, int32_t* ids_out,
                      float* weights_out, uint32_t* d_seq, void* stream) { ox::doorbell_publish(Q(stream), x, ids, weights, n, k, x_out, ids_out, weights_out, d_seq); }
void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream) { ox::copy_i32_from_mapped(Q(stream), dst, src, n); }
void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) { ox::copy_from_mapped_multi(Q(stream), copies, n); }
}
