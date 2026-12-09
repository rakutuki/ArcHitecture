// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_elementwise_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/kernels/xe_orch_elementwise_b70.hpp - ArcHitecture Phase 18 Batch 2D: the host-side orchestration of the Xe elementwise,
// mapped-copy, bf16 and doorbell entry points (argument checks, the wait-unless-streamed rule, the launches), free of any engine
// header.  Pure MIT, header only (SYCL 2020).  Includes exactly the kernel headers the old elementwise.cpp did.
#pragma once

#include <sycl/sycl.hpp>

#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "../../kernels/m16_common_b70.hpp"
#include "../../kernels/elementwise_b70.hpp"
#include "decode_ops_b70.hpp"
#include "head_embed_ple_b70.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace own::xe_orch::elementwise {

namespace eb = ::own::elementwise_b70;
namespace sh = ::own::xe_shim;

inline bool aligned16(const void* p) { return ((uintptr_t) p & 15) == 0; }

inline void embedding_gather(sycl::queue& q, void* st, const uint8_t* codes, const float* scales, const float* offsets, int64_t n,
                             int code_bits, int code_bias, int group_elems, float* out) {
    if (n <= 0) return;
    if ((code_bits != 2 && code_bits != 4 && code_bits != 8) || group_elems <= 0)
        throw sh::DeviceError("invalid packed embedding geometry");
    sh::finish_if_sync(st, eb::embedding_gather_b70(q, codes, scales, offsets, n, code_bits, code_bias, group_elems, out));
}

inline void gdn_gate(sycl::queue& q, void* st, const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t n_tokens,
                     int64_t h_v) {
    if (n_tokens <= 0) return;
    if (h_v <= 0 || n_tokens > std::numeric_limits<int64_t>::max() / h_v) throw sh::DeviceError("invalid gate dimensions");
    sh::finish_if_sync(st, eb::gdn_gate_b70(q, alpha, dt, ssm_a, gate, n_tokens, h_v));
}

inline void scale_inplace(sycl::queue& q, void* st, float* x, int64_t n, float s) {
    if (n > 0) sh::finish_if_sync(st, eb::scale_inplace_b70(q, x, n, s));
}

inline void silu_inplace(sycl::queue& q, void* st, float* x, int64_t n) {
    if (n > 0) sh::finish_if_sync(st, eb::silu_inplace_b70(q, x, n));
}

inline void rms_norm_weighted(sycl::queue& q, void* st, float* x, const float* w, int64_t rows, int64_t cols, float eps) {
    if (rows <= 0) return;
    if (cols <= 0 || rows > std::numeric_limits<int64_t>::max() / cols) throw sh::DeviceError("invalid RMS dimensions");
    sh::finish_if_sync(st, eb::rms_norm_weighted_b70(q, x, w, rows, cols, eps));
}

inline void add_inplace(sycl::queue& q, void* st, float* dst, const float* src, int64_t n) {
    if (n > 0) sh::finish_if_sync(st, eb::add_inplace_b70(q, dst, src, n));
}

inline void f32_to_bf16_bulk(sycl::queue& q, void* st, const float* x, uint16_t* y, int64_t n) {
    if (n > 0) sh::finish_if_sync(st, ::own::decode_ops_b70::f32_to_bf16_bulk_b70(q, x, y, n));
}

// *seq += 1, read and incremented in memory so a captured graph advances it on every replay
inline void doorbell_ring(sycl::queue& q, void* st, uint32_t* d_seq) {
    if (d_seq != nullptr) sh::finish_if_sync(st, eb::doorbell_ring_b70(q, d_seq));
}

// spins until the host's flag equals the ring (unbounded, as in CUDA); never waited on by the host here
inline void doorbell_wait(sycl::queue& q, const uint32_t* d_flag, const uint32_t* d_seq) {
    if (d_flag != nullptr && d_seq != nullptr) eb::doorbell_wait_b70(q, d_flag, d_seq);
}

inline void copy_from_mapped(sycl::queue& q, float* dst, const float* src, int64_t n) {
    if (n <= 0) return;
    if ((n & 3) != 0 || !aligned16(dst) || !aligned16(src))
        throw sh::DeviceError("copy_from_mapped: n must be a multiple of 4 and both pointers 16-byte aligned");
    ::own::head_embed_ple_b70::copy_from_mapped_b70(q, dst, src, n);
}

inline void concat_rows(sycl::queue& q, float* dst, const float* a, const float* b, int64_t n, int64_t rows) {
    if (n <= 0 || rows <= 0) return;
    if ((n & 3) != 0 || !aligned16(dst) || !aligned16(a) || !aligned16(b))
        throw sh::DeviceError("concat_rows: n must be a multiple of 4 and the pointers 16-byte aligned");
    eb::concat_rows_b70(q, dst, a, b, n, rows);
}

// the CPU rows of a verify window, +0.0 for the rows the GPU plan computes itself (hit_rows[0, *count))
inline void copy_rows_from_mapped(sycl::queue& q, float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows,
                                  const int32_t* count) {
    if (rows <= 0) return;
    if ((width & 3) != 0 || !aligned16(dst) || !aligned16(src))
        throw sh::DeviceError("copy_rows_from_mapped: width must be a multiple of 4 and both pointers 16-byte aligned");
    ::own::decode_ops_b70::copy_rows_from_mapped_b70(q, dst, src, rows, width, hit_rows, count);
}

// the routing payload and its ring in one kernel: copy, fence, then the increment the host polls
inline void doorbell_publish(sycl::queue& q, const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k,
                             float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq) {
    if (k > 1024) throw sh::DeviceError("doorbell_publish: k too large");
    ::own::decode_ops_b70::doorbell_publish_b70(q, x, ids, weights, n, k, x_out, ids_out, weights_out, d_seq);
}

inline void copy_i32_from_mapped(sycl::queue& q, int32_t* dst, const int32_t* src, int64_t n) {
    if (n > 0) ::own::decode_ops_b70::copy_i32_from_mapped_b70(q, dst, src, n);   // aligned or not
}

/// The draft graphs' inputs from mapped memory in one launch; `C` is any {dst, src, words} record (the engine's MappedCopy).
template <class C>
inline void copy_from_mapped_multi(sycl::queue& q, const C* copies, int n) {
    if (n <= 0) return;
    if (n > 8) throw sh::DeviceError("copy_from_mapped_multi: at most 8 copies");
    int64_t most = 0;
    for (int i = 0; i < n; ++i) most = copies[i].words > most ? copies[i].words : most;
    const int64_t units = (most + 3) / 4;
    const size_t bx = (size_t) std::clamp<int64_t>((units + 255) / 256, 1, 32);
    eb::MappedCopyArgs args[8];
    for (int i = 0; i < n; ++i) {
        args[i].dst = copies[i].dst;
        args[i].src = copies[i].src;
        args[i].words = copies[i].words;
    }
    eb::copy_from_mapped_multi_b70(q, args, n, bx);
}

}  // namespace own::xe_orch::elementwise
