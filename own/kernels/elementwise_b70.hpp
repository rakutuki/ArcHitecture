// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/elementwise_b70.hpp - ArcHitecture Phase 16 Track K1: the remaining SYCL device kernels of
// src/kernels/xe/elementwise.cpp (the packed-embedding gather, the gdn gate, the in-place scale / silu / add, the weighted
// RMS norm, the doorbell ring and wait, concat_rows and the multi mapped copy).  Header only (SYCL 2020).
// Every kernel is the engine's, expression for expression: the packed-row format's `product + offset` is two roundings
// (the engine builds with -ffp-contract=off), the RMS norm reduces with reduce_over_group over 128 work-items, the doorbell
// reads are a volatile load followed by a system-scope acquire fence.  OWN=1 and the verbatim m16_legacy bodies
// (m16_xe_legacy_elementwise.cpp) give the same bits (0-ULP).  Every function only submits and returns its event.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace own::elementwise_b70 {

// elementwise.hpp's MappedCopy, without the engine's header
struct MappedCopyArgs {
    void* dst = nullptr;
    const void* src = nullptr;
    int64_t words = 0;
};
struct MappedCopies {
    MappedCopyArgs c[8];
};

namespace detail {

// 16 bytes in one read across PCIe from mapped host memory: through sycl::float4 NVPTX splits the read in two
using f32x4 = float __attribute__((ext_vector_type(4)));

inline uint32_t read_host(const uint32_t* p) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p);
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    return v;
}
// *p += 1, with one fence between the load and the store
inline void bump_host(uint32_t* p) {
    volatile uint32_t* v = p;
    const uint32_t n = *v + 1u;
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    *v = n;
}

}  // namespace detail

inline sycl::event embedding_gather_b70(sycl::queue& q, const uint8_t* codes, const float* scales, const float* offsets,
                                        int64_t n, int code_bits, int code_bias, int group_elems, float* out) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> index) {
        const int64_t i = index[0];
        const int per_byte = 8 / code_bits;
        const unsigned mask = (1u << code_bits) - 1u;
        const int code = (codes[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
        const float product = static_cast<float>(code + code_bias) * scales[i / group_elems];
        // the packed-row format's rounding: the product is rounded before the offset is added
        out[i] = product + (offsets ? offsets[i / group_elems] : 0.0f);
    });
}

inline sycl::event gdn_gate_b70(sycl::queue& q, const float* alpha, const float* dt, const float* ssm_a, float* gate,
                                int64_t n_tokens, int64_t h_v) {
    return q.parallel_for(sycl::range<1>(n_tokens * h_v), [=](sycl::id<1> index) {
        const int64_t i = index[0], h = i % h_v;
        const float x = alpha[i] + dt[h];
        gate[i] = (x > 20.0f ? x : sycl::log1p(sycl::exp(x))) * ssm_a[h];
    });
}

inline sycl::event scale_inplace_b70(sycl::queue& q, float* x, int64_t n, float s) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { x[i] *= s; });
}

inline sycl::event silu_inplace_b70(sycl::queue& q, float* x, int64_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        // The negative branch avoids overflow
        const float v = x[i];
        const float e = sycl::exp(-sycl::fabs(v));
        x[i] = v >= 0.0f ? v / (1.0f + e) : (v * e) / (1.0f + e);
    });
}

inline sycl::event rms_norm_weighted_b70(sycl::queue& q, float* x, const float* w, int64_t rows, int64_t cols, float eps) {
    constexpr size_t local = 128;
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(rows * local), sycl::range<1>(local)), [=](sycl::nd_item<1> item) {
            const int64_t row = item.get_group_linear_id(), lane = item.get_local_linear_id();
            float sum = 0.0f;
            for (int64_t col = lane; col < cols; col += local) {
                const float v = x[row * cols + col];
                sum += v * v;
            }
            sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(cols) + eps);
            for (int64_t col = lane; col < cols; col += local) {
                const int64_t i = row * cols + col;
                x[i] = (w ? x[i] * w[col] : x[i]) * inv;
            }
        });
}

inline sycl::event add_inplace_b70(sycl::queue& q, float* dst, const float* src, int64_t n) {
    return q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { dst[i] += src[i]; });
}

// *seq += 1, read and incremented in memory so a captured graph advances it on every replay
inline sycl::event doorbell_ring_b70(sycl::queue& q, uint32_t* d_seq) {
    return q.single_task([=] {
        detail::bump_host(d_seq);
    });
}

// Spins until the host's flag equals the ring.  Unbounded, as in CUDA.
inline sycl::event doorbell_wait_b70(sycl::queue& q, const uint32_t* d_flag, const uint32_t* d_seq) {
    return q.single_task([=] {
        const uint32_t want = detail::read_host(d_seq);
        while (detail::read_host(d_flag) != want) {
        }
    });
}

// `rows` work-groups of 256, n a multiple of 4, every pointer 16-byte aligned
inline sycl::event concat_rows_b70(sycl::queue& q, float* dst, const float* a, const float* b, int64_t n, int64_t rows) {
    const int64_t n4 = n / 4;
    return q.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
        const int64_t row = (int64_t) it.get_group(0);
        detail::f32x4* d = reinterpret_cast<detail::f32x4*>(dst + row * 2 * n);
        const detail::f32x4* sa = reinterpret_cast<const detail::f32x4*>(a + row * n);
        const detail::f32x4* sb = reinterpret_cast<const detail::f32x4*>(b + row * n);
        for (int64_t i = (int64_t) it.get_local_id(0); i < n4; i += 256) {
            d[i] = sa[i];
            d[n4 + i] = sb[i];
        }
    });
}

// up to 8 copies from mapped memory in one launch; `bx` work-groups of 256 a copy
inline sycl::event copy_from_mapped_multi_b70(sycl::queue& q, const MappedCopyArgs* copies, int n, size_t bx) {
    MappedCopies a{};
    for (int i = 0; i < n; ++i) a.c[i] = copies[i];
    return q.parallel_for(sycl::nd_range<2>({(size_t) n, bx * 256}, {1, 256}), [=](sycl::nd_item<2> it) {
        const MappedCopyArgs c = a.c[it.get_group(0)];
        const int64_t i0 = (int64_t) it.get_global_id(1), st = (int64_t) it.get_global_range(1);
        if ((c.words & 3) == 0 && ((uintptr_t) c.dst & 15) == 0 && ((uintptr_t) c.src & 15) == 0) {
            const volatile sycl::uint4* s = static_cast<const volatile sycl::uint4*>(c.src);
            sycl::uint4* d = static_cast<sycl::uint4*>(c.dst);
            for (int64_t i = i0; i < c.words / 4; i += st) d[i] = const_cast<const sycl::uint4*>(s)[i];
        } else {
            const volatile int32_t* s = static_cast<const volatile int32_t*>(c.src);
            int32_t* d = static_cast<int32_t*>(c.dst);
            for (int64_t i = i0; i < c.words; i += st) d[i] = s[i];
        }
    });
}

}  // namespace own::elementwise_b70
