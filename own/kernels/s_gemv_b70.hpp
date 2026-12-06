// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/s_gemv_b70.hpp - ArcHitecture Phase 15 Track 3: the production-active S-family GEMVs over quantized
// activations in MIT form: s_gemv_q8k_split (Q8_K, 4/8-bit codes), s_gemv_q8_0_split (Q8_0, 4/8-bit codes) and the S2
// s2_gemv_q8 (Q8_0 activations, 2-bit codes).  One sub-group per output row, sixteen consecutive elements per lane;
// the lane sum is the exact XOR 16->8->4->2->1 tree.  Bit-for-bit (0-ULP) the former s_gemv.cpp /
// s2_gemv.cpp kernels.  No strata/* includes; the bridge owns validation, queue lookup and host waits.
// No FP-contract pragmas, no explicit event dependencies, no host waits, zero resident VRAM.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#include "kernels/m15_common_b70.hpp"

namespace own::s_gemv_b70 {

inline constexpr int kWarp = 32;
inline constexpr int kQ8kBlockBytes = 292;
inline constexpr int kQ8kBlockElems = 256;
inline constexpr int kQ80BlockBytes = 34;
inline constexpr int kQ80BlockElems = 32;

namespace detail {

static constexpr signed char kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline float decode_tbl(int code, int bias, int codebook, const signed char* tbl) {
    if (codebook == 1) return (float) tbl[code & 0x0F];   // Codebook::Iq4Nl
    return (float) (code + bias);                          // the bias is applied to the CODE, in the integer domain
}

inline float q8k_at(const std::uint8_t* x, long long i) {
    const std::uint8_t* blk = x + (i / kQ8kBlockElems) * kQ8kBlockBytes;
    const float d = *(const float*) blk;
    const std::int8_t q = ((const std::int8_t*) (blk + 4))[i % kQ8kBlockElems];
    return d * (float) q;
}

inline float q8_0_at(const std::uint8_t* x, long long i) {
    const std::uint8_t* blk = x + (i / kQ80BlockElems) * kQ80BlockBytes;
    const float d = ::own::m15::f32_from_f16_bits(*(const std::uint16_t*) blk);
    const std::int8_t q = ((const std::int8_t*) (blk + 2))[i % kQ80BlockElems];
    return d * (float) q;
}

template <typename Item>
inline void stage_codebook(const Item& it, signed char* tbl, int tid) {
    if (tid < 16) tbl[tid] = kIq4Nl[tid];
    sycl::group_barrier(it.get_group());
}

// One sub-group per output row over a Q8_K (Q8K) or Q8_0 activation, sixteen consecutive elements per lane.
template <int CODE_BITS, bool Q8K>
inline sycl::event launch_q8_split(sycl::queue& q, const std::uint8_t* x, const std::uint8_t* codes, const float* scales,
                                   const float* offset, float* y, long long n_in, long long n_out, int bias, int codebook,
                                   int group_shift, int has_offset) {
    constexpr int THREADS = 256;
    constexpr int WARPS = THREADS / kWarp;
    const std::size_t groups = (std::size_t) ((n_out + WARPS - 1) / WARPS);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<signed char, 1> tbl(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(groups * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            signed char* t = &tbl[0];
            stage_codebook(it, t, tid);
            const long long o = (long long) it.get_group(0) * WARPS + (long long) sg.get_group_linear_id();
            if (o >= n_out) return;   // uniform over the sub-group
            const int lane = (int) sg.get_local_linear_id();
            constexpr int PER_BYTE = 8 / CODE_BITS;
            const long long n_groups = n_in >> group_shift;
            const std::uint8_t* c = codes + o * (n_in / PER_BYTE);
            const float* s = scales + o * n_groups;
            const float* off = has_offset ? offset + o * n_groups : nullptr;

            float acc[16];
            for (int k = 0; k < 16; ++k) acc[k] = 0.0f;
            constexpr int QE = 16;
            constexpr int QW = 4 * CODE_BITS / 8;              // bytes per four-code word: 1, 2 or 4
            constexpr unsigned MASK = (1u << CODE_BITS) - 1u;
            long long i = (long long) lane * QE;
            for (; i + QE <= n_in; i += kWarp * QE) {
                const long long g = i >> group_shift;
                const float d = s[g];
                const float b = off ? off[g] : 0.0f;
                const std::uint8_t* cp = c + i / PER_BYTE;
                unsigned vw[4];
                for (int k = 0; k < 4; ++k) {
                    if constexpr (QW == 1) vw[k] = cp[k];
                    else if constexpr (QW == 2) vw[k] = *(const std::uint16_t*) (cp + 2 * k);
                    else vw[k] = *(const std::uint32_t*) (cp + 4 * k);
                }
                // all sixteen elements lie in one activation block
                constexpr int blk_elems = Q8K ? kQ8kBlockElems : kQ80BlockElems;
                const std::uint8_t* xb = x + (i / blk_elems) * (Q8K ? kQ8kBlockBytes : kQ80BlockBytes);
                const int xi = (int) (i % blk_elems);
                float xd;
                if constexpr (Q8K) xd = *(const float*) xb;
                else xd = ::own::m15::f32_from_f16_bits(*(const std::uint16_t*) xb);
                const std::int8_t* xq = (const std::int8_t*) (xb + (Q8K ? 4 : 2)) + xi;
                for (int k = 0; k < 16; ++k) {
                    const unsigned v = vw[k >> 2];
                    const float w = decode_tbl((int) ((v >> ((k & 3) * CODE_BITS)) & MASK), bias, codebook, t) * d + b;
                    acc[k] += w * (xd * (float) xq[k]);
                }
            }
            // the last, partial run - at most one per lane
            for (; i < n_in; i += kWarp * QE) {
                for (int k = 0; k < QE && i + k < n_in; ++k) {
                    const long long e = i + k;
                    const long long g = e >> group_shift;
                    const int code = (c[e / PER_BYTE] >> ((int) (e % PER_BYTE) * CODE_BITS)) & MASK;
                    acc[0] += (decode_tbl(code, bias, codebook, t) * s[g] + (off ? off[g] : 0.0f)) *
                              (Q8K ? q8k_at(x, e) : q8_0_at(x, e));
                }
            }
            float a = (((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))) +
                      (((acc[8] + acc[9]) + (acc[10] + acc[11])) + ((acc[12] + acc[13]) + (acc[14] + acc[15])));
            a = ::own::m15::warp_sum32(sg, a);
            if (lane == 0) y[o] = a;
        });
    });
}

template <bool Q8K>
inline sycl::event dispatch_q8_split(sycl::queue& q, const std::uint8_t* x, const std::uint8_t* codes, const float* scales,
                                     const float* offset, float* y, long long n_in, long long n_out,
                                     const ::own::m15::SFormPod& form) {
    int gs = 0;
    while ((1 << gs) < form.group_elems) ++gs;
    const int ho = form.has_offset ? 1 : 0;
    // the bridge has validated code_bits (4 or 8) and group_elems; anything else returns an empty event
    switch (form.code_bits) {
        case 4: return launch_q8_split<4, Q8K>(q, x, codes, scales, offset, y, n_in, n_out, form.code_bias, form.codebook_id, gs, ho);
        case 8: return launch_q8_split<8, Q8K>(q, x, codes, scales, offset, y, n_in, n_out, form.code_bias, form.codebook_id, gs, ho);
        default: return sycl::event{};
    }
}

}  // namespace detail

// ceil(log2(group_elems)), as the bridge's power-of-two check uses it
inline int shift_of(int group_elems) {
    int s = 0;
    while ((1 << s) < group_elems) ++s;
    return s;
}

// Q8_K activation (292 B / 256 elements), code_bits 4 or 8
inline sycl::event launch_q8k_split(sycl::queue& q, const std::uint8_t* x_q8k, const std::uint8_t* codes,
                                    const float* scales, const float* offset, float* y, long long n_in, long long n_out,
                                    const ::own::m15::SFormPod& form) {
    return detail::dispatch_q8_split<true>(q, x_q8k, codes, scales, offset, y, n_in, n_out, form);
}

// Q8_0 activation (34 B / 32 elements), code_bits 4 or 8
inline sycl::event launch_q8_0_split(sycl::queue& q, const std::uint8_t* x_q8_0, const std::uint8_t* codes,
                                     const float* scales, const float* offset, float* y, long long n_in,
                                     long long n_out, const ::own::m15::SFormPod& form) {
    return detail::dispatch_q8_split<false>(q, x_q8_0, codes, scales, offset, y, n_in, n_out, form);
}

// S2 (2-bit, bias -1, 64-element groups) over Q8_0 activations: one work-group of threads_per_row work-items per row,
// one code byte (four elements) per step, reduced by a fixed tree over local memory.
inline sycl::event launch_s2_gemv_q8(sycl::queue& q, const std::uint8_t* act, const std::uint8_t* codes,
                                     const float* scales, float* y, long long n_in, long long n_out,
                                     int threads_per_row) {
    constexpr int QK = 64;
    constexpr int QK8_0 = 32;
    const long long ni = n_in;
    const int tpr = threads_per_row;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(sycl::range<1>((std::size_t) tpr), h);
        h.parallel_for(sycl::nd_range<1>((std::size_t) n_out * tpr, tpr), [=](sycl::nd_item<1> it) {
            const long long o = (long long) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const long long n_quads = ni / 4;
            const std::uint8_t* c = codes + o * n_quads;
            const float* s = scales + o * (ni / QK);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (long long q4 = tid; q4 < n_quads; q4 += tpr) {
                const std::uint8_t byte = c[q4];
                const float d = s[q4 >> 4];
                const std::uint8_t* blk = act + ((q4 * 4) / QK8_0) * 34;
                const float dx = ::own::m15::f32_from_f16_bits((std::uint16_t) (blk[0] | (blk[1] << 8)));
                const std::int8_t* xq = reinterpret_cast<const std::int8_t*>(blk + 2);
                const int off = (int) ((q4 * 4) % QK8_0);
                const float w0 = (float) ((int) (byte & 3) - 1) * d;
                const float w1 = (float) ((int) ((byte >> 2) & 3) - 1) * d;
                const float w2 = (float) ((int) ((byte >> 4) & 3) - 1) * d;
                const float w3 = (float) ((int) ((byte >> 6) & 3) - 1) * d;
                a0 += w0 * ((float) xq[off + 0] * dx);
                a1 += w1 * ((float) xq[off + 1] * dx);
                a2 += w2 * ((float) xq[off + 2] * dx);
                a3 += w3 * ((float) xq[off + 3] * dx);
            }
            partial[tid] = (a0 + a1) + (a2 + a3);
            sycl::group_barrier(it.get_group());
            for (int step = tpr / 2; step > 0; step >>= 1) {
                if (tid < step) partial[tid] += partial[tid + step];
                sycl::group_barrier(it.get_group());
            }
            if (tid == 0) y[o] = partial[0];
        });
    });
}

}  // namespace own::s_gemv_b70
