// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/bf16_gemv_ext_b70.hpp - ArcHitecture Phase 16 Track K3: the matrix-vector kernels of src/kernels/xe/bf16_gemv.cpp
// that bf16_gemv_b70.hpp does not carry, for the Arc Pro B70 (Xe2): the BF16 x BF16 GEMV (naive, warp-per-row, and the
// threads_per_row tree), the FP32 x {BF16, FP32} mmvf launcher (ggml-cuda's mmvf at llama.cpp 3cf03257; MIT License, Copyright
// (c) 2023-2026 The ggml authors) and the 16 x 16 tiled FP32 GEMM.  Header only (SYCL 2020), zero strata/* or src/* includes
// (bf16 -> f32 is a shift, written out), the accumulation order of every kernel is the engine's, so the outputs are its bits
// (0-ULP).  No `#pragma clang fp` (Track K3 rule).
//
// Warp sums are xor butterflies: lane 0 adds the same partial sums in the same order as CUDA's shuffle-down tree.  The kernels
// return the event; the caller finishes the queue when it has no stream.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace own::bf16_gemv_ext_b70 {

constexpr int kThreads = 256;
constexpr int kWarp = 32;

inline float f32_from_bf16(uint16_t h) {
    const uint32_t i = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &i, 4);
    return f;
}

inline float warp_sum(const sycl::sub_group& sg, float v) {
    for (int off = 16; off > 0; off >>= 1) v += sycl::permute_group_by_xor(sg, v, off);
    return v;
}

// one work-item per output row
inline sycl::event launch_naive_b70(sycl::queue& q, const uint16_t* x, const uint16_t* w, float* y, int64_t n_in,
                                    int64_t n_out) {
    return q.parallel_for(sycl::range<1>((size_t) n_out), [=](sycl::id<1> id) {
        const int64_t o = (int64_t) id[0];
        const uint16_t* row = w + o * n_in;
        float acc = 0.0f;
        for (int64_t i = 0; i < n_in; ++i) acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
        y[o] = acc;
    });
}

// one sub-group per row, coalesced: consecutive lanes read consecutive weights
inline sycl::event launch_warp_b70(sycl::queue& q, const uint16_t* x, const uint16_t* w, float* y, int64_t n_in,
                                   int64_t n_out) {
    const int warps = kThreads / kWarp;
    const size_t groups = (size_t) ((n_out + warps - 1) / warps);
    return q.parallel_for(sycl::nd_range<1>(groups * kThreads, kThreads),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t o = (int64_t) it.get_group(0) * warps + (int64_t) sg.get_group_linear_id();
        if (o >= n_out) return;
        const int lane = (int) sg.get_local_linear_id();
        const uint16_t* row = w + o * n_in;
        float acc = 0.0f;
        for (int64_t i = lane; i < n_in; i += kWarp) acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
        acc = warp_sum(sg, acc);
        if (lane == 0) y[o] = acc;
    });
}

// bf16_gemv_split with threads_per_row a power of two other than 32: a work-group a row, a tree in local memory
inline sycl::event launch_split_tree_b70(sycl::queue& q, const uint16_t* x, const uint16_t* w, float* y, int64_t n_in,
                                         int64_t n_out, int tpr) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> scratch(sycl::range<1>((size_t) tpr), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_out * tpr, tpr), [=](sycl::nd_item<1> it) {
            const int64_t o = (int64_t) it.get_group(0);
            const int t = (int) it.get_local_id(0);
            const uint16_t* row = w + o * n_in;
            float acc = 0.0f;
            for (int64_t i = t; i < n_in; i += tpr) acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
            // a tree in local memory, as CUDA's shared-memory tree
            scratch[t] = acc;
            sycl::group_barrier(it.get_group());
            for (int off = tpr >> 1; off > 0; off >>= 1) {
                if (t < off) scratch[t] += scratch[t + off];
                sycl::group_barrier(it.get_group());
            }
            if (t == 0) y[o] = scratch[0];
        });
    });
}

// Aux: one more work-group, after the n_out rows, computes the 1-row product of the same x with w_aux into y_aux[k * ldy_aux]
struct MmvfAux {
    const uint16_t* w = nullptr;
    float* y = nullptr;
    int64_t ldy = 0;
};

// ggml-cuda mmvf: work-group size chosen for the fewest pair iterations, two ordered FMAs per pair, a warp sum, and for more than
// one warp a second warp sum over 32 partials (zero beyond the warp count).  EXACT: n_tok is NT, else the first n_tok of NT rows.
// W: uint16_t for BF16 weights, float for F32 ones.
template <int BLOCK_SIZE, int NT, bool EXACT = false, class W = uint16_t>
sycl::event launch_mmvf_b70(sycl::queue& q, const float* x, int64_t ldx, const W* w, float* y, int64_t ldy, int n_in,
                            int64_t n_out, int n_tok_arg, MmvfAux aux = {}) {
    const int n_tok = EXACT ? NT : n_tok_arg;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(sycl::range<1>(NT * 32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (n_out + (aux.w ? 1 : 0)) * BLOCK_SIZE, BLOCK_SIZE),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0);
            const size_t rowi = it.get_group(0);
            const bool is_aux = (int64_t) rowi == n_out;
            const W* row = w + rowi * n_in;
            if constexpr (std::is_same_v<W, uint16_t>)
                if (is_aux && aux.w != nullptr) row = aux.w;   // the extra row exists only with aux.w
            if constexpr (BLOCK_SIZE > 32) {
                if (t < 32)
                    for (int k = 0; k < NT; ++k) partials[k * 32 + t] = 0.0f;
                sycl::group_barrier(it.get_group());
            }
            float acc[NT];
            for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
            for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                float w0, w1;
                if constexpr (std::is_same_v<W, uint16_t>) {
                    const uint32_t weight = reinterpret_cast<const uint32_t*>(row)[pair];
                    w0 = f32_from_bf16((uint16_t) weight);
                    w1 = f32_from_bf16((uint16_t) (weight >> 16));
                } else {
                    const sycl::float2 weight = reinterpret_cast<const sycl::float2*>(row)[pair];
                    w0 = weight.x();
                    w1 = weight.y();
                }
                for (int k = 0; k < NT; ++k) {
                    if (k < n_tok) {
                        const float* xin = x + (size_t) k * ldx + 2 * (size_t) pair;
                        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
                        acc[k] = sycl::fma(w0, xin[0], acc[k]);
                        acc[k] = sycl::fma(w1, xin[1], acc[k]);
                    }
                }
            }
            for (int k = 0; k < NT; ++k) acc[k] = warp_sum(sg, acc[k]);
            if constexpr (BLOCK_SIZE > 32) {
                // All lanes have the same reduced value; one store avoids a same-value local-memory race.
                if ((t & 31) == 0)
                    for (int k = 0; k < NT; ++k) partials[k * 32 + t / 32] = acc[k];
                sycl::group_barrier(it.get_group());
                if (t < 32)
                    for (int k = 0; k < NT; ++k) acc[k] = warp_sum(sg, partials[k * 32 + t]);
            }
            if (t == 0)
                for (int k = 0; k < NT; ++k)
                    if (k < n_tok) {
                        if (is_aux) aux.y[(size_t) k * aux.ldy] = acc[k];
                        else y[(size_t) k * ldy + rowi] = acc[k];
                    }
        });
    });
}

// The work-group size of the mmvf launch: the fewest pair iterations (32 .. 256 in steps of 32)
inline int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

// FP32 weights (x FP32 activations): the engine's switch over the block size, NT = 1 (single row) or 8 (up to 8 rows)
template <int NT>
sycl::event f32_mmvf_dispatch_b70(sycl::queue& q, const float* x, int64_t ldx, const float* w, float* y, int64_t ldy,
                                  int n_in, int64_t n_out, int n_tok) {
    switch (mmvf_block_size(n_in)) {
        case 32: return launch_mmvf_b70<32, NT>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
        case 64: return launch_mmvf_b70<64, NT>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
        case 96: return launch_mmvf_b70<96, NT>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
        case 128: return launch_mmvf_b70<128, NT>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
        case 160: return launch_mmvf_b70<160, NT>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
        case 192: return launch_mmvf_b70<192, NT>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
        case 224: return launch_mmvf_b70<224, NT>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
        default: return launch_mmvf_b70<256, NT>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
    }
}

// f32_gemm_rows: 16 x 16 outputs a work-group, K 16 a step through local memory: work-item (i, j) loads the step's value of token
// row i and of output row j, then sums token i against output j (rows padded by one against bank conflicts)
inline sycl::event f32_gemm_rows_b70(sycl::queue& q, const float* x, int64_t ldx, const float* w, float* y, int64_t ldy,
                                     int64_t n_in, int64_t n_out, int64_t n_tok) {
    constexpr int TS = 16;
    const size_t gt = (size_t) ((n_tok + TS - 1) / TS) * TS, go = (size_t) ((n_out + TS - 1) / TS) * TS;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> xs(sycl::range<2>(TS, TS + 1), h), ws(sycl::range<2>(TS, TS + 1), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(gt, go), sycl::range<2>(TS, TS)), [=](sycl::nd_item<2> it) {
            const int li = (int) it.get_local_id(0), lj = (int) it.get_local_id(1);
            const int64_t t = (int64_t) it.get_global_id(0), o = (int64_t) it.get_global_id(1);
            const int64_t wrow = (int64_t) it.get_group(1) * TS + li;
            float acc = 0.0f;
            for (int64_t k0 = 0; k0 < n_in; k0 += TS) {
                const int64_t k = k0 + lj;
                xs[li][lj] = t < n_tok && k < n_in ? x[t * ldx + k] : 0.0f;
                ws[li][lj] = wrow < n_out && k < n_in ? w[wrow * n_in + k] : 0.0f;
                sycl::group_barrier(it.get_group());
                for (int kk = 0; kk < TS; ++kk) acc = sycl::fma(xs[li][kk], ws[lj][kk], acc);
                sycl::group_barrier(it.get_group());
            }
            if (t < n_tok && o < n_out) y[t * ldy + o] = acc;
        });
    });
}

}  // namespace own::bf16_gemv_ext_b70
