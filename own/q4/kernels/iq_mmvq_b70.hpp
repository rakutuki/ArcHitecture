// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/iq_mmvq_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// Derived from llama.cpp's vecdotq.cuh / dequantize.cuh / quantize.cu (MIT, (c) 2023-2026 The ggml authors) through the
// engine's Xe port; the block layouts and codebooks are own/kernels/iq_ggml_grids_mit.hpp's.
//
// own/kernels/iq_mmvq_b70.hpp - ArcHitecture Phase 15 Track 1: iq_mmvq - one row of a 20-type weight matrix against up to 8
// q8_1 columns a pass (launch_mmvq_n, NC = 1..8), the columns taken 8 at a time past 8.  Header only (SYCL 2020).
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#include "iq_dot_b70.hpp"

namespace own::iq_mmvq_b70 {

using namespace own::iq_dot_b70;

template<int TY, int NC>
sycl::event launch_mmvq_n(sycl::queue& q, const uint8_t* w, size_t row_bytes, const block_q8_1* x, float* y, int n_in,
                          int n_out) {
    const size_t groups = (size_t) ((n_out + 3) / 4);
    return q.parallel_for(sycl::nd_range<1>(groups * 4 * kWarp, 4 * kWarp),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int row = (int) it.get_group(0) * 4 + (int) sg.get_group_linear_id();
        if (row >= n_out) return;
        const int lane = (int) sg.get_local_linear_id();
        const int nb = n_in / Fmt<TY>::qk;
        float s[NC];
        row_dot_multi<TY, NC>(sg, w + (size_t) row * row_bytes, x, (size_t) (n_in / 32), nb, lane, s);
        if (lane == 0)
            for (int c = 0; c < NC; ++c) y[(size_t) c * n_out + row] = s[c];
    });
}

// up to 8 columns in one pass, the count exact (upstream 2715a752: 3, 5, 6 and 7 took two or three passes); 8 at a
// time past 8 (the verify window takes up to 8 tokens)
template<int TY>
sycl::event launch_mmvq(sycl::queue& q, const uint8_t* w, size_t row_bytes, const block_q8_1* x, float* y, int n_in,
                        int n_out, int ncols) {
    sycl::event e;
    for (int c0 = 0; c0 < ncols;) {
        const int n = ncols - c0;
        const block_q8_1* xc = x + (size_t) c0 * (n_in / 32);
        float* yc = y + (size_t) c0 * n_out;
        const int take = n >= 8 ? 8 : n;
        switch (take) {
            case 8: e = launch_mmvq_n<TY, 8>(q, w, row_bytes, xc, yc, n_in, n_out); break;
            case 7: e = launch_mmvq_n<TY, 7>(q, w, row_bytes, xc, yc, n_in, n_out); break;
            case 6: e = launch_mmvq_n<TY, 6>(q, w, row_bytes, xc, yc, n_in, n_out); break;
            case 5: e = launch_mmvq_n<TY, 5>(q, w, row_bytes, xc, yc, n_in, n_out); break;
            case 4: e = launch_mmvq_n<TY, 4>(q, w, row_bytes, xc, yc, n_in, n_out); break;
            case 3: e = launch_mmvq_n<TY, 3>(q, w, row_bytes, xc, yc, n_in, n_out); break;
            case 2: e = launch_mmvq_n<TY, 2>(q, w, row_bytes, xc, yc, n_in, n_out); break;
            default: e = launch_mmvq_n<TY, 1>(q, w, row_bytes, xc, yc, n_in, n_out);
        }
        c0 += take;
    }
    return e;
}

/// The 20 types iq_mmvq takes.  Returns false (nothing launched) for another type; `e` is the last pass's event.
inline bool dispatch_iq_mmvq(sycl::queue& q, int t, const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in,
                             int n_out, int ncols, sycl::event& e) {
    switch (t) {
        case 16: e = launch_mmvq<16>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 17: e = launch_mmvq<17>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 18: e = launch_mmvq<18>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 20: e = launch_mmvq<20>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 21: e = launch_mmvq<21>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 22: e = launch_mmvq<22>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 23: e = launch_mmvq<23>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 29: e = launch_mmvq<29>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 19: e = launch_mmvq<19>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 42: e = launch_mmvq<42>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 12: e = launch_mmvq<12>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 13: e = launch_mmvq<13>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 7: e = launch_mmvq<7>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 8: e = launch_mmvq<8>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 6: e = launch_mmvq<6>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 2: e = launch_mmvq<2>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 3: e = launch_mmvq<3>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 144: e = launch_mmvq<144>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 145: e = launch_mmvq<145>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        case 146: e = launch_mmvq<146>(q, W, rb, X, y, n_in, n_out, ncols); return true;
        default: return false;
    }
}

}  // namespace own::iq_mmvq_b70
