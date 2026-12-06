// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/iq_gemm_f16_b70.hpp - ArcHitecture M5-1: iq_gemm_grouped_f16 (the grouped FP16 product with the weights
// still in GGUF blocks, dequantized into local memory a step at a time) for the B70 alone (Xe2, XMX 8 x 16 x 16 FP16,
// sub-group 16, 256 GRF).  Header only (SYCL 2020); included by src/kernels/xe/iq_kernels.cpp after its dequantizers, which
// reach the kernel through the Dq policy: Dq::run<TYPE>(vx, ibs, v, off, tid) is dq_one<TYPE>(vx, ibs, Collect{v, off}, tid).
//
// Y is that of the engine's IqGemmKernel bit for bit: the same tile (WM 256 x WN 128, K 128 a step), the same dequantized
// values in the same local layout, each accumulator taking its mads in k order.  What is new against it:
//   * a sub-group whose 32 rows all lie past the expert's rows (m0 >= rows) takes part in the dequantization and in the
//     barriers and skips its XMX block: no loads of X past the expert (they read the next expert's rows or past the end),
//     no XMX issue for rows nothing stores;
//   * no barrier after the last step (the tile is not read again): dequant -> barrier -> block -> barrier only if
//     another step follows.
// The whole-tile / edge-tile choice stays per work-group (one copy of the loop for each), so every work-item meets the
// same barriers.
//
// B70 rules the kernel follows: a functor with grf_size<256> + sub_group_size<16>; no joint_matrix_prefetch; group_barrier
// only on paths every work-item of the group takes; the matrix code is inside `#if !STRATA_DEVICE_NOT_INTEL`.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>

#ifndef STRATA_DEVICE_NOT_INTEL
#define STRATA_DEVICE_NOT_INTEL 0
#endif

namespace own::iq_gemm_f16_b70 {

constexpr int kMaxGroup = 32;      // the most experts one launch takes (kIqGemmGroup)
constexpr int kTileRows = 256;     // the rows of X a work-group takes (kIqGemmTileRows)

namespace detail {
namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace ix = sycl::ext::intel::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;

// [[maybe_unused]]: the device compiles for other GPUs leave out the code that uses them
[[maybe_unused]] constexpr int GT_M = 8, GT_N = 16, GT_K = 16, G_SGM = 4, G_SGN = 4;
constexpr int G_MS = GT_M * G_SGM, G_NS = GT_N * G_SGN;

struct Ptrs {
    const uint8_t* p[kMaxGroup];
};

template<int TYPE, class Dq>
struct Kernel {
    static constexpr int WM = kTileRows, WN = 128, KC = 128;
    static constexpr int LDN = WN + 8;          // the tile's row stride in values (+8: rows start in other banks)
    static constexpr int NSG_N = WN / G_NS, NSG = (WM / G_MS) * NSG_N, WG = NSG * 16;
    const sycl::half* X;
    Ptrs W;
    float* Y;
    const int32_t* bounds;
    size_t row_bytes;
    int64_t inter, ldy, tiles_m, nN, N, K;
    sycl::local_accessor<sycl::half, 1> wt;     // [KC][LDN]: K by weight rows (B row-major)

    // Block k0 of K into the tile: a work-item dequantizes the same 8 values of 4 neighbouring weight rows and writes
    // them as 8 bytes a row of the tile, neighbouring work-items the next 4 rows (the engine's order).
    void dequant(int lid, const uint8_t* w, int64_t n0, int64_t k0) const {
        const int piece = (int) (k0 % 256);
        for (int t = lid; t < (WN / 4) * (KC / 8); t += WG) {
            const int r4 = t % (WN / 4) * 4, tt = t / (WN / 4);
            float v[4][8] = {};
            int off[2] = {};
            for (int q = 0; q < 4; ++q) {
                // with `inter` the weights' rows are gate rows then up rows and Y's columns alternate between them
                const int64_t n = n0 + r4 + q, row = inter ? (n & 1) * inter + (n >> 1) : n;
                Dq::template run<TYPE>(w + (size_t) row * row_bytes, k0 / 256, v[q], off, piece / 8 + tt);
            }
            for (int j = 0; j < 8; ++j) {
                const int k = off[j / 4] + j % 4 - piece;
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(&wt[(size_t) k * LDN + (size_t) r4]) =
                    sycl::vec<sycl::half, 4>(sycl::half(v[0][j]), sycl::half(v[1][j]), sycl::half(v[2][j]),
                                             sycl::half(v[3][j]));
            }
        }
    }

#if !STRATA_DEVICE_NOT_INTEL
    // One block of K for a sub-group's tile with all its 32 rows (WHOLE) or not.
    template<bool WHOLE>
    void block(sycl::sub_group sg, const sycl::half* x, int64_t rows, int64_t m0, int nl, int64_t k0,
               mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, GT_M, GT_N> (&c)[G_SGM][G_SGN]) const {
        const auto gx = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(const_cast<sycl::half*>(x));
        // no prefetch of the next block of A (joint_matrix_prefetch loses the device on the B70)
        for (int kk = 0; kk < KC; kk += GT_K) {
            mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, GT_M, GT_K, mx::layout::row_major> a[G_SGM];
            for (int i = 0; i < G_SGM; ++i) {
                if constexpr (WHOLE) mx::joint_matrix_load(sg, a[i], gx + (m0 + (int64_t) i * GT_M) * K + k0 + kk, K);
                else ix::joint_matrix_load_checked(sg, a[i], gx, K, rows, K, m0 + (int64_t) i * GT_M, k0 + kk);
            }
            mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, GT_K, GT_N, mx::layout::row_major> b[G_SGN];
            for (int j = 0; j < G_SGN; ++j) {
                const auto off = (std::ptrdiff_t) ((size_t) kk * LDN + (size_t) nl + (size_t) j * GT_N);
                mx::joint_matrix_load(sg, b[j], wt.template get_multi_ptr<sycl::access::decorated::no>() + off, LDN);
            }
            for (int i = 0; i < G_SGM; ++i)
                for (int j = 0; j < G_SGN; ++j) mx::joint_matrix_mad(sg, c[i][j], a[i], b[j], c[i][j]);
        }
    }

    // The K loop, one copy for a work-group tile of all rows and one for the rest, chosen for the whole work-group so
    // that every work-item meets the same barriers.  `active`: this sub-group has rows below the expert's last; it
    // dequantizes and meets the barriers either way.
    // Straight-line CFG inside the K loop: keeping branchless block<WHOLE> avoids 256-GRF spills on Xe2 IGC
    // (a runtime `if (active)` around block<> caused 4-9x slowdown on B70 in M5-1a).
    template<bool WHOLE>
    void loop(sycl::nd_item<1> it, const sycl::half* x, int64_t rows, int64_t m0, int nl, const uint8_t* w, int64_t wn0,
              mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, GT_M, GT_N> (&c)[G_SGM][G_SGN]) const {
        const auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_linear_id();
        for (int64_t k0 = 0; k0 < K; k0 += KC) {
            dequant(lid, w, wn0, k0);
            sycl::group_barrier(it.get_group());
            block<WHOLE>(sg, x, rows, m0, nl, k0, c);
            // M14 P1: the tail barrier only protects the next dequant's SLM overwrite; the last iteration has none
            // (k0, KC, K are work-group uniform, so every work-item skips it together; 0-ULP: no data path changes)
            if (k0 + KC < K) sycl::group_barrier(it.get_group());
        }
    }
#endif

    void operator()(sycl::nd_item<1> it) const {
#if STRATA_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto sg = it.get_sub_group();
        const int64_t g = (int64_t) it.get_group(0);
        const int64_t ex = g / (tiles_m * nN), r = g % (tiles_m * nN), tm = r / nN, tn = r % nN;
        const int64_t row0 = bounds[ex], rows = bounds[ex + 1] - row0;
        if (tm * WM >= rows) return;   // the whole work-group: the expert has fewer rows than the launch allows for
        const int sgid = (int) sg.get_group_linear_id();
        const int64_t m0 = tm * WM + (int64_t) (sgid / NSG_N) * G_MS, wn0 = tn * WN;
        const int nl = (sgid % NSG_N) * G_NS;   // this sub-group's first column in the tile
        const bool active = m0 < rows;
        // filled by index: a range-for over the 2-D array left all but the first column unfilled
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, GT_M, GT_N> c[G_SGM][G_SGN];
        for (int i = 0; i < G_SGM; ++i)
            for (int j = 0; j < G_SGN; ++j) mx::joint_matrix_fill(sg, c[i][j], 0.0f);
        const sycl::half* x = X + row0 * K;
        if (tm * WM + WM <= rows) loop<true>(it, x, rows, m0, nl, W.p[ex], wn0, c);
        else loop<false>(it, x, rows, m0, nl, W.p[ex], wn0, c);
        if (!active) return;
        const bool whole = m0 + G_MS <= rows;
        auto gy = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
            Y + row0 * ldy);
        for (int i = 0; i < G_SGM; ++i)
            for (int j = 0; j < G_SGN; ++j) {
                const int64_t m = m0 + (int64_t) i * GT_M, n = wn0 + nl + (int64_t) j * GT_N;
                if (whole) mx::joint_matrix_store(sg, c[i][j], gy + m * ldy + n, ldy, mx::layout::row_major);
                else ix::joint_matrix_store_checked(sg, c[i][j], gy, ldy, mx::layout::row_major, rows, N, m, n);
            }
#endif
    }
    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<16>};
    }
};
}  // namespace detail

/// iq_gemm_grouped_f16's launch for one type: expert e < G's weights at W[e] (`row_bytes` a weight row), X [rows, K] FP16,
/// Y [rows, ldy]; `inter` as the engine's (gate rows then up rows, Y's columns alternating).  Dq: see the top.
template<int TYPE, class Dq>
sycl::event launch(sycl::queue& q, const sycl::half* X, const uint8_t* const* W, int G, int64_t inter, float* Y,
                   int64_t ldy, const int32_t* bounds, int64_t max_rows, int64_t N, int64_t K, size_t row_bytes) {
    using Kn = detail::Kernel<TYPE, Dq>;
    detail::Ptrs ptrs{};
    for (int e = 0; e < G && e < kMaxGroup; ++e) ptrs.p[e] = W[e];
    const int64_t tiles_m = (max_rows + Kn::WM - 1) / Kn::WM, nN = N / Kn::WN;
    return q.submit([&](sycl::handler& h) {
        Kn k{X, ptrs, Y, bounds, row_bytes, inter, ldy, tiles_m, nN, N, K,
             sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) Kn::KC * Kn::LDN), h)};
        h.parallel_for(sycl::nd_range<1>((size_t) (G * tiles_m * nN) * Kn::WG, Kn::WG), k);
    });
}

}  // namespace own::iq_gemm_f16_b70
