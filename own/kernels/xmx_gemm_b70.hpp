// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xmx_gemm_b70.hpp - ArcHitecture M4-3b: the prompt path's XMX products (dense Y = X . W^T, the grouped MoE
// product, and gemm_rows) tuned for the B70 (Xe2, 20 Xe-cores, SIMD16, joint_matrix 8x16x16, FP16 / BF16 inputs, FP32
// accumulators).  Header only (SYCL 2020); layouts are the engine's (xmx_gemm.hpp): X [T, K], W [N, K] row-major, Y [T, ldy].
//
// Every element is summed over K in the engine's order (k = 0, 16, 32, ...  one mad each), so the dense and grouped products are
// bit-identical to src/kernels/xe/xmx_gemm.cpp's; gemm_rows keeps each lane's partial sums and differs from the engine's
// only in the final 16-lane reduction (an XOR butterfly, not reduce_over_group): the gate is xmx_gemm_b70_parity.
//
// B70 rules the kernels follow: functors (not lambdas) with grf_size<256> + sub_group_size<16> (gemm_rows: the default GRF,
// its 16 accumulators, and reqd_sub_group_size(16)); no joint_matrix_load_checked on a col_major B tile (the columns past N
// are read from the last 16 rows instead) and no joint_matrix_prefetch (both lose the device); the accumulate flag is a
// template argument.
//
// What is new against the engine's tile():
//   * EARLY (compile-time): a sub-group whose rows or columns all lie past the product returns before its K loop; an
//     empty expert returns before it touches X or W.  Measured on the B70 (m43c): EARLY hurts the 256-GRF codegen of full /
//     heavy tiles (128x512, grouped max420) and helps only grouped max <= 64 (many empty sub-groups), so it is on there only;
//   * no per-operand pointer arrays live across the K loop (the global pointers are formed once, as the engine's), and the
//     strip width GM = 2 is a compile-time constant;
//   * variants 0..kVariants-1 (m43c winners; 0 is the production default):
//       dense   0: 128x512 PIPE 0 (the engine's straight-line CFG); every other tile PIPE 2 (A of both steps and B of the
//                  first loaded, the second step's B loaded into the same registers after the first mads)
//               1: the plain loop (PIPE 0, K step 16) everywhere; 2: PIPE 2 everywhere (128x512 too)
//       grouped 128x256: 0: max_rows <= 64 PIPE 1 + EARLY, else PIPE 0; 1: PIPE 0; 2: PIPE 2 (no EARLY)
//   A variant outside 0..kVariants - 1 runs 0.
#pragma once

#include <sycl/sycl.hpp>
#include "runtime/env_b70.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

#ifndef ARCHI_DEVICE_NOT_INTEL
#define ARCHI_DEVICE_NOT_INTEL 0
#endif

// the sub-group size gemm_rows asks for (the compilers for other GPUs take 32 only; such a kernel is never launched)
#if ARCHI_DEVICE_NOT_INTEL
#define OWN_XMX_ROWS_SG 32
#else
#define OWN_XMX_ROWS_SG 16
#endif

namespace own::xmx_gemm_b70 {

constexpr int kVariants = 3;

// M14 Track P switches (read once): ARCHI_M14_HC_READ_OPT = 0 restores AD-436's EARLY-less 128x512 tile and one-sub-group
// rows_small work-groups.
inline bool m14_hc_read_opt() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M14_HC_READ_OPT");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}
// ARCHI_M14_EARLY_128X512 = 0 keeps the 128x512 tile (N <= 384) without EARLY while ARCHI_M14_HC_READ_OPT stays on (m43c: EARLY may
// hurt the 256-GRF codegen of this tile); default on when ARCHI_M14_HC_READ_OPT is on.  0-ULP either way (EARLY skips unstored columns).
inline bool m14_early_128x512() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M14_EARLY_128X512");
        return m14_hc_read_opt() && !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

namespace detail {
namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace ix = sycl::ext::intel::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using bf16_t = sycl::ext::oneapi::bfloat16;

constexpr int TM = 8, TN = 16, TK = 16;      // one XMX tile
constexpr int SGM = 4, SGN = 4;              // accumulators a sub-group
constexpr int MS = TM * SGM, NS = TN * SGN;  // a sub-group's tile of Y: 32 x 64
[[maybe_unused]] constexpr int KC = 32;      // K a step

template<typename E>
inline auto global(const E* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
        const_cast<E*>(p));
}

#if !defined(ARCHI_DEVICE_NOT_INTEL) || !ARCHI_DEVICE_NOT_INTEL
// A tile of X (gx: its global pointer): the bounds-checked load where the tile may cross the last row
template<bool CM, typename GP, typename JM>
inline void load_a(sycl::sub_group sg, JM& a, const GP& gx, int64_t K, int64_t T, int64_t row, int64_t k) {
    if constexpr (CM) ix::joint_matrix_load_checked(sg, a, gx, K, T, K, row, k);
    else mx::joint_matrix_load(sg, a, gx + row * K + k, K);
    (void) T;
}

// One sub-group's tile at (m0, n0) of a WM x WN work-group tile at (wm0, wn0).  CM / CN: the tile may cross the last row /
// column (checked loads of A and of Y, checked stores); ACC: Y += the product; PIPE: 0 the plain loop (a K step of 16 at a
// time), 1 both K steps of a 32 are loaded before their mads, 2 the second step's B is loaded into the first's registers
// after the first mads (fewer live registers).  Every accumulator takes its mads in k order, as the engine's tile().
template<typename E, int WM, int WN, bool CM, bool CN, bool ACC, int PIPE, bool EARLY = false>
inline void tile_b70(sycl::sub_group sg, int sgid, const E* X, const E* W, float* Y, int64_t T, int64_t N, int64_t K,
                     int64_t ldy, int64_t wm0, int64_t wn0) {
    constexpr int NSG_N = WN / NS;
    const int64_t m0 = wm0 + (int64_t) (sgid / NSG_N) * MS, n0 = wn0 + (int64_t) (sgid % NSG_N) * NS;
    // EARLY: every row / column of this sub-group's tile is past the product
    if constexpr (EARLY && CM) { if (m0 >= T) return; }
    if constexpr (EARLY && CN) { if (n0 >= N) return; }
    // a column-major B tile past the last row of W is read from the last 16 rows instead (its columns of Y are not
    // stored): the bounds-checked column-major load lost the device (N >= 16, so N - TN >= 0)
    int64_t bn[SGN];
    for (int j = 0; j < SGN; ++j) bn[j] = CN ? sycl::min(n0 + (int64_t) j * TN, N - TN) : n0 + (int64_t) j * TN;
    const auto gx = global(X), gw = global(W);
    const auto gy = global(Y);
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c[SGM][SGN];
    for (int i = 0; i < SGM; ++i)
        for (int j = 0; j < SGN; ++j) {
            if constexpr (!ACC) mx::joint_matrix_fill(sg, c[i][j], 0.0f);
            else if constexpr (CM || CN)
                ix::joint_matrix_load_checked(sg, c[i][j], gy, ldy, mx::layout::row_major, T, N, m0 + (int64_t) i * TM,
                                              n0 + (int64_t) j * TN);
            else
                mx::joint_matrix_load(sg, c[i][j], gy + (m0 + (int64_t) i * TM) * ldy + n0 + (int64_t) j * TN, ldy,
                                      mx::layout::row_major);
        }
    for (int64_t k0 = 0; k0 < K; k0 += KC) {
        if constexpr (PIPE == 1) {
            mx::joint_matrix<sycl::sub_group, E, mx::use::a, TM, TK, mx::layout::row_major> a0[SGM], a1[SGM];
            mx::joint_matrix<sycl::sub_group, E, mx::use::b, TK, TN, mx::layout::col_major> b0[SGN], b1[SGN];
            for (int i = 0; i < SGM; ++i) load_a<CM>(sg, a0[i], gx, K, T, m0 + (int64_t) i * TM, k0);
            for (int j = 0; j < SGN; ++j) mx::joint_matrix_load(sg, b0[j], gw + bn[j] * K + k0, K);
            for (int i = 0; i < SGM; ++i) load_a<CM>(sg, a1[i], gx, K, T, m0 + (int64_t) i * TM, k0 + TK);
            for (int j = 0; j < SGN; ++j) mx::joint_matrix_load(sg, b1[j], gw + bn[j] * K + k0 + TK, K);
            for (int i = 0; i < SGM; ++i)
                for (int j = 0; j < SGN; ++j) mx::joint_matrix_mad(sg, c[i][j], a0[i], b0[j], c[i][j]);
            for (int i = 0; i < SGM; ++i)
                for (int j = 0; j < SGN; ++j) mx::joint_matrix_mad(sg, c[i][j], a1[i], b1[j], c[i][j]);
        } else if constexpr (PIPE == 2) {
            mx::joint_matrix<sycl::sub_group, E, mx::use::a, TM, TK, mx::layout::row_major> a0[SGM], a1[SGM];
            mx::joint_matrix<sycl::sub_group, E, mx::use::b, TK, TN, mx::layout::col_major> b[SGN];
            for (int i = 0; i < SGM; ++i) load_a<CM>(sg, a0[i], gx, K, T, m0 + (int64_t) i * TM, k0);
            for (int j = 0; j < SGN; ++j) mx::joint_matrix_load(sg, b[j], gw + bn[j] * K + k0, K);
            for (int i = 0; i < SGM; ++i) load_a<CM>(sg, a1[i], gx, K, T, m0 + (int64_t) i * TM, k0 + TK);
            for (int i = 0; i < SGM; ++i)
                for (int j = 0; j < SGN; ++j) mx::joint_matrix_mad(sg, c[i][j], a0[i], b[j], c[i][j]);
            for (int j = 0; j < SGN; ++j) mx::joint_matrix_load(sg, b[j], gw + bn[j] * K + k0 + TK, K);
            for (int i = 0; i < SGM; ++i)
                for (int j = 0; j < SGN; ++j) mx::joint_matrix_mad(sg, c[i][j], a1[i], b[j], c[i][j]);
        } else {
            for (int kk = 0; kk < KC; kk += TK) {
                const int64_t k = k0 + kk;
                mx::joint_matrix<sycl::sub_group, E, mx::use::a, TM, TK, mx::layout::row_major> a[SGM];
                mx::joint_matrix<sycl::sub_group, E, mx::use::b, TK, TN, mx::layout::col_major> b[SGN];
                for (int i = 0; i < SGM; ++i) load_a<CM>(sg, a[i], gx, K, T, m0 + (int64_t) i * TM, k);
                for (int j = 0; j < SGN; ++j) mx::joint_matrix_load(sg, b[j], gw + bn[j] * K + k, K);
                for (int i = 0; i < SGM; ++i)
                    for (int j = 0; j < SGN; ++j) mx::joint_matrix_mad(sg, c[i][j], a[i], b[j], c[i][j]);
            }
        }
    }
    for (int i = 0; i < SGM; ++i)
        for (int j = 0; j < SGN; ++j) {
            if constexpr (CM || CN)
                ix::joint_matrix_store_checked(sg, c[i][j], gy, ldy, mx::layout::row_major, T, N, m0 + (int64_t) i * TM,
                                               n0 + (int64_t) j * TN);
            else
                mx::joint_matrix_store(sg, c[i][j], gy + (m0 + (int64_t) i * TM) * ldy + n0 + (int64_t) j * TN, ldy,
                                       mx::layout::row_major);
        }
}

template<typename E, int WM, int WN, bool ACC, int PIPE, bool EARLY = false>
inline void tile_any_b70(sycl::sub_group sg, int sgid, const E* X, const E* W, float* Y, int64_t T, int64_t N, int64_t K,
                         int64_t ldy, int64_t wm0, int64_t wn0) {
    if (wm0 + WM <= T && wn0 + WN <= N)
        tile_b70<E, WM, WN, false, false, ACC, PIPE, EARLY>(sg, sgid, X, W, Y, T, N, K, ldy, wm0, wn0);
    else
        tile_b70<E, WM, WN, true, true, ACC, PIPE, EARLY>(sg, sgid, X, W, Y, T, N, K, ldy, wm0, wn0);
}
#endif

#define OWN_XMX_PROPERTIES                                                                                             \
    auto get(syclex::properties_tag) const {                                                                           \
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<16>};         \
    }

// The dense product.  GM: row tiles a strip of work-groups (the strips share their A and B tiles in the cache); a
// compile-time constant, so the strip arithmetic is shifts and masks.
template<typename E, int WM, int WN, bool ACC, int PIPE, bool EARLY = false, int GM = 2>
struct GemmB70 {
    const E* X;
    const E* W;
    float* Y;
    int64_t T, N, K, ldy, nM, nN;
    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto sg = it.get_sub_group();
        const int64_t g = (int64_t) it.get_group(0);
        const int64_t strip = g / (GM * nN), r = g % (GM * nN);
        const int64_t gmm = std::min<int64_t>(GM, nM - strip * GM);
        const int64_t tm = strip * GM + r % gmm, tn = r / gmm;
        tile_any_b70<E, WM, WN, ACC, PIPE, EARLY>(sg, (int) sg.get_group_linear_id(), X, W, Y, T, N, K, ldy, tm * WM,
                                                  tn * WN);
#endif
    }
    OWN_XMX_PROPERTIES
};

// G experts: expert e takes rows bounds[e] .. bounds[e + 1] of X and Y (ldy = N) and W + e * w_stride.  An expert with
// no rows, and a tile past its rows, return before they touch X or W.
template<int WM, int WN, int PIPE, bool EARLY = false>
struct GroupedB70 {
    const sycl::half* X;
    const sycl::half* W;
    float* Y;
    const int32_t* bounds;
    int64_t w_stride, tiles_m, nN, N, K;
    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto sg = it.get_sub_group();
        const int64_t g = (int64_t) it.get_group(0);
        const int64_t ex = g / (tiles_m * nN), r = g % (tiles_m * nN), tm = r / nN, tn = r % nN;
        const int64_t row0 = bounds[ex], rows = bounds[ex + 1] - row0;
        if (rows <= 0 || tm * WM >= rows) return;
        tile_any_b70<sycl::half, WM, WN, false, PIPE, EARLY>(sg, (int) sg.get_group_linear_id(), X + row0 * K,
                                                              W + ex * w_stride, Y + row0 * N, rows, N, K, N, tm * WM,
                                                              tn * WN);
#endif
    }
    OWN_XMX_PROPERTIES
};
#undef OWN_XMX_PROPERTIES

template<typename E, int WM, int WN, bool ACC, int PIPE, bool EARLY>
inline sycl::event launch_k(sycl::queue& q, const E* X, const E* W, float* Y, int64_t T, int64_t N, int64_t K,
                            int64_t ldy) {
    constexpr int NSG = (WM / MS) * (WN / NS);
    const int64_t nM = (T + WM - 1) / WM, nN = (N + WN - 1) / WN;
    return q.parallel_for(sycl::nd_range<1>((size_t) (nM * nN * NSG * 16), (size_t) NSG * 16),
                          GemmB70<E, WM, WN, ACC, PIPE, EARLY>{X, W, Y, T, N, K, ldy, nM, nN});
}

// the K loop of the variant (m43c): 0 (production) the 128 x 512 tile PIPE 0 (the engine's straight-line CFG), every other
// tile PIPE 2; 1 PIPE 0 everywhere; 2 PIPE 2 everywhere.  The accumulating product is the plain loop.  EARLY is off in all
template<typename E, int WM, int WN, bool ACC>
inline sycl::event launch_t(sycl::queue& q, const E* X, const E* W, float* Y, int64_t T, int64_t N, int64_t K,
                            int64_t ldy, int var) {
    if constexpr (ACC) {
        (void) var;
        return launch_k<E, WM, WN, true, 0, false>(q, X, W, Y, T, N, K, ldy);
    } else if constexpr (WM == 128 && WN == 512) {
        if (var == 2) return launch_k<E, WM, WN, false, 2, false>(q, X, W, Y, T, N, K, ldy);
        return launch_k<E, WM, WN, false, 0, false>(q, X, W, Y, T, N, K, ldy);
    } else {
        if (var == 1) return launch_k<E, WM, WN, false, 0, false>(q, X, W, Y, T, N, K, ldy);
        return launch_k<E, WM, WN, false, 2, false>(q, X, W, Y, T, N, K, ldy);
    }
}

// The work-group tile from the B70's fill counts (fill_many / fill_few: the engine's xe::fill_rows(q, 4096 / 1024), the
// rows at which a product has tiles enough to fill the device)
template<typename E>
inline sycl::event dispatch(sycl::queue& q, const E* X, const E* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                            int var, int64_t many, int64_t few) {
    // the engine's proven tiles (xmx_gemm.cpp dispatch)
    if (N <= 64) return launch_t<E, 256, 64, false>(q, X, W, Y, T, N, K, ldy, var);
    if (T >= many) {
        if (N <= 128) return launch_t<E, 256, 128, false>(q, X, W, Y, T, N, K, ldy, var);
        if (N <= 384 && K >= 4096) {
            // M14 P3: the sub-groups of the 512-column tile whose columns all lie past N (6, 7 of 8 when N <= 384) return
            // before the K loop (their columns are never stored: the sums of the others are unchanged)
            if (m14_early_128x512()) {
                if (var == 2) return launch_k<E, 128, 512, false, 2, true>(q, X, W, Y, T, N, K, ldy);
                return launch_k<E, 128, 512, false, 0, true>(q, X, W, Y, T, N, K, ldy);
            }
            return launch_t<E, 128, 512, false>(q, X, W, Y, T, N, K, ldy, var);
        }
        return launch_t<E, 256, 256, false>(q, X, W, Y, T, N, K, ldy, var);
    }
    if (N <= 512 || (T < few && N < 2048)) return launch_t<E, 128, 256, false>(q, X, W, Y, T, N, K, ldy, var);
    return launch_t<E, 256, 256, false>(q, X, W, Y, T, N, K, ldy, var);
}

template<int WM, int WN, int PIPE, bool EARLY>
inline sycl::event grouped_t(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y,
                             const int32_t* bounds, int G, int64_t max_rows, int64_t N, int64_t K) {
    constexpr int NSG = (WM / MS) * (WN / NS);
    const int64_t tiles_m = (max_rows + WM - 1) / WM, nN = (N + WN - 1) / WN;
    return q.parallel_for(sycl::nd_range<1>((size_t) (G * tiles_m * nN * NSG * 16), (size_t) NSG * 16),
                          GroupedB70<WM, WN, PIPE, EARLY>{reinterpret_cast<const sycl::half*>(X),
                                                          reinterpret_cast<const sycl::half*>(W), Y, bounds, w_stride,
                                                          tiles_m, nN, N, K});
}

// gemm_rows: a sub-group a row of X and up to NB = 16 outputs; X is read once.  VEC: 8 values a load (K % 8 == 0 and
// X, W 16-byte aligned).  The lanes' partial sums are the engine's; they are added by an XOR butterfly.
template<bool HALF, bool ACC, bool VEC>
struct RowsB70 {
    const uint16_t* X;
    const uint16_t* W;
    float* Y;
    int64_t N, K, ldy;
    static constexpr int NB = 16, SG = 16;
    static float val(uint16_t b) {
        if constexpr (HALF) return (float) sycl::bit_cast<sycl::half>(b);
        else return sycl::bit_cast<float>((uint32_t) b << 16);
    }
    [[sycl::reqd_sub_group_size(OWN_XMX_ROWS_SG)]] void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int64_t r = (int64_t) it.get_group(1), n0 = (int64_t) it.get_group(0) * NB;
        const int lane = (int) sg.get_local_linear_id();
        const int nv = (int) std::min<int64_t>(NB, N - n0);
        const uint16_t* xk = X + r * K;
        const uint16_t* wk[NB];
        for (int n = 0; n < NB; ++n) wk[n] = W + (n0 + (n < nv ? n : 0)) * K;
        float acc[NB];
        for (int n = 0; n < NB; ++n) acc[n] = 0.0f;
        if constexpr (VEC) {
            using V = sycl::vec<uint16_t, 8>;
            xk += lane * 8;
            for (int n = 0; n < NB; ++n) wk[n] += lane * 8;
            for (int64_t k = (int64_t) lane * 8; k < K; k += SG * 8ll) {
                const V xv = *reinterpret_cast<const V*>(xk);
                for (int n = 0; n < NB; ++n) {
                    if (n >= nv) break;
                    const V wv = *reinterpret_cast<const V*>(wk[n]);
                    for (int j = 0; j < 8; ++j) acc[n] = sycl::fma(val(xv[j]), val(wv[j]), acc[n]);
                    wk[n] += SG * 8;
                }
                xk += SG * 8;
            }
        } else {
            xk += lane;
            for (int n = 0; n < NB; ++n) wk[n] += lane;
            for (int64_t k = lane; k < K; k += SG) {
                const float xv = val(*xk);
                for (int n = 0; n < NB; ++n) {
                    if (n >= nv) break;
                    acc[n] = sycl::fma(xv, val(*wk[n]), acc[n]);
                    wk[n] += SG;
                }
                xk += SG;
            }
        }
        for (int n = 0; n < NB; ++n) {
            if (n >= nv) break;
            float s = acc[n];
            s += sycl::permute_group_by_xor(sg, s, 8);
            s += sycl::permute_group_by_xor(sg, s, 4);
            s += sycl::permute_group_by_xor(sg, s, 2);
            s += sycl::permute_group_by_xor(sg, s, 1);
            if (lane == 0) {
                float* y = Y + r * ldy + n0 + n;
                *y = ACC ? *y + s : s;
            }
        }
    }
};

// M11-2 P3 (default ON; ARCHI_M11_ROWS_FAST=0 restores AD-432): RowsB70 with RM rows of X per sub-group and compile-time
// NN >= N outputs (N <= 16, VEC case).  W is loaded once per RM rows; each (row, output) keeps RowsB70's exact K order,
// sycl::fma and XOR butterfly (8, 4, 2, 1): 0-ULP bit-identical to RowsB70.
template<bool HALF, bool ACC, int RM, int NN, int SGW = 1>   // SGW: sub-groups a work-group (M14: 8)
struct RowsSmallNB70 {
    const uint16_t* X;
    const uint16_t* W;
    float* Y;
    int64_t T, N, K, ldy;
    static constexpr int SG = 16;
    static float val(uint16_t b) {
        if constexpr (HALF) return (float) sycl::bit_cast<sycl::half>(b);
        else return sycl::bit_cast<float>((uint32_t) b << 16);
    }
    [[sycl::reqd_sub_group_size(OWN_XMX_ROWS_SG)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int64_t r0 = ((int64_t) it.get_group(0) * SGW + (int64_t) sg.get_group_linear_id()) * RM;
        if (SGW > 1 && r0 >= T) return;   // a whole sub-group past the rows (no barrier; the butterfly is per sub-group)
        const int lane = (int) sg.get_local_linear_id();
        const int nv = (int) N;
        using V = sycl::vec<uint16_t, 8>;
        const uint16_t* xk[RM];
        for (int m = 0; m < RM; ++m) xk[m] = X + std::min<int64_t>(r0 + m, T - 1) * K + lane * 8;
        const uint16_t* wk[NN];
        for (int n = 0; n < NN; ++n) wk[n] = W + (int64_t) (n < nv ? n : 0) * K + lane * 8;
        float acc[RM][NN];
        for (int m = 0; m < RM; ++m)
            for (int n = 0; n < NN; ++n) acc[m][n] = 0.0f;
        for (int64_t k = (int64_t) lane * 8; k < K; k += SG * 8ll) {
            V xv[RM];
            for (int m = 0; m < RM; ++m) { xv[m] = *reinterpret_cast<const V*>(xk[m]); xk[m] += SG * 8; }
            for (int n = 0; n < NN; ++n) {
                if (n >= nv) break;
                const V wv = *reinterpret_cast<const V*>(wk[n]);
                wk[n] += SG * 8;
                for (int m = 0; m < RM; ++m)
                    for (int j = 0; j < 8; ++j) acc[m][n] = sycl::fma(val(xv[m][j]), val(wv[j]), acc[m][n]);
            }
        }
        for (int m = 0; m < RM; ++m)
            for (int n = 0; n < NN; ++n) {
                if (n >= nv) break;
                float s = acc[m][n];
                s += sycl::permute_group_by_xor(sg, s, 8);
                s += sycl::permute_group_by_xor(sg, s, 4);
                s += sycl::permute_group_by_xor(sg, s, 2);
                s += sycl::permute_group_by_xor(sg, s, 1);
                if (lane == 0 && r0 + m < T) {
                    float* y = Y + (r0 + m) * ldy + n;
                    *y = ACC ? *y + s : s;
                }
            }
    }
};

template<bool HALF, bool ACC, int RM, int NN>
inline sycl::event rows_small_t(sycl::queue& q, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                                int64_t K, int64_t ldy) {
    // M14 P3 (ARCHI_M14_HC_READ_OPT, default on): 8 sub-groups (128 work-items) a work-group, each the same RM rows in the
    // same K order as the one-sub-group group of AD-436: 0-ULP, more resident sub-groups to hide the load latency
    if (m14_hc_read_opt()) {
        constexpr int SGW = 8;
        const int64_t groups = (T + (int64_t) RM * SGW - 1) / ((int64_t) RM * SGW);
        return q.parallel_for(sycl::nd_range<1>((size_t) groups * SGW * 16, (size_t) SGW * 16),
                              RowsSmallNB70<HALF, ACC, RM, NN, SGW>{X, W, Y, T, N, K, ldy});
    }
    const int64_t groups = (T + RM - 1) / RM;
    return q.parallel_for(sycl::nd_range<1>((size_t) groups * 16, 16), RowsSmallNB70<HALF, ACC, RM, NN>{X, W, Y, T, N, K, ldy});
}

inline int& rows_fast_force() {
    static int v = -1;
    return v;
}
inline bool rows_fast_on() {
    const int f = rows_fast_force();
    if (f >= 0) return f != 0;
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M11_ROWS_FAST");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

template<bool HALF, bool ACC>
inline bool rows_small(sycl::queue& q, sycl::event& ev, const uint16_t* X, const uint16_t* W, float* Y, int64_t T,
                       int64_t N, int64_t K, int64_t ldy) {
    if (N < 1 || N > 16 || T < 1) return false;
    if (!(K % 8 == 0 && (((uintptr_t) X | (uintptr_t) W) & 15) == 0)) return false;
    if (N <= 4) ev = rows_small_t<HALF, ACC, 4, 4>(q, X, W, Y, T, N, K, ldy);
    else if (N <= 8) ev = rows_small_t<HALF, ACC, 4, 8>(q, X, W, Y, T, N, K, ldy);
    else ev = rows_small_t<HALF, ACC, 2, 16>(q, X, W, Y, T, N, K, ldy);
    return true;
}

template<bool HALF, bool ACC, bool VEC>
inline sycl::event rows_t(sycl::queue& q, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                          int64_t ldy) {
    constexpr int NB = RowsB70<HALF, ACC, VEC>::NB, SG = RowsB70<HALF, ACC, VEC>::SG;
    const int64_t nb = (N + NB - 1) / NB;
    // the rows in the last dimension (a grid's other dimensions are capped lower)
    return q.parallel_for(sycl::nd_range<2>({(size_t) nb, (size_t) T * SG}, {1, SG}),
                          RowsB70<HALF, ACC, VEC>{X, W, Y, N, K, ldy});
}

template<bool HALF, bool ACC>
inline sycl::event rows_v(sycl::queue& q, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                          int64_t ldy) {
    if (rows_fast_on()) {
        sycl::event ev;
        if (rows_small<HALF, ACC>(q, ev, X, W, Y, T, N, K, ldy)) return ev;
    }
    const bool vec = K % 8 == 0 && (((uintptr_t) X | (uintptr_t) W) & 15) == 0;
    return vec ? rows_t<HALF, ACC, true>(q, X, W, Y, T, N, K, ldy) : rows_t<HALF, ACC, false>(q, X, W, Y, T, N, K, ldy);
}
}  // namespace detail

/// Y[T, N] (row stride ldy) = (+=) X[T, K] . W[N, K]^T.  X, W, Y 64-byte aligned, N % 16 == 0 (N >= 16), K % 32 == 0,
/// ldy % 16 == 0 (xmx_gemm_ok).  accumulate: BF16 only.  fill_many / fill_few: xe::fill_rows(q, 4096 / 1024).
inline sycl::event launch_gemm(sycl::queue& q, bool is_bf16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T,
                               int64_t N, int64_t K, int64_t ldy, bool accumulate, int var, int64_t fill_many,
                               int64_t fill_few) {
    if (var < 0 || var >= kVariants) var = 0;
    using detail::bf16_t;
    if (is_bf16) {
        const auto* x = reinterpret_cast<const bf16_t*>(X);
        const auto* w = reinterpret_cast<const bf16_t*>(W);
        if (accumulate) return detail::launch_t<bf16_t, 128, 256, true>(q, x, w, Y, T, N, K, ldy, var);
        return detail::dispatch<bf16_t>(q, x, w, Y, T, N, K, ldy, var, fill_many, fill_few);
    }
    if (accumulate) throw std::invalid_argument("own xmx_gemm_b70: accumulate is built for BF16 only");
    return detail::dispatch<sycl::half>(q, reinterpret_cast<const sycl::half*>(X), reinterpret_cast<const sycl::half*>(W), Y,
                                        T, N, K, ldy, var, fill_many, fill_few);
}

/// The products of G experts (FP16) in one launch: expert e multiplies rows bounds[e] .. bounds[e + 1] of X by W + e *
/// w_stride and writes them in Y (ldy = N).  `bounds` is on the device; max_rows bounds every expert's rows.
inline sycl::event launch_grouped(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y,
                                  const int32_t* bounds, int G, int64_t max_rows, int64_t N, int64_t K, int var) {
    if (var < 0 || var >= kVariants) var = 0;
    if (var == 1) return detail::grouped_t<128, 256, 0, false>(q, X, W, w_stride, Y, bounds, G, max_rows, N, K);
    if (var == 2) return detail::grouped_t<128, 256, 2, false>(q, X, W, w_stride, Y, bounds, G, max_rows, N, K);
    if (max_rows <= 64) return detail::grouped_t<128, 256, 1, true>(q, X, W, w_stride, Y, bounds, G, max_rows, N, K);
    return detail::grouped_t<128, 256, 0, false>(q, X, W, w_stride, Y, bounds, G, max_rows, N, K);
}

/// Y[T, N] = (+=) X[T, K] . W[N, K]^T, a sub-group a row and up to 16 outputs: the small products xmx_gemm does not take.
inline sycl::event launch_rows(sycl::queue& q, bool is_bf16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T,
                               int64_t N, int64_t K, int64_t ldy, bool accumulate) {
    if (is_bf16)
        return accumulate ? detail::rows_v<false, true>(q, X, W, Y, T, N, K, ldy)
                          : detail::rows_v<false, false>(q, X, W, Y, T, N, K, ldy);
    return accumulate ? detail::rows_v<true, true>(q, X, W, Y, T, N, K, ldy)
                      : detail::rows_v<true, false>(q, X, W, Y, T, N, K, ldy);
}

}  // namespace own::xmx_gemm_b70
