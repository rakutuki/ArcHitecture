// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/bf16_gemv_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/bf16_gemv_b70.hpp - ArcHitecture M5-3: the BF16 matrix-vector kernels of the decode / verify window for the
// Arc Pro B70 (Xe2).  Header only (SYCL 2020).  Two groups, each bit for bit the engine's (0 ULP):
//   1. bf16_gemv_fp32_mmvf_multi_b70 / bf16_gemv_fp32_mmvf_b70 / bf16_gemv_fp32_mmvf_multi_aux_b70
//        the engine's bf16_gemv_fp32_mmvf_multi, bf16_gemv_fp32_mmvf and ..._multi_aux (src/kernels/xe/bf16_gemv.cpp:
//        launch_mmvf / launch_mmvf_rows): fp32 activations x BF16 weights (indexer.q_proj / k_proj, the layer-1 PLE
//        projections, the router and shared-expert gate at one token).
//   2. fused_gr_read_bf16_multi_b70
//        the BF16 branch of the engine's fused_gr_read_multi (src/kernels/xe/fused_gr.cpp, q8_down == nullptr): the
//        hyper-connection read of a window of up to 8 tokens (norm, down + inject, up + mix).
//
// Order of the arithmetic (the definition the results are bit for bit those of; the layout below is this file's own).
//   mmvf: a row of n_in values is P = n_in / 2 word pairs.  B = mmvf_block_size(n_in) (32, 64, ..., 256) "threads" t
//   are fixed per n_in; thread t runs, per token k, one chain from +0 over p = t, t + B, t + 2B, ... < P with the two
//   BF16 of word p as (w0, w1):  a = fma(w0, x[2p], a);  a = fma(w1, x[2p + 1], a).  Each sub-group of 32 combines its
//   32 chains by the xor butterfly 16, 8, 4, 2, 1.  With B = 32 that is the result.  Else the V = B / 32 sub-group
//   sums go to 32 slots (slot v < V, +0 beyond) and sub-group 0 runs the same butterfly over the 32 slots (its first
//   two stages add +0, so a -0 becomes +0: these adds are really performed here).
//   The token loop is INSIDE the weight loop: a weight word is loaded once for all T tokens (T = 1..8) and every token
//   keeps its own chain in the order above, so the result of token k is that of T = 1 (and of the engine's NT = 1..8
//   instantiations: the engine's multi kernel already shares the weight load; this file keeps that and adds rows a
//   work-group sharing the x loads, a token-chunk loop for T > 8, and the aux row).
//   fused_gr: every output element is computed by the engine's expression in the engine's order (xn = (R' * w_norm) * rs
//   with the per-stream sum of squares in the work-item order of the 4-float walk, 8 sub-group partials added in order;
//   the down / up dots lane chunk j + 32 q in order, then the xor butterfly; silu, the epilogue, the stream mean).  The
//   down kernel here handles a TILE of tokens a sub-group (the engine: one token a sub-group), so a weight row is read
//   once per tile instead of once per token; each token's lane chain and butterfly are unchanged.
//
// Windows icx (clang-cl) gives every float operation AllowContract | AllowReassoc | AllowRecip whatever the command line
// says, while the engine's kernels are built -fno-fast-math -ffp-contract=off.  So each kernel body says
// `#pragma clang fp contract(off)` (the explicit sycl::fma calls stay fused) and each function that divides says
// `#pragma clang fp reciprocal(off)` (x / (float) N, 1 / (1 + exp(-x)), x / (1 + exp(-x)) stay true divisions).
//
// Switches (the engine's glue, not here): ARCHI_M52_OWN=0 master off; mask ARCHI_BF16_GEMV_MASK (proposed default 15):
//   1 mmvf multi (T >= 2: indexer q/k proj, PLE key/val)   2 mmvf single (T == 1, and the aux form: router + shared gate)
//   4 fused_gr_read_bf16_multi_b70 (norm + up kernels)     8 its down kernel with the token tile (off: tile 1)
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "../../kernels/b70_kernel_abi_types.hpp"

namespace own::bf16_gemv_b70 {

constexpr int kWarp = 32;
constexpr int kMaxTok = 8;

namespace detail {

inline bool aligned(const void* p, std::uintptr_t a) { return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0; }

inline float bf_lo(std::uint32_t word) { return sycl::bit_cast<float>(word << 16); }
inline float bf_hi(std::uint32_t word) { return sycl::bit_cast<float>(word & 0xffff0000u); }

// the xor butterfly of the engine's warp_sum: lane j adds the lane j ^ o, o = 16, 8, 4, 2, 1
inline float warp_sum(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}

// 1 / (1 + exp(-x)) with a real division
inline float sigmoidf(float x) {
    return 1.0f / (1.0f + sycl::exp(-x));
}

// x / (1 + exp(-x)): the silu of the down kernel
inline float siluf(float x) {
    return x / (1.0f + sycl::exp(-x));
}

// the engine's mmvf_block_size: the work-group size (a multiple of 32, 32..256) with the fewest pair iterations
inline int mmvf_block_size(std::int64_t n_in) {
    int best = 32;
    std::int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const std::int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------------- mmvf

struct MmvfArgs {
    const float* x = nullptr;               // n_tok rows of n_in, row k at x + k * ldx (8-byte aligned, ldx even)
    std::int64_t ldx = 0;
    const std::uint16_t* w = nullptr;       // n_out rows of n_in BF16 (4-byte aligned)
    float* y = nullptr;                     // y[k * ldy + j]
    std::int64_t ldy = 0;
    std::int64_t n_in = 0;                  // even
    std::int64_t n_out = 0;
    int n_tok = 1;                          // 1..8 per launch (the host function chunks larger counts)
    const std::uint16_t* w_aux = nullptr;   // optional extra row, the same x: y_aux[k * ldy_aux]
    float* y_aux = nullptr;
    std::int64_t ldy_aux = 0;
};

namespace detail {

// RPB output rows a work-group (V = B / 32 sub-groups of 32, thread t = the engine's thread t), T tokens.
template <int T, int RPB>
sycl::event launch_mmvf(sycl::queue& q, const MmvfArgs& a, int B) {
    const std::int64_t n_rows = a.n_out + (a.w_aux != nullptr ? 1 : 0);
    const std::size_t groups = (std::size_t) ((n_rows + RPB - 1) / RPB);
    const MmvfArgs args = a;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(sycl::range<1>((std::size_t) RPB * T * kWarp), h);
        h.parallel_for(sycl::nd_range<1>(groups * (std::size_t) B, (std::size_t) B),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0);
            const int lane = (int) sg.get_local_linear_id();
            const int v = (int) sg.get_group_linear_id();
            const bool multi_warp = B > kWarp;
            const std::int64_t row0 = (std::int64_t) it.get_group(0) * RPB;
            const std::int64_t npairs = args.n_in / 2;
            if (multi_warp) {
                if (t < kWarp)
                    for (int i = 0; i < RPB * T; ++i) partials[i * kWarp + t] = 0.0f;
                sycl::group_barrier(it.get_group());
            }
            const std::uint32_t* rows[RPB];
            for (int r = 0; r < RPB; ++r) {
                const std::int64_t idx = row0 + r;
                rows[r] = idx < args.n_out ? reinterpret_cast<const std::uint32_t*>(args.w + (std::size_t) idx * args.n_in)
                          : (idx == args.n_out && args.w_aux != nullptr ? reinterpret_cast<const std::uint32_t*>(args.w_aux)
                                                                        : nullptr);
            }
            float acc[RPB][T];
            for (int r = 0; r < RPB; ++r)
                for (int k = 0; k < T; ++k) acc[r][k] = 0.0f;
            for (std::int64_t pair = t; pair < npairs; pair += B) {
                sycl::float2 xin[T];   // the activations of the pair, once for the rows
                for (int k = 0; k < T; ++k)
                    xin[k] = *reinterpret_cast<const sycl::float2*>(args.x + (std::size_t) k * args.ldx + 2 * (std::size_t) pair);
                for (int r = 0; r < RPB; ++r) {
                    if (rows[r] == nullptr) continue;
                    const std::uint32_t word = rows[r][pair];   // one weight load for all T tokens
                    const float w0 = bf_lo(word), w1 = bf_hi(word);
                    for (int k = 0; k < T; ++k) {
                        acc[r][k] = sycl::fma(w0, xin[k].x(), acc[r][k]);   // two ordered FMAs a pair, as ggml_cuda_mad
                        acc[r][k] = sycl::fma(w1, xin[k].y(), acc[r][k]);
                    }
                }
            }
            for (int r = 0; r < RPB; ++r)
                for (int k = 0; k < T; ++k) acc[r][k] = warp_sum(sg, acc[r][k]);
            if (multi_warp) {
                if (lane == 0)
                    for (int r = 0; r < RPB; ++r)
                        for (int k = 0; k < T; ++k) partials[(r * T + k) * kWarp + v] = acc[r][k];
                sycl::group_barrier(it.get_group());
                if (v == 0)
                    for (int r = 0; r < RPB; ++r)
                        for (int k = 0; k < T; ++k) acc[r][k] = warp_sum(sg, partials[(r * T + k) * kWarp + lane]);
            }
            if (t == 0) {
                for (int r = 0; r < RPB; ++r) {
                    const std::int64_t idx = row0 + r;
                    if (idx < args.n_out) {
                        for (int k = 0; k < T; ++k) args.y[(std::size_t) k * args.ldy + idx] = acc[r][k];
                    } else if (idx == args.n_out && args.w_aux != nullptr) {
                        for (int k = 0; k < T; ++k) args.y_aux[(std::size_t) k * args.ldy_aux] = acc[r][k];
                    }
                }
            }
        });
    });
}

template <int T>
sycl::event launch_mmvf_t(sycl::queue& q, const MmvfArgs& a, int B, int rpb) {
    switch (rpb) {
        case 4: return launch_mmvf<T, 4>(q, a, B);
        case 2: return launch_mmvf<T, 2>(q, a, B);
        default: return launch_mmvf<T, 1>(q, a, B);
    }
}

inline sycl::event dispatch_mmvf(sycl::queue& q, const MmvfArgs& a, int rpb) {
    const int B = mmvf_block_size(a.n_in);
    switch (a.n_tok) {
        case 1: return launch_mmvf_t<1>(q, a, B, rpb);
        case 2: return launch_mmvf_t<2>(q, a, B, rpb);
        case 3: return launch_mmvf_t<3>(q, a, B, rpb);
        case 4: return launch_mmvf_t<4>(q, a, B, rpb);
        case 5: return launch_mmvf_t<5>(q, a, B, rpb);
        case 6: return launch_mmvf_t<6>(q, a, B, rpb);
        case 7: return launch_mmvf_t<7>(q, a, B, rpb);
        default: return launch_mmvf_t<8>(q, a, B, rpb);
    }
}

inline void check_mmvf(const MmvfArgs& a, int n_tok, const char* who) {
    if (n_tok < 1 || a.n_in <= 0 || (a.n_in & 1) != 0 || a.n_in > std::numeric_limits<int>::max() || a.n_out < 0 ||
        (a.n_out < 1 && a.w_aux == nullptr) || a.n_out > std::numeric_limits<int>::max() || (a.ldx & 1) != 0 ||
        a.x == nullptr || a.w == nullptr || a.y == nullptr || !aligned(a.x, 8) || !aligned(a.w, 4) ||
        (a.w_aux != nullptr && (a.y_aux == nullptr || !aligned(a.w_aux, 4))))
        throw std::invalid_argument(std::string(who) + ": T >= 1 rows, even n_in/ldx, aligned pointers");
}

}  // namespace detail

// rows_per_group: 0 = 1 row a work-group (the engine's launch_mmvf shape; the 4-rows form was slower on the B70, so it
// is a switch, not the default), 1 / 2 / 4 = that many rows a work-group sharing the x loads.  The result does not
// depend on it (nor on the work-group's token chunking below).
// Any n_tok >= 1: chunks of 8 tokens, each token's result independent of the chunking.  Ordered on q; the last event.
inline sycl::event bf16_gemv_fp32_mmvf_multi_b70(sycl::queue& q, const float* x, std::int64_t ldx, const std::uint16_t* w,
                                                 float* y, std::int64_t ldy, std::int64_t n_in, std::int64_t n_out,
                                                 int n_tok, int rows_per_group = 0) {
    MmvfArgs a;
    a.x = x; a.ldx = ldx; a.w = w; a.y = y; a.ldy = ldy; a.n_in = n_in; a.n_out = n_out;
    detail::check_mmvf(a, n_tok, "bf16_gemv_fp32_mmvf_multi_b70");
    sycl::event e;
    for (int k0 = 0; k0 < n_tok; k0 += kMaxTok) {
        MmvfArgs c = a;
        c.x = x + (std::size_t) k0 * ldx;
        c.y = y + (std::size_t) k0 * ldy;
        c.n_tok = std::min(kMaxTok, n_tok - k0);
        e = detail::dispatch_mmvf(q, c, rows_per_group);
    }
    return e;
}

// the engine's bf16_gemv_fp32_mmvf: one activation row (ldx = n_in), y[j], j < n_out
inline sycl::event bf16_gemv_fp32_mmvf_b70(sycl::queue& q, const float* x, const std::uint16_t* w, float* y,
                                           std::int64_t n_in, std::int64_t n_out, int rows_per_group = 0) {
    if (n_out <= 0 || !detail::aligned(y, 4))
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_b70: positive n_out, aligned y");
    MmvfArgs a;
    a.x = x; a.ldx = n_in; a.w = w; a.y = y; a.ldy = n_out; a.n_in = n_in; a.n_out = n_out; a.n_tok = 1;
    detail::check_mmvf(a, 1, "bf16_gemv_fp32_mmvf_b70");
    return detail::dispatch_mmvf(q, a, rows_per_group);
}

// the engine's bf16_gemv_fp32_mmvf_multi_aux (router + shared-expert gate): n_out rows of w and, in the same launch, one
// more row w_aux against the same x into y_aux[k * ldy_aux].  n_tok 1..8 (the engine: 2..8).
inline sycl::event bf16_gemv_fp32_mmvf_multi_aux_b70(sycl::queue& q, const float* x, std::int64_t ldx, const std::uint16_t* w,
                                                     float* y, std::int64_t ldy, std::int64_t n_in, std::int64_t n_out,
                                                     int n_tok, const std::uint16_t* w_aux, float* y_aux,
                                                     std::int64_t ldy_aux, int rows_per_group = 0) {
    if (n_tok < 1 || n_tok > kMaxTok || w_aux == nullptr || y_aux == nullptr || n_out < 1)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi_aux_b70: 1..8 tokens, aux row, n_out >= 1");
    MmvfArgs a;
    a.x = x; a.ldx = ldx; a.w = w; a.y = y; a.ldy = ldy; a.n_in = n_in; a.n_out = n_out; a.n_tok = n_tok;
    a.w_aux = w_aux; a.y_aux = y_aux; a.ldy_aux = ldy_aux;
    detail::check_mmvf(a, n_tok, "bf16_gemv_fp32_mmvf_multi_aux_b70");
    return detail::dispatch_mmvf(q, a, rows_per_group);
}

// ---------------------------------------------------------------------------------------------------- fused_gr read

namespace gr {

constexpr int N = 2048;   // n_embd
constexpr int HC = 4;     // streams
constexpr int D = N * HC;
constexpr int LR = 256;   // hc_lr
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / kWarp;
constexpr int DOWN_BLOCKS = LR / WARPS;   // 32 groups of 8 rows; one more for the inject rows
constexpr int UPM_COLS = 16;              // columns a multi up group (x 4 streams = 64 rows)
constexpr int UPM_BLOCKS = N / UPM_COLS;  // 128
static_assert(N == 2048 && HC == 4 && D == 8192 && LR == 256 && DOWN_BLOCKS == 32 && UPM_BLOCKS == 128,
              "Qwen4-35B-A3B hc geometry");
// the up step's has_b (lane < LR / 8 - kWarp) is `lane < 0` here: a w_up row is exactly 32 chunks of 8 (one a lane), so
// the second chunk (kWarp + lane) is never read
static_assert(LR / 8 == kWarp, "a w_up row is one 8-wide chunk a lane");

struct Tok {
    const float* R;
    float* R_out;
    const float* bo_prev;
    const float* inj_prev;
    const float* w_norm;
    float* lo;
    float* rs;
    float* inject_out;
    float* mixed;
    float eps;
    bool apply;
};

struct Multi {
    Tok a[archi::kernels::kFusedGrMaxT];
    const std::uint16_t* w_down;
    const std::uint16_t* w_up;
    const std::uint16_t* w_inject;   // may be null
    float* xn;
    int T;
};

using u4 = sycl::uint4;
using f4 = sycl::float4;

inline u4 load_u4(const std::uint16_t* p, std::size_t chunk) { return reinterpret_cast<const u4*>(p)[chunk]; }
inline f4 load4(const float* p) { return *reinterpret_cast<const f4*>(p); }

// 8 BF16 in a uint4 against 8 floats: eight ordered fmas from +0 (the engine's dot8)
inline float dot8(const u4 w, const float* x) {
    float acc = 0.0f;
    const std::uint32_t v[4] = {w.x(), w.y(), w.z(), w.w()};
    for (int j = 0; j < 4; ++j) {
        acc = sycl::fma(detail::bf_lo(v[j]), x[2 * j], acc);
        acc = sycl::fma(detail::bf_hi(v[j]), x[2 * j + 1], acc);
    }
    return acc;
}

// Step 1: one group a (token, stream).  R' = R + bo_prev * gw (an fma); ss = the stream's sum of squares in the order of
// the work-item walk i = 4 t, 4 t + 1024, ... (the engine visits the whole D and skips the other streams; the same
// elements in the same order); the 8 sub-group sums added in order; rs = rsqrt(ss / N + eps); xn = (R' * w_norm) * rs.
inline sycl::event norm(sycl::queue& q, const Multi& m) {
    const int n_tok = m.T;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(WARPS), h);
        sycl::local_accessor<float, 1> s_rs(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>((std::size_t) n_tok * HC * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int k = (int) it.get_group(0) / HC, c = (int) it.get_group(0) % HC;
            const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id();
            const int warp = (int) sg.get_group_linear_id();
            const Tok& a = m.a[k];
            float* xn = m.xn + (std::size_t) k * D;
            const float gw = a.apply ? 2.0f * detail::sigmoidf(a.inj_prev[c] / (float) HC) : 0.0f;
            float ss = 0.0f;
            const int base = c * N;
            const int off = ((t * 4 - base) % (THREADS * 4) + THREADS * 4) % (THREADS * 4);
            for (int i = base + off; i < base + N; i += THREADS * 4) {
                const int d = i - base;
                f4 r = load4(a.R + i);
                if (a.apply) {
                    const f4 b = load4(a.bo_prev + d);
                    r.x() = sycl::fma(b.x(), gw, r.x()); r.y() = sycl::fma(b.y(), gw, r.y());
                    r.z() = sycl::fma(b.z(), gw, r.z()); r.w() = sycl::fma(b.w(), gw, r.w());
                }
                const f4 g = load4(a.w_norm + i);
                ss += r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
                xn[i] = r.x() * g.x(); xn[i + 1] = r.y() * g.y(); xn[i + 2] = r.z() * g.z(); xn[i + 3] = r.w() * g.w();
            }
            const float vsum = detail::warp_sum(sg, ss);
            if (lane == 0) part[warp] = vsum;
            sycl::group_barrier(it.get_group());
            if (t == 0) {
                float sum = 0.0f;
                for (int w = 0; w < WARPS; ++w) sum += part[w];
                s_rs[0] = sycl::rsqrt(sum / (float) N + a.eps);
                a.rs[c] = s_rs[0];
            }
            sycl::group_barrier(it.get_group());
            const float rs = s_rs[0];
            for (int i = base + t; i < base + N; i += THREADS) xn[i] *= rs;
        });
    });
}

// Step 2: down (256 rows) and inject (4 rows, one more group).  A sub-group a row and a TILE of TT tokens: lane l walks
// the row's chunks l + 32 q, q = 0..39, once for the tile; each token keeps its own accumulator (acc += dot8), then
// the butterfly; the engine's one-token sub-group is TT = 1.
template <int TT>
sycl::event down(sycl::queue& q, const Multi& m) {
    const int n_tile = (m.T + TT - 1) / TT;
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((std::size_t) (DOWN_BLOCKS + 1) * THREADS, (std::size_t) n_tile),
                                            sycl::range<2>(THREADS, 1)),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
        const int k0 = (int) it.get_group(1) * TT;
        const int nk = std::min(TT, m.T - k0);
        const bool inject_block = (int) it.get_group(0) == DOWN_BLOCKS;
        const int row = inject_block ? warp : (int) it.get_group(0) * WARPS + warp;
        if (inject_block && (m.w_inject == nullptr || warp >= HC)) return;
        const std::uint16_t* wrow = (inject_block ? m.w_inject : m.w_down) + (std::size_t) row * D;
        float acc[TT];
        for (int kk = 0; kk < TT; ++kk) acc[kk] = 0.0f;
#pragma unroll 4
        for (int qq = 0; qq < D / 8 / kWarp; ++qq) {
            const int j = lane + kWarp * qq;
            const u4 w = load_u4(wrow, (std::size_t) j);   // one weight load for the tile
            for (int kk = 0; kk < TT; ++kk) {
                if (kk < nk) {
                    const float* x = m.xn + (std::size_t) (k0 + kk) * D + (std::size_t) j * 8;
                    const f4 x0 = load4(x), x1 = load4(x + 4);
                    const float xv[8] = {x0.x(), x0.y(), x0.z(), x0.w(), x1.x(), x1.y(), x1.z(), x1.w()};
                    acc[kk] += dot8(w, xv);
                }
            }
        }
        for (int kk = 0; kk < TT; ++kk) {
            if (kk >= nk) break;
            const float sum = detail::warp_sum(sg, acc[kk]);
            if (lane == 0) {
                const Tok& a = m.a[k0 + kk];
                if (inject_block) {
                    a.inject_out[row] = sum;
                } else {
                    a.lo[row] = detail::siluf(sum / (float) HC);
                }
            }
        }
    });
}

// Step 3: up (8192 rows of 256 of w_up, 16 columns x 4 streams a group) and the stream mean.  Each w_up row is read once
// for all T tokens; lane k runs token k's epilogue (apply: R' = fma(bo, 2 sigmoid(inj / HC), R) written to R_out).
inline sycl::event up(sycl::queue& q, const Multi& m) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<f4, 1> lo(sycl::range<1>(archi::kernels::kFusedGrMaxT * LR / 4), h);
        sycl::local_accessor<float, 1> g(sycl::range<1>(archi::kernels::kFusedGrMaxT * HC * UPM_COLS), h);
        h.parallel_for(sycl::nd_range<1>((std::size_t) UPM_BLOCKS * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id();
            const int warp = (int) sg.get_group_linear_id();
            const int T = m.T;
            const int d0 = (int) it.get_group(0) * UPM_COLS;
            for (int k = 0; k < T; ++k) {
                const float* src = m.a[k].lo;
                for (int j = t; j < LR / 4; j += THREADS) {
                    const float* p = src + (std::size_t) j * 4;
                    lo[k * LR / 4 + j] = f4(p[0], p[1], p[2], p[3]);
                }
            }
            sycl::group_barrier(it.get_group());
            const Tok& my = m.a[lane < T ? lane : 0];   // this lane's token, for its epilogue
            for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
                const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
                const std::uint16_t* wrow = m.w_up + (std::size_t) i * LR;
                const u4 wa = load_u4(wrow, (std::size_t) lane);
                const bool has_b = lane < LR / 8 - kWarp;
                const u4 wb = has_b ? load_u4(wrow, (std::size_t) (kWarp + lane)) : u4(0, 0, 0, 0);
                float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
                bool apply = false;
                if (lane < T) {
                    rv = my.R[i];
                    wn = my.w_norm[i];
                    rsc = my.rs[c];
                    apply = my.apply;
                    if (apply) { bo = my.bo_prev[d0 + dd]; ip = my.inj_prev[c]; }
                }
                float mine = 0.0f;
                for (int k = 0; k < T; ++k) {
                    const f4 a0 = lo[k * LR / 4 + lane * 2], a1 = lo[k * LR / 4 + lane * 2 + 1];
                    const float xa[8] = {a0.x(), a0.y(), a0.z(), a0.w(), a1.x(), a1.y(), a1.z(), a1.w()};
                    float acc = dot8(wa, xa);
                    if (has_b) {
                        const f4 b0 = lo[k * LR / 4 + (kWarp + lane) * 2], b1 = lo[k * LR / 4 + (kWarp + lane) * 2 + 1];
                        const float xb[8] = {b0.x(), b0.y(), b0.z(), b0.w(), b1.x(), b1.y(), b1.z(), b1.w()};
                        acc += dot8(wb, xb);
                    }
                    acc = detail::warp_sum(sg, acc);
                    if (lane == k) mine = acc;
                }
                if (lane < T) {
                    if (apply) {
                        rv = sycl::fma(bo, 2.0f * detail::sigmoidf(ip / (float) HC), rv);
                        my.R_out[i] = rv;
                    }
                    const float x = rv * wn * rsc;
                    g[(lane * HC + c) * UPM_COLS + dd] = x * detail::sigmoidf(mine);
                }
            }
            sycl::group_barrier(it.get_group());
            for (int i = t; i < T * UPM_COLS; i += THREADS) {
                const int k = i / UPM_COLS, col = i - k * UPM_COLS;
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += g[(k * HC + c) * UPM_COLS + col];
                m.a[k].mixed[d0 + col] = s / (float) HC;
            }
        });
    });
}

}  // namespace gr

// The BF16 branch of the engine's fused_gr_read_multi: same arguments (a[0..n_tok-1], n_tok 1..8, the xn scratch of
// n_tok * 8192 floats).  Returns false (nothing launched) where the engine would take another branch or throw: Q8_0
// pointers set, null required pointers, weights differing between tokens.  tok_tile: tokens a down sub-group, 1, 2, 4
// or 8; 0 = the default of min(n_tok, 4).  Ordered on q; the last event.
inline bool fused_gr_read_bf16_supported(const archi::kernels::FusedGrArgs* a, int n_tok) {
    if (a == nullptr || n_tok < 1 || n_tok > archi::kernels::kFusedGrMaxT) return false;
    for (int t = 0; t < n_tok; ++t) {
        const archi::kernels::FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.w_down || !x.w_up || !x.lo || !x.rs || !x.mixed || (x.w_inject && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.q8_down != nullptr || x.q8_up != nullptr ||
            x.q8_mixed != nullptr)
            return false;
        if (!detail::aligned(x.R, 16) || !detail::aligned(x.w_norm, 16) || !detail::aligned(x.lo, 16) ||
            (x.apply && !detail::aligned(x.bo_prev, 16)) || !detail::aligned(x.w_down, 16) || !detail::aligned(x.w_up, 16) ||
            (x.w_inject && !detail::aligned(x.w_inject, 16)))
            return false;
    }
    return true;
}

inline sycl::event fused_gr_read_bf16_multi_b70(sycl::queue& q, const archi::kernels::FusedGrArgs* a, int n_tok,
                                                float* xn_scratch, int tok_tile = 0) {
    if (xn_scratch == nullptr || !detail::aligned(xn_scratch, 16) || !fused_gr_read_bf16_supported(a, n_tok))
        throw std::invalid_argument("fused_gr_read_bf16_multi_b70: invalid arguments");
    gr::Multi m{};
    for (int t = 0; t < n_tok; ++t) {
        const archi::kernels::FusedGrArgs& x = a[t];
        m.a[t] = gr::Tok{x.R, x.R_out, x.bo_prev, x.inj_prev, x.w_norm, x.lo, x.rs, x.inject_out, x.mixed, x.eps, x.apply};
    }
    m.w_down = a[0].w_down;
    m.w_up = a[0].w_up;
    m.w_inject = a[0].w_inject;
    m.xn = xn_scratch;
    m.T = n_tok;
    if (tok_tile <= 0) tok_tile = 1;   // measured on the B70 (T = 6): tile 1 48.2 us, auto (4) 61.5 us
    gr::norm(q, m);
    switch (tok_tile) {
        case 1: gr::down<1>(q, m); break;
        case 2: gr::down<2>(q, m); break;
        case 8: gr::down<8>(q, m); break;
        default: gr::down<4>(q, m); break;
    }
    return gr::up(q, m);
}

}  // namespace own::bf16_gemv_b70
