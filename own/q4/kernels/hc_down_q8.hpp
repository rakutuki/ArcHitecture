// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/hc_down_q8.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/hc_down_q8.hpp - ArcHitecture P14: the "down" half of a hyper-connection (hc) mixing read, with the
// down projection stored as Q8_0.  It produces the partial sums that the up half (hc_up_q8.hpp) folds.  Header
// only (SYCL 2020), meant to be compiled into the same translation unit as the up half.
//
// What it computes, for T tokens (1..8) of one layer.  The 4 x 2048 = 8192 residual columns are cut into 16
// chunks of 512 (chunk j lies in stream c = j / 4).  Per token k and chunk j:
//   r'  = R (+ prev_out[column within the stream] * 2 sigmoid(prev_inj[c] / 4) when "apply"; one fma)
//   x   = r' * norm_w                                   (no RMSNorm scale yet: the up half applies it)
//   ssq[k * 16 + j]             = the chunk's sum of r'^2  (tree below)
//   part[(k * 16 + j) * 260 + row] = the chunk's dot of x with down row `row` (0..255, Q8_0), and, when the layer
//                                 has an inject projection, with its rows 256..259 (BF16)
//
// Bit-exactness.  The partial sums are meant to be bit for bit those of the engine's existing down kernel, so each
// one is formed by the same operations in the same order (explicit fma where fused, plain * and + elsewhere; the
// engine compiles this with -ffp-contract=off).  The order, written as a definition:
//   Split the chunk's 512 columns among 32 virtual lanes in 4 rounds: in round s virtual lane u owns the four
//   consecutive columns 128 s + 4 u .. + 3.
//   - dot: virtual lane u runs one fma chain from 0 over its 16 terms (round by round, column by column, weight
//     times x); the 32 chains are then combined by a butterfly of distances 16, 8, 4, 2, 1.
//   - sum of squares: in each round virtual lane u forms ((a^2 + b^2) + c^2) + d^2 of its four r' values; the 32
//     values of the round go through the same butterfly; the 5 round totals are added from 0 in round order.
// A sub-group here has 16 lanes and lane j stands for virtual lanes j and j + 16, so the distance-16 stage is an
// add inside the lane and the rest are xor shuffles.  Float addition is commutative, so only the pairing matters.
// How the work is spread over work-groups and sub-groups is this file's own choice: a work-group stages x for one
// chunk and all T tokens in local memory (each sub-group stages whole rounds, so it can finish their sums of squares
// itself), then its sub-groups take pairs of rows and reduce 2 rows x T tokens together, as the up half does.
//
// Data layout (the caller's):
//   down_q8: 256 rows of 8704 bytes: 8192 int8 values, then 256 fp16 scales (one per block of 32 values); each
//            value is scale * int8, the Q8_0 rule (ggml's block_q8_0, MIT), with the scales stored after the values.
//   inject_bf16: 4 rows of 8192 bf16 (the upper 16 bits of a float), or null when the layer has none.
//   part / ssq: as above; T * 16 * 260 and T * 16 floats.
#pragma once

#include "hc_up_q8.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace archi_own {

constexpr int kHcResid = kHcEmbd * kHcStreams;                       // 8192 columns a token
constexpr int kHcChunkCols = kHcResid / kHcChunks;                   // 512
constexpr int kHcDownRowBytes = kHcResid + kHcResid / 32 * 2;        // 8704
constexpr int kHcRounds = kHcChunkCols / 128;                         // 4 rounds of 32 virtual lanes x 4 columns
constexpr int kHcPairs = kHcPartRows / 2;                            // 130 row pairs (the last 2 are the inject rows)
static_assert(kHcResid == 8192 && kHcChunkCols == 512 && kHcDownRowBytes == 8704 && kHcRounds == 4 && kHcPairs == 130,
              "Qwen4-35B-A3B hc geometry (follows hc_up_q8.hpp's kHcEmbd / kHcRank)");

// One token's inputs (device pointers).
struct HcDownToken {
    const float* resid = nullptr;     // R, streams x n_embd
    const float* prev_out = nullptr;  // previous half's block output, n_embd (read when apply)
    const float* prev_inj = nullptr;  // previous half's injection, streams (read when apply)
    const float* norm_w = nullptr;    // RMSNorm weight, streams x n_embd
    int apply = 0;
};

struct HcDownArgs {
    HcDownToken tok[kHcMaxTokens];
    const std::uint8_t* down_q8 = nullptr;
    const std::uint16_t* inject_bf16 = nullptr;
    float* part = nullptr;
    float* ssq = nullptr;
    int n_tok = 0;
};

namespace detail {

// four bf16 packed in two words, lowest half first
inline sycl::float4 bf16_pair_words(std::uint32_t lo, std::uint32_t hi) {
    return sycl::float4(sycl::bit_cast<float>(lo << 16), sycl::bit_cast<float>(lo & 0xffff0000u),
                        sycl::bit_cast<float>(hi << 16), sycl::bit_cast<float>(hi & 0xffff0000u));
}

// T tokens; PPS row pairs per sub-group (a work-group of 16 sub-groups covers 16 * PPS pairs of one chunk).
template <int T, int PPS>
sycl::event hc_down_q8_launch(sycl::queue& queue, const HcDownArgs& args) {
    static_assert(T >= 1 && T <= kHcMaxTokens, "1..8 tokens");
    static_assert(PPS == 1 || PPS == 2, "1 or 2 pairs a sub-group");
    constexpr int SG = 16;
    constexpr int NSG = 16;
    constexpr int WG = SG * NSG;                          // 256 work-items
    constexpr int PAIRS_WG = NSG * PPS;
    constexpr int ROW_GROUPS = (kHcPairs + PAIRS_WG - 1) / PAIRS_WG;
    constexpr int X4 = kHcChunkCols / 4;                  // float4 of x per token
    // values reduced together: 2 rows x tokens padded to a power of two of at least 4 (hc_up_q8.hpp: with fewer than
    // 8 values the butterfly's trailing single-value stages did not reproduce the reference bits on the Xe2 iGPU)
    constexpr int TPAD = pow2_at_least(T < 4 ? 4 : T);
    constexpr int NVAL = 2 * TPAD;
    constexpr int SPAN = SG / NVAL;
    static_assert(NVAL <= SG, "shape");

    return queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::float4, 1> x_tab(sycl::range<1>((size_t) T * X4), cgh);
        sycl::local_accessor<float, 1> round_tab(sycl::range<1>((size_t) T * kHcRounds), cgh);
        const HcDownArgs P = args;
        cgh.parallel_for(sycl::nd_range<1>((size_t) kHcChunks * ROW_GROUPS * WG, WG),
                         [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const auto wg = item.get_group();
            const sycl::sub_group sg = item.get_sub_group();
            const int me = (int) item.get_local_id(0);
            const int lane = (int) sg.get_local_linear_id();
            const int sgid = (int) sg.get_group_linear_id();
            const int block = (int) wg.get_group_linear_id();
            const int chunk = block / ROW_GROUPS, rgrp = block % ROW_GROUPS;
            const int stream = chunk / kHcChunksPerStream;
            const int col0 = chunk * kHcChunkCols;              // first column of the chunk in the token's 8192

            // staging: unit (token, round) per sub-group; lane j holds virtual lanes j (low) and j + 16 (high)
            for (int unit = sgid; unit < T * kHcRounds; unit += NSG) {
                const int k = unit / kHcRounds, rnd = unit % kHcRounds;
                const HcDownToken& tk = P.tok[k];
                const float mix_w = tk.apply ? 2.0f * logistic(tk.prev_inj[stream] / (float) kHcStreams) : 0.0f;
                float sq[2];
#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int off = 128 * rnd + 64 * hi + 4 * lane;   // column within the chunk
                    const int at = col0 + off;
                    sycl::float4 rv = *reinterpret_cast<const sycl::float4*>(tk.resid + at);
                    if (tk.apply) {
                        const sycl::float4 po = *reinterpret_cast<const sycl::float4*>(tk.prev_out + (at - stream * kHcEmbd));
                        rv.x() = sycl::fma(po.x(), mix_w, rv.x());
                        rv.y() = sycl::fma(po.y(), mix_w, rv.y());
                        rv.z() = sycl::fma(po.z(), mix_w, rv.z());
                        rv.w() = sycl::fma(po.w(), mix_w, rv.w());
                    }
                    const sycl::float4 nw = *reinterpret_cast<const sycl::float4*>(tk.norm_w + at);
                    sq[hi] = rv.x() * rv.x() + rv.y() * rv.y() + rv.z() * rv.z() + rv.w() * rv.w();
                    x_tab[k * X4 + off / 4] = rv * nw;
                }
                float s = sq[0] + sq[1];   // the distance-16 stage
#pragma unroll
                for (int dist = SG / 2; dist >= 1; dist >>= 1) s = s + sycl::permute_group_by_xor(sg, s, dist);
                if (lane == 0) round_tab[unit] = s;
            }
            sycl::group_barrier(wg);
            if (rgrp == 0 && me < T) {
                float total = 0.0f;
                for (int rnd = 0; rnd < kHcRounds; ++rnd) total += round_tab[me * kHcRounds + rnd];
                P.ssq[me * kHcChunks + chunk] = total;
            }

            // the dots: value 2 k + h is (token k, row h of the pair)
            const int fin = lane / SPAN;
            const int fin_k = fin >> 1, fin_h = fin & 1;
            const bool finisher = fin_k < T && lane % SPAN == 0;
#pragma unroll 1
            for (int p = 0; p < PPS; ++p) {
                const int pair = rgrp * PAIRS_WG + p * NSG + sgid;
                if (pair >= kHcPairs) break;
                const bool inject = 2 * pair >= kHcRank;
                if (inject && P.inject_bf16 == nullptr) break;
                // the pair's weights for this lane: [row][low/high][round], packed (one word of 4 int8 and its block
                // scale, or two words of 4 bf16)
                std::uint32_t wa[2][2][kHcRounds], wb[2][2][kHcRounds];
                float wsc[2][2][kHcRounds];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = 2 * pair + h;
#pragma unroll
                    for (int hi = 0; hi < 2; ++hi) {
#pragma unroll
                        for (int rnd = 0; rnd < kHcRounds; ++rnd) {
                            const int at = col0 + 128 * rnd + 64 * hi + 4 * lane;
                            if (inject) {
                                const std::uint16_t* src = P.inject_bf16 + (size_t) (row - kHcRank) * kHcResid + at;
                                const sycl::uint2 two = *reinterpret_cast<const sycl::uint2*>(src);
                                wa[h][hi][rnd] = two.x();
                                wb[h][hi][rnd] = two.y();
                                wsc[h][hi][rnd] = 0.0f;
                            } else {
                                const std::uint8_t* src = P.down_q8 + (size_t) row * kHcDownRowBytes;
                                const std::uint16_t* scales = reinterpret_cast<const std::uint16_t*>(src + kHcResid);
                                wa[h][hi][rnd] = *reinterpret_cast<const std::uint32_t*>(src + at);
                                wb[h][hi][rnd] = 0u;
                                wsc[h][hi][rnd] = static_cast<float>(sycl::bit_cast<sycl::half>(scales[at >> 5]));
                            }
                        }
                    }
                }
                float chain[2][2][T];   // [row][low/high][token]
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int hi = 0; hi < 2; ++hi)
#pragma unroll
                        for (int k = 0; k < T; ++k) chain[h][hi][k] = 0.0f;
#pragma unroll
                for (int rnd = 0; rnd < kHcRounds; ++rnd) {
                    sycl::float4 w[2][2];
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int hi = 0; hi < 2; ++hi)
                            w[h][hi] = inject ? bf16_pair_words(wa[h][hi][rnd], wb[h][hi][rnd])
                                              : q8_word(wa[h][hi][rnd], wsc[h][hi][rnd]);
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const sycl::float4 x_lo = x_tab[k * X4 + 32 * rnd + lane];
                        const sycl::float4 x_hi = x_tab[k * X4 + 32 * rnd + 16 + lane];
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            chain[h][0][k] = fma4(w[h][0], x_lo, chain[h][0][k]);
                            chain[h][1][k] = fma4(w[h][1], x_hi, chain[h][1][k]);
                        }
                    }
                }
                float vals[NVAL];
#pragma unroll
                for (int s = 0; s < NVAL; ++s) vals[s] = 0.0f;
#pragma unroll
                for (int k = 0; k < T; ++k)
#pragma unroll
                    for (int h = 0; h < 2; ++h) vals[2 * k + h] = chain[h][0][k] + chain[h][1][k];   // distance 16
                const float dot = butterfly<NVAL, SG / 2>(sg, lane, vals);
                if (finisher) P.part[(size_t) (fin_k * kHcChunks + chunk) * kHcPartRows + 2 * pair + fin_h] = dot;
            }
        });
    });
}

}  // namespace detail

// T known at compile time (args.n_tok must equal T).  PPS: row pairs per sub-group (2 by default: 6 work-groups a
// chunk; 1: 11).
template <int T, int PPS = 2>
sycl::event hc_down_q8(sycl::queue& queue, const HcDownArgs& args) {
    return detail::hc_down_q8_launch<T, PPS>(queue, args);
}

}  // namespace archi_own
