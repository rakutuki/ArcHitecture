// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/hc_up_q8.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/hc_up_q8.hpp - ArcHitecture P12: the "up" half of a hyper-connection (hc) mixing read, with the
// up projection stored as Q8_0.  Header only (SYCL 2020), so that a host engine can compile it into the same
// translation unit (and the same device image) as the "down" half that feeds it.
//
// What it computes, for T tokens (1..8) of one layer.  Model geometry: n_embd = 2048, 4 streams, low rank 256.
//   1. per token k and stream c: scale[k][c] = rsqrt(sum of the stream's 4 chunk sums of squares / n_embd + eps)
//   2. per token k and low-rank row r (0..319): z = sum over c of scale[k][c] * (sum of the 4 chunk partial dots),
//      act[k][r] = silu(z / 4);  rows 256..259 (when the layer has an inject projection) give inject_out = z
//   3. per output row (stream c, column d): dot = sum over the 256 low-rank values of q8_0(up)[c n + d][v] * act[k][v]
//   4. per token, stream and column: r' = R (+ the previous half's output times 2 sigmoid(inj_prev[c] / 4) when
//      "apply"), written back; mixed[d] = (sum over c of r' * w_norm * scale * sigmoid(dot)) / 4
//   5. optionally, mixed as q8_1 blocks of 32 columns (scale amax / 127 and the block sum as fp16, values rounded)
//
// Bit-exactness.  The results are meant to be bit for bit those of the engine's existing up kernels, so every
// floating-point value is formed by the same operations in the same order: sequential sums from 0 in index order
// for steps 1, 2 and 4; explicit fma where a fused multiply-add is wanted, plain * and + elsewhere (the engine
// compiles this with -ffp-contract=off); and, for the 256-term dot of step 3, one fixed tree (below).  The device
// compiler may still fuse a product into a following addition (P12-1 saw that in the column sum of step 4), so a
// product that must stay rounded is stored to local memory before it is added.  How work is split between
// work-items, which local memory holds what, and when a value is computed are free choices and are this file's own.
//
// The dot's tree.  Split the 256 values among 32 "virtual lanes": virtual lane u takes v = 4u + 128s + e
// (s = 0, 1; e = 0..3, i.e. 8 terms for every virtual lane), accumulated with fma in
// that order from 0.  The 32 partial sums are then combined as a butterfly with distances 16, 8, 4, 2, 1 (every
// stage adds the partial of the virtual lane whose index differs in that bit).  That is the reduction a 32-wide
// SIMD xor-shuffle sum forms; float addition is commutative, so only the pairing matters, not operand order.
// Here a sub-group has 16 lanes and lane j owns virtual lanes j and j + 16, so the distance-16 stage is an add
// inside the lane and the other four are xor shuffles.  Several dots (2 rows x the tokens, padded to a power of
// two) are reduced together: at each stage a lane keeps half of its live values and trades the other half with
// its partner, so a stage costs one shuffle per kept value.
//
// Data layout (the caller's):
//   up_q8: 8192 rows (stream-major: row = c * 2048 + d) of 272 bytes: 256 int8 values, then 8 fp16 scales (one
//          per block of 32 values).  Each value is scale * int8, the Q8_0 rule (ggml's block_q8_0, MIT).
//   part:  the down pass's partial dots, float [(k * 16 + chunk) * 260 + row], chunk = c * 4 + j;
//   ssq:   its sums of squares, float [k * 16 + chunk];
//   fold:  optional, already-folded act and scale: float [k * 256 + r] then [T * 256 + k * 4 + c] (null: fold here).
//   mixed_q81: block (d / 32) of 36 bytes: fp16 scale, fp16 sum, 32 int8 (ggml's block_q8_1, MIT).
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace archi_own {

constexpr int kHcEmbd = 2048;                    // columns per stream (n_embd)
constexpr int kHcStreams = 4;                    // hc
constexpr int kHcRank = 256;                     // hc_lr
constexpr int kHcPartRows = kHcRank + kHcStreams;  // low-rank rows, then the inject rows
constexpr int kHcChunks = 16;                    // down chunks per token (4 per stream)
constexpr int kHcChunksPerStream = kHcChunks / kHcStreams;
constexpr int kHcUpRowBytes = kHcRank + kHcRank / 32 * 2;  // 272
constexpr int kHcMaxTokens = 8;
static_assert(kHcEmbd == 2048 && kHcRank == 256 && kHcPartRows == 260 && kHcChunks == 16 && kHcChunksPerStream == 4 &&
                  kHcUpRowBytes == 272,
              "Qwen4-35B-A3B hc geometry");
// the dot's tree: 256 values = 32 virtual lanes x 2 rounds (s) x 4 columns, so each virtual lane has exactly two float4
// operands (kHcDotRounds), and the act table holds 256 / 4 = 64 float4 a token
constexpr int kHcDotRounds = kHcRank / (32 * 4);
static_assert(kHcDotRounds == 2, "two float4 a virtual lane");

// One token's buffers (device pointers).
struct HcUpToken {
    const float* resid = nullptr;     // R, streams x n_embd
    float* resid_out = nullptr;       // R' (may equal resid), written when apply
    const float* prev_out = nullptr;  // previous half's block output, n_embd
    const float* prev_inj = nullptr;  // previous half's injection, streams
    const float* norm_w = nullptr;    // RMSNorm weight, streams x n_embd
    float* scale_out = nullptr;       // rsqrt scales, streams (written by work-group 0)
    float* inj_out = nullptr;         // inject rows' sums, streams (work-group 0, when has_inject)
    float* mixed = nullptr;           // n_embd
    void* mixed_q81 = nullptr;        // n_embd / 32 q8_1 blocks, when write_q81
    float eps = 1e-6f;
    int apply = 0;
};

struct HcUpArgs {
    HcUpToken tok[kHcMaxTokens];
    const std::uint8_t* up_q8 = nullptr;
    const float* part = nullptr;
    const float* ssq = nullptr;
    const float* fold = nullptr;
    int n_tok = 0;
    int has_inject = 0;
    int write_q81 = 0;
};

namespace detail {

inline float logistic(float t) { return 1.0f / (1.0f + sycl::exp(-t)); }

// four int8 of a packed word, each times the block scale (scale * value, rounded once)
inline sycl::float4 q8_word(std::uint32_t packed, float blk_scale) {
    const float b0 = (float) ((std::int32_t) (packed << 24) >> 24);
    const float b1 = (float) ((std::int32_t) (packed << 16) >> 24);
    const float b2 = (float) ((std::int32_t) (packed << 8) >> 24);
    const float b3 = (float) ((std::int32_t) packed >> 24);
    return sycl::float4(blk_scale * b0, blk_scale * b1, blk_scale * b2, blk_scale * b3);
}

inline sycl::float4 q8_load(const std::uint8_t* row, int v) {
    const std::uint16_t* scales = reinterpret_cast<const std::uint16_t*>(row + kHcRank);
    const float blk_scale = static_cast<float>(sycl::bit_cast<sycl::half>(scales[v >> 5]));
    return q8_word(*reinterpret_cast<const std::uint32_t*>(row + v), blk_scale);
}

// running fma over the four lanes of w * a, in x, y, z, w order
inline float fma4(const sycl::float4& w, const sycl::float4& a, float run) {
    run = sycl::fma(w.x(), a.x(), run);
    run = sycl::fma(w.y(), a.y(), run);
    run = sycl::fma(w.z(), a.z(), run);
    return sycl::fma(w.w(), a.w(), run);
}

// Butterfly over the sub-group for LIVE values at once, stage distance DIST (8, 4, 2, 1).  While more than one
// value is live, the lane with bit DIST set keeps the upper half and gives away the lower, its partner the other
// way round; the kept slot becomes kept + received.  With one value left it is the plain xor sum.  Value e of the
// starting LIVE ends, complete, on lanes [e * 16 / LIVE, (e + 1) * 16 / LIVE).
template <int LIVE, int DIST>
inline float butterfly(const sycl::sub_group& sg, int lane, float* vals) {
    if constexpr (DIST == 0) {
        static_assert(LIVE == 1, "more values than the sub-group can finish");
        return vals[0];
    } else if constexpr (LIVE == 1) {
        vals[0] = vals[0] + sycl::permute_group_by_xor(sg, vals[0], DIST);
        return butterfly<1, DIST / 2>(sg, lane, vals);
    } else {
        constexpr int H = LIVE / 2;
        const bool upper = (lane & DIST) != 0;
#pragma unroll
        for (int s = 0; s < H; ++s) {
            const float outgoing = upper ? vals[s] : vals[H + s];
            const float kept = upper ? vals[H + s] : vals[s];
            vals[s] = kept + sycl::permute_group_by_xor(sg, outgoing, DIST);
        }
        return butterfly<H, DIST / 2>(sg, lane, vals);
    }
}

// fp16 can hold at most 65504: a larger magnitude is stored as +-65504 (a NaN passes through unchanged)
inline float fp16_range(float x) { return x > 65504.0f ? 65504.0f : (x < -65504.0f ? -65504.0f : x); }

inline std::int8_t q81_value(float x, float blk_scale, float blk_amax) {
    if (blk_amax == 0.0f) return 0;
    float r = sycl::round(x / blk_scale);
    r = r > 127.0f ? 127.0f : (r < -127.0f ? -127.0f : r);
    return static_cast<std::int8_t>(r);
}

constexpr int pow2_at_least(int n) { return n <= 1 ? 1 : 2 * pow2_at_least((n + 1) / 2); }

// T tokens; COLS columns per work-group (32 when the q8_1 blocks are written: a work-group then owns whole blocks);
// PRE: act and scale come folded in args.fold.
template <int T, int COLS, bool PRE>
sycl::event hc_up_q8_launch(sycl::queue& queue, const HcUpArgs& args) {
    static_assert(T >= 1 && T <= kHcMaxTokens, "1..8 tokens");
    static_assert(COLS == 16 || COLS == 32, "16 or 32 columns");
    constexpr int SG = 16;                              // lanes per sub-group
    constexpr int WG = COLS * 8;                        // work-items: 128 or 256
    constexpr int NSG = WG / SG;                        // sub-groups: 8 or 16
    constexpr int ROWS = kHcStreams * COLS;             // output rows of a work-group
    constexpr int ROWS_PER_SG = ROWS / NSG;             // 8
    // tokens padded to a power of two, and to at least 4: with fewer than 8 values in the butterfly, its last stages
    // run on one value each, and on the Xe2 iGPU (P12-1) those trailing single-value xor stages did not reproduce the
    // reference bits for T = 1, 2 (cause not identified; the device compiler may rewrite such a chain).  With 8 or more
    // values at most the final stage is a single-value one, and the bits matched for T = 1..6.  The padded values are 0.
    constexpr int TPAD = pow2_at_least(T < 4 ? 4 : T);
    constexpr int NVAL = 2 * TPAD;                      // dots reduced together: 2 rows x padded tokens
    constexpr int SPAN = SG / NVAL;                     // lanes that end holding one finished dot
    constexpr int ACT4 = kHcRank / 4;                   // float4 per token in the act table
    constexpr int GROUPS = kHcEmbd / COLS;
    static_assert(NVAL <= SG && ROWS_PER_SG % 2 == 0, "shape");
    static_assert(COLS != 32 || NSG >= T, "one sub-group per token for the q8_1 blocks");

    return queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::float4, 1> act_tab(sycl::range<1>((size_t) T * ACT4), cgh);
        sycl::local_accessor<float, 1> scale_tab(sycl::range<1>((size_t) T * kHcStreams), cgh);
        sycl::local_accessor<float, 1> gate_tab(sycl::range<1>((size_t) T * ROWS), cgh);
        sycl::local_accessor<float, 1> pre_tab(sycl::range<1>((size_t) T * ROWS), cgh);
        sycl::local_accessor<float, 1> out_tab(sycl::range<1>(COLS == 32 ? (size_t) T * COLS : 1), cgh);
        const HcUpArgs P = args;
        cgh.parallel_for(sycl::nd_range<1>((size_t) GROUPS * WG, WG), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const auto wg = item.get_group();
            const sycl::sub_group sg = item.get_sub_group();
            const int me = (int) item.get_local_id(0);
            const int lane = (int) sg.get_local_linear_id();
            const int sgid = (int) sg.get_group_linear_id();
            const int block = (int) wg.get_group_linear_id();
            const int col_base = block * COLS;
            float* act_f = reinterpret_cast<float*>(&act_tab[0]);

            // (1)(2) the stream scales and the low-rank activation
            if constexpr (PRE) {
                for (int q = me; q < T * ACT4; q += WG)
                    act_tab[q] = *reinterpret_cast<const sycl::float4*>(P.fold + 4 * q);
                if (me < T * kHcStreams) scale_tab[me] = P.fold[T * kHcRank + me];
            } else {
                if (me < T * kHcStreams) {
                    const int k = me / kHcStreams, c = me % kHcStreams;
                    const float* sq = P.ssq + k * kHcChunks + c * kHcChunksPerStream;
                    float total = 0.0f;
                    for (int j = 0; j < kHcChunksPerStream; ++j) total += sq[j];
                    const float sc = sycl::rsqrt(total / (float) kHcEmbd + P.tok[k].eps);
                    scale_tab[me] = sc;
                    if (block == 0) P.tok[k].scale_out[c] = sc;
                }
                sycl::group_barrier(wg);
                const bool do_inject = block == 0 && P.has_inject != 0;
                for (int q = me; q < T * kHcPartRows; q += WG) {
                    const int k = q / kHcPartRows, row = q % kHcPartRows;
                    if (row >= kHcRank && !do_inject) continue;
                    float z = 0.0f;
                    for (int c = 0; c < kHcStreams; ++c) {
                        const float* src = P.part + (size_t) (k * kHcChunks + c * kHcChunksPerStream) * kHcPartRows + row;
                        float chunk_sum = 0.0f;
                        for (int j = 0; j < kHcChunksPerStream; ++j) chunk_sum += src[(size_t) j * kHcPartRows];
                        z = sycl::fma(scale_tab[k * kHcStreams + c], chunk_sum, z);
                    }
                    if (row < kHcRank) {
                        const float y = z / (float) kHcStreams;
                        act_f[k * kHcRank + row] = y / (1.0f + sycl::exp(-y));
                    } else {
                        P.tok[k].inj_out[row - kHcRank] = z;
                    }
                }
            }
            sycl::group_barrier(wg);

            // (4, first part) r', its write-back and r' * w_norm * scale, ahead of the dots.  Slot (k, c, col) =
            // k * ROWS + c * COLS + col, the dot rows' order.
            for (int q = me; q < T * ROWS; q += WG) {
                const int k = q / ROWS, rr = q % ROWS, c = rr / COLS, col = rr % COLS;
                const HcUpToken& tk = P.tok[k];
                const size_t at = (size_t) c * kHcEmbd + col_base + col;
                float rv = tk.resid[at];
                if (tk.apply) {
                    const float mix_w = 2.0f * logistic(tk.prev_inj[c] / (float) kHcStreams);
                    rv = sycl::fma(tk.prev_out[col_base + col], mix_w, rv);
                    tk.resid_out[at] = rv;
                }
                pre_tab[q] = rv * tk.norm_w[at] * scale_tab[k * kHcStreams + c];
            }
            sycl::group_barrier(wg);

            // (3) the dots.  Sub-group sgid owns rows [sgid * ROWS_PER_SG, +ROWS_PER_SG), two at a time; dot (token
            // k, row h of the pair) is value 2 k + h.
            const int fin = lane / SPAN;
            const int fin_k = fin >> 1, fin_h = fin & 1;
            const bool finisher = fin_k < T && lane % SPAN == 0;
#pragma unroll 1
            for (int pair = 0; pair < ROWS_PER_SG; pair += 2) {
                const int row0 = sgid * ROWS_PER_SG + pair;
                sycl::float4 w_a[2][2], w_b[2][2];   // virtual lanes "lane" (a) and "lane + 16" (b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int rr = row0 + h, c = rr / COLS, col = rr % COLS;
                    const std::uint8_t* row = P.up_q8 + ((size_t) c * kHcEmbd + col_base + col) * kHcUpRowBytes;
#pragma unroll
                    for (int s = 0; s < 2; ++s) w_a[h][s] = q8_load(row, 4 * lane + 128 * s);
#pragma unroll
                    for (int s = 0; s < 2; ++s) w_b[h][s] = q8_load(row, 64 + 4 * lane + 128 * s);
                }
                float vals[NVAL];
#pragma unroll
                for (int s = 0; s < NVAL; ++s) vals[s] = 0.0f;
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    sycl::float4 x_a[2], x_b[2];
#pragma unroll
                    for (int s = 0; s < 2; ++s) x_a[s] = act_tab[k * ACT4 + lane + 32 * s];
#pragma unroll
                    for (int s = 0; s < 2; ++s) x_b[s] = act_tab[k * ACT4 + 16 + lane + 32 * s];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float pa = 0.0f, pb = 0.0f;
#pragma unroll
                        for (int s = 0; s < 2; ++s) pa = fma4(w_a[h][s], x_a[s], pa);
#pragma unroll
                        for (int s = 0; s < 2; ++s) pb = fma4(w_b[h][s], x_b[s], pb);
                        vals[2 * k + h] = pa + pb;   // the distance-16 stage, inside the lane
                    }
                }
                const float dot = butterfly<NVAL, SG / 2>(sg, lane, vals);
                if (finisher) {
                    // the gated term, stored rounded: the column sum below only adds (the product cannot be fused into
                    // that addition by the device compiler, whatever its contraction rules)
                    const int slot = fin_k * ROWS + row0 + fin_h;
                    gate_tab[slot] = pre_tab[slot] * logistic(dot);
                }
            }
            sycl::group_barrier(wg);

            // (4, second part) the column sums over the streams, in stream order
            for (int q = me; q < T * COLS; q += WG) {
                const int k = q / COLS, col = q % COLS;
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < kHcStreams; ++c) {
                    acc += gate_tab[k * ROWS + c * COLS + col];
                }
                const float m = acc / (float) kHcStreams;
                P.tok[k].mixed[col_base + col] = m;
                if constexpr (COLS == 32) out_tab[q] = m;
            }

            // (5) q8_1: sub-group k quantizes token k's block; lane j holds columns j and j + 16 (the distance-16
            // stage of the 32-wide max / sum butterfly inside the lane, then 8..1 by shuffles)
            if constexpr (COLS == 32) {
                if (P.write_q81 != 0) {
                    sycl::group_barrier(wg);
                    if (sgid < T) {
                        const float lo_v = out_tab[sgid * COLS + lane], hi_v = out_tab[sgid * COLS + 16 + lane];
                        float big = sycl::fmax(sycl::fabs(lo_v), sycl::fabs(hi_v));
                        float tot = lo_v + hi_v;
#pragma unroll
                        for (int dist = SG / 2; dist >= 1; dist >>= 1) {
                            big = sycl::fmax(big, sycl::permute_group_by_xor(sg, big, dist));
                            tot = tot + sycl::permute_group_by_xor(sg, tot, dist);
                        }
                        const float bscale = fp16_range(big / 127.0f);
                        std::uint8_t* out = static_cast<std::uint8_t*>(P.tok[sgid].mixed_q81) + (size_t) (col_base / 32) * 36;
                        out[4 + lane] = (std::uint8_t) q81_value(lo_v, bscale, big);
                        out[20 + lane] = (std::uint8_t) q81_value(hi_v, bscale, big);
                        if (lane == 0) {
                            std::uint16_t* head = reinterpret_cast<std::uint16_t*>(out);
                            head[0] = sycl::bit_cast<std::uint16_t>(sycl::half(bscale));
                            head[1] = sycl::bit_cast<std::uint16_t>(sycl::half(fp16_range(tot)));
                        }
                    }
                }
            }
        });
    });
}

template <int T, int COLS>
sycl::event hc_up_q8_cols(sycl::queue& queue, const HcUpArgs& args) {
    return args.fold != nullptr ? hc_up_q8_launch<T, COLS, true>(queue, args) : hc_up_q8_launch<T, COLS, false>(queue, args);
}

}  // namespace detail

// T known at compile time (args.n_tok must equal T).  32 columns a work-group when the q8_1 blocks are written.
template <int T>
sycl::event hc_up_q8(sycl::queue& queue, const HcUpArgs& args) {
    return args.write_q81 != 0 ? detail::hc_up_q8_cols<T, 32>(queue, args) : detail::hc_up_q8_cols<T, 16>(queue, args);
}

}  // namespace archi_own
