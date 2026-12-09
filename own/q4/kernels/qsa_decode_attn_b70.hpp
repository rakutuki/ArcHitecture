// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/qsa_decode_attn_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/qsa_decode_attn_b70.hpp - ArcHitecture M4-2a: split-K decode attention over the selected cells for the
// 16/2 x 256 INT8 QSA layout (8 query heads per KV head, head size 256, one selection per query), tuned for the B70
// (Xe2, SIMD16).  Header only (SYCL 2020).  NOT bit-identical to the engine's kernel (exp2 instead of exp, a
// 16-lane score reduction): the gate is qsa_dec_attn_parity (1e-4 of the output scale against FP64).
//
// Layouts (the engine's, so the callers' buffers are unchanged):
//   kv       row = (page * n_kv_heads + kvh) * page_size + cell % page_size, page = page_table[cell / page_size]
//            (page < 0: the cell is masked, weight 0); k_q, v_q int8 [row * 256 + d]; k_scale, v_scale fp16 bits
//            [row * 4 + d / 64]
//   scratch  per query, `scratch_stride` floats: part_acc [n_chunks * 16 * 256], part_m = part_acc + n_chunks * 16 * 256,
//            part_l = part_m + n_chunks * 16; slot = kvh * n_chunks + chunk, index (slot * 8 + hl) [* 256 + d]
//   step     int32 [n_q][kStepCount]; the selection's cell count is step[kStepWidth]
//
// Chunk kernel: one work-group per (query, kv head, chunk of 64 selected cells), sub-group 16.  Scores: a sub-group takes
// cells sg, sg + WARPS, ... (two at a time); lane l holds dimensions [16 l, 16 l + 16) (one scale group), reads them as 4
// words, accumulates the 8 heads' products, scales by the lane's group scale, and the 16 partials of each head meet in a
// 15-shuffle reduce-scatter xor butterfly (lane l ends with head l).  Softmax per head by one sub-group, probabilities
// transposed (cell-major) into local memory; values: one work-item per dimension (variants 0, 1) or two (variant 2).
//   variant 0: work-group 256
//   variant 1: work-group 256 with the large register file (grf_size<256>)
//   variant 2: work-group 128, two dimensions per work-item in the value loop
// Merge kernel: log-sum-exp merge of the chunk partials, work-group 256 = one head's 256 dimensions.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace own::qsa_dec {

constexpr int kVariants = 3;
constexpr int kHD = 256, kG = 8, kChunk = 64, kSg = 16;
static_assert(kHD == 256 && kG == 8 && kG <= kSg, "Qwen4-35B-A3B: 16 query heads / 2 KV heads, head size 256");
constexpr int kStepWidth = 3, kStepCount = 4;   // = strata::kernels::QsaStep (the engine's glue asserts it)
constexpr float kLog2e = 1.4426950408889634f;

struct Int8Pools {
    const int8_t* k_q = nullptr;
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;
    const uint16_t* v_scale = nullptr;
    const int32_t* page_table = nullptr;
};

namespace detail {
namespace syclex = sycl::ext::oneapi::experimental;

inline float h2f(uint16_t bits) { return (float) sycl::bit_cast<sycl::half>(bits); }
inline float code_of(uint32_t w, int b) { return (float) (int) (int8_t) (uint8_t) (w >> (8 * b)); }

// sum over the 16 codes of 4 words x the 16 floats at qa, in order
inline float dot16(const uint32_t (&w)[4], const float* qa) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int b = 0; b < 4; ++b) s = sycl::fma(qa[4 * i + b], code_of(w[i], b), s);
    }
    return s;
}

// 16 lanes' partials of 16 heads (index 8..15 zero) -> lane l holds head l's sum (15 shuffles, reduce-scatter)
inline float reduce16(const sycl::sub_group& sg, const float (&p)[16], int l) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (l & 8) != 0;
        r8[i] = (hi ? p[i + 8] : p[i]) + sycl::permute_group_by_xor(sg, hi ? p[i] : p[i + 8], 8);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (l & 4) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + sycl::permute_group_by_xor(sg, hi ? r8[i] : r8[i + 4], 4);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (l & 2) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + sycl::permute_group_by_xor(sg, hi ? r4[i] : r4[i + 2], 2);
    }
    const bool hi1 = (l & 1) != 0;
    return (hi1 ? r2[1] : r2[0]) + sycl::permute_group_by_xor(sg, hi1 ? r2[0] : r2[1], 1);
}

template <int VAR>
struct ChunkK {
    static constexpr int WG = VAR == 2 ? 128 : 256;
    static constexpr int WARPS = WG / kSg;
    static constexpr int NC = 2;   // cells loaded and computed together in the score loop

    const float* q_all;
    Int8Pools p;
    const int32_t* ids_all;
    const int32_t* step_all;
    int n_kv_heads, page_size;
    float scale;
    float* part_acc_all;
    float* part_m_all;
    float* part_l_all;
    int n_chunks, cap;
    long long scratch_stride;
    sycl::local_accessor<float, 1> sq;             // [8 * 256] this KV head's query heads
    sycl::local_accessor<float, 1> sp;             // [8 * 64] scores
    sycl::local_accessor<sycl::float4, 1> spt;     // [64 * 3] probabilities, cell-major
    sycl::local_accessor<long long, 1> srow;       // [64] pool row of each cell, -1 masked

    auto get(syclex::properties_tag) const {
        if constexpr (VAR == 1)
            return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<kSg>};
        else
            return syclex::properties{syclex::sub_group_size<kSg>};
    }

    void operator()(sycl::nd_item<3> it) const {
        const auto grp = it.get_group();
        const sycl::sub_group sg = it.get_sub_group();
        const size_t z = it.get_group(0);
        const float* q = q_all + z * (size_t) (n_kv_heads * kG) * kHD;
        const int32_t* ids = ids_all + z * (size_t) cap;
        const int32_t* step = step_all + z * kStepCount;
        float* part_acc = part_acc_all + z * (size_t) scratch_stride;
        float* part_m = part_m_all + z * (size_t) scratch_stride;
        float* part_l = part_l_all + z * (size_t) scratch_stride;
        const int n_ids = step[kStepWidth];
        const int chunk = (int) it.get_group(2), kvh = (int) it.get_group(1);
        const int t = (int) it.get_local_id(2);
        const int lane = (int) sg.get_local_linear_id(), sgid = (int) sg.get_group_linear_id();
        const int c0 = chunk * kChunk;
        const int n_here = sycl::min(kChunk, n_ids - c0);
        const int slot = kvh * n_chunks + chunk;
        if (n_here <= 0) {   // uniform across the group; the merge skips these maxima
            if (t < kG) { part_m[slot * kG + t] = -FLT_MAX; part_l[slot * kG + t] = 0.0f; }
            return;
        }
        for (int i = t; i < kG * kHD; i += WG) sq[i] = q[(size_t) (kvh * kG) * kHD + i];
        if (t < kChunk) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        sycl::group_barrier(grp);

        // ---- scores
        for (int i = 0; i < kChunk / WARPS; i += NC) {
            int cc[NC];
            bool ok[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = sgid + WARPS * (i + j);
                ok[j] = cc[j] < n_here && srow[cc[j]] >= 0;
                all_ok = all_ok && ok[j];
            }
            if (all_ok) {
                uint32_t w[NC][4];
                float sc[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const long long row = srow[cc[j]];
                    const uint32_t* kw = reinterpret_cast<const uint32_t*>(p.k_q + row * kHD + lane * 16);
#pragma unroll
                    for (int k = 0; k < 4; ++k) w[j][k] = kw[k];
                    sc[j] = h2f(p.k_scale[row * 4 + (lane >> 2)]);
                }
                float pp[NC][16];
#pragma unroll
                for (int h = 0; h < kG; ++h) {
                    const float* qa = &sq[h * kHD + lane * 16];
#pragma unroll
                    for (int j = 0; j < NC; ++j) pp[j][h] = sc[j] * dot16(w[j], qa);
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    for (int h = kG; h < 16; ++h) pp[j][h] = 0.0f;
                    const float r1 = reduce16(sg, pp[j], lane);
                    if (lane < kG) sp[lane * kChunk + cc[j]] = r1 * scale;
                }
            } else {
                for (int j = 0; j < NC; ++j) {   // a masked or out-of-range cell among them: one cell at a time
                    const int c = cc[j];
                    if (!ok[j]) {
                        if (lane < kG) sp[lane * kChunk + c] = -FLT_MAX;
                        continue;
                    }
                    const long long row = srow[c];
                    const uint32_t* kw = reinterpret_cast<const uint32_t*>(p.k_q + row * kHD + lane * 16);
                    uint32_t w[4];
                    for (int k = 0; k < 4; ++k) w[k] = kw[k];
                    const float sc = h2f(p.k_scale[row * 4 + (lane >> 2)]);
                    float pp[16];
                    for (int h = 0; h < kG; ++h) pp[h] = sc * dot16(w, &sq[h * kHD + lane * 16]);
                    for (int h = kG; h < 16; ++h) pp[h] = 0.0f;
                    const float r1 = reduce16(sg, pp, lane);
                    if (lane < kG) sp[lane * kChunk + c] = r1 * scale;
                }
            }
        }
        sycl::group_barrier(grp);

        // ---- softmax over the chunk: sub-group s takes heads s, s + WARPS, ...; lane l the cells l, l + 16, l + 32, l + 48
        for (int h = sgid; h < kG; h += WARPS) {
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sp[h * kChunk + lane + 16 * i];
            float m = sycl::fmax(sycl::fmax(v[0], v[1]), sycl::fmax(v[2], v[3]));
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = sycl::fmax(m, sycl::permute_group_by_xor(sg, m, o));
            float* pt = reinterpret_cast<float*>(&spt[0]);
            float e[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = lane + 16 * i;
                e[i] = (m > -1e30f && c < n_here && srow[c] >= 0) ? sycl::native::exp2((v[i] - m) * kLog2e) : 0.0f;
                pt[c * kG + h] = e[i];
            }
            float l = (e[0] + e[1]) + (e[2] + e[3]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) l += sycl::permute_group_by_xor(sg, l, o);
            if (lane == 0) { part_m[slot * kG + h] = m; part_l[slot * kG + h] = l; }
        }
        sycl::group_barrier(grp);

        // ---- values
        if constexpr (VAR != 2) {
            const int d = t;
            float acc[kG];
#pragma unroll
            for (int h = 0; h < kG; ++h) acc[h] = 0.0f;
            const auto fold = [&](int c, float v) {
#pragma unroll
                for (int g4 = 0; g4 < kG / 4; ++g4) {
                    const sycl::float4 w = spt[(size_t) c * (kG / 4) + g4];
                    acc[4 * g4] = sycl::fma(w.x(), v, acc[4 * g4]);
                    acc[4 * g4 + 1] = sycl::fma(w.y(), v, acc[4 * g4 + 1]);
                    acc[4 * g4 + 2] = sycl::fma(w.z(), v, acc[4 * g4 + 2]);
                    acc[4 * g4 + 3] = sycl::fma(w.w(), v, acc[4 * g4 + 3]);
                }
            };
            const auto vval = [&](long long row) {
                return (float) p.v_q[row * kHD + d] * h2f(p.v_scale[row * 4 + (d >> 6)]);
            };
            int c = 0;
            for (; c + 4 <= n_here; c += 4) {
                const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
                if ((r0 | r1 | r2 | r3) < 0) break;
                const float v0 = vval(r0), v1 = vval(r1), v2 = vval(r2), v3 = vval(r3);
                fold(c, v0);
                fold(c + 1, v1);
                fold(c + 2, v2);
                fold(c + 3, v3);
            }
            for (; c < n_here; ++c) {
                if (srow[c] < 0) continue;
                fold(c, vval(srow[c]));
            }
            for (int h = 0; h < kG; ++h) part_acc[((size_t) slot * kG + h) * kHD + d] = acc[h];
        } else {
            const int d0 = 2 * t;   // dimensions d0, d0 + 1 share one scale group
            float acc0[kG], acc1[kG];
#pragma unroll
            for (int h = 0; h < kG; ++h) { acc0[h] = 0.0f; acc1[h] = 0.0f; }
            const auto fold2 = [&](int c, float va, float vb) {
#pragma unroll
                for (int g4 = 0; g4 < kG / 4; ++g4) {
                    const sycl::float4 w = spt[(size_t) c * (kG / 4) + g4];
                    acc0[4 * g4] = sycl::fma(w.x(), va, acc0[4 * g4]);
                    acc0[4 * g4 + 1] = sycl::fma(w.y(), va, acc0[4 * g4 + 1]);
                    acc0[4 * g4 + 2] = sycl::fma(w.z(), va, acc0[4 * g4 + 2]);
                    acc0[4 * g4 + 3] = sycl::fma(w.w(), va, acc0[4 * g4 + 3]);
                    acc1[4 * g4] = sycl::fma(w.x(), vb, acc1[4 * g4]);
                    acc1[4 * g4 + 1] = sycl::fma(w.y(), vb, acc1[4 * g4 + 1]);
                    acc1[4 * g4 + 2] = sycl::fma(w.z(), vb, acc1[4 * g4 + 2]);
                    acc1[4 * g4 + 3] = sycl::fma(w.w(), vb, acc1[4 * g4 + 3]);
                }
            };
            const auto vpair = [&](long long row, float& va, float& vb) {
                const uint16_t two = *reinterpret_cast<const uint16_t*>(p.v_q + row * kHD + d0);
                const float sc = h2f(p.v_scale[row * 4 + (d0 >> 6)]);
                va = (float) (int) (int8_t) (uint8_t) (two & 0xFF) * sc;
                vb = (float) (int) (int8_t) (uint8_t) (two >> 8) * sc;
            };
            int c = 0;
            for (; c + 4 <= n_here; c += 4) {
                const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
                if ((r0 | r1 | r2 | r3) < 0) break;
                float a0, b0, a1, b1, a2, b2, a3, b3;
                vpair(r0, a0, b0);
                vpair(r1, a1, b1);
                vpair(r2, a2, b2);
                vpair(r3, a3, b3);
                fold2(c, a0, b0);
                fold2(c + 1, a1, b1);
                fold2(c + 2, a2, b2);
                fold2(c + 3, a3, b3);
            }
            for (; c < n_here; ++c) {
                if (srow[c] < 0) continue;
                float a, b;
                vpair(srow[c], a, b);
                fold2(c, a, b);
            }
            for (int h = 0; h < kG; ++h) {
                part_acc[((size_t) slot * kG + h) * kHD + d0] = acc0[h];
                part_acc[((size_t) slot * kG + h) * kHD + d0 + 1] = acc1[h];
            }
        }
    }
};

template <int VAR>
sycl::event launch_chunk(sycl::queue& q, const float* q_all, const Int8Pools& p, const int32_t* ids_all,
                         const int32_t* step_all, int n_kv_heads, int page_size, float scale, float* part_acc,
                         float* part_m, float* part_l, int n_chunks, size_t n_q, int cap, long long scratch_stride) {
    using K = ChunkK<VAR>;
    return q.submit([&](sycl::handler& hd) {
        K k{q_all, p, ids_all, step_all, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
            scratch_stride,
            sycl::local_accessor<float, 1>(sycl::range<1>(kG * kHD), hd),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) kG * kChunk), hd),
            sycl::local_accessor<sycl::float4, 1>(sycl::range<1>(kChunk * kG / 4), hd),
            sycl::local_accessor<long long, 1>(sycl::range<1>(kChunk), hd)};
        hd.parallel_for(sycl::nd_range<3>({n_q, (size_t) n_kv_heads, (size_t) n_chunks * K::WG}, {1, 1, (size_t) K::WG}), k);
    });
}

// merge_active: stop at the last chunk with cells (the later ones hold only -FLT_MAX maxima); otherwise all n_chunks
inline sycl::event launch_merge(sycl::queue& q, const float* part_acc_all, const float* part_m_all, const float* part_l_all,
                                int n_chunks, float* attn_all, size_t n_head, size_t n_q, long long scratch_stride,
                                const int32_t* step_all, bool merge_active) {
    return q.parallel_for(sycl::nd_range<2>({n_q, n_head * kHD}, {1, kHD}),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSg)]] {
        const size_t y = it.get_group(0);
        const float* part_acc = part_acc_all + y * (size_t) scratch_stride;
        const float* part_m = part_m_all + y * (size_t) scratch_stride;
        const float* part_l = part_l_all + y * (size_t) scratch_stride;
        float* attn = attn_all + y * n_head * kHD;
        int nc = n_chunks;
        if (merge_active) {
            const int n_ids = step_all[y * kStepCount + kStepWidth];
            const int reach = n_ids <= 0 ? 0 : 1 + (n_ids - 1) / kChunk;
            nc = sycl::min(reach, n_chunks);
        }
        const int h = (int) it.get_group(1);
        const int kvh = h / kG, hl = h % kG;
        const int d = (int) it.get_local_id(1);
        float M = -FLT_MAX;
        for (int c = 0; c < nc; ++c) M = sycl::fmax(M, part_m[(kvh * n_chunks + c) * kG + hl]);
        float L = 0.0f, acc = 0.0f;
        for (int c = 0; c < nc; ++c) {
            const int slot = kvh * n_chunks + c;
            const float m = part_m[slot * kG + hl];
            if (m == -FLT_MAX) continue;
            const float w = sycl::native::exp2((m - M) * kLog2e);
            L = sycl::fma(part_l[slot * kG + hl], w, L);
            acc = sycl::fma(part_acc[((size_t) slot * kG + hl) * kHD + d], w, acc);
        }
        attn[(size_t) h * kHD + d] = L > 0.0f ? acc / L : 0.0f;
    });
}
}  // namespace detail

/// Chunk + merge for n_q queries; returns the merge's event.  q_all [n_q, n_kv_heads * 8, 256], ids_all [n_q, cap],
/// step_all [n_q, kStepCount], attn_all [n_q, n_kv_heads * 8, 256]; scratch = part_acc (part_m and part_l follow it, see
/// the layout above) with `scratch_stride` floats per query.  variant outside 0..kVariants - 1 runs 0.
inline sycl::event launch_int8_256_8(sycl::queue& q, const float* q_all, const Int8Pools& p, const int32_t* ids_all,
                                      const int32_t* step_all, int n_kv_heads, int page_size, float scale, float* scratch,
                                      int n_chunks, size_t n_q, int cap, long long scratch_stride, bool merge_active,
                                      float* attn_all, int variant) {
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * n_kv_heads * kG * kHD;
    float* part_l = part_m + (size_t) n_chunks * n_kv_heads * kG;
    switch (variant) {
        case 1: detail::launch_chunk<1>(q, q_all, p, ids_all, step_all, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, n_q, cap, scratch_stride); break;
        case 2: detail::launch_chunk<2>(q, q_all, p, ids_all, step_all, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, n_q, cap, scratch_stride); break;
        default: detail::launch_chunk<0>(q, q_all, p, ids_all, step_all, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, n_q, cap, scratch_stride); break;
    }
    return detail::launch_merge(q, part_acc, part_m, part_l, n_chunks, attn_all, (size_t) n_kv_heads * kG, n_q, scratch_stride,
                                step_all, merge_active);
}

}  // namespace own::qsa_dec
