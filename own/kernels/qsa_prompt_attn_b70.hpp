// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/qsa_prompt_attn_b70.hpp - ArcHitecture M4-2b: prefill attention over the selected cells for the 24/2 x 256
// INT8 QSA layout (12 query heads per KV head, head size 256, one selection per query) on the B70's matrix engines (Xe2,
// SIMD16, joint_matrix 8x16x16 FP16 with FP32 accumulation).  Header only (SYCL 2020).  NOT bit-identical to the engine's
// kernel (native exp2, the padding rows skipped): the gate is qsa_prompt_attn_parity (--ab) against FP64 and against the
// FP32 decode kernel.
//
// Layouts (the engine's, so the callers' buffers are unchanged):
//   kv       row = (page * n_kv + kvh) * page_size + cell % page_size, page = page_table[cell / page_size]
//            (page < 0: the cell is masked, weight 0); k_q, v_q int8 [row * 256 + d]; k_scale, v_scale fp16 bits
//            [row * 4 + d / 64]
//   step     int32 [n_q][kStepCount]; the selection's cell count is step[kStepWidth]
//   q, attn  float [n_q][n_kv * 12][256]
//
// Scheme: a work-group of 8 sub-groups takes one (query, KV head) and walks its selected cells 16 at a time with an
// online softmax.  Sub-groups 2g and 2g + 1 own dims [64g, 64g + 64) (int8 scale group g) for q.k and p.v, rows 0-7 and
// 8-15 of q and of the output (12 heads + 4 zero rows).  K and V rows are gathered as FP16 (int8 codes are exact), the
// per-64 scales are applied in FP32 to each group's q.k partial and folded into p for p.v.  q and p are split into FP16
// hi + lo (two products each).  The four groups' partials are added in a fixed order.  q and the output stay in
// registers as joint_matrix tiles; the output is scaled by the softmax correction and the change of V scale per chunk.
//   variant 0: four barriers a chunk, K and V gathered together (16-byte loads), 25.3 KiB of local memory
//   variant 1: three barriers a chunk; the next chunk's K and V are gathered while this chunk's softmax runs
//              (K single-buffered, V double-buffered), 31.2 KiB of local memory (four work-groups a core)
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#ifndef STRATA_DEVICE_NOT_INTEL
#define STRATA_DEVICE_NOT_INTEL 0
#endif

namespace own::qsa_pf {

constexpr int kVariants = 2;
constexpr int kHD = 256;          // head size
constexpr int kG = 12;            // query heads per KV head (+ 4 zero rows: two 8-row tiles)
constexpr int kR = 16;            // rows of q, p and the output
constexpr int kNG = 4;            // 64-dim groups (int8 scale groups)
constexpr int kSgs = 16;          // sub-group size
constexpr int kNsg = 2 * kNG;     // sub-groups: a group's dims x a tile of 8 rows
constexpr int kWg = kNsg * kSgs;  // work-items
constexpr int kCh = 16;           // cells a chunk
constexpr int kTm = 8, kTn = 16, kTk = 16;
constexpr int kQs = kHD + 8;      // row strides in halves (16-byte aligned rows)
constexpr int kKr = kHD + 8;
constexpr int kStepWidth = 3, kStepCount = 4;   // = strata::kernels::QsaStep (the engine's glue asserts it)
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
// Lazy rescaling: a row's softmax reference moves only when a score exceeds it by more than 2^kTau, so p <= 2^kTau, and
// p' = p * vscale / (largest V scale so far) * 2^(14 - kTau) stays within FP16.
constexpr float kTau = 8.0f;
constexpr float kPScale = 16384.0f / 256.0f;   // 2^(14 - kTau)

static_assert(kCh == kSgs, "the p split gives each lane of a sub-group one cell");
static_assert(kCh == kTn && kCh == kTk, "one cell tile and one k step a chunk");

struct Int8Pools {
    const int8_t* k_q = nullptr;
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;
    const uint16_t* v_scale = nullptr;
    const int32_t* page_table = nullptr;
};

namespace detail {
namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace ix = sycl::ext::intel::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using sycl::half;

inline float h2f(uint16_t bits) { return (float) sycl::bit_cast<sycl::half>(bits); }

// a local accessor's element `off` (row-major) as the multi_ptr joint_matrix loads from and stores to
template <typename A>
inline auto at(const A& a, size_t off) {
    return a.template get_multi_ptr<sycl::access::decorated::no>() + off;
}

template <int VAR>
struct PfK {
    static_assert(VAR == 0 || VAR == 1, "variant");
    static constexpr int NB = VAR == 1 ? 2 : 1;                       // buffers of rows, ks, vs
    static constexpr size_t KV_HALVES = (size_t) (VAR == 1 ? 3 : 2) * kCh * kKr;   // K, V (V twice in variant 1); q at the start
    static constexpr size_t PART_FLOATS = VAR == 1 ? (size_t) kR * kCh : (size_t) kNG * kR * kCh;
    static constexpr size_t SCR_FLOATS = (size_t) 2 * kNG * kR * kCh / 2;   // p' hi + lo per group: 2048 halves
    static constexpr size_t LOCAL_BYTES = KV_HALVES * 2 + (size_t) NB * kCh * kNG * 4 * 2 + (size_t) NB * kCh * 8 +
                                          PART_FLOATS * 4 + SCR_FLOATS * 4 + (size_t) 3 * kR * 4;
    static_assert(KV_HALVES >= (size_t) 2 * kR * kQs, "q's staging must fit in the K/V rows");
    static_assert(VAR == 0 || (size_t) 3 * kR * kCh <= SCR_FLOATS, "q.k partials 1..3 alias the p' planes");
    static_assert(LOCAL_BYTES <= 32768, "four work-groups a core need <= 32 KiB of local memory");

    const float* qv;
    Int8Pools p;
    const int32_t* ids;
    const int32_t* steps;
    int64_t cap, n_kv, page_size;
    float scale_log2;
    float* attn;
    sycl::local_accessor<half, 1> kvq;        // K [CH][KR], V [CH][KR] (variant 1: V [2][CH][KR]); at the start q hi, lo [R][QS]
    sycl::local_accessor<float, 1> ks, vs;    // [NB][CH][NG]
    sycl::local_accessor<long long, 1> rows;  // [NB][CH]
    sycl::local_accessor<float, 1> part;      // variant 0: q.k partials [NG][R][CH], then p; variant 1: partial 0 / p [R][CH]
    sycl::local_accessor<float, 1> scr;       // p' hi/lo [2 NG][R][CH] halves; variant 1: partials 1..3 [3][R][CH] first
    sycl::local_accessor<float, 1> mrow, lsum, alpha;   // [R]
    uint32_t zbits;                           // 0 at run time (split_hw)

    // x as FP16 hi + lo through the hardware f16 -> f32 conversion.  zbits is a runtime zero the device compiler cannot
    // fold: without it the round trip is taken for exact and lo comes out zero
    void split_hw(float x, half& hi, half& lo) const {
        hi = half(x);
        float hf = static_cast<float>(hi);
        hf = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(hf) ^ zbits);
        lo = half(x - hf);
    }

    void operator()(sycl::nd_item<2> it) const {
#if defined(STRATA_DEVICE_NOT_INTEL) && STRATA_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto grp = it.get_group();
        // work-group barriers fence local memory only: every exchange between work-items goes through local memory, the
        // global inputs are read-only and the output is written once
        auto wg_barrier = [&]() { it.barrier(sycl::access::fence_space::local_space); };
        const auto sg = it.get_sub_group();
        const int64_t qi = (int64_t) it.get_group(0), kvh = (int64_t) it.get_group(1);
        const int t = (int) it.get_local_id(1), s = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int g = s / 2, mt = s % 2;   // this sub-group's dim group and row tile
        const int64_t n_head = n_kv * kG;
        const float* qp = qv + qi * n_head * kHD + kvh * kG * kHD;
        float* out = attn + qi * n_head * kHD + kvh * kG * kHD;
        const int32_t* sel = ids + qi * cap;
        const int n = steps[qi * kStepCount + kStepWidth];
        const size_t KH = 0, QH = 0, QL = (size_t) kR * kQs;
        auto VH = [](int b) -> size_t { return (size_t) (VAR == 1 ? 1 + b : 1) * kCh * kKr; };
        // p' hi/lo planes as halves over scr, as multi_ptr for the matrix loads
        half* const ppw = reinterpret_cast<half*>(&scr[0]);
        const auto ppm = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(ppw);
        constexpr int PLANE = kR * kCh;   // halves of a p' plane, floats of a q.k partial
        // q.k partial `gg`, element idx = row * CH + cell
        auto partf = [&](int gg, int idx) -> float& {
            if constexpr (VAR == 0) return part[(size_t) gg * PLANE + idx];
            else return gg == 0 ? part[idx] : scr[(size_t) (gg - 1) * PLANE + idx];
        };

        // q: 12 heads + 4 zero rows, times 2^(14 - e) for its largest |value| < 2^e, as FP16 hi + lo
        float qm = 0.0f;
        for (int i = t; i < kG * kHD; i += kWg) qm = sycl::fmax(qm, sycl::fabs(qp[i]));
        qm = sycl::reduce_over_group(grp, qm, sycl::maximum<float>());
        const int qe = qm > 0.0f ? (int) ((sycl::bit_cast<uint32_t>(qm) >> 23) & 0xFF) - 126 : 0;   // qm < 2^qe
        const float qup = sycl::ldexp(1.0f, 14 - qe), qdown = sycl::ldexp(scale_log2, qe - 14);
        for (int i = t; i < kR * kHD; i += kWg) {
            const int r = i / kHD, d = i % kHD;
            half hi, lo;
            split_hw(r < kG ? qp[r * kHD + d] * qup : 0.0f, hi, lo);
            kvq[QH + (size_t) r * kQs + d] = hi;
            kvq[QL + (size_t) r * kQs + d] = lo;
        }
        if (t < kR) { mrow[t] = kNegInf; lsum[t] = 0.0f; alpha[t] = 1.0f; }
        wg_barrier();
        // this sub-group's q: its 8 rows x 4 steps of 16 of its 64 dims, hi and lo, kept in registers
        mx::joint_matrix<sycl::sub_group, half, mx::use::a, kTm, kTk, mx::layout::row_major> qa[4], qb[4];
        for (int kk = 0; kk < 4; ++kk) {
            const size_t off = (size_t) mt * kTm * kQs + (size_t) g * 64 + (size_t) kk * kTk;
            mx::joint_matrix_load(sg, qa[kk], at(kvq, QH + off), kQs);
            mx::joint_matrix_load(sg, qb[kk], at(kvq, QL + off), kQs);
        }
        // this sub-group's 8 output rows x its 64 dims, in units of `unit` (the largest V scale so far / kPScale)
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, kTm, kTn> acc[4];
        for (int nt = 0; nt < 4; ++nt) mx::joint_matrix_fill(sg, acc[nt], 0.0f);
        float unit = 0.0f;

        // the pool rows of the chunk at `base` into rows[b]; -1: a cell past the end or a page the KV streaming could not
        // make resident
        auto resolve = [&](int b, int base) {
            if (t < kCh) {
                long long r = -1;
                if (base + t < n) {
                    const int cell = sel[base + t];
                    const long long page = (long long) p.page_table[cell / page_size];
                    if (page >= 0) r = (page * n_kv + kvh) * page_size + cell % page_size;
                }
                rows[(size_t) b * kCh + t] = r;
            }
        };
        // K into kvq[KH..], V into kvq[vh..] as FP16 (16 bytes a piece: 256 pieces, two a work-item), the chunk's scales into
        // ks / vs [sb]; rows from rows[rb]
        auto gather = [&](int rb, size_t vh, int sb) {
            for (int i = t; i < kCh * (kHD / 16); i += kWg) {
                const int c = i / (kHD / 16), pc = i % (kHD / 16);
                const long long r = rows[(size_t) rb * kCh + c];
                sycl::vec<half, 8> k0(half(0.0f)), k1(half(0.0f)), v0(half(0.0f)), v1(half(0.0f));
                if (r >= 0) {
                    const int64_t off = r * kHD + (int64_t) pc * 16;
                    sycl::vec<int8_t, 16> kx = *reinterpret_cast<const sycl::vec<int8_t, 16>*>(p.k_q + off);
                    sycl::vec<int8_t, 16> vx = *reinterpret_cast<const sycl::vec<int8_t, 16>*>(p.v_q + off);
                    const sycl::vec<int8_t, 8> kl = kx.template swizzle<0, 1, 2, 3, 4, 5, 6, 7>();
                    const sycl::vec<int8_t, 8> kh = kx.template swizzle<8, 9, 10, 11, 12, 13, 14, 15>();
                    const sycl::vec<int8_t, 8> vl = vx.template swizzle<0, 1, 2, 3, 4, 5, 6, 7>();
                    const sycl::vec<int8_t, 8> vh8 = vx.template swizzle<8, 9, 10, 11, 12, 13, 14, 15>();
                    k0 = kl.template convert<half>();
                    k1 = kh.template convert<half>();
                    v0 = vl.template convert<half>();
                    v1 = vh8.template convert<half>();
                }
                half* kd = &kvq[KH + (size_t) c * kKr + (size_t) pc * 16];
                half* vd = &kvq[vh + (size_t) c * kKr + (size_t) pc * 16];
                *reinterpret_cast<sycl::vec<half, 8>*>(kd) = k0;
                *reinterpret_cast<sycl::vec<half, 8>*>(kd + 8) = k1;
                *reinterpret_cast<sycl::vec<half, 8>*>(vd) = v0;
                *reinterpret_cast<sycl::vec<half, 8>*>(vd + 8) = v1;
            }
            // a cell's four scales are 8 bytes, 8-byte aligned: one 64-bit load; work-items 0-15 take K's, 16-31 V's
            if (t < 2 * kCh) {
                const bool isv = t >= kCh;
                const int c = isv ? t - kCh : t;
                const long long r = rows[(size_t) rb * kCh + c];
                float a[kNG] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (r >= 0) {
                    const uint16_t* sp = isv ? p.v_scale : p.k_scale;
                    const uint64_t w = *reinterpret_cast<const uint64_t*>(sp + r * kNG);
#pragma unroll
                    for (int j = 0; j < kNG; ++j) a[j] = h2f((uint16_t) (w >> (16 * j)));
                }
                const size_t base = ((size_t) sb * kCh + c) * kNG;
#pragma unroll
                for (int j = 0; j < kNG; ++j) {
                    if (isv) vs[base + j] = a[j];
                    else ks[base + j] = a[j];
                }
            }
        };
        // q.k of this sub-group's 8 rows and 64 dims against the K tile: 4 steps of 16 dims, hi and lo, into partial g
        auto qk = [&]() {
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, kTm, kTn> c;
            mx::joint_matrix_fill(sg, c, 0.0f);
            for (int kk = 0; kk < 4; ++kk) {
                mx::joint_matrix<sycl::sub_group, half, mx::use::b, kTk, kTn, mx::layout::col_major> b;
                mx::joint_matrix_load(sg, b, at(kvq, KH + (size_t) g * 64 + (size_t) kk * kTk), kKr);
                mx::joint_matrix_mad(sg, c, qa[kk], b, c);
                mx::joint_matrix_mad(sg, c, qb[kk], b, c);
            }
            if constexpr (VAR == 0) {
                mx::joint_matrix_store(sg, c, at(part, (size_t) g * PLANE + (size_t) mt * kTm * kCh), kCh, mx::layout::row_major);
            } else {
                if (g == 0)
                    mx::joint_matrix_store(sg, c, at(part, (size_t) mt * kTm * kCh), kCh, mx::layout::row_major);
                else
                    mx::joint_matrix_store(sg, c, at(scr, (size_t) (g - 1) * PLANE + (size_t) mt * kTm * kCh), kCh,
                                           mx::layout::row_major);
            }
        };
        // online softmax: rows 0-11 only, row t/8, CH/8 cells each, 8 neighbouring lanes a row (rows 12-15 stay zero: no
        // maximum, no sum, no exponentials); the groups' partials in order
        auto softmax = [&](int c0, int rb, int sb) {
            if (t < kG * 8) {
                constexpr int PER = kCh / 8;
                const int nh = sycl::min(kCh, n - c0);
                const int r = t / 8, sub = t % 8;
                float x[PER], mxv = kNegInf;
                for (int j = 0; j < PER; ++j) {
                    const int c = sub * PER + j, idx = r * kCh + c;
                    const size_t kb = ((size_t) sb * kCh + c) * kNG;
                    const float sc = (((partf(0, idx) * ks[kb] + partf(1, idx) * ks[kb + 1]) + partf(2, idx) * ks[kb + 2]) +
                                      partf(3, idx) * ks[kb + 3]);
                    x[j] = c < nh && rows[(size_t) rb * kCh + c] >= 0 ? sc * qdown : kNegInf;
                    mxv = sycl::fmax(mxv, x[j]);
                }
                for (int o = 1; o < 8; o <<= 1) mxv = sycl::fmax(mxv, sycl::permute_group_by_xor(sg, mxv, o));
                const float m_old = mrow[r];
                const float m_new = m_old == kNegInf || mxv > m_old + kTau ? mxv : m_old;
                float sum = 0.0f;
                for (int j = 0; j < PER; ++j) {
                    const float e = x[j] == kNegInf ? 0.0f : sycl::native::exp2(x[j] - m_new);
                    partf(0, r * kCh + sub * PER + j) = e;   // this work-item's own cells: read above, no one else's
                    sum += e;
                }
                for (int o = 1; o < 8; o <<= 1) sum += sycl::permute_group_by_xor(sg, sum, o);
                if (sub == 0) {
                    const float a = m_old == m_new ? 1.0f : m_old == kNegInf ? 0.0f : sycl::native::exp2(m_old - m_new);
                    alpha[r] = a;
                    lsum[r] = sycl::fma(lsum[r], a, sum);
                    mrow[r] = m_new;
                }
            }
        };
        // p.v of this sub-group's 8 rows and 64 dims: p' = p * vscale / (largest |V scale| so far) * kPScale, hi + lo, one
        // p' for this sub-group's V scale group
        auto pv = [&](size_t vh, int sb) {
            float vmax = sycl::fabs(vs[((size_t) sb * kCh + lane) * kNG + g]);   // CH == SGS: lane `lane` owns cell `lane`
            vmax = sycl::reduce_over_group(sg, vmax, sycl::maximum<float>());
            // the output so far into the new units when the largest V scale grows
            const float vdown = sycl::fmax(vmax * (1.0f / kPScale), unit);
            const float ratio = vdown > unit && unit > 0.0f ? unit / vdown : 1.0f;
            unit = vdown;
            const float vup = vdown > 0.0f ? 1.0f / vdown : 0.0f;
            const float w = vs[((size_t) sb * kCh + lane) * kNG + g] * vup;
            for (int k = 0; k < kTm; ++k) {
                const int r = mt * kTm + k;
                half hi, lo;
                if (r < kG) split_hw(partf(0, r * kCh + lane) * w, hi, lo);
                else { hi = half(0.0f); lo = half(0.0f); }   // the padding rows
                ppw[(size_t) (2 * g) * PLANE + (size_t) r * kCh + lane] = hi;
                ppw[(size_t) (2 * g + 1) * PLANE + (size_t) r * kCh + lane] = lo;
            }
            // An 8 x 16 accumulator gives each lane one column, its element i in row i (Xe's DPAS layout): scaled by element
            // order.  Skipped when no reference moved (the same for every lane of the sub-group)
            float f[kTm];
            bool same = true;
            for (int i = 0; i < kTm; ++i) {
                f[i] = alpha[mt * kTm + i] * ratio;
                same = same && f[i] == 1.0f;
            }
            if (!same)
                for (int nt = 0; nt < 4; ++nt) {
                    int i = 0;
                    mx::joint_matrix_apply(sg, acc[nt], [&](float& x) { x *= f[i++]; });
                }
            sycl::group_barrier(sg);
            mx::joint_matrix<sycl::sub_group, half, mx::use::a, kTm, kTk, mx::layout::row_major> ph, pl;
            mx::joint_matrix_load(sg, ph, ppm + ((size_t) 2 * g * kR + (size_t) mt * kTm) * kCh, kCh);
            mx::joint_matrix_load(sg, pl, ppm + (((size_t) 2 * g + 1) * kR + (size_t) mt * kTm) * kCh, kCh);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {   // the 16-dim output tiles of this V group
                mx::joint_matrix<sycl::sub_group, half, mx::use::b, kTk, kTn, mx::layout::row_major> b;
                mx::joint_matrix_load(sg, b, at(kvq, vh + (size_t) g * 64 + (size_t) nt * kTn), kKr);
                mx::joint_matrix_mad(sg, acc[nt], ph, b, acc[nt]);
                mx::joint_matrix_mad(sg, acc[nt], pl, b, acc[nt]);
            }
        };

        if constexpr (VAR == 0) {
            for (int c0 = 0; c0 < n; c0 += kCh) {
                resolve(0, c0);
                wg_barrier();   // rows ready; the previous chunk (and q's staging) is done with kvq, part, scr
                gather(0, VH(0), 0);
                wg_barrier();
                qk();
                wg_barrier();
                softmax(c0, 0, 0);
                wg_barrier();
                pv(VH(0), 0);
            }
        } else {
            // chunk 0's rows, K, V and scales; q's staging (in kvq) is read into registers before the barrier
            resolve(0, 0);
            wg_barrier();
            if (n > 0) gather(0, VH(0), 0);
            for (int c0 = 0, cur = 0; c0 < n; c0 += kCh, cur ^= 1) {
                const int nxt = cur ^ 1;
                const bool more = c0 + kCh < n;
                wg_barrier();   // K, V[cur], ks/vs[cur] ready; the previous p.v is done with scr
                qk();           // K -> partials 0..3 (1..3 in scr)
                if (more) resolve(nxt, c0 + kCh);
                wg_barrier();   // partials and rows[nxt] ready; K is free
                softmax(c0, cur, cur);   // writes only part (p), alpha, lsum, mrow
                if (more) gather(nxt, VH(nxt), nxt);   // touches only K, V[nxt], ks/vs[nxt]
                wg_barrier();   // p ready (scr is free); the next chunk's tiles ready
                pv(VH(cur), cur);
            }
        }
        // lsum was last written before the p.v barrier: no barrier is needed here
        for (int nt = 0; nt < 4; ++nt)
            ix::joint_matrix_apply(sg, acc[nt], [&](float& x, size_t row, size_t col) {
                const int r = mt * kTm + (int) row;
                if (r < kG) {
                    const float l = lsum[r];
                    out[r * kHD + g * 64 + nt * kTn + (int) col] = l > 0.0f ? x * unit / l : 0.0f;
                }
            });
#endif
    }
    // the large register file, which holds q, the output and the chunk's tiles
    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<kSgs>};
    }
};

template <int VAR>
sycl::event launch(sycl::queue& q, const float* qv, const Int8Pools& p, const int32_t* ids, const int32_t* steps,
                   int64_t cap, int64_t n_kv, int64_t page_size, float* attn, int64_t n_q) {
    const float scale_log2 = 1.4426950408889634f / std::sqrt((float) kHD);
    return q.submit([&](sycl::handler& h) {
        using K = PfK<VAR>;
        K k{qv, p, ids, steps, cap, n_kv, page_size, scale_log2, attn,
            sycl::local_accessor<half, 1>(sycl::range<1>(K::KV_HALVES), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::NB * kCh * kNG), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::NB * kCh * kNG), h),
            sycl::local_accessor<long long, 1>(sycl::range<1>((size_t) K::NB * kCh), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(K::PART_FLOATS), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(K::SCR_FLOATS), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(kR), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(kR), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(kR), h), 0u};   // zbits: the runtime zero of split_hw
        h.parallel_for(sycl::nd_range<2>({(size_t) n_q, (size_t) (n_kv * kWg)}, {1, (size_t) kWg}), k);
    });
}
}  // namespace detail

/// Local memory of a work-group of `variant` (0 outside 0..kVariants - 1), bytes.
inline size_t qsa_prompt_attn_b70_local_bytes(int variant) {
    return variant == 1 ? detail::PfK<1>::LOCAL_BYTES : detail::PfK<0>::LOCAL_BYTES;
}

/// True when this kernel serves the geometry and pools: head size 256, 12 query heads per KV head, INT8 K and V with scales
/// and a page table.
inline bool qsa_prompt_attn_b70_has(int64_t head_dim, int64_t n_head, int64_t n_head_kv, const Int8Pools& p) {
    return head_dim == kHD && n_head_kv > 0 && n_head == (int64_t) kG * n_head_kv && p.k_q != nullptr && p.v_q != nullptr &&
           p.k_scale != nullptr && p.v_scale != nullptr && p.page_table != nullptr;
}

/// Prompt attention for n_q queries; returns the kernel's event.  qv [n_q, n_kv * 12, 256], ids [n_q, cap], steps
/// [n_q, kStepCount], attn [n_q, n_kv * 12, 256]; n_kv = KV heads.  variant outside 0..kVariants - 1 runs 0.
inline sycl::event qsa_prompt_attn_b70(sycl::queue& q, const float* qv, const Int8Pools& p, const int32_t* ids,
                                       const int32_t* steps, int64_t cap, int64_t n_kv, int64_t page_size, float* attn,
                                       int64_t n_q, int variant = 0) {
    if (variant == 1) return detail::launch<1>(q, qv, p, ids, steps, cap, n_kv, page_size, attn, n_q);
    return detail::launch<0>(q, qv, p, ids, steps, cap, n_kv, page_size, attn, n_q);
}

}  // namespace own::qsa_pf
