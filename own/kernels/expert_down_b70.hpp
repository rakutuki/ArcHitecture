// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/expert_down_b70.hpp - ArcHitecture M4-1: the down half of a routed MoE expert (IQ4_NL or Q2_0 down rows)
// against the q8_1 activations h that expert_q81.hpp's gate/up launch wrote, tuned for the B70 (Xe2, SIMD16).  Header
// only (SYCL 2020).  NOT bit-identical to the engine's canonical order (non-bit-exact path, AD-246: the gate is
// ex_parity --ex-tol); gate/up and h stay bit-identical.
//
// What one launch computes: as the engine's down launch.  Group g has a weight blob (down rows at s.down_off, row
// stride s.down_row) and the entry run [start[g], start[g+1]); entry e has the q8_1 row h(e) (n_ff values as n_ff / 32
// blocks of 9 words: fp16 scale + fp16 sum, then 8 words of int8, at block e * (n_ff / 32)).  For every entry and every
// row r < n_embd:  out[ent_dst[e] * n_embd + r] = dot(down row r, h(e)), one plain store.
//
// Weight blocks (llama.cpp's, MIT), both 18 bytes: fp16 d, then qs[0..15]
//   IQ4_NL  32 values; byte j: low nibble = value j, high nibble = value j + 16; value = d * kvalues_iq4nl[code]
//           -> qs word k (bytes 4k..4k+3): low nibbles pair with h words 1 + k, high nibbles with h words 5 + k
//   Q2_0    64 values; the 2-bit codes lowest first; value = d * (code - 1); qs word k, byte j -> h word
//           1 + ((4k + j) & 7) of q8_1 block 2b + (k >> 1)
// Order here: a block's integer dot is one int32 (no half-block split), the float step is s = fma(d * dx, float(t), s),
// per lane in increasing block order with the lane's blocks b = m, m + LPR, ...; the LPR lanes of a row meet in an
// xor butterfly (dist LPR / 2 .. 1).
//
// Memory: a row starts on a 4-byte boundary (down_off and down_row multiples of 4, blob 4-byte aligned), so a block (18
// bytes) starts on a 4-byte boundary when its index is even and 2 bytes into a word when odd.  The block is read as five
// aligned words (an even block's fifth word reaches 2 bytes past it, into the next block: never past a row's end, as a
// row has an even block count), the qs words joined with shifts.  No 16-bit loads.
//
// Launch shape: sub-group 16; a work-group of kWarps sub-groups takes one group and kWarps * (16 / LPR) rows (one row
// per LPR lanes, one pass).  With one entry (n == 1) there is no barrier and no local memory: h is read straight from
// global memory (every lane of a row reads the same words, L1).  With 2..4 entries the h rows are staged in local memory
// once for the work-group (two barriers) and each decoded weight block is dotted against all of them.
//   variant 0 (default): work-group 64 (4 sub-groups), IQ4_NL LPR 4 (bit-select LUT) / Q2_0 LPR 2, n == 1 from global
//   variant 1: as 0, but every pass stages h in local memory (n == 1 too)
//   variant 2: as 0 with 8 sub-groups (work-group 128)
//   variant 3: as 0, but Q2_0 with LPR 4
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#include "expert_q81.hpp"   // ExpertShape, ExpertGroups, exq::dot4x8, ARCHI_EXACT_FP, kvalues_iq4nl

namespace archi_own {

constexpr int kExB70IQ4NL = 20, kExB70Q2_0 = 42;

namespace exd_b70 {

constexpr int kVariants = 4;
constexpr int kLanes = 16;     // sub-group
constexpr int kEnt = 4;        // entries a pass
constexpr int kBlkWords = 9;   // a q8_1 block as 32-bit words: the scales, then 8 words of int8
constexpr int kBytes = 18;     // a weight block (both formats)

// values a weight block holds: IQ4_NL 32, Q2_0 64
template <int F> struct Fmt;
template <> struct Fmt<kExB70IQ4NL> { static constexpr int qk = 32; };
template <> struct Fmt<kExB70Q2_0> { static constexpr int qk = 64; };

inline float half_bits(std::uint32_t h16) { return (float) sycl::bit_cast<sycl::half>((std::uint16_t) h16); }

// One weight block: the fp16 d (as bits) and qs[0..15] as four little-endian words.
struct Blk {
    std::uint32_t d;
    std::uint32_t q[4];
};
inline void load_block(const std::uint8_t* wb, Blk& o) {
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(wb);
    const std::uint32_t* p = reinterpret_cast<const std::uint32_t*>(a & ~(std::uintptr_t) 3);
    std::uint32_t u[5];
    for (int i = 0; i < 5; ++i) u[i] = p[i];
    if ((a & 2) != 0) {   // odd block: d in the top half of word 0, qs words aligned from word 1
        o.d = u[0] >> 16;
        for (int k = 0; k < 4; ++k) o.q[k] = u[k + 1];
    } else {              // even block: d in the low half of word 0, qs words straddle the aligned words
        o.d = u[0] & 0xFFFFu;
        for (int k = 0; k < 4; ++k) o.q[k] = (u[k] >> 16) | (u[k + 1] << 16);
    }
}

// IQ4_NL's 16 codebook values as bytes, byte-parallel through a bit-select tree: four nibbles (one per byte, 0..15) in,
// four int8 out.  Level i of the tree selects by bit i of every nibble (a byte's mask is 0xFF or 0).
inline std::uint32_t nl_lut4(std::uint32_t q) {
    constexpr std::uint32_t kTab[16] = {0x81818181u, 0x98989898u, 0xadadadadu, 0xbfbfbfbfu, 0xcfcfcfcfu, 0xddddddddu,
                                        0xeaeaeaeau, 0xf6f6f6f6u, 0x01010101u, 0x0d0d0d0du, 0x19191919u, 0x26262626u,
                                        0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u};
    const std::uint32_t m0 = (q & 0x01010101u) * 0xFFu, m1 = ((q >> 1) & 0x01010101u) * 0xFFu,
                        m2 = ((q >> 2) & 0x01010101u) * 0xFFu, m3 = ((q >> 3) & 0x01010101u) * 0xFFu;
    std::uint32_t a[8], b[4], c[2];
    for (int i = 0; i < 8; ++i) a[i] = sycl::bitselect(kTab[2 * i], kTab[2 * i + 1], m0);
    for (int i = 0; i < 4; ++i) b[i] = sycl::bitselect(a[2 * i], a[2 * i + 1], m1);
    for (int i = 0; i < 2; ++i) c[i] = sycl::bitselect(b[2 * i], b[2 * i + 1], m2);
    return sycl::bitselect(c[0], c[1], m3);
}
// the same through a 16-byte table (local memory), a lookup a nibble
inline std::uint32_t nl_tab4(std::uint32_t q, const std::int8_t* tab) {
    std::uint32_t o = 0;
    for (int i = 0; i < 4; ++i) o |= (std::uint32_t) (std::uint8_t) tab[(q >> (8 * i)) & 15u] << (8 * i);
    return o;
}
// Q2_0's four 2-bit codes of a byte (the lowest first) as four signed bytes code - 1: spread the codes to the low bits
// of the four bytes, then take 1 off each byte without a borrow across bytes (high bit set first, flipped back after)
inline std::uint32_t q2_0_bytes(std::uint32_t b) {
    std::uint32_t t = (b | (b << 12)) & 0x000F000Fu;
    t = (t | (t << 6)) & 0x03030303u;
    return ((t | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

// One lane's share of one down row: s[e] += its blocks' dots against entry e's h (entry e's blocks from h + e * estride).
// NE = 1: one entry, no guard; NE = kEnt: the first n entries.  mode 1 = table decode (IQ4_NL), 0 = bit-select tree.
template <int F, int LPR, int MODE, int NE>
inline void accum_row(const std::uint8_t* wrow, int nb, int m, const std::uint32_t* h, std::size_t estride, int n,
                      const std::int8_t* tab, float (&s)[NE]) {
    // pointers step a block a pass (no dynamic block * stride indexing of the global pointers)
    constexpr std::size_t kHStep = (std::size_t) (F == kExB70Q2_0 ? 2 : 1) * kBlkWords;   // h words a weight block covers
    const std::uint8_t* wp = wrow + (std::size_t) m * kBytes;
    const std::uint32_t* hp = h + (std::size_t) m * kHStep;
    for (int b = m; b < nb; b += LPR, wp += (std::size_t) LPR * kBytes, hp += (std::size_t) LPR * kHStep) {
        Blk w;
        load_block(wp, w);
        const float dw = half_bits(w.d);
        if constexpr (F == kExB70IQ4NL) {
            int t[NE] = {};
            for (int k = 0; k < 4; ++k) {
                std::uint32_t lo, hi;
                if constexpr (MODE == 1) {
                    lo = nl_tab4(w.q[k] & 0x0F0F0F0Fu, tab);
                    hi = nl_tab4((w.q[k] >> 4) & 0x0F0F0F0Fu, tab);
                } else {
                    lo = nl_lut4(w.q[k] & 0x0F0F0F0Fu);
                    hi = nl_lut4((w.q[k] >> 4) & 0x0F0F0F0Fu);
                }
                if constexpr (NE == 1) {
                    t[0] = exq::dot4x8(lo, hp[1 + k], t[0]);
                    t[0] = exq::dot4x8(hi, hp[5 + k], t[0]);
                } else {
                    for (int e = 0; e < NE; ++e) {
                        if (e >= n) break;
                        const std::uint32_t* a = hp + (std::size_t) e * estride;
                        t[e] = exq::dot4x8(lo, a[1 + k], t[e]);
                        t[e] = exq::dot4x8(hi, a[5 + k], t[e]);
                    }
                }
            }
            if constexpr (NE == 1) {
                const float dx = half_bits(hp[0] & 0xFFFFu);
                s[0] = sycl::fma(dw * dx, (float) t[0], s[0]);
            } else {
                for (int e = 0; e < NE; ++e) {
                    if (e >= n) break;
                    const float dx = half_bits(hp[(std::size_t) e * estride] & 0xFFFFu);
                    s[e] = sycl::fma(dw * dx, (float) t[e], s[e]);
                }
            }
        } else {
            // q8_1 block 2b of entry 0 is at hp, 2b + 1 at hp + kBlkWords; qs words 0, 1 pair with 2b, words 2, 3 with 2b + 1
            int t0[NE] = {}, t1[NE] = {};
            if constexpr (NE == 1) {
                const std::uint32_t* p0 = hp;
                const std::uint32_t* p1 = hp + kBlkWords;
                for (int k = 0; k < 2; ++k)
                    for (int j = 0; j < 4; ++j) {
                        const std::uint32_t wq = q2_0_bytes((w.q[k] >> (8 * j)) & 0xFFu);
                        const int aw = 1 + 4 * k + j;
                        t0[0] = exq::dot4x8(wq, p0[aw], t0[0]);
                    }
                for (int kk = 0; kk < 2; ++kk)
                    for (int j = 0; j < 4; ++j) {
                        const std::uint32_t wq = q2_0_bytes((w.q[2 + kk] >> (8 * j)) & 0xFFu);
                        const int aw = 1 + 4 * kk + j;
                        t1[0] = exq::dot4x8(wq, p1[aw], t1[0]);
                    }
                const float dx0 = half_bits(p0[0] & 0xFFFFu), dx1 = half_bits(p1[0] & 0xFFFFu);
                s[0] = sycl::fma(dw * dx0, (float) t0[0], s[0]);
                s[0] = sycl::fma(dw * dx1, (float) t1[0], s[0]);
            } else {
                for (int e = 0; e < NE; ++e) {
                    if (e >= n) break;
                    const std::uint32_t* p0 = hp + (std::size_t) e * estride;
                    const std::uint32_t* p1 = p0 + kBlkWords;
                    for (int k = 0; k < 2; ++k)
                        for (int j = 0; j < 4; ++j) {
                            const std::uint32_t wq = q2_0_bytes((w.q[k] >> (8 * j)) & 0xFFu);
                            const int aw = 1 + 4 * k + j;
                            t0[e] = exq::dot4x8(wq, p0[aw], t0[e]);
                        }
                    for (int kk = 0; kk < 2; ++kk)
                        for (int j = 0; j < 4; ++j) {
                            const std::uint32_t wq = q2_0_bytes((w.q[2 + kk] >> (8 * j)) & 0xFFu);
                            const int aw = 1 + 4 * kk + j;
                            t1[e] = exq::dot4x8(wq, p1[aw], t1[e]);
                        }
                    const float dx0 = half_bits(p0[0] & 0xFFFFu), dx1 = half_bits(p1[0] & 0xFFFFu);
                    s[e] = sycl::fma(dw * dx0, (float) t0[e], s[e]);
                    s[e] = sycl::fma(dw * dx1, (float) t1[e], s[e]);
                }
            }
        }
    }
}

template <int F, int LPR, int kWarps, int MODE, bool kAlwaysSlm = false>
sycl::event down_launch(sycl::queue& q, const ExpertGroups& gr, const ExpertShape& sh, const std::int32_t* ent_dst,
                        const void* h_q81, float* out) {
    constexpr int RPW = kLanes / LPR, kGroupSize = kLanes * kWarps, kRows = kWarps * RPW;   // rows a work-group
    static_assert(kLanes % LPR == 0, "whole rows in a sub-group");
    const int n_embd = sh.n_embd;
    const int nb = sh.n_ff / Fmt<F>::qk;                         // weight blocks a row
    const std::size_t per_entry = (std::size_t) (sh.n_ff / 32) * kBlkWords;   // h words an entry
    const std::size_t down_off = sh.down_off, down_row = sh.down_row;
    const unsigned long long* blobs = gr.blob;
    const std::int32_t* starts = gr.start;
    const std::int32_t* count = gr.count;
    const std::uint32_t* hw = static_cast<const std::uint32_t*>(h_q81);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<std::uint32_t, 1> l_h(sycl::range<1>((std::size_t) kEnt * per_entry), h);
        sycl::local_accessor<std::int8_t, 1> l_tab(sycl::range<1>(MODE == 1 ? 16 : 1), h);
        h.parallel_for(sycl::nd_range<2>({gr.cap_groups, (std::size_t) ((n_embd + kRows - 1) / kRows) * kGroupSize},
                                         {1, (std::size_t) kGroupSize}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kLanes)]] {
            ARCHI_EXACT_FP
            const int grp = (int) it.get_group(0);
            if (grp >= *count) return;   // the whole work-group
            const int e0 = starts[grp], e1 = starts[grp + 1];
            if (e1 <= e0) return;        // the whole work-group
            const auto sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_linear_id());
            const int wid = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const std::int8_t* tab = nullptr;
            if constexpr (MODE == 1) {
                if (tid < 16) l_tab[tid] = kvalues_iq4nl[tid];
                sycl::group_barrier(it.get_group());   // once, before any entry: the n == 1 path below has none
                tab = l_tab.template get_multi_ptr<sycl::access::decorated::no>().get();
            }
            const int m = lane % LPR;   // this lane's place among its row's lanes
            const int r = (int) it.get_group(1) * kRows + wid * RPW + lane / LPR;
            const bool in_range = r < n_embd;
            const std::uint8_t* blob = reinterpret_cast<const std::uint8_t*>(blobs[grp]);
            const std::uint8_t* wrow = blob + down_off + (std::size_t) (in_range ? r : 0) * down_row;
            for (int ebase = e0; ebase < e1; ebase += kEnt) {
                const int n = sycl::min(kEnt, e1 - ebase);   // uniform over the work-group: the continue below skips no barrier alone
                if constexpr (!kAlwaysSlm) {
                    if (n == 1) {
                        // no barrier, no local memory: h straight from global memory
                        float s[1] = {0.0f};
                        if (in_range) accum_row<F, LPR, MODE, 1>(wrow, nb, m, hw + (std::size_t) ebase * per_entry, 0, 1, tab, s);
                        float v = s[0];
                        for (int dist = LPR / 2; dist >= 1; dist >>= 1) v = v + sycl::permute_group_by_xor(sg, v, dist);
                        if (in_range && m == 0) out[(std::size_t) ent_dst[ebase] * n_embd + r] = v;
                        continue;
                    }
                }
                sycl::group_barrier(it.get_group());   // the previous pass is done with the staging area
                {
                    const std::uint32_t* src = hw + (std::size_t) ebase * per_entry;
                    const int total = n * (int) per_entry;
                    for (int i = tid; i < total; i += kGroupSize) l_h[i] = src[i];
                }
                sycl::group_barrier(it.get_group());
                const std::uint32_t* lh = l_h.template get_multi_ptr<sycl::access::decorated::no>().get();
                float s[kEnt];
                for (int e = 0; e < kEnt; ++e) s[e] = 0.0f;
                if (in_range) accum_row<F, LPR, MODE, kEnt>(wrow, nb, m, lh, per_entry, n, tab, s);
                for (int e = 0; e < kEnt; ++e) {
                    if (e >= n) break;   // the work-group's n: the butterfly stays whole in the sub-group
                    float v = s[e];
                    for (int dist = LPR / 2; dist >= 1; dist >>= 1) v = v + sycl::permute_group_by_xor(sg, v, dist);
                    if (in_range && m == 0) out[(std::size_t) ent_dst[ebase + e] * n_embd + r] = v;
                }
            }
        });
    });
}

}  // namespace exd_b70

/// whether expert_down_b70 takes this down type and shape.  (down_off % 4 == 0 is added to the usual shape tests: the
/// aligned-word block loads need it.)
inline bool expert_down_b70_has(int d_type, const ExpertShape& s) {
    // Q2_0: load_block reads 5 words, so the block count n_ff/64 must be even for the last block not to pass the array end
    const bool ff_ok = d_type == kExB70Q2_0 ? (s.n_ff > 0 && (s.n_ff % 128) == 0) : (s.n_ff > 0 && (s.n_ff % 64) == 0);
    return (d_type == kExB70IQ4NL || d_type == kExB70Q2_0) && ff_ok && s.n_embd > 0 &&
           s.down_row > 0 && (s.down_row % 4) == 0 && (s.down_off % 4) == 0;
}

/// the launch (expert_down_b70_has first): out[ent_dst[e] * n_embd + r] for every entry e of every group and row r < n_embd.
/// variant outside 0..exd_b70::kVariants - 1 runs 0.
inline sycl::event expert_down_b70(sycl::queue& q, int d_type, const ExpertGroups& grp, const ExpertShape& s,
                                   const std::int32_t* ent_dst, const void* h_q81, float* out, int variant = 0) {
    if (variant < 0 || variant >= exd_b70::kVariants) variant = 0;
    if (d_type == kExB70IQ4NL) {
        switch (variant) {
            case 1: return exd_b70::down_launch<kExB70IQ4NL, 4, 4, 0, true>(q, grp, s, ent_dst, h_q81, out);
            case 2: return exd_b70::down_launch<kExB70IQ4NL, 4, 8, 0, false>(q, grp, s, ent_dst, h_q81, out);
            case 3: return exd_b70::down_launch<kExB70IQ4NL, 4, 4, 0, false>(q, grp, s, ent_dst, h_q81, out);
            default: return exd_b70::down_launch<kExB70IQ4NL, 4, 4, 0, false>(q, grp, s, ent_dst, h_q81, out);
        }
    }
    switch (variant) {
        case 1: return exd_b70::down_launch<kExB70Q2_0, 2, 4, 0, true>(q, grp, s, ent_dst, h_q81, out);
        case 2: return exd_b70::down_launch<kExB70Q2_0, 2, 8, 0, false>(q, grp, s, ent_dst, h_q81, out);
        case 3: return exd_b70::down_launch<kExB70Q2_0, 4, 4, 0, false>(q, grp, s, ent_dst, h_q81, out);
        default: return exd_b70::down_launch<kExB70Q2_0, 2, 4, 0, false>(q, grp, s, ent_dst, h_q81, out);
    }
}

}  // namespace archi_own
