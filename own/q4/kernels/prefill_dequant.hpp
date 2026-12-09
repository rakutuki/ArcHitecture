// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/prefill_dequant.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/prefill_dequant.hpp - ArcHitecture P23-2: expand ONE expert's quantized blob (gate, up, down) to FP16 in a
// single SYCL launch.  Header only (SYCL 2020).  Written from own/spec/prefill-expert.md sections 1, 2, 6; tables from
// own/kernels/iq_ggml_grids_mit.hpp (MIT).
//
// Output contract:
//   gu_dst [2*n_ff][n_embd] fp16: row 2r = gate row r, row 2r+1 = up row r (interleaved).
//   d_dst  [n_embd][n_ff]   fp16: down matrix, row order unchanged.
//   Every value is float32 (exact arithmetic per the spec) rounded once to binary16, round to nearest even, overflow -> inf
//   (no saturation: the spec asks for saturation only in swiglu; real weights never overflow).  The result is bit-identical
//   to own::pf::ref::expand_expert (prefill_dequant_ref.hpp).
// Requirements: gu_dst and d_dst 16-byte aligned; gate/up/down blob pointers 8-byte aligned (spec: matrices start at
//   multiples of 16 bytes); n_embd % 256 == 0; n_ff % 64 == 0.  Row 2048 x 512 (Qwen4 shape) takes a constant-folded path.
//
// Design: one work-item produces one 8-value group = one 16-byte store, so consecutive lanes write consecutive 16 bytes
// (a 16-lane sub-group writes one 256-byte line).  The item index i maps to output offset 8*i of the concatenation
// [gu_dst | d_dst]; in the gate/up part the interleave is free because a gate row and the next up row are
// n_embd/8 items each and sit back to back.  Reads are small (a few bytes per item, spread over the 98..136-byte block)
// and re-hit L1/L2 across the lanes that share a block.  Tables are namespace-scope `static const` arrays (device
// constants).  Each work-item handles kUnroll independent groups strided by the work-group size, to keep several loads in
// flight.
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include "../../kernels/prefill_dequant_ref.hpp"  // type-id constants (own::pf::kType*), tables

namespace own::pf {

// Sub-group size: 16 = Xe2 (Battlemage) native SIMD width for this kind of integer-heavy code; one sub-group then writes
// 16 x 16 B = 256 B contiguous.  Compile-time so the compiler can size registers.
constexpr int kSubGroup = 16;
constexpr int kWG = 256;     // work-group = 16 sub-groups
constexpr int kUnroll = 2;   // groups per work-item (independent, strided by kWG)

namespace detail {

inline uint32_t ld16(const uint8_t* p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }
inline uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }

inline uint16_t h16(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }  // RTE

inline void store8(sycl::half* dst, const float (&v)[8]) {
    sycl::vec<uint32_t, 4> o;
    o[0] = (uint32_t)h16(v[0]) | ((uint32_t)h16(v[1]) << 16);
    o[1] = (uint32_t)h16(v[2]) | ((uint32_t)h16(v[3]) << 16);
    o[2] = (uint32_t)h16(v[4]) | ((uint32_t)h16(v[5]) << 16);
    o[3] = (uint32_t)h16(v[6]) | ((uint32_t)h16(v[7]) << 16);
    *reinterpret_cast<sycl::vec<uint32_t, 4>*>(dst) = o;
}

inline float dscale(const uint8_t* blk) { return (float)sycl::bit_cast<sycl::half>((uint16_t)ld16(blk)); }

// Table access for the decoders.  GlobalTab = the namespace-scope constant tables (variant 0); SlmTab (below) reads the
// same data from work-group local memory.
struct GlobalTab {
    uint32_t g3xxs(uint32_t i) const { return iq3xxs_grid[i]; }
    uint32_t g3s(uint32_t i) const { return iq3s_grid[i]; }
    uint64_t g2s(uint32_t i) const { return iq2s_grid[i]; }
    uint32_t sgn(uint32_t i) const { return ksigns_iq2xs[i]; }
    int kv(uint32_t i) const { return kvalues_iq4nl[i]; }
};

// One decoder per format: dec(row, g, v) decodes the g-th 8-value group of a row (row points at its first block).
struct IQ3XXS {
    static constexpr int kBlk = 98, kVals = 256, kSlm = 256 * 4 + 128;
    static inline void fill(uint8_t* s, int lid, int n) {
        for (int i = lid; i < 256; i += n) reinterpret_cast<uint32_t*>(s)[i] = iq3xxs_grid[i];
        for (int i = lid; i < 128; i += n) s[1024 + i] = ksigns_iq2xs[i];
    }
    template <class T> static inline void dec(const uint8_t* row, int g, float (&v)[8], const T& t) {
        const uint8_t* b = row + (g >> 5) * kBlk;
        const int gg = g & 31, ib = gg >> 2, l = gg & 3;
        const uint32_t A = ld32(b + 66 + 4 * ib);
        const float dsb = dscale(b) * (0.5f + (float)(A >> 28)) * 0.5f;
        const uint32_t q = ld16(b + 2 + 8 * ib + 2 * l);
        const uint32_t g0 = t.g3xxs(q & 255), g1 = t.g3xxs(q >> 8);
        const uint32_t sg = t.sgn((A >> (7 * l)) & 127);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = dsb * (float)((g0 >> (8 * j)) & 255), c = dsb * (float)((g1 >> (8 * j)) & 255);
            v[j] = ((sg >> j) & 1) ? -a : a;
            v[4 + j] = ((sg >> (4 + j)) & 1) ? -c : c;
        }
    }
};
struct IQ3S {
    static constexpr int kBlk = 110, kVals = 256, kSlm = 512 * 4;
    static inline void fill(uint8_t* s, int lid, int n) {
        for (int i = lid; i < 512; i += n) reinterpret_cast<uint32_t*>(s)[i] = iq3s_grid[i];
    }
    template <class T> static inline void dec(const uint8_t* row, int g, float (&v)[8], const T& t) {
        const uint8_t* b = row + (g >> 5) * kBlk;
        const int gg = g & 31, ib = gg >> 2, l = gg & 3;
        const uint32_t qh = b[66 + ib], sg = b[74 + 4 * ib + l];
        const uint32_t sc = (b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
        const float dsb = dscale(b) * (float)(1 + 2 * sc);
        const uint32_t q = ld16(b + 2 + 8 * ib + 2 * l);
        const uint32_t g0 = t.g3s((q & 255) | (((qh >> (2 * l)) & 1) << 8));
        const uint32_t g1 = t.g3s((q >> 8) | (((qh >> (2 * l + 1)) & 1) << 8));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = dsb * (float)((g0 >> (8 * j)) & 255), c = dsb * (float)((g1 >> (8 * j)) & 255);
            v[j] = ((sg >> j) & 1) ? -a : a;
            v[4 + j] = ((sg >> (4 + j)) & 1) ? -c : c;
        }
    }
};
struct IQ2S {
    static constexpr int kBlk = 82, kVals = 256, kSlm = 1024 * 8;
    static inline void fill(uint8_t* s, int lid, int n) {
        for (int i = lid; i < 1024; i += n) reinterpret_cast<uint64_t*>(s)[i] = iq2s_grid[i];
    }
    template <class T> static inline void dec(const uint8_t* row, int g, float (&v)[8], const T& t) {
        const uint8_t* b = row + (g >> 5) * kBlk;
        const int gg = g & 31, ib = gg >> 2, l = gg & 3;
        const uint32_t idx = (uint32_t)b[2 + 4 * ib + l] | (((uint32_t)b[66 + ib] << (8 - 2 * l)) & 0x300u);
        const uint32_t sc = (b[74 + ib] >> (4 * (l >> 1))) & 15;
        const float dl = dscale(b) * (0.5f + (float)sc) * 0.25f;
        const uint32_t sg = b[2 + 32 + 4 * ib + l];
        const uint64_t gr = t.g2s(idx);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a = dl * (float)((gr >> (8 * j)) & 255);
            v[j] = ((sg >> j) & 1) ? -a : a;
        }
    }
};
struct IQ4XS {
    static constexpr int kBlk = 136, kVals = 256, kSlm = 0;
    static inline void fill(uint8_t*, int, int) {}
    template <class T> static inline void dec(const uint8_t* row, int g, float (&v)[8], const T& t) {
        const uint8_t* b = row + (g >> 5) * kBlk;
        const int gg = g & 31, ib = gg >> 2, l = gg & 3;
        const uint32_t sh = ld16(b + 2);
        const int sc6 = (int)(((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4));
        const float dsb = dscale(b) * (float)(sc6 - 32);
        const uint8_t* q = b + 8 + 16 * ib + 8 * (l & 1);
        const uint32_t w0 = ld32(q), w1 = ld32(q + 4);
        const int sft = (l >> 1) * 4;  // high nibble for positions 16..31
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = dsb * (float)t.kv((w0 >> (8 * j + sft)) & 15);
            v[4 + j] = dsb * (float)t.kv((w1 >> (8 * j + sft)) & 15);
        }
    }
};
struct IQ4NL {
    static constexpr int kBlk = 18, kVals = 32, kSlm = 0;
    static inline void fill(uint8_t*, int, int) {}
    template <class T> static inline void dec(const uint8_t* row, int g, float (&v)[8], const T& t) {
        const uint8_t* b = row + (g >> 2) * kBlk;
        const int gq = g & 3;
        const uint8_t* q = b + 2 + 8 * (gq & 1);
        const uint32_t w0 = ld16(q) | (ld16(q + 2) << 16), w1 = ld16(q + 4) | (ld16(q + 6) << 16);
        const float d = dscale(b);
        const int sft = (gq >> 1) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = d * (float)t.kv((w0 >> (8 * j + sft)) & 15);
            v[4 + j] = d * (float)t.kv((w1 >> (8 * j + sft)) & 15);
        }
    }
};
struct Q20 {
    static constexpr int kBlk = 18, kVals = 64, kSlm = 0;
    static inline void fill(uint8_t*, int, int) {}
    template <class T> static inline void dec(const uint8_t* row, int g, float (&v)[8], const T& t) {
        const uint8_t* b = row + (g >> 3) * kBlk;
        const uint32_t w = ld16(b + 2 + 2 * (g & 7));
        const float d = dscale(b);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = d * (float)((int)((w >> (2 * j)) & 3) - 1);
    }
};

// NE / NF != 0: n_embd / n_ff known at compile time (division by constants); 0: use the runtime values.
template <class GU, class DT, int NE, int NF>
struct Kernel {
    const uint8_t *gate, *up, *down;
    sycl::half *gu_dst, *d_dst;
    int ne_rt, nf_rt;
    int64_t n_gu_items, n_items;

    [[sycl::reqd_sub_group_size(kSubGroup)]] void operator()(sycl::nd_item<1> it) const {
        const int ne = NE ? NE : ne_rt, nf = NF ? NF : nf_rt;
        const int64_t base = (int64_t)it.get_group(0) * (kWG * kUnroll) + (int)it.get_local_id(0);
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int64_t i = base + (int64_t)u * kWG;
            if (i >= n_items) break;
            float v[8];
            if (i < n_gu_items) {
                const int gpr = ne >> 3;                       // groups per row
                const int64_t pr = i / (2 * gpr);              // pair index r
                const int rem = (int)(i - pr * (2 * gpr));     // 0..2*gpr-1: gate groups then up groups
                const bool isup = rem >= gpr;
                const int g = isup ? rem - gpr : rem;
                const int64_t rowb = (int64_t)(ne / GU::kVals) * GU::kBlk;
                GU::dec((isup ? up : gate) + pr * rowb, g, v, GlobalTab{});
            } else {
                const int64_t k = i - n_gu_items;
                const int gpr = nf >> 3;
                const int64_t r = k / gpr;
                const int g = (int)(k - r * gpr);
                const int64_t rowb = (int64_t)(nf / DT::kVals) * DT::kBlk;
                DT::dec(down + r * rowb, g, v, GlobalTab{});
            }
            store8(i < n_gu_items ? gu_dst + 8 * i : d_dst + 8 * (i - n_gu_items), v);
        }
    }
};

template <class GU, class DT>
inline sycl::event launch(sycl::queue& q, const void* gate, const void* up, int64_t n_ff, int64_t n_embd,
                          sycl::half* gu_dst, const void* down, sycl::half* d_dst) {
    const int64_t n_gu = 2 * n_ff * n_embd / 8, n_all = n_gu + n_embd * n_ff / 8;
    const int64_t per_wg = (int64_t)kWG * kUnroll;
    const int64_t n_wg = (n_all + per_wg - 1) / per_wg;
    auto go = [&](auto kern) {
        return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_wg * kWG), sycl::range<1>(kWG)), kern);
    };
    const bool fast = (n_embd == 2048 && n_ff == 512);
    if (fast) {
        Kernel<GU, DT, 2048, 512> k{(const uint8_t*)gate, (const uint8_t*)up, (const uint8_t*)down, gu_dst, d_dst,
                                   2048, 512, n_gu, n_all};
        return go(k);
    }
    Kernel<GU, DT, 0, 0> k{(const uint8_t*)gate, (const uint8_t*)up, (const uint8_t*)down, gu_dst, d_dst,
                          (int)n_embd, (int)n_ff, n_gu, n_all};
    return go(k);
}

template <class GU>
inline sycl::event launch_d(sycl::queue& q, int d_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd,
                            sycl::half* gu_dst, const void* down, sycl::half* d_dst) {
    if (d_type == kTypeIQ4_NL) return launch<GU, IQ4NL>(q, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
    return launch<GU, Q20>(q, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
}

// ---- Variants 1..4 (opt-in; variant 0 above is untouched in behaviour) -------------------------------------------------
// All variants write exactly the same bytes as variant 0 (same decoders, same float math, one RTE rounding).
//   1: tables staged into SLM per work-group (iq2s 8 KB / iq3s 2 KB / iq3xxs 1 KB + signs), 1 group per work-item.
//   2: 4 consecutive 8-value groups (= one 32-value sub-block, one IQ4_NL block) per work-item: scale, A-word, qh and the
//      block header are loaded/decoded once per 32 values (common loads are CSE'd), then 4 x 16 B stores per item.
//   3: as 2, but the 4 groups are first staged in SLM and then stored lane-linear (lane k, k+WG, k+2WG, k+3WG), so every
//      store instruction of a sub-group is one full contiguous 256 B line (v2 stores are 64 B strided per lane).
//   4: 3 + SLM tables (1 + 3 combined).
struct SlmTab {
    const uint8_t* s;
    uint32_t g3xxs(uint32_t i) const { return reinterpret_cast<const uint32_t*>(s)[i]; }
    uint32_t g3s(uint32_t i) const { return reinterpret_cast<const uint32_t*>(s)[i]; }
    uint64_t g2s(uint32_t i) const { return reinterpret_cast<const uint64_t*>(s)[i]; }
    uint32_t sgn(uint32_t i) const { return s[1024 + i]; }
    int kv(uint32_t i) const { return kvalues_iq4nl[i]; }
};

inline sycl::vec<uint32_t, 4> pack8(const float (&v)[8]) {
    sycl::vec<uint32_t, 4> o;
    o[0] = (uint32_t)h16(v[0]) | ((uint32_t)h16(v[1]) << 16);
    o[1] = (uint32_t)h16(v[2]) | ((uint32_t)h16(v[3]) << 16);
    o[2] = (uint32_t)h16(v[4]) | ((uint32_t)h16(v[5]) << 16);
    o[3] = (uint32_t)h16(v[6]) | ((uint32_t)h16(v[7]) << 16);
    return o;
}

template <class GU, class DT, int NE, int NF, bool SLM, int G, bool STAGE, int WGS>
struct KernelV {
    const uint8_t *gate, *up, *down;
    sycl::half *gu_dst, *d_dst;
    int ne_rt, nf_rt;
    int64_t n_gu_items, n_items;  // in 8-value groups
    sycl::local_accessor<uint8_t, 1> tab;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> tile;

    template <class TT>
    inline void run(sycl::nd_item<1> it, const TT& t) const {
        const int ne = NE ? NE : ne_rt, nf = NF ? NF : nf_rt;
        const int lid = (int)it.get_local_id(0);
        const int64_t wg0 = (int64_t)it.get_group(0) * WGS * G;  // first group of this work-group
        const int64_t gi0 = wg0 + (int64_t)lid * G;                 // first group of this item
        float v[G][8];
        if (gi0 < n_items) {
            if (gi0 < n_gu_items) {  // G divides 2*gpr (gpr = n_embd/8, multiple of 32): the G groups share a row
                const int gpr = ne >> 3;
                const int64_t pr = gi0 / (2 * gpr);
                const int rem = (int)(gi0 - pr * (2 * gpr));
                const bool isup = rem >= gpr;
                const int g = isup ? rem - gpr : rem;
                const uint8_t* row = (isup ? up : gate) + pr * ((int64_t)(ne / GU::kVals) * GU::kBlk);
#pragma unroll
                for (int l = 0; l < G; ++l) GU::dec(row, g + l, v[l], t);
            } else {
                const int64_t k = gi0 - n_gu_items;
                const int gpr = nf >> 3;
                const int64_t r = k / gpr;
                const int g = (int)(k - r * gpr);
                const uint8_t* row = down + r * ((int64_t)(nf / DT::kVals) * DT::kBlk);
#pragma unroll
                for (int l = 0; l < G; ++l) DT::dec(row, g + l, v[l], t);
            }
        }
        if constexpr (!STAGE) {
            if (gi0 < n_items) {
#pragma unroll
                for (int l = 0; l < G; ++l) {
                    const int64_t i = gi0 + l;
                    *reinterpret_cast<sycl::vec<uint32_t, 4>*>(i < n_gu_items ? gu_dst + 8 * i : d_dst + 8 * (i - n_gu_items)) =
                        pack8(v[l]);
                }
            }
        } else {
            if (gi0 < n_items) {
#pragma unroll
                for (int l = 0; l < G; ++l) tile[lid * G + l] = pack8(v[l]);
            }
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (int k = 0; k < G; ++k) {
                const int64_t i = wg0 + (int64_t)k * WGS + lid;
                if (i < n_items)
                    *reinterpret_cast<sycl::vec<uint32_t, 4>*>(i < n_gu_items ? gu_dst + 8 * i : d_dst + 8 * (i - n_gu_items)) =
                        tile[k * WGS + lid];
            }
        }
    }

    [[sycl::reqd_sub_group_size(kSubGroup)]] void operator()(sycl::nd_item<1> it) const {
        if constexpr (SLM) {
            uint8_t* p = tab.template get_multi_ptr<sycl::access::decorated::no>().get();
            GU::fill(p, (int)it.get_local_id(0), WGS);
            sycl::group_barrier(it.get_group());
            run(it, SlmTab{p});
        } else {
            run(it, GlobalTab{});
        }
    }
};

template <class GU, class DT, int NE, int NF, bool SLM, int G, bool STAGE, int WGS>
inline sycl::event launch_v1(sycl::queue& q, const void* gate, const void* up, int64_t n_ff, int64_t n_embd,
                             sycl::half* gu_dst, const void* down, sycl::half* d_dst) {
    const int64_t n_gu = 2 * n_ff * n_embd / 8, n_all = n_gu + n_embd * n_ff / 8;
    const int64_t per_wg = (int64_t)WGS * G;
    const int64_t n_wg = (n_all + per_wg - 1) / per_wg;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> tab(sycl::range<1>((SLM && GU::kSlm > 0) ? GU::kSlm : 1), h);
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> tile(sycl::range<1>(STAGE ? WGS * G : 1), h);
        KernelV<GU, DT, NE, NF, SLM, G, STAGE, WGS> k{(const uint8_t*)gate, (const uint8_t*)up, (const uint8_t*)down,
                                                      gu_dst, d_dst, (int)n_embd, (int)n_ff, n_gu, n_all, tab, tile};
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_wg * WGS), sycl::range<1>(WGS)), k);
    });
}

template <class GU, class DT, bool SLM, int G, bool STAGE, int WGS>
inline sycl::event launch_v(sycl::queue& q, const void* gate, const void* up, int64_t n_ff, int64_t n_embd,
                            sycl::half* gu_dst, const void* down, sycl::half* d_dst) {
    if (n_embd == 2048 && n_ff == 512)
        return launch_v1<GU, DT, 2048, 512, SLM, G, STAGE, WGS>(q, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
    return launch_v1<GU, DT, 0, 0, SLM, G, STAGE, WGS>(q, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
}

template <class GU, class DT>
inline sycl::event launch_variant(sycl::queue& q, int variant, const void* gate, const void* up, int64_t n_ff,
                                  int64_t n_embd, sycl::half* gu_dst, const void* down, sycl::half* d_dst) {
    switch (variant) {
        case 1: return launch_v<GU, DT, true, 1, false, 256>(q, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
        case 2: return launch_v<GU, DT, false, 4, false, 128>(q, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
        case 3: return launch_v<GU, DT, false, 4, true, 128>(q, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
        case 4: return launch_v<GU, DT, true, 4, true, 128>(q, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
        default: return launch<GU, DT>(q, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
    }
}

template <class GU>
inline sycl::event launch_dv(sycl::queue& q, int variant, int d_type, const void* gate, const void* up, int64_t n_ff,
                             int64_t n_embd, sycl::half* gu_dst, const void* down, sycl::half* d_dst) {
    if (variant == 0) return launch_d<GU>(q, d_type, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
    if (d_type == kTypeIQ4_NL) return launch_variant<GU, IQ4NL>(q, variant, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
    return launch_variant<GU, Q20>(q, variant, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
}

// ---- Group launch: n experts (<= 16) in ONE launch (2026-11-23) ---------------------------------------------------------
// The host issues one launch per expert in the real prefill and cannot keep the GPU fed; here a whole group is expanded by
// one launch.  ND-range is 2-D: dim 0 = expert slot (local size 1), dim 1 = work-groups of that expert (same tiling as the
// single-expert kernels), so every work-group works on one expert only (nullptr blob -> whole work-group returns before any
// barrier, writes nothing).  The per-item math is the single-expert code, so the output is bit-identical.
//   variant 0: Kernel scheme (1 group/item, kUnroll 2, WG 256, global tables).
//   variant 1: KernelV<.., G=4, STAGE, WGS=128> scheme (variant 3 of the single-expert API: SLM staged lane-linear stores).
constexpr int kMaxGroupExperts = 16;

template <class GU, class DT, int NE, int NF>
struct KernelG0 {
    const void* const* blobs;
    int64_t up_off, down_off;
    sycl::half *gu_dst, *d_dst;
    int ne_rt, nf_rt;
    int64_t n_gu_items, n_items, gu_slot, d_slot;

    [[sycl::reqd_sub_group_size(kSubGroup)]] void operator()(sycl::nd_item<2> it) const {
        const int e = (int)it.get_group(0);
        const uint8_t* blob = (const uint8_t*)blobs[e];
        if (!blob) return;
        const uint8_t *gate = blob, *up = blob + up_off, *down = blob + down_off;
        sycl::half* gdst = gu_dst + (int64_t)e * gu_slot;
        sycl::half* ddst = d_dst + (int64_t)e * d_slot;
        const int ne = NE ? NE : ne_rt, nf = NF ? NF : nf_rt;
        const int64_t base = (int64_t)it.get_group(1) * (kWG * kUnroll) + (int)it.get_local_id(1);
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int64_t i = base + (int64_t)u * kWG;
            if (i >= n_items) break;
            float v[8];
            if (i < n_gu_items) {
                const int gpr = ne >> 3;
                const int64_t pr = i / (2 * gpr);
                const int rem = (int)(i - pr * (2 * gpr));
                const bool isup = rem >= gpr;
                const int g = isup ? rem - gpr : rem;
                const int64_t rowb = (int64_t)(ne / GU::kVals) * GU::kBlk;
                GU::dec((isup ? up : gate) + pr * rowb, g, v, GlobalTab{});
            } else {
                const int64_t k = i - n_gu_items;
                const int gpr = nf >> 3;
                const int64_t r = k / gpr;
                const int g = (int)(k - r * gpr);
                const int64_t rowb = (int64_t)(nf / DT::kVals) * DT::kBlk;
                DT::dec(down + r * rowb, g, v, GlobalTab{});
            }
            store8(i < n_gu_items ? gdst + 8 * i : ddst + 8 * (i - n_gu_items), v);
        }
    }
};

// G = 4 groups per item, staged through SLM, WGS = 128 (single-expert variant 3).
template <class GU, class DT, int NE, int NF>
struct KernelG1 {
    static constexpr int G = 4, WGS = 128;
    const void* const* blobs;
    int64_t up_off, down_off;
    sycl::half *gu_dst, *d_dst;
    int ne_rt, nf_rt;
    int64_t n_gu_items, n_items, gu_slot, d_slot;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> tile;

    [[sycl::reqd_sub_group_size(kSubGroup)]] void operator()(sycl::nd_item<2> it) const {
        const int e = (int)it.get_group(0);
        const uint8_t* blob = (const uint8_t*)blobs[e];
        if (!blob) return;  // uniform per work-group: no barrier divergence
        const uint8_t *gate = blob, *up = blob + up_off, *down = blob + down_off;
        sycl::half* gdst = gu_dst + (int64_t)e * gu_slot;
        sycl::half* ddst = d_dst + (int64_t)e * d_slot;
        const int ne = NE ? NE : ne_rt, nf = NF ? NF : nf_rt;
        const int lid = (int)it.get_local_id(1);
        const int64_t wg0 = (int64_t)it.get_group(1) * WGS * G;
        const int64_t gi0 = wg0 + (int64_t)lid * G;
        float v[G][8];
        if (gi0 < n_items) {
            if (gi0 < n_gu_items) {
                const int gpr = ne >> 3;
                const int64_t pr = gi0 / (2 * gpr);
                const int rem = (int)(gi0 - pr * (2 * gpr));
                const bool isup = rem >= gpr;
                const int g = isup ? rem - gpr : rem;
                const uint8_t* row = (isup ? up : gate) + pr * ((int64_t)(ne / GU::kVals) * GU::kBlk);
#pragma unroll
                for (int l = 0; l < G; ++l) GU::dec(row, g + l, v[l], GlobalTab{});
            } else {
                const int64_t k = gi0 - n_gu_items;
                const int gpr = nf >> 3;
                const int64_t r = k / gpr;
                const int g = (int)(k - r * gpr);
                const uint8_t* row = down + r * ((int64_t)(nf / DT::kVals) * DT::kBlk);
#pragma unroll
                for (int l = 0; l < G; ++l) DT::dec(row, g + l, v[l], GlobalTab{});
            }
#pragma unroll
            for (int l = 0; l < G; ++l) tile[lid * G + l] = pack8(v[l]);
        }
        sycl::group_barrier(it.get_group());
#pragma unroll
        for (int k = 0; k < G; ++k) {
            const int64_t i = wg0 + (int64_t)k * WGS + lid;
            if (i < n_items)
                *reinterpret_cast<sycl::vec<uint32_t, 4>*>(i < n_gu_items ? gdst + 8 * i : ddst + 8 * (i - n_gu_items)) =
                    tile[k * WGS + lid];
        }
    }
};

template <class GU, class DT, int NE, int NF>
inline sycl::event launch_group1(sycl::queue& q, int variant, int n, const void* const* blobs, int64_t up_off,
                                 int64_t down_off, int64_t n_ff, int64_t n_embd, sycl::half* gu_dst, sycl::half* d_dst) {
    const int64_t n_gu = 2 * n_ff * n_embd / 8, n_all = n_gu + n_embd * n_ff / 8;
    const int64_t gu_slot = 2 * n_ff * n_embd, d_slot = n_embd * n_ff;
    if (variant == 0) {
        const int64_t per_wg = (int64_t)kWG * kUnroll;
        const int64_t n_wg = (n_all + per_wg - 1) / per_wg;
        KernelG0<GU, DT, NE, NF> k{blobs, up_off, down_off, gu_dst, d_dst, (int)n_embd, (int)n_ff, n_gu, n_all, gu_slot, d_slot};
        return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)n, (size_t)(n_wg * kWG)), sycl::range<2>(1, kWG)), k);
    }
    constexpr int G = 4, WGS = 128;
    const int64_t n_wg = (n_all + (int64_t)WGS * G - 1) / ((int64_t)WGS * G);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> tile(sycl::range<1>(WGS * G), h);
        KernelG1<GU, DT, NE, NF> k{blobs, up_off, down_off, gu_dst, d_dst, (int)n_embd, (int)n_ff, n_gu, n_all, gu_slot, d_slot, tile};
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)n, (size_t)(n_wg * WGS)), sycl::range<2>(1, WGS)), k);
    });
}

template <class GU, class DT>
inline sycl::event launch_group(sycl::queue& q, int variant, int n, const void* const* blobs, int64_t up_off,
                                int64_t down_off, int64_t n_ff, int64_t n_embd, sycl::half* gu_dst, sycl::half* d_dst) {
    if (n_embd == 2048 && n_ff == 512)
        return launch_group1<GU, DT, 2048, 512>(q, variant, n, blobs, up_off, down_off, n_ff, n_embd, gu_dst, d_dst);
    return launch_group1<GU, DT, 0, 0>(q, variant, n, blobs, up_off, down_off, n_ff, n_embd, gu_dst, d_dst);
}

template <class GU>
inline sycl::event launch_group_d(sycl::queue& q, int d_type, int variant, int n, const void* const* blobs, int64_t up_off,
                                  int64_t down_off, int64_t n_ff, int64_t n_embd, sycl::half* gu_dst, sycl::half* d_dst) {
    if (d_type == kTypeIQ4_NL) return launch_group<GU, IQ4NL>(q, variant, n, blobs, up_off, down_off, n_ff, n_embd, gu_dst, d_dst);
    return launch_group<GU, Q20>(q, variant, n, blobs, up_off, down_off, n_ff, n_embd, gu_dst, d_dst);
}

}  // namespace detail

inline bool supported(int gu_type, int d_type) {
    const bool g = gu_type == kTypeIQ3_XXS || gu_type == kTypeIQ3_S || gu_type == kTypeIQ2_S || gu_type == kTypeIQ4_XS;
    const bool d = d_type == kTypeIQ4_NL || d_type == kTypeQ2_0;
    return g && d;
}

constexpr int kVariants = 5;  // 0 = baseline (default), 1..4 see the "Variants" comment above

// One launch: gate + up (interleaved rows) -> gu_dst, down -> d_dst.  Returns the event; the caller orders it.
// Unsupported types / variant out of range: returns a default (already complete) event after doing nothing; check
// supported() first.  variant 0 is the original kernel; 1..kVariants-1 give bit-identical output.
inline sycl::event dequant_expert_f16(sycl::queue& q, int gu_type, const void* gate, const void* up, int64_t n_ff,
                                      int64_t n_embd, sycl::half* gu_dst, int d_type, const void* down,
                                      sycl::half* d_dst, int variant = 0) {
    if (!supported(gu_type, d_type) || (n_embd % 256) != 0 || (n_ff % 64) != 0 || variant < 0 || variant >= kVariants)
        return sycl::event();
    using namespace detail;
    switch (gu_type) {
        case kTypeIQ3_XXS: return launch_dv<IQ3XXS>(q, variant, d_type, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
        case kTypeIQ3_S:   return launch_dv<IQ3S>(q, variant, d_type, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
        case kTypeIQ2_S:   return launch_dv<IQ2S>(q, variant, d_type, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
        default:           return launch_dv<IQ4XS>(q, variant, d_type, gate, up, n_ff, n_embd, gu_dst, down, d_dst);
    }
}

// Group API: expands n (1..16) experts in ONE launch.  blobs: device-visible array of n expert-blob base pointers (gate at
// blob, up at blob+up_off, down at blob+down_off, bytes; nullptr entries are skipped: that slot is not written).  Slot i of
// gu_dst is at gu_dst + i*(2*n_ff*n_embd), of d_dst at d_dst + i*(n_embd*n_ff) (same layout as the single-expert function).
// variant 0: per-value scheme of single variant 0; 1: scheme of single variant 3 (SLM staged stores).  Output of slot i is
// bit-identical to dequant_expert_f16 of the same scheme.  Unsupported args: returns a default event, does nothing.
inline sycl::event dequant_experts_f16_group(sycl::queue& q, int gu_type, int d_type, int n, const void* const* blobs,
                                             int64_t up_off, int64_t down_off, int64_t n_ff, int64_t n_embd,
                                             sycl::half* gu_dst, sycl::half* d_dst, int variant = 0) {
    if (!supported(gu_type, d_type) || (n_embd % 256) != 0 || (n_ff % 64) != 0 || variant < 0 || variant > 1 || n < 1 ||
        n > detail::kMaxGroupExperts)
        return sycl::event();
    using namespace detail;
    switch (gu_type) {
        case kTypeIQ3_XXS: return launch_group_d<IQ3XXS>(q, d_type, variant, n, blobs, up_off, down_off, n_ff, n_embd, gu_dst, d_dst);
        case kTypeIQ3_S:   return launch_group_d<IQ3S>(q, d_type, variant, n, blobs, up_off, down_off, n_ff, n_embd, gu_dst, d_dst);
        case kTypeIQ2_S:   return launch_group_d<IQ2S>(q, d_type, variant, n, blobs, up_off, down_off, n_ff, n_embd, gu_dst, d_dst);
        default:           return launch_group_d<IQ4XS>(q, d_type, variant, n, blobs, up_off, down_off, n_ff, n_embd, gu_dst, d_dst);
    }
}

}  // namespace own::pf
