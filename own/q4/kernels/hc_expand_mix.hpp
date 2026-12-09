// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/hc_expand_mix.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/hc_expand_mix.hpp - ArcHitecture P29-2: low-rank expansion of a hyper-connection (hc) read fused with the
// four-stream mix.  Header only (SYCL 2020 + the joint_matrix extension).  Written from the written specification
// only (results/P29/P29-1-spec-own-hc-up-mix-fused.md); the engine sources were not read.
//
// Geometry (same as hc_mix_silu.hpp): N = 2048, HC = 4, D = N * HC = 8192, LR = 256.  T >= 1 is any integer.  All
// pointers are USM; outputs overlap neither each other nor the inputs.
//
// Definition (bit for bit, independent of the work-item mapping):
//
// 1. Expansion value g[t][j], 0 <= t < T, 0 <= j < D.  One joint_matrix_mad is the step MAD(acc, A, B) with shape
//    M = 8, N = 16, K = 16, A = bf16 (use::a, row_major), B = bf16 (use::b), acc = float, sub-group size 16.
//        acc = 0.0f  (joint_matrix_fill)
//        for k0 = 0, 16, ..., 240 (increasing, 16 steps):  acc = MAD(acc, A, B)
//    A(row t, col k) = act_bf[t * LR + k0 + k];  B(row k, col j) = w_expand[j * LR + k0 + k], 0 <= k < 16.
//    g[t][j] is the element of acc after the 16 steps.  No split-K, no merged steps, no other operation on acc.  g is
//    never written to global memory.  w_expand is read in its natural layout (row j = c * N + d, LR contiguous).
//
// 2. Mix, for each (t, d), 0 <= t < T, 0 <= d < N, in f32 (identical to archi_own::hc_mix with g from 1.):
//        s = 0.0f;
//        for c = 0, 1, 2, 3 (in this order):
//            x = (R[t*D + c*N + d] * rs[t*HC + c]) * w[c*N + d];     // two roundings, left to right
//            s = fma(x, sigm(g[t][c*N + d]), s);                       // one fused multiply-add
//        s = s / 4.0f;
//        out_mean[t*N + d] = s;  h = bf(s);  out_bf[t*N + d] = h;  out_bf_rest[t*N + d] = bf_lo(s, h);
//        out_half[t*N + d] = hf(s);
//    sigm(g) = 1.0f / (1.0f + sycl::exp(-g)) with the exact f32 division (build with -foffload-fp32-prec-div).
//    Any output may be null (nothing is written there); out_bf_rest is written only when out_bf is non-null.
//
// Return value: true when the work was submitted; false (nothing written, no exception) when the device cannot run
// the kernel (no bf16 joint_matrix 8x16x16 with sub-group 16, or the kernel cannot be built).  The call does not wait.
//
// Mapping used here: one work-group = kSg sub-groups = a block of 8*kM tokens x 16*kSg columns d of all four streams.
// The group stages its (8*kM) x 256 bf16 slab of act_bf in SLM once (rows t >= T are filled with 0, so no row beyond T
// is read).  Sub-group s owns 16 columns.  For each stream c in order 0..3 it runs kM independent chains (kM accumulator
// tiles of 8 tokens, columns j = c*N + d0 .. +15 of w_expand, read straight from global memory with a column-major B
// load), so that every B tile loaded in a k-step is used by kM A tiles; the kM results are stored to a small
// per-sub-group SLM slot and folded at once into the running sums s (lane = column, kept in registers) with the fma of
// the definition.  Because c is the outer loop, the fma order c = 0..3 is preserved and no g is ever kept for later.
#pragma once

#include "hc_mix_silu.hpp"
#include "../../runtime/env_b70.hpp"

#include <sycl/sycl.hpp>
#if defined(HCX_GRF256) && HCX_GRF256
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace archi_own {

namespace detail {

namespace hcx_mx = sycl::ext::oneapi::experimental::matrix;
using hcx_bf16 = sycl::ext::oneapi::bfloat16;


#ifndef HCX_TILES_M
#define HCX_TILES_M 2   // 8-token accumulator tiles per sub-group
#endif
#ifndef HCX_SG_PER_WG
#define HCX_SG_PER_WG 16   // Q4: 16 sub-groups x 16 columns = 256 columns a work-group; 2048 / 256 = 8 (the original's 20 gave 320, which does not divide 2048)
#endif
#ifndef HCX_GRF256
#define HCX_GRF256 0    // 1: ask for the large register file (kernel property); 0: default
#endif

constexpr int kHcxM = HCX_TILES_M;
constexpr int kHcxTok = 8;               // tokens per accumulator tile (joint_matrix M)
constexpr int kHcxCol = 16;              // columns per tile (joint_matrix N)
constexpr int kHcxK = 16;                // joint_matrix K
constexpr int kHcxSteps = kHcLR / kHcxK; // 16
constexpr int kHcxSg = HCX_SG_PER_WG;
constexpr int kHcxTokPerWg = kHcxTok * kHcxM;
constexpr int kHcxColsPerWg = kHcxCol * kHcxSg;
constexpr int kHcxWgPerRow = kHcN / kHcxColsPerWg;
static_assert(kHcN % kHcxColsPerWg == 0, "N must split into work-groups");
static_assert(kHcN == 2048 && kHcxColsPerWg == 256 && kHcxWgPerRow == 8 && kHcxSteps == 16 && kHcxSg * 16 <= 1024,
              "Qwen4-35B-A3B hc_expand_mix geometry (HCX_SG_PER_WG must be 16 for N = 2048)");
static_assert(kHcLR % kHcxK == 0, "LR must be a multiple of 16");

template <class Name>
struct hcx_kernel_name;

template <int M, int SG, int GRF, int REGK = 0>
struct HcxMixKernelTag;   // one kernel name per shape (REGK 1: M14 P3, the accumulators read from registers)

// M14 P3: ARCHI_M14_HC_READ_OPT (default on; "0" = AD-436's slotG kernel)
inline bool hcx_regk_on() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M14_HC_READ_OPT");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

// per-work-item coordinates of the 1-D launch (sub-group handle, lane, sub-group number, local id, group number)
struct hcx_ids {
    sycl::sub_group sub;
    int lane;
    int sub_index;
    int local_id;
    std::size_t group;
    explicit hcx_ids(const sycl::nd_item<1>& item)
        : sub(item.get_sub_group()),
          lane((int) sub.get_local_id()[0]),
          sub_index((int) sub.get_group_id()[0]),
          local_id((int) item.get_local_id(0)),
          group((std::size_t) item.get_group(0)) {}
};

// pointer into global memory in the form joint_matrix_load wants
constexpr auto kHcxGlobalSpace = sycl::access::address_space::global_space;
constexpr auto kHcxUndecorated = sycl::access::decorated::no;
template <class E>
using hcx_gptr = sycl::multi_ptr<const E, kHcxGlobalSpace, kHcxUndecorated>;
template <class E>
inline hcx_gptr<E> hcx_global(const E* p) {
    return hcx_gptr<E>(sycl::address_space_cast<kHcxGlobalSpace, kHcxUndecorated>(p));
}

inline float hcx_sigm(float g) {
#pragma clang fp contract(off)
    return 1.0f / (1.0f + sycl::exp(-g));
}

// can the device build the kernel?  (Result cached per device.)
template <class Kernel>
inline bool hcx_can_build(sycl::queue& q) {
    static std::mutex mtx;
    static std::vector<std::pair<sycl::device, bool>> cache;
    try {
        const sycl::device dev = q.get_device();
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (const auto& e : cache)
                if (e.first == dev) return e.second;
        }
        bool ok = false;
        try {
            if (dev.is_gpu()) {
                bool sg16 = false;
                for (auto s : dev.get_info<sycl::info::device::sub_group_sizes>())
                    if (s == 16) sg16 = true;
                if (sg16) {
                    const sycl::kernel_id id = sycl::get_kernel_id<Kernel>();
                    if (sycl::is_compatible({id}, dev)) {
                        auto b = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev}, {id});
                        ok = b.has_kernel(id);
                    }
                }
            }
        } catch (...) {
            ok = false;
        }
        std::lock_guard<std::mutex> lk(mtx);
        cache.emplace_back(dev, ok);
        return ok;
    } catch (...) {
        return false;
    }
}

}  // namespace detail

namespace detail {
// REGK = false: AD-436's kernel (each chain's result goes through a per-sub-group SLM slot, 16 KiB).  REGK = true (M14 P3):
// the 8 x 16 accumulator gives each lane one column, its element i in row i (the layout own/ already relies on: qsa_prompt_attn_b70
// scales its output by element order, iq_mmq_b70 its int32 products), so joint_matrix_apply hands the lane g[t0 + m * 8 + i][d]
// as element i: the same sigm / fma on the same values in the same order, no slot, no sub-group barriers; SLM = the act slab.
template <bool REGK>
inline bool hc_expand_mix_impl(sycl::queue& q, const std::uint16_t* act_bf, const std::uint16_t* w_expand, const float* R,
                               const float* rs, const float* w, float* out_mean, std::uint16_t* out_bf, std::int64_t T,
                               std::uint16_t* out_half, std::uint16_t* out_bf_rest) {
    using Kernel = hcx_kernel_name<HcxMixKernelTag<kHcxM, kHcxSg, HCX_GRF256, REGK ? 1 : 0>>;
    if (T < 1) return true;
    if (!hcx_can_build<Kernel>(q)) return false;
    try {
        const std::size_t blocks = (std::size_t) ((T + kHcxTokPerWg - 1) / kHcxTokPerWg);
        const std::size_t groups = blocks * kHcxWgPerRow;
        const std::size_t items = groups * kHcxSg * 16;
        const bool wide_ok = (reinterpret_cast<std::uintptr_t>(act_bf) & 3u) == 0;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<hcx_bf16, 1> slabA(sycl::range<1>((std::size_t) kHcxTokPerWg * kHcLR), h);
            // REGK: no slot (one float is the smallest accessor; the kernel never names it)
            sycl::local_accessor<float, 1> slotG(
                sycl::range<1>(REGK ? (std::size_t) 1 : (std::size_t) kHcxSg * kHcxM * kHcxTok * kHcxCol), h);
            auto body = [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
#pragma clang fp contract(off)
                const hcx_ids me(it);
                const sycl::sub_group sg = me.sub;
                const int lane = me.lane;
                const int sgi = me.sub_index;
                const std::size_t grp = me.group;
                const std::size_t colgrp = grp / blocks;
                const std::size_t blk = grp - colgrp * blocks;
                const std::int64_t t0 = (std::int64_t) (blk * kHcxTokPerWg);
                const int d0 = (int) colgrp * kHcxColsPerWg + sgi * kHcxCol;

                // stage the act_bf slab (rows >= T are zero; they are never read from memory)
                {
                    const int lid = me.local_id;
                    if (wide_ok) {   // 4-byte loads (act_bf is 4-byte aligned; LR is even)
                        const std::uint32_t* a32 = reinterpret_cast<const std::uint32_t*>(act_bf);
                        for (int i = lid; i < kHcxTokPerWg * (kHcLR / 2); i += kHcxSg * 16) {
                            const int r = i / (kHcLR / 2);
                            const std::int64_t row = t0 + r;
                            const std::uint32_t v =
                                row < T ? a32[(std::size_t) row * (kHcLR / 2) + (i - r * (kHcLR / 2))] : 0u;
                            slabA[2 * i] = sycl::bit_cast<hcx_bf16>((std::uint16_t) (v & 0xFFFFu));
                            slabA[2 * i + 1] = sycl::bit_cast<hcx_bf16>((std::uint16_t) (v >> 16));
                        }
                    } else {
                        for (int i = lid; i < kHcxTokPerWg * kHcLR; i += kHcxSg * 16) {
                            const int r = i / kHcLR;
                            const std::int64_t row = t0 + r;
                            const std::uint16_t v =
                                row < T ? act_bf[(std::size_t) row * kHcLR + (i - r * kHcLR)] : (std::uint16_t) 0;
                            slabA[i] = sycl::bit_cast<hcx_bf16>(v);
                        }
                    }
                }
                sycl::group_barrier(it.get_group());

                using JA = hcx_mx::joint_matrix<sycl::sub_group, hcx_bf16, hcx_mx::use::a, kHcxTok, kHcxK,
                                                hcx_mx::layout::row_major>;
                using JB = hcx_mx::joint_matrix<sycl::sub_group, hcx_bf16, hcx_mx::use::b, kHcxK, kHcxCol,
                                                hcx_mx::layout::col_major>;
                using JC = hcx_mx::joint_matrix<sycl::sub_group, float, hcx_mx::use::accumulator, kHcxTok, kHcxCol>;

                auto aptr = slabA.template get_multi_ptr<sycl::access::decorated::no>();
                constexpr int kSlot = kHcxTok * kHcxCol;   // 128 floats per tile
                const hcx_bf16* wb = reinterpret_cast<const hcx_bf16*>(w_expand);
                const int d = d0 + lane;

                float s[kHcxM * kHcxTok];
#pragma unroll
                for (int i = 0; i < kHcxM * kHcxTok; ++i) s[i] = 0.0f;

#pragma unroll 1
                for (int c = 0; c < kHcStreams; ++c) {
                    JC acc[kHcxM];
#pragma unroll
                    for (int m = 0; m < kHcxM; ++m) hcx_mx::joint_matrix_fill(sg, acc[m], 0.0f);
                    const hcx_bf16* wc = wb + (std::size_t) (c * kHcN + d0) * kHcLR;
#pragma unroll 1
                    for (int ks = 0; ks < kHcxSteps; ++ks) {
                        const int k0 = ks * kHcxK;
                        JB b;
                        hcx_mx::joint_matrix_load(sg, b, hcx_global(wc + k0), kHcLR);
#pragma unroll
                        for (int m = 0; m < kHcxM; ++m) {
                            JA a;
                            hcx_mx::joint_matrix_load(sg, a, aptr + (std::size_t) (m * kHcxTok) * kHcLR + k0, kHcLR);
                            hcx_mx::joint_matrix_mad(sg, acc[m], a, b, acc[m]);
                        }
                    }
                    const float wv = w[(std::size_t) c * kHcN + d];
                    if constexpr (REGK) {
#pragma unroll
                        for (int m = 0; m < kHcxM; ++m) {
                            int r = 0;   // element order = row order
                            hcx_mx::joint_matrix_apply(sg, acc[m], [&](float& gv) {
                                const std::int64_t t = t0 + m * kHcxTok + r;
                                if (t < T) {
                                    const float x = (R[(std::size_t) t * kHcD + (std::size_t) c * kHcN + d] *
                                                     rs[(std::size_t) t * kHcStreams + c]) * wv;
                                    s[m * kHcxTok + r] = sycl::fma(x, hcx_sigm(gv), s[m * kHcxTok + r]);
                                }
                                ++r;
                            });
                        }
                    } else {
                        auto gptr = slotG.template get_multi_ptr<sycl::access::decorated::no>();
                        auto gbase = gptr + (std::size_t) sgi * (kHcxM * kSlot);
                        const float* gs = gbase.get();
#pragma unroll
                        for (int m = 0; m < kHcxM; ++m)
                            hcx_mx::joint_matrix_store(sg, acc[m], gbase + m * kSlot, kHcxCol, hcx_mx::layout::row_major);
                        sycl::group_barrier(sg);
#pragma unroll
                        for (int m = 0; m < kHcxM; ++m) {
#pragma unroll
                            for (int r = 0; r < kHcxTok; ++r) {
                                const std::int64_t t = t0 + m * kHcxTok + r;
                                if (t < T) {
                                    const float x = (R[(std::size_t) t * kHcD + (std::size_t) c * kHcN + d] *
                                                     rs[(std::size_t) t * kHcStreams + c]) * wv;
                                    const float gv = gs[m * kSlot + r * kHcxCol + lane];
                                    s[m * kHcxTok + r] = sycl::fma(x, hcx_sigm(gv), s[m * kHcxTok + r]);
                                }
                            }
                        }
                        sycl::group_barrier(sg);
                    }
                }

#pragma unroll
                for (int m = 0; m < kHcxM; ++m) {
#pragma unroll
                    for (int r = 0; r < kHcxTok; ++r) {
                        const std::int64_t t = t0 + m * kHcxTok + r;
                        if (t < T) {
                            const float sv = s[m * kHcxTok + r] / 4.0f;
                            const std::size_t o = (std::size_t) t * kHcN + d;
                            if (out_mean != nullptr) out_mean[o] = sv;
                            if (out_bf != nullptr) {
                                const std::uint16_t hh = hcms_bf16_rne(sv);
                                out_bf[o] = hh;
                                if (out_bf_rest != nullptr) out_bf_rest[o] = hcms_bf16_resid(sv, hh);
                            }
                            if (out_half != nullptr) out_half[o] = hcms_f16_rne(sv);
                        }
                    }
                }
            };
            const sycl::nd_range<1> ndr{sycl::range<1>(items), sycl::range<1>(kHcxSg * 16)};
#if HCX_GRF256
            h.parallel_for<Kernel>(ndr,
                                   sycl::ext::oneapi::experimental::properties{
                                       sycl::ext::intel::experimental::grf_size<256>},
                                   body);
#else
            h.parallel_for<Kernel>(ndr, body);
#endif
        });
    } catch (...) {
        return false;
    }
    return true;
}
}  // namespace detail

inline bool hc_expand_mix(sycl::queue& q, const std::uint16_t* act_bf, const std::uint16_t* w_expand, const float* R,
                          const float* rs, const float* w, float* out_mean /* nullable */,
                          std::uint16_t* out_bf /* nullable */, std::int64_t T, std::uint16_t* out_half /* nullable */,
                          std::uint16_t* out_bf_rest /* nullable; only written when out_bf != nullptr */) {
    using namespace detail;
    // false from the register kernel = nothing written (it cannot be built here): AD-436's kernel then takes the call
    if (hcx_regk_on() &&
        hc_expand_mix_impl<true>(q, act_bf, w_expand, R, rs, w, out_mean, out_bf, T, out_half, out_bf_rest))
        return true;
    return hc_expand_mix_impl<false>(q, act_bf, w_expand, R, rs, w, out_mean, out_bf, T, out_half, out_bf_rest);
}

}  // namespace archi_own
