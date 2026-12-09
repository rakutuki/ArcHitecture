// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/hc_write_norm.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/hc_write_norm.hpp - ArcHitecture P30-2: write-back of a hyper-connection (hc) update into the four
// streams of R, and the row normalisation of the written rows.  Header only (SYCL 2020).
// Written from results/P30/P30-1-spec-own-hc-write.md only (plus own/ and the public oneAPI / SYCL headers).
//
// Geometry: N = 2048, HC = 4 streams, D = N * HC = 8192.  T >= 1 tokens.  All pointers are USM.  R is read and
// written in place; the other outputs overlap neither each other nor the inputs.  Row (t, c) is the N contiguous f32
// R[t*D + c*N .. +N-1].  Rounding helpers bf / bf_lo are the ones of hc_mix_silu.hpp (integer arithmetic only).
//
// Section 3 (both functions).  For row (t, c), element d, in f32, in exactly this order and rounding:
//   sigma(z) = 1.0f / (1.0f + sycl::exp(-z))      (sycl::exp, exact f32 division)
//   k(t,c)   = 2.0f * sigma(a[t*a_ld + c] / 4.0f)  (exact division by 4.0f, no multiplication by 0.25f; one product)
//   x(t,c,d) = sycl::fma(b[t*N + d], k(t,c), R[t*D + c*N + d])       (one fused multiply-add)
//   R[t*D + c*N + d] <- x(t,c,d)
// hc_write stops here (nothing but R is written).
//
// Section 4 (hc_write_norm only).  With x(d) the value written to R:
//   4.1  S(t,c) is defined by a fixed tree (the f32 sum order is part of the definition).
//        stage 1: 256 sequential partial sums.  For p = 0..255: q_p = 0.0f; for i = 0..7 in this order, with
//                 d = p + 256*i:  q_p <- q_p + x(d) * x(d).
//        stage 2: 8 groups g = 0..7 of 32 lanes, u_l = q_{32 g + l}.  For o = 16, 8, 4, 2, 1 in this order, all lanes
//                 at once:  u_l <- u_l + u_{l xor o}  (right side = values before this o step).  m_g = u_0.
//        stage 3: v_l = m_l for l < 8, v_l = 0.0f for l >= 8 (the zero lanes are added too).  The same five xor steps.
//                 S(t,c) = v_0.
//        No atomics, no reduce_over_group, no double precision, no change of the tree.
//   4.2  r(t,c) = sycl::rsqrt(S / 2048.0f + eps)  (exact division by 2048.0f, one addition of eps, sycl::rsqrt)
//        rinv[t*HC + c] <- r(t,c)
//        per element: y = (x(d) * r) * w[c*N + d] (two roundings, left to right);  h = bf(y);  xb[t*D + c*N + d] <- h;
//        if xb_rest != nullptr:  xb_rest[t*D + c*N + d] <- bf_lo(y, h).
//
// Section 5 (floating-point compile rules; the value must equal the reference of the caller's translation unit,
// which is built with  icx -fsycl -O2 -foffload-fp32-prec-div -foffload-fp32-prec-sqrt  with the clang-cl default
// /fp:fast, i.e. contraction and reassociation allowed unless a pragma says otherwise):
//   * There is NO `#pragma clang fp contract(...)` anywhere in this header (not at file scope, not in a kernel);
//     the translation-unit default decides.  Thus the two product-and-sum places (the stage-1 step and the
//     subtraction in bf_lo of y) behave as in the reference.
//   * The stage-1 step is the single expression  q += x * x;  with x an f32 variable (no temporary product, no
//     explicit fma).
//   * Stages 1..3 of 4.1 are written inside compound statements that start with `#pragma clang fp reassociate(off)`
//     (never at file scope); the pragma does not change contraction.
//   * The stage-1 loop carries `#pragma unroll 1`.  Measured on the notebook iGPU (Arc 140V): with the loop fully
//     unrolled, the device compiler fused only some of the ten `q += x * x` steps into fused multiply-adds (about 95 %
//     of micro-test chains equal an all-fused chain), while the non-unrolled loop of a plain one-work-item reference
//     is all-fused; with `unroll 1` the kernel equals that reference bit for bit.  The step stays the single
//     expression `q += x * x`.  Because of this, x is read back from R (same work-item, just written) for 4.2
//     instead of being kept in ten registers.
//   * The fma of section 3 is the explicit sycl::fma; products are parenthesised ((x * r) * w).
// Known limit (information): when b, k (from a) and R are NaN with different payloads in the same element, the payload
// the hardware keeps for sycl::fma(b, k, R) depended on how the compiler ordered the operands; kernel and reference
// differed in the notebook test case nanmix (R payloads only; all other NaN, inf, zero, subnormal, big cases match).
// Experiment-only macros (information, default undefined = the form above; they make the value differ from the spec):
//   ARCHI_HCW_SUM_FMA          stage-1 step becomes  q = sycl::fma(x, x, q)
//   ARCHI_HCW_NO_REASSOC_OFF   the reassociate(off) pragmas are omitted
//
// Mapping: one work-group of 256 work-items per row (t, c); work-item p holds partial sum p and the eight elements
// d = p + 256 i in registers (coalesced).  Sub-group size 32 (reqd_sub_group_size): sub-group g is group g of stage 2
// (xor shuffles, exact), the eight m_g go through 32 bytes of SLM, one barrier, and every sub-group redundantly does
// stage 3 (no second barrier).  k(t,c) is computed once per work-item.  hc_write_norm returns false (nothing written)
// if the device has no sub-group size 32 or cannot build the kernel; this is cached per device.  No persistent or
// temporary global memory, no copy of R.
#pragma once

#include "hc_mix_silu.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace archi_own {

namespace detail {

constexpr int kHcwWg = 256;     // work-items per row (= number of partial sums)
constexpr int kHcwPerItem = kHcN / kHcwWg;   // 8
static_assert(kHcN == 2048 && kHcwPerItem == 8, "Qwen4-35B-A3B geometry");

struct HcwWriteKernel;
struct HcwNormKernel;

inline float hcw_k(const float* a, std::int64_t a_ld, std::size_t t, int c) {
    const float z = a[(std::int64_t) t * a_ld + c] / 4.0f;
    const float sg = 1.0f / (1.0f + sycl::exp(-z));
    return 2.0f * sg;
}

// Cached per device: does it support sub-group size 32 and can it build the norm kernel?
inline bool hcw_norm_supported(const sycl::queue& q) {
    static std::mutex mu;
    static std::vector<std::pair<sycl::device, bool>> cache;
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lk(mu);
    for (const auto& e : cache)
        if (e.first == dev) return e.second;
    bool ok = false;
    try {
        const auto sizes = dev.get_info<sycl::info::device::sub_group_sizes>();
        bool has32 = false;
        for (auto s : sizes) has32 = has32 || (s == 32);
        ok = has32 && sycl::is_compatible<HcwNormKernel>(dev);
    } catch (...) {
        ok = false;
    }
    cache.emplace_back(dev, ok);
    return ok;
}

}  // namespace detail

inline bool hc_write(sycl::queue& q, float* R, const float* b, const float* a, std::int64_t a_ld, std::int64_t T) {
    if (T <= 0) return true;
    const std::size_t rows = (std::size_t) T * kHcStreams;
    q.parallel_for<detail::HcwWriteKernel>(
        sycl::nd_range<1>(sycl::range<1>(rows * detail::kHcwWg), sycl::range<1>(detail::kHcwWg)),
        [=](sycl::nd_item<1> it) {
            const std::size_t row = it.get_group_linear_id();
            const std::size_t t = row / kHcStreams;
            const int c = (int) (row - t * kHcStreams);
            const int p = (int) it.get_local_id(0);
            const float k = detail::hcw_k(a, a_ld, t, c);
            const float* bt = b + t * kHcN + p;
            float* Rr = R + t * kHcD + (std::size_t) c * kHcN + p;
            for (int i = 0; i < detail::kHcwPerItem; ++i) {
                const float x = sycl::fma(bt[i * detail::kHcwWg], k, Rr[i * detail::kHcwWg]);
                Rr[i * detail::kHcwWg] = x;
            }
        });
    return true;
}

inline bool hc_write_norm(sycl::queue& q, float* R, const float* b, const float* a, std::int64_t a_ld,
                          const float* w, float eps, float* rinv, std::uint16_t* xb, std::int64_t T,
                          std::uint16_t* xb_rest) {
    if (!detail::hcw_norm_supported(q)) return false;
    if (T <= 0) return true;
    const std::size_t rows = (std::size_t) T * kHcStreams;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(8), h);
        h.parallel_for<detail::HcwNormKernel>(
            sycl::nd_range<1>(sycl::range<1>(rows * detail::kHcwWg), sycl::range<1>(detail::kHcwWg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const std::size_t row = it.get_group_linear_id();
                const std::size_t t = row / kHcStreams;
                const int c = (int) (row - t * kHcStreams);
                const int p = (int) it.get_local_id(0);
                sycl::sub_group sg = it.get_sub_group();
                const int lane = (int) sg.get_local_id()[0];
                const int g = p >> 5;
                const float k = detail::hcw_k(a, a_ld, t, c);
                const float* bt = b + t * kHcN + p;
                float* Rr = R + t * kHcD + (std::size_t) c * kHcN + p;
                float S;
                {
#ifndef ARCHI_HCW_NO_REASSOC_OFF
#pragma clang fp reassociate(off)
#endif
                    // stage 1
                    float q1 = 0.0f;
#pragma unroll 1
                    for (int i = 0; i < detail::kHcwPerItem; ++i) {
                        const float x = sycl::fma(bt[i * detail::kHcwWg], k, Rr[i * detail::kHcwWg]);
                        Rr[i * detail::kHcwWg] = x;
#ifdef ARCHI_HCW_SUM_FMA
                        q1 = sycl::fma(x, x, q1);
#else
                        q1 += x * x;
#endif
                    }
                    // stage 2: xor tree over the 32 lanes of this sub-group, m_g = value of lane 0
                    float u = q1;
                    u = u + sycl::permute_group_by_xor(sg, u, 16);
                    u = u + sycl::permute_group_by_xor(sg, u, 8);
                    u = u + sycl::permute_group_by_xor(sg, u, 4);
                    u = u + sycl::permute_group_by_xor(sg, u, 2);
                    u = u + sycl::permute_group_by_xor(sg, u, 1);
                    const float m = sycl::select_from_group(sg, u, 0);
                    if (lane == 0) slm[g] = m;
                    sycl::group_barrier(it.get_group());
                    // stage 3: 8 values padded with zeros, same xor tree (redundantly in every sub-group)
                    float v = (lane < 8) ? slm[lane & 7] : 0.0f;
                    v = v + sycl::permute_group_by_xor(sg, v, 16);
                    v = v + sycl::permute_group_by_xor(sg, v, 8);
                    v = v + sycl::permute_group_by_xor(sg, v, 4);
                    v = v + sycl::permute_group_by_xor(sg, v, 2);
                    v = v + sycl::permute_group_by_xor(sg, v, 1);
                    S = sycl::select_from_group(sg, v, 0);
                }
                const float r = sycl::rsqrt(S / float(kHcN) + eps);  // = S / 2048.0f, the divisor follows the geometry
                if (p == 0) rinv[row] = r;
                const float* wc = w + (std::size_t) c * kHcN + p;
                std::uint16_t* xo = xb + t * kHcD + (std::size_t) c * kHcN + p;
                for (int i = 0; i < detail::kHcwPerItem; ++i) {
                    const float x = Rr[i * detail::kHcwWg];   // the value written in stage 1 (same work-item)
                    const float y = (x * r) * wc[i * detail::kHcwWg];
                    const std::uint16_t hh = detail::hcms_bf16_rne(y);
                    xo[i * detail::kHcwWg] = hh;
                    if (xb_rest != nullptr)
                        xb_rest[t * kHcD + (std::size_t) c * kHcN + p + i * detail::kHcwWg] =
                            detail::hcms_bf16_resid(y, hh);
                }
            });
    });
    return true;
}

}  // namespace archi_own
