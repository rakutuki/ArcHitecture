// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/gdn_rec_own.hpp - ArcHitecture P32-1: token-sequential GDN (gated delta rule) recurrence and the
// output normalisation of the prefill path.  Header only (SYCL 2020).
// Written from results/P32/P32-1-spec-own-gdn-rec.md only (plus own/ and the public oneAPI / SYCL headers).
//
// Shapes: S = 128, HK key heads, HV value heads, C = 2*HK*S + HV*S.  All pointers are USM f32 unless noted.
//   h     [T][C]   row = [q: HK*S][k: HK*S][v: HV*S]
//   gate  [T][HV]  value before exp;  beta [T][HV]
//   state element (i, h, j) at (i*HV + h)*S + j  (i key dim, j value dim), read and written in place
//   y     [T][HV*S] f32 intermediate;  z [T][HV*S];  gamma [S];  y16 [T][HV*S] f16 bits (uint16_t)
//
// Recurrence (section 3).  For each (h, j) independently, kh = h mod HK, s[i] = state[(i*HV+h)*S + j]:
//   for t = 0..T-1:  K(i) = h[t*C + HK*S + kh*S + i], Q(i) = h[t*C + kh*S + i], v = h[t*C + 2*HK*S + h*S + j],
//                    b = beta[t*HV+h], g = sycl::exp(gate[t*HV+h])
//     kv: four chains k = 0..3, a_k = 0; for i = 0..31: a_k = fma(s[32k+i], K(32k+i), a_k)
//     delta = (v - g * (a0 + a1 + a2 + a3)) * b;
//     for r = 0..127: s[r] = fma(g, s[r], K(r) * delta)         (K(r)*delta rounds first, inside the fma argument)
//     o: four chains over the updated s and Q, same form as kv
//     y[t*HV*S + h*S + j] = (o0 + o1 + o2 + o3) * sycl::rsqrt((float) S);
//   state[(i*HV+h)*S + j] = s[i] after the last token.
//
// Output normalisation (section 4).  Per (t, h), one work-group of S work-items, sub-groups of 32:
//   oc = y[at];  m_w = sum32(sg, oc * oc) with  v += permute_group_by_xor(sg, v, o)  for o = 16, 8, 4, 2, 1
//   ss = m0 + m1 + m2 + m3   (four sub-group results through 4 floats of SLM and one barrier)
//   sig(x) = 1.0f / (1.0f + sycl::exp(-x));  gate_of(zz, silu) = silu ? zz * sig(zz) : sig(zz)
//   y16[at] = f16(oc * sycl::rsqrt(ss / (float) S + eps) * gamma[j] * gate_of(zz, silu))   (left to right, exact /)
//   f16 = round-to-nearest-even FP32 -> FP16 bits with integer arithmetic only (section 4.6, f16_bits_rne).
//
// Section 5 (floating-point rules): NO `#pragma clang fp` is used by default; the translation unit's default decides
// about contraction and reassociation.  delta, the y expression, ss and the y16 expression are each one expression
// written exactly as above.  sycl::exp / sycl::rsqrt only; no native:: functions, no double precision.
// Experiment-only macros (default undefined = the form above):
//   ARCHI_GDN_EXPLICIT_DELTA   delta = sycl::fma(-g, sum, v) * b  with sum = a0 + a1 + a2 + a3
//   ARCHI_GDN_REASSOC_OFF      the per-token body of the recurrence sits in a compound statement that starts with
//                              `#pragma clang fp reassociate(off)`
//
// Structure (section 6).  Recurrence: one work-item per (h, j), nd_range(HV*S, 16), one sub-group per work-group,
// kernel properties grf_size<256> and sub_group_size<16>; no barrier, no SLM.  The 128 state floats live in a register
// array (fully unrolled loops).  Q and K are held as lane l -> element 16m + l (m = 0..7) and row r is broadcast with
// select_from_group(sg, reg[r / 16], r % 16).  The next token's Q, K, v, gate and beta are loaded before the current
// token is computed.  The four chains are interleaved (i outer, k inner).  Normalisation: nd_range<2>({T, HV*S},
// {1, S}), reqd_sub_group_size(32).
//
// Both functions return false (nothing written) if the device lacks sub-group size 16 (recurrence) or 32
// (normalisation), or the kernel cannot be built (e.g. no 256-GRF mode); the check is cached per device.  T <= 0 does
// nothing and returns true.  Submission order follows the (in-order) queue; the calls do not wait.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace archi_own {

namespace detail {

constexpr int kGdnS = 128;      // head width (key dim = value dim)
constexpr int kGdnSg = 16;      // recurrence sub-group size
constexpr int kGdnChain = 32;   // rows per chain (4 chains)
constexpr int kGdnQkRegs = kGdnS / kGdnSg;   // 8 registers of Q (and K) per lane

template <int HK, int HV>
struct ArchiGdnRecName;
template <int HV>
struct ArchiGdnNormName;

// Row r of a vector held as lane l -> element 16 m + l (register m): broadcast from lane r % 16, register r / 16.
inline float gdn_bc(const sycl::sub_group& sg, const float (&reg)[kGdnQkRegs], int r) {
    return sycl::select_from_group(sg, reg[r / kGdnSg], (unsigned) (r % kGdnSg));
}

template <int HK, int HV>
struct ArchiGdnRecKernel {
    const float* h;
    const float* gate;
    const float* beta;
    float* state;
    float* y;
    std::int64_t T;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr int S = kGdnS;
        constexpr std::int64_t C = (std::int64_t) 2 * HK * S + (std::int64_t) HV * S;
        const std::int64_t gid = (std::int64_t) it.get_global_id(0);
        const int hd = (int) (gid / S);
        const int j = (int) (gid % S);
        const int kh = hd % HK;
        sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_id()[0];

        float s[S];
#pragma unroll
        for (int i = 0; i < S; ++i) s[i] = state[((std::int64_t) i * HV + hd) * S + j];

        float qn[kGdnQkRegs];
        float kn[kGdnQkRegs];
        float vn = 0.0f, gn = 0.0f, bnext = 0.0f;
        if (T > 0) {
            const float* row = h;
#pragma unroll
            for (int m = 0; m < kGdnQkRegs; ++m) {
                qn[m] = row[kh * S + m * kGdnSg + lane];
                kn[m] = row[HK * S + kh * S + m * kGdnSg + lane];
            }
            vn = row[2 * HK * S + hd * S + j];
            gn = gate[hd];
            bnext = beta[hd];
        }

        for (std::int64_t t = 0; t < T; ++t) {
            float qc[kGdnQkRegs];
            float kcur[kGdnQkRegs];
#pragma unroll
            for (int m = 0; m < kGdnQkRegs; ++m) {
                qc[m] = qn[m];
                kcur[m] = kn[m];
            }
            const float v = vn;
            const float gt = gn;
            const float b = bnext;
            if (t + 1 < T) {
                const float* row = h + (t + 1) * C;
#pragma unroll
                for (int m = 0; m < kGdnQkRegs; ++m) {
                    qn[m] = row[kh * S + m * kGdnSg + lane];
                    kn[m] = row[HK * S + kh * S + m * kGdnSg + lane];
                }
                vn = row[2 * HK * S + hd * S + j];
                gn = gate[(t + 1) * HV + hd];
                bnext = beta[(t + 1) * HV + hd];
            }
            const float g = sycl::exp(gt);

            {
#ifdef ARCHI_GDN_REASSOC_OFF
#pragma clang fp reassociate(off)
#endif
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int i = 0; i < kGdnChain; ++i) {
                    a0 = sycl::fma(s[i], gdn_bc(sg, kcur, i), a0);
                    a1 = sycl::fma(s[kGdnChain + i], gdn_bc(sg, kcur, kGdnChain + i), a1);
                    a2 = sycl::fma(s[2 * kGdnChain + i], gdn_bc(sg, kcur, 2 * kGdnChain + i), a2);
                    a3 = sycl::fma(s[3 * kGdnChain + i], gdn_bc(sg, kcur, 3 * kGdnChain + i), a3);
                }
#ifdef ARCHI_GDN_EXPLICIT_DELTA
                const float sum = a0 + a1 + a2 + a3;
                const float delta = sycl::fma(-g, sum, v) * b;
#else
                const float delta = (v - g * (a0 + a1 + a2 + a3)) * b;
#endif
#pragma unroll
                for (int r = 0; r < S; ++r) s[r] = sycl::fma(g, s[r], gdn_bc(sg, kcur, r) * delta);

                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
                for (int i = 0; i < kGdnChain; ++i) {
                    o0 = sycl::fma(s[i], gdn_bc(sg, qc, i), o0);
                    o1 = sycl::fma(s[kGdnChain + i], gdn_bc(sg, qc, kGdnChain + i), o1);
                    o2 = sycl::fma(s[2 * kGdnChain + i], gdn_bc(sg, qc, 2 * kGdnChain + i), o2);
                    o3 = sycl::fma(s[3 * kGdnChain + i], gdn_bc(sg, qc, 3 * kGdnChain + i), o3);
                }
                y[t * HV * S + (std::int64_t) hd * S + j] = (o0 + o1 + o2 + o3) * sycl::rsqrt((float) S);
            }
        }

#pragma unroll
        for (int i = 0; i < S; ++i) state[((std::int64_t) i * HV + hd) * S + j] = s[i];
    }
};

// ---- helpers of the normalisation -------------------------------------------------------------------------------
inline float sum32(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}

inline float sig(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

inline float gate_of(float zz, bool silu) { return silu ? zz * sig(zz) : sig(zz); }

// FP32 -> FP16 bits, round to nearest even, integer arithmetic only.
inline std::uint16_t f16_bits_rne(float f) {
    const std::uint32_t x = sycl::bit_cast<std::uint32_t>(f);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::uint32_t rawe = (x >> 23) & 0xFFu;
    const int e = (int) rawe - 112;
    const std::uint32_t m = x & 0x7FFFFFu;
    if (rawe == 255u) return (std::uint16_t) (sign | 0x7C00u | (m != 0u ? 0x200u : 0u));
    if (e >= 31) return (std::uint16_t) (sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (std::uint16_t) sign;
        const std::uint32_t M = m | 0x800000u;
        const int sh = 14 - e;
        std::uint32_t hh = (M >> sh) & 0x3FFu;
        const std::uint32_t rem = M & ((1u << sh) - 1u);
        const std::uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hh & 1u))) hh += 1u;
        return (std::uint16_t) (sign | hh);
    }
    std::uint32_t hh = sign | ((std::uint32_t) e << 10) | (m >> 13);
    const std::uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hh & 1u))) hh += 1u;
    return (std::uint16_t) hh;
}

// ---- capability checks (cached per device) -----------------------------------------------------------------------
template <class Name>
inline bool gdn_buildable(const sycl::queue& q) {
    const sycl::device dev = q.get_device();
    const sycl::context ctx = q.get_context();
    const auto id = sycl::get_kernel_id<Name>();
    auto b = sycl::get_kernel_bundle<sycl::bundle_state::executable>(ctx, std::vector<sycl::device>{dev},
                                                                      std::vector<sycl::kernel_id>{id});
    (void) b;
    return true;
}

inline bool gdn_has_sg(const sycl::device& dev, std::size_t size) {
    const auto sizes = dev.get_info<sycl::info::device::sub_group_sizes>();
    for (auto s : sizes)
        if ((std::size_t) s == size) return true;
    return false;
}

template <int HK, int HV>
inline bool gdn_rec_supported(const sycl::queue& q) {
    static std::mutex mu;
    static std::vector<std::pair<sycl::device, bool>> cache;
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lk(mu);
    for (const auto& e : cache)
        if (e.first == dev) return e.second;
    bool ok = false;
    try {
        ok = gdn_has_sg(dev, 16) && gdn_has_sg(dev, 32) && gdn_buildable<ArchiGdnRecName<HK, HV>>(q);
    } catch (...) {
        ok = false;
    }
    cache.emplace_back(dev, ok);
    return ok;
}

template <int HV>
inline bool gdn_norm_supported(const sycl::queue& q) {
    static std::mutex mu;
    static std::vector<std::pair<sycl::device, bool>> cache;
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lk(mu);
    for (const auto& e : cache)
        if (e.first == dev) return e.second;
    bool ok = false;
    try {
        ok = gdn_has_sg(dev, 16) && gdn_has_sg(dev, 32) && gdn_buildable<ArchiGdnNormName<HV>>(q);
    } catch (...) {
        ok = false;
    }
    cache.emplace_back(dev, ok);
    return ok;
}

// ---- M2-1: one-launch fused recurrence + output norm, and the state-only recurrence --------------------------------
template <int HK, int HV>
struct ArchiGdnFusedName;
template <int HK, int HV>
struct ArchiGdnStateOnlyName;

// One work-group (128 work-items = 8 sub-groups of 16) per value head; work-item j owns column j of the state.  The
// recurrence arithmetic is the one of ArchiGdnRecKernel (state stays bit-identical); the output norm is applied in the
// same launch, so y never goes through memory.  The sum of squares is a 16-lane xor reduction per sub-group plus a
// fixed 8-term tree over SLM (two banks, selected by the token parity: one barrier per token).
template <int HK, int HV>
struct ArchiGdnFusedKernel {
    const float* h;
    const float* gate;
    const float* beta;
    const float* z;
    const float* gamma;
    float eps;
    bool silu;
    float* state;
    std::uint16_t* y16;
    std::int64_t T;
    sycl::local_accessor<float, 1> slm;   // 16 floats: two banks of 8

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr int S = kGdnS;
        constexpr std::int64_t C = (std::int64_t) 2 * HK * S + (std::int64_t) HV * S;
        const int j = (int) it.get_local_id(0);
        const int hd = (int) it.get_group(0);
        const int kh = hd % HK;
        sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_id()[0];
        const float gj = gamma[j];

        float s[S];
#pragma unroll
        for (int i = 0; i < S; ++i) s[i] = state[((std::int64_t) i * HV + hd) * S + j];

        float qn[kGdnQkRegs];
        float kn[kGdnQkRegs];
        float vn = 0.0f, gn = 0.0f, bnext = 0.0f, zn = 0.0f;
        if (T > 0) {
            const float* row = h;
#pragma unroll
            for (int m = 0; m < kGdnQkRegs; ++m) {
                qn[m] = row[kh * S + m * kGdnSg + lane];
                kn[m] = row[HK * S + kh * S + m * kGdnSg + lane];
            }
            vn = row[2 * HK * S + hd * S + j];
            gn = gate[hd];
            bnext = beta[hd];
            zn = z[(std::int64_t) hd * S + j];
        }

        for (std::int64_t t = 0; t < T; ++t) {
            float qc[kGdnQkRegs];
            float kcur[kGdnQkRegs];
#pragma unroll
            for (int m = 0; m < kGdnQkRegs; ++m) {
                qc[m] = qn[m];
                kcur[m] = kn[m];
            }
            const float v = vn;
            const float gt = gn;
            const float b = bnext;
            const float zc = zn;
            if (t + 1 < T) {
                const float* row = h + (t + 1) * C;
#pragma unroll
                for (int m = 0; m < kGdnQkRegs; ++m) {
                    qn[m] = row[kh * S + m * kGdnSg + lane];
                    kn[m] = row[HK * S + kh * S + m * kGdnSg + lane];
                }
                vn = row[2 * HK * S + hd * S + j];
                gn = gate[(t + 1) * HV + hd];
                bnext = beta[(t + 1) * HV + hd];
                zn = z[(t + 1) * (std::int64_t) HV * S + (std::int64_t) hd * S + j];
            }
            const float g = sycl::exp(gt);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
            for (int i = 0; i < kGdnChain; ++i) {
                a0 = sycl::fma(s[i], gdn_bc(sg, kcur, i), a0);
                a1 = sycl::fma(s[kGdnChain + i], gdn_bc(sg, kcur, kGdnChain + i), a1);
                a2 = sycl::fma(s[2 * kGdnChain + i], gdn_bc(sg, kcur, 2 * kGdnChain + i), a2);
                a3 = sycl::fma(s[3 * kGdnChain + i], gdn_bc(sg, kcur, 3 * kGdnChain + i), a3);
            }
            const float delta = (v - g * (a0 + a1 + a2 + a3)) * b;
#pragma unroll
            for (int r = 0; r < S; ++r) s[r] = sycl::fma(g, s[r], gdn_bc(sg, kcur, r) * delta);

            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
            for (int i = 0; i < kGdnChain; ++i) {
                o0 = sycl::fma(s[i], gdn_bc(sg, qc, i), o0);
                o1 = sycl::fma(s[kGdnChain + i], gdn_bc(sg, qc, kGdnChain + i), o1);
                o2 = sycl::fma(s[2 * kGdnChain + i], gdn_bc(sg, qc, 2 * kGdnChain + i), o2);
                o3 = sycl::fma(s[3 * kGdnChain + i], gdn_bc(sg, qc, 3 * kGdnChain + i), o3);
            }
            const float oc = (o0 + o1 + o2 + o3) * sycl::rsqrt((float) S);

            float sq = oc * oc;
            for (int off = 8; off > 0; off >>= 1) sq += sycl::permute_group_by_xor(sg, sq, off);
            const int bank = (int) (t & 1) * 8;
            if (lane == 0) slm[bank + (j >> 4)] = sq;
            sycl::group_barrier(it.get_group());
            const float ss = ((slm[bank + 0] + slm[bank + 1]) + (slm[bank + 2] + slm[bank + 3])) +
                             ((slm[bank + 4] + slm[bank + 5]) + (slm[bank + 6] + slm[bank + 7]));
            y16[t * (std::int64_t) HV * S + (std::int64_t) hd * S + j] =
                f16_bits_rne(oc * sycl::rsqrt(ss / (float) S + eps) * gj * gate_of(zc, silu));
        }

#pragma unroll
        for (int i = 0; i < S; ++i) state[((std::int64_t) i * HV + hd) * S + j] = s[i];
    }
};

// The state update only (y16 == nullptr): no Q, no o, no norm; the state is bit-identical to ArchiGdnRecKernel's.
template <int HK, int HV>
struct ArchiGdnStateOnlyKernel {
    const float* h;
    const float* gate;
    const float* beta;
    float* state;
    std::int64_t T;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr int S = kGdnS;
        constexpr std::int64_t C = (std::int64_t) 2 * HK * S + (std::int64_t) HV * S;
        const std::int64_t gid = (std::int64_t) it.get_global_id(0);
        const int hd = (int) (gid / S);
        const int j = (int) (gid % S);
        const int kh = hd % HK;
        sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_id()[0];

        float s[S];
#pragma unroll
        for (int i = 0; i < S; ++i) s[i] = state[((std::int64_t) i * HV + hd) * S + j];

        float kn[kGdnQkRegs];
        float vn = 0.0f, gn = 0.0f, bnext = 0.0f;
        if (T > 0) {
            const float* row = h;
#pragma unroll
            for (int m = 0; m < kGdnQkRegs; ++m) kn[m] = row[HK * S + kh * S + m * kGdnSg + lane];
            vn = row[2 * HK * S + hd * S + j];
            gn = gate[hd];
            bnext = beta[hd];
        }

        for (std::int64_t t = 0; t < T; ++t) {
            float kcur[kGdnQkRegs];
#pragma unroll
            for (int m = 0; m < kGdnQkRegs; ++m) kcur[m] = kn[m];
            const float v = vn;
            const float gt = gn;
            const float b = bnext;
            if (t + 1 < T) {
                const float* row = h + (t + 1) * C;
#pragma unroll
                for (int m = 0; m < kGdnQkRegs; ++m) kn[m] = row[HK * S + kh * S + m * kGdnSg + lane];
                vn = row[2 * HK * S + hd * S + j];
                gn = gate[(t + 1) * HV + hd];
                bnext = beta[(t + 1) * HV + hd];
            }
            const float g = sycl::exp(gt);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
            for (int i = 0; i < kGdnChain; ++i) {
                a0 = sycl::fma(s[i], gdn_bc(sg, kcur, i), a0);
                a1 = sycl::fma(s[kGdnChain + i], gdn_bc(sg, kcur, kGdnChain + i), a1);
                a2 = sycl::fma(s[2 * kGdnChain + i], gdn_bc(sg, kcur, 2 * kGdnChain + i), a2);
                a3 = sycl::fma(s[3 * kGdnChain + i], gdn_bc(sg, kcur, 3 * kGdnChain + i), a3);
            }
            const float delta = (v - g * (a0 + a1 + a2 + a3)) * b;
#pragma unroll
            for (int r = 0; r < S; ++r) s[r] = sycl::fma(g, s[r], gdn_bc(sg, kcur, r) * delta);
        }

#pragma unroll
        for (int i = 0; i < S; ++i) state[((std::int64_t) i * HV + hd) * S + j] = s[i];
    }
};

template <class Name>
inline bool gdn_cached_support(const sycl::queue& q) {
    static std::mutex mu;
    static std::vector<std::pair<sycl::device, bool>> cache;
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lk(mu);
    for (const auto& e : cache)
        if (e.first == dev) return e.second;
    bool ok = false;
    try {
        ok = gdn_has_sg(dev, 16) && gdn_buildable<Name>(q);
    } catch (...) {
        ok = false;
    }
    cache.emplace_back(dev, ok);
    return ok;
}

template <int HK, int HV>
inline bool gdn_fused_supported(const sycl::queue& q) {
    return gdn_cached_support<ArchiGdnFusedName<HK, HV>>(q);
}

template <int HK, int HV>
inline bool gdn_state_only_supported(const sycl::queue& q) {
    return gdn_cached_support<ArchiGdnStateOnlyName<HK, HV>>(q);
}

}  // namespace detail

template <int HK, int HV>
bool gdn_rec_own(sycl::queue& q, float* state, const float* h, const float* gate, const float* beta, float* y,
                 std::int64_t T) {
    if (!detail::gdn_rec_supported<HK, HV>(q)) return false;
    if (T <= 0) return true;
    q.parallel_for<detail::ArchiGdnRecName<HK, HV>>(
        sycl::nd_range<1>(sycl::range<1>((std::size_t) HV * detail::kGdnS), sycl::range<1>(detail::kGdnSg)),
        detail::ArchiGdnRecKernel<HK, HV>{h, gate, beta, state, y, T});
    return true;
}

template <int HV>
bool gdn_out_norm_own(sycl::queue& q, const float* y, const float* z, const float* gamma, float eps,
                      std::uint16_t* y16, std::int64_t T, bool silu) {
    if (!detail::gdn_norm_supported<HV>(q)) return false;
    if (T <= 0) return true;
    constexpr int S = detail::kGdnS;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(4), cgh);
        cgh.parallel_for<detail::ArchiGdnNormName<HV>>(
            sycl::nd_range<2>(sycl::range<2>((std::size_t) T, (std::size_t) HV * S), sycl::range<2>(1, S)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                const std::size_t t = it.get_global_id(0);
                const std::size_t col = it.get_global_id(1);   // h * S + j
                const int j = (int) (col % S);
                const std::size_t at = t * ((std::size_t) HV * S) + col;
                sycl::sub_group sg = it.get_sub_group();
                const int w = j >> 5;
                const float oc = y[at];
                const float zz = z[at];
                const float m = detail::sum32(sg, oc * oc);
                if (sg.get_local_id()[0] == 0) slm[w] = m;
                sycl::group_barrier(it.get_group());
                const float m0 = slm[0];
                const float m1 = slm[1];
                const float m2 = slm[2];
                const float m3 = slm[3];
                const float ss = m0 + m1 + m2 + m3;
                y16[at] = detail::f16_bits_rne(oc * sycl::rsqrt(ss / (float) S + eps) * gamma[j] *
                                               detail::gate_of(zz, silu));
            });
    });
    return true;
}

// M2-1: recurrence and output norm in one launch (no y buffer): one work-group of 128 per value head.  state is
// bit-identical to gdn_rec_own's; y16 differs from gdn_out_norm_own's only through the order of the sum of squares.
template <int HK, int HV>
bool gdn_rec_norm_fused_own(sycl::queue& q, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, std::uint16_t* y16, std::int64_t T,
                            bool silu) {
    if (!detail::gdn_fused_supported<HK, HV>(q)) return false;
    if (T <= 0) return true;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(16), cgh);
        cgh.parallel_for<detail::ArchiGdnFusedName<HK, HV>>(
            sycl::nd_range<1>(sycl::range<1>((std::size_t) HV * 128), sycl::range<1>(128)),
            detail::ArchiGdnFusedKernel<HK, HV>{h, gate, beta, z, gamma, eps, silu, state, y16, T, slm});
    });
    return true;
}

// M2-1: the state update alone (kva_state_only, no y16): same state bits as gdn_rec_own.
template <int HK, int HV>
bool gdn_rec_state_only_own(sycl::queue& q, float* state, const float* h, const float* gate, const float* beta,
                            std::int64_t T) {
    if (!detail::gdn_state_only_supported<HK, HV>(q)) return false;
    if (T <= 0) return true;
    q.parallel_for<detail::ArchiGdnStateOnlyName<HK, HV>>(
        sycl::nd_range<1>(sycl::range<1>((std::size_t) HV * detail::kGdnS), sycl::range<1>(detail::kGdnSg)),
        detail::ArchiGdnStateOnlyKernel<HK, HV>{h, gate, beta, state, T});
    return true;
}

}  // namespace archi_own
