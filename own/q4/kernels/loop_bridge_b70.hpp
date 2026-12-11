// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// own/q4/kernels/loop_bridge_b70.hpp - Wave 5b P1: the Adaptive Looped bridge kernels for the Arc Pro B70 / Xe2 (SYCL 2020).
// Header only.  Spec v2.1 (docs/research/02_ArcHitecture_Qwen4_Looped_Antigravity_Spec.md) sections 3.2 - 3.7 and 4.3:
//   entry          PreFoldedFourStreamEntry      (L12 entry of every extra pass)
//   mixer          PreFoldedGroupedCrossPassMixer (before L15 / L19 / L23 / L27 of every extra pass)
//   hc_syndrome    zero-parameter 4-stream syndrome of the L27 exit
//   select_rows    adaptive blend of the Core exits (out_adapt)
//   cd_hidden      LoopCD-Hidden at the Core exit
//   gdn anchor     MTP verify-window conv + recurrence of an extra pass on the pass-0 anchor state (state_in stays untouched)
// Two shapes of the entry / mixer: FUSED (norm | low-rank mid | one epilogue kernel that also does delta = mid @ B, the RMS
// matches and the gated blend, delta never leaves the registers) and UNFUSED (one simple kernel per operation, the reference;
// ARCHITEC_DISABLE_LOOP_FUSION=1).  Every matrix is BF16 as stored, accumulation FP32.
// Compile discipline: no floating-point contraction pragma anywhere, no event dependency calls (in-order queues only), and this header
// never includes own/kernels/decode_gdn_b70.hpp (its contraction pragma would change the SPIR-V ContractionOff count).
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace own::loop_bridge_b70 {

constexpr int kHc = 4;
constexpr int kHidden = 2048;
constexpr int kStream = kHc * kHidden;   // 8192 floats a token
constexpr int kWg = 128;                 // work-group of the row kernels (8 sub-groups of 16)
constexpr int kPerThread = kHidden / kWg;   // 16 elements a thread in a 2048-wide stream row
constexpr float kRmsEps = 1e-6f;
constexpr float kSynEps = 1e-8f;

// GDN geometry (the Qwen4 head width and the verify window's largest token count)
constexpr int kS = 128;
constexpr int kMaxT = 8;
constexpr int kGsCols = 16;
constexpr int kRg = 4;
constexpr int kRpg = kS / kRg;           // 32 state rows a work-item holds
constexpr int kStepWg = kGsCols * kRg;   // 64

namespace detail {

inline float bf16_lo(uint32_t u) { return sycl::bit_cast<float>(u << 16); }
inline float bf16_hi(uint32_t u) { return sycl::bit_cast<float>(u & 0xffff0000u); }
inline float bf16_at(const uint16_t* p, size_t i) { return sycl::bit_cast<float>((uint32_t) p[i] << 16); }

inline float sg_sum32(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}

constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(const float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }
inline int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = sycl::round(xi / d);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}
/// One q8_1 block (36 bytes: half2 {d, sum}, 32 int8) of 32 values, one per lane of a 32-lane sub-group.
inline void q8_1_store32(const sycl::sub_group& sg, const float xi, uint8_t* block, const int lane) {
    float amax = sycl::fabs(xi), sum = xi;
    for (int o = 16; o > 0; o >>= 1) {
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
        sum += sycl::permute_group_by_xor(sg, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    block[4 + lane] = (uint8_t) q8_1_quant(xi, d, amax);
    if (lane == 0) *reinterpret_cast<sycl::half2*>(block) = sycl::half2(sycl::half(d), sycl::half(q8_1_finite(sum)));
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// building blocks
// ---------------------------------------------------------------------------------------------------------------------

/// out[t][a][i] = x * rsqrt(mean_i(x^2) + eps) * w[a][i]   (GroupedOnePlusRMSNorm, w = 1 + weight, [8192]).
inline sycl::event grouped_norm(sycl::queue& q, const float* x, const float* w, float* out, int T) {
    return q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>((size_t) T * kHc * kWg, (size_t) kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int row = (int) it.get_group(0), a = row % kHc, lid = (int) it.get_local_id(0);
            const float* s = x + (size_t) row * kHidden;
            float v[kPerThread];
            float ss = 0.0f;
#pragma unroll
            for (int m = 0; m < kPerThread; ++m) { v[m] = s[lid + kWg * m]; ss = sycl::fma(v[m], v[m], ss); }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float inv = sycl::rsqrt(ss / (float) kHidden + kRmsEps);
            float* o = out + (size_t) row * kHidden;
#pragma unroll
            for (int m = 0; m < kPerThread; ++m) o[lid + kWg * m] = v[m] * inv * w[a * kHidden + lid + kWg * m];
        });
    });
}

/// mid[t][r] = sum_k x[t][k] * A[r][k], x = [xa[t] (Ka) | xb[t] (Ka)] when xb != nullptr (K = 2 Ka) else xa[t] (K = Ka).
/// A is BF16 [rank][K].  One 16-lane sub-group a (t, r); 4 sub-groups a work-group.
inline sycl::event lowrank_mid(sycl::queue& q, const float* xa, const float* xb, int Ka, const uint16_t* A, float* mid, int rank, int T) {
    const int K = xb != nullptr ? 2 * Ka : Ka;
    const size_t n_out = (size_t) T * rank;
    const size_t n_wg = (n_out + 3) / 4;
    return q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>(n_wg * 64, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const size_t o = it.get_group(0) * 4 + sg.get_group_linear_id();
            if (o >= n_out) return;
            const int t = (int) (o / (size_t) rank), r = (int) (o % (size_t) rank);
            const int lane = (int) sg.get_local_linear_id();
            const uint32_t* arow = reinterpret_cast<const uint32_t*>(A + (size_t) r * K);
            float acc = 0.0f;
            for (int k2 = lane; k2 < K / 2; k2 += 16) {
                const int k = 2 * k2;
                const float* src = (xb != nullptr && k >= Ka) ? xb + (size_t) t * Ka + (k - Ka) : xa + (size_t) t * Ka + k;
                const uint32_t u = arow[k2];
                acc = sycl::fma(detail::bf16_lo(u), src[0], acc);
                acc = sycl::fma(detail::bf16_hi(u), src[1], acc);
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) mid[o] = acc;
        });
    });
}

/// delta[t][j] = sum_r mid[t][r] * B[j][r], B BF16 [8192][rank].  One sub-group a (t, j).
inline sycl::event lowrank_delta(sycl::queue& q, const float* mid, const uint16_t* B, float* delta, int rank, int T) {
    const size_t n_out = (size_t) T * kStream;
    return q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>((n_out / 4) * 64, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const size_t o = it.get_group(0) * 4 + sg.get_group_linear_id();
            const int t = (int) (o / (size_t) kStream), j = (int) (o % (size_t) kStream);
            const int lane = (int) sg.get_local_linear_id();
            const uint16_t* brow = B + (size_t) j * rank;
            const float* m = mid + (size_t) t * rank;
            float acc = 0.0f;
            for (int r = lane; r < rank; r += 16) acc = sycl::fma(m[r], detail::bf16_at(brow, (size_t) r), acc);
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) delta[o] = acc;
        });
    });
}

/// out = src * (rms(ref) / rms(src)) per 2048-wide row (T * 4 rows); in place (out == src) is allowed.
inline sycl::event rms_match_rows(sycl::queue& q, const float* src, const float* ref, float* out, int T) {
    return q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>((size_t) T * kHc * kWg, (size_t) kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int row = (int) it.get_group(0), lid = (int) it.get_local_id(0);
            const float* s = src + (size_t) row * kHidden;
            const float* r = ref + (size_t) row * kHidden;
            float v[kPerThread];
            float ss = 0.0f, rr = 0.0f;
#pragma unroll
            for (int m = 0; m < kPerThread; ++m) {
                v[m] = s[lid + kWg * m];
                const float rv = r[lid + kWg * m];
                ss = sycl::fma(v[m], v[m], ss);
                rr = sycl::fma(rv, rv, rr);
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            rr = sycl::reduce_over_group(it.get_group(), rr, sycl::plus<float>());
            const float scale = sycl::sqrt(rr / (float) kHidden + kRmsEps) / sycl::sqrt(ss / (float) kHidden + kRmsEps);
            float* o = out + (size_t) row * kHidden;
#pragma unroll
            for (int m = 0; m < kPerThread; ++m) o[lid + kWg * m] = v[m] * scale;
        });
    });
}

/// out = ns * sqrt(mean(anchor^2) + eps) per 2048-wide row (s_hat_mode = "mul_ref_rms"); in place on ns is allowed.
inline sycl::event mul_ref_rms_rows(sycl::queue& q, const float* ns, const float* anchor, float* out, int T) {
    return q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>((size_t) T * kHc * kWg, (size_t) kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int row = (int) it.get_group(0), lid = (int) it.get_local_id(0);
            float rr = 0.0f;
#pragma unroll
            for (int m = 0; m < kPerThread; ++m) {
                const float rv = anchor[(size_t) row * kHidden + lid + kWg * m];
                rr = sycl::fma(rv, rv, rr);
            }
            rr = sycl::reduce_over_group(it.get_group(), rr, sycl::plus<float>());
            const float rms = sycl::sqrt(rr / (float) kHidden + kRmsEps);
#pragma unroll
            for (int m = 0; m < kPerThread; ++m) {
                const size_t i = (size_t) row * kHidden + lid + kWg * m;
                out[i] = ns[i] * rms;
            }
        });
    });
}

/// Unfused blend of the entry: out = anchor + gs * (s_hat - anchor) + gm * delta_eff.
inline sycl::event blend_entry(sycl::queue& q, const float* anchor, const float* s_hat, const float* delta, const float* gs,
                               const float* gm, float* out, int T) {
    const size_t n = (size_t) T * kStream;
    return q.parallel_for(sycl::nd_range<1>((n + 255) / 256 * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const size_t j = i % (size_t) kStream;
        out[i] = anchor[i] + gs[j] * (s_hat[i] - anchor[i]) + gm[j] * delta[i];
    });
}

/// Unfused blend of the mixer: out = x + dk * x + g * delta_eff.
inline sycl::event blend_mixer(sycl::queue& q, const float* x, const float* delta, const float* g, const float* dk, float* out, int T) {
    const size_t n = (size_t) T * kStream;
    return q.parallel_for(sycl::nd_range<1>((n + 255) / 256 * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const size_t j = i % (size_t) kStream;
        out[i] = x[i] + dk[j] * x[i] + g[j] * delta[i];
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// fused epilogues: delta = mid @ B (kept in registers) + the RMS matches + the blend, a work-group a (token, stream) row
// ---------------------------------------------------------------------------------------------------------------------

inline sycl::event entry_epilogue_fused(sycl::queue& q, const float* mid, const uint16_t* B, int rank, const float* ns, const float* anchor,
                                        const float* gs, const float* gm, float* out, int T, bool delta_rms_match, bool mul_ref_rms) {
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> smid(sycl::range<1>((size_t) rank), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) T * kHc * kWg, (size_t) kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int row = (int) it.get_group(0), t = row / kHc, a = row % kHc, lid = (int) it.get_local_id(0);
            for (int r = lid; r < rank; r += kWg) smid[r] = mid[(size_t) t * rank + r];
            sycl::group_barrier(it.get_group());
            const size_t base = (size_t) row * kHidden;
            float dv[kPerThread];
            float ssd = 0.0f, ssn = 0.0f, ssa = 0.0f;
            for (int m = 0; m < kPerThread; ++m) {
                const int i = lid + kWg * m;
                const uint16_t* brow = B + (size_t) (a * kHidden + i) * rank;
                float acc = 0.0f;
                for (int r = 0; r < rank; ++r) acc = sycl::fma(smid[r], detail::bf16_at(brow, (size_t) r), acc);
                dv[m] = acc;
                const float n = ns[base + i], an = anchor[base + i];
                ssd = sycl::fma(acc, acc, ssd);
                ssn = sycl::fma(n, n, ssn);
                ssa = sycl::fma(an, an, ssa);
            }
            ssd = sycl::reduce_over_group(it.get_group(), ssd, sycl::plus<float>());
            ssn = sycl::reduce_over_group(it.get_group(), ssn, sycl::plus<float>());
            ssa = sycl::reduce_over_group(it.get_group(), ssa, sycl::plus<float>());
            const float ref_rms = sycl::sqrt(ssa / (float) kHidden + kRmsEps);
            const float s_scale = mul_ref_rms ? ref_rms : ref_rms / sycl::sqrt(ssn / (float) kHidden + kRmsEps);
            const float d_scale = delta_rms_match ? ref_rms / sycl::sqrt(ssd / (float) kHidden + kRmsEps) : 1.0f;
            for (int m = 0; m < kPerThread; ++m) {
                const int i = lid + kWg * m, j = a * kHidden + i;
                const float an = anchor[base + i];
                const float s_hat = ns[base + i] * s_scale;
                out[base + i] = an + gs[j] * (s_hat - an) + gm[j] * (dv[m] * d_scale);
            }
        });
    });
}

inline sycl::event mixer_epilogue_fused(sycl::queue& q, const float* mid, const uint16_t* B, int rank, const float* x, const float* g,
                                        const float* dk, float* out, int T, bool delta_rms_match) {
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> smid(sycl::range<1>((size_t) rank), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) T * kHc * kWg, (size_t) kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int row = (int) it.get_group(0), t = row / kHc, a = row % kHc, lid = (int) it.get_local_id(0);
            for (int r = lid; r < rank; r += kWg) smid[r] = mid[(size_t) t * rank + r];
            sycl::group_barrier(it.get_group());
            const size_t base = (size_t) row * kHidden;
            float dv[kPerThread];
            float ssd = 0.0f, ssx = 0.0f;
            for (int m = 0; m < kPerThread; ++m) {
                const int i = lid + kWg * m;
                const uint16_t* brow = B + (size_t) (a * kHidden + i) * rank;
                float acc = 0.0f;
                for (int r = 0; r < rank; ++r) acc = sycl::fma(smid[r], detail::bf16_at(brow, (size_t) r), acc);
                dv[m] = acc;
                const float xv = x[base + i];
                ssd = sycl::fma(acc, acc, ssd);
                ssx = sycl::fma(xv, xv, ssx);
            }
            ssd = sycl::reduce_over_group(it.get_group(), ssd, sycl::plus<float>());
            ssx = sycl::reduce_over_group(it.get_group(), ssx, sycl::plus<float>());
            const float d_scale = delta_rms_match ? sycl::sqrt(ssx / (float) kHidden + kRmsEps) / sycl::sqrt(ssd / (float) kHidden + kRmsEps) : 1.0f;
            for (int m = 0; m < kPerThread; ++m) {
                const int i = lid + kWg * m, j = a * kHidden + i;
                const float xv = x[base + i];
                out[base + i] = xv + dk[j] * xv + g[j] * (dv[m] * d_scale);
            }
        });
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// entry / mixer orchestration (scratch: ns, na [T][8192], mid [T][rank], delta [T][8192]; out must not alias the inputs)
// ---------------------------------------------------------------------------------------------------------------------

inline void entry(sycl::queue& q, bool fused, const float* anchor, const float* s_prev, const float* norm_s, const float* norm_a,
                  const uint16_t* A, const uint16_t* B, int rank, const float* gs, const float* gm, bool delta_rms_match,
                  bool mul_ref_rms, float* ns, float* na, float* mid, float* delta, float* out, int T) {
    grouped_norm(q, s_prev, norm_s, ns, T);
    grouped_norm(q, anchor, norm_a, na, T);
    lowrank_mid(q, ns, na, kStream, A, mid, rank, T);
    if (fused) {
        entry_epilogue_fused(q, mid, B, rank, ns, anchor, gs, gm, out, T, delta_rms_match, mul_ref_rms);
        return;
    }
    lowrank_delta(q, mid, B, delta, rank, T);
    if (delta_rms_match) rms_match_rows(q, delta, anchor, delta, T);
    if (mul_ref_rms) mul_ref_rms_rows(q, ns, anchor, ns, T);   // ns now holds s_hat
    else rms_match_rows(q, ns, anchor, ns, T);
    blend_entry(q, anchor, ns, delta, gs, gm, out, T);
}

inline void mixer(sycl::queue& q, bool fused, const float* x, const float* m_prev, const float* norm, const uint16_t* A, const uint16_t* B,
                  int rank, const float* g, const float* dk, bool delta_rms_match, float* u, float* mid, float* delta, float* out, int T) {
    grouped_norm(q, m_prev, norm, u, T);
    lowrank_mid(q, u, nullptr, kStream, A, mid, rank, T);
    if (fused) {
        mixer_epilogue_fused(q, mid, B, rank, x, g, dk, out, T, delta_rms_match);
        return;
    }
    lowrank_delta(q, mid, B, delta, rank, T);
    if (delta_rms_match) rms_match_rows(q, delta, x, delta, T);
    blend_mixer(q, x, delta, g, dk, out, T);
}

// ---------------------------------------------------------------------------------------------------------------------
// syndrome / adaptive select / LoopCD-Hidden
// ---------------------------------------------------------------------------------------------------------------------

/// out_syn[t] = 4 - 0.25 |sum_a s[t][a] / (|s[t][a]| + 1e-8)|^2.  A work-group a token.
inline sycl::event hc_syndrome_l27(sycl::queue& q, const float* s_l27, float* out_syn, int T) {
    return q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>((size_t) T * kWg, (size_t) kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int t = (int) it.get_group(0), lid = (int) it.get_local_id(0);
            const float* s = s_l27 + (size_t) t * kStream;
            float ss[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int a = 0; a < kHc; ++a) {
#pragma unroll
                for (int m = 0; m < kPerThread; ++m) {
                    const float v = s[a * kHidden + lid + kWg * m];
                    ss[a] = sycl::fma(v, v, ss[a]);
                }
            }
            float inv[kHc];
            for (int a = 0; a < kHc; ++a) {
                const float tot = sycl::reduce_over_group(it.get_group(), ss[a], sycl::plus<float>());
                inv[a] = 1.0f / (sycl::sqrt(tot) + kSynEps);
            }
            float dot = 0.0f;
#pragma unroll
            for (int m = 0; m < kPerThread; ++m) {
                float u = 0.0f;
                for (int a = 0; a < kHc; ++a) u += s[a * kHidden + lid + kWg * m] * inv[a];
                dot = sycl::fma(u, u, dot);
            }
            dot = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
            if (lid == 0) out_syn[t] = 4.0f - 0.25f * dot;
        });
    });
}

/// pass_stage 1: rows with !(syn1 <= tau1) && (syn2 <= tau2) take cand; pass_stage 2: !(syn1 <= tau1) && !(syn2 <= tau2).
inline sycl::event select_adapt_rows(sycl::queue& q, float* out_adapt, const float* cand, const float* syn1, const float* syn2, float tau1,
                                     float tau2, int pass_stage, int T) {
    const size_t n = (size_t) T * kStream;
    return q.parallel_for(sycl::nd_range<1>((n + 255) / 256 * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const size_t t = i / (size_t) kStream;
        const bool done1 = syn1[t] <= tau1;
        const bool done2 = !done1 && (syn2[t] <= tau2);
        const bool take = pass_stage == 1 ? done2 : (!done1 && !done2);
        if (take) out_adapt[i] = cand[i];
    });
}

/// In place: ext = mf + omega (mf - rf); rms_match: rescaled to mf's RMS per 2048-wide stream or per 8192-wide token row.
inline sycl::event cd_hidden(sycl::queue& q, float* coda_in, const float* ref_s, float omega, bool rms_match, bool per_stream, int T) {
    constexpr int kCdWg = 256;
    const int group_n = per_stream ? kHidden : kStream;
    const int groups_per_tok = kStream / group_n;
    const int per = group_n / kCdWg;   // 8 or 32
    return q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>((size_t) T * groups_per_tok * kCdWg, (size_t) kCdWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t grp = it.get_group(0), lid = it.get_local_id(0);
            float* mfp = coda_in + grp * (size_t) group_n;
            const float* rfp = ref_s + grp * (size_t) group_n;
            float ext[kStream / kCdWg];
            float ssm = 0.0f, sse = 0.0f;
            for (int m = 0; m < per; ++m) {
                const float mf = mfp[lid + (size_t) kCdWg * m];
                const float e = mf + omega * (mf - rfp[lid + (size_t) kCdWg * m]);
                ext[m] = e;
                ssm = sycl::fma(mf, mf, ssm);
                sse = sycl::fma(e, e, sse);
            }
            float scale = 1.0f;
            if (rms_match) {
                ssm = sycl::reduce_over_group(it.get_group(), ssm, sycl::plus<float>());
                sse = sycl::reduce_over_group(it.get_group(), sse, sycl::plus<float>());
                scale = sycl::sqrt(ssm / (float) group_n + kRmsEps) / sycl::sqrt(sse / (float) group_n + kRmsEps);
            }
            for (int m = 0; m < per; ++m) mfp[lid + (size_t) kCdWg * m] = ext[m] * scale;
        });
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// MTP verify-window anchor GDN (Spec 4.3).  Conv history / state are the pass-0 anchor state BEFORE token 0 and are only read.
// ---------------------------------------------------------------------------------------------------------------------

/// h[t][c]: SiLU of the 4-tap window [h0, h1, h2 | qkv_anchor[0..t-1], then qkv_pass[t] as the last tap], and for the q / k heads
/// (the first qk_heads groups of 128 channels) the L2 norm of the head.  history [C][3], conv_w [C][4], rows [n_tok][C].
inline sycl::event gdn_conv_l2_anchor(sycl::queue& q, const float* history, const float* qkv_anchor, const float* qkv_pass, const float* conv_w,
                                      float* h, int C, int qk_heads, float eps, int n_tok) {
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(kS / 32), hd);
        hd.parallel_for(sycl::nd_range<2>({(size_t) n_tok, (size_t) C}, {1, (size_t) kS}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_group(0);
            const int c = (int) it.get_global_id(1), lid = (int) it.get_local_id(1), grp = (int) it.get_group(1);
            float win[3];
            for (int j = 0; j < 3; ++j) {
                const int src = t + j;   // index into [hist(3) | anchor tokens]
                win[j] = src < 3 ? history[c * 3 + src] : qkv_anchor[(size_t) (src - 3) * C + c];
            }
            const float x = qkv_pass[(size_t) t * C + c];
            const float sum = win[0] * conv_w[c * 4] + win[1] * conv_w[c * 4 + 1] + win[2] * conv_w[c * 4 + 2] + x * conv_w[c * 4 + 3];
            float y = sum / (1.0f + sycl::exp(-sum));
            if (grp < qk_heads) {
                const float sq = detail::sg_sum32(sg, y * y);
                if ((lid & 31) == 0) part[lid >> 5] = sq;
                sycl::group_barrier(it.get_group());
                const float ss = part[0] + part[1] + part[2] + part[3];
                y *= sycl::rsqrt(ss + eps);
            }
            h[(size_t) t * C + c] = y;
        });
    });
}

/// Raw recurrence output of the anchor window (y_raw [n_tok][h_v * 128]); state_in is read only, never written.
/// Per token t: (1) o = one delta-rule step of the pass inputs on the register state s (= the pass-0 anchor state before token t),
/// without keeping that update; (2) when t + 1 < n_tok, s advances with the anchor inputs.  Layout of state: [128 rows][h_v][128 cols].
inline sycl::event gdn_step_anchor(sycl::queue& q, const float* state_in, const float* h_anchor, const float* gate_anchor, const float* beta_anchor,
                                   const float* h_pass, const float* gate_pass, const float* beta_pass, float* y_raw, int C, int h_k, int h_v, int n_tok) {
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red_kv(sycl::range<1>((size_t) 2 * kRg * kGsCols), hd), red_o(sycl::range<1>((size_t) kRg * kGsCols), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) h_v * (kS / kGsCols) * kStepWg, (size_t) kStepWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int grp = (int) it.get_group(0), head = grp / (kS / kGsCols), c0 = (grp % (kS / kGsCols)) * kGsCols;
            const int tid = (int) it.get_local_id(0), lc = tid % kGsCols, rg = tid / kGsCols, col = c0 + lc;
            const int qh = head % h_k;
            const int qk = kS * h_k;
            const int value_dim = kS * h_v;
            const size_t row_stride = (size_t) h_v * kS;
            const float* base = state_in + ((size_t) (rg * kRpg) * h_v + head) * kS + col;
            float s[kRpg];
#pragma unroll
            for (int r = 0; r < kRpg; ++r) s[r] = base[r * row_stride];
            for (int t = 0; t < n_tok; ++t) {
                const bool adv = t + 1 < n_tok;
                const float* hp = h_pass + (size_t) t * C;
                const float* kp = hp + qk + qh * kS + rg * kRpg;   // the same address in all 16 lanes
                const float* qp = hp + qh * kS + rg * kRpg;
                const float gp = sycl::exp(gate_pass[(size_t) t * h_v + head]);
                float kv_p = 0.0f;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) kv_p = sycl::fma(s[r], kp[r], kv_p);
                red_kv[rg * kGsCols + lc] = kv_p;
                const float* ha = h_anchor + (size_t) t * C;
                const float* ka = ha + qk + qh * kS + rg * kRpg;
                float ga = 0.0f;
                if (adv) {
                    ga = sycl::exp(gate_anchor[(size_t) t * h_v + head]);
                    float kv_a = 0.0f;
#pragma unroll
                    for (int r = 0; r < kRpg; ++r) kv_a = sycl::fma(s[r], ka[r], kv_a);
                    red_kv[kRg * kGsCols + rg * kGsCols + lc] = kv_a;
                }
                sycl::group_barrier(it.get_group());
                const float kvc_p = red_kv[lc] + red_kv[kGsCols + lc] + red_kv[2 * kGsCols + lc] + red_kv[3 * kGsCols + lc];
                const float delta_p = (hp[2 * qk + head * kS + col] - gp * kvc_p) * beta_pass[(size_t) t * h_v + head];
                float o = 0.0f;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) {
                    const float sn = sycl::fma(gp, s[r], kp[r] * delta_p);   // the pass update is only used for o, never kept
                    o = sycl::fma(sn, qp[r], o);
                }
                if (adv) {
                    const int b = kRg * kGsCols;
                    const float kvc_a = red_kv[b + lc] + red_kv[b + kGsCols + lc] + red_kv[b + 2 * kGsCols + lc] + red_kv[b + 3 * kGsCols + lc];
                    const float delta_a = (ha[2 * qk + head * kS + col] - ga * kvc_a) * beta_anchor[(size_t) t * h_v + head];
#pragma unroll
                    for (int r = 0; r < kRpg; ++r) s[r] = sycl::fma(ga, s[r], ka[r] * delta_a);
                }
                red_o[rg * kGsCols + lc] = o;
                sycl::group_barrier(it.get_group());
                if (rg == 0)
                    y_raw[(size_t) t * value_dim + (size_t) (head * kS + col)] =
                        (red_o[lc] + red_o[kGsCols + lc] + red_o[2 * kGsCols + lc] + red_o[3 * kGsCols + lc]) * sycl::rsqrt((float) kS);
            }
        });
    });
}

/// y = oc * rsqrt(mean(oc^2) + eps) * gamma * gate(z), a head and a token a work-group; Q8: also the q8_1 image of y
/// ((t * value_dim + head * 128 + col) / 32 blocks of 36 bytes).  silu: gate = z * sigmoid(z), else sigmoid(z).
template <bool Q8>
sycl::event gdn_out_norm(sycl::queue& q, float* y, const float* z, const float* gamma, float eps, int h_v, int n_tok, uint8_t* y_q8_1, bool silu) {
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> wsum(sycl::range<1>(kS / 32), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) h_v * n_tok * kS, kS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int grp = (int) it.get_group(0), head = grp % h_v, t = grp / h_v;
            const int col = (int) it.get_local_id(0);
            const int value_dim = kS * h_v;
            const size_t at = (size_t) t * value_dim + (size_t) (head * kS + col);
            const float oc = y[at];
            const float sq_part = detail::sg_sum32(sg, oc * oc);
            if ((col & 31) == 0) wsum[col >> 5] = sq_part;
            sycl::group_barrier(it.get_group());
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = sycl::rsqrt(ss / (float) kS + eps);
            const float zz = z[at];
            const float gz = 1.0f / (1.0f + sycl::exp(-zz));
            const float out = oc * scale * gamma[col] * (silu ? zz * gz : gz);
            y[at] = out;
            if constexpr (Q8) detail::q8_1_store32(sg, out, y_q8_1 + at / 32 * 36, col & 31);
        });
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// QSA indexer snapshot / restore (Spec 4.3, W > 1 verify window).  Both kernels read the window's first position from device
// memory (*step_pos), so a graph recorded once is valid for every position, block boundaries (pos % 4 == 3) included.
// Snap = live -> snap, restore = snap -> live.  Touched: idx_tail [(block-1) * dim], idx_block_pos [1] and n_blocks pooled rows
// (+ their BF16 mirror when both bf16 pointers are non-null) from row b0 = pos / block, the rows b0 + bi < max_rows only.
// No contraction pragma, no event dependency: plain element copies.
// ---------------------------------------------------------------------------------------------------------------------

template <bool Snap>
inline sycl::event qsa_idx_move(sycl::queue& q, float* live_tail, int32_t* live_bpos, float* live_pooled, uint16_t* live_bf16,
                                const int32_t* step_pos, int n_blocks, int dim, int block, int max_rows, float* snap_tail,
                                int32_t* snap_bpos, float* snap_pooled, uint16_t* snap_bf16) {
    const int tail_n = (block - 1) * dim, pool_n = n_blocks * dim;
    const size_t n = (size_t) (tail_n > pool_n ? tail_n : pool_n);
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int i = (int) id[0];
        const int pos = *step_pos;
        if (pos < 0) return;
        const int b0 = pos / block;
        if (i < tail_n) {
            if constexpr (Snap) snap_tail[i] = live_tail[i];
            else live_tail[i] = snap_tail[i];
        }
        if (i == 0) {
            if constexpr (Snap) snap_bpos[0] = live_bpos[0];
            else live_bpos[0] = snap_bpos[0];
        }
        if (i < pool_n) {
            const int bi = i / dim, d = i % dim, row = b0 + bi;
            if (row < max_rows) {
                const size_t li = (size_t) row * dim + d, si = (size_t) bi * dim + d;
                if constexpr (Snap) snap_pooled[si] = live_pooled[li];
                else live_pooled[li] = snap_pooled[si];
                if (live_bf16 != nullptr && snap_bf16 != nullptr) {
                    if constexpr (Snap) snap_bf16[si] = live_bf16[li];
                    else live_bf16[li] = snap_bf16[si];
                }
            }
        }
    });
}

inline sycl::event gdn_step_norm_anchor(sycl::queue& q, bool silu, const float* state_in, const float* h_anchor, const float* gate_anchor,
                                        const float* beta_anchor, const float* h_pass, const float* gate_pass, const float* beta_pass,
                                        const float* z_pass, const float* gamma, float eps, float* y, int h_k, int h_v, int C, int n_tok,
                                        uint8_t* y_q8_1) {
    gdn_step_anchor(q, state_in, h_anchor, gate_anchor, beta_anchor, h_pass, gate_pass, beta_pass, y, C, h_k, h_v, n_tok);
    if (y_q8_1 != nullptr) return gdn_out_norm<true>(q, y, z_pass, gamma, eps, h_v, n_tok, y_q8_1, silu);
    return gdn_out_norm<false>(q, y, z_pass, gamma, eps, h_v, n_tok, nullptr, silu);
}

}  // namespace own::loop_bridge_b70
