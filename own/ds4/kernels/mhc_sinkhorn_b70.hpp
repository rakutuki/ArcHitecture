// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/mhc_sinkhorn_b70.hpp - Xe2 SYCL Single-Pass mHC (4-stream Hyper-Connections) with
// 20-iteration Sinkhorn-Knopp doubly-stochastic normalization, 1-sublayer lagged pre_mix, and hc_post
// (dim=0 in-stream contraction: H_new[i] = post[i]*sub + sum_j comb[j][i]*H_old[j]).
//
// Strict SPIR-V ContractionOff==0 discipline:
//   * NEVER use `#pragma clang fp contract(off)`.
//   * Use `#pragma clang fp reciprocal(off)` ONLY where exact division (RMSNorm eps=1e-20 / Sinkhorn) is needed.
//   * In-order SYCL queue only (`h.depends_on` never used).
#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>

namespace archi_own::ds4_sycl {

namespace detail_mhc {

inline float sigmoid_dev(float x) noexcept {
    if (x >= 0.0f) {
        const float z = sycl::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = sycl::exp(x);
    return z / (1.0f + z);
}

struct MhcCollapseKernel {
    const float* H;         // [T, HC, D]
    const float* pre_prev;  // [T, HC]
    float* out;             // [T, D]
    uint32_t T;
    uint32_t HC;
    uint32_t D;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t idx = (uint32_t) it.get_global_id(0);
        const uint32_t total = T * D;
        if (idx >= total) return;
        const uint32_t t = idx / D;
        const uint32_t d = idx % D;
        const float* pt = pre_prev + (size_t) t * HC;
        const float* ht = H + (size_t) t * HC * D + d;
        float acc = 0.0f;
        for (uint32_t c = 0; c < HC; ++c) {
            acc += pt[c] * ht[(size_t) c * D];
        }
        out[idx] = acc;
    }
};

/// Computes unweighted RMSNorm over 20,480d (eps=1e-20f), projects against hc_*_fn [24, 20480], and runs
/// 20-iteration Sinkhorn-Knopp in pure FP32. One work-group (256 threads = 16 SIMD16 subgroups) per token.
struct MhcComputeMixKernel {
    const float* H;         // [T, D_hc]
    const float* fn_w;      // [24, D_hc]
    const float* base24;    // [24]
    const float* scale3;    // [3]
    float* out_pre;         // [T, 4]
    float* out_post;        // [T, 4]
    float* out_comb;        // [T, 16]  (row-major comb[in_stream=j][out_stream=i])
    uint32_t T;
    uint32_t D_hc;
    float rms_eps;
    float hc_eps;
    uint32_t sinkhorn_iters;
    sycl::local_accessor<float, 1> smem;  // [256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        const float* hx = H + (size_t) t * D_hc;

        // Step 1: exact sum of squares over D_hc (20,480)
        float ss = 0.0f;
        for (uint32_t i = lid; i < D_hc; i += lsz) {
            const float v = hx[i];
            ss += v * v;
        }
        auto sg = it.get_sub_group();
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = ss;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            const uint32_t nsg = lsz / 16u;
            for (uint32_t s = 0; s < nsg; ++s) tot += smem[s];
            smem[0] = 1.0f / sycl::sqrt(tot / (float) D_hc + rms_eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv_rms = smem[0];

        // Step 2: 24-row dot product (16 threads per row for 24 rows -> loop 24 rows across 16 subgroups)
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;
        for (uint32_t r = sg_id; r < 24u; r += nsg) {
            const float* wr = fn_w + (size_t) r * D_hc;
            float acc = 0.0f;
            for (uint32_t i = lane; i < D_hc; i += 16u) {
                acc += hx[i] * wr[i];
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0u) smem[32u + r] = acc * inv_rms;
        }
        sycl::group_barrier(it.get_group());

        // Step 3: Lane 0 runs exact 4x4 20-iter Sinkhorn-Knopp in registers (zero bank conflicts, < 0.5 us)
        if (lid == 0u) {
            const float s0 = scale3[0], s1 = scale3[1], s2 = scale3[2];
            float* dst_pre = out_pre + (size_t) t * 4u;
            float* dst_post = out_post + (size_t) t * 4u;
            float* dst_comb = out_comb + (size_t) t * 16u;
            for (uint32_t c = 0; c < 4u; ++c) {
                dst_pre[c] = sigmoid_dev(smem[32u + c] * s0 + base24[c]) + hc_eps;
                dst_post[c] = 2.0f * sigmoid_dev(smem[32u + 4u + c] * s1 + base24[4u + c]);
            }
            float C[4][4];
            for (uint32_t i = 0; i < 4u; ++i) {
                float mx = -1e30f;
                float raw[4];
                for (uint32_t j = 0; j < 4u; ++j) {
                    const float v = smem[32u + 8u + i * 4u + j] * s2 + base24[8u + i * 4u + j];
                    raw[j] = v;
                    if (v > mx) mx = v;
                }
                float rs = 0.0f;
                for (uint32_t j = 0; j < 4u; ++j) {
                    C[i][j] = sycl::exp(raw[j] - mx);
                    rs += C[i][j];
                }
                const float inv_rs = 1.0f / rs;
                for (uint32_t j = 0; j < 4u; ++j) C[i][j] = C[i][j] * inv_rs + hc_eps;
            }
            // Column normalize after iter 0 row_softmax
            for (uint32_t j = 0; j < 4u; ++j) {
                float cs = hc_eps;
                for (uint32_t i = 0; i < 4u; ++i) cs += C[i][j];
                const float inv_cs = 1.0f / cs;
                for (uint32_t i = 0; i < 4u; ++i) C[i][j] *= inv_cs;
            }
            for (uint32_t it_s = 1u; it_s < sinkhorn_iters; ++it_s) {
                for (uint32_t i = 0; i < 4u; ++i) {
                    float rs = hc_eps;
                    for (uint32_t j = 0; j < 4u; ++j) rs += C[i][j];
                    const float inv_rs = 1.0f / rs;
                    for (uint32_t j = 0; j < 4u; ++j) C[i][j] *= inv_rs;
                }
                for (uint32_t j = 0; j < 4u; ++j) {
                    float cs = hc_eps;
                    for (uint32_t i = 0; i < 4u; ++i) cs += C[i][j];
                    const float inv_cs = 1.0f / cs;
                    for (uint32_t i = 0; i < 4u; ++i) C[i][j] *= inv_cs;
                }
            }
            for (uint32_t i = 0; i < 4u; ++i) {
                for (uint32_t j = 0; j < 4u; ++j) dst_comb[i * 4u + j] = C[i][j];
            }
        }
    }
};

/// In-place hc_post residual update: H_new[i, d] = post[i] * sub[d] + sum_j comb[j * 4 + i] * H_old[j, d].
struct MhcUpdateResidualKernel {
    float* H;             // [T, 4, D]
    const float* sub;     // [T, D]
    const float* post;    // [T, 4]
    const float* comb;    // [T, 16]
    uint32_t T;
    uint32_t D;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t idx = (uint32_t) it.get_global_id(0);
        if (idx >= T * D) return;
        const uint32_t t = idx / D;
        const uint32_t d = idx % D;
        float* ht = H + (size_t) t * 4u * D + d;
        const float o0 = ht[0u * D];
        const float o1 = ht[1u * D];
        const float o2 = ht[2u * D];
        const float o3 = ht[3u * D];
        const float sd = sub[idx];
        const float* pt = post + (size_t) t * 4u;
        const float* cb = comb + (size_t) t * 16u;
        // Official model.py L967 dim=2 contraction: comb[in=j][out=i] -> cb[j * 4 + i]
        ht[0u * D] = pt[0] * sd + cb[0] * o0 + cb[4] * o1 + cb[8] * o2 + cb[12] * o3;
        ht[1u * D] = pt[1] * sd + cb[1] * o0 + cb[5] * o1 + cb[9] * o2 + cb[13] * o3;
        ht[2u * D] = pt[2] * sd + cb[2] * o0 + cb[6] * o1 + cb[10] * o2 + cb[14] * o3;
        ht[3u * D] = pt[3] * sd + cb[3] * o0 + cb[7] * o1 + cb[11] * o2 + cb[15] * o3;
    }
};

struct RmsNormKernel {
    const float* x;     // [T, D]
    const float* w;     // [D]
    float* y;           // [T, D]
    uint32_t T;
    uint32_t D;
    float eps;
    sycl::local_accessor<float, 1> smem;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        const float* xt = x + (size_t) t * D;
        float* yt = y + (size_t) t * D;

        float ss = 0.0f;
        for (uint32_t i = lid; i < D; i += lsz) {
            const float v = xt[i];
            ss += v * v;
        }
        auto sg = it.get_sub_group();
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = ss;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            const uint32_t nsg = lsz / 16u;
            for (uint32_t s = 0; s < nsg; ++s) tot += smem[s];
            smem[0] = 1.0f / sycl::sqrt(tot / (float) D + eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        for (uint32_t i = lid; i < D; i += lsz) {
            yt[i] = xt[i] * inv * w[i];
        }
    }
};

}  // namespace detail_mhc

inline void launch_mhc_collapse(sycl::queue& q, const float* H, const float* pre_prev, float* out,
                                uint32_t T, uint32_t HC, uint32_t D) {
    const uint32_t total = T * D;
    const size_t wg = 256;
    const size_t gs = ((size_t) total + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mhc::MhcCollapseKernel{H, pre_prev, out, T, HC, D});
    });
}

inline void launch_mhc_compute_mix(sycl::queue& q, const float* H, const float* fn_w, const float* base24,
                                   const float* scale3, float* out_pre, float* out_post, float* out_comb,
                                   uint32_t T, uint32_t D_hc, float rms_eps = 1e-20f, float hc_eps = 1e-6f,
                                   uint32_t sinkhorn_iters = 20u) {
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(64, h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_mhc::MhcComputeMixKernel{H, fn_w, base24, scale3, out_pre, out_post, out_comb,
                                                       T, D_hc, rms_eps, hc_eps, sinkhorn_iters, smem});
    });
}

inline void launch_mhc_update_residual(sycl::queue& q, float* H, const float* sub, const float* post,
                                       const float* comb, uint32_t T, uint32_t D) {
    const uint32_t total = T * D;
    const size_t wg = 256;
    const size_t gs = ((size_t) total + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mhc::MhcUpdateResidualKernel{H, sub, post, comb, T, D});
    });
}

inline void launch_rms_norm_f32(sycl::queue& q, const float* x, const float* w, float* y,
                                uint32_t T, uint32_t D, float eps = 1e-20f) {
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(16, h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_mhc::RmsNormKernel{x, w, y, T, D, eps, smem});
    });
}

namespace detail_mhc {
/// Compute 4-stream mean of `H [T, HC, D]` and write into slot `slot3` of `dst [T, n_slots, D]` (for DSpark L37..39).
struct HcStreamMeanSlotKernel {
    const float* H;
    float* dst;
    uint32_t T;
    uint32_t HC;
    uint32_t D;
    uint32_t n_slots;
    uint32_t slot_idx;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t idx = (uint32_t) it.get_global_id(0);
        if (idx >= T * D) return;
        const uint32_t t = idx / D;
        const uint32_t d = idx % D;
        const float* ht = H + (size_t) t * HC * D + d;
        float acc = 0.0f;
        for (uint32_t c = 0; c < HC; ++c) acc += ht[(size_t) c * D];
        dst[((size_t) t * n_slots + slot_idx) * D + d] = acc * (1.0f / (float) HC);
    }
};

/// Fused hc_post residual update + lagged pre_prev <- mix_pre copy (eliminates per-sublayer D2D memcpy).
struct MhcUpdateResidualAndPreKernel {
    float* H;             // [T, 4, D]
    const float* sub;     // [T, D]
    const float* post;    // [T, 4]
    const float* comb;    // [T, 16]
    const float* mix_pre; // [T, 4]
    float* pre_prev;      // [T, 4]
    uint32_t T;
    uint32_t D;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t idx = (uint32_t) it.get_global_id(0);
        if (idx >= T * D) return;
        const uint32_t t = idx / D;
        const uint32_t d = idx % D;
        if (d < 4u) {
            pre_prev[(size_t) t * 4u + d] = mix_pre[(size_t) t * 4u + d];
        }
        float* ht = H + (size_t) t * 4u * D + d;
        const float o0 = ht[0u * D];
        const float o1 = ht[1u * D];
        const float o2 = ht[2u * D];
        const float o3 = ht[3u * D];
        const float sd = sub[idx];
        const float* pt = post + (size_t) t * 4u;
        const float* cb = comb + (size_t) t * 16u;
        ht[0u * D] = pt[0] * sd + cb[0] * o0 + cb[4] * o1 + cb[8] * o2 + cb[12] * o3;
        ht[1u * D] = pt[1] * sd + cb[1] * o0 + cb[5] * o1 + cb[9] * o2 + cb[13] * o3;
        ht[2u * D] = pt[2] * sd + cb[2] * o0 + cb[6] * o1 + cb[10] * o2 + cb[14] * o3;
        ht[3u * D] = pt[3] * sd + cb[3] * o0 + cb[7] * o1 + cb[11] * o2 + cb[15] * o3;
    }
};

/// Fused 2-in-1 mHC collapse + RMSNorm (for sub-layer entry without prior residual fusion).
/// One work-group (256 WI = 16 SIMD16 subgroups) per token -> exact 0-ULP T=1 vs T<=6 determinism.
struct MhcCollapseRmsNormKernel {
    const float* H;         // [T, 4, D]
    const float* pre_prev;  // [T, 4]
    const float* norm_w;    // [D]
    float* h_norm_out;      // [T, D]
    float* x_fallback;      // [T, D] (only touched if D > 8192)
    uint32_t T;
    uint32_t D;
    float rms_eps;
    sycl::local_accessor<float, 1> smem;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        const float* ht = H + (size_t) t * 4u * D;
        const float* pr = pre_prev + (size_t) t * 4u;
        const float pr0 = pr[0], pr1 = pr[1], pr2 = pr[2], pr3 = pr[3];
        float* yt = h_norm_out + (size_t) t * D;

        float x_reg[32];
        const bool use_reg = (D <= 32u * 256u);
        float* xf = x_fallback ? (x_fallback + (size_t) t * D) : nullptr;

        float ss = 0.0f;
        uint32_t k_idx = 0u;
        for (uint32_t d = lid; d < D; d += lsz, ++k_idx) {
            const float xv = pr0 * ht[0u * D + d] + pr1 * ht[1u * D + d] +
                             pr2 * ht[2u * D + d] + pr3 * ht[3u * D + d];
            if (use_reg) x_reg[k_idx] = xv;
            else if (xf) xf[d] = xv;
            ss = sycl::fma(xv, xv, ss);
        }
        auto sg = it.get_sub_group();
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = ss;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t s = 0; s < lsz / 16u; ++s) tot += smem[s];
            smem[0] = 1.0f / sycl::sqrt(tot / (float) D + rms_eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        k_idx = 0u;
        for (uint32_t d = lid; d < D; d += lsz, ++k_idx) {
            const float xv = use_reg ? x_reg[k_idx] : (xf ? xf[d] : 0.0f);
            yt[d] = xv * inv * norm_w[d];
        }
    }
};

/// Fused 4-in-1 mHC sub-layer boundary kernel:
///   1) H_new[t, i, d] = post[t, i]*sub[t, d] + sum_j comb[t, j*4 + i]*H_old[t, j, d]
///   2) pre_prev[t, 0..3] = mix_pre[t, 0..3] (eliminates D2D memcpy)
///   3) x[t, d] = sum_i mix_pre[t, i] * H_new[t, i, d] (kept in registers for D <= 8192!)
///   4) h_norm_out[t, d] = x[t, d] * rsqrt(mean(x^2) + rms_eps) * norm_w[d]
/// One work-group (256 WI = 16 SIMD16 subgroups) per token -> exact 0-ULP T=1 vs T<=6 determinism.
struct MhcUpdateCollapseRmsNormKernel {
    float* H;               // [T, 4, D]
    const float* sub;       // [T, D]
    const float* post;      // [T, 4]
    const float* comb;      // [T, 16]
    const float* mix_pre;   // [T, 4]
    float* pre_prev;        // [T, 4]
    const float* norm_w;    // [D]
    float* h_norm_out;      // [T, D]
    float* x_fallback;      // [T, D] (only touched if D > 8192)
    uint32_t T;
    uint32_t D;
    float rms_eps;
    sycl::local_accessor<float, 1> smem;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256

        const float* pt = post + (size_t) t * 4u;
        const float* cb = comb + (size_t) t * 16u;
        const float* pr = mix_pre + (size_t) t * 4u;
        if (lid < 4u && pre_prev != nullptr) {
            pre_prev[(size_t) t * 4u + lid] = pr[lid];
        }

        const float po0 = pt[0], po1 = pt[1], po2 = pt[2], po3 = pt[3];
        const float pr0 = pr[0], pr1 = pr[1], pr2 = pr[2], pr3 = pr[3];
        const float c00 = cb[0],  c10 = cb[4],  c20 = cb[8],  c30 = cb[12];
        const float c01 = cb[1],  c11 = cb[5],  c21 = cb[9],  c31 = cb[13];
        const float c02 = cb[2],  c12 = cb[6],  c22 = cb[10], c32 = cb[14];
        const float c03 = cb[3],  c13 = cb[7],  c23 = cb[11], c33 = cb[15];

        float* ht = H + (size_t) t * 4u * D;
        const float* st = sub + (size_t) t * D;
        float* yt = h_norm_out + (size_t) t * D;

        float x_reg[32];
        const bool use_reg = (D <= 32u * 256u);
        float* xf = x_fallback ? (x_fallback + (size_t) t * D) : nullptr;

        float ss = 0.0f;
        uint32_t k_idx = 0u;
        for (uint32_t d = lid; d < D; d += lsz, ++k_idx) {
            const float o0 = ht[0u * D + d];
            const float o1 = ht[1u * D + d];
            const float o2 = ht[2u * D + d];
            const float o3 = ht[3u * D + d];
            const float sd = st[d];
            const float n0 = po0 * sd + c00 * o0 + c10 * o1 + c20 * o2 + c30 * o3;
            const float n1 = po1 * sd + c01 * o0 + c11 * o1 + c21 * o2 + c31 * o3;
            const float n2 = po2 * sd + c02 * o0 + c12 * o1 + c22 * o2 + c32 * o3;
            const float n3 = po3 * sd + c03 * o0 + c13 * o1 + c23 * o2 + c33 * o3;
            ht[0u * D + d] = n0;
            ht[1u * D + d] = n1;
            ht[2u * D + d] = n2;
            ht[3u * D + d] = n3;
            const float xv = pr0 * n0 + pr1 * n1 + pr2 * n2 + pr3 * n3;
            if (use_reg) x_reg[k_idx] = xv;
            else if (xf) xf[d] = xv;
            ss = sycl::fma(xv, xv, ss);
        }
        auto sg = it.get_sub_group();
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = ss;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t s = 0; s < lsz / 16u; ++s) tot += smem[s];
            smem[0] = 1.0f / sycl::sqrt(tot / (float) D + rms_eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        k_idx = 0u;
        for (uint32_t d = lid; d < D; d += lsz, ++k_idx) {
            const float xv = use_reg ? x_reg[k_idx] : (xf ? xf[d] : 0.0f);
            yt[d] = xv * inv * norm_w[d];
        }
    }
};
}  // namespace detail_mhc

inline void launch_mhc_update_residual_and_pre(sycl::queue& q, float* H, const float* sub, const float* post,
                                               const float* comb, const float* mix_pre, float* pre_prev,
                                               uint32_t T, uint32_t D) {
    if (T == 0u || D == 0u) return;
    const uint32_t total = T * D;
    const size_t wg = 256;
    const size_t gs = ((size_t) total + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_mhc::MhcUpdateResidualAndPreKernel{H, sub, post, comb, mix_pre, pre_prev, T, D});
    });
}

inline void launch_mhc_collapse_rms_norm(sycl::queue& q, const float* H, const float* pre_prev, const float* norm_w,
                                         float* h_norm_out, float* x_fallback, uint32_t T, uint32_t D,
                                         float rms_eps = 1e-20f) {
    if (T == 0u || D == 0u) return;
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(16, h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_mhc::MhcCollapseRmsNormKernel{H, pre_prev, norm_w, h_norm_out, x_fallback,
                                                            T, D, rms_eps, smem});
    });
}

inline void launch_mhc_update_collapse_rms_norm(sycl::queue& q, float* H, const float* sub, const float* post,
                                                const float* comb, const float* mix_pre, float* pre_prev,
                                                const float* norm_w, float* h_norm_out, float* x_fallback,
                                                uint32_t T, uint32_t D, float rms_eps = 1e-20f) {
    if (T == 0u || D == 0u) return;
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(16, h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_mhc::MhcUpdateCollapseRmsNormKernel{H, sub, post, comb, mix_pre, pre_prev,
                                                                  norm_w, h_norm_out, x_fallback,
                                                                  T, D, rms_eps, smem});
    });
}

inline void launch_hc_stream_mean_slot(sycl::queue& q, const float* H, float* dst,
                                       uint32_t T, uint32_t HC, uint32_t D,
                                       uint32_t n_slots, uint32_t slot_idx) {
    if (T == 0u || D == 0u) return;
    const uint32_t total = T * D;
    const size_t wg = 256;
    const size_t gs = ((size_t) total + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_mhc::HcStreamMeanSlotKernel{H, dst, T, HC, D, n_slots, slot_idx});
    });
}

}  // namespace archi_own::ds4_sycl
