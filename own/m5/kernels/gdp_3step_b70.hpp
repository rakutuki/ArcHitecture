// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/kernels/gdp_3step_b70.hpp - Xe2 SYCL & CPU reference kernels for Mistral 5 Nano (NemoChonk)
// Gated DeltaProduct (GDP) 3-Householder Linear Attention (32 layers):
//   * h=24, d_qk=128, d_v=64, r=3, conv_k=4, channels = h*(d_qk + r*(d_qk + d_v)) = 16896
//   * Pre-ordered GGUF layout: (r=3 Householder step, h=24 head, dim)
//   * ssm_a.weight is already -exp(A_log) (negative) -> g = softplus(alpha + dt_b) * ssm_a (optional clamp [decay_min, 0])
//   * Decay exp(g) applied ONLY on substep u=0 (u=1,2 use decay = 1.0f)
//   * Output readout o = (S^T q) * rsqrt(d_qk) executed ONLY after final substep u=r-1
//   * Output post-op: o = o * SiLU(attn_gate @ x) -> per-head RMSNorm(d_v, eps=1e-5) * ssm_norm
//
// Strict invariants:
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0).
//   * In-order SYCL queue only (never uses `h.depends_on`).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(SYCL_LANGUAGE_VERSION)
#  include <sycl/sycl.hpp>
#endif

namespace archi_own::m5_sycl {

inline constexpr uint32_t kM5GdpMaxDqk = 128u;

// ---- Exact CPU reference implementations ----

inline void m5_gdp_conv1d_silu_cpu(const float* qkv_in, float* conv_state, const float* conv_w,
                                   float* mixed_out, uint32_t T, uint32_t C) noexcept {
    // conv_state: [3, C] (oldest at [0], newest at [2]); conv_w: [C, 4] (GGUF ne[0]=4, ne[1]=C).
    for (uint32_t c = 0; c < C; ++c) {
        float h0 = conv_state[0u * C + c];
        float h1 = conv_state[1u * C + c];
        float h2 = conv_state[2u * C + c];
        const float w0 = conv_w[(size_t) c * 4u + 0u];
        const float w1 = conv_w[(size_t) c * 4u + 1u];
        const float w2 = conv_w[(size_t) c * 4u + 2u];
        const float w3 = conv_w[(size_t) c * 4u + 3u];
        for (uint32_t t = 0; t < T; ++t) {
            const float x = qkv_in[(size_t) t * C + c];
            const float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
            const float sig = 1.0f / (1.0f + std::exp(-acc));
            mixed_out[(size_t) t * C + c] = acc * sig;
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
        conv_state[0u * C + c] = h0;
        conv_state[1u * C + c] = h1;
        conv_state[2u * C + c] = h2;
    }
}

inline void m5_gdp_decay_beta_cpu(const float* alpha_in, const float* dt_b, const float* ssm_a,
                                  const float* beta_in, float* g_out, float* beta_out,
                                  uint32_t T, uint32_t H, uint32_t R, float decay_min) noexcept {
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            const float a = alpha_in[(size_t) t * H + h] + dt_b[h];
            // Numerically stable softplus(a) = (a > 20) ? a : log1p(exp(a))
            const float sp = (a > 20.0f) ? a : std::log1p(std::exp(a));
            float g = sp * ssm_a[h];
            if (decay_min < 0.0f) {
                if (g < decay_min) g = decay_min;
                if (g > 0.0f) g = 0.0f;
            }
            g_out[(size_t) t * H + h] = g;
        }
        for (uint32_t i = 0; i < H * R; ++i) {
            const float b = beta_in[(size_t) t * H * R + i];
            beta_out[(size_t) t * H * R + i] = 1.0f / (1.0f + std::exp(-b));
        }
    }
}

inline void m5_gdp_3step_recurrence_cpu(const float* mixed, const float* g_in, const float* beta_in,
                                        float* state, float* out_o,
                                        uint32_t T, uint32_t H, uint32_t D_qk, uint32_t D_v, uint32_t R) noexcept {
    const uint32_t C = H * (D_qk + R * (D_qk + D_v));
    const uint32_t off_k = H * D_qk;
    const uint32_t off_v = H * D_qk * (1u + R);
    const float q_scale = 1.0f / std::sqrt((float) D_qk);
    constexpr float kL2Eps = 1e-6f;

    std::vector<float> qn(D_qk), kn(D_qk);
    for (uint32_t hd = 0; hd < H; ++hd) {
        // state layout: [H, D_qk, D_v]
        float* S = state + (size_t) hd * D_qk * D_v;
        for (uint32_t t = 0; t < T; ++t) {
            const float* row = mixed + (size_t) t * C;
            // L2-norm q[hd]
            {
                const float* qr = row + (size_t) hd * D_qk;
                double sq = 0.0;
                for (uint32_t i = 0; i < D_qk; ++i) sq += (double) qr[i] * (double) qr[i];
                const float inv = 1.0f / std::sqrt((float) sq + kL2Eps);
                for (uint32_t i = 0; i < D_qk; ++i) qn[i] = qr[i] * inv;
            }
            const float g_decay = std::exp(g_in[(size_t) t * H + hd]);
            for (uint32_t u = 0; u < R; ++u) {
                const float* kr = row + off_k + ((size_t) u * H + hd) * D_qk;
                double sq = 0.0;
                for (uint32_t i = 0; i < D_qk; ++i) sq += (double) kr[i] * (double) kr[i];
                const float inv = 1.0f / std::sqrt((float) sq + kL2Eps);
                for (uint32_t i = 0; i < D_qk; ++i) kn[i] = kr[i] * inv;

                const float* vr = row + off_v + ((size_t) u * H + hd) * D_v;
                const float g_eff = (u == 0u) ? g_decay : 1.0f;
                const float bu = beta_in[(size_t) t * H * R + u * H + hd];

                for (uint32_t j = 0; j < D_v; ++j) {
                    float kv = 0.0f;
                    for (uint32_t i = 0; i < D_qk; ++i) {
                        kv = std::fmaf(S[(size_t) i * D_v + j], kn[i], kv);
                    }
                    const float delta = (vr[j] - g_eff * kv) * bu;
                    for (uint32_t i = 0; i < D_qk; ++i) {
                        S[(size_t) i * D_v + j] = std::fmaf(g_eff, S[(size_t) i * D_v + j], kn[i] * delta);
                    }
                }
            }
            // Output readout ONLY after final substep u = R - 1
            float* ot = out_o + ((size_t) t * H + hd) * D_v;
            for (uint32_t j = 0; j < D_v; ++j) {
                float acc = 0.0f;
                for (uint32_t i = 0; i < D_qk; ++i) {
                    acc = std::fmaf(S[(size_t) i * D_v + j], qn[i], acc);
                }
                ot[j] = acc * q_scale;
            }
        }
    }
}

inline void m5_gdp_gate_rmsnorm_cpu(float* out_o, const float* gate_in, const float* ssm_norm,
                                    uint32_t T, uint32_t H, uint32_t D_v, uint32_t norm_len, float eps) noexcept {
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t hd = 0; hd < H; ++hd) {
            float* o = out_o + ((size_t) t * H + hd) * D_v;
            const float* g = gate_in + ((size_t) t * H + hd) * D_v;
            double sq = 0.0;
            for (uint32_t j = 0; j < D_v; ++j) {
                const float gv = g[j];
                const float silu_g = gv / (1.0f + std::exp(-gv));
                const float v = o[j] * silu_g;
                o[j] = v;
                sq += (double) v * (double) v;
            }
            const float inv = 1.0f / std::sqrt((float) (sq / (double) D_v) + eps);
            for (uint32_t j = 0; j < D_v; ++j) {
                const float nw = (norm_len == D_v) ? ssm_norm[j] : ssm_norm[(size_t) hd * D_v + j];
                o[j] = o[j] * inv * nw;
            }
        }
    }
}

#if defined(SYCL_LANGUAGE_VERSION)

namespace detail_m5_gdp {

struct GdpConv1dSiluKernel {
    const float* qkv_in;   // [T, qkv_stride]
    float* conv_state;     // [3, C]
    const float* conv_w;   // [C, 4]
    float* mixed_out;      // [T, C]
    uint32_t T;
    uint32_t C;
    uint32_t qkv_stride;
    float* conv_ring_base;    // Optional verify snapshot ring: step s in [0..T-2] -> conv_ring_base + s * conv_ring_stride
    size_t conv_ring_stride;  // Float stride between steps in ring

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t c = (uint32_t) it.get_global_id(0);
        if (c >= C) return;
        float h0 = conv_state[0u * C + c];
        float h1 = conv_state[1u * C + c];
        float h2 = conv_state[2u * C + c];
        const float w0 = conv_w[(size_t) c * 4u + 0u];
        const float w1 = conv_w[(size_t) c * 4u + 1u];
        const float w2 = conv_w[(size_t) c * 4u + 2u];
        const float w3 = conv_w[(size_t) c * 4u + 3u];
        for (uint32_t t = 0; t < T; ++t) {
            const float x = qkv_in[(size_t) t * qkv_stride + c];
            const float acc = sycl::fma(w3, x, sycl::fma(w2, h2, sycl::fma(w1, h1, w0 * h0)));
            const float sig = 1.0f / (1.0f + sycl::exp(-acc));
            mixed_out[(size_t) t * C + c] = acc * sig;
            h0 = h1;
            h1 = h2;
            h2 = x;
            if (conv_ring_base != nullptr && (t + 1u) < T) {
                float* dst = conv_ring_base + (size_t) t * conv_ring_stride;
                dst[0u * C + c] = h0;
                dst[1u * C + c] = h1;
                dst[2u * C + c] = h2;
            }
        }
        conv_state[0u * C + c] = h0;
        conv_state[1u * C + c] = h1;
        conv_state[2u * C + c] = h2;
    }
};

struct GdpDecayBetaKernel {
    const float* alpha_in;  // [T, alpha_stride]
    const float* dt_b;      // [H]
    const float* ssm_a;     // [H]
    const float* beta_in;   // [T, beta_stride]
    float* g_out;           // [T, H]
    float* beta_out;        // [T, H*R]
    uint32_t T;
    uint32_t H;
    uint32_t R;
    float decay_min;
    uint32_t alpha_stride;
    uint32_t beta_stride;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t idx = (uint32_t) it.get_global_id(0);
        const uint32_t total_g = T * H;
        const uint32_t total_b = T * H * R;
        if (idx < total_g) {
            const uint32_t t = idx / H;
            const uint32_t h = idx % H;
            const float a = alpha_in[(size_t) t * alpha_stride + h] + dt_b[h];
            const float sp = (a > 20.0f) ? a : sycl::log1p(sycl::exp(a));
            float g = sp * ssm_a[h];
            if (decay_min < 0.0f) {
                g = sycl::fmin(0.0f, sycl::fmax(decay_min, g));
            }
            g_out[idx] = g;
        }
        if (idx < total_b) {
            const uint32_t hr = H * R;
            const uint32_t t = idx / hr;
            const uint32_t k = idx % hr;
            const float b = beta_in[(size_t) t * beta_stride + k];
            beta_out[idx] = 1.0f / (1.0f + sycl::exp(-b));
        }
    }
};

/// Pre-pass: fully parallel in-place L2 normalization of q [T, H, D_qk] and k_u [T, R, H, D_qk] inside `mixed`.
/// Eliminates ALL 12 work-group barriers per token from the recurrence loop!
struct GdpL2NormPreKernel {
    float* mixed;   // [T, C]
    uint32_t T;
    uint32_t H;
    uint32_t D_qk;
    uint32_t R;
    uint32_t C;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t vec_id = (uint32_t) (it.get_global_id(0) / 16u);
        const uint32_t vecs_per_tok = H * (1u + R);
        if (vec_id >= T * vecs_per_tok) return;

        const uint32_t t = vec_id / vecs_per_tok;
        const uint32_t vh = vec_id % vecs_per_tok;  // 0..H-1: q; H..(1+R)*H-1: k_0..k_{R-1}
        float* v = mixed + (size_t) t * C + (size_t) vh * D_qk;

        constexpr float kL2Eps = 1e-6f;
        float vals[8];
        const uint32_t n_el = (D_qk + 15u) / 16u;  // exact 8 for D_qk=128
        float sq = 0.0f;
        for (uint32_t c = 0; c < n_el; ++c) {
            const uint32_t i = lane + c * 16u;
            const float x = (i < D_qk) ? v[i] : 0.0f;
            vals[c] = x;
            sq = sycl::fma(x, x, sq);
        }
        const float tot = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
        const float inv = sycl::rsqrt(tot + kL2Eps);
        for (uint32_t c = 0; c < n_el; ++c) {
            const uint32_t i = lane + c * 16u;
            if (i < D_qk) v[i] = vals[c] * inv;
        }
    }
};

/// Zero-barrier, zero-register-spill Xe2 GDP 3-Householder recurrence kernel!
///   * 1 SIMD16 sub-group per (hd, j) state column (H * D_v = 1,536 sub-groups = 24,576 threads -> full B70 saturation!).
///   * Each lane holds only D_qk / 16 = 8 state floats in registers (ZERO VRAM register spill!).
///   * ZERO work-group barriers inside the T loop (uses 1-cycle hardware subgroup reductions only!).
struct Gdp3StepRecurrenceKernel {
    const float* mixed;    // [T, C] (q and k_u already L2-normalized by GdpL2NormPreKernel)
    const float* g_in;     // [T, H]
    const float* beta_in;  // [T, H*R]
    float* state;          // [H, D_qk, D_v]
    float* out_o;          // [T, H, D_v]
    uint32_t T;
    uint32_t H;
    uint32_t D_qk;
    uint32_t D_v;
    uint32_t R;
    float* state_ring_base;    // Optional verify snapshot ring: step s in [0..T-2] -> state_ring_base + s * state_ring_stride
    size_t state_ring_stride;  // Float stride between steps in ring

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t col_id = (uint32_t) (it.get_global_id(0) / 16u);
        if (col_id >= H * D_v) return;

        const uint32_t hd = col_id / D_v;
        const uint32_t j = col_id % D_v;
        const uint32_t C = H * (D_qk + R * (D_qk + D_v));
        const uint32_t off_k = H * D_qk;
        const uint32_t off_v = H * D_qk * (1u + R);
        const float q_scale = sycl::rsqrt((float) D_qk);
        const uint32_t n_el = (D_qk + 15u) / 16u;  // <= 8 (exact 8 for D_qk=128)

        // Load state column S[hd, lane + c*16, j] into 8 registers per lane (zero register spill!)
        float* S_head = state + (size_t) hd * D_qk * D_v;
        float s[8];
        for (uint32_t c = 0; c < n_el; ++c) {
            const uint32_t i = lane + c * 16u;
            s[c] = (i < D_qk) ? S_head[(size_t) i * D_v + j] : 0.0f;
        }

        for (uint32_t t = 0; t < T; ++t) {
            const float* row = mixed + (size_t) t * C;
            const float g_decay = sycl::exp(g_in[(size_t) t * H + hd]);

            for (uint32_t u = 0; u < R; ++u) {
                const float* kr = row + off_k + ((size_t) u * H + hd) * D_qk;
                const float vj = row[off_v + ((size_t) u * H + hd) * D_v + j];
                const float g_eff = (u == 0u) ? g_decay : 1.0f;
                const float bu = beta_in[(size_t) t * H * R + u * H + hd];

                float kv_part = 0.0f;
                float kv_reg[8];
                for (uint32_t c = 0; c < n_el; ++c) {
                    const uint32_t i = lane + c * 16u;
                    const float ku = (i < D_qk) ? kr[i] : 0.0f;
                    kv_reg[c] = ku;
                    kv_part = sycl::fma(s[c], ku, kv_part);
                }
                const float kv = sycl::reduce_over_group(sg, kv_part, sycl::plus<float>());
                const float delta = (vj - g_eff * kv) * bu;
                for (uint32_t c = 0; c < n_el; ++c) {
                    s[c] = sycl::fma(g_eff, s[c], kv_reg[c] * delta);
                }
            }

            // Readout ONLY after final substep u = R - 1
            const float* qr = row + (size_t) hd * D_qk;
            float acc_part = 0.0f;
            for (uint32_t c = 0; c < n_el; ++c) {
                const uint32_t i = lane + c * 16u;
                if (i < D_qk) acc_part = sycl::fma(s[c], qr[i], acc_part);
            }
            const float acc = sycl::reduce_over_group(sg, acc_part, sycl::plus<float>());
            if (lane == 0u) {
                out_o[((size_t) t * H + hd) * D_v + j] = acc * q_scale;
            }

            // Optional 0-ULP per-step state snapshot for speculative verify rollback (steps 0..T-2)
            if (state_ring_base != nullptr && (t + 1u) < T) {
                float* S_snap = state_ring_base + (size_t) t * state_ring_stride + (size_t) hd * D_qk * D_v;
                for (uint32_t c = 0; c < n_el; ++c) {
                    const uint32_t i = lane + c * 16u;
                    if (i < D_qk) S_snap[(size_t) i * D_v + j] = s[c];
                }
            }
        }

        for (uint32_t c = 0; c < n_el; ++c) {
            const uint32_t i = lane + c * 16u;
            if (i < D_qk) S_head[(size_t) i * D_v + j] = s[c];
        }
    }
};

struct GdpGateRmsNormKernel {
    float* out_o;          // [T, H, D_v]
    const float* gate_in;  // [T, gate_stride]
    const float* ssm_norm; // [H*D_v] or [D_v]
    uint32_t T;
    uint32_t H;
    uint32_t D_v;
    uint32_t norm_len;
    float eps;
    uint32_t gate_stride;
    sycl::local_accessor<float, 1> smem;  // [8]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t th = (uint32_t) it.get_group(0);
        if (th >= T * H) return;
        const uint32_t t = th / H;
        const uint32_t hd = th % H;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        float* o = out_o + (size_t) th * D_v;
        const float* g = gate_in + (size_t) t * gate_stride + (size_t) hd * D_v;
        float sq = 0.0f;
        for (uint32_t j = lid; j < D_v; j += lsz) {
            const float gv = g[j];
            const float v = o[j] * (gv / (1.0f + sycl::exp(-gv)));
            o[j] = v;
            sq = sycl::fma(v, v, sq);
        }
        sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
        if (lane == 0u) smem[sg_id] = sq;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t k = 0; k < nsg; ++k) tot += smem[k];
            smem[0] = sycl::rsqrt(tot / (float) D_v + eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        for (uint32_t j = lid; j < D_v; j += lsz) {
            const float nw = (norm_len == D_v) ? ssm_norm[j] : ssm_norm[(size_t) hd * D_v + j];
            o[j] = o[j] * inv * nw;
        }
    }
};

}  // namespace detail_m5_gdp

inline void launch_m5_gdp_conv1d_silu(sycl::queue& q, const float* qkv_in, float* conv_state,
                                      const float* conv_w, float* mixed_out, uint32_t T, uint32_t C,
                                      uint32_t qkv_stride = 0u,
                                      float* conv_ring_base = nullptr, size_t conv_ring_stride = 0u) {
    if (T == 0u || C == 0u) return;
    const uint32_t qs = (qkv_stride > 0u) ? qkv_stride : C;
    constexpr size_t wg = 256u;
    const size_t gs = ((size_t) C + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_m5_gdp::GdpConv1dSiluKernel{
                           qkv_in, conv_state, conv_w, mixed_out, T, C, qs, conv_ring_base, conv_ring_stride});
    });
}

inline void launch_m5_gdp_decay_beta(sycl::queue& q, const float* alpha_in, const float* dt_b,
                                     const float* ssm_a, const float* beta_in,
                                     float* g_out, float* beta_out,
                                     uint32_t T, uint32_t H, uint32_t R, float decay_min,
                                     uint32_t alpha_stride = 0u, uint32_t beta_stride = 0u) {
    if (T == 0u || H == 0u) return;
    const uint32_t as = (alpha_stride > 0u) ? alpha_stride : H;
    const uint32_t bs = (beta_stride > 0u) ? beta_stride : (H * R);
    constexpr size_t wg = 256u;
    const size_t n = (size_t) T * H * R;
    const size_t gs = (n + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_m5_gdp::GdpDecayBetaKernel{alpha_in, dt_b, ssm_a, beta_in,
                                                         g_out, beta_out, T, H, R, decay_min, as, bs});
    });
}

inline void launch_m5_gdp_3step_recurrence(sycl::queue& q, float* mixed, const float* g_in,
                                           const float* beta_in, float* state, float* out_o,
                                           uint32_t T, uint32_t H, uint32_t D_qk, uint32_t D_v, uint32_t R,
                                           float* state_ring_base = nullptr, size_t state_ring_stride = 0u) {
    if (T == 0u || H == 0u || D_qk == 0u || D_v == 0u) return;
    constexpr size_t wg = 256u;
    const uint32_t C = H * (D_qk + R * (D_qk + D_v));
    const size_t n_vecs = (size_t) T * H * (1u + R);
    const size_t gs_norm = ((n_vecs * 16u + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs_norm, wg),
                       detail_m5_gdp::GdpL2NormPreKernel{mixed, T, H, D_qk, R, C});
    });
    const size_t gs_rec = (((size_t) H * D_v * 16u + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs_rec, wg),
                       detail_m5_gdp::Gdp3StepRecurrenceKernel{
                           mixed, g_in, beta_in, state, out_o, T, H, D_qk, D_v, R, state_ring_base, state_ring_stride});
    });
}

inline void launch_m5_gdp_gate_rmsnorm(sycl::queue& q, float* out_o, const float* gate_in,
                                       const float* ssm_norm, uint32_t T, uint32_t H,
                                       uint32_t D_v, uint32_t norm_len, float eps,
                                       uint32_t gate_stride = 0u) {
    if (T == 0u || H == 0u || D_v == 0u) return;
    const uint32_t gs_str = (gate_stride > 0u) ? gate_stride : (H * D_v);
    const size_t wg = ((size_t) D_v + 15u) / 16u * 16u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(8u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * H * wg, wg),
                       detail_m5_gdp::GdpGateRmsNormKernel{
                           out_o, gate_in, ssm_norm, T, H, D_v, norm_len, eps, gs_str, smem});
    });
}

#endif  // SYCL_LANGUAGE_VERSION

}  // namespace archi_own::m5_sycl
