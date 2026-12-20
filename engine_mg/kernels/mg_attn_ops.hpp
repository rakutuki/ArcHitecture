// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/kernels/mg_attn_ops.hpp - Xe2 SYCL & CPU reference kernels for Muse Glimmer 1.5:
//   * Weightless Embedding RMSNorm (eps=1e-5) & Weighted Pre/Final RMSNorm (eps=1e-5)
//   * Fused Sandwich Post-RMSNorm (eps=1e-8) + Residual Add (preserves bf16(1+w) weight grid)
//   * Fused Per-Head QK-Norm (attn_q_norm=3.87, attn_k_norm=1.0) + Normal RoPE (Local SWA) / NoPE (Global) + Hybrid KV Write
//   * 39:13 Hybrid Attention (SDPA, 16:1 GQA, scale=1/sqrt(128)):
//       - Decode M=1 kernel reading device `d_pos` pointer (Zero-Doorbell SYCL Graph capture ready)
//       - Prefill M>=1 causal / SWA-windowed Online Softmax kernel
//   * Gated Attention elementwise sigmoid gate: attn_out * sigmoid(gate)
//   * SwiGLU dense FFN activation: silu(gate) * up
//   * Final logit scaling (logit_scale = 1/sqrt(26)) + tanh softcapping (20.0 * tanh(x / 20.0))
//
// Strict invariants:
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0 guaranteed).
//   * Local `#pragma clang fp reciprocal(off)` only where strict IEEE division is desired.
//   * In-order SYCL queue only (`h.depends_on` never used).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "architec_mg/mg_config.hpp"

namespace archi_mg::kernels {

// ============================================================================
// Exact CPU reference primitives (unit tests & end-to-end golden oracle)
// ============================================================================

inline void mg_rmsnorm_cpu(const float* x, const float* w, float* out,
                           uint32_t T, uint32_t D, float eps) noexcept {
    for (uint32_t t = 0u; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * D;
        float* yt = out + static_cast<size_t>(t) * D;
        double sq = 0.0;
        for (uint32_t d = 0u; d < D; ++d) sq += static_cast<double>(xt[d]) * static_cast<double>(xt[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + eps);
        if (w) {
            for (uint32_t d = 0u; d < D; ++d) yt[d] = xt[d] * inv * w[d];
        } else {
            for (uint32_t d = 0u; d < D; ++d) yt[d] = xt[d] * inv;
        }
    }
}

inline void mg_post_rmsnorm_residual_add_cpu(const float* branch, const float* w,
                                             float* residual, uint32_t T, uint32_t D,
                                             float post_eps) noexcept {
    for (uint32_t t = 0u; t < T; ++t) {
        const float* bt = branch + static_cast<size_t>(t) * D;
        float* rt = residual + static_cast<size_t>(t) * D;
        double sq = 0.0;
        for (uint32_t d = 0u; d < D; ++d) sq += static_cast<double>(bt[d]) * static_cast<double>(bt[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + post_eps);
        for (uint32_t d = 0u; d < D; ++d) {
            rt[d] += bt[d] * inv * w[d];
        }
    }
}

inline void mg_qk_norm_rope_cpu(float* q, float* k,
                                const float* q_norm_w, const float* k_norm_w,
                                uint32_t T, uint32_t n_head, uint32_t n_kv_head, uint32_t head_dim,
                                uint32_t pos0, float rms_eps, bool apply_rope, float rope_theta) noexcept {
    auto norm_and_rope_vec = [&](float* vec, const float* w, uint32_t pos) {
        double sq = 0.0;
        for (uint32_t d = 0u; d < head_dim; ++d) sq += static_cast<double>(vec[d]) * static_cast<double>(vec[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(head_dim)) + rms_eps);
        for (uint32_t d = 0u; d < head_dim; ++d) vec[d] = vec[d] * inv * w[d];
        if (apply_rope) {
            // Normal adjacent-pair RoPE (LLAMA_ROPE_TYPE_NORM): pairs (2i, 2i+1)
            for (uint32_t i = 0u; i < head_dim; i += 2u) {
                const double freq = std::pow(static_cast<double>(rope_theta),
                                             -static_cast<double>(i) / static_cast<double>(head_dim));
                const double theta = static_cast<double>(pos) * freq;
                const float cs = static_cast<float>(std::cos(theta));
                const float sn = static_cast<float>(std::sin(theta));
                const float x0 = vec[i];
                const float x1 = vec[i + 1u];
                vec[i]      = x0 * cs - x1 * sn;
                vec[i + 1u] = x0 * sn + x1 * cs;
            }
        }
    };

    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t pos = pos0 + t;
        for (uint32_t h = 0u; h < n_head; ++h) {
            norm_and_rope_vec(q + (static_cast<size_t>(t) * n_head + h) * head_dim, q_norm_w, pos);
        }
        for (uint32_t kh = 0u; kh < n_kv_head; ++kh) {
            norm_and_rope_vec(k + (static_cast<size_t>(t) * n_kv_head + kh) * head_dim, k_norm_w, pos);
        }
    }
}

inline void mg_gated_attn_mul_cpu(float* attn_out, const float* gate, size_t n) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        const float s = 1.0f / (1.0f + std::exp(-gate[i]));
        attn_out[i] *= s;
    }
}

inline void mg_swiglu_cpu(const float* gate, const float* up, float* out, size_t n) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

inline void mg_logit_scale_softcap_cpu(float* logits, uint32_t vocab, float logit_scale, float softcap) noexcept {
    for (uint32_t i = 0u; i < vocab; ++i) {
        logits[i] = apply_mg_logit_postop(logits[i], logit_scale, softcap);
    }
}

// ============================================================================
// Xe2 SYCL Kernels (ContractionOff == 0, in-order queue only)
// ============================================================================

namespace detail_mg_ops {

struct MgRmsNormKernel {
    const float* x;
    const float* w;  // nullptr => weightless RMSNorm (embedding norm)
    float* out;
    uint32_t T;
    uint32_t D;
    float eps;
    sycl::local_accessor<float, 1> smem;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = static_cast<uint32_t>(it.get_group(0));
        if (t >= T) return;
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        const uint32_t lsz = static_cast<uint32_t>(it.get_local_range(0));
        const float* xt = x + static_cast<size_t>(t) * D;
        float* yt = out + static_cast<size_t>(t) * D;

        float sq = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            const float v = xt[d];
            sq = sycl::fma(v, v, sq);
        }
        auto sg = it.get_sub_group();
        sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = sq;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            const uint32_t nsg = lsz / 16u;
            for (uint32_t k = 0u; k < nsg; ++k) tot += smem[k];
            smem[0] = 1.0f / sycl::sqrt(tot / static_cast<float>(D) + eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        if (w) {
            for (uint32_t d = lid; d < D; d += lsz) yt[d] = xt[d] * inv * w[d];
        } else {
            for (uint32_t d = lid; d < D; d += lsz) yt[d] = xt[d] * inv;
        }
    }
};

struct MgPostRmsNormResidualAddKernel {
    const float* branch;
    const float* w;
    float* residual;
    uint32_t T;
    uint32_t D;
    float post_eps;
    sycl::local_accessor<float, 1> smem;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = static_cast<uint32_t>(it.get_group(0));
        if (t >= T) return;
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        const uint32_t lsz = static_cast<uint32_t>(it.get_local_range(0));
        const float* bt = branch + static_cast<size_t>(t) * D;
        float* rt = residual + static_cast<size_t>(t) * D;

        float sq = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            const float v = bt[d];
            sq = sycl::fma(v, v, sq);
        }
        auto sg = it.get_sub_group();
        sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = sq;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            const uint32_t nsg = lsz / 16u;
            for (uint32_t k = 0u; k < nsg; ++k) tot += smem[k];
            smem[0] = 1.0f / sycl::sqrt(tot / static_cast<float>(D) + post_eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        for (uint32_t d = lid; d < D; d += lsz) {
            rt[d] = sycl::fma(bt[d] * inv, w[d], rt[d]);
        }
    }
};

/// Fused QK-Norm (q_norm=3.87, k_norm=1.0) + Normal RoPE (Local SWA) / NoPE (Global) + KV FP16 write.
/// Supports both explicit `pos0` (Prefill) and device pointer `d_pos` (Decode Graph capture).
struct MgQkNormRopeKvWriteKernel {
    float* Q;               // [T, n_head, head_dim]
    float* K;               // [T, n_kv_head, head_dim]
    const float* V;         // [T, n_kv_head, head_dim]
    const float* q_norm_w;  // [head_dim]
    const float* k_norm_w;  // [head_dim]
    sycl::half* kv_k;       // [cap_slots, n_kv_head, head_dim]
    sycl::half* kv_v;       // [cap_slots, n_kv_head, head_dim]
    const uint32_t* d_pos;  // if non-null, pos0 = *d_pos (Graph mode)
    uint32_t pos0_imm;
    uint32_t T;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t head_dim;
    uint32_t kv_cap;        // sliding_window for SWA, max_ctx for Global
    int32_t is_swa;
    int32_t apply_rope;
    float rms_eps;
    float log_rope_theta;   // logf(rope_theta)

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t total_heads = n_head + n_kv_head;
        const uint32_t h_global = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (h_global >= T * total_heads) return;

        const uint32_t t = h_global / total_heads;
        const uint32_t h_idx = h_global % total_heads;
        const uint32_t pos = (d_pos ? *d_pos : pos0_imm) + t;
        const bool is_q = (h_idx < n_head);

        float* vec = is_q
            ? (Q + (static_cast<size_t>(t) * n_head + h_idx) * head_dim)
            : (K + (static_cast<size_t>(t) * n_kv_head + (h_idx - n_head)) * head_dim);
        const float* nw = is_q ? q_norm_w : k_norm_w;

        // 1. Per-head RMSNorm across head_dim
        float sq = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 16u) {
            const float v = vec[d];
            sq = sycl::fma(v, v, sq);
        }
        sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(sq / static_cast<float>(head_dim) + rms_eps);

        // 2. Apply norm weight & optional Normal RoPE (pairs 2i, 2i+1)
        const uint32_t half_hd = head_dim >> 1;
        const uint32_t slot = is_swa ? (pos % kv_cap) : pos;
        const uint32_t kh = is_q ? 0u : (h_idx - n_head);
        sycl::half* dst_k = is_q ? nullptr : (kv_k + (static_cast<size_t>(slot) * n_kv_head + kh) * head_dim);
        sycl::half* dst_v = is_q ? nullptr : (kv_v + (static_cast<size_t>(slot) * n_kv_head + kh) * head_dim);
        const float* src_v = is_q ? nullptr : (V + (static_cast<size_t>(t) * n_kv_head + kh) * head_dim);

        for (uint32_t p = lane; p < half_hd; p += 16u) {
            const uint32_t d0 = p * 2u;
            const uint32_t d1 = d0 + 1u;
            float x0 = vec[d0] * inv * nw[d0];
            float x1 = vec[d1] * inv * nw[d1];
            if (apply_rope) {
                const float exp_arg = -(static_cast<float>(d0) / static_cast<float>(head_dim)) * log_rope_theta;
                const float theta = static_cast<float>(pos) * sycl::exp(exp_arg);
                const float sn = sycl::sin(theta);
                const float cs = sycl::cos(theta);
                const float r0 = x0 * cs - x1 * sn;
                const float r1 = x0 * sn + x1 * cs;
                x0 = r0;
                x1 = r1;
            }
            vec[d0] = x0;
            vec[d1] = x1;
            if (!is_q) {
                dst_k[d0] = static_cast<sycl::half>(x0);
                dst_k[d1] = static_cast<sycl::half>(x1);
                dst_v[d0] = static_cast<sycl::half>(src_v[d0]);
                dst_v[d1] = static_cast<sycl::half>(src_v[d1]);
            }
        }
    }
};

/// Decode M=1 Hybrid Attention (1 WG = 256 threads = 16 subgroups per Q head, Graph-capture safe via `d_pos`).
/// Supports both Local SWA ring (`slot = (start + j) % kv_cap`) and Global linear KV (`slot = j`).
struct MgDecodeAttnT1Kernel {
    static constexpr uint32_t kNSg = 16u;
    static constexpr uint32_t kWg = kNSg * 16u; // 256
    static constexpr uint32_t kMaxDPerLane = 16u; // supports head_dim up to 256 (128 -> 8)

    const float* Q;         // [n_head, head_dim]
    const sycl::half* kv_k; // [kv_cap, n_kv_head, head_dim]
    const sycl::half* kv_v; // [kv_cap, n_kv_head, head_dim]
    float* out;             // [n_head, head_dim]
    const uint32_t* d_pos;  // device pointer to current token pos (0-indexed)
    uint32_t pos_imm;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t head_dim;
    uint32_t window_size;
    uint32_t kv_cap;
    int32_t is_swa;
    float kq_scale;
    sycl::local_accessor<float, 1> smem_m;   // [kNSg]
    sycl::local_accessor<float, 1> smem_l;   // [kNSg]
    sycl::local_accessor<float, 1> smem_out; // [kNSg * head_dim]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t qh = static_cast<uint32_t>(it.get_group(0));
        if (qh >= n_head) return;

        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());

        const uint32_t gqa = n_head / n_kv_head;
        const uint32_t kh = qh / gqa;
        const uint32_t pos = d_pos ? *d_pos : pos_imm;
        const uint32_t total_len = pos + 1u;
        const uint32_t win_len = (is_swa && total_len > window_size) ? window_size : total_len;
        const uint32_t start_pos = total_len - win_len;

        const uint32_t d_per_lane = head_dim / 16u;
        float q_reg[kMaxDPerLane];
        float acc[kMaxDPerLane];
        const float* q_ptr = Q + static_cast<size_t>(qh) * head_dim;
        for (uint32_t c = 0u; c < d_per_lane; ++c) {
            q_reg[c] = q_ptr[lane + c * 16u];
            acc[c] = 0.0f;
        }

        float m_loc = -1e30f;
        float l_loc = 0.0f;
        const size_t kv_slot_stride = static_cast<size_t>(n_kv_head) * head_dim;

        for (uint32_t j = sg_id; j < win_len; j += kNSg) {
            const uint32_t abs_p = start_pos + j;
            const uint32_t slot = is_swa ? (abs_p % kv_cap) : abs_p;
            const sycl::half* k_ptr = kv_k + static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * head_dim;
            const sycl::half* v_ptr = kv_v + static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * head_dim;

            float dot = 0.0f;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                dot = sycl::fma(q_reg[c], static_cast<float>(k_ptr[lane + c * 16u]), dot);
            }
            dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            const float score = dot * kq_scale;

            const float m_new = sycl::fmax(m_loc, score);
            const float alpha = (l_loc > 0.0f) ? sycl::exp(m_loc - m_new) : 0.0f;
            const float p = sycl::exp(score - m_new);
            l_loc = l_loc * alpha + p;
            m_loc = m_new;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                acc[c] = sycl::fma(p, static_cast<float>(v_ptr[lane + c * 16u]), acc[c] * alpha);
            }
        }

        if (lane == 0u) {
            smem_m[sg_id] = m_loc;
            smem_l[sg_id] = l_loc;
        }
        float* s_o = &smem_out[static_cast<size_t>(sg_id) * head_dim];
        for (uint32_t c = 0u; c < d_per_lane; ++c) {
            s_o[lane + c * 16u] = acc[c];
        }
        sycl::group_barrier(grp);

        // Subgroup 0 merges all 16 subgroups cleanly
        if (sg_id == 0u) {
            float m_all = -1e30f;
            for (uint32_t s = 0u; s < kNSg; ++s) {
                if (smem_l[s] > 0.0f) m_all = sycl::fmax(m_all, smem_m[s]);
            }
            float l_all = 0.0f;
            float final_acc[kMaxDPerLane];
            for (uint32_t c = 0u; c < d_per_lane; ++c) final_acc[c] = 0.0f;

            for (uint32_t s = 0u; s < kNSg; ++s) {
                const float ls = smem_l[s];
                if (ls <= 0.0f) continue;
                const float w = sycl::exp(smem_m[s] - m_all);
                l_all += w * ls;
                const float* so_s = &smem_out[static_cast<size_t>(s) * head_dim];
                for (uint32_t c = 0u; c < d_per_lane; ++c) {
                    final_acc[c] = sycl::fma(w, so_s[lane + c * 16u], final_acc[c]);
                }
            }
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            float* dst = out + static_cast<size_t>(qh) * head_dim;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                dst[lane + c * 16u] = final_acc[c] * inv_l;
            }
        }
    }
};

/// Prefill M>=1 Hybrid Attention (1 SIMD16 subgroup per (token, q_head) pair).
struct MgPrefillAttnKernel {
    static constexpr uint32_t kMaxDPerLane = 16u;

    const float* Q;         // [T, n_head, head_dim]
    const sycl::half* kv_k; // [kv_cap, n_kv_head, head_dim]
    const sycl::half* kv_v; // [kv_cap, n_kv_head, head_dim]
    float* out;             // [T, n_head, head_dim]
    uint32_t pos0;
    uint32_t T;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t head_dim;
    uint32_t window_size;
    uint32_t kv_cap;
    int32_t is_swa;
    float kq_scale;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t job = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (job >= T * n_head) return;

        const uint32_t t = job / n_head;
        const uint32_t qh = job % n_head;
        const uint32_t gqa = n_head / n_kv_head;
        const uint32_t kh = qh / gqa;

        const uint32_t pos_q = pos0 + t;
        const uint32_t total_len = pos_q + 1u;
        const uint32_t win_len = (is_swa && total_len > window_size) ? window_size : total_len;
        const uint32_t start_pos = total_len - win_len;

        const uint32_t d_per_lane = head_dim / 16u;
        float q_reg[kMaxDPerLane];
        float acc[kMaxDPerLane];
        const float* q_ptr = Q + (static_cast<size_t>(t) * n_head + qh) * head_dim;
        for (uint32_t c = 0u; c < d_per_lane; ++c) {
            q_reg[c] = q_ptr[lane + c * 16u];
            acc[c] = 0.0f;
        }

        float m_loc = -1e30f;
        float l_loc = 0.0f;
        const size_t kv_slot_stride = static_cast<size_t>(n_kv_head) * head_dim;

        for (uint32_t j = 0u; j < win_len; ++j) {
            const uint32_t abs_p = start_pos + j;
            const uint32_t slot = is_swa ? (abs_p % kv_cap) : abs_p;
            const sycl::half* k_ptr = kv_k + static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * head_dim;
            const sycl::half* v_ptr = kv_v + static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * head_dim;

            float dot = 0.0f;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                dot = sycl::fma(q_reg[c], static_cast<float>(k_ptr[lane + c * 16u]), dot);
            }
            dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            const float score = dot * kq_scale;

            const float m_new = sycl::fmax(m_loc, score);
            const float alpha = (l_loc > 0.0f) ? sycl::exp(m_loc - m_new) : 0.0f;
            const float p = sycl::exp(score - m_new);
            l_loc = l_loc * alpha + p;
            m_loc = m_new;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                acc[c] = sycl::fma(p, static_cast<float>(v_ptr[lane + c * 16u]), acc[c] * alpha);
            }
        }

        const float inv_l = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
        float* dst = out + (static_cast<size_t>(t) * n_head + qh) * head_dim;
        for (uint32_t c = 0u; c < d_per_lane; ++c) {
            dst[lane + c * 16u] = acc[c] * inv_l;
        }
    }
};

struct MgGatedAttnMulKernel {
    float* attn_out;
    const float* gate;
    size_t n;

    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const float s = 1.0f / (1.0f + sycl::exp(-gate[i]));
        attn_out[i] *= s;
    }
};

struct MgSwiGluKernel {
    const float* gate;
    const float* up;
    float* out;
    size_t n;

    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const float g = gate[i];
        const float silu = g / (1.0f + sycl::exp(-g));
        out[i] = silu * up[i];
    }
};

struct MgLogitScaleSoftcapKernel {
    float* logits;
    uint32_t vocab;
    float logit_scale;
    float softcap;

    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t i = static_cast<uint32_t>(it.get_global_id(0));
        if (i >= vocab) return;
        float v = logits[i] * logit_scale;
        if (softcap > 0.0f) {
            v = softcap * sycl::tanh(v / softcap);
        }
        logits[i] = v;
    }
};

} // namespace detail_mg_ops

inline void launch_mg_rmsnorm(sycl::queue& q, const float* x, const float* w, float* out,
                              uint32_t T, uint32_t D, float eps) {
    constexpr size_t wg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(16u), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * wg, wg),
                       detail_mg_ops::MgRmsNormKernel{x, w, out, T, D, eps, smem});
    });
}

inline void launch_mg_post_rmsnorm_residual_add(sycl::queue& q, const float* branch, const float* w,
                                                float* residual, uint32_t T, uint32_t D, float post_eps) {
    constexpr size_t wg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(16u), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * wg, wg),
                       detail_mg_ops::MgPostRmsNormResidualAddKernel{branch, w, residual, T, D, post_eps, smem});
    });
}

inline void launch_mg_qk_norm_rope_kv_write(sycl::queue& q,
                                            float* Q, float* K, const float* V,
                                            const float* q_norm_w, const float* k_norm_w,
                                            sycl::half* kv_k, sycl::half* kv_v,
                                            const uint32_t* d_pos, uint32_t pos0_imm,
                                            uint32_t T, uint32_t n_head, uint32_t n_kv_head, uint32_t head_dim,
                                            uint32_t kv_cap, bool is_swa, bool apply_rope,
                                            float rms_eps, float rope_theta) {
    constexpr size_t wg = 256u;
    const size_t total_sg = static_cast<size_t>(T) * (n_head + n_kv_head);
    const size_t gs = ((total_sg * 16u + wg - 1u) / wg) * wg;
    const float log_theta = std::log(rope_theta);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(gs, wg),
            detail_mg_ops::MgQkNormRopeKvWriteKernel{
                Q, K, V, q_norm_w, k_norm_w, kv_k, kv_v, d_pos, pos0_imm,
                T, n_head, n_kv_head, head_dim, kv_cap, is_swa ? 1 : 0, apply_rope ? 1 : 0, rms_eps, log_theta
            });
    });
}

inline void launch_mg_decode_attn_t1(sycl::queue& q,
                                     const float* Q, const sycl::half* kv_k, const sycl::half* kv_v,
                                     float* out, const uint32_t* d_pos, uint32_t pos_imm,
                                     uint32_t n_head, uint32_t n_kv_head, uint32_t head_dim,
                                     uint32_t window_size, uint32_t kv_cap, bool is_swa, float kq_scale) {
    using Ker = detail_mg_ops::MgDecodeAttnT1Kernel;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem_m(sycl::range<1>(Ker::kNSg), h);
        sycl::local_accessor<float, 1> smem_l(sycl::range<1>(Ker::kNSg), h);
        sycl::local_accessor<float, 1> smem_out(sycl::range<1>(static_cast<size_t>(Ker::kNSg) * head_dim), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_head) * Ker::kWg, Ker::kWg),
            Ker{Q, kv_k, kv_v, out, d_pos, pos_imm, n_head, n_kv_head, head_dim, window_size, kv_cap,
                is_swa ? 1 : 0, kq_scale, smem_m, smem_l, smem_out});
    });
}

inline void launch_mg_prefill_attn(sycl::queue& q,
                                   const float* Q, const sycl::half* kv_k, const sycl::half* kv_v,
                                   float* out, uint32_t pos0, uint32_t T,
                                   uint32_t n_head, uint32_t n_kv_head, uint32_t head_dim,
                                   uint32_t window_size, uint32_t kv_cap, bool is_swa, float kq_scale) {
    constexpr size_t wg = 256u;
    const size_t gs = ((static_cast<size_t>(T) * n_head * 16u + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(gs, wg),
            detail_mg_ops::MgPrefillAttnKernel{
                Q, kv_k, kv_v, out, pos0, T, n_head, n_kv_head, head_dim, window_size, kv_cap, is_swa ? 1 : 0, kq_scale
            });
    });
}

inline void launch_mg_gated_attn_mul(sycl::queue& q, float* attn_out, const float* gate, size_t n) {
    constexpr size_t wg = 256u;
    const size_t gs = ((n + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mg_ops::MgGatedAttnMulKernel{attn_out, gate, n});
    });
}

inline void launch_mg_swiglu(sycl::queue& q, const float* gate, const float* up, float* out, size_t n) {
    constexpr size_t wg = 256u;
    const size_t gs = ((n + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mg_ops::MgSwiGluKernel{gate, up, out, n});
    });
}

inline void launch_mg_logit_scale_softcap(sycl::queue& q, float* logits, uint32_t vocab,
                                          float logit_scale, float softcap) {
    constexpr size_t wg = 256u;
    const size_t gs = ((static_cast<size_t>(vocab) + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_mg_ops::MgLogitScaleSoftcapKernel{logits, vocab, logit_scale, softcap});
    });
}

} // namespace archi_mg::kernels
