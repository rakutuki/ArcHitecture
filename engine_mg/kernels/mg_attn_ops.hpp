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
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "architec_mg/mg_config.hpp"

#ifndef ARCHI_DEVICE_NOT_INTEL
#  define ARCHI_DEVICE_NOT_INTEL 0
#endif

namespace archi_mg::kernels {

inline bool mg_attn_device_supports_xmx_cached(const sycl::device& dev) noexcept {
    static sycl::device cached_dev;
    static bool cached_valid = false;
    static bool cached_ok = false;
    if (cached_valid && cached_dev == dev) return cached_ok;
    bool ok = false;
#if !ARCHI_DEVICE_NOT_INTEL
    bool disabled = false;
    if (const char* env = std::getenv("ARCHI_MG_DISABLE_XMX")) {
        if (env[0] == '1' && env[1] == '\0') disabled = true;
    }
    if (!disabled) {
        try {
            if (dev.is_gpu() && dev.get_info<sycl::info::device::vendor_id>() == 0x8086u) {
                const auto caps = dev.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
                for (const auto& c : caps) {
                    const uint32_t em = c.max_msize ? static_cast<uint32_t>(c.max_msize) : static_cast<uint32_t>(c.msize);
                    const uint32_t en = c.max_nsize ? static_cast<uint32_t>(c.max_nsize) : static_cast<uint32_t>(c.nsize);
                    const uint32_t ek = c.max_ksize ? static_cast<uint32_t>(c.max_ksize) : static_cast<uint32_t>(c.ksize);
                    if (c.atype == sycl::ext::oneapi::experimental::matrix::matrix_type::fp16 &&
                        c.btype == sycl::ext::oneapi::experimental::matrix::matrix_type::fp16 &&
                        c.ctype == sycl::ext::oneapi::experimental::matrix::matrix_type::fp32 &&
                        c.dtype == sycl::ext::oneapi::experimental::matrix::matrix_type::fp32 &&
                        em >= 8u && en >= 16u && ek >= 16u) {
                        ok = true;
                        break;
                    }
                }
            }
        } catch (...) {
            ok = false;
        }
    }
#endif
    cached_dev = dev;
    cached_valid = true;
    cached_ok = ok;
    return ok;
}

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
        if ((D & 3u) == 0u) {
            const uint32_t d4 = D >> 2;
            const auto* xt4 = reinterpret_cast<const sycl::float4*>(xt);
            for (uint32_t i = lid; i < d4; i += lsz) {
                const sycl::float4 v = xt4[i];
                sq = sycl::fma(v.x(), v.x(), sq);
                sq = sycl::fma(v.y(), v.y(), sq);
                sq = sycl::fma(v.z(), v.z(), sq);
                sq = sycl::fma(v.w(), v.w(), sq);
            }
        } else {
            for (uint32_t d = lid; d < D; d += lsz) {
                const float v = xt[d];
                sq = sycl::fma(v, v, sq);
            }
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
        if ((D & 3u) == 0u) {
            const uint32_t d4 = D >> 2;
            const auto* xt4 = reinterpret_cast<const sycl::float4*>(xt);
            auto* yt4 = reinterpret_cast<sycl::float4*>(yt);
            if (w) {
                const auto* w4 = reinterpret_cast<const sycl::float4*>(w);
                for (uint32_t i = lid; i < d4; i += lsz) {
                    const sycl::float4 xv = xt4[i];
                    const sycl::float4 wv = w4[i];
                    yt4[i] = sycl::float4(xv.x() * inv * wv.x(), xv.y() * inv * wv.y(),
                                          xv.z() * inv * wv.z(), xv.w() * inv * wv.w());
                }
            } else {
                for (uint32_t i = lid; i < d4; i += lsz) {
                    const sycl::float4 xv = xt4[i];
                    yt4[i] = sycl::float4(xv.x() * inv, xv.y() * inv, xv.z() * inv, xv.w() * inv);
                }
            }
        } else if (w) {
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
    const uint32_t* d_active_m; // optional device active token count (skip KV writes for t >= *d_active_m)
    uint32_t pos0_imm;
    uint32_t T;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t head_dim;
    uint32_t kv_cap;        // sliding_window for SWA, max_ctx for Global
    int32_t is_swa;
    int32_t apply_rope;
    int32_t rope_neox;      // 0 = Normal adjacent pairs (2p, 2p+1), 1 = NeoX split-half (p, p + hd/2)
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
        if (d_active_m != nullptr && t >= *d_active_m) return;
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

        // 2. Apply norm weight & optional Normal/NeoX RoPE + optional KV write (kv_k/kv_v may be nullptr for draft block)
        const uint32_t half_hd = head_dim >> 1;
        const uint32_t slot = is_swa ? (pos % kv_cap) : pos;
        const uint32_t kh = is_q ? 0u : (h_idx - n_head);
        const bool write_kv = (!is_q && kv_k != nullptr && kv_v != nullptr);
        sycl::half* dst_k = write_kv ? (kv_k + (static_cast<size_t>(slot) * n_kv_head + kh) * head_dim) : nullptr;
        sycl::half* dst_v = write_kv ? (kv_v + (static_cast<size_t>(slot) * n_kv_head + kh) * head_dim) : nullptr;
        const float* src_v = write_kv ? (V + (static_cast<size_t>(t) * n_kv_head + kh) * head_dim) : nullptr;

        for (uint32_t p = lane; p < half_hd; p += 16u) {
            const uint32_t d0 = rope_neox ? p : (p * 2u);
            const uint32_t d1 = rope_neox ? (p + half_hd) : (d0 + 1u);
            const float nw0 = nw ? nw[d0] : 1.0f;
            const float nw1 = nw ? nw[d1] : 1.0f;
            float x0 = vec[d0] * inv * nw0;
            float x1 = vec[d1] * inv * nw1;
            if (apply_rope) {
                const float exp_arg = -(static_cast<float>(p * 2u) / static_cast<float>(head_dim)) * log_rope_theta;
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
            if (write_kv) {
                dst_k[d0] = static_cast<sycl::half>(x0);
                dst_k[d1] = static_cast<sycl::half>(x1);
                dst_v[d0] = static_cast<sycl::half>(src_v[d0]);
                dst_v[d1] = static_cast<sycl::half>(src_v[d1]);
            }
        }
    }
};

/// Decode M=1 GQA-Shared Split-K Hybrid Attention (Stage 1):
/// 1 WG = 256 threads = 16 subgroups shares ONE KV-head block of BK=16 tokens in SLM across up to 16 Q-heads
/// (16x reduction in KV cache HBM traffic for 16:1 GQA!), parallelized over `n_splits` KV partitions.
/// Reads device `d_pos` pointer -> 100% SYCL Command Graph Zero-Doorbell capture safe.
struct MgDecodeAttnGqaSplitKernel {
    static constexpr uint32_t kNSg = 16u;
    static constexpr uint32_t kWg = kNSg * 16u; // 256
    static constexpr uint32_t kBk = 16u;
    static constexpr uint32_t kMaxDPerLane = 16u;

    const float* Q;         // [n_head, head_dim]
    const sycl::half* kv_k; // [kv_cap, n_kv_head, head_dim]
    const sycl::half* kv_v; // [kv_cap, n_kv_head, head_dim]
    float* split_m;         // [n_head, n_splits]
    float* split_l;         // [n_head, n_splits]
    float* split_o;         // [n_head, n_splits, head_dim]
    const uint32_t* d_pos;
    uint32_t pos_imm;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t head_dim;
    uint32_t window_size;
    uint32_t kv_cap;
    uint32_t n_splits;
    int32_t is_swa;
    float kq_scale;
    sycl::local_accessor<sycl::half, 1> smem_k; // [kBk * head_dim]
    sycl::local_accessor<sycl::half, 1> smem_v; // [kBk * head_dim]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));

        const uint32_t gqa = n_head / n_kv_head;
        const uint32_t q_blocks = (gqa + kNSg - 1u) / kNSg;
        const uint32_t g = static_cast<uint32_t>(it.get_group(0));
        const uint32_t sp = g % n_splits;
        const uint32_t tmp_g = g / n_splits;
        const uint32_t qb = tmp_g % q_blocks;
        const uint32_t kh = tmp_g / q_blocks;
        if (kh >= n_kv_head) return;

        const uint32_t q_local = qb * kNSg + sg_id;
        const bool q_valid = (q_local < gqa);
        const uint32_t qh = kh * gqa + q_local;

        const uint32_t pos = d_pos ? *d_pos : pos_imm;
        const uint32_t total_len = pos + 1u;
        const uint32_t win_len = (is_swa && total_len > window_size) ? window_size : total_len;
        const uint32_t start_pos = total_len - win_len;

        const uint32_t j_begin = (win_len * sp) / n_splits;
        const uint32_t j_end = (win_len * (sp + 1u)) / n_splits;

        const uint32_t d_per_lane = head_dim / 16u;
        float q_reg[kMaxDPerLane];
        float acc[kMaxDPerLane];
        if (q_valid) {
            const float* q_ptr = Q + static_cast<size_t>(qh) * head_dim;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                q_reg[c] = q_ptr[lane + c * 16u];
                acc[c] = 0.0f;
            }
        } else {
            for (uint32_t c = 0u; c < d_per_lane; ++c) { q_reg[c] = 0.0f; acc[c] = 0.0f; }
        }

        float m_loc = -1e30f;
        float l_loc = 0.0f;
        const size_t kv_slot_stride = static_cast<size_t>(n_kv_head) * head_dim;

        for (uint32_t j0 = j_begin; j0 < j_end; j0 += kBk) {
            const uint32_t chunk = (j0 + kBk <= j_end) ? kBk : (j_end - j0);
            const uint32_t total_el = chunk * head_dim;
            // Cooperative vectorized load of K/V tile [chunk, head_dim] into SLM
            if ((head_dim & 7u) == 0u) {
                const uint32_t vecs_per_tok = head_dim >> 3;
                const uint32_t total_vecs = chunk * vecs_per_tok;
                for (uint32_t vi = lid; vi < total_vecs; vi += kWg) {
                    const uint32_t tk = vi / vecs_per_tok;
                    const uint32_t dv = (vi % vecs_per_tok) << 3;
                    const uint32_t abs_p = start_pos + j0 + tk;
                    const uint32_t slot = is_swa ? (abs_p % kv_cap) : abs_p;
                    const size_t off = static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * head_dim + dv;
                    *reinterpret_cast<sycl::uint4*>(&smem_k[static_cast<size_t>(tk) * head_dim + dv]) =
                        *reinterpret_cast<const sycl::uint4*>(kv_k + off);
                    *reinterpret_cast<sycl::uint4*>(&smem_v[static_cast<size_t>(tk) * head_dim + dv]) =
                        *reinterpret_cast<const sycl::uint4*>(kv_v + off);
                }
            } else {
                for (uint32_t idx = lid; idx < total_el; idx += kWg) {
                    const uint32_t tk = idx / head_dim;
                    const uint32_t dv = idx % head_dim;
                    const uint32_t abs_p = start_pos + j0 + tk;
                    const uint32_t slot = is_swa ? (abs_p % kv_cap) : abs_p;
                    const size_t off = static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * head_dim + dv;
                    smem_k[idx] = kv_k[off];
                    smem_v[idx] = kv_v[off];
                }
            }
            sycl::group_barrier(grp);

            if (q_valid) {
                constexpr float kLog2E = 1.4426950408889634f;
                const float kq_log2 = kq_scale * kLog2E;
                float scores[kBk];
                float m_blk = -1e30f;
                for (uint32_t tk = 0u; tk < chunk; ++tk) {
                    const sycl::half* kp = &smem_k[static_cast<size_t>(tk) * head_dim];
                    float dot = 0.0f;
                    for (uint32_t c = 0u; c < d_per_lane; ++c) {
                        dot = sycl::fma(q_reg[c], static_cast<float>(kp[lane + c * 16u]), dot);
                    }
                    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    const float sc = dot * kq_log2;
                    scores[tk] = sc;
                    m_blk = sycl::fmax(m_blk, sc);
                }
                const float m_new = sycl::fmax(m_loc, m_blk);
                const float alpha = (l_loc > 0.0f) ? sycl::native::exp2(m_loc - m_new) : 0.0f;
                l_loc *= alpha;
                for (uint32_t c = 0u; c < d_per_lane; ++c) acc[c] *= alpha;
                m_loc = m_new;
                for (uint32_t tk = 0u; tk < chunk; ++tk) {
                    const float p = sycl::native::exp2(scores[tk] - m_new);
                    l_loc += p;
                    const sycl::half* vp = &smem_v[static_cast<size_t>(tk) * head_dim];
                    for (uint32_t c = 0u; c < d_per_lane; ++c) {
                        acc[c] = sycl::fma(p, static_cast<float>(vp[lane + c * 16u]), acc[c]);
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        if (q_valid) {
            const size_t sidx = static_cast<size_t>(qh) * n_splits + sp;
            if (lane == 0u) {
                split_m[sidx] = m_loc;
                split_l[sidx] = l_loc;
            }
            float* dst_o = split_o + sidx * head_dim;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                dst_o[lane + c * 16u] = acc[c];
            }
        }
    }
};

/// Decode M=1 Split-K Merge Kernel (Stage 2: 1 SIMD16 subgroup per Q-head, ~2 microseconds).
struct MgDecodeAttnGqaMergeKernel {
    static constexpr uint32_t kMaxDPerLane = 16u;

    const float* split_m; // [n_head, n_splits]
    const float* split_l; // [n_head, n_splits]
    const float* split_o; // [n_head, n_splits, head_dim]
    float* out;           // [n_head, head_dim]
    uint32_t n_head;
    uint32_t n_splits;
    uint32_t head_dim;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t qh = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (qh >= n_head) return;

        const uint32_t d_per_lane = head_dim / 16u;
        float m_all = -1e30f;
        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            const size_t idx = static_cast<size_t>(qh) * n_splits + sp;
            if (split_l[idx] > 0.0f) m_all = sycl::fmax(m_all, split_m[idx]);
        }
        float l_all = 0.0f;
        float acc[kMaxDPerLane];
        for (uint32_t c = 0u; c < d_per_lane; ++c) acc[c] = 0.0f;

        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            const size_t idx = static_cast<size_t>(qh) * n_splits + sp;
            const float ls = split_l[idx];
            if (ls <= 0.0f) continue;
            const float w = sycl::native::exp2(split_m[idx] - m_all);
            l_all += w * ls;
            const float* so = split_o + idx * head_dim;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                acc[c] = sycl::fma(w, so[lane + c * 16u], acc[c]);
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* dst = out + static_cast<size_t>(qh) * head_dim;
        for (uint32_t c = 0u; c < d_per_lane; ++c) {
            dst[lane + c * 16u] = acc[c] * inv_l;
        }
    }
};

/// Single-stage Decode M=1 Hybrid Attention (used by selftest when no Split-K scratch buffer is supplied).
struct MgDecodeAttnT1Kernel {
    static constexpr uint32_t kNSg = 16u;
    static constexpr uint32_t kWg = kNSg * 16u; // 256
    static constexpr uint32_t kMaxDPerLane = 16u;

    const float* Q;
    const sycl::half* kv_k;
    const sycl::half* kv_v;
    float* out;
    const uint32_t* d_pos;
    uint32_t pos_imm;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t head_dim;
    uint32_t window_size;
    uint32_t kv_cap;
    int32_t is_swa;
    float kq_scale;
    sycl::local_accessor<float, 1> smem_m;
    sycl::local_accessor<float, 1> smem_l;
    sycl::local_accessor<float, 1> smem_out;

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
        for (uint32_t c = 0u; c < d_per_lane; ++c) s_o[lane + c * 16u] = acc[c];
        sycl::group_barrier(grp);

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
            for (uint32_t c = 0u; c < d_per_lane; ++c) dst[lane + c * 16u] = final_acc[c] * inv_l;
        }
    }
};

/// Prefill M>=1 FlashAttention-2 Tiled + GQA 16:1 Shared Hybrid Attention:
/// 1 WG = 256 threads = 16 subgroups shares ONE SLM KV block (BK=16 tokens = 8 KiB) across
/// (QT=4 query tokens x up to 16 Q-heads = 64 queries per WG) -> 64x reduction in KV HBM traffic!
struct MgPrefillAttnKernel {
    static constexpr uint32_t kNSg = 16u;
    static constexpr uint32_t kWg = kNSg * 16u; // 256
    static constexpr uint32_t kQt = 4u;
    static constexpr uint32_t kBk = 16u;
    static constexpr uint32_t kMaxDPerLane = 8u; // head_dim <= 128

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
    sycl::local_accessor<sycl::half, 1> smem_k; // [kBk * head_dim]
    sycl::local_accessor<sycl::half, 1> smem_v; // [kBk * head_dim]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));

        const uint32_t gqa = n_head / n_kv_head;
        const uint32_t q_blocks = (gqa + kNSg - 1u) / kNSg;
        const uint32_t t_blocks = (T + kQt - 1u) / kQt;
        const uint32_t g = static_cast<uint32_t>(it.get_group(0));
        const uint32_t tb = g % t_blocks;
        const uint32_t tmp_g = g / t_blocks;
        const uint32_t qb = tmp_g % q_blocks;
        const uint32_t kh = tmp_g / q_blocks;
        if (kh >= n_kv_head) return;

        const uint32_t q_local = qb * kNSg + sg_id;
        const bool q_valid = (q_local < gqa);
        const uint32_t qh = kh * gqa + q_local;
        const uint32_t t_base = tb * kQt;
        const uint32_t t_cnt = (t_base + kQt <= T) ? kQt : (T - t_base);

        const uint32_t d_per_lane = head_dim / 16u;
        float q_reg[kQt][kMaxDPerLane];
        float acc[kQt][kMaxDPerLane];
        float m_loc[kQt];
        float l_loc[kQt];
        uint32_t pos_q[kQt];
        uint32_t start_q[kQt];

        for (uint32_t qt = 0u; qt < kQt; ++qt) {
            m_loc[qt] = -1e30f;
            l_loc[qt] = 0.0f;
            pos_q[qt] = pos0 + t_base + qt;
            const uint32_t tot = pos_q[qt] + 1u;
            start_q[qt] = (is_swa && tot > window_size) ? (tot - window_size) : 0u;
            if (q_valid && qt < t_cnt) {
                const float* qp = Q + (static_cast<size_t>(t_base + qt) * n_head + qh) * head_dim;
                for (uint32_t c = 0u; c < d_per_lane; ++c) {
                    q_reg[qt][c] = qp[lane + c * 16u];
                    acc[qt][c] = 0.0f;
                }
            } else {
                for (uint32_t c = 0u; c < d_per_lane; ++c) {
                    q_reg[qt][c] = 0.0f;
                    acc[qt][c] = 0.0f;
                }
            }
        }

        const uint32_t kv_begin = start_q[0];
        const uint32_t kv_end = pos0 + t_base + t_cnt; // exclusive
        const size_t kv_slot_stride = static_cast<size_t>(n_kv_head) * head_dim;

        for (uint32_t p0 = kv_begin; p0 < kv_end; p0 += kBk) {
            const uint32_t chunk = (p0 + kBk <= kv_end) ? kBk : (kv_end - p0);
            if ((head_dim & 7u) == 0u) {
                const uint32_t vecs_per_tok = head_dim >> 3;
                const uint32_t total_vecs = chunk * vecs_per_tok;
                for (uint32_t vi = lid; vi < total_vecs; vi += kWg) {
                    const uint32_t tk = vi / vecs_per_tok;
                    const uint32_t dv = (vi % vecs_per_tok) << 3;
                    const uint32_t abs_p = p0 + tk;
                    const uint32_t slot = is_swa ? (abs_p % kv_cap) : abs_p;
                    const size_t off = static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * head_dim + dv;
                    *reinterpret_cast<sycl::uint4*>(&smem_k[static_cast<size_t>(tk) * head_dim + dv]) =
                        *reinterpret_cast<const sycl::uint4*>(kv_k + off);
                    *reinterpret_cast<sycl::uint4*>(&smem_v[static_cast<size_t>(tk) * head_dim + dv]) =
                        *reinterpret_cast<const sycl::uint4*>(kv_v + off);
                }
            } else {
                const uint32_t total_el = chunk * head_dim;
                for (uint32_t idx = lid; idx < total_el; idx += kWg) {
                    const uint32_t tk = idx / head_dim;
                    const uint32_t dv = idx % head_dim;
                    const uint32_t abs_p = p0 + tk;
                    const uint32_t slot = is_swa ? (abs_p % kv_cap) : abs_p;
                    const size_t off = static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * head_dim + dv;
                    smem_k[idx] = kv_k[off];
                    smem_v[idx] = kv_v[off];
                }
            }
            sycl::group_barrier(grp);

            if (q_valid) {
                constexpr float kLog2E = 1.4426950408889634f;
                const float kq_log2 = kq_scale * kLog2E;
                const bool full_unmasked = (t_cnt == kQt) && (p0 >= start_q[kQt - 1u]) && (p0 + chunk - 1u <= pos_q[0]);

                float scores[kQt][kBk];
                float m_blk[kQt];
                for (uint32_t qt = 0u; qt < kQt; ++qt) m_blk[qt] = -1e30f;

                if (full_unmasked) {
                    for (uint32_t tk = 0u; tk < chunk; ++tk) {
                        const sycl::half* kp = &smem_k[static_cast<size_t>(tk) * head_dim];
                        float k_reg[kMaxDPerLane];
                        for (uint32_t c = 0u; c < d_per_lane; ++c) k_reg[c] = static_cast<float>(kp[lane + c * 16u]);
#pragma unroll
                        for (uint32_t qt = 0u; qt < kQt; ++qt) {
                            float dot = 0.0f;
                            for (uint32_t c = 0u; c < d_per_lane; ++c) dot = sycl::fma(q_reg[qt][c], k_reg[c], dot);
                            dot += sycl::permute_group_by_xor(sg, dot, 8);
                            dot += sycl::permute_group_by_xor(sg, dot, 4);
                            dot += sycl::permute_group_by_xor(sg, dot, 2);
                            dot += sycl::permute_group_by_xor(sg, dot, 1);
                            const float sc = dot * kq_log2;
                            scores[qt][tk] = sc;
                            m_blk[qt] = sycl::fmax(m_blk[qt], sc);
                        }
                    }
#pragma unroll
                    for (uint32_t qt = 0u; qt < kQt; ++qt) {
                        const float m_new = sycl::fmax(m_loc[qt], m_blk[qt]);
                        const float alpha = (l_loc[qt] > 0.0f) ? sycl::native::exp2(m_loc[qt] - m_new) : 0.0f;
                        l_loc[qt] *= alpha;
                        for (uint32_t c = 0u; c < d_per_lane; ++c) acc[qt][c] *= alpha;
                        m_loc[qt] = m_new;
                    }
                    for (uint32_t tk = 0u; tk < chunk; ++tk) {
                        const sycl::half* vp = &smem_v[static_cast<size_t>(tk) * head_dim];
                        float v_reg[kMaxDPerLane];
                        for (uint32_t c = 0u; c < d_per_lane; ++c) v_reg[c] = static_cast<float>(vp[lane + c * 16u]);
#pragma unroll
                        for (uint32_t qt = 0u; qt < kQt; ++qt) {
                            const float p = sycl::native::exp2(scores[qt][tk] - m_loc[qt]);
                            l_loc[qt] += p;
                            for (uint32_t c = 0u; c < d_per_lane; ++c) acc[qt][c] = sycl::fma(p, v_reg[c], acc[qt][c]);
                        }
                    }
                } else {
                    for (uint32_t tk = 0u; tk < chunk; ++tk) {
                        const uint32_t abs_p = p0 + tk;
                        const sycl::half* kp = &smem_k[static_cast<size_t>(tk) * head_dim];
                        float k_reg[kMaxDPerLane];
                        for (uint32_t c = 0u; c < d_per_lane; ++c) k_reg[c] = static_cast<float>(kp[lane + c * 16u]);
                        for (uint32_t qt = 0u; qt < t_cnt; ++qt) {
                            if (abs_p < start_q[qt] || abs_p > pos_q[qt]) {
                                scores[qt][tk] = -1e30f;
                                continue;
                            }
                            float dot = 0.0f;
                            for (uint32_t c = 0u; c < d_per_lane; ++c) dot = sycl::fma(q_reg[qt][c], k_reg[c], dot);
                            dot += sycl::permute_group_by_xor(sg, dot, 8);
                            dot += sycl::permute_group_by_xor(sg, dot, 4);
                            dot += sycl::permute_group_by_xor(sg, dot, 2);
                            dot += sycl::permute_group_by_xor(sg, dot, 1);
                            const float sc = dot * kq_log2;
                            scores[qt][tk] = sc;
                            m_blk[qt] = sycl::fmax(m_blk[qt], sc);
                        }
                    }
                    for (uint32_t qt = 0u; qt < t_cnt; ++qt) {
                        if (m_blk[qt] <= -1e29f) continue;
                        const float m_new = sycl::fmax(m_loc[qt], m_blk[qt]);
                        const float alpha = (l_loc[qt] > 0.0f) ? sycl::native::exp2(m_loc[qt] - m_new) : 0.0f;
                        l_loc[qt] *= alpha;
                        for (uint32_t c = 0u; c < d_per_lane; ++c) acc[qt][c] *= alpha;
                        m_loc[qt] = m_new;
                    }
                    for (uint32_t tk = 0u; tk < chunk; ++tk) {
                        const sycl::half* vp = &smem_v[static_cast<size_t>(tk) * head_dim];
                        float v_reg[kMaxDPerLane];
                        for (uint32_t c = 0u; c < d_per_lane; ++c) v_reg[c] = static_cast<float>(vp[lane + c * 16u]);
                        for (uint32_t qt = 0u; qt < t_cnt; ++qt) {
                            const float sc = scores[qt][tk];
                            if (sc <= -1e29f) continue;
                            const float p = sycl::native::exp2(sc - m_loc[qt]);
                            l_loc[qt] += p;
                            for (uint32_t c = 0u; c < d_per_lane; ++c) acc[qt][c] = sycl::fma(p, v_reg[c], acc[qt][c]);
                        }
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        if (q_valid) {
            for (uint32_t qt = 0u; qt < t_cnt; ++qt) {
                const float inv_l = (l_loc[qt] > 0.0f) ? (1.0f / l_loc[qt]) : 0.0f;
                float* dst = out + (static_cast<size_t>(t_base + qt) * n_head + qh) * head_dim;
                for (uint32_t c = 0u; c < d_per_lane; ++c) {
                    dst[lane + c * 16u] = acc[qt][c] * inv_l;
                }
            }
        }
    }
};

/// Compile-time head_dim == 128 specialized Decode M=1 GQA-Shared Split-K Hybrid Attention (Stage 1):
/// Zero register spill (DPerLane == 8 compile-time constant + #pragma unroll), BK=32 halves barriers,
/// local_space-only barriers, and XOR-butterfly reductions for ~350+ GB/s on B70.
struct MgDecodeAttnGqaSplitHd128Kernel {
    static constexpr uint32_t kNSg = 16u;
    static constexpr uint32_t kWg = kNSg * 16u; // 256
    static constexpr uint32_t kBk = 32u;
    static constexpr uint32_t kHD = 128u;
    static constexpr uint32_t kDPerLane = 8u;

    const float* Q;         // [n_head, 128]
    const sycl::half* kv_k; // [kv_cap, n_kv_head, 128]
    const sycl::half* kv_v; // [kv_cap, n_kv_head, 128]
    float* split_m;         // [n_head, n_splits]
    float* split_l;         // [n_head, n_splits]
    float* split_o;         // [n_head, n_splits, 128]
    const uint32_t* d_pos;
    uint32_t pos_imm;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t window_size;
    uint32_t kv_cap;
    uint32_t n_splits;
    int32_t is_swa;
    float kq_scale;
    sycl::local_accessor<sycl::half, 1> smem_k; // [kBk * 128]
    sycl::local_accessor<sycl::half, 1> smem_v; // [kBk * 128]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));

        const uint32_t gqa = n_head / n_kv_head;
        const uint32_t q_blocks = (gqa + kNSg - 1u) / kNSg;
        const uint32_t g = static_cast<uint32_t>(it.get_group(0));
        const uint32_t sp = g % n_splits;
        const uint32_t tmp_g = g / n_splits;
        const uint32_t qb = tmp_g % q_blocks;
        const uint32_t kh = tmp_g / q_blocks;
        if (kh >= n_kv_head) return;

        const uint32_t q_local = qb * kNSg + sg_id;
        const bool q_valid = (q_local < gqa);
        const uint32_t qh = kh * gqa + q_local;

        const uint32_t pos = d_pos ? *d_pos : pos_imm;
        const uint32_t total_len = pos + 1u;
        const uint32_t win_len = (is_swa && total_len > window_size) ? window_size : total_len;
        const uint32_t start_pos = total_len - win_len;

        const uint32_t j_begin = (win_len * sp) / n_splits;
        const uint32_t j_end = (win_len * (sp + 1u)) / n_splits;

        float q_reg[kDPerLane];
        float acc[kDPerLane];
        if (q_valid) {
            const float* q_ptr = Q + static_cast<size_t>(qh) * kHD;
#pragma unroll
            for (uint32_t c = 0u; c < kDPerLane; ++c) {
                q_reg[c] = q_ptr[lane + c * 16u];
                acc[c] = 0.0f;
            }
        } else {
#pragma unroll
            for (uint32_t c = 0u; c < kDPerLane; ++c) { q_reg[c] = 0.0f; acc[c] = 0.0f; }
        }

        float m_loc = -1e30f;
        float l_loc = 0.0f;
        const size_t kv_slot_stride = static_cast<size_t>(n_kv_head) * kHD;
        constexpr float kLog2E = 1.4426950408889634f;
        const float kq_log2 = kq_scale * kLog2E;

        for (uint32_t j0 = j_begin; j0 < j_end; j0 += kBk) {
            const uint32_t chunk = (j0 + kBk <= j_end) ? kBk : (j_end - j0);
            // 16 uint4 loads per token (16 * 8 half = 128 half) -> 256 threads load 16 tokens per iteration (2 iterations for BK=32)
            const uint32_t total_vecs = chunk << 4;
            for (uint32_t vi = lid; vi < total_vecs; vi += kWg) {
                const uint32_t tk = vi >> 4;
                const uint32_t dv = (vi & 15u) << 3;
                const uint32_t abs_p = start_pos + j0 + tk;
                const uint32_t slot = is_swa ? (abs_p % kv_cap) : abs_p;
                const size_t off = static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * kHD + dv;
                *reinterpret_cast<sycl::uint4*>(&smem_k[static_cast<size_t>(tk) * kHD + dv]) =
                    *reinterpret_cast<const sycl::uint4*>(kv_k + off);
                *reinterpret_cast<sycl::uint4*>(&smem_v[static_cast<size_t>(tk) * kHD + dv]) =
                    *reinterpret_cast<const sycl::uint4*>(kv_v + off);
            }
            it.barrier(sycl::access::fence_space::local_space);

            if (q_valid) {
                float scores[kBk];
                float m_blk = -1e30f;
                for (uint32_t tk = 0u; tk < chunk; ++tk) {
                    const sycl::half* kp = &smem_k[static_cast<size_t>(tk) * kHD];
                    float dot = 0.0f;
#pragma unroll
                    for (uint32_t c = 0u; c < kDPerLane; ++c) {
                        dot = sycl::fma(q_reg[c], static_cast<float>(kp[lane + c * 16u]), dot);
                    }
                    dot += sycl::permute_group_by_xor(sg, dot, 8);
                    dot += sycl::permute_group_by_xor(sg, dot, 4);
                    dot += sycl::permute_group_by_xor(sg, dot, 2);
                    dot += sycl::permute_group_by_xor(sg, dot, 1);
                    const float sc = dot * kq_log2;
                    scores[tk] = sc;
                    m_blk = sycl::fmax(m_blk, sc);
                }
                const float m_new = sycl::fmax(m_loc, m_blk);
                const float alpha = (l_loc > 0.0f) ? sycl::native::exp2(m_loc - m_new) : 0.0f;
                l_loc *= alpha;
#pragma unroll
                for (uint32_t c = 0u; c < kDPerLane; ++c) acc[c] *= alpha;
                m_loc = m_new;
                for (uint32_t tk = 0u; tk < chunk; ++tk) {
                    const float p = sycl::native::exp2(scores[tk] - m_new);
                    l_loc += p;
                    const sycl::half* vp = &smem_v[static_cast<size_t>(tk) * kHD];
#pragma unroll
                    for (uint32_t c = 0u; c < kDPerLane; ++c) {
                        acc[c] = sycl::fma(p, static_cast<float>(vp[lane + c * 16u]), acc[c]);
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        if (q_valid) {
            const size_t sidx = static_cast<size_t>(qh) * n_splits + sp;
            if (lane == 0u) {
                split_m[sidx] = m_loc;
                split_l[sidx] = l_loc;
            }
            float* dst_o = split_o + sidx * kHD;
#pragma unroll
            for (uint32_t c = 0u; c < kDPerLane; ++c) {
                dst_o[lane + c * 16u] = acc[c];
            }
        }
    }
};

/// Compile-time head_dim == 128 specialized Split-K Merge Kernel (Stage 2, zero spill).
struct MgDecodeAttnGqaMergeHd128Kernel {
    static constexpr uint32_t kHD = 128u;
    static constexpr uint32_t kDPerLane = 8u;

    const float* split_m;
    const float* split_l;
    const float* split_o;
    float* out;
    uint32_t n_head;
    uint32_t n_splits;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t qh = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (qh >= n_head) return;

        float m_all = -1e30f;
        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            const size_t idx = static_cast<size_t>(qh) * n_splits + sp;
            if (split_l[idx] > 0.0f) m_all = sycl::fmax(m_all, split_m[idx]);
        }
        float l_all = 0.0f;
        float acc[kDPerLane];
#pragma unroll
        for (uint32_t c = 0u; c < kDPerLane; ++c) acc[c] = 0.0f;

        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            const size_t idx = static_cast<size_t>(qh) * n_splits + sp;
            const float ls = split_l[idx];
            if (ls <= 0.0f) continue;
            const float w = sycl::native::exp2(split_m[idx] - m_all);
            l_all += w * ls;
            const float* so = split_o + idx * kHD;
#pragma unroll
            for (uint32_t c = 0u; c < kDPerLane; ++c) {
                acc[c] = sycl::fma(w, so[lane + c * 16u], acc[c]);
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* dst = out + static_cast<size_t>(qh) * kHD;
#pragma unroll
        for (uint32_t c = 0u; c < kDPerLane; ++c) {
            dst[lane + c * 16u] = acc[c] * inv_l;
        }
    }
};

/// Multi-Token M<=8 Speculative Verify Split-K Hybrid Attention (head_dim == 128, 0-ULP identical per token to M=1!):
/// Each token t in [0, *d_active_m) runs the EXACT same Split-K partition and Online Softmax as
/// MgDecodeAttnGqaSplitHd128Kernel at pos_t = *d_pos + t -> 100% deterministic parity with M=1 decode
/// and single fixed M=8 SYCL Command Graph reuse (inactive tail columns t >= *d_active_m return immediately).
struct MgVerifyAttnGqaSplitHd128Kernel {
    static constexpr uint32_t kNSg = 16u;
    static constexpr uint32_t kWg = kNSg * 16u; // 256
    static constexpr uint32_t kBk = 32u;
    static constexpr uint32_t kHD = 128u;
    static constexpr uint32_t kDPerLane = 8u;

    const float* Q;         // [T, n_head, 128]
    const sycl::half* kv_k; // [kv_cap, n_kv_head, 128]
    const sycl::half* kv_v; // [kv_cap, n_kv_head, 128]
    float* split_m;         // [T, n_head, n_splits]
    float* split_l;         // [T, n_head, n_splits]
    float* split_o;         // [T, n_head, n_splits, 128]
    const uint32_t* d_pos;
    const uint32_t* d_active_m;
    uint32_t pos_imm;
    uint32_t T;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t window_size;
    uint32_t kv_cap;
    uint32_t n_splits;
    int32_t is_swa;
    float kq_scale;
    sycl::local_accessor<sycl::half, 1> smem_k; // [kBk * 128]
    sycl::local_accessor<sycl::half, 1> smem_v; // [kBk * 128]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));

        const uint32_t gqa = n_head / n_kv_head;
        const uint32_t q_blocks = (gqa + kNSg - 1u) / kNSg;
        const uint32_t wg_per_tok = n_kv_head * q_blocks * n_splits;
        const uint32_t g_all = static_cast<uint32_t>(it.get_group(0));
        const uint32_t t = g_all / wg_per_tok;
        if (t >= T) return;
        if (d_active_m != nullptr && t >= *d_active_m) return;

        const uint32_t g = g_all % wg_per_tok;
        const uint32_t sp = g % n_splits;
        const uint32_t tmp_g = g / n_splits;
        const uint32_t qb = tmp_g % q_blocks;
        const uint32_t kh = tmp_g / q_blocks;
        if (kh >= n_kv_head) return;

        const uint32_t q_local = qb * kNSg + sg_id;
        const bool q_valid = (q_local < gqa);
        const uint32_t qh = kh * gqa + q_local;

        const uint32_t pos = (d_pos ? *d_pos : pos_imm) + t;
        const uint32_t total_len = pos + 1u;
        const uint32_t win_len = (is_swa && total_len > window_size) ? window_size : total_len;
        const uint32_t start_pos = total_len - win_len;

        const uint32_t j_begin = (win_len * sp) / n_splits;
        const uint32_t j_end = (win_len * (sp + 1u)) / n_splits;

        float q_reg[kDPerLane];
        float acc[kDPerLane];
        if (q_valid) {
            const float* q_ptr = Q + (static_cast<size_t>(t) * n_head + qh) * kHD;
#pragma unroll
            for (uint32_t c = 0u; c < kDPerLane; ++c) {
                q_reg[c] = q_ptr[lane + c * 16u];
                acc[c] = 0.0f;
            }
        } else {
#pragma unroll
            for (uint32_t c = 0u; c < kDPerLane; ++c) { q_reg[c] = 0.0f; acc[c] = 0.0f; }
        }

        float m_loc = -1e30f;
        float l_loc = 0.0f;
        const size_t kv_slot_stride = static_cast<size_t>(n_kv_head) * kHD;
        constexpr float kLog2E = 1.4426950408889634f;
        const float kq_log2 = kq_scale * kLog2E;

        for (uint32_t j0 = j_begin; j0 < j_end; j0 += kBk) {
            const uint32_t chunk = (j0 + kBk <= j_end) ? kBk : (j_end - j0);
            const uint32_t total_vecs = chunk << 4;
            for (uint32_t vi = lid; vi < total_vecs; vi += kWg) {
                const uint32_t tk = vi >> 4;
                const uint32_t dv = (vi & 15u) << 3;
                const uint32_t abs_p = start_pos + j0 + tk;
                const uint32_t slot = is_swa ? (abs_p % kv_cap) : abs_p;
                const size_t off = static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * kHD + dv;
                *reinterpret_cast<sycl::uint4*>(&smem_k[static_cast<size_t>(tk) * kHD + dv]) =
                    *reinterpret_cast<const sycl::uint4*>(kv_k + off);
                *reinterpret_cast<sycl::uint4*>(&smem_v[static_cast<size_t>(tk) * kHD + dv]) =
                    *reinterpret_cast<const sycl::uint4*>(kv_v + off);
            }
            it.barrier(sycl::access::fence_space::local_space);

            if (q_valid) {
                float scores[kBk];
                float m_blk = -1e30f;
                for (uint32_t tk = 0u; tk < chunk; ++tk) {
                    const sycl::half* kp = &smem_k[static_cast<size_t>(tk) * kHD];
                    float dot = 0.0f;
#pragma unroll
                    for (uint32_t c = 0u; c < kDPerLane; ++c) {
                        dot = sycl::fma(q_reg[c], static_cast<float>(kp[lane + c * 16u]), dot);
                    }
                    dot += sycl::permute_group_by_xor(sg, dot, 8);
                    dot += sycl::permute_group_by_xor(sg, dot, 4);
                    dot += sycl::permute_group_by_xor(sg, dot, 2);
                    dot += sycl::permute_group_by_xor(sg, dot, 1);
                    const float sc = dot * kq_log2;
                    scores[tk] = sc;
                    m_blk = sycl::fmax(m_blk, sc);
                }
                const float m_new = sycl::fmax(m_loc, m_blk);
                const float alpha = (l_loc > 0.0f) ? sycl::native::exp2(m_loc - m_new) : 0.0f;
                l_loc *= alpha;
#pragma unroll
                for (uint32_t c = 0u; c < kDPerLane; ++c) acc[c] *= alpha;
                m_loc = m_new;
                for (uint32_t tk = 0u; tk < chunk; ++tk) {
                    const float p = sycl::native::exp2(scores[tk] - m_new);
                    l_loc += p;
                    const sycl::half* vp = &smem_v[static_cast<size_t>(tk) * kHD];
#pragma unroll
                    for (uint32_t c = 0u; c < kDPerLane; ++c) {
                        acc[c] = sycl::fma(p, static_cast<float>(vp[lane + c * 16u]), acc[c]);
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        if (q_valid) {
            const size_t sidx = (static_cast<size_t>(t) * n_head + qh) * n_splits + sp;
            if (lane == 0u) {
                split_m[sidx] = m_loc;
                split_l[sidx] = l_loc;
            }
            float* dst_o = split_o + sidx * kHD;
#pragma unroll
            for (uint32_t c = 0u; c < kDPerLane; ++c) {
                dst_o[lane + c * 16u] = acc[c];
            }
        }
    }
};

struct MgVerifyAttnGqaMergeHd128Kernel {
    static constexpr uint32_t kHD = 128u;
    static constexpr uint32_t kDPerLane = 8u;

    const float* split_m;
    const float* split_l;
    const float* split_o;
    float* out; // [T, n_head, 128]
    const uint32_t* d_active_m;
    uint32_t T;
    uint32_t n_head;
    uint32_t n_splits;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t gh = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (gh >= T * n_head) return;
        const uint32_t t = gh / n_head;
        if (d_active_m != nullptr && t >= *d_active_m) return;

        float m_all = -1e30f;
        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            const size_t idx = static_cast<size_t>(gh) * n_splits + sp;
            if (split_l[idx] > 0.0f) m_all = sycl::fmax(m_all, split_m[idx]);
        }
        float l_all = 0.0f;
        float acc[kDPerLane];
#pragma unroll
        for (uint32_t c = 0u; c < kDPerLane; ++c) acc[c] = 0.0f;

        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            const size_t idx = static_cast<size_t>(gh) * n_splits + sp;
            const float ls = split_l[idx];
            if (ls <= 0.0f) continue;
            const float w = sycl::native::exp2(split_m[idx] - m_all);
            l_all += w * ls;
            const float* so = split_o + idx * kHD;
#pragma unroll
            for (uint32_t c = 0u; c < kDPerLane; ++c) {
                acc[c] = sycl::fma(w, so[lane + c * 16u], acc[c]);
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* dst = out + static_cast<size_t>(gh) * kHD;
#pragma unroll
        for (uint32_t c = 0u; c < kDPerLane; ++c) {
            dst[lane + c * 16u] = acc[c] * inv_l;
        }
    }
};

/// Generic head_dim Multi-Token Verify Split-K Attention (for synthetic unit tests with head_dim != 128).
struct MgVerifyAttnGqaSplitKernel {
    static constexpr uint32_t kNSg = 16u;
    static constexpr uint32_t kWg = kNSg * 16u;
    static constexpr uint32_t kBk = 16u;
    static constexpr uint32_t kMaxDPerLane = 16u;

    const float* Q;
    const sycl::half* kv_k;
    const sycl::half* kv_v;
    float* split_m;
    float* split_l;
    float* split_o;
    const uint32_t* d_pos;
    const uint32_t* d_active_m;
    uint32_t pos_imm;
    uint32_t T;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t head_dim;
    uint32_t window_size;
    uint32_t kv_cap;
    uint32_t n_splits;
    int32_t is_swa;
    float kq_scale;
    sycl::local_accessor<sycl::half, 1> smem_k;
    sycl::local_accessor<sycl::half, 1> smem_v;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));

        const uint32_t gqa = n_head / n_kv_head;
        const uint32_t q_blocks = (gqa + kNSg - 1u) / kNSg;
        const uint32_t wg_per_tok = n_kv_head * q_blocks * n_splits;
        const uint32_t g_all = static_cast<uint32_t>(it.get_group(0));
        const uint32_t t = g_all / wg_per_tok;
        if (t >= T) return;
        if (d_active_m != nullptr && t >= *d_active_m) return;

        const uint32_t g = g_all % wg_per_tok;
        const uint32_t sp = g % n_splits;
        const uint32_t tmp_g = g / n_splits;
        const uint32_t qb = tmp_g % q_blocks;
        const uint32_t kh = tmp_g / q_blocks;
        if (kh >= n_kv_head) return;

        const uint32_t q_local = qb * kNSg + sg_id;
        const bool q_valid = (q_local < gqa);
        const uint32_t qh = kh * gqa + q_local;

        const uint32_t pos = (d_pos ? *d_pos : pos_imm) + t;
        const uint32_t total_len = pos + 1u;
        const uint32_t win_len = (is_swa && total_len > window_size) ? window_size : total_len;
        const uint32_t start_pos = total_len - win_len;

        const uint32_t j_begin = (win_len * sp) / n_splits;
        const uint32_t j_end = (win_len * (sp + 1u)) / n_splits;

        const uint32_t d_per_lane = head_dim / 16u;
        float q_reg[kMaxDPerLane];
        float acc[kMaxDPerLane];
        if (q_valid) {
            const float* q_ptr = Q + (static_cast<size_t>(t) * n_head + qh) * head_dim;
            for (uint32_t c = 0u; c < d_per_lane; ++c) {
                q_reg[c] = q_ptr[lane + c * 16u];
                acc[c] = 0.0f;
            }
        } else {
            for (uint32_t c = 0u; c < d_per_lane; ++c) { q_reg[c] = 0.0f; acc[c] = 0.0f; }
        }

        float m_loc = -1e30f;
        float l_loc = 0.0f;
        const size_t kv_slot_stride = static_cast<size_t>(n_kv_head) * head_dim;
        constexpr float kLog2E = 1.4426950408889634f;
        const float kq_log2 = kq_scale * kLog2E;

        for (uint32_t j0 = j_begin; j0 < j_end; j0 += kBk) {
            const uint32_t chunk = (j0 + kBk <= j_end) ? kBk : (j_end - j0);
            const uint32_t total_el = chunk * head_dim;
            for (uint32_t idx = lid; idx < total_el; idx += kWg) {
                const uint32_t tk = idx / head_dim;
                const uint32_t dv = idx % head_dim;
                const uint32_t abs_p = start_pos + j0 + tk;
                const uint32_t slot = is_swa ? (abs_p % kv_cap) : abs_p;
                const size_t off = static_cast<size_t>(slot) * kv_slot_stride + static_cast<size_t>(kh) * head_dim + dv;
                smem_k[idx] = kv_k[off];
                smem_v[idx] = kv_v[off];
            }
            sycl::group_barrier(grp);
            if (q_valid) {
                float scores[kBk];
                float m_blk = -1e30f;
                for (uint32_t tk = 0u; tk < chunk; ++tk) {
                    const sycl::half* kp = &smem_k[static_cast<size_t>(tk) * head_dim];
                    float dot = 0.0f;
                    for (uint32_t c = 0u; c < d_per_lane; ++c) {
                        dot = sycl::fma(q_reg[c], static_cast<float>(kp[lane + c * 16u]), dot);
                    }
                    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    const float sc = dot * kq_log2;
                    scores[tk] = sc;
                    m_blk = sycl::fmax(m_blk, sc);
                }
                const float m_new = sycl::fmax(m_loc, m_blk);
                const float alpha = (l_loc > 0.0f) ? sycl::native::exp2(m_loc - m_new) : 0.0f;
                l_loc *= alpha;
                for (uint32_t c = 0u; c < d_per_lane; ++c) acc[c] *= alpha;
                m_loc = m_new;
                for (uint32_t tk = 0u; tk < chunk; ++tk) {
                    const float p = sycl::native::exp2(scores[tk] - m_new);
                    l_loc += p;
                    const sycl::half* vp = &smem_v[static_cast<size_t>(tk) * head_dim];
                    for (uint32_t c = 0u; c < d_per_lane; ++c) {
                        acc[c] = sycl::fma(p, static_cast<float>(vp[lane + c * 16u]), acc[c]);
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        if (q_valid) {
            const size_t sidx = (static_cast<size_t>(t) * n_head + qh) * n_splits + sp;
            if (lane == 0u) {
                split_m[sidx] = m_loc;
                split_l[sidx] = l_loc;
            }
            float* dst_o = split_o + sidx * head_dim;
            for (uint32_t c = 0u; c < d_per_lane; ++c) dst_o[lane + c * 16u] = acc[c];
        }
    }
};

struct MgVerifyAttnGqaMergeKernel {
    static constexpr uint32_t kMaxDPerLane = 16u;
    const float* split_m;
    const float* split_l;
    const float* split_o;
    float* out;
    const uint32_t* d_active_m;
    uint32_t T;
    uint32_t n_head;
    uint32_t n_splits;
    uint32_t head_dim;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t gh = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (gh >= T * n_head) return;
        const uint32_t t = gh / n_head;
        if (d_active_m != nullptr && t >= *d_active_m) return;

        const uint32_t d_per_lane = head_dim / 16u;
        float m_all = -1e30f;
        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            const size_t idx = static_cast<size_t>(gh) * n_splits + sp;
            if (split_l[idx] > 0.0f) m_all = sycl::fmax(m_all, split_m[idx]);
        }
        float l_all = 0.0f;
        float acc[kMaxDPerLane];
        for (uint32_t c = 0u; c < d_per_lane; ++c) acc[c] = 0.0f;
        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            const size_t idx = static_cast<size_t>(gh) * n_splits + sp;
            const float ls = split_l[idx];
            if (ls <= 0.0f) continue;
            const float w = sycl::native::exp2(split_m[idx] - m_all);
            l_all += w * ls;
            const float* so = split_o + idx * head_dim;
            for (uint32_t c = 0u; c < d_per_lane; ++c) acc[c] = sycl::fma(w, so[lane + c * 16u], acc[c]);
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* dst = out + static_cast<size_t>(gh) * head_dim;
        for (uint32_t c = 0u; c < d_per_lane; ++c) dst[lane + c * 16u] = acc[c] * inv_l;
    }
};

/// Xe2 XMX FP16 FlashAttention-2 Prefill Kernel (v10 B70-tuned kQt=4, kBn=32, 4 WGs/core = 32 SG/core):
///   * 1 WG = 8 subgroups (128 threads), SLM = 21.0 KiB (ZERO smem_s!) -> 4 WGs/core (256 WGs @ T=512 on 32-core B70).
///   * Compile-time IS_SWA specialization removes per-token `% kv_cap` integer division completely.
///   * Sequential cs/bk/bv (0 GRF spill) + unmasked inner-block fast path (~98% of Global 16K tiles) + last-tile barrier elision.
template <bool IS_SWA>
struct MgPrefillAttnXmxHd128Kernel {
    static constexpr uint32_t kQt = 4u;
    static constexpr uint32_t kNSg = kQt * 2u;   // 8 subgroups
    static constexpr uint32_t kWg = kNSg * 16u;  // 128 threads
    static constexpr uint32_t kBn = 32u;
    static constexpr uint32_t kHD = 128u;
    static constexpr uint32_t kStr = 136u;       // +8 half padding (16-byte aligned, zero SLM bank conflicts)
    static constexpr uint32_t kTm = 8u, kTn = 16u, kTk = 16u;

    const float* Q;         // [T, n_head, 128]
    const sycl::half* kv_k; // [kv_cap, n_kv_head, 128]
    const sycl::half* kv_v; // [kv_cap, n_kv_head, 128]
    float* out;             // [T, n_head, 128]
    uint32_t pos0;
    uint32_t T;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t window_size;
    uint32_t kv_cap;
    float kq_scale;
    sycl::local_accessor<sycl::half, 1> smem_k;  // [32 * 136] = 8,704 B
    sycl::local_accessor<sycl::half, 1> smem_v;  // [32 * 136] = 8,704 B
    sycl::local_accessor<sycl::half, 1> smem_p;  // [8 * 8 * 32] = 4,096 B (Total 21,504 B = 21.0 KiB -> 4 WGs/core!)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
#pragma clang fp reciprocal(off)
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        namespace ix = sycl::ext::intel::experimental::matrix;

        auto sg = it.get_sub_group();
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));

        const uint32_t gqa = n_head / n_kv_head;
        const uint32_t t_blocks = (T + kQt - 1u) / kQt;
        const uint32_t g = static_cast<uint32_t>(it.get_group(0));
        const uint32_t tb = g % t_blocks;
        const uint32_t kh = g / t_blocks;
        if (kh >= n_kv_head) return;

        const uint32_t t_base = tb * kQt;
        const uint32_t t_cnt = (t_base + kQt <= T) ? kQt : (T - t_base);
        const uint32_t qt = sg_id >> 1;   // 0..3
        const uint32_t ht = sg_id & 1u;   // 0..1 (Q-heads 0..7 or 8..15)
        const uint32_t t_idx = t_base + qt;
        const bool t_valid = (t_idx < T);
        const uint32_t pos_q = pos0 + t_idx;
        const uint32_t tot_q = pos_q + 1u;
        const uint32_t start_q = (IS_SWA && tot_q > window_size) ? (tot_q - window_size) : 0u;

        // 1. Stage each SG's [8, 128] Q slice into smem_k (sg 0..3) / smem_v (sg 4..7) as FP16, then load into XMX registers
        sycl::half* q_stage = (sg_id < 4u)
            ? (&smem_k[static_cast<size_t>(sg_id) * 8u * kStr])
            : (&smem_v[static_cast<size_t>(sg_id - 4u) * 8u * kStr]);
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t ql = ht * 8u + r;
            const bool row_ok = t_valid && (ql < gqa);
            const float* qp = row_ok
                ? (Q + (static_cast<size_t>(t_idx) * n_head + (kh * gqa + ql)) * kHD)
                : nullptr;
            sycl::half* dst = q_stage + static_cast<size_t>(r) * kStr;
#pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                const uint32_t d = lane + c * 16u;
                dst[d] = row_ok ? static_cast<sycl::half>(qp[d]) : static_cast<sycl::half>(0.0f);
            }
        }
        sycl::group_barrier(sg);

        const auto q_stage_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                          sycl::access::decorated::no>(q_stage);
        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, kTm, kTk, mx::layout::row_major> qa[8];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            mx::joint_matrix_load(sg, qa[kk], q_stage_ptr + static_cast<size_t>(kk) * kTk, kStr);
        }
        sycl::group_barrier(it.get_group());

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, kTm, kTn> acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) mx::joint_matrix_fill(sg, acc[nt], 0.0f);

        float m_row[8];
        float l_row[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) { m_row[r] = -1e30f; l_row[r] = 0.0f; }

        const uint32_t tot_wg0 = pos0 + t_base + 1u;
        const uint32_t kv_begin = (IS_SWA && tot_wg0 > window_size) ? (tot_wg0 - window_size) : 0u;
        const uint32_t kv_end = pos0 + t_base + t_cnt;
        const size_t kv_slot_stride = static_cast<size_t>(n_kv_head) * kHD;
        const size_t kh_off = static_cast<size_t>(kh) * kHD;
        constexpr float kLog2E = 1.4426950408889634f;
        const float kq_log2 = kq_scale * kLog2E;

        const auto smem_k_ptr = smem_k.template get_multi_ptr<sycl::access::decorated::no>();
        const auto smem_v_ptr = smem_v.template get_multi_ptr<sycl::access::decorated::no>();
        const auto smem_p_ptr = smem_p.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * 256u;
        sycl::half* p_local = smem_p_ptr.get();

        // Precompute running ring slot for SWA (zero integer modulo inside inner loop!)
        uint32_t swa_slot0 = IS_SWA ? (kv_begin % kv_cap) : 0u;
        const bool swa_fast_wrap = IS_SWA && (kv_cap >= kBn);

        for (uint32_t p0 = kv_begin; p0 < kv_end; p0 += kBn) {
            const uint32_t chunk = (p0 + kBn <= kv_end) ? kBn : (kv_end - p0);
            // Cooperative 16-byte coalesced load of K/V [32, 128] into padded SLM [32, 136] (4 iterations/thread)
            for (uint32_t vi = lid; vi < kBn * 16u; vi += kWg) {
                const uint32_t tk = vi >> 4;
                const uint32_t dv = (vi & 15u) << 3;
                sycl::uint4 kv_k4(0u, 0u, 0u, 0u);
                sycl::uint4 kv_v4(0u, 0u, 0u, 0u);
                if (tk < chunk) {
                    uint32_t slot;
                    if constexpr (IS_SWA) {
                        if (swa_fast_wrap) {
                            slot = swa_slot0 + tk;
                            if (slot >= kv_cap) slot -= kv_cap;
                        } else {
                            slot = (p0 + tk) % kv_cap;
                        }
                    } else {
                        slot = p0 + tk;
                    }
                    const size_t off = static_cast<size_t>(slot) * kv_slot_stride + kh_off + dv;
                    kv_k4 = *reinterpret_cast<const sycl::uint4*>(kv_k + off);
                    kv_v4 = *reinterpret_cast<const sycl::uint4*>(kv_v + off);
                }
                *reinterpret_cast<sycl::uint4*>(&smem_k[static_cast<size_t>(tk) * kStr + dv]) = kv_k4;
                *reinterpret_cast<sycl::uint4*>(&smem_v[static_cast<size_t>(tk) * kStr + dv]) = kv_v4;
            }
            if constexpr (IS_SWA) {
                if (swa_fast_wrap) {
                    swa_slot0 += kBn;
                    if (swa_slot0 >= kv_cap) swa_slot0 -= kv_cap;
                }
            }
            sycl::group_barrier(it.get_group());

            if (t_valid && p0 <= pos_q && (p0 + chunk) > start_q) {
                const uint32_t c0 = lane;
                const uint32_t c1 = lane + 16u;
                const bool full_valid = (chunk == kBn) && (p0 >= start_q) && (p0 + kBn - 1u <= pos_q);
                const bool ok0 = full_valid || ((c0 < chunk) && (p0 + c0 >= start_q) && (p0 + c0 <= pos_q));
                const bool ok1 = full_valid || ((c1 < chunk) && (p0 + c1 >= start_q) && (p0 + c1 <= pos_q));

                // 2a. Zero-Spill Sequential XMX S = Q @ K^T -> direct register extraction (ZERO smem_s!)
                float v0_r[8], v1_r[8];
                {
                    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, kTm, kTn> cs;
                    mx::joint_matrix_fill(sg, cs, 0.0f);
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, kTk, kTn, mx::layout::col_major> bk;
                        mx::joint_matrix_load(sg, bk, smem_k_ptr + static_cast<size_t>(kk) * kTk, kStr);
                        mx::joint_matrix_mad(sg, cs, qa[kk], bk, cs);
                    }
                    int ri = 0;
                    mx::joint_matrix_apply(sg, cs, [&](float& x) { v0_r[ri] = ok0 ? (x * kq_log2) : -1e30f; ++ri; });
                }
                {
                    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, kTm, kTn> cs;
                    mx::joint_matrix_fill(sg, cs, 0.0f);
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, kTk, kTn, mx::layout::col_major> bk;
                        mx::joint_matrix_load(sg, bk, smem_k_ptr + static_cast<size_t>(16u) * kStr + static_cast<size_t>(kk) * kTk, kStr);
                        mx::joint_matrix_mad(sg, cs, qa[kk], bk, cs);
                    }
                    int ri = 0;
                    mx::joint_matrix_apply(sg, cs, [&](float& x) { v1_r[ri] = ok1 ? (x * kq_log2) : -1e30f; ++ri; });
                }

                // 2b. Per-SG Online Softmax -> smem_p ([8, 32] half)
                float alpha_row[8];
                bool any_rescale = false;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float mb = sycl::fmax(v0_r[r], v1_r[r]);
                    mb = sycl::fmax(mb, sycl::permute_group_by_xor(sg, mb, 8));
                    mb = sycl::fmax(mb, sycl::permute_group_by_xor(sg, mb, 4));
                    mb = sycl::fmax(mb, sycl::permute_group_by_xor(sg, mb, 2));
                    mb = sycl::fmax(mb, sycl::permute_group_by_xor(sg, mb, 1));

                    if (!full_valid && mb <= -1e29f) {
                        alpha_row[r] = 1.0f;
                        p_local[r * 32 + c0] = static_cast<sycl::half>(0.0f);
                        p_local[r * 32 + c1] = static_cast<sycl::half>(0.0f);
                    } else {
                        const float m_old = m_row[r];
                        const float m_new = (l_row[r] > 0.0f) ? sycl::fmax(m_old, mb) : mb;
                        const float a = (l_row[r] > 0.0f)
                            ? ((m_new == m_old) ? 1.0f : sycl::native::exp2(m_old - m_new))
                            : 0.0f;
                        const float p0v = ok0 ? sycl::native::exp2(v0_r[r] - m_new) : 0.0f;
                        const float p1v = ok1 ? sycl::native::exp2(v1_r[r] - m_new) : 0.0f;
                        p_local[r * 32 + c0] = static_cast<sycl::half>(p0v);
                        p_local[r * 32 + c1] = static_cast<sycl::half>(p1v);
                        float sp = p0v + p1v;
                        sp += sycl::permute_group_by_xor(sg, sp, 8);
                        sp += sycl::permute_group_by_xor(sg, sp, 4);
                        sp += sycl::permute_group_by_xor(sg, sp, 2);
                        sp += sycl::permute_group_by_xor(sg, sp, 1);
                        l_row[r] = sycl::fma(l_row[r], a, sp);
                        m_row[r] = m_new;
                        alpha_row[r] = a;
                        if (a != 1.0f) any_rescale = true;
                    }
                }
                if (any_rescale) {
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        ix::joint_matrix_apply(sg, acc[nt], [&](float& x, size_t rr, size_t) {
                            x *= alpha_row[rr];
                        });
                    }
                }
                sycl::group_barrier(sg);

                // 2c. Zero-Spill XMX O += P @ V ([8, 32] x [32, 128] -> [8, 128] FP32)
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, kTm, kTk, mx::layout::row_major> pa0, pa1;
                mx::joint_matrix_load(sg, pa0, smem_p_ptr + 0u,  32u);
                mx::joint_matrix_load(sg, pa1, smem_p_ptr + 16u, 32u);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, kTk, kTn, mx::layout::row_major> bv;
                    mx::joint_matrix_load(sg, bv, smem_v_ptr + static_cast<size_t>(nt) * kTn, kStr);
                    mx::joint_matrix_mad(sg, acc[nt], pa0, bv, acc[nt]);
                    mx::joint_matrix_load(sg, bv, smem_v_ptr + static_cast<size_t>(16u) * kStr + static_cast<size_t>(nt) * kTn, kStr);
                    mx::joint_matrix_mad(sg, acc[nt], pa1, bv, acc[nt]);
                }
            }
            if (p0 + kBn < kv_end) sycl::group_barrier(it.get_group());
        }

        if (t_valid) {
            float inv_l[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) inv_l[r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
            float* out_t = out + static_cast<size_t>(t_idx) * n_head * kHD;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                ix::joint_matrix_apply(sg, acc[nt], [&](float& x, size_t rr, size_t cc) {
                    const uint32_t ql = ht * 8u + static_cast<uint32_t>(rr);
                    if (ql < gqa) {
                        out_t[static_cast<size_t>(kh * gqa + ql) * kHD + static_cast<size_t>(nt) * kTn + cc] = x * inv_l[rr];
                    }
                });
            }
        }
#endif
    }
};

struct MgGatedAttnMulKernel {
    float* attn_out;
    const float* gate;
    size_t n;

    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const size_t i = it.get_global_id(0);
        const size_t n4 = n >> 2;
        if (i < n4) {
            auto* ao4 = reinterpret_cast<sycl::float4*>(attn_out);
            const auto* g4 = reinterpret_cast<const sycl::float4*>(gate);
            sycl::float4 a = ao4[i];
            const sycl::float4 g = g4[i];
            a.x() *= 1.0f / (1.0f + sycl::exp(-g.x()));
            a.y() *= 1.0f / (1.0f + sycl::exp(-g.y()));
            a.z() *= 1.0f / (1.0f + sycl::exp(-g.z()));
            a.w() *= 1.0f / (1.0f + sycl::exp(-g.w()));
            ao4[i] = a;
        } else {
            const size_t tail = (n4 << 2) + (i - n4);
            if (tail < n) {
                attn_out[tail] *= 1.0f / (1.0f + sycl::exp(-gate[tail]));
            }
        }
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
        const size_t n4 = n >> 2;
        if (i < n4) {
            const auto* g4 = reinterpret_cast<const sycl::float4*>(gate);
            const auto* u4 = reinterpret_cast<const sycl::float4*>(up);
            auto* o4 = reinterpret_cast<sycl::float4*>(out);
            const sycl::float4 g = g4[i];
            const sycl::float4 u = u4[i];
            sycl::float4 r;
            r.x() = (g.x() / (1.0f + sycl::exp(-g.x()))) * u.x();
            r.y() = (g.y() / (1.0f + sycl::exp(-g.y()))) * u.y();
            r.z() = (g.z() / (1.0f + sycl::exp(-g.z()))) * u.z();
            r.w() = (g.w() / (1.0f + sycl::exp(-g.w()))) * u.w();
            o4[i] = r;
        } else {
            const size_t tail = (n4 << 2) + (i - n4);
            if (tail < n) {
                const float g = gate[tail];
                out[tail] = (g / (1.0f + sycl::exp(-g))) * up[tail];
            }
        }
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

/// Single-WG deterministic GPU Argmax for Greedy (T=0.0) decode (returns 4 B int32 instead of copying 808 KB logits).
struct MgArgmaxT1Kernel {
    static constexpr uint32_t kWg = 256u;
    const float* logits;
    int32_t* out_id;
    uint32_t vocab;
    sycl::local_accessor<float, 1> smem_val;
    sycl::local_accessor<int32_t, 1> smem_idx;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        float best_v = -1e38f;
        int32_t best_i = 0;
        const uint32_t n4 = vocab >> 2;
        const auto* lp4 = reinterpret_cast<const sycl::float4*>(logits);
        for (uint32_t i4 = lid; i4 < n4; i4 += kWg) {
            const sycl::float4 v4 = lp4[i4];
            const int32_t base = static_cast<int32_t>(i4 << 2);
            if (v4.x() > best_v || (v4.x() == best_v && base < best_i)) { best_v = v4.x(); best_i = base; }
            if (v4.y() > best_v || (v4.y() == best_v && base + 1 < best_i)) { best_v = v4.y(); best_i = base + 1; }
            if (v4.z() > best_v || (v4.z() == best_v && base + 2 < best_i)) { best_v = v4.z(); best_i = base + 2; }
            if (v4.w() > best_v || (v4.w() == best_v && base + 3 < best_i)) { best_v = v4.w(); best_i = base + 3; }
        }
        for (uint32_t i = (n4 << 2) + lid; i < vocab; i += kWg) {
            const float v = logits[i];
            if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
                best_v = v;
                best_i = static_cast<int32_t>(i);
            }
        }
        smem_val[lid] = best_v;
        smem_idx[lid] = best_i;
        sycl::group_barrier(it.get_group());
        for (uint32_t s = kWg >> 1; s > 0u; s >>= 1) {
            if (lid < s) {
                const float ov = smem_val[lid + s];
                const int32_t oi = smem_idx[lid + s];
                if (ov > smem_val[lid] || (ov == smem_val[lid] && oi < smem_idx[lid])) {
                    smem_val[lid] = ov;
                    smem_idx[lid] = oi;
                }
            }
            sycl::group_barrier(it.get_group());
        }
        if (lid == 0u) *out_id = smem_idx[0];
    }
};

/// Batch Logit Scale + Softcap for T <= 8 verification tokens (respects optional device *d_active_m).
struct MgLogitScaleSoftcapBatchKernel {
    float* logits; // [T, vocab]
    const uint32_t* d_active_m;
    uint32_t T;
    uint32_t vocab;
    float logit_scale;
    float softcap;

    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const size_t idx = it.get_global_id(0);
        const size_t total = static_cast<size_t>(T) * vocab;
        if (idx >= total) return;
        const uint32_t t = static_cast<uint32_t>(idx / vocab);
        if (d_active_m != nullptr && t >= *d_active_m) return;
        float v = logits[idx] * logit_scale;
        if (softcap > 0.0f) {
            v = softcap * sycl::tanh(v / softcap);
        }
        logits[idx] = v;
    }
};

/// Batch Deterministic GPU Argmax (1 WG per token t in [0, T), respects optional device *d_active_m).
struct MgArgmaxBatchKernel {
    static constexpr uint32_t kWg = 256u;
    const float* logits; // [T, vocab]
    int32_t* out_ids;    // [T]
    const uint32_t* d_active_m;
    uint32_t T;
    uint32_t vocab;
    sycl::local_accessor<float, 1> smem_val;
    sycl::local_accessor<int32_t, 1> smem_idx;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = static_cast<uint32_t>(it.get_group(0));
        if (t >= T) return;
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        if (d_active_m != nullptr && t >= *d_active_m) {
            if (lid == 0u) out_ids[t] = -1;
            return;
        }
        const float* lt = logits + static_cast<size_t>(t) * vocab;
        float best_v = -1e38f;
        int32_t best_i = 0;
        const uint32_t n4 = vocab >> 2;
        const auto* lp4 = reinterpret_cast<const sycl::float4*>(lt);
        for (uint32_t i4 = lid; i4 < n4; i4 += kWg) {
            const sycl::float4 v4 = lp4[i4];
            const int32_t base = static_cast<int32_t>(i4 << 2);
            if (v4.x() > best_v || (v4.x() == best_v && base < best_i)) { best_v = v4.x(); best_i = base; }
            if (v4.y() > best_v || (v4.y() == best_v && base + 1 < best_i)) { best_v = v4.y(); best_i = base + 1; }
            if (v4.z() > best_v || (v4.z() == best_v && base + 2 < best_i)) { best_v = v4.z(); best_i = base + 2; }
            if (v4.w() > best_v || (v4.w() == best_v && base + 3 < best_i)) { best_v = v4.w(); best_i = base + 3; }
        }
        for (uint32_t i = (n4 << 2) + lid; i < vocab; i += kWg) {
            const float v = lt[i];
            if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
                best_v = v;
                best_i = static_cast<int32_t>(i);
            }
        }
        smem_val[lid] = best_v;
        smem_idx[lid] = best_i;
        sycl::group_barrier(it.get_group());
        for (uint32_t s = kWg >> 1; s > 0u; s >>= 1) {
            if (lid < s) {
                const float ov = smem_val[lid + s];
                const int32_t oi = smem_idx[lid + s];
                if (ov > smem_val[lid] || (ov == smem_val[lid] && oi < smem_idx[lid])) {
                    smem_val[lid] = ov;
                    smem_idx[lid] = oi;
                }
            }
            sycl::group_barrier(it.get_group());
        }
        if (lid == 0u) out_ids[t] = smem_idx[0];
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
                                            float rms_eps, float rope_theta,
                                            const uint32_t* d_active_m = nullptr,
                                            bool rope_neox = false) {
    constexpr size_t wg = 256u;
    const size_t total_sg = static_cast<size_t>(T) * (n_head + n_kv_head);
    const size_t gs = ((total_sg * 16u + wg - 1u) / wg) * wg;
    const float log_theta = std::log(rope_theta);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(gs, wg),
            detail_mg_ops::MgQkNormRopeKvWriteKernel{
                Q, K, V, q_norm_w, k_norm_w, kv_k, kv_v, d_pos, d_active_m, pos0_imm,
                T, n_head, n_kv_head, head_dim, kv_cap, is_swa ? 1 : 0, apply_rope ? 1 : 0,
                rope_neox ? 1 : 0, rms_eps, log_theta
            });
    });
}

inline void launch_mg_verify_attn_batch(sycl::queue& q,
                                        const float* Q, const sycl::half* kv_k, const sycl::half* kv_v,
                                        float* out, const uint32_t* d_pos, const uint32_t* d_active_m,
                                        uint32_t pos_imm, uint32_t T,
                                        uint32_t n_head, uint32_t n_kv_head, uint32_t head_dim,
                                        uint32_t window_size, uint32_t kv_cap, bool is_swa, float kq_scale,
                                        float* d_split_m, float* d_split_l, float* d_split_o, uint32_t n_splits) {
    const uint32_t gqa = n_head / n_kv_head;
    if (head_dim == 128u) {
        using SKer = detail_mg_ops::MgVerifyAttnGqaSplitHd128Kernel;
        using MKer = detail_mg_ops::MgVerifyAttnGqaMergeHd128Kernel;
        const uint32_t q_blocks = (gqa + SKer::kNSg - 1u) / SKer::kNSg;
        const size_t n_wg = static_cast<size_t>(T) * n_kv_head * q_blocks * n_splits;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> smem_k(sycl::range<1>(static_cast<size_t>(SKer::kBk) * 128u), h);
            sycl::local_accessor<sycl::half, 1> smem_v(sycl::range<1>(static_cast<size_t>(SKer::kBk) * 128u), h);
            h.parallel_for(
                sycl::nd_range<1>(n_wg * SKer::kWg, SKer::kWg),
                SKer{Q, kv_k, kv_v, d_split_m, d_split_l, d_split_o, d_pos, d_active_m, pos_imm,
                     T, n_head, n_kv_head, window_size, kv_cap, n_splits, is_swa ? 1 : 0, kq_scale,
                     smem_k, smem_v});
        });
        constexpr size_t mwg = 256u;
        const size_t mgs = ((static_cast<size_t>(T) * n_head * 16u + mwg - 1u) / mwg) * mwg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(mgs, mwg),
                MKer{d_split_m, d_split_l, d_split_o, out, d_active_m, T, n_head, n_splits});
        });
        return;
    }
    using SKer = detail_mg_ops::MgVerifyAttnGqaSplitKernel;
    using MKer = detail_mg_ops::MgVerifyAttnGqaMergeKernel;
    const uint32_t q_blocks = (gqa + SKer::kNSg - 1u) / SKer::kNSg;
    const size_t n_wg = static_cast<size_t>(T) * n_kv_head * q_blocks * n_splits;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> smem_k(sycl::range<1>(static_cast<size_t>(SKer::kBk) * head_dim), h);
        sycl::local_accessor<sycl::half, 1> smem_v(sycl::range<1>(static_cast<size_t>(SKer::kBk) * head_dim), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wg * SKer::kWg, SKer::kWg),
            SKer{Q, kv_k, kv_v, d_split_m, d_split_l, d_split_o, d_pos, d_active_m, pos_imm,
                 T, n_head, n_kv_head, head_dim, window_size, kv_cap, n_splits, is_swa ? 1 : 0, kq_scale,
                 smem_k, smem_v});
    });
    constexpr size_t mwg = 256u;
    const size_t mgs = ((static_cast<size_t>(T) * n_head * 16u + mwg - 1u) / mwg) * mwg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(mgs, mwg),
            MKer{d_split_m, d_split_l, d_split_o, out, d_active_m, T, n_head, n_splits, head_dim});
    });
}

inline void launch_mg_decode_attn_t1(sycl::queue& q,
                                     const float* Q, const sycl::half* kv_k, const sycl::half* kv_v,
                                     float* out, const uint32_t* d_pos, uint32_t pos_imm,
                                     uint32_t n_head, uint32_t n_kv_head, uint32_t head_dim,
                                     uint32_t window_size, uint32_t kv_cap, bool is_swa, float kq_scale,
                                     float* d_split_m = nullptr, float* d_split_l = nullptr,
                                     float* d_split_o = nullptr, uint32_t n_splits = 0u) {
    if (d_split_m && d_split_l && d_split_o && n_splits > 0u) {
        if (head_dim == 128u) {
            using SKer = detail_mg_ops::MgDecodeAttnGqaSplitHd128Kernel;
            using MKer = detail_mg_ops::MgDecodeAttnGqaMergeHd128Kernel;
            const uint32_t gqa = n_head / n_kv_head;
            const uint32_t q_blocks = (gqa + SKer::kNSg - 1u) / SKer::kNSg;
            const size_t n_wg = static_cast<size_t>(n_kv_head) * q_blocks * n_splits;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::half, 1> smem_k(sycl::range<1>(static_cast<size_t>(SKer::kBk) * 128u), h);
                sycl::local_accessor<sycl::half, 1> smem_v(sycl::range<1>(static_cast<size_t>(SKer::kBk) * 128u), h);
                h.parallel_for(
                    sycl::nd_range<1>(n_wg * SKer::kWg, SKer::kWg),
                    SKer{Q, kv_k, kv_v, d_split_m, d_split_l, d_split_o, d_pos, pos_imm,
                         n_head, n_kv_head, window_size, kv_cap, n_splits, is_swa ? 1 : 0, kq_scale,
                         smem_k, smem_v});
            });
            constexpr size_t mwg = 256u;
            const size_t mgs = ((static_cast<size_t>(n_head) * 16u + mwg - 1u) / mwg) * mwg;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::nd_range<1>(mgs, mwg),
                    MKer{d_split_m, d_split_l, d_split_o, out, n_head, n_splits});
            });
            return;
        }
        using SKer = detail_mg_ops::MgDecodeAttnGqaSplitKernel;
        using MKer = detail_mg_ops::MgDecodeAttnGqaMergeKernel;
        const uint32_t gqa = n_head / n_kv_head;
        const uint32_t q_blocks = (gqa + SKer::kNSg - 1u) / SKer::kNSg;
        const size_t n_wg = static_cast<size_t>(n_kv_head) * q_blocks * n_splits;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> smem_k(sycl::range<1>(static_cast<size_t>(SKer::kBk) * head_dim), h);
            sycl::local_accessor<sycl::half, 1> smem_v(sycl::range<1>(static_cast<size_t>(SKer::kBk) * head_dim), h);
            h.parallel_for(
                sycl::nd_range<1>(n_wg * SKer::kWg, SKer::kWg),
                SKer{Q, kv_k, kv_v, d_split_m, d_split_l, d_split_o, d_pos, pos_imm,
                     n_head, n_kv_head, head_dim, window_size, kv_cap, n_splits, is_swa ? 1 : 0, kq_scale,
                     smem_k, smem_v});
        });
        constexpr size_t mwg = 256u;
        const size_t mgs = ((static_cast<size_t>(n_head) * 16u + mwg - 1u) / mwg) * mwg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(mgs, mwg),
                MKer{d_split_m, d_split_l, d_split_o, out, n_head, n_splits, head_dim});
        });
        return;
    }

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
    const uint32_t gqa = n_head / n_kv_head;
    if (head_dim == 128u && gqa <= 16u && mg_attn_device_supports_xmx_cached(q.get_device())) {
        auto launch_xmx = [&](auto swa_tag) {
            using Ker = detail_mg_ops::MgPrefillAttnXmxHd128Kernel<decltype(swa_tag)::value>;
            const uint32_t t_blocks = (T + Ker::kQt - 1u) / Ker::kQt;
            const size_t n_wg = static_cast<size_t>(n_kv_head) * t_blocks;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::half, 1> smem_k(sycl::range<1>(static_cast<size_t>(Ker::kBn) * Ker::kStr), h);
                sycl::local_accessor<sycl::half, 1> smem_v(sycl::range<1>(static_cast<size_t>(Ker::kBn) * Ker::kStr), h);
                sycl::local_accessor<sycl::half, 1> smem_p(sycl::range<1>(static_cast<size_t>(Ker::kNSg) * 256u), h);
                h.parallel_for(
                    sycl::nd_range<1>(n_wg * Ker::kWg, Ker::kWg),
                    Ker{Q, kv_k, kv_v, out, pos0, T, n_head, n_kv_head, window_size, kv_cap,
                        kq_scale, smem_k, smem_v, smem_p});
            });
        };
        if (is_swa) launch_xmx(std::true_type{});
        else        launch_xmx(std::false_type{});
        return;
    }
    using Ker = detail_mg_ops::MgPrefillAttnKernel;
    const uint32_t q_blocks = (gqa + Ker::kNSg - 1u) / Ker::kNSg;
    const uint32_t t_blocks = (T + Ker::kQt - 1u) / Ker::kQt;
    const size_t n_wg = static_cast<size_t>(n_kv_head) * q_blocks * t_blocks;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> smem_k(sycl::range<1>(static_cast<size_t>(Ker::kBk) * head_dim), h);
        sycl::local_accessor<sycl::half, 1> smem_v(sycl::range<1>(static_cast<size_t>(Ker::kBk) * head_dim), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wg * Ker::kWg, Ker::kWg),
            Ker{Q, kv_k, kv_v, out, pos0, T, n_head, n_kv_head, head_dim, window_size, kv_cap,
                is_swa ? 1 : 0, kq_scale, smem_k, smem_v});
    });
}

inline void launch_mg_gated_attn_mul(sycl::queue& q, float* attn_out, const float* gate, size_t n) {
    constexpr size_t wg = 256u;
    const size_t work = (n >> 2) + (n & 3u);
    const size_t gs = ((work + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mg_ops::MgGatedAttnMulKernel{attn_out, gate, n});
    });
}

inline void launch_mg_swiglu(sycl::queue& q, const float* gate, const float* up, float* out, size_t n) {
    constexpr size_t wg = 256u;
    const size_t work = (n >> 2) + (n & 3u);
    const size_t gs = ((work + wg - 1u) / wg) * wg;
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

inline void launch_mg_argmax_t1(sycl::queue& q, const float* logits, int32_t* d_out_id, uint32_t vocab) {
    using Ker = detail_mg_ops::MgArgmaxT1Kernel;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(Ker::kWg), h);
        sycl::local_accessor<int32_t, 1> si(sycl::range<1>(Ker::kWg), h);
        h.parallel_for(sycl::nd_range<1>(Ker::kWg, Ker::kWg), Ker{logits, d_out_id, vocab, sv, si});
    });
}

inline void launch_mg_logit_scale_softcap_batch(sycl::queue& q, float* logits, const uint32_t* d_active_m,
                                                uint32_t T, uint32_t vocab, float logit_scale, float softcap) {
    constexpr size_t wg = 256u;
    const size_t total = static_cast<size_t>(T) * vocab;
    const size_t gs = ((total + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_mg_ops::MgLogitScaleSoftcapBatchKernel{logits, d_active_m, T, vocab, logit_scale, softcap});
    });
}

inline void launch_mg_argmax_batch(sycl::queue& q, const float* logits, int32_t* d_out_ids,
                                   const uint32_t* d_active_m, uint32_t T, uint32_t vocab) {
    using Ker = detail_mg_ops::MgArgmaxBatchKernel;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(Ker::kWg), h);
        sycl::local_accessor<int32_t, 1> si(sycl::range<1>(Ker::kWg), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * Ker::kWg, Ker::kWg),
                       Ker{logits, d_out_ids, d_active_m, T, vocab, sv, si});
    });
}

} // namespace archi_mg::kernels
