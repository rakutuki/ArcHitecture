// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/ds4_router_moe_b70.hpp - Phase DS-3.5 (Rev 2) Xe2 SYCL kernels for DS4:
//   * Zero-barrier inner-loop Split-K (P=4 subgroups/row = 64 WI/WG) compile-time type-specialized Xe2 SIMD16 GEMV:
//       - Eliminates all 40x per-superblock work-group barriers (X <= 20 KiB resides 100% in Xe2 256 KB L1 cache!)
//       - Coalesced 8-byte (2x u32) 4-block-per-step SIMD16 Q8_0 (100% cache-line efficiency, 4x Split-K parallelism)
//       - Split-K P=4 SIMD16 Q6_K (`output.weight [129280,5120]` hotspot), Q5_K, Dense F32/F16/BF16
//       - Compile-time specialized Split-K P=4 SIMD16 IQ2_S, IQ2_XXS, IQ3_XXS, IQ1_S, IQ2_XS, Q2_K
//       - Prefill path (T >= 16): row-scaled FP16 XMX joint_matrix GEMM via `own::xmx_gemm_b70::launch_gemm`
//   * Fused 8-Group Output LoRA GEMV (1 Split-K P=4 kernel instead of 24 launches/layer for T <= 6)
//   * Layer-batched multi-expert MoE kernels (zero inner-loop barrier + Split-K P=4, 3 launches/batch):
//       1) BatchedExpertGateUpSwigluKernel<TYPE, MAX_NT>: fused gather + gate + up + P0-4 asym SwiGLU
//       2) BatchedExpertDownKernel<TYPE, MAX_NT>: batched Split-K P=4 down projection
//       3) BatchedExpertDeterministicReduceKernel: strict ascending expert-ID accumulation (0-ULP OFF vs ON lossless!)
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0) and zero `h.depends_on(ev)` (in-order queue).
#pragma once

#include <sycl/sycl.hpp>
#if defined(SYCL_LANGUAGE_VERSION)
#  if __has_include(<sycl/ext/oneapi/experimental/graph.hpp>)
#    include <sycl/ext/oneapi/experimental/graph.hpp>
#    define ARCHI_DS4_HAS_SYCL_GRAPH 1
#  else
#    define ARCHI_DS4_HAS_SYCL_GRAPH 0
#  endif
#else
#  define ARCHI_DS4_HAS_SYCL_GRAPH 0
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif
#include <thread>

#include "kernels/iq_dequant_b70.hpp"
#include "kernels/xmx_gemm_b70.hpp"
#include "mxfp4_b70.hpp"
#include "ds4_xmx_gemm_b70.hpp"
#include "ds4_verify_dp4a_b70.hpp"
#include "../memory/ds4_tree_spec.hpp"

namespace archi_own::ds4_sycl {

/// 64-byte aligned task descriptor for layer-batched multi-expert GPU execution (lives in device/pinned USM ring).
struct alignas(64) Ds4ExpertTaskDesc {
    const uint8_t* blob;     // Device pointer to expert blob (gate || up || down)
    int32_t tids[8];         // Token indices in [0, tc)
    float   twts[8];         // Router weights corresponding to tids[0..nt-1]
    uint32_t nt;             // Number of active tokens routed to this expert (0 = empty/skip, 1..6, max 8)
    uint32_t out_slot_base;  // Starting slot index in dev_batched_act_ / dev_batched_out_
    uint8_t slot_k[8];       // Phase XT-6 Track 1: ascending expert-ID rank in [0, K) per token hit
};
static_assert((sizeof(Ds4ExpertTaskDesc) % 64u) == 0u, "Ds4ExpertTaskDesc must be 64-byte aligned");

/// Compact per-token active expert count passed by value to DeterministicSlotReduceKernel (max tc = 8).
struct Ds4TokKCounts {
    uint8_t n[8];
};

namespace detail_ds4_moe {

/// Row-wise RMSNorm: y[t, d] = x[t, d] * rsqrt(mean(x^2) + eps) * (w ? w[d] : 1.0f).
/// Optional `x_stride` (0 -> D) enables zero-copy split-RMSNorm directly from a fused vertical projection buffer.
struct RmsNormRowsKernel {
    const float* x;   // [T, x_stride]
    const float* w;   // [D] or nullptr
    float* y;         // [T, D]
    uint32_t T;
    uint32_t D;
    float eps;
    uint32_t x_stride;
    sycl::local_accessor<float, 1> smem;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        const uint32_t xs = (x_stride != 0u) ? x_stride : D;
        const float* xt = x + (size_t) t * xs;
        float* yt = y + (size_t) t * D;

        float ss = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            const float v = xt[d];
            ss = sycl::fma(v, v, ss);
        }
        auto sg = it.get_sub_group();
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = ss;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t s = 0; s < lsz / 16u; ++s) tot += smem[s];
            smem[0] = 1.0f / sycl::sqrt(tot / (float) D + eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        if (w != nullptr) {
            for (uint32_t d = lid; d < D; d += lsz) yt[d] = xt[d] * inv * w[d];
        } else {
            for (uint32_t d = lid; d < D; d += lsz) yt[d] = xt[d] * inv;
        }
    }
};

/// P0-3: Pure-FP32 sqrt(softplus(logits)) MoE Router Top-K selection + unbiased weight normalization.
/// Phase DS-4: selects `bias_vl` (exp_probs_b_vl.bias) for vision tokens (`is_dead[t] != 0`) while keeping
/// the text path (`is_dead == nullptr || is_dead[t] == 0`) bit-for-bit identical to `bias` (exp_probs_b.bias).
struct RouterSqrtSoftplusTopKKernel {
    const float* logits;
    const float* bias;
    const float* bias_vl;
    const uint8_t* is_dead;
    const int16_t* pinned_ids;
    int32_t* out_ids;
    float* out_weights;
    uint32_t T;
    uint32_t n_expert;
    uint32_t K;
    float weights_scale;
    sycl::local_accessor<float, 1> sm_scores;  // [512]
    sycl::local_accessor<float, 1> sm_biased;  // [512]

    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        const float* lt = logits + (size_t) t * n_expert;
        const bool use_vl = (is_dead != nullptr && is_dead[t] != 0u && bias_vl != nullptr);
        const float* b_sel = use_vl ? bias_vl : bias;

        for (uint32_t e = lid; e < n_expert; e += lsz) {
            const float z = lt[e];
            const float sp = (z > 0.0f ? z : 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(z)));
            const float sc = sycl::sqrt(sp > 0.0f ? sp : 0.0f);
            sm_scores[e] = sc;
            sm_biased[e] = sc + (b_sel != nullptr ? b_sel[e] : 0.0f);
        }
        sycl::group_barrier(it.get_group());

        if (lid == 0u) {
            int32_t* ids = out_ids + (size_t) t * K;
            float* wts = out_weights + (size_t) t * K;
            if (pinned_ids != nullptr) {
                const int16_t* p = pinned_ids + (size_t) t * K;
                for (uint32_t i = 0; i < K; ++i) ids[i] = (int32_t) p[i];
            } else {
                for (uint32_t i = 0; i < K; ++i) {
                    float best_v = -1e38f;
                    int32_t best_e = 0;
                    for (uint32_t e = 0; e < n_expert; ++e) {
                        const float v = sm_biased[e];
                        if (v > best_v) {
                            best_v = v;
                            best_e = (int32_t) e;
                        }
                    }
                    ids[i] = best_e;
                    sm_biased[(uint32_t) best_e] = -1e38f;
                }
            }
            float sum_s = 1e-20f;
            for (uint32_t i = 0; i < K; ++i) sum_s += sm_scores[(uint32_t) ids[i]];
            const float inv_s = weights_scale / sum_s;
            for (uint32_t i = 0; i < K; ++i) wts[i] = sm_scores[(uint32_t) ids[i]] * inv_s;
        }
    }
};

/// Phase XT-8A v2: Single-WG (256 WI) T-parallel Graph-safe Router Top-K + Pinned USM Doorbell kernel (`T <= 6`).
/// Exact 0-ULP tie-break parity with `RouterSqrtSoftplusTopKKernel`: computes all `T * n_expert` softplus+sqrt+bias
/// in 1 parallel pass (1 barrier instead of 2*T), runs Top-K in parallel across `lid < T` lanes, writes directly to
/// Pinned USM `Ds4DecodeSyncSlot` (optionally copying `ffn_h_norm` only when `*need_h_x_ptr != 0`), then executes a
/// single system-scope release fence + atomic_ref release store on `route_seq`.
struct RouterSqrtSoftplusTopKDoorbellKernel {
    const float* logits;          // [T, n_expert]
    const float* bias;            // [n_expert]
    const float* bias_vl;         // [n_expert] or nullptr
    const uint8_t* is_dead;       // [T] or nullptr
    const float* ffn_h_norm;      // [T, D] (copied into slot->h_norm iff *need_h_x_ptr != 0)
    archi_own::ds4_tree::Ds4DecodeSyncSlot* slot;
    const uint32_t* step_seq_ptr; // Device USM &d_step_ctrl_->step_seq
    const uint32_t* need_h_x_ptr; // Device USM &d_step_ctrl_->need_h_x
    uint32_t T;
    uint32_t n_expert;
    uint32_t K;
    uint32_t D;
    float weights_scale;
    sycl::local_accessor<float, 1> sm_scores;  // [T * n_expert]
    sycl::local_accessor<float, 1> sm_biased;  // [T * n_expert]

    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        auto grp = it.get_group();

        const uint32_t total_te = T * n_expert;
        for (uint32_t idx = lid; idx < total_te; idx += lsz) {
            const uint32_t t = idx / n_expert;
            const uint32_t e = idx - t * n_expert;
            const bool use_vl = (is_dead != nullptr && is_dead[t] != 0u && bias_vl != nullptr);
            const float* b_sel = use_vl ? bias_vl : bias;
            const float z = logits[idx];
            const float sp = (z > 0.0f ? z : 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(z)));
            const float sc = sycl::sqrt(sp > 0.0f ? sp : 0.0f);
            sm_scores[idx] = sc;
            sm_biased[idx] = sc + (b_sel != nullptr ? b_sel[e] : 0.0f);
        }
        sycl::group_barrier(grp);

        if (lid < T) {
            const uint32_t t = lid;
            const uint32_t base = t * n_expert;
            int32_t local_ids[archi_own::ds4_tree::kDs4MaxDoorbellTopK];
            float local_wts[archi_own::ds4_tree::kDs4MaxDoorbellTopK];
            for (uint32_t i = 0u; i < K; ++i) {
                float best_v = -1e38f;
                int32_t best_e = 0;
                for (uint32_t e = 0u; e < n_expert; ++e) {
                    const float v = sm_biased[base + e];
                    if (v > best_v) {
                        best_v = v;
                        best_e = (int32_t) e;
                    }
                }
                local_ids[i] = best_e;
                sm_biased[base + (uint32_t) best_e] = -1e38f;
            }
            float sum_s = 1e-20f;
            for (uint32_t i = 0u; i < K; ++i) sum_s += sm_scores[base + (uint32_t) local_ids[i]];
            const float inv_s = weights_scale / sum_s;
            for (uint32_t i = 0u; i < K; ++i) local_wts[i] = sm_scores[base + (uint32_t) local_ids[i]] * inv_s;

            int32_t* ids = slot->rids + (size_t) t * K;
            float* wts = slot->rwts + (size_t) t * K;
            for (uint32_t i = 0u; i < K; ++i) ids[i] = local_ids[i];
            for (uint32_t i = 0u; i < K; ++i) wts[i] = local_wts[i];
        }

        if (need_h_x_ptr != nullptr && *need_h_x_ptr != 0u && ffn_h_norm != nullptr) {
            const size_t total = (size_t) T * D;
            for (size_t idx = lid; idx < total; idx += lsz) {
                slot->h_norm[idx] = ffn_h_norm[idx];
            }
        }
        sycl::group_barrier(grp);

        if (lid == 0u) {
            slot->tc = T;
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>(const_cast<uint32_t&>(slot->route_seq))
                .store(*step_seq_ptr, sycl::memory_order::release);
        }
    }
};

/// P0-4: Asymmetric SwiGLU clamp: up in [-clamp, +clamp], gate <= +clamp (NO lower clamp!), out = silu(gate) * up.
struct SwiGluAsymKernel {
    const float* gate;
    const float* up;
    float* out;
    size_t count;
    float clamp_val;

    void operator()(sycl::id<1> id) const {
#pragma clang fp reciprocal(off)
        const size_t i = id[0];
        if (i >= count) return;
        float g = gate[i];
        float u = up[i];
        if (g > clamp_val) g = clamp_val;
        if (u > clamp_val) u = clamp_val;
        if (u < -clamp_val) u = -clamp_val;
        const float silu_g = g / (1.0f + sycl::exp(-g));
        out[i] = silu_g * u;
    }
};

/// Convert F32 [T, K] to row-scaled FP16 [T, K] + `row_scales[T]` so FP16 XMX never overflows or underflows.
struct F32ToScaledF16Kernel {
    const float* src;
    sycl::half* dst;
    float* row_scales;
    uint32_t T;
    uint32_t K;
    sycl::local_accessor<float, 1> smem;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        const float* sr = src + (size_t) t * K;
        sycl::half* dr = dst + (size_t) t * K;

        float amax = 0.0f;
        for (uint32_t k = lid; k < K; k += lsz) amax = sycl::fmax(amax, sycl::fabs(sr[k]));
        auto sg = it.get_sub_group();
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = amax;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float mx = 0.0f;
            for (uint32_t s = 0; s < lsz / 16u; ++s) mx = sycl::fmax(mx, smem[s]);
            float sc = 1.0f, inv = 1.0f;
            if (mx > 0.0f) {
                const uint32_t mx_u = sycl::bit_cast<uint32_t>(mx);
                int32_t exp_mx = (int32_t) ((mx_u >> 23) & 0xFFu) - 127;
                if (exp_mx < -126) exp_mx = -126;
                int32_t shift = exp_mx - 8;
                if (shift < -120) shift = -120;
                if (shift > 120) shift = 120;
                sc = sycl::bit_cast<float>((uint32_t) (shift + 127) << 23);
                inv = sycl::bit_cast<float>((uint32_t) (127 - shift) << 23);
            }
            smem[0] = inv;
            row_scales[t] = sc;
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        for (uint32_t k = lid; k < K; k += lsz) dr[k] = sycl::half(sr[k] * inv);
    }
};

struct RescaleRowsKernel {
    float* Y;
    const float* row_scales;
    uint32_t T;
    uint32_t N;
    uint32_t ldy;

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t n = (uint32_t) it.get_global_id(1);
        if (t >= T || n >= N) return;
        const float sc = row_scales[t];
        if (sc != 1.0f) Y[(size_t) t * ldy + n] *= sc;
    }
};

struct FlatToF16Kernel {
    const void* src;
    sycl::half* dst;
    size_t count;
    int32_t ggml_type;  // 0 = F32, 1 = F16, 30 = BF16

    void operator()(sycl::id<1> id) const {
        const size_t i = id[0];
        if (i >= count) return;
        if (ggml_type == 0) dst[i] = sycl::half(reinterpret_cast<const float*>(src)[i]);
        else if (ggml_type == 1) dst[i] = reinterpret_cast<const sycl::half*>(src)[i];
        else if (ggml_type == 30) {
            const uint16_t b = reinterpret_cast<const uint16_t*>(src)[i];
            dst[i] = sycl::half(sycl::bit_cast<float>((uint32_t) b << 16));
        }
    }
};

// =================================================================================================
// Zero-barrier inner-loop Split-K (P=4) Compile-Time Specialized Xe2 SIMD16 GEMV Kernels
// =================================================================================================

constexpr uint32_t kSplitP = 4u;  // 4 SIMD16 subgroups = 64 WI per output row

/// Compile-time single-type superblock dequantizer (covers ALL DS4 quantized types; zero runtime switch!).
template <int TYPE, typename Out>
inline void dq_one_ds4(const void* vx, int64_t ibs, const Out& o, int tid) {
    if constexpr (TYPE == 16) own::iq_dequant_b70::dq_iq2_xxs(vx, ibs, o, tid);
    else if constexpr (TYPE == 17) own::iq_dequant_b70::dq_iq2_xs(vx, ibs, o, tid);
    else if constexpr (TYPE == 18) own::iq_dequant_b70::dq_iq3_xxs(vx, ibs, o, tid);
    else if constexpr (TYPE == 19) own::iq_dequant_b70::dq_iq1_s(vx, ibs, o, tid);
    else if constexpr (TYPE == 22) own::iq_dequant_b70::dq_iq2_s(vx, ibs, o, tid);
    else if constexpr (TYPE == 10) own::iq_dequant_b70::dq_q2_k(vx, ibs, o, tid);
    else if constexpr (TYPE == 12) own::iq_dequant_b70::dq_q4_k(vx, ibs, o, tid);
    else if constexpr (TYPE == 13) own::iq_dequant_b70::dq_q5_k(vx, ibs, o, tid);
    else if constexpr (TYPE == 14) own::iq_dequant_b70::dq_q6_k(vx, ibs, o, tid);
    else if constexpr (TYPE == 8)  own::iq_dequant_b70::dq_q8_0(vx, ibs, o, tid);
    else static_assert(TYPE == 16, "dq_one_ds4: unsupported type");
}

/// Direct L1-cached activation dot-product collector (zero SLM copy, zero inner-loop barrier!).
template <int NC>
struct DotAccumDirect {
    const float* X;
    size_t base;
    uint32_t x_stride;
    float* acc;

    template <int M>
    void put(int off, const float* vals) const {
        const size_t k0 = base + (size_t) off;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float* xc = X + (size_t) c * x_stride + k0;
            float s = acc[c];
#pragma unroll
            for (int j = 0; j < M; ++j) s = sycl::fma(vals[j], xc[j], s);
            acc[c] = s;
        }
    }
};

/// Direct L1-cached indexed collector for batched multi-expert gate/up (zero Gather, zero inner-loop barrier!).
template <int MAX_NT>
struct DotAccumIndexed {
    const float* X;      // dev_h_norm_ [tc, D]
    const int32_t* tids; // td.tids[0..nt-1]
    size_t base;
    uint32_t D;
    float* acc;
    uint32_t nt;

    template <int M>
    void put(int off, const float* vals) const {
        const size_t k0 = base + (size_t) off;
        if constexpr (MAX_NT == 1) {
            const float* xc = X + (size_t) tids[0] * D + k0;
            float s = acc[0];
#pragma unroll
            for (int j = 0; j < M; ++j) s = sycl::fma(vals[j], xc[j], s);
            acc[0] = s;
        } else {
            for (uint32_t c = 0; c < nt; ++c) {
                const float* xc = X + (size_t) tids[c] * D + k0;
                float s = acc[c];
#pragma unroll
                for (int j = 0; j < M; ++j) s = sycl::fma(vals[j], xc[j], s);
                acc[c] = s;
            }
        }
    }
};

/// Direct L1-cached contiguous collector for batched multi-expert down (zero inner-loop barrier!).
template <int MAX_NT>
struct DotAccumContigDyn {
    const float* X;      // batched_act + out_slot_base * d_ff
    size_t base;
    uint32_t stride;
    float* acc;
    uint32_t nt;

    template <int M>
    void put(int off, const float* vals) const {
        const size_t k0 = base + (size_t) off;
        if constexpr (MAX_NT == 1) {
            const float* xc = X + k0;
            float s = acc[0];
#pragma unroll
            for (int j = 0; j < M; ++j) s = sycl::fma(vals[j], xc[j], s);
            acc[0] = s;
        } else {
            for (uint32_t c = 0; c < nt; ++c) {
                const float* xc = X + (size_t) c * stride + k0;
                float s = acc[c];
#pragma unroll
                for (int j = 0; j < M; ++j) s = sycl::fma(vals[j], xc[j], s);
                acc[c] = s;
            }
        }
    }
};

/// Helper: unpack 8 int8 weights (2x uint32) and FMA with 8 contiguous FP32 activations.
template <int NC>
inline void q80_dot8_f32(const int8_t* qp, float d, const float* X, size_t k0, uint32_t x_stride, float (&acc)[NC]) {
    uint32_t u0, u1;
    std::memcpy(&u0, qp, 4);
    std::memcpy(&u1, qp + 4, 4);
    const float w0 = d * (float) (int8_t) (u0 & 0xFFu);
    const float w1 = d * (float) (int8_t) ((u0 >> 8) & 0xFFu);
    const float w2 = d * (float) (int8_t) ((u0 >> 16) & 0xFFu);
    const float w3 = d * (float) (int8_t) ((u0 >> 24) & 0xFFu);
    const float w4 = d * (float) (int8_t) (u1 & 0xFFu);
    const float w5 = d * (float) (int8_t) ((u1 >> 8) & 0xFFu);
    const float w6 = d * (float) (int8_t) ((u1 >> 16) & 0xFFu);
    const float w7 = d * (float) (int8_t) ((u1 >> 24) & 0xFFu);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float* xc = X + (size_t) c * x_stride + k0;
        float s = acc[c];
        s = sycl::fma(w0, xc[0], s);
        s = sycl::fma(w1, xc[1], s);
        s = sycl::fma(w2, xc[2], s);
        s = sycl::fma(w3, xc[3], s);
        s = sycl::fma(w4, xc[4], s);
        s = sycl::fma(w5, xc[5], s);
        s = sycl::fma(w6, xc[6], s);
        s = sycl::fma(w7, xc[7], s);
        acc[c] = s;
    }
}

/// Split-K (P=4) Xe2 SIMD16 Dense (F32 / F16 / BF16) GEMV — zero inner-loop barrier!
template <int NC, int DENSE_TY>
struct DenseGemvSplitKKernel {
    const void* W;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> sm_red;  // [NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= N) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();  // 0..3
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15
        const uint32_t lid = part * 16u + lane;                     // 0..63

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        if constexpr (DENSE_TY == 0) {
            const float* wr = reinterpret_cast<const float*>(W) + (size_t) r * K;
            for (uint32_t k = lid; k < K; k += 64u) {
                const float wv = wr[k];
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[c] = sycl::fma(wv, X[(size_t) c * x_stride + k], acc[c]);
            }
        } else if constexpr (DENSE_TY == 1) {
            const sycl::half* wr = reinterpret_cast<const sycl::half*>(W) + (size_t) r * K;
            for (uint32_t k = lid; k < K; k += 64u) {
                const float wv = (float) wr[k];
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[c] = sycl::fma(wv, X[(size_t) c * x_stride + k], acc[c]);
            }
        } else {
            const uint16_t* wr = reinterpret_cast<const uint16_t*>(W) + (size_t) r * K;
            for (uint32_t k = lid; k < K; k += 64u) {
                const float wv = sycl::bit_cast<float>((uint32_t) wr[k] << 16);
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[c] = sycl::fma(wv, X[(size_t) c * x_stride + k], acc[c]);
            }
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) sm_red[c * (int) kSplitP + (int) part] = s;
        }
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float tot = sm_red[c * 4 + 0] + sm_red[c * 4 + 1] + sm_red[c * 4 + 2] + sm_red[c * 4 + 3];
                float& dst = Y[(size_t) c * y_stride + r];
                dst = accumulate ? (dst + tot) : tot;
            }
        }
    }
};

/// Dedicated Split-K (P=4) Coalesced Xe2 SIMD16 Q8_0 GEMV — 16 lanes = 4 blocks (128 B/step), 0 inner-loop barriers!
template <int NC>
struct Q80GemvSplitKKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> sm_red;  // [NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= N) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();  // 0..3
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15
        const uint32_t blk_in = lane >> 2;                          // 0..3 (4 blocks/subgroup step)
        const uint32_t q4 = lane & 3u;                              // 0..3 (8 bytes/lane)

        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) r * row_bytes);
        const uint32_t nb = K / 32u;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        for (uint32_t b = part * 4u + blk_in; b < nb; b += kSplitP * 4u) {
            const auto& blk = blks[b];
            q80_dot8_f32<NC>(blk.qs + q4 * 8u, (float) blk.d, X, (size_t) b * 32u + q4 * 8u, x_stride, acc);
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) sm_red[c * (int) kSplitP + (int) part] = s;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float tot = sm_red[c * 4 + 0] + sm_red[c * 4 + 1] + sm_red[c * 4 + 2] + sm_red[c * 4 + 3];
                float& dst = Y[(size_t) c * y_stride + r];
                dst = accumulate ? (dst + tot) : tot;
            }
        }
    }
};

/// Dedicated Split-K (P=4) Xe2 SIMD16 Q6_K GEMV (`output.weight [129280,5120]` hotspot) — 0 inner-loop barriers!
template <int NC>
struct Q6KGemvSplitKKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> sm_red;  // [NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= N) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();  // 0..3
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15

        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) r * row_bytes);
        const uint32_t nsb = K / 256u;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        for (uint32_t sb = part; sb < nsb; sb += kSplitP) {
            const own::iq_ggml::block_q6_K* x = blks + sb;
            const float d = (float) x->d;
            const size_t sb_off = (size_t) sb * 256u;
#pragma unroll
            for (int ip = 0; ip < 2; ++ip) {
                const uint8_t* ql_base = x->ql + (ptrdiff_t) 64 * ip;
                const uint8_t* qh_base = x->qh + (ptrdiff_t) 32 * ip;
                const int8_t* sc0 = x->scales + 8 * ip;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int il = (int) lane + 16 * h;
                    const uint8_t ql0 = ql_base[il];
                    const uint8_t ql1 = ql_base[il + 32];
                    const uint8_t qh = qh_base[il];
                    const int8_t* sc = sc0 + h;
                    const float w0 = d * (float) sc[0] * (float) ((int) ((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32);
                    const float w1 = d * (float) sc[2] * (float) ((int) ((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32);
                    const float w2 = d * (float) sc[4] * (float) ((int) ((ql0 >> 4)    | (((qh >> 4) & 3u) << 4)) - 32);
                    const float w3 = d * (float) sc[6] * (float) ((int) ((ql1 >> 4)    | (((qh >> 6) & 3u) << 4)) - 32);
                    const size_t base = sb_off + (size_t) (128 * ip + il);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float* xc = X + (size_t) c * x_stride + base;
                        float s = acc[c];
                        s = sycl::fma(w0, xc[0], s);
                        s = sycl::fma(w1, xc[32], s);
                        s = sycl::fma(w2, xc[64], s);
                        s = sycl::fma(w3, xc[96], s);
                        acc[c] = s;
                    }
                }
            }
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) sm_red[c * (int) kSplitP + (int) part] = s;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float tot = sm_red[c * 4 + 0] + sm_red[c * 4 + 1] + sm_red[c * 4 + 2] + sm_red[c * 4 + 3];
                float& dst = Y[(size_t) c * y_stride + r];
                dst = accumulate ? (dst + tot) : tot;
            }
        }
    }
};

// =================================================================================================
// Phase XT-8B: Xe2 High-Bandwidth Dedicated Q5_K / Fused Q6_K / SLM-X Multi-Row SIMT Kernels
// (Strict FP32 FMA parity, 0 global staging, 0 ContractionOff, 0 h.depends_on)
// =================================================================================================
inline void ds4_get_q5k_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <int NC>
struct Q5KGemvSplitKKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> sm_red;  // [NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= N) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + (size_t) r * row_bytes);
        const uint32_t nsb = K / 256u;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        const uint32_t j = lane >> 3;
        const uint32_t l0 = (lane & 7u) * 4u;
        for (uint32_t sb = part; sb < nsb; sb += kSplitP) {
            const own::iq_ggml::block_q5_K* b = blks + sb;
            const float dall = (float) b->dm[0];
            const float dmin = (float) b->dm[1];
            const size_t sb_off = (size_t) sb * 256u;
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t chunk = j * 2u + p;
                const int is = (int) (chunk * 2u);
                uint8_t sc0, m0, sc1, m1;
                ds4_get_q5k_scale_min(is, b->scales, sc0, m0);
                ds4_get_q5k_scale_min(is + 1, b->scales, sc1, m1);
                const float d0 = dall * (float) sc0, mn0 = dmin * (float) m0;
                const float d1 = dall * (float) sc1, mn1 = dmin * (float) m1;
                const uint8_t* q = b->qs + chunk * 32u + l0;
                const uint8_t* hm = b->qh + l0;
                const uint8_t u0 = (uint8_t) (1u << (chunk * 2u));
                const uint8_t u1 = (uint8_t) (2u << (chunk * 2u));
                float wlo[4], whi[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint8_t qb = q[k];
                    const uint8_t hb = hm[k];
                    wlo[k] = d0 * (float) ((qb & 0x0Fu) + ((hb & u0) ? 16u : 0u)) - mn0;
                    whi[k] = d1 * (float) ((qb >> 4)    + ((hb & u1) ? 16u : 0u)) - mn1;
                }
                const size_t off_lo = sb_off + chunk * 64u + l0;
                const size_t off_hi = off_lo + 32u;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float* xlo = X + (size_t) c * x_stride + off_lo;
                    const float* xhi = X + (size_t) c * x_stride + off_hi;
                    float s = acc[c];
                    s = sycl::fma(wlo[0], xlo[0], s); s = sycl::fma(wlo[1], xlo[1], s);
                    s = sycl::fma(wlo[2], xlo[2], s); s = sycl::fma(wlo[3], xlo[3], s);
                    s = sycl::fma(whi[0], xhi[0], s); s = sycl::fma(whi[1], xhi[1], s);
                    s = sycl::fma(whi[2], xhi[2], s); s = sycl::fma(whi[3], xhi[3], s);
                    acc[c] = s;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) sm_red[c * (int) kSplitP + (int) part] = s;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float tot = sm_red[c * 4 + 0] + sm_red[c * 4 + 1] + sm_red[c * 4 + 2] + sm_red[c * 4 + 3];
                float& dst = Y[(size_t) c * y_stride + r];
                dst = accumulate ? (dst + tot) : tot;
            }
        }
    }
};

template <int NC>
struct Q80MultiRowSlmXSimtKernel {
    static constexpr uint32_t kRowsPerWg = 16u;
    static constexpr uint32_t kWg = 256u;
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N, K, x_stride, y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> s_x;  // [NC * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) it.get_group(0) * kRowsPerWg + sg_id;
        const bool valid_r = (r < N);
        const auto* blks = valid_r ? reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + (size_t) r * row_bytes) : nullptr;
        const uint32_t nsb = K / 256u;

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        for (uint32_t sb = 0u; sb < nsb; ++sb) {
            const size_t k0 = (size_t) sb * 256u;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                s_x[(size_t) c * 256u + lid] = X[(size_t) c * x_stride + k0 + lid];
            }
            sycl::group_barrier(grp);
            if (valid_r) {
                const auto* sb_blks = blks + sb * 8u;
#pragma unroll
                for (uint32_t bi = 0u; bi < 8u; ++bi) {
                    const auto* b = sb_blks + bi;
                    const float d = (float) b->d;
                    const float q0 = d * (float) b->qs[lane];
                    const float q1 = d * (float) b->qs[lane + 16u];
                    const uint32_t xoff = bi * 32u + lane;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float* xc = &s_x[(size_t) c * 256u + xoff];
                        acc[c] = sycl::fma(q1, xc[16], sycl::fma(q0, xc[0], acc[c]));
                    }
                }
            }
            if (sb + 1u < nsb) sycl::group_barrier(grp);
        }
        if (valid_r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    float& dst = Y[(size_t) c * y_stride + r];
                    dst = accumulate ? (dst + s) : s;
                }
            }
        }
    }
};

template <int NC>
struct Q6KMultiRowSlmXSimtKernel {
    static constexpr uint32_t kRowsPerWg = 16u;
    static constexpr uint32_t kWg = 256u;
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N, K, x_stride, y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> s_x;  // [NC * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) it.get_group(0) * kRowsPerWg + sg_id;
        const bool valid_r = (r < N);
        const auto* blks = valid_r ? reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + (size_t) r * row_bytes) : nullptr;
        const uint32_t nsb = K / 256u;

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        for (uint32_t sb = 0u; sb < nsb; ++sb) {
            const size_t k0 = (size_t) sb * 256u;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                s_x[(size_t) c * 256u + lid] = X[(size_t) c * x_stride + k0 + lid];
            }
            sycl::group_barrier(grp);
            if (valid_r) {
                const own::iq_ggml::block_q6_K* x = blks + sb;
                const float d = (float) x->d;
#pragma unroll
                for (int ip = 0; ip < 2; ++ip) {
                    const uint8_t* ql_base = x->ql + (ptrdiff_t) 64 * ip;
                    const uint8_t* qh_base = x->qh + (ptrdiff_t) 32 * ip;
                    const int8_t* sc0 = x->scales + 8 * ip;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int il = (int) lane + 16 * h;
                        const uint8_t ql0 = ql_base[il];
                        const uint8_t ql1 = ql_base[il + 32];
                        const uint8_t qh = qh_base[il];
                        const int8_t* sc = sc0 + h;
                        const float w0 = d * (float) sc[0] * (float) ((int) ((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32);
                        const float w1 = d * (float) sc[2] * (float) ((int) ((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32);
                        const float w2 = d * (float) sc[4] * (float) ((int) ((ql0 >> 4)    | (((qh >> 4) & 3u) << 4)) - 32);
                        const float w3 = d * (float) sc[6] * (float) ((int) ((ql1 >> 4)    | (((qh >> 6) & 3u) << 4)) - 32);
                        const uint32_t base = (uint32_t) (128 * ip + il);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const float* xc = &s_x[(size_t) c * 256u + base];
                            float s = acc[c];
                            s = sycl::fma(w0, xc[0], s);
                            s = sycl::fma(w1, xc[32], s);
                            s = sycl::fma(w2, xc[64], s);
                            s = sycl::fma(w3, xc[96], s);
                            acc[c] = s;
                        }
                    }
                }
            }
            if (sb + 1u < nsb) sycl::group_barrier(grp);
        }
        if (valid_r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    float& dst = Y[(size_t) c * y_stride + r];
                    dst = accumulate ? (dst + s) : s;
                }
            }
        }
    }
};

template <int NC>
struct Q5KMultiRowSlmXSimtKernel {
    static constexpr uint32_t kRowsPerWg = 16u;
    static constexpr uint32_t kWg = 256u;
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N, K, x_stride, y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> s_x;  // [NC * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) it.get_group(0) * kRowsPerWg + sg_id;
        const bool valid_r = (r < N);
        const auto* blks = valid_r ? reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + (size_t) r * row_bytes) : nullptr;
        const uint32_t nsb = K / 256u;

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        const uint32_t j = lane >> 3;
        const uint32_t l0 = (lane & 7u) * 4u;
        for (uint32_t sb = 0u; sb < nsb; ++sb) {
            const size_t k0 = (size_t) sb * 256u;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                s_x[(size_t) c * 256u + lid] = X[(size_t) c * x_stride + k0 + lid];
            }
            sycl::group_barrier(grp);
            if (valid_r) {
                const own::iq_ggml::block_q5_K* b = blks + sb;
                const float dall = (float) b->dm[0];
                const float dmin = (float) b->dm[1];
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t chunk = j * 2u + p;
                    const int is = (int) (chunk * 2u);
                    uint8_t sc0, m0, sc1, m1;
                    ds4_get_q5k_scale_min(is, b->scales, sc0, m0);
                    ds4_get_q5k_scale_min(is + 1, b->scales, sc1, m1);
                    const float d0 = dall * (float) sc0, mn0 = dmin * (float) m0;
                    const float d1 = dall * (float) sc1, mn1 = dmin * (float) m1;
                    const uint8_t* q = b->qs + chunk * 32u + l0;
                    const uint8_t* hm = b->qh + l0;
                    const uint8_t u0 = (uint8_t) (1u << (chunk * 2u));
                    const uint8_t u1 = (uint8_t) (2u << (chunk * 2u));
                    float wlo[4], whi[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = q[k];
                        const uint8_t hb = hm[k];
                        wlo[k] = d0 * (float) ((qb & 0x0Fu) + ((hb & u0) ? 16u : 0u)) - mn0;
                        whi[k] = d1 * (float) ((qb >> 4)    + ((hb & u1) ? 16u : 0u)) - mn1;
                    }
                    const uint32_t off_lo = chunk * 64u + l0;
                    const uint32_t off_hi = off_lo + 32u;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float* xlo = &s_x[(size_t) c * 256u + off_lo];
                        const float* xhi = &s_x[(size_t) c * 256u + off_hi];
                        float s = acc[c];
                        s = sycl::fma(wlo[0], xlo[0], s); s = sycl::fma(wlo[1], xlo[1], s);
                        s = sycl::fma(wlo[2], xlo[2], s); s = sycl::fma(wlo[3], xlo[3], s);
                        s = sycl::fma(whi[0], xhi[0], s); s = sycl::fma(whi[1], xhi[1], s);
                        s = sycl::fma(whi[2], xhi[2], s); s = sycl::fma(whi[3], xhi[3], s);
                        acc[c] = s;
                    }
                }
            }
            if (sb + 1u < nsb) sycl::group_barrier(grp);
        }
        if (valid_r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    float& dst = Y[(size_t) c * y_stride + r];
                    dst = accumulate ? (dst + s) : s;
                }
            }
        }
    }
};

template <int NC>
struct GroupedQ5KSplitKKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t G, N_g, K_g, x_stride, y_stride;
    sycl::local_accessor<float, 1> sm_red;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t r = (uint32_t) it.get_group(1);
        if (g >= G || r >= N_g) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q5_K*>(W + ((size_t) g * N_g + r) * row_bytes);
        const uint32_t nsb = K_g / 256u;
        const size_t x_col0 = (size_t) g * K_g;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        const uint32_t j = lane >> 3;
        const uint32_t l0 = (lane & 7u) * 4u;
        for (uint32_t sb = part; sb < nsb; sb += kSplitP) {
            const own::iq_ggml::block_q5_K* b = blks + sb;
            const float dall = (float) b->dm[0];
            const float dmin = (float) b->dm[1];
            const size_t sb_off = x_col0 + (size_t) sb * 256u;
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t chunk = j * 2u + p;
                const int is = (int) (chunk * 2u);
                uint8_t sc0, m0, sc1, m1;
                ds4_get_q5k_scale_min(is, b->scales, sc0, m0);
                ds4_get_q5k_scale_min(is + 1, b->scales, sc1, m1);
                const float d0 = dall * (float) sc0, mn0 = dmin * (float) m0;
                const float d1 = dall * (float) sc1, mn1 = dmin * (float) m1;
                const uint8_t* q = b->qs + chunk * 32u + l0;
                const uint8_t* hm = b->qh + l0;
                const uint8_t u0 = (uint8_t) (1u << (chunk * 2u));
                const uint8_t u1 = (uint8_t) (2u << (chunk * 2u));
                float wlo[4], whi[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint8_t qb = q[k];
                    const uint8_t hb = hm[k];
                    wlo[k] = d0 * (float) ((qb & 0x0Fu) + ((hb & u0) ? 16u : 0u)) - mn0;
                    whi[k] = d1 * (float) ((qb >> 4)    + ((hb & u1) ? 16u : 0u)) - mn1;
                }
                const size_t off_lo = sb_off + chunk * 64u + l0;
                const size_t off_hi = off_lo + 32u;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float* xlo = X + (size_t) c * x_stride + off_lo;
                    const float* xhi = X + (size_t) c * x_stride + off_hi;
                    float s = acc[c];
                    s = sycl::fma(wlo[0], xlo[0], s); s = sycl::fma(wlo[1], xlo[1], s);
                    s = sycl::fma(wlo[2], xlo[2], s); s = sycl::fma(wlo[3], xlo[3], s);
                    s = sycl::fma(whi[0], xhi[0], s); s = sycl::fma(whi[1], xhi[1], s);
                    s = sycl::fma(whi[2], xhi[2], s); s = sycl::fma(whi[3], xhi[3], s);
                    acc[c] = s;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) sm_red[c * (int) kSplitP + (int) part] = s;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
            const size_t y_col = (size_t) g * N_g + r;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                Y[(size_t) c * y_stride + y_col] =
                    sm_red[c * 4 + 0] + sm_red[c * 4 + 1] + sm_red[c * 4 + 2] + sm_red[c * 4 + 3];
            }
        }
    }
};

// ---- Phase XT-11C: Native Q4_K (ggml_type == 12, 144 B / 256 elems) SIMT / SLM-X / Grouped / FusedGU kernels ----
template <int NC>
struct Q4KGemvSplitKKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> sm_red;  // [NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= N) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q4_K*>(W + (size_t) r * row_bytes);
        const uint32_t nsb = K / 256u;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        const uint32_t j = lane >> 3;
        const uint32_t l0 = (lane & 7u) * 4u;
        for (uint32_t sb = part; sb < nsb; sb += kSplitP) {
            const own::iq_ggml::block_q4_K* b = blks + sb;
            const float dall = (float) b->dm[0];
            const float dmin = (float) b->dm[1];
            const size_t sb_off = (size_t) sb * 256u;
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t chunk = j * 2u + p;
                const int is = (int) (chunk * 2u);
                uint8_t sc0, m0, sc1, m1;
                ds4_get_q5k_scale_min(is, b->scales, sc0, m0);
                ds4_get_q5k_scale_min(is + 1, b->scales, sc1, m1);
                const float d0 = dall * (float) sc0, mn0 = dmin * (float) m0;
                const float d1 = dall * (float) sc1, mn1 = dmin * (float) m1;
                const uint8_t* q = b->qs + chunk * 32u + l0;
                float wlo[4], whi[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint8_t qb = q[k];
                    wlo[k] = d0 * (float) (qb & 0x0Fu) - mn0;
                    whi[k] = d1 * (float) (qb >> 4)    - mn1;
                }
                const size_t off_lo = sb_off + chunk * 64u + l0;
                const size_t off_hi = off_lo + 32u;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float* xlo = X + (size_t) c * x_stride + off_lo;
                    const float* xhi = X + (size_t) c * x_stride + off_hi;
                    float s = acc[c];
                    s = sycl::fma(wlo[0], xlo[0], s); s = sycl::fma(wlo[1], xlo[1], s);
                    s = sycl::fma(wlo[2], xlo[2], s); s = sycl::fma(wlo[3], xlo[3], s);
                    s = sycl::fma(whi[0], xhi[0], s); s = sycl::fma(whi[1], xhi[1], s);
                    s = sycl::fma(whi[2], xhi[2], s); s = sycl::fma(whi[3], xhi[3], s);
                    acc[c] = s;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) sm_red[c * (int) kSplitP + (int) part] = s;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float tot = sm_red[c * 4 + 0] + sm_red[c * 4 + 1] + sm_red[c * 4 + 2] + sm_red[c * 4 + 3];
                float& dst = Y[(size_t) c * y_stride + r];
                dst = accumulate ? (dst + tot) : tot;
            }
        }
    }
};

template <int NC>
struct Q4KMultiRowSlmXSimtKernel {
    static constexpr uint32_t kRowsPerWg = 16u;
    static constexpr uint32_t kWg = 256u;
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N, K, x_stride, y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> s_x;  // [NC * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) it.get_group(0) * kRowsPerWg + sg_id;
        const bool valid_r = (r < N);
        const auto* blks = valid_r ? reinterpret_cast<const own::iq_ggml::block_q4_K*>(W + (size_t) r * row_bytes) : nullptr;
        const uint32_t nsb = K / 256u;

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        const uint32_t j = lane >> 3;
        const uint32_t l0 = (lane & 7u) * 4u;
        for (uint32_t sb = 0u; sb < nsb; ++sb) {
            const size_t k0 = (size_t) sb * 256u;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                s_x[(size_t) c * 256u + lid] = X[(size_t) c * x_stride + k0 + lid];
            }
            sycl::group_barrier(grp);
            if (valid_r) {
                const own::iq_ggml::block_q4_K* b = blks + sb;
                const float dall = (float) b->dm[0];
                const float dmin = (float) b->dm[1];
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t chunk = j * 2u + p;
                    const int is = (int) (chunk * 2u);
                    uint8_t sc0, m0, sc1, m1;
                    ds4_get_q5k_scale_min(is, b->scales, sc0, m0);
                    ds4_get_q5k_scale_min(is + 1, b->scales, sc1, m1);
                    const float d0 = dall * (float) sc0, mn0 = dmin * (float) m0;
                    const float d1 = dall * (float) sc1, mn1 = dmin * (float) m1;
                    const uint8_t* q = b->qs + chunk * 32u + l0;
                    float wlo[4], whi[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t qb = q[k];
                        wlo[k] = d0 * (float) (qb & 0x0Fu) - mn0;
                        whi[k] = d1 * (float) (qb >> 4)    - mn1;
                    }
                    const uint32_t off_lo = chunk * 64u + l0;
                    const uint32_t off_hi = off_lo + 32u;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const size_t cb = (size_t) c * 256u;
                        float s = acc[c];
                        s = sycl::fma(wlo[0], s_x[cb + off_lo + 0u], s);
                        s = sycl::fma(wlo[1], s_x[cb + off_lo + 1u], s);
                        s = sycl::fma(wlo[2], s_x[cb + off_lo + 2u], s);
                        s = sycl::fma(wlo[3], s_x[cb + off_lo + 3u], s);
                        s = sycl::fma(whi[0], s_x[cb + off_hi + 0u], s);
                        s = sycl::fma(whi[1], s_x[cb + off_hi + 1u], s);
                        s = sycl::fma(whi[2], s_x[cb + off_hi + 2u], s);
                        s = sycl::fma(whi[3], s_x[cb + off_hi + 3u], s);
                        acc[c] = s;
                    }
                }
            }
            sycl::group_barrier(grp);
        }
        if (valid_r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    float& dst = Y[(size_t) c * y_stride + r];
                    dst = accumulate ? (dst + s) : s;
                }
            }
        }
    }
};

template <int NC>
struct GroupedQ4KSplitKKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t G, N_g, K_g, x_stride, y_stride;
    sycl::local_accessor<float, 1> sm_red;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t r = (uint32_t) it.get_group(1);
        if (g >= G || r >= N_g) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q4_K*>(W + ((size_t) g * N_g + r) * row_bytes);
        const uint32_t nsb = K_g / 256u;
        const size_t x_col0 = (size_t) g * K_g;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        const uint32_t j = lane >> 3;
        const uint32_t l0 = (lane & 7u) * 4u;
        for (uint32_t sb = part; sb < nsb; sb += kSplitP) {
            const own::iq_ggml::block_q4_K* b = blks + sb;
            const float dall = (float) b->dm[0];
            const float dmin = (float) b->dm[1];
            const size_t sb_off = x_col0 + (size_t) sb * 256u;
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t chunk = j * 2u + p;
                const int is = (int) (chunk * 2u);
                uint8_t sc0, m0, sc1, m1;
                ds4_get_q5k_scale_min(is, b->scales, sc0, m0);
                ds4_get_q5k_scale_min(is + 1, b->scales, sc1, m1);
                const float d0 = dall * (float) sc0, mn0 = dmin * (float) m0;
                const float d1 = dall * (float) sc1, mn1 = dmin * (float) m1;
                const uint8_t* q = b->qs + chunk * 32u + l0;
                float wlo[4], whi[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint8_t qb = q[k];
                    wlo[k] = d0 * (float) (qb & 0x0Fu) - mn0;
                    whi[k] = d1 * (float) (qb >> 4)    - mn1;
                }
                const size_t off_lo = sb_off + chunk * 64u + l0;
                const size_t off_hi = off_lo + 32u;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float* xlo = X + (size_t) c * x_stride + off_lo;
                    const float* xhi = X + (size_t) c * x_stride + off_hi;
                    float s = acc[c];
                    s = sycl::fma(wlo[0], xlo[0], s); s = sycl::fma(wlo[1], xlo[1], s);
                    s = sycl::fma(wlo[2], xlo[2], s); s = sycl::fma(wlo[3], xlo[3], s);
                    s = sycl::fma(whi[0], xhi[0], s); s = sycl::fma(whi[1], xhi[1], s);
                    s = sycl::fma(whi[2], xhi[2], s); s = sycl::fma(whi[3], xhi[3], s);
                    acc[c] = s;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) sm_red[c * (int) kSplitP + (int) part] = s;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
            const size_t y_col = (size_t) g * N_g + r;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                Y[(size_t) c * y_stride + y_col] =
                    sm_red[c * 4 + 0] + sm_red[c * 4 + 1] + sm_red[c * 4 + 2] + sm_red[c * 4 + 3];
            }
        }
    }
};

template <int NC>
struct FusedGateUpSwigluQ4KSplitKKernel {
    const uint8_t* Wg;
    const uint8_t* Wu;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N, K, x_stride, y_stride;
    float clamp_val;
    sycl::local_accessor<float, 1> sm_red;  // [2 * NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= N) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const auto* blks_g = reinterpret_cast<const own::iq_ggml::block_q4_K*>(Wg + (size_t) r * row_bytes);
        const auto* blks_u = reinterpret_cast<const own::iq_ggml::block_q4_K*>(Wu + (size_t) r * row_bytes);
        const uint32_t nsb = K / 256u;
        float acc_g[NC], acc_u[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }

        const uint32_t j = lane >> 3;
        const uint32_t l0 = (lane & 7u) * 4u;
        for (uint32_t sb = part; sb < nsb; sb += kSplitP) {
            const own::iq_ggml::block_q4_K* bg = blks_g + sb;
            const own::iq_ggml::block_q4_K* bu = blks_u + sb;
            const float dall_g = (float) bg->dm[0], dmin_g = (float) bg->dm[1];
            const float dall_u = (float) bu->dm[0], dmin_u = (float) bu->dm[1];
            const size_t sb_off = (size_t) sb * 256u;
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t chunk = j * 2u + p;
                const int is = (int) (chunk * 2u);
                uint8_t sc0g, m0g, sc1g, m1g, sc0u, m0u, sc1u, m1u;
                ds4_get_q5k_scale_min(is, bg->scales, sc0g, m0g);
                ds4_get_q5k_scale_min(is + 1, bg->scales, sc1g, m1g);
                ds4_get_q5k_scale_min(is, bu->scales, sc0u, m0u);
                ds4_get_q5k_scale_min(is + 1, bu->scales, sc1u, m1u);
                const float d0g = dall_g * (float) sc0g, mn0g = dmin_g * (float) m0g;
                const float d1g = dall_g * (float) sc1g, mn1g = dmin_g * (float) m1g;
                const float d0u = dall_u * (float) sc0u, mn0u = dmin_u * (float) m0u;
                const float d1u = dall_u * (float) sc1u, mn1u = dmin_u * (float) m1u;
                const uint8_t* qg = bg->qs + chunk * 32u + l0;
                const uint8_t* qu = bu->qs + chunk * 32u + l0;
                float wlo_g[4], whi_g[4], wlo_u[4], whi_u[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint8_t qbg = qg[k], qbu = qu[k];
                    wlo_g[k] = d0g * (float) (qbg & 0x0Fu) - mn0g;
                    whi_g[k] = d1g * (float) (qbg >> 4)    - mn1g;
                    wlo_u[k] = d0u * (float) (qbu & 0x0Fu) - mn0u;
                    whi_u[k] = d1u * (float) (qbu >> 4)    - mn1u;
                }
                const size_t off_lo = sb_off + chunk * 64u + l0;
                const size_t off_hi = off_lo + 32u;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float* xlo = X + (size_t) c * x_stride + off_lo;
                    const float* xhi = X + (size_t) c * x_stride + off_hi;
                    const float xl0 = xlo[0], xl1 = xlo[1], xl2 = xlo[2], xl3 = xlo[3];
                    const float xh0 = xhi[0], xh1 = xhi[1], xh2 = xhi[2], xh3 = xhi[3];
                    float sg_a = acc_g[c];
                    sg_a = sycl::fma(wlo_g[0], xl0, sg_a); sg_a = sycl::fma(wlo_g[1], xl1, sg_a);
                    sg_a = sycl::fma(wlo_g[2], xl2, sg_a); sg_a = sycl::fma(wlo_g[3], xl3, sg_a);
                    sg_a = sycl::fma(whi_g[0], xh0, sg_a); sg_a = sycl::fma(whi_g[1], xh1, sg_a);
                    sg_a = sycl::fma(whi_g[2], xh2, sg_a); sg_a = sycl::fma(whi_g[3], xh3, sg_a);
                    acc_g[c] = sg_a;
                    float su_a = acc_u[c];
                    su_a = sycl::fma(wlo_u[0], xl0, su_a); su_a = sycl::fma(wlo_u[1], xl1, su_a);
                    su_a = sycl::fma(wlo_u[2], xl2, su_a); su_a = sycl::fma(wlo_u[3], xl3, su_a);
                    su_a = sycl::fma(whi_u[0], xh0, su_a); su_a = sycl::fma(whi_u[1], xh1, su_a);
                    su_a = sycl::fma(whi_u[2], xh2, su_a); su_a = sycl::fma(whi_u[3], xh3, su_a);
                    acc_u[c] = su_a;
                }
            }
        }
        const int u_base = NC * (int) kSplitP;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float sg_v = sycl::reduce_over_group(sg, acc_g[c], sycl::plus<float>());
            const float su_v = sycl::reduce_over_group(sg, acc_u[c], sycl::plus<float>());
            if (lane == 0u) {
                sm_red[c * (int) kSplitP + (int) part] = sg_v;
                sm_red[u_base + c * (int) kSplitP + (int) part] = su_v;
            }
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float gv = sm_red[c * 4 + 0] + sm_red[c * 4 + 1] + sm_red[c * 4 + 2] + sm_red[c * 4 + 3];
                float uv = sm_red[u_base + c * 4 + 0] + sm_red[u_base + c * 4 + 1] +
                           sm_red[u_base + c * 4 + 2] + sm_red[u_base + c * 4 + 3];
                if (gv > clamp_val) gv = clamp_val;
                if (uv > clamp_val) uv = clamp_val;
                if (uv < -clamp_val) uv = -clamp_val;
                const float silu_g = gv / (1.0f + sycl::exp(-gv));
                Y[(size_t) c * y_stride + r] = silu_g * uv;
            }
        }
    }
};

template <int NC>
struct FusedGateUpSwigluQ6KSplitKKernel {
    const uint8_t* Wg;
    const uint8_t* Wu;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N, K, x_stride, y_stride;
    float clamp_val;
    sycl::local_accessor<float, 1> sm_red;  // [2 * NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= N) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const auto* bg_row = reinterpret_cast<const own::iq_ggml::block_q6_K*>(Wg + (size_t) r * row_bytes);
        const auto* bu_row = reinterpret_cast<const own::iq_ggml::block_q6_K*>(Wu + (size_t) r * row_bytes);
        const uint32_t nsb = K / 256u;
        float ga[NC], ua[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { ga[c] = 0.0f; ua[c] = 0.0f; }

        for (uint32_t sb = part; sb < nsb; sb += kSplitP) {
            const own::iq_ggml::block_q6_K* bg = bg_row + sb;
            const own::iq_ggml::block_q6_K* bu = bu_row + sb;
            const float dg = (float) bg->d;
            const float du = (float) bu->d;
            const size_t sb_off = (size_t) sb * 256u;
#pragma unroll
            for (int ip = 0; ip < 2; ++ip) {
                const uint8_t* qlg = bg->ql + 64 * ip;
                const uint8_t* qhg = bg->qh + 32 * ip;
                const int8_t* scg0 = bg->scales + 8 * ip;
                const uint8_t* qlu = bu->ql + 64 * ip;
                const uint8_t* qhu = bu->qh + 32 * ip;
                const int8_t* scu0 = bu->scales + 8 * ip;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int il = (int) lane + 16 * h;
                    const uint8_t g_ql0 = qlg[il], g_ql1 = qlg[il + 32], g_qh = qhg[il];
                    const int8_t* sg_p = scg0 + h;
                    const float wg0 = dg * (float) sg_p[0] * (float) ((int) ((g_ql0 & 0x0Fu) | (((g_qh >> 0) & 3u) << 4)) - 32);
                    const float wg1 = dg * (float) sg_p[2] * (float) ((int) ((g_ql1 & 0x0Fu) | (((g_qh >> 2) & 3u) << 4)) - 32);
                    const float wg2 = dg * (float) sg_p[4] * (float) ((int) ((g_ql0 >> 4)    | (((g_qh >> 4) & 3u) << 4)) - 32);
                    const float wg3 = dg * (float) sg_p[6] * (float) ((int) ((g_ql1 >> 4)    | (((g_qh >> 6) & 3u) << 4)) - 32);

                    const uint8_t u_ql0 = qlu[il], u_ql1 = qlu[il + 32], u_qh = qhu[il];
                    const int8_t* su_p = scu0 + h;
                    const float wu0 = du * (float) su_p[0] * (float) ((int) ((u_ql0 & 0x0Fu) | (((u_qh >> 0) & 3u) << 4)) - 32);
                    const float wu1 = du * (float) su_p[2] * (float) ((int) ((u_ql1 & 0x0Fu) | (((u_qh >> 2) & 3u) << 4)) - 32);
                    const float wu2 = du * (float) su_p[4] * (float) ((int) ((u_ql0 >> 4)    | (((u_qh >> 4) & 3u) << 4)) - 32);
                    const float wu3 = du * (float) su_p[6] * (float) ((int) ((u_ql1 >> 4)    | (((u_qh >> 6) & 3u) << 4)) - 32);

                    const size_t x_off = sb_off + (size_t) (128 * ip + il);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float* xc = X + (size_t) c * x_stride + x_off;
                        const float x0 = xc[0], x1 = xc[32], x2 = xc[64], x3 = xc[96];
                        float gs = ga[c], us = ua[c];
                        gs = sycl::fma(wg0, x0, gs); gs = sycl::fma(wg1, x1, gs);
                        gs = sycl::fma(wg2, x2, gs); gs = sycl::fma(wg3, x3, gs);
                        us = sycl::fma(wu0, x0, us); us = sycl::fma(wu1, x1, us);
                        us = sycl::fma(wu2, x2, us); us = sycl::fma(wu3, x3, us);
                        ga[c] = gs; ua[c] = us;
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float gs = sycl::reduce_over_group(sg, ga[c], sycl::plus<float>());
            const float us = sycl::reduce_over_group(sg, ua[c], sycl::plus<float>());
            if (lane == 0u) {
                sm_red[(size_t) c * 4u + part] = gs;
                sm_red[(size_t) (NC + c) * 4u + part] = us;
            }
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const size_t gi = (size_t) c * 4u;
                const size_t ui = (size_t) (NC + c) * 4u;
                float g = sm_red[gi + 0] + sm_red[gi + 1] + sm_red[gi + 2] + sm_red[gi + 3];
                float u = sm_red[ui + 0] + sm_red[ui + 1] + sm_red[ui + 2] + sm_red[ui + 3];
                if (g > clamp_val) g = clamp_val;
                if (u > clamp_val) u = clamp_val;
                if (u < -clamp_val) u = -clamp_val;
                Y[(size_t) c * y_stride + r] = (g / (1.0f + sycl::exp(-g))) * u;
            }
        }
    }
};

template <int NC>
struct FusedGateUpSwigluQ80MultiRowSlmXKernel {
    static constexpr uint32_t kRowsPerWg = 16u;
    static constexpr uint32_t kWg = 256u;
    const uint8_t* Wg;
    const uint8_t* Wu;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N, K, x_stride, y_stride;
    float clamp_val;
    sycl::local_accessor<float, 1> s_x;  // [NC * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) it.get_group(0) * kRowsPerWg + sg_id;
        const bool valid_r = (r < N);
        const auto* blks_g = valid_r ? reinterpret_cast<const own::iq_ggml::block_q8_0*>(Wg + (size_t) r * row_bytes) : nullptr;
        const auto* blks_u = valid_r ? reinterpret_cast<const own::iq_ggml::block_q8_0*>(Wu + (size_t) r * row_bytes) : nullptr;
        const uint32_t nsb = K / 256u;

        float ga[NC], ua[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { ga[c] = 0.0f; ua[c] = 0.0f; }

        for (uint32_t sb = 0u; sb < nsb; ++sb) {
            const size_t k0 = (size_t) sb * 256u;
#pragma unroll
            for (int c = 0; c < NC; ++c) s_x[(size_t) c * 256u + lid] = X[(size_t) c * x_stride + k0 + lid];
            sycl::group_barrier(grp);
            if (valid_r) {
                const auto* sbg = blks_g + sb * 8u;
                const auto* sbu = blks_u + sb * 8u;
#pragma unroll
                for (uint32_t bi = 0u; bi < 8u; ++bi) {
                    const auto* bg = sbg + bi;
                    const auto* bu = sbu + bi;
                    const float dg = (float) bg->d;
                    const float du = (float) bu->d;
                    const float g0 = dg * (float) bg->qs[lane];
                    const float g1 = dg * (float) bg->qs[lane + 16u];
                    const float u0 = du * (float) bu->qs[lane];
                    const float u1 = du * (float) bu->qs[lane + 16u];
                    const uint32_t xoff = bi * 32u + lane;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float* xc = &s_x[(size_t) c * 256u + xoff];
                        const float x0 = xc[0], x1 = xc[16];
                        ga[c] = sycl::fma(g1, x1, sycl::fma(g0, x0, ga[c]));
                        ua[c] = sycl::fma(u1, x1, sycl::fma(u0, x0, ua[c]));
                    }
                }
            }
            if (sb + 1u < nsb) sycl::group_barrier(grp);
        }
        if (valid_r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float g = sycl::reduce_over_group(sg, ga[c], sycl::plus<float>());
                float u = sycl::reduce_over_group(sg, ua[c], sycl::plus<float>());
                if (lane == 0u) {
                    if (g > clamp_val) g = clamp_val;
                    if (u > clamp_val) u = clamp_val;
                    if (u < -clamp_val) u = -clamp_val;
                    Y[(size_t) c * y_stride + r] = (g / (1.0f + sycl::exp(-g))) * u;
                }
            }
        }
    }
};

/// Compile-time specialized Split-K (P=4) Xe2 SIMD16 GEMV for 256-element superblock types — 0 inner-loop barriers!
template <int TYPE, int NC>
struct QuantGemvSplitKKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> sm_red;  // [NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= N) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();  // 0..3
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15

        const uint8_t* wr = W + (size_t) r * row_bytes;
        const int64_t nsb = (int64_t) (K / 256u);
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        for (int64_t sb = (int64_t) part; sb < nsb; sb += (int64_t) kSplitP) {
            const DotAccumDirect<NC> dot_acc{X, (size_t) sb * 256u, x_stride, acc};
            dq_one_ds4<TYPE>(wr, sb, dot_acc, (int) lane);
            dq_one_ds4<TYPE>(wr, sb, dot_acc, (int) (lane + 16u));
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) sm_red[c * (int) kSplitP + (int) part] = s;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float tot = sm_red[c * 4 + 0] + sm_red[c * 4 + 1] + sm_red[c * 4 + 2] + sm_red[c * 4 + 3];
                float& dst = Y[(size_t) c * y_stride + r];
                dst = accumulate ? (dst + tot) : tot;
            }
        }
    }
};

/// Generic fallback GEMV for rare/unspecialized GGML types.
template <int NC>
struct QuantGemvFallbackKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t ggml_type;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) (it.get_global_id(0) / 32u);
        if (r >= N) return;
        const uint8_t* wr = W + (size_t) r * row_bytes;
        const int64_t nsb = (int64_t) (K / 256u);
        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        for (int64_t sb = 0; sb < nsb; ++sb) {
            const DotAccumDirect<NC> dot_acc{X, (size_t) sb * 256u, x_stride, acc};
            own::iq_dequant_b70::dq_dispatch(ggml_type, wr, sb, dot_acc, (int) lane);
        }
        for (int c = 0; c < NC; ++c) {
            const float tot = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) {
                float& dst = Y[(size_t) c * y_stride + r];
                dst = accumulate ? (dst + tot) : tot;
            }
        }
    }
};

// =================================================================================================
// Fused 8-Group Block-Diagonal Output LoRA Split-K (P=4) GEMV (24 launches -> 1 launch, 0 loop barriers!)
// =================================================================================================

template <int NC>
struct GroupedQ80SplitKKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t G;
    uint32_t N_g;
    uint32_t K_g;
    uint32_t x_stride;
    uint32_t y_stride;
    sycl::local_accessor<float, 1> sm_red;  // [NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t r = (uint32_t) it.get_group(1);
        if (g >= G || r >= N_g) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t blk_in = lane >> 2;
        const uint32_t q4 = lane & 3u;

        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q8_0*>(W + ((size_t) g * N_g + r) * row_bytes);
        const uint32_t nb = K_g / 32u;
        const size_t x_col0 = (size_t) g * K_g;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        for (uint32_t b = part * 4u + blk_in; b < nb; b += kSplitP * 4u) {
            const auto& blk = blks[b];
            q80_dot8_f32<NC>(blk.qs + q4 * 8u, (float) blk.d, X, x_col0 + (size_t) b * 32u + q4 * 8u, x_stride, acc);
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) sm_red[c * (int) kSplitP + (int) part] = s;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
            const size_t y_col = (size_t) g * N_g + r;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                Y[(size_t) c * y_stride + y_col] =
                    sm_red[c * 4 + 0] + sm_red[c * 4 + 1] + sm_red[c * 4 + 2] + sm_red[c * 4 + 3];
            }
        }
    }
};

template <int NC>
struct GroupedQ6KSplitKKernel {
    const uint8_t* W;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t G;
    uint32_t N_g;
    uint32_t K_g;
    uint32_t x_stride;
    uint32_t y_stride;
    sycl::local_accessor<float, 1> sm_red;  // [NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t r = (uint32_t) it.get_group(1);
        if (g >= G || r >= N_g) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const auto* blks = reinterpret_cast<const own::iq_ggml::block_q6_K*>(W + ((size_t) g * N_g + r) * row_bytes);
        const uint32_t nsb = K_g / 256u;
        const size_t x_col0 = (size_t) g * K_g;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        for (uint32_t sb = part; sb < nsb; sb += kSplitP) {
            const own::iq_ggml::block_q6_K* x = blks + sb;
            const float d = (float) x->d;
            const size_t sb_off = x_col0 + (size_t) sb * 256u;
#pragma unroll
            for (int ip = 0; ip < 2; ++ip) {
                const uint8_t* ql_base = x->ql + (ptrdiff_t) 64 * ip;
                const uint8_t* qh_base = x->qh + (ptrdiff_t) 32 * ip;
                const int8_t* sc0 = x->scales + 8 * ip;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int il = (int) lane + 16 * h;
                    const uint8_t ql0 = ql_base[il];
                    const uint8_t ql1 = ql_base[il + 32];
                    const uint8_t qh = qh_base[il];
                    const int8_t* sc = sc0 + h;
                    const float w0 = d * (float) sc[0] * (float) ((int) ((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32);
                    const float w1 = d * (float) sc[2] * (float) ((int) ((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32);
                    const float w2 = d * (float) sc[4] * (float) ((int) ((ql0 >> 4)    | (((qh >> 4) & 3u) << 4)) - 32);
                    const float w3 = d * (float) sc[6] * (float) ((int) ((ql1 >> 4)    | (((qh >> 6) & 3u) << 4)) - 32);
                    const size_t base = sb_off + (size_t) (128 * ip + il);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float* xc = X + (size_t) c * x_stride + base;
                        float s = acc[c];
                        s = sycl::fma(w0, xc[0], s);
                        s = sycl::fma(w1, xc[32], s);
                        s = sycl::fma(w2, xc[64], s);
                        s = sycl::fma(w3, xc[96], s);
                        acc[c] = s;
                    }
                }
            }
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) sm_red[c * (int) kSplitP + (int) part] = s;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
            const size_t y_col = (size_t) g * N_g + r;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                Y[(size_t) c * y_stride + y_col] =
                    sm_red[c * 4 + 0] + sm_red[c * 4 + 1] + sm_red[c * 4 + 2] + sm_red[c * 4 + 3];
            }
        }
    }
};

// =================================================================================================
// Phase DS-3.6: Fused Shared Expert Gate + Up + Asymmetric SwiGLU Split-K (P=4) Kernels
// (3 launches -> 1 launch/layer; reads X once from Xe2 L1 cache; strict 0-ULP T=1 vs T<=6!)
// =================================================================================================

template <int NC>
struct FusedGateUpSwigluQ80SplitKKernel {
    const uint8_t* Wg;
    const uint8_t* Wu;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    float clamp_val;
    sycl::local_accessor<float, 1> sm_red;  // [2 * NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= N) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();  // 0..3
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15
        const uint32_t blk_in = lane >> 2;
        const uint32_t q4 = lane & 3u;

        const auto* blks_g = reinterpret_cast<const own::iq_ggml::block_q8_0*>(Wg + (size_t) r * row_bytes);
        const auto* blks_u = reinterpret_cast<const own::iq_ggml::block_q8_0*>(Wu + (size_t) r * row_bytes);
        const uint32_t nb = K / 32u;
        float g_acc[NC];
        float u_acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            g_acc[c] = 0.0f;
            u_acc[c] = 0.0f;
        }

        for (uint32_t b = part * 4u + blk_in; b < nb; b += kSplitP * 4u) {
            const size_t k0 = (size_t) b * 32u + q4 * 8u;
            const auto& bg = blks_g[b];
            q80_dot8_f32<NC>(bg.qs + q4 * 8u, (float) bg.d, X, k0, x_stride, g_acc);
            const auto& bu = blks_u[b];
            q80_dot8_f32<NC>(bu.qs + q4 * 8u, (float) bu.d, X, k0, x_stride, u_acc);
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float gs = sycl::reduce_over_group(sg, g_acc[c], sycl::plus<float>());
            const float us = sycl::reduce_over_group(sg, u_acc[c], sycl::plus<float>());
            if (lane == 0u) {
                sm_red[(size_t) c * 4u + part] = gs;
                sm_red[(size_t) (NC + c) * 4u + part] = us;
            }
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const size_t gi = (size_t) c * 4u;
                const size_t ui = (size_t) (NC + c) * 4u;
                float g = sm_red[gi + 0] + sm_red[gi + 1] + sm_red[gi + 2] + sm_red[gi + 3];
                float u = sm_red[ui + 0] + sm_red[ui + 1] + sm_red[ui + 2] + sm_red[ui + 3];
                if (g > clamp_val) g = clamp_val;
                if (u > clamp_val) u = clamp_val;
                if (u < -clamp_val) u = -clamp_val;
                Y[(size_t) c * y_stride + r] = (g / (1.0f + sycl::exp(-g))) * u;
            }
        }
    }
};

template <int TYPE, int NC>
struct FusedGateUpSwigluQuantSplitKKernel {
    const uint8_t* Wg;
    const uint8_t* Wu;
    size_t row_bytes;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    float clamp_val;
    sycl::local_accessor<float, 1> sm_red;  // [2 * NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= N) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();  // 0..3
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15

        const uint8_t* wgr = Wg + (size_t) r * row_bytes;
        const uint8_t* wur = Wu + (size_t) r * row_bytes;
        const int64_t nsb = (int64_t) (K / 256u);
        float g_acc[NC];
        float u_acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            g_acc[c] = 0.0f;
            u_acc[c] = 0.0f;
        }

        for (int64_t sb = (int64_t) part; sb < nsb; sb += (int64_t) kSplitP) {
            const size_t base = (size_t) sb * 256u;
            const DotAccumDirect<NC> g_dot{X, base, x_stride, g_acc};
            dq_one_ds4<TYPE>(wgr, sb, g_dot, (int) lane);
            dq_one_ds4<TYPE>(wgr, sb, g_dot, (int) (lane + 16u));

            const DotAccumDirect<NC> u_dot{X, base, x_stride, u_acc};
            dq_one_ds4<TYPE>(wur, sb, u_dot, (int) lane);
            dq_one_ds4<TYPE>(wur, sb, u_dot, (int) (lane + 16u));
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float gs = sycl::reduce_over_group(sg, g_acc[c], sycl::plus<float>());
            const float us = sycl::reduce_over_group(sg, u_acc[c], sycl::plus<float>());
            if (lane == 0u) {
                sm_red[(size_t) c * 4u + part] = gs;
                sm_red[(size_t) (NC + c) * 4u + part] = us;
            }
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const size_t gi = (size_t) c * 4u;
                const size_t ui = (size_t) (NC + c) * 4u;
                float g = sm_red[gi + 0] + sm_red[gi + 1] + sm_red[gi + 2] + sm_red[gi + 3];
                float u = sm_red[ui + 0] + sm_red[ui + 1] + sm_red[ui + 2] + sm_red[ui + 3];
                if (g > clamp_val) g = clamp_val;
                if (u > clamp_val) u = clamp_val;
                if (u < -clamp_val) u = -clamp_val;
                Y[(size_t) c * y_stride + r] = (g / (1.0f + sycl::exp(-g))) * u;
            }
        }
    }
};

template <int NC, int DENSE_TY>
struct FusedGateUpSwigluDenseSplitKKernel {
    const void* Wg;
    const void* Wu;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    float clamp_val;
    sycl::local_accessor<float, 1> sm_red;  // [2 * NC * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= N) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();  // 0..3
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15
        const uint32_t lid = part * 16u + lane;

        float g_acc[NC];
        float u_acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            g_acc[c] = 0.0f;
            u_acc[c] = 0.0f;
        }

        if constexpr (DENSE_TY == 0) {
            const float* wgr = reinterpret_cast<const float*>(Wg) + (size_t) r * K;
            const float* wur = reinterpret_cast<const float*>(Wu) + (size_t) r * K;
            for (uint32_t k = lid; k < K; k += 64u) {
                const float wg_v = wgr[k];
                const float wu_v = wur[k];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float xv = X[(size_t) c * x_stride + k];
                    g_acc[c] = sycl::fma(wg_v, xv, g_acc[c]);
                    u_acc[c] = sycl::fma(wu_v, xv, u_acc[c]);
                }
            }
        } else if constexpr (DENSE_TY == 1) {
            const sycl::half* wgr = reinterpret_cast<const sycl::half*>(Wg) + (size_t) r * K;
            const sycl::half* wur = reinterpret_cast<const sycl::half*>(Wu) + (size_t) r * K;
            for (uint32_t k = lid; k < K; k += 64u) {
                const float wg_v = (float) wgr[k];
                const float wu_v = (float) wur[k];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float xv = X[(size_t) c * x_stride + k];
                    g_acc[c] = sycl::fma(wg_v, xv, g_acc[c]);
                    u_acc[c] = sycl::fma(wu_v, xv, u_acc[c]);
                }
            }
        } else {
            const uint16_t* wgr = reinterpret_cast<const uint16_t*>(Wg) + (size_t) r * K;
            const uint16_t* wur = reinterpret_cast<const uint16_t*>(Wu) + (size_t) r * K;
            for (uint32_t k = lid; k < K; k += 64u) {
                const float wg_v = sycl::bit_cast<float>((uint32_t) wgr[k] << 16);
                const float wu_v = sycl::bit_cast<float>((uint32_t) wur[k] << 16);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float xv = X[(size_t) c * x_stride + k];
                    g_acc[c] = sycl::fma(wg_v, xv, g_acc[c]);
                    u_acc[c] = sycl::fma(wu_v, xv, u_acc[c]);
                }
            }
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float gs = sycl::reduce_over_group(sg, g_acc[c], sycl::plus<float>());
            const float us = sycl::reduce_over_group(sg, u_acc[c], sycl::plus<float>());
            if (lane == 0u) {
                sm_red[(size_t) c * 4u + part] = gs;
                sm_red[(size_t) (NC + c) * 4u + part] = us;
            }
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const size_t gi = (size_t) c * 4u;
                const size_t ui = (size_t) (NC + c) * 4u;
                float g = sm_red[gi + 0] + sm_red[gi + 1] + sm_red[gi + 2] + sm_red[gi + 3];
                float u = sm_red[ui + 0] + sm_red[ui + 1] + sm_red[ui + 2] + sm_red[ui + 3];
                if (g > clamp_val) g = clamp_val;
                if (u > clamp_val) u = clamp_val;
                if (u < -clamp_val) u = -clamp_val;
                Y[(size_t) c * y_stride + r] = (g / (1.0f + sycl::exp(-g))) * u;
            }
        }
    }
};

// =================================================================================================
// Zero-barrier Split-K (P=4) Layer-Batched Multi-Expert MoE Kernels (strict 0-ULP determinism!)
// =================================================================================================

/// Kernel 1: Fused Gather + Gate + Up + P0-4 Asymmetric SwiGLU across all `n_tasks` experts (Split-K P=4, 0 loop barriers!).
template <int TYPE, int MAX_NT>
struct BatchedExpertGateUpSwigluKernel {
    const Ds4ExpertTaskDesc* tasks;
    const float* X;                  // dev_h_norm_ [tc, D]
    float* batched_act;              // [total_hits, d_ff]
    uint32_t n_tasks;
    uint32_t D;                      // multiple of 256
    uint32_t d_ff;
    size_t gu_rb;
    size_t up_off;
    float clamp_val;
    sycl::local_accessor<float, 1> sm_red;  // [2 * MAX_NT * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t task_idx = (uint32_t) it.get_group(0);
        const uint32_t r = (uint32_t) it.get_group(1);
        if (task_idx >= n_tasks || r >= d_ff) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();  // 0..3
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15

        const Ds4ExpertTaskDesc td = tasks[task_idx];
        const uint32_t nt = (MAX_NT == 1)
                                ? (td.nt > 0u ? 1u : 0u)
                                : ((td.nt > (uint32_t) MAX_NT) ? (uint32_t) MAX_NT : td.nt);
        if (nt == 0u) return;
        const uint8_t* wg_row = td.blob + (size_t) r * gu_rb;
        const uint8_t* wu_row = td.blob + up_off + (size_t) r * gu_rb;

        float g_acc[MAX_NT];
        float u_acc[MAX_NT];
#pragma unroll
        for (int c = 0; c < MAX_NT; ++c) {
            g_acc[c] = 0.0f;
            u_acc[c] = 0.0f;
        }

        const int64_t nsb = (int64_t) (D / 256u);
        for (int64_t sb = (int64_t) part; sb < nsb; sb += (int64_t) kSplitP) {
            const size_t base = (size_t) sb * 256u;
            const DotAccumIndexed<MAX_NT> g_dot{X, td.tids, base, D, g_acc, nt};
            dq_one_ds4<TYPE>(wg_row, sb, g_dot, (int) lane);
            dq_one_ds4<TYPE>(wg_row, sb, g_dot, (int) (lane + 16u));

            const DotAccumIndexed<MAX_NT> u_dot{X, td.tids, base, D, u_acc, nt};
            dq_one_ds4<TYPE>(wu_row, sb, u_dot, (int) lane);
            dq_one_ds4<TYPE>(wu_row, sb, u_dot, (int) (lane + 16u));
        }

        for (uint32_t c = 0; c < nt; ++c) {
            const float gs = sycl::reduce_over_group(sg, g_acc[c], sycl::plus<float>());
            const float us = sycl::reduce_over_group(sg, u_acc[c], sycl::plus<float>());
            if (lane == 0u) {
                sm_red[(size_t) c * 4u + part] = gs;
                sm_red[(size_t) (MAX_NT + (int) c) * 4u + part] = us;
            }
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
            for (uint32_t c = 0; c < nt; ++c) {
                const size_t gi = (size_t) c * 4u;
                const size_t ui = (size_t) (MAX_NT + (int) c) * 4u;
                float g = sm_red[gi + 0] + sm_red[gi + 1] + sm_red[gi + 2] + sm_red[gi + 3];
                float u = sm_red[ui + 0] + sm_red[ui + 1] + sm_red[ui + 2] + sm_red[ui + 3];
                if (g > clamp_val) g = clamp_val;
                if (u > clamp_val) u = clamp_val;
                if (u < -clamp_val) u = -clamp_val;
                const float act = (g / (1.0f + sycl::exp(-g))) * u;
                batched_act[(size_t) (td.out_slot_base + c) * d_ff + r] = act;
            }
        }
    }
};

/// Kernel 2: Batched Split-K (P=4) Down projection across all `n_tasks` experts — 0 inner-loop barriers!
template <int TYPE, int MAX_NT>
struct BatchedExpertDownKernel {
    const Ds4ExpertTaskDesc* tasks;
    const float* batched_act;
    float* batched_out;
    uint32_t n_tasks;
    uint32_t D;
    uint32_t d_ff;
    size_t d_rb;
    size_t down_off;
    sycl::local_accessor<float, 1> sm_red;  // [MAX_NT * kSplitP]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t task_idx = (uint32_t) it.get_group(0);
        const uint32_t r = (uint32_t) it.get_group(1);
        if (task_idx >= n_tasks || r >= D) return;
        const uint32_t part = (uint32_t) sg.get_group_linear_id();  // 0..3
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15

        const Ds4ExpertTaskDesc td = tasks[task_idx];
        const uint32_t nt = (MAX_NT == 1)
                                ? (td.nt > 0u ? 1u : 0u)
                                : ((td.nt > (uint32_t) MAX_NT) ? (uint32_t) MAX_NT : td.nt);
        if (nt == 0u) return;
        const uint8_t* wd_row = td.blob + down_off + (size_t) r * d_rb;
        const float* act_base = batched_act + (size_t) td.out_slot_base * d_ff;

        float acc[MAX_NT];
#pragma unroll
        for (int c = 0; c < MAX_NT; ++c) acc[c] = 0.0f;

        const int64_t nsb = (int64_t) (d_ff / 256u);
        for (int64_t sb = (int64_t) part; sb < nsb; sb += (int64_t) kSplitP) {
            const DotAccumContigDyn<MAX_NT> dot_acc{act_base, (size_t) sb * 256u, d_ff, acc, nt};
            dq_one_ds4<TYPE>(wd_row, sb, dot_acc, (int) lane);
            dq_one_ds4<TYPE>(wd_row, sb, dot_acc, (int) (lane + 16u));
        }

        for (uint32_t c = 0; c < nt; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) sm_red[(size_t) c * 4u + part] = s;
        }
        sycl::group_barrier(it.get_group());
        if (part == 0u && lane == 0u) {
            for (uint32_t c = 0; c < nt; ++c) {
                const size_t oi = (size_t) c * 4u;
                batched_out[(size_t) (td.out_slot_base + c) * D + r] =
                    sm_red[oi + 0] + sm_red[oi + 1] + sm_red[oi + 2] + sm_red[oi + 3];
            }
        }
    }
};

/// Kernel 3: Strict ascending expert-ID deterministic weighted accumulation into `dst[tc, D]`.
struct BatchedExpertDeterministicReduceKernel {
    const Ds4ExpertTaskDesc* tasks;
    const float* batched_out;
    float* dst;
    uint32_t n_tasks;
    uint32_t tc;
    uint32_t D;

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t d = (uint32_t) it.get_global_id(1);
        if (t >= tc || d >= D) return;
        float sum = dst[(size_t) t * D + d];
        for (uint32_t ti = 0; ti < n_tasks; ++ti) {
            const Ds4ExpertTaskDesc& td = tasks[ti];
            for (uint32_t c = 0; c < td.nt; ++c) {
                if (td.tids[c] == (int32_t) t) {
                    sum += td.twts[c] * batched_out[(size_t) (td.out_slot_base + c) * D + d];
                    break;
                }
            }
        }
        dst[(size_t) t * D + d] = sum;
    }
};

// =================================================================================================
// Phase XT-8B-2: SLM-LUT + Shared-X Multi-Row (16 rows/WG, 1 SG/row, 0 tail barrier) Batched MoE
// Specialized for Target IQ1_S (8 KiB SLM LUT) and DSpark IQ2_XXS (2 KiB SLM LUT).
// =================================================================================================

/// Lightweight 1-WI Pinned USM stage marker for zero-wait async GPU stage profiling (`--profile-stages 1`).
struct Ds4StageMarkerKernel {
    volatile uint32_t* marker_slot;
    const uint32_t* step_seq_ptr;
    uint32_t immediate_seq;

    void operator()(sycl::id<1>) const {
        const uint32_t seq = (step_seq_ptr != nullptr) ? *step_seq_ptr : immediate_seq;
        sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>
            ref(*const_cast<uint32_t*>(marker_slot));
        ref.store(seq, sycl::memory_order::release);
    }
};

/// Optimized IQ1_S Fused Gate + Up + Asymmetric SwiGLU (16 rows/WG = 16 SG = 256 WI, 8 KiB SLM LUT + SLM X).
template <int MAX_NT>
struct BatchedExpertGateUpSwigluIq1sOptKernel {
    static constexpr uint32_t kRowsPerWg = 16u;
    static constexpr uint32_t kWg = 256u;  // 16 subgroups of 16 lanes

    const Ds4ExpertTaskDesc* tasks;
    const float* X;
    float* batched_act;
    uint32_t n_tasks;
    uint32_t D;
    uint32_t d_ff;
    size_t gu_rb;
    size_t up_off;
    float clamp_val;
    sycl::local_accessor<uint32_t, 1> s_lut;  // [2048] (8 KiB)
    sycl::local_accessor<float, 1> s_x;       // [MAX_NT * 256] (1..6 KiB)

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
#pragma clang fp reciprocal(off)
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t task_idx = (uint32_t) it.get_group(0);
        const uint32_t r_base = (uint32_t) it.get_group(1) * kRowsPerWg;
        if (task_idx >= n_tasks || r_base >= d_ff) return;

        const Ds4ExpertTaskDesc td = tasks[task_idx];
        const uint32_t nt = (MAX_NT == 1)
                                ? (td.nt > 0u ? 1u : 0u)
                                : ((td.nt > (uint32_t) MAX_NT) ? (uint32_t) MAX_NT : td.nt);
        if (nt == 0u) return;

        const uint32_t lid = (uint32_t) it.get_local_id(1);
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();  // 0..15 -> row offset
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();   // 0..15
        const uint32_t r = r_base + sg_id;
        const bool valid_r = (r < d_ff);

        // 1. Cooperative 8 KiB IQ1_S grid load into SLM (8 words/WI, amortized across 16 rows x 20 SBs = 320x!)
        const uint32_t lut_base = lid * 8u;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            s_lut[lut_base + i] = own::iq_ggml::iq1s_grid_gpu[lut_base + i];
        }

        const uint8_t* wg_row = valid_r ? (td.blob + (size_t) r * gu_rb) : nullptr;
        const uint8_t* wu_row = valid_r ? (td.blob + up_off + (size_t) r * gu_rb) : nullptr;

        float g_acc[MAX_NT];
        float u_acc[MAX_NT];
#pragma unroll
        for (int c = 0; c < MAX_NT; ++c) {
            g_acc[c] = 0.0f;
            u_acc[c] = 0.0f;
        }

        const uint32_t ib = lane >> 1;  // 0..7
        const uint32_t h2 = lane & 1u;  // 0..1
        const int64_t nsb = (int64_t) (D / 256u);

        auto accum_sb = [&](const own::iq_ggml::block_iq1_s* blk, float* acc) {
            const int qh = (int) blk->qh[ib];
            const float d = (float) blk->d * (float) (2 * ((qh >> 12) & 7) + 1);
            const float delta = (qh & 0x8000) ? (-1.0f - own::iq_ggml::IQ1S_DELTA) : (-1.0f + own::iq_ggml::IQ1S_DELTA);
            float qd[MAX_NT];
            float xs[MAX_NT];
#pragma unroll
            for (int c = 0; c < MAX_NT; ++c) { qd[c] = 0.0f; xs[c] = 0.0f; }

#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t il = h2 * 2u + p;
                const uint32_t y_off = ib * 32u + il * 8u;
                const uint32_t idx = (uint32_t) blk->qs[4u * ib + il] | (((uint32_t) ((qh >> (3u * il)) & 7u)) << 8);
                const uint32_t g = s_lut[idx];
                const uint32_t g0 = g & 0x0f0f0f0fu;
                const uint32_t g1 = (g >> 4) & 0x0f0f0f0fu;
                const float q0 = (float) (int8_t) (g0 & 0xFFu);
                const float q1 = (float) (int8_t) ((g0 >> 8) & 0xFFu);
                const float q2 = (float) (int8_t) ((g0 >> 16) & 0xFFu);
                const float q3 = (float) (int8_t) ((g0 >> 24) & 0xFFu);
                const float q4 = (float) (int8_t) (g1 & 0xFFu);
                const float q5 = (float) (int8_t) ((g1 >> 8) & 0xFFu);
                const float q6 = (float) (int8_t) ((g1 >> 16) & 0xFFu);
                const float q7 = (float) (int8_t) ((g1 >> 24) & 0xFFu);
                if constexpr (MAX_NT == 1) {
                    const float* x0 = &s_x[y_off];
                    const sycl::float4 xa = *reinterpret_cast<const sycl::float4*>(x0);
                    const sycl::float4 xb = *reinterpret_cast<const sycl::float4*>(x0 + 4u);
                    qd[0] = sycl::fma(q0, xa.x(), qd[0]); qd[0] = sycl::fma(q1, xa.y(), qd[0]);
                    qd[0] = sycl::fma(q2, xa.z(), qd[0]); qd[0] = sycl::fma(q3, xa.w(), qd[0]);
                    qd[0] = sycl::fma(q4, xb.x(), qd[0]); qd[0] = sycl::fma(q5, xb.y(), qd[0]);
                    qd[0] = sycl::fma(q6, xb.z(), qd[0]); qd[0] = sycl::fma(q7, xb.w(), qd[0]);
                    xs[0] += ((xa.x() + xa.y()) + (xa.z() + xa.w())) + ((xb.x() + xb.y()) + (xb.z() + xb.w()));
                } else if (nt == 1u) {
                    const float* x0 = &s_x[y_off];
                    const sycl::float4 xa = *reinterpret_cast<const sycl::float4*>(x0);
                    const sycl::float4 xb = *reinterpret_cast<const sycl::float4*>(x0 + 4u);
                    qd[0] = sycl::fma(q0, xa.x(), qd[0]); qd[0] = sycl::fma(q1, xa.y(), qd[0]);
                    qd[0] = sycl::fma(q2, xa.z(), qd[0]); qd[0] = sycl::fma(q3, xa.w(), qd[0]);
                    qd[0] = sycl::fma(q4, xb.x(), qd[0]); qd[0] = sycl::fma(q5, xb.y(), qd[0]);
                    qd[0] = sycl::fma(q6, xb.z(), qd[0]); qd[0] = sycl::fma(q7, xb.w(), qd[0]);
                    xs[0] += ((xa.x() + xa.y()) + (xa.z() + xa.w())) + ((xb.x() + xb.y()) + (xb.z() + xb.w()));
                } else {
                    for (uint32_t c = 0u; c < nt; ++c) {
                        const float* x0 = &s_x[(size_t) c * 256u + y_off];
                        const sycl::float4 xa = *reinterpret_cast<const sycl::float4*>(x0);
                        const sycl::float4 xb = *reinterpret_cast<const sycl::float4*>(x0 + 4u);
                        qd[c] = sycl::fma(q0, xa.x(), qd[c]); qd[c] = sycl::fma(q1, xa.y(), qd[c]);
                        qd[c] = sycl::fma(q2, xa.z(), qd[c]); qd[c] = sycl::fma(q3, xa.w(), qd[c]);
                        qd[c] = sycl::fma(q4, xb.x(), qd[c]); qd[c] = sycl::fma(q5, xb.y(), qd[c]);
                        qd[c] = sycl::fma(q6, xb.z(), qd[c]); qd[c] = sycl::fma(q7, xb.w(), qd[c]);
                        xs[c] += ((xa.x() + xa.y()) + (xa.z() + xa.w())) + ((xb.x() + xb.y()) + (xb.z() + xb.w()));
                    }
                }
            }
            if constexpr (MAX_NT == 1) {
                acc[0] = sycl::fma(d, sycl::fma(delta, xs[0], qd[0]), acc[0]);
            } else {
                for (uint32_t c = 0u; c < nt; ++c) {
                    acc[c] = sycl::fma(d, sycl::fma(delta, xs[c], qd[c]), acc[c]);
                }
            }
        };

        for (int64_t sb = 0; sb < nsb; ++sb) {
            const size_t k0 = (size_t) sb * 256u;
            if constexpr (MAX_NT == 1) {
                s_x[lid] = X[(size_t) td.tids[0] * D + k0 + lid];
            } else {
                for (uint32_t c = 0u; c < nt; ++c) {
                    s_x[(size_t) c * 256u + lid] = X[(size_t) td.tids[c] * D + k0 + lid];
                }
            }
            sycl::group_barrier(grp);

            if (valid_r) {
                const auto* bg = reinterpret_cast<const own::iq_ggml::block_iq1_s*>(wg_row) + sb;
                const auto* bu = reinterpret_cast<const own::iq_ggml::block_iq1_s*>(wu_row) + sb;
                accum_sb(bg, g_acc);
                accum_sb(bu, u_acc);
            }
            if (sb + 1 < nsb) sycl::group_barrier(grp);
        }

        if (valid_r) {
            for (uint32_t c = 0u; c < nt; ++c) {
                float g = sycl::reduce_over_group(sg, g_acc[c], sycl::plus<float>());
                float u = sycl::reduce_over_group(sg, u_acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    if (g > clamp_val) g = clamp_val;
                    if (u > clamp_val) u = clamp_val;
                    if (u < -clamp_val) u = -clamp_val;
                    batched_act[(size_t) (td.out_slot_base + c) * d_ff + r] = (g / (1.0f + sycl::exp(-g))) * u;
                }
            }
        }
    }
};

/// Optimized IQ1_S Down Projection (16 rows/WG = 16 SG = 256 WI, 8 KiB SLM LUT + SLM act).
template <int MAX_NT>
struct BatchedExpertDownIq1sOptKernel {
    static constexpr uint32_t kRowsPerWg = 16u;
    static constexpr uint32_t kWg = 256u;

    const Ds4ExpertTaskDesc* tasks;
    const float* batched_act;
    float* batched_out;
    uint32_t n_tasks;
    uint32_t D;
    uint32_t d_ff;
    size_t d_rb;
    size_t down_off;
    sycl::local_accessor<uint32_t, 1> s_lut;  // [2048]
    sycl::local_accessor<float, 1> s_x;       // [MAX_NT * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t task_idx = (uint32_t) it.get_group(0);
        const uint32_t r_base = (uint32_t) it.get_group(1) * kRowsPerWg;
        if (task_idx >= n_tasks || r_base >= D) return;

        const Ds4ExpertTaskDesc td = tasks[task_idx];
        const uint32_t nt = (MAX_NT == 1)
                                ? (td.nt > 0u ? 1u : 0u)
                                : ((td.nt > (uint32_t) MAX_NT) ? (uint32_t) MAX_NT : td.nt);
        if (nt == 0u) return;

        const uint32_t lid = (uint32_t) it.get_local_id(1);
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = r_base + sg_id;
        const bool valid_r = (r < D);

        const uint32_t lut_base = lid * 8u;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            s_lut[lut_base + i] = own::iq_ggml::iq1s_grid_gpu[lut_base + i];
        }

        const uint8_t* wd_row = valid_r ? (td.blob + down_off + (size_t) r * d_rb) : nullptr;
        const float* act_base = batched_act + (size_t) td.out_slot_base * d_ff;

        float acc[MAX_NT];
#pragma unroll
        for (int c = 0; c < MAX_NT; ++c) acc[c] = 0.0f;

        const uint32_t ib = lane >> 1;
        const uint32_t h2 = lane & 1u;
        const int64_t nsb = (int64_t) (d_ff / 256u);

        for (int64_t sb = 0; sb < nsb; ++sb) {
            const size_t k0 = (size_t) sb * 256u;
            if constexpr (MAX_NT == 1) {
                s_x[lid] = act_base[k0 + lid];
            } else {
                for (uint32_t c = 0u; c < nt; ++c) {
                    s_x[(size_t) c * 256u + lid] = act_base[(size_t) c * d_ff + k0 + lid];
                }
            }
            sycl::group_barrier(grp);

            if (valid_r) {
                const auto* blk = reinterpret_cast<const own::iq_ggml::block_iq1_s*>(wd_row) + sb;
                const int qh = (int) blk->qh[ib];
                const float d = (float) blk->d * (float) (2 * ((qh >> 12) & 7) + 1);
                const float delta = (qh & 0x8000) ? (-1.0f - own::iq_ggml::IQ1S_DELTA) : (-1.0f + own::iq_ggml::IQ1S_DELTA);
                float qd[MAX_NT];
                float xs[MAX_NT];
#pragma unroll
                for (int c = 0; c < MAX_NT; ++c) { qd[c] = 0.0f; xs[c] = 0.0f; }

#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t il = h2 * 2u + p;
                    const uint32_t y_off = ib * 32u + il * 8u;
                    const uint32_t idx = (uint32_t) blk->qs[4u * ib + il] | (((uint32_t) ((qh >> (3u * il)) & 7u)) << 8);
                    const uint32_t g = s_lut[idx];
                    const uint32_t g0 = g & 0x0f0f0f0fu;
                    const uint32_t g1 = (g >> 4) & 0x0f0f0f0fu;
                    const float q0 = (float) (int8_t) (g0 & 0xFFu);
                    const float q1 = (float) (int8_t) ((g0 >> 8) & 0xFFu);
                    const float q2 = (float) (int8_t) ((g0 >> 16) & 0xFFu);
                    const float q3 = (float) (int8_t) ((g0 >> 24) & 0xFFu);
                    const float q4 = (float) (int8_t) (g1 & 0xFFu);
                    const float q5 = (float) (int8_t) ((g1 >> 8) & 0xFFu);
                    const float q6 = (float) (int8_t) ((g1 >> 16) & 0xFFu);
                    const float q7 = (float) (int8_t) ((g1 >> 24) & 0xFFu);
                    if constexpr (MAX_NT == 1) {
                        const float* x0 = &s_x[y_off];
                        const sycl::float4 xa = *reinterpret_cast<const sycl::float4*>(x0);
                        const sycl::float4 xb = *reinterpret_cast<const sycl::float4*>(x0 + 4u);
                        qd[0] = sycl::fma(q0, xa.x(), qd[0]); qd[0] = sycl::fma(q1, xa.y(), qd[0]);
                        qd[0] = sycl::fma(q2, xa.z(), qd[0]); qd[0] = sycl::fma(q3, xa.w(), qd[0]);
                        qd[0] = sycl::fma(q4, xb.x(), qd[0]); qd[0] = sycl::fma(q5, xb.y(), qd[0]);
                        qd[0] = sycl::fma(q6, xb.z(), qd[0]); qd[0] = sycl::fma(q7, xb.w(), qd[0]);
                        xs[0] += ((xa.x() + xa.y()) + (xa.z() + xa.w())) + ((xb.x() + xb.y()) + (xb.z() + xb.w()));
                    } else if (nt == 1u) {
                        const float* x0 = &s_x[y_off];
                        const sycl::float4 xa = *reinterpret_cast<const sycl::float4*>(x0);
                        const sycl::float4 xb = *reinterpret_cast<const sycl::float4*>(x0 + 4u);
                        qd[0] = sycl::fma(q0, xa.x(), qd[0]); qd[0] = sycl::fma(q1, xa.y(), qd[0]);
                        qd[0] = sycl::fma(q2, xa.z(), qd[0]); qd[0] = sycl::fma(q3, xa.w(), qd[0]);
                        qd[0] = sycl::fma(q4, xb.x(), qd[0]); qd[0] = sycl::fma(q5, xb.y(), qd[0]);
                        qd[0] = sycl::fma(q6, xb.z(), qd[0]); qd[0] = sycl::fma(q7, xb.w(), qd[0]);
                        xs[0] += ((xa.x() + xa.y()) + (xa.z() + xa.w())) + ((xb.x() + xb.y()) + (xb.z() + xb.w()));
                    } else {
                        for (uint32_t c = 0u; c < nt; ++c) {
                            const float* x0 = &s_x[(size_t) c * 256u + y_off];
                            const sycl::float4 xa = *reinterpret_cast<const sycl::float4*>(x0);
                            const sycl::float4 xb = *reinterpret_cast<const sycl::float4*>(x0 + 4u);
                            qd[c] = sycl::fma(q0, xa.x(), qd[c]); qd[c] = sycl::fma(q1, xa.y(), qd[c]);
                            qd[c] = sycl::fma(q2, xa.z(), qd[c]); qd[c] = sycl::fma(q3, xa.w(), qd[c]);
                            qd[c] = sycl::fma(q4, xb.x(), qd[c]); qd[c] = sycl::fma(q5, xb.y(), qd[c]);
                            qd[c] = sycl::fma(q6, xb.z(), qd[c]); qd[c] = sycl::fma(q7, xb.w(), qd[c]);
                            xs[c] += ((xa.x() + xa.y()) + (xa.z() + xa.w())) + ((xb.x() + xb.y()) + (xb.z() + xb.w()));
                        }
                    }
                }
                if constexpr (MAX_NT == 1) {
                    acc[0] = sycl::fma(d, sycl::fma(delta, xs[0], qd[0]), acc[0]);
                } else {
                    for (uint32_t c = 0u; c < nt; ++c) {
                        acc[c] = sycl::fma(d, sycl::fma(delta, xs[c], qd[c]), acc[c]);
                    }
                }
            }
            if (sb + 1 < nsb) sycl::group_barrier(grp);
        }

        if (valid_r) {
            for (uint32_t c = 0u; c < nt; ++c) {
                const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    batched_out[(size_t) (td.out_slot_base + c) * D + r] = s;
                }
            }
        }
    }
};

/// Optimized IQ2_XXS Fused Gate + Up + Asymmetric SwiGLU (16 rows/WG = 16 SG = 256 WI, 2 KiB SLM LUT + SLM X).
/// Accelerates DSpark 3-layer Routed Experts (82.3% of DSpark GGUF bytes).
template <int MAX_NT>
struct BatchedExpertGateUpSwigluIq2xxsOptKernel {
    static constexpr uint32_t kRowsPerWg = 16u;
    static constexpr uint32_t kWg = 256u;

    const Ds4ExpertTaskDesc* tasks;
    const float* X;
    float* batched_act;
    uint32_t n_tasks;
    uint32_t D;
    uint32_t d_ff;
    size_t gu_rb;
    size_t up_off;
    float clamp_val;
    sycl::local_accessor<uint64_t, 1> s_lut;  // [256] (2 KiB)
    sycl::local_accessor<float, 1> s_x;       // [MAX_NT * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
#pragma clang fp reciprocal(off)
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t task_idx = (uint32_t) it.get_group(0);
        const uint32_t r_base = (uint32_t) it.get_group(1) * kRowsPerWg;
        if (task_idx >= n_tasks || r_base >= d_ff) return;

        const Ds4ExpertTaskDesc td = tasks[task_idx];
        const uint32_t nt = (MAX_NT == 1)
                                ? (td.nt > 0u ? 1u : 0u)
                                : ((td.nt > (uint32_t) MAX_NT) ? (uint32_t) MAX_NT : td.nt);
        if (nt == 0u) return;

        const uint32_t lid = (uint32_t) it.get_local_id(1);
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = r_base + sg_id;
        const bool valid_r = (r < d_ff);

        s_lut[lid] = own::iq_ggml::iq2xxs_grid[lid];

        const uint8_t* wg_row = valid_r ? (td.blob + (size_t) r * gu_rb) : nullptr;
        const uint8_t* wu_row = valid_r ? (td.blob + up_off + (size_t) r * gu_rb) : nullptr;

        float g_acc[MAX_NT];
        float u_acc[MAX_NT];
#pragma unroll
        for (int c = 0; c < MAX_NT; ++c) { g_acc[c] = 0.0f; u_acc[c] = 0.0f; }

        const uint32_t ib = lane >> 1;
        const uint32_t h2 = lane & 1u;
        const int64_t nsb = (int64_t) (D / 256u);

        auto accum_sb = [&](const own::iq_ggml::block_iq2_xxs* blk, float* acc) {
            const uint16_t* q2 = blk->qs + 4u * ib;
            const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
            const float d = (float) blk->d * (0.5f + (float) (aux32 >> 28)) * 0.25f;
            float qd[MAX_NT];
#pragma unroll
            for (int c = 0; c < MAX_NT; ++c) qd[c] = 0.0f;

#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t il = h2 * 2u + p;
                const uint32_t y_off = ib * 32u + il * 8u;
                const uint8_t aux8 = (uint8_t) (q2[il >> 1] >> (8u * (il & 1u)));
                const uint64_t grid = s_lut[aux8];
                const uint32_t signs = own::iq_prim::ksigns_byte((uint8_t) ((aux32 >> (7u * il)) & 127u));
                float wv[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float mag = (float) (int) (uint8_t) (grid >> (8 * j));
                    wv[j] = (signs & (1u << j)) ? -mag : mag;
                }
                if constexpr (MAX_NT == 1) {
                    const float* x0 = &s_x[y_off];
#pragma unroll
                    for (int j = 0; j < 8; ++j) qd[0] = sycl::fma(wv[j], x0[j], qd[0]);
                } else {
                    for (uint32_t c = 0u; c < nt; ++c) {
                        const float* x0 = &s_x[(size_t) c * 256u + y_off];
#pragma unroll
                        for (int j = 0; j < 8; ++j) qd[c] = sycl::fma(wv[j], x0[j], qd[c]);
                    }
                }
            }
            if constexpr (MAX_NT == 1) {
                acc[0] = sycl::fma(d, qd[0], acc[0]);
            } else {
                for (uint32_t c = 0u; c < nt; ++c) acc[c] = sycl::fma(d, qd[c], acc[c]);
            }
        };

        for (int64_t sb = 0; sb < nsb; ++sb) {
            const size_t k0 = (size_t) sb * 256u;
            if constexpr (MAX_NT == 1) {
                s_x[lid] = X[(size_t) td.tids[0] * D + k0 + lid];
            } else {
                for (uint32_t c = 0u; c < nt; ++c) {
                    s_x[(size_t) c * 256u + lid] = X[(size_t) td.tids[c] * D + k0 + lid];
                }
            }
            sycl::group_barrier(grp);

            if (valid_r) {
                const auto* bg = reinterpret_cast<const own::iq_ggml::block_iq2_xxs*>(wg_row) + sb;
                const auto* bu = reinterpret_cast<const own::iq_ggml::block_iq2_xxs*>(wu_row) + sb;
                accum_sb(bg, g_acc);
                accum_sb(bu, u_acc);
            }
            if (sb + 1 < nsb) sycl::group_barrier(grp);
        }

        if (valid_r) {
            for (uint32_t c = 0u; c < nt; ++c) {
                float g = sycl::reduce_over_group(sg, g_acc[c], sycl::plus<float>());
                float u = sycl::reduce_over_group(sg, u_acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    if (g > clamp_val) g = clamp_val;
                    if (u > clamp_val) u = clamp_val;
                    if (u < -clamp_val) u = -clamp_val;
                    batched_act[(size_t) (td.out_slot_base + c) * d_ff + r] = (g / (1.0f + sycl::exp(-g))) * u;
                }
            }
        }
    }
};

/// Optimized IQ2_XXS Down Projection (16 rows/WG = 16 SG = 256 WI, 2 KiB SLM LUT + SLM act).
template <int MAX_NT>
struct BatchedExpertDownIq2xxsOptKernel {
    static constexpr uint32_t kRowsPerWg = 16u;
    static constexpr uint32_t kWg = 256u;

    const Ds4ExpertTaskDesc* tasks;
    const float* batched_act;
    float* batched_out;
    uint32_t n_tasks;
    uint32_t D;
    uint32_t d_ff;
    size_t d_rb;
    size_t down_off;
    sycl::local_accessor<uint64_t, 1> s_lut;  // [256]
    sycl::local_accessor<float, 1> s_x;       // [MAX_NT * 256]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t task_idx = (uint32_t) it.get_group(0);
        const uint32_t r_base = (uint32_t) it.get_group(1) * kRowsPerWg;
        if (task_idx >= n_tasks || r_base >= D) return;

        const Ds4ExpertTaskDesc td = tasks[task_idx];
        const uint32_t nt = (MAX_NT == 1)
                                ? (td.nt > 0u ? 1u : 0u)
                                : ((td.nt > (uint32_t) MAX_NT) ? (uint32_t) MAX_NT : td.nt);
        if (nt == 0u) return;

        const uint32_t lid = (uint32_t) it.get_local_id(1);
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = r_base + sg_id;
        const bool valid_r = (r < D);

        s_lut[lid] = own::iq_ggml::iq2xxs_grid[lid];

        const uint8_t* wd_row = valid_r ? (td.blob + down_off + (size_t) r * d_rb) : nullptr;
        const float* act_base = batched_act + (size_t) td.out_slot_base * d_ff;

        float acc[MAX_NT];
#pragma unroll
        for (int c = 0; c < MAX_NT; ++c) acc[c] = 0.0f;

        const uint32_t ib = lane >> 1;
        const uint32_t h2 = lane & 1u;
        const int64_t nsb = (int64_t) (d_ff / 256u);

        for (int64_t sb = 0; sb < nsb; ++sb) {
            const size_t k0 = (size_t) sb * 256u;
            if constexpr (MAX_NT == 1) {
                s_x[lid] = act_base[k0 + lid];
            } else {
                for (uint32_t c = 0u; c < nt; ++c) {
                    s_x[(size_t) c * 256u + lid] = act_base[(size_t) c * d_ff + k0 + lid];
                }
            }
            sycl::group_barrier(grp);

            if (valid_r) {
                const auto* blk = reinterpret_cast<const own::iq_ggml::block_iq2_xxs*>(wd_row) + sb;
                const uint16_t* q2 = blk->qs + 4u * ib;
                const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
                const float d = (float) blk->d * (0.5f + (float) (aux32 >> 28)) * 0.25f;
                float qd[MAX_NT];
#pragma unroll
                for (int c = 0; c < MAX_NT; ++c) qd[c] = 0.0f;

#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t il = h2 * 2u + p;
                    const uint32_t y_off = ib * 32u + il * 8u;
                    const uint8_t aux8 = (uint8_t) (q2[il >> 1] >> (8u * (il & 1u)));
                    const uint64_t grid = s_lut[aux8];
                    const uint32_t signs = own::iq_prim::ksigns_byte((uint8_t) ((aux32 >> (7u * il)) & 127u));
                    float wv[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float mag = (float) (int) (uint8_t) (grid >> (8 * j));
                        wv[j] = (signs & (1u << j)) ? -mag : mag;
                    }
                    if constexpr (MAX_NT == 1) {
                        const float* x0 = &s_x[y_off];
#pragma unroll
                        for (int j = 0; j < 8; ++j) qd[0] = sycl::fma(wv[j], x0[j], qd[0]);
                    } else {
                        for (uint32_t c = 0u; c < nt; ++c) {
                            const float* x0 = &s_x[(size_t) c * 256u + y_off];
#pragma unroll
                            for (int j = 0; j < 8; ++j) qd[c] = sycl::fma(wv[j], x0[j], qd[c]);
                        }
                    }
                }
                if constexpr (MAX_NT == 1) {
                    acc[0] = sycl::fma(d, qd[0], acc[0]);
                } else {
                    for (uint32_t c = 0u; c < nt; ++c) acc[c] = sycl::fma(d, qd[c], acc[c]);
                }
            }
            if (sb + 1 < nsb) sycl::group_barrier(grp);
        }

        if (valid_r) {
            for (uint32_t c = 0u; c < nt; ++c) {
                const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0u) {
                    batched_out[(size_t) (td.out_slot_base + c) * D + r] = s;
                }
            }
        }
    }
};

/// Phase XT-6 Track 1: Scatter batched expert outputs into per-(token, ascending_expert_rank) slots (0 data races).
/// Decouples execution tier (L1 / L2_GPU / L3 / dynamic L1 promotion) from final FP32 reduction order -> 0-ULP!
struct BatchedExpertSlotStoreKernel {
    const Ds4ExpertTaskDesc* tasks;
    const float* batched_out;
    float* slot_out;   // [tc * max_k, D]
    float* slot_wts;   // [tc * max_k]
    uint32_t n_tasks;
    uint32_t max_k;
    uint32_t D;

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t ti = (uint32_t) it.get_group(0);
        const uint32_t d = (uint32_t) it.get_global_id(1);
        if (ti >= n_tasks || d >= D) return;
        const Ds4ExpertTaskDesc td = tasks[ti];
        for (uint32_t c = 0; c < td.nt; ++c) {
            const uint32_t t = (uint32_t) td.tids[c];
            const uint32_t sk = (uint32_t) td.slot_k[c];
            const size_t dst_slot = (size_t) t * max_k + sk;
            slot_out[dst_slot * D + d] = batched_out[(size_t) (td.out_slot_base + c) * D + d];
            if (d == 0u) {
                slot_wts[dst_slot] = td.twts[c];
            }
        }
    }
};

/// Phase XT-6 Track 1: Strict tier-invariant ascending-expert-ID weighted reduction from `slot_out[tc, max_k, D]`.
struct DeterministicSlotReduceKernel {
    const float* slot_out;  // [tc * max_k, D]
    const float* slot_wts;  // [tc * max_k]
    float* dst;             // [tc, D] (already holds Shared Expert output)
    Ds4TokKCounts k_cnt;
    uint32_t tc;
    uint32_t max_k;
    uint32_t D;

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t d = (uint32_t) it.get_global_id(1);
        if (t >= tc || d >= D) return;
        float sum = dst[(size_t) t * D + d];
        const uint32_t cnt = (uint32_t) k_cnt.n[t];
        const size_t base = (size_t) t * max_k;
        for (uint32_t k = 0; k < cnt; ++k) {
            sum += slot_wts[base + k] * slot_out[(base + k) * D + d];
        }
        dst[(size_t) t * D + d] = sum;
    }
};

struct ScatterAddWeightedKernel {
    const float* src;
    const int32_t* tok_ids;
    const float* tok_weights;
    float* dst;
    uint32_t nt;
    uint32_t D;

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t i = (uint32_t) it.get_global_id(0);
        const uint32_t d = (uint32_t) it.get_global_id(1);
        if (i >= nt || d >= D) return;
        dst[(size_t) tok_ids[i] * D + d] += tok_weights[i] * src[(size_t) i * D + d];
    }
};

struct GatherRowsKernel {
    const float* src;
    const int32_t* tok_ids;
    float* dst;
    uint32_t nt;
    uint32_t D;

    void operator()(sycl::nd_item<2> it) const {
        const uint32_t i = (uint32_t) it.get_global_id(0);
        const uint32_t d = (uint32_t) it.get_global_id(1);
        if (i >= nt || d >= D) return;
        dst[(size_t) i * D + d] = src[(size_t) tok_ids[i] * D + d];
    }
};

struct AddInplaceKernel {
    float* dst;
    const float* src;
    size_t count;
    float alpha;
    void operator()(sycl::id<1> id) const {
        const size_t i = id[0];
        if (i < count) dst[i] += alpha * src[i];
    }
};

struct ScaleInplaceKernel {
    float* dst;
    size_t count;
    float alpha;
    void operator()(sycl::id<1> id) const {
        const size_t i = id[0];
        if (i < count) dst[i] *= alpha;
    }
};

struct PackStridedColsKernel {
    const float* src;
    float* dst;
    uint32_t T;
    uint32_t cols;
    uint32_t src_stride;
    uint32_t col_off;
    void operator()(sycl::nd_item<2> it) const {
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t c = (uint32_t) it.get_global_id(1);
        if (t < T && c < cols) dst[(size_t) t * cols + c] = src[(size_t) t * src_stride + col_off + c];
    }
};

struct UnpackStridedColsKernel {
    const float* src;
    float* dst;
    uint32_t T;
    uint32_t cols;
    uint32_t dst_stride;
    uint32_t col_off;
    void operator()(sycl::nd_item<2> it) const {
        const uint32_t t = (uint32_t) it.get_global_id(0);
        const uint32_t c = (uint32_t) it.get_global_id(1);
        if (t < T && c < cols) dst[(size_t) t * dst_stride + col_off + c] = src[(size_t) t * cols + c];
    }
};

// ---- Launchers for Split-K P=4 specialized GEMV kernels -----------------------------------------

template <int NC>
inline void launch_dense_gemv_n(sycl::queue& q, const void* W, int32_t ggml_type, const float* X, float* Y,
                                uint32_t N, uint32_t K, uint32_t x_stride, uint32_t y_stride, bool acc) {
    const size_t wg = 16u * kSplitP;  // 64 WI = 4 SIMD16 subgroups per row
    const size_t gs = (size_t) N * wg;
    const int32_t ai = acc ? 1 : 0;
    if (ggml_type == 0) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           DenseGemvSplitKKernel<NC, 0>{W, X, Y, N, K, x_stride, y_stride, ai, sm_red});
        });
    } else if (ggml_type == 1) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           DenseGemvSplitKKernel<NC, 1>{W, X, Y, N, K, x_stride, y_stride, ai, sm_red});
        });
    } else {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           DenseGemvSplitKKernel<NC, 30>{W, X, Y, N, K, x_stride, y_stride, ai, sm_red});
        });
    }
}

template <int TYPE, int NC>
inline void submit_quant_spec(sycl::queue& q, const uint8_t* W, size_t row_bytes, const float* X, float* Y,
                              uint32_t N, uint32_t K, uint32_t x_stride, uint32_t y_stride, int32_t ai) {
    const size_t wg = 16u * kSplitP;
    const size_t gs = (size_t) N * wg;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       QuantGemvSplitKKernel<TYPE, NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, sm_red});
    });
}

template <int NC>
inline void launch_quant_gemv_n(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                const float* X, float* Y, uint32_t N, uint32_t K,
                                uint32_t x_stride, uint32_t y_stride, bool acc, bool use_dense_opt = false) {
    const int32_t ai = acc ? 1 : 0;
    const size_t wg = 16u * kSplitP;
    const size_t gs = (size_t) N * wg;

    if (ggml_type == 8) {
        if (use_dense_opt && (NC >= 2) && (K % 256u) == 0u && N >= 512u) {
            using Kn = Q80MultiRowSlmXSimtKernel<NC>;
            const size_t nt = ((size_t) N + Kn::kRowsPerWg - 1u) / Kn::kRowsPerWg;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> s_x((size_t) NC * 256u, h);
                h.parallel_for(sycl::nd_range<1>(nt * Kn::kWg, Kn::kWg),
                               Kn{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, s_x});
            });
            return;
        }
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           Q80GemvSplitKKernel<NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, sm_red});
        });
        return;
    }
    if (ggml_type == 14 && (K % 256u) == 0u) {
        if (use_dense_opt && (NC >= 2) && ((K <= 2048u && N >= 2048u) || N >= 32768u)) {
            using Kn = Q6KMultiRowSlmXSimtKernel<NC>;
            const size_t nt = ((size_t) N + Kn::kRowsPerWg - 1u) / Kn::kRowsPerWg;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> s_x((size_t) NC * 256u, h);
                h.parallel_for(sycl::nd_range<1>(nt * Kn::kWg, Kn::kWg),
                               Kn{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, s_x});
            });
            return;
        }
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           Q6KGemvSplitKKernel<NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, sm_red});
        });
        return;
    }
    if (use_dense_opt && ggml_type == 13 && (K % 256u) == 0u) {
        if ((NC >= 2) && (K <= 2048u && N >= 2048u)) {
            using Kn = Q5KMultiRowSlmXSimtKernel<NC>;
            const size_t nt = ((size_t) N + Kn::kRowsPerWg - 1u) / Kn::kRowsPerWg;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> s_x((size_t) NC * 256u, h);
                h.parallel_for(sycl::nd_range<1>(nt * Kn::kWg, Kn::kWg),
                               Kn{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, s_x});
            });
            return;
        }
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           Q5KGemvSplitKKernel<NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, sm_red});
        });
        return;
    }
    if (ggml_type == 12 && (K % 256u) == 0u) {
        if (use_dense_opt && (NC >= 2) && (K <= 2048u && N >= 2048u)) {
            using Kn = Q4KMultiRowSlmXSimtKernel<NC>;
            const size_t nt = ((size_t) N + Kn::kRowsPerWg - 1u) / Kn::kRowsPerWg;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> s_x((size_t) NC * 256u, h);
                h.parallel_for(sycl::nd_range<1>(nt * Kn::kWg, Kn::kWg),
                               Kn{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, s_x});
            });
            return;
        }
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           Q4KGemvSplitKKernel<NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, ai, sm_red});
        });
        return;
    }
    if ((K % 256u) == 0u) {
        switch (ggml_type) {
            case 22: submit_quant_spec<22, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 16: submit_quant_spec<16, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 18: submit_quant_spec<18, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 19: submit_quant_spec<19, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 17: submit_quant_spec<17, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 10: submit_quant_spec<10, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 12: submit_quant_spec<12, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            case 13: submit_quant_spec<13, NC>(q, W, row_bytes, X, Y, N, K, x_stride, y_stride, ai); return;
            default: break;
        }
    }
    const size_t wg32 = 256;
    const size_t gs32 = ((size_t) N * 32u + wg32 - 1u) / wg32 * wg32;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs32, wg32),
                       QuantGemvFallbackKernel<NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, ggml_type, ai});
    });
}

template <int NC>
inline bool launch_grouped_gemv_n(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                  const float* X, float* Y, uint32_t G, uint32_t N_g, uint32_t K_g,
                                  uint32_t x_stride, uint32_t y_stride, bool use_dense_opt = false) {
    const size_t wg = 16u * kSplitP;
    const size_t gs1 = (size_t) N_g * wg;
    if (ggml_type == 8 && (K_g % 32u) == 0u) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<2>({(size_t) G, gs1}, {1, wg}),
                           GroupedQ80SplitKKernel<NC>{W, row_bytes, X, Y, G, N_g, K_g, x_stride, y_stride, sm_red});
        });
        return true;
    }
    if (ggml_type == 14 && (K_g % 256u) == 0u) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<2>({(size_t) G, gs1}, {1, wg}),
                           GroupedQ6KSplitKKernel<NC>{W, row_bytes, X, Y, G, N_g, K_g, x_stride, y_stride, sm_red});
        });
        return true;
    }
    if (use_dense_opt && ggml_type == 13 && (K_g % 256u) == 0u) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<2>({(size_t) G, gs1}, {1, wg}),
                           GroupedQ5KSplitKKernel<NC>{W, row_bytes, X, Y, G, N_g, K_g, x_stride, y_stride, sm_red});
        });
        return true;
    }
    if (ggml_type == 12 && (K_g % 256u) == 0u) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red((size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<2>({(size_t) G, gs1}, {1, wg}),
                           GroupedQ4KSplitKKernel<NC>{W, row_bytes, X, Y, G, N_g, K_g, x_stride, y_stride, sm_red});
        });
        return true;
    }
    return false;
}

template <int TYPE, int MAX_NT>
inline void submit_batched_gu(sycl::queue& q, const Ds4ExpertTaskDesc* tasks, const float* X, float* batched_act,
                              uint32_t n_tasks, uint32_t D, uint32_t d_ff, size_t gu_rb, size_t up_off,
                              float clamp_val) {
    const size_t wg = 16u * kSplitP;
    const size_t gs1 = (size_t) d_ff * wg;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_red(2u * (size_t) MAX_NT * kSplitP, h);
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, gs1}, {1, wg}),
                       BatchedExpertGateUpSwigluKernel<TYPE, MAX_NT>{
                           tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val, sm_red});
    });
}

template <int TYPE, int MAX_NT>
inline void submit_batched_down(sycl::queue& q, const Ds4ExpertTaskDesc* tasks, const float* batched_act,
                                float* batched_out, uint32_t n_tasks, uint32_t D, uint32_t d_ff, size_t d_rb,
                                size_t down_off) {
    const size_t wg = 16u * kSplitP;
    const size_t gs1 = (size_t) D * wg;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_red((size_t) MAX_NT * kSplitP, h);
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, gs1}, {1, wg}),
                       BatchedExpertDownKernel<TYPE, MAX_NT>{
                           tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off, sm_red});
    });
}

template <int MAX_NT>
inline bool dispatch_batched_gu_opt(sycl::queue& q, int32_t gu_type, const Ds4ExpertTaskDesc* tasks, const float* X,
                                    float* batched_act, uint32_t n_tasks, uint32_t D, uint32_t d_ff, size_t gu_rb,
                                    size_t up_off, float clamp_val) {
    if (gu_type == 19) {
        using Kn = BatchedExpertGateUpSwigluIq1sOptKernel<MAX_NT>;
        const size_t n_tiles = ((size_t) d_ff + Kn::kRowsPerWg - 1u) / Kn::kRowsPerWg;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> s_lut(sycl::range<1>(2048u), h);
            sycl::local_accessor<float, 1> s_x(sycl::range<1>((size_t) MAX_NT * 256u), h);
            h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, n_tiles * Kn::kWg}, {1, Kn::kWg}),
                           Kn{tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val, s_lut, s_x});
        });
        return true;
    }
    if (gu_type == 16) {
        using Kn = BatchedExpertGateUpSwigluIq2xxsOptKernel<MAX_NT>;
        const size_t n_tiles = ((size_t) d_ff + Kn::kRowsPerWg - 1u) / Kn::kRowsPerWg;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint64_t, 1> s_lut(sycl::range<1>(256u), h);
            sycl::local_accessor<float, 1> s_x(sycl::range<1>((size_t) MAX_NT * 256u), h);
            h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, n_tiles * Kn::kWg}, {1, Kn::kWg}),
                           Kn{tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val, s_lut, s_x});
        });
        return true;
    }
    return false;
}

template <int MAX_NT>
inline bool dispatch_batched_down_opt(sycl::queue& q, int32_t d_type, const Ds4ExpertTaskDesc* tasks,
                                      const float* batched_act, float* batched_out, uint32_t n_tasks, uint32_t D,
                                      uint32_t d_ff, size_t d_rb, size_t down_off) {
    if (d_type == 19) {
        using Kn = BatchedExpertDownIq1sOptKernel<MAX_NT>;
        const size_t n_tiles = ((size_t) D + Kn::kRowsPerWg - 1u) / Kn::kRowsPerWg;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> s_lut(sycl::range<1>(2048u), h);
            sycl::local_accessor<float, 1> s_x(sycl::range<1>((size_t) MAX_NT * 256u), h);
            h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, n_tiles * Kn::kWg}, {1, Kn::kWg}),
                           Kn{tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off, s_lut, s_x});
        });
        return true;
    }
    if (d_type == 16) {
        using Kn = BatchedExpertDownIq2xxsOptKernel<MAX_NT>;
        const size_t n_tiles = ((size_t) D + Kn::kRowsPerWg - 1u) / Kn::kRowsPerWg;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint64_t, 1> s_lut(sycl::range<1>(256u), h);
            sycl::local_accessor<float, 1> s_x(sycl::range<1>((size_t) MAX_NT * 256u), h);
            h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, n_tiles * Kn::kWg}, {1, Kn::kWg}),
                           Kn{tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off, s_lut, s_x});
        });
        return true;
    }
    return false;
}

template <int MAX_NT>
inline bool dispatch_batched_gu(sycl::queue& q, int32_t gu_type, const Ds4ExpertTaskDesc* tasks, const float* X,
                                float* batched_act, uint32_t n_tasks, uint32_t D, uint32_t d_ff, size_t gu_rb,
                                size_t up_off, float clamp_val, bool use_moe_opt = false) {
    if (use_moe_opt && dispatch_batched_gu_opt<MAX_NT>(q, gu_type, tasks, X, batched_act, n_tasks, D, d_ff,
                                                       gu_rb, up_off, clamp_val)) {
        return true;
    }
    switch (gu_type) {
        case 22: submit_batched_gu<22, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 16: submit_batched_gu<16, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 18: submit_batched_gu<18, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 19: submit_batched_gu<19, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 17: submit_batched_gu<17, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 10: submit_batched_gu<10, MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        case 8:  submit_batched_gu<8,  MAX_NT>(q, tasks, X, batched_act, n_tasks, D, d_ff, gu_rb, up_off, clamp_val); return true;
        default: return false;
    }
}

template <int MAX_NT>
inline bool dispatch_batched_down(sycl::queue& q, int32_t d_type, const Ds4ExpertTaskDesc* tasks,
                                  const float* batched_act, float* batched_out, uint32_t n_tasks, uint32_t D,
                                  uint32_t d_ff, size_t d_rb, size_t down_off, bool use_moe_opt = false) {
    if (use_moe_opt && dispatch_batched_down_opt<MAX_NT>(q, d_type, tasks, batched_act, batched_out, n_tasks, D, d_ff,
                                                         d_rb, down_off)) {
        return true;
    }
    switch (d_type) {
        case 22: submit_batched_down<22, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 16: submit_batched_down<16, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 18: submit_batched_down<18, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 19: submit_batched_down<19, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 17: submit_batched_down<17, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 10: submit_batched_down<10, MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        case 8:  submit_batched_down<8,  MAX_NT>(q, tasks, batched_act, batched_out, n_tasks, D, d_ff, d_rb, down_off); return true;
        default: return false;
    }
}

template <int TYPE, int NC>
inline void submit_fused_gu_quant(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, size_t row_bytes,
                                  const float* X, float* Y, uint32_t N, uint32_t K,
                                  uint32_t x_stride, uint32_t y_stride, float clamp_val) {
    const size_t wg = 16u * kSplitP;
    const size_t gs = (size_t) N * wg;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_red(2u * (size_t) NC * kSplitP, h);
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       FusedGateUpSwigluQuantSplitKKernel<TYPE, NC>{
                           Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val, sm_red});
    });
}

template <int NC>
inline bool launch_fused_gu_n(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, size_t row_bytes,
                              int32_t ggml_type, const float* X, float* Y, uint32_t N, uint32_t K,
                              uint32_t x_stride, uint32_t y_stride, float clamp_val, bool use_dense_opt = false) {
    const size_t wg = 16u * kSplitP;
    const size_t gs = (size_t) N * wg;
    if (ggml_type == 8 && (K % 32u) == 0u) {
        if (use_dense_opt && (NC >= 2) && (K % 256u) == 0u && N >= 512u) {
            using Kn = FusedGateUpSwigluQ80MultiRowSlmXKernel<NC>;
            const size_t nt = ((size_t) N + Kn::kRowsPerWg - 1u) / Kn::kRowsPerWg;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> s_x((size_t) NC * 256u, h);
                h.parallel_for(sycl::nd_range<1>(nt * Kn::kWg, Kn::kWg),
                               Kn{Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val, s_x});
            });
            return true;
        }
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red(2u * (size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           FusedGateUpSwigluQ80SplitKKernel<NC>{
                               Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val, sm_red});
        });
        return true;
    }
    if (use_dense_opt && ggml_type == 14 && (K % 256u) == 0u) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red(2u * (size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           FusedGateUpSwigluQ6KSplitKKernel<NC>{
                               Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val, sm_red});
        });
        return true;
    }
    if (ggml_type == 12 && (K % 256u) == 0u) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_red(2u * (size_t) NC * kSplitP, h);
            h.parallel_for(sycl::nd_range<1>(gs, wg),
                           FusedGateUpSwigluQ4KSplitKKernel<NC>{
                               Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val, sm_red});
        });
        return true;
    }
    if (ggml_type == 0 || ggml_type == 1 || ggml_type == 30) {
        if (ggml_type == 0) {
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sm_red(2u * (size_t) NC * kSplitP, h);
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               FusedGateUpSwigluDenseSplitKKernel<NC, 0>{
                                   Wg, Wu, X, Y, N, K, x_stride, y_stride, clamp_val, sm_red});
            });
        } else if (ggml_type == 1) {
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sm_red(2u * (size_t) NC * kSplitP, h);
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               FusedGateUpSwigluDenseSplitKKernel<NC, 1>{
                                   Wg, Wu, X, Y, N, K, x_stride, y_stride, clamp_val, sm_red});
            });
        } else {
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sm_red(2u * (size_t) NC * kSplitP, h);
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               FusedGateUpSwigluDenseSplitKKernel<NC, 30>{
                                   Wg, Wu, X, Y, N, K, x_stride, y_stride, clamp_val, sm_red});
            });
        }
        return true;
    }
    if ((K % 256u) == 0u) {
        switch (ggml_type) {
            case 12: submit_fused_gu_quant<12, NC>(q, Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val); return true;
            case 13: submit_fused_gu_quant<13, NC>(q, Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val); return true;
            case 14: submit_fused_gu_quant<14, NC>(q, Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val); return true;
            case 22: submit_fused_gu_quant<22, NC>(q, Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val); return true;
            case 16: submit_fused_gu_quant<16, NC>(q, Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val); return true;
            case 18: submit_fused_gu_quant<18, NC>(q, Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val); return true;
            case 19: submit_fused_gu_quant<19, NC>(q, Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val); return true;
            case 17: submit_fused_gu_quant<17, NC>(q, Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val); return true;
            case 10: submit_fused_gu_quant<10, NC>(q, Wg, Wu, row_bytes, X, Y, N, K, x_stride, y_stride, clamp_val); return true;
            default: break;
        }
    }
    return false;
}

}  // namespace detail_ds4_moe

/// Phase XT-9A: Lightweight zero-weight-scratch buffer for on-the-fly XMX prefill & Q8_1 SoA verify.
/// Eliminates the 160 MiB global `w_f16` buffer (176 MiB -> ~4.0 MiB, returning +172 MiB to L1 VRAM experts).
struct Ds4XmxScratch {
    sycl::half* x_f16 = nullptr;   // [max_x_elems] half (e.g. 256 * 8192 * 2 B = 4.0 MiB), also aliased for Q8_1 SoA
    float* row_scales = nullptr;   // [max_T] float (e.g. 256 * 4 B = 1 KiB)
    size_t max_x_elems = 0;
    uint32_t max_T = 0;

    bool alloc(sycl::queue& q, size_t x_elems, uint32_t max_t) {
        free(q);
        max_x_elems = x_elems;
        max_T = max_t;
        x_f16 = sycl::malloc_device<sycl::half>(x_elems, q);
        row_scales = sycl::malloc_device<float>(max_t, q);
        return x_f16 && row_scales;
    }

    size_t bytes_allocated() const noexcept {
        return max_x_elems * sizeof(sycl::half) + (size_t) max_T * sizeof(float);
    }

    /// Alias first region of `x_f16` as int8 Q8_1 SoA `qs` buffer (in-order queue exclusive with FP16 prefill).
    int8_t* q81_qs() const noexcept {
        return reinterpret_cast<int8_t*>(x_f16);
    }

    /// Alias tail region of `x_f16` as half2 Q8_1 SoA `ds` buffer (64-byte aligned, >= 256 KiB available at 4 MiB).
    sycl::half2* q81_ds(size_t qs_bytes_needed) const noexcept {
        const size_t off = (qs_bytes_needed + 63u) & ~size_t(63u);
        return reinterpret_cast<sycl::half2*>(reinterpret_cast<uint8_t*>(x_f16) + off);
    }

    bool can_fit_q81(uint32_t T_pad, uint32_t K) const noexcept {
        if (!x_f16 || K == 0u || (K % 32u) != 0u) return false;
        const size_t qs_bytes = (size_t) T_pad * K;
        const size_t ds_off = (qs_bytes + 63u) & ~size_t(63u);
        const size_t ds_bytes = (size_t) T_pad * (K / 32u) * sizeof(sycl::half2);
        return (ds_off + ds_bytes) <= max_x_elems * sizeof(sycl::half);
    }

    void free(sycl::queue& q) {
        if (x_f16) { sycl::free(x_f16, q); x_f16 = nullptr; }
        if (row_scales) { sycl::free(row_scales, q); row_scales = nullptr; }
        max_x_elems = 0;
        max_T = 0;
    }
};

inline bool ds4_batched_expert_types_supported(int32_t gu_type, int32_t d_type, uint32_t D, uint32_t d_ff) noexcept {
    if ((D % 256u) != 0u || (d_ff % 256u) != 0u) return false;
    auto ok = [](int32_t t) {
        return t == 22 || t == 16 || t == 18 || t == 19 || t == 17 || t == 10 || t == 8;
    };
    return ok(gu_type) && ok(d_type);
}

inline void launch_stage_marker(sycl::queue& q, volatile uint32_t* marker_slot,
                                const uint32_t* step_seq_ptr, uint32_t immediate_seq = 0u) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(1),
                       detail_ds4_moe::Ds4StageMarkerKernel{marker_slot, step_seq_ptr, immediate_seq});
    });
}

inline bool launch_batched_experts_f32(sycl::queue& q, const Ds4ExpertTaskDesc* tasks, uint32_t n_tasks,
                                       uint32_t max_nt, uint32_t tc, const float* X_norm, float* batched_act,
                                       float* batched_out, float* sub_out, uint32_t D, uint32_t d_ff,
                                       int32_t gu_type, size_t gu_rb, size_t up_off, int32_t d_type, size_t d_rb,
                                       size_t down_off, float clamp_val, sycl::event* out_last_ev = nullptr,
                                       bool use_moe_opt = false) {
    if (n_tasks == 0u || tc == 0u) return true;
    if (!ds4_batched_expert_types_supported(gu_type, d_type, D, d_ff)) return false;

    if (max_nt <= 1u) {
        if (!detail_ds4_moe::dispatch_batched_gu<1>(q, gu_type, tasks, X_norm, batched_act, n_tasks, D, d_ff,
                                                    gu_rb, up_off, clamp_val, use_moe_opt)) return false;
        if (!detail_ds4_moe::dispatch_batched_down<1>(q, d_type, tasks, batched_act, batched_out, n_tasks, D, d_ff,
                                                      d_rb, down_off, use_moe_opt)) return false;
    } else if (use_moe_opt && max_nt == 2u) {
        if (!detail_ds4_moe::dispatch_batched_gu<2>(q, gu_type, tasks, X_norm, batched_act, n_tasks, D, d_ff,
                                                    gu_rb, up_off, clamp_val, true)) return false;
        if (!detail_ds4_moe::dispatch_batched_down<2>(q, d_type, tasks, batched_act, batched_out, n_tasks, D, d_ff,
                                                      d_rb, down_off, true)) return false;
    } else {
        if (!detail_ds4_moe::dispatch_batched_gu<6>(q, gu_type, tasks, X_norm, batched_act, n_tasks, D, d_ff,
                                                    gu_rb, up_off, clamp_val, use_moe_opt)) return false;
        if (!detail_ds4_moe::dispatch_batched_down<6>(q, d_type, tasks, batched_act, batched_out, n_tasks, D, d_ff,
                                                      d_rb, down_off, use_moe_opt)) return false;
    }

    const size_t wg = 256;
    const size_t gs1 = (((size_t) D + wg - 1u) / wg) * wg;
    sycl::event ev = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) tc, gs1}, {1, wg}),
                       detail_ds4_moe::BatchedExpertDeterministicReduceKernel{
                           tasks, batched_out, sub_out, n_tasks, tc, D});
    });
    if (out_last_ev) *out_last_ev = ev;
    return true;
}

/// Phase XT-6 Track 1: Batched expert execution storing raw Down outputs into ascending-expert-ID slots `slot_out`.
inline bool launch_batched_experts_to_slots_f32(sycl::queue& q, const Ds4ExpertTaskDesc* tasks, uint32_t n_tasks,
                                                uint32_t max_nt, uint32_t tc, uint32_t max_k, const float* X_norm,
                                                float* batched_act, float* batched_out, float* slot_out,
                                                float* slot_wts, uint32_t D, uint32_t d_ff, int32_t gu_type,
                                                size_t gu_rb, size_t up_off, int32_t d_type, size_t d_rb,
                                                size_t down_off, float clamp_val, sycl::event* out_last_ev = nullptr,
                                                bool use_moe_opt = false) {
    if (n_tasks == 0u || tc == 0u) return true;
    if (!ds4_batched_expert_types_supported(gu_type, d_type, D, d_ff)) return false;

    if (max_nt <= 1u) {
        if (!detail_ds4_moe::dispatch_batched_gu<1>(q, gu_type, tasks, X_norm, batched_act, n_tasks, D, d_ff,
                                                    gu_rb, up_off, clamp_val, use_moe_opt)) return false;
        if (!detail_ds4_moe::dispatch_batched_down<1>(q, d_type, tasks, batched_act, batched_out, n_tasks, D, d_ff,
                                                      d_rb, down_off, use_moe_opt)) return false;
    } else if (use_moe_opt && max_nt == 2u) {
        if (!detail_ds4_moe::dispatch_batched_gu<2>(q, gu_type, tasks, X_norm, batched_act, n_tasks, D, d_ff,
                                                    gu_rb, up_off, clamp_val, true)) return false;
        if (!detail_ds4_moe::dispatch_batched_down<2>(q, d_type, tasks, batched_act, batched_out, n_tasks, D, d_ff,
                                                      d_rb, down_off, true)) return false;
    } else {
        if (!detail_ds4_moe::dispatch_batched_gu<6>(q, gu_type, tasks, X_norm, batched_act, n_tasks, D, d_ff,
                                                    gu_rb, up_off, clamp_val, use_moe_opt)) return false;
        if (!detail_ds4_moe::dispatch_batched_down<6>(q, d_type, tasks, batched_act, batched_out, n_tasks, D, d_ff,
                                                      d_rb, down_off, use_moe_opt)) return false;
    }

    const size_t wg = 256;
    const size_t gs1 = (((size_t) D + wg - 1u) / wg) * wg;
    sycl::event ev = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, gs1}, {1, wg}),
                       detail_ds4_moe::BatchedExpertSlotStoreKernel{
                           tasks, batched_out, slot_out, slot_wts, n_tasks, max_k, D});
    });
    if (out_last_ev) *out_last_ev = ev;
    return true;
}

/// Phase XT-6 Track 1: Final tier-invariant ascending-expert-ID weighted reduction into `sub_out[tc, D]`.
inline void launch_deterministic_slot_reduce(sycl::queue& q, const float* slot_out, const float* slot_wts,
                                             float* sub_out, Ds4TokKCounts k_cnt, uint32_t tc, uint32_t max_k,
                                             uint32_t D) {
    if (tc == 0u || max_k == 0u) return;
    const size_t wg = 256;
    const size_t gs1 = (((size_t) D + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) tc, gs1}, {1, wg}),
                       detail_ds4_moe::DeterministicSlotReduceKernel{
                           slot_out, slot_wts, sub_out, k_cnt, tc, max_k, D});
    });
}

inline bool launch_grouped_ds4_gemv(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                                    const float* X, float* Y, uint32_t T, uint32_t G, uint32_t N_g, uint32_t K_g,
                                    uint32_t x_stride, uint32_t y_stride, bool use_slm_xmx = false,
                                    bool use_dense_opt = false, Ds4XmxScratch* xmx_scratch = nullptr,
                                    bool use_verify_dp4a = false) {
    if (T == 0u || T > 8u) return false;
    // Phase XT-9B: Zero-W-SLM Q8_1 SoA INT8 dp4a Grouped GEMM (M = 2..8, Q6_K/Q5_K/Q8_0)
    if (use_verify_dp4a && !use_slm_xmx && T >= 2u && T <= 8u && xmx_scratch != nullptr) {
        const uint32_t T_pad = (T + 3u) & ~3u;
        const uint32_t K_total = G * K_g;
        if (xmx_scratch->can_fit_q81(T_pad, K_total)) {
            if (archi_own::ds4_dp4a::launch_ds4_verify_dp4a_grouped(
                    q, W, row_bytes, ggml_type, X, Y, T, G, N_g, K_g, x_stride, y_stride,
                    xmx_scratch->q81_qs(), xmx_scratch->q81_ds((size_t) T_pad * K_total))) {
                return true;
            }
        }
    }
    if (use_slm_xmx && T >= 3u && T <= 8u && (K_g % 256u) == 0u) {
        if (archi_own::ds4_xmx::launch_ds4_slm_xmx_grouped(q, W, row_bytes, ggml_type, X, Y, T, G, N_g, K_g,
                                                           x_stride, y_stride)) {
            return true;
        }
    }
    if (T > 8u) return false;
    if (ggml_type != 8 && ggml_type != 14 && ggml_type != 12 && !(use_dense_opt && ggml_type == 13)) return false;
    switch (T) {
        case 1: return detail_ds4_moe::launch_grouped_gemv_n<1>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride, use_dense_opt);
        case 2: return detail_ds4_moe::launch_grouped_gemv_n<2>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride, use_dense_opt);
        case 3: return detail_ds4_moe::launch_grouped_gemv_n<3>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride, use_dense_opt);
        case 4: return detail_ds4_moe::launch_grouped_gemv_n<4>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride, use_dense_opt);
        case 5: return detail_ds4_moe::launch_grouped_gemv_n<5>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride, use_dense_opt);
        case 6: return detail_ds4_moe::launch_grouped_gemv_n<6>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride, use_dense_opt);
        case 7: return detail_ds4_moe::launch_grouped_gemv_n<7>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride, use_dense_opt);
        case 8: return detail_ds4_moe::launch_grouped_gemv_n<8>(q, W, row_bytes, ggml_type, X, Y, G, N_g, K_g, x_stride, y_stride, use_dense_opt);
        default: return false;
    }
}

/// Phase DS-3.6 + XT-9B + XT-10D: Fused Shared Expert Gate + Up + P0-4 Asymmetric SwiGLU (3 launches -> 1 launch for T <= 8).
inline bool launch_fused_gate_up_swiglu(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, size_t row_bytes,
                                        int32_t ggml_type, const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                                        uint32_t x_stride, uint32_t y_stride, float clamp_val = 10.0f,
                                        bool use_slm_xmx = false, bool use_dense_opt = false,
                                        Ds4XmxScratch* xmx_scratch = nullptr, bool use_verify_dp4a = false,
                                        bool force_fp32_sg16 = false) {
    if (T == 0u || T > 8u || N == 0u || K == 0u) return false;
    // Phase XT-10D: Zero-quant-error FP32 1-SG WG=16 Zero-Barrier Fused Gate+Up+SwiGLU (M = 2..8, N >= 1024, Q6_K/Q5_K/Q8_0).
    if (force_fp32_sg16 && T >= 2u && T <= 8u && N >= 1024u) {
        if (archi_own::ds4_dp4a::launch_ds4_verify_fp32_sg16_fused_gu(
                q, Wg, Wu, row_bytes, ggml_type, X, Y, T, N, K, x_stride, y_stride, clamp_val)) {
            return true;
        }
    }
    // Phase XT-9B: Zero-W-SLM Q8_1 SoA INT8 dp4a Fused Gate+Up+SwiGLU (M = 2..8, Q6_K/Q5_K/Q8_0)
    if (use_verify_dp4a && !use_slm_xmx && T >= 2u && T <= 8u && xmx_scratch != nullptr) {
        const uint32_t T_pad = (T + 3u) & ~3u;
        if (xmx_scratch->can_fit_q81(T_pad, K)) {
            if (archi_own::ds4_dp4a::launch_ds4_verify_dp4a_fused_gu(
                    q, Wg, Wu, row_bytes, ggml_type, X, Y, T, N, K, x_stride, y_stride, clamp_val,
                    xmx_scratch->q81_qs(), xmx_scratch->q81_ds((size_t) T_pad * K))) {
                return true;
            }
        }
    }
    if (use_slm_xmx && T >= 3u && T <= 8u && (K % 256u) == 0u) {
        if (archi_own::ds4_xmx::launch_ds4_slm_xmx_fused_gate_up_swiglu(
                q, Wg, Wu, row_bytes, ggml_type, X, Y, T, N, K, x_stride, y_stride, clamp_val)) {
            return true;
        }
    }
    if (T > 6u) return false;
    switch (T) {
        case 1: return detail_ds4_moe::launch_fused_gu_n<1>(q, Wg, Wu, row_bytes, ggml_type, X, Y, N, K, x_stride, y_stride, clamp_val, use_dense_opt);
        case 2: return detail_ds4_moe::launch_fused_gu_n<2>(q, Wg, Wu, row_bytes, ggml_type, X, Y, N, K, x_stride, y_stride, clamp_val, use_dense_opt);
        case 3: return detail_ds4_moe::launch_fused_gu_n<3>(q, Wg, Wu, row_bytes, ggml_type, X, Y, N, K, x_stride, y_stride, clamp_val, use_dense_opt);
        case 4: return detail_ds4_moe::launch_fused_gu_n<4>(q, Wg, Wu, row_bytes, ggml_type, X, Y, N, K, x_stride, y_stride, clamp_val, use_dense_opt);
        case 5: return detail_ds4_moe::launch_fused_gu_n<5>(q, Wg, Wu, row_bytes, ggml_type, X, Y, N, K, x_stride, y_stride, clamp_val, use_dense_opt);
        case 6: return detail_ds4_moe::launch_fused_gu_n<6>(q, Wg, Wu, row_bytes, ggml_type, X, Y, N, K, x_stride, y_stride, clamp_val, use_dense_opt);
        default: return false;
    }
}

inline void launch_rms_norm_rows(sycl::queue& q, const float* x, const float* w, float* y,
                                 uint32_t T, uint32_t D, float eps = 1e-20f, uint32_t x_stride = 0u) {
    if (T == 0u) return;
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(16, h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_ds4_moe::RmsNormRowsKernel{x, w, y, T, D, eps, x_stride, smem});
    });
}

inline void launch_router_sqrt_softplus_topk(sycl::queue& q, const float* logits, const float* bias,
                                             const int16_t* pinned_ids, int32_t* out_ids, float* out_weights,
                                             uint32_t T, uint32_t n_expert, uint32_t K, float weights_scale,
                                             const float* bias_vl = nullptr, const uint8_t* is_dead = nullptr) {
    if (T == 0u) return;
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_scores(512, h);
        sycl::local_accessor<float, 1> sm_biased(512, h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_ds4_moe::RouterSqrtSoftplusTopKKernel{
                           logits, bias, bias_vl, is_dead, pinned_ids, out_ids, out_weights, T, n_expert, K,
                           weights_scale, sm_scores, sm_biased});
    });
}

inline void launch_router_sqrt_softplus_topk_doorbell(
    sycl::queue& q, const float* logits, const float* bias, const float* bias_vl,
    const uint8_t* is_dead, const float* ffn_h_norm,
    archi_own::ds4_tree::Ds4DecodeSyncSlot* slot,
    const uint32_t* step_seq_ptr, const uint32_t* need_h_x_ptr,
    uint32_t T, uint32_t n_expert, uint32_t K, uint32_t D, float weights_scale) {
    if (T == 0u) return;
    constexpr size_t wg = 256u;
    const size_t sm_elems = (std::max<size_t>)(512u, (size_t) T * (size_t) n_expert);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_scores(sm_elems, h);
        sycl::local_accessor<float, 1> sm_biased(sm_elems, h);
        h.parallel_for(sycl::nd_range<1>(wg, wg),
                       detail_ds4_moe::RouterSqrtSoftplusTopKDoorbellKernel{
                           logits, bias, bias_vl, is_dead, ffn_h_norm, slot, step_seq_ptr, need_h_x_ptr,
                           T, n_expert, K, D, weights_scale, sm_scores, sm_biased});
    });
}

/// Phase XT-8A: Probe GPU->CPU Pinned USM system-scope Doorbell visibility inside SYCL Command Graph replay (< 2 ms).
/// Zero GPU spin (cannot TDR on iGPU/B70): writes payload + release-fenced seq from graph replay and checks host spin.
inline bool ds4_probe_doorbell_visible(sycl::queue& q) noexcept {
#if ARCHI_DS4_HAS_SYCL_GRAPH
    try {
        auto* m = sycl::malloc_host<uint32_t>(4u, q);
        if (!m) return false;
        volatile uint32_t* hm = m;
        hm[0] = 0u;
        hm[1] = 0u;
        hm[2] = 0u;
        hm[3] = 0u;
        uint32_t* payload = m;
        uint32_t* seq = m + 1;

        namespace sx = sycl::ext::oneapi::experimental;
        sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
        g.begin_recording(q);
        q.single_task([=]() {
            *reinterpret_cast<volatile uint32_t*>(payload) = 0x5A5A1234u;
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
            *reinterpret_cast<volatile uint32_t*>(seq) = 1u;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        });
        g.end_recording(q);
        auto exec = g.finalize();
        sycl::event ev = q.ext_oneapi_graph(exec);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        bool host_saw = false;
        while (std::chrono::steady_clock::now() < deadline) {
            std::atomic_thread_fence(std::memory_order_acquire);
            if (hm[1] == 1u) {
                std::atomic_thread_fence(std::memory_order_acquire);
                host_saw = (hm[0] == 0x5A5A1234u);
                break;
            }
#if defined(_M_X64) || defined(__x86_64__)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
        ev.wait();
        sycl::free(m, q);
        return host_saw;
    } catch (...) {
        return false;
    }
#else
    (void) q;
    return false;
#endif
}

inline void launch_swiglu_asym(sycl::queue& q, const float* gate, const float* up, float* out,
                               size_t count, float clamp_val = 10.0f) {
    if (count == 0u) return;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(count), detail_ds4_moe::SwiGluAsymKernel{gate, up, out, count, clamp_val});
    });
}

inline void launch_gather_rows(sycl::queue& q, const float* src, const int32_t* tok_ids, float* dst,
                               uint32_t nt, uint32_t D) {
    if (nt == 0u) return;
    const size_t wg = 256;
    const size_t gs = ((size_t) D + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) nt, gs}, {1, wg}),
                       detail_ds4_moe::GatherRowsKernel{src, tok_ids, dst, nt, D});
    });
}

inline void launch_scatter_add_weighted(sycl::queue& q, const float* src, const int32_t* tok_ids,
                                        const float* tok_weights, float* dst, uint32_t nt, uint32_t D,
                                        sycl::event* out_last_ev = nullptr) {
    if (nt == 0u) return;
    const size_t wg = 256;
    const size_t gs = ((size_t) D + wg - 1u) / wg * wg;
    sycl::event ev = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) nt, gs}, {1, wg}),
                       detail_ds4_moe::ScatterAddWeightedKernel{src, tok_ids, tok_weights, dst, nt, D});
    });
    if (out_last_ev) *out_last_ev = ev;
}

inline void launch_add_inplace(sycl::queue& q, float* dst, const float* src, size_t count, float alpha = 1.0f,
                               sycl::event* out_last_ev = nullptr) {
    if (count == 0u) return;
    sycl::event ev = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(count), detail_ds4_moe::AddInplaceKernel{dst, src, count, alpha});
    });
    if (out_last_ev) *out_last_ev = ev;
}

inline void launch_scale_inplace(sycl::queue& q, float* dst, size_t count, float alpha) {
    if (count == 0u) return;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(count), detail_ds4_moe::ScaleInplaceKernel{dst, count, alpha});
    });
}

inline void launch_pack_strided(sycl::queue& q, const float* src, float* dst, uint32_t T, uint32_t cols,
                                uint32_t src_stride, uint32_t col_off) {
    if (T == 0u || cols == 0u) return;
    const size_t wg = 256;
    const size_t gs = ((size_t) cols + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) T, gs}, {1, wg}),
                       detail_ds4_moe::PackStridedColsKernel{src, dst, T, cols, src_stride, col_off});
    });
}

inline void launch_unpack_strided(sycl::queue& q, const float* src, float* dst, uint32_t T, uint32_t cols,
                                  uint32_t dst_stride, uint32_t col_off) {
    if (T == 0u || cols == 0u) return;
    const size_t wg = 256;
    const size_t gs = ((size_t) cols + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) T, gs}, {1, wg}),
                       detail_ds4_moe::UnpackStridedColsKernel{src, dst, T, cols, dst_stride, col_off});
    });
}

inline void launch_ds4_matmul(sycl::queue& q, const uint8_t* W, size_t row_bytes, int32_t ggml_type,
                              const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                              uint32_t x_stride, uint32_t y_stride, bool accumulate,
                              Ds4XmxScratch* xmx_scratch, bool allow_xmx = true, bool use_slm_xmx = false,
                              bool use_dense_opt = false, bool use_verify_dp4a = false,
                              bool force_fp32_sg16 = false, bool use_fp32_sg16_r2 = true) {
    if (T == 0u || N == 0u || K == 0u) return;

    const bool is_dense = (ggml_type == 0 || ggml_type == 1 || ggml_type == 30);
    const bool is_mxfp4 = (ggml_type == archi_own::ds4_mxfp4::kGgmlTypeMxfp4);

    // Phase XT-9B + XT-10D: Zero-quant-error FP32 1-SG WG=16 (with RPerSg=2) fast path for Q6_K/Q5_K/Q8_0 (N >= 1024).
    if (force_fp32_sg16 && T >= 2u && T <= 8u && N >= 1024u) {
        if (archi_own::ds4_dp4a::launch_ds4_verify_fp32_sg16(
                q, W, row_bytes, ggml_type, X, Y, T, N, K, x_stride, y_stride, accumulate, use_fp32_sg16_r2)) {
            return;
        }
    }

    // Phase XT-9B: Zero-W-SLM Q8_1 SoA INT8 dp4a Verify (M = 2..8, Q6_K / Q5_K / Q8_0).
    // Uses 1-SG WG=16 Zero-WG-Barrier for N >= 4096 and 2D M-Split + Split-K P=4 for N < 4096.
    if (use_verify_dp4a && !use_slm_xmx && T >= 2u && T <= 8u && xmx_scratch != nullptr) {
        const uint32_t T_pad = (T + 3u) & ~3u;
        if (xmx_scratch->can_fit_q81(T_pad, K)) {
            if (archi_own::ds4_dp4a::launch_ds4_verify_dp4a_gemm(
                    q, W, row_bytes, ggml_type, X, Y, T, N, K, x_stride, y_stride, accumulate,
                    xmx_scratch->q81_qs(), xmx_scratch->q81_ds((size_t) T_pad * K))) {
                return;
            }
        }
    }

    // Phase XT-8B-1: Zero-global-staging SLM on-the-fly dequant -> Xe2 XMX DPAS (TM=8) for small batch T in [3..8].
    if (use_slm_xmx && T >= 3u && T <= 8u && !is_dense && !is_mxfp4 && (K % 256u) == 0u) {
        if (archi_own::ds4_xmx::launch_ds4_slm_xmx_gemm(q, W, row_bytes, ggml_type, X, Y, T, N, K,
                                                        x_stride, y_stride, accumulate)) {
            return;
        }
    }
    // Phase XT-9A: Zero-global-weight-scratch on-the-fly XMX Prefill (T_chunk <= 256 streaming).
    const bool xmx_elig = allow_xmx && (xmx_scratch != nullptr) && (xmx_scratch->x_f16 != nullptr) &&
                          (T >= 16u) && (N >= 16u) && ((K % 32u) == 0u) &&
                          (x_stride == K) &&
                          (is_dense || is_mxfp4 || ggml_type == 8 || ggml_type == 2 || ((K % 256u) == 0u));

    uint32_t t_done = 0u;
    if (xmx_elig) {
        const uint32_t cap_t = (uint32_t) (xmx_scratch->max_x_elems / (size_t) K);
        uint32_t chunk_t = (std::min)(xmx_scratch->max_T, cap_t);
        if (chunk_t >= 16u) {
            chunk_t = (chunk_t / 16u) * 16u;
            while (t_done + 16u <= T) {
                const uint32_t tc = ((T - t_done) < chunk_t) ? (T - t_done) : chunk_t;
                const float* x_sub = X + (size_t) t_done * x_stride;
                float* y_sub = Y + (size_t) t_done * y_stride;
                {
                    const size_t wg = 256;
                    q.submit([&](sycl::handler& h) {
                        sycl::local_accessor<float, 1> smem(16, h);
                        h.parallel_for(sycl::nd_range<1>((size_t) tc * wg, wg),
                                       detail_ds4_moe::F32ToScaledF16Kernel{
                                           x_sub, xmx_scratch->x_f16, xmx_scratch->row_scales, tc, K, smem});
                    });
                }
                if (!archi_own::ds4_xmx::launch_ds4_onthefly_prefill_xmx(
                        q, W, row_bytes, ggml_type, xmx_scratch->x_f16, xmx_scratch->row_scales,
                        y_sub, tc, N, K, y_stride, accumulate)) {
                    break;
                }
                t_done += tc;
            }
            if (t_done == T) return;
        }
    }

    const float* X_rem = X + (size_t) t_done * x_stride;
    float* Y_rem = Y + (size_t) t_done * y_stride;
    const uint32_t T_rem = T - t_done;

    if (is_mxfp4) {
        archi_own::ds4_mxfp4::launch_mxfp4_gemv(q, W, row_bytes, X_rem, Y_rem, T_rem, N, K, x_stride, y_stride, accumulate);
        return;
    }

    for (uint32_t t0 = 0; t0 < T_rem;) {
        const uint32_t rem = T_rem - t0;
        const uint32_t take = (rem >= 6u) ? 6u : rem;
        const float* xt = X_rem + (size_t) t0 * x_stride;
        float* yt = Y_rem + (size_t) t0 * y_stride;
        if (is_dense) {
            switch (take) {
                case 6: detail_ds4_moe::launch_dense_gemv_n<6>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 5: detail_ds4_moe::launch_dense_gemv_n<5>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 4: detail_ds4_moe::launch_dense_gemv_n<4>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 3: detail_ds4_moe::launch_dense_gemv_n<3>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 2: detail_ds4_moe::launch_dense_gemv_n<2>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                default: detail_ds4_moe::launch_dense_gemv_n<1>(q, W, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            }
        } else {
            switch (take) {
                case 6: detail_ds4_moe::launch_quant_gemv_n<6>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate, use_dense_opt); break;
                case 5: detail_ds4_moe::launch_quant_gemv_n<5>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate, use_dense_opt); break;
                case 4: detail_ds4_moe::launch_quant_gemv_n<4>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate, use_dense_opt); break;
                case 3: detail_ds4_moe::launch_quant_gemv_n<3>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate, use_dense_opt); break;
                case 2: detail_ds4_moe::launch_quant_gemv_n<2>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate, use_dense_opt); break;
                default: detail_ds4_moe::launch_quant_gemv_n<1>(q, W, row_bytes, ggml_type, xt, yt, N, K, x_stride, y_stride, accumulate, use_dense_opt); break;
            }
        }
        t0 += take;
    }
}

}  // namespace archi_own::ds4_sycl
