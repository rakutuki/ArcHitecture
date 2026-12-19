// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/csa2_kv_fp4_b70.hpp - Xe2 SYCL CSA2 32B-aligned SoA FP4 (E2M1) Global KV cache,
// 2:1 Softmax-gate compressor with odd-token staging, tail-64d RoPE (base=160000, YaRN mscale=1.0),
// and SIMD16 register-shuffle E2M1 quantization/dequantization (0 B SLM).
//
// Memory budget:
//   * compress_kv: 256 B (512d E2M1) + 32 B (32 x E4M3FN) = 288 B/entry (32 B aligned!)
//   * indexer_k:    64 B (128d E2M1) +  4 B ( 4 x UE8M0)  =  68 B/entry (64 B / 4 B SoA!)
//   * 2.5 entries/tok (L02/08/14 2:1 + L20 1:1) * 356 B = 890 B/tok (222.5 MiB @ 256K).
#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>

#include "fp4_e2m1_common_b70.hpp"
#include "../memory/ds4_tree_spec.hpp"

namespace archi_own::ds4_sycl {

/// 32 B-aligned SoA Global KV & Indexer K cache for one KV source layer (L02, L08, L14, or L20).
struct Csa2SourceKvCache {
    uint32_t max_entries = 0;
    int32_t ratio = 2;              // 2 for L02/08/14, 1 for L20
    uint32_t n_entries = 0;         // committed compressed entries

    // SoA device buffers (usm_device):
    uint8_t* fp4_kv_data = nullptr;   // [max_entries, 256] (32 B aligned per entry)
    uint8_t* fp4_kv_scale = nullptr;  // [max_entries,  32] (32 B aligned per entry)
    uint8_t* idx_k_data = nullptr;    // [max_entries,  64] (64 B aligned per entry)
    uint8_t* idx_k_scale = nullptr;   // [max_entries,   4]

    // Odd-token staging buffer for ratio==2 sequential decode (uncommitted trailing token at even pos 2k):
    float* stage_ckv = nullptr;       // [512]
    float* stage_cgate = nullptr;     // [512]
    bool has_staged = false;

    bool alloc(sycl::queue& q, uint32_t max_ent, int32_t compress_ratio) {
        free(q);
        max_entries = max_ent;
        ratio = compress_ratio;
        n_entries = 0;
        has_staged = false;
        fp4_kv_data = sycl::malloc_device<uint8_t>((size_t) max_ent * 256u, q);
        fp4_kv_scale = sycl::malloc_device<uint8_t>((size_t) max_ent * 32u, q);
        idx_k_data = sycl::malloc_device<uint8_t>((size_t) max_ent * 64u, q);
        idx_k_scale = sycl::malloc_device<uint8_t>((size_t) max_ent * 4u, q);
        if (ratio == 2) {
            stage_ckv = sycl::malloc_device<float>(512u, q);
            stage_cgate = sycl::malloc_device<float>(512u, q);
        }
        return fp4_kv_data && fp4_kv_scale && idx_k_data && idx_k_scale &&
               (ratio != 2 || (stage_ckv && stage_cgate));
    }

    void free(sycl::queue& q) {
        if (fp4_kv_data) { sycl::free(fp4_kv_data, q); fp4_kv_data = nullptr; }
        if (fp4_kv_scale) { sycl::free(fp4_kv_scale, q); fp4_kv_scale = nullptr; }
        if (idx_k_data) { sycl::free(idx_k_data, q); idx_k_data = nullptr; }
        if (idx_k_scale) { sycl::free(idx_k_scale, q); idx_k_scale = nullptr; }
        if (stage_ckv) { sycl::free(stage_ckv, q); stage_ckv = nullptr; }
        if (stage_cgate) { sycl::free(stage_cgate, q); stage_cgate = nullptr; }
        max_entries = 0;
        n_entries = 0;
        has_staged = false;
    }
};

namespace detail_csa2_kv {

/// Apply tail-64d adjacent-pair RoPE in place on [N_vecs, dim] where vector i uses position `pos0 + i * pos_stride`.
/// `inv_freq` has `rope_dim / 2` FP32 entries (precomputed in FP64 on host, mscale == 1.0 fixed, P0-7).
struct TailRopeKernel {
    float* vecs;            // [N_vecs, n_heads, dim]
    const float* inv_freq;  // [rope_dim / 2]
    uint32_t N_vecs;
    uint32_t n_heads;
    uint32_t dim;
    uint32_t rope_dim;
    int32_t pos0;
    int32_t pos_stride;
    int32_t inverse;        // 0 = forward, 1 = inverse (De-RoPE)
    archi_own::ds4_tree::Ds4ExplicitPos explicit_pos{};  // Phase XT-7B: explicit per-node logical pos (active=0 -> legacy)
    const int32_t* pos0_ptr = nullptr;                   // Phase XT-8A: Device USM indirect pos0 for SYCL command_graph
    const archi_own::ds4_tree::Ds4ExplicitPos* explicit_pos_ptr = nullptr;  // Phase XT-8A: Device USM indirect tree pos

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t n_pairs = rope_dim / 2u;
        const uint32_t total = N_vecs * n_heads * n_pairs;
        const uint32_t gid = (uint32_t) it.get_global_id(0);
        if (gid >= total) return;
        const uint32_t p = gid % n_pairs;
        const uint32_t tmp = gid / n_pairs;
        const uint32_t h = tmp % n_heads;
        const uint32_t i = tmp / n_heads;
        const int32_t eff_pos0 = (pos0_ptr != nullptr) ? *pos0_ptr : pos0;
        const archi_own::ds4_tree::Ds4ExplicitPos ep =
            (explicit_pos_ptr != nullptr) ? *explicit_pos_ptr : explicit_pos;
        const int32_t pos = (ep.active != 0u && i < archi_own::ds4_tree::kMaxTreeNodes)
                                ? ep.pos[i]
                                : (eff_pos0 + (int32_t) i * pos_stride);
        const float theta = (float) pos * inv_freq[p];
        const float c = sycl::cos(theta);
        const float s = inverse ? -sycl::sin(theta) : sycl::sin(theta);
        const uint32_t off = dim - rope_dim + 2u * p;
        float* base = vecs + ((size_t) i * n_heads + h) * dim + off;
        const float x0 = base[0];
        const float x1 = base[1];
        base[0] = x0 * c - x1 * s;
        base[1] = x0 * s + x1 * c;
    }
};

/// Phase XT-7B: Tree-aware 2:1 Softmax-gate compression + RMSNorm for arbitrary (src0[j], src1[j]) parent-child pairs.
/// `src0[j] == -1` selects `stage_ckv/stage_cgate`; otherwise selects `ckv[src0[j]]/cgate[src0[j]]`.
struct Compress2to1TreeNormKernel {
    const float* ckv;         // [W, 512]
    const float* cgate;       // [W, 512]
    const float* stage_ckv;   // [512]
    const float* stage_cgate; // [512]
    const float* norm_w;      // [512]
    float* out_latent;        // [n_pairs, 512]
    uint32_t n_pairs;
    archi_own::ds4_tree::Ds4TreeKvPlan plan;
    float rms_eps;
    sycl::local_accessor<float, 1> smem;  // [512 + 16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t j = (uint32_t) it.get_group(0);
        if (j >= n_pairs || j >= archi_own::ds4_tree::kMaxTreeNodes) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);  // 0..255
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        const int8_t i0 = plan.src0[j];
        const int8_t i1 = plan.src1[j];
        const float* v0 = (i0 < 0) ? stage_ckv : (ckv + (size_t) i0 * 512u);
        const float* g0 = (i0 < 0) ? stage_cgate : (cgate + (size_t) i0 * 512u);
        const float* v1 = ckv + (size_t) i1 * 512u;
        const float* g1 = cgate + (size_t) i1 * 512u;

        float ss = 0.0f;
        for (uint32_t d = lid; d < 512u; d += lsz) {
            const float a = g0[d], b = g1[d];
            const float mx = a > b ? a : b;
            const float e0 = sycl::exp(a - mx);
            const float e1 = sycl::exp(b - mx);
            const float m = (e0 * v0[d] + e1 * v1[d]) / (e0 + e1);
            smem[d] = m;
            ss += m * m;
        }
        auto sg = it.get_sub_group();
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[512u + sg.get_group_linear_id()] = ss;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t s = 0; s < lsz / 16u; ++s) tot += smem[512u + s];
            smem[512u] = 1.0f / sycl::sqrt(tot / 512.0f + rms_eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[512u];
        float* dst = out_latent + (size_t) j * 512u;
        for (uint32_t d = lid; d < 512u; d += lsz) {
            dst[d] = smem[d] * inv * norm_w[d];
        }
    }
};

/// 2:1 Softmax-gate compression + RMSNorm (produces pre-RoPE `comp_latent [n_new, 512]`).
/// Handles both batch pairs from `ckv/cgate` and single-pair completion using staged odd token `stage_ckv/cgate`.
struct Compress2to1NormKernel {
    const float* ckv;         // [T, 512]
    const float* cgate;       // [T, 512]
    const float* stage_ckv;   // [512] (used only for pair 0 when use_staged != 0)
    const float* stage_cgate; // [512]
    const float* norm_w;      // [512]
    float* out_latent;        // [n_pairs, 512]
    uint32_t n_pairs;
    uint32_t use_staged;      // 1 if pair 0 combines (stage, ckv[0]) and pair k combines (ckv[2k-1], ckv[2k])
    float rms_eps;
    sycl::local_accessor<float, 1> smem;  // [512 + 16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t j = (uint32_t) it.get_group(0);
        if (j >= n_pairs) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);  // 0..255
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        const float* v0;
        const float* v1;
        const float* g0;
        const float* g1;
        if (use_staged != 0u) {
            if (j == 0u) {
                v0 = stage_ckv;
                g0 = stage_cgate;
                v1 = ckv;
                g1 = cgate;
            } else {
                v0 = ckv + (size_t) (2u * j - 1u) * 512u;
                g0 = cgate + (size_t) (2u * j - 1u) * 512u;
                v1 = ckv + (size_t) (2u * j) * 512u;
                g1 = cgate + (size_t) (2u * j) * 512u;
            }
        } else {
            v0 = ckv + (size_t) (2u * j) * 512u;
            g0 = cgate + (size_t) (2u * j) * 512u;
            v1 = ckv + (size_t) (2u * j + 1u) * 512u;
            g1 = cgate + (size_t) (2u * j + 1u) * 512u;
        }

        float ss = 0.0f;
        for (uint32_t d = lid; d < 512u; d += lsz) {
            const float a = g0[d], b = g1[d];
            const float mx = a > b ? a : b;
            const float e0 = sycl::exp(a - mx);
            const float e1 = sycl::exp(b - mx);
            const float m = (e0 * v0[d] + e1 * v1[d]) / (e0 + e1);
            smem[d] = m;
            ss += m * m;
        }
        auto sg = it.get_sub_group();
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[512u + sg.get_group_linear_id()] = ss;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t s = 0; s < lsz / 16u; ++s) tot += smem[512u + s];
            smem[512u] = 1.0f / sycl::sqrt(tot / 512.0f + rms_eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[512u];
        float* dst = out_latent + (size_t) j * 512u;
        for (uint32_t d = lid; d < 512u; d += lsz) {
            dst[d] = smem[d] * inv * norm_w[d];
        }
    }
};

/// Quantize `n_new` 512d RoPE'd compress_kv vectors into SoA FP4 E2M1 + E4M3FN at `entry0 .. entry0 + n_new - 1`.
/// One SIMD16 subgroup per 16-element group -> 32 subgroups per entry, zero SLM!
struct QuantCompressKvFp4Kernel {
    const float* src;      // [n_new, 512]
    uint8_t* dst_data;     // [max_entries, 256]
    uint8_t* dst_scale;    // [max_entries,  32]
    uint32_t entry0;
    uint32_t n_new;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15 == element inside 16ch group!
        const uint32_t g_global = (uint32_t) (it.get_global_id(0) / 16u);
        const uint32_t entry_i = g_global / 32u;
        const uint32_t grp = g_global % 32u;
        if (entry_i >= n_new) return;

        const float v = src[(size_t) entry_i * 512u + grp * 16u + lane];
        float amax = sycl::reduce_over_group(sg, sycl::fabs(v), sycl::maximum<float>());
        if (amax < ds4_fp4::kCompressKvAmaxFloor) amax = ds4_fp4::kCompressKvAmaxFloor;
        const uint8_t sc_byte = ds4_fp4::f32_to_fp8_e4m3(amax * (1.0f / 6.0f));
        const float sc = ds4_fp4::fp8_e4m3_to_f32(sc_byte);
        const float inv_sc = sc > 0.0f ? (1.0f / sc) : 0.0f;
        const uint8_t nib = ds4_fp4::f32_to_e2m1_nibble(v * inv_sc);

        // Pair even lane (2k) with odd lane (2k+1) via sub-group shuffle -> 8 bytes written cleanly by even lanes.
        const uint32_t hi_nib = sycl::shift_group_left(sg, (uint32_t) nib, 1u);
        const uint32_t out_entry = entry0 + entry_i;
        if ((lane & 1u) == 0u) {
            dst_data[(size_t) out_entry * 256u + grp * 8u + (lane >> 1)] = (uint8_t) (nib | ((hi_nib & 0xFu) << 4));
        }
        if (lane == 0u) {
            dst_scale[(size_t) out_entry * 32u + grp] = sc_byte;
        }
    }
};

/// Quantize `n_new` 128d RoPE'd indexer_k vectors into SoA FP4 E2M1 + UE8M0 at `entry0 .. entry0 + n_new - 1`.
/// One SIMD16 subgroup handles one 32-element group (2 elements per lane), zero SLM!
struct QuantIndexerKFp4Kernel {
    const float* src;      // [n_new, 128]
    uint8_t* dst_data;     // [max_entries, 64]
    uint8_t* dst_scale;    // [max_entries,  4]
    uint32_t entry0;
    uint32_t n_new;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15 -> elements (2*lane, 2*lane+1)
        const uint32_t g_global = (uint32_t) (it.get_global_id(0) / 16u);
        const uint32_t entry_i = g_global / 4u;
        const uint32_t grp = g_global % 4u;
        if (entry_i >= n_new) return;

        const float* base = src + (size_t) entry_i * 128u + grp * 32u;
        const float v0 = base[2u * lane];
        const float v1 = base[2u * lane + 1u];
        float amax = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        if (amax < ds4_fp4::kIndexerKAmaxFloor) amax = ds4_fp4::kIndexerKAmaxFloor;
        const uint8_t sc_byte = ds4_fp4::f32_to_ue8m0_ceil(amax * (1.0f / 6.0f));
        const float sc = ds4_fp4::ue8m0_to_f32(sc_byte);
        const float inv_sc = sc > 0.0f ? (1.0f / sc) : 0.0f;
        const uint8_t n0 = ds4_fp4::f32_to_e2m1_nibble(v0 * inv_sc);
        const uint8_t n1 = ds4_fp4::f32_to_e2m1_nibble(v1 * inv_sc);

        const uint32_t out_entry = entry0 + entry_i;
        dst_data[(size_t) out_entry * 64u + grp * 16u + lane] = (uint8_t) (n0 | (n1 << 4));
        if (lane == 0u) {
            dst_scale[(size_t) out_entry * 4u + grp] = sc_byte;
        }
    }
};

}  // namespace detail_csa2_kv

inline void launch_tail_rope(sycl::queue& q, float* vecs, const float* inv_freq,
                             uint32_t N_vecs, uint32_t n_heads, uint32_t dim, uint32_t rope_dim,
                             int32_t pos0, int32_t pos_stride, bool inverse = false,
                             archi_own::ds4_tree::Ds4ExplicitPos explicit_pos = {},
                             const int32_t* pos0_ptr = nullptr,
                             const archi_own::ds4_tree::Ds4ExplicitPos* explicit_pos_ptr = nullptr) {
    if (N_vecs == 0u) return;
    const size_t total = (size_t) N_vecs * n_heads * (rope_dim / 2u);
    const size_t wg = 256;
    const size_t gs = (total + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_csa2_kv::TailRopeKernel{vecs, inv_freq, N_vecs, n_heads, dim, rope_dim,
                                                      pos0, pos_stride, inverse ? 1 : 0, explicit_pos,
                                                      pos0_ptr, explicit_pos_ptr});
    });
}

inline void launch_compress_2to1_tree_norm(sycl::queue& q, const float* ckv, const float* cgate,
                                           const float* stage_ckv, const float* stage_cgate, const float* norm_w,
                                           float* out_latent, const archi_own::ds4_tree::Ds4TreeKvPlan& plan,
                                           float rms_eps = 1e-20f) {
    if (plan.vis.n_tmp == 0u) return;
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(528, h);
        h.parallel_for(sycl::nd_range<1>((size_t) plan.vis.n_tmp * wg, wg),
                       detail_csa2_kv::Compress2to1TreeNormKernel{ckv, cgate, stage_ckv, stage_cgate, norm_w,
                                                                  out_latent, plan.vis.n_tmp, plan, rms_eps, smem});
    });
}

inline void launch_compress_2to1_norm(sycl::queue& q, const float* ckv, const float* cgate,
                                      const float* stage_ckv, const float* stage_cgate, const float* norm_w,
                                      float* out_latent, uint32_t n_pairs, bool use_staged, float rms_eps = 1e-20f) {
    if (n_pairs == 0u) return;
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(528, h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_pairs * wg, wg),
                       detail_csa2_kv::Compress2to1NormKernel{ckv, cgate, stage_ckv, stage_cgate, norm_w,
                                                              out_latent, n_pairs, use_staged ? 1u : 0u, rms_eps, smem});
    });
}

inline void launch_quant_compress_kv_fp4(sycl::queue& q, const float* src, Csa2SourceKvCache& cache,
                                         uint32_t entry0, uint32_t n_new) {
    if (n_new == 0u) return;
    const size_t total = (size_t) n_new * 32u * 16u;
    const size_t wg = 256;
    const size_t gs = (total + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_csa2_kv::QuantCompressKvFp4Kernel{src, cache.fp4_kv_data, cache.fp4_kv_scale, entry0, n_new});
    });
}

inline void launch_quant_indexer_k_fp4(sycl::queue& q, const float* src, Csa2SourceKvCache& cache,
                                       uint32_t entry0, uint32_t n_new) {
    if (n_new == 0u) return;
    const size_t total = (size_t) n_new * 4u * 16u;
    const size_t wg = 256;
    const size_t gs = (total + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_csa2_kv::QuantIndexerKFp4Kernel{src, cache.idx_k_data, cache.idx_k_scale, entry0, n_new});
    });
}

}  // namespace archi_own::ds4_sycl
