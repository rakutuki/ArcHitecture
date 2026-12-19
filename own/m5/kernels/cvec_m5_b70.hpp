// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/kernels/cvec_m5_b70.hpp - Xe2 SYCL 3072d Control Vector kernel for Mistral 5 Nano (Rank-1..6).
//
// Mathematical contract (applied at block end on 3-stream or before hc_write on 1-stream branch_writes):
//   * OFF: zero kernel launches, 0-ULP identical, 0 B resident VRAM.
//   * ON (project, mode == 0): single-pass orthonormal Rank-1..6 subspace projection:
//       y' = y - sum_{k=1..r} (sv_k * req_sk) * <y, u_k> * u_k
//   * ON (add, mode == 1): single-pass Rank-1..6 vector addition:
//       y' = y + sum_{k=1..r} (sv_k * req_sk) * v_k
//
// Strict invariants:
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0).
//   * In-order SYCL queue only (never uses `h.depends_on`).
//   * Zero additional kernel classes (reuses M5PerStreamCvecKernel & M5PerStreamCvecPtrKernel).
#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>
#include <string>
#include <vector>

#include "../runtime/cvec_tap_m5.hpp"

namespace archi_own::m5_sycl {

struct M5CvecDeviceState {
    bool loaded = false;
    int mode = 0;          // 0 = project, 1 = add
    int apply_target = 0;  // 0 = block_end (3-stream), 1 = branch_writes (1-stream before hc_write)
    int first_layer = 0;
    int last_layer = -1;
    uint32_t n_layers = 0u;
    uint32_t n_embd = 0u;
    int rank = 1;          // 1..6
    float scale2_ratio = 1.0f;
    float scale3_ratio = 1.0f;
    float scale4_ratio = 1.0f;
    float scale5_ratio = 1.0f;
    float scale6_ratio = 1.0f;
    std::string summary = "off";

    float* d_dir1 = nullptr;    // [n_layers, n_embd]
    float* d_dir2 = nullptr;    // [n_layers, n_embd] (nullptr when unused)
    float* d_dir3 = nullptr;    // [n_layers, n_embd] (nullptr when unused)
    float* d_dir4 = nullptr;    // [n_layers, n_embd] (nullptr when unused)
    float* d_dir5 = nullptr;    // [n_layers, n_embd] (nullptr when unused)
    float* d_dir6 = nullptr;    // [n_layers, n_embd] (nullptr when unused)
    std::vector<float> h_s1, h_s2, h_s3, h_s4, h_s5, h_s6;
    std::vector<float> h_s_mixer1, h_s_mixer2, h_s_mixer3, h_s_mixer4, h_s_mixer5, h_s_mixer6;
    std::vector<float> h_s_ffn1, h_s_ffn2, h_s_ffn3, h_s_ffn4, h_s_ffn5, h_s_ffn6;

    bool upload(sycl::queue& q, const archi_own::m5_cvec::M5CvecHostData& host, std::string& err) {
        release(q);
        if (!host.loaded) return true;
        const size_t n_elems = (size_t) host.n_layers * (size_t) host.n_embd;
        auto alloc_and_copy = [&](const std::vector<float>& src, float*& dst, const char* tag) -> bool {
            if (src.size() != n_elems) return true;
            dst = sycl::malloc_device<float>(n_elems, q);
            if (!dst) {
                err = std::string("M5CvecDeviceState: VRAM OOM allocating ") + tag;
                return false;
            }
            q.memcpy(dst, src.data(), n_elems * sizeof(float));
            return true;
        };
        if (host.dir1.size() != n_elems || !alloc_and_copy(host.dir1, d_dir1, "dir1")) {
            if (err.empty()) err = "M5CvecDeviceState: missing dir1";
            release(q);
            return false;
        }
        if (host.rank >= 2 && !host.dir2.empty() && !alloc_and_copy(host.dir2, d_dir2, "dir2")) {
            release(q);
            return false;
        }
        if (host.rank >= 3 && !host.dir3.empty() && !alloc_and_copy(host.dir3, d_dir3, "dir3")) {
            release(q);
            return false;
        }
        if (host.rank >= 4 && !host.dir4.empty() && !alloc_and_copy(host.dir4, d_dir4, "dir4")) {
            release(q);
            return false;
        }
        if (host.rank >= 5 && !host.dir5.empty() && !alloc_and_copy(host.dir5, d_dir5, "dir5")) {
            release(q);
            return false;
        }
        if (host.rank >= 6 && !host.dir6.empty() && !alloc_and_copy(host.dir6, d_dir6, "dir6")) {
            release(q);
            return false;
        }
        q.wait();
        loaded = true;
        mode = host.mode;
        apply_target = host.apply_target;
        first_layer = host.first_layer;
        last_layer = host.last_layer;
        n_layers = host.n_layers;
        n_embd = host.n_embd;
        rank = (d_dir6 != nullptr) ? 6 : (d_dir5 != nullptr) ? 5 : (d_dir4 != nullptr) ? 4
             : (d_dir3 != nullptr) ? 3 : (d_dir2 != nullptr) ? 2 : 1;
        scale2_ratio = host.scale2_ratio;
        scale3_ratio = host.scale3_ratio;
        scale4_ratio = host.scale4_ratio;
        scale5_ratio = host.scale5_ratio;
        scale6_ratio = host.scale6_ratio;
        summary = host.info_summary();
        h_s1 = host.s1; h_s2 = host.s2; h_s3 = host.s3; h_s4 = host.s4; h_s5 = host.s5; h_s6 = host.s6;
        h_s_mixer1 = host.s_mixer1; h_s_mixer2 = host.s_mixer2; h_s_mixer3 = host.s_mixer3;
        h_s_mixer4 = host.s_mixer4; h_s_mixer5 = host.s_mixer5; h_s_mixer6 = host.s_mixer6;
        h_s_ffn1 = host.s_ffn1; h_s_ffn2 = host.s_ffn2; h_s_ffn3 = host.s_ffn3;
        h_s_ffn4 = host.s_ffn4; h_s_ffn5 = host.s_ffn5; h_s_ffn6 = host.s_ffn6;
        return true;
    }

    void release(sycl::queue& q) noexcept {
        if (d_dir1) { sycl::free(d_dir1, q); d_dir1 = nullptr; }
        if (d_dir2) { sycl::free(d_dir2, q); d_dir2 = nullptr; }
        if (d_dir3) { sycl::free(d_dir3, q); d_dir3 = nullptr; }
        if (d_dir4) { sycl::free(d_dir4, q); d_dir4 = nullptr; }
        if (d_dir5) { sycl::free(d_dir5, q); d_dir5 = nullptr; }
        if (d_dir6) { sycl::free(d_dir6, q); d_dir6 = nullptr; }
        h_s1.clear(); h_s2.clear(); h_s3.clear(); h_s4.clear(); h_s5.clear(); h_s6.clear();
        h_s_mixer1.clear(); h_s_mixer2.clear(); h_s_mixer3.clear();
        h_s_mixer4.clear(); h_s_mixer5.clear(); h_s_mixer6.clear();
        h_s_ffn1.clear(); h_s_ffn2.clear(); h_s_ffn3.clear();
        h_s_ffn4.clear(); h_s_ffn5.clear(); h_s_ffn6.clear();
        loaded = false;
        apply_target = 0;
        rank = 1;
        first_layer = 0;
        last_layer = -1;
        summary = "off";
    }

    bool layer_active(uint32_t layer, float req_s1, float req_s2,
                      float req_s3 = 1.0f, float req_s4 = 1.0f,
                      float req_s5 = 1.0f, float req_s6 = 1.0f) const noexcept {
        if (!loaded || layer >= n_layers) return false;
        const bool a1 = (d_dir1 != nullptr) && (layer < h_s1.size()) && (h_s1[layer] != 0.0f) && (req_s1 != 0.0f);
        const bool a2 = (d_dir2 != nullptr) && (layer < h_s2.size()) && (h_s2[layer] != 0.0f) && (req_s2 != 0.0f);
        const bool a3 = (d_dir3 != nullptr) && (layer < h_s3.size()) && (h_s3[layer] != 0.0f) && (req_s3 != 0.0f);
        const bool a4 = (d_dir4 != nullptr) && (layer < h_s4.size()) && (h_s4[layer] != 0.0f) && (req_s4 != 0.0f);
        const bool a5 = (d_dir5 != nullptr) && (layer < h_s5.size()) && (h_s5[layer] != 0.0f) && (req_s5 != 0.0f);
        const bool a6 = (d_dir6 != nullptr) && (layer < h_s6.size()) && (h_s6[layer] != 0.0f) && (req_s6 != 0.0f);
        return a1 || a2 || a3 || a4 || a5 || a6;
    }

    bool mixer_active(uint32_t layer, float req_s1, float req_s2,
                      float req_s3 = 1.0f, float req_s4 = 1.0f,
                      float req_s5 = 1.0f, float req_s6 = 1.0f) const noexcept {
        if (!loaded || apply_target != archi_own::m5_cvec::kCvecTargetBranchWrites || layer >= n_layers) return false;
        const bool a1 = (d_dir1 != nullptr) && (layer < h_s_mixer1.size()) && (h_s_mixer1[layer] != 0.0f) && (req_s1 != 0.0f);
        const bool a2 = (d_dir2 != nullptr) && (layer < h_s_mixer2.size()) && (h_s_mixer2[layer] != 0.0f) && (req_s2 != 0.0f);
        const bool a3 = (d_dir3 != nullptr) && (layer < h_s_mixer3.size()) && (h_s_mixer3[layer] != 0.0f) && (req_s3 != 0.0f);
        const bool a4 = (d_dir4 != nullptr) && (layer < h_s_mixer4.size()) && (h_s_mixer4[layer] != 0.0f) && (req_s4 != 0.0f);
        const bool a5 = (d_dir5 != nullptr) && (layer < h_s_mixer5.size()) && (h_s_mixer5[layer] != 0.0f) && (req_s5 != 0.0f);
        const bool a6 = (d_dir6 != nullptr) && (layer < h_s_mixer6.size()) && (h_s_mixer6[layer] != 0.0f) && (req_s6 != 0.0f);
        return a1 || a2 || a3 || a4 || a5 || a6;
    }

    bool ffn_active(uint32_t layer, float req_s1, float req_s2,
                    float req_s3 = 1.0f, float req_s4 = 1.0f,
                    float req_s5 = 1.0f, float req_s6 = 1.0f) const noexcept {
        if (!loaded || apply_target != archi_own::m5_cvec::kCvecTargetBranchWrites || layer >= n_layers) return false;
        const bool a1 = (d_dir1 != nullptr) && (layer < h_s_ffn1.size()) && (h_s_ffn1[layer] != 0.0f) && (req_s1 != 0.0f);
        const bool a2 = (d_dir2 != nullptr) && (layer < h_s_ffn2.size()) && (h_s_ffn2[layer] != 0.0f) && (req_s2 != 0.0f);
        const bool a3 = (d_dir3 != nullptr) && (layer < h_s_ffn3.size()) && (h_s_ffn3[layer] != 0.0f) && (req_s3 != 0.0f);
        const bool a4 = (d_dir4 != nullptr) && (layer < h_s_ffn4.size()) && (h_s_ffn4[layer] != 0.0f) && (req_s4 != 0.0f);
        const bool a5 = (d_dir5 != nullptr) && (layer < h_s_ffn5.size()) && (h_s_ffn5[layer] != 0.0f) && (req_s5 != 0.0f);
        const bool a6 = (d_dir6 != nullptr) && (layer < h_s_ffn6.size()) && (h_s_ffn6[layer] != 0.0f) && (req_s6 != 0.0f);
        return a1 || a2 || a3 || a4 || a5 || a6;
    }
};

namespace detail_m5_cvec {

/// 1 work-group (256 work-items = 16 subgroups of 16) per row (token or (token, stream)).
/// Single-pass dot + Rank-1..6 orthonormal subspace update.
struct M5PerStreamCvecKernel {
    float* H;             // [total_rows, D]
    const float* v1;      // [D] or nullptr
    const float* v2;      // [D] or nullptr
    const float* v3;      // [D] or nullptr
    const float* v4;      // [D] or nullptr
    const float* v5;      // [D] or nullptr
    const float* v6;      // [D] or nullptr
    uint32_t total_rows;
    uint32_t D;
    int mode;             // 0 = project, 1 = add
    float sv1, req_s1;
    float sv2, req_s2;
    float sv3, req_s3;
    float sv4, req_s4;
    float sv5, req_s5;
    float sv6, req_s6;
    sycl::local_accessor<float, 1> smem;  // [96]: 6 axes x 16 subgroups

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t row_id = (uint32_t) it.get_group(0);
        if (row_id >= total_rows) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        const bool steer1 = (v1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
        const bool steer2 = (v2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
        const bool steer3 = (v3 != nullptr) && (sv3 != 0.0f) && (req_s3 != 0.0f);
        const bool steer4 = (v4 != nullptr) && (sv4 != 0.0f) && (req_s4 != 0.0f);
        const bool steer5 = (v5 != nullptr) && (sv5 != 0.0f) && (req_s5 != 0.0f);
        const bool steer6 = (v6 != nullptr) && (sv6 != 0.0f) && (req_s6 != 0.0f);
        if (!steer1 && !steer2 && !steer3 && !steer4 && !steer5 && !steer6) return;

        float* hs = H + (size_t) row_id * D;
        float dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f, dot4 = 0.0f, dot5 = 0.0f, dot6 = 0.0f;

        if (mode == 0) {
            for (uint32_t d = lid; d < D; d += lsz) {
                const float x = hs[d];
                if (steer1) dot1 = sycl::fma(x, v1[d], dot1);
                if (steer2) dot2 = sycl::fma(x, v2[d], dot2);
                if (steer3) dot3 = sycl::fma(x, v3[d], dot3);
                if (steer4) dot4 = sycl::fma(x, v4[d], dot4);
                if (steer5) dot5 = sycl::fma(x, v5[d], dot5);
                if (steer6) dot6 = sycl::fma(x, v6[d], dot6);
            }
            auto sg = it.get_sub_group();
            const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
            const uint32_t lane = (uint32_t) sg.get_local_linear_id();
            const uint32_t nsg = lsz / 16u;
            if (steer1) {
                dot1 = sycl::reduce_over_group(sg, dot1, sycl::plus<float>());
                if (lane == 0u) smem[sg_id] = dot1;
            }
            if (steer2) {
                dot2 = sycl::reduce_over_group(sg, dot2, sycl::plus<float>());
                if (lane == 0u) smem[16u + sg_id] = dot2;
            }
            if (steer3) {
                dot3 = sycl::reduce_over_group(sg, dot3, sycl::plus<float>());
                if (lane == 0u) smem[32u + sg_id] = dot3;
            }
            if (steer4) {
                dot4 = sycl::reduce_over_group(sg, dot4, sycl::plus<float>());
                if (lane == 0u) smem[48u + sg_id] = dot4;
            }
            if (steer5) {
                dot5 = sycl::reduce_over_group(sg, dot5, sycl::plus<float>());
                if (lane == 0u) smem[64u + sg_id] = dot5;
            }
            if (steer6) {
                dot6 = sycl::reduce_over_group(sg, dot6, sycl::plus<float>());
                if (lane == 0u) smem[80u + sg_id] = dot6;
            }
            sycl::group_barrier(it.get_group());
            if (lid == 0u) {
                if (steer1) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[k];
                    smem[0u] = tot;
                }
                if (steer2) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[16u + k];
                    smem[16u] = tot;
                }
                if (steer3) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[32u + k];
                    smem[32u] = tot;
                }
                if (steer4) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[48u + k];
                    smem[48u] = tot;
                }
                if (steer5) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[64u + k];
                    smem[64u] = tot;
                }
                if (steer6) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[80u + k];
                    smem[80u] = tot;
                }
            }
            sycl::group_barrier(it.get_group());
            if (steer1) dot1 = smem[0u];
            if (steer2) dot2 = smem[16u];
            if (steer3) dot3 = smem[32u];
            if (steer4) dot4 = smem[48u];
            if (steer5) dot5 = smem[64u];
            if (steer6) dot6 = smem[80u];
        }

        const float c1 = steer1 ? (mode == 0 ? (-dot1 * sv1 * req_s1) : (sv1 * req_s1)) : 0.0f;
        const float c2 = steer2 ? (mode == 0 ? (-dot2 * sv2 * req_s2) : (sv2 * req_s2)) : 0.0f;
        const float c3 = steer3 ? (mode == 0 ? (-dot3 * sv3 * req_s3) : (sv3 * req_s3)) : 0.0f;
        const float c4 = steer4 ? (mode == 0 ? (-dot4 * sv4 * req_s4) : (sv4 * req_s4)) : 0.0f;
        const float c5 = steer5 ? (mode == 0 ? (-dot5 * sv5 * req_s5) : (sv5 * req_s5)) : 0.0f;
        const float c6 = steer6 ? (mode == 0 ? (-dot6 * sv6 * req_s6) : (sv6 * req_s6)) : 0.0f;

        for (uint32_t d = lid; d < D; d += lsz) {
            float delta = 0.0f;
            if (steer1) delta = sycl::fma(c1, v1[d], delta);
            if (steer2) delta = sycl::fma(c2, v2[d], delta);
            if (steer3) delta = sycl::fma(c3, v3[d], delta);
            if (steer4) delta = sycl::fma(c4, v4[d], delta);
            if (steer5) delta = sycl::fma(c5, v5[d], delta);
            if (steer6) delta = sycl::fma(c6, v6[d], delta);
            hs[d] += delta;
        }
    }
};

struct M5PerStreamCvecPtrKernel {
    float* H;                  // [total_rows, D]
    const float* v1;           // [D] or nullptr
    const float* v2;           // [D] or nullptr
    const float* v3;           // [D] or nullptr
    const float* v4;           // [D] or nullptr
    const float* v5;           // [D] or nullptr
    const float* v6;           // [D] or nullptr
    const float* d_req_scales; // [6]: {req_s1, req_s2, req_s3, req_s4, req_s5, req_s6}
    uint32_t total_rows;
    uint32_t D;
    int mode;                  // 0 = project, 1 = add
    float sv1, sv2, sv3, sv4, sv5, sv6;
    sycl::local_accessor<float, 1> smem;  // [96]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t row_id = (uint32_t) it.get_group(0);
        if (row_id >= total_rows) return;
        const float req_s1 = d_req_scales[0];
        const float req_s2 = d_req_scales[1];
        const float req_s3 = d_req_scales[2];
        const float req_s4 = d_req_scales[3];
        const float req_s5 = d_req_scales[4];
        const float req_s6 = d_req_scales[5];
        const bool steer1 = (v1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
        const bool steer2 = (v2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
        const bool steer3 = (v3 != nullptr) && (sv3 != 0.0f) && (req_s3 != 0.0f);
        const bool steer4 = (v4 != nullptr) && (sv4 != 0.0f) && (req_s4 != 0.0f);
        const bool steer5 = (v5 != nullptr) && (sv5 != 0.0f) && (req_s5 != 0.0f);
        const bool steer6 = (v6 != nullptr) && (sv6 != 0.0f) && (req_s6 != 0.0f);
        if (!steer1 && !steer2 && !steer3 && !steer4 && !steer5 && !steer6) return;

        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        float* hs = H + (size_t) row_id * D;
        float dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f, dot4 = 0.0f, dot5 = 0.0f, dot6 = 0.0f;

        if (mode == 0) {
            for (uint32_t d = lid; d < D; d += lsz) {
                const float x = hs[d];
                if (steer1) dot1 = sycl::fma(x, v1[d], dot1);
                if (steer2) dot2 = sycl::fma(x, v2[d], dot2);
                if (steer3) dot3 = sycl::fma(x, v3[d], dot3);
                if (steer4) dot4 = sycl::fma(x, v4[d], dot4);
                if (steer5) dot5 = sycl::fma(x, v5[d], dot5);
                if (steer6) dot6 = sycl::fma(x, v6[d], dot6);
            }
            auto sg = it.get_sub_group();
            const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
            const uint32_t lane = (uint32_t) sg.get_local_linear_id();
            const uint32_t nsg = lsz / 16u;
            if (steer1) {
                dot1 = sycl::reduce_over_group(sg, dot1, sycl::plus<float>());
                if (lane == 0u) smem[sg_id] = dot1;
            }
            if (steer2) {
                dot2 = sycl::reduce_over_group(sg, dot2, sycl::plus<float>());
                if (lane == 0u) smem[16u + sg_id] = dot2;
            }
            if (steer3) {
                dot3 = sycl::reduce_over_group(sg, dot3, sycl::plus<float>());
                if (lane == 0u) smem[32u + sg_id] = dot3;
            }
            if (steer4) {
                dot4 = sycl::reduce_over_group(sg, dot4, sycl::plus<float>());
                if (lane == 0u) smem[48u + sg_id] = dot4;
            }
            if (steer5) {
                dot5 = sycl::reduce_over_group(sg, dot5, sycl::plus<float>());
                if (lane == 0u) smem[64u + sg_id] = dot5;
            }
            if (steer6) {
                dot6 = sycl::reduce_over_group(sg, dot6, sycl::plus<float>());
                if (lane == 0u) smem[80u + sg_id] = dot6;
            }
            sycl::group_barrier(it.get_group());
            if (lid == 0u) {
                if (steer1) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[k];
                    smem[0u] = tot;
                }
                if (steer2) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[16u + k];
                    smem[16u] = tot;
                }
                if (steer3) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[32u + k];
                    smem[32u] = tot;
                }
                if (steer4) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[48u + k];
                    smem[48u] = tot;
                }
                if (steer5) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[64u + k];
                    smem[64u] = tot;
                }
                if (steer6) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[80u + k];
                    smem[80u] = tot;
                }
            }
            sycl::group_barrier(it.get_group());
            if (steer1) dot1 = smem[0u];
            if (steer2) dot2 = smem[16u];
            if (steer3) dot3 = smem[32u];
            if (steer4) dot4 = smem[48u];
            if (steer5) dot5 = smem[64u];
            if (steer6) dot6 = smem[80u];
        }

        const float c1 = steer1 ? (mode == 0 ? (-dot1 * sv1 * req_s1) : (sv1 * req_s1)) : 0.0f;
        const float c2 = steer2 ? (mode == 0 ? (-dot2 * sv2 * req_s2) : (sv2 * req_s2)) : 0.0f;
        const float c3 = steer3 ? (mode == 0 ? (-dot3 * sv3 * req_s3) : (sv3 * req_s3)) : 0.0f;
        const float c4 = steer4 ? (mode == 0 ? (-dot4 * sv4 * req_s4) : (sv4 * req_s4)) : 0.0f;
        const float c5 = steer5 ? (mode == 0 ? (-dot5 * sv5 * req_s5) : (sv5 * req_s5)) : 0.0f;
        const float c6 = steer6 ? (mode == 0 ? (-dot6 * sv6 * req_s6) : (sv6 * req_s6)) : 0.0f;

        for (uint32_t d = lid; d < D; d += lsz) {
            float delta = 0.0f;
            if (steer1) delta = sycl::fma(c1, v1[d], delta);
            if (steer2) delta = sycl::fma(c2, v2[d], delta);
            if (steer3) delta = sycl::fma(c3, v3[d], delta);
            if (steer4) delta = sycl::fma(c4, v4[d], delta);
            if (steer5) delta = sycl::fma(c5, v5[d], delta);
            if (steer6) delta = sycl::fma(c6, v6[d], delta);
            hs[d] += delta;
        }
    }
};

}  // namespace detail_m5_cvec

inline void launch_m5_cvec_apply(sycl::queue& q, float* d_H, uint32_t layer, uint32_t tc,
                                 uint32_t n_stream, uint32_t D, const M5CvecDeviceState& st,
                                 float req_s1, float req_s2, float req_s3 = 1.0f, float req_s4 = 1.0f,
                                 float req_s5 = 1.0f, float req_s6 = 1.0f) {
    if (!st.loaded || tc == 0u || layer >= st.n_layers) return;
    const float sv1 = (st.d_dir1 != nullptr && layer < st.h_s1.size()) ? st.h_s1[layer] : 0.0f;
    const float sv2 = (st.d_dir2 != nullptr && layer < st.h_s2.size()) ? st.h_s2[layer] : 0.0f;
    const float sv3 = (st.d_dir3 != nullptr && layer < st.h_s3.size()) ? st.h_s3[layer] : 0.0f;
    const float sv4 = (st.d_dir4 != nullptr && layer < st.h_s4.size()) ? st.h_s4[layer] : 0.0f;
    const float sv5 = (st.d_dir5 != nullptr && layer < st.h_s5.size()) ? st.h_s5[layer] : 0.0f;
    const float sv6 = (st.d_dir6 != nullptr && layer < st.h_s6.size()) ? st.h_s6[layer] : 0.0f;
    const bool steer1 = (st.d_dir1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
    const bool steer2 = (st.d_dir2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
    const bool steer3 = (st.d_dir3 != nullptr) && (sv3 != 0.0f) && (req_s3 != 0.0f);
    const bool steer4 = (st.d_dir4 != nullptr) && (sv4 != 0.0f) && (req_s4 != 0.0f);
    const bool steer5 = (st.d_dir5 != nullptr) && (sv5 != 0.0f) && (req_s5 != 0.0f);
    const bool steer6 = (st.d_dir6 != nullptr) && (sv6 != 0.0f) && (req_s6 != 0.0f);
    if (!steer1 && !steer2 && !steer3 && !steer4 && !steer5 && !steer6) return;

    const float* v1 = steer1 ? (st.d_dir1 + (size_t) layer * D) : nullptr;
    const float* v2 = steer2 ? (st.d_dir2 + (size_t) layer * D) : nullptr;
    const float* v3 = steer3 ? (st.d_dir3 + (size_t) layer * D) : nullptr;
    const float* v4 = steer4 ? (st.d_dir4 + (size_t) layer * D) : nullptr;
    const float* v5 = steer5 ? (st.d_dir5 + (size_t) layer * D) : nullptr;
    const float* v6 = steer6 ? (st.d_dir6 + (size_t) layer * D) : nullptr;
    const uint32_t total_rows = tc * n_stream;
    constexpr size_t kWg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(96u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) total_rows * kWg, kWg),
                       detail_m5_cvec::M5PerStreamCvecKernel{
                           d_H, v1, v2, v3, v4, v5, v6, total_rows, D, st.mode,
                           sv1, req_s1, sv2, req_s2, sv3, req_s3, sv4, req_s4, sv5, req_s5, sv6, req_s6, smem});
    });
}

inline void launch_m5_cvec_apply_ptr(sycl::queue& q, float* d_H, uint32_t layer, uint32_t tc,
                                     uint32_t n_stream, uint32_t D, const M5CvecDeviceState& st,
                                     const float* d_req_scales) {
    if (!st.loaded || tc == 0u || layer >= st.n_layers) return;
    const float sv1 = (st.d_dir1 != nullptr && layer < st.h_s1.size()) ? st.h_s1[layer] : 0.0f;
    const float sv2 = (st.d_dir2 != nullptr && layer < st.h_s2.size()) ? st.h_s2[layer] : 0.0f;
    const float sv3 = (st.d_dir3 != nullptr && layer < st.h_s3.size()) ? st.h_s3[layer] : 0.0f;
    const float sv4 = (st.d_dir4 != nullptr && layer < st.h_s4.size()) ? st.h_s4[layer] : 0.0f;
    const float sv5 = (st.d_dir5 != nullptr && layer < st.h_s5.size()) ? st.h_s5[layer] : 0.0f;
    const float sv6 = (st.d_dir6 != nullptr && layer < st.h_s6.size()) ? st.h_s6[layer] : 0.0f;
    if (sv1 == 0.0f && sv2 == 0.0f && sv3 == 0.0f && sv4 == 0.0f && sv5 == 0.0f && sv6 == 0.0f) return;
    const float* v1 = (sv1 != 0.0f) ? (st.d_dir1 + (size_t) layer * D) : nullptr;
    const float* v2 = (sv2 != 0.0f) ? (st.d_dir2 + (size_t) layer * D) : nullptr;
    const float* v3 = (sv3 != 0.0f) ? (st.d_dir3 + (size_t) layer * D) : nullptr;
    const float* v4 = (sv4 != 0.0f) ? (st.d_dir4 + (size_t) layer * D) : nullptr;
    const float* v5 = (sv5 != 0.0f) ? (st.d_dir5 + (size_t) layer * D) : nullptr;
    const float* v6 = (sv6 != 0.0f) ? (st.d_dir6 + (size_t) layer * D) : nullptr;
    const uint32_t total_rows = tc * n_stream;
    constexpr size_t kWg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(96u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) total_rows * kWg, kWg),
                       detail_m5_cvec::M5PerStreamCvecPtrKernel{
                           d_H, v1, v2, v3, v4, v5, v6, d_req_scales, total_rows, D, st.mode,
                           sv1, sv2, sv3, sv4, sv5, sv6, smem});
    });
}

/// Single-stream [tc, D] branch-write projection/addition before `hc_write` (reuses M5PerStreamCvecKernel, 0 new SPIR-V).
inline void launch_m5_cvec_apply_branch(sycl::queue& q, float* d_y, uint32_t layer, uint32_t tc,
                                        uint32_t D, const M5CvecDeviceState& st, bool is_ffn,
                                        float req_s1, float req_s2, float req_s3 = 1.0f, float req_s4 = 1.0f,
                                        float req_s5 = 1.0f, float req_s6 = 1.0f) {
    if (!st.loaded || tc == 0u || layer >= st.n_layers ||
        st.apply_target != archi_own::m5_cvec::kCvecTargetBranchWrites) {
        return;
    }
    const auto& s1v = is_ffn ? st.h_s_ffn1 : st.h_s_mixer1;
    const auto& s2v = is_ffn ? st.h_s_ffn2 : st.h_s_mixer2;
    const auto& s3v = is_ffn ? st.h_s_ffn3 : st.h_s_mixer3;
    const auto& s4v = is_ffn ? st.h_s_ffn4 : st.h_s_mixer4;
    const auto& s5v = is_ffn ? st.h_s_ffn5 : st.h_s_mixer5;
    const auto& s6v = is_ffn ? st.h_s_ffn6 : st.h_s_mixer6;
    const float sv1 = (st.d_dir1 != nullptr && layer < s1v.size()) ? s1v[layer] : 0.0f;
    const float sv2 = (st.d_dir2 != nullptr && layer < s2v.size()) ? s2v[layer] : 0.0f;
    const float sv3 = (st.d_dir3 != nullptr && layer < s3v.size()) ? s3v[layer] : 0.0f;
    const float sv4 = (st.d_dir4 != nullptr && layer < s4v.size()) ? s4v[layer] : 0.0f;
    const float sv5 = (st.d_dir5 != nullptr && layer < s5v.size()) ? s5v[layer] : 0.0f;
    const float sv6 = (st.d_dir6 != nullptr && layer < s6v.size()) ? s6v[layer] : 0.0f;
    const bool steer1 = (st.d_dir1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
    const bool steer2 = (st.d_dir2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
    const bool steer3 = (st.d_dir3 != nullptr) && (sv3 != 0.0f) && (req_s3 != 0.0f);
    const bool steer4 = (st.d_dir4 != nullptr) && (sv4 != 0.0f) && (req_s4 != 0.0f);
    const bool steer5 = (st.d_dir5 != nullptr) && (sv5 != 0.0f) && (req_s5 != 0.0f);
    const bool steer6 = (st.d_dir6 != nullptr) && (sv6 != 0.0f) && (req_s6 != 0.0f);
    if (!steer1 && !steer2 && !steer3 && !steer4 && !steer5 && !steer6) return;

    const float* v1 = steer1 ? (st.d_dir1 + (size_t) layer * D) : nullptr;
    const float* v2 = steer2 ? (st.d_dir2 + (size_t) layer * D) : nullptr;
    const float* v3 = steer3 ? (st.d_dir3 + (size_t) layer * D) : nullptr;
    const float* v4 = steer4 ? (st.d_dir4 + (size_t) layer * D) : nullptr;
    const float* v5 = steer5 ? (st.d_dir5 + (size_t) layer * D) : nullptr;
    const float* v6 = steer6 ? (st.d_dir6 + (size_t) layer * D) : nullptr;
    constexpr size_t kWg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(96u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) tc * kWg, kWg),
                       detail_m5_cvec::M5PerStreamCvecKernel{
                           d_y, v1, v2, v3, v4, v5, v6, tc, D, st.mode,
                           sv1, req_s1, sv2, req_s2, sv3, req_s3, sv4, req_s4, sv5, req_s5, sv6, req_s6, smem});
    });
}

/// Graph-safe single-stream [tc, D] branch-write projection/addition reading request scales from `d_req_scales[6]`.
inline void launch_m5_cvec_apply_branch_ptr(sycl::queue& q, float* d_y, uint32_t layer, uint32_t tc,
                                            uint32_t D, const M5CvecDeviceState& st, bool is_ffn,
                                            const float* d_req_scales) {
    if (!st.loaded || tc == 0u || layer >= st.n_layers ||
        st.apply_target != archi_own::m5_cvec::kCvecTargetBranchWrites) {
        return;
    }
    const auto& s1v = is_ffn ? st.h_s_ffn1 : st.h_s_mixer1;
    const auto& s2v = is_ffn ? st.h_s_ffn2 : st.h_s_mixer2;
    const auto& s3v = is_ffn ? st.h_s_ffn3 : st.h_s_mixer3;
    const auto& s4v = is_ffn ? st.h_s_ffn4 : st.h_s_mixer4;
    const auto& s5v = is_ffn ? st.h_s_ffn5 : st.h_s_mixer5;
    const auto& s6v = is_ffn ? st.h_s_ffn6 : st.h_s_mixer6;
    const float sv1 = (st.d_dir1 != nullptr && layer < s1v.size()) ? s1v[layer] : 0.0f;
    const float sv2 = (st.d_dir2 != nullptr && layer < s2v.size()) ? s2v[layer] : 0.0f;
    const float sv3 = (st.d_dir3 != nullptr && layer < s3v.size()) ? s3v[layer] : 0.0f;
    const float sv4 = (st.d_dir4 != nullptr && layer < s4v.size()) ? s4v[layer] : 0.0f;
    const float sv5 = (st.d_dir5 != nullptr && layer < s5v.size()) ? s5v[layer] : 0.0f;
    const float sv6 = (st.d_dir6 != nullptr && layer < s6v.size()) ? s6v[layer] : 0.0f;
    if (sv1 == 0.0f && sv2 == 0.0f && sv3 == 0.0f && sv4 == 0.0f && sv5 == 0.0f && sv6 == 0.0f) return;
    const float* v1 = (sv1 != 0.0f) ? (st.d_dir1 + (size_t) layer * D) : nullptr;
    const float* v2 = (sv2 != 0.0f) ? (st.d_dir2 + (size_t) layer * D) : nullptr;
    const float* v3 = (sv3 != 0.0f) ? (st.d_dir3 + (size_t) layer * D) : nullptr;
    const float* v4 = (sv4 != 0.0f) ? (st.d_dir4 + (size_t) layer * D) : nullptr;
    const float* v5 = (sv5 != 0.0f) ? (st.d_dir5 + (size_t) layer * D) : nullptr;
    const float* v6 = (sv6 != 0.0f) ? (st.d_dir6 + (size_t) layer * D) : nullptr;
    constexpr size_t kWg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(96u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) tc * kWg, kWg),
                       detail_m5_cvec::M5PerStreamCvecPtrKernel{
                           d_y, v1, v2, v3, v4, v5, v6, d_req_scales, tc, D, st.mode,
                           sv1, sv2, sv3, sv4, sv5, sv6, smem});
    });
}

}  // namespace archi_own::m5_sycl
