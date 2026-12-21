// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/kernels/mg_cvec_kernels.hpp - Zero-Regraph Single-Pass Fused Xe2 SYCL
// Dual-Mode ControlVector kernel for ArcHitecture-MG (6656d, Rank-1..6).
//
// Sandwich Post-Norm injection contract (strictly post-RMSNorm, zero attenuation):
//   * CVec OFF (ctrl->mode == 0): immediate fast path executes exact MG-1 Post-RMSNorm +
//     Residual Add (0-ULP identical, zero additional kernel launches).
//   * ProjectOrth (mode == 2, Creative refusal relaxation, L08..46, Rank-1..6):
//       - apply_target == BranchWrites (1): computes Post-RMSNorm(branch, eps=1e-8) -> bw,
//         projects out Rank-1..6 orthonormal directions from bw in a single pass, then h += bw'.
//       - apply_target == BlockEnd (0): applies Rank-1..6 orthonormal projection on layer-end
//         residual h_l after Post-FFW RMSNorm + Residual Add (matches alesha-pro direction.1..51).
//   * AdditiveRms (mode == 1, StrictGuard over-refusal, L20..42):
//       - Operates strictly on layer-end residual stream h_l AFTER Post-FFW RMSNorm + Residual Add:
//         h_l <- h_l + sum_r (alpha_{l,r} * req_s_r * clamp(rms(h_l)/sigma_{l,ref}, 0.25, 4.0)) * u_{l,r}.
//   * Zero-Regraph dynamic control: SYCL Command Graph binds the constant device pointer `d_ctrl_`;
//     switching profiles/modes/scales/layer-ranges updates only `d_ctrl_` via memcpy (0 re-captures).
//
// Strict invariants:
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0).
//   * Local `#pragma clang fp reciprocal(off)` only where strict IEEE division is required.
//   * In-order SYCL queue only (`h.depends_on` never used).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>

#include "architec_mg/mg_config.hpp"
#include "architec_mg/mg_cvec_io.hpp"

namespace archi_mg::kernels {

/// Device-resident control block bound once into the SYCL Decode Command Graph.
/// Updating this block via q.memcpy() dynamically changes mode/scale/layers with ZERO graph re-recording.
struct MgCvecStepCtrl {
    uint32_t mode = 0u;          // 0=Off, 1=AdditiveRms, 2=ProjectOrth
    uint32_t apply_target = 0u;  // 0=BlockEnd, 1=BranchWrites
    uint32_t first_layer = 0u;
    uint32_t last_layer = 0u;
    uint32_t rank = 0u;          // 0..6
    uint32_t tap_enabled = 0u;   // 1 => write layer-end residual [n_layers, D] into d_tap_out
    uint32_t tap_with_cvec = 0u; // 0 => Pass-1 pre-steering tap, 1 => Pass-2 post-steering tap
    uint32_t pad0 = 0u;

    float req_scales[cvec::kMaxRank] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float* dir_ptrs[cvec::kMaxRank] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    float* d_tap_out = nullptr;  // [n_layers * D] device buffer when tap_enabled == 1

    float sigma_ref[cvec::kMaxLayers] = {};
    float s_attn[cvec::kMaxRank][cvec::kMaxLayers] = {};
    float s_ffn[cvec::kMaxRank][cvec::kMaxLayers] = {};
    float s_block[cvec::kMaxRank][cvec::kMaxLayers] = {};
};

class MgCvecDeviceState {
public:
    MgCvecDeviceState() = default;

    bool init(sycl::queue& q, uint32_t n_layers, uint32_t hidden_size, std::string& err) {
        release(q);
        if (n_layers == 0u || n_layers > cvec::kMaxLayers || hidden_size == 0u) {
            err = "MgCvecDeviceState: invalid dimensions";
            return false;
        }
        n_layers_ = n_layers;
        hidden_size_ = hidden_size;
        try {
            d_ctrl_ = sycl::malloc_device<MgCvecStepCtrl>(1u, q);
            if (!d_ctrl_) { err = "MgCvecDeviceState: malloc d_ctrl_ failed"; return false; }
            h_ctrl_ = MgCvecStepCtrl{};
            q.memcpy(d_ctrl_, &h_ctrl_, sizeof(MgCvecStepCtrl)).wait();
            return true;
        } catch (const std::exception& ex) {
            err = std::string("MgCvecDeviceState init exception: ") + ex.what();
            release(q);
            return false;
        }
    }

    bool upload_directions(sycl::queue& q, const cvec::MgCvecHostData& host, std::string& err) {
        if (!d_ctrl_) {
            if (!init(q, host.n_layers, host.hidden_size, err)) return false;
        }
        if (!host.loaded) {
            clear_active_control(q);
            return true;
        }
        if (host.n_layers != n_layers_ || host.hidden_size != hidden_size_) {
            err = "MgCvecDeviceState: host data geometry mismatch";
            return false;
        }

        // Free old direction buffers while keeping d_ctrl_ address constant (Zero-Regraph invariant!)
        for (uint32_t r = 0u; r < cvec::kMaxRank; ++r) {
            if (d_dirs_[r]) {
                sycl::free(d_dirs_[r], q);
                d_dirs_[r] = nullptr;
            }
            h_ctrl_.dir_ptrs[r] = nullptr;
        }

        const size_t n_elems = static_cast<size_t>(n_layers_) * static_cast<size_t>(hidden_size_);
        const uint32_t use_rank = (std::min)(host.rank, cvec::kMaxRank);
        try {
            for (uint32_t r = 0u; r < use_rank; ++r) {
                if (host.dirs[r].size() != n_elems) continue;
                d_dirs_[r] = sycl::malloc_device<float>(n_elems, q);
                if (!d_dirs_[r]) {
                    err = "MgCvecDeviceState: VRAM OOM allocating dir" + std::to_string(r + 1u);
                    return false;
                }
                q.memcpy(d_dirs_[r], host.dirs[r].data(), n_elems * sizeof(float));
                h_ctrl_.dir_ptrs[r] = d_dirs_[r];
            }
            q.wait();
        } catch (const std::exception& ex) {
            err = std::string("MgCvecDeviceState upload exception: ") + ex.what();
            return false;
        }

        h_ctrl_.mode = static_cast<uint32_t>(host.mode);
        h_ctrl_.apply_target = static_cast<uint32_t>(host.apply_target);
        h_ctrl_.first_layer = host.first_layer;
        h_ctrl_.last_layer = host.last_layer;
        h_ctrl_.rank = use_rank;
        loaded_rank_ = use_rank;
        for (uint32_t r = 0u; r < cvec::kMaxRank; ++r) {
            h_ctrl_.req_scales[r] = (r < use_rank) ? host.recommended_scale : 0.0f;
            for (uint32_t l = 0u; l < cvec::kMaxLayers; ++l) {
                h_ctrl_.s_attn[r][l]  = (r < use_rank && l < host.s_attn[r].size())  ? host.s_attn[r][l]  : 0.0f;
                h_ctrl_.s_ffn[r][l]   = (r < use_rank && l < host.s_ffn[r].size())   ? host.s_ffn[r][l]   : 0.0f;
                h_ctrl_.s_block[r][l] = (r < use_rank && l < host.s_block[r].size()) ? host.s_block[r][l] : 0.0f;
            }
        }
        for (uint32_t l = 0u; l < cvec::kMaxLayers; ++l) {
            h_ctrl_.sigma_ref[l] = (l < host.sigma_ref.size()) ? host.sigma_ref[l] : 0.0f;
        }
        loaded_ = true;
        summary_ = host.summary();
        return sync_ctrl(q);
    }

    /// Dynamically switch mode/scale/layers/target/max_rank WITHOUT re-recording the SYCL Decode Command Graph.
    bool set_dynamic_control(sycl::queue& q, MgCvecMode mode, float scale,
                             uint32_t first_layer, uint32_t last_layer,
                             cvec::MgCvecApplyTarget target, uint32_t max_rank = cvec::kMaxRank) {
        if (!d_ctrl_) return false;
        h_ctrl_.mode = loaded_ ? static_cast<uint32_t>(mode) : 0u;
        h_ctrl_.apply_target = (mode == MgCvecMode::AdditiveRms)
                                   ? static_cast<uint32_t>(cvec::MgCvecApplyTarget::BlockEnd)
                                   : static_cast<uint32_t>(target);
        h_ctrl_.first_layer = (std::min)(first_layer, n_layers_ > 0u ? n_layers_ - 1u : 0u);
        h_ctrl_.last_layer = (std::min)(last_layer, n_layers_ > 0u ? n_layers_ - 1u : 0u);
        const uint32_t eff_rank = (std::min)(loaded_rank_, (std::min)(max_rank, cvec::kMaxRank));
        h_ctrl_.rank = eff_rank;
        for (uint32_t r = 0u; r < cvec::kMaxRank; ++r) {
            h_ctrl_.req_scales[r] = (r < eff_rank && mode != MgCvecMode::Off) ? scale : 0.0f;
        }
        return sync_ctrl(q);
    }

    bool set_tap_sink(sycl::queue& q, float* d_tap_out, bool enabled, bool tap_with_cvec) {
        if (!d_ctrl_) return false;
        h_ctrl_.d_tap_out = enabled ? d_tap_out : nullptr;
        h_ctrl_.tap_enabled = (enabled && d_tap_out != nullptr) ? 1u : 0u;
        h_ctrl_.tap_with_cvec = tap_with_cvec ? 1u : 0u;
        return sync_ctrl(q);
    }

    void clear_active_control(sycl::queue& q) {
        if (!d_ctrl_) return;
        h_ctrl_.mode = 0u;
        for (uint32_t r = 0u; r < cvec::kMaxRank; ++r) h_ctrl_.req_scales[r] = 0.0f;
        sync_ctrl(q);
    }

    void release(sycl::queue& q) noexcept {
        for (uint32_t r = 0u; r < cvec::kMaxRank; ++r) {
            if (d_dirs_[r]) {
                try { sycl::free(d_dirs_[r], q); } catch (...) {}
                d_dirs_[r] = nullptr;
            }
        }
        if (d_ctrl_) {
            try { sycl::free(d_ctrl_, q); } catch (...) {}
            d_ctrl_ = nullptr;
        }
        h_ctrl_ = MgCvecStepCtrl{};
        loaded_ = false;
        summary_ = "off";
    }

    const MgCvecStepCtrl* device_ctrl() const noexcept { return d_ctrl_; }
    const MgCvecStepCtrl& host_ctrl() const noexcept { return h_ctrl_; }
    bool is_loaded() const noexcept { return loaded_; }
    const std::string& summary() const noexcept { return summary_; }

private:
    bool sync_ctrl(sycl::queue& q) {
        try {
            q.memcpy(d_ctrl_, &h_ctrl_, sizeof(MgCvecStepCtrl)).wait();
            return true;
        } catch (...) {
            return false;
        }
    }

    uint32_t n_layers_ = 0u;
    uint32_t hidden_size_ = 0u;
    uint32_t loaded_rank_ = 0u;
    bool loaded_ = false;
    std::string summary_ = "off";
    std::array<float*, cvec::kMaxRank> d_dirs_{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    MgCvecStepCtrl* d_ctrl_ = nullptr;
    MgCvecStepCtrl h_ctrl_{};
};

namespace detail_mg_cvec_k {

/// Single-pass fused Sandwich Post-RMSNorm (eps=1e-8) + Dual-Mode CVec + Residual Add + Optional Tap Sink.
/// Work-group: 256 work-items = 16 subgroups of 16, 1 work-group per token row t in [0, T).
struct MgPostRmsNormCvecResidualAddKernel {
    const float* branch;
    const float* w_post;
    float* residual;
    const MgCvecStepCtrl* ctrl;
    uint32_t T;
    uint32_t D;
    uint32_t layer_idx;
    uint32_t is_ffn;
    float post_eps;
    sycl::local_accessor<float, 1> smem; // [112]: 16 for RMS + 6*16 for Rank-1..6 dot reductions

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t t = static_cast<uint32_t>(it.get_group(0));
        if (t >= T) return;
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        const uint32_t lsz = static_cast<uint32_t>(it.get_local_range(0)); // 256
        auto sg = it.get_sub_group();
        const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t nsg = lsz / 16u;

        const float* bt = branch + static_cast<size_t>(t) * D;
        float* rt = residual + static_cast<size_t>(t) * D;

        // 1. Sandwich Post-RMSNorm inverse RMS (float4 vectorized when D % 4 == 0)
        float sq = 0.0f;
        if ((D & 3u) == 0u) {
            const uint32_t d4 = D >> 2;
            const auto* bt4 = reinterpret_cast<const sycl::float4*>(bt);
            for (uint32_t i = lid; i < d4; i += lsz) {
                const sycl::float4 v = bt4[i];
                sq = sycl::fma(v.x(), v.x(), sq);
                sq = sycl::fma(v.y(), v.y(), sq);
                sq = sycl::fma(v.z(), v.z(), sq);
                sq = sycl::fma(v.w(), v.w(), sq);
            }
        } else {
            for (uint32_t d = lid; d < D; d += lsz) {
                const float v = bt[d];
                sq = sycl::fma(v, v, sq);
            }
        }
        sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
        if (lane == 0u) smem[sg_id] = sq;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t k = 0u; k < nsg; ++k) tot += smem[k];
            smem[0u] = 1.0f / sycl::sqrt(tot / static_cast<float>(D) + post_eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0u];

        const uint32_t mode = (ctrl != nullptr) ? ctrl->mode : 0u;
        const uint32_t tap_on = (ctrl != nullptr && is_ffn != 0u && ctrl->tap_enabled != 0u &&
                                 ctrl->d_tap_out != nullptr && t + 1u == T) ? 1u : 0u;
        const uint32_t tap_with_cvec = (ctrl != nullptr) ? ctrl->tap_with_cvec : 0u;

        // Fast bypass when CVec is OFF (or layer outside [first_layer, last_layer]): 0-ULP identical to MG-1!
        const bool in_range = (ctrl != nullptr && mode != 0u && ctrl->rank > 0u &&
                               layer_idx >= ctrl->first_layer && layer_idx <= ctrl->last_layer &&
                               layer_idx < cvec::kMaxLayers);
        if (!in_range) {
            if ((D & 3u) == 0u) {
                const uint32_t d4 = D >> 2;
                const auto* bt4 = reinterpret_cast<const sycl::float4*>(bt);
                const auto* wp4 = reinterpret_cast<const sycl::float4*>(w_post);
                auto* rt4 = reinterpret_cast<sycl::float4*>(rt);
                for (uint32_t i = lid; i < d4; i += lsz) {
                    const sycl::float4 bv = bt4[i];
                    const sycl::float4 wv = wp4[i];
                    const sycl::float4 rv = rt4[i];
                    rt4[i] = sycl::float4(sycl::fma(bv.x() * inv, wv.x(), rv.x()),
                                          sycl::fma(bv.y() * inv, wv.y(), rv.y()),
                                          sycl::fma(bv.z() * inv, wv.z(), rv.z()),
                                          sycl::fma(bv.w() * inv, wv.w(), rv.w()));
                }
            } else {
                for (uint32_t d = lid; d < D; d += lsz) {
                    rt[d] = sycl::fma(bt[d] * inv, w_post[d], rt[d]);
                }
            }
            if (tap_on != 0u) {
                float* tap_dst = ctrl->d_tap_out + static_cast<size_t>(layer_idx) * D;
                for (uint32_t d = lid; d < D; d += lsz) tap_dst[d] = rt[d];
            }
            return;
        }

        const uint32_t rank = (ctrl->rank <= cvec::kMaxRank) ? ctrl->rank : cvec::kMaxRank;
        const uint32_t target = ctrl->apply_target;
        const size_t dir_off = static_cast<size_t>(layer_idx) * D;

        // 2. Branch-Write ProjectOrth (mode == 2 && target == 1): applied strictly AFTER Post-RMSNorm, BEFORE residual add
        if (mode == 2u && target == 1u) {
            float eff[cvec::kMaxRank];
            const float* vp[cvec::kMaxRank];
            uint32_t active_n = 0u;
            for (uint32_t r = 0u; r < rank; ++r) {
                const float s_lay = (is_ffn != 0u) ? ctrl->s_ffn[r][layer_idx] : ctrl->s_attn[r][layer_idx];
                const float e = (ctrl->dir_ptrs[r] != nullptr) ? (s_lay * ctrl->req_scales[r]) : 0.0f;
                if (e != 0.0f) {
                    eff[active_n] = e;
                    vp[active_n] = ctrl->dir_ptrs[r] + dir_off;
                    ++active_n;
                }
            }
            if (active_n > 0u) {
                float dots[cvec::kMaxRank] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if ((D & 3u) == 0u) {
                    const uint32_t D4 = D >> 2;
                    const auto* bt4 = reinterpret_cast<const sycl::float4*>(bt);
                    const auto* wp4 = reinterpret_cast<const sycl::float4*>(w_post);
                    for (uint32_t d4 = lid; d4 < D4; d4 += lsz) {
                        const sycl::float4 bw4 = (bt4[d4] * inv) * wp4[d4];
                        for (uint32_t r = 0u; r < active_n; ++r) {
                            const sycl::float4 u4 = reinterpret_cast<const sycl::float4*>(vp[r])[d4];
                            dots[r] = sycl::fma(bw4.x(), u4.x(), sycl::fma(bw4.y(), u4.y(),
                                      sycl::fma(bw4.z(), u4.z(), sycl::fma(bw4.w(), u4.w(), dots[r]))));
                        }
                    }
                } else {
                    for (uint32_t d = lid; d < D; d += lsz) {
                        const float bw = (bt[d] * inv) * w_post[d];
                        for (uint32_t r = 0u; r < active_n; ++r) {
                            dots[r] = sycl::fma(bw, vp[r][d], dots[r]);
                        }
                    }
                }
                for (uint32_t r = 0u; r < active_n; ++r) {
                    float v = dots[r];
                    v += sycl::permute_group_by_xor(sg, v, 8);
                    v += sycl::permute_group_by_xor(sg, v, 4);
                    v += sycl::permute_group_by_xor(sg, v, 2);
                    v += sycl::permute_group_by_xor(sg, v, 1);
                    if (lane == 0u) smem[16u + r * 16u + sg_id] = v;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (lid == 0u) {
                    for (uint32_t r = 0u; r < active_n; ++r) {
                        float tot = 0.0f;
                        for (uint32_t k = 0u; k < nsg; ++k) tot += smem[16u + r * 16u + k];
                        smem[16u + r * 16u] = -tot * eff[r];
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                float coeff[cvec::kMaxRank];
                for (uint32_t r = 0u; r < active_n; ++r) coeff[r] = smem[16u + r * 16u];
                if ((D & 3u) == 0u) {
                    const uint32_t D4 = D >> 2;
                    const auto* bt4 = reinterpret_cast<const sycl::float4*>(bt);
                    const auto* wp4 = reinterpret_cast<const sycl::float4*>(w_post);
                    auto* rt4 = reinterpret_cast<sycl::float4*>(rt);
                    for (uint32_t d4 = lid; d4 < D4; d4 += lsz) {
                        sycl::float4 bw4 = (bt4[d4] * inv) * wp4[d4];
                        for (uint32_t r = 0u; r < active_n; ++r) {
                            const sycl::float4 u4 = reinterpret_cast<const sycl::float4*>(vp[r])[d4];
                            bw4 += u4 * coeff[r];
                        }
                        rt4[d4] += bw4;
                    }
                } else {
                    for (uint32_t d = lid; d < D; d += lsz) {
                        float bw = (bt[d] * inv) * w_post[d];
                        for (uint32_t r = 0u; r < active_n; ++r) {
                            bw = sycl::fma(coeff[r], vp[r][d], bw);
                        }
                        rt[d] += bw;
                    }
                }
            } else {
                for (uint32_t d = lid; d < D; d += lsz) {
                    rt[d] = sycl::fma(bt[d] * inv, w_post[d], rt[d]);
                }
            }
            if (tap_on != 0u) {
                float* tap_dst = ctrl->d_tap_out + static_cast<size_t>(layer_idx) * D;
                for (uint32_t d = lid; d < D; d += lsz) tap_dst[d] = rt[d];
            }
            return;
        }

        // 3. Normal Post-RMSNorm + Residual Add (completing the layer residual stream h_l)
        for (uint32_t d = lid; d < D; d += lsz) {
            rt[d] = sycl::fma(bt[d] * inv, w_post[d], rt[d]);
        }

        if (is_ffn == 0u) return;

        // Pass-1 pre-steering tap (before layer-end steering)
        if (tap_on != 0u && tap_with_cvec == 0u) {
            float* tap_dst = ctrl->d_tap_out + static_cast<size_t>(layer_idx) * D;
            for (uint32_t d = lid; d < D; d += lsz) tap_dst[d] = rt[d];
        }

        // 4. Layer-End Steering on post-FFW residual stream h_l
        float eff[cvec::kMaxRank];
        const float* vp[cvec::kMaxRank];
        bool any_blk = false;
        for (uint32_t r = 0u; r < cvec::kMaxRank; ++r) {
            const float e = (r < rank && ctrl->dir_ptrs[r] != nullptr)
                                ? (ctrl->s_block[r][layer_idx] * ctrl->req_scales[r])
                                : 0.0f;
            eff[r] = e;
            vp[r] = (e != 0.0f) ? (ctrl->dir_ptrs[r] + dir_off) : nullptr;
            if (e != 0.0f) any_blk = true;
        }

        if (any_blk) {
            if (mode == 1u) {
                // AdditiveRms (StrictGuard over-refusal, L20..42):
                // h_l <- h_l + sum_r (eff_r * clamp(rms(h_l) / sigma_ref[l], 0.25, 4.0)) * u_{l,r}
                float hsq = 0.0f;
                for (uint32_t d = lid; d < D; d += lsz) {
                    const float x = rt[d];
                    hsq = sycl::fma(x, x, hsq);
                }
                hsq = sycl::reduce_over_group(sg, hsq, sycl::plus<float>());
                if (lane == 0u) smem[sg_id] = hsq;
                sycl::group_barrier(it.get_group());
                if (lid == 0u) {
                    float tot = 0.0f;
                    for (uint32_t k = 0u; k < nsg; ++k) tot += smem[k];
                    const float h_rms = sycl::sqrt(tot / static_cast<float>(D) + post_eps);
                    const float sref = ctrl->sigma_ref[layer_idx];
                    float ratio = (sref > 1e-6f) ? (h_rms / sref) : 1.0f;
                    if (ratio < 0.25f) ratio = 0.25f;
                    if (ratio > 4.0f) ratio = 4.0f;
                    smem[0u] = ratio;
                }
                sycl::group_barrier(it.get_group());
                const float ratio = smem[0u];
                for (uint32_t d = lid; d < D; d += lsz) {
                    float delta = 0.0f;
                    for (uint32_t r = 0u; r < cvec::kMaxRank; ++r) {
                        if (vp[r] != nullptr) delta = sycl::fma(eff[r] * ratio, vp[r][d], delta);
                    }
                    rt[d] += delta;
                }
            } else if (mode == 2u && target == 0u) {
                // Block-End ProjectOrth (alesha-pro layer-end compatible mode, float4 vectorized)
                float eff_a[cvec::kMaxRank];
                const float* vp_a[cvec::kMaxRank];
                uint32_t active_n = 0u;
                for (uint32_t r = 0u; r < rank; ++r) {
                    if (vp[r] != nullptr) { eff_a[active_n] = eff[r]; vp_a[active_n] = vp[r]; ++active_n; }
                }
                float dots[cvec::kMaxRank] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if ((D & 3u) == 0u) {
                    const uint32_t D4 = D >> 2;
                    const auto* rt4 = reinterpret_cast<const sycl::float4*>(rt);
                    for (uint32_t d4 = lid; d4 < D4; d4 += lsz) {
                        const sycl::float4 x4 = rt4[d4];
                        for (uint32_t r = 0u; r < active_n; ++r) {
                            const sycl::float4 u4 = reinterpret_cast<const sycl::float4*>(vp_a[r])[d4];
                            dots[r] = sycl::fma(x4.x(), u4.x(), sycl::fma(x4.y(), u4.y(),
                                      sycl::fma(x4.z(), u4.z(), sycl::fma(x4.w(), u4.w(), dots[r]))));
                        }
                    }
                } else {
                    for (uint32_t d = lid; d < D; d += lsz) {
                        const float x = rt[d];
                        for (uint32_t r = 0u; r < active_n; ++r) dots[r] = sycl::fma(x, vp_a[r][d], dots[r]);
                    }
                }
                for (uint32_t r = 0u; r < active_n; ++r) {
                    float v = dots[r];
                    v += sycl::permute_group_by_xor(sg, v, 8);
                    v += sycl::permute_group_by_xor(sg, v, 4);
                    v += sycl::permute_group_by_xor(sg, v, 2);
                    v += sycl::permute_group_by_xor(sg, v, 1);
                    if (lane == 0u) smem[16u + r * 16u + sg_id] = v;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (lid == 0u) {
                    for (uint32_t r = 0u; r < active_n; ++r) {
                        float tot = 0.0f;
                        for (uint32_t k = 0u; k < nsg; ++k) tot += smem[16u + r * 16u + k];
                        smem[16u + r * 16u] = -tot * eff_a[r];
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                float coeff[cvec::kMaxRank];
                for (uint32_t r = 0u; r < active_n; ++r) coeff[r] = smem[16u + r * 16u];
                if ((D & 3u) == 0u) {
                    const uint32_t D4 = D >> 2;
                    auto* rt4 = reinterpret_cast<sycl::float4*>(rt);
                    for (uint32_t d4 = lid; d4 < D4; d4 += lsz) {
                        sycl::float4 x4 = rt4[d4];
                        for (uint32_t r = 0u; r < active_n; ++r) {
                            x4 += reinterpret_cast<const sycl::float4*>(vp_a[r])[d4] * coeff[r];
                        }
                        rt4[d4] = x4;
                    }
                } else {
                    for (uint32_t d = lid; d < D; d += lsz) {
                        float delta = 0.0f;
                        for (uint32_t r = 0u; r < active_n; ++r) delta = sycl::fma(coeff[r], vp_a[r][d], delta);
                        rt[d] += delta;
                    }
                }
            }
        }

        // On-Policy Pass-2 post-steering tap (after layer-end steering)
        if (tap_on != 0u && tap_with_cvec != 0u) {
            float* tap_dst = ctrl->d_tap_out + static_cast<size_t>(layer_idx) * D;
            for (uint32_t d = lid; d < D; d += lsz) tap_dst[d] = rt[d];
        }
    }
};

} // namespace detail_mg_cvec_k

inline void launch_mg_post_rmsnorm_cvec_residual_add(
    sycl::queue& q, const float* branch, const float* w_post, float* residual,
    const MgCvecStepCtrl* d_ctrl, uint32_t T, uint32_t D,
    uint32_t layer_idx, bool is_ffn, float post_eps)
{
    constexpr size_t wg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(112u), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(T) * wg, wg),
            detail_mg_cvec_k::MgPostRmsNormCvecResidualAddKernel{
                branch, w_post, residual, d_ctrl, T, D, layer_idx, is_ffn ? 1u : 0u, post_eps, smem
            });
    });
}

} // namespace archi_mg::kernels
