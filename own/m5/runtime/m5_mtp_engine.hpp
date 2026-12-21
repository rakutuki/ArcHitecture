// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/runtime/m5_mtp_engine.hpp - Official `blk.40` Full-262K / Full-512 Hybrid MTP Sidecar Loader & Draft Engine
// for Mistral 5 Nano (NemoChonk-95B-A7B-Preview, `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`).
//
// Architecture (strictly matching `llama.cpp` `nemochonk.cpp` `build_mtp` & ARCHITEC_M5_SPEEDUP_PLAN_B_MTP_GRAPH.md):
//   * Single-stream Megatron residual (NO 3-stream hc_* tensors).
//   * DSA geometry: n_head=16, head_dim=256, n_head_kv=1, scale=1/sqrt(256)=0.0625f (auto-detected from tensor dims).
//   * Pre-Attn MoE Shortcut: x_route = RMSNorm(x, ffn_pre_exp_norm), x_sh = RMSNorm(r, ffn_norm) where r = x + a.
//   * Stage B1: Full-262K zero-extra-VRAM shared FP8 Draft Head + 2-stage parallel Argmax/Softmax (64 WGs x 256).
//   * Stage B2: Bias-ranked Hot-144 GPU + 9950X3D AVX-512 Cold complement (Hybrid Full-512) & Pure-GPU Renorm Partial.
//   * Stage B3: Async in-order `enqueue_kv_only_sync()` (5 lightweight projections only, zero trailing q_->wait()).
//   * Strict invariants: zero ContractionOff, in-order SYCL queue only (no h.depends_on).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#  include <immintrin.h>
#endif

#include "../memory/m5_gguf_loader.hpp"
#include "../kernels/cpu/m5_mxfp4_cpu.hpp"
#include "../kernels/wide_residual_m5_b70.hpp"
#include "../kernels/dsa_m5_b70.hpp"
#include "../kernels/moe_latent_m5_b70.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#  include <sycl/sycl.hpp>
#endif

namespace archi_own::m5_mtp {

using namespace archi_own::m5_io;
using namespace archi_own::m5_sycl;

enum class M5MtpMoeMode : uint8_t {
    Hybrid = 0,   // Full-512 lossless blk.40 precision (GPU Bias-Ranked Hot-144 + CPU AVX-512 Cold)
    Partial = 1,  // Pure-GPU Bias-Ranked Hot-144 with hit-weight renormalization (0 ms CPU sync)
};

inline const char* m5_mtp_moe_mode_name(M5MtpMoeMode m) noexcept {
    return (m == M5MtpMoeMode::Partial) ? "partial" : "hybrid";
}

inline bool parse_m5_mtp_moe_mode(const std::string& s, M5MtpMoeMode& out) noexcept {
    if (s == "hybrid" || s == "full") { out = M5MtpMoeMode::Hybrid; return true; }
    if (s == "partial" || s == "gpu") { out = M5MtpMoeMode::Partial; return true; }
    return false;
}

struct M5MtpParams {
    uint32_t block_idx = 40u;
    uint32_t n_embd = 3072u;
    uint32_t n_head = 16u;
    uint32_t head_dim = 256u;
    uint32_t idx_n_head = 4u;
    uint32_t idx_head_dim = 128u;
    uint32_t idx_top_k = 2048u;
    uint32_t f_shexp = 4096u;
    uint32_t d_lat = 768u;
    uint32_t f_exp = 4096u;
    uint32_t n_expert = 512u;
    uint32_t n_expert_used = 10u;
    float rms_eps = 1e-5f;
    float layer_norm_eps = 1e-6f;
    float relu_clamp = 16.0f;
    float expert_weights_scale = 3.16f;
    bool expert_weights_norm = true;
    bool router_bias_on_logits = false;
};

struct M5MtpRawTensors {
    M5TensorView enorm;              // [D]
    M5TensorView hnorm;              // [D]
    M5TensorView eh_proj;            // [2*D, D]
    M5TensorView shared_head_norm;   // [D]
    M5TensorView attn_norm;          // [D]
    M5TensorView wq;                 // [D, n_head * head_dim]
    M5TensorView wk;                 // [D, head_dim]
    M5TensorView wv;                 // [D, head_dim]
    M5TensorView wo;                 // [n_head * head_dim, D]
    M5TensorView idx_q_norm;         // [D]
    M5TensorView idx_q_norm_b;       // [D]
    M5TensorView idx_k_norm;         // [idx_d]
    M5TensorView idx_k_norm_b;       // [idx_d]
    M5TensorView idx_attn_q_b;       // [D, idx_h * idx_d]
    M5TensorView idx_attn_k;         // [D, idx_d]
    M5TensorView idx_proj;           // [D, idx_h]
    M5TensorView ffn_norm;           // [D]
    M5TensorView ffn_pre_exp_norm;   // [D]
    M5TensorView ffn_up_shexp;       // [D, f_shexp]
    M5TensorView ffn_down_shexp;     // [f_shexp, D]
    M5TensorView ffn_gate_inp;       // [D, n_expert]
    M5TensorView ffn_exp_probs_b;    // [n_expert]
    M5TensorView ffn_routed_norm;    // [d_lat]
    M5TensorView ffn_latent_down;    // [D, d_lat]
    M5TensorView ffn_latent_up;      // [d_lat, D]
    M5TensorView ffn_up_exps;        // [d_lat, f_exp, n_expert] MXFP4
    M5TensorView ffn_down_exps;      // [f_exp, d_lat, n_expert] MXFP4

    size_t expert_up_bytes() const noexcept { return ffn_up_exps.row_bytes * (size_t) ffn_up_exps.ne[1]; }
    size_t expert_down_bytes() const noexcept { return ffn_down_exps.row_bytes * (size_t) ffn_down_exps.ne[1]; }
    const uint8_t* expert_up_ptr(uint32_t e) const noexcept { return ffn_up_exps.data + (size_t) e * expert_up_bytes(); }
    const uint8_t* expert_down_ptr(uint32_t e) const noexcept { return ffn_down_exps.data + (size_t) e * expert_down_bytes(); }
};

/// Zero-copy GGUF sidecar loader for `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (skips output/token_embd).
class M5MtpGgufModel {
public:
    bool load(const std::string& path, const M5HParams& main_hp, std::string& err) {
        clear();
        if (!file_.open(path, err)) return false;

        detail_gguf::MemReader rd{file_.data, file_.size, 0u};
        if (rd.size < 24u || std::memcmp(rd.base, "GGUF", 4) != 0) {
            err = "m5_mtp: not a valid GGUF file: " + path;
            clear();
            return false;
        }
        rd.pos = 4u;
        uint32_t version = 0u;
        uint64_t n_tensors = 0u, n_kv = 0u;
        if (!rd.read_val(version) || (version != 2u && version != 3u) ||
            !rd.read_val(n_tensors) || !rd.read_val(n_kv)) {
            err = "m5_mtp: truncated GGUF header in " + path;
            clear();
            return false;
        }

        uint64_t alignment = 32u;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0u;
            if (!rd.read_str(key) || !rd.read_val(vt)) {
                err = "m5_mtp: truncated KV in " + path;
                clear();
                return false;
            }
            const bool keep = (key == "general.alignment");
            detail_gguf::KvValue val;
            if (!detail_gguf::read_kv_value(rd, vt, keep, val)) {
                err = "m5_mtp: failed reading KV '" + key + "' in " + path;
                clear();
                return false;
            }
            if (keep) {
                const uint64_t a = val.as_u32(32u);
                if (a > 0u) alignment = a;
            }
        }

        struct RawT { M5TensorView tv; uint64_t offset = 0u; };
        std::vector<RawT> raws;
        raws.reserve((size_t) n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            RawT rt{};
            if (!rd.read_str(rt.tv.name) || !rd.read_val(rt.tv.n_dims) ||
                rt.tv.n_dims == 0u || rt.tv.n_dims > 4u) {
                err = "m5_mtp: malformed tensor header in " + path;
                clear();
                return false;
            }
            for (uint32_t d = 0; d < rt.tv.n_dims; ++d) {
                if (!rd.read_val(rt.tv.ne[d]) || rt.tv.ne[d] == 0u) {
                    err = "m5_mtp: invalid tensor dim for " + rt.tv.name;
                    clear();
                    return false;
                }
            }
            if (!rd.read_val(rt.tv.gtype) || !rd.read_val(rt.offset)) {
                err = "m5_mtp: truncated tensor metadata for " + rt.tv.name;
                clear();
                return false;
            }
            rt.tv.row_bytes = ggml_type_row_bytes(rt.tv.gtype, rt.tv.ne[0]);
            const uint64_t n_rows = rt.tv.ne[1] * rt.tv.ne[2] * rt.tv.ne[3];
            rt.tv.nbytes = rt.tv.row_bytes * (size_t) n_rows;
            raws.push_back(std::move(rt));
        }

        const size_t data_base = ((rd.pos + (size_t) alignment - 1u) / (size_t) alignment) * (size_t) alignment;
        std::string blk_prefix;
        for (auto& rt : raws) {
            // Skip output.weight / token_embd.weight (shared with main model, 0 extra VRAM)
            if (rt.tv.name == "output.weight" || rt.tv.name == "token_embd.weight") continue;
            if (rt.tv.nbytes > 0u) {
                if (data_base + (size_t) rt.offset > file_.size ||
                    rt.tv.nbytes > file_.size - (data_base + (size_t) rt.offset)) {
                    err = "m5_mtp: tensor '" + rt.tv.name + "' exceeds file bounds in " + path;
                    clear();
                    return false;
                }
                rt.tv.data = file_.data + data_base + (size_t) rt.offset;
            }
            if (blk_prefix.empty()) {
                const size_t p = rt.tv.name.find(".nextn.enorm.weight");
                if (p != std::string::npos && rt.tv.name.rfind("blk.", 0) == 0) {
                    blk_prefix = rt.tv.name.substr(0, p + 1u);  // e.g. "blk.40."
                    params_.block_idx = (uint32_t) std::atoi(rt.tv.name.substr(4, p - 4).c_str());
                }
            }
            tensors_[rt.tv.name] = std::move(rt.tv);
        }

        if (blk_prefix.empty()) {
            err = "m5_mtp: no blk.<L>.nextn.enorm.weight tensor found in " + path;
            clear();
            return false;
        }

        auto req = [&](const std::string& suffix, M5TensorView& dst) -> bool {
            const std::string full = blk_prefix + suffix;
            auto it = tensors_.find(full);
            if (it == tensors_.end() || !it->second.valid()) {
                err = "m5_mtp: missing required tensor '" + full + "' in " + path;
                return false;
            }
            dst = it->second;
            return true;
        };

        if (!req("nextn.enorm.weight", raw_.enorm) ||
            !req("nextn.hnorm.weight", raw_.hnorm) ||
            !req("nextn.eh_proj.weight", raw_.eh_proj) ||
            !req("nextn.shared_head_norm.weight", raw_.shared_head_norm) ||
            !req("attn_norm.weight", raw_.attn_norm) ||
            !req("attn_q.weight", raw_.wq) ||
            !req("attn_k.weight", raw_.wk) ||
            !req("attn_v.weight", raw_.wv) ||
            !req("attn_output.weight", raw_.wo) ||
            !req("indexer.q_norm.weight", raw_.idx_q_norm) ||
            !req("indexer.q_norm.bias", raw_.idx_q_norm_b) ||
            !req("indexer.k_norm.weight", raw_.idx_k_norm) ||
            !req("indexer.k_norm.bias", raw_.idx_k_norm_b) ||
            !req("indexer.attn_q_b.weight", raw_.idx_attn_q_b) ||
            !req("indexer.attn_k.weight", raw_.idx_attn_k) ||
            !req("indexer.proj.weight", raw_.idx_proj) ||
            !req("ffn_norm.weight", raw_.ffn_norm) ||
            !req("ffn_pre_exp_norm.weight", raw_.ffn_pre_exp_norm) ||
            !req("ffn_up_shexp.weight", raw_.ffn_up_shexp) ||
            !req("ffn_down_shexp.weight", raw_.ffn_down_shexp) ||
            !req("ffn_gate_inp.weight", raw_.ffn_gate_inp) ||
            !req("exp_probs_b.bias", raw_.ffn_exp_probs_b) ||
            !req("ffn_routed_norm.weight", raw_.ffn_routed_norm) ||
            !req("ffn_latent_down.weight", raw_.ffn_latent_down) ||
            !req("ffn_latent_up.weight", raw_.ffn_latent_up) ||
            !req("ffn_up_exps.weight", raw_.ffn_up_exps) ||
            !req("ffn_down_exps.weight", raw_.ffn_down_exps)) {
            clear();
            return false;
        }

        // Auto-detect exact blk.40 geometry from tensor shapes (handles 16x256 DSA independent of trunk!)
        params_.n_embd = (uint32_t) raw_.enorm.ne[0];
        params_.head_dim = (uint32_t) raw_.wk.ne[1];
        params_.n_head = (params_.head_dim > 0u) ? (uint32_t) (raw_.wq.ne[1] / params_.head_dim) : 0u;
        params_.idx_head_dim = (uint32_t) raw_.idx_k_norm.ne[0];
        params_.idx_n_head = (uint32_t) raw_.idx_proj.ne[1];
        params_.idx_top_k = main_hp.indexer_top_k;
        params_.f_shexp = (uint32_t) raw_.ffn_up_shexp.ne[1];
        params_.d_lat = (uint32_t) raw_.ffn_up_exps.ne[0];
        params_.f_exp = (uint32_t) raw_.ffn_up_exps.ne[1];
        params_.n_expert = (uint32_t) raw_.ffn_up_exps.ne[2];
        params_.n_expert_used = main_hp.n_expert_used;
        params_.rms_eps = main_hp.rms_eps;
        params_.layer_norm_eps = main_hp.layer_norm_eps;
        params_.relu_clamp = main_hp.relu_clamp;
        params_.expert_weights_scale = main_hp.expert_weights_scale;
        params_.expert_weights_norm = main_hp.expert_weights_norm;
        params_.router_bias_on_logits = main_hp.router_bias_on_logits;

        if (params_.n_embd != main_hp.n_embd || params_.head_dim == 0u || params_.n_head == 0u ||
            raw_.eh_proj.ne[0] != 2u * params_.n_embd || raw_.eh_proj.ne[1] != params_.n_embd) {
            err = "m5_mtp: geometry mismatch with main model";
            clear();
            return false;
        }

        loaded_ = true;
        return true;
    }

    void clear() noexcept {
        loaded_ = false;
        tensors_.clear();
        raw_ = M5MtpRawTensors{};
        params_ = M5MtpParams{};
        file_.close();
    }

    bool loaded() const noexcept { return loaded_; }
    const M5MtpParams& params() const noexcept { return params_; }
    const M5MtpRawTensors& raw() const noexcept { return raw_; }

private:
    bool loaded_ = false;
    M5MappedFile file_{};
    M5MtpParams params_{};
    M5MtpRawTensors raw_{};
    std::unordered_map<std::string, M5TensorView> tensors_;
};

/// Exact CPU reference for a single blk.40 Partial-MTP step (used by unit parity tests).
/// Mirrors ARCHITEC_M5_SPEEDUP_DMTP_XMX_PLAN.md §2.3 equations 1..8 bit-for-bit in FP32.
struct M5MtpCpuState {
    std::vector<uint8_t> k_fp8, v_fp8, ik_fp8;
    std::vector<float> k_scale, v_scale, ik_scale;
    uint32_t max_ctx = 0u;
    uint32_t head_dim = 0u;
    uint32_t idx_dim = 0u;

    void init(uint32_t ctx, uint32_t hd, uint32_t id) {
        max_ctx = ctx; head_dim = hd; idx_dim = id;
        k_fp8.assign((size_t) ctx * hd, 0u);
        v_fp8.assign((size_t) ctx * hd, 0u);
        ik_fp8.assign((size_t) ctx * id, 0u);
        k_scale.assign(ctx, 1.0f);
        v_scale.assign(ctx, 1.0f);
        ik_scale.assign(ctx, 1.0f);
    }
};

inline void m5_mtp_forward_step_cpu_masked(
    const M5MtpGgufModel& mtp,
    const float* embd_yt,     // [D]
    const float* h_t,         // [D]
    uint32_t pos,
    const int32_t* slot_table,  // nullptr => evaluate all n_expert (Full-512); else >=0 evaluated
    bool renorm_hits,
    M5MtpCpuState& kv,
    std::vector<float>& out_z) {
    const auto& p = mtp.params();
    const auto& r = mtp.raw();
    const uint32_t D = p.n_embd;

    auto to_f32 = [](const M5TensorView& tv) -> std::vector<float> {
        std::vector<float> v;
        tensor_to_f32_vec(tv.data, tv.gtype, (size_t) tv.numel(), v);
        return v;
    };
    auto lin = [&](const M5TensorView& tv, const float* x, float* y, bool acc = false) {
        auto wf = to_f32(tv);
        const uint32_t K = (uint32_t) tv.ne[0];
        const uint32_t N = (uint32_t) tv.ne[1];
        m5_linear_cpu(reinterpret_cast<const uint8_t*>(wf.data()), kGgmlTypeF32, (size_t) K * 4u,
                      x, y, 1u, N, K, K, N, acc);
    };

    // 1. e = RMSNorm(embd[y_t], W_enorm), h~ = RMSNorm(h_t, W_hnorm)
    std::vector<float> u(2u * D);
    {
        auto w_en = to_f32(r.enorm);
        auto w_hn = to_f32(r.hnorm);
        m5_rmsnorm_cpu(embd_yt, w_en.data(), u.data(), 1u, D, p.rms_eps);
        m5_rmsnorm_cpu(h_t, w_hn.data(), u.data() + D, 1u, D, p.rms_eps);
    }
    // 2-3. x = W_eh_proj @ concat(e, h~)
    std::vector<float> x(D);
    lin(r.eh_proj, u.data(), x.data(), false);

    // 4. DSA_{n_head x head_dim} (qkv = RMSNorm(x, attn_norm), idx_in = x, pos)
    std::vector<float> qkv_in(D);
    {
        auto w_an = to_f32(r.attn_norm);
        m5_rmsnorm_cpu(x.data(), w_an.data(), qkv_in.data(), 1u, D, p.rms_eps);
    }
    const uint32_t qdim = p.n_head * p.head_dim;
    std::vector<float> q(qdim), k(p.head_dim), v(p.head_dim), ik(p.idx_head_dim);
    lin(r.wq, qkv_in.data(), q.data(), false);
    lin(r.wk, qkv_in.data(), k.data(), false);
    lin(r.wv, qkv_in.data(), v.data(), false);
    lin(r.idx_attn_k, x.data(), ik.data(), false);
    {
        auto ikw = to_f32(r.idx_k_norm);
        auto ikb = to_f32(r.idx_k_norm_b);
        m5_layernorm_cpu(ik.data(), ikw.data(), ikb.data(), ik.data(), 1u, p.idx_head_dim, p.layer_norm_eps);
    }
    m5_dsa_store_kv_cpu(k.data(), v.data(), ik.data(),
                        kv.k_fp8.data(), kv.k_scale.data(),
                        kv.v_fp8.data(), kv.v_scale.data(),
                        kv.ik_fp8.data(), kv.ik_scale.data(),
                        pos, 1u, p.head_dim, p.idx_head_dim);

    std::vector<float> qn(D), q_idx(p.idx_n_head * p.idx_head_dim), w_idx(p.idx_n_head);
    {
        auto iqw = to_f32(r.idx_q_norm);
        auto iqb = to_f32(r.idx_q_norm_b);
        m5_layernorm_cpu(x.data(), iqw.data(), iqb.data(), qn.data(), 1u, D, p.layer_norm_eps);
    }
    lin(r.idx_attn_q_b, qn.data(), q_idx.data(), false);
    lin(r.idx_proj, x.data(), w_idx.data(), false);

    std::vector<float> attn_o(qdim), a(D);
    m5_dsa_attn_cpu(q.data(), kv.k_fp8.data(), kv.k_scale.data(), kv.v_fp8.data(), kv.v_scale.data(),
                    q_idx.data(), w_idx.data(), kv.ik_fp8.data(), kv.ik_scale.data(),
                    attn_o.data(), pos, 1u, p.n_head, p.head_dim, p.idx_n_head, p.idx_head_dim, p.idx_top_k);
    lin(r.wo, attn_o.data(), a.data(), false);

    // r_vec = x + a
    std::vector<float> r_vec(D);
    for (uint32_t d = 0; d < D; ++d) r_vec[d] = x[d] + a[d];

    // 5. Shortcut inputs: x_route = RMSNorm(x, ffn_pre_exp_norm), x_sh = RMSNorm(r_vec, ffn_norm)
    std::vector<float> x_route(D), x_sh(D);
    {
        auto w_pre = to_f32(r.ffn_pre_exp_norm);
        auto w_fn = to_f32(r.ffn_norm);
        m5_rmsnorm_cpu(x.data(), w_pre.data(), x_route.data(), 1u, D, p.rms_eps);
        m5_rmsnorm_cpu(r_vec.data(), w_fn.data(), x_sh.data(), 1u, D, p.rms_eps);
    }

    // 6a. SharedFFN(x_sh)
    std::vector<float> sh_hid(p.f_shexp), m_vec(D);
    lin(r.ffn_up_shexp, x_sh.data(), sh_hid.data(), false);
    for (float& hv : sh_hid) hv = clamped_squared_relu_f32(hv, p.relu_clamp);
    lin(r.ffn_down_shexp, sh_hid.data(), m_vec.data(), false);

    // 6b. RoutedMoE (Full-512 when slot_table == nullptr; Partial + optional renorm otherwise)
    std::vector<float> rlog(p.n_expert), lat_in(p.d_lat), lat_out(p.d_lat, 0.0f), lat_norm(p.d_lat);
    lin(r.ffn_gate_inp, x_route.data(), rlog.data(), false);
    lin(r.ffn_latent_down, x_route.data(), lat_in.data(), false);
    auto rb = to_f32(r.ffn_exp_probs_b);
    std::vector<int32_t> top_ids(p.n_expert_used);
    std::vector<float> top_w(p.n_expert_used);
    m5_router_topk_cpu(rlog.data(), rb.data(), 1u, p.n_expert, p.n_expert_used,
                       p.router_bias_on_logits, p.expert_weights_norm, p.expert_weights_scale,
                       top_ids.data(), top_w.data());
    if (slot_table != nullptr) {
        float wsum = 0.0f, hsum = 0.0f;
        for (uint32_t k = 0; k < p.n_expert_used; ++k) {
            wsum += top_w[k];
            const int32_t eid = top_ids[k];
            if (eid >= 0 && (uint32_t) eid < p.n_expert && slot_table[(uint32_t) eid] >= 0) {
                hsum += top_w[k];
            } else {
                top_ids[k] = -1;
            }
        }
        if (renorm_hits && hsum > 1e-20f) {
            const float hs = wsum / hsum;
            for (uint32_t k = 0; k < p.n_expert_used; ++k) {
                if (top_ids[k] >= 0) top_w[k] *= hs;
            }
        }
    }
    m5_moe_routed_cpu(r.ffn_up_exps.data, r.ffn_up_exps.row_bytes,
                      r.ffn_down_exps.data, r.ffn_down_exps.row_bytes,
                      lat_in.data(), top_ids.data(), top_w.data(), lat_out.data(),
                      1u, p.n_expert_used, p.d_lat, p.f_exp, p.relu_clamp);
    {
        auto rn = to_f32(r.ffn_routed_norm);
        m5_rmsnorm_cpu(lat_out.data(), rn.data(), lat_norm.data(), 1u, p.d_lat, p.rms_eps);
    }
    lin(r.ffn_latent_up, lat_norm.data(), m_vec.data(), /*acc=*/true);

    // 7. z = RMSNorm(r_vec + m_vec, shared_head_norm)
    for (uint32_t d = 0; d < D; ++d) r_vec[d] += m_vec[d];
    out_z.resize(D);
    {
        auto shn = to_f32(r.shared_head_norm);
        m5_rmsnorm_cpu(r_vec.data(), shn.data(), out_z.data(), 1u, D, p.rms_eps);
    }
}

inline void m5_mtp_forward_step_cpu(
    const M5MtpGgufModel& mtp,
    const float* embd_yt,     // [D]
    const float* h_t,         // [D]
    uint32_t pos,
    uint32_t hot_experts,     // Experts [0..hot_experts-1] evaluated (or all when >= n_expert)
    M5MtpCpuState& kv,
    std::vector<float>& out_z) {
    const uint32_t n_exp = mtp.params().n_expert;
    if (hot_experts >= n_exp) {
        m5_mtp_forward_step_cpu_masked(mtp, embd_yt, h_t, pos, nullptr, false, kv, out_z);
        return;
    }
    std::vector<int32_t> tbl(n_exp, -1);
    for (uint32_t e = 0; e < hot_experts; ++e) tbl[e] = (int32_t) e;
    m5_mtp_forward_step_cpu_masked(mtp, embd_yt, h_t, pos, tbl.data(), false, kv, out_z);
}

#if defined(SYCL_LANGUAGE_VERSION)

namespace detail_m5_mtp {

struct ConcatRmsNormKernel {
    const float* embd;   // [T, D]
    const float* h;      // [T, D]
    const float* w_e;    // [D]
    const float* w_h;    // [D]
    float* u_out;        // [T, 2*D]
    uint32_t T;
    uint32_t D;
    float eps;
    sycl::local_accessor<float, 1> smem;  // [32]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        const float* xe = embd + (size_t) t * D;
        const float* xh = h + (size_t) t * D;
        float sq_e = 0.0f, sq_h = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            const float ve = xe[d];
            const float vh = xh[d];
            sq_e = sycl::fma(ve, ve, sq_e);
            sq_h = sycl::fma(vh, vh, sq_h);
        }
        sq_e = sycl::reduce_over_group(sg, sq_e, sycl::plus<float>());
        sq_h = sycl::reduce_over_group(sg, sq_h, sycl::plus<float>());
        if (lane == 0u) {
            smem[sg_id] = sq_e;
            smem[16u + sg_id] = sq_h;
        }
        sycl::group_barrier(grp);
        if (lid == 0u) {
            float te = 0.0f, th = 0.0f;
            for (uint32_t k = 0; k < nsg; ++k) {
                te += smem[k];
                th += smem[16u + k];
            }
            smem[0] = sycl::rsqrt(te / (float) D + eps);
            smem[1] = sycl::rsqrt(th / (float) D + eps);
        }
        sycl::group_barrier(grp);
        const float inv_e = smem[0];
        const float inv_h = smem[1];
        float* dst = u_out + (size_t) t * (2u * D);
        for (uint32_t d = lid; d < D; d += lsz) {
            dst[d]     = xe[d] * inv_e * w_e[d];
            dst[D + d] = xh[d] * inv_h * w_h[d];
        }
    }
};

struct Add2IntoKernel {
    const float* a;
    const float* b;
    float* out;
    uint32_t n;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t i = (uint32_t) it.get_global_id(0);
        if (i < n) out[i] = a[i] + b[i];
    }
};

struct MtpDraftArgmaxRes {
    int32_t tok;
    float q_max;
};

struct alignas(16) MtpArgmaxPartRes {
    float max_l;
    int32_t argm;
    float sum_e;
    uint32_t _pad;
};

/// Stage B1 Pass 1: 64 WGs x 256 threads parallel chunk reduction over V (up to 262,144).
/// Exact min-index tie-breaking + local exp-sum shifted by chunk max_l.
struct MtpArgmaxSoftmaxPartKernel {
    const float* logits;       // [V]
    uint32_t V;
    uint32_t n_parts;          // 64
    MtpArgmaxPartRes* parts;   // [n_parts]
    sycl::local_accessor<float, 1> sm_val;   // [16]
    sycl::local_accessor<int32_t, 1> sm_id;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t g = (uint32_t) it.get_group(0);
        if (g >= n_parts) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        const uint32_t chunk = (V + n_parts - 1u) / n_parts;
        const uint32_t beg = g * chunk;
        const uint32_t end = (beg + chunk < V) ? (beg + chunk) : V;

        if (beg >= end) {
            if (lid == 0u) parts[g] = MtpArgmaxPartRes{-3.402823466e+38f, 0x7FFFFFFF, 0.0f, 0u};
            return;
        }

        float best_v = -3.402823466e+38f;
        int32_t best_i = 0x7FFFFFFF;
        for (uint32_t i = beg + lid; i < end; i += lsz) {
            const float v = logits[i];
            if (v > best_v || (v == best_v && (int32_t) i < best_i)) {
                best_v = v;
                best_i = (int32_t) i;
            }
        }
        for (uint32_t off = 8u; off > 0u; off >>= 1) {
            const float ov = sycl::shift_group_left(sg, best_v, off);
            const int32_t oi = sycl::shift_group_left(sg, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sm_val[sg_id] = best_v;
            sm_id[sg_id] = best_i;
        }
        sycl::group_barrier(grp);
        if (lid == 0u) {
            float gv = sm_val[0];
            int32_t gi = sm_id[0];
            for (uint32_t s = 1u; s < nsg; ++s) {
                if (sm_val[s] > gv || (sm_val[s] == gv && sm_id[s] < gi)) {
                    gv = sm_val[s];
                    gi = sm_id[s];
                }
            }
            sm_val[0] = gv;
            sm_id[0] = gi;
        }
        sycl::group_barrier(grp);
        const float max_l = sm_val[0];
        const int32_t argm = sm_id[0];

        float sum_e = 0.0f;
        for (uint32_t i = beg + lid; i < end; i += lsz) {
            const float d = logits[i] - max_l;
            if (d > -20.0f) sum_e += sycl::exp(d);
        }
        sum_e = sycl::reduce_over_group(sg, sum_e, sycl::plus<float>());
        if (lane == 0u) sm_val[sg_id] = sum_e;
        sycl::group_barrier(grp);
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t s = 0u; s < nsg; ++s) tot += sm_val[s];
            parts[g] = MtpArgmaxPartRes{max_l, argm, tot, 0u};
        }
    }
};

/// Stage B1 Pass 2: 1 WG x 64 threads final merge across 64 partial chunks -> exact argmax & q_max (< 0.005 ms).
struct MtpArgmaxSoftmaxFinalKernel {
    const MtpArgmaxPartRes* parts;  // [n_parts]
    uint32_t n_parts;               // <= 64
    const int32_t* proxy_tok_ids;   // nullptr for Full-262K; else [proxy_vocab] -> original Tekken ID
    MtpDraftArgmaxRes* out;
    sycl::local_accessor<float, 1> sm_val;   // [4]
    sycl::local_accessor<int32_t, 1> sm_id;  // [4]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 64
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        float best_v = -3.402823466e+38f;
        int32_t best_i = 0x7FFFFFFF;
        float my_m = -3.402823466e+38f;
        float my_s = 0.0f;
        if (lid < n_parts) {
            const MtpArgmaxPartRes pr = parts[lid];
            best_v = pr.max_l;
            best_i = pr.argm;
            my_m = pr.max_l;
            my_s = pr.sum_e;
        }
        for (uint32_t off = 8u; off > 0u; off >>= 1) {
            const float ov = sycl::shift_group_left(sg, best_v, off);
            const int32_t oi = sycl::shift_group_left(sg, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sm_val[sg_id] = best_v;
            sm_id[sg_id] = best_i;
        }
        sycl::group_barrier(grp);
        if (lid == 0u) {
            float gv = sm_val[0];
            int32_t gi = sm_id[0];
            for (uint32_t s = 1u; s < nsg; ++s) {
                if (sm_val[s] > gv || (sm_val[s] == gv && sm_id[s] < gi)) {
                    gv = sm_val[s];
                    gi = sm_id[s];
                }
            }
            sm_val[0] = gv;
            sm_id[0] = gi;
        }
        sycl::group_barrier(grp);
        const float g_max = sm_val[0];
        const int32_t g_idx = (sm_id[0] == 0x7FFFFFFF) ? 0 : sm_id[0];

        float contrib = 0.0f;
        if (lid < n_parts && my_s > 0.0f) {
            const float diff = my_m - g_max;
            if (diff > -20.0f) contrib = my_s * sycl::exp(diff);
        }
        contrib = sycl::reduce_over_group(sg, contrib, sycl::plus<float>());
        if (lane == 0u) sm_val[sg_id] = contrib;
        sycl::group_barrier(grp);
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t s = 0u; s < nsg; ++s) tot += sm_val[s];
            out->tok = (proxy_tok_ids != nullptr) ? proxy_tok_ids[g_idx] : g_idx;
            out->q_max = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        }
    }
};

/// Gather selected rows of main output head into contiguous proxy head buffer (only used when 0 < proxy_vocab < V).
struct GatherByteRowsKernel {
    const uint8_t* src;
    uint8_t* dst;
    const int32_t* row_ids;
    uint32_t n_rows;
    size_t row_bytes;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t r = (uint32_t) it.get_group(0);
        if (r >= n_rows) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        const uint32_t sr = (uint32_t) row_ids[r];
        const uint8_t* srow = src + (size_t) sr * row_bytes;
        uint8_t* drow = dst + (size_t) r * row_bytes;
        for (size_t b = lid; b < row_bytes; b += lsz) drow[b] = srow[b];
    }
};

struct GatherF32ScalarsKernel {
    const float* src;
    float* dst;
    const int32_t* row_ids;
    uint32_t n_rows;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t r = (uint32_t) it.get_global_id(0);
        if (r < n_rows) dst[r] = src[(uint32_t) row_ids[r]];
    }
};

}  // namespace detail_m5_mtp

struct M5MtpDeviceTensor {
    void* ptr = nullptr;
    float* row_scales = nullptr;
    uint32_t gtype = 0u;
    uint32_t n0 = 0u;
    uint32_t n1 = 0u;
};

/// Full-262K / Full-512 Hybrid (or Pure-GPU Renorm Partial) `blk.40` MTP drafter running on the main engine's
/// in-order SYCL queue with zero-wait KV-only sync and SYCL Command Graph playback.
class M5MtpEngine {
public:
    static constexpr uint32_t kDefaultHotSlots = 144u;
    static constexpr uint32_t kDefaultProxyVocab = 0u;   // 0 = Full main_vocab_size (262,144, 0 B extra head weights)
    static constexpr uint32_t kMaxBatchT = 32u;
    static constexpr uint32_t kArgmaxParts = 64u;
    static constexpr uint32_t kKvSyncRingSlots = 8u;

    using ColdParallelFn = std::function<void(uint32_t n_cold, const std::function<void(int, int)>&)>;

    M5MtpEngine() = default;
    ~M5MtpEngine() { shutdown(); }
    M5MtpEngine(const M5MtpEngine&) = delete;
    M5MtpEngine& operator=(const M5MtpEngine&) = delete;

    /// Estimate VRAM footprint (bytes) before allocation so main engine's L1 planner reserves exact headroom.
    static uint64_t estimate_vram_bytes(const M5MtpGgufModel& mtp, uint32_t max_ctx, uint32_t hot_slots) noexcept {
        const auto& p = mtp.params();
        const auto& r = mtp.raw();
        const uint32_t eff_hot = (std::min)(hot_slots, p.n_expert);
        const uint64_t up_b = (r.expert_up_bytes() + 255ull) & ~255ull;
        const uint64_t dn_b = (r.expert_down_bytes() + 255ull) & ~255ull;
        const uint64_t hot_bytes = (uint64_t) eff_hot * (up_b + dn_b);
        const uint64_t kv_bytes = (uint64_t) max_ctx * (2ull * p.head_dim + p.idx_head_dim + 12ull);
        // Trunk FP8 weights + scratch + 1 MiB full-262K logits buffer
        const uint64_t trunk_est = (uint64_t) p.n_embd * p.n_embd * 10ull + (18ull << 20);
        return trunk_est + kv_bytes + hot_bytes;
    }

    /// Take ownership of the loaded M5MtpGgufModel so its Host mmap remains valid for zero-copy Hybrid CPU Cold MoE.
    void adopt_model(std::unique_ptr<M5MtpGgufModel> owned) noexcept {
        owned_mtp_ = std::move(owned);
        if (owned_mtp_ && owned_mtp_->loaded()) {
            const auto& r = owned_mtp_->raw();
            raw_up_ptr_ = r.ffn_up_exps.data;
            raw_dn_ptr_ = r.ffn_down_exps.data;
            raw_up_exp_bytes_ = r.expert_up_bytes();
            raw_dn_exp_bytes_ = r.expert_down_bytes();
        }
    }

    void set_moe_mode(M5MtpMoeMode mode) noexcept { moe_mode_ = mode; }
    M5MtpMoeMode moe_mode() const noexcept { return moe_mode_; }
    void set_doorbell_ok(bool ok) noexcept { doorbell_ok_ = ok; }

    bool init(sycl::queue& q,
              const M5MtpGgufModel& mtp,
              uint32_t max_ctx,
              const void* main_out_ptr, const float* main_out_scales, uint32_t main_out_gtype,
              uint32_t main_vocab_size,
              uint32_t hot_slots,
              uint32_t proxy_vocab,
              bool use_fp8,
              bool use_graph,
              int cpu_threads,
              std::string& err,
              M5MtpMoeMode moe_mode = M5MtpMoeMode::Hybrid,
              bool doorbell_ok = false) {
        shutdown();
        q_ = &q;
        params_ = mtp.params();
        max_ctx_ = max_ctx;
        main_out_ptr_ = main_out_ptr;
        main_out_scales_ = main_out_scales;
        main_out_gtype_ = main_out_gtype;
        main_vocab_size_ = main_vocab_size;
        proxy_vocab_ = (proxy_vocab > 0u && proxy_vocab < main_vocab_size) ? proxy_vocab : main_vocab_size;
        hot_slots_ = (std::min)(hot_slots, params_.n_expert);
        use_graph_ = use_graph;
        moe_mode_ = moe_mode;
        doorbell_ok_ = doorbell_ok;
        cpu_threads_ = (std::max)(1, cpu_threads);

        const auto& r = mtp.raw();
        const uint32_t D = params_.n_embd;
        raw_up_ptr_ = r.ffn_up_exps.data;
        raw_dn_ptr_ = r.ffn_down_exps.data;
        raw_up_exp_bytes_ = r.expert_up_bytes();
        raw_dn_exp_bytes_ = r.expert_down_bytes();

        auto alloc_d = [&](size_t bytes, const char* tag) -> void* {
            void* ptr = sycl::malloc_device(bytes, *q_);
            if (!ptr) {
                err = std::string("M5MtpEngine: VRAM OOM allocating ") + tag;
                return nullptr;
            }
            dev_allocs_.push_back(ptr);
            vram_bytes_ += bytes;
            return ptr;
        };
        auto upload_f32 = [&](const M5TensorView& tv, float*& dst, const char* tag) -> bool {
            std::vector<float> tmp;
            if (!tensor_to_f32_vec(tv.data, tv.gtype, (size_t) tv.numel(), tmp)) {
                err = std::string("M5MtpEngine: cannot convert F32 ") + tag;
                return false;
            }
            dst = static_cast<float*>(alloc_d(tmp.size() * sizeof(float), tag));
            if (!dst) return false;
            q_->memcpy(dst, tmp.data(), tmp.size() * sizeof(float)).wait();
            return true;
        };
        auto upload_mat = [&](const M5TensorView& tv, M5MtpDeviceTensor& dst, bool allow_fp8, const char* tag) -> bool {
            const uint32_t K = (uint32_t) tv.ne[0];
            const uint32_t N = (uint32_t) tv.ne[1];
            dst = M5MtpDeviceTensor{};
            dst.n0 = K;
            dst.n1 = N;
            const bool do_fp8 = use_fp8 && allow_fp8 &&
                                (tv.gtype == kGgmlTypeBf16 || tv.gtype == kGgmlTypeF16 ||
                                 tv.gtype == kGgmlTypeF32 || tv.gtype == kGgmlTypeQ8_0);
            if (do_fp8) {
                std::vector<uint8_t> fp8((size_t) N * K);
                std::vector<float> sc(N);
                if (!convert_weight_to_fp8_row_parallel(tv.data, tv.gtype, N, K, fp8.data(), sc.data(),
                                                        (std::max)(1, cpu_threads))) {
                    err = std::string("M5MtpEngine: FP8 convert failed for ") + tag;
                    return false;
                }
                dst.gtype = kM5DevTypeFp8Row;
                dst.ptr = alloc_d(fp8.size(), tag);
                dst.row_scales = static_cast<float*>(alloc_d((size_t) N * sizeof(float), tag));
                if (!dst.ptr || !dst.row_scales) return false;
                q_->memcpy(dst.ptr, fp8.data(), fp8.size());
                q_->memcpy(dst.row_scales, sc.data(), (size_t) N * sizeof(float)).wait();
                return true;
            }
            if (tv.gtype == kGgmlTypeQ8_0) {
                std::vector<float> tmp;
                if (!tensor_to_f32_vec(tv.data, tv.gtype, (size_t) N * K, tmp)) {
                    err = std::string("M5MtpEngine: Q8_0 decode failed for ") + tag;
                    return false;
                }
                dst.gtype = kGgmlTypeF32;
                dst.ptr = alloc_d(tmp.size() * sizeof(float), tag);
                if (!dst.ptr) return false;
                q_->memcpy(dst.ptr, tmp.data(), tmp.size() * sizeof(float)).wait();
                return true;
            }
            dst.gtype = tv.gtype;
            dst.ptr = alloc_d(tv.nbytes, tag);
            if (!dst.ptr) return false;
            q_->memcpy(dst.ptr, tv.data, tv.nbytes).wait();
            return true;
        };

        if (!upload_f32(r.enorm, d_enorm_, "enorm") ||
            !upload_f32(r.hnorm, d_hnorm_, "hnorm") ||
            !upload_f32(r.shared_head_norm, d_shared_head_norm_, "shared_head_norm") ||
            !upload_f32(r.attn_norm, d_attn_norm_, "attn_norm") ||
            !upload_f32(r.idx_q_norm, d_idx_q_norm_, "idx_q_norm") ||
            !upload_f32(r.idx_q_norm_b, d_idx_q_norm_b_, "idx_q_norm_b") ||
            !upload_f32(r.idx_k_norm, d_idx_k_norm_, "idx_k_norm") ||
            !upload_f32(r.idx_k_norm_b, d_idx_k_norm_b_, "idx_k_norm_b") ||
            !upload_f32(r.ffn_norm, d_ffn_norm_, "ffn_norm") ||
            !upload_f32(r.ffn_pre_exp_norm, d_ffn_pre_exp_norm_, "ffn_pre_exp_norm") ||
            !upload_f32(r.ffn_exp_probs_b, d_ffn_exp_probs_b_, "ffn_exp_probs_b") ||
            !upload_f32(r.ffn_routed_norm, d_ffn_routed_norm_, "ffn_routed_norm") ||
            !upload_mat(r.eh_proj, w_eh_proj_, true, "eh_proj") ||
            !upload_mat(r.wq, w_q_, true, "attn_q") ||
            !upload_mat(r.wk, w_k_, true, "attn_k") ||
            !upload_mat(r.wv, w_v_, true, "attn_v") ||
            !upload_mat(r.wo, w_o_, true, "attn_output") ||
            !upload_mat(r.idx_attn_q_b, w_idx_qb_, true, "idx_q_b") ||
            !upload_mat(r.idx_attn_k, w_idx_k_, true, "idx_k") ||
            !upload_mat(r.idx_proj, w_idx_proj_, false, "idx_proj") ||
            !upload_mat(r.ffn_up_shexp, w_up_sh_, true, "up_shexp") ||
            !upload_mat(r.ffn_down_shexp, w_dn_sh_, true, "dn_shexp") ||
            !upload_mat(r.ffn_gate_inp, w_gate_, false, "gate_inp") ||
            !upload_mat(r.ffn_latent_down, w_lat_dn_, true, "lat_dn") ||
            !upload_mat(r.ffn_latent_up, w_lat_up_, true, "lat_up")) {
            shutdown();
            return false;
        }

        // Stage B2: Rank all 512 blk.40 experts by `ffn_exp_probs_b` descending
        // (tie-break: `ffn_down_exps` MXFP4 average scale descending, then expert_id ascending)
        // and upload top `hot_slots_` (default 144) to VRAM `d_l1_pool_`.
        up_row_bytes_ = r.ffn_up_exps.row_bytes;
        dn_row_bytes_ = r.ffn_down_exps.row_bytes;
        down_offset_ = (r.expert_up_bytes() + 255u) & ~255ull;
        slot_stride_ = down_offset_ + ((r.expert_down_bytes() + 255u) & ~255ull);

        std::vector<float> bias_f32;
        if (!tensor_to_f32_vec(r.ffn_exp_probs_b.data, r.ffn_exp_probs_b.gtype, params_.n_expert, bias_f32)) {
            bias_f32.assign(params_.n_expert, 0.0f);
        }
        std::vector<double> dn_scale_avg(params_.n_expert, 0.0);
        const uint32_t dn_nb = params_.f_exp / ds4_mxfp4::kQkMxfp4;
        const size_t dn_blks_per_exp = (size_t) params_.d_lat * (size_t) dn_nb;
        if (r.ffn_down_exps.data && dn_blks_per_exp > 0u && dn_row_bytes_ >= (size_t) dn_nb * ds4_mxfp4::kBlockMxfp4Bytes) {
            for (uint32_t e = 0; e < params_.n_expert; ++e) {
                const uint8_t* dp = r.expert_down_ptr(e);
                uint64_t sum_e8m0 = 0u;
                for (uint32_t row = 0; row < params_.d_lat; ++row) {
                    const uint8_t* rp = dp + (size_t) row * dn_row_bytes_;
                    for (uint32_t b = 0; b < dn_nb; ++b) {
                        sum_e8m0 += rp[(size_t) b * ds4_mxfp4::kBlockMxfp4Bytes];
                    }
                }
                dn_scale_avg[e] = (double) sum_e8m0 / (double) dn_blks_per_exp;
            }
        }

        hot_rank_order_.resize(params_.n_expert);
        std::iota(hot_rank_order_.begin(), hot_rank_order_.end(), 0u);
        std::stable_sort(hot_rank_order_.begin(), hot_rank_order_.end(), [&](uint32_t a, uint32_t b) {
            if (bias_f32[a] != bias_f32[b]) return bias_f32[a] > bias_f32[b];
            if (dn_scale_avg[a] != dn_scale_avg[b]) return dn_scale_avg[a] > dn_scale_avg[b];
            return a < b;
        });

        slot_table_host_.assign(params_.n_expert, -1);
        if (hot_slots_ > 0u && slot_stride_ > 0u) {
            d_l1_pool_ = static_cast<uint8_t*>(alloc_d((size_t) hot_slots_ * slot_stride_, "mtp_hot_experts"));
            if (!d_l1_pool_) { shutdown(); return false; }
            std::vector<uint8_t> stage_all((size_t) hot_slots_ * slot_stride_, 0u);
            for (uint32_t s = 0; s < hot_slots_; ++s) {
                const uint32_t e = hot_rank_order_[s];
                slot_table_host_[e] = (int32_t) s;
                uint8_t* dst_e = stage_all.data() + (size_t) s * slot_stride_;
                m5_mxfp4_pack_aos_to_soa(r.expert_up_ptr(e), up_row_bytes_, dst_e, params_.f_exp, params_.d_lat);
                m5_mxfp4_pack_aos_to_soa(r.expert_down_ptr(e), dn_row_bytes_, dst_e + down_offset_, params_.d_lat, params_.f_exp);
            }
            q_->memcpy(d_l1_pool_, stage_all.data(), stage_all.size()).wait();
        }
        d_slot_table_ = static_cast<int32_t*>(alloc_d((size_t) params_.n_expert * sizeof(int32_t), "mtp_slot_table"));
        if (!d_slot_table_) { shutdown(); return false; }
        q_->memcpy(d_slot_table_, slot_table_host_.data(), (size_t) params_.n_expert * sizeof(int32_t)).wait();

        // Stage B1: Optional safe proxy-vocab gather table (ONLY when 0 < proxy_vocab < main_vocab_size;
        // default proxy_vocab == 0 uses Full-262K directly with 0 B extra head weights!).
        if (proxy_vocab_ < main_vocab_size_ && main_out_ptr_ != nullptr) {
            std::vector<int32_t> top_toks(main_vocab_size_);
            std::iota(top_toks.begin(), top_toks.end(), 0);
            if (main_out_scales_ != nullptr && main_out_gtype_ == kM5DevTypeFp8Row) {
                std::vector<float> sc_host(main_vocab_size_, 0.0f);
                q_->memcpy(sc_host.data(), main_out_scales_, (size_t) main_vocab_size_ * sizeof(float)).wait();
                std::nth_element(top_toks.begin(), top_toks.begin() + (ptrdiff_t) proxy_vocab_, top_toks.end(),
                                 [&](int32_t a, int32_t b) {
                                     if (sc_host[(size_t) a] != sc_host[(size_t) b]) {
                                         return sc_host[(size_t) a] > sc_host[(size_t) b];
                                     }
                                     return a < b;
                                 });
                std::sort(top_toks.begin(), top_toks.begin() + (ptrdiff_t) proxy_vocab_);
            }
            top_toks.resize(proxy_vocab_);
            d_proxy_tok_ids_ = static_cast<int32_t*>(alloc_d((size_t) proxy_vocab_ * sizeof(int32_t), "mtp_proxy_tok_ids"));
            if (!d_proxy_tok_ids_) { shutdown(); return false; }
            q_->memcpy(d_proxy_tok_ids_, top_toks.data(), (size_t) proxy_vocab_ * sizeof(int32_t)).wait();

            const size_t row_b = (main_out_gtype_ == kM5DevTypeFp8Row)
                                     ? (size_t) D
                                     : ggml_type_row_bytes(main_out_gtype_, D);
            if (row_b > 0u) {
                d_proxy_out_w_ = alloc_d((size_t) proxy_vocab_ * row_b, "mtp_proxy_out_w");
                if (!d_proxy_out_w_) { shutdown(); return false; }
                constexpr size_t gwg = 256u;
                q_->submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>((size_t) proxy_vocab_ * gwg, gwg),
                                   detail_m5_mtp::GatherByteRowsKernel{
                                       static_cast<const uint8_t*>(main_out_ptr_),
                                       static_cast<uint8_t*>(d_proxy_out_w_),
                                       d_proxy_tok_ids_, proxy_vocab_, row_b});
                });
                if (main_out_scales_ != nullptr && main_out_gtype_ == kM5DevTypeFp8Row) {
                    d_proxy_out_scales_ = static_cast<float*>(alloc_d((size_t) proxy_vocab_ * sizeof(float), "mtp_proxy_out_scales"));
                    if (!d_proxy_out_scales_) { shutdown(); return false; }
                    const size_t gs = ((size_t) proxy_vocab_ + gwg - 1u) / gwg * gwg;
                    q_->submit([&](sycl::handler& h) {
                        h.parallel_for(sycl::nd_range<1>(gs, gwg),
                                       detail_m5_mtp::GatherF32ScalarsKernel{
                                           main_out_scales_, d_proxy_out_scales_, d_proxy_tok_ids_, proxy_vocab_});
                    });
                }
                q_->wait();
            }
        }

        // DSA FP8 KV cache & Split-K scratch (16x256 geometry)
        if (!kv_.alloc(*q_, max_ctx_, params_.head_dim, params_.idx_head_dim) ||
            !split_scratch_.alloc(*q_, kMaxBatchT, (std::max)(params_.n_head, 16u), 16u, params_.head_dim)) {
            err = "M5MtpEngine: VRAM OOM allocating blk.40 DSA KV / split scratch";
            shutdown();
            return false;
        }
        vram_bytes_ += kv_.total_bytes();

        // Activation scratch sized for kMaxBatchT (both T=1 draft and T<=32 KV sync)
        const uint32_t B = kMaxBatchT;
        const uint32_t qdim = params_.n_head * params_.head_dim;
        const uint32_t max_tasks = B * params_.n_expert_used;
        d_embd_      = static_cast<float*>(alloc_d((size_t) B * D * sizeof(float), "mtp_embd"));
        d_h_         = static_cast<float*>(alloc_d((size_t) B * D * sizeof(float), "mtp_h"));
        d_u_         = static_cast<float*>(alloc_d((size_t) B * 2u * D * sizeof(float), "mtp_u"));
        d_x_         = static_cast<float*>(alloc_d((size_t) B * D * sizeof(float), "mtp_x"));
        d_tmp_       = static_cast<float*>(alloc_d((size_t) B * D * sizeof(float), "mtp_tmp"));
        d_r_         = static_cast<float*>(alloc_d((size_t) B * D * sizeof(float), "mtp_r"));
        d_q_         = static_cast<float*>(alloc_d((size_t) B * qdim * sizeof(float), "mtp_q"));
        d_k_         = static_cast<float*>(alloc_d((size_t) B * params_.head_dim * sizeof(float), "mtp_k"));
        d_v_         = static_cast<float*>(alloc_d((size_t) B * params_.head_dim * sizeof(float), "mtp_v"));
        d_ik_        = static_cast<float*>(alloc_d((size_t) B * params_.idx_head_dim * sizeof(float), "mtp_ik"));
        d_iq_        = static_cast<float*>(alloc_d((size_t) B * params_.idx_n_head * params_.idx_head_dim * sizeof(float), "mtp_iq"));
        d_iw_        = static_cast<float*>(alloc_d((size_t) B * params_.idx_n_head * sizeof(float), "mtp_iw"));
        d_attn_o_    = static_cast<float*>(alloc_d((size_t) B * qdim * sizeof(float), "mtp_attn_o"));
        d_a_         = static_cast<float*>(alloc_d((size_t) B * D * sizeof(float), "mtp_a"));
        d_scores_    = static_cast<float*>(alloc_d((size_t) B * max_ctx_ * sizeof(float), "mtp_scores"));
        d_topk_ids_  = static_cast<int32_t*>(alloc_d((size_t) B * params_.idx_top_k * sizeof(int32_t), "mtp_topk_ids"));
        d_topk_cnt_  = static_cast<int32_t*>(alloc_d((size_t) B * sizeof(int32_t), "mtp_topk_cnt"));
        d_sh_hid_    = static_cast<float*>(alloc_d((size_t) B * params_.f_shexp * sizeof(float), "mtp_sh_hid"));
        d_m_         = static_cast<float*>(alloc_d((size_t) B * D * sizeof(float), "mtp_m"));
        d_rlog_      = static_cast<float*>(alloc_d((size_t) B * params_.n_expert * sizeof(float), "mtp_rlog"));
        d_r_ids_     = static_cast<int32_t*>(alloc_d((size_t) max_tasks * sizeof(int32_t), "mtp_r_ids"));
        d_r_w_       = static_cast<float*>(alloc_d((size_t) max_tasks * sizeof(float), "mtp_r_w"));
        d_l1_tasks_  = static_cast<M5L1Task*>(alloc_d((size_t) max_tasks * sizeof(M5L1Task), "mtp_l1_tasks"));
        d_lat_in_    = static_cast<float*>(alloc_d((size_t) B * params_.d_lat * sizeof(float), "mtp_lat_in"));
        d_lat_out_   = static_cast<float*>(alloc_d((size_t) B * params_.d_lat * sizeof(float), "mtp_lat_out"));
        d_lat_norm_  = static_cast<float*>(alloc_d((size_t) B * params_.d_lat * sizeof(float), "mtp_lat_norm"));
        d_l1_hid_    = static_cast<float*>(alloc_d((size_t) max_tasks * params_.f_exp * sizeof(float), "mtp_l1_hid"));
        d_l1_tout_   = static_cast<float*>(alloc_d((size_t) max_tasks * params_.d_lat * sizeof(float), "mtp_l1_tout"));
        d_z_         = static_cast<float*>(alloc_d((size_t) B * D * sizeof(float), "mtp_z"));
        d_logits_    = static_cast<float*>(alloc_d((size_t) proxy_vocab_ * sizeof(float), "mtp_logits"));
        d_argmax_part_ = static_cast<detail_m5_mtp::MtpArgmaxPartRes*>(alloc_d((size_t) kArgmaxParts * sizeof(detail_m5_mtp::MtpArgmaxPartRes), "mtp_argmax_part"));
        d_pos_       = static_cast<uint32_t*>(alloc_d(sizeof(uint32_t), "mtp_pos"));
        d_mtp_seq_   = static_cast<uint32_t*>(alloc_d(sizeof(uint32_t), "mtp_seq"));
        d_mtp_n_cold_ = static_cast<uint32_t*>(alloc_d(sizeof(uint32_t), "mtp_n_cold"));
        d_lat_cold_  = static_cast<float*>(alloc_d((size_t) params_.d_lat * sizeof(float), "mtp_lat_cold"));
        h_pin_res_   = sycl::malloc_host<detail_m5_mtp::MtpDraftArgmaxRes>(1u, *q_);
        h_pin_embd_  = sycl::malloc_host<float>(D, *q_);
        h_pin_kv_embd_ring_ = sycl::malloc_host<float>((size_t) kKvSyncRingSlots * B * D, *q_);
        h_pin_mtp_slot_ = sycl::malloc_host<M5DecodeSyncSlot>(1u, *q_);

        if (!d_embd_ || !d_h_ || !d_u_ || !d_x_ || !d_tmp_ || !d_r_ || !d_q_ || !d_k_ || !d_v_ ||
            !d_ik_ || !d_iq_ || !d_iw_ || !d_attn_o_ || !d_a_ || !d_scores_ || !d_topk_ids_ || !d_topk_cnt_ ||
            !d_sh_hid_ || !d_m_ || !d_rlog_ || !d_r_ids_ || !d_r_w_ || !d_l1_tasks_ || !d_lat_in_ ||
            !d_lat_out_ || !d_lat_norm_ || !d_l1_hid_ || !d_l1_tout_ || !d_z_ || !d_logits_ ||
            !d_argmax_part_ || !d_pos_ || !d_mtp_seq_ || !d_mtp_n_cold_ || !d_lat_cold_ ||
            !h_pin_res_ || !h_pin_embd_ || !h_pin_kv_embd_ring_ || !h_pin_mtp_slot_) {
            err = "M5MtpEngine: VRAM/Host OOM allocating scratch";
            shutdown();
            return false;
        }
        std::memset(h_pin_mtp_slot_, 0, sizeof(M5DecodeSyncSlot));
        mtp_step_seq_ = 0u;
        kv_ring_cursor_ = 0u;

        // Pre-allocate aligned Host scratch for Hybrid CPU Cold MoE (zero runtime heap allocs)
        const int max_w = (std::max)(1, (std::min)(cpu_threads_, (int) params_.n_expert_used));
        cold_hid_stride_ = ((size_t) params_.f_exp + 15u) & ~15ull;
        cold_acc_stride_ = ((size_t) params_.d_lat + 15u) & ~15ull;
        h_cold_hid_flat_.assign((size_t) max_w * cold_hid_stride_, 0.0f);
        h_cold_acc_flat_.assign((size_t) max_w * cold_acc_stride_, 0.0f);
        h_eager_ids_.assign(params_.n_expert_used, -1);
        h_eager_w_.assign(params_.n_expert_used, 0.0f);
        h_eager_lat_in_.assign(params_.d_lat, 0.0f);
        h_eager_lat_cold_.assign(params_.d_lat, 0.0f);

        initialized_ = true;
        return true;
    }

    void shutdown() noexcept {
        if (q_) {
            try { q_->wait(); } catch (...) {}
#if ARCHI_M5_HAS_SYCL_GRAPH
            draft_graphs_[0].reset();
            draft_graphs_[1].reset();
            hybrid_graphs_[0].reset();
            hybrid_graphs_[1].reset();
#endif
            kv_.free(*q_);
            split_scratch_.free(*q_);
            for (void* p : dev_allocs_) {
                if (p) { try { sycl::free(p, *q_); } catch (...) {} }
            }
            dev_allocs_.clear();
            if (h_pin_res_) { try { sycl::free(h_pin_res_, *q_); } catch (...) {} h_pin_res_ = nullptr; }
            if (h_pin_embd_) { try { sycl::free(h_pin_embd_, *q_); } catch (...) {} h_pin_embd_ = nullptr; }
            if (h_pin_kv_embd_ring_) { try { sycl::free(h_pin_kv_embd_ring_, *q_); } catch (...) {} h_pin_kv_embd_ring_ = nullptr; }
            if (h_pin_mtp_slot_) { try { sycl::free(h_pin_mtp_slot_, *q_); } catch (...) {} h_pin_mtp_slot_ = nullptr; }
            q_ = nullptr;
        }
        owned_mtp_.reset();
        raw_up_ptr_ = nullptr;
        raw_dn_ptr_ = nullptr;
        raw_up_exp_bytes_ = 0u;
        raw_dn_exp_bytes_ = 0u;
        d_proxy_tok_ids_ = nullptr;
        d_proxy_out_w_ = nullptr;
        d_proxy_out_scales_ = nullptr;
        d_argmax_part_ = nullptr;
        d_mtp_seq_ = nullptr;
        d_mtp_n_cold_ = nullptr;
        d_lat_cold_ = nullptr;
        slot_table_host_.clear();
        hot_rank_order_.clear();
        vram_bytes_ = 0u;
        initialized_ = false;
    }

    bool initialized() const noexcept { return initialized_; }
    const M5MtpParams& params() const noexcept { return params_; }
    uint32_t hot_slots() const noexcept { return hot_slots_; }
    uint32_t proxy_vocab() const noexcept { return proxy_vocab_; }
    uint64_t vram_bytes() const noexcept { return vram_bytes_; }
    const float* d_z_ptr() const noexcept { return d_z_; }
    const std::vector<int32_t>& slot_table_host() const noexcept { return slot_table_host_; }
    const std::vector<uint32_t>& hot_rank_order() const noexcept { return hot_rank_order_; }
    const M5DsaLayerKvCache& kv_cache() const noexcept { return kv_; }

    /// Run a single T==1 blk.40 forward step at position `pos` (reads `h_embd_in` and `d_h_in`, writes `d_z_` and
    /// optionally runs Full-262K output head + 2-stage parallel Argmax/Softmax).
    /// In `Hybrid` mode, evaluates GPU Hot-144 + CPU AVX-512 Cold complement (100% Full-512 blk.40 precision),
    /// overlapping CPU Cold completely behind GPU DSA Attention + SharedFFN via SYCL Command Graph doorbell!
    bool step_t1(const float* h_embd_in, const float* d_h_in, uint32_t pos,
                 bool run_head, int32_t& out_tok, float& out_qmax,
                 const ColdParallelFn& cold_dispatch = nullptr) {
        if (!initialized_ || pos >= max_ctx_) return false;
        const uint32_t D = params_.n_embd;
        std::memcpy(h_pin_embd_, h_embd_in, (size_t) D * sizeof(float));
        q_->memcpy(d_embd_, h_pin_embd_, (size_t) D * sizeof(float));
        if (d_h_in != d_h_) {
            q_->memcpy(d_h_, d_h_in, (size_t) D * sizeof(float));
        }

        const bool use_sparse = (pos + 1u > params_.idx_top_k);
        const bool do_hybrid = (moe_mode_ == M5MtpMoeMode::Hybrid) &&
                               (hot_slots_ < params_.n_expert) &&
                               (raw_up_ptr_ != nullptr) && (raw_dn_ptr_ != nullptr);
        bool ran_graph = false;

#if ARCHI_M5_HAS_SYCL_GRAPH
        if (use_graph_ && run_head) {
            const uint32_t gi = use_sparse ? 1u : 0u;
            if (do_hybrid && doorbell_ok_) {
                if (!hybrid_graphs_[gi].has_value()) {
                    record_hybrid_graph(gi, use_sparse);
                }
                if (hybrid_graphs_[gi].has_value()) {
                    ++mtp_step_seq_;
                    const uint32_t seq = mtp_step_seq_;
                    q_->memcpy(d_pos_, &pos, sizeof(uint32_t));
                    q_->memcpy(d_mtp_seq_, &seq, sizeof(uint32_t));
                    q_->ext_oneapi_graph(*hybrid_graphs_[gi]);

                    // Overlap: while GPU runs DSA 16x256 + SharedFFN + Hot-144, wait for router doorbell & run Cold 1..4
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
                    uint32_t spin = 0u;
                    bool timed_out = false;
                    while (true) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        const uint32_t rseq = *reinterpret_cast<const volatile uint32_t*>(&h_pin_mtp_slot_->route_seq);
                        if (rseq >= seq) break;
                        if ((++spin & 4095u) == 0u && std::chrono::steady_clock::now() >= deadline) {
                            timed_out = true;
                            break;
                        }
#if defined(_M_X64) || defined(__x86_64__)
                        _mm_pause();
#else
                        std::this_thread::yield();
#endif
                    }
                    if (!timed_out) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        const uint32_t nc = *reinterpret_cast<const volatile uint32_t*>(&h_pin_mtp_slot_->n_cold);
                        if (nc > 0u) {
                            run_mtp_cold_cpu(h_pin_mtp_slot_->cold_ids, h_pin_mtp_slot_->cold_w, nc,
                                             h_pin_mtp_slot_->lat_in, h_pin_mtp_slot_->lat_cold, cold_dispatch);
                            std::atomic_thread_fence(std::memory_order_release);
                            *reinterpret_cast<volatile uint32_t*>(&h_pin_mtp_slot_->done_seq) = seq;
                            std::atomic_thread_fence(std::memory_order_release);
                        }
                    }
                    q_->wait();
                    out_tok = h_pin_res_->tok;
                    out_qmax = h_pin_res_->q_max;
                    ran_graph = true;
                }
            } else if (!do_hybrid) {
                if (!draft_graphs_[gi].has_value()) {
                    record_draft_graph(gi, use_sparse);
                }
                if (draft_graphs_[gi].has_value()) {
                    q_->memcpy(d_pos_, &pos, sizeof(uint32_t));
                    q_->ext_oneapi_graph(*draft_graphs_[gi]);
                    q_->wait();
                    out_tok = h_pin_res_->tok;
                    out_qmax = h_pin_res_->q_max;
                    ran_graph = true;
                }
            }
        }
#endif
        if (!ran_graph) {
            if (do_hybrid) {
                enqueue_block_hybrid_eager(pos, use_sparse, cold_dispatch);
            } else {
                const bool renorm = (hot_slots_ < params_.n_expert);
                enqueue_block_partial(1u, pos, use_sparse, /*graph_t1=*/false, renorm);
            }
            if (run_head) {
                enqueue_head_argmax();
                q_->wait();
                out_tok = h_pin_res_->tok;
                out_qmax = h_pin_res_->q_max;
            } else {
                q_->wait();
            }
        }
        return true;
    }

    /// Stage B3: Async in-order lightweight KV-only sync for blk.40 (ONLY 5 projections + store_kv;
    /// ZERO Attention, ZERO SharedFFN, ZERO MoE, ZERO trailing `q_->wait()`!).
    /// Safe against host-buffer UAF via persistent 8-slot Pinned host ring `h_pin_kv_embd_ring_`.
    void enqueue_kv_only_sync(const float* h_embd_batch, const float* d_h_batch, uint32_t pos0, uint32_t T) {
        if (!initialized_ || T == 0u || pos0 + T > max_ctx_) return;
        const uint32_t D = params_.n_embd;
        uint32_t off = 0u;
        uint32_t chunks_this_call = 0u;
        while (off < T) {
            const uint32_t take = (std::min)(kMaxBatchT, T - off);
            if (chunks_this_call >= kKvSyncRingSlots) {
                // Only sync when a single huge Prefill batch wraps the entire 8-slot (256-tok) pinned ring
                q_->wait();
                chunks_this_call = 0u;
            }
            const uint32_t rslot = (kv_ring_cursor_++) % kKvSyncRingSlots;
            float* pin_dst = h_pin_kv_embd_ring_ + (size_t) rslot * kMaxBatchT * D;
            std::memcpy(pin_dst, h_embd_batch + (size_t) off * D, (size_t) take * D * sizeof(float));
            q_->memcpy(d_embd_, pin_dst, (size_t) take * D * sizeof(float));
            enqueue_kv_only(take, d_h_batch + (size_t) off * D, pos0 + off);
            off += take;
            ++chunks_this_call;
        }
    }

    /// Synchronize blk.40 DSA KV cache across a batch of `T` committed tokens (synchronous wrapper for unit tests).
    void sync_kv_batch(const float* h_embd_batch, const float* d_h_batch, uint32_t pos0, uint32_t T) {
        if (!initialized_ || T == 0u || pos0 + T > max_ctx_) return;
        enqueue_kv_only_sync(h_embd_batch, d_h_batch, pos0, T);
        q_->wait();
    }

private:
    inline void lin(const M5MtpDeviceTensor& w, const float* x, float* y,
                    uint32_t T, uint32_t N, uint32_t K, bool acc = false) {
        launch_m5_linear(*q_, w.ptr, w.gtype, x, y, T, N, K, K, N, acc, w.row_scales, nullptr);
    }

    void run_mtp_cold_cpu(const int32_t* cold_ids, const float* cold_w, uint32_t n_cold,
                          const float* lat_in, float* lat_cold_out,
                          const ColdParallelFn& cold_dispatch) {
        const uint32_t D_lat = params_.d_lat;
        const uint32_t F_exp = params_.f_exp;
        const uint32_t n_exp = params_.n_expert;
        const float cscale = params_.relu_clamp;
        std::memset(lat_cold_out, 0, (size_t) D_lat * sizeof(float));
        if (n_cold == 0u || !raw_up_ptr_ || !raw_dn_ptr_) return;

        const uint32_t max_w = (uint32_t) (h_cold_acc_flat_.size() / cold_acc_stride_);
        if (cold_dispatch && n_cold >= 2u && max_w >= 2u) {
            const uint32_t req_w = (std::min)(n_cold, max_w);
            int used_w = 1;
            cold_dispatch(req_w, [&](int tid, int nt) {
                if (tid == 0) used_w = nt;
                float* local_out = h_cold_acc_flat_.data() + (size_t) tid * cold_acc_stride_;
                float* hid = h_cold_hid_flat_.data() + (size_t) tid * cold_hid_stride_;
                std::memset(local_out, 0, (size_t) D_lat * sizeof(float));
                for (uint32_t i = (uint32_t) tid; i < n_cold; i += (uint32_t) nt) {
                    const int32_t eid = cold_ids[i];
                    if (eid < 0 || (uint32_t) eid >= n_exp) continue;
                    const uint8_t* up_p = raw_up_ptr_ + (size_t) eid * raw_up_exp_bytes_;
                    const uint8_t* dn_p = raw_dn_ptr_ + (size_t) eid * raw_dn_exp_bytes_;
                    archi_own::m5_cpu::m5_mxfp4_expert_ffn(
                        up_p, up_row_bytes_, dn_p, dn_row_bytes_,
                        lat_in, hid, local_out,
                        D_lat, F_exp, cold_w[i], cscale, /*accumulate=*/true);
                }
            });
            std::memcpy(lat_cold_out, h_cold_acc_flat_.data(), (size_t) D_lat * sizeof(float));
            for (int w = 1; w < used_w; ++w) {
                const float* src = h_cold_acc_flat_.data() + (size_t) w * cold_acc_stride_;
                for (uint32_t d = 0; d < D_lat; ++d) lat_cold_out[d] += src[d];
            }
        } else {
            float* hid = h_cold_hid_flat_.data();
            for (uint32_t i = 0; i < n_cold; ++i) {
                const int32_t eid = cold_ids[i];
                if (eid < 0 || (uint32_t) eid >= n_exp) continue;
                const uint8_t* up_p = raw_up_ptr_ + (size_t) eid * raw_up_exp_bytes_;
                const uint8_t* dn_p = raw_dn_ptr_ + (size_t) eid * raw_dn_exp_bytes_;
                archi_own::m5_cpu::m5_mxfp4_expert_ffn(
                    up_p, up_row_bytes_, dn_p, dn_row_bytes_,
                    lat_in, hid, lat_cold_out,
                    D_lat, F_exp, cold_w[i], cscale, /*accumulate=*/true);
            }
        }
    }

    void enqueue_kv_only(uint32_t T, const float* d_h_src, uint32_t pos0) {
        const uint32_t D = params_.n_embd;
        constexpr size_t wg = 256u;
        q_->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(32u), h);
            h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                           detail_m5_mtp::ConcatRmsNormKernel{
                               d_embd_, d_h_src, d_enorm_, d_hnorm_, d_u_, T, D, params_.rms_eps, smem});
        });
        lin(w_eh_proj_, d_u_, d_x_, T, D, 2u * D, false);
        launch_m5_rmsnorm(*q_, d_x_, d_attn_norm_, d_tmp_, T, D, params_.rms_eps);
        lin(w_k_, d_tmp_, d_k_, T, params_.head_dim, D, false);
        lin(w_v_, d_tmp_, d_v_, T, params_.head_dim, D, false);
        lin(w_idx_k_, d_x_, d_ik_, T, params_.idx_head_dim, D, false);
        launch_m5_layernorm(*q_, d_ik_, d_idx_k_norm_, d_idx_k_norm_b_, d_ik_, T, params_.idx_head_dim, params_.layer_norm_eps);
        launch_m5_dsa_store_kv(*q_, d_k_, d_v_, d_ik_, kv_, pos0, T);
    }

    void enqueue_dsa_and_shared(uint32_t T, uint32_t pos0, bool use_sparse, bool graph_t1) {
        const uint32_t D = params_.n_embd;
        const uint32_t qdim = params_.n_head * params_.head_dim;
        constexpr size_t wg = 256u;

        // 4. DSA_{16x256}(qkv=RMSNorm(x, attn_norm), idx_in=x, pos)
        launch_m5_rmsnorm(*q_, d_x_, d_attn_norm_, d_tmp_, T, D, params_.rms_eps);
        lin(w_q_, d_tmp_, d_q_, T, qdim, D, false);
        lin(w_k_, d_tmp_, d_k_, T, params_.head_dim, D, false);
        lin(w_v_, d_tmp_, d_v_, T, params_.head_dim, D, false);
        lin(w_idx_k_, d_x_, d_ik_, T, params_.idx_head_dim, D, false);
        launch_m5_layernorm(*q_, d_ik_, d_idx_k_norm_, d_idx_k_norm_b_, d_ik_, T, params_.idx_head_dim, params_.layer_norm_eps);

        if (graph_t1) {
            launch_m5_dsa_store_kv_t1_pos(*q_, d_k_, d_v_, d_ik_, kv_, d_pos_);
        } else {
            launch_m5_dsa_store_kv(*q_, d_k_, d_v_, d_ik_, kv_, pos0, T);
        }

        if (use_sparse) {
            launch_m5_layernorm(*q_, d_x_, d_idx_q_norm_, d_idx_q_norm_b_, d_tmp_, T, D, params_.layer_norm_eps);
            lin(w_idx_qb_, d_tmp_, d_iq_, T, params_.idx_n_head * params_.idx_head_dim, D, false);
            lin(w_idx_proj_, d_x_, d_iw_, T, params_.idx_n_head, D, false);
            if (graph_t1) {
                launch_m5_dsa_indexer_topk_t1_pos(*q_, d_iq_, d_iw_, kv_, d_scores_,
                                                  d_topk_ids_, d_topk_cnt_, d_pos_, max_ctx_,
                                                  params_.idx_n_head, params_.idx_top_k);
            } else {
                launch_m5_dsa_indexer_topk(*q_, d_iq_, d_iw_, kv_, d_scores_,
                                           d_topk_ids_, d_topk_cnt_, pos0, T,
                                           params_.idx_n_head, params_.idx_top_k);
            }
        }
        if (graph_t1) {
            launch_m5_dsa_attn_t1_pos(*q_, d_q_, kv_,
                                      use_sparse ? d_topk_ids_ : nullptr,
                                      use_sparse ? d_topk_cnt_ : nullptr,
                                      d_attn_o_, d_pos_, params_.n_head, &split_scratch_);
        } else {
            launch_m5_dsa_attn(*q_, d_q_, kv_,
                               use_sparse ? d_topk_ids_ : nullptr,
                               use_sparse ? d_topk_cnt_ : nullptr,
                               d_attn_o_, pos0, T, params_.n_head, params_.idx_top_k, &split_scratch_);
        }
        lin(w_o_, d_attn_o_, d_a_, T, D, qdim, false);

        // r = x + a
        const size_t gs_d = ((size_t) T * D + wg - 1u) / wg * wg;
        q_->submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs_d, wg),
                           detail_m5_mtp::Add2IntoKernel{d_x_, d_a_, d_r_, T * D});
        });

        // 6b. SharedFFN(RMSNorm(r, ffn_norm))
        launch_m5_rmsnorm(*q_, d_r_, d_ffn_norm_, d_tmp_, T, D, params_.rms_eps);
        lin(w_up_sh_, d_tmp_, d_sh_hid_, T, params_.f_shexp, D, false);
        launch_m5_clamped_sqrelu(*q_, d_sh_hid_, T * params_.f_shexp, params_.relu_clamp);
        lin(w_dn_sh_, d_sh_hid_, d_m_, T, D, params_.f_shexp, false);
    }

    /// Pure-GPU Partial-MoE path (with optional hit-weight renormalization; 0 CPU sync).
    void enqueue_block_partial(uint32_t T, uint32_t pos0, bool use_sparse, bool graph_t1, bool renorm_hits) {
        const uint32_t D = params_.n_embd;
        constexpr size_t wg = 256u;

        // 1-3. concat(RMSNorm(e), RMSNorm(h)) -> x = eh_proj(u)
        q_->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(32u), h);
            h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                           detail_m5_mtp::ConcatRmsNormKernel{
                               d_embd_, d_h_, d_enorm_, d_hnorm_, d_u_, T, D, params_.rms_eps, smem});
        });
        lin(w_eh_proj_, d_u_, d_x_, T, D, 2u * D, false);

        // 5-6a. Pre-Attn MoE Shortcut: x_route = RMSNorm(x, ffn_pre_exp_norm)
        launch_m5_rmsnorm(*q_, d_x_, d_ffn_pre_exp_norm_, d_tmp_, T, D, params_.rms_eps);
        lin(w_gate_, d_tmp_, d_rlog_, T, params_.n_expert, D, false);
        lin(w_lat_dn_, d_tmp_, d_lat_in_, T, params_.d_lat, D, false);
        launch_m5_router_topk_dispatch(*q_, d_rlog_, d_ffn_exp_probs_b_, d_slot_table_,
                                       d_r_ids_, d_r_w_, d_l1_tasks_,
                                       T, params_.n_expert, params_.n_expert_used,
                                       params_.router_bias_on_logits, params_.expert_weights_norm,
                                       params_.expert_weights_scale, renorm_hits);

        enqueue_dsa_and_shared(T, pos0, use_sparse, graph_t1);

        // 6c. Pure-GPU Hot-144 Routed MoE
        if (d_l1_pool_ && hot_slots_ > 0u) {
            launch_m5_l1_experts_fixed(*q_, d_l1_pool_, slot_stride_,
                                       up_row_bytes_, down_offset_, dn_row_bytes_,
                                       d_l1_tasks_, T, params_.n_expert_used,
                                       d_lat_in_, d_l1_hid_, d_l1_tout_, d_lat_out_,
                                       params_.d_lat, params_.f_exp, params_.relu_clamp);
            launch_m5_rmsnorm(*q_, d_lat_out_, d_ffn_routed_norm_, d_lat_norm_, T, params_.d_lat, params_.rms_eps);
            lin(w_lat_up_, d_lat_norm_, d_m_, T, D, params_.d_lat, /*acc=*/true);
        }

        // 7. z = RMSNorm(r + m, shared_head_norm)
        launch_m5_add(*q_, d_r_, d_m_, T * D);
        launch_m5_rmsnorm(*q_, d_r_, d_shared_head_norm_, d_z_, T, D, params_.rms_eps);
    }

    /// Hybrid Full-512 Graph-recordable path: rings CPU doorbell BEFORE DSA Attention so 0.15 ms CPU Cold
    /// completely hides behind GPU DSA 16x256 + SharedFFN + Hot-144!
    void enqueue_block_hybrid_doorbell(bool use_sparse) {
        const uint32_t D = params_.n_embd;
        constexpr size_t wg = 256u;

        // 1-3. concat(RMSNorm(e), RMSNorm(h)) -> x = eh_proj(u)
        q_->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(32u), h);
            h.parallel_for(sycl::nd_range<1>(wg, wg),
                           detail_m5_mtp::ConcatRmsNormKernel{
                               d_embd_, d_h_, d_enorm_, d_hnorm_, d_u_, 1u, D, params_.rms_eps, smem});
        });
        lin(w_eh_proj_, d_u_, d_x_, 1u, D, 2u * D, false);

        // 5-6a. Pre-Attn MoE Shortcut FIRST -> immediately wake CPU for Cold 1..4 experts!
        launch_m5_rmsnorm(*q_, d_x_, d_ffn_pre_exp_norm_, d_tmp_, 1u, D, params_.rms_eps);
        lin(w_gate_, d_tmp_, d_rlog_, 1u, params_.n_expert, D, false);
        lin(w_lat_dn_, d_tmp_, d_lat_in_, 1u, params_.d_lat, D, false);
        launch_m5_router_topk_doorbell_t1(
            *q_, d_rlog_, d_ffn_exp_probs_b_, d_slot_table_,
            d_lat_in_, d_l1_tasks_,
            h_pin_mtp_slot_, d_mtp_n_cold_, d_mtp_seq_,
            params_.n_expert, params_.n_expert_used, params_.d_lat,
            params_.router_bias_on_logits, params_.expert_weights_norm, params_.expert_weights_scale);

        // GPU executes DSA 16x256 + SharedFFN + Hot-144 MoE in parallel with CPU Cold!
        enqueue_dsa_and_shared(1u, 0u, use_sparse, /*graph_t1=*/true);

        if (d_l1_pool_ && hot_slots_ > 0u) {
            launch_m5_l1_experts_fixed(*q_, d_l1_pool_, slot_stride_,
                                       up_row_bytes_, down_offset_, dn_row_bytes_,
                                       d_l1_tasks_, 1u, params_.n_expert_used,
                                       d_lat_in_, d_l1_hid_, d_l1_tout_, d_lat_out_,
                                       params_.d_lat, params_.f_exp, params_.relu_clamp);
        } else {
            q_->memset(d_lat_out_, 0, (size_t) params_.d_lat * sizeof(float));
        }

        // Wait for CPU Cold (already finished behind DSA+SharedFFN!) & accumulate into d_lat_out_
        launch_m5_wait_and_add_cold_t1(*q_, h_pin_mtp_slot_, d_mtp_n_cold_, d_mtp_seq_, d_lat_out_, params_.d_lat);
        launch_m5_rmsnorm(*q_, d_lat_out_, d_ffn_routed_norm_, d_lat_norm_, 1u, params_.d_lat, params_.rms_eps);
        lin(w_lat_up_, d_lat_norm_, d_m_, 1u, D, params_.d_lat, /*acc=*/true);

        // 7. z = RMSNorm(r + m, shared_head_norm)
        launch_m5_add(*q_, d_r_, d_m_, D);
        launch_m5_rmsnorm(*q_, d_r_, d_shared_head_norm_, d_z_, 1u, D, params_.rms_eps);
    }

    /// Hybrid Full-512 Eager fallback (used when `use_graph_ == false` or `!doorbell_ok_`, e.g., unit tests).
    void enqueue_block_hybrid_eager(uint32_t pos0, bool use_sparse, const ColdParallelFn& cold_dispatch) {
        const uint32_t D = params_.n_embd;
        const uint32_t D_lat = params_.d_lat;
        const uint32_t K = params_.n_expert_used;
        constexpr size_t wg = 256u;

        q_->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(32u), h);
            h.parallel_for(sycl::nd_range<1>(wg, wg),
                           detail_m5_mtp::ConcatRmsNormKernel{
                               d_embd_, d_h_, d_enorm_, d_hnorm_, d_u_, 1u, D, params_.rms_eps, smem});
        });
        lin(w_eh_proj_, d_u_, d_x_, 1u, D, 2u * D, false);

        launch_m5_rmsnorm(*q_, d_x_, d_ffn_pre_exp_norm_, d_tmp_, 1u, D, params_.rms_eps);
        lin(w_gate_, d_tmp_, d_rlog_, 1u, params_.n_expert, D, false);
        lin(w_lat_dn_, d_tmp_, d_lat_in_, 1u, D_lat, D, false);
        launch_m5_router_topk_dispatch(*q_, d_rlog_, d_ffn_exp_probs_b_, d_slot_table_,
                                       d_r_ids_, d_r_w_, d_l1_tasks_,
                                       1u, params_.n_expert, K,
                                       params_.router_bias_on_logits, params_.expert_weights_norm,
                                       params_.expert_weights_scale, /*renorm_hits=*/false);

        q_->memcpy(h_eager_ids_.data(), d_r_ids_, (size_t) K * sizeof(int32_t));
        q_->memcpy(h_eager_w_.data(), d_r_w_, (size_t) K * sizeof(float));
        auto ev_lat = q_->memcpy(h_eager_lat_in_.data(), d_lat_in_, (size_t) D_lat * sizeof(float));

        enqueue_dsa_and_shared(1u, pos0, use_sparse, /*graph_t1=*/false);
        if (d_l1_pool_ && hot_slots_ > 0u) {
            launch_m5_l1_experts_fixed(*q_, d_l1_pool_, slot_stride_,
                                       up_row_bytes_, down_offset_, dn_row_bytes_,
                                       d_l1_tasks_, 1u, K,
                                       d_lat_in_, d_l1_hid_, d_l1_tout_, d_lat_out_,
                                       D_lat, params_.f_exp, params_.relu_clamp);
        } else {
            q_->memset(d_lat_out_, 0, (size_t) D_lat * sizeof(float));
        }

        ev_lat.wait();
        int32_t c_ids[kM5MaxDoorbellTopK];
        float c_w[kM5MaxDoorbellTopK];
        uint32_t nc = 0u;
        for (uint32_t k = 0; k < K; ++k) {
            const int32_t eid = h_eager_ids_[k];
            const bool is_hot = (eid >= 0 && (uint32_t) eid < params_.n_expert && slot_table_host_[(size_t) eid] >= 0);
            if (!is_hot && nc < kM5MaxDoorbellTopK) {
                c_ids[nc] = eid;
                c_w[nc] = h_eager_w_[k];
                ++nc;
            }
        }
        if (nc > 0u) {
            run_mtp_cold_cpu(c_ids, c_w, nc, h_eager_lat_in_.data(), h_eager_lat_cold_.data(), cold_dispatch);
            q_->memcpy(d_lat_cold_, h_eager_lat_cold_.data(), (size_t) D_lat * sizeof(float));
            launch_m5_add(*q_, d_lat_out_, d_lat_cold_, D_lat);
        }
        launch_m5_rmsnorm(*q_, d_lat_out_, d_ffn_routed_norm_, d_lat_norm_, 1u, D_lat, params_.rms_eps);
        lin(w_lat_up_, d_lat_norm_, d_m_, 1u, D, D_lat, /*acc=*/true);

        launch_m5_add(*q_, d_r_, d_m_, D);
        launch_m5_rmsnorm(*q_, d_r_, d_shared_head_norm_, d_z_, 1u, D, params_.rms_eps);
    }

    void enqueue_head_argmax() {
        const uint32_t D = params_.n_embd;
        const void* head_w = (d_proxy_out_w_ != nullptr) ? d_proxy_out_w_ : main_out_ptr_;
        const float* head_sc = (d_proxy_out_w_ != nullptr) ? d_proxy_out_scales_ : main_out_scales_;
        launch_m5_linear(*q_, head_w, main_out_gtype_, d_z_, d_logits_,
                         1u, proxy_vocab_, D, D, proxy_vocab_, false, head_sc, nullptr);
        constexpr size_t wg1 = 256u;
        q_->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_val(sycl::range<1>(16u), h);
            sycl::local_accessor<int32_t, 1> sm_id(sycl::range<1>(16u), h);
            h.parallel_for(sycl::nd_range<1>((size_t) kArgmaxParts * wg1, wg1),
                           detail_m5_mtp::MtpArgmaxSoftmaxPartKernel{
                               d_logits_, proxy_vocab_, kArgmaxParts, d_argmax_part_, sm_val, sm_id});
        });
        constexpr size_t wg2 = 64u;
        q_->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_val(sycl::range<1>(4u), h);
            sycl::local_accessor<int32_t, 1> sm_id(sycl::range<1>(4u), h);
            h.parallel_for(sycl::nd_range<1>(wg2, wg2),
                           detail_m5_mtp::MtpArgmaxSoftmaxFinalKernel{
                               d_argmax_part_, kArgmaxParts, d_proxy_tok_ids_, h_pin_res_, sm_val, sm_id});
        });
    }

    void record_draft_graph(uint32_t gi, bool use_sparse) {
#if ARCHI_M5_HAS_SYCL_GRAPH
        namespace sx = sycl::ext::oneapi::experimental;
        bool recording = false;
        try {
            q_->wait();
            sx::command_graph<sx::graph_state::modifiable> g(q_->get_context(), q_->get_device());
            g.begin_recording(*q_);
            recording = true;
            const bool renorm = (hot_slots_ < params_.n_expert);
            enqueue_block_partial(1u, 0u, use_sparse, /*graph_t1=*/true, renorm);
            enqueue_head_argmax();
            g.end_recording(*q_);
            recording = false;
            draft_graphs_[gi].emplace(g.finalize());
        } catch (...) {
            if (recording) {
                try {
                    sx::command_graph<sx::graph_state::modifiable> dummy(q_->get_context(), q_->get_device());
                    dummy.end_recording(*q_);
                } catch (...) {}
            }
            draft_graphs_[gi].reset();
            use_graph_ = false;
        }
#else
        (void) gi; (void) use_sparse;
#endif
    }

    void record_hybrid_graph(uint32_t gi, bool use_sparse) {
#if ARCHI_M5_HAS_SYCL_GRAPH
        namespace sx = sycl::ext::oneapi::experimental;
        bool recording = false;
        try {
            q_->wait();
            sx::command_graph<sx::graph_state::modifiable> g(q_->get_context(), q_->get_device());
            g.begin_recording(*q_);
            recording = true;
            enqueue_block_hybrid_doorbell(use_sparse);
            enqueue_head_argmax();
            g.end_recording(*q_);
            recording = false;
            hybrid_graphs_[gi].emplace(g.finalize());
        } catch (...) {
            if (recording) {
                try {
                    sx::command_graph<sx::graph_state::modifiable> dummy(q_->get_context(), q_->get_device());
                    dummy.end_recording(*q_);
                } catch (...) {}
            }
            hybrid_graphs_[gi].reset();
            doorbell_ok_ = false;
        }
#else
        (void) gi; (void) use_sparse;
#endif
    }

    bool initialized_ = false;
    sycl::queue* q_ = nullptr;
    std::unique_ptr<M5MtpGgufModel> owned_mtp_;
    M5MtpParams params_{};
    uint32_t max_ctx_ = 0u;
    uint32_t hot_slots_ = 0u;
    uint32_t main_vocab_size_ = 0u;
    uint32_t proxy_vocab_ = 0u;
    bool use_graph_ = true;
    bool doorbell_ok_ = false;
    int cpu_threads_ = 8;
    M5MtpMoeMode moe_mode_ = M5MtpMoeMode::Hybrid;
    uint64_t vram_bytes_ = 0u;
    std::vector<void*> dev_allocs_;

    // Zero-copy Host mmap pointers for Hybrid Full-512 CPU Cold MoE
    const uint8_t* raw_up_ptr_ = nullptr;
    const uint8_t* raw_dn_ptr_ = nullptr;
    size_t raw_up_exp_bytes_ = 0u;
    size_t raw_dn_exp_bytes_ = 0u;
    std::vector<int32_t> slot_table_host_;
    std::vector<uint32_t> hot_rank_order_;

    // Shared main output head (Full-262K 0 B extra weight, or safe remapped proxy subset)
    const void* main_out_ptr_ = nullptr;
    const float* main_out_scales_ = nullptr;
    uint32_t main_out_gtype_ = 0u;
    int32_t* d_proxy_tok_ids_ = nullptr;
    void* d_proxy_out_w_ = nullptr;
    float* d_proxy_out_scales_ = nullptr;

    // blk.40 weights
    float *d_enorm_ = nullptr, *d_hnorm_ = nullptr, *d_shared_head_norm_ = nullptr;
    float *d_attn_norm_ = nullptr, *d_idx_q_norm_ = nullptr, *d_idx_q_norm_b_ = nullptr;
    float *d_idx_k_norm_ = nullptr, *d_idx_k_norm_b_ = nullptr;
    float *d_ffn_norm_ = nullptr, *d_ffn_pre_exp_norm_ = nullptr, *d_ffn_exp_probs_b_ = nullptr, *d_ffn_routed_norm_ = nullptr;
    M5MtpDeviceTensor w_eh_proj_{}, w_q_{}, w_k_{}, w_v_{}, w_o_{};
    M5MtpDeviceTensor w_idx_qb_{}, w_idx_k_{}, w_idx_proj_{};
    M5MtpDeviceTensor w_up_sh_{}, w_dn_sh_{}, w_gate_{}, w_lat_dn_{}, w_lat_up_{};

    // Bias-ranked Hot-144 MXFP4 pool
    uint8_t* d_l1_pool_ = nullptr;
    int32_t* d_slot_table_ = nullptr;
    size_t up_row_bytes_ = 0u, dn_row_bytes_ = 0u, down_offset_ = 0u, slot_stride_ = 0u;

    // DSA KV & scratch
    M5DsaLayerKvCache kv_{};
    M5DsaSplitScratch split_scratch_{};
    float *d_embd_ = nullptr, *d_h_ = nullptr, *d_u_ = nullptr, *d_x_ = nullptr, *d_tmp_ = nullptr, *d_r_ = nullptr;
    float *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr, *d_ik_ = nullptr, *d_iq_ = nullptr, *d_iw_ = nullptr;
    float *d_attn_o_ = nullptr, *d_a_ = nullptr, *d_scores_ = nullptr;
    int32_t *d_topk_ids_ = nullptr, *d_topk_cnt_ = nullptr;
    float *d_sh_hid_ = nullptr, *d_m_ = nullptr, *d_rlog_ = nullptr;
    int32_t* d_r_ids_ = nullptr;
    float* d_r_w_ = nullptr;
    M5L1Task* d_l1_tasks_ = nullptr;
    float *d_lat_in_ = nullptr, *d_lat_out_ = nullptr, *d_lat_cold_ = nullptr, *d_lat_norm_ = nullptr;
    float *d_l1_hid_ = nullptr, *d_l1_tout_ = nullptr, *d_z_ = nullptr, *d_logits_ = nullptr;
    detail_m5_mtp::MtpArgmaxPartRes* d_argmax_part_ = nullptr;
    uint32_t* d_pos_ = nullptr;
    uint32_t* d_mtp_seq_ = nullptr;
    uint32_t* d_mtp_n_cold_ = nullptr;
    detail_m5_mtp::MtpDraftArgmaxRes* h_pin_res_ = nullptr;
    float* h_pin_embd_ = nullptr;
    float* h_pin_kv_embd_ring_ = nullptr;
    M5DecodeSyncSlot* h_pin_mtp_slot_ = nullptr;
    uint32_t mtp_step_seq_ = 0u;
    uint32_t kv_ring_cursor_ = 0u;

    // Host scratch for Hybrid CPU Cold MoE
    size_t cold_hid_stride_ = 0u;
    size_t cold_acc_stride_ = 0u;
    std::vector<float> h_cold_hid_flat_;
    std::vector<float> h_cold_acc_flat_;
    std::vector<int32_t> h_eager_ids_;
    std::vector<float> h_eager_w_;
    std::vector<float> h_eager_lat_in_;
    std::vector<float> h_eager_lat_cold_;
#if ARCHI_M5_HAS_SYCL_GRAPH
    std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> draft_graphs_[2];
    std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> hybrid_graphs_[2];
#endif
};

#endif  // SYCL_LANGUAGE_VERSION

}  // namespace archi_own::m5_mtp
