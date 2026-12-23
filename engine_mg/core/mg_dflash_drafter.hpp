// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/core/mg_dflash_drafter.hpp - GPU-resident 5-layer DFlash-2 non-causal block-diffusion
// drafter with 2048-slot SWA KV ring, atomic truncate_to(n_past), grouped 2-tap dynamic conv,
// and device-side Top-16 Pairwise Path Selector for ArcHitecture-MG.
//
// Shares the target Muse Glimmer 1.5 engine's:
//   * in-order SYCL queue
//   * token_embd (host mmap lookup, NO embedding RMSNorm per DFlash-2 spec)
//   * output_head (`lm_head` Q4_K weight in VRAM, executed only for positions 1..K)
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#ifndef ARCHI_MG_HAS_SYCL_GRAPH
#  if defined(SYCL_EXT_ONEAPI_GRAPH) && SYCL_EXT_ONEAPI_GRAPH
#    define ARCHI_MG_HAS_SYCL_GRAPH 1
#  else
#    define ARCHI_MG_HAS_SYCL_GRAPH 0
#  endif
#endif

#include "architec_mg/mg_dflash_config.hpp"
#include "../kernels/mg_quant_kernels.hpp"
#include "../kernels/mg_attn_ops.hpp"
#include "../kernels/mg_dflash_kernels.hpp"

namespace archi_mg {

struct MgDFlashDevMatrix {
    uint8_t* ptr = nullptr;
    uint32_t gtype = 0u;
    uint32_t N = 0u;
    uint32_t K = 0u;
    size_t nbytes = 0u;
};

struct MgDFlashDevLayer {
    float* attn_norm = nullptr;
    float* attn_conv_base = nullptr;
    MgDFlashDevMatrix attn_conv_proj{};
    MgDFlashDevMatrix wq{}, wk{}, wv{}, wo{};
    float* attn_q_norm = nullptr;
    float* attn_k_norm = nullptr;

    float* ffn_norm = nullptr;
    float* ffn_conv_base = nullptr;
    MgDFlashDevMatrix ffn_conv_proj{};
    MgDFlashDevMatrix ffn_gate{}, ffn_up{}, ffn_down{};
};

class MgDFlashDrafter {
public:
    static constexpr uint32_t kMaxDraftBlock = kMgDFlashMaxVerifyM; // 16 (1 anchor + max K=15)
    static constexpr uint32_t kMaxInjectChunk = 64u;                // cap per-call tap inject chunk

    MgDFlashDrafter() = default;
    ~MgDFlashDrafter() { release(); }
    MgDFlashDrafter(const MgDFlashDrafter&) = delete;
    MgDFlashDrafter& operator=(const MgDFlashDrafter&) = delete;

    bool load(sycl::queue& q, const std::string& gguf_path, const MgModelConfig& target_cfg, std::string& err,
              bool release_mmap_after_upload = false) {
        release();
        q_ = &q;
        if (!model_.load(gguf_path, target_cfg, err)) {
            q_ = nullptr;
            return false;
        }
        const auto& df = model_.config();

        auto up_f32 = [&](const MgTensorView& tv, float*& dst) -> bool {
            std::vector<float> tmp;
            if (!MgDFlashGgufModel::extract_f32_all(tv, tmp)) {
                err = "dflash failed extract f32: " + tv.name;
                return false;
            }
            dst = sycl::malloc_device<float>(tmp.size(), q);
            if (!dst) { err = "dflash OOM allocating " + tv.name; return false; }
            q.memcpy(dst, tmp.data(), tmp.size() * sizeof(float)).wait();
            vram_bytes_ += tmp.size() * sizeof(float);
            return true;
        };
        auto up_mat = [&](const MgTensorView& tv, MgDFlashDevMatrix& dst) -> bool {
            dst.ptr = sycl::malloc_device<uint8_t>(tv.nbytes, q);
            if (!dst.ptr) { err = "dflash OOM allocating " + tv.name; return false; }
            dst.gtype = tv.gtype;
            dst.K = static_cast<uint32_t>(tv.ne[0]);
            dst.N = static_cast<uint32_t>(tv.ne[1]);
            dst.nbytes = tv.nbytes;
            q.memcpy(dst.ptr, tv.data, tv.nbytes);
            vram_bytes_ += tv.nbytes;
            return true;
        };
        auto up_bf16 = [&](const MgTensorView& tv, uint16_t*& dst) -> bool {
            const size_t numel = static_cast<size_t>(tv.numel());
            dst = sycl::malloc_device<uint16_t>(numel, q);
            if (!dst) { err = "dflash OOM allocating bf16 " + tv.name; return false; }
            if (tv.gtype == kMgGgmlBF16) {
                q.memcpy(dst, tv.data, numel * sizeof(uint16_t));
            } else {
                std::vector<float> tmp;
                if (!MgDFlashGgufModel::extract_f32_all(tv, tmp)) { err = "dflash extract bf16 fail"; return false; }
                std::vector<uint16_t> b16(numel);
                for (size_t i = 0u; i < numel; ++i) b16[i] = f32_to_bf16_rne(tmp[i]);
                q.memcpy(dst, b16.data(), numel * sizeof(uint16_t)).wait();
            }
            vram_bytes_ += numel * sizeof(uint16_t);
            return true;
        };

        try {
            if (!up_mat(model_.fc(), d_fc_) ||
                !up_f32(model_.enc_output_norm(), d_enc_output_norm_) ||
                !up_f32(model_.output_norm(), d_output_norm_) ||
                !up_mat(model_.selector_hidden(), d_sel_hidden_) ||
                !up_bf16(model_.selector_prev(), d_sel_prev_) ||
                !up_bf16(model_.selector_next(), d_sel_next_)) {
                release();
                return false;
            }

            dev_layers_.resize(df.num_layers);
            for (uint32_t il = 0u; il < df.num_layers; ++il) {
                const auto& HL = model_.layers()[il];
                auto& DL = dev_layers_[il];
                if (!up_f32(HL.attn_norm, DL.attn_norm) ||
                    !up_f32(HL.attn_conv_base, DL.attn_conv_base) ||
                    !up_mat(HL.attn_conv_proj, DL.attn_conv_proj) ||
                    !up_mat(HL.attn_q, DL.wq) ||
                    !up_mat(HL.attn_k, DL.wk) ||
                    !up_mat(HL.attn_v, DL.wv) ||
                    !up_mat(HL.attn_output, DL.wo) ||
                    !up_f32(HL.attn_q_norm, DL.attn_q_norm) ||
                    !up_f32(HL.attn_k_norm, DL.attn_k_norm) ||
                    !up_f32(HL.ffn_norm, DL.ffn_norm) ||
                    !up_f32(HL.ffn_conv_base, DL.ffn_conv_base) ||
                    !up_mat(HL.ffn_conv_proj, DL.ffn_conv_proj) ||
                    !up_mat(HL.ffn_gate, DL.ffn_gate) ||
                    !up_mat(HL.ffn_up, DL.ffn_up) ||
                    !up_mat(HL.ffn_down, DL.ffn_down)) {
                    release();
                    return false;
                }
            }

            // 5-layer SWA KV ring: sliding_window + kMaxInjectChunk physical slots
            kv_cap_ = df.sliding_window + kMaxInjectChunk;
            const size_t kv_layer_elems = static_cast<size_t>(kv_cap_) * df.kv_dim();
            const size_t kv_total_elems = static_cast<size_t>(df.num_layers) * kv_layer_elems;
            d_kv_k_ = sycl::malloc_device<sycl::half>(kv_total_elems, q);
            d_kv_v_ = sycl::malloc_device<sycl::half>(kv_total_elems, q);
            if (!d_kv_k_ || !d_kv_v_) { err = "dflash OOM allocating 5-layer SWA KV ring"; release(); return false; }
            q.memset(d_kv_k_, 0, kv_total_elems * sizeof(sycl::half));
            q.memset(d_kv_v_, 0, kv_total_elems * sizeof(sycl::half));
            kv_bytes_ = 2ull * kv_total_elems * sizeof(sycl::half);
            vram_bytes_ += kv_bytes_;

            // Workspace allocations (sized for kMaxInjectChunk inject & kMaxDraftBlock=8 draft)
            const size_t D = df.hidden_size;
            const size_t FF = df.intermediate_size;
            const size_t QD = df.q_dim();
            const size_t KVD = df.kv_dim();
            const size_t C = kMaxInjectChunk;
            const size_t B = kMaxDraftBlock;
            const size_t enc_in = static_cast<size_t>(df.n_taps()) * D;
            const size_t max_k_dim = (std::max)(enc_in, (std::max)(FF, (std::max)(D, QD)));

            d_inj_h_   = sycl::malloc_device<float>(C * D, q);
            d_inj_k_   = sycl::malloc_device<float>(C * KVD, q);
            d_inj_v_   = sycl::malloc_device<float>(C * KVD, q);

            d_x_       = sycl::malloc_device<float>(B * D, q);
            d_norm_    = sycl::malloc_device<float>(B * D, q);
            d_conv_in_ = sycl::malloc_device<float>(B * D, q);
            d_conv_dyn_= sycl::malloc_device<float>(B * df.conv_proj_dim(), q);
            d_q_       = sycl::malloc_device<float>(B * QD, q);
            d_k_       = sycl::malloc_device<float>(B * KVD, q);
            d_v_       = sycl::malloc_device<float>(B * KVD, q);
            d_attn_o_  = sycl::malloc_device<float>(B * QD, q);
            d_proj_    = sycl::malloc_device<float>(B * D, q);
            d_ffn_g_   = sycl::malloc_device<float>(B * FF, q);
            d_ffn_u_   = sycl::malloc_device<float>(B * FF, q);
            d_ffn_h_   = sycl::malloc_device<float>(B * FF, q);
            d_logits_  = sycl::malloc_device<float>(kMgDFlashMaxDraftK * df.vocab_size, q);
            d_sel_gate_= sycl::malloc_device<float>(kMgDFlashMaxDraftK * df.selector_rank, q);
            d_cand_ids_= sycl::malloc_device<int32_t>(kMgDFlashMaxDraftK * df.selector_top_k, q);
            d_cand_un_ = sycl::malloc_device<float>(kMgDFlashMaxDraftK * df.selector_top_k, q);
            d_draft_id_= sycl::malloc_device<int32_t>(kMgDFlashMaxDraftK, q);
            d_sel_sc_  = sycl::malloc_device<float>(kMgDFlashMaxDraftK * df.selector_top_k, q);
            d_topk_part_ids_  = sycl::malloc_device<int32_t>(kMgDFlashMaxDraftK * kTopKParts * df.selector_top_k, q);
            d_topk_part_vals_ = sycl::malloc_device<float>(kMgDFlashMaxDraftK * kTopKParts * df.selector_top_k, q);
            const bool has_i8_xmx = kernels::detail_mg_q::mg_device_supports_int8_xmx_cached(q.get_device());
            const size_t q81_toks = has_i8_xmx ? 16u : static_cast<size_t>(C);
            d_q81_     = sycl::malloc_device<kernels::detail_mg_q::MgQ81Block>(q81_toks * ((max_k_dim + 31u) / 32u), q);
            d_ggml_q81_= sycl::malloc_device<own::iq_ggml::block_q8_1>(static_cast<size_t>(kMgDFlashMaxDraftK) * ((D + 31u) / 32u), q);
            d_q8_qs_   = sycl::malloc_device<int8_t>(static_cast<size_t>(C) * max_k_dim, q);
            d_q8_ds_   = sycl::malloc_device<sycl::half2>(static_cast<size_t>(C) * ((max_k_dim + 31u) / 32u), q);
            d_x_bf16_  = sycl::malloc_device<uint16_t>(B * D, q);
            d_pos0_    = sycl::malloc_device<uint32_t>(1u, q);
            d_ctx_len_ = sycl::malloc_device<uint32_t>(1u, q);
            d_anchor_  = sycl::malloc_device<int32_t>(1u, q);
            d_temp_    = sycl::malloc_device<float>(1u, q);
            d_seed_    = sycl::malloc_device<uint64_t>(1u, q);

            h_pin_emb_   = sycl::malloc_host<float>(B * D, q);
            h_pin_draft_ = sycl::malloc_host<int32_t>(kMgDFlashMaxDraftK, q);
            h_pin_cids_  = sycl::malloc_host<int32_t>(kMgDFlashMaxDraftK * df.selector_top_k, q);
            h_pin_csc_   = sycl::malloc_host<float>(kMgDFlashMaxDraftK * df.selector_top_k, q);

            if (!d_inj_h_ || !d_inj_k_ || !d_inj_v_ || !d_x_ || !d_norm_ || !d_conv_in_ || !d_conv_dyn_ ||
                !d_q_ || !d_k_ || !d_v_ || !d_attn_o_ || !d_proj_ || !d_ffn_g_ || !d_ffn_u_ || !d_ffn_h_ ||
                !d_logits_ || !d_sel_gate_ || !d_cand_ids_ || !d_cand_un_ || !d_draft_id_ || !d_sel_sc_ ||
                !d_topk_part_ids_ || !d_topk_part_vals_ ||
                !d_q81_ || !d_ggml_q81_ || !d_q8_qs_ || !d_q8_ds_ ||
                !d_x_bf16_ || !d_pos0_ || !d_ctx_len_ || !d_anchor_ || !d_temp_ || !d_seed_ ||
                !h_pin_emb_ || !h_pin_draft_ || !h_pin_cids_ || !h_pin_csc_) {
                err = "dflash OOM allocating workspace";
                release();
                return false;
            }
            q.wait();
            if (release_mmap_after_upload) {
                model_.release_mmap_keep_config();
            }
        } catch (const std::exception& ex) {
            err = std::string("dflash load exception: ") + ex.what();
            release();
            return false;
        }

        n_past_ = 0u;
        loaded_ = true;
        return true;
    }

    void release() noexcept {
        if (q_) {
            try { q_->wait(); } catch (...) {}
            auto sfree = [&](auto*& p) {
                if (p) { try { sycl::free(p, *q_); } catch (...) {} p = nullptr; }
            };
            sfree(d_fc_.ptr);
            sfree(d_enc_output_norm_);
            sfree(d_output_norm_);
            sfree(d_sel_hidden_.ptr);
            sfree(d_sel_prev_);
            sfree(d_sel_next_);
            for (auto& L : dev_layers_) {
                sfree(L.attn_norm);
                sfree(L.attn_conv_base);
                sfree(L.attn_conv_proj.ptr);
                sfree(L.wq.ptr);
                sfree(L.wk.ptr);
                sfree(L.wv.ptr);
                sfree(L.wo.ptr);
                sfree(L.attn_q_norm);
                sfree(L.attn_k_norm);
                sfree(L.ffn_norm);
                sfree(L.ffn_conv_base);
                sfree(L.ffn_conv_proj.ptr);
                sfree(L.ffn_gate.ptr);
                sfree(L.ffn_up.ptr);
                sfree(L.ffn_down.ptr);
            }
            dev_layers_.clear();
            sfree(d_kv_k_);
            sfree(d_kv_v_);
            sfree(d_inj_h_);
            sfree(d_inj_k_);
            sfree(d_inj_v_);
            sfree(d_x_);
            sfree(d_norm_);
            sfree(d_conv_in_);
            sfree(d_conv_dyn_);
            sfree(d_q_);
            sfree(d_k_);
            sfree(d_v_);
            sfree(d_attn_o_);
            sfree(d_proj_);
            sfree(d_ffn_g_);
            sfree(d_ffn_u_);
            sfree(d_ffn_h_);
            sfree(d_logits_);
            sfree(d_sel_gate_);
            sfree(d_cand_ids_);
            sfree(d_cand_un_);
            sfree(d_draft_id_);
            sfree(d_sel_sc_);
            sfree(d_topk_part_ids_);
            sfree(d_topk_part_vals_);
            sfree(d_q81_);
            sfree(d_ggml_q81_);
            sfree(d_q8_qs_);
            sfree(d_q8_ds_);
            mask_emb_cached_ = false;
            h_mask_emb_.clear();
            sfree(d_x_bf16_);
            sfree(d_pos0_);
            sfree(d_ctx_len_);
            sfree(d_anchor_);
            sfree(d_temp_);
            sfree(d_seed_);
            sfree(h_pin_emb_);
            sfree(h_pin_draft_);
            sfree(h_pin_cids_);
            sfree(h_pin_csc_);
#if ARCHI_MG_HAS_SYCL_GRAPH
            draft_graph_k4_.reset();
            draft_graph_k7_.reset();
            draft_graph_k15_.reset();
#endif
            graph_lm_head_ptr_ = nullptr;
            draft_graph_usable_ = true;
        }
        model_.close();
        q_ = nullptr;
        vram_bytes_ = 0u;
        kv_bytes_ = 0u;
        kv_cap_ = 0u;
        n_past_ = 0u;
        loaded_ = false;
    }

    bool is_loaded() const noexcept { return loaded_; }
    const MgDFlashConfig& config() const noexcept { return model_.config(); }
    uint32_t n_past() const noexcept { return n_past_; }
    uint64_t vram_bytes() const noexcept { return vram_bytes_; }
    size_t host_mapped_bytes() const noexcept { return model_.mapped_bytes(); }
    uint64_t kv_bytes() const noexcept { return kv_bytes_; }

    /// Atomically resets DFlash-2 5-layer KV ring watermark (synchronized with target KV reset).
    void reset_kv() noexcept { n_past_ = 0u; }

    /// Atomically truncates DFlash-2 5-layer KV ring extent to `new_past`.
    bool truncate_kv(uint32_t new_past) noexcept {
        if (new_past > n_past_) return false;
        n_past_ = new_past;
        return true;
    }

    /// Projects concatenated 5-layer target taps `[n_tok, n_taps * D]` into DFlash-2 5-layer SWA KV ring
    /// at positions `[pos0 .. pos0 + n_tok - 1]`. Automatically chunks if `n_tok > kMaxInjectChunk`.
    bool inject_taps(const float* d_taps_concat, uint32_t n_tok, uint32_t pos0, std::string& err) {
        if (!loaded_ || !q_ || !d_taps_concat || n_tok == 0u) return true;
        const auto& df = model_.config();
        const uint32_t D = df.hidden_size;
        const uint32_t enc_in = df.n_taps() * D;
        const uint32_t KVD = df.kv_dim();
        const size_t kv_layer_elems = static_cast<size_t>(kv_cap_) * KVD;

        // If injecting a long prefill (> sliding_window), only the last `sliding_window` positions are reachable!
        uint32_t skip = 0u;
        if (n_tok > df.sliding_window) {
            skip = n_tok - df.sliding_window;
        }
        uint32_t done = skip;
        while (done < n_tok) {
            const uint32_t tc = (std::min)(kMaxInjectChunk, n_tok - done);
            const uint32_t p0 = pos0 + done;
            const float* t_src = d_taps_concat + static_cast<size_t>(done) * enc_in;

            // 1. fc: [tc, 5*D] -> [tc, D]
            const bool use_soa_inj = (tc >= 2u) && kernels::detail_mg_q::mg_device_supports_int8_xmx_cached(q_->get_device());
            const kernels::detail_mg_q::MgQ81Block* q81_fc = nullptr;
            const int8_t* qs_fc = nullptr;
            const sycl::half2* ds_fc = nullptr;
            if ((enc_in % 256u) == 0u && d_fc_.gtype == kMgGgmlQ4_K) {
                if (use_soa_inj) {
                    kernels::launch_mg_quantize_q81_soa(*q_, t_src, d_q8_qs_, d_q8_ds_, tc, enc_in);
                    qs_fc = d_q8_qs_; ds_fc = d_q8_ds_;
                } else {
                    kernels::launch_mg_quantize_q81_batch(*q_, t_src, d_q81_, tc, enc_in);
                    q81_fc = d_q81_;
                }
            }
            kernels::launch_mg_linear(*q_, d_fc_.ptr, d_fc_.gtype, t_src, d_inj_h_, tc, D, enc_in,
                                      nullptr, 0u, false, q81_fc, nullptr, nullptr, nullptr, qs_fc, ds_fc);
            // 2. enc.output_norm (in-place RMSNorm)
            kernels::launch_mg_rmsnorm(*q_, d_inj_h_, d_enc_output_norm_, d_inj_h_, tc, D, df.rms_norm_eps);

            // 3. Per-layer K/V injection into DFlash-2 5-layer SWA KV ring (NeoX RoPE!)
            const kernels::detail_mg_q::MgQ81Block* q81_h = nullptr;
            const int8_t* qs_h = nullptr;
            const sycl::half2* ds_h = nullptr;
            if ((D % 256u) == 0u && dev_layers_[0].wk.gtype == kMgGgmlQ4_K) {
                if (use_soa_inj) {
                    kernels::launch_mg_quantize_q81_soa(*q_, d_inj_h_, d_q8_qs_, d_q8_ds_, tc, D);
                    qs_h = d_q8_qs_; ds_h = d_q8_ds_;
                } else {
                    kernels::launch_mg_quantize_q81_batch(*q_, d_inj_h_, d_q81_, tc, D);
                    q81_h = d_q81_;
                }
            }
            for (uint32_t il = 0u; il < df.num_layers; ++il) {
                const auto& DL = dev_layers_[il];
                if (tc == 1u) {
                    kernels::launch_mg_gemv_t1_pair(*q_, DL.wk.ptr, DL.wk.gtype, d_inj_k_,
                                                    DL.wv.ptr, DL.wv.gtype, d_inj_v_, d_inj_h_, KVD, D, q81_h);
                } else {
                    kernels::launch_mg_gemm_multicol_pair(*q_, DL.wk.ptr, DL.wk.gtype, d_inj_k_,
                                                          DL.wv.ptr, DL.wv.gtype, d_inj_v_, d_inj_h_, tc, KVD, D, q81_h,
                                                          nullptr, nullptr, 0u, nullptr, nullptr, qs_h, ds_h);
                }
                sycl::half* kv_k_l = d_kv_k_ + static_cast<size_t>(il) * kv_layer_elems;
                sycl::half* kv_v_l = d_kv_v_ + static_cast<size_t>(il) * kv_layer_elems;
                // Q is unused (n_head = 0), K gets k_norm + NeoX RoPE + KV write!
                kernels::launch_mg_qk_norm_rope_kv_write(
                    *q_, nullptr, d_inj_k_, d_inj_v_, nullptr, DL.attn_k_norm,
                    kv_k_l, kv_v_l, nullptr, p0,
                    tc, /*n_head=*/0u, df.num_key_value_heads, df.head_dim,
                    kv_cap_, /*is_swa=*/true, /*apply_rope=*/true,
                    df.rms_norm_eps, df.rope_theta, nullptr, /*rope_neox=*/true);
            }
            done += tc;
        }
        n_past_ = pos0 + n_tok;
        (void) err;
        return true;
    }

    /// Generates `k_draft` (1..7) speculative tokens from `anchor_tok` at position `pos0`,
    /// running the entire 5-layer non-causal DFlash-2 forward + shared lm_head + GPU Top-16
    /// + GPU left-to-right pairwise path selector on-device.
    /// If `want_cand_dist` is true (T > 0 unbiased rejection sampling), also populates
    /// `out_cand_ids[k_draft * top_k]` and `out_cand_scores[k_draft * top_k]`.
    bool draft_block(int32_t anchor_tok, uint32_t pos0, uint32_t k_draft,
                     const std::function<bool(int32_t, float*)>& lookup_target_embd,
                     const uint8_t* target_lm_head_ptr, uint32_t target_lm_head_gtype,
                     std::vector<int32_t>& out_draft_ids,
                     float sample_temp, uint64_t rng_seed,
                     std::vector<int32_t>* out_cand_ids,
                     std::vector<float>* out_cand_probs,
                     std::string& err) {
        if (!loaded_ || !q_ || k_draft == 0u || k_draft > kMgDFlashMaxDraftK) {
            err = "dflash draft_block invalid state or k_draft";
            return false;
        }
        const auto& df = model_.config();
        const uint32_t B = k_draft + 1u; // [anchor, MASK, ..., MASK]
        const uint32_t D = df.hidden_size;
        const uint32_t FF = df.intermediate_size;
        const uint32_t QD = df.q_dim();
        const uint32_t KVD = df.kv_dim();
        const size_t kv_layer_elems = static_cast<size_t>(kv_cap_) * KVD;

        // 1. Assemble noise-block embeddings on pinned host: row 0 = anchor_tok, rows 1..K = mask_token_id
        //    (NO Weightless Embedding RMSNorm per upstream DFlash-2 spec!)
        if (!lookup_target_embd(anchor_tok, h_pin_emb_)) {
            err = "dflash: anchor token out of range";
            return false;
        }
        if (k_draft > 0u) {
            if (!mask_emb_cached_) {
                h_mask_emb_.resize(D);
                if (!lookup_target_embd(df.mask_token_id, h_mask_emb_.data())) {
                    err = "dflash: mask token out of range";
                    return false;
                }
                for (uint32_t t = 1u; t < kMgDFlashMaxVerifyM; ++t) {
                    std::memcpy(h_pin_emb_ + static_cast<size_t>(t) * D, h_mask_emb_.data(), static_cast<size_t>(D) * sizeof(float));
                }
                mask_emb_cached_ = true;
            }
        }
        q_->memcpy(d_x_, h_pin_emb_, static_cast<size_t>(B) * D * sizeof(float));

        const bool use_soa_dr = kernels::detail_mg_q::mg_device_supports_int8_xmx_cached(q_->get_device());
        auto enqueue_draft_body = [&](bool graph_mode) {
            const uint32_t* p0_ptr = graph_mode ? d_pos0_ : nullptr;
            const uint32_t* cl_ptr = graph_mode ? d_ctx_len_ : nullptr;
            const int32_t* an_ptr  = graph_mode ? d_anchor_ : nullptr;
            const float* tp_ptr    = graph_mode ? d_temp_ : nullptr;
            const uint64_t* sd_ptr = graph_mode ? d_seed_ : nullptr;

            for (uint32_t il = 0u; il < df.num_layers; ++il) {
                const auto& DL = dev_layers_[il];

                // 2a. Pre-Attn RMSNorm -> Dynamic Conv (side 0; BF16 conv_proj routed to Xe2 XMX when B >= 5!)
                kernels::launch_mg_rmsnorm(*q_, d_x_, DL.attn_norm, d_norm_, B, D, df.rms_norm_eps);
                kernels::launch_mg_linear(*q_, DL.attn_conv_proj.ptr, DL.attn_conv_proj.gtype,
                                          d_norm_, d_conv_dyn_, B, df.conv_proj_dim(), D,
                                          nullptr, 0u, false, nullptr, nullptr, d_x_bf16_);
                kernels::launch_mg_dflash2_conv(*q_, d_norm_, d_conv_dyn_, DL.attn_conv_base,
                                                d_conv_in_, B, D, df.conv_kernel_size, df.conv_group_size, 0u);

                // 2b. Q/K/V Direct-2D-A GRF-128 SoA Q4_K VNNI XMX (ZeroSlmDp4a for narrow wk+wv!)
                const kernels::detail_mg_q::MgQ81Block* q81_c = nullptr;
                const int8_t* qs_c = nullptr;
                const sycl::half2* ds_c = nullptr;
                if ((D % 256u) == 0u &&
                    (kernels::mg_gtype_has_zero_scratch_xmx(DL.wq.gtype, D) ||
                     kernels::mg_gtype_has_zero_scratch_xmx(DL.wk.gtype, D) ||
                     kernels::mg_gtype_has_zero_scratch_xmx(DL.wv.gtype, D))) {
                    if (use_soa_dr) {
                        kernels::launch_mg_quantize_q81_soa(*q_, d_conv_in_, d_q8_qs_, d_q8_ds_, B, D);
                        qs_c = d_q8_qs_; ds_c = d_q8_ds_;
                    } else if (DL.wq.gtype == kMgGgmlQ4_K) {
                        kernels::launch_mg_quantize_q81_batch(*q_, d_conv_in_, d_q81_, B, D);
                        q81_c = d_q81_;
                    }
                }
                kernels::launch_mg_linear(*q_, DL.wq.ptr, DL.wq.gtype, d_conv_in_, d_q_, B, QD, D,
                                          nullptr, 0u, false, q81_c, nullptr, nullptr, nullptr, qs_c, ds_c);
                kernels::launch_mg_gemm_multicol_pair(*q_, DL.wk.ptr, DL.wk.gtype, d_k_,
                                                      DL.wv.ptr, DL.wv.gtype, d_v_, d_conv_in_, B, KVD, D, q81_c,
                                                      nullptr, nullptr, 0u, nullptr, nullptr, qs_c, ds_c);

                // 2c. Per-head QK-Norm + NeoX RoPE (do NOT write ephemeral block K/V into persistent KV ring!)
                kernels::launch_mg_qk_norm_rope_kv_write(
                    *q_, d_q_, d_k_, d_v_, DL.attn_q_norm, DL.attn_k_norm,
                    nullptr, nullptr, p0_ptr, pos0,
                    B, df.num_attention_heads, df.num_key_value_heads, df.head_dim,
                    kv_cap_, /*is_swa=*/true, /*apply_rope=*/true,
                    df.rms_norm_eps, df.rope_theta, nullptr, /*rope_neox=*/true);

                // 2d. Non-Causal SWA Attention over [injected context KV ring | current noise block K/V]
                const sycl::half* kv_k_l = d_kv_k_ + static_cast<size_t>(il) * kv_layer_elems;
                const sycl::half* kv_v_l = d_kv_v_ + static_cast<size_t>(il) * kv_layer_elems;
                kernels::launch_mg_dflash2_noncausal_attn(
                    *q_, d_q_, d_k_, d_v_, kv_k_l, kv_v_l, d_attn_o_,
                    pos0, n_past_, B, df.num_attention_heads, df.num_key_value_heads, df.head_dim,
                    df.sliding_window, kv_cap_, df.attn_kq_scale(), p0_ptr, cl_ptr);

                // 2e. O-Proj -> Dynamic Conv (side 1) -> Residual Add
                const kernels::detail_mg_q::MgQ81Block* q81_o = nullptr;
                const int8_t* qs_o = nullptr;
                const sycl::half2* ds_o = nullptr;
                if ((QD % 256u) == 0u && kernels::mg_gtype_has_zero_scratch_xmx(DL.wo.gtype, QD)) {
                    if (use_soa_dr) {
                        kernels::launch_mg_quantize_q81_soa(*q_, d_attn_o_, d_q8_qs_, d_q8_ds_, B, QD);
                        qs_o = d_q8_qs_; ds_o = d_q8_ds_;
                    } else if (DL.wo.gtype == kMgGgmlQ4_K) {
                        kernels::launch_mg_quantize_q81_batch(*q_, d_attn_o_, d_q81_, B, QD);
                        q81_o = d_q81_;
                    }
                }
                kernels::launch_mg_linear(*q_, DL.wo.ptr, DL.wo.gtype, d_attn_o_, d_proj_, B, D, QD,
                                          nullptr, 0u, false, q81_o, nullptr, nullptr, nullptr, qs_o, ds_o);
                kernels::launch_mg_dflash2_conv(*q_, d_proj_, d_conv_dyn_, DL.attn_conv_base,
                                                d_conv_in_, B, D, df.conv_kernel_size, df.conv_group_size, 1u);
                kernels::launch_mg_elem_add(*q_, d_x_, d_conv_in_, static_cast<size_t>(B) * D);

                // 2f. Pre-FFN RMSNorm -> Dynamic Conv (side 0; BF16 conv_proj routed to Xe2 XMX when B >= 5!) -> SwiGLU FFN -> Dynamic Conv (side 1) -> Residual Add
                kernels::launch_mg_rmsnorm(*q_, d_x_, DL.ffn_norm, d_norm_, B, D, df.rms_norm_eps);
                kernels::launch_mg_linear(*q_, DL.ffn_conv_proj.ptr, DL.ffn_conv_proj.gtype,
                                          d_norm_, d_conv_dyn_, B, df.conv_proj_dim(), D,
                                          nullptr, 0u, false, nullptr, nullptr, d_x_bf16_);
                kernels::launch_mg_dflash2_conv(*q_, d_norm_, d_conv_dyn_, DL.ffn_conv_base,
                                                d_conv_in_, B, D, df.conv_kernel_size, df.conv_group_size, 0u);

                const kernels::detail_mg_q::MgQ81Block* q81_fg = nullptr;
                const int8_t* qs_fg = nullptr;
                const sycl::half2* ds_fg = nullptr;
                if ((D % 256u) == 0u &&
                    (kernels::mg_gtype_has_zero_scratch_xmx(DL.ffn_gate.gtype, D) ||
                     kernels::mg_gtype_has_zero_scratch_xmx(DL.ffn_up.gtype, D))) {
                    if (use_soa_dr) {
                        kernels::launch_mg_quantize_q81_soa(*q_, d_conv_in_, d_q8_qs_, d_q8_ds_, B, D);
                        qs_fg = d_q8_qs_; ds_fg = d_q8_ds_;
                    } else if (DL.ffn_gate.gtype == kMgGgmlQ4_K || DL.ffn_up.gtype == kMgGgmlQ4_K) {
                        kernels::launch_mg_quantize_q81_batch(*q_, d_conv_in_, d_q81_, B, D);
                        q81_fg = d_q81_;
                    }
                }
                kernels::launch_mg_gemm_multicol_pair(*q_, DL.ffn_gate.ptr, DL.ffn_gate.gtype, d_ffn_g_,
                                                      DL.ffn_up.ptr, DL.ffn_up.gtype, d_ffn_u_, d_conv_in_, B, FF, D, q81_fg,
                                                      nullptr, nullptr, 0u, nullptr, nullptr, qs_fg, ds_fg);
                kernels::launch_mg_swiglu(*q_, d_ffn_g_, d_ffn_u_, d_ffn_h_, static_cast<size_t>(B) * FF);

                const kernels::detail_mg_q::MgQ81Block* q81_fd = nullptr;
                const int8_t* qs_fd = nullptr;
                const sycl::half2* ds_fd = nullptr;
                if ((FF % 256u) == 0u && kernels::mg_gtype_has_zero_scratch_xmx(DL.ffn_down.gtype, FF)) {
                    if (use_soa_dr) {
                        kernels::launch_mg_quantize_q81_soa(*q_, d_ffn_h_, d_q8_qs_, d_q8_ds_, B, FF);
                        qs_fd = d_q8_qs_; ds_fd = d_q8_ds_;
                    } else if (DL.ffn_down.gtype == kMgGgmlQ4_K) {
                        kernels::launch_mg_quantize_q81_batch(*q_, d_ffn_h_, d_q81_, B, FF);
                        q81_fd = d_q81_;
                    }
                }
                kernels::launch_mg_linear(*q_, DL.ffn_down.ptr, DL.ffn_down.gtype, d_ffn_h_, d_proj_, B, D, FF,
                                          nullptr, 0u, false, q81_fd, nullptr, nullptr, nullptr, qs_fd, ds_fd);
                kernels::launch_mg_dflash2_conv(*q_, d_proj_, d_conv_dyn_, DL.ffn_conv_base,
                                                d_conv_in_, B, D, df.conv_kernel_size, df.conv_group_size, 1u);
                kernels::launch_mg_elem_add(*q_, d_x_, d_conv_in_, static_cast<size_t>(B) * D);
            }

            // 3. Final output_norm ONLY on draft positions 1..k_draft
            const float* d_draft_h_in = d_x_ + D;
            kernels::launch_mg_rmsnorm(*q_, d_draft_h_in, d_output_norm_, d_norm_, k_draft, D, df.rms_norm_eps);

            // 4. Shared Target lm_head on draft positions 1..k_draft
            const kernels::detail_mg_q::MgQ81Block* q81_lm = nullptr;
            const own::iq_ggml::block_q8_1* gq81_lm = nullptr;
            const int8_t* qs_lm = nullptr;
            const sycl::half2* ds_lm = nullptr;
            if (use_soa_dr && k_draft >= 2u && (D % 32u) == 0u &&
                kernels::mg_gtype_has_zero_scratch_xmx(target_lm_head_gtype, D)) {
                kernels::launch_mg_quantize_q81_soa(*q_, d_norm_, d_q8_qs_, d_q8_ds_, k_draft, D);
                qs_lm = d_q8_qs_; ds_lm = d_q8_ds_;
            } else if ((D % 256u) == 0u && target_lm_head_gtype == kMgGgmlQ4_K) {
                kernels::launch_mg_quantize_q81_batch(*q_, d_norm_, d_q81_, k_draft, D);
                q81_lm = d_q81_;
            } else if ((D % 32u) == 0u && kernels::mg_gtype_uses_ggml_q81(target_lm_head_gtype) && d_ggml_q81_ != nullptr) {
                kernels::launch_mg_quantize_ggml_q81(*q_, d_norm_, d_ggml_q81_, k_draft, D);
                gq81_lm = d_ggml_q81_;
            }
            kernels::launch_mg_linear(*q_, target_lm_head_ptr, target_lm_head_gtype,
                                      d_norm_, d_logits_, k_draft, df.vocab_size, D,
                                      nullptr, 0u, false, q81_lm, nullptr, nullptr, nullptr, qs_lm, ds_lm, gq81_lm);

            if (df.logit_scale != 0.0f || (df.final_logit_softcap > 0.0f && !df.softcap_post_selector)) {
                const float ls = (df.logit_scale != 0.0f) ? df.logit_scale : 1.0f;
                const float sc = (!df.softcap_post_selector) ? df.final_logit_softcap : 0.0f;
                kernels::launch_mg_logit_scale_softcap_batch(*q_, d_logits_, nullptr, k_draft, df.vocab_size, ls, sc);
            }

            // 5. Selector gate (BF16 XMX when k_draft >= 5) -> Device Top-16 + Device Left-to-Right Walk
            kernels::launch_mg_linear(*q_, d_sel_hidden_.ptr, d_sel_hidden_.gtype,
                                      d_norm_, d_sel_gate_, k_draft, df.selector_rank, D,
                                      nullptr, 0u, false, nullptr, nullptr, d_x_bf16_);
            const float post_sc = df.softcap_post_selector ? df.final_logit_softcap : 0.0f;
            kernels::launch_mg_dflash2_selector(
                *q_, d_logits_, d_sel_gate_, d_sel_prev_, d_sel_next_,
                d_cand_ids_, d_cand_un_, d_draft_id_, d_sel_sc_,
                anchor_tok, k_draft, df.vocab_size, df.selector_top_k, df.selector_rank, post_sc,
                sample_temp, rng_seed, an_ptr, tp_ptr, sd_ptr,
                d_topk_part_ids_, d_topk_part_vals_, kTopKParts);
        };

        const bool want_cand_dist = (sample_temp > 0.0f && out_cand_ids != nullptr && out_cand_probs != nullptr);
        bool ran_graph = false;

#if ARCHI_MG_HAS_SYCL_GRAPH
        if (draft_graph_usable_ &&
            (k_draft == kMgDFlashGear1DraftK || k_draft == kMgDFlashGear2DraftK || k_draft == kMgDFlashGear3DraftK)) {
            if (graph_lm_head_ptr_ != nullptr && graph_lm_head_ptr_ != target_lm_head_ptr) {
                draft_graph_k4_.reset();
                draft_graph_k7_.reset();
                draft_graph_k15_.reset();
            }
            auto& g_slot = (k_draft == kMgDFlashGear3DraftK)
                ? draft_graph_k15_
                : ((k_draft == kMgDFlashGear2DraftK) ? draft_graph_k7_ : draft_graph_k4_);
            if (!g_slot.has_value()) {
                namespace sx = sycl::ext::oneapi::experimental;
                bool recording = false;
                try {
                    q_->wait();
                    sx::command_graph<sx::graph_state::modifiable> graph(q_->get_context(), q_->get_device());
                    graph.begin_recording(*q_);
                    recording = true;
                    enqueue_draft_body(true);
                    graph.end_recording(*q_);
                    recording = false;
                    g_slot.emplace(graph.finalize());
                    graph_lm_head_ptr_ = target_lm_head_ptr;
                } catch (...) {
                    if (recording) {
                        try {
                            sx::command_graph<sx::graph_state::modifiable> dummy(q_->get_context(), q_->get_device());
                            dummy.end_recording(*q_);
                        } catch (...) {}
                    }
                    g_slot.reset();
                    draft_graph_usable_ = false;
                }
            }
            if (g_slot.has_value()) {
                q_->memcpy(d_pos0_, &pos0, sizeof(uint32_t));
                q_->memcpy(d_ctx_len_, &n_past_, sizeof(uint32_t));
                q_->memcpy(d_anchor_, &anchor_tok, sizeof(int32_t));
                q_->memcpy(d_temp_, &sample_temp, sizeof(float));
                q_->memcpy(d_seed_, &rng_seed, sizeof(uint64_t));
                q_->ext_oneapi_graph(*g_slot);
                ran_graph = true;
            }
        }
#endif
        if (!ran_graph) {
            enqueue_draft_body(false);
        }

        // 6. Retrieve tiny results back to pinned host (28 B for greedy, or +448 B for T>0 rejection sampling)
        q_->memcpy(h_pin_draft_, d_draft_id_, static_cast<size_t>(k_draft) * sizeof(int32_t));
        if (want_cand_dist) {
            const size_t n_c = static_cast<size_t>(k_draft) * df.selector_top_k;
            q_->memcpy(h_pin_cids_, d_cand_ids_, n_c * sizeof(int32_t));
            q_->memcpy(h_pin_csc_, d_sel_sc_, n_c * sizeof(float));
        }
        q_->wait();

        out_draft_ids.assign(h_pin_draft_, h_pin_draft_ + k_draft);
        if (want_cand_dist) {
            const size_t n_c = static_cast<size_t>(k_draft) * df.selector_top_k;
            out_cand_ids->assign(h_pin_cids_, h_pin_cids_ + n_c);
            out_cand_probs->assign(h_pin_csc_, h_pin_csc_ + n_c);
        }
        return true;
    }

private:
    sycl::queue* q_ = nullptr;
    MgDFlashGgufModel model_{};
    bool loaded_ = false;
    uint32_t kv_cap_ = 0u;
    uint32_t n_past_ = 0u;
    uint64_t vram_bytes_ = 0u;
    uint64_t kv_bytes_ = 0u;

    MgDFlashDevMatrix d_fc_{};
    float* d_enc_output_norm_ = nullptr;
    float* d_output_norm_ = nullptr;
    MgDFlashDevMatrix d_sel_hidden_{};
    uint16_t* d_sel_prev_ = nullptr;
    uint16_t* d_sel_next_ = nullptr;
    std::vector<MgDFlashDevLayer> dev_layers_;

    sycl::half* d_kv_k_ = nullptr;
    sycl::half* d_kv_v_ = nullptr;

    float* d_inj_h_ = nullptr;
    float* d_inj_k_ = nullptr;
    float* d_inj_v_ = nullptr;

    float* d_x_ = nullptr;
    float* d_norm_ = nullptr;
    float* d_conv_in_ = nullptr;
    float* d_conv_dyn_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_attn_o_ = nullptr;
    float* d_proj_ = nullptr;
    float* d_ffn_g_ = nullptr;
    float* d_ffn_u_ = nullptr;
    float* d_ffn_h_ = nullptr;
    float* d_logits_ = nullptr;
    float* d_sel_gate_ = nullptr;
    int32_t* d_cand_ids_ = nullptr;
    float* d_cand_un_ = nullptr;
    static constexpr uint32_t kTopKParts = 16u;
    int32_t* d_draft_id_ = nullptr;
    float* d_sel_sc_ = nullptr;
    int32_t* d_topk_part_ids_ = nullptr;
    float* d_topk_part_vals_ = nullptr;
    kernels::detail_mg_q::MgQ81Block* d_q81_ = nullptr;
    own::iq_ggml::block_q8_1* d_ggml_q81_ = nullptr;
    int8_t* d_q8_qs_ = nullptr;
    sycl::half2* d_q8_ds_ = nullptr;
    bool mask_emb_cached_ = false;
    std::vector<float> h_mask_emb_;
    uint16_t* d_x_bf16_ = nullptr;
    uint32_t* d_pos0_ = nullptr;
    uint32_t* d_ctx_len_ = nullptr;
    int32_t* d_anchor_ = nullptr;
    float* d_temp_ = nullptr;
    uint64_t* d_seed_ = nullptr;
    const uint8_t* graph_lm_head_ptr_ = nullptr;
    bool draft_graph_usable_ = true;
#if ARCHI_MG_HAS_SYCL_GRAPH
    std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> draft_graph_k4_;
    std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> draft_graph_k7_;
    std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> draft_graph_k15_;
#endif

    float* h_pin_emb_ = nullptr;
    int32_t* h_pin_draft_ = nullptr;
    int32_t* h_pin_cids_ = nullptr;
    float* h_pin_csc_ = nullptr;
};

} // namespace archi_mg
