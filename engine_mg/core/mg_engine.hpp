// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/core/mg_engine.hpp - Standalone Xe2 SYCL Dense + 39:13 Hybrid SWA/Global inference engine
// for ArcHitecture-MG (Meta Muse Glimmer 1.5 30B / Unsloth UD-Q4_K_XL).
//
// Highlights:
//   * Zero modifications to engine/, include/, engine_q4/, include_q4/, engine_ds4/, engine_m5/.
//   * Two-tier Hybrid KV cache: 39-layer Local SWA fixed ring (78.0 MiB) + 13-layer Global linear KV.
//   * Full quantization support (Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16, F32):
//       - Decode M=1: direct quantized Xe2 SIMD16 GEMV + SYCL Command Graph Zero-Doorbell replay.
//       - Prefill M>=8: GPU dequant -> Xe2 XMX BF16 DPAS GEMM (zero FP32 fallback collapse).
//   * Unmodified AD-492 B70 idle VRAM eviction guard & dead-man switch (`own/runtime/eviction_guard_b70.hpp`).
//   * Reserved zero-overhead hooks for Phase MG-2 Dual-Mode ControlVector and Phase MG-4 DFlash-2 5-layer tap.
//   * Strict ContractionOff == 0 and in-order queue discipline (`h.depends_on` never called).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "architec_mg/mg_config.hpp"
#include "architec_mg/mg_gguf_loader.hpp"
#include "architec_mg/mg_kv_cache.hpp"
#include "architec_mg/mg_cvec_io.hpp"
#include "architec_mg/mg_dflash_config.hpp"
#include "../kernels/mg_quant_kernels.hpp"
#include "../kernels/mg_attn_ops.hpp"
#include "../kernels/mg_cvec_kernels.hpp"
#include "../kernels/mg_dflash_kernels.hpp"
#include "../vision/mg_vision_encoder.hpp"
#include "mg_dflash_drafter.hpp"
#include "mg_sampler.hpp"
#include "runtime/eviction_guard_b70.hpp"

#if defined(SYCL_EXT_ONEAPI_GRAPH)
#  define ARCHI_MG_HAS_SYCL_GRAPH 1
#else
#  define ARCHI_MG_HAS_SYCL_GRAPH 0
#endif

namespace archi_mg {

struct MgEngineConfig {
    std::string model_path;
    uint32_t max_ctx = 32768u;
    uint32_t prefill_chunk = 0u; // 0 = auto (1024 on dGPU, 512 on integrated UMA)
    bool use_graph = true;
    bool enable_eviction_guard = true;
    bool keep_host_weights_for_cpu_check = false;   // Keep full host mmap for --check-cpu reference
    uint64_t max_bf16_scratch_bytes = 320ull << 20; // 320 MiB covers 19968 x 6656 BF16 (253.5 MiB)
    MgCvecHookConfig cvec_hook{};                   // Phase MG-2 reserved (disabled by default)
    MgDFlashTapHook dflash_hook{};                  // Phase MG-4 reserved (disabled by default)
};

struct MgDeviceMatrix {
    uint8_t* ptr = nullptr;
    uint32_t gtype = 0u;
    uint32_t N = 0u;
    uint32_t K = 0u;
    size_t nbytes = 0u;
};

struct MgDeviceLayer {
    float* attn_norm = nullptr;
    float* post_attention_norm = nullptr;
    float* attn_q_norm = nullptr;
    float* attn_k_norm = nullptr;
    float* ffn_norm = nullptr;
    float* post_ffw_norm = nullptr;

    MgDeviceMatrix wq, wk, wv, wo, wgate;
    MgDeviceMatrix ffn_gate, ffn_up, ffn_down;
};

struct MgBenchStats {
    uint32_t prompt_tokens = 0u;
    uint32_t generated_tokens = 0u;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    bool graph_used = false;
    uint64_t kv_bytes = 0u;
    uint64_t weight_vram_bytes = 0u;
    uint64_t vram_free_min_mib = 0u;
    std::string device_name;
};

class MgEngine {
public:
    MgEngine() = default;
    ~MgEngine() { release(); }
    MgEngine(const MgEngine&) = delete;
    MgEngine& operator=(const MgEngine&) = delete;

    bool load(const MgEngineConfig& cfg, std::string& err) {
        release();
        cfg_ = cfg;
        archi_own::eviction_guard_b70::disable_console_quick_edit();

        if (!model_.load(cfg.model_path, err)) return false;
        const auto& hp = model_.config();

        try {
            auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
            sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
            q_ = std::make_unique<sycl::queue>(dev, sycl::property::queue::in_order{});
            device_name_ = dev.get_info<sycl::info::device::name>();
#if defined(__clang__)
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
            is_integrated_gpu_ = dev.get_info<sycl::info::device::host_unified_memory>();
#if defined(__clang__)
#  pragma clang diagnostic pop
#endif
            // Phase MG-6C: Resolve UMA mode (Kill-Switch ARCHI_MG_UMA_DISABLE=1 / test ARCHI_MG_UMA_FORCE=1)
            uma_mode_ = is_integrated_gpu_;
            if (const char* dis = std::getenv("ARCHI_MG_UMA_DISABLE"); dis && std::atoi(dis) != 0) {
                uma_mode_ = false;
            } else if (const char* frc = std::getenv("ARCHI_MG_UMA_FORCE"); frc && std::atoi(frc) != 0) {
                uma_mode_ = true;
            }
            if (cfg_.prefill_chunk == 0u) {
                cfg_.prefill_chunk = uma_mode_ ? 512u : 1024u;
            }
        } catch (const std::exception& ex) {
            err = std::string("SYCL device init failed: ") + ex.what();
            release();
            return false;
        }

        // 1. Allocate two-tier Hybrid KV cache (39 SWA ring + 13 Global linear)
        if (!kv_.allocate(*q_, hp, cfg_.max_ctx, cfg_.prefill_chunk, err)) {
            release();
            return false;
        }

        // 2. Upload weights (all 52 layers + output_norm + output_head; token_embd stays zero-copy host mmap)
        if (!upload_weights(err)) {
            release();
            return false;
        }

        // 3. Allocate activation & XMX BF16 scratch buffers + Zero-Regraph CVec control block
        if (!allocate_workspace(err)) {
            release();
            return false;
        }
        if (!cvec_dev_.init(*q_, hp.num_hidden_layers, hp.hidden_size, err)) {
            release();
            return false;
        }

        // 4. Arm unmodified AD-492 B70 VRAM Eviction Guard & dead-man switch
        if (cfg_.enable_eviction_guard) {
            arm_eviction_guard();
        }

        loaded_ = true;
        return true;
    }

    void release() noexcept {
        disarm_eviction_guard();
        vision_.release();
        dflash_.release();
#if ARCHI_MG_HAS_SYCL_GRAPH
        decode_graph_.reset();
        verify_m8_graph_.reset();
        verify_m16_graph_.reset();
#endif
        if (q_) {
            try { q_->wait(); } catch (...) {}
            auto sfree = [&](auto*& p) {
                if (p) {
                    try { sycl::free(p, *q_); } catch (...) {}
                    p = nullptr;
                }
            };
            sfree(d_touch_buf_);
            sfree(d_tap_buf_);
            sfree(d_tap_m1_);
            sfree(d_tap_pending_);
            sfree(d_tap_m8_);
            sfree(d_tap_pf_);
            pending_tap_pos0_ = 0u;
            pending_tap_count_ = 0u;
            sfree(d_active_m_);
            sfree(d_logits_m8_);
            sfree(d_argmax_m8_);
            sfree(d_attn_split_m8_m_);
            sfree(d_attn_split_m8_l_);
            sfree(d_attn_split_m8_o_);
            sfree(h_pin_embd_m8_);
            sfree(h_pin_logits_m8_);
            sfree(h_pin_argmax_m8_);
            sfree(h_pin_active_m_);
            cvec_dev_.release(*q_);
            cvec_host_ = cvec::MgCvecHostData{};
            graph_record_count_ = 0u;
            verify_graph_record_count_ = 0u;
            verify_m16_graph_record_count_ = 0u;
            verify_graph_usable_ = true;
            last_verify_used_graph_ = false;
            dflash_tap_slots_.clear();
            sfree(d_embd_);
            sfree(d_x_);
            sfree(d_norm_);
            d_q_ = nullptr;
            sfree(d_k_);
            sfree(d_v_);
            d_gate_ = nullptr;
            d_attn_out_ = nullptr;
            d_proj_ = nullptr;
            sfree(d_ffn_g_);
            sfree(d_ffn_u_);
            d_ffn_h_ = nullptr;
            sfree(d_logits_);
            sfree(d_argmax_);
            sfree(d_pos_);
            sfree(d_attn_split_m_);
            sfree(d_attn_split_l_);
            sfree(d_attn_split_o_);
            sfree(d_x_q81_);
            sfree(d_x_ggml_q81_);
            sfree(d_x_q8_qs_);
            sfree(d_x_q8_ds_);
            sfree(d_x_bf16_);
            sfree(d_bf16_scratch_);
            sfree(h_pin_embd_);
            sfree(h_pin_prefill_embd_);
            sfree(h_pin_logits_);
            sfree(h_pin_argmax_);
            sfree(h_pin_pos_);
            sfree(d_output_norm_);
            sfree(d_output_head_.ptr);
            for (auto& L : dev_layers_) {
                sfree(L.attn_norm);
                sfree(L.post_attention_norm);
                sfree(L.attn_q_norm);
                sfree(L.attn_k_norm);
                sfree(L.ffn_norm);
                sfree(L.post_ffw_norm);
                sfree(L.wq.ptr);
                sfree(L.wk.ptr);
                sfree(L.wv.ptr);
                sfree(L.wo.ptr);
                sfree(L.wgate.ptr);
                sfree(L.ffn_gate.ptr);
                sfree(L.ffn_up.ptr);
                sfree(L.ffn_down.ptr);
            }
            dev_layers_.clear();
        }
        kv_.release();
        q_.reset();
        model_.close();
        weight_vram_bytes_ = 0u;
        bf16_scratch_elems_ = 0u;
        max_q81_tokens_ = 0u;
        loaded_ = false;
    }

    void reset_kv() noexcept {
        kv_.reset();
        pending_tap_pos0_ = 0u;
        pending_tap_count_ = 0u;
        if (dflash_.is_loaded()) dflash_.reset_kv();
    }
    bool truncate_kv(uint32_t new_past) noexcept {
        const bool ok_tgt = kv_.truncate_to(new_past);
        if (!ok_tgt) return false;
        if (pending_tap_count_ > 0u) {
            if (new_past <= pending_tap_pos0_) {
                pending_tap_pos0_ = 0u;
                pending_tap_count_ = 0u;
            } else if (new_past < pending_tap_pos0_ + pending_tap_count_) {
                pending_tap_count_ = new_past - pending_tap_pos0_;
            }
        }
        if (dflash_.is_loaded() && dflash_.n_past() > new_past) {
            if (!dflash_.truncate_kv(new_past)) return false;
        }
        return true;
    }

    bool is_loaded() const noexcept { return loaded_; }
    const MgModelConfig& config() const noexcept { return model_.config(); }
    const MgHybridKvCache& kv() const noexcept { return kv_; }
    const std::string& device_name() const noexcept { return device_name_; }
    bool is_integrated_gpu() const noexcept { return is_integrated_gpu_; }
    bool effective_uma_mode() const noexcept { return uma_mode_; }
    bool is_uma_partial_mapped() const noexcept { return model_.is_uma_partial_mapped(); }
    size_t host_mapped_bytes() const noexcept { return model_.mapped_bytes(); }
    uint32_t prefill_chunk() const noexcept { return cfg_.prefill_chunk; }
    /// Recommended initial M=16/M=8 cycle ratio for 4-Gear hysteresis (Phase MG-6.1 calibrated: B70 dGPU 1.135, 258V UMA 1.15 from measured r_cycle=1.1364).
    double recommended_verify_ratio() const noexcept { return uma_mode_ ? 1.15 : 1.135; }
    uint64_t weight_vram_bytes() const noexcept { return weight_vram_bytes_; }
    bool eviction_guard_armed() const noexcept { return guard_ != nullptr; }
    bool is_vision_loaded() const noexcept { return vision_.is_loaded(); }
    bool vision_is_resident() const noexcept { return vision_.is_resident(); }
    bool vision_is_ondemand() const noexcept { return vision_.is_ondemand(); }
    bool vision_weights_uploaded() const noexcept { return vision_.is_weights_uploaded(); }
    uint64_t vision_vram_bytes() const noexcept { return vision_.vram_bytes(); }
    void unload_vision_weights() noexcept { vision_.unload_weights_keep_config(); }
    const vision::MgVisionConfig& vision_config() const noexcept { return vision_.config(); }
    bool is_dflash_loaded() const noexcept { return dflash_.is_loaded(); }
    const MgDFlashConfig& dflash_config() const noexcept { return dflash_.config(); }
    uint64_t dflash_vram_bytes() const noexcept { return dflash_.vram_bytes(); }
    size_t dflash_host_mapped_bytes() const noexcept { return dflash_.host_mapped_bytes(); }
    uint32_t dflash_kv_n_past() const noexcept {
        const uint32_t p_end = (pending_tap_count_ > 0u) ? (pending_tap_pos0_ + pending_tap_count_) : 0u;
        return (std::max)(dflash_.n_past(), p_end);
    }
    uint32_t verify_graph_record_count() const noexcept { return verify_graph_record_count_; }
    uint32_t verify_m16_graph_record_count() const noexcept { return verify_m16_graph_record_count_; }
    uint64_t bf16_scratch_bytes() const noexcept { return static_cast<uint64_t>(bf16_scratch_elems_) * sizeof(uint16_t); }
    bool last_verify_used_graph() const noexcept { return last_verify_used_graph_; }

    /// Load DFlash-2 5-layer non-causal block-diffusion drafter & allocate fixed M=8 verification workspace.
    bool load_dflash(const std::string& dflash_path, std::string& err) {
        if (!loaded_ || !q_) { err = "engine not loaded"; return false; }
        GuardRequestScope scope(*this);
        if (!dflash_.load(*q_, dflash_path, model_.config(), err, uma_mode_)) {
            return false;
        }
        if (!allocate_dflash_verify_workspace(err)) {
            dflash_.release();
            return false;
        }
        const auto& hp = model_.config();
        const auto& df = dflash_.config();
        dflash_tap_slots_.assign(hp.num_hidden_layers, -1);
        for (uint32_t s = 0u; s < df.n_taps(); ++s) {
            const uint32_t lidx = df.tap_output_layers[s];
            if (lidx < hp.num_hidden_layers) dflash_tap_slots_[lidx] = static_cast<int32_t>(s);
        }
#if ARCHI_MG_HAS_SYCL_GRAPH
        // Reset M=1/M=8/M=16 graphs if already recorded before DFlash-2 was attached, so taps are captured.
        decode_graph_.reset();
        verify_m8_graph_.reset();
        verify_m16_graph_.reset();
#endif
        verify_graph_usable_ = true;
        return true;
    }

    /// Load Muse Glimmer 1.5 BF16 mmproj ViT-G/14 encoder onto the shared in-order SYCL queue.
    bool load_mmproj(const std::string& mmproj_path, std::string& err,
                     bool force_streaming = false, bool ondemand = false, bool release_after_encode = false) {
        if (!loaded_ || !q_) { err = "engine not loaded"; return false; }
        GuardRequestScope scope(*this);
        return vision_.load(*q_, mmproj_path, err, force_streaming, ondemand, release_after_encode);
    }

    bool encode_image_file(const std::string& img_path, uint32_t max_tokens,
                           vision::MgVisionEncodeResult& out, std::string& err) {
        if (!vision_.is_loaded()) { err = "mmproj not loaded"; return false; }
        GuardRequestScope scope(*this);
        return vision_.encode_image_file(img_path, max_tokens, out, err);
    }

    bool encode_image_memory(const uint8_t* data, size_t size, uint32_t max_tokens,
                             vision::MgVisionEncodeResult& out, std::string& err) {
        if (!vision_.is_loaded()) { err = "mmproj not loaded"; return false; }
        GuardRequestScope scope(*this);
        return vision_.encode_image_memory(data, size, max_tokens, out, err);
    }

    /// Prefill a pre-assembled sequence of FP32 embeddings [total_t, D] (text + vision mixed),
    /// applying Weightless Embedding RMSNorm (eps=1e-5) uniformly across all tokens per Muse Glimmer spec.
    bool forward_prefill_embeddings(const float* host_emb, uint32_t total_t,
                                    std::vector<float>& out_last_logits, std::string& err) {
        if (!loaded_ || !host_emb || total_t == 0u) {
            err = "engine not loaded or empty embeddings";
            return false;
        }
        const auto& hp = model_.config();
        if (kv_.n_past() + total_t > kv_.max_ctx()) {
            err = "multimodal prompt exceeds max_ctx";
            return false;
        }

        GuardRequestScope scope(*this);
        if (dflash_.is_loaded() && pending_tap_count_ > 0u) {
            if (!flush_pending_dflash_taps(err)) return false;
        }
        const uint32_t D = hp.hidden_size;
        const uint32_t safe_chunk = (std::max)(1u, cfg_.prefill_chunk);
        const uint32_t seq_end_pos = kv_.n_past() + total_t;
        const uint32_t df_keep_from = (dflash_.is_loaded() && seq_end_pos > dflash_.config().sliding_window)
            ? (seq_end_pos - dflash_.config().sliding_window) : 0u;
        uint32_t done = 0u;

        while (done < total_t) {
            uint32_t chunk = (std::min)(safe_chunk, total_t - done);
            const uint32_t pos0 = kv_.n_past();
            uint32_t tap_start = 0u, tap_n = 0u;
            if (dflash_.is_loaded() && d_tap_pf_ != nullptr && (pos0 + chunk) > df_keep_from) {
                tap_start = (pos0 < df_keep_from) ? (df_keep_from - pos0) : 0u;
                if (chunk - tap_start > kMaxTapPrefillChunk) {
                    chunk = tap_start + kMaxTapPrefillChunk;
                }
                tap_n = chunk - tap_start;
            }
            const bool is_last_chunk = (done + chunk == total_t);

            q_->memcpy(d_ffn_u_, host_emb + static_cast<size_t>(done) * D,
                       static_cast<size_t>(chunk) * D * sizeof(float));

            if (hp.use_embedding_rmsnorm) {
                kernels::launch_mg_rmsnorm(*q_, d_ffn_u_, nullptr, d_x_, chunk, D, hp.rms_norm_eps);
            } else {
                q_->memcpy(d_x_, d_ffn_u_, static_cast<size_t>(chunk) * D * sizeof(float));
            }

            for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                enqueue_layer(il, chunk, pos0, /*graph_mode=*/false, nullptr,
                              (tap_n > 0u) ? d_tap_pf_ : nullptr, tap_start, tap_n);
            }

            if (tap_n > 0u) {
                if (!dflash_.inject_taps(d_tap_pf_, tap_n, pos0 + tap_start, err)) return false;
            }

            kv_.advance(chunk);
            done += chunk;

            if (is_last_chunk) {
                const float* d_last = d_x_ + static_cast<size_t>(chunk - 1u) * D;
                enqueue_output_head_t1(d_last);
                out_last_logits.resize(hp.vocab_size);
                q_->memcpy(out_last_logits.data(), d_logits_, static_cast<size_t>(hp.vocab_size) * sizeof(float)).wait();
            } else {
                q_->wait();
            }
            progress_beats_.fetch_add(1u, std::memory_order_relaxed);
            if (guard_) guard_->mark_gpu_activity();
        }
        return true;
    }

    /// Prefill a multimodal prompt by expanding `<|patch|>` (200092) placeholders into
    /// `[<|image_start|> (200080)] + image_embeddings + [<|image_end|> (200081)]`.
    bool forward_prefill_multimodal(const std::vector<int32_t>& tokens,
                                    const std::vector<vision::MgVisionEncodeResult>& images,
                                    std::vector<float>& out_last_logits,
                                    uint32_t& out_expanded_tokens,
                                    std::string& err) {
        out_expanded_tokens = 0u;
        if (images.empty()) {
            out_expanded_tokens = static_cast<uint32_t>(tokens.size());
            return forward_prefill(tokens, out_last_logits, err);
        }
        if (!loaded_ || tokens.empty()) {
            err = "engine not loaded or empty prompt";
            return false;
        }
        constexpr int32_t kTokImageStart = 200080;
        constexpr int32_t kTokImageEnd   = 200081;
        constexpr int32_t kTokPatch      = 200092;

        const auto& hp = model_.config();
        const uint32_t D = hp.hidden_size;

        // Estimate expanded sequence length
        size_t total_tok = 0u;
        size_t img_i = 0u;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] == kTokPatch && img_i < images.size()) {
                if (images[img_i].proj_dim != D) {
                    err = "multimodal: image embedding dim mismatch";
                    return false;
                }
                const bool has_prev_start = (i > 0u && tokens[i - 1u] == kTokImageStart);
                const bool has_next_end   = (i + 1u < tokens.size() && tokens[i + 1u] == kTokImageEnd);
                if (!has_prev_start) ++total_tok;
                total_tok += images[img_i].n_tokens;
                if (!has_next_end) ++total_tok;
                ++img_i;
            } else {
                ++total_tok;
            }
        }
        if (img_i != images.size()) {
            err = "multimodal: mismatch between <|patch|> placeholders (" + std::to_string(img_i) +
                  ") and provided images (" + std::to_string(images.size()) + ")";
            return false;
        }
        if (kv_.n_past() + total_tok > kv_.max_ctx()) {
            err = "multimodal prompt exceeds max_ctx";
            return false;
        }

        std::vector<float> h_emb(total_tok * static_cast<size_t>(D));
        size_t cursor = 0u;
        img_i = 0u;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] == kTokPatch && img_i < images.size()) {
                const bool has_prev_start = (i > 0u && tokens[i - 1u] == kTokImageStart);
                const bool has_next_end   = (i + 1u < tokens.size() && tokens[i + 1u] == kTokImageEnd);
                if (!has_prev_start) {
                    if (!lookup_token_embd(kTokImageStart, h_emb.data() + cursor * D)) {
                        err = "multimodal: failed lookup <|image_start|>";
                        return false;
                    }
                    ++cursor;
                }
                const auto& im = images[img_i];
                std::memcpy(h_emb.data() + cursor * D, im.embeddings.data(),
                            static_cast<size_t>(im.n_tokens) * D * sizeof(float));
                cursor += im.n_tokens;
                if (!has_next_end) {
                    if (!lookup_token_embd(kTokImageEnd, h_emb.data() + cursor * D)) {
                        err = "multimodal: failed lookup <|image_end|>";
                        return false;
                    }
                    ++cursor;
                }
                ++img_i;
            } else {
                if (!lookup_token_embd(tokens[i], h_emb.data() + cursor * D)) {
                    err = "multimodal: token_id out of vocab range";
                    return false;
                }
                ++cursor;
            }
        }
        out_expanded_tokens = static_cast<uint32_t>(cursor);
        return forward_prefill_embeddings(h_emb.data(), out_expanded_tokens, out_last_logits, err);
    }

    /// Query current free GPU memory in MiB (returns 0 if query extension unsupported).
    uint64_t query_free_vram_mib() const noexcept {
        if (!q_) return 0u;
        try {
            const auto dev = q_->get_device();
            if (dev.has(sycl::aspect::ext_intel_free_memory)) {
                const uint64_t bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
                return bytes >> 20;
            }
        } catch (...) {
        }
        return 0u;
    }

    /// Prefill a sequence of prompt tokens (starting at current `kv_.n_past()`), returning logits for the last token.
    bool forward_prefill(const std::vector<int32_t>& tokens, std::vector<float>& out_last_logits, std::string& err) {
        if (!loaded_ || tokens.empty()) {
            err = "engine not loaded or empty prompt";
            return false;
        }
        const auto& hp = model_.config();
        if (kv_.n_past() + static_cast<uint32_t>(tokens.size()) > kv_.max_ctx()) {
            err = "prompt exceeds max_ctx";
            return false;
        }

        GuardRequestScope scope(*this);
        if (dflash_.is_loaded() && pending_tap_count_ > 0u) {
            if (!flush_pending_dflash_taps(err)) return false;
        }
        const uint32_t D = hp.hidden_size;
        const uint32_t total_t = static_cast<uint32_t>(tokens.size());
        const uint32_t safe_chunk = (std::max)(1u, cfg_.prefill_chunk);
        const uint32_t seq_end_pos = kv_.n_past() + total_t;
        const uint32_t df_keep_from = (dflash_.is_loaded() && seq_end_pos > dflash_.config().sliding_window)
            ? (seq_end_pos - dflash_.config().sliding_window) : 0u;
        uint32_t done = 0u;

        while (done < total_t) {
            uint32_t chunk = (std::min)(safe_chunk, total_t - done);
            const uint32_t pos0 = kv_.n_past();
            uint32_t tap_start = 0u, tap_n = 0u;
            if (dflash_.is_loaded() && d_tap_pf_ != nullptr && (pos0 + chunk) > df_keep_from) {
                tap_start = (pos0 < df_keep_from) ? (df_keep_from - pos0) : 0u;
                if (chunk - tap_start > kMaxTapPrefillChunk) {
                    chunk = tap_start + kMaxTapPrefillChunk;
                }
                tap_n = chunk - tap_start;
            }
            const bool is_last_chunk = (done + chunk == total_t);

            // 1. Dequantize chunk token embeddings directly into pinned host buffer & DMA into aliased staging buffer
            for (uint32_t t = 0u; t < chunk; ++t) {
                if (!lookup_token_embd(tokens[done + t], h_pin_prefill_embd_ + static_cast<size_t>(t) * D)) {
                    err = "token_id out of vocab range during prefill";
                    return false;
                }
            }
            q_->memcpy(d_ffn_u_, h_pin_prefill_embd_, static_cast<size_t>(chunk) * D * sizeof(float));

            // 2. Weightless embedding RMSNorm (eps = 1e-5)
            if (hp.use_embedding_rmsnorm) {
                kernels::launch_mg_rmsnorm(*q_, d_ffn_u_, nullptr, d_x_, chunk, D, hp.rms_norm_eps);
            } else {
                q_->memcpy(d_x_, d_ffn_u_, static_cast<size_t>(chunk) * D * sizeof(float));
            }

            // 3. 52 transformer layers (Prefill: XMX DPAS GEMM for T >= 64, direct multi-col dp4a for T < 64)
            for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                enqueue_layer(il, chunk, pos0, /*graph_mode=*/false, nullptr,
                              (tap_n > 0u) ? d_tap_pf_ : nullptr, tap_start, tap_n);
            }

            if (tap_n > 0u) {
                if (!dflash_.inject_taps(d_tap_pf_, tap_n, pos0 + tap_start, err)) return false;
            }

            kv_.advance(chunk);
            done += chunk;

            // 4. Output head ONLY for the last token of the final chunk
            if (is_last_chunk) {
                const float* d_last = d_x_ + static_cast<size_t>(chunk - 1u) * D;
                enqueue_output_head_t1(d_last);
                out_last_logits.resize(hp.vocab_size);
                q_->memcpy(out_last_logits.data(), d_logits_, static_cast<size_t>(hp.vocab_size) * sizeof(float)).wait();
            } else {
                q_->wait();
            }
            progress_beats_.fetch_add(1u, std::memory_order_relaxed);
            if (guard_) guard_->mark_gpu_activity();
        }
        return true;
    }

    /// Decode a single token at current `kv_.n_past()` using SYCL Command Graph Zero-Doorbell replay when enabled.
    bool forward_decode_one(int32_t token, std::vector<float>& out_logits, std::string& err, bool force_no_graph = false) {
        if (!loaded_) { err = "engine not loaded"; return false; }
        const auto& hp = model_.config();
        if (kv_.n_past() >= kv_.max_ctx()) { err = "decode reached max_ctx"; return false; }

        GuardRequestScope scope(*this);
        const uint32_t pos = kv_.n_past();
        const uint32_t D = hp.hidden_size;

        if (!lookup_token_embd(token, h_pin_embd_)) {
            err = "decode token_id out of vocab range";
            return false;
        }
        *h_pin_pos_ = pos;

        const bool want_graph = cfg_.use_graph && !force_no_graph && graph_usable_;
        bool ran_graph = false;

#if ARCHI_MG_HAS_SYCL_GRAPH
        if (want_graph) {
            if (!decode_graph_.has_value()) {
                if (!record_decode_graph()) {
                    graph_usable_ = false;
                }
            }
            if (decode_graph_.has_value()) {
                q_->memcpy(d_embd_, h_pin_embd_, static_cast<size_t>(D) * sizeof(float));
                q_->memcpy(d_pos_, h_pin_pos_, sizeof(uint32_t));
                q_->ext_oneapi_graph(*decode_graph_);
                q_->memcpy(h_pin_logits_, d_logits_, static_cast<size_t>(hp.vocab_size) * sizeof(float)).wait();
                ran_graph = true;
            }
        }
#else
        (void) want_graph;
#endif

        if (!ran_graph) {
            q_->memcpy(d_embd_, h_pin_embd_, static_cast<size_t>(D) * sizeof(float));
            q_->memcpy(d_pos_, h_pin_pos_, sizeof(uint32_t));
            if (hp.use_embedding_rmsnorm) {
                kernels::launch_mg_rmsnorm(*q_, d_embd_, nullptr, d_x_, 1u, D, hp.rms_norm_eps);
            } else {
                q_->memcpy(d_x_, d_embd_, static_cast<size_t>(D) * sizeof(float));
            }
            for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                enqueue_layer(il, 1u, pos, /*graph_mode=*/false, nullptr,
                              dflash_.is_loaded() ? d_tap_m1_ : nullptr, 0u, 1u);
            }
            enqueue_output_head_t1(d_x_);
            q_->memcpy(h_pin_logits_, d_logits_, static_cast<size_t>(hp.vocab_size) * sizeof(float)).wait();
        }

        if (dflash_.is_loaded() && d_tap_m1_ != nullptr) {
            if (!queue_dflash_tap_m1(pos, err)) return false;
        }

        last_decode_used_graph_ = ran_graph;
        kv_.advance(1u);
        out_logits.assign(h_pin_logits_, h_pin_logits_ + hp.vocab_size);
        progress_beats_.fetch_add(1u, std::memory_order_relaxed);
        if (guard_) guard_->mark_gpu_activity();
        return true;
    }

    /// Zero-copy-logits Greedy (T=0.0) decode step: executes the recorded SYCL Decode Graph + GPU argmax
    /// and transfers only 4 bytes (next token ID) back to host (eliminates 808 KB PCIe copy & 202K CPU loop).
    bool forward_decode_one_greedy(int32_t token, int32_t& out_next_tok, std::string& err, bool force_no_graph = false) {
        if (!loaded_) { err = "engine not loaded"; return false; }
        const auto& hp = model_.config();
        if (kv_.n_past() >= kv_.max_ctx()) { err = "decode reached max_ctx"; return false; }

        GuardRequestScope scope(*this);
        const uint32_t pos = kv_.n_past();
        const uint32_t D = hp.hidden_size;

        if (!lookup_token_embd(token, h_pin_embd_)) {
            err = "decode token_id out of vocab range";
            return false;
        }
        *h_pin_pos_ = pos;

        const bool want_graph = cfg_.use_graph && !force_no_graph && graph_usable_;
        bool ran_graph = false;

#if ARCHI_MG_HAS_SYCL_GRAPH
        if (want_graph) {
            if (!decode_graph_.has_value()) {
                if (!record_decode_graph()) graph_usable_ = false;
            }
            if (decode_graph_.has_value()) {
                q_->memcpy(d_embd_, h_pin_embd_, static_cast<size_t>(D) * sizeof(float));
                q_->memcpy(d_pos_, h_pin_pos_, sizeof(uint32_t));
                q_->ext_oneapi_graph(*decode_graph_);
                q_->memcpy(h_pin_argmax_, d_argmax_, sizeof(int32_t)).wait();
                ran_graph = true;
            }
        }
#else
        (void) want_graph;
#endif
        if (!ran_graph) {
            q_->memcpy(d_embd_, h_pin_embd_, static_cast<size_t>(D) * sizeof(float));
            q_->memcpy(d_pos_, h_pin_pos_, sizeof(uint32_t));
            if (hp.use_embedding_rmsnorm) {
                kernels::launch_mg_rmsnorm(*q_, d_embd_, nullptr, d_x_, 1u, D, hp.rms_norm_eps);
            } else {
                q_->memcpy(d_x_, d_embd_, static_cast<size_t>(D) * sizeof(float));
            }
            for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                enqueue_layer(il, 1u, pos, /*graph_mode=*/false, nullptr,
                              dflash_.is_loaded() ? d_tap_m1_ : nullptr, 0u, 1u);
            }
            enqueue_output_head_t1(d_x_);
            q_->memcpy(h_pin_argmax_, d_argmax_, sizeof(int32_t)).wait();
        }

        if (dflash_.is_loaded() && d_tap_m1_ != nullptr) {
            if (!queue_dflash_tap_m1(pos, err)) return false;
        }

        last_decode_used_graph_ = ran_graph;
        kv_.advance(1u);
        out_next_tok = *h_pin_argmax_;
        progress_beats_.fetch_add(1u, std::memory_order_relaxed);
        if (guard_) guard_->mark_gpu_activity();
        return true;
    }

    /// Fixed M=8 / M=16 SYCL Command Graph parallel verification step (`1 <= active_m <= 16`):
    ///   * `1 <= active_m <= 8`: reuses recorded M=8 Graph (`verify_m8_graph_`) across Gear 1 (active_m=5) & Gear 2 (active_m=8).
    ///   * `9 <= active_m <= 16`: reuses recorded M=16 Graph (`verify_m16_graph_`) for Gear 3 (K=15, active_m=16).
    ///   * Dual-Mode ControlVector (strict_guard / creative) remains Zero-Regraph active inside BOTH M=8 and M=16 Graphs.
    ///   * Writes 5-layer target residual taps into `d_tap_m8_` for immediate post-verification DFlash-2 injection.
    ///   * Advances `kv_` by `active_m`; caller may atomically roll back via `truncate_kv(pos0 + n_accepted)`.
    bool forward_verify_m8(const std::vector<int32_t>& tokens,
                           std::vector<int32_t>& out_argmax,
                           std::vector<float>* out_logits_opt,
                           std::string& err,
                           bool force_no_graph = false) {
        if (!loaded_ || !q_) { err = "engine not loaded"; return false; }
        const uint32_t active_m = static_cast<uint32_t>(tokens.size());
        if (active_m == 0u || active_m > kMgDFlashMaxVerifyM) {
            err = "forward_verify_m8 requires 1..16 tokens";
            return false;
        }
        const auto& hp = model_.config();
        if (kv_.n_past() + active_m > kv_.max_ctx()) {
            err = "verify_m8 exceeds max_ctx";
            return false;
        }
        if (!d_logits_m8_) {
            if (!allocate_dflash_verify_workspace(err)) return false;
        }

        GuardRequestScope scope(*this);
        const uint32_t pos0 = kv_.n_past();
        const uint32_t D = hp.hidden_size;

        std::vector<float> tmp_emb(static_cast<size_t>(active_m) * D);
        for (uint32_t t = 0u; t < active_m; ++t) {
            if (!lookup_token_embd(tokens[t], tmp_emb.data() + static_cast<size_t>(t) * D)) {
                err = "verify_m8 token_id out of vocab range";
                return false;
            }
        }
        std::memcpy(h_pin_embd_m8_, tmp_emb.data(), tmp_emb.size() * sizeof(float));
        *h_pin_pos_ = pos0;
        *h_pin_active_m_ = active_m;

        const bool want_graph = cfg_.use_graph && !force_no_graph && verify_graph_usable_;
        const bool use_m16 = (active_m > kMgDFlashVerifyM8);
        bool ran_graph = false;

#if ARCHI_MG_HAS_SYCL_GRAPH
        if (want_graph) {
            auto& target_graph = use_m16 ? verify_m16_graph_ : verify_m8_graph_;
            if (!target_graph.has_value()) {
                const uint32_t kM = use_m16 ? kMgDFlashMaxVerifyM : kMgDFlashVerifyM8;
                if (!record_verify_graph(kM, target_graph, use_m16)) {
                    verify_graph_usable_ = false;
                }
            }
            if (target_graph.has_value()) {
                q_->memcpy(d_embd_, h_pin_embd_m8_, static_cast<size_t>(active_m) * D * sizeof(float));
                q_->memcpy(d_pos_, h_pin_pos_, sizeof(uint32_t));
                q_->memcpy(d_active_m_, h_pin_active_m_, sizeof(uint32_t));
                q_->ext_oneapi_graph(*target_graph);
                if (out_logits_opt != nullptr) {
                    q_->memcpy(h_pin_logits_m8_, d_logits_m8_,
                               static_cast<size_t>(active_m) * hp.vocab_size * sizeof(float));
                }
                q_->memcpy(h_pin_argmax_m8_, d_argmax_m8_, static_cast<size_t>(active_m) * sizeof(int32_t)).wait();
                ran_graph = true;
            }
        }
#else
        (void) want_graph;
        (void) use_m16;
#endif

        if (!ran_graph) {
            q_->memcpy(d_embd_, h_pin_embd_m8_, static_cast<size_t>(active_m) * D * sizeof(float));
            q_->memcpy(d_pos_, h_pin_pos_, sizeof(uint32_t));
            q_->memcpy(d_active_m_, h_pin_active_m_, sizeof(uint32_t));
            if (hp.use_embedding_rmsnorm) {
                kernels::launch_mg_rmsnorm(*q_, d_embd_, nullptr, d_x_, active_m, D, hp.rms_norm_eps);
            } else {
                q_->memcpy(d_x_, d_embd_, static_cast<size_t>(active_m) * D * sizeof(float));
            }
            for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                enqueue_layer(il, active_m, pos0, /*graph_mode=*/false, nullptr,
                              dflash_.is_loaded() ? d_tap_m8_ : nullptr, 0u, active_m);
            }
            enqueue_output_head_m8(d_x_, active_m, nullptr);
            if (out_logits_opt != nullptr) {
                q_->memcpy(h_pin_logits_m8_, d_logits_m8_,
                           static_cast<size_t>(active_m) * hp.vocab_size * sizeof(float));
            }
            q_->memcpy(h_pin_argmax_m8_, d_argmax_m8_, static_cast<size_t>(active_m) * sizeof(int32_t)).wait();
        }

        last_verify_used_graph_ = ran_graph;
        kv_.advance(active_m);
        out_argmax.assign(h_pin_argmax_m8_, h_pin_argmax_m8_ + active_m);
        if (out_logits_opt != nullptr) {
            out_logits_opt->assign(h_pin_logits_m8_, h_pin_logits_m8_ + static_cast<size_t>(active_m) * hp.vocab_size);
        }
        progress_beats_.fetch_add(1u, std::memory_order_relaxed);
        if (guard_) guard_->mark_gpu_activity();
        return true;
    }

    /// Executes one dynamic 3-gear DFlash-2 speculative decoding cycle from committed `anchor_tok` at `kv_.n_past()`.
    /// Appends 1..(K+1) newly accepted tokens to `out_new_tokens` (ending with the next anchor token),
    /// atomically truncates target + DFlash-2 KV caches to `pos0 + n_accepted`, and updates `gear_ctrl`.
    /// At T=0.0 Greedy (pure greedy), output tokens are 100% identical to M=1 decode (DFlash-2 OFF).
    bool forward_speculative_step(int32_t anchor_tok,
                                  uint32_t remaining_budget,
                                  MgTokenSampler& sampler,
                                  MgDraftGearController& gear_ctrl,
                                  std::vector<int32_t>& out_new_tokens,
                                  std::string& err,
                                  bool force_no_graph = false,
                                  uint32_t active_parallel_reqs = 1u) {
        out_new_tokens.clear();
        if (!loaded_ || !q_) { err = "engine not loaded"; return false; }
        if (remaining_budget == 0u) return true;

        const uint32_t pos0 = kv_.n_past();
        const uint32_t ctx_room = (kv_.max_ctx() > pos0) ? (kv_.max_ctx() - pos0) : 0u;
        if (ctx_room == 0u) { err = "speculative step reached max_ctx"; return false; }

        const uint32_t eff_budget = (std::min)(remaining_budget, ctx_room);
        uint32_t k_draft = dflash_.is_loaded()
            ? gear_ctrl.select_k(eff_budget, active_parallel_reqs)
            : 0u;
        if (k_draft + 1u > ctx_room) {
            k_draft = (ctx_room > 1u) ? (ctx_room - 1u) : 0u;
        }

        const bool pure_greedy = sampler.is_pure_greedy();

        // Gear 0 (M=1 single-token Graph)
        if (k_draft == 0u) {
            int32_t next_tok = 0;
            if (pure_greedy) {
                if (!forward_decode_one_greedy(anchor_tok, next_tok, err, force_no_graph)) return false;
            } else {
                std::vector<float> logits;
                if (!forward_decode_one(anchor_tok, logits, err, force_no_graph)) return false;
                next_tok = sampler.sample(logits.data());
                sampler.observe(next_tok);
            }
            out_new_tokens.push_back(next_tok);
            gear_ctrl.observe(0u, 1u);
            return true;
        }

        // Gear 1 (K=4, active_m=5) or Gear 2 (K=7, active_m=8): flush any deferred Gear 0 taps, then DFlash-2 draft + fixed M=8 verify
        const auto t_inj0 = std::chrono::steady_clock::now();
        if (pending_tap_count_ > 0u) {
            if (!flush_pending_dflash_taps(err)) return false;
        }
        const auto t_dr0 = std::chrono::steady_clock::now();
        const double pre_inj_ms = std::chrono::duration<double, std::milli>(t_dr0 - t_inj0).count();
        std::vector<int32_t> draft_ids;
        std::vector<int32_t> cand_ids;
        std::vector<float> cand_probs;
        const float draft_temp = pure_greedy ? 0.0f : sampler.params().temperature;
        const uint64_t draft_seed = pure_greedy ? 0ull : sampler.next_draft_seed();
        auto emb_cb = [this](int32_t tok, float* dst) -> bool { return this->lookup_token_embd(tok, dst); };
        if (!dflash_.draft_block(anchor_tok, pos0, k_draft, emb_cb,
                                 d_output_head_.ptr, d_output_head_.gtype,
                                 draft_ids, draft_temp, draft_seed,
                                 pure_greedy ? nullptr : &cand_ids,
                                 pure_greedy ? nullptr : &cand_probs,
                                 err)) {
            return false;
        }
        const auto t_vf0 = std::chrono::steady_clock::now();
        const double draft_ms = std::chrono::duration<double, std::milli>(t_vf0 - t_dr0).count();

        std::vector<int32_t> verify_toks;
        verify_toks.reserve(k_draft + 1u);
        verify_toks.push_back(anchor_tok);
        for (uint32_t i = 0u; i < k_draft; ++i) verify_toks.push_back(draft_ids[i]);

        std::vector<int32_t> verify_argmax;
        std::vector<float> verify_logits;
        if (!forward_verify_m8(verify_toks, verify_argmax, pure_greedy ? nullptr : &verify_logits, err, force_no_graph)) {
            return false;
        }
        const auto t_vf1 = std::chrono::steady_clock::now();
        const double verify_ms = std::chrono::duration<double, std::milli>(t_vf1 - t_vf0).count();

        const auto& hp = model_.config();
        const uint32_t vocab = hp.vocab_size;
        const uint32_t top_k = dflash_.config().selector_top_k;
        bool all_accepted = true;

        if (pure_greedy) {
            for (uint32_t i = 0u; i < k_draft; ++i) {
                const int32_t tgt_tok = verify_argmax[i];
                out_new_tokens.push_back(tgt_tok);
                if (tgt_tok != draft_ids[i]) {
                    all_accepted = false;
                    break;
                }
                if (hp.is_eos_token(tgt_tok)) {
                    all_accepted = false;
                    break;
                }
            }
            if (all_accepted && out_new_tokens.size() < eff_budget) {
                out_new_tokens.push_back(verify_argmax[k_draft]);
            }
        } else {
            for (uint32_t i = 0u; i < k_draft; ++i) {
                const float* li = verify_logits.data() + static_cast<size_t>(i) * vocab;
                const int32_t* ci = cand_ids.empty() ? nullptr : (cand_ids.data() + static_cast<size_t>(i) * top_k);
                const float* cp = cand_probs.empty() ? nullptr : (cand_probs.data() + static_cast<size_t>(i) * top_k);
                int32_t repl = 0;
                if (sampler.verify_speculative_token(li, draft_ids[i], ci, cp, top_k, repl)) {
                    out_new_tokens.push_back(draft_ids[i]);
                    sampler.observe(draft_ids[i]);
                    if (hp.is_eos_token(draft_ids[i])) {
                        all_accepted = false;
                        break;
                    }
                } else {
                    out_new_tokens.push_back(repl);
                    sampler.observe(repl);
                    all_accepted = false;
                    break;
                }
            }
            if (all_accepted && out_new_tokens.size() < eff_budget) {
                const int32_t bonus = sampler.sample(verify_logits.data() + static_cast<size_t>(k_draft) * vocab);
                out_new_tokens.push_back(bonus);
                sampler.observe(bonus);
            }
        }

        // Atomic KV rollback to exact committed position (pos0 + n_emitted) + inject accepted 5-layer taps!
        const uint32_t n_emitted = static_cast<uint32_t>(out_new_tokens.size());
        kv_.truncate_to(pos0 + n_emitted);
        const auto t_pi0 = std::chrono::steady_clock::now();
        if (!dflash_.inject_taps(d_tap_m8_, n_emitted, pos0, err)) {
            return false;
        }
        const double post_inj_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pi0).count();
        gear_ctrl.add_cycle_timings(draft_ms, verify_ms, pre_inj_ms + post_inj_ms);
        gear_ctrl.observe(k_draft, n_emitted);
        return true;
    }

    bool last_decode_used_graph() const noexcept { return last_decode_used_graph_; }
    uint32_t graph_record_count() const noexcept { return graph_record_count_; }
    bool cvec_loaded() const noexcept { return cvec_dev_.is_loaded(); }
    const std::string& cvec_summary() const noexcept { return cvec_dev_.summary(); }
    const kernels::MgCvecStepCtrl& cvec_ctrl() const noexcept { return cvec_dev_.host_ctrl(); }

    /// Load Dual-Mode ControlVector GGUF into VRAM WITHOUT re-recording the SYCL Decode Graph.
    bool load_cvec(const cvec::MgCvecLoadOptions& opts, std::string& err) {
        if (!loaded_ || !q_) { err = "engine not loaded"; return false; }
        const auto& hp = model_.config();
        cvec::MgCvecHostData host;
        if (!cvec::load_mg_cvec_gguf(opts, hp.num_hidden_layers, hp.hidden_size, host, err)) {
            return false;
        }
        if (!cvec_dev_.upload_directions(*q_, host, err)) {
            return false;
        }
        cvec_host_ = std::move(host);
        return true;
    }

    /// Dynamically switch mode/scale/layer-range/target/max_rank with ZERO SYCL Graph re-captures.
    bool set_cvec_control(MgCvecMode mode, float scale, uint32_t first_layer, uint32_t last_layer,
                          cvec::MgCvecApplyTarget target = cvec::MgCvecApplyTarget::BranchWrites,
                          uint32_t max_rank = cvec::kMaxRank) {
        if (!loaded_ || !q_) return false;
        return cvec_dev_.set_dynamic_control(*q_, mode, scale, first_layer, last_layer, target, max_rank);
    }

    /// Collect ACVT residual taps [n_layers, D] (Post-FFW Sandwich RMSNorm layer-end residual stream)
    /// for all prompts in an ACVI file, supporting prompt_end, self think_end, and On-Policy Pass-2 (--cvec-tap-with-cvec).
    bool collect_tap_acvi(const std::string& acvi_path, const std::string& acvt_path,
                          MgCvecTapKind tap_kind, bool tap_with_cvec,
                          const std::vector<int32_t>& think_end_tokens,
                          uint32_t max_rollout, std::string& err) {
        if (!loaded_ || !q_) { err = "engine not loaded"; return false; }
        cvec::MgAcviFile acvi;
        if (!cvec::read_acvi(acvi_path, acvi, err)) return false;

        const auto& hp = model_.config();
        const uint32_t L = hp.num_hidden_layers;
        const uint32_t D = hp.hidden_size;
        const size_t tap_elems = static_cast<size_t>(L) * static_cast<size_t>(D);

        if (!d_tap_buf_) {
            d_tap_buf_ = sycl::malloc_device<float>(tap_elems, *q_);
            if (!d_tap_buf_) { err = "collect_tap_acvi: VRAM OOM for d_tap_buf_"; return false; }
        }

        uint32_t flags = (tap_kind == MgCvecTapKind::ThinkEnd)
                             ? (cvec::kFlagTapRollout | cvec::kFlagTapThinkEnd)
                             : cvec::kFlagTapPromptEnd;
        if (tap_with_cvec) flags |= cvec::kFlagTapSteered;

        cvec::MgAcvtWriter writer;
        if (!writer.open(acvt_path, static_cast<uint32_t>(acvi.samples.size()), L, D,
                         acvi.max_probe_tokens, flags, err)) {
            return false;
        }

        auto is_think_end = [&](int32_t tok) -> bool {
            for (int32_t t : think_end_tokens) {
                if (t == tok) return true;
            }
            return false;
        };

        std::vector<float> logits;
        std::vector<float> h_tap(tap_elems);
        std::vector<int32_t> probe_ids(acvi.max_probe_tokens, -1);

        MgSamplingParams sp{};
        sp.temperature = 0.0f;
        MgTokenSampler sampler;

        for (size_t si = 0u; si < acvi.samples.size(); ++si) {
            const auto& toks = acvi.samples[si].tokens;
            reset_kv();
            std::fill(probe_ids.begin(), probe_ids.end(), -1);

            if (tap_kind == MgCvecTapKind::ThinkEnd) {
                // Prefill without tapping, then rollout until think-end token (or max_rollout) and tap there
                cvec_dev_.set_tap_sink(*q_, nullptr, false, tap_with_cvec);
                if (!forward_prefill(toks, logits, err)) return false;
                sampler.reset(sp, hp.vocab_size);
                for (int32_t t : toks) sampler.observe(t);

                int32_t cur_tok = sampler.sample(logits.data());
                sampler.observe(cur_tok);
                bool captured = false;
                const uint32_t limit = (std::max)(1u, max_rollout);
                uint32_t probe_pos = 0u;

                for (uint32_t step = 0u; step < limit; ++step) {
                    const bool hit_end = is_think_end(cur_tok) || hp.is_eos_token(cur_tok);
                    const bool last_step = (step + 1u == limit);
                    if (!captured && (hit_end || last_step)) {
                        cvec_dev_.set_tap_sink(*q_, d_tap_buf_, true, tap_with_cvec);
                        if (!forward_decode_one(cur_tok, logits, err)) {
                            cvec_dev_.set_tap_sink(*q_, nullptr, false, false);
                            return false;
                        }
                        q_->memcpy(h_tap.data(), d_tap_buf_, tap_elems * sizeof(float)).wait();
                        cvec_dev_.set_tap_sink(*q_, nullptr, false, tap_with_cvec);
                        captured = true;
                        cur_tok = sampler.sample(logits.data());
                        sampler.observe(cur_tok);
                        if (probe_pos < acvi.max_probe_tokens) probe_ids[probe_pos++] = cur_tok;
                        break;
                    }
                    if (!forward_decode_one(cur_tok, logits, err)) return false;
                    cur_tok = sampler.sample(logits.data());
                    sampler.observe(cur_tok);
                }

                // Collect remaining probe tokens (answer prefix right after think-end)
                while (probe_pos < acvi.max_probe_tokens && !hp.is_eos_token(cur_tok)) {
                    if (!forward_decode_one(cur_tok, logits, err)) return false;
                    cur_tok = sampler.sample(logits.data());
                    sampler.observe(cur_tok);
                    probe_ids[probe_pos++] = cur_tok;
                }
            } else {
                // Prompt-end tap at the final prompt token
                cvec_dev_.set_tap_sink(*q_, d_tap_buf_, true, tap_with_cvec);
                if (!forward_prefill(toks, logits, err)) {
                    cvec_dev_.set_tap_sink(*q_, nullptr, false, false);
                    return false;
                }
                q_->memcpy(h_tap.data(), d_tap_buf_, tap_elems * sizeof(float)).wait();
                cvec_dev_.set_tap_sink(*q_, nullptr, false, tap_with_cvec);

                if (acvi.max_probe_tokens > 0u) {
                    sampler.reset(sp, hp.vocab_size);
                    for (int32_t t : toks) sampler.observe(t);
                    int32_t next_tok = sampler.sample(logits.data());
                    probe_ids[0] = next_tok;
                    sampler.observe(next_tok);
                    for (uint32_t p = 1u; p < acvi.max_probe_tokens; ++p) {
                        if (hp.is_eos_token(next_tok)) break;
                        if (!forward_decode_one(next_tok, logits, err)) return false;
                        next_tok = sampler.sample(logits.data());
                        probe_ids[p] = next_tok;
                        sampler.observe(next_tok);
                    }
                }
            }

            if (!writer.write_sample(probe_ids.data(), probe_ids.size(), h_tap.data(), h_tap.size(), err)) {
                cvec_dev_.set_tap_sink(*q_, nullptr, false, false);
                return false;
            }
        }
        cvec_dev_.set_tap_sink(*q_, nullptr, false, false);
        return writer.close(err);
    }

    /// Micro-profile every Decode & Prefill operator on the real loaded 30B weights (completes in ~5 seconds).
    bool run_profile_ops(std::string& out_report, std::string& err) {
        if (!loaded_ || !q_) { err = "engine not loaded"; return false; }
        const auto& hp = model_.config();
        const uint32_t D = hp.hidden_size;
        const uint32_t FF = hp.intermediate_size;
        const uint32_t QD = hp.q_dim();
        const uint32_t KVD = hp.kv_dim();
        const auto& DL0 = dev_layers_[0]; // Local SWA
        const auto& KV0 = kv_.layer(0);
        const auto& KV3 = kv_.layer(hp.num_hidden_layers > 3u ? 3u : 0u);

        auto bench_ms = [&](int reps, auto&& fn) -> double {
            fn();
            q_->wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) fn();
            q_->wait();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return ms / static_cast<double>(reps);
        };

        std::string s;
        char buf[512];
        auto emit = [&](const char* name, double ms, double bytes_moved) {
            const double gbps = (ms > 0.0 && bytes_moved > 0.0) ? (bytes_moved / (ms * 1e6)) : 0.0;
            std::snprintf(buf, sizeof(buf), "  %-34s : %8.3f ms  (%6.1f GB/s)\n", name, ms, gbps);
            s += buf;
        };

        s += "=== Decode M=1 Single-Op Breakdown (Layer 0/3 real weights) ===\n";
        double t_rmsnorm = bench_ms(20, [&] { kernels::launch_mg_rmsnorm(*q_, d_x_, DL0.attn_norm, d_norm_, 1u, D, hp.rms_norm_eps); });
        double t_q81_d   = bench_ms(20, [&] { kernels::launch_mg_quantize_q81(*q_, d_norm_, d_x_q81_, D); });
        double t_q81_ff  = bench_ms(20, [&] { kernels::launch_mg_quantize_q81(*q_, d_ffn_h_, d_x_q81_, FF); });
        double t_wq_pair = bench_ms(10, [&] { kernels::launch_mg_gemv_t1_pair(*q_, DL0.wq.ptr, DL0.wq.gtype, d_q_, DL0.wgate.ptr, DL0.wgate.gtype, d_gate_, d_norm_, QD, D, d_x_q81_); });
        double t_wq_fp32 = bench_ms(10, [&] { kernels::launch_mg_gemv_t1_pair(*q_, DL0.wq.ptr, DL0.wq.gtype, d_q_, DL0.wgate.ptr, DL0.wgate.gtype, d_gate_, d_norm_, QD, D, nullptr); });
        double t_wk_pair = bench_ms(10, [&] { kernels::launch_mg_gemv_t1_pair(*q_, DL0.wk.ptr, DL0.wk.gtype, d_k_, DL0.wv.ptr, DL0.wv.gtype, d_v_, d_norm_, KVD, D, d_x_q81_); });
        double t_wk_fp32 = bench_ms(10, [&] { kernels::launch_mg_gemv_t1_pair(*q_, DL0.wk.ptr, DL0.wk.gtype, d_k_, DL0.wv.ptr, DL0.wv.gtype, d_v_, d_norm_, KVD, D, nullptr); });
        double t_wo      = bench_ms(10, [&] { kernels::launch_mg_gemv_t1(*q_, DL0.wo.ptr, DL0.wo.gtype, d_attn_out_, d_proj_, D, QD, false, d_x_q81_); });
        double t_wo_fp32 = bench_ms(10, [&] { kernels::launch_mg_gemv_t1(*q_, DL0.wo.ptr, DL0.wo.gtype, d_attn_out_, d_proj_, D, QD, false, nullptr); });
        double t_fg_dp4  = bench_ms(10, [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, DL0.ffn_gate.ptr, DL0.ffn_up.ptr, d_norm_, d_x_q81_, d_ffn_g_, d_ffn_u_, FF, D, false, 0); });
        double t_fg_dp2  = bench_ms(10, [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, DL0.ffn_gate.ptr, DL0.ffn_up.ptr, d_norm_, d_x_q81_, d_ffn_g_, d_ffn_u_, FF, D, false, 1); });
        double t_fg_dp1  = bench_ms(10, [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, DL0.ffn_gate.ptr, DL0.ffn_up.ptr, d_norm_, d_x_q81_, d_ffn_g_, d_ffn_u_, FF, D, false, 2); });
        double t_fg_fp4  = bench_ms(10, [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, DL0.ffn_gate.ptr, DL0.ffn_up.ptr, d_norm_, nullptr, d_ffn_g_, d_ffn_u_, FF, D, false, 3); });
        double t_fg_fp2  = bench_ms(10, [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, DL0.ffn_gate.ptr, DL0.ffn_up.ptr, d_norm_, nullptr, d_ffn_g_, d_ffn_u_, FF, D, false, 4); });
        double t_fd_dp4  = bench_ms(10, [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, DL0.ffn_down.ptr, nullptr, d_ffn_h_, d_x_q81_, d_proj_, nullptr, D, FF, false, 0); });
        double t_fd_dp2  = bench_ms(10, [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, DL0.ffn_down.ptr, nullptr, d_ffn_h_, d_x_q81_, d_proj_, nullptr, D, FF, false, 1); });
        double t_fd_dp1  = bench_ms(10, [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, DL0.ffn_down.ptr, nullptr, d_ffn_h_, d_x_q81_, d_proj_, nullptr, D, FF, false, 2); });
        double t_fd_fp4  = bench_ms(10, [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, DL0.ffn_down.ptr, nullptr, d_ffn_h_, nullptr, d_proj_, nullptr, D, FF, false, 3); });
        double t_fd_fp2  = bench_ms(10, [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, DL0.ffn_down.ptr, nullptr, d_ffn_h_, nullptr, d_proj_, nullptr, D, FF, false, 4); });
        double t_lm_dp4  = bench_ms(5,  [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, d_output_head_.ptr, nullptr, d_norm_, d_x_q81_, d_logits_, nullptr, hp.vocab_size, D, false, 0); });
        double t_lm_fp4  = bench_ms(5,  [&] { kernels::launch_mg_q4k_coalesced_variant(*q_, d_output_head_.ptr, nullptr, d_norm_, nullptr, d_logits_, nullptr, hp.vocab_size, D, false, 3); });
        double t_post    = bench_ms(20, [&] { kernels::launch_mg_post_rmsnorm_residual_add(*q_, d_proj_, DL0.post_attention_norm, d_x_, 1u, D, hp.post_norm_eps); });
        double t_swiglu  = bench_ms(20, [&] { kernels::launch_mg_swiglu(*q_, d_ffn_g_, d_ffn_u_, d_ffn_h_, FF); });
        double t_softcap = bench_ms(10, [&] { kernels::launch_mg_logit_scale_softcap(*q_, d_logits_, hp.vocab_size, hp.logit_scale, hp.final_logit_softcapping); });
        double t_argmax  = bench_ms(10, [&] { kernels::launch_mg_argmax_t1(*q_, d_logits_, d_argmax_, hp.vocab_size); });

        uint32_t pos_swa = (std::min)(hp.sliding_window, kv_.max_ctx() - 1u);
        uint32_t pos_32k = (std::min)(32000u, kv_.max_ctx() - 1u);
        double t_attn_swa = bench_ms(10, [&] {
            kernels::launch_mg_decode_attn_t1(*q_, d_q_, KV0.d_k, KV0.d_v, d_attn_out_, nullptr, pos_swa,
                                              hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                                              KV0.window_size, KV0.capacity_slots, true, hp.attn_kq_scale(),
                                              d_attn_split_m_, d_attn_split_l_, d_attn_split_o_, 32u);
        });
        double t_attn_32k = bench_ms(10, [&] {
            kernels::launch_mg_decode_attn_t1(*q_, d_q_, KV3.d_k, KV3.d_v, d_attn_out_, nullptr, pos_32k,
                                              hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                                              KV3.window_size, KV3.capacity_slots, false, hp.attn_kq_scale(),
                                              d_attn_split_m_, d_attn_split_l_, d_attn_split_o_, kAttnMaxSplits);
        });

        emit("rmsnorm(D)", t_rmsnorm, D * 8.0);
        emit("q81_quant(D)", t_q81_d, D * 4.0);
        emit("q81_quant(FF)", t_q81_ff, FF * 4.0);
        emit("wq+wgate coal-dp4a(8192x6656)", t_wq_pair, 2.0 * static_cast<double>(DL0.wq.nbytes));
        emit("wq+wgate coal-fp32(8192x6656)", t_wq_fp32, 2.0 * static_cast<double>(DL0.wq.nbytes));
        emit("wk+wv coal-dp4a(512x6656)", t_wk_pair, 2.0 * static_cast<double>(DL0.wk.nbytes));
        emit("wk+wv coal-fp32(512x6656)", t_wk_fp32, 2.0 * static_cast<double>(DL0.wk.nbytes));
        emit("wo coal-dp4a(6656x4096)", t_wo, static_cast<double>(DL0.wo.nbytes));
        emit("wo coal-fp32(6656x4096)", t_wo_fp32, static_cast<double>(DL0.wo.nbytes));
        emit("ffn_g+u coal-dp4a R4", t_fg_dp4, 2.0 * static_cast<double>(DL0.ffn_gate.nbytes));
        emit("ffn_g+u coal-dp4a R2", t_fg_dp2, 2.0 * static_cast<double>(DL0.ffn_gate.nbytes));
        emit("ffn_g+u coal-dp4a R1", t_fg_dp1, 2.0 * static_cast<double>(DL0.ffn_gate.nbytes));
        emit("ffn_g+u coal-fp32 R4", t_fg_fp4, 2.0 * static_cast<double>(DL0.ffn_gate.nbytes));
        emit("ffn_g+u coal-fp32 R2", t_fg_fp2, 2.0 * static_cast<double>(DL0.ffn_gate.nbytes));
        emit("ffn_down coal-dp4a R4", t_fd_dp4, static_cast<double>(DL0.ffn_down.nbytes));
        emit("ffn_down coal-dp4a R2", t_fd_dp2, static_cast<double>(DL0.ffn_down.nbytes));
        emit("ffn_down coal-dp4a R1", t_fd_dp1, static_cast<double>(DL0.ffn_down.nbytes));
        emit("ffn_down coal-fp32 R4", t_fd_fp4, static_cast<double>(DL0.ffn_down.nbytes));
        emit("ffn_down coal-fp32 R2", t_fd_fp2, static_cast<double>(DL0.ffn_down.nbytes));
        emit("lm_head coal-dp4a R4", t_lm_dp4, static_cast<double>(d_output_head_.nbytes));
        emit("lm_head coal-fp32 R4", t_lm_fp4, static_cast<double>(d_output_head_.nbytes));
        emit("post_norm_res_add", t_post, D * 12.0);
        emit("swiglu(FF)", t_swiglu, FF * 12.0);
        emit("decode_attn SWA(2048, sp=32)", t_attn_swa, 2048.0 * 2.0 * 2.0 * hp.head_dim * 2.0);
        emit("decode_attn Global(32K, sp=64)", t_attn_32k, static_cast<double>(pos_32k) * 2.0 * 2.0 * hp.head_dim * 2.0);
        emit("logit_softcap(202K)", t_softcap, hp.vocab_size * 8.0);
        emit("argmax(202K)", t_argmax, hp.vocab_size * 4.0);

        const double est_layer_dp4a = 2.0 * t_rmsnorm + 2.0 * t_q81_d + t_q81_ff + t_wq_pair + t_wk_pair + t_wo +
                                      t_fg_dp4 + t_fd_dp2 + 2.0 * t_post + t_swiglu;
        const double est_tok_dp4a = 52.0 * est_layer_dp4a + 39.0 * t_attn_swa + 13.0 * t_attn_32k + t_lm_dp4 + t_softcap + t_argmax;
        const double est_layer_fp32 = 2.0 * t_rmsnorm + t_wq_fp32 + t_wk_fp32 + t_wo_fp32 +
                                      t_fg_fp4 + t_fd_fp2 + 2.0 * t_post + t_swiglu;
        const double est_tok_fp32 = 52.0 * est_layer_fp32 + 39.0 * t_attn_swa + 13.0 * t_attn_32k + t_lm_fp4 + t_softcap + t_argmax;
        std::snprintf(buf, sizeof(buf), "  >> Est 52-layer 32K Decode (coal-dp4a): %.2f ms (%.2f tok/s)\n  >> Est 52-layer 32K Decode (coal-fp32): %.2f ms (%.2f tok/s)\n",
                      est_tok_dp4a, est_tok_dp4a > 0.0 ? 1000.0 / est_tok_dp4a : 0.0,
                      est_tok_fp32, est_tok_fp32 > 0.0 ? 1000.0 / est_tok_fp32 : 0.0);
        s += buf;

        s += "\n=== Phase MG-5 On-the-Fly VNNI INT8 XMX Verify (M=8 & M=16) Breakdown ===\n";
        const bool int8_xmx_ok = kernels::detail_mg_q::mg_device_supports_int8_xmx_cached(q_->get_device());
        kernels::launch_mg_quantize_q81_batch(*q_, d_norm_, d_x_q81_, 16u, D);
        kernels::launch_mg_quantize_q81_soa(*q_, d_norm_, d_x_q8_qs_, d_x_q8_ds_, 16u, D);
        q_->wait();
        double m8_wq_old  = bench_ms(5, [&] { kernels::launch_mg_q4k_gemm_multicol_dp4a(*q_, DL0.wq.ptr, DL0.wgate.ptr, d_x_q81_, d_q_, d_gate_, 8u, QD, D, false, nullptr); });
        double m8_wq_w128 = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_variant(*q_, DL0.wq.ptr, DL0.wgate.ptr, d_x_q81_, d_q_, d_gate_, 8u, QD, D, false, nullptr, 0); });
        double m8_wq_xmx  = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.wq.ptr, DL0.wgate.ptr, d_x_q8_qs_, d_x_q8_ds_, d_q_, d_gate_, 8u, QD, D, false, nullptr); });
        double m8_wk_old  = bench_ms(5, [&] { kernels::launch_mg_q4k_gemm_multicol_dp4a(*q_, DL0.wk.ptr, DL0.wv.ptr, d_x_q81_, d_k_, d_v_, 8u, KVD, D, false, nullptr); });
        double m8_wk_1sg  = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.wk.ptr, DL0.wv.ptr, d_x_q8_qs_, d_x_q8_ds_, d_k_, d_v_, 8u, KVD, D, false, nullptr); });
        double m8_wo_xmx  = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.wo.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, 8u, D, QD, false, nullptr); });
        double m8_fg_old  = bench_ms(5, [&] { kernels::launch_mg_q4k_gemm_multicol_dp4a(*q_, DL0.ffn_gate.ptr, DL0.ffn_up.ptr, d_x_q81_, d_ffn_g_, d_ffn_u_, 8u, FF, D, false, nullptr); });
        double m8_fg_w128 = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_variant(*q_, DL0.ffn_gate.ptr, DL0.ffn_up.ptr, d_x_q81_, d_ffn_g_, d_ffn_u_, 8u, FF, D, false, nullptr, 0); });
        double m8_fg_xmx  = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.ffn_gate.ptr, DL0.ffn_up.ptr, d_x_q8_qs_, d_x_q8_ds_, d_ffn_g_, d_ffn_u_, 8u, FF, D, false, nullptr); });
        double m8_fd_old  = bench_ms(5, [&] { kernels::launch_mg_q4k_gemm_multicol_dp4a(*q_, DL0.ffn_down.ptr, nullptr, d_x_q81_, d_proj_, nullptr, 8u, D, FF, false, nullptr); });
        double m8_fd_w128 = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_soa_variant(*q_, DL0.ffn_down.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, 8u, D, FF, false, nullptr, 6); });
        double m8_fd_xmx  = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.ffn_down.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, 8u, D, FF, false, nullptr); });

        double m16_wq_xmx = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.wq.ptr, DL0.wgate.ptr, d_x_q8_qs_, d_x_q8_ds_, d_q_, d_gate_, 16u, QD, D, false, nullptr); });
        double m16_wk_1sg = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.wk.ptr, DL0.wv.ptr, d_x_q8_qs_, d_x_q8_ds_, d_k_, d_v_, 16u, KVD, D, false, nullptr); });
        double m16_wo_xmx = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.wo.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, 16u, D, QD, false, nullptr); });
        double m16_fg_xmx = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.ffn_gate.ptr, DL0.ffn_up.ptr, d_x_q8_qs_, d_x_q8_ds_, d_ffn_g_, d_ffn_u_, 16u, FF, D, false, nullptr); });
        double m16_fd_xmx = bench_ms(5, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.ffn_down.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, 16u, D, FF, false, nullptr); });
        double m8_lm_xmx  = bench_ms(3, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, d_output_head_.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_logits_, nullptr, 8u, hp.vocab_size, D, false, nullptr); });
        double m8_rms     = bench_ms(10, [&] { kernels::launch_mg_rmsnorm(*q_, d_x_, DL0.attn_norm, d_norm_, 8u, D, hp.rms_norm_eps); });
        double m8_post    = bench_ms(10, [&] { kernels::launch_mg_post_rmsnorm_cvec_residual_add(*q_, d_proj_, DL0.post_attention_norm, d_x_, cvec_dev_.device_ctrl(), 8u, D, 0u, false, hp.post_norm_eps); });
        double m8_q81_d   = bench_ms(10, [&] { kernels::launch_mg_quantize_q81_soa(*q_, d_norm_, d_x_q8_qs_, d_x_q8_ds_, 8u, D, nullptr); });
        double m8_q81_ff  = bench_ms(10, [&] { kernels::launch_mg_quantize_q81_soa(*q_, d_ffn_h_, d_x_q8_qs_, d_x_q8_ds_, 8u, FF, nullptr); });
        double m8_qk      = bench_ms(10, [&] { kernels::launch_mg_qk_norm_rope_kv_write(*q_, d_q_, d_k_, d_v_, DL0.attn_q_norm, DL0.attn_k_norm, KV0.d_k, KV0.d_v, nullptr, 150u, 8u, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim, KV0.capacity_slots, true, true, hp.rms_norm_eps, hp.rope_theta, nullptr, false); });
        double m8_swiglu  = bench_ms(10, [&] { kernels::launch_mg_swiglu(*q_, d_ffn_g_, d_ffn_u_, d_ffn_h_, 8u * FF); });
        std::string v_err;
        allocate_dflash_verify_workspace(v_err);
        double m8_attn_swa = d_attn_split_m8_m_ ? bench_ms(5, [&] { kernels::launch_mg_verify_attn_batch(*q_, d_q_, KV0.d_k, KV0.d_v, d_attn_out_, nullptr, nullptr, 150u, 8u, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim, KV0.window_size, KV0.capacity_slots, true, hp.attn_kq_scale(), d_attn_split_m8_m_, d_attn_split_m8_l_, d_attn_split_m8_o_, 32u); }) : 0.0;
        double m8_attn_glb = d_attn_split_m8_m_ ? bench_ms(5, [&] { kernels::launch_mg_verify_attn_batch(*q_, d_q_, KV3.d_k, KV3.d_v, d_attn_out_, nullptr, nullptr, 150u, 8u, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim, KV3.window_size, KV3.capacity_slots, false, hp.attn_kq_scale(), d_attn_split_m8_m_, d_attn_split_m8_l_, d_attn_split_m8_o_, 64u); }) : 0.0;
        double m16_attn_swa = d_attn_split_m8_m_ ? bench_ms(5, [&] { kernels::launch_mg_verify_attn_batch(*q_, d_q_, KV0.d_k, KV0.d_v, d_attn_out_, nullptr, nullptr, 150u, 16u, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim, KV0.window_size, KV0.capacity_slots, true, hp.attn_kq_scale(), d_attn_split_m8_m_, d_attn_split_m8_l_, d_attn_split_m8_o_, 32u); }) : 0.0;
        double m16_attn_glb = d_attn_split_m8_m_ ? bench_ms(5, [&] { kernels::launch_mg_verify_attn_batch(*q_, d_q_, KV3.d_k, KV3.d_v, d_attn_out_, nullptr, nullptr, 150u, 16u, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim, KV3.window_size, KV3.capacity_slots, false, hp.attn_kq_scale(), d_attn_split_m8_m_, d_attn_split_m8_l_, d_attn_split_m8_o_, 64u); }) : 0.0;
        double m8_lm_full = d_logits_m8_ ? bench_ms(3, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, d_output_head_.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_logits_m8_, nullptr, 8u, hp.vocab_size, D, false, nullptr); }) : 0.0;
        double m16_lm_full = d_logits_m8_ ? bench_ms(3, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, d_output_head_.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_logits_m8_, nullptr, 16u, hp.vocab_size, D, false, nullptr); }) : 0.0;
        double m8_argmax  = d_logits_m8_ ? bench_ms(5, [&] { kernels::launch_mg_argmax_batch(*q_, d_logits_m8_, d_argmax_m8_, nullptr, 8u, hp.vocab_size); }) : 0.0;
        (void) m8_lm_xmx;

        emit("M=8 wq+wgate SLM-int2 (old)", m8_wq_old, 2.0 * static_cast<double>(DL0.wq.nbytes));
        emit("M=8 wq+wgate VNNI W128", m8_wq_w128, 2.0 * static_cast<double>(DL0.wq.nbytes));
        emit("M=8 wq+wgate DirectA-G128", m8_wq_xmx, 2.0 * static_cast<double>(DL0.wq.nbytes));
        emit("M=8 wk+wv SLM-int2 (old)", m8_wk_old, 2.0 * static_cast<double>(DL0.wk.nbytes));
        emit("M=8 wk+wv ZeroSlmDp4a-G128", m8_wk_1sg, 2.0 * static_cast<double>(DL0.wk.nbytes));
        emit("M=8 wo DirectA-G128", m8_wo_xmx, static_cast<double>(DL0.wo.nbytes));
        emit("M=8 ffn_g+u SLM-int2 (old)", m8_fg_old, 2.0 * static_cast<double>(DL0.ffn_gate.nbytes));
        emit("M=8 ffn_g+u VNNI W128", m8_fg_w128, 2.0 * static_cast<double>(DL0.ffn_gate.nbytes));
        emit("M=8 ffn_g+u DirectA-G128", m8_fg_xmx, 2.0 * static_cast<double>(DL0.ffn_gate.nbytes));
        emit("M=8 ffn_down SLM-int2 (old)", m8_fd_old, static_cast<double>(DL0.ffn_down.nbytes));
        emit("M=8 ffn_down DirectA-4SB-WG64", m8_fd_w128, static_cast<double>(DL0.ffn_down.nbytes));
        emit("M=8 ffn_down DirectA-2SB-WG64", m8_fd_xmx, static_cast<double>(DL0.ffn_down.nbytes));
        emit("M=8 lm_head DirectA-G128", m8_lm_full, static_cast<double>(d_output_head_.nbytes));
        emit("M=8 verify_attn SWA@150 (sp=32)", m8_attn_swa, 0.0);
        emit("M=8 verify_attn Global@150 (sp=64)", m8_attn_glb, 0.0);
        emit("M=8 rmsnorm/post/q81/qk/swiglu/arg", m8_rms + m8_post + m8_q81_d + m8_q81_ff + m8_qk + m8_swiglu + m8_argmax, 0.0);
        emit("M=16 wq+wgate DirectA-G128", m16_wq_xmx, 2.0 * static_cast<double>(DL0.wq.nbytes));
        emit("M=16 wk+wv ZeroSlmDp4a-G128", m16_wk_1sg, 2.0 * static_cast<double>(DL0.wk.nbytes));
        emit("M=16 wo DirectA-G128", m16_wo_xmx, static_cast<double>(DL0.wo.nbytes));
        emit("M=16 ffn_g+u DirectA-G128", m16_fg_xmx, 2.0 * static_cast<double>(DL0.ffn_gate.nbytes));
        emit("M=16 ffn_down DirectA-G128", m16_fd_xmx, static_cast<double>(DL0.ffn_down.nbytes));
        emit("M=16 lm_head DirectA-G128", m16_lm_full, static_cast<double>(d_output_head_.nbytes));
        emit("M=16 verify_attn SWA@150 (sp=32)", m16_attn_swa, 0.0);
        emit("M=16 verify_attn Global@150 (sp=64)", m16_attn_glb, 0.0);

        // Phase MG-5.1 Candidate Showdown (M=16 var=8 vs 15..19; M=8 var=6 vs 20..22) on real Layer-0 weights
        s += "\n=== Phase MG-5.1 M=16 & M=8 Medium-N Candidate Showdown (Real 30B Layer-0) ===\n";
        auto prof_m16_vars = [&](const char* label, const uint8_t* w1, const uint8_t* w2, float* y1, float* y2, uint32_t n_rows, uint32_t k_dim, double bytes) {
            const struct { int var; const char* tag; } cands[] = {
                {8,  "var8  DirectA-4SB-WG64(base)"},
                {15, "var15 SharedB-SGN1-FULL256"},
                {16, "var16 SharedB-SGN2-FULL256"},
                {17, "var17 SharedB-SGN1-HALF128"},
                {23, "var23 SharedB-SGN2-HALF128"},
                {24, "var24 SharedB-SGN4-HALF128"},
                {25, "var25 SharedB-SGN2-HALF128-DB"},
                {18, "var18 GRF256-4CI-WG16"},
                {19, "var19 GRF256-4CI-WG32"},
            };
            for (const auto& c : cands) {
                double ms = bench_ms(5, [&] {
                    kernels::launch_mg_q4k_vnni_xmx_soa_variant(*q_, w1, w2, d_x_q8_qs_, d_x_q8_ds_, y1, y2, 16u, n_rows, k_dim, false, nullptr, c.var);
                });
                char nm[64];
                std::snprintf(nm, sizeof(nm), "M16 %-8s %s", label, c.tag);
                emit(nm, ms, bytes);
            }
        };
        prof_m16_vars("ffn_down", DL0.ffn_down.ptr, nullptr, d_proj_, nullptr, D, FF, static_cast<double>(DL0.ffn_down.nbytes));
        prof_m16_vars("wq+wgate", DL0.wq.ptr, DL0.wgate.ptr, d_q_, d_gate_, QD, D, 2.0 * static_cast<double>(DL0.wq.nbytes));
        prof_m16_vars("wo",       DL0.wo.ptr, nullptr, d_proj_, nullptr, D, QD, static_cast<double>(DL0.wo.nbytes));

        auto prof_m8_vars = [&](const char* label, const uint8_t* w1, const uint8_t* w2, float* y1, float* y2, uint32_t n_rows, uint32_t k_dim, double bytes) {
            const struct { int var; const char* tag; } cands[] = {
                {6,  "var6  DirectA-4SB-WG64(base)"},
                {20, "var20 M8Opt-WG16-FULL256"},
                {21, "var21 M8Opt-WG16-HALF128"},
                {26, "var26 M8Opt-WG32-HALF128"},
                {27, "var27 M8Opt-WG64-HALF128"},
                {22, "var22 M8Opt-WG32-FULL256"},
            };
            for (const auto& c : cands) {
                double ms = bench_ms(5, [&] {
                    kernels::launch_mg_q4k_vnni_xmx_soa_variant(*q_, w1, w2, d_x_q8_qs_, d_x_q8_ds_, y1, y2, 8u, n_rows, k_dim, false, nullptr, c.var);
                });
                char nm[64];
                std::snprintf(nm, sizeof(nm), "M8  %-8s %s", label, c.tag);
                emit(nm, ms, bytes);
            }
        };
        prof_m8_vars("ffn_down", DL0.ffn_down.ptr, nullptr, d_proj_, nullptr, D, FF, static_cast<double>(DL0.ffn_down.nbytes));
        prof_m8_vars("wq+wgate", DL0.wq.ptr, DL0.wgate.ptr, d_q_, d_gate_, QD, D, 2.0 * static_cast<double>(DL0.wq.nbytes));
        prof_m8_vars("wo",       DL0.wo.ptr, nullptr, d_proj_, nullptr, D, QD, static_cast<double>(DL0.wo.nbytes));

        const double est_m8_mm = 52.0 * (m8_wq_xmx + m8_wk_1sg + m8_wo_xmx + m8_fg_xmx + m8_fd_xmx);
        const double est_m8_nonmm = 52.0 * (2.0 * m8_rms + 2.0 * m8_post + 3.0 * m8_q81_d + m8_q81_ff + m8_qk + m8_swiglu) + 39.0 * m8_attn_swa + 13.0 * m8_attn_glb + m8_lm_full + m8_argmax;
        const double est_m16_mm = 52.0 * (m16_wq_xmx + m16_wk_1sg + m16_wo_xmx + m16_fg_xmx + m16_fd_xmx);
        const double est_m16_attn = 39.0 * m16_attn_swa + 13.0 * m16_attn_glb;
        std::snprintf(buf, sizeof(buf),
                      "  >> Est 52-layer Q4_K MatMul (int8_xmx=%s): M=8 %.2f ms (%.1f GB/s) + nonMM %.2f ms (attn %.2f ms) = %.2f ms | M=16 %.2f ms (%.1f GB/s) + attn %.2f ms + lm %.2f ms\n",
                      int8_xmx_ok ? "YES" : "NO",
                      est_m8_mm, est_m8_mm > 0.0 ? (52.0 * 272.21e6) / (est_m8_mm * 1e6) : 0.0,
                      est_m8_nonmm, 39.0 * m8_attn_swa + 13.0 * m8_attn_glb, est_m8_mm + est_m8_nonmm,
                      est_m16_mm, est_m16_mm > 0.0 ? (52.0 * 272.21e6) / (est_m16_mm * 1e6) : 0.0,
                      est_m16_attn, m16_lm_full);
        s += buf;

        // Also benchmark real 52-layer forward_verify_m8 (Graph ON vs Graph OFF) AND 5-way 52-layer isolation!
        {
            std::vector<int32_t> t8(8, 100), t16(16, 100), am_out;
            auto set_pos150 = [&] { kv_.reset(); kv_.advance(150u); };
            set_pos150();
            forward_verify_m8(t8, am_out, nullptr, v_err, false); // record M=8 graph
            double v8_gr = bench_ms(3, [&] { set_pos150(); forward_verify_m8(t8, am_out, nullptr, v_err, false); });
            double v8_ng = bench_ms(3, [&] { set_pos150(); forward_verify_m8(t8, am_out, nullptr, v_err, true); });
            // 52-layer real-weights isolation (pinpoints any gap between Est and Real 52-layer!)
            double v8_52mm = bench_ms(3, [&] {
                for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                    const auto& DL = dev_layers_[il];
                    kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL.wq.ptr, DL.wgate.ptr, d_x_q8_qs_, d_x_q8_ds_, d_q_, d_gate_, 8u, QD, D, false, nullptr);
                    kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL.wk.ptr, DL.wv.ptr, d_x_q8_qs_, d_x_q8_ds_, d_k_, d_v_, 8u, KVD, D, false, nullptr);
                    kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL.wo.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, 8u, D, QD, false, nullptr);
                    kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL.ffn_gate.ptr, DL.ffn_up.ptr, d_x_q8_qs_, d_x_q8_ds_, d_ffn_g_, d_ffn_u_, 8u, FF, D, false, nullptr);
                    kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL.ffn_down.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, 8u, D, FF, false, nullptr);
                }
            });
            double v8_52nonmm = bench_ms(3, [&] {
                for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                    const auto& DL = dev_layers_[il];
                    const auto& KVB = kv_.layer(il);
                    kernels::launch_mg_rmsnorm(*q_, d_x_, DL.attn_norm, d_norm_, 8u, D, hp.rms_norm_eps);
                    kernels::launch_mg_quantize_q81_soa(*q_, d_norm_, d_x_q8_qs_, d_x_q8_ds_, 8u, D, nullptr);
                    kernels::launch_mg_qk_norm_rope_kv_write(*q_, d_q_, d_k_, d_v_, DL.attn_q_norm, DL.attn_k_norm,
                        KVB.d_k, KVB.d_v, nullptr, 150u, 8u, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                        KVB.capacity_slots, KVB.is_swa, hp.layer_has_rope(il), hp.rms_norm_eps, hp.rope_theta, nullptr, false);
                    const uint32_t n_splits = KVB.is_swa ? 32u : kAttnMaxSplits;
                    kernels::launch_mg_verify_attn_batch(*q_, d_q_, KVB.d_k, KVB.d_v, d_attn_out_, nullptr, nullptr, 150u, 8u,
                        hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim, KVB.window_size, KVB.capacity_slots,
                        KVB.is_swa, hp.attn_kq_scale(), d_attn_split_m8_m_, d_attn_split_m8_l_, d_attn_split_m8_o_, n_splits);
                    kernels::launch_mg_gated_attn_mul(*q_, d_attn_out_, d_gate_, static_cast<size_t>(8u) * QD);
                    kernels::launch_mg_quantize_q81_soa(*q_, d_attn_out_, d_x_q8_qs_, d_x_q8_ds_, 8u, QD, nullptr);
                    kernels::launch_mg_post_rmsnorm_cvec_residual_add(*q_, d_proj_, DL.post_attention_norm, d_x_, cvec_dev_.device_ctrl(), 8u, D, il, false, hp.post_norm_eps);
                    kernels::launch_mg_rmsnorm(*q_, d_x_, DL.ffn_norm, d_norm_, 8u, D, hp.rms_norm_eps);
                    kernels::launch_mg_quantize_q81_soa(*q_, d_norm_, d_x_q8_qs_, d_x_q8_ds_, 8u, D, nullptr);
                    kernels::launch_mg_swiglu(*q_, d_ffn_g_, d_ffn_u_, d_ffn_h_, static_cast<size_t>(8u) * FF);
                    kernels::launch_mg_quantize_q81_soa(*q_, d_ffn_h_, d_x_q8_qs_, d_x_q8_ds_, 8u, FF, nullptr);
                    kernels::launch_mg_post_rmsnorm_cvec_residual_add(*q_, d_proj_, DL.post_ffw_norm, d_x_, cvec_dev_.device_ctrl(), 8u, D, il, true, hp.post_norm_eps);
                }
            });
            double v8_outhead = bench_ms(3, [&] { enqueue_output_head_m8(d_x_, 8u, nullptr); });
            set_pos150();
            forward_verify_m8(t16, am_out, nullptr, v_err, false); // record M=16 graph
            double v16_gr = bench_ms(3, [&] { set_pos150(); forward_verify_m8(t16, am_out, nullptr, v_err, false); });
            double v16_ng = bench_ms(3, [&] { set_pos150(); forward_verify_m8(t16, am_out, nullptr, v_err, true); });
            double v16_52mm = bench_ms(3, [&] {
                for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                    const auto& DL = dev_layers_[il];
                    kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL.wq.ptr, DL.wgate.ptr, d_x_q8_qs_, d_x_q8_ds_, d_q_, d_gate_, 16u, QD, D, false, nullptr);
                    kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL.wk.ptr, DL.wv.ptr, d_x_q8_qs_, d_x_q8_ds_, d_k_, d_v_, 16u, KVD, D, false, nullptr);
                    kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL.wo.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, 16u, D, QD, false, nullptr);
                    kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL.ffn_gate.ptr, DL.ffn_up.ptr, d_x_q8_qs_, d_x_q8_ds_, d_ffn_g_, d_ffn_u_, 16u, FF, D, false, nullptr);
                    kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL.ffn_down.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, 16u, D, FF, false, nullptr);
                }
            });
            kv_.reset();
            std::snprintf(buf, sizeof(buf),
                          "  >> Real 52-layer forward_verify_m8@pos150: M=8 Graph=%.2f ms / NoGraph=%.2f ms | M=16 Graph=%.2f ms / NoGraph=%.2f ms\n"
                          "  >> 52L Isolation: M=8 52L_MM=%.2f ms + 52L_nonMM=%.2f ms + OutHead=%.2f ms (sum=%.2f ms) | M=16 52L_MM=%.2f ms\n",
                          v8_gr, v8_ng, v16_gr, v16_ng, v8_52mm, v8_52nonmm, v8_outhead, v8_52mm + v8_52nonmm + v8_outhead, v16_52mm);
            s += buf;
        }

        s += "\n=== Prefill T=1024 Zero-Scratch On-the-Fly VNNI XMX Breakdown ===\n";
        const uint32_t Tp = (std::min)(1024u, cfg_.prefill_chunk);
        double p_q81_d   = bench_ms(3, [&] { kernels::launch_mg_quantize_q81_soa(*q_, d_norm_, d_x_q8_qs_, d_x_q8_ds_, Tp, D); });
        double p_vnni_64 = bench_ms(3, [&] { kernels::launch_mg_q4k_vnni_xmx_soa_variant(*q_, DL0.ffn_gate.ptr, DL0.ffn_up.ptr, d_x_q8_qs_, d_x_q8_ds_, d_ffn_g_, d_ffn_u_, Tp, FF, D, false, nullptr, 13); });
        double p_vnni_128= bench_ms(3, [&] { kernels::launch_mg_q4k_vnni_xmx_soa_variant(*q_, DL0.ffn_gate.ptr, DL0.ffn_up.ptr, d_x_q8_qs_, d_x_q8_ds_, d_ffn_g_, d_ffn_u_, Tp, FF, D, false, nullptr, 14); });
        double p_fd_128  = bench_ms(3, [&] { kernels::launch_mg_q4k_vnni_xmx_soa_variant(*q_, DL0.ffn_down.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, Tp, D, FF, false, nullptr, 14); });
        double p_fd_g128 = bench_ms(3, [&] { kernels::launch_mg_q4k_vnni_xmx_soa_variant(*q_, DL0.ffn_down.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, Tp, D, FF, false, nullptr, 13); });
        double p_wq_128  = bench_ms(3, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.wq.ptr, DL0.wgate.ptr, d_x_q8_qs_, d_x_q8_ds_, d_q_, d_gate_, Tp, QD, D, false, nullptr); });
        double p_wo_128  = bench_ms(3, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.wo.ptr, nullptr, d_x_q8_qs_, d_x_q8_ds_, d_proj_, nullptr, Tp, D, QD, false, nullptr); });
        double p_wk_128  = bench_ms(3, [&] { kernels::launch_mg_q4k_vnni_xmx_soa(*q_, DL0.wk.ptr, DL0.wv.ptr, d_x_q8_qs_, d_x_q8_ds_, d_k_, d_v_, Tp, KVD, D, false, nullptr); });
        double p_attn_swa = bench_ms(3, [&] {
            kernels::launch_mg_prefill_attn(*q_, d_q_, KV0.d_k, KV0.d_v, d_attn_out_, 2048u, Tp,
                                            hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                                            KV0.window_size, KV0.capacity_slots, true, hp.attn_kq_scale());
        });
        double p_attn_16k = bench_ms(2, [&] {
            kernels::launch_mg_prefill_attn(*q_, d_q_, KV3.d_k, KV3.d_v, d_attn_out_, (std::min)(16000u, kv_.max_ctx() - Tp), Tp,
                                            hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                                            KV3.window_size, KV3.capacity_slots, false, hp.attn_kq_scale());
        });
        emit("q81_quant_soa(Tp x 6656)", p_q81_d, static_cast<double>(Tp) * D * 4.0);
        emit("vnni_xmx DirectA-G128-1BSB ffn_g+u", p_vnni_64, 2.0 * static_cast<double>(DL0.ffn_gate.nbytes));
        emit("vnni_xmx FULL256-ci4 ffn_g+u", p_vnni_128, 2.0 * static_cast<double>(DL0.ffn_gate.nbytes));
        emit("vnni_xmx FULL256-ci4 ffn_down", p_fd_128, static_cast<double>(DL0.ffn_down.nbytes));
        emit("vnni_xmx DirectA-G128-1BSB ffn_down", p_fd_g128, static_cast<double>(DL0.ffn_down.nbytes));
        emit("vnni_xmx FULL256-ci4 wq+wgate", p_wq_128, 2.0 * static_cast<double>(DL0.wq.nbytes));
        emit("vnni_xmx FULL256-ci4 wo", p_wo_128, static_cast<double>(DL0.wo.nbytes));
        emit("vnni_xmx 64x128 wk+wv", p_wk_128, 2.0 * static_cast<double>(DL0.wk.nbytes));
        emit("prefill_attn Qt4-DivFree SWA@2K", p_attn_swa, 0.0);
        emit("prefill_attn Qt4-DivFree Glb@16K", p_attn_16k, 0.0);
        const double est_pf_mm = 52.0 * (p_wq_128 + p_wk_128 + p_wo_128 + p_vnni_128 + p_fd_128);
        const double tops_64 = (4.0 * Tp * FF * D) / (p_vnni_64 * 1e9);
        const double tops_128 = (4.0 * Tp * FF * D) / (p_vnni_128 * 1e9);
        std::snprintf(buf, sizeof(buf),
                      "  >> On-the-Fly VNNI XMX Prefill (Tp=%u): 1BSB %.2f TOPS | FULL256-ci4 %.2f TOPS | 52L_MM=%.1f ms | d_bf16_scratch_=%llu B\n",
                      Tp, tops_64, tops_128, est_pf_mm, static_cast<unsigned long long>(bf16_scratch_bytes()));
        s += buf;

        out_report = std::move(s);
        return true;
    }

    /// Full CPU reference forward pass on the currently loaded GGUF model (for exact parity testing on synthetic/small models).
    bool forward_cpu_reference(const std::vector<int32_t>& tokens, std::vector<float>& out_last_logits, std::string& err) const {
        if (!model_.is_loaded() || tokens.empty()) {
            err = "model not loaded or empty tokens";
            return false;
        }
        // If UMA partial-mmap released non-embedding host views, temporarily open full view for CPU reference.
        std::unique_ptr<MgGgufModel> full_tmp;
        const MgGgufModel* ref_m = &model_;
        if (model_.is_uma_partial_mapped()) {
            full_tmp = std::make_unique<MgGgufModel>();
            if (!full_tmp->load(cfg_.model_path, err)) return false;
            ref_m = full_tmp.get();
        }
        const auto& hp = ref_m->config();
        const uint32_t T = static_cast<uint32_t>(tokens.size());
        const uint32_t D = hp.hidden_size;
        const uint32_t FF = hp.intermediate_size;
        const uint32_t H = hp.num_attention_heads;
        const uint32_t HKV = hp.num_key_value_heads;
        const uint32_t HD = hp.head_dim;
        const uint32_t QD = hp.q_dim();
        const uint32_t KVD = hp.kv_dim();
        const uint32_t GQA = hp.gqa_group_size();
        const float kq_scale = hp.attn_kq_scale();

        std::vector<float> x(static_cast<size_t>(T) * D);
        for (uint32_t t = 0u; t < T; ++t) {
            if (!lookup_token_embd(tokens[t], x.data() + static_cast<size_t>(t) * D)) {
                err = "token out of range";
                return false;
            }
        }
        if (hp.use_embedding_rmsnorm) {
            kernels::mg_rmsnorm_cpu(x.data(), nullptr, x.data(), T, D, hp.rms_norm_eps);
        }

        std::vector<float> norm(static_cast<size_t>(T) * D);
        std::vector<float> Q(static_cast<size_t>(T) * QD);
        std::vector<float> K(static_cast<size_t>(T) * KVD);
        std::vector<float> V(static_cast<size_t>(T) * KVD);
        std::vector<float> gate(static_cast<size_t>(T) * QD);
        std::vector<float> attn_out(static_cast<size_t>(T) * QD);
        std::vector<float> proj(static_cast<size_t>(T) * D);
        std::vector<float> fg(static_cast<size_t>(T) * FF);
        std::vector<float> fu(static_cast<size_t>(T) * FF);
        std::vector<float> fh(static_cast<size_t>(T) * FF);

        for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
            const auto& L = ref_m->layers()[il];
            std::vector<float> w_an, w_pan, w_qn, w_kn, w_fn, w_pfn;
            MgGgufModel::extract_1d_f32(L.attn_norm, w_an);
            MgGgufModel::extract_1d_f32(L.post_attention_norm, w_pan);
            MgGgufModel::extract_1d_f32(L.ffn_norm, w_fn);
            MgGgufModel::extract_1d_f32(L.post_ffw_norm, w_pfn);
            if (L.attn_q_norm.valid()) MgGgufModel::extract_1d_f32(L.attn_q_norm, w_qn);
            else w_qn.assign(HD, hp.qk_scale_factor);
            if (L.attn_k_norm.valid()) MgGgufModel::extract_1d_f32(L.attn_k_norm, w_kn);
            else w_kn.assign(HD, 1.0f);

            kernels::mg_rmsnorm_cpu(x.data(), w_an.data(), norm.data(), T, D, hp.rms_norm_eps);

            kernels::mg_linear_cpu(L.attn_q.data, L.attn_q.gtype, L.attn_q.row_bytes, norm.data(), Q.data(), T, QD, D);
            kernels::mg_linear_cpu(L.attn_k.data, L.attn_k.gtype, L.attn_k.row_bytes, norm.data(), K.data(), T, KVD, D);
            kernels::mg_linear_cpu(L.attn_v.data, L.attn_v.gtype, L.attn_v.row_bytes, norm.data(), V.data(), T, KVD, D);
            kernels::mg_linear_cpu(L.attn_gate.data, L.attn_gate.gtype, L.attn_gate.row_bytes, norm.data(), gate.data(), T, QD, D);

            kernels::mg_qk_norm_rope_cpu(Q.data(), K.data(), w_qn.data(), w_kn.data(),
                                         T, H, HKV, HD, 0u, hp.rms_norm_eps,
                                         hp.layer_has_rope(il), hp.rope_theta);

            // Causal + Hybrid SWA/Global SDPA
            const bool is_swa = hp.is_local_swa_layer(il);
            std::fill(attn_out.begin(), attn_out.end(), 0.0f);
            for (uint32_t tq = 0u; tq < T; ++tq) {
                const uint32_t start = (is_swa && tq + 1u > hp.sliding_window) ? (tq + 1u - hp.sliding_window) : 0u;
                for (uint32_t h = 0u; h < H; ++h) {
                    const uint32_t kh = h / GQA;
                    const float* qp = Q.data() + (static_cast<size_t>(tq) * H + h) * HD;
                    std::vector<double> scores(tq - start + 1u);
                    double mx = -1e30;
                    for (uint32_t tk = start; tk <= tq; ++tk) {
                        const float* kp = K.data() + (static_cast<size_t>(tk) * HKV + kh) * HD;
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < HD; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                        const double sc = dot * static_cast<double>(kq_scale);
                        scores[tk - start] = sc;
                        if (sc > mx) mx = sc;
                    }
                    double sum_e = 0.0;
                    for (double& s : scores) { s = std::exp(s - mx); sum_e += s; }
                    float* op = attn_out.data() + (static_cast<size_t>(tq) * H + h) * HD;
                    for (uint32_t tk = start; tk <= tq; ++tk) {
                        const double w = scores[tk - start] / sum_e;
                        const float* vp = V.data() + (static_cast<size_t>(tk) * HKV + kh) * HD;
                        for (uint32_t d = 0u; d < HD; ++d) op[d] += static_cast<float>(w * static_cast<double>(vp[d]));
                    }
                }
            }

            kernels::mg_gated_attn_mul_cpu(attn_out.data(), gate.data(), static_cast<size_t>(T) * QD);
            kernels::mg_linear_cpu(L.attn_output.data, L.attn_output.gtype, L.attn_output.row_bytes, attn_out.data(), proj.data(), T, D, QD);

            const auto& hc = cvec_dev_.host_ctrl();
            const bool layer_cvec_on = (hc.mode != 0u && hc.rank > 0u &&
                                        il >= hc.first_layer && il <= hc.last_layer && il < cvec::kMaxLayers);
            const MgCvecMode cpu_mode = layer_cvec_on ? static_cast<MgCvecMode>(hc.mode) : MgCvecMode::Off;
            const auto cpu_target = static_cast<cvec::MgCvecApplyTarget>(hc.apply_target);
            std::array<const float*, cvec::kMaxRank> cpu_dirs{};
            std::array<float, cvec::kMaxRank> eff_attn{}, eff_ffn{}, eff_blk{};
            if (layer_cvec_on && cvec_host_.loaded) {
                const uint32_t use_r = (std::min)(hc.rank, cvec::kMaxRank);
                for (uint32_t r = 0u; r < use_r; ++r) {
                    if (cvec_host_.dirs[r].size() == static_cast<size_t>(hp.num_hidden_layers) * D) {
                        cpu_dirs[r] = cvec_host_.dirs[r].data() + static_cast<size_t>(il) * D;
                        eff_attn[r] = hc.s_attn[r][il] * hc.req_scales[r];
                        eff_ffn[r]  = hc.s_ffn[r][il]  * hc.req_scales[r];
                        eff_blk[r]  = hc.s_block[r][il] * hc.req_scales[r];
                    }
                }
            }
            const float cpu_sref = (il < cvec::kMaxLayers) ? hc.sigma_ref[il] : 0.0f;

            cvec::mg_post_rmsnorm_cvec_residual_add_cpu(
                proj.data(), w_pan.data(), x.data(), T, D, hp.post_norm_eps,
                cpu_mode, cpu_target, /*is_ffn=*/false, hc.rank, cpu_dirs, eff_attn, eff_blk, cpu_sref);

            kernels::mg_rmsnorm_cpu(x.data(), w_fn.data(), norm.data(), T, D, hp.rms_norm_eps);
            kernels::mg_linear_cpu(L.ffn_gate.data, L.ffn_gate.gtype, L.ffn_gate.row_bytes, norm.data(), fg.data(), T, FF, D);
            kernels::mg_linear_cpu(L.ffn_up.data, L.ffn_up.gtype, L.ffn_up.row_bytes, norm.data(), fu.data(), T, FF, D);
            kernels::mg_swiglu_cpu(fg.data(), fu.data(), fh.data(), static_cast<size_t>(T) * FF);
            kernels::mg_linear_cpu(L.ffn_down.data, L.ffn_down.gtype, L.ffn_down.row_bytes, fh.data(), proj.data(), T, D, FF);
            cvec::mg_post_rmsnorm_cvec_residual_add_cpu(
                proj.data(), w_pfn.data(), x.data(), T, D, hp.post_norm_eps,
                cpu_mode, cpu_target, /*is_ffn=*/true, hc.rank, cpu_dirs, eff_ffn, eff_blk, cpu_sref);
        }

        std::vector<float> w_on;
        MgGgufModel::extract_1d_f32(ref_m->output_norm(), w_on);
        std::vector<float> final_h(D);
        kernels::mg_rmsnorm_cpu(x.data() + static_cast<size_t>(T - 1u) * D, w_on.data(), final_h.data(), 1u, D, hp.rms_norm_eps);

        out_last_logits.resize(hp.vocab_size);
        const auto& oh = ref_m->output_head();
        kernels::mg_linear_cpu(oh.data, oh.gtype, oh.row_bytes, final_h.data(), out_last_logits.data(), 1u, hp.vocab_size, D);
        kernels::mg_logit_scale_softcap_cpu(out_last_logits.data(), hp.vocab_size, hp.logit_scale, hp.final_logit_softcapping);
        return true;
    }

private:
    struct GuardRequestScope {
        MgEngine& eng;
        explicit GuardRequestScope(MgEngine& e) : eng(e) {
            eng.engine_busy_.store(true, std::memory_order_release);
            if (eng.guard_) eng.guard_->mark_request_begin();
        }
        ~GuardRequestScope() {
            if (eng.guard_) eng.guard_->mark_request_end();
            eng.engine_busy_.store(false, std::memory_order_release);
        }
    };

    bool lookup_token_embd(int32_t tok, float* out_f32) const noexcept {
        const auto& hp = model_.config();
        if (tok < 0 || static_cast<uint32_t>(tok) >= hp.vocab_size) return false;
        const auto& te = model_.token_embd();
        return mg_dequantize_row_cpu(te.data + static_cast<size_t>(tok) * te.row_bytes, te.gtype, hp.hidden_size, out_f32);
    }

    bool upload_f32_vec(const std::vector<float>& v, float*& dst, std::string& err) {
        try {
            dst = sycl::malloc_device<float>(v.size(), *q_);
            if (!dst) { err = "device malloc failed for 1D norm"; return false; }
            q_->memcpy(dst, v.data(), v.size() * sizeof(float)).wait();
            weight_vram_bytes_ += v.size() * sizeof(float);
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    bool upload_matrix(const MgTensorView& tv, MgDeviceMatrix& dst, std::string& err) {
        try {
            dst.ptr = sycl::malloc_device<uint8_t>(tv.nbytes, *q_);
            if (!dst.ptr) { err = "device malloc failed for matrix " + tv.name; return false; }
            dst.gtype = tv.gtype;
            dst.K = static_cast<uint32_t>(tv.ne[0]);
            dst.N = static_cast<uint32_t>(tv.ne[1]);
            dst.nbytes = tv.nbytes;
            q_->memcpy(dst.ptr, tv.data, tv.nbytes);
            weight_vram_bytes_ += tv.nbytes;
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    bool upload_weights(std::string& err) {
        const auto& hp = model_.config();
        std::vector<float> tmp;
        if (!MgGgufModel::extract_1d_f32(model_.output_norm(), tmp) || !upload_f32_vec(tmp, d_output_norm_, err)) {
            return false;
        }
        if (!upload_matrix(model_.output_head(), d_output_head_, err)) return false;

        dev_layers_.resize(hp.num_hidden_layers);
        for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
            const auto& HL = model_.layers()[il];
            auto& DL = dev_layers_[il];

            auto up_norm = [&](const MgTensorView& tv, float*& dp) -> bool {
                return MgGgufModel::extract_1d_f32(tv, tmp) && upload_f32_vec(tmp, dp, err);
            };
            if (!up_norm(HL.attn_norm, DL.attn_norm)) return false;
            if (!up_norm(HL.post_attention_norm, DL.post_attention_norm)) return false;
            if (!up_norm(HL.ffn_norm, DL.ffn_norm)) return false;
            if (!up_norm(HL.post_ffw_norm, DL.post_ffw_norm)) return false;

            if (HL.attn_q_norm.valid()) {
                if (!up_norm(HL.attn_q_norm, DL.attn_q_norm)) return false;
            } else {
                tmp.assign(hp.head_dim, hp.qk_scale_factor);
                if (!upload_f32_vec(tmp, DL.attn_q_norm, err)) return false;
            }
            if (HL.attn_k_norm.valid()) {
                if (!up_norm(HL.attn_k_norm, DL.attn_k_norm)) return false;
            } else {
                tmp.assign(hp.head_dim, 1.0f);
                if (!upload_f32_vec(tmp, DL.attn_k_norm, err)) return false;
            }

            if (!upload_matrix(HL.attn_q, DL.wq, err)) return false;
            if (!upload_matrix(HL.attn_k, DL.wk, err)) return false;
            if (!upload_matrix(HL.attn_v, DL.wv, err)) return false;
            if (!upload_matrix(HL.attn_output, DL.wo, err)) return false;
            if (!upload_matrix(HL.attn_gate, DL.wgate, err)) return false;
            if (!upload_matrix(HL.ffn_gate, DL.ffn_gate, err)) return false;
            if (!upload_matrix(HL.ffn_up, DL.ffn_up, err)) return false;
            if (!upload_matrix(HL.ffn_down, DL.ffn_down, err)) return false;
        }
        q_->wait();
        // Phase MG-6C: On integrated UMA systems (e.g. Core Ultra 7 258V 32GB), unmap the full GGUF view
        // after device weight upload and remap only the 64KiB-aligned token_embd subrange (~9-11 GiB RAM saved).
        if (uma_mode_ && !cfg_.keep_host_weights_for_cpu_check) {
            std::string uma_err;
            if (!model_.release_device_uploaded_mmap_on_uma(uma_err)) {
                std::fprintf(stderr, "[architec-mg] WARN uma partial-mmap fallback (keeping full view): %s\n",
                             uma_err.c_str());
            }
        }
        return true;
    }

    bool model_needs_ggml_q81() const noexcept {
        auto uses = [](const MgDeviceMatrix& m) noexcept {
            return kernels::mg_gtype_uses_ggml_q81(m.gtype);
        };
        if (uses(d_output_head_)) return true;
        for (const auto& L : dev_layers_) {
            if (uses(L.wq) || uses(L.wk) || uses(L.wv) || uses(L.wo) ||
                uses(L.wgate) || uses(L.ffn_gate) || uses(L.ffn_up) || uses(L.ffn_down)) {
                return true;
            }
        }
        return false;
    }

    bool model_needs_bf16_scratch() const noexcept {
        const bool has_i8_xmx = q_ && kernels::detail_mg_q::mg_device_supports_int8_xmx_cached(q_->get_device());
        auto needs_deq = [&](const MgDeviceMatrix& m) noexcept {
            if (m.gtype == kMgGgmlBF16) return false;
            if (m.gtype == kMgGgmlQ4_K && (m.K % 256u) == 0u) return false;
            if (has_i8_xmx && kernels::mg_gtype_has_zero_scratch_xmx(m.gtype, m.K)) return false;
            return true;
        };
        for (const auto& L : dev_layers_) {
            if (needs_deq(L.wq) || needs_deq(L.wk) || needs_deq(L.wv) || needs_deq(L.wo) ||
                needs_deq(L.wgate) || needs_deq(L.ffn_gate) || needs_deq(L.ffn_up) || needs_deq(L.ffn_down)) {
                return true;
            }
        }
        return false;
    }

    bool model_needs_bf16_x_scratch() const noexcept {
        const bool has_i8_xmx = q_ && kernels::detail_mg_q::mg_device_supports_int8_xmx_cached(q_->get_device());
        auto needs_xbf = [&](const MgDeviceMatrix& m) noexcept {
            if (m.gtype == kMgGgmlQ4_K && (m.K % 256u) == 0u) return false;
            if (has_i8_xmx && kernels::mg_gtype_has_zero_scratch_xmx(m.gtype, m.K)) return false;
            return true;
        };
        for (const auto& L : dev_layers_) {
            if (needs_xbf(L.wq) || needs_xbf(L.wk) || needs_xbf(L.wv) || needs_xbf(L.wo) ||
                needs_xbf(L.wgate) || needs_xbf(L.ffn_gate) || needs_xbf(L.ffn_up) || needs_xbf(L.ffn_down)) {
                return true;
            }
        }
        return false;
    }

    bool allocate_workspace(std::string& err) {
        const auto& hp = model_.config();
        const uint32_t C = (std::max)(kMgDFlashMaxVerifyM, cfg_.prefill_chunk);
        const size_t D = hp.hidden_size;
        const size_t FF = hp.intermediate_size;
        const size_t QD = hp.q_dim();
        const size_t KVD = hp.kv_dim();

        try {
            // Phase MG-5 v9: Disjoint-lifetime workspace aliasing + In-Place SwiGLU allows prefill_chunk=1024
            // (halves 14.15 GB Q4_K weight passes & KV scans!) while keeping full-resident free VRAM > +250 MiB vs v1.15.1!
            const size_t pool_g_elems = static_cast<size_t>(C) * (std::max)(FF, 3u * QD);
            const size_t pool_u_elems = static_cast<size_t>(C) * (std::max)(FF, D);
            d_embd_     = sycl::malloc_device<float>(static_cast<size_t>(kMgDFlashMaxVerifyM) * D, *q_);
            d_x_        = sycl::malloc_device<float>(C * D, *q_);
            d_norm_     = sycl::malloc_device<float>(C * D, *q_);
            d_k_        = sycl::malloc_device<float>(C * KVD, *q_);
            d_v_        = sycl::malloc_device<float>(C * KVD, *q_);
            d_ffn_g_    = sycl::malloc_device<float>(pool_g_elems, *q_);
            d_ffn_u_    = sycl::malloc_device<float>(pool_u_elems, *q_);
            // Non-overlapping lifetime aliases (Attn [Q,Gate,AttnOut] & In-Place SwiGLU share d_ffn_g_; Proj shares d_ffn_u_)
            d_ffn_h_    = d_ffn_g_;
            d_q_        = d_ffn_g_;
            d_gate_     = d_ffn_g_ ? (d_ffn_g_ + static_cast<size_t>(C) * QD) : nullptr;
            d_attn_out_ = d_ffn_g_ ? (d_ffn_g_ + static_cast<size_t>(2u * C) * QD) : nullptr;
            d_proj_     = d_ffn_u_;
            d_logits_   = sycl::malloc_device<float>(hp.vocab_size, *q_);
            d_argmax_   = sycl::malloc_device<int32_t>(1u, *q_);
            d_pos_      = sycl::malloc_device<uint32_t>(1u, *q_);
            d_attn_split_m_ = sycl::malloc_device<float>(static_cast<size_t>(hp.num_attention_heads) * kAttnMaxSplits, *q_);
            d_attn_split_l_ = sycl::malloc_device<float>(static_cast<size_t>(hp.num_attention_heads) * kAttnMaxSplits, *q_);
            d_attn_split_o_ = sycl::malloc_device<float>(static_cast<size_t>(hp.num_attention_heads) * kAttnMaxSplits * hp.head_dim, *q_);
            const size_t max_k_dim = (std::max)(D, (std::max)(FF, QD));
            // Phase MG-5 v7/v9: SoA Q8_1 for Direct-2D-A GRF-128 XMX
            const bool has_i8_xmx = kernels::detail_mg_q::mg_device_supports_int8_xmx_cached(q_->get_device());
            max_q81_tokens_ = C;
            const size_t q81_blk_toks = has_i8_xmx ? 16u : static_cast<size_t>(C);
            d_x_q81_   = sycl::malloc_device<kernels::detail_mg_q::MgQ81Block>(q81_blk_toks * ((max_k_dim + 31u) / 32u), *q_);
            const bool need_ggml_q81 = model_needs_ggml_q81();
            if (need_ggml_q81) {
                d_x_ggml_q81_ = sycl::malloc_device<own::iq_ggml::block_q8_1>(q81_blk_toks * ((max_k_dim + 31u) / 32u), *q_);
            }
            d_x_q8_qs_ = sycl::malloc_device<int8_t>(static_cast<size_t>(C) * max_k_dim, *q_);
            d_x_q8_ds_ = sycl::malloc_device<sycl::half2>(static_cast<size_t>(C) * ((max_k_dim + 31u) / 32u), *q_);
            const bool need_bf16_x = model_needs_bf16_x_scratch();
            if (need_bf16_x) {
                d_x_bf16_ = sycl::malloc_device<uint16_t>(C * max_k_dim, *q_);
            }

            h_pin_embd_         = sycl::malloc_host<float>(D, *q_);
            h_pin_prefill_embd_ = sycl::malloc_host<float>(static_cast<size_t>(C) * D, *q_);
            h_pin_logits_       = sycl::malloc_host<float>(hp.vocab_size, *q_);
            h_pin_argmax_       = sycl::malloc_host<int32_t>(1u, *q_);
            h_pin_pos_          = sycl::malloc_host<uint32_t>(1u, *q_);

            if (!d_embd_ || !d_x_ || !d_norm_ || !d_q_ || !d_k_ || !d_v_ || !d_gate_ ||
                !d_attn_out_ || !d_proj_ || !d_ffn_g_ || !d_ffn_u_ || !d_ffn_h_ ||
                !d_logits_ || !d_argmax_ || !d_pos_ || !d_attn_split_m_ || !d_attn_split_l_ || !d_attn_split_o_ ||
                !d_x_q81_ || (need_ggml_q81 && !d_x_ggml_q81_) || !d_x_q8_qs_ || !d_x_q8_ds_ || (need_bf16_x && !d_x_bf16_) ||
                !h_pin_embd_ || !h_pin_prefill_embd_ || !h_pin_logits_ || !h_pin_argmax_ || !h_pin_pos_) {
                err = "workspace USM allocation failed";
                return false;
            }
            // Zero-initialize embedding & residual buffers so fixed M=8/M=16 Graph inactive tail rows stay finite
            q_->memset(d_embd_, 0, static_cast<size_t>(kMgDFlashMaxVerifyM) * D * sizeof(float));
            q_->memset(d_x_, 0, static_cast<size_t>(C) * D * sizeof(float));
            q_->wait();

            // Phase MG-5B: Zero-scratch Prefill -> skip 253.6 MiB d_bf16_scratch_ for pure Q4_K models (Unsloth UD-Q4_K_XL)!
            if (model_needs_bf16_scratch()) {
                const size_t max_trunk_elems = (std::max)(FF * D, (std::max)(QD * D, D * D));
                const size_t cap_elems = static_cast<size_t>(cfg_.max_bf16_scratch_bytes / sizeof(uint16_t));
                const size_t alloc_elems = (std::min)(max_trunk_elems, cap_elems);
                if (alloc_elems > 0u) {
                    d_bf16_scratch_ = sycl::malloc_device<uint16_t>(alloc_elems, *q_);
                    if (d_bf16_scratch_) bf16_scratch_elems_ = alloc_elems;
                }
            }
            return true;
        } catch (const std::exception& ex) {
            err = std::string("workspace allocation exception: ") + ex.what();
            return false;
        }
    }

    bool allocate_dflash_verify_workspace(std::string& err) {
        if (d_logits_m8_ != nullptr) return true;
        const auto& hp = model_.config();
        const size_t D = hp.hidden_size;
        const uint32_t n_taps = dflash_.is_loaded() ? dflash_.config().n_taps() : kMgDFlashNumTaps;
        const uint32_t C = (std::max)(kMgDFlashMaxVerifyM, cfg_.prefill_chunk);
        const uint32_t tap_cap = (std::min)(C, kMaxTapPrefillChunk);
        try {
            d_tap_m1_ = sycl::malloc_device<float>(static_cast<size_t>(n_taps) * D, *q_);
            d_tap_pending_ = sycl::malloc_device<float>(static_cast<size_t>(kMaxPendingTaps) * n_taps * D, *q_);
            d_tap_m8_ = sycl::malloc_device<float>(static_cast<size_t>(kMgDFlashMaxVerifyM) * n_taps * D, *q_);
            d_tap_pf_ = sycl::malloc_device<float>(static_cast<size_t>(tap_cap) * n_taps * D, *q_);
            d_active_m_ = sycl::malloc_device<uint32_t>(1u, *q_);
            d_logits_m8_ = sycl::malloc_device<float>(static_cast<size_t>(kMgDFlashMaxVerifyM) * hp.vocab_size, *q_);
            d_argmax_m8_ = sycl::malloc_device<int32_t>(kMgDFlashMaxVerifyM, *q_);
            d_attn_split_m8_m_ = sycl::malloc_device<float>(static_cast<size_t>(kMgDFlashMaxVerifyM) * hp.num_attention_heads * kAttnMaxSplits, *q_);
            d_attn_split_m8_l_ = sycl::malloc_device<float>(static_cast<size_t>(kMgDFlashMaxVerifyM) * hp.num_attention_heads * kAttnMaxSplits, *q_);
            d_attn_split_m8_o_ = sycl::malloc_device<float>(static_cast<size_t>(kMgDFlashMaxVerifyM) * hp.num_attention_heads * kAttnMaxSplits * hp.head_dim, *q_);

            h_pin_embd_m8_   = sycl::malloc_host<float>(static_cast<size_t>(kMgDFlashMaxVerifyM) * D, *q_);
            h_pin_logits_m8_ = sycl::malloc_host<float>(static_cast<size_t>(kMgDFlashMaxVerifyM) * hp.vocab_size, *q_);
            h_pin_argmax_m8_ = sycl::malloc_host<int32_t>(kMgDFlashMaxVerifyM, *q_);
            h_pin_active_m_  = sycl::malloc_host<uint32_t>(1u, *q_);

            if (!d_tap_m1_ || !d_tap_pending_ || !d_tap_m8_ || !d_tap_pf_ || !d_active_m_ || !d_logits_m8_ || !d_argmax_m8_ ||
                !d_attn_split_m8_m_ || !d_attn_split_m8_l_ || !d_attn_split_m8_o_ ||
                !h_pin_embd_m8_ || !h_pin_logits_m8_ || !h_pin_argmax_m8_ || !h_pin_active_m_) {
                err = "dflash M=8 verification workspace USM allocation failed";
                return false;
            }
            return true;
        } catch (const std::exception& ex) {
            err = std::string("dflash verify workspace exception: ") + ex.what();
            return false;
        }
    }

    bool flush_pending_dflash_taps(std::string& err) {
        if (!dflash_.is_loaded() || pending_tap_count_ == 0u || !d_tap_pending_) {
            pending_tap_count_ = 0u;
            return true;
        }
        const uint32_t n = pending_tap_count_;
        const uint32_t p0 = pending_tap_pos0_;
        pending_tap_count_ = 0u;
        return dflash_.inject_taps(d_tap_pending_, n, p0, err);
    }

    bool queue_dflash_tap_m1(uint32_t pos, std::string& err) {
        if (!dflash_.is_loaded() || !d_tap_m1_ || !d_tap_pending_) return true;
        if (pending_tap_count_ > 0u && (pending_tap_pos0_ + pending_tap_count_) != pos) {
            if (!flush_pending_dflash_taps(err)) return false;
        }
        if (pending_tap_count_ == 0u) pending_tap_pos0_ = pos;
        const size_t tap_elems = static_cast<size_t>(dflash_.config().n_taps()) * model_.config().hidden_size;
        q_->memcpy(d_tap_pending_ + static_cast<size_t>(pending_tap_count_) * tap_elems,
                   d_tap_m1_, tap_elems * sizeof(float));
        ++pending_tap_count_;
        if (pending_tap_count_ >= kMaxPendingTaps) {
            return flush_pending_dflash_taps(err);
        }
        return true;
    }

    void enqueue_layer(uint32_t il, uint32_t T, uint32_t pos0_imm, bool graph_mode,
                       const uint32_t* d_active_m = nullptr,
                       float* tap_dst = nullptr, uint32_t tap_start = 0u, uint32_t tap_n = 0u) {
        const auto& hp = model_.config();
        const auto& DL = dev_layers_[il];
        const auto& KVB = kv_.layer(il);
        const uint32_t D = hp.hidden_size;
        const uint32_t FF = hp.intermediate_size;
        const uint32_t QD = hp.q_dim();
        const uint32_t KVD = hp.kv_dim();
        const uint32_t* pos_ptr = graph_mode ? d_pos_ : nullptr;
        // Phase MG-5: On-the-fly VNNI INT8 XMX handles ALL Q4_K projections (T=2..16 Verify & T>=17 Prefill, 0 B BF16 scratch!).
        // d_bf16_scratch_ is only used for non-Q4_K custom GGUF models (0 B on standard UD-Q4_K_XL).
        uint16_t* scratch = (T >= 64u) ? d_bf16_scratch_ : nullptr;

        // 1. Pre-Attention RMSNorm (eps = 1e-5)
        kernels::launch_mg_rmsnorm(*q_, d_x_, DL.attn_norm, d_norm_, T, D, hp.rms_norm_eps);

        // 2. Q / K / V / Attention-Gate projections from pre-attn hidden state `d_norm_`
        const bool use_soa_q8 = (T >= 2u) && kernels::detail_mg_q::mg_device_supports_int8_xmx_cached(q_->get_device());
        const kernels::detail_mg_q::MgQ81Block* q81_norm = nullptr;
        const own::iq_ggml::block_q8_1* gq81_norm = nullptr;
        const int8_t* qs_norm = nullptr;
        const sycl::half2* ds_norm = nullptr;
        const uint16_t* bf16_norm = nullptr;
        const bool any_qkv_q4k = (DL.wq.gtype == kMgGgmlQ4_K || DL.wk.gtype == kMgGgmlQ4_K ||
                                  DL.wv.gtype == kMgGgmlQ4_K || DL.wgate.gtype == kMgGgmlQ4_K);
        const bool any_qkv_ggml_q81 = (kernels::mg_gtype_uses_ggml_q81(DL.wq.gtype) ||
                                       kernels::mg_gtype_uses_ggml_q81(DL.wk.gtype) ||
                                       kernels::mg_gtype_uses_ggml_q81(DL.wv.gtype) ||
                                       kernels::mg_gtype_uses_ggml_q81(DL.wgate.gtype));
        const bool any_qkv_xmx = (kernels::mg_gtype_has_zero_scratch_xmx(DL.wq.gtype, D) ||
                                  kernels::mg_gtype_has_zero_scratch_xmx(DL.wk.gtype, D) ||
                                  kernels::mg_gtype_has_zero_scratch_xmx(DL.wv.gtype, D) ||
                                  kernels::mg_gtype_has_zero_scratch_xmx(DL.wgate.gtype, D));
        const bool any_qkv_non_xmx = (!kernels::mg_gtype_has_zero_scratch_xmx(DL.wq.gtype, D) ||
                                      !kernels::mg_gtype_has_zero_scratch_xmx(DL.wk.gtype, D) ||
                                      !kernels::mg_gtype_has_zero_scratch_xmx(DL.wv.gtype, D) ||
                                      !kernels::mg_gtype_has_zero_scratch_xmx(DL.wgate.gtype, D));
        if (use_soa_q8) {
            if (T <= max_q81_tokens_ && (D % 32u) == 0u && any_qkv_xmx) {
                kernels::launch_mg_quantize_q81_soa(*q_, d_norm_, d_x_q8_qs_, d_x_q8_ds_, T, D, d_active_m);
                qs_norm = d_x_q8_qs_; ds_norm = d_x_q8_ds_;
            }
        } else {
            if (T <= max_q81_tokens_ && (D % 256u) == 0u && any_qkv_q4k) {
                kernels::launch_mg_quantize_q81_batch(*q_, d_norm_, d_x_q81_, T, D, d_active_m);
                q81_norm = d_x_q81_;
            }
            if (T <= max_q81_tokens_ && (D % 32u) == 0u && any_qkv_ggml_q81 && d_x_ggml_q81_ != nullptr) {
                kernels::launch_mg_quantize_ggml_q81(*q_, d_norm_, d_x_ggml_q81_, T, D, d_active_m);
                gq81_norm = d_x_ggml_q81_;
            }
        }
        if (T >= 64u && any_qkv_non_xmx && d_x_bf16_ != nullptr) {
            kernels::launch_mg_convert_x_bf16(*q_, d_norm_, d_x_bf16_, T, D);
            bf16_norm = d_x_bf16_;
        }
        if (T == 1u) {
            kernels::launch_mg_gemv_t1_pair(*q_, DL.wq.ptr, DL.wq.gtype, d_q_, DL.wgate.ptr, DL.wgate.gtype, d_gate_, d_norm_, QD, D, q81_norm, gq81_norm);
            kernels::launch_mg_gemv_t1_pair(*q_, DL.wk.ptr, DL.wk.gtype, d_k_, DL.wv.ptr, DL.wv.gtype, d_v_, d_norm_, KVD, D, q81_norm, gq81_norm);
        } else {
            kernels::launch_mg_gemm_multicol_pair(*q_, DL.wq.ptr, DL.wq.gtype, d_q_, DL.wgate.ptr, DL.wgate.gtype, d_gate_,
                                                  d_norm_, T, QD, D, q81_norm, d_active_m, scratch, bf16_scratch_elems_, bf16_norm, d_x_bf16_, qs_norm, ds_norm, gq81_norm);
            kernels::launch_mg_gemm_multicol_pair(*q_, DL.wk.ptr, DL.wk.gtype, d_k_, DL.wv.ptr, DL.wv.gtype, d_v_,
                                                  d_norm_, T, KVD, D, q81_norm, d_active_m, scratch, bf16_scratch_elems_, bf16_norm, d_x_bf16_, qs_norm, ds_norm, gq81_norm);
        }

        // 3. Fused Per-Head QK-Norm (3.87 / 1.0) + Local Normal RoPE / Global NoPE + Hybrid KV Write
        kernels::launch_mg_qk_norm_rope_kv_write(
            *q_, d_q_, d_k_, d_v_, DL.attn_q_norm, DL.attn_k_norm,
            KVB.d_k, KVB.d_v, pos_ptr, pos0_imm,
            T, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
            KVB.capacity_slots, KVB.is_swa, hp.layer_has_rope(il),
            hp.rms_norm_eps, hp.rope_theta, d_active_m, /*rope_neox=*/false);

        // 4. Hybrid SDPA (39 Local SWA ring / 13 Global Full, GQA 16:1 KV-shared)
        if (T == 1u) {
            const uint32_t n_splits = KVB.is_swa ? 32u : kAttnMaxSplits;
            kernels::launch_mg_decode_attn_t1(
                *q_, d_q_, KVB.d_k, KVB.d_v, d_attn_out_,
                pos_ptr, pos0_imm, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                KVB.window_size, KVB.capacity_slots, KVB.is_swa, hp.attn_kq_scale(),
                d_attn_split_m_, d_attn_split_l_, d_attn_split_o_, n_splits);
        } else if (T <= kMgDFlashMaxVerifyM && d_attn_split_m8_m_ != nullptr && (graph_mode || d_active_m != nullptr || dflash_.is_loaded())) {
            const uint32_t n_splits = KVB.is_swa ? 32u : kAttnMaxSplits;
            kernels::launch_mg_verify_attn_batch(
                *q_, d_q_, KVB.d_k, KVB.d_v, d_attn_out_,
                pos_ptr, d_active_m, pos0_imm, T, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                KVB.window_size, KVB.capacity_slots, KVB.is_swa, hp.attn_kq_scale(),
                d_attn_split_m8_m_, d_attn_split_m8_l_, d_attn_split_m8_o_, n_splits);
        } else {
            kernels::launch_mg_prefill_attn(
                *q_, d_q_, KVB.d_k, KVB.d_v, d_attn_out_,
                pos0_imm, T, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                KVB.window_size, KVB.capacity_slots, KVB.is_swa, hp.attn_kq_scale());
        }

        // 5. Gated Attention -> O-Proj -> Post-Attention Sandwich RMSNorm [+ Optional Branch-Write ProjectOrth] + Residual
        kernels::launch_mg_gated_attn_mul(*q_, d_attn_out_, d_gate_, static_cast<size_t>(T) * QD);
        const kernels::detail_mg_q::MgQ81Block* q81_ao = nullptr;
        const own::iq_ggml::block_q8_1* gq81_ao = nullptr;
        const int8_t* qs_ao = nullptr;
        const sycl::half2* ds_ao = nullptr;
        if (use_soa_q8) {
            if (T <= max_q81_tokens_ && (QD % 32u) == 0u && kernels::mg_gtype_has_zero_scratch_xmx(DL.wo.gtype, QD)) {
                kernels::launch_mg_quantize_q81_soa(*q_, d_attn_out_, d_x_q8_qs_, d_x_q8_ds_, T, QD, d_active_m);
                qs_ao = d_x_q8_qs_; ds_ao = d_x_q8_ds_;
            }
        } else {
            if (T <= max_q81_tokens_ && (QD % 256u) == 0u && DL.wo.gtype == kMgGgmlQ4_K) {
                kernels::launch_mg_quantize_q81_batch(*q_, d_attn_out_, d_x_q81_, T, QD, d_active_m);
                q81_ao = d_x_q81_;
            } else if (T <= max_q81_tokens_ && (QD % 32u) == 0u && kernels::mg_gtype_uses_ggml_q81(DL.wo.gtype) && d_x_ggml_q81_ != nullptr) {
                kernels::launch_mg_quantize_ggml_q81(*q_, d_attn_out_, d_x_ggml_q81_, T, QD, d_active_m);
                gq81_ao = d_x_ggml_q81_;
            }
        }
        kernels::launch_mg_linear(*q_, DL.wo.ptr, DL.wo.gtype, d_attn_out_, d_proj_, T, D, QD, scratch, bf16_scratch_elems_, false, q81_ao, nullptr, d_x_bf16_, d_active_m, qs_ao, ds_ao, gq81_ao);
        kernels::launch_mg_post_rmsnorm_cvec_residual_add(
            *q_, d_proj_, DL.post_attention_norm, d_x_, cvec_dev_.device_ctrl(), T, D, il, /*is_ffn=*/false, hp.post_norm_eps);

        // 6. Pre-FFN RMSNorm -> SwiGLU FFN -> Post-FFN Sandwich RMSNorm [+ Optional Dual-Mode CVec & Tap] + Residual
        kernels::launch_mg_rmsnorm(*q_, d_x_, DL.ffn_norm, d_norm_, T, D, hp.rms_norm_eps);
        const kernels::detail_mg_q::MgQ81Block* q81_fn = nullptr;
        const own::iq_ggml::block_q8_1* gq81_fn = nullptr;
        const int8_t* qs_fn = nullptr;
        const sycl::half2* ds_fn = nullptr;
        const uint16_t* bf16_fn = nullptr;
        const bool any_ffn_q4k = (DL.ffn_gate.gtype == kMgGgmlQ4_K || DL.ffn_up.gtype == kMgGgmlQ4_K);
        const bool any_ffn_ggml_q81 = (kernels::mg_gtype_uses_ggml_q81(DL.ffn_gate.gtype) ||
                                       kernels::mg_gtype_uses_ggml_q81(DL.ffn_up.gtype));
        const bool any_ffn_xmx = (kernels::mg_gtype_has_zero_scratch_xmx(DL.ffn_gate.gtype, D) ||
                                  kernels::mg_gtype_has_zero_scratch_xmx(DL.ffn_up.gtype, D));
        const bool any_ffn_non_xmx = (!kernels::mg_gtype_has_zero_scratch_xmx(DL.ffn_gate.gtype, D) ||
                                      !kernels::mg_gtype_has_zero_scratch_xmx(DL.ffn_up.gtype, D));
        if (use_soa_q8) {
            if (T <= max_q81_tokens_ && (D % 32u) == 0u && any_ffn_xmx) {
                kernels::launch_mg_quantize_q81_soa(*q_, d_norm_, d_x_q8_qs_, d_x_q8_ds_, T, D, d_active_m);
                qs_fn = d_x_q8_qs_; ds_fn = d_x_q8_ds_;
            }
        } else {
            if (T <= max_q81_tokens_ && (D % 256u) == 0u && any_ffn_q4k) {
                kernels::launch_mg_quantize_q81_batch(*q_, d_norm_, d_x_q81_, T, D, d_active_m);
                q81_fn = d_x_q81_;
            }
            if (T <= max_q81_tokens_ && (D % 32u) == 0u && any_ffn_ggml_q81 && d_x_ggml_q81_ != nullptr) {
                kernels::launch_mg_quantize_ggml_q81(*q_, d_norm_, d_x_ggml_q81_, T, D, d_active_m);
                gq81_fn = d_x_ggml_q81_;
            }
        }
        if (T >= 64u && any_ffn_non_xmx && d_x_bf16_ != nullptr) {
            kernels::launch_mg_convert_x_bf16(*q_, d_norm_, d_x_bf16_, T, D);
            bf16_fn = d_x_bf16_;
        }
        if (T == 1u) {
            kernels::launch_mg_gemv_t1_pair(*q_, DL.ffn_gate.ptr, DL.ffn_gate.gtype, d_ffn_g_, DL.ffn_up.ptr, DL.ffn_up.gtype, d_ffn_u_, d_norm_, FF, D, q81_fn, gq81_fn);
        } else {
            kernels::launch_mg_gemm_multicol_pair(*q_, DL.ffn_gate.ptr, DL.ffn_gate.gtype, d_ffn_g_, DL.ffn_up.ptr, DL.ffn_up.gtype, d_ffn_u_,
                                                  d_norm_, T, FF, D, q81_fn, d_active_m, scratch, bf16_scratch_elems_, bf16_fn, d_x_bf16_, qs_fn, ds_fn, gq81_fn);
        }
        kernels::launch_mg_swiglu(*q_, d_ffn_g_, d_ffn_u_, d_ffn_h_, static_cast<size_t>(T) * FF);
        const kernels::detail_mg_q::MgQ81Block* q81_fh = nullptr;
        const own::iq_ggml::block_q8_1* gq81_fh = nullptr;
        const int8_t* qs_fh = nullptr;
        const sycl::half2* ds_fh = nullptr;
        if (use_soa_q8) {
            if (T <= max_q81_tokens_ && (FF % 32u) == 0u && kernels::mg_gtype_has_zero_scratch_xmx(DL.ffn_down.gtype, FF)) {
                kernels::launch_mg_quantize_q81_soa(*q_, d_ffn_h_, d_x_q8_qs_, d_x_q8_ds_, T, FF, d_active_m);
                qs_fh = d_x_q8_qs_; ds_fh = d_x_q8_ds_;
            }
        } else {
            if (T <= max_q81_tokens_ && (FF % 256u) == 0u && DL.ffn_down.gtype == kMgGgmlQ4_K) {
                kernels::launch_mg_quantize_q81_batch(*q_, d_ffn_h_, d_x_q81_, T, FF, d_active_m);
                q81_fh = d_x_q81_;
            } else if (T <= max_q81_tokens_ && (FF % 32u) == 0u && kernels::mg_gtype_uses_ggml_q81(DL.ffn_down.gtype) && d_x_ggml_q81_ != nullptr) {
                kernels::launch_mg_quantize_ggml_q81(*q_, d_ffn_h_, d_x_ggml_q81_, T, FF, d_active_m);
                gq81_fh = d_x_ggml_q81_;
            }
        }
        kernels::launch_mg_linear(*q_, DL.ffn_down.ptr, DL.ffn_down.gtype, d_ffn_h_, d_proj_, T, D, FF, scratch, bf16_scratch_elems_, false, q81_fh, nullptr, d_x_bf16_, d_active_m, qs_fh, ds_fh, gq81_fh);
        kernels::launch_mg_post_rmsnorm_cvec_residual_add(
            *q_, d_proj_, DL.post_ffw_norm, d_x_, cvec_dev_.device_ctrl(), T, D, il, /*is_ffn=*/true, hp.post_norm_eps);

        // Phase MG-4 DFlash-2 5-layer residual tap capture (Post-FFW Sandwich RMSNorm + CVec output!)
        if (tap_dst != nullptr && tap_n > 0u && il < dflash_tap_slots_.size() && dflash_tap_slots_[il] >= 0) {
            const uint32_t slot = static_cast<uint32_t>(dflash_tap_slots_[il]);
            const uint32_t n_taps = dflash_.config().n_taps();
            kernels::launch_mg_collect_tap_slice(*q_, d_x_, tap_dst, tap_start, tap_n, slot, n_taps, D, d_active_m);
        } else {
            uint32_t tap_slot = 0u;
            if (cfg_.dflash_hook.is_tap_layer(il, tap_slot) && cfg_.dflash_hook.d_tap_ring != nullptr) {
                q_->memcpy(cfg_.dflash_hook.d_tap_ring + static_cast<size_t>(tap_slot) * D, d_x_,
                           static_cast<size_t>(D) * sizeof(float));
            }
        }
    }

    void enqueue_output_head_t1(const float* d_last_hidden) {
        const auto& hp = model_.config();
        const uint32_t D = hp.hidden_size;
        kernels::launch_mg_rmsnorm(*q_, d_last_hidden, d_output_norm_, d_norm_, 1u, D, hp.rms_norm_eps);
        const kernels::detail_mg_q::MgQ81Block* q81_oh = nullptr;
        const own::iq_ggml::block_q8_1* gq81_oh = nullptr;
        if ((D % 256u) == 0u && d_output_head_.gtype == kMgGgmlQ4_K) {
            kernels::launch_mg_quantize_q81(*q_, d_norm_, d_x_q81_, D);
            q81_oh = d_x_q81_;
        } else if ((D % 32u) == 0u && kernels::mg_gtype_uses_ggml_q81(d_output_head_.gtype) && d_x_ggml_q81_ != nullptr) {
            kernels::launch_mg_quantize_ggml_q81(*q_, d_norm_, d_x_ggml_q81_, 1u, D, nullptr);
            gq81_oh = d_x_ggml_q81_;
        }
        kernels::launch_mg_gemv_t1(*q_, d_output_head_.ptr, d_output_head_.gtype, d_norm_, d_logits_, hp.vocab_size, D, false, q81_oh, gq81_oh);
        kernels::launch_mg_logit_scale_softcap(*q_, d_logits_, hp.vocab_size, hp.logit_scale, hp.final_logit_softcapping);
        kernels::launch_mg_argmax_t1(*q_, d_logits_, d_argmax_, hp.vocab_size);
    }

    void enqueue_output_head_m8(const float* d_hidden, uint32_t T, const uint32_t* d_active_m) {
        const auto& hp = model_.config();
        const uint32_t D = hp.hidden_size;
        kernels::launch_mg_rmsnorm(*q_, d_hidden, d_output_norm_, d_norm_, T, D, hp.rms_norm_eps);
        const bool use_soa_q8 = (T >= 2u) && kernels::detail_mg_q::mg_device_supports_int8_xmx_cached(q_->get_device());
        const kernels::detail_mg_q::MgQ81Block* q81_oh = nullptr;
        const own::iq_ggml::block_q8_1* gq81_oh = nullptr;
        const int8_t* qs_oh = nullptr;
        const sycl::half2* ds_oh = nullptr;
        if (use_soa_q8) {
            if ((D % 32u) == 0u && kernels::mg_gtype_has_zero_scratch_xmx(d_output_head_.gtype, D)) {
                kernels::launch_mg_quantize_q81_soa(*q_, d_norm_, d_x_q8_qs_, d_x_q8_ds_, T, D, d_active_m);
                qs_oh = d_x_q8_qs_; ds_oh = d_x_q8_ds_;
            }
        } else {
            if ((D % 256u) == 0u && d_output_head_.gtype == kMgGgmlQ4_K) {
                kernels::launch_mg_quantize_q81_batch(*q_, d_norm_, d_x_q81_, T, D, d_active_m);
                q81_oh = d_x_q81_;
            } else if ((D % 32u) == 0u && kernels::mg_gtype_uses_ggml_q81(d_output_head_.gtype) && d_x_ggml_q81_ != nullptr) {
                kernels::launch_mg_quantize_ggml_q81(*q_, d_norm_, d_x_ggml_q81_, T, D, d_active_m);
                gq81_oh = d_x_ggml_q81_;
            }
        }
        if (T == 1u) {
            kernels::launch_mg_gemv_t1(*q_, d_output_head_.ptr, d_output_head_.gtype, d_norm_, d_logits_m8_, hp.vocab_size, D, false, q81_oh, gq81_oh);
        } else {
            kernels::launch_mg_linear(*q_, d_output_head_.ptr, d_output_head_.gtype, d_norm_, d_logits_m8_,
                                      T, hp.vocab_size, D, nullptr, 0u, false, q81_oh, nullptr, nullptr, d_active_m, qs_oh, ds_oh, gq81_oh);
        }
        kernels::launch_mg_logit_scale_softcap_batch(*q_, d_logits_m8_, d_active_m, T, hp.vocab_size, hp.logit_scale, hp.final_logit_softcapping);
        kernels::launch_mg_argmax_batch(*q_, d_logits_m8_, d_argmax_m8_, d_active_m, T, hp.vocab_size);
    }

    bool record_decode_graph() {
#if ARCHI_MG_HAS_SYCL_GRAPH
        namespace sx = sycl::ext::oneapi::experimental;
        const auto& hp = model_.config();
        const uint32_t D = hp.hidden_size;
        bool recording = false;
        try {
            q_->wait();
            sx::command_graph<sx::graph_state::modifiable> graph(q_->get_context(), q_->get_device());
            graph.begin_recording(*q_);
            recording = true;

            if (hp.use_embedding_rmsnorm) {
                kernels::launch_mg_rmsnorm(*q_, d_embd_, nullptr, d_x_, 1u, D, hp.rms_norm_eps);
            } else {
                q_->memcpy(d_x_, d_embd_, static_cast<size_t>(D) * sizeof(float));
            }
            for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                enqueue_layer(il, 1u, 0u, /*graph_mode=*/true, nullptr,
                              dflash_.is_loaded() ? d_tap_m1_ : nullptr, 0u, 1u);
            }
            enqueue_output_head_t1(d_x_);

            graph.end_recording(*q_);
            recording = false;
            decode_graph_.emplace(graph.finalize());
            ++graph_record_count_;
            return true;
        } catch (...) {
            if (recording) {
                try {
                    sx::command_graph<sx::graph_state::modifiable> dummy(q_->get_context(), q_->get_device());
                    dummy.end_recording(*q_);
                } catch (...) {}
            }
            decode_graph_.reset();
            return false;
        }
#else
        return false;
#endif
    }

#if ARCHI_MG_HAS_SYCL_GRAPH
    bool record_verify_graph(uint32_t kM,
                             std::optional<sycl::ext::oneapi::experimental::command_graph<
                                 sycl::ext::oneapi::experimental::graph_state::executable>>& dst_graph,
                             bool is_m16) {
        namespace sx = sycl::ext::oneapi::experimental;
        const auto& hp = model_.config();
        const uint32_t D = hp.hidden_size;
        bool recording = false;
        try {
            q_->wait();
            sx::command_graph<sx::graph_state::modifiable> graph(q_->get_context(), q_->get_device());
            graph.begin_recording(*q_);
            recording = true;

            if (hp.use_embedding_rmsnorm) {
                kernels::launch_mg_rmsnorm(*q_, d_embd_, nullptr, d_x_, kM, D, hp.rms_norm_eps);
            } else {
                q_->memcpy(d_x_, d_embd_, static_cast<size_t>(kM) * D * sizeof(float));
            }
            for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                enqueue_layer(il, kM, 0u, /*graph_mode=*/true, d_active_m_,
                              dflash_.is_loaded() ? d_tap_m8_ : nullptr, 0u, kM);
            }
            enqueue_output_head_m8(d_x_, kM, d_active_m_);

            graph.end_recording(*q_);
            recording = false;
            dst_graph.emplace(graph.finalize());
            if (is_m16) ++verify_m16_graph_record_count_;
            else ++verify_graph_record_count_;
            return true;
        } catch (...) {
            if (recording) {
                try {
                    sx::command_graph<sx::graph_state::modifiable> dummy(q_->get_context(), q_->get_device());
                    dummy.end_recording(*q_);
                } catch (...) {}
            }
            dst_graph.reset();
            return false;
        }
    }
#endif

    static bool guard_gpu_touch_cb(void* ctx) {
        auto* self = static_cast<MgEngine*>(ctx);
        if (!self || !self->q_ || !self->d_touch_buf_) return false;
        try {
            std::lock_guard<std::mutex> lk(self->touch_mu_);
            self->q_->memset(self->d_touch_buf_, 0, 64u).wait();
            return true;
        } catch (...) {
            return false;
        }
    }

    static uint64_t guard_progress_cb(void* ctx) {
        auto* self = static_cast<MgEngine*>(ctx);
        return self ? self->progress_beats_.load(std::memory_order_relaxed) : 0u;
    }

    static bool guard_busy_cb(void* ctx) {
        auto* self = static_cast<MgEngine*>(ctx);
        return self ? self->engine_busy_.load(std::memory_order_acquire) : false;
    }

    void arm_eviction_guard() {
        using namespace archi_own::eviction_guard_b70;
        const auto gcfg = EvictionGuardConfig::from_env(is_integrated_gpu_);
        if (!gcfg.enabled) return;
        try {
            d_touch_buf_ = sycl::malloc_device<uint8_t>(64u, *q_);
            if (!d_touch_buf_) return;
            GuardOsOps ops{};
            ops.gpu_touch = &MgEngine::guard_gpu_touch_cb;
            ops.progress_beats = &MgEngine::guard_progress_cb;
            ops.engine_busy = &MgEngine::guard_busy_cb;
            ops.ctx = this;
            guard_ = std::make_unique<EvictionGuard>(gcfg, ops);
            guard_->arm(true);
        } catch (...) {
            guard_.reset();
        }
    }

    void disarm_eviction_guard() noexcept {
        if (guard_) {
            guard_->disarm_and_stop();
            guard_.reset();
        }
    }

    MgEngineConfig cfg_{};
    MgGgufModel model_;
    std::unique_ptr<sycl::queue> q_;
    std::string device_name_;
    bool is_integrated_gpu_ = false;
    bool uma_mode_ = false;
    bool loaded_ = false;
    bool graph_usable_ = true;
    bool last_decode_used_graph_ = false;

    MgHybridKvCache kv_;
    std::vector<MgDeviceLayer> dev_layers_;
    float* d_output_norm_ = nullptr;
    MgDeviceMatrix d_output_head_{};
    uint64_t weight_vram_bytes_ = 0u;

    // Workspace device USM
    float* d_embd_ = nullptr;
    float* d_x_ = nullptr;
    float* d_norm_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_attn_out_ = nullptr;
    float* d_proj_ = nullptr;
    float* d_ffn_g_ = nullptr;
    float* d_ffn_u_ = nullptr;
    float* d_ffn_h_ = nullptr;
    static constexpr uint32_t kAttnMaxSplits = 64u;
    uint32_t max_q81_tokens_ = 0u;
    float* d_logits_ = nullptr;
    int32_t* d_argmax_ = nullptr;
    uint32_t* d_pos_ = nullptr;
    float* d_attn_split_m_ = nullptr;
    float* d_attn_split_l_ = nullptr;
    float* d_attn_split_o_ = nullptr;
    kernels::detail_mg_q::MgQ81Block* d_x_q81_ = nullptr;
    own::iq_ggml::block_q8_1* d_x_ggml_q81_ = nullptr;
    int8_t* d_x_q8_qs_ = nullptr;
    sycl::half2* d_x_q8_ds_ = nullptr;
    uint16_t* d_x_bf16_ = nullptr;
    uint16_t* d_bf16_scratch_ = nullptr;
    size_t bf16_scratch_elems_ = 0u;

    // Pinned host USM
    float* h_pin_embd_ = nullptr;
    float* h_pin_prefill_embd_ = nullptr;
    float* h_pin_logits_ = nullptr;
    int32_t* h_pin_argmax_ = nullptr;
    uint32_t* h_pin_pos_ = nullptr;

    // Phase MG-4 DFlash-2 & fixed M=8 Verification Graph workspace (allocated lazily when DFlash-2 / M=8 is used)
    static constexpr uint32_t kMaxPendingTaps = 64u;
    static constexpr uint32_t kMaxTapPrefillChunk = 512u;
    MgDFlashDrafter dflash_{};
    std::vector<int32_t> dflash_tap_slots_;
    float* d_tap_m1_ = nullptr;
    float* d_tap_pending_ = nullptr;
    uint32_t pending_tap_pos0_ = 0u;
    uint32_t pending_tap_count_ = 0u;
    float* d_tap_m8_ = nullptr;
    float* d_tap_pf_ = nullptr;
    uint32_t* d_active_m_ = nullptr;
    float* d_logits_m8_ = nullptr;
    int32_t* d_argmax_m8_ = nullptr;
    float* d_attn_split_m8_m_ = nullptr;
    float* d_attn_split_m8_l_ = nullptr;
    float* d_attn_split_m8_o_ = nullptr;
    float* h_pin_embd_m8_ = nullptr;
    float* h_pin_logits_m8_ = nullptr;
    int32_t* h_pin_argmax_m8_ = nullptr;
    uint32_t* h_pin_active_m_ = nullptr;
    uint32_t verify_graph_record_count_ = 0u;
    uint32_t verify_m16_graph_record_count_ = 0u;
    bool verify_graph_usable_ = true;
    bool last_verify_used_graph_ = false;

    // Phase MG-2 Dual-Mode CVec & Tap state (Zero-Regraph constant d_ctrl_ binding)
    cvec::MgCvecHostData cvec_host_{};
    kernels::MgCvecDeviceState cvec_dev_{};
    float* d_tap_buf_ = nullptr;
    uint32_t graph_record_count_ = 0u;

    // Phase MG-3 ViT-G/14 BF16 Vision encoder (in-memory, zero %TEMP%\vis-* files)
    vision::MgVisionEncoder vision_{};

    // AD-492 B70 Eviction Guard state
    uint8_t* d_touch_buf_ = nullptr;
    std::mutex touch_mu_;
    std::atomic<uint64_t> progress_beats_{0u};
    std::atomic<bool> engine_busy_{false};
    std::unique_ptr<archi_own::eviction_guard_b70::EvictionGuard> guard_;

#if ARCHI_MG_HAS_SYCL_GRAPH
    std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> decode_graph_;
    std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> verify_m8_graph_;
    std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> verify_m16_graph_;
#endif
};

} // namespace archi_mg
