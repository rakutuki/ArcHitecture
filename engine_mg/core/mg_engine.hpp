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
#include "../kernels/mg_quant_kernels.hpp"
#include "../kernels/mg_attn_ops.hpp"
#include "../kernels/mg_cvec_kernels.hpp"
#include "../vision/mg_vision_encoder.hpp"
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
    uint32_t prefill_chunk = 512u;
    bool use_graph = true;
    bool enable_eviction_guard = true;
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
#if ARCHI_MG_HAS_SYCL_GRAPH
        decode_graph_.reset();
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
            cvec_dev_.release(*q_);
            cvec_host_ = cvec::MgCvecHostData{};
            graph_record_count_ = 0u;
            sfree(d_embd_);
            sfree(d_x_);
            sfree(d_norm_);
            sfree(d_q_);
            sfree(d_k_);
            sfree(d_v_);
            sfree(d_gate_);
            sfree(d_attn_out_);
            sfree(d_proj_);
            sfree(d_ffn_g_);
            sfree(d_ffn_u_);
            sfree(d_ffn_h_);
            sfree(d_logits_);
            sfree(d_argmax_);
            sfree(d_pos_);
            sfree(d_attn_split_m_);
            sfree(d_attn_split_l_);
            sfree(d_attn_split_o_);
            sfree(d_x_q81_);
            sfree(d_x_bf16_);
            sfree(d_bf16_scratch_);
            sfree(h_pin_embd_);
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
        loaded_ = false;
    }

    void reset_kv() noexcept { kv_.reset(); }
    bool truncate_kv(uint32_t new_past) noexcept { return kv_.truncate_to(new_past); }

    bool is_loaded() const noexcept { return loaded_; }
    const MgModelConfig& config() const noexcept { return model_.config(); }
    const MgHybridKvCache& kv() const noexcept { return kv_; }
    const std::string& device_name() const noexcept { return device_name_; }
    bool is_integrated_gpu() const noexcept { return is_integrated_gpu_; }
    uint64_t weight_vram_bytes() const noexcept { return weight_vram_bytes_; }
    bool eviction_guard_armed() const noexcept { return guard_ != nullptr; }
    bool is_vision_loaded() const noexcept { return vision_.is_loaded(); }
    bool vision_is_resident() const noexcept { return vision_.is_resident(); }
    uint64_t vision_vram_bytes() const noexcept { return vision_.vram_bytes(); }
    const vision::MgVisionConfig& vision_config() const noexcept { return vision_.config(); }

    /// Load Muse Glimmer 1.5 BF16 mmproj ViT-G/14 encoder onto the shared in-order SYCL queue.
    bool load_mmproj(const std::string& mmproj_path, std::string& err, bool force_streaming = false) {
        if (!loaded_ || !q_) { err = "engine not loaded"; return false; }
        GuardRequestScope scope(*this);
        return vision_.load(*q_, mmproj_path, err, force_streaming);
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
        const uint32_t D = hp.hidden_size;
        const uint32_t safe_chunk = (std::max)(1u, cfg_.prefill_chunk);
        uint32_t done = 0u;

        while (done < total_t) {
            const uint32_t chunk = (std::min)(safe_chunk, total_t - done);
            const uint32_t pos0 = kv_.n_past();
            const bool is_last_chunk = (done + chunk == total_t);

            q_->memcpy(d_embd_, host_emb + static_cast<size_t>(done) * D,
                       static_cast<size_t>(chunk) * D * sizeof(float));

            if (hp.use_embedding_rmsnorm) {
                kernels::launch_mg_rmsnorm(*q_, d_embd_, nullptr, d_x_, chunk, D, hp.rms_norm_eps);
            } else {
                q_->memcpy(d_x_, d_embd_, static_cast<size_t>(chunk) * D * sizeof(float));
            }

            for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                enqueue_layer(il, chunk, pos0, /*graph_t1=*/false);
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
        const uint32_t D = hp.hidden_size;
        const uint32_t total_t = static_cast<uint32_t>(tokens.size());
        const uint32_t safe_chunk = (std::max)(1u, cfg_.prefill_chunk);
        uint32_t done = 0u;

        while (done < total_t) {
            const uint32_t chunk = (std::min)(safe_chunk, total_t - done);
            const uint32_t pos0 = kv_.n_past();
            const bool is_last_chunk = (done + chunk == total_t);

            // 1. Dequantize chunk token embeddings on host and upload to device
            std::vector<float> h_emb(static_cast<size_t>(chunk) * D);
            for (uint32_t t = 0u; t < chunk; ++t) {
                if (!lookup_token_embd(tokens[done + t], h_emb.data() + static_cast<size_t>(t) * D)) {
                    err = "token_id out of vocab range during prefill";
                    return false;
                }
            }
            q_->memcpy(d_embd_, h_emb.data(), static_cast<size_t>(chunk) * D * sizeof(float));

            // 2. Weightless embedding RMSNorm (eps = 1e-5)
            if (hp.use_embedding_rmsnorm) {
                kernels::launch_mg_rmsnorm(*q_, d_embd_, nullptr, d_x_, chunk, D, hp.rms_norm_eps);
            } else {
                q_->memcpy(d_x_, d_embd_, static_cast<size_t>(chunk) * D * sizeof(float));
            }

            // 3. 52 transformer layers (Prefill: XMX DPAS GEMM for T >= 8)
            for (uint32_t il = 0u; il < hp.num_hidden_layers; ++il) {
                enqueue_layer(il, chunk, pos0, /*graph_t1=*/false);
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
                enqueue_layer(il, 1u, pos, /*graph_t1=*/false);
            }
            enqueue_output_head_t1(d_x_);
            q_->memcpy(h_pin_logits_, d_logits_, static_cast<size_t>(hp.vocab_size) * sizeof(float)).wait();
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
                enqueue_layer(il, 1u, pos, /*graph_t1=*/false);
            }
            enqueue_output_head_t1(d_x_);
            q_->memcpy(h_pin_argmax_, d_argmax_, sizeof(int32_t)).wait();
        }

        last_decode_used_graph_ = ran_graph;
        kv_.advance(1u);
        out_next_tok = *h_pin_argmax_;
        progress_beats_.fetch_add(1u, std::memory_order_relaxed);
        if (guard_) guard_->mark_gpu_activity();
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

        s += "\n=== Prefill T=512 Single-Op Breakdown ===\n";
        const uint32_t Tp = (std::min)(512u, cfg_.prefill_chunk);
        double p_deq_fg = bench_ms(5, [&] { kernels::launch_mg_dequant_to_bf16(*q_, DL0.ffn_gate.ptr, DL0.ffn_gate.gtype, d_bf16_scratch_, FF, D); });
        double p_xconv  = bench_ms(5, [&] { kernels::launch_mg_convert_x_bf16(*q_, d_norm_, d_x_bf16_, Tp, D); });
        double p_xmx_fg = bench_ms(5, [&] { kernels::launch_mg_bf16_gemm(*q_, d_bf16_scratch_, d_norm_, d_ffn_g_, Tp, FF, D, false, d_x_bf16_, d_x_bf16_); });
        double p_attn_swa = bench_ms(3, [&] {
            kernels::launch_mg_prefill_attn(*q_, d_q_, KV0.d_k, KV0.d_v, d_attn_out_, 2048u, Tp,
                                            hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                                            KV0.window_size, KV0.capacity_slots, true, hp.attn_kq_scale());
        });
        double p_attn_16k = bench_ms(3, [&] {
            kernels::launch_mg_prefill_attn(*q_, d_q_, KV3.d_k, KV3.d_v, d_attn_out_, (std::min)(16000u, kv_.max_ctx() - Tp), Tp,
                                            hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                                            KV3.window_size, KV3.capacity_slots, false, hp.attn_kq_scale());
        });
        emit("dequant_q4k_bf16(19968x6656)", p_deq_fg, static_cast<double>(DL0.ffn_gate.nbytes) + static_cast<double>(FF) * D * 2.0);
        emit("convert_x_bf16(512x6656)", p_xconv, static_cast<double>(Tp) * D * 6.0);
        emit("xmx_gemm(512x19968x6656)", p_xmx_fg, static_cast<double>(FF) * D * 2.0);
        emit("prefill_attn SWA(T=512@2K)", p_attn_swa, 0.0);
        emit("prefill_attn Global(T=512@16K)", p_attn_16k, 0.0);
        const double tflops = (2.0 * Tp * FF * D) / (p_xmx_fg * 1e9);
        std::snprintf(buf, sizeof(buf), "  >> XMX GEMM achieved: %.2f TFLOPS (xmx_supported=%s)\n",
                      tflops, kernels::detail_mg_q::mg_device_supports_bf16_xmx_cached(q_->get_device()) ? "YES" : "NO");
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
        const auto& hp = model_.config();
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
            const auto& L = model_.layers()[il];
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
        MgGgufModel::extract_1d_f32(model_.output_norm(), w_on);
        std::vector<float> final_h(D);
        kernels::mg_rmsnorm_cpu(x.data() + static_cast<size_t>(T - 1u) * D, w_on.data(), final_h.data(), 1u, D, hp.rms_norm_eps);

        out_last_logits.resize(hp.vocab_size);
        const auto& oh = model_.output_head();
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
        return true;
    }

    bool allocate_workspace(std::string& err) {
        const auto& hp = model_.config();
        const uint32_t C = (std::max)(1u, cfg_.prefill_chunk);
        const size_t D = hp.hidden_size;
        const size_t FF = hp.intermediate_size;
        const size_t QD = hp.q_dim();
        const size_t KVD = hp.kv_dim();

        try {
            d_embd_     = sycl::malloc_device<float>(C * D, *q_);
            d_x_        = sycl::malloc_device<float>(C * D, *q_);
            d_norm_     = sycl::malloc_device<float>(C * D, *q_);
            d_q_        = sycl::malloc_device<float>(C * QD, *q_);
            d_k_        = sycl::malloc_device<float>(C * KVD, *q_);
            d_v_        = sycl::malloc_device<float>(C * KVD, *q_);
            d_gate_     = sycl::malloc_device<float>(C * QD, *q_);
            d_attn_out_ = sycl::malloc_device<float>(C * QD, *q_);
            d_proj_     = sycl::malloc_device<float>(C * D, *q_);
            d_ffn_g_    = sycl::malloc_device<float>(C * FF, *q_);
            d_ffn_u_    = sycl::malloc_device<float>(C * FF, *q_);
            d_ffn_h_    = sycl::malloc_device<float>(C * FF, *q_);
            d_logits_   = sycl::malloc_device<float>(hp.vocab_size, *q_);
            d_argmax_   = sycl::malloc_device<int32_t>(1u, *q_);
            d_pos_      = sycl::malloc_device<uint32_t>(1u, *q_);
            d_attn_split_m_ = sycl::malloc_device<float>(static_cast<size_t>(hp.num_attention_heads) * kAttnMaxSplits, *q_);
            d_attn_split_l_ = sycl::malloc_device<float>(static_cast<size_t>(hp.num_attention_heads) * kAttnMaxSplits, *q_);
            d_attn_split_o_ = sycl::malloc_device<float>(static_cast<size_t>(hp.num_attention_heads) * kAttnMaxSplits * hp.head_dim, *q_);
            const size_t max_k_dim = (std::max)(D, (std::max)(FF, QD));
            d_x_q81_ = sycl::malloc_device<kernels::detail_mg_q::MgQ81Block>((max_k_dim + 31u) / 32u, *q_);
            d_x_bf16_ = sycl::malloc_device<uint16_t>(C * max_k_dim, *q_);

            h_pin_embd_   = sycl::malloc_host<float>(D, *q_);
            h_pin_logits_ = sycl::malloc_host<float>(hp.vocab_size, *q_);
            h_pin_argmax_ = sycl::malloc_host<int32_t>(1u, *q_);
            h_pin_pos_    = sycl::malloc_host<uint32_t>(1u, *q_);

            if (!d_embd_ || !d_x_ || !d_norm_ || !d_q_ || !d_k_ || !d_v_ || !d_gate_ ||
                !d_attn_out_ || !d_proj_ || !d_ffn_g_ || !d_ffn_u_ || !d_ffn_h_ ||
                !d_logits_ || !d_argmax_ || !d_pos_ || !d_attn_split_m_ || !d_attn_split_l_ || !d_attn_split_o_ ||
                !d_x_q81_ || !d_x_bf16_ ||
                !h_pin_embd_ || !h_pin_logits_ || !h_pin_argmax_ || !h_pin_pos_) {
                err = "workspace USM allocation failed";
                return false;
            }

            // BF16 dequant scratch for Xe2 XMX Prefill (covers largest trunk projection [FF, D])
            const size_t max_trunk_elems = (std::max)(FF * D, (std::max)(QD * D, D * D));
            const size_t cap_elems = static_cast<size_t>(cfg_.max_bf16_scratch_bytes / sizeof(uint16_t));
            const size_t alloc_elems = (std::min)(max_trunk_elems, cap_elems);
            if (alloc_elems > 0u) {
                d_bf16_scratch_ = sycl::malloc_device<uint16_t>(alloc_elems, *q_);
                if (d_bf16_scratch_) bf16_scratch_elems_ = alloc_elems;
            }
            return true;
        } catch (const std::exception& ex) {
            err = std::string("workspace allocation exception: ") + ex.what();
            return false;
        }
    }

    void enqueue_layer(uint32_t il, uint32_t T, uint32_t pos0_imm, bool graph_t1) {
        const auto& hp = model_.config();
        const auto& DL = dev_layers_[il];
        const auto& KVB = kv_.layer(il);
        const uint32_t D = hp.hidden_size;
        const uint32_t FF = hp.intermediate_size;
        const uint32_t QD = hp.q_dim();
        const uint32_t KVD = hp.kv_dim();
        const uint32_t* pos_ptr = graph_t1 ? d_pos_ : nullptr;
        uint16_t* scratch = (T >= 8u) ? d_bf16_scratch_ : nullptr;

        // 1. Pre-Attention RMSNorm (eps = 1e-5)
        kernels::launch_mg_rmsnorm(*q_, d_x_, DL.attn_norm, d_norm_, T, D, hp.rms_norm_eps);

        // 2. Q / K / V / Attention-Gate projections from pre-attn hidden state `d_norm_`
        //    Share 1x Q8_1 quantization (Decode dp4a) or 1x BF16 activation conversion (Prefill XMX) across all 4 projections!
        const kernels::detail_mg_q::MgQ81Block* q81_norm = nullptr;
        const uint16_t* bf16_norm = nullptr;
        if (T == 1u && (D % 256u) == 0u &&
            (DL.wq.gtype == kMgGgmlQ4_K || DL.wk.gtype == kMgGgmlQ4_K ||
             DL.wv.gtype == kMgGgmlQ4_K || DL.wgate.gtype == kMgGgmlQ4_K)) {
            kernels::launch_mg_quantize_q81(*q_, d_norm_, d_x_q81_, D);
            q81_norm = d_x_q81_;
        } else if (T >= 8u) {
            kernels::launch_mg_convert_x_bf16(*q_, d_norm_, d_x_bf16_, T, D);
            bf16_norm = d_x_bf16_;
        }
        if (T == 1u) {
            kernels::launch_mg_gemv_t1_pair(*q_, DL.wq.ptr, DL.wq.gtype, d_q_, DL.wgate.ptr, DL.wgate.gtype, d_gate_, d_norm_, QD, D, q81_norm);
            kernels::launch_mg_gemv_t1_pair(*q_, DL.wk.ptr, DL.wk.gtype, d_k_, DL.wv.ptr, DL.wv.gtype, d_v_, d_norm_, KVD, D, q81_norm);
        } else {
            kernels::launch_mg_linear(*q_, DL.wq.ptr, DL.wq.gtype, d_norm_, d_q_, T, QD, D, scratch, bf16_scratch_elems_, false, q81_norm, bf16_norm, d_x_bf16_);
            kernels::launch_mg_linear(*q_, DL.wk.ptr, DL.wk.gtype, d_norm_, d_k_, T, KVD, D, scratch, bf16_scratch_elems_, false, q81_norm, bf16_norm, d_x_bf16_);
            kernels::launch_mg_linear(*q_, DL.wv.ptr, DL.wv.gtype, d_norm_, d_v_, T, KVD, D, scratch, bf16_scratch_elems_, false, q81_norm, bf16_norm, d_x_bf16_);
            kernels::launch_mg_linear(*q_, DL.wgate.ptr, DL.wgate.gtype, d_norm_, d_gate_, T, QD, D, scratch, bf16_scratch_elems_, false, q81_norm, bf16_norm, d_x_bf16_);
        }

        // 3. Fused Per-Head QK-Norm (3.87 / 1.0) + Local Normal RoPE / Global NoPE + Hybrid KV Write
        kernels::launch_mg_qk_norm_rope_kv_write(
            *q_, d_q_, d_k_, d_v_, DL.attn_q_norm, DL.attn_k_norm,
            KVB.d_k, KVB.d_v, pos_ptr, pos0_imm,
            T, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
            KVB.capacity_slots, KVB.is_swa, hp.layer_has_rope(il),
            hp.rms_norm_eps, hp.rope_theta);

        // 4. Hybrid SDPA (39 Local SWA ring / 13 Global Full, GQA 16:1 KV-shared)
        if (T == 1u) {
            const uint32_t n_splits = KVB.is_swa ? 32u : kAttnMaxSplits;
            kernels::launch_mg_decode_attn_t1(
                *q_, d_q_, KVB.d_k, KVB.d_v, d_attn_out_,
                pos_ptr, pos0_imm, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                KVB.window_size, KVB.capacity_slots, KVB.is_swa, hp.attn_kq_scale(),
                d_attn_split_m_, d_attn_split_l_, d_attn_split_o_, n_splits);
        } else {
            kernels::launch_mg_prefill_attn(
                *q_, d_q_, KVB.d_k, KVB.d_v, d_attn_out_,
                pos0_imm, T, hp.num_attention_heads, hp.num_key_value_heads, hp.head_dim,
                KVB.window_size, KVB.capacity_slots, KVB.is_swa, hp.attn_kq_scale());
        }

        // 5. Gated Attention (`attn_out * sigmoid(gate)`) -> O-Proj -> Post-Attention Sandwich RMSNorm (eps=1e-8) [+ Optional Branch-Write ProjectOrth] + Residual
        kernels::launch_mg_gated_attn_mul(*q_, d_attn_out_, d_gate_, static_cast<size_t>(T) * QD);
        const kernels::detail_mg_q::MgQ81Block* q81_ao = nullptr;
        if (T == 1u && (QD % 256u) == 0u && DL.wo.gtype == kMgGgmlQ4_K) {
            kernels::launch_mg_quantize_q81(*q_, d_attn_out_, d_x_q81_, QD);
            q81_ao = d_x_q81_;
        }
        kernels::launch_mg_linear(*q_, DL.wo.ptr, DL.wo.gtype, d_attn_out_, d_proj_, T, D, QD, scratch, bf16_scratch_elems_, false, q81_ao, nullptr, d_x_bf16_);
        kernels::launch_mg_post_rmsnorm_cvec_residual_add(
            *q_, d_proj_, DL.post_attention_norm, d_x_, cvec_dev_.device_ctrl(), T, D, il, /*is_ffn=*/false, hp.post_norm_eps);

        // 6. Pre-FFN RMSNorm (eps = 1e-5) -> SwiGLU FFN -> Post-FFN Sandwich RMSNorm (eps = 1e-8) [+ Optional Dual-Mode CVec & Tap] + Residual
        kernels::launch_mg_rmsnorm(*q_, d_x_, DL.ffn_norm, d_norm_, T, D, hp.rms_norm_eps);
        const kernels::detail_mg_q::MgQ81Block* q81_fn = nullptr;
        const uint16_t* bf16_fn = nullptr;
        if (T == 1u && (D % 256u) == 0u && (DL.ffn_gate.gtype == kMgGgmlQ4_K || DL.ffn_up.gtype == kMgGgmlQ4_K)) {
            kernels::launch_mg_quantize_q81(*q_, d_norm_, d_x_q81_, D);
            q81_fn = d_x_q81_;
        } else if (T >= 8u) {
            kernels::launch_mg_convert_x_bf16(*q_, d_norm_, d_x_bf16_, T, D);
            bf16_fn = d_x_bf16_;
        }
        if (T == 1u) {
            kernels::launch_mg_gemv_t1_pair(*q_, DL.ffn_gate.ptr, DL.ffn_gate.gtype, d_ffn_g_, DL.ffn_up.ptr, DL.ffn_up.gtype, d_ffn_u_, d_norm_, FF, D, q81_fn);
        } else {
            kernels::launch_mg_linear(*q_, DL.ffn_gate.ptr, DL.ffn_gate.gtype, d_norm_, d_ffn_g_, T, FF, D, scratch, bf16_scratch_elems_, false, q81_fn, bf16_fn, d_x_bf16_);
            kernels::launch_mg_linear(*q_, DL.ffn_up.ptr, DL.ffn_up.gtype, d_norm_, d_ffn_u_, T, FF, D, scratch, bf16_scratch_elems_, false, q81_fn, bf16_fn, d_x_bf16_);
        }
        kernels::launch_mg_swiglu(*q_, d_ffn_g_, d_ffn_u_, d_ffn_h_, static_cast<size_t>(T) * FF);
        const kernels::detail_mg_q::MgQ81Block* q81_fh = nullptr;
        if (T == 1u && (FF % 256u) == 0u && DL.ffn_down.gtype == kMgGgmlQ4_K) {
            kernels::launch_mg_quantize_q81(*q_, d_ffn_h_, d_x_q81_, FF);
            q81_fh = d_x_q81_;
        }
        kernels::launch_mg_linear(*q_, DL.ffn_down.ptr, DL.ffn_down.gtype, d_ffn_h_, d_proj_, T, D, FF, scratch, bf16_scratch_elems_, false, q81_fh, nullptr, d_x_bf16_);
        kernels::launch_mg_post_rmsnorm_cvec_residual_add(
            *q_, d_proj_, DL.post_ffw_norm, d_x_, cvec_dev_.device_ctrl(), T, D, il, /*is_ffn=*/true, hp.post_norm_eps);

        // Reserved Phase MG-4 DFlash-2 5-layer tap hook (disabled by default -> zero overhead)
        uint32_t tap_slot = 0u;
        if (cfg_.dflash_hook.is_tap_layer(il, tap_slot) && cfg_.dflash_hook.d_tap_ring != nullptr) {
            q_->memcpy(cfg_.dflash_hook.d_tap_ring + static_cast<size_t>(tap_slot) * D, d_x_,
                       static_cast<size_t>(D) * sizeof(float));
        }
    }

    void enqueue_output_head_t1(const float* d_last_hidden) {
        const auto& hp = model_.config();
        const uint32_t D = hp.hidden_size;
        kernels::launch_mg_rmsnorm(*q_, d_last_hidden, d_output_norm_, d_norm_, 1u, D, hp.rms_norm_eps);
        const kernels::detail_mg_q::MgQ81Block* q81_oh = nullptr;
        if ((D % 256u) == 0u && d_output_head_.gtype == kMgGgmlQ4_K) {
            kernels::launch_mg_quantize_q81(*q_, d_norm_, d_x_q81_, D);
            q81_oh = d_x_q81_;
        }
        kernels::launch_mg_gemv_t1(*q_, d_output_head_.ptr, d_output_head_.gtype, d_norm_, d_logits_, hp.vocab_size, D, false, q81_oh);
        kernels::launch_mg_logit_scale_softcap(*q_, d_logits_, hp.vocab_size, hp.logit_scale, hp.final_logit_softcapping);
        kernels::launch_mg_argmax_t1(*q_, d_logits_, d_argmax_, hp.vocab_size);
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
                enqueue_layer(il, 1u, 0u, /*graph_t1=*/true);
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
    float* d_logits_ = nullptr;
    int32_t* d_argmax_ = nullptr;
    uint32_t* d_pos_ = nullptr;
    float* d_attn_split_m_ = nullptr;
    float* d_attn_split_l_ = nullptr;
    float* d_attn_split_o_ = nullptr;
    kernels::detail_mg_q::MgQ81Block* d_x_q81_ = nullptr;
    uint16_t* d_x_bf16_ = nullptr;
    uint16_t* d_bf16_scratch_ = nullptr;
    size_t bf16_scratch_elems_ = 0u;

    // Pinned host USM
    float* h_pin_embd_ = nullptr;
    float* h_pin_logits_ = nullptr;
    int32_t* h_pin_argmax_ = nullptr;
    uint32_t* h_pin_pos_ = nullptr;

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
#endif
};

} // namespace archi_mg
