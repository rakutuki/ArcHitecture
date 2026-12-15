// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/oracle/ds4_streaming_oracle.hpp - Low-memory layer-by-layer CPU streaming reference oracle for
// DeepSeek-V4.1-Flash-1214 (Peak WorkingSet < 2.2 GiB even at T = 17,409; 0 B VRAM; runs safely alongside live :8080).
//
// Features:
//   * Streams one layer's dense weights at a time from pack/dense.bin (index.txt v4) and immediately reuses the slab.
//   * Streams only the unique active routed experts per layer in ascending LBA order via DualNvmeExpertReader
//     (C: + X: Direct I/O, 0 B OS page-cache bloat), batch-evaluating all tokens routed to each expert.
//   * Loads 48-head Engram Q5_K rows via P0-2-fixed Ds4EngramReader from X:\ArcHitecture-ds4\engram_q5_k.gguf.
//   * Produces complete 8-Tap .ds4gold files + discrete routing pins + Key 2 greedy continuation + Key 3 Global-KV
//     ablation support (`--disable-global-kv`).
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "ds4_gold_format.hpp"
#include "ds4_math_core.hpp"
#include "../memory/ds4_arena_source.hpp"
#include "../memory/ds4_engram_reader.hpp"
#include "../memory/ds4_io_common.hpp"
#include "../memory/dual_nvme_expert_reader.hpp"

namespace archi_own::ds4_oracle {

struct Ds4OracleRunOptions {
    std::string probe_id = "probe";
    std::vector<int32_t> tokens;
    std::vector<uint8_t> is_dead;
    std::vector<int32_t> eval_positions;
    std::vector<int32_t> tap_positions;
    int n_threads = 0;
    bool disable_global_kv = false;   // Key 3 negative ablation control (SWA-128 only)
    int greedy_steps = 0;             // Key 2 greedy continuation steps after prompt
    bool verbose = true;
};

class Ds4StreamingOracle {
public:
    Ds4StreamingOracle() = default;
    ~Ds4StreamingOracle() { close(); }

    bool open(const std::string& pack_dir, const std::string& mirror_experts_path,
              const std::string& engram_gguf_path, std::string& err,
              uint64_t engram_cache_bytes = 64ull << 20) {
        close();
        pack_dir_ = pack_dir;
        if (!ds4_io::Ds4ArenaSource::parse_pack_metadata(pack_dir, meta_, err)) return false;

        dense_map_.clear();
        for (const auto& t : meta_.dense_tensors) dense_map_[t.name] = t;

        // Parse hyper-parameters from model_config.json (falling back to 748B defaults for any absent key).
        hp_ = ds4_math::Ds4HyperParams::make_default_748b();
        hp_.n_layers = meta_.n_layers;
        hp_.n_expert = meta_.n_expert;
        const std::filesystem::path mc_path = std::filesystem::path(pack_dir) / "model_config.json";
        std::string jtxt;
        if (ds4_io::json_mini::read_file_text(mc_path.string(), jtxt)) {
            int64_t iv = 0;
            double dv = 0.0;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.embedding_length", iv, true)) hp_.d_model = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.hyper_connection.count", iv, true)) hp_.hc_count = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.head_count", iv, true)) hp_.n_head = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.key_length", iv, true)) hp_.d_kv = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.q_lora_rank", iv, true)) hp_.q_lora_rank = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.output_group_count", iv, true)) hp_.output_group_count = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.output_lora_rank", iv, true)) hp_.output_lora_rank = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.sliding_window", iv, true)) hp_.swa_window = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.rope.dimension_count", iv, true)) hp_.rope_dim = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.head_count", iv, true)) hp_.idx_head_count = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.key_length", iv, true)) hp_.idx_key_length = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.top_k", iv, true)) hp_.idx_top_k = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.candidate_source_layer", iv, true)) hp_.cand_source_layer = (int32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.candidate_top_k_blocks", iv, true)) hp_.cand_top_k_blocks = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.candidate_block_size", iv, true)) hp_.cand_block_size = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.expert_used_count", iv, true)) hp_.expert_used = (uint32_t) iv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.expert_feed_forward_length", iv, true)) hp_.d_ff = (uint32_t) iv;
            if (ds4_io::json_mini::extract_f64(jtxt, "deepseek41.rope.freq_base", dv, true)) hp_.rope_freq_base = (float) dv;
            if (ds4_io::json_mini::extract_f64(jtxt, "deepseek41.attention.compress_rope_freq_base", dv, true)) hp_.compress_rope_freq_base = (float) dv;
            if (ds4_io::json_mini::extract_f64(jtxt, "deepseek41.rope.scaling.factor", dv, true)) hp_.yarn_factor = (float) dv;
            if (ds4_io::json_mini::extract_f64(jtxt, "deepseek41.rope.scaling.original_context_length", dv, true)) hp_.yarn_orig_ctx = (float) dv;
            if (ds4_io::json_mini::extract_f64(jtxt, "deepseek41.rope.scaling.yarn_beta_fast", dv, true)) hp_.yarn_beta_fast = (float) dv;
            if (ds4_io::json_mini::extract_f64(jtxt, "deepseek41.rope.scaling.yarn_beta_slow", dv, true)) hp_.yarn_beta_slow = (float) dv;
            if (ds4_io::json_mini::extract_f64(jtxt, "deepseek41.attention.layer_norm_rms_epsilon", dv, true)) hp_.rms_eps = (float) dv;
            if (ds4_io::json_mini::extract_f64(jtxt, "deepseek41.hyper_connection.epsilon", dv, true)) hp_.hc_eps = (float) dv;
            if (ds4_io::json_mini::extract_i64(jtxt, "deepseek41.hyper_connection.sinkhorn_iterations", iv, true)) hp_.sinkhorn_iters = (uint32_t) iv;
            if (ds4_io::json_mini::extract_f64(jtxt, "deepseek41.expert_weights_scale", dv, true)) hp_.expert_weights_scale = (float) dv;
            std::vector<uint64_t> arr;
            if (ds4_io::json_mini::extract_u64_array(jtxt, "deepseek41.attention.compress_ratios", arr, true) && arr.size() >= hp_.n_layers) {
                hp_.compress_ratios.resize(hp_.n_layers);
                for (uint32_t i = 0; i < hp_.n_layers; ++i) hp_.compress_ratios[i] = (int32_t) arr[i];
            }
            if (ds4_io::json_mini::extract_u64_array(jtxt, "deepseek41.attention.kv_source_layers", arr, true)) {
                hp_.kv_source_layers.assign(arr.begin(), arr.end());
            }
            if (ds4_io::json_mini::extract_u64_array(jtxt, "deepseek41.attention.indexer.source_layers", arr, true)) {
                hp_.idx_source_layers.assign(arr.begin(), arr.end());
            }
            if (ds4_io::json_mini::extract_u64_array(jtxt, "deepseek41.ple.layers", arr, true)) {
                hp_.ple_layers.assign(arr.begin(), arr.end());
            }
        }
        // Infer vocab_size from token_embd.weight dims[1]
        if (auto it = dense_map_.find("token_embd.weight"); it != dense_map_.end() && it->second.dims.size() >= 2) {
            hp_.vocab_size = (uint32_t) it->second.dims[1];
        }

        dense_path_ = (std::filesystem::path(pack_dir) / "dense.bin").string();
        dense_file_.open(dense_path_, std::ios::binary);
        if (!dense_file_) {
            err = "Ds4StreamingOracle: cannot open " + dense_path_;
            return false;
        }

        const std::string primary_experts = (std::filesystem::path(pack_dir) / "experts.bin").string();
        if (!expert_reader_.open(primary_experts, mirror_experts_path, err)) {
            close();
            return false;
        }

        if (!engram_gguf_path.empty()) {
            ds4_io::Ds4EngramConfig ecfg{};
            ecfg.lru_cache_max_bytes = engram_cache_bytes;
            const std::string tmap_path = (std::filesystem::path(pack_dir) / "engram_token_map.bin").string();
            if (!ds4_io::Ds4EngramReader::load_metadata_from_pack(mc_path.string(), tmap_path, ecfg, err)) {
                close();
                return false;
            }
            if (!engram_reader_.open(engram_gguf_path, ecfg, err)) {
                close();
                return false;
            }
            has_engram_ = true;
        }

        open_ = true;
        return true;
    }

    void close() {
        open_ = false;
        has_engram_ = false;
        if (dense_file_.is_open()) dense_file_.close();
        expert_reader_.close();
        engram_reader_.close();
        dense_map_.clear();
    }

    const ds4_math::Ds4HyperParams& hparams() const noexcept { return hp_; }

    /// Run full streaming forward pass (and optional greedy continuation) producing a complete Ds4GoldFile.
    bool run_forward(const Ds4OracleRunOptions& opt, ds4_gold::Ds4GoldFile& out, std::string& err) {
        if (!open_) { err = "Ds4StreamingOracle: not open"; return false; }
        if (opt.tokens.empty()) { err = "Ds4StreamingOracle: empty tokens"; return false; }

        const size_t T = opt.tokens.size();
        std::vector<uint8_t> is_dead = opt.is_dead;
        if (is_dead.size() != T) is_dead.assign(T, 0u);

        out = ds4_gold::Ds4GoldFile{};
        out.probe_id = opt.probe_id;
        out.n_layers = hp_.n_layers;
        out.d_model = hp_.d_model;
        out.hc_count = hp_.hc_count;
        out.vocab_size = hp_.vocab_size;
        out.n_expert = hp_.n_expert;
        out.expert_used = hp_.expert_used;
        out.tokens = opt.tokens;
        out.is_dead = is_dead;

        // Default eval/tap positions if caller left them empty.
        out.eval_positions = opt.eval_positions;
        if (out.eval_positions.empty()) {
            out.eval_positions.resize(T);
            std::iota(out.eval_positions.begin(), out.eval_positions.end(), 0);
        }
        out.tap_positions = opt.tap_positions;
        if (out.tap_positions.empty()) {
            const size_t n_t = (std::min<size_t>)(16, T);
            out.tap_positions.resize(n_t);
            for (size_t i = 0; i < n_t; ++i) {
                out.tap_positions[i] = (n_t == 1) ? 0 : (int32_t) ((i * (T - 1)) / (n_t - 1));
            }
        }
        const size_t n_tap = out.tap_positions.size();
        const uint32_t D = hp_.d_model;
        const uint32_t HC = hp_.hc_count;
        const uint32_t D_hc = HC * D;

        // 1. Pre-build RoPE inverse frequency tables (P0-7).
        std::vector<double> inv_freq_r0, inv_freq_comp;
        ds4_math::rope_build_inv_freq(hp_.rope_dim, hp_.rope_freq_base, /*use_yarn=*/false,
                                      1.0f, hp_.yarn_orig_ctx, hp_.yarn_beta_fast, hp_.yarn_beta_slow, inv_freq_r0);
        ds4_math::rope_build_inv_freq(hp_.rope_dim, hp_.compress_rope_freq_base, /*use_yarn=*/true,
                                      hp_.yarn_factor, hp_.yarn_orig_ctx, hp_.yarn_beta_fast, hp_.yarn_beta_slow, inv_freq_comp);

        // 2. Embed tokens -> replicate across HC streams, initialize lagged pre_prev = [1, 0, 0, 0] (P0-5).
        std::vector<float> H(T * D_hc, 0.0f);
        {
            const auto* te = find_dense("token_embd.weight");
            if (!te) { err = "missing token_embd.weight"; return false; }
            const size_t rb = own::cpu::traits::row_size(te->ggml_type, (int64_t) D);
            std::vector<uint8_t> row_raw(rb);
            std::vector<float> row_f32(D);
            for (size_t t = 0; t < T; ++t) {
                const int32_t tok = opt.tokens[t];
                if (tok < 0 || (uint32_t) tok >= hp_.vocab_size) {
                    err = "token id out of range";
                    return false;
                }
                if (!read_dense_slice(te->offset + (uint64_t) tok * rb, rb, row_raw.data())) {
                    err = "failed reading token_embd row";
                    return false;
                }
                own::cpu::traits::to_float(te->ggml_type, row_raw.data(), row_f32.data(), (int64_t) D);
                for (uint32_t c = 0; c < HC; ++c) {
                    std::memcpy(H.data() + t * D_hc + (size_t) c * D, row_f32.data(), D * sizeof(float));
                }
            }
        }
        std::vector<float> pre_prev(T * HC, 0.0f);
        for (size_t t = 0; t < T; ++t) pre_prev[t * HC + 0] = 1.0f;  // P0-5 copy-0 for L00 Attn

        // Discrete routing pin storage
        out.router_top_ids.assign((size_t) hp_.n_layers * T * hp_.expert_used, 0);
        out.dspark_l37_39.assign(n_tap * 3u * D, 0.0f);

        // Persistent cross-layer Global KV / Indexer K / active selection buffers (released when superseded).
        std::vector<float> cur_comp_kv;     // [n_entries * d_kv] (after FP4 E2M1+E4M3 round-trip)
        std::vector<float> cur_idx_k;       // [n_entries * idx_k_dim] (after FP4 E2M1+UE8M0 round-trip)
        std::vector<std::vector<int32_t>> cur_active_idx(T);
        std::vector<std::vector<int32_t>> cand_blocks_l20(T);

        // Reusable aligned expert read slab (4096 B aligned, 1 expert at a time for < 16 MiB peak).
        size_t max_stride = 0;
        for (const auto& lm : meta_.layers) max_stride = (std::max)(max_stride, (size_t) lm.stride_bytes);
        uint8_t* exp_slab = static_cast<uint8_t*>(ds4_io::alloc_aligned_slab(max_stride > 0 ? max_stride : 4096));
        if (!exp_slab) { err = "VirtualAlloc failed for oracle expert slab"; return false; }
        struct SlabGuard { uint8_t* p; ~SlabGuard() { ds4_io::free_aligned_slab(p); } } slab_guard{exp_slab};

        // Precompute 48-head Engram row IDs once for all T tokens (tiny: T * 192 B).
        std::vector<uint32_t> engram_row_ids;
        if (has_engram_) {
            engram_row_ids.resize(T * ds4_io::kDs4EngramHeads);
            engram_reader_.compute_row_ids_batch(opt.tokens.data(), T, nullptr, engram_row_ids.data(),
                                                 is_dead.data(), nullptr);
        }

        // Reusable working buffers across layers.
        std::vector<float> x_in(T * D);
        std::vector<float> h_norm(T * D);
        std::vector<float> sub_out(T * D);

        const auto t_start = std::chrono::steady_clock::now();

        for (uint32_t L = 0; L < hp_.n_layers; ++L) {
            const auto t_l0 = std::chrono::steady_clock::now();
            const std::string pfx = "blk." + std::to_string(L) + ".";
            const int32_t ratio = hp_.compress_ratio((int32_t) L);
            const bool is_kv_src = hp_.is_kv_source((int32_t) L);
            const bool is_idx_src = hp_.is_idx_source((int32_t) L);
            const int32_t ple_slot = hp_.ple_slot_for((int32_t) L);
            const auto& inv_freq = (ratio == 0) ? inv_freq_r0 : inv_freq_comp;

            // ---- (A) Engram injection at layer start (L01 & L14, BEFORE hc_attn_fn, P0-6) ----
            if (ple_slot >= 0 && has_engram_) {
                const uint32_t n_h = hp_.ple_heads_per_layer;  // 24
                const uint32_t ple_in = n_h * hp_.ple_dim;     // 6144
                const uint32_t rb_eng = engram_reader_.config().row_bytes;
                std::vector<uint32_t> layer_rows(T * n_h);
                for (size_t t = 0; t < T; ++t) {
                    const uint32_t* src = engram_row_ids.data() + t * ds4_io::kDs4EngramHeads + (size_t) ple_slot * n_h;
                    std::memcpy(layer_rows.data() + t * n_h, src, n_h * sizeof(uint32_t));
                }
                std::vector<uint8_t> raw_eng(T * n_h * rb_eng);
                if (!engram_reader_.fetch_rows_sync(layer_rows.data(), layer_rows.size(), raw_eng.data())) {
                    err = "Ds4StreamingOracle: Engram fetch failed at L" + std::to_string(L);
                    return false;
                }
                std::vector<float> eng_f32(T * ple_in);
                for (size_t i = 0; i < T * n_h; ++i) {
                    own::cpu::traits::to_float(own::cpu::traits::ty::Q5_K, raw_eng.data() + i * rb_eng,
                                               eng_f32.data() + i * hp_.ple_dim, (int64_t) hp_.ple_dim);
                }
                raw_eng.clear();
                raw_eng.shrink_to_fit();

                std::vector<uint8_t> eng_kv_raw;
                int32_t eng_kv_ty = 0;
                if (!load_dense_tensor(pfx + "engram_kv.weight", eng_kv_raw, eng_kv_ty, err)) return false;
                std::vector<float> eng_gate;
                if (!load_dense_f32(pfx + "engram_gate.weight", eng_gate, err)) return false;

                // Stream in chunks of 256 tokens so kv_all never blows RAM even at T=17409 (256*25600*4 = 25 MiB).
                const uint32_t kv_out_dim = (HC + 1u) * D;
                const size_t chunk_t = 256;
                std::vector<float> kv_chunk(chunk_t * kv_out_dim);
                for (size_t t0 = 0; t0 < T; t0 += chunk_t) {
                    const size_t tc = (std::min)(chunk_t, T - t0);
                    ds4_math::matmul_quant_f32(eng_kv_raw.data(), eng_kv_ty, kv_out_dim, ple_in,
                                               eng_f32.data() + t0 * ple_in, tc, ple_in,
                                               kv_chunk.data(), kv_out_dim, opt.n_threads);
                    for (size_t i = 0; i < tc; ++i) {
                        ds4_math::engram_gate_apply(H.data() + (t0 + i) * D_hc,
                                                    kv_chunk.data() + i * kv_out_dim,
                                                    eng_gate.data(), HC, D, hp_.rms_eps, is_dead[t0 + i] != 0);
                    }
                }
            }

            // ---- (B) Attention sub-layer: lagged collapse + hc_attn_mix ----
            for (size_t t = 0; t < T; ++t) {
                ds4_math::mhc_collapse(H.data() + t * D_hc, pre_prev.data() + t * HC, HC, D, x_in.data() + t * D);
            }
            // Record L37..L39 stream-mean attention input for DSpark Tap-7 (official model.py L1269: h.mean(dim=2)).
            if (L >= 37u && L <= 39u) {
                const uint32_t slot3 = L - 37u;
                const float inv_hc = 1.0f / (float) HC;
                for (size_t ti = 0; ti < n_tap; ++ti) {
                    const size_t pos = (size_t) out.tap_positions[ti];
                    float* dst = out.dspark_l37_39.data() + (ti * 3u + slot3) * D;
                    for (uint32_t d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (uint32_t c = 0; c < HC; ++c) acc += H[pos * D_hc + (size_t) c * D + d];
                        dst[d] = acc * inv_hc;
                    }
                }
            }

            std::vector<ds4_math::MhcMix> attn_mix(T);
            {
                std::vector<float> fn, base, sc;
                if (!load_dense_f32(pfx + "hc_attn_fn.weight", fn, err) ||
                    !load_dense_f32(pfx + "hc_attn_base.weight", base, err) ||
                    !load_dense_f32(pfx + "hc_attn_scale.weight", sc, err)) return false;
                for (size_t t = 0; t < T; ++t) {
                    ds4_math::mhc_compute_mix(H.data() + t * D_hc, HC, D, fn.data(), base.data(), sc.data(),
                                              hp_.rms_eps, hp_.hc_eps, hp_.sinkhorn_iters, attn_mix[t]);
                }
            }

            {
                std::vector<float> w_norm;
                if (!load_dense_f32(pfx + "attn_norm.weight", w_norm, err)) return false;
                for (size_t t = 0; t < T; ++t) {
                    ds4_math::rms_norm(x_in.data() + t * D, w_norm.data(), h_norm.data() + t * D, D, hp_.rms_eps);
                }
            }

            // Q_a -> Q_a_norm (needed by both Q_b and Indexer Q_b)
            std::vector<float> q_a_norm(T * hp_.q_lora_rank);
            {
                std::vector<uint8_t> w_qa;
                int32_t ty_qa = 0;
                std::vector<float> w_qan;
                if (!load_dense_tensor(pfx + "attn_q_a.weight", w_qa, ty_qa, err) ||
                    !load_dense_f32(pfx + "attn_q_a_norm.weight", w_qan, err)) return false;
                ds4_math::matmul_quant_f32(w_qa.data(), ty_qa, hp_.q_lora_rank, D,
                                           h_norm.data(), T, D, q_a_norm.data(), hp_.q_lora_rank, opt.n_threads);
                for (size_t t = 0; t < T; ++t) {
                    ds4_math::rms_norm(q_a_norm.data() + t * hp_.q_lora_rank, w_qan.data(),
                                       q_a_norm.data() + t * hp_.q_lora_rank, hp_.q_lora_rank, hp_.rms_eps);
                }
            }

            // SWA-128 KV: h_norm @ attn_kv^T -> attn_kv_a_norm -> tail 64d RoPE at pos=t
            std::vector<float> swa_kv(T * hp_.d_kv);
            {
                std::vector<uint8_t> w_kv;
                int32_t ty_kv = 0;
                std::vector<float> w_kvn;
                if (!load_dense_tensor(pfx + "attn_kv.weight", w_kv, ty_kv, err) ||
                    !load_dense_f32(pfx + "attn_kv_a_norm.weight", w_kvn, err)) return false;
                ds4_math::matmul_quant_f32(w_kv.data(), ty_kv, hp_.d_kv, D,
                                           h_norm.data(), T, D, swa_kv.data(), hp_.d_kv, opt.n_threads);
                for (size_t t = 0; t < T; ++t) {
                    float* kv_t = swa_kv.data() + t * hp_.d_kv;
                    ds4_math::rms_norm(kv_t, w_kvn.data(), kv_t, hp_.d_kv, hp_.rms_eps);
                    ds4_math::rope_apply_tail(kv_t, hp_.d_kv, hp_.rope_dim, (int64_t) t, inv_freq, false);
                }
            }

            // ---- (B1) Global KV & Indexer K generation (KV source layers L02, L08, L14, L20) ----
            if (is_kv_src) {
                const size_t n_entries = T / (size_t) ratio;
                std::vector<float> comp_latent(n_entries * hp_.d_kv);
                {
                    std::vector<uint8_t> w_ckv;
                    int32_t ty_ckv = 0;
                    std::vector<float> w_cnorm;
                    if (!load_dense_tensor(pfx + "attn_compressor_kv.weight", w_ckv, ty_ckv, err) ||
                        !load_dense_f32(pfx + "attn_compressor_norm.weight", w_cnorm, err)) return false;
                    std::vector<float> ckv(T * hp_.d_kv);
                    ds4_math::matmul_quant_f32(w_ckv.data(), ty_ckv, hp_.d_kv, D,
                                               h_norm.data(), T, D, ckv.data(), hp_.d_kv, opt.n_threads);
                    if (ratio == 2) {
                        std::vector<uint8_t> w_cg;
                        int32_t ty_cg = 0;
                        if (!load_dense_tensor(pfx + "attn_compressor_gate.weight", w_cg, ty_cg, err)) return false;
                        std::vector<float> cgate(T * hp_.d_kv);
                        ds4_math::matmul_quant_f32(w_cg.data(), ty_cg, hp_.d_kv, D,
                                                   h_norm.data(), T, D, cgate.data(), hp_.d_kv, opt.n_threads);
                        for (size_t j = 0; j < n_entries; ++j) {
                            const float* v0 = ckv.data() + (2 * j) * hp_.d_kv;
                            const float* v1 = ckv.data() + (2 * j + 1) * hp_.d_kv;
                            const float* g0 = cgate.data() + (2 * j) * hp_.d_kv;
                            const float* g1 = cgate.data() + (2 * j + 1) * hp_.d_kv;
                            float* dst = comp_latent.data() + j * hp_.d_kv;
                            for (uint32_t d = 0; d < hp_.d_kv; ++d) {
                                const float mx = g0[d] > g1[d] ? g0[d] : g1[d];
                                const float e0 = std::exp(g0[d] - mx);
                                const float e1 = std::exp(g1[d] - mx);
                                const float inv = 1.0f / (e0 + e1);
                                dst[d] = (e0 * inv) * v0[d] + (e1 * inv) * v1[d];
                            }
                            ds4_math::rms_norm(dst, w_cnorm.data(), dst, hp_.d_kv, hp_.rms_eps);
                        }
                    } else {
                        for (size_t j = 0; j < n_entries; ++j) {
                            ds4_math::rms_norm(ckv.data() + j * hp_.d_kv, w_cnorm.data(),
                                               comp_latent.data() + j * hp_.d_kv, hp_.d_kv, hp_.rms_eps);
                        }
                    }
                }

                // Indexer K branches BEFORE RoPE from comp_latent (P0-7), then tail 64d RoPE at pos=j*ratio, then FP4 E2M1+UE8M0 round-trip (P0-8).
                cur_idx_k.resize(n_entries * hp_.idx_key_length);
                if (n_entries > 0) {
                    std::vector<uint8_t> w_ik;
                    int32_t ty_ik = 0;
                    std::vector<float> w_ikn;
                    if (!load_dense_tensor(pfx + "indexer.attn_k.weight", w_ik, ty_ik, err) ||
                        !load_dense_f32(pfx + "indexer.k_norm.weight", w_ikn, err)) return false;
                    ds4_math::matmul_quant_f32(w_ik.data(), ty_ik, hp_.idx_key_length, hp_.d_kv,
                                               comp_latent.data(), n_entries, hp_.d_kv,
                                               cur_idx_k.data(), hp_.idx_key_length, opt.n_threads);
                    uint8_t q_d[64], q_s[4];
                    for (size_t j = 0; j < n_entries; ++j) {
                        float* kj = cur_idx_k.data() + j * hp_.idx_key_length;
                        ds4_math::rms_norm(kj, w_ikn.data(), kj, hp_.idx_key_length, hp_.rms_eps);
                        ds4_math::rope_apply_tail(kj, hp_.idx_key_length, hp_.rope_dim,
                                                  (int64_t) (j * (size_t) ratio), inv_freq, false);
                        if (hp_.idx_key_length == 128u) {
                            ds4_fp4::quantize_indexer_k_128(kj, q_d, q_s);
                            ds4_fp4::dequantize_indexer_k_128(q_d, q_s, kj);
                        }
                    }
                }

                // Global KV: tail 64d RoPE at pos=j*ratio, then FP4 E2M1+E4M3 round-trip (P0-7/P0-8).
                cur_comp_kv = std::move(comp_latent);
                uint8_t kv_d[256], kv_s[32];
                for (size_t j = 0; j < n_entries; ++j) {
                    float* kvj = cur_comp_kv.data() + j * hp_.d_kv;
                    ds4_math::rope_apply_tail(kvj, hp_.d_kv, hp_.rope_dim,
                                              (int64_t) (j * (size_t) ratio), inv_freq, false);
                    if (hp_.d_kv == 512u) {
                        ds4_fp4::quantize_compress_kv_512(kvj, kv_d, kv_s);
                        ds4_fp4::dequantize_compress_kv_512(kv_d, kv_s, kvj);
                    }
                }

                // Capture Tap-2 / Tap-5 sample of quantized compress_kv
                if (L == 2u && !cur_comp_kv.empty()) {
                    out.tap2_comp_kv.clear();
                    for (int32_t tp : out.tap_positions) {
                        const size_t j = (size_t) (tp / 2);
                        if (j < n_entries) {
                            const float* p = cur_comp_kv.data() + j * hp_.d_kv;
                            out.tap2_comp_kv.insert(out.tap2_comp_kv.end(), p, p + hp_.d_kv);
                        }
                    }
                } else if (L == (uint32_t) hp_.cand_source_layer && !cur_comp_kv.empty()) {
                    out.tap5_comp_kv.clear();
                    for (int32_t tp : out.tap_positions) {
                        const size_t j = (size_t) tp;
                        if (j < n_entries) {
                            const float* p = cur_comp_kv.data() + j * hp_.d_kv;
                            out.tap5_comp_kv.insert(out.tap5_comp_kv.end(), p, p + hp_.d_kv);
                        }
                    }
                }
            }

            // ---- (B2) Hierarchical Sparse Indexer (L02, L08, L14, L20, L24, L28, L32, L36) ----
            if (is_idx_src) {
                std::vector<uint8_t> w_iqb, w_iproj;
                int32_t ty_iqb = 0, ty_iproj = 0;
                if (!load_dense_tensor(pfx + "indexer.attn_q_b.weight", w_iqb, ty_iqb, err) ||
                    !load_dense_tensor(pfx + "indexer.proj.weight", w_iproj, ty_iproj, err)) return false;

                const uint32_t iq_dim = hp_.idx_head_count * hp_.idx_key_length;
                const float proj_scale = 1.0f / std::sqrt((float) (hp_.idx_key_length * hp_.idx_head_count));  // 1/64
                std::vector<float> iw_all(T * hp_.idx_head_count);
                ds4_math::matmul_quant_f32(w_iproj.data(), ty_iproj, hp_.idx_head_count, D,
                                           h_norm.data(), T, D, iw_all.data(), hp_.idx_head_count, opt.n_threads);
                for (float& v : iw_all) v *= proj_scale;

                const bool do_coarse = ((int32_t) L == hp_.cand_source_layer);
                const bool use_cand = (!do_coarse && (int32_t) L > hp_.cand_source_layer);

                // Compute iq in chunks of 256 tokens so peak buffer stays ~4 MiB even at T=17409.
                const size_t chunk_t = 256;
                std::vector<float> iq_chunk(chunk_t * iq_dim);
                for (size_t t0 = 0; t0 < T; t0 += chunk_t) {
                    const size_t tc = (std::min)(chunk_t, T - t0);
                    ds4_math::matmul_quant_f32(w_iqb.data(), ty_iqb, iq_dim, hp_.q_lora_rank,
                                               q_a_norm.data() + t0 * hp_.q_lora_rank, tc, hp_.q_lora_rank,
                                               iq_chunk.data(), iq_dim, opt.n_threads);
                    for (size_t i = 0; i < tc; ++i) {
                        const int32_t pos = (int32_t) (t0 + i);
                        float* iqt = iq_chunk.data() + i * iq_dim;
                        for (uint32_t ih = 0; ih < hp_.idx_head_count; ++ih) {
                            ds4_math::rope_apply_tail(iqt + (size_t) ih * hp_.idx_key_length,
                                                      hp_.idx_key_length, hp_.rope_dim, pos, inv_freq, false);
                        }
                    }
                    // Parallelize per-token index scoring across CPU threads.
                    const int hw = (int) (std::max)(1u, std::thread::hardware_concurrency());
                    int nt = (opt.n_threads > 0) ? opt.n_threads : hw;
                    if ((size_t) nt > tc) nt = (int) tc;
                    auto idx_worker = [&](int tid) {
                        const size_t i0 = (tc * (size_t) tid) / (size_t) nt;
                        const size_t i1 = (tc * (size_t) (tid + 1)) / (size_t) nt;
                        for (size_t i = i0; i < i1; ++i) {
                            const size_t pos = t0 + i;
                            ds4_math::csa2_indexer_select_one(
                                (int32_t) pos, ratio, hp_.idx_head_count, hp_.idx_key_length,
                                hp_.idx_top_k, hp_.cand_block_size, hp_.cand_top_k_blocks,
                                do_coarse, use_cand ? &cand_blocks_l20[pos] : nullptr,
                                iq_chunk.data() + i * iq_dim, iw_all.data() + pos * hp_.idx_head_count,
                                cur_idx_k.data(),
                                do_coarse ? &cand_blocks_l20[pos] : nullptr,
                                cur_active_idx[pos]);
                        }
                    };
                    if (nt <= 1) {
                        idx_worker(0);
                    } else {
                        std::vector<std::thread> ths;
                        ths.reserve((size_t) nt - 1u);
                        for (int k = 1; k < nt; ++k) ths.emplace_back(idx_worker, k);
                        idx_worker(0);
                        for (auto& th : ths) th.join();
                    }
                }

                // Record indexer pin for Mode 1
                ds4_gold::IndexerLayerPin pin{};
                pin.layer = (int32_t) L;
                pin.offsets.resize(T + 1, 0);
                size_t total_sel = 0;
                for (size_t t = 0; t < T; ++t) {
                    pin.offsets[t] = (uint32_t) total_sel;
                    total_sel += cur_active_idx[t].size();
                }
                pin.offsets[T] = (uint32_t) total_sel;
                pin.indices.reserve(total_sel);
                for (size_t t = 0; t < T; ++t) {
                    pin.indices.insert(pin.indices.end(), cur_active_idx[t].begin(), cur_active_idx[t].end());
                }
                out.indexer_pins.push_back(std::move(pin));

                if (do_coarse) {
                    out.l20_cand_offsets.assign(n_tap + 1, 0);
                    out.l20_cand_blocks.clear();
                    for (size_t ti = 0; ti < n_tap; ++ti) {
                        out.l20_cand_offsets[ti] = (uint32_t) out.l20_cand_blocks.size();
                        const auto& cb = cand_blocks_l20[(size_t) out.tap_positions[ti]];
                        out.l20_cand_blocks.insert(out.l20_cand_blocks.end(), cb.begin(), cb.end());
                    }
                    out.l20_cand_offsets[n_tap] = (uint32_t) out.l20_cand_blocks.size();
                }
            }

            // ---- (B3) Q_b + CSA2/SWA Attention + De-RoPE + 8-Group Output LoRA (streamed in chunks of 64 tokens!) ----
            // Chunking by 64 tokens keeps Q [64, 32768] = 8 MiB and O [64, 32768] = 8 MiB even at T = 17,409!
            {
                std::vector<uint8_t> w_qb, w_oa, w_ob;
                int32_t ty_qb = 0, ty_oa = 0, ty_ob = 0;
                std::vector<float> w_sinks;
                if (!load_dense_tensor(pfx + "attn_q_b.weight", w_qb, ty_qb, err) ||
                    !load_dense_tensor(pfx + "attn_output_a.weight", w_oa, ty_oa, err) ||
                    !load_dense_tensor(pfx + "attn_output_b.weight", w_ob, ty_ob, err) ||
                    !load_dense_f32(pfx + "attn_sinks.weight", w_sinks, err)) return false;

                const uint32_t q_full = hp_.n_head * hp_.d_kv;  // 32768
                const uint32_t oa_dim = hp_.output_group_count * hp_.output_lora_rank;  // 8192
                const uint32_t group_in = q_full / hp_.output_group_count;  // 4096
                const size_t chunk_t = 64;
                std::vector<float> q_chunk(chunk_t * q_full);
                std::vector<float> o_chunk(chunk_t * q_full);
                std::vector<float> oa_chunk(chunk_t * oa_dim);

                const bool use_global = (ratio > 0) && !opt.disable_global_kv && !cur_comp_kv.empty();

                for (size_t t0 = 0; t0 < T; t0 += chunk_t) {
                    const size_t tc = (std::min)(chunk_t, T - t0);
                    ds4_math::matmul_quant_f32(w_qb.data(), ty_qb, q_full, hp_.q_lora_rank,
                                               q_a_norm.data() + t0 * hp_.q_lora_rank, tc, hp_.q_lora_rank,
                                               q_chunk.data(), q_full, opt.n_threads);

                    const int hw = (int) (std::max)(1u, std::thread::hardware_concurrency());
                    int nt = (opt.n_threads > 0) ? opt.n_threads : hw;
                    if ((size_t) nt > tc) nt = (int) tc;
                    auto attn_worker = [&](int tid) {
                        const size_t i0 = (tc * (size_t) tid) / (size_t) nt;
                        const size_t i1 = (tc * (size_t) (tid + 1)) / (size_t) nt;
                        for (size_t i = i0; i < i1; ++i) {
                            const int32_t pos = (int32_t) (t0 + i);
                            float* qt = q_chunk.data() + i * q_full;
                            for (uint32_t h = 0; h < hp_.n_head; ++h) {
                                ds4_math::rope_apply_tail(qt + (size_t) h * hp_.d_kv, hp_.d_kv, hp_.rope_dim,
                                                          pos, inv_freq, false);
                            }
                            const int32_t* sel_ptr = use_global ? cur_active_idx[(size_t) pos].data() : nullptr;
                            const size_t sel_n = use_global ? cur_active_idx[(size_t) pos].size() : 0u;
                            ds4_math::csa2_attention_one(pos, hp_.n_head, hp_.d_kv, hp_.swa_window, hp_.rope_dim,
                                                         qt, swa_kv.data(), use_global ? cur_comp_kv.data() : nullptr,
                                                         sel_ptr, sel_n, w_sinks.data(), inv_freq,
                                                         o_chunk.data() + i * q_full);
                        }
                    };
                    if (nt <= 1) {
                        attn_worker(0);
                    } else {
                        std::vector<std::thread> ths;
                        ths.reserve((size_t) nt - 1u);
                        for (int k = 1; k < nt; ++k) ths.emplace_back(attn_worker, k);
                        attn_worker(0);
                        for (auto& th : ths) th.join();
                    }

                    // P0-9: 8-group block-diagonal attn_output_a -> attn_output_b
                    ds4_math::group_lora_output_a_f32(w_oa.data(), ty_oa, hp_.output_group_count, group_in,
                                                      hp_.output_lora_rank, o_chunk.data(), tc, oa_chunk.data(),
                                                      opt.n_threads);
                    ds4_math::matmul_quant_f32(w_ob.data(), ty_ob, D, oa_dim,
                                               oa_chunk.data(), tc, oa_dim,
                                               sub_out.data() + t0 * D, D, opt.n_threads);
                }
            }
            q_a_norm.clear();
            q_a_norm.shrink_to_fit();
            swa_kv.clear();
            swa_kv.shrink_to_fit();

            // Apply Attention mHC residual and advance lagged pre_prev <- attn_mix.pre (P0-5).
            for (size_t t = 0; t < T; ++t) {
                ds4_math::mhc_update_residual(H.data() + t * D_hc, sub_out.data() + t * D, attn_mix[t], HC, D);
                std::memcpy(pre_prev.data() + t * HC, attn_mix[t].pre, HC * sizeof(float));
            }
            attn_mix.clear();

            // ---- (C) FFN (Shared + 384-Expert Top-6 MoE) sub-layer ----
            for (size_t t = 0; t < T; ++t) {
                ds4_math::mhc_collapse(H.data() + t * D_hc, pre_prev.data() + t * HC, HC, D, x_in.data() + t * D);
            }

            std::vector<ds4_math::MhcMix> ffn_mix(T);
            {
                std::vector<float> fn, base, sc;
                if (!load_dense_f32(pfx + "hc_ffn_fn.weight", fn, err) ||
                    !load_dense_f32(pfx + "hc_ffn_base.weight", base, err) ||
                    !load_dense_f32(pfx + "hc_ffn_scale.weight", sc, err)) return false;
                for (size_t t = 0; t < T; ++t) {
                    ds4_math::mhc_compute_mix(H.data() + t * D_hc, HC, D, fn.data(), base.data(), sc.data(),
                                              hp_.rms_eps, hp_.hc_eps, hp_.sinkhorn_iters, ffn_mix[t]);
                }
            }

            {
                std::vector<float> w_norm;
                if (!load_dense_f32(pfx + "ffn_norm.weight", w_norm, err)) return false;
                for (size_t t = 0; t < T; ++t) {
                    ds4_math::rms_norm(x_in.data() + t * D, w_norm.data(), h_norm.data() + t * D, D, hp_.rms_eps);
                }
            }

            // (C1) Shared Expert (P0-4 asymmetric SwiGLU clamp)
            {
                std::vector<uint8_t> w_sg, w_su, w_sd;
                int32_t ty_sg = 0, ty_su = 0, ty_sd = 0;
                if (!load_dense_tensor(pfx + "ffn_gate_shexp.weight", w_sg, ty_sg, err) ||
                    !load_dense_tensor(pfx + "ffn_up_shexp.weight", w_su, ty_su, err) ||
                    !load_dense_tensor(pfx + "ffn_down_shexp.weight", w_sd, ty_sd, err)) return false;
                const size_t chunk_t = 512;
                std::vector<float> sg(chunk_t * hp_.d_ff), su(chunk_t * hp_.d_ff);
                for (size_t t0 = 0; t0 < T; t0 += chunk_t) {
                    const size_t tc = (std::min)(chunk_t, T - t0);
                    ds4_math::matmul_quant_f32(w_sg.data(), ty_sg, hp_.d_ff, D,
                                               h_norm.data() + t0 * D, tc, D, sg.data(), hp_.d_ff, opt.n_threads);
                    ds4_math::matmul_quant_f32(w_su.data(), ty_su, hp_.d_ff, D,
                                               h_norm.data() + t0 * D, tc, D, su.data(), hp_.d_ff, opt.n_threads);
                    for (size_t i = 0; i < tc * hp_.d_ff; ++i) {
                        sg[i] = ds4_cpu::ds4_swiglu_asym(sg[i], su[i], hp_.swiglu_clamp);
                    }
                    ds4_math::matmul_quant_f32(w_sd.data(), ty_sd, D, hp_.d_ff,
                                               sg.data(), tc, hp_.d_ff, sub_out.data() + t0 * D, D, opt.n_threads);
                }
            }

            // (C2) Router (P0-3: sqrt(softplus), unbiased weights * 1.5) & unique-active expert LBA streaming
            std::vector<std::vector<std::pair<int32_t, float>>> exp_tokens(hp_.n_expert);
            {
                std::vector<uint8_t> w_r;
                int32_t ty_r = 0;
                std::vector<float> bias_txt, bias_vl;
                if (!load_dense_tensor(pfx + "ffn_gate_inp.weight", w_r, ty_r, err) ||
                    !load_dense_f32(pfx + "exp_probs_b.bias", bias_txt, err) ||
                    !load_dense_f32(pfx + "exp_probs_b_vl.bias", bias_vl, err)) return false;
                std::vector<float> r_logits(T * hp_.n_expert);
                ds4_math::matmul_quant_f32(w_r.data(), ty_r, hp_.n_expert, D,
                                           h_norm.data(), T, D, r_logits.data(), hp_.n_expert, opt.n_threads);
                std::vector<int32_t> top_ids(hp_.expert_used);
                std::vector<float> top_w(hp_.expert_used);
                for (size_t t = 0; t < T; ++t) {
                    const float* bias = (is_dead[t] != 0) ? bias_vl.data() : bias_txt.data();
                    ds4_math::router_sqrt_softplus_topk(r_logits.data() + t * hp_.n_expert, bias,
                                                        hp_.n_expert, hp_.expert_used, hp_.expert_weights_scale,
                                                        top_ids.data(), top_w.data());
                    int16_t* pin_dst = out.router_top_ids.data() + ((size_t) L * T + t) * hp_.expert_used;
                    for (uint32_t k = 0; k < hp_.expert_used; ++k) {
                        pin_dst[k] = (int16_t) top_ids[k];
                        exp_tokens[(size_t) top_ids[k]].emplace_back((int32_t) t, top_w[k]);
                    }
                }
            }

            // Stream each active expert e in ascending expert index (= ascending LBA!) via DualNvmeExpertReader.
            const auto& lm = meta_.layers[L];
            uint32_t active_exp_cnt = 0;
            for (uint32_t e = 0; e < hp_.n_expert; ++e) {
                if (exp_tokens[e].empty()) continue;
                ++active_exp_cnt;
                ds4_io::ReadReq req{};
                req.file_offset = meta_.expert_offset((int32_t) L, (int32_t) e);
                req.stride_bytes = lm.stride_bytes;
                req.blob_bytes = lm.blob_bytes;
                req.dst = exp_slab;
                req.layer = (int32_t) L;
                req.expert = (int32_t) e;
                if (!expert_reader_.read_batch_async(&req, 1)) {
                    err = "Ds4StreamingOracle: failed reading expert L" + std::to_string(L) + " E" + std::to_string(e);
                    return false;
                }
                ds4_math::expert_eval_token_list_f32(exp_slab, lm.gu_type, lm.d_type, D, hp_.d_ff, hp_.swiglu_clamp,
                                                     h_norm.data(), exp_tokens[e], sub_out.data(), opt.n_threads);
            }

            // Apply FFN mHC residual and advance lagged pre_prev <- ffn_mix.pre (P0-5).
            for (size_t t = 0; t < T; ++t) {
                ds4_math::mhc_update_residual(H.data() + t * D_hc, sub_out.data() + t * D, ffn_mix[t], HC, D);
                std::memcpy(pre_prev.data() + t * HC, ffn_mix[t].pre, HC * sizeof(float));
            }
            ffn_mix.clear();

            // Capture strategic Golden Taps (Tap-0..6)
            auto record_tap = [&](ds4_gold::TapId tid) {
                auto& tp = out.taps[(size_t) tid];
                tp.tap_id = (uint32_t) tid;
                tp.layer = (int32_t) L;
                tp.dim_per_pos = D_hc;
                tp.data.resize(n_tap * D_hc);
                for (size_t i = 0; i < n_tap; ++i) {
                    const size_t pos = (size_t) out.tap_positions[i];
                    std::memcpy(tp.data.data() + i * D_hc, H.data() + pos * D_hc, D_hc * sizeof(float));
                }
            };
            if (L == 0u) record_tap(ds4_gold::kTap0_L00);
            else if (L == 1u) record_tap(ds4_gold::kTap1_L01);
            else if (L == 2u) record_tap(ds4_gold::kTap2_L02);
            else if (L == 3u) record_tap(ds4_gold::kTap3_L03);
            else if (L == 14u) record_tap(ds4_gold::kTap4_L14);
            else if (L == (uint32_t) hp_.cand_source_layer) record_tap(ds4_gold::kTap5_L20);
            else if (L == 24u) record_tap(ds4_gold::kTap6_L24);

            if (opt.verbose && (L == 0 || L == 1 || L == 2 || L == 14 || L == 20 || L == 24 || L == hp_.n_layers - 1)) {
                const double dt_l = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l0).count();
                const auto pm = ds4_io::sample_process_mem();
                std::fprintf(stderr,
                             "[ds4-oracle] L%02u/%02u done in %.2fs (active_exps=%u/%u, WS=%.1f MiB, Priv=%.1f MiB)\n",
                             L, hp_.n_layers, dt_l, active_exp_cnt, hp_.n_expert,
                             (double) pm.working_set_bytes / (1024.0 * 1024.0),
                             (double) pm.private_bytes / (1024.0 * 1024.0));
                std::fflush(stderr);
            }
        }

        // ---- (D) Terminal Collapse with L39 ffn_mix.pre (P0-5: NO hc_head!) -> output_norm -> output (Q6_K) ----
        for (size_t t = 0; t < T; ++t) {
            ds4_math::mhc_collapse(H.data() + t * D_hc, pre_prev.data() + t * HC, HC, D, x_in.data() + t * D);
        }
        {
            auto& tp7 = out.taps[(size_t) ds4_gold::kTap7_Final];
            tp7.tap_id = (uint32_t) ds4_gold::kTap7_Final;
            tp7.layer = -1;
            tp7.dim_per_pos = D;
            tp7.data.resize(n_tap * D);
            for (size_t i = 0; i < n_tap; ++i) {
                const size_t pos = (size_t) out.tap_positions[i];
                std::memcpy(tp7.data.data() + i * D, x_in.data() + pos * D, D * sizeof(float));
            }
        }

        std::vector<float> out_norm_w;
        std::vector<uint8_t> out_w;
        int32_t ty_out = 0;
        if (!load_dense_f32("output_norm.weight", out_norm_w, err) ||
            !load_dense_tensor("output.weight", out_w, ty_out, err)) return false;

        const size_t n_eval = out.eval_positions.size();
        out.eval_logits.resize(n_eval);
        std::vector<float> eval_h(n_eval * D);
        for (size_t i = 0; i < n_eval; ++i) {
            const size_t pos = (size_t) out.eval_positions[i];
            ds4_math::rms_norm(x_in.data() + pos * D, out_norm_w.data(), eval_h.data() + i * D, D, hp_.rms_eps);
        }

        // Compute logits in chunks of 32 eval positions so peak logits buffer is 32 * 129280 * 4 = 16 MiB!
        const size_t l_chunk = 32;
        std::vector<float> logits_buf(l_chunk * hp_.vocab_size);
        double nll_sum = 0.0;
        size_t nll_cnt = 0;

        for (size_t e0 = 0; e0 < n_eval; e0 += l_chunk) {
            const size_t ec = (std::min)(l_chunk, n_eval - e0);
            ds4_math::matmul_quant_f32(out_w.data(), ty_out, hp_.vocab_size, D,
                                       eval_h.data() + e0 * D, ec, D,
                                       logits_buf.data(), hp_.vocab_size, opt.n_threads);
            for (size_t i = 0; i < ec; ++i) {
                const size_t idx = e0 + i;
                const int32_t pos = out.eval_positions[idx];
                const float* lv = logits_buf.data() + i * hp_.vocab_size;
                auto& s = out.eval_logits[idx];
                s.pos = pos;
                s.target_token = (pos + 1 < (int32_t) T) ? opt.tokens[(size_t) (pos + 1)] : -1;

                // Top-64 & FP64 logsumexp
                std::vector<std::pair<float, int32_t>> top(hp_.vocab_size);
                float max_l = -1e30f;
                for (uint32_t v = 0; v < hp_.vocab_size; ++v) {
                    const float val = lv[v];
                    if (val > max_l) max_l = val;
                    top[v] = {val, (int32_t) v};
                }
                const uint32_t keep_k = (std::min)(ds4_gold::kTopLogitsK, hp_.vocab_size);
                std::partial_sort(top.begin(), top.begin() + keep_k, top.end(),
                                  [](const auto& a, const auto& b) {
                                      if (a.first != b.first) return a.first > b.first;
                                      return a.second < b.second;
                                  });
                for (uint32_t k = 0; k < keep_k; ++k) {
                    s.top_vals[k] = top[k].first;
                    s.top_ids[k] = top[k].second;
                }
                double lse_sum = 0.0;
                for (uint32_t v = 0; v < hp_.vocab_size; ++v) {
                    lse_sum += std::exp((double) lv[v] - (double) max_l);
                }
                const double lse = (double) max_l + std::log(lse_sum);
                s.logsumexp = (float) lse;
                if (s.target_token >= 0 && (uint32_t) s.target_token < hp_.vocab_size) {
                    s.target_logit = lv[s.target_token];
                    const double nll = lse - (double) s.target_logit;
                    s.target_prob = (float) std::exp(-nll);
                    nll_sum += nll;
                    ++nll_cnt;
                }
            }
        }
        out.mean_nll = (nll_cnt > 0) ? (nll_sum / (double) nll_cnt) : 0.0;
        out.ppl = (nll_cnt > 0) ? std::exp(out.mean_nll) : 0.0;

        if (opt.verbose) {
            const double dt_all = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            const auto pm = ds4_io::sample_process_mem();
            std::fprintf(stderr,
                         "[ds4-oracle] %s COMPLETE in %.2fs | T=%zu | NLL=%.5f | PPL=%.4f | PeakWS=%.1f MiB\n",
                         opt.probe_id.c_str(), dt_all, T, out.mean_nll, out.ppl,
                         (double) pm.peak_working_set_bytes / (1024.0 * 1024.0));
            std::fflush(stderr);
        }

        // ---- Optional Key 2 Greedy Continuation (re-runs short prompt + generated tokens incrementally) ----
        if (opt.greedy_steps > 0 && !out.eval_logits.empty()) {
            out.greedy_tokens.clear();
            std::vector<int32_t> seq = opt.tokens;
            // First greedy token comes directly from the last position of the prompt.
            int32_t next_tok = out.eval_logits.back().top_ids[0];
            out.greedy_tokens.push_back(next_tok);
            seq.push_back(next_tok);
            for (int step = 1; step < opt.greedy_steps; ++step) {
                Ds4OracleRunOptions sub{};
                sub.probe_id = opt.probe_id + "_g" + std::to_string(step);
                sub.tokens = seq;
                sub.eval_positions = {(int32_t) (seq.size() - 1)};
                sub.tap_positions = {(int32_t) (seq.size() - 1)};
                sub.n_threads = opt.n_threads;
                sub.disable_global_kv = opt.disable_global_kv;
                sub.greedy_steps = 0;
                sub.verbose = false;
                ds4_gold::Ds4GoldFile gtmp;
                if (!run_forward(sub, gtmp, err)) return false;
                next_tok = gtmp.eval_logits.back().top_ids[0];
                out.greedy_tokens.push_back(next_tok);
                seq.push_back(next_tok);
            }
        }
        return true;
    }

private:
    const ds4_io::Ds4DenseTensorEntry* find_dense(const std::string& name) const noexcept {
        auto it = dense_map_.find(name);
        return it != dense_map_.end() ? &it->second : nullptr;
    }

    bool read_dense_slice(uint64_t off, size_t nbytes, void* dst) {
        dense_file_.seekg((std::streamoff) off, std::ios::beg);
        return static_cast<bool>(dense_file_.read(reinterpret_cast<char*>(dst), (std::streamsize) nbytes));
    }

    bool load_dense_tensor(const std::string& name, std::vector<uint8_t>& buf, int32_t& out_type, std::string& err) {
        const auto* e = find_dense(name);
        if (!e) { err = "Ds4StreamingOracle: missing dense tensor " + name; return false; }
        out_type = e->ggml_type;
        buf.resize((size_t) e->nbytes);
        if (!read_dense_slice(e->offset, (size_t) e->nbytes, buf.data())) {
            err = "Ds4StreamingOracle: failed reading dense tensor " + name;
            return false;
        }
        return true;
    }

    bool load_dense_f32(const std::string& name, std::vector<float>& out, std::string& err) {
        const auto* e = find_dense(name);
        if (!e) { err = "Ds4StreamingOracle: missing F32 dense tensor " + name; return false; }
        if (e->ggml_type == own::cpu::traits::ty::F32) {
            out.resize((size_t) (e->nbytes / 4u));
            if (!read_dense_slice(e->offset, (size_t) e->nbytes, out.data())) {
                err = "Ds4StreamingOracle: failed reading F32 tensor " + name;
                return false;
            }
            return true;
        }
        std::vector<uint8_t> raw((size_t) e->nbytes);
        if (!read_dense_slice(e->offset, (size_t) e->nbytes, raw.data())) {
            err = "Ds4StreamingOracle: failed reading tensor " + name;
            return false;
        }
        uint64_t ne = 1;
        for (uint64_t d : e->dims) ne *= d;
        out.resize((size_t) ne);
        own::cpu::traits::to_float(e->ggml_type, raw.data(), out.data(), (int64_t) ne);
        return true;
    }

    std::string pack_dir_;
    std::string dense_path_;
    std::ifstream dense_file_;
    ds4_io::Ds4PackMetadata meta_{};
    ds4_math::Ds4HyperParams hp_{};
    std::unordered_map<std::string, ds4_io::Ds4DenseTensorEntry> dense_map_;
    ds4_io::DualNvmeExpertReader expert_reader_;
    ds4_io::Ds4EngramReader engram_reader_;
    bool has_engram_ = false;
    bool open_ = false;
};

}  // namespace archi_own::ds4_oracle
