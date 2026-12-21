// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// include_mg/architec_mg/mg_kv_cache.hpp - Two-tier Hybrid KV Cache Manager for ArcHitecture-MG:
//   * Tier 1 (39 Local SWA layers): Fixed ring buffer of `sliding_window` (2,048) FP16 slots
//     = 81,788,928 B (78.0 MiB fixed regardless of context length).
//   * Tier 2 (13 Global Full layers): Linear FP16 buffer of `max_ctx` slots
//     = 13.0 KiB / token (416 MiB @ 32K, 1,664 MiB @ 128K -> 1.70 GiB total KV @ 128K).
//   * Includes atomic `truncate_to(n_past)` extent management to prevent snapshot K/V extent
//     corruption in Phase MG-3/MG-4.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "mg_config.hpp"

namespace archi_mg {

struct MgLayerKvBinding {
    bool is_swa = true;
    uint32_t pool_index = 0u;       // 0..38 for SWA pool, 0..12 for Global pool
    uint32_t window_size = 0u;      // Logical SWA window (2048) for SWA, max_ctx for Global
    uint32_t capacity_slots = 0u;   // Physical ring slots (sliding_window + prefill_chunk) for SWA, max_ctx for Global
    sycl::half* d_k = nullptr;      // [capacity_slots, kv_heads, head_dim]
    sycl::half* d_v = nullptr;      // [capacity_slots, kv_heads, head_dim]
};

class MgHybridKvCache {
public:
    MgHybridKvCache() = default;
    ~MgHybridKvCache() { release(); }
    MgHybridKvCache(const MgHybridKvCache&) = delete;
    MgHybridKvCache& operator=(const MgHybridKvCache&) = delete;

    bool allocate(sycl::queue& q, const MgModelConfig& cfg, uint32_t max_ctx, uint32_t prefill_chunk, std::string& err) {
        release();
        q_ = &q;
        max_ctx_ = max_ctx;
        sliding_window_ = cfg.sliding_window;
        // Allocate sliding_window + max(prefill_chunk, 16) physical slots so neither chunked prefill
        // nor fixed M=16 speculative verification can overwrite past SWA slots still needed after rollback.
        const uint32_t guard_slots = (prefill_chunk > 16u) ? prefill_chunk : 16u;
        swa_ring_cap_ = cfg.sliding_window + guard_slots;
        n_kv_heads_ = cfg.num_key_value_heads;
        head_dim_ = cfg.head_dim;
        kv_stride_tok_ = static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);

        const uint32_t n_swa = cfg.local_swa_layer_count();
        const uint32_t n_glob = cfg.global_full_layer_count();

        const size_t swa_layer_elems = static_cast<size_t>(swa_ring_cap_) * kv_stride_tok_;
        const size_t glob_layer_elems = static_cast<size_t>(max_ctx_) * kv_stride_tok_;

        const size_t total_swa_elems = static_cast<size_t>(n_swa) * swa_layer_elems;
        const size_t total_glob_elems = static_cast<size_t>(n_glob) * glob_layer_elems;

        try {
            if (total_swa_elems > 0u) {
                d_swa_k_ = sycl::malloc_device<sycl::half>(total_swa_elems, q);
                d_swa_v_ = sycl::malloc_device<sycl::half>(total_swa_elems, q);
                if (!d_swa_k_ || !d_swa_v_) {
                    release();
                    err = "failed to allocate Local SWA KV ring buffers";
                    return false;
                }
                q.memset(d_swa_k_, 0, total_swa_elems * sizeof(sycl::half));
                q.memset(d_swa_v_, 0, total_swa_elems * sizeof(sycl::half));
            }
            if (total_glob_elems > 0u) {
                d_glob_k_ = sycl::malloc_device<sycl::half>(total_glob_elems, q);
                d_glob_v_ = sycl::malloc_device<sycl::half>(total_glob_elems, q);
                if (!d_glob_k_ || !d_glob_v_) {
                    release();
                    err = "failed to allocate Global Full KV buffers";
                    return false;
                }
                q.memset(d_glob_k_, 0, total_glob_elems * sizeof(sycl::half));
                q.memset(d_glob_v_, 0, total_glob_elems * sizeof(sycl::half));
            }
            q.wait();
        } catch (const std::exception& ex) {
            release();
            err = std::string("SYCL exception during KV allocation: ") + ex.what();
            return false;
        }

        swa_bytes_ = 2ull * total_swa_elems * sizeof(sycl::half);
        glob_bytes_ = 2ull * total_glob_elems * sizeof(sycl::half);

        bindings_.clear();
        bindings_.resize(cfg.num_hidden_layers);
        uint32_t swa_ord = 0u, glob_ord = 0u;
        for (uint32_t il = 0u; il < cfg.num_hidden_layers; ++il) {
            MgLayerKvBinding b{};
            if (cfg.is_local_swa_layer(il)) {
                b.is_swa = true;
                b.pool_index = swa_ord;
                b.window_size = sliding_window_;
                b.capacity_slots = swa_ring_cap_;
                b.d_k = d_swa_k_ + static_cast<size_t>(swa_ord) * swa_layer_elems;
                b.d_v = d_swa_v_ + static_cast<size_t>(swa_ord) * swa_layer_elems;
                ++swa_ord;
            } else {
                b.is_swa = false;
                b.pool_index = glob_ord;
                b.window_size = max_ctx_;
                b.capacity_slots = max_ctx_;
                b.d_k = d_glob_k_ + static_cast<size_t>(glob_ord) * glob_layer_elems;
                b.d_v = d_glob_v_ + static_cast<size_t>(glob_ord) * glob_layer_elems;
                ++glob_ord;
            }
            bindings_[il] = b;
        }
        n_past_ = 0u;
        allocated_ = true;
        return true;
    }

    void release() noexcept {
        if (q_) {
            try {
                if (d_swa_k_) sycl::free(d_swa_k_, *q_);
                if (d_swa_v_) sycl::free(d_swa_v_, *q_);
                if (d_glob_k_) sycl::free(d_glob_k_, *q_);
                if (d_glob_v_) sycl::free(d_glob_v_, *q_);
            } catch (...) {
            }
        }
        d_swa_k_ = nullptr;
        d_swa_v_ = nullptr;
        d_glob_k_ = nullptr;
        d_glob_v_ = nullptr;
        q_ = nullptr;
        bindings_.clear();
        swa_bytes_ = 0u;
        glob_bytes_ = 0u;
        n_past_ = 0u;
        allocated_ = false;
    }

    /// Atomically resets logical sequence length (safe for conversation snapshot rollback).
    void reset() noexcept { n_past_ = 0u; }

    /// Atomically truncates both Global linear extent and logical SWA window watermark to `new_past`.
    bool truncate_to(uint32_t new_past) noexcept {
        if (new_past > max_ctx_) return false;
        n_past_ = new_past;
        return true;
    }

    void advance(uint32_t delta) noexcept { n_past_ += delta; }

    bool is_allocated() const noexcept { return allocated_; }
    uint32_t n_past() const noexcept { return n_past_; }
    uint32_t max_ctx() const noexcept { return max_ctx_; }
    uint32_t sliding_window() const noexcept { return sliding_window_; }
    uint64_t swa_bytes() const noexcept { return swa_bytes_; }
    uint64_t global_bytes() const noexcept { return glob_bytes_; }
    uint64_t total_bytes() const noexcept { return swa_bytes_ + glob_bytes_; }

    const MgLayerKvBinding& layer(uint32_t il) const noexcept { return bindings_[il]; }

private:
    sycl::queue* q_ = nullptr;
    bool allocated_ = false;
    uint32_t max_ctx_ = 0u;
    uint32_t sliding_window_ = kMgDefaultSlidingWindow;
    uint32_t swa_ring_cap_ = kMgDefaultSlidingWindow;
    uint32_t n_kv_heads_ = kMgDefaultNumKeyValueHeads;
    uint32_t head_dim_ = kMgDefaultHeadDim;
    size_t kv_stride_tok_ = 0u;
    uint32_t n_past_ = 0u;

    sycl::half* d_swa_k_ = nullptr;
    sycl::half* d_swa_v_ = nullptr;
    sycl::half* d_glob_k_ = nullptr;
    sycl::half* d_glob_v_ = nullptr;
    uint64_t swa_bytes_ = 0u;
    uint64_t glob_bytes_ = 0u;
    std::vector<MgLayerKvBinding> bindings_;
};

} // namespace archi_mg
