// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#define ARCHI_OWN_SPIN_PAUSE() _mm_pause()
#define ARCHI_OWN_SFENCE() _mm_sfence()
#else
#define ARCHI_OWN_SPIN_PAUSE() ((void) 0)
#define ARCHI_OWN_SFENCE() ((void) 0)
#endif

namespace archi_own::layer_layout_b70 {

// ================================ ALIGNMENT & CURSOR ================================

inline uint64_t align_up16(uint64_t n) {
    return (n + 15) & ~15ull;
}

/// ArcHitecture M8-1: ARCHI_M8_QSA_POOLED_BF16 (M8-2: default ON, =0 turns it off) keeps a BF16 mirror of every QSA layer's pooled indexer keys
/// (+ pooled_rows * idx_dim * 2 bytes a layer).  Read once; the plan's size and the carve must agree, so both ask here.
inline bool m8_pooled_bf16_enabled() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M8_QSA_POOLED_BF16");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline uint64_t align_up(uint64_t n, uint64_t a) {
    return (n + a - 1) / a * a;
}

/// One cursor over an arena, matching `Cursor` in layer.cpp so every region is 16-byte aligned.
struct LayoutCursor {
    uint8_t* p = nullptr;
    uint64_t used = 0;

    template <typename T>
    T* take(uint64_t count) {
        T* r = reinterpret_cast<T*>(p + used);
        used = align_up16(used + count * sizeof(T));
        return r;
    }

    uint8_t* take_bytes(uint64_t n) {
        uint8_t* r = p + used;
        used = align_up16(used + n);
        return r;
    }

    uint64_t reserve_bytes(uint64_t n) {
        const uint64_t off = used;
        used = align_up16(used + n);
        return off;
    }

    template <typename T>
    uint64_t reserve(uint64_t count) {
        return reserve_bytes(count * sizeof(T));
    }
};

// ================================ GEOMETRY & KERNEL OPS ================================

/// Plain geometry fields matching `ModelGeometry`.
struct LayerGeometry {
    int64_t n_embd = 0;
    int64_t n_ff = 0;
    int64_t n_layers = 0;
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    int64_t n_expert = 0;
    int64_t hc = 0;
    int64_t hc_lr = 0;

    int64_t ssm_conv_channels = 0;
    int64_t ssm_value_dim = 0;
    int64_t ssm_v_heads = 0;
    int64_t ssm_state_size = 0;
    int64_t ssm_d_conv = 0;

    int64_t idx_q_heads = 0;
    int64_t idx_key_dim = 0;
    int64_t qsa_interval = 0;

    bool is_qsa_layer(int64_t layer) const {
        return qsa_interval > 0 && layer >= 0 && (layer % qsa_interval) == (qsa_interval - 1);
    }

    int64_t n_qsa_layers() const {
        return qsa_interval > 0 ? (n_layers / qsa_interval) : 0;
    }
};

/// Plain shape fields matching `QsaShapes`.
struct QsaLayoutShapes {
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    int64_t idx_n_head = 0;
    int64_t idx_dim = 0;
    int64_t n_rot = 0;
    int64_t idx_block = 0;
    int64_t idx_top_k = 0;
    int64_t page_size = 0;
};

inline QsaLayoutShapes resolve_qsa_shapes(const LayerGeometry& g, const QsaLayoutShapes& base_shapes) {
    QsaLayoutShapes s = base_shapes;
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    return s;
}

/// Kernel sizing callbacks injected by value (no strata/* headers).
struct BufferKernelOps {
    uint64_t (*q8k_bytes)(int64_t n, void* ctx) = nullptr;
    uint64_t (*shared_expert_scratch_bytes)(int64_t n_ff, void* ctx) = nullptr;
    uint64_t (*gr_workspace_bytes)(int64_t n_embd, int64_t hc, int64_t hc_lr, void* ctx) = nullptr;
    void* ctx = nullptr;
};

/// QSA kernel sizing callbacks injected by value (no strata/* headers).
struct QsaKernelOps {
    uint64_t (*q8k_bytes)(int64_t n, void* ctx) = nullptr;
    int64_t (*qsa_selection_width)(int64_t max_cells_cap, const QsaLayoutShapes& s, void* ctx) = nullptr;
    uint64_t (*qsa_decode_attn_scratch_floats)(int64_t cap, const QsaLayoutShapes& s, void* ctx) = nullptr;
    uint64_t (*kv_stream_map_bytes)(int64_t slots, void* ctx) = nullptr;
    uint64_t (*kv_q4_bytes_per_head)(int head_dim, void* ctx) = nullptr;
    uint64_t (*kv_q4_bytes_per_cell)(const QsaLayoutShapes& s, void* ctx) = nullptr;
    uint64_t (*kv_q8_bytes_per_cell)(const QsaLayoutShapes& s, void* ctx) = nullptr;
    uint64_t (*qsa_step_bytes)(void* ctx) = nullptr;
    int64_t topk_max_cells = 0;
    int64_t kv_q8_group = 32;
    void* ctx = nullptr;
};

namespace detail {

inline uint64_t call_q8k_bytes(uint64_t (*fn)(int64_t, void*), void* ctx, int64_t n) {
    if (fn != nullptr) return fn(n, ctx);
    return static_cast<uint64_t>(n / 256) * 292ull;
}

}  // namespace detail

// ================================ BUFFER LAYOUTS ================================

/// Layout of GDN per-layer scratch + state buffers (layer.cpp L190-224).
struct GdnBuffersLayout {
    uint64_t x_q8k = 0;
    uint64_t x_q8_0 = 0;
    uint64_t x_bf16 = 0;
    uint64_t qkv = 0;
    uint64_t conv_out = 0;
    uint64_t h = 0;
    uint64_t alpha = 0;
    uint64_t beta = 0;
    uint64_t gate = 0;
    uint64_t o = 0;
    uint64_t z = 0;
    uint64_t y = 0;
    uint64_t y_q8k = 0;
    uint64_t y_q8_0 = 0;
    uint64_t state = 0;
    uint64_t conv_state = 0;

    uint64_t state_bytes = 0;
    uint64_t conv_state_bytes = 0;
    uint64_t total_bytes = 0;
};

inline GdnBuffersLayout compute_gdn_buffers_layout(const LayerGeometry& g, BufferKernelOps ops) {
    const int64_t C = g.ssm_conv_channels;
    const int64_t V = g.ssm_value_dim;
    const uint64_t parts[16] = {
        detail::call_q8k_bytes(ops.q8k_bytes, ops.ctx, g.n_embd),
        static_cast<uint64_t>(g.n_embd / 32) * 34,
        static_cast<uint64_t>(g.n_embd) * 2,
        static_cast<uint64_t>(C) * 4,
        static_cast<uint64_t>(C) * 4,
        static_cast<uint64_t>(C) * 4,
        static_cast<uint64_t>(g.ssm_v_heads) * 4,
        static_cast<uint64_t>(g.ssm_v_heads) * 4,
        static_cast<uint64_t>(g.ssm_v_heads) * 4,
        static_cast<uint64_t>(g.ssm_v_heads) * static_cast<uint64_t>(g.ssm_state_size) * 4,
        static_cast<uint64_t>(V) * 4,
        static_cast<uint64_t>(V) * 4,
        detail::call_q8k_bytes(ops.q8k_bytes, ops.ctx, V),
        static_cast<uint64_t>(V / 32) * 34,
        static_cast<uint64_t>(g.ssm_state_size) * static_cast<uint64_t>(g.ssm_v_heads) *
            static_cast<uint64_t>(g.ssm_state_size) * 4,
        static_cast<uint64_t>(C) * static_cast<uint64_t>(g.ssm_d_conv - 1) * 4,
    };

    uint64_t offs[16] = {};
    uint64_t total = 0;
    for (int i = 0; i < 16; ++i) {
        offs[i] = total;
        const uint64_t al = (parts[i] + 15) & ~static_cast<uint64_t>(15);
        total += al;
    }

    GdnBuffersLayout out{};
    out.x_q8k = offs[0];
    out.x_q8_0 = offs[1];
    out.x_bf16 = offs[2];
    out.qkv = offs[3];
    out.conv_out = offs[4];
    out.h = offs[5];
    out.alpha = offs[6];
    out.beta = offs[7];
    out.gate = offs[8];
    out.o = offs[9];
    out.z = offs[10];
    out.y = offs[11];
    out.y_q8k = offs[12];
    out.y_q8_0 = offs[13];
    out.state = offs[14];
    out.conv_state = offs[15];
    out.state_bytes = parts[14];
    out.conv_state_bytes = parts[15];
    out.total_bytes = total;
    return out;
}

/// Layout of MoE routing + shared-expert scratch buffers (layer.cpp L341-360).
struct MoeBuffersLayout {
    uint64_t x_bf16 = 0;
    uint64_t x_f16 = 0;
    uint64_t logits = 0;
    uint64_t ids = 0;
    uint64_t weights = 0;
    uint64_t shared = 0;
    uint64_t sh_scratch = 0;
    uint64_t x_q8_0 = 0;
    uint64_t x_q8k = 0;

    uint64_t sh_scratch_bytes = 0;
    uint64_t total_bytes = 0;
};

inline MoeBuffersLayout compute_moe_buffers_layout(const LayerGeometry& g, int64_t k, BufferKernelOps ops) {
    const uint64_t sh_bytes = ops.shared_expert_scratch_bytes != nullptr
                                  ? ops.shared_expert_scratch_bytes(g.n_ff, ops.ctx)
                                  : 0;
    const uint64_t parts[9] = {
        static_cast<uint64_t>(g.n_embd) * 2,
        static_cast<uint64_t>(g.n_embd) * 2,
        static_cast<uint64_t>(g.n_expert) * 4,
        static_cast<uint64_t>(k) * 4,
        static_cast<uint64_t>(k) * 4,
        static_cast<uint64_t>(g.n_embd) * 4,
        sh_bytes,
        static_cast<uint64_t>(g.n_embd / 32) * 34,
        detail::call_q8k_bytes(ops.q8k_bytes, ops.ctx, g.n_embd),
    };

    uint64_t offs[9] = {};
    uint64_t total = 0;
    for (int i = 0; i < 9; ++i) {
        offs[i] = total;
        const uint64_t al = (parts[i] + 15) & ~static_cast<uint64_t>(15);
        total += al;
    }

    MoeBuffersLayout out{};
    out.x_bf16 = offs[0];
    out.x_f16 = offs[1];
    out.logits = offs[2];
    out.ids = offs[3];
    out.weights = offs[4];
    out.shared = offs[5];
    out.sh_scratch = offs[6];
    out.x_q8_0 = offs[7];
    out.x_q8k = offs[8];
    out.sh_scratch_bytes = sh_bytes;
    out.total_bytes = total;
    return out;
}

/// Layout of QSA scratch buffers (layer.cpp L896-909).
struct QsaBuffersLayout {
    uint64_t x_q8k = 0;
    uint64_t x_q8_0 = 0;
    uint64_t x_bf16 = 0;
    uint64_t q_full = 0;
    uint64_t qcur = 0;
    uint64_t kcur = 0;
    uint64_t vcur = 0;
    uint64_t idx_raw = 0;
    uint64_t q_idx = 0;
    uint64_t cell_scores = 0;
    uint64_t ids = 0;
    uint64_t k_scratch = 0;
    uint64_t v_scratch = 0;
    uint64_t attn = 0;
    uint64_t attn16 = 0;
    uint64_t attn32 = 0;
    uint64_t attn_q8k = 0;
    uint64_t attn_scratch = 0;

    int64_t selection_cap = 0;
    uint64_t attn_scratch_floats = 0;
    uint64_t init_used_bytes = 0;  // matches qsa_buffers_init() return value (c.used)
    uint64_t alloc_bytes = 0;      // matches qsa_buffers_bytes() return value (align_up16(n) + 256)
};

inline QsaBuffersLayout compute_qsa_buffers_layout(const LayerGeometry& g,
                                                   int64_t max_cells,
                                                   const QsaLayoutShapes& base_shapes,
                                                   QsaKernelOps ops) {
    const QsaLayoutShapes s = resolve_qsa_shapes(g, base_shapes);
    const int64_t cap = ops.qsa_selection_width != nullptr
                            ? ops.qsa_selection_width(ops.topk_max_cells, s, ops.ctx)
                            : 0;
    const uint64_t x_q8k_sz = detail::call_q8k_bytes(ops.q8k_bytes, ops.ctx, g.n_embd);
    const uint64_t x_q8_0_sz = static_cast<uint64_t>(g.n_embd / 32) * 34;
    const uint64_t attn_q8k_sz = detail::call_q8k_bytes(ops.q8k_bytes, ops.ctx, g.n_head * g.head_dim);
    const uint64_t scratch_floats = ops.qsa_decode_attn_scratch_floats != nullptr
                                        ? ops.qsa_decode_attn_scratch_floats(cap, s, ops.ctx)
                                        : 0;

    uint64_t n = 0;
    n += x_q8k_sz;
    n += x_q8_0_sz;
    n += static_cast<uint64_t>(g.n_embd) * 2;
    n += static_cast<uint64_t>(g.n_head) * 2 * static_cast<uint64_t>(g.head_dim) * 4;
    n += static_cast<uint64_t>(g.n_head) * static_cast<uint64_t>(g.head_dim) * 4;
    n += static_cast<uint64_t>(g.n_head_kv) * static_cast<uint64_t>(g.head_dim) * 4 * 2;
    n += static_cast<uint64_t>(g.idx_key_dim) * 4;
    n += static_cast<uint64_t>(g.idx_q_heads) * static_cast<uint64_t>(g.idx_key_dim) * 4;
    n += static_cast<uint64_t>(max_cells) * 4;
    n += static_cast<uint64_t>(cap) * 4;
    n += static_cast<uint64_t>(cap) * static_cast<uint64_t>(g.n_head_kv) * static_cast<uint64_t>(g.head_dim) * 2 * 2;
    n += static_cast<uint64_t>(g.n_head) * static_cast<uint64_t>(g.head_dim) * 4;
    n += static_cast<uint64_t>(g.n_head) * static_cast<uint64_t>(g.head_dim) * 2;
    n += static_cast<uint64_t>(g.n_head) * static_cast<uint64_t>(g.head_dim) * 4;
    n += attn_q8k_sz;
    n += scratch_floats * 4 + 16;

    LayoutCursor c{};
    QsaBuffersLayout out{};
    out.x_q8k = c.reserve_bytes(x_q8k_sz);
    out.x_q8_0 = c.reserve_bytes(x_q8_0_sz);
    out.x_bf16 = c.reserve<uint16_t>(static_cast<uint64_t>(g.n_embd));
    out.q_full = c.reserve<float>(static_cast<uint64_t>(g.n_head) * 2 * static_cast<uint64_t>(g.head_dim));
    out.qcur = c.reserve<float>(static_cast<uint64_t>(g.n_head) * static_cast<uint64_t>(g.head_dim));
    out.kcur = c.reserve<float>(static_cast<uint64_t>(g.n_head_kv) * static_cast<uint64_t>(g.head_dim));
    out.vcur = c.reserve<float>(static_cast<uint64_t>(g.n_head_kv) * static_cast<uint64_t>(g.head_dim));
    out.idx_raw = c.reserve<float>(static_cast<uint64_t>(g.idx_key_dim));
    out.q_idx = c.reserve<float>(static_cast<uint64_t>(g.idx_q_heads) * static_cast<uint64_t>(g.idx_key_dim));
    out.cell_scores = c.reserve<float>(static_cast<uint64_t>(max_cells));
    out.ids = c.reserve<int32_t>(static_cast<uint64_t>(cap));
    out.k_scratch = c.reserve<uint16_t>(static_cast<uint64_t>(cap) * static_cast<uint64_t>(g.n_head_kv) *
                                        static_cast<uint64_t>(g.head_dim));
    out.v_scratch = c.reserve<uint16_t>(static_cast<uint64_t>(cap) * static_cast<uint64_t>(g.n_head_kv) *
                                        static_cast<uint64_t>(g.head_dim));
    out.attn = c.reserve<float>(static_cast<uint64_t>(g.n_head) * static_cast<uint64_t>(g.head_dim));
    out.attn16 = c.reserve<uint16_t>(static_cast<uint64_t>(g.n_head) * static_cast<uint64_t>(g.head_dim));
    out.attn32 = c.reserve<float>(static_cast<uint64_t>(g.n_head) * static_cast<uint64_t>(g.head_dim));
    out.attn_q8k = c.reserve_bytes(attn_q8k_sz);
    out.attn_scratch = c.reserve<float>(scratch_floats);

    out.selection_cap = cap;
    out.attn_scratch_floats = scratch_floats;
    out.init_used_bytes = c.used;
    out.alloc_bytes = align_up16(n) + 256;
    return out;
}

/// Layout of whole-block buffers (layer.cpp L1269-1282).
struct BlockBuffersLayout {
    uint64_t R = 0;
    uint64_t mixed = 0;
    uint64_t block_out = 0;
    uint64_t inject = 0;
    uint64_t inject2 = 0;
    uint64_t gr_rs = 0;
    uint64_t head_q8k = 0;
    uint64_t gr_workspace = 0;

    uint64_t gr_workspace_bytes = 0;
    uint64_t init_used_bytes = 0;  // matches block_buffers_init() return value (c.used)
    uint64_t alloc_bytes = 0;      // matches block_buffers_bytes() return value (align_up16(n) + 256)
};

inline BlockBuffersLayout compute_block_buffers_layout(const LayerGeometry& g, BufferKernelOps ops) {
    const uint64_t head_q8k_sz = detail::call_q8k_bytes(ops.q8k_bytes, ops.ctx, g.n_embd);
    const uint64_t gr_ws_sz = ops.gr_workspace_bytes != nullptr
                                  ? ops.gr_workspace_bytes(g.n_embd, g.hc, g.hc_lr, ops.ctx)
                                  : 0;

    uint64_t n = 0;
    n += static_cast<uint64_t>(g.hc) * static_cast<uint64_t>(g.n_embd) * 4;
    n += static_cast<uint64_t>(g.n_embd) * 4;
    n += static_cast<uint64_t>(g.n_embd) * 4;
    n += static_cast<uint64_t>(g.hc) * 4;
    n += static_cast<uint64_t>(g.hc) * 4 * 2 + 32;
    n += head_q8k_sz;
    n += gr_ws_sz;

    LayoutCursor c{};
    BlockBuffersLayout out{};
    out.R = c.reserve<float>(static_cast<uint64_t>(g.hc) * static_cast<uint64_t>(g.n_embd));
    out.mixed = c.reserve<float>(static_cast<uint64_t>(g.n_embd));
    out.block_out = c.reserve<float>(static_cast<uint64_t>(g.n_embd));
    out.inject = c.reserve<float>(static_cast<uint64_t>(g.hc));
    out.inject2 = c.reserve<float>(static_cast<uint64_t>(g.hc));
    out.gr_rs = c.reserve<float>(static_cast<uint64_t>(g.hc));
    out.head_q8k = c.reserve_bytes(head_q8k_sz);
    out.gr_workspace = c.reserve_bytes(gr_ws_sz);

    out.gr_workspace_bytes = gr_ws_sz;
    out.init_used_bytes = c.used;
    out.alloc_bytes = align_up16(n) + 256;
    return out;
}

// ================================ KV PLAN & VERIFY COMPATIBILITY ================================

struct QsaKvPlanConfig {
    int64_t max_cells = 0;
    int64_t ring_cells = 0;
    int64_t kv_resident = 0;
    int64_t kv_resident_min = 20480;
    bool ring_off = false;
    bool main_off = false;
    bool kv_elastic = false;
    bool kv_hybrid = false;
    bool kv_int8 = false;
    bool kv_q4 = false;
    bool with_rope = true;
    int64_t pooled_rows_override = -1;
};

struct QsaKvPlanResult {
    int mode = 0;
    int64_t pages = 0;
    int64_t slots = 0;
    int64_t pooled_rows = 0;
    uint64_t pool_bytes = 0;
    uint64_t state_bytes = 0;
};

inline uint64_t compute_kv_pool_bytes(const QsaLayoutShapes& s,
                                      int64_t pages,
                                      bool hybrid,
                                      bool int8_kv,
                                      bool kv_q4,
                                      QsaKernelOps ops) {
    if (hybrid) {
        const uint64_t rows = static_cast<uint64_t>(pages) * static_cast<uint64_t>(s.page_size) *
                              static_cast<uint64_t>(s.n_head_kv);
        const uint64_t q4_per_head = ops.kv_q4_bytes_per_head != nullptr
                                         ? ops.kv_q4_bytes_per_head(static_cast<int>(s.head_dim), ops.ctx)
                                         : 0;
        return rows * static_cast<uint64_t>(s.head_dim) +
               rows * static_cast<uint64_t>(s.head_dim / ops.kv_q8_group) * 2 +
               rows * q4_per_head + 64;
    }
    if (kv_q4) {
        const uint64_t per_cell = ops.kv_q4_bytes_per_cell != nullptr
                                      ? ops.kv_q4_bytes_per_cell(s, ops.ctx)
                                      : 0;
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(s.page_size) * per_cell + 64;
    }
    if (int8_kv) {
        const uint64_t per_cell = ops.kv_q8_bytes_per_cell != nullptr
                                      ? ops.kv_q8_bytes_per_cell(s, ops.ctx)
                                      : 0;
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(s.page_size) * per_cell + 64;
    }
    return static_cast<uint64_t>(pages) * static_cast<uint64_t>(s.n_head_kv) *
           static_cast<uint64_t>(s.page_size) * static_cast<uint64_t>(s.head_dim) * 2 * 2;
}

inline QsaKvPlanResult compute_qsa_kv_plan(const LayerGeometry& g,
                                           const QsaLayoutShapes& base_shapes,
                                           const QsaKvPlanConfig& cfg,
                                           QsaKernelOps ops) {
    const QsaLayoutShapes s = resolve_qsa_shapes(g, base_shapes);

    QsaKvPlanResult p{};
    p.pages = s.page_size > 0 ? (cfg.max_cells + s.page_size - 1) / s.page_size : 0;
    p.slots = p.pages;
    p.mode = 0;
    p.pooled_rows = cfg.pooled_rows_override >= 0
                        ? cfg.pooled_rows_override
                        : (s.idx_block > 0 ? (cfg.max_cells / s.idx_block) : 0);

    if (cfg.kv_resident > 0 && cfg.ring_cells >= 0) {
        if (!(cfg.ring_cells > 0 ? cfg.ring_off : cfg.main_off)) {
            if (cfg.ring_cells > 0) {
                const int64_t r = s.page_size > 0 ? (cfg.ring_cells + s.page_size - 1) / s.page_size : 0;
                if (r < p.pages) {
                    p.mode = 2;
                    p.slots = r;
                    p.pooled_rows = 2;
                }
            } else {
                const int64_t r = s.page_size > 0
                                      ? (std::max(cfg.kv_resident, cfg.kv_resident_min) + s.page_size - 1) /
                                            s.page_size
                                      : 0;
                if (r < p.pages) {
                    p.mode = 1;
                    p.slots = r;
                }
            }
        }
    }

    p.pool_bytes = compute_kv_pool_bytes(s, p.slots, cfg.kv_hybrid && cfg.ring_cells <= 0,
                                         cfg.kv_int8 || cfg.kv_hybrid, cfg.kv_q4, ops);

    uint64_t n = 0;
    if (!(cfg.kv_elastic && p.mode == 0)) {
        n += p.pool_bytes + static_cast<uint64_t>(4) * 16;
    }
    n += static_cast<uint64_t>(p.pages) * 4;
    if (p.mode == 1) {
        const uint64_t map_bytes = ops.kv_stream_map_bytes != nullptr
                                       ? ops.kv_stream_map_bytes(p.slots, ops.ctx)
                                       : 0;
        n += map_bytes + 6 * 16;
    }
    n += static_cast<uint64_t>(s.idx_block - 1) * static_cast<uint64_t>(s.idx_dim) * 4;
    n += static_cast<uint64_t>(s.idx_dim) * 4;
    n += static_cast<uint64_t>(p.pooled_rows) * static_cast<uint64_t>(s.idx_dim) * 4;
    if (m8_pooled_bf16_enabled()) n += align_up16(static_cast<uint64_t>(p.pooled_rows) * static_cast<uint64_t>(s.idx_dim) * 2);
    n += 16;
    if (cfg.with_rope) {
        n += static_cast<uint64_t>(cfg.max_cells) * static_cast<uint64_t>(s.n_rot / 2) * 4 * 2;
    }
    const uint64_t step_bytes = ops.qsa_step_bytes != nullptr ? ops.qsa_step_bytes(ops.ctx) : 0;
    n += step_bytes + 16;
    n += static_cast<uint64_t>(s.n_head) * 4;

    p.state_bytes = align_up16(n) + 256;
    return p;
}

struct LayerVerifyFlags {
    bool native_bf16_projections = false;
    bool fused_gr = false;
    bool fused_gdn = false;
    bool native_gdn_enabled = false;
    bool fast_attn = false;
    bool native_flash_attn_short = false;
    bool fast_select = false;
    bool native_qsa_indexer_enabled = true;
};

inline bool check_layer_verify_compatible(const LayerVerifyFlags& flags, std::string& why) {
    if (!flags.native_bf16_projections) why = "the native BF16 projections are off";
    else if (!flags.fused_gr) why = "the fused hyper-connection read is off";
    else if (!flags.fused_gdn || !flags.native_gdn_enabled) why = "the fused native GDN kernels are off";
    else if (!flags.fast_attn || flags.native_flash_attn_short) why = "the split-K decode attention is off";
    else if (!flags.fast_select) why = "the block top-k selection is off";
    else if (!flags.native_qsa_indexer_enabled) why = "the native QSA indexer is off";
    else return true;
    return false;
}

// ================================ PER-STAGE TIMING FORMATTER ================================

constexpr int STAGE_SLOTS = 20;
constexpr int STAGE_MAX_LAYERS = 64;

struct StageTimerAcc {
    const char* names[STAGE_SLOTS] = {};
    int nslots = 0;
    float ms[STAGE_MAX_LAYERS][STAGE_SLOTS] = {};
    bool valid[STAGE_MAX_LAYERS][STAGE_SLOTS] = {};

    void set_name(int slot, const char* name) {
        if (slot >= 0 && slot < STAGE_SLOTS) {
            names[slot] = name;
            if (slot + 1 > nslots) nslots = slot + 1;
        }
    }

    void record_ms(int64_t layer, int slot, float elapsed_ms) {
        if (layer >= 0 && layer < STAGE_MAX_LAYERS && slot >= 0 && slot < STAGE_SLOTS) {
            ms[layer][slot] = elapsed_ms;
            valid[layer][slot] = true;
        }
    }
};

namespace detail {

inline void append_fmt(std::string& out, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    va_list copy;
    va_copy(copy, args);
    const int needed = std::vsnprintf(nullptr, 0, fmt, args);
    va_end(args);
    if (needed > 0) {
        const size_t old_sz = out.size();
        out.resize(old_sz + static_cast<size_t>(needed));
        std::vsnprintf(&out[old_sz], static_cast<size_t>(needed) + 1, fmt, copy);
    }
    va_end(copy);
}

}  // namespace detail

inline std::string stage_timing_report_format(const StageTimerAcc& acc,
                                              int64_t n_layers,
                                              int64_t qsa_interval = 4) {
    double tot[STAGE_SLOTS] = {};
    for (int s = 0; s < acc.nslots && s < STAGE_SLOTS; ++s) {
        for (int64_t l = 0; l < n_layers && l < STAGE_MAX_LAYERS; ++l) {
            if (acc.valid[l][s]) tot[s] += static_cast<double>(acc.ms[l][s]);
        }
    }
    double sum = 0.0;
    for (int s = 0; s < acc.nslots && s < STAGE_SLOTS; ++s) sum += tot[s];

    std::string out;
    detail::append_fmt(out, "\nper-stage GPU time, summed over %lld layers (one token):\n",
                       static_cast<long long>(n_layers));
    for (int s = 0; s < acc.nslots && s < STAGE_SLOTS; ++s) {
        detail::append_fmt(out, "  %-22s %8.3f ms/token   %6.3f ms/layer   %5.1f%%\n",
                           acc.names[s] ? acc.names[s] : "(unnamed)",
                           tot[s],
                           n_layers > 0 ? (tot[s] / static_cast<double>(n_layers)) : 0.0,
                           sum > 0.0 ? (100.0 * tot[s] / sum) : 0.0);
    }
    detail::append_fmt(out, "  %-22s %8.3f ms/token\n", "sum of stages", sum);

    detail::append_fmt(out, "\nper-layer, the attention block (ms).  A `*` marks a QSA layer:\n");
    double gdn = 0.0;
    double qsa = 0.0;
    int ng = 0;
    int nq = 0;
    for (int64_t l = 0; l < n_layers && l < STAGE_MAX_LAYERS; ++l) {
        if (!acc.valid[l][1]) continue;
        const float ms = acc.ms[l][1];
        const bool is_qsa = qsa_interval > 0 ? ((l % qsa_interval) == (qsa_interval - 1)) : false;
        if (is_qsa) {
            qsa += ms;
            ++nq;
        } else {
            gdn += ms;
            ++ng;
        }
        detail::append_fmt(out, "  %s%2lld %7.3f%s",
                           is_qsa ? "*" : " ",
                           static_cast<long long>(l),
                           static_cast<double>(ms),
                           ((l + 1) % 8 == 0) ? "\n" : "");
    }
    detail::append_fmt(out, "\n  GDN: %d layers, %.3f ms total, %.4f ms/layer\n",
                       ng, gdn, ng ? (gdn / ng) : 0.0);
    detail::append_fmt(out, "  QSA: %d layers, %.3f ms total, %.4f ms/layer\n",
                       nq, qsa, nq ? (qsa / nq) : 0.0);
    return out;
}

// ================================ SESSION LAYOUT & STAGING ================================

constexpr uint64_t SESSION_STATE_ALIGN = 256;

inline uint64_t compute_gdn_state_floats(const LayerGeometry& g) {
    return static_cast<uint64_t>(g.ssm_state_size) * static_cast<uint64_t>(g.ssm_v_heads) *
               static_cast<uint64_t>(g.ssm_state_size) +
           static_cast<uint64_t>(g.ssm_conv_channels) * static_cast<uint64_t>(g.ssm_d_conv - 1);
}

inline uint64_t compute_ple_hist_bytes(int64_t ng_hist, int64_t ng_hc_dim) {
    return static_cast<uint64_t>(ng_hist) * static_cast<uint64_t>(ng_hc_dim) * sizeof(float);
}

struct SessionLayoutOps {
    BufferKernelOps buf_ops{};
    QsaKernelOps qsa_ops{};
    QsaLayoutShapes qsa_shapes{};
    QsaKvPlanConfig qsa_kv_cfg{};
    int64_t ng_hist = 0;
    int64_t ng_hc_dim = 0;
};

struct SessionLayout {
    int64_t max_cells = 0;
    int64_t k = 0;
    int64_t layer_lo = 0;
    int64_t layer_hi = 0;
    int64_t qsa_ord0 = 0;
    int64_t qsa_alloc = 0;
    int64_t gdn_ord0 = 0;
    int64_t gdn_alloc = 0;

    uint64_t gdn_buf_off = 0;
    uint64_t gdn_state_off = 0;
    uint64_t qsa_state_arena_off = 0;
    uint64_t qsa_buf_arena_off = 0;
    uint64_t moe_arena_off = 0;
    uint64_t block_arena_off = 0;
    uint64_t ple_hist_off = 0;

    uint64_t gdn_state_floats_per_layer = 0;
    uint64_t gdn_conv_offset_floats = 0;
    uint64_t qsa_state_first_bytes = 0;
    uint64_t qsa_state_rest_bytes = 0;
    uint64_t ple_hist_bytes = 0;

    uint64_t init_used_bytes = 0;  // matches session_init() return value
    uint64_t alloc_bytes = 0;      // matches session_bytes() return value
};

inline SessionLayout compute_session_layout(const LayerGeometry& g,
                                            int64_t max_cells,
                                            int64_t k,
                                            int64_t layer_lo,
                                            int64_t layer_hi,
                                            const SessionLayoutOps& ops) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;

    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_lo = layer_lo / I;
    const int64_t q_hi = layer_hi / I;
    const int64_t q_n_range = q_hi - q_lo;
    const int64_t q_n = std::max<int64_t>(q_n_range, g.n_qsa_layers() > 0 ? 1 : 0);
    const int64_t gdn_n = std::max<int64_t>((layer_hi - layer_lo) - std::max<int64_t>(q_n_range, 0), 0);

    const GdnBuffersLayout gdn_l = compute_gdn_buffers_layout(g, ops.buf_ops);
    const MoeBuffersLayout moe_l = compute_moe_buffers_layout(g, k, ops.buf_ops);
    const QsaBuffersLayout qsa_bl = compute_qsa_buffers_layout(g, max_cells, ops.qsa_shapes, ops.qsa_ops);
    const BlockBuffersLayout blk_l = compute_block_buffers_layout(g, ops.buf_ops);

    QsaKvPlanConfig kv_true = ops.qsa_kv_cfg;
    kv_true.max_cells = max_cells;
    kv_true.with_rope = true;
    const uint64_t qsa_first = compute_qsa_kv_plan(g, ops.qsa_shapes, kv_true, ops.qsa_ops).state_bytes;

    QsaKvPlanConfig kv_false = ops.qsa_kv_cfg;
    kv_false.max_cells = max_cells;
    kv_false.with_rope = false;
    const uint64_t qsa_rest = compute_qsa_kv_plan(g, ops.qsa_shapes, kv_false, ops.qsa_ops).state_bytes;

    const uint64_t gdn_floats = compute_gdn_state_floats(g);
    const uint64_t ple_bytes = compute_ple_hist_bytes(ops.ng_hist, ops.ng_hc_dim);

    uint64_t n = 0;
    n += gdn_l.total_bytes;
    n += static_cast<uint64_t>(gdn_n) * gdn_floats * 4;
    if (g.n_qsa_layers() > 0) {
        n += qsa_first + static_cast<uint64_t>(q_n - 1) * qsa_rest;
    }
    n += qsa_bl.alloc_bytes;
    n += moe_l.total_bytes;
    n += blk_l.alloc_bytes;
    n += ple_bytes;

    SessionLayout s{};
    s.max_cells = max_cells;
    s.k = k;
    s.layer_lo = layer_lo;
    s.layer_hi = layer_hi;
    s.qsa_ord0 = q_lo;
    s.qsa_alloc = std::max<int64_t>(q_n_range, g.n_qsa_layers() > 0 ? 1 : 0);
    s.gdn_ord0 = layer_lo - q_lo;
    s.gdn_alloc = std::max<int64_t>((layer_hi - layer_lo) - q_n_range, 0);

    uint64_t used = 0;
    auto take = [&](uint64_t bytes) -> uint64_t {
        const uint64_t r = used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return r;
    };

    s.gdn_buf_off = take(gdn_l.total_bytes);
    s.gdn_state_off = take(static_cast<uint64_t>(s.gdn_alloc) * gdn_floats * 4);
    s.qsa_state_arena_off = take(g.n_qsa_layers() > 0 ? qsa_first + static_cast<uint64_t>(s.qsa_alloc - 1) * qsa_rest
                                                      : 0);
    s.qsa_buf_arena_off = take(qsa_bl.alloc_bytes);
    s.moe_arena_off = take(moe_l.total_bytes);
    s.block_arena_off = take(blk_l.alloc_bytes);
    s.ple_hist_off = take(ple_bytes);

    s.gdn_state_floats_per_layer = gdn_floats;
    s.gdn_conv_offset_floats = static_cast<uint64_t>(g.ssm_state_size) * static_cast<uint64_t>(g.ssm_v_heads) *
                               static_cast<uint64_t>(g.ssm_state_size);
    s.qsa_state_first_bytes = qsa_first;
    s.qsa_state_rest_bytes = qsa_rest;
    s.ple_hist_bytes = ple_bytes;
    s.init_used_bytes = used;
    s.alloc_bytes = align_up(n, SESSION_STATE_ALIGN) + 4096;
    return s;
}

/// Returns global GDN ordinal for `layer` (matching `gdn_point_at`), or -1 if `layer` is QSA.

/// Direct size-callback variant for SessionState layout (delegates directly to caller's buffer-size functions).
struct SessionSizeOps {
    uint64_t (*gdn_buffers_bytes)(void* ctx) = nullptr;
    uint64_t (*qsa_state_bytes)(int64_t max_cells, bool with_rope, void* ctx) = nullptr;
    uint64_t (*qsa_buffers_bytes)(int64_t max_cells, void* ctx) = nullptr;
    uint64_t (*moe_buffers_bytes)(int64_t k, void* ctx) = nullptr;
    uint64_t (*block_buffers_bytes)(void* ctx) = nullptr;
    int64_t ng_hist = 0;
    int64_t ng_hc_dim = 0;
    void* ctx = nullptr;
};

inline SessionLayout compute_session_layout_cb(const LayerGeometry& g,
                                               int64_t max_cells,
                                               int64_t k,
                                               int64_t layer_lo,
                                               int64_t layer_hi,
                                               const SessionSizeOps& ops) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_lo = layer_lo / I;
    const int64_t q_hi = layer_hi / I;
    const int64_t q_n_range = q_hi - q_lo;
    const int64_t q_n = std::max<int64_t>(q_n_range, g.n_qsa_layers() > 0 ? 1 : 0);
    const int64_t gdn_n = std::max<int64_t>((layer_hi - layer_lo) - std::max<int64_t>(q_n_range, 0), 0);

    const uint64_t gdn_buf = ops.gdn_buffers_bytes ? ops.gdn_buffers_bytes(ops.ctx) : 0;
    const uint64_t gdn_sf = compute_gdn_state_floats(g);
    const uint64_t qsa_first = (g.n_qsa_layers() > 0 && ops.qsa_state_bytes) ? ops.qsa_state_bytes(max_cells, true, ops.ctx) : 0;
    const uint64_t qsa_rest = (g.n_qsa_layers() > 0 && ops.qsa_state_bytes) ? ops.qsa_state_bytes(max_cells, false, ops.ctx) : 0;
    const uint64_t qsa_buf = ops.qsa_buffers_bytes ? ops.qsa_buffers_bytes(max_cells, ops.ctx) : 0;
    const uint64_t moe_buf = ops.moe_buffers_bytes ? ops.moe_buffers_bytes(k, ops.ctx) : 0;
    const uint64_t blk_buf = ops.block_buffers_bytes ? ops.block_buffers_bytes(ops.ctx) : 0;
    const uint64_t ple_b = compute_ple_hist_bytes(ops.ng_hist, ops.ng_hc_dim);

    uint64_t n = 0;
    n += gdn_buf;
    n += static_cast<uint64_t>(gdn_n) * gdn_sf * 4;
    if (g.n_qsa_layers() > 0) n += qsa_first + static_cast<uint64_t>(q_n - 1) * qsa_rest;
    n += qsa_buf + moe_buf + blk_buf + ple_b;

    SessionLayout lay{};
    lay.max_cells = max_cells;
    lay.k = k;
    lay.layer_lo = layer_lo;
    lay.layer_hi = layer_hi;
    lay.qsa_ord0 = q_lo;
    lay.qsa_alloc = q_n;
    lay.gdn_ord0 = layer_lo - q_lo;
    lay.gdn_alloc = gdn_n;
    lay.gdn_state_floats_per_layer = gdn_sf;
    lay.gdn_conv_offset_floats = static_cast<uint64_t>(g.ssm_state_size) * static_cast<uint64_t>(g.ssm_v_heads) *
                                 static_cast<uint64_t>(g.ssm_state_size);
    lay.qsa_state_first_bytes = qsa_first;
    lay.qsa_state_rest_bytes = qsa_rest;
    lay.ple_hist_bytes = ple_b;
    lay.alloc_bytes = align_up(n, SESSION_STATE_ALIGN) + 4096;

    uint64_t used = 0;
    auto take = [&](uint64_t bytes) -> uint64_t {
        const uint64_t off = used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return off;
    };
    lay.gdn_buf_off = take(gdn_buf);
    lay.gdn_state_off = take(static_cast<uint64_t>(gdn_n) * gdn_sf * 4);
    lay.qsa_state_arena_off = take(g.n_qsa_layers() > 0 ? qsa_first + static_cast<uint64_t>(q_n - 1) * qsa_rest : 0);
    lay.qsa_buf_arena_off = take(qsa_buf);
    lay.moe_arena_off = take(moe_buf);
    lay.block_arena_off = take(blk_buf);
    lay.ple_hist_off = take(ple_b);
    lay.init_used_bytes = used;
    return lay;
}

inline int64_t compute_gdn_ordinal(const LayerGeometry& g, int64_t layer) {
    if (g.is_qsa_layer(layer)) return -1;
    int64_t gdn_index = 0;
    for (int64_t l = 0; l < layer; ++l) {
        if (!g.is_qsa_layer(l)) ++gdn_index;
    }
    return gdn_index;
}

struct StageTokenTarget {
    void* host_step = nullptr;
    int32_t* host_pos = nullptr;
};

struct StageTokenOps {
    void (*qsa_step_fill)(void* host_step, int64_t pos, const QsaLayoutShapes& s, void* ctx) = nullptr;
    void* ctx = nullptr;
};

inline void stage_token_records(const LayerGeometry& g,
                                const QsaLayoutShapes& base_shapes,
                                int64_t pos,
                                int32_t pos_base,
                                StageTokenTarget* targets,
                                int64_t qsa_alloc,
                                StageTokenOps ops) {
    const QsaLayoutShapes sh = resolve_qsa_shapes(g, base_shapes);
    const int32_t abs_pos = static_cast<int32_t>(pos_base + pos);
    for (int64_t j = 0; j < qsa_alloc; ++j) {
        if (ops.qsa_step_fill != nullptr && targets[j].host_step != nullptr) {
            ops.qsa_step_fill(targets[j].host_step, pos, sh, ops.ctx);
        }
        if (targets[j].host_pos != nullptr) {
            for (int64_t h = 0; h < g.n_head; ++h) {
                targets[j].host_pos[h] = abs_pos;
            }
        }
    }
}

// ================================ DOORBELL POLL LOOP ================================

enum class PollMode : uint8_t {
    PerIterDriver = 0,   // session_loop (L665-707): driver status check every spin iteration
    ThrottledFlush = 1,  // session_run_token (L915-958): 1024-spin mask + 2ms flush + 20s timeout
};

enum class PollStatus : int {
    Pending = 0,
    Done = 1,
    Failed = 2,
};

struct PollLoopConfig {
    PollMode mode = PollMode::ThrottledFlush;
    int64_t layer = 0;
    uint32_t want = 0;
    int64_t flush_us = 2000;
    int64_t timeout_us = 20000000;
    uint32_t check_mask = 1023u;
    const char* err_prefix = nullptr;
};

struct PollLoopOps {
    PollStatus (*poll_status)(void* ctx) = nullptr;
    const char* (*last_error)(void* ctx) = nullptr;
    void* ctx = nullptr;
};

struct PollLoopResult {
    bool ok = false;
    bool rang = false;
    bool mid_graph = false;
    uint64_t flushes = 0;
    double ms_wait = 0.0;
    std::string err;
};

inline void signal_doorbell_flag(volatile uint32_t* flag, uint32_t want) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ARCHI_OWN_SFENCE();
    *flag = want;
}

inline PollLoopResult run_doorbell_poll_loop(volatile uint32_t* seq,
                                             const PollLoopConfig& cfg,
                                             PollLoopOps ops) {
    using Clock = std::chrono::steady_clock;

    PollLoopResult res{};
    const auto t0 = Clock::now();
    const char* prefix = cfg.err_prefix != nullptr
                             ? cfg.err_prefix
                             : (cfg.mode == PollMode::PerIterDriver ? "session_loop" : "session_run_token");

    if (cfg.mode == PollMode::PerIterDriver) {
        bool rang = false;
        bool mid_graph = false;
        for (;;) {
            const PollStatus st = ops.poll_status != nullptr ? ops.poll_status(ops.ctx) : PollStatus::Pending;
            if (st == PollStatus::Failed) {
                const char* msg = ops.last_error != nullptr ? ops.last_error(ops.ctx) : "";
                res.err = std::string(prefix) + ": layer " + std::to_string(cfg.layer) + ": " + (msg ? msg : "");
                return res;
            }
            const bool done = (st == PollStatus::Done);
            if (!rang && *seq >= cfg.want) {
                rang = true;
                mid_graph = !done;
            }
            if (done) break;
            if (rang) break;
            if (cfg.timeout_us > 0 && (Clock::now() - t0) > std::chrono::microseconds(cfg.timeout_us)) {
                res.err = std::string(prefix) + ": timed out waiting for layer " + std::to_string(cfg.layer);
                return res;
            }
            ARCHI_OWN_SPIN_PAUSE();
        }
        const auto t1 = Clock::now();
        res.ms_wait = std::chrono::duration<double, std::milli>(t1 - t0).count();
        res.rang = rang;
        res.mid_graph = mid_graph;
        if (!rang) {
            res.err = std::string(prefix) + ": layer " + std::to_string(cfg.layer) + " ended without ringing";
            return res;
        }
        res.ok = true;
        return res;
    }

    auto last_flush = t0;
    uint32_t spins = 0;
    while (*seq < cfg.want) {
        ARCHI_OWN_SPIN_PAUSE();
        if ((++spins & cfg.check_mask) != 0) continue;
        const auto now = Clock::now();
        if (now - last_flush > std::chrono::microseconds(cfg.flush_us)) {
            last_flush = now;
            ++res.flushes;
            const PollStatus st = ops.poll_status != nullptr ? ops.poll_status(ops.ctx) : PollStatus::Pending;
            if (st == PollStatus::Failed) {
                const char* msg = ops.last_error != nullptr ? ops.last_error(ops.ctx) : "";
                res.err = std::string(prefix) + ": layer " + std::to_string(cfg.layer) + ": " + (msg ? msg : "");
                return res;
            }
            if (st == PollStatus::Done && *seq < cfg.want) {
                res.err = std::string(prefix) + ": layer " + std::to_string(cfg.layer) +
                          " never rang (graph finished)";
                return res;
            }
        }
        if (cfg.timeout_us > 0 && (now - t0) > std::chrono::microseconds(cfg.timeout_us)) {
            res.err = std::string(prefix) + ": timed out waiting for layer " + std::to_string(cfg.layer);
            return res;
        }
    }

    const auto t1 = Clock::now();
    res.ms_wait = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.rang = true;
    res.ok = true;
    return res;
}

}  // namespace archi_own::layer_layout_b70
