// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
#pragma once

#include "layer_layout_b70.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace archi_own::layer_driver_b70 {

namespace ll = archi_own::layer_layout_b70;

// ================================ ELASTIC VMM KV POOL STATE MACHINE ================================

/// VMM and GPU device hooks injected by value (no strata/* or sycl/* headers).
template <typename ChunkT>
struct ElasticVmmOps {
    uint64_t (*granularity)(void* ctx) = nullptr;
    void* (*range_create)(void* ctx) = nullptr;
    void (*range_destroy)(void* range, void* ctx) = nullptr;
    bool (*range_reserve)(void* range, uint64_t bytes, void* ctx) = nullptr;
    uint8_t* (*range_base)(void* range, void* ctx) = nullptr;
    int64_t (*range_chunks)(void* range, void* ctx) = nullptr;
    bool (*range_mapped)(void* range, int64_t chunk, void* ctx) = nullptr;
    int64_t (*range_mapped_count)(void* range, void* ctx) = nullptr;
    bool (*range_map_range)(void* range, int64_t c0, int64_t c1,
                            const std::function<ChunkT()>& take, void* ctx) = nullptr;
    ChunkT (*range_unmap)(void* range, int64_t chunk, void* ctx) = nullptr;
    bool (*gpu_memset)(void* dst, int val, size_t bytes, void* ctx) = nullptr;
    bool (*gpu_device_sync)(void* ctx) = nullptr;
    const char* (*gpu_last_error)(void* ctx) = nullptr;
    void* ctx = nullptr;
};

/// One elastic K/V VMM range: each pool array starts on a chunk boundary inside `range`.
struct ElasticPool {
    void* range = nullptr;            ///< opaque VMM range handle managed through ElasticVmmOps
    std::vector<uint64_t> off;        ///< each array's byte offset in the range (whole chunks)
    std::vector<uint64_t> per_slot;   ///< bytes per page slot for each array
    int64_t n_slots = 0;
    int64_t page_size = 0;
};

/// Host registry for elastic K/V pools (owned by the caller; no static state in this header).
struct ElasticPoolRegistry {
    bool enabled = false;
    int64_t init_cells = 16384;
    std::vector<std::unique_ptr<ElasticPool>> pools;
};

inline int64_t elastic_pool_chunks(const ElasticPool& p, size_t a, int64_t slots, uint64_t granularity) {
    return static_cast<int64_t>((static_cast<uint64_t>(slots) * p.per_slot[a] + granularity - 1) / granularity);
}

inline int64_t elastic_pool_slots(const ElasticPool& p, int64_t cells) {
    const int64_t pages = (cells + p.page_size - 1) / p.page_size;
    return std::min<int64_t>(p.n_slots, std::max<int64_t>(pages, 1));
}

/// Whole page slots every array of the pool currently has mapped.
template <typename ChunkT>
int64_t elastic_pool_slots_mapped(const ElasticPool& p, const ElasticVmmOps<ChunkT>& ops) {
    const uint64_t G = ops.granularity(ops.ctx);
    const int64_t total_chunks = ops.range_chunks(p.range, ops.ctx);
    int64_t slots = p.n_slots;
    for (size_t a = 0; a < p.off.size(); ++a) {
        const int64_t c0 = static_cast<int64_t>(p.off[a] / G);
        const int64_t end = a + 1 < p.off.size() ? static_cast<int64_t>(p.off[a + 1] / G) : total_chunks;
        int64_t c = 0;
        while (c0 + c < end && ops.range_mapped(p.range, c0 + c, ops.ctx)) ++c;
        slots = std::min<int64_t>(slots, static_cast<int64_t>(static_cast<uint64_t>(c) * G / p.per_slot[a]));
    }
    return slots;
}

/// Maps physical chunks needed to back `cells` cells and zeroes every newly mapped chunk.
template <typename ChunkT>
bool elastic_pool_grow(ElasticPool& p,
                       int64_t cells,
                       const std::function<ChunkT()>& take,
                       const ElasticVmmOps<ChunkT>& ops) {
    const uint64_t G = ops.granularity(ops.ctx);
    const int64_t slots = elastic_pool_slots(p, cells);
    for (size_t a = 0; a < p.off.size(); ++a) {
        const int64_t c0 = static_cast<int64_t>(p.off[a] / G);
        const int64_t c1 = c0 + elastic_pool_chunks(p, a, slots, G);
        std::vector<int64_t> fresh;
        for (int64_t c = c0; c < c1; ++c) {
            if (!ops.range_mapped(p.range, c, ops.ctx)) fresh.push_back(c);
        }
        if (fresh.empty()) continue;
        if (!ops.range_map_range(p.range, c0, c1, take, ops.ctx)) {
            std::fprintf(stderr,
                         "architec: the elastic K/V could not map %zu chunks (the driver has no VRAM left)\n",
                         fresh.size());
            return false;
        }
        uint8_t* base = ops.range_base(p.range, ops.ctx);
        for (const int64_t c : fresh) {
            if (!ops.gpu_memset(base + static_cast<uint64_t>(c) * G, 0, static_cast<size_t>(G), ops.ctx)) {
                const char* msg = ops.gpu_last_error ? ops.gpu_last_error(ops.ctx) : "";
                std::fprintf(stderr, "architec: the elastic K/V could not clear a chunk: %s\n",
                             msg ? msg : "");
                return false;
            }
        }
    }
    return true;
}

/// Creates a new elastic pool, reserves its full virtual range, maps `init_cells`, and registers it.
template <typename ChunkT>
bool elastic_pool_create_and_map(ElasticPoolRegistry& reg,
                                 const std::vector<uint64_t>& per_slot,
                                 int64_t n_slots,
                                 int64_t page_size,
                                 int64_t init_cells,
                                 const ElasticVmmOps<ChunkT>& ops,
                                 uint8_t*& out_base,
                                 const uint64_t*& out_offs,
                                 int32_t& out_index) {
    auto pool = std::make_unique<ElasticPool>();
    const uint64_t G = ops.granularity(ops.ctx);
    uint64_t at = 0;
    pool->off.reserve(per_slot.size());
    for (const uint64_t b : per_slot) {
        pool->off.push_back(at);
        at += (static_cast<uint64_t>(n_slots) * b + G - 1) / G * G;
    }
    pool->per_slot = per_slot;
    pool->n_slots = n_slots;
    pool->page_size = page_size;
    pool->range = ops.range_create(ops.ctx);
    const auto alloc_new = []() -> ChunkT { return ChunkT{}; };
    if (!pool->range || !ops.range_reserve(pool->range, at, ops.ctx) ||
        !elastic_pool_grow<ChunkT>(*pool, init_cells, std::function<ChunkT()>(alloc_new), ops)) {
        if (pool->range && ops.range_destroy) ops.range_destroy(pool->range, ops.ctx);
        pool->range = nullptr;
        std::fprintf(stderr, "architec: the elastic K/V could not reserve or map its pools\n");
        return false;
    }
    out_base = ops.range_base(pool->range, ops.ctx);
    out_offs = pool->off.data();
    out_index = static_cast<int32_t>(reg.pools.size());
    reg.pools.push_back(std::move(pool));
    return true;
}

template <typename ChunkT>
int64_t elastic_registry_cells(const ElasticPoolRegistry& reg, const ElasticVmmOps<ChunkT>& ops) {
    int64_t cells = (std::numeric_limits<int64_t>::max)();
    for (const auto& p : reg.pools) {
        cells = std::min<int64_t>(cells, elastic_pool_slots_mapped(*p, ops) * p->page_size);
    }
    return cells;
}

template <typename ChunkT>
int64_t elastic_registry_need(const ElasticPoolRegistry& reg,
                              int64_t cells,
                              const ElasticVmmOps<ChunkT>& ops) {
    const uint64_t G = ops.granularity(ops.ctx);
    int64_t n = 0;
    for (const auto& p : reg.pools) {
        const int64_t slots = elastic_pool_slots(*p, cells);
        for (size_t a = 0; a < p->off.size(); ++a) {
            const int64_t c0 = static_cast<int64_t>(p->off[a] / G);
            const int64_t c1 = c0 + elastic_pool_chunks(*p, a, slots, G);
            for (int64_t c = c0; c < c1; ++c) n += !ops.range_mapped(p->range, c, ops.ctx);
        }
    }
    return n;
}

template <typename ChunkT>
bool elastic_registry_grow(ElasticPoolRegistry& reg,
                           int64_t cells,
                           const std::function<ChunkT()>& take,
                           const ElasticVmmOps<ChunkT>& ops) {
    for (auto& p : reg.pools) {
        if (!elastic_pool_grow(*p, cells, take, ops)) return false;
    }
    return ops.gpu_device_sync ? ops.gpu_device_sync(ops.ctx) : true;
}

template <typename ChunkT>
int64_t elastic_registry_shrink(ElasticPoolRegistry& reg,
                                int64_t cells,
                                const std::function<void(ChunkT)>& give,
                                const ElasticVmmOps<ChunkT>& ops) {
    const uint64_t G = ops.granularity(ops.ctx);
    int64_t n = 0;
    for (auto& p : reg.pools) {
        const int64_t slots = elastic_pool_slots(*p, cells);
        const int64_t total_chunks = ops.range_chunks(p->range, ops.ctx);
        for (size_t a = 0; a < p->off.size(); ++a) {
            const int64_t c0 = static_cast<int64_t>(p->off[a] / G);
            const int64_t c1 = c0 + elastic_pool_chunks(*p, a, slots, G);
            const int64_t end = a + 1 < p->off.size() ? static_cast<int64_t>(p->off[a + 1] / G) : total_chunks;
            for (int64_t c = c1; c < end; ++c) {
                if (const ChunkT h = ops.range_unmap(p->range, c, ops.ctx)) {
                    give(h);
                    ++n;
                }
            }
        }
    }
    return n;
}

template <typename ChunkT>
uint64_t elastic_registry_mapped_bytes(const ElasticPoolRegistry& reg, const ElasticVmmOps<ChunkT>& ops) {
    const uint64_t G = ops.granularity(ops.ctx);
    uint64_t n = 0;
    for (const auto& p : reg.pools) {
        n += static_cast<uint64_t>(ops.range_mapped_count(p->range, ops.ctx)) * G;
    }
    return n;
}

template <typename ChunkT>
uint64_t elastic_registry_full_bytes(const ElasticPoolRegistry& reg, const ElasticVmmOps<ChunkT>& ops) {
    const uint64_t G = ops.granularity(ops.ctx);
    uint64_t n = 0;
    for (const auto& p : reg.pools) {
        n += static_cast<uint64_t>(ops.range_chunks(p->range, ops.ctx)) * G;
    }
    return n;
}

template <typename ChunkT>
int64_t elastic_registry_live_slots(const ElasticPoolRegistry& reg,
                                    int32_t kv_elastic_idx,
                                    int64_t fallback_slots,
                                    const ElasticVmmOps<ChunkT>& ops) {
    if (kv_elastic_idx >= 0 && static_cast<size_t>(kv_elastic_idx) < reg.pools.size()) {
        return elastic_pool_slots_mapped(*reg.pools[static_cast<size_t>(kv_elastic_idx)], ops);
    }
    return fallback_slots;
}

template <typename ChunkT>
void elastic_registry_release(ElasticPoolRegistry& reg, const ElasticVmmOps<ChunkT>& ops) {
    if (ops.range_destroy) {
        for (auto& p : reg.pools) {
            if (p && p->range) {
                ops.range_destroy(p->range, ops.ctx);
                p->range = nullptr;
            }
        }
    }
    reg.pools.clear();
}

// ================================ PER-STAGE TIMING TABLE ================================

struct StageTimerOps {
    bool (*event_create)(void** out_event, bool timing, void* ctx) = nullptr;
    void (*event_record)(void* event, void* stream, void* ctx) = nullptr;
    bool (*event_elapsed_ms)(float* out_ms, void* ev_a, void* ev_b, void* ctx) = nullptr;
    void (*device_sync)(void* ctx) = nullptr;
    void (*write_report)(const char* data, size_t size, void* ctx) = nullptr;
    void* ctx = nullptr;
};

struct StageTimer {
    static constexpr int kMaxLayers = ll::STAGE_MAX_LAYERS;
    static constexpr int kSlots = ll::STAGE_SLOTS;

    bool on = false;
    void* a[kMaxLayers][kSlots] = {};
    void* b[kMaxLayers][kSlots] = {};
    const char* names[kSlots] = {};
    int nslots = 0;

    bool enable(const StageTimerOps& ops) {
        if (on) return true;
        if (!ops.event_create) return false;
        for (int l = 0; l < kMaxLayers; ++l) {
            for (int s = 0; s < kSlots; ++s) {
                if (!ops.event_create(&a[l][s], true, ops.ctx)) return false;
                if (!ops.event_create(&b[l][s], true, ops.ctx)) return false;
            }
        }
        on = true;
        return true;
    }

    void set_name(int slot, const char* name) {
        if (slot >= 0 && slot < kSlots) {
            names[slot] = name;
            if (slot + 1 > nslots) nslots = slot + 1;
        }
    }

    void mark_begin(int64_t layer, int slot, void* stream, const StageTimerOps& ops) const {
        if (on && layer >= 0 && layer < kMaxLayers && slot >= 0 && slot < kSlots && ops.event_record) {
            ops.event_record(a[layer][slot], stream, ops.ctx);
        }
    }

    void mark_end(int64_t layer, int slot, void* stream, const StageTimerOps& ops) const {
        if (on && layer >= 0 && layer < kMaxLayers && slot >= 0 && slot < kSlots && ops.event_record) {
            ops.event_record(b[layer][slot], stream, ops.ctx);
        }
    }

    std::string format_report(int64_t n_layers, const StageTimerOps& ops, int64_t qsa_interval = 4) const {
        if (!on) return {};
        if (ops.device_sync) ops.device_sync(ops.ctx);
        ll::StageTimerAcc acc;
        acc.nslots = nslots;
        for (int s = 0; s < nslots && s < kSlots; ++s) {
            acc.set_name(s, names[s]);
            for (int64_t l = 0; l < n_layers && l < kMaxLayers; ++l) {
                float ms = 0.0f;
                if (ops.event_elapsed_ms && ops.event_elapsed_ms(&ms, a[l][s], b[l][s], ops.ctx)) {
                    acc.record_ms(l, s, ms);
                }
            }
        }
        return ll::stage_timing_report_format(acc, n_layers, qsa_interval);
    }

    void report(int64_t n_layers, const StageTimerOps& ops, int64_t qsa_interval = 4) const {
        if (!on) return;
        const std::string out = format_report(n_layers, ops, qsa_interval);
        if (ops.write_report) {
            ops.write_report(out.data(), out.size(), ops.ctx);
        } else {
            std::fwrite(out.data(), 1, out.size(), stderr);
        }
    }
};

// ================================ BUFFER CURSOR BINDING HELPERS ================================

template <typename GdnBufT>
uint64_t bind_gdn_buffers(const ll::LayerGeometry& g, void* base, GdnBufT& b, ll::BufferKernelOps ops) {
    const auto lay = ll::compute_gdn_buffers_layout(g, ops);
    auto* p = static_cast<uint8_t*>(base);
    b.x_q8k = p + lay.x_q8k;
    b.x_q8_0 = p + lay.x_q8_0;
    b.x_bf16 = reinterpret_cast<uint16_t*>(p + lay.x_bf16);
    b.qkv = reinterpret_cast<float*>(p + lay.qkv);
    b.conv_out = reinterpret_cast<float*>(p + lay.conv_out);
    b.h = reinterpret_cast<float*>(p + lay.h);
    b.alpha = reinterpret_cast<float*>(p + lay.alpha);
    b.beta = reinterpret_cast<float*>(p + lay.beta);
    b.gate = reinterpret_cast<float*>(p + lay.gate);
    b.o = reinterpret_cast<float*>(p + lay.o);
    b.z = reinterpret_cast<float*>(p + lay.z);
    b.y = reinterpret_cast<float*>(p + lay.y);
    b.y_q8k = p + lay.y_q8k;
    b.y_q8_0 = p + lay.y_q8_0;
    b.state = reinterpret_cast<float*>(p + lay.state);
    b.conv_state = reinterpret_cast<float*>(p + lay.conv_state);
    return lay.total_bytes;
}

template <typename MoeBufT>
uint64_t bind_moe_buffers(const ll::LayerGeometry& g,
                          int64_t k,
                          void* base,
                          MoeBufT& b,
                          ll::BufferKernelOps ops) {
    const auto lay = ll::compute_moe_buffers_layout(g, k, ops);
    auto* p = static_cast<uint8_t*>(base);
    b.x_bf16 = reinterpret_cast<uint16_t*>(p + lay.x_bf16);
    b.x_f16 = reinterpret_cast<uint16_t*>(p + lay.x_f16);
    b.logits = reinterpret_cast<float*>(p + lay.logits);
    b.ids = reinterpret_cast<int*>(p + lay.ids);
    b.weights = reinterpret_cast<float*>(p + lay.weights);
    b.shared = reinterpret_cast<float*>(p + lay.shared);
    b.sh_scratch = reinterpret_cast<float*>(p + lay.sh_scratch);
    b.x_q8_0 = p + lay.x_q8_0;
    b.x_q8k = p + lay.x_q8k;
    return lay.total_bytes;
}

template <typename QsaBufT>
uint64_t bind_qsa_buffers(const ll::LayerGeometry& g,
                          int64_t max_cells,
                          void* base,
                          QsaBufT& b,
                          const ll::QsaLayoutShapes& base_shapes,
                          ll::QsaKernelOps ops) {
    const auto lay = ll::compute_qsa_buffers_layout(g, max_cells, base_shapes, ops);
    auto* p = static_cast<uint8_t*>(base);
    b.x_q8k = p + lay.x_q8k;
    b.x_q8_0 = p + lay.x_q8_0;
    b.x_bf16 = reinterpret_cast<uint16_t*>(p + lay.x_bf16);
    b.q_full = reinterpret_cast<float*>(p + lay.q_full);
    b.qcur = reinterpret_cast<float*>(p + lay.qcur);
    b.kcur = reinterpret_cast<float*>(p + lay.kcur);
    b.vcur = reinterpret_cast<float*>(p + lay.vcur);
    b.idx_raw = reinterpret_cast<float*>(p + lay.idx_raw);
    b.q_idx = reinterpret_cast<float*>(p + lay.q_idx);
    b.cell_scores = reinterpret_cast<float*>(p + lay.cell_scores);
    b.ids = reinterpret_cast<int32_t*>(p + lay.ids);
    b.k_scratch = reinterpret_cast<uint16_t*>(p + lay.k_scratch);
    b.v_scratch = reinterpret_cast<uint16_t*>(p + lay.v_scratch);
    b.attn = reinterpret_cast<float*>(p + lay.attn);
    b.attn16 = reinterpret_cast<uint16_t*>(p + lay.attn16);
    b.attn32 = reinterpret_cast<float*>(p + lay.attn32);
    b.attn_q8k = p + lay.attn_q8k;
    b.attn_scratch = reinterpret_cast<float*>(p + lay.attn_scratch);
    return lay.init_used_bytes;
}

template <typename BlockBufT, typename InitGrWorkspaceFn>
uint64_t bind_block_buffers(const ll::LayerGeometry& g,
                            void* base,
                            BlockBufT& b,
                            ll::BufferKernelOps ops,
                            InitGrWorkspaceFn&& init_gr_workspace) {
    const auto lay = ll::compute_block_buffers_layout(g, ops);
    auto* p = static_cast<uint8_t*>(base);
    b.R = reinterpret_cast<float*>(p + lay.R);
    b.mixed = reinterpret_cast<float*>(p + lay.mixed);
    b.block_out = reinterpret_cast<float*>(p + lay.block_out);
    b.inject = reinterpret_cast<float*>(p + lay.inject);
    b.inject2 = reinterpret_cast<float*>(p + lay.inject2);
    b.gr_rs = reinterpret_cast<float*>(p + lay.gr_rs);
    b.head_q8k = p + lay.head_q8k;
    init_gr_workspace(p + lay.gr_workspace, b.gr);
    return lay.init_used_bytes;
}

// ================================ QSA STATE CARVING, KV HOST POOL & INIT ================================

struct QsaKvRuntimeConfig {
    int64_t kv_resident = 0;
    int64_t kv_resident_min = 20480;
    bool ring_off = false;
    bool main_off = false;
    bool kv_elastic = false;
    int64_t kv_elastic_init = 16384;
    bool kv_hybrid = false;
    bool kv_int8 = false;
    bool kv_int8_rot = false;
    bool kv_q4 = false;
};

inline ll::QsaKvPlanConfig make_qsa_kv_plan_cfg(const ll::QsaLayoutShapes& s,
                                                int64_t max_cells,
                                                bool with_rope,
                                                int64_t ring_cells,
                                                const QsaKvRuntimeConfig& rt) {
    ll::QsaKvPlanConfig cfg{};
    cfg.max_cells = max_cells;
    cfg.ring_cells = ring_cells;
    cfg.kv_resident = rt.kv_resident;
    cfg.kv_resident_min = rt.kv_resident_min;
    cfg.ring_off = rt.ring_off;
    cfg.main_off = rt.main_off;
    cfg.kv_elastic = rt.kv_elastic;
    cfg.kv_hybrid = rt.kv_hybrid;
    cfg.kv_int8 = rt.kv_int8;
    cfg.kv_q4 = rt.kv_q4;
    cfg.with_rope = with_rope;
    cfg.pooled_rows_override = s.idx_block > 0 ? (max_cells / s.idx_block + 2) : 2;
    return cfg;
}

inline uint64_t qsa_state_bytes_host(const ll::LayerGeometry& g,
                                     int64_t max_cells,
                                     bool with_rope,
                                     int64_t ring_cells,
                                     const ll::QsaLayoutShapes& base_shapes,
                                     const QsaKvRuntimeConfig& rt,
                                     ll::QsaKernelOps ops) {
    const ll::QsaLayoutShapes s = ll::resolve_qsa_shapes(g, base_shapes);
    const auto cfg = make_qsa_kv_plan_cfg(s, max_cells, with_rope, ring_cells, rt);
    return ll::compute_qsa_kv_plan(g, base_shapes, cfg, ops).state_bytes;
}

template <typename PoolT>
void bind_kv_pools_from_offsets(PoolT& dst,
                                uint8_t* base,
                                const uint64_t* off,
                                bool kv_hybrid,
                                bool kv_q4,
                                bool kv_int8) {
    if (kv_hybrid) {
        dst.k_q = reinterpret_cast<int8_t*>(base + off[0]);
        dst.k_scale = reinterpret_cast<uint16_t*>(base + off[1]);
        dst.v_q4 = base + off[2];
    } else if (kv_q4) {
        dst.k_q4 = base + off[0];
        dst.v_q4 = base + off[1];
    } else if (kv_int8) {
        dst.k_q = reinterpret_cast<int8_t*>(base + off[0]);
        dst.v_q = reinterpret_cast<int8_t*>(base + off[1]);
        dst.k_scale = reinterpret_cast<uint16_t*>(base + off[2]);
        dst.v_scale = reinterpret_cast<uint16_t*>(base + off[3]);
    } else {
        dst.k_pool = reinterpret_cast<uint16_t*>(base + off[0]);
        dst.v_pool = reinterpret_cast<uint16_t*>(base + off[1]);
    }
}

template <typename PoolT>
void carve_kv_pools_into(PoolT& dst,
                         ll::LayoutCursor& c,
                         bool kv_hybrid,
                         bool kv_q4,
                         bool kv_int8,
                         uint64_t rows,
                         int64_t head_dim,
                         int64_t kv_q8_group,
                         uint64_t q4_row) {
    const uint64_t scale_elems = static_cast<uint64_t>(head_dim / kv_q8_group);
    if (kv_hybrid) {
        dst.k_q = c.take<int8_t>(rows * static_cast<uint64_t>(head_dim));
        dst.k_scale = c.take<uint16_t>(rows * scale_elems);
        dst.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (kv_q4) {
        dst.k_q4 = c.take<uint8_t>(rows * q4_row);
        dst.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (kv_int8) {
        dst.k_q = c.take<int8_t>(rows * static_cast<uint64_t>(head_dim));
        dst.v_q = c.take<int8_t>(rows * static_cast<uint64_t>(head_dim));
        dst.k_scale = c.take<uint16_t>(rows * scale_elems);
        dst.v_scale = c.take<uint16_t>(rows * scale_elems);
    } else {
        dst.k_pool = c.take<uint16_t>(rows * static_cast<uint64_t>(head_dim));
        dst.v_pool = c.take<uint16_t>(rows * static_cast<uint64_t>(head_dim));
    }
}

template <typename QsaStateT, typename AttnPoolsT>
AttnPoolsT bind_qsa_attn_pools(const QsaStateT& st) {
    AttnPoolsT pools{};
    pools.page_table = st.page_table;
    if (st.kv_hybrid) {
        pools.k_q = st.k_q;
        pools.k_scale = st.k_scale;
        pools.v_q4 = st.v_q4;
    } else if (st.kv_q4) {
        pools.k_q4 = st.k_q4;
        pools.v_q4 = st.v_q4;
    } else if (st.kv_int8) {
        pools.k_q = st.k_q;
        pools.v_q = st.v_q;
        pools.k_scale = st.k_scale;
        pools.v_scale = st.v_scale;
    } else {
        pools.k_pool = st.k_pool;
        pools.v_pool = st.v_pool;
    }
    return pools;
}

struct QsaStateInitOps {
    bool (*alloc_host)(void** ptr, size_t bytes, void* ctx) = nullptr;
    bool (*device_pointer)(void** dev_ptr, void* host_ptr, void* ctx) = nullptr;
    void (*gpu_copy)(void* dst, const void* src, size_t bytes, void* ctx) = nullptr;
    bool (*gpu_device_sync)(void* ctx) = nullptr;
    uint64_t (*kv_block_bytes)(const ll::QsaLayoutShapes& s, int kv_format, void* ctx) = nullptr;
    void (*build_rope_table)(int n_rot, int max_cells, float* cos_out, float* sin_out, void* ctx) = nullptr;
    void (*rope_table_set)(const float* cos_tab, const float* sin_tab, int max_cells, void* ctx) = nullptr;
    void (*kv_stream_reset)(void* map, void* stream, void* ctx) = nullptr;
    void (*kv_ring_table)(int32_t* page_table, int64_t pages, int64_t slots, void* stream, void* ctx) = nullptr;
    int64_t kv_ctl_ints = 0;
    int64_t step_count = 0;
    uint64_t qsa_step_bytes = 0;
    void* ctx = nullptr;
};

template <typename QsaStateT, typename ChunkT, typename KvFormatFn>
uint64_t qsa_state_init_host(const ll::LayerGeometry& g,
                             int64_t max_cells,
                             void* base,
                             QsaStateT& st,
                             const QsaStateT* share_rope,
                             int64_t ring_cells,
                             bool sync,
                             const ll::QsaLayoutShapes& base_shapes,
                             const QsaKvRuntimeConfig& rt,
                             ll::QsaKernelOps qsa_ops,
                             ElasticPoolRegistry& elastic_reg,
                             const ElasticVmmOps<ChunkT>& vmm_ops,
                             const QsaStateInitOps& init_ops,
                             uint64_t& kv_host_bytes_acc,
                             KvFormatFn&& kv_format_fn) {
    const ll::QsaLayoutShapes s = ll::resolve_qsa_shapes(g, base_shapes);
    const auto plan_cfg = make_qsa_kv_plan_cfg(s, max_cells, share_rope == nullptr, ring_cells, rt);
    const auto p = ll::compute_qsa_kv_plan(g, base_shapes, plan_cfg, qsa_ops);
    const int64_t pages = p.pages;
    ll::LayoutCursor c{static_cast<uint8_t*>(base), 0};

    st.kv_int8 = rt.kv_int8 && !rt.kv_q4;
    st.kv_q4 = rt.kv_q4;
    if (rt.kv_hybrid && ring_cells <= 0) {
        st.kv_hybrid = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    st.kv_rot = st.kv_q4 || (st.kv_int8 && rt.kv_int8_rot);
    st.kv_mode = p.mode;
    st.n_slots = p.slots;

    const uint64_t rows = static_cast<uint64_t>(p.slots) * static_cast<uint64_t>(s.n_head_kv) *
                          static_cast<uint64_t>(s.page_size);
    const uint64_t q4_row = qsa_ops.kv_q4_bytes_per_head(static_cast<int>(s.head_dim), qsa_ops.ctx);
    st.kv_elastic = -1;

    if (rt.kv_elastic && p.mode == 0) {
        const uint64_t slot_rows = static_cast<uint64_t>(s.n_head_kv) * static_cast<uint64_t>(s.page_size);
        const uint64_t scale_row = static_cast<uint64_t>(s.head_dim / qsa_ops.kv_q8_group) * 2;
        std::vector<uint64_t> per;
        if (st.kv_hybrid) {
            per = {slot_rows * static_cast<uint64_t>(s.head_dim), slot_rows * scale_row, slot_rows * q4_row};
        } else if (st.kv_q4) {
            per = {slot_rows * q4_row, slot_rows * q4_row};
        } else if (st.kv_int8) {
            per = {slot_rows * static_cast<uint64_t>(s.head_dim),
                   slot_rows * static_cast<uint64_t>(s.head_dim),
                   slot_rows * scale_row,
                   slot_rows * scale_row};
        } else {
            per = {slot_rows * static_cast<uint64_t>(s.head_dim) * 2,
                   slot_rows * static_cast<uint64_t>(s.head_dim) * 2};
        }
        uint8_t* pool_base = nullptr;
        const uint64_t* o = nullptr;
        int32_t elastic_idx = -1;
        if (!elastic_pool_create_and_map(elastic_reg, per, p.slots, s.page_size, rt.kv_elastic_init,
                                         vmm_ops, pool_base, o, elastic_idx)) {
            return 0;
        }
        bind_kv_pools_from_offsets(st, pool_base, o, st.kv_hybrid, st.kv_q4, st.kv_int8);
        st.kv_elastic = elastic_idx;
    } else {
        carve_kv_pools_into(st, c, st.kv_hybrid, st.kv_q4, st.kv_int8,
                            rows, s.head_dim, qsa_ops.kv_q8_group, q4_row);
    }

    st.page_table = c.take<int32_t>(static_cast<uint64_t>(pages));
    st.n_pages = pages;
    st.max_cells = max_cells;
    st.map = {};
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = p.slots;
    if (p.mode == 1) {
        st.map.slot_block = c.take<int32_t>(static_cast<uint64_t>(p.slots));
        st.map.slot_stamp = c.take<int32_t>(static_cast<uint64_t>(p.slots));
        st.map.slot_ref = c.take<int32_t>(static_cast<uint64_t>(p.slots));
        st.map.miss_block = c.take<int32_t>(static_cast<uint64_t>(p.slots));
        st.map.miss_slot = c.take<int32_t>(static_cast<uint64_t>(p.slots));
        st.map.ctl = c.take<int32_t>(static_cast<uint64_t>(init_ops.kv_ctl_ints));
    }

    st.idx_tail = c.take<float>(static_cast<uint64_t>(s.idx_block - 1) * static_cast<uint64_t>(s.idx_dim));
    st.idx_dead = c.take<float>(static_cast<uint64_t>(s.idx_dim));
    st.idx_pooled_rows = p.pooled_rows;
    st.idx_pooled = c.take<float>(static_cast<uint64_t>(p.pooled_rows) * static_cast<uint64_t>(s.idx_dim));
    st.idx_pooled_bf16 = ll::m8_pooled_bf16_enabled()   // ArcHitecture M8-1: the BF16 mirror of idx_pooled (off: no bytes)
                             ? c.take<uint16_t>(static_cast<uint64_t>(p.pooled_rows) * static_cast<uint64_t>(s.idx_dim))
                             : nullptr;
    st.idx_block_pos = c.take<int32_t>(1);
    if (share_rope != nullptr) {
        st.cos_tab = share_rope->cos_tab;
        st.sin_tab = share_rope->sin_tab;
    } else {
        st.cos_tab = c.take<float>(static_cast<uint64_t>(max_cells) * static_cast<uint64_t>(s.n_rot / 2));
        st.sin_tab = c.take<float>(static_cast<uint64_t>(max_cells) * static_cast<uint64_t>(s.n_rot / 2));
    }
    st.step = c.take<int32_t>(static_cast<uint64_t>(init_ops.step_count));
    st.attention_status = c.take<int32_t>(1);
    st.pos_dev = c.take<int32_t>(static_cast<uint64_t>(s.n_head));

    if (!init_ops.alloc_host(reinterpret_cast<void**>(&st.host_step),
                             init_ops.qsa_step_bytes + sizeof(int32_t), init_ops.ctx) ||
        !init_ops.alloc_host(reinterpret_cast<void**>(&st.host_pos),
                             static_cast<size_t>(s.n_head) * 4, init_ops.ctx)) {
        return 0;
    }
    st.host_step[init_ops.step_count] = 0;

    st.host = {};
    if (p.mode != 0) {
        const uint64_t hrows = static_cast<uint64_t>(pages) * static_cast<uint64_t>(s.n_head_kv) *
                               static_cast<uint64_t>(s.page_size);
        const uint64_t bytes =
            static_cast<uint64_t>(pages) * init_ops.kv_block_bytes(s, kv_format_fn(st), init_ops.ctx) + 4 * 256;
        uint8_t* h = nullptr;
        uint8_t* d = nullptr;
        if (!init_ops.alloc_host(reinterpret_cast<void**>(&h), bytes, init_ops.ctx) ||
            !init_ops.device_pointer(reinterpret_cast<void**>(&d), h, init_ops.ctx)) {
            if (p.mode == 1) {
                std::fprintf(stderr,
                             "architec: KV streaming: cannot pin %.2f GiB of RAM for a layer's KV copy "
                             "(%.2f GiB pinned so far) - lower the context, or run without --kv-resident\n",
                             static_cast<double>(bytes) / 1073741824.0,
                             static_cast<double>(kv_host_bytes_acc) / 1073741824.0);
            }
            return 0;
        }
        kv_host_bytes_acc += bytes;
        ll::LayoutCursor hc{d, 0};
        carve_kv_pools_into(st.host, hc, st.kv_hybrid, st.kv_q4, st.kv_int8,
                            hrows, s.head_dim, qsa_ops.kv_q8_group, q4_row);
    }

    if (share_rope == nullptr) {
        std::vector<float> hc(static_cast<size_t>(max_cells) * static_cast<size_t>(s.n_rot / 2));
        std::vector<float> hs(static_cast<size_t>(max_cells) * static_cast<size_t>(s.n_rot / 2));
        init_ops.build_rope_table(static_cast<int>(s.n_rot), static_cast<int>(max_cells),
                                  hc.data(), hs.data(), init_ops.ctx);
        init_ops.gpu_copy(st.cos_tab, hc.data(), hc.size() * 4, init_ops.ctx);
        init_ops.gpu_copy(st.sin_tab, hs.data(), hs.size() * 4, init_ops.ctx);
        st.owns_rope = true;
        if (s.n_rot == 64 && init_ops.rope_table_set) {
            init_ops.rope_table_set(st.cos_tab, st.sin_tab, static_cast<int>(max_cells), init_ops.ctx);
        }
    }

    if (p.mode == 0) {
        std::vector<int32_t> tab(static_cast<size_t>(pages));
        for (int64_t i = 0; i < pages; ++i) tab[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        init_ops.gpu_copy(st.page_table, tab.data(), tab.size() * 4, init_ops.ctx);
    } else if (p.mode == 1) {
        init_ops.kv_stream_reset(&st.map, nullptr, init_ops.ctx);
    } else {
        init_ops.kv_ring_table(st.page_table, pages, p.slots, nullptr, init_ops.ctx);
    }

    if (sync && init_ops.gpu_device_sync) init_ops.gpu_device_sync(init_ops.ctx);
    return c.used;
}

struct QsaZeroOps {
    void (*memset_async)(void* dst, int val, size_t bytes, void* stream, void* ctx) = nullptr;
    void (*kv_stream_reset)(const void* map, void* stream, void* ctx) = nullptr;
    uint64_t (*kv_q4_bytes_per_head)(int head_dim, void* ctx) = nullptr;
    int64_t kv_q8_group = 64;
    void* ctx = nullptr;
};

template <typename QsaStateT>
void qsa_state_zero_host(const QsaStateT& st,
                         const ll::QsaLayoutShapes& s,
                         int64_t live_slots,
                         void* stream,
                         const QsaZeroOps& ops) {
    const size_t rows = static_cast<size_t>(live_slots) * static_cast<size_t>(s.n_head_kv) *
                        static_cast<size_t>(s.page_size);
    const size_t scale_bytes = rows * static_cast<size_t>(s.head_dim / ops.kv_q8_group) * 2;
    if (st.kv_hybrid) {
        const size_t q4_bytes = rows * static_cast<size_t>(ops.kv_q4_bytes_per_head(static_cast<int>(s.head_dim), ops.ctx));
        ops.memset_async(st.k_q, 0, rows * static_cast<size_t>(s.head_dim), stream, ops.ctx);
        ops.memset_async(st.k_scale, 0, scale_bytes, stream, ops.ctx);
        ops.memset_async(st.v_q4, 0, q4_bytes, stream, ops.ctx);
    } else if (st.kv_q4) {
        const size_t q4_bytes = rows * static_cast<size_t>(ops.kv_q4_bytes_per_head(static_cast<int>(s.head_dim), ops.ctx));
        ops.memset_async(st.k_q4, 0, q4_bytes, stream, ops.ctx);
        ops.memset_async(st.v_q4, 0, q4_bytes, stream, ops.ctx);
    } else if (st.kv_int8) {
        ops.memset_async(st.k_q, 0, rows * static_cast<size_t>(s.head_dim), stream, ops.ctx);
        ops.memset_async(st.v_q, 0, rows * static_cast<size_t>(s.head_dim), stream, ops.ctx);
        ops.memset_async(st.k_scale, 0, scale_bytes, stream, ops.ctx);
        ops.memset_async(st.v_scale, 0, scale_bytes, stream, ops.ctx);
    } else {
        ops.memset_async(st.k_pool, 0, rows * static_cast<size_t>(s.head_dim) * 2, stream, ops.ctx);
        ops.memset_async(st.v_pool, 0, rows * static_cast<size_t>(s.head_dim) * 2, stream, ops.ctx);
    }
    if (st.kv_mode == 1 && ops.kv_stream_reset) ops.kv_stream_reset(&st.map, stream, ops.ctx);
    ops.memset_async(st.idx_tail, 0, static_cast<size_t>(s.idx_block - 1) * static_cast<size_t>(s.idx_dim) * 4,
                     stream, ops.ctx);
    ops.memset_async(st.idx_dead, 0, static_cast<size_t>(s.idx_dim) * 4, stream, ops.ctx);
    ops.memset_async(st.idx_pooled, 0, static_cast<size_t>(st.idx_pooled_rows) * static_cast<size_t>(s.idx_dim) * 4,
                     stream, ops.ctx);
    if (st.idx_pooled_bf16 != nullptr)   // ArcHitecture M8-1
        ops.memset_async(st.idx_pooled_bf16, 0, static_cast<size_t>(st.idx_pooled_rows) * static_cast<size_t>(s.idx_dim) * 2,
                         stream, ops.ctx);
}

// ================================ HOST VALIDATION, DOORBELL & STAGE HELPERS ================================

struct PlaneDesc {
    const void* data = nullptr;
    uint64_t bytes = 0;
    uint64_t codes_bytes = 0;
    uint64_t scales_bytes = 0;
    uint64_t offset_bytes = 0;
    int code_bits = 0;
    bool has_offset = false;
};

struct PlanePtrs {
    const uint8_t* codes = nullptr;
    const float* scales = nullptr;
    const float* offset = nullptr;
};

inline bool validate_and_split_planes(const PlaneDesc& r,
                                      const std::string& name,
                                      PlanePtrs& out,
                                      std::string& err) {
    if (r.code_bits != 2 && r.code_bits != 4 && r.code_bits != 8) {
        err = name + ": code_bits " + std::to_string(r.code_bits) + " is not an S2/S4/S8 form";
        return false;
    }
    const uint64_t end = r.codes_bytes + r.scales_bytes + r.offset_bytes;
    if (r.codes_bytes == 0 || r.scales_bytes == 0 || end != r.bytes) {
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "%s: the planes add up to %llu B but the tensor is %llu B (codes %llu, scales %llu, "
                      "offsets %llu) - what the loader recorded is not the layout that was loaded",
                      name.c_str(), static_cast<unsigned long long>(end),
                      static_cast<unsigned long long>(r.bytes),
                      static_cast<unsigned long long>(r.codes_bytes),
                      static_cast<unsigned long long>(r.scales_bytes),
                      static_cast<unsigned long long>(r.offset_bytes));
        err = buf;
        return false;
    }
    if (r.has_offset != (r.offset_bytes != 0)) {
        err = name + ": has_offset is " + std::to_string(r.has_offset ? 1 : 0) +
              " but the offset plane is " + std::to_string(r.offset_bytes) + " B";
        return false;
    }
    const auto* base = static_cast<const uint8_t*>(r.data);
    out.codes = base;
    out.scales = reinterpret_cast<const float*>(base + r.codes_bytes);
    out.offset = r.offset_bytes ? reinterpret_cast<const float*>(base + r.codes_bytes + r.scales_bytes) : nullptr;
    return true;
}

struct EmbedDesc {
    const void* data = nullptr;
    int64_t ne0 = 0;
    int64_t ne1 = 0;
    int64_t group_elems = 0;
    int code_bits = 0;
    bool codebook_iq4nl = false;
    bool has_offset = false;
    uint64_t bytes = 0;
    uint64_t codes_bytes = 0;
    uint64_t scales_bytes = 0;
    uint64_t offset_bytes = 0;
};

struct EmbedRowPtrs {
    const uint8_t* codes = nullptr;
    const float* scales = nullptr;
    const float* offsets = nullptr;
};

inline bool validate_embed_row(const EmbedDesc& w,
                               int64_t n_embd,
                               int64_t token,
                               const void* out_dev,
                               EmbedRowPtrs& out,
                               std::string& err) {
    if (w.code_bits != 2 && w.code_bits != 4 && w.code_bits != 8) {
        err = "embed_row: token_embd.weight is not an S2/S4/S8 tensor";
        return false;
    }
    if (w.codebook_iq4nl) {
        err = "embed_row: an IQ4NL embedding is not supported";
        return false;
    }
    if (w.data == nullptr || out_dev == nullptr || w.ne0 <= 0 || w.ne1 <= 0 ||
        w.ne0 != n_embd || w.group_elems <= 0 ||
        w.ne0 % w.group_elems != 0 || w.ne0 % (8 / w.code_bits) != 0) {
        err = "embed_row: invalid embedding pointers, dimensions or group size";
        return false;
    }
    if (token < 0 || token >= w.ne1) {
        err = "embed_row: token " + std::to_string(token) + " is outside 0.." + std::to_string(w.ne1 - 1);
        return false;
    }
    const uint64_t row_codes = static_cast<uint64_t>(w.ne0 / (8 / w.code_bits));
    const uint64_t row_groups = static_cast<uint64_t>(w.ne0 / w.group_elems);
    const uint64_t rows = static_cast<uint64_t>(w.ne1);
    if (w.codes_bytes > w.bytes || w.scales_bytes > w.bytes - w.codes_bytes ||
        w.offset_bytes != w.bytes - w.codes_bytes - w.scales_bytes ||
        w.codes_bytes % row_codes != 0 || w.codes_bytes / row_codes != rows ||
        w.codes_bytes % alignof(float) != 0 || w.scales_bytes % sizeof(float) != 0 ||
        (w.scales_bytes / sizeof(float)) % row_groups != 0 ||
        (w.scales_bytes / sizeof(float)) / row_groups != rows ||
        w.has_offset != (w.offset_bytes != 0) ||
        (w.has_offset && w.offset_bytes != w.scales_bytes)) {
        err = "embed_row: embedding planes do not match the loaded tensor shape";
        return false;
    }
    const auto* codes = static_cast<const uint8_t*>(w.data);
    const auto* scales = reinterpret_cast<const float*>(codes + w.codes_bytes);
    const auto* offsets = w.has_offset
                              ? reinterpret_cast<const float*>(codes + w.codes_bytes + w.scales_bytes)
                              : nullptr;
    const uint64_t group_offset = static_cast<uint64_t>(token) * row_groups;
    out.codes = codes + static_cast<uint64_t>(token) * row_codes;
    out.scales = scales + group_offset;
    out.offsets = offsets ? (offsets + group_offset) : nullptr;
    return true;
}

struct DoorbellAllocOps {
    bool (*alloc_host)(void** ptr, size_t bytes, void* ctx) = nullptr;
    bool (*device_pointer)(void** dev_ptr, void* host_ptr, void* ctx) = nullptr;
    void (*free_host)(void* ptr, void* ctx) = nullptr;
    const char* (*last_error)(void* ctx) = nullptr;
    void* ctx = nullptr;
};

template <typename DoorbellT>
uint64_t doorbell_init_host(int64_t n_embd, int64_t k, DoorbellT& db, const DoorbellAllocOps& ops) {
    db.n_embd = n_embd;
    db.k = k;
    uint64_t bytes = 0;
    auto alloc = [&](size_t n, void** h, void** d, const char* what) -> bool {
        if (!ops.alloc_host(h, n, ops.ctx)) {
            const char* msg = ops.last_error ? ops.last_error(ops.ctx) : "";
            std::fprintf(stderr, "doorbell_init: host allocation (%s) failed: %s\n", what, msg ? msg : "");
            return false;
        }
        if (!ops.device_pointer(d, *h, ops.ctx)) {
            std::fprintf(stderr, "doorbell_init: %s is not host USM\n", what);
            return false;
        }
        std::memset(*h, 0, n);
        bytes += n;
        return true;
    };
    if (!alloc(static_cast<size_t>(n_embd) * 4, reinterpret_cast<void**>(&db.h_x_f),
               reinterpret_cast<void**>(&db.d_x_f), "x_f")) return 0;
    if (!alloc(static_cast<size_t>(k) * 4, reinterpret_cast<void**>(&db.h_ids),
               reinterpret_cast<void**>(&db.d_ids), "ids")) return 0;
    if (!alloc(static_cast<size_t>(k) * 4, reinterpret_cast<void**>(&db.h_weights),
               reinterpret_cast<void**>(&db.d_weights), "weights")) return 0;
    if (!alloc(4, reinterpret_cast<void**>(&db.h_seq), reinterpret_cast<void**>(&db.d_seq), "seq")) return 0;
    if (!alloc(4, reinterpret_cast<void**>(&db.h_flag), reinterpret_cast<void**>(&db.d_flag), "flag")) return 0;
    return bytes;
}

template <typename DoorbellT>
void doorbell_free_host(DoorbellT& db, const DoorbellAllocOps& ops) {
    if (db.h_x_f) ops.free_host(db.h_x_f, ops.ctx);
    if (db.h_ids) ops.free_host(db.h_ids, ops.ctx);
    if (db.h_weights) ops.free_host(db.h_weights, ops.ctx);
    if (db.h_seq) ops.free_host(db.h_seq, ops.ctx);
    if (db.h_flag) ops.free_host(db.h_flag, ops.ctx);
    db = DoorbellT{};
}

template <typename DoorbellT>
void doorbell_reset_host(const DoorbellT& db) {
    if (db.h_seq) *db.h_seq = 0;
    if (db.h_flag) *static_cast<volatile uint32_t*>(db.h_flag) = 0;
}

inline uint64_t dump_stride_floats(const ll::LayerGeometry& g) {
    const uint64_t nvk = static_cast<uint64_t>(g.n_head_kv) * static_cast<uint64_t>(g.head_dim);
    return static_cast<uint64_t>(2) * static_cast<uint64_t>(g.n_embd) +
           static_cast<uint64_t>(2) * static_cast<uint64_t>(g.hc) +
           static_cast<uint64_t>(g.n_head) * static_cast<uint64_t>(g.head_dim) + 5 * nvk + 8;
}

struct BlockStageMask {
    bool run0 = false;
    bool run1 = false;
    bool run2 = false;
    bool run3 = false;
    bool run4 = false;
};

inline BlockStageMask compute_block_stage_mask(int half, int stage_prefix) {
    BlockStageMask m{};
    m.run0 = stage_prefix > 0 ? (stage_prefix >= 1) : (half == 0 || half == 1);
    m.run1 = stage_prefix > 0 ? (stage_prefix >= 2) : (half == 0 || half == 1);
    m.run2 = stage_prefix > 0 ? (stage_prefix >= 3) : (half == 0 || half == 1);
    m.run3 = stage_prefix > 0 ? (stage_prefix >= 4) : (half == 0 || half == 2);
    m.run4 = stage_prefix > 0 ? (stage_prefix >= 5) : (half == 0 || half == 2);
    return m;
}

}  // namespace archi_own::layer_driver_b70
