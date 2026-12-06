// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/conv_state_m17_b70.hpp - ArcHitecture Phase 17 Wave 2 (Track H2): the pure-host descriptor conversions of
// src/core/conversation_{state,snapshot}.cpp.  The engine's SessionState / QsaState / ModelGeometry are template
// parameters (read through their field names only), the kernel calls arrive as values: zero strata/, zero SYCL.
//   kv_layer_desc<QS>       QsaState -> cs::KvLayerDesc (pool pointers, ring / stream-map validity)
//   geom_desc<G>            ModelGeometry + page / n-gram / q4 constants -> cs::KvGeomDesc
//   layout_desc<SS>         SessionState carve -> cs::StateLayoutDesc (layers read only when the carve is inside the model)
//   stage_descs             one descriptor per layer-split stage
//   sync_pooled_mirrors     the carve's layers whose BF16 pooled-index mirror is made again, via a value-passed sync
//   make_source<Out>        cs::KvSourceDesc -> the engine's SessionKvSource
#pragma once

#include "runtime/conversation_state_b70.hpp"

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace archi_own::conv_state_m17 {
namespace cs = archi_own::conv_state;

template <class QS>
cs::KvLayerDesc kv_layer_desc(const QS& st) {
    cs::KvLayerDesc d;
    d.kv_mode = st.kv_mode; d.kv_int8 = st.kv_int8; d.kv_q4 = st.kv_q4; d.kv_hybrid = st.kv_hybrid; d.kv_rot = st.kv_rot;
    d.max_cells = st.max_cells; d.n_pages = st.n_pages; d.n_slots = st.n_slots; d.idx_pooled_rows = st.idx_pooled_rows;
    d.host_present = st.host.present();
    const auto& m = st.map;
    d.stream_map_ok = m.n_blocks == st.n_pages && m.n_slots == st.n_slots && m.page_table && m.slot_block &&
                      m.slot_stamp && m.slot_ref && m.ctl && m.miss_block && m.miss_slot;
    d.ring_ok = st.page_table && (st.kv_q4 ? st.k_q4 && st.v_q4
                                  : st.kv_int8 ? st.k_q && st.v_q && st.k_scale && st.v_scale : st.k_pool && st.v_pool);
    // k, v, k_scale, v_scale, pooled: a streamed layer's authoritative copy is its host pool; `resident` the VRAM slots
    const auto pools = [&](bool resident) -> std::array<void*, 5> {
        const bool host = st.kv_mode != 0 && !resident;
        if (st.kv_hybrid)
            return {host ? st.host.k_q : st.k_q, host ? st.host.v_q4 : st.v_q4, host ? st.host.k_scale : st.k_scale,
                    nullptr, st.idx_pooled};
        if (st.kv_q4) return {host ? st.host.k_q4 : st.k_q4, host ? st.host.v_q4 : st.v_q4, nullptr, nullptr, st.idx_pooled};
        if (st.kv_int8)
            return {host ? st.host.k_q : st.k_q, host ? st.host.v_q : st.v_q, host ? st.host.k_scale : st.k_scale,
                    host ? st.host.v_scale : st.v_scale, st.idx_pooled};
        return {host ? st.host.k_pool : st.k_pool, host ? st.host.v_pool : st.v_pool, nullptr, nullptr, st.idx_pooled};
    };
    d.pools = pools(false);
    d.resident_pools = pools(true);
    d.handle = &st;
    return d;
}

// `shapes` is the kernels' real QSA shapes; the q4 block is `q4_elems` values in `q4_bytes` bytes.
template <class G, class Shapes>
cs::KvGeomDesc geom_desc(const G& g, const Shapes& shapes, int64_t ng_hist, int64_t ng_hc_dim, int64_t q4_elems,
                         int64_t q4_bytes) {
    cs::KvGeomDesc d;
    d.key = {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads, g.ssm_v_heads, g.ssm_d_conv,
             g.ssm_conv_channels, g.ssm_value_dim, g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
             g.hc, g.hc_lr, g.n_expert, g.n_ff};
    d.page_size = shapes.page_size; d.idx_block = shapes.idx_block;
    d.ng_hist = ng_hist; d.ng_hc_dim = ng_hc_dim;
    d.q4_block_elems = q4_elems; d.q4_block_bytes = q4_bytes;
    return d;
}

// The layers' first ordinal and count: the session's carve, or every QSA layer of the model.
struct LayerSpan { int64_t first = 0, count = 0; bool inside = false; };
template <class SS>
LayerSpan layer_span(const SS& ss, bool carved, int64_t n_qsa) {
    LayerSpan s;
    s.first = carved ? ss.qsa_ord0 : 0;
    s.count = carved ? ss.qsa_alloc : n_qsa;
    s.inside = ss.qsa_states != nullptr && s.first >= 0 && s.count > 0 && s.count <= n_qsa - s.first;
    return s;
}

// The session's carve as a descriptor.  Only a carve that lies inside the model has its layers read; the header
// validates the carve again before it looks at them.  `ple_prev` is handed over by the writable overload only.
template <class SS, class KvDescFn>
cs::StateLayoutDesc layout_desc(const SS& ss, int64_t n_qsa, KvDescFn&& kv_desc, bool with_layers = true) {
    cs::StateLayoutDesc d;
    d.max_cells = ss.max_cells; d.layer_lo = ss.layer_lo; d.layer_hi = ss.layer_hi;
    d.qsa_ord0 = ss.qsa_ord0; d.qsa_alloc = ss.qsa_alloc; d.gdn_alloc = ss.gdn_alloc;
    d.gdn_state = ss.gdn_state; d.ple_hist = ss.ple_hist; d.has_qsa_states = ss.qsa_states != nullptr;
    const LayerSpan sp = layer_span(ss, d.carved(), n_qsa);
    if (with_layers && sp.inside)
        for (int64_t j = 0; j < sp.count; ++j) {
            const auto& st = ss.qsa_states[sp.first + j];
            d.layers.push_back({kv_desc(st), st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos});
        }
    return d;
}

template <class Stage, class LayoutFn>
std::vector<cs::StageDesc> stage_descs(const std::vector<Stage>& stages, LayoutFn&& layout_rw) {
    std::vector<cs::StageDesc> out(stages.size());
    for (size_t i = 0; i < stages.size(); ++i) {
        out[i].has_session = stages[i].session != nullptr;
        out[i].device = stages[i].device;
        if (stages[i].session) out[i].session = layout_rw(*stages[i].session);
    }
    return out;
}

// A restore writes idx_pooled only; the BF16 mirror is made again from it, every row.  A layer without a mirror is
// skipped.  `sync(src, dst, elems)` is the engine's conversion kernel.
template <class SS, class SyncFn>
void sync_pooled_mirrors(const SS& ss, int64_t n_qsa, int64_t idx_key_dim, bool carved, SyncFn&& sync) {
    const LayerSpan sp = layer_span(ss, carved, n_qsa);
    if (!sp.inside) return;
    for (int64_t j = 0; j < sp.count; ++j) {
        const auto& st = ss.qsa_states[sp.first + j];
        if (st.idx_pooled_bf16 != nullptr && st.idx_pooled != nullptr && st.idx_pooled_rows > 0)
            sync(st.idx_pooled, st.idx_pooled_bf16, st.idx_pooled_rows * idx_key_dim);
    }
}

template <class Out>
Out make_source(cs::KvSourceDesc& d) {
    return Out{d.format, d.cells, d.heads, d.head_dim, d.page_size, d.pooled_rows, d.idx_dim, d.sizes,
               std::move(d.read), std::move(d.error)};
}

template <class Out>
std::vector<Out> make_sources(std::vector<cs::KvSourceDesc>& made) {
    std::vector<Out> out;
    out.reserve(made.size());
    for (auto& d : made) out.push_back(make_source<Out>(d));
    return out;
}

}  // namespace archi_own::conv_state_m17
