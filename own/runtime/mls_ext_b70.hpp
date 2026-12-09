// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/mls_ext_b70.hpp - ArcHitecture Phase 16 Wave 2 Track H2-C1:
// MIT-licensed helpers extracted from src/core/{mtp,layer,session}.cpp (zero strata/* or SYCL deps).
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>

namespace archi_own::mls_ext_b70 {

// ---- shared geometry and QSA shape conversions (mtp.cpp / layer.cpp / session.cpp) ----

template <class GeomT, class RealShapesFn>
inline auto shapes_of(const GeomT& g, RealShapesFn&& real_shapes) {
    auto s = real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    return s;
}

template <class OutGeom, class InGeom>
inline OutGeom to_ll_geom(const InGeom& g) {
    OutGeom lg{};
    lg.n_layers = g.n_layers;
    lg.n_embd = g.n_embd;
    lg.n_ff = g.n_ff;
    lg.hc = g.hc;
    lg.hc_lr = g.hc_lr;
    lg.n_expert = g.n_expert;
    lg.qsa_interval = g.qsa_interval;
    lg.n_head = g.n_head;
    lg.n_head_kv = g.n_head_kv;
    lg.head_dim = g.head_dim;
    lg.idx_q_heads = g.idx_q_heads;
    lg.idx_key_dim = g.idx_key_dim;
    lg.ssm_conv_channels = g.ssm_conv_channels;
    lg.ssm_value_dim = g.ssm_value_dim;
    lg.ssm_v_heads = g.ssm_v_heads;
    lg.ssm_state_size = g.ssm_state_size;
    lg.ssm_d_conv = g.ssm_d_conv;
    return lg;
}

template <class OutShapes, class InShapes>
inline OutShapes to_ll_qsa_shapes(const InShapes& s) {
    OutShapes out{};
    out.n_head = s.n_head;
    out.n_head_kv = s.n_head_kv;
    out.head_dim = s.head_dim;
    out.idx_n_head = s.idx_n_head;
    out.idx_dim = s.idx_dim;
    out.n_rot = s.n_rot;
    out.idx_block = s.idx_block;
    out.idx_top_k = s.idx_top_k;
    out.page_size = s.page_size;
    return out;
}

template <class OutShapes, class InShapes, class RealShapesFn>
inline OutShapes from_ll_qsa_shapes(const InShapes& s, RealShapesFn&& real_shapes) {
    OutShapes out = real_shapes();
    out.n_head = s.n_head;
    out.n_head_kv = s.n_head_kv;
    out.head_dim = s.head_dim;
    out.idx_n_head = s.idx_n_head;
    out.idx_dim = s.idx_dim;
    out.n_rot = s.n_rot;
    out.idx_block = s.idx_block;
    out.idx_top_k = s.idx_top_k;
    out.page_size = s.page_size;
    return out;
}

inline uint64_t q8k_bytes_for(int64_t n, int64_t elems_per_block, int64_t bytes_per_block) {
    return static_cast<uint64_t>(n / elems_per_block) * static_cast<uint64_t>(bytes_per_block);
}

// ---- MtpDrafter teardown, coupled sampling / history, and staging scope guard (mtp.cpp) ----

template <class Ops, class SelfT>
inline void mtp_destroy(SelfT& s) {
    if (s.cs) Ops::stream_sync(s.cs);
    for (auto& e : s.prefill_exec) if (e) Ops::graph_destroy(e);
    for (auto& e : s.prefill_dev_exec) if (e) Ops::graph_destroy(e);
    if (s.pf_dev) Ops::free(s.pf_dev);
    if (s.pf_ev) Ops::event_destroy(s.pf_ev);
    if (s.pf_host) Ops::free(s.pf_host);
    for (auto& e : s.round_exec) if (e) Ops::graph_destroy(e);
    for (auto& e : s.step_exec) if (e) Ops::graph_destroy(e);
    for (auto& e : s.round_exec_c) if (e) Ops::graph_destroy(e);
    for (auto& e : s.step_exec_c) if (e) Ops::graph_destroy(e);
    if constexpr (requires { s.round_exec_b; }) {
        for (auto& e : s.round_exec_b) if (e) Ops::graph_destroy(e);
    }
    if constexpr (requires { s.step_exec_b; }) {
        for (auto& e : s.step_exec_b) if (e) Ops::graph_destroy(e);
    }
    if (s.cparams) Ops::free(s.cparams);
    if (s.cring) Ops::free(s.cring);
    if (s.dinv) Ops::free(s.dinv);
    if (s.cscratch) Ops::free(s.cscratch);
    if (s.h_cparams) Ops::free(s.h_cparams);
    if (s.h_chist) Ops::free(s.h_chist);
    if (s.ev_chain) Ops::event_destroy(s.ev_chain);
    for (auto* e : s.ev_step) if (e) Ops::event_destroy(e);
    if (s.h_force) Ops::free(s.h_force);
    if (s.cs) Ops::stream_destroy(s.cs);
    if (s.side) Ops::stream_destroy(s.side);
    if (s.owns_weights && s.dense) Ops::free(s.dense);
    if (s.owns_weights && s.experts) Ops::free(s.experts);
    if (s.state_arena) Ops::free(s.state_arena);
    if (s.arena) Ops::free(s.arena);
    if (s.head_logits) Ops::free(s.head_logits);
    if (s.owns_draft_head && s.dhead) Ops::free(s.dhead);
    if (s.owns_draft_head && s.dvocab) Ops::free(s.dvocab);
    void* hosts[] = {s.h_tok, s.h_step, s.h_pos, s.h_row, s.h_out, s.h_prob};
    for (void* h : hosts) if (h) Ops::free(h);
}

template <class Ops, class SelfT, class SamplerParamsT>
inline void mtp_set_draft_sampling(SelfT& s, const SamplerParamsT& sp) {
    s.coupled_active = s.coupled_ok && !sp.greedy && sp.temperature > 0.0f;
    if (!s.coupled_active) return;
    *s.h_cparams = sp;
    if constexpr (requires { s.bias_dev; }) {
        if (s.bias_dev != nullptr) s.h_cparams->logit_bias = s.bias_dev;
    }
    std::fill(s.h_chist, s.h_chist + Ops::kCoupledHistCap, -1);
}

template <class Ops, class SelfT>
inline void mtp_set_draft_bias(SelfT& s, const float* d_bias, const float* h_scale, const float* m_scale) {
    if (d_bias != nullptr && s.bias_dev_captured != nullptr && d_bias != s.bias_dev_captured) {
        if (s.cs) Ops::stream_sync(s.cs);
        for (auto& e : s.round_exec_b) { if (e) { Ops::graph_destroy(e); e = nullptr; } }
        for (auto& e : s.step_exec_b)  { if (e) { Ops::graph_destroy(e); e = nullptr; } }
        s.bias_dev_captured = nullptr;
    }
    s.bias_dev = d_bias;
    s.h_bias_scale = h_scale;
    s.m_bias_scale = m_scale;
    if (s.coupled_active && s.h_cparams != nullptr) {
        const float sc = (d_bias != nullptr) ? (h_scale != nullptr ? *h_scale : 1.0f) : 0.0f;
        s.h_cparams->logit_bias = (sc != 0.0f) ? d_bias : nullptr;
        s.h_cparams->bias_scale = sc;
    }
}

template <class Ops, class SelfT>
inline void mtp_set_draft_history(SelfT& s, const int32_t* tail, int64_t n_tail, int32_t next) {
    if (!s.coupled_active) return;
    const int h = Ops::coupled_hist_len(s.h_cparams->penalty_last_n, Ops::kCoupledHistCap);
    Ops::coupled_hist_base(tail, n_tail, next, h, s.h_chist + (Ops::kCoupledHistCap - h));
}

template <class SelfT, class Fn>
inline decltype(auto) mtp_clear_staging_guard(SelfT& s, Fn&& fn) {
    struct Guard {
        SelfT& s;
        ~Guard() {
            s.staging_slab = nullptr;
            s.staging_slab_bytes = 0;
            s.staging_events = nullptr;
            s.staging_event_count = 0;
        }
    } guard{s};
    return fn();
}

// ---- Layer runtime flags, GDN zero-state, QSA resolve, and adapter builders (layer.cpp) ----

inline bool kv_ring_off_env() {
    static const bool v = archi::env::get("ARCHI_KV_RING_OFF") != nullptr;
    return v;
}

inline bool kv_main_off_env() {
    static const bool v = archi::env::get("ARCHI_KV_MAIN_OFF") != nullptr;
    return v;
}

struct LayerRuntimeFlags {
    bool shared_early = true;
    bool fused_gr = false;
    bool fast_attn = true;
    bool publish_kernel = true;
    bool fused_gdn = true;
    bool fast_select = true;
    bool native_bf16_projections = false;
    bool native_flash_attn_short = false;
    bool kv_int8 = false;
    bool kv_q4 = false;
    bool kv_hybrid = false;
    bool kv_int8_rot = false;
    int64_t kv_resident = 0;
    uint64_t kv_host_bytes = 0;

    void set_native_bf16(bool enabled) { native_bf16_projections = enabled; }
    void set_native_flash_attn_short(bool enabled) { native_flash_attn_short = enabled; }
    void set_kv_int8(bool enabled) { kv_int8 = enabled; }
    void set_kv_int8_rotate(bool enabled) { kv_int8_rot = enabled; }
    void set_kv_q4(bool enabled) { kv_q4 = enabled; }
    void set_kv_hybrid(bool enabled) { kv_hybrid = enabled; }
    void set_kv_resident(int64_t cells) { kv_resident = cells > 0 ? cells : 0; }
    void set_publish_kernel(bool enabled) { publish_kernel = enabled; }
    void set_fused_gdn(bool enabled) { fused_gdn = enabled; }
    void set_fast_select(bool enabled) { fast_select = enabled; }
    void set_fast_attn(bool enabled) { fast_attn = enabled; }
    void set_fused_gr(bool enabled) { fused_gr = enabled; }
    void set_shared_early(bool enabled) { shared_early = enabled; }
    static constexpr int64_t kv_resident_min() { return 20480; }

    template <class CfgT, class ElasticRegT>
    CfgT current_kv_runtime_cfg(const ElasticRegT& reg) const {
        CfgT cfg{};
        cfg.kv_resident = kv_resident;
        cfg.kv_resident_min = kv_resident_min();
        cfg.ring_off = kv_ring_off_env();
        cfg.main_off = kv_main_off_env();
        cfg.kv_elastic = reg.enabled;
        cfg.kv_elastic_init = reg.init_cells;
        cfg.kv_hybrid = kv_hybrid;
        cfg.kv_int8 = kv_int8;
        cfg.kv_int8_rot = kv_int8_rot;
        cfg.kv_q4 = kv_q4;
        return cfg;
    }
};

template <class ElasticRegT>
inline void set_kv_elastic(ElasticRegT& reg, bool enabled, int64_t init_cells, bool vmm_avail) {
    reg.enabled = enabled && vmm_avail;
    if (init_cells > 0) reg.init_cells = init_cells;
}

template <class BuffersT, class GeomT, class MemsetAsyncFn>
inline void gdn_buffers_zero_state(const BuffersT& b, const GeomT& g, void* stream, MemsetAsyncFn&& memset_async) {
    const uint64_t st = static_cast<uint64_t>(g.ssm_state_size) * g.ssm_v_heads * g.ssm_state_size * sizeof(float);
    const uint64_t cs = static_cast<uint64_t>(g.ssm_conv_channels) * (g.ssm_d_conv - 1) * sizeof(float);
    memset_async(b.state, 0, st, stream);
    memset_async(b.conv_state, 0, cs, stream);
}

template <class QsaStateT, class GeomT, class PoolsFn, class FmtFn, class ShapesFn, class ResolveFn>
inline void qsa_kv_resolve(const QsaStateT& st, const GeomT& g, const int32_t* ids, const int32_t* steps,
                           int64_t n_q, int64_t cap, void* stream, PoolsFn&& attn_pools, FmtFn&& kv_format,
                           ShapesFn&& shapes_fn, ResolveFn&& resolve_fn) {
    if (st.kv_mode != 1) return;
    resolve_fn(st.map, attn_pools(st), st.host, kv_format(st), ids, steps, n_q, cap, shapes_fn(g), stream);
}

template <class OutOps, class Traits>
inline OutOps build_ll_buf_ops() {
    OutOps ops{};
    ops.q8k_bytes = [](int64_t n, void*) { return Traits::q8k_bytes(n); };
    ops.shared_expert_scratch_bytes = [](int64_t n_ff, void*) {
        return static_cast<uint64_t>(Traits::shared_expert_scratch_bytes(n_ff));
    };
    ops.gr_workspace_bytes = [](int64_t n_embd, int64_t hc, int64_t hc_lr, void*) {
        return static_cast<uint64_t>(Traits::gr_workspace_bytes(n_embd, hc, hc_lr));
    };
    return ops;
}

template <class OutOps, class LlQsaShapesT, class QsaShapesT, class Traits>
inline OutOps build_ll_qsa_ops() {
    OutOps ops{};
    ops.q8k_bytes = [](int64_t n, void*) { return Traits::q8k_bytes(n); };
    ops.qsa_selection_width = [](int64_t max_cells_cap, const LlQsaShapesT& s, void*) {
        return static_cast<int64_t>(
            Traits::qsa_selection_width(max_cells_cap, from_ll_qsa_shapes<QsaShapesT>(s, Traits::qsa_real_shapes)));
    };
    ops.qsa_decode_attn_scratch_floats = [](int64_t cap, const LlQsaShapesT& s, void*) {
        return static_cast<uint64_t>(
            Traits::qsa_decode_attn_scratch_floats(cap, from_ll_qsa_shapes<QsaShapesT>(s, Traits::qsa_real_shapes)));
    };
    ops.kv_stream_map_bytes = [](int64_t slots, void*) {
        return static_cast<uint64_t>(Traits::kv_stream_map_bytes(slots));
    };
    ops.kv_q4_bytes_per_head = [](int head_dim, void*) {
        return static_cast<uint64_t>(Traits::kv_q4_bytes_per_head(head_dim));
    };
    ops.kv_q4_bytes_per_cell = [](const LlQsaShapesT& s, void*) {
        return static_cast<uint64_t>(
            Traits::kv_q4_bytes_per_cell(from_ll_qsa_shapes<QsaShapesT>(s, Traits::qsa_real_shapes)));
    };
    ops.kv_q8_bytes_per_cell = [](const LlQsaShapesT& s, void*) {
        return static_cast<uint64_t>(
            Traits::kv_q8_bytes_per_cell(from_ll_qsa_shapes<QsaShapesT>(s, Traits::qsa_real_shapes)));
    };
    ops.qsa_step_bytes = [](void*) { return static_cast<uint64_t>(Traits::qsa_step_bytes()); };
    ops.topk_max_cells = Traits::k_topk_max_cells;
    ops.kv_q8_group = Traits::k_kv_q8_group;
    return ops;
}

template <class OutOps, class VmmRangeT, class VmmChunkT, class Traits>
inline OutOps build_vmm_ops() {
    OutOps ops{};
    ops.granularity = [](void*) { return Traits::vmm_granularity(); };
    ops.range_create = [](void*) -> void* { return new VmmRangeT(); };
    ops.range_destroy = [](void* r, void*) { delete static_cast<VmmRangeT*>(r); };
    ops.range_reserve = [](void* r, uint64_t bytes, void*) { return static_cast<VmmRangeT*>(r)->reserve(bytes); };
    ops.range_base = [](void* r, void*) { return static_cast<VmmRangeT*>(r)->base(); };
    ops.range_chunks = [](void* r, void*) { return static_cast<VmmRangeT*>(r)->chunks(); };
    ops.range_mapped = [](void* r, int64_t c, void*) { return static_cast<VmmRangeT*>(r)->mapped(c); };
    ops.range_mapped_count = [](void* r, void*) { return static_cast<VmmRangeT*>(r)->mapped_count(); };
    ops.range_map_range = [](void* r, int64_t c0, int64_t c1, const std::function<VmmChunkT()>& take, void*) {
        return static_cast<VmmRangeT*>(r)->map_range(c0, c1, take);
    };
    ops.range_unmap = [](void* r, int64_t c, void*) { return static_cast<VmmRangeT*>(r)->unmap(c); };
    ops.gpu_memset = [](void* dst, int val, size_t bytes, void*) { return Traits::gpu_memset(dst, val, bytes); };
    ops.gpu_device_sync = [](void*) { return Traits::gpu_device_sync(); };
    ops.gpu_last_error = [](void*) { return Traits::gpu_last_error(); };
    return ops;
}

template <class OutOps, class EventT, class Traits>
inline OutOps build_stage_timer_ops() {
    OutOps ops{};
    ops.event_create = [](void** out, bool timing, void*) -> bool {
        EventT* ev = nullptr;
        if (!Traits::event_create(&ev, timing)) return false;
        *out = static_cast<void*>(ev);
        return true;
    };
    ops.event_record = [](void* ev, void* stream, void*) {
        Traits::event_record(static_cast<EventT*>(ev), stream);
    };
    ops.event_elapsed_ms = [](float* out_ms, void* ev_a, void* ev_b, void*) -> bool {
        return Traits::event_elapsed_ms(out_ms, static_cast<EventT*>(ev_a), static_cast<EventT*>(ev_b));
    };
    ops.device_sync = [](void*) { Traits::gpu_device_sync(); };
    ops.write_report = [](const char* data, size_t size, void*) { std::fwrite(data, 1, size, stderr); };
    return ops;
}

template <class OutOps, class Traits>
inline OutOps build_doorbell_ops() {
    OutOps ops{};
    ops.alloc_host = [](void** p, size_t n, void*) { return Traits::alloc_host(p, n); };
    ops.device_pointer = [](void** d, void* h, void*) { return Traits::device_pointer(d, h); };
    ops.free_host = [](void* p, void*) { Traits::free_host(p); };
    ops.last_error = [](void*) { return Traits::gpu_last_error(); };
    return ops;
}

// ---- Session RoPE release, SessionLoopScratch wiring, and size/status helpers (session.cpp) ----

template <class DstStatus, class SrcStatus>
inline DstStatus map_gpu_status(SrcStatus st) {
    if (st == SrcStatus::Done) return DstStatus::Done;
    if (st == SrcStatus::Failed) return DstStatus::Failed;
    return DstStatus::Pending;
}

inline int session_tg_flush_us() {
    static const int v = [] {
        const char* e = archi::env::get("ARCHI_TG_FLUSH_US");
        return e ? std::atoi(e) : 2000;
    }();
    return v;
}

template <class OutOps, class GeomT, class Traits>
inline OutOps build_session_size_ops(const GeomT* g) {
    OutOps ops{};
    ops.ng_hist = Traits::k_ng_hist;
    ops.ng_hc_dim = Traits::k_ng_hc_dim;
    ops.ctx = const_cast<GeomT*>(g);
    ops.gdn_buffers_bytes = [](void* c) { return Traits::gdn_buffers_bytes(*static_cast<const GeomT*>(c)); };
    ops.qsa_state_bytes = [](int64_t mc, bool own_rope, void* c) {
        return Traits::qsa_state_bytes(*static_cast<const GeomT*>(c), mc, own_rope);
    };
    ops.qsa_buffers_bytes = [](int64_t mc, void* c) {
        return Traits::qsa_buffers_bytes(*static_cast<const GeomT*>(c), mc);
    };
    ops.moe_buffers_bytes = [](int64_t k, void* c) {
        return Traits::moe_buffers_bytes(*static_cast<const GeomT*>(c), k);
    };
    ops.block_buffers_bytes = [](void* c) { return Traits::block_buffers_bytes(*static_cast<const GeomT*>(c)); };
    return ops;
}

template <class SessionStateT, class ReleaseFn>
inline void session_release_rope(SessionStateT& s, ReleaseFn&& release_rope) {
    for (int64_t j = 0; s.qsa_states && j < s.qsa_alloc; ++j) {
        auto& st = s.qsa_states[s.qsa_ord0 + j];
        if (st.owns_rope) {
            release_rope(st.cos_tab);
            st.owns_rope = false;
        }
    }
}

template <class ScratchT, class EventT, class Traits, class DriverInitFn>
inline bool session_loop_scratch_init_bridge(ScratchT& sc, size_t parts_bytes_in, std::string& err,
                                             DriverInitFn&& driver_init) {
    struct Ops {
        ScratchT* self;
        bool alloc_host(float** p, size_t b) const { return Traits::alloc_host(reinterpret_cast<void**>(p), b); }
        std::string last_error() const { return Traits::last_error(); }
        bool event_create(void** ev) const { return Traits::event_create(reinterpret_cast<EventT**>(ev)); }
        bool pin_host_thread() const {
            const auto cores = Traits::physical_cores(false);
            if (cores.empty()) return false;
            self->pinned_core = Traits::pin_current_thread(cores[0]);
            return true;
        }
        void note_owned_thread() const { Traits::note_owned_thread(); }
        void name_host_thread(const char* name) const { Traits::name_this_thread(name); }
        void free_scratch() const { self->free(); }
    };
    void* probe_v = sc.probe;
    const bool ok = driver_init(sc.y_miss, probe_v, sc.parts_bytes, sc.pinned, parts_bytes_in, err, Ops{&sc});
    sc.probe = static_cast<EventT*>(probe_v);
    return ok;
}

template <class ScratchT, class EventT, class Traits, class DriverFreeFn>
inline void session_loop_scratch_free_bridge(ScratchT& sc, DriverFreeFn&& driver_free) {
    struct Ops {
        ScratchT* self;
        void restore_thread_affinity() const {
            Traits::restore_thread_affinity(self->pinned_core);
            self->pinned_core = {};
        }
        void event_destroy(void* ev) const { Traits::event_destroy(static_cast<EventT*>(ev)); }
        void free_host(void* p) const { Traits::free_host(p); }
    };
    void* probe_v = sc.probe;
    driver_free(sc.y_miss, probe_v, sc.parts_bytes, sc.pinned, Ops{&sc});
    sc.probe = static_cast<EventT*>(probe_v);
}

template <class TokenGraphT, class GraphDestroyFn>
inline void token_graph_free(TokenGraphT& tg, GraphDestroyFn&& graph_destroy) {
    if (tg.exec) graph_destroy(tg.exec);
    tg = TokenGraphT{};
}

}  // namespace archi_own::mls_ext_b70
