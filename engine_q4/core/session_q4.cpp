// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// engine_q4/core/session_q4.cpp - Wave 5a: dedicated Q4 (Qwen4-35B-A3B) session orchestration facade.
// Decoupled from engine/core/session.cpp (0-line modified for mainline invariance) and prepared with Q4 segment
// boundary hooks (Prelude L0..11 / Core L12..27 / Coda L28..39) for Wave 5b 4-subgraph Adaptive Looped execution.

#include "archi/core/session.hpp"
#include "runtime/core_adapters_m19_b70.hpp"
#include "runtime/generate_m17_b70.hpp"
#include "runtime/layer_layout_b70.hpp"
#include "runtime/q4_segment_bounds_q4.hpp"
#include "runtime/session_driver_b70.hpp"
#include "runtime/hcw_driver_b70.hpp"
#include "runtime/mls_ext_b70.hpp"
#include "archi/core/progress.hpp"
#include "archi/core/gpu.hpp"

#include "archi/kernels/qsa.hpp"
#include "archi/kernels/elementwise.hpp"
#include "archi/kernels/quantize_act.hpp"
#include "archi/kernels/s2_expert_grouped.hpp"
#include "archi/kernels/cpu/pool.hpp"
#include "archi/platform/aux_cpus.hpp"
#include "archi/platform/thread_name.hpp"
#include "archi/kernels/ngram.hpp"
#include "archi/kernels/mrope.hpp"

#include <utility>
#include <vector>

namespace archi::core {
namespace {

namespace ll = archi_own::layer_layout_b70;
namespace sd = archi_own::session_driver_b70;
namespace mls = archi_own::mls_ext_b70;
namespace ca19 = archi_own::core_adapters_m19_b70;
namespace q4s = archi_own::q4_segments;

inline ll::LayerGeometry to_ll_geom(const ModelGeometry& g) { return mls::to_ll_geom<ll::LayerGeometry>(g); }

struct SessionSizeTraits {
    static constexpr auto k_ng_hist = archi::kernels::NG_HIST;
    static constexpr auto k_ng_hc_dim = archi::kernels::NG_HC_DIM;
    ARCHI_FWD_EACH(, archi::core, gdn_buffers_bytes, qsa_state_bytes, qsa_buffers_bytes, moe_buffers_bytes, block_buffers_bytes)
};

struct SessionScratchTraits {
    ARCHI_FWD_EACH(, archi::gpu, alloc_host, last_error, event_create, event_destroy)
    static void free_host(void* p) { archi::gpu::free(p); }
    ARCHI_FWD_EACH(, archi::kernels::cpu, physical_cores, pin_current_thread, restore_thread_affinity)
    ARCHI_FWD(note_owned_thread, archi::aux_cpus::note_owned_thread)
    ARCHI_FWD(name_this_thread, archi::platform::name_this_thread)
};

inline ll::SessionSizeOps make_session_ops(const ModelGeometry* g) {
    return mls::build_session_size_ops<ll::SessionSizeOps, ModelGeometry, SessionSizeTraits>(g);
}

struct SessionOps {
    using Graph = archi::gpu::Graph;
    using Event = archi::gpu::Event;
    using Shapes = archi::kernels::QsaShapes;
    ARCHI_FWD_EACH(, archi::gpu, copy_async, memset_async, graph_launch, last_error, stream_sync, stream_create,
                   stream_destroy, stream_idle, begin_capture, end_capture, abandon_capture, event_destroy)
    ARCHI_FWD_EACH(, archi::gpu, event_record, event_elapsed_ms, alloc_device, graph_destroy, device_sync, device_pointer)

    const ModelGeometry* g = nullptr;
    const WeightTable* tables = nullptr;
    SessionState* s = nullptr;
    const float* parts_ro = nullptr;
    PoolFn pool_fn = nullptr;
    HitFn hits_fn = nullptr;
    void* user = nullptr;
    const TokenHits* token_hits = nullptr;

    sd::Status stream_status(void* cs) const { return mls::map_gpu_status<sd::Status>(archi::gpu::stream_status(cs)); }
    bool event_create(Event** e, bool timing = false) const { return archi::gpu::event_create(e, timing); }
    sd::Status event_status(Event* e) const { return mls::map_gpu_status<sd::Status>(archi::gpu::event_status(e)); }
    void free_device(void* p) const { archi::gpu::free(p); }

    uint64_t gdn_state_floats() const { return ll::compute_gdn_state_floats(to_ll_geom(*g)); }
    uint64_t ple_hist_bytes() const { return ll::compute_ple_hist_bytes(archi::kernels::NG_HIST, archi::kernels::NG_HC_DIM); }
    bool is_qsa(int64_t layer) const { return is_qsa_layer(*g, layer); }
    int64_t gdn_ordinal(int64_t layer) const { return ll::compute_gdn_ordinal(to_ll_geom(*g), layer); }
    int64_t n_qsa_layers() const { return g->n_qsa_layers(); }
    QsaState* new_qsa_states() const { return new QsaState[static_cast<size_t>(g->n_qsa_layers())](); }
    Shapes shapes() const { return mls::shapes_of(*g, [] { return archi::kernels::qsa_real_shapes(); }); }
    template <class Step> void step_fill(Step&& host_step, int64_t pos, const Shapes& sh) const { qsa_step_fill(std::forward<Step>(host_step), pos, sh); }
    void qsa_state_zero(QsaState& st, void* cs) const { archi::core::qsa_state_zero(st, *g, cs); }
    void gdn_buffers_init(void* base, GdnBuffers& out) const { archi::core::gdn_buffers_init(*g, base, out); }
    uint64_t qsa_state_init(int64_t max_cells, void* base, QsaState& out, QsaState* share_rope) const {
        return archi::core::qsa_state_init(*g, max_cells, base, out, share_rope, 0, false);
    }
    void qsa_buffers_init(int64_t max_cells, void* base, QsaBuffers& out) const { archi::core::qsa_buffers_init(*g, max_cells, base, out); }
    void moe_buffers_init(int64_t k, void* base, MoEBuffers& out) const { archi::core::moe_buffers_init(*g, k, base, out); }
    void block_buffers_init(void* base, BlockBuffers& out) const { archi::core::block_buffers_init(*g, base, out); }

    bool layer_pre(int64_t l, QsaState& qst, void* cs, int half, int stage_prefix, std::string& err) const {
        return block_layer_pre(*tables, *g, l, 0, 0, s->gdn, qst, s->qsa_bufs, s->moe, s->k, s->block, cs, err,
                               s->db, s->ple.ready() ? &s->ple : nullptr, half, stage_prefix);
    }
    bool layer_post(int64_t l, void* cs, const float* parts, std::string& err) const {
        return block_layer_post(*tables, *g, l, s->k, s->moe, s->block, parts, cs, err);
    }
    bool layer_direct(int64_t l, int64_t pos, int32_t pos_base, int64_t qsa_idx, void* cs, std::string& err) const {
        return block_layer(*tables, *g, l, pos, pos_base, s->gdn, s->qsa_states[qsa_idx], s->qsa_bufs, s->moe,
                           s->k, s->block, parts_ro, cs, err, nullptr, s->ple.ready() ? &s->ple : nullptr);
    }
    void doorbell_reset() const { archi::core::doorbell_reset(*s->db); }
    void doorbell_wait(void* cs) const { archi::kernels::doorbell_wait(s->db->d_flag, s->db->d_seq, cs); }
    void copy_from_mapped(float* dst, float* src, int64_t n, void* cs) const { archi::kernels::copy_from_mapped(dst, src, n, cs); }

    bool has_pool() const { return pool_fn != nullptr; }
    void pool(const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k, float* out) const {
        pool_fn(user, x_f, ids, weights, n_embd, k, out);
    }
    bool has_hits() const { return hits_fn != nullptr; }
    void hits_launch(void* cs, const int32_t* ids, int64_t k) const { hits_fn(user, cs, HitPhase::Launch, ids, k); }
    void hits_combine(void* cs) const { hits_fn(user, cs, HitPhase::Combine, nullptr, 0); }

    bool hits_valid() const { return token_hits != nullptr; }
    bool hits_on() const { return token_hits->on(); }
    void hit_stage(int64_t l, void* cs) const {
        ca19::launch_session_hit_stage(
            *s, *token_hits, *g, l, cs,
            [](auto&&... a) { archi::kernels::moe_hit_select(std::forward<decltype(a)>(a)...); },
            [](auto&&... a) { archi::kernels::quantize_q8_0_scaled(std::forward<decltype(a)>(a)...); },
            [](auto&&... a) { archi::kernels::moe_hit_grouped_s2_dev(std::forward<decltype(a)>(a)...); });
    }
    void hit_add(float* parts_dev, void* cs) const {
        archi::kernels::moe_hit_add(parts_dev, token_hits->hit_out, token_hits->d_dst, token_hits->d_count, s->k, g->n_embd, cs);
    }
    int flush_us() const { return mls::session_tg_flush_us(); }
    ARCHI_FWD_EACH(, archi::core, progress_at, progress_beat)
};

}

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo, int64_t layer_hi) {
    (void) q4s::valid_layer_window(g.n_layers, layer_lo, layer_hi);
    return ll::compute_session_layout_cb(to_ll_geom(g), max_cells, k, layer_lo, layer_hi, make_session_ops(&g)).alloc_bytes;
}
uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s, int64_t layer_lo, int64_t layer_hi) {
    const auto lay = ll::compute_session_layout_cb(to_ll_geom(g), max_cells, k, layer_lo, layer_hi, make_session_ops(&g));
    SessionOps ops{.g = &g};
    return sd::init(ops, max_cells, k, base, s, lay);
}
void session_release(SessionState& s) { mls::session_release_rope(s, [](float* p) { archi::kernels::rope_table_release(p); }); }
void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, void* stream) { SessionOps ops{.g = &g}; sd::zero(ops, s, g, R_init, stream); }
void gdn_point_at(const ModelGeometry& g, int64_t layer, SessionState& s) { SessionOps ops{.g = &g}; sd::gdn_point_at(ops, g, layer, s); }
void stage_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s) { SessionOps ops{.g = &g}; sd::stage_token(ops, g, pos, pos_base, s); }
bool session_capture(const WeightTable& tables, const ModelGeometry& g, SessionState& s, const float* parts, SessionGraphs& gr, std::string& err, bool split) {
    SessionOps ops{.g = &g, .tables = &tables, .s = &s};
    return sd::capture(ops, g, s, parts, gr, err, split);
}
bool session_replay(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, std::string& err) { SessionOps ops{.g = &g}; return sd::replay(ops, g, pos, pos_base, s, gr, stream, err); }
bool session_replay_full(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, std::string& err) { SessionOps ops{.g = &g}; return sd::replay_full(ops, g, pos, pos_base, s, gr, stream, err); }
bool session_replay_stages_per_layer(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, std::vector<double>& mixer_per_layer, double& ms_ffn, double& ms_post, std::string& err) {
    SessionOps ops{.g = &g};
    return sd::replay_stages_per_layer(ops, g, pos, pos_base, s, gr, stream, mixer_per_layer, ms_ffn, ms_post, err);
}
bool session_replay_stages(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, double& ms_mixer, double& ms_ffn, double& ms_post, std::string& err) {
    SessionOps ops{.g = &g};
    return sd::replay_stages(ops, g, pos, pos_base, s, gr, stream, ms_mixer, ms_ffn, ms_post, err);
}
bool session_replay_stage_sweep(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, int k, double& ms, std::string& err) {
    SessionOps ops{.g = &g};
    return sd::replay_stage_sweep(ops, g, pos, pos_base, s, gr, stream, k, ms, err);
}
bool session_replay_stage_prefixes(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, std::vector<double>& stage_ms, std::vector<double>& mixer_per_layer, std::string& err) {
    SessionOps ops{.g = &g};
    return sd::replay_stage_prefixes(ops, g, pos, pos_base, s, gr, stream, stage_ms, mixer_per_layer, err);
}
void session_graphs_free(SessionGraphs& gr) { SessionOps ops{}; sd::graphs_free(ops, gr); }

bool SessionLoopScratch::init(size_t parts_bytes_in, std::string& err) {
    return mls::session_loop_scratch_init_bridge<SessionLoopScratch, archi::gpu::Event, SessionScratchTraits>(
        *this, parts_bytes_in, err,
        [](auto&&... a) { return archi_own::hcw_driver_b70::session_loop_scratch_init(std::forward<decltype(a)>(a)...); });
}
void SessionLoopScratch::free() {
    mls::session_loop_scratch_free_bridge<SessionLoopScratch, archi::gpu::Event, SessionScratchTraits>(
        *this,
        [](auto&&... a) { archi_own::hcw_driver_b70::session_loop_scratch_free(std::forward<decltype(a)>(a)...); });
}

bool session_loop(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, PoolFn pool, HitFn hits, void* user, bool overlap, void* stream, std::string& err, float* dump_layers, SessionLoopScratch* scratch) {
    SessionOps ops{.g = &g, .s = &s, .pool_fn = pool, .hits_fn = hits, .user = user};
    return sd::loop(ops, g, pos, pos_base, s, gr, overlap, stream, err, dump_layers, scratch);
}
bool session_token(const WeightTable& tables, const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, const float* parts, void* stream, bool sync_every_layer, std::string& err) {
    SessionOps ops{.g = &g, .tables = &tables, .s = &s, .parts_ro = parts};
    return sd::token(ops, g, pos, pos_base, s, stream, sync_every_layer, err);
}
bool session_capture_token(const WeightTable& tables, const ModelGeometry& g, SessionState& s, float* parts_dev, const float* y_miss_host, size_t parts_bytes, TokenGraph& tg, std::string& err, const TokenHits* hits) {
    SessionOps ops{.g = &g, .tables = &tables, .s = &s, .token_hits = hits};
    return sd::capture_token(ops, g, s, parts_dev, y_miss_host, parts_bytes, tg, err);
}
bool session_run_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, TokenGraph& tg, PoolFn pool, void* user, float* y_miss_host, void* stream, std::string& err) {
    SessionOps ops{.g = &g, .s = &s, .pool_fn = pool, .user = user};
    return sd::run_token(ops, g, pos, pos_base, s, tg, y_miss_host, stream, err);
}
void token_graph_free(TokenGraph& tg) { mls::token_graph_free(tg, [](archi::gpu::Graph* g) { archi::gpu::graph_destroy(g); }); }

}
