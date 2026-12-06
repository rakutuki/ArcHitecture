// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/session_driver_b70.hpp - ArcHitecture M7-6 (B4b): the host orchestration of the session
// (src/core/session.cpp) as MIT code.  Header only, C++20, no strata/ include.  Everything that touches the GPU
// (streams, graphs, events, copies) or a layer arrives through an `Ops` object the engine file defines over its own
// members; the state structs (`SessionState`, `SessionGraphs`, `TokenGraph`, the loop scratch) are template
// parameters read by member name, so nothing here knows the engine's types.
//
//   1. small helpers (status, spin pause, store fence)
//   2. carve and zero: `init`, `zero`, `stage_token`, `gdn_point_at`
//   3. capture: `capture` (per-layer pre/post/split graphs), `graphs_free`
//   4. replay: `replay`, `replay_full`, the stage-timing sweeps
//   5. the host loop: `loop` (poll the doorbell, run the pool, combine, next layer)
//   6. the direct path `token`, and the one-graph token: `capture_token`, `run_token`
//
// `Ops` must provide (all handles are `void*`/`Ops::Graph*`/`Ops::Event*`):
//   types   Graph, Event, Shapes
//   gpu     copy_async memset_async graph_launch last_error stream_sync stream_create stream_destroy stream_status
//           stream_idle begin_capture end_capture abandon_capture event_create event_destroy event_record
//           event_elapsed_ms event_status alloc_device free_device graph_destroy device_sync device_pointer
//   session gdn_state_floats ple_hist_bytes is_qsa gdn_ordinal n_qsa_layers shapes step_fill qsa_state_zero
//           gdn_buffers_init qsa_state_init qsa_buffers_init moe_buffers_init block_buffers_init
//   layers  layer_pre layer_post layer_direct doorbell_reset doorbell_wait copy_from_mapped
//   pool    has_pool pool has_hits hits_launch hits_combine
//   token   hits_valid hits_on hit_stage hit_add flush_us progress_at progress_beat
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#  include <immintrin.h>
#endif

namespace archi_own::session_driver_b70 {

using Clock = std::chrono::steady_clock;

/// What a poll found (same order as the engine's Status, so the engine maps by value).
enum class Status { Done, Pending, Failed };

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#endif
}
inline void store_fence() {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    _mm_sfence();
#endif
}
inline double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// ---- 2. carve and zero ------------------------------------------------------------------------------------------

/// Carves `base` along the precomputed layout `lay` into `s`.  Returns `lay.init_used_bytes`, or 0 if a QSA state failed.
/// The QSA states are initialised WITHOUT a sync each and one `device_sync` follows them all (M7-6 A4).
template <class Ops, class Lay, class S>
inline uint64_t init(Ops& o, int64_t max_cells, int64_t k, void* base, S& s, const Lay& lay) {
    auto* p = static_cast<uint8_t*>(base);
    s.max_cells = max_cells; s.k = k; s.layer_lo = lay.layer_lo; s.layer_hi = lay.layer_hi;
    s.qsa_ord0 = lay.qsa_ord0; s.qsa_alloc = lay.qsa_alloc;
    s.gdn_ord0 = lay.gdn_ord0; s.gdn_alloc = lay.gdn_alloc;
    o.gdn_buffers_init(p + lay.gdn_buf_off, s.gdn);
    s.gdn_state = reinterpret_cast<float*>(p + lay.gdn_state_off);
    s.qsa_state_arena = p + lay.qsa_state_arena_off;
    s.qsa_states = o.new_qsa_states();
    s.qsa_buf_arena = p + lay.qsa_buf_arena_off;
    auto* qp = static_cast<uint8_t*>(s.qsa_state_arena);
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        if (o.qsa_state_init(max_cells, qp + (j == 0 ? 0 : lay.qsa_state_first_bytes + (uint64_t) (j - 1) * lay.qsa_state_rest_bytes),
                             s.qsa_states[s.qsa_ord0 + j], j == 0 ? nullptr : &s.qsa_states[s.qsa_ord0]) == 0)
            return 0;
    if (s.qsa_alloc > 0) o.device_sync();   // M7-6 (A4): one sync for all the QSA layers' state inits
    o.qsa_buffers_init(max_cells, s.qsa_buf_arena, s.qsa_bufs);
    s.moe_arena = p + lay.moe_arena_off;
    o.moe_buffers_init(k, s.moe_arena, s.moe);
    s.block_arena = p + lay.block_arena_off;
    o.block_buffers_init(s.block_arena, s.block);
    s.ple_hist = reinterpret_cast<float*>(p + lay.ple_hist_off);
    s.R = s.block.R;
    return lay.init_used_bytes;
}

/// Zeroes every layer's state - the residual to `R_init` (hc copies) or zero, every GDN / QSA state, the PLE history
/// and its token window (a stale row would convolve into a new sequence).
template <class Ops, class G, class S>
inline void zero(Ops& o, S& s, const G& g, const float* R_init, void* cs) {
    if (R_init != nullptr) {
        for (int64_t c = 0; c < g.hc; ++c)
            o.copy_async(s.block.R + (size_t) c * g.n_embd, R_init, (size_t) g.n_embd * 4, cs);
    } else {
        o.memset_async(s.block.R, 0, (size_t) g.hc * g.n_embd * 4, cs);
    }
    o.memset_async(s.gdn_state, 0, (size_t) s.gdn_alloc * o.gdn_state_floats() * 4, cs);
    for (int64_t j = 0; j < s.qsa_alloc; ++j) o.qsa_state_zero(s.qsa_states[s.qsa_ord0 + j], cs);
    o.memset_async(s.ple_hist, 0, (size_t) o.ple_hist_bytes(), cs);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
}

/// Points the shared GDN scratch at GDN ordinal `gdn_index`'s slice of the state.
template <class Ops, class G, class S>
inline void gdn_point_ordinal(Ops& o, const G& g, int64_t gdn_index, S& s) {
    s.gdn.state = s.gdn_state + (size_t) (gdn_index - s.gdn_ord0) * o.gdn_state_floats();
    s.gdn.conv_state = s.gdn.state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
}
template <class Ops, class G, class S>
inline void gdn_point_at(Ops& o, const G& g, int64_t layer, S& s) {
    if (o.is_qsa(layer)) return;
    gdn_point_ordinal(o, g, o.gdn_ordinal(layer), s);
}

/// The per-token staging every QSA layer's captured H2D reads FROM (a graph bakes the source pointer, not the value).
template <class Ops, class G, class S>
inline void stage_token(Ops& o, const G& g, int64_t pos, int32_t pos_base, S& s) {
    auto sh = o.shapes();
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        auto& q = s.qsa_states[s.qsa_ord0 + j];
        o.step_fill(q.host_step, pos, sh);
        for (int64_t h = 0; h < g.n_head; ++h) q.host_pos[h] = (int32_t) (pos_base + pos);
    }
}

// ---- 3. capture -------------------------------------------------------------------------------------------------

/// Two graphs per layer, split at the router (`pre` ends with the doorbell rung, `post` combines), plus the split
/// timing graphs when `split`.
template <class Ops, class G, class S, class Gr>
inline bool capture(Ops& o, const G& g, S& s, const float* parts, Gr& gr, std::string& err, bool split) {
    using Graph = typename Ops::Graph;
    if (gr.captured) return true;
    gr.execs = new Graph*[(size_t) g.n_layers];
    gr.posts = new Graph*[(size_t) g.n_layers];
    for (int64_t i = 0; i < g.n_layers; ++i) gr.posts[i] = nullptr;
    if (split) {
        gr.preA = new Graph*[(size_t) g.n_layers];
        gr.preB = new Graph*[(size_t) g.n_layers];
        for (int64_t i = 0; i < g.n_layers; ++i) { gr.preA[i] = nullptr; gr.preB[i] = nullptr; }
        for (int k = 0; k < 5; ++k) {
            gr.preP[k] = new Graph*[(size_t) g.n_layers];
            for (int64_t i = 0; i < g.n_layers; ++i) gr.preP[k][i] = nullptr;
        }
    }
    gr.split_captured = split;
    gr.n = 0;

    int64_t qsa_index = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        gdn_point_at(o, g, l, s);
        const bool qsa = o.is_qsa(l);
        auto& qst = qsa ? s.qsa_states[qsa_index] : s.qsa_states[s.qsa_primary()];

        auto cap = [&](bool post, Graph** out, const char* what, int half = 0, int stage_prefix = 0) -> bool {
            void* cs = nullptr;
            if (!(cs = o.stream_create())) { err = std::string("session_capture: stream create failed"); return false; }
            if (!o.begin_capture(cs)) {
                err = "session_capture: begin failed at layer " + std::to_string(l);
                return false;
            }
            err.clear();
            const bool ok = post ? o.layer_post(l, cs, parts, err) : o.layer_pre(l, qst, cs, half, stage_prefix, err);
            if (!ok) {
                o.abandon_capture(cs);
                o.stream_destroy(cs);
                err = "session_capture: " + std::string(what) + " layer " + std::to_string(l) + ": " + err;
                return false;
            }
            const bool ce = o.end_capture(cs, out);   // an executable graph replays on any stream
            o.stream_destroy(cs);
            if (!ce) {
                err = "session_capture: " + std::string(what) + " layer " + std::to_string(l) + ": " +
                      o.last_error() + " (a synchronous call in the layer?)";
                return false;
            }
            return true;
        };
        if (!cap(/*post=*/false, &gr.execs[l], "pre")) return false;
        if (!cap(/*post=*/true, &gr.posts[l], "post")) return false;
        if (split) {
            if (!cap(false, &gr.preA[l], "preA", 1)) return false;
            if (!cap(false, &gr.preB[l], "preB", 2)) return false;
            // prefixes 1..5, all through the same parameter so the fourth and fifth differ in one stage only
            for (int k = 1; k <= 5; ++k)
                if (!cap(false, &gr.preP[k - 1][l], "preP", 0, k)) return false;
        }
        ++gr.n;
        if (qsa) ++qsa_index;
    }
    gr.captured = true;
    gr.parts_dev = const_cast<float*>(parts);   // the address the graphs baked in; the loop copies here
    return true;
}

template <class Ops, class Gr>
inline void graphs_free(Ops& o, Gr& gr) {
    auto kill = [&](auto**& arr) {
        if (!arr) return;
        for (int64_t i = 0; i < gr.n; ++i) if (arr[i] != nullptr) o.graph_destroy(arr[i]);
        delete[] arr;
        arr = nullptr;
    };
    kill(gr.execs);   // execs[i] is always set for i < n; the null test is a no-op
    kill(gr.posts);
    kill(gr.preA);
    kill(gr.preB);
    for (int k = 0; k < 5; ++k) kill(gr.preP[k]);
    gr.split_captured = false;
    gr.parts_dev = nullptr;
    gr.n = 0;
    gr.captured = false;
}

// ---- 4. replay --------------------------------------------------------------------------------------------------

template <class Ops, class G, class S, class Gr>
inline bool replay(Ops& o, const G& g, int64_t pos, int32_t pos_base, S& s, Gr& gr, void* cs, std::string& err) {
    if (!gr.captured || gr.n != g.n_layers) { err = "session_replay: not captured"; return false; }
    stage_token(o, g, pos, pos_base, s);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!o.graph_launch(gr.execs[l], cs)) {
            err = "session_replay: layer " + std::to_string(l) + ": " + o.last_error();
            return false;
        }
    }
    return true;
}

/// `pre[l]` then `post[l]` in the order `loop` uses; they share one stream and cannot be reordered.
template <class Ops, class G, class S, class Gr>
inline bool replay_full(Ops& o, const G& g, int64_t pos, int32_t pos_base, S& s, Gr& gr, void* cs, std::string& err) {
    if (!gr.captured || gr.n != g.n_layers || gr.posts == nullptr) {
        err = "session_replay_full: not captured with post graphs";
        return false;
    }
    stage_token(o, g, pos, pos_base, s);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!o.graph_launch(gr.execs[l], cs)) {
            err = "session_replay_full: pre[" + std::to_string(l) + "]: " + o.last_error();
            return false;
        }
        if (!o.graph_launch(gr.posts[l], cs)) {
            err = "session_replay_full: post[" + std::to_string(l) + "]: " + o.last_error();
            return false;
        }
    }
    return true;
}

/// Frees a vector of events on every path (the events live in the driver, the type in the engine).
template <class Ops>
struct EventSet {
    Ops& o;
    std::vector<typename Ops::Event*> v;
    EventSet(Ops& ops, size_t n) : o(ops), v(n, nullptr) {}
    ~EventSet() { for (auto& e : v) if (e != nullptr) o.event_destroy(e); }
    bool create() { for (auto& e : v) if (!o.event_create(&e, true)) return false; return true; }
    float ms(size_t a, size_t b) const { float t = 0; o.event_elapsed_ms(&t, v[a], v[b]); return t; }
};

template <class Ops, class G, class S, class Gr>
inline bool replay_stages_per_layer(Ops& o, const G& g, int64_t pos, int32_t pos_base, S& s, Gr& gr, void* cs,
                                    std::vector<double>& mixer_per_layer, double& ms_ffn, double& ms_post,
                                    std::string& err) {
    if (!gr.split_captured || gr.preA == nullptr || gr.preB == nullptr) {
        err = "session_replay_stages: not captured with the split";
        return false;
    }
    stage_token(o, g, pos, pos_base, s);
    // four events PER LAYER: reusing them would need a sync per layer and report the serialised time
    const int64_t n = g.n_layers;
    EventSet<Ops> ev(o, (size_t) (n * 4));
    if (!ev.create()) { err = "session_replay_stages: event create"; return false; }
    for (int64_t l = 0; l < n; ++l) {
        o.event_record(ev.v[(size_t) (l * 4 + 0)], cs);
        if (!o.graph_launch(gr.preA[l], cs)) { err = "stages: preA"; return false; }
        o.event_record(ev.v[(size_t) (l * 4 + 1)], cs);
        if (!o.graph_launch(gr.preB[l], cs)) { err = "stages: preB"; return false; }
        o.event_record(ev.v[(size_t) (l * 4 + 2)], cs);
        if (!o.graph_launch(gr.posts[l], cs)) { err = "stages: post"; return false; }
        o.event_record(ev.v[(size_t) (l * 4 + 3)], cs);
    }
    if (!o.stream_sync(cs)) { err = "stages: final sync"; return false; }
    mixer_per_layer.assign((size_t) n, 0.0);
    ms_ffn = 0; ms_post = 0;
    for (int64_t l = 0; l < n; ++l) {
        const size_t b = (size_t) (l * 4);
        mixer_per_layer[(size_t) l] = (double) ev.ms(b, b + 1);
        ms_ffn += ev.ms(b + 1, b + 2);
        ms_post += ev.ms(b + 2, b + 3);
    }
    return true;
}

template <class Ops, class G, class S, class Gr>
inline bool replay_stages(Ops& o, const G& g, int64_t pos, int32_t pos_base, S& s, Gr& gr, void* cs,
                          double& ms_mixer, double& ms_ffn, double& ms_post, std::string& err) {
    std::vector<double> per;
    if (!replay_stages_per_layer(o, g, pos, pos_base, s, gr, cs, per, ms_ffn, ms_post, err)) return false;
    ms_mixer = 0;
    for (double v : per) ms_mixer += v;
    return true;
}

template <class Ops, class G, class S, class Gr>
inline bool replay_stage_sweep(Ops& o, const G& g, int64_t pos, int32_t pos_base, S& s, Gr& gr, void* cs, int k,
                               double& ms, std::string& err) {
    if (!gr.split_captured || gr.preP[0] == nullptr) {
        err = "session_replay_stage_sweep: not captured with the split";
        return false;
    }
    if (k < 1 || k > 5) { err = "session_replay_stage_sweep: k must be 1..5"; return false; }
    stage_token(o, g, pos, pos_base, s);
    EventSet<Ops> ev(o, 2);
    if (!ev.create()) { err = "session_replay_stage_sweep: event create"; return false; }
    o.event_record(ev.v[0], cs);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!o.graph_launch(gr.preP[k - 1][l], cs)) {
            err = std::string("session_replay_stage_sweep: launch: ") + o.last_error();
            return false;
        }
    }
    o.event_record(ev.v[1], cs);
    if (!o.stream_sync(cs)) { err = "session_replay_stage_sweep: sync"; return false; }
    ms = (double) ev.ms(0, 1);
    return true;
}

template <class Ops, class G, class S, class Gr>
inline bool replay_stage_prefixes(Ops& o, const G& g, int64_t pos, int32_t pos_base, S& s, Gr& gr, void* cs,
                                  std::vector<double>& stage_ms, std::vector<double>& mixer_per_layer,
                                  std::string& err) {
    if (!gr.split_captured || gr.preP[0] == nullptr) {
        err = "session_replay_stage_prefixes: not captured with the split";
        return false;
    }
    stage_token(o, g, pos, pos_base, s);
    const int64_t n = g.n_layers;
    const size_t r_bytes = (size_t) g.hc * (size_t) g.n_embd * sizeof(float);

    float* saved = nullptr;
    if (!o.alloc_device((void**) &saved, r_bytes)) {
        err = "session_replay_stage_prefixes: could not save the residual";
        return false;
    }
    struct Guard { Ops& o; float* p; ~Guard() { o.free_device(p); } } guard{o, saved};
    EventSet<Ops> ev(o, (size_t) (n * 6));
    if (!ev.create()) { err = "session_replay_stage_prefixes: event create"; return false; }

    mixer_per_layer.assign((size_t) n, 0.0);
    for (int64_t l = 0; l < n; ++l) {
        o.copy_async(saved, s.block.R, r_bytes, cs);   // the residual as this layer receives it
        for (int k = 1; k <= 5; ++k) {
            if (k > 1) o.copy_async(s.block.R, saved, r_bytes, cs);
            o.event_record(ev.v[(size_t) (l * 6 + k - 1)], cs);
            if (!o.graph_launch((k == 5) ? gr.execs[l] : gr.preP[k - 1][l], cs)) {
                err = std::string("session_replay_stage_prefixes: launch prefix ") + std::to_string(k) + ": " +
                      o.last_error();
                return false;
            }
        }
        o.event_record(ev.v[(size_t) (l * 6 + 5)], cs);
    }
    if (!o.stream_sync(cs)) { err = "prefixes: final sync"; return false; }

    float t[5] = {0, 0, 0, 0, 0};
    for (int64_t l = 0; l < n; ++l) {
        const size_t b = (size_t) (l * 6);
        for (size_t j = 0; j < 5; ++j) t[j] += ev.ms(b + j, b + j + 1);
        mixer_per_layer[(size_t) l] = (double) (ev.ms(b + 2, b + 3));   // prefix 3 IS the mixer: stages 0..2
    }
    // t[j] is the cumulative time of prefix j+1; stage j is the difference to the previous prefix
    stage_ms.assign(5, 0.0);
    stage_ms[0] = (double) t[0];
    for (int j = 1; j < 5; ++j) stage_ms[(size_t) j] = (double) (t[j] - t[j - 1]);   // float difference, as before
    return true;
}

// ---- 5. the host loop -------------------------------------------------------------------------------------------

/// launch pre[0]; per layer: poll the ring, hits(Launch), pool, copy parts, hits(Combine), post[l], pre[l+1].
/// `scratch` (nullptr = a local one, freed on every exit path) owns the pinned staging, the probe event and the pin.
template <class Ops, class G, class S, class Gr, class Scratch>
inline bool loop(Ops& o, const G& g, int64_t pos, int32_t pos_base, S& s, Gr& gr, bool overlap, void* cs,
                 std::string& err, float* dump_layers, Scratch* scratch) {
    if (!gr.captured || gr.n != g.n_layers) { err = "session_loop: not captured"; return false; }
    if (gr.parts_dev == nullptr) { err = "session_loop: the graphs were captured without a parts buffer"; return false; }
    if (s.db == nullptr) { err = "session_loop: no doorbell; the loop has nothing to poll"; return false; }

    const int64_t k = s.k;
    const size_t parts_bytes = (size_t) k * g.n_embd * 4;
    ++gr.calls_total;

    // The position is staged on EVERY token: the graphs baked the source pointer, not the value.
    stage_token(o, g, pos, pos_base, s);

    // The token path allocates nothing: the scratch is owned by the session; nullptr builds one for this call only.
    Scratch local;
    if (scratch == nullptr) {
        if (!local.init(parts_bytes, err)) return false;
        scratch = &local;
    }
    struct LocalFree {
        Scratch* p;
        ~LocalFree() { if (p != nullptr) p->free(); }
    } local_free{scratch == &local ? &local : nullptr};
    if (scratch->parts_bytes != parts_bytes) {
        err = "session_loop: the scratch was sized for a different k or n_embd";
        return false;
    }

    // pinned host staging for the pool's answer (a pageable async copy would be a blocking memcpy)
    float* y_miss = scratch->y_miss;
    auto* probe = scratch->probe;

    // the first layer has no previous layer's experts: y_miss starts at zero
    o.copy_async(gr.parts_dev, y_miss, parts_bytes, cs);
    o.doorbell_reset();
    uint32_t expected = 0;

    // slot 0 of the dump is the input residual, so "input already wrong" splits from "layer 0 wrong"
    const size_t rn = (size_t) g.hc * (size_t) g.n_embd;
    if (dump_layers != nullptr && !o.copy_async(dump_layers, s.R, rn * sizeof(float), cs)) {
        err = "session_loop: dump the input residual: " + std::string(o.last_error());
        return false;
    }
    if (!o.graph_launch(gr.execs[0], cs)) {
        err = "session_loop: launch pre[0]: " + std::string(o.last_error());
        return false;
    }
    o.event_record(probe, cs);

    for (int64_t l = 0; l < g.n_layers; ++l) {
        const auto t_launch = Clock::now();

        // poll for the ring.  The per-iteration driver call (event_status) is REQUIRED: on this driver the device's
        // write to mapped pinned memory becomes host-visible only when the driver is entered.  The read is volatile
        // so the spin is not collapsed into `while (true) {}`.
        const uint32_t want = ++expected;
        bool rang = false;
        bool mid_graph = false;
        volatile uint32_t* const seq = s.db->h_seq;
        for (;;) {
            const Status st = o.event_status(probe);
            if (st == Status::Failed) {
                err = "session_loop: layer " + std::to_string(l) + ": " + o.last_error();
                return false;
            }
            const bool done = st == Status::Done;
            if (!rang && *seq >= want) {
                rang = true;
                mid_graph = !done;
            }
            if (done) break;     // the graph has ended
            if (rang) break;     // rung, and the graph is still running: the overlap
            cpu_relax();
        }
        if (mid_graph) ++gr.rings_mid_graph;
        const auto t_ring = Clock::now();
        gr.ms_to_ring += ms_between(t_launch, t_ring);
        if (!rang) {
            // h_seq is monotonic, so this is not a race: the ring never happened
            err = "session_loop: layer " + std::to_string(l) + " ended without ringing";
            return false;
        }

        // the GPU's half goes first (it only enqueues), so it runs while the CPU does its half
        if (o.has_hits()) o.hits_launch(cs, s.db->h_ids, k);

        // the pool, on the bytes the doorbell published: THESE ARE LAYER l's EXPERTS
        if (o.has_pool()) o.pool(s.db->h_x_f, s.db->h_ids, s.db->h_weights, g.n_embd, k, y_miss);

        // and they are combined by layer l (moe_combine multiplies parts by THIS layer's weights), not by l+1 (L100)
        o.copy_async(gr.parts_dev, y_miss, parts_bytes, cs);
        if (o.has_hits()) o.hits_combine(cs);
        if (!o.graph_launch(gr.posts[l], cs)) {
            err = "session_loop: launch post[" + std::to_string(l) + "]: " + o.last_error();
            return false;
        }
        // the C1 oracle: a copy enqueued after post[l] and before pre[l+1] is ordered by the stream alone
        if (dump_layers != nullptr &&
            !o.copy_async(dump_layers + (size_t) (l + 1) * rn, s.R, rn * sizeof(float), cs)) {
            err = "session_loop: dump layer " + std::to_string(l) + ": " + o.last_error();
            return false;
        }
        if (!overlap) {
            // the comparison arm: the same sequence with the pipeline removed
            if (!o.stream_sync(cs)) { err = "session_loop: sync at layer " + std::to_string(l); return false; }
        }
        // and layer l+1's routing starts
        if (l + 1 < g.n_layers) {
            if (!o.graph_launch(gr.execs[l + 1], cs)) {
                err = "session_loop: launch pre[" + std::to_string(l + 1) + "]: " + o.last_error();
                return false;
            }
            o.event_record(probe, cs);
        }
        // ring seen -> next pre queued: GPU-idle time on the token path (includes the !overlap sync when selected)
        gr.ms_host += ms_between(t_ring, Clock::now());
    }
    if (!o.stream_sync(cs)) { err = "session_loop: final sync"; return false; }
    return true;
}

// ---- 6. the direct path and the one-graph token -----------------------------------------------------------------

/// One token through every layer as direct launches.  `sync_every_layer` turns an asynchronous error into a failure at
/// the layer that caused it (the debug mode; it costs a sync per layer).
template <class Ops, class G, class S>
inline bool token(Ops& o, const G& g, int64_t pos, int32_t pos_base, S& s, void* cs, bool sync_every_layer,
                  std::string& err) {
    int64_t qsa_index = 0;
    int64_t gdn_index = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        // each GDN layer gets its own recurrence: point the shared scratch at the right slice first
        const bool qsa = o.is_qsa(l);
        if (!qsa) gdn_point_ordinal(o, g, gdn_index++, s);

        err.clear();
        if (!o.layer_direct(l, pos, pos_base, qsa ? qsa_index : s.qsa_primary(), cs, err)) {
            err = "layer " + std::to_string(l) + ": " + err;
            return false;
        }
        if (qsa) ++qsa_index;
        if (sync_every_layer && !o.stream_sync(cs)) {
            err = "layer " + std::to_string(l) + ": " + o.last_error();
            return false;
        }
    }
    return true;
}

/// All layers as ONE graph: pre[l], a device-side wait on the doorbell flag, parts <- y_miss, [hits], post[l].
template <class Ops, class G, class S, class Tg>
inline bool capture_token(Ops& o, const G& g, S& s, float* parts_dev, const float* y_miss_host, size_t parts_bytes,
                          Tg& tg, std::string& err) {
    if (o.hits_valid() && !o.hits_on()) { err = "session_capture_token: incomplete hit configuration"; return false; }
    if (tg.captured) return true;
    if (s.db == nullptr || s.db->d_flag == nullptr || s.db->d_seq == nullptr) {
        err = "session_capture_token: the doorbell has no flag";
        return false;
    }
    if (parts_dev == nullptr || y_miss_host == nullptr || parts_bytes == 0) {
        err = "session_capture_token: parts buffers are required";
        return false;
    }
    float* y_dev = nullptr;
    if (!o.device_pointer((void**) &y_dev, const_cast<float*>(y_miss_host)) || !y_dev) {
        err = "session_capture_token: the parts staging is not mapped pinned memory";
        return false;
    }
    void* cs = nullptr;
    if (!(cs = o.stream_create())) { err = "session_capture_token: stream create failed"; return false; }
    if (!o.begin_capture(cs)) {
        o.stream_destroy(cs);
        err = "session_capture_token: begin capture failed";
        return false;
    }
    int64_t qsa_index = 0;
    bool ok = true;
    for (int64_t l = 0; l < g.n_layers && ok; ++l) {
        gdn_point_at(o, g, l, s);
        const bool qsa = o.is_qsa(l);
        auto& qst = qsa ? s.qsa_states[qsa_index] : s.qsa_states[s.qsa_primary()];
        err.clear();
        ok = o.layer_pre(l, qst, cs, 0, 0, err);
        if (!ok) { err = "session_capture_token: pre layer " + std::to_string(l) + ": " + err; break; }
        if (o.hits_valid()) o.hit_stage(l, cs);   // after the ring: the GPU's experts run while the CPU computes misses
        o.doorbell_wait(cs);
        // a kernel keeps this copy on the compute queue, in the same graph as the surrounding work
        o.copy_from_mapped(parts_dev, y_dev, (int64_t) (parts_bytes / sizeof(float)), cs);
        if (o.hits_valid()) o.hit_add(parts_dev, cs);
        ok = o.layer_post(l, cs, parts_dev, err);
        if (!ok) { err = "session_capture_token: post layer " + std::to_string(l) + ": " + err; break; }
        if (qsa) ++qsa_index;
    }
    if (!ok) {
        o.abandon_capture(cs);
        o.stream_destroy(cs);
        return false;
    }
    const bool ce = o.end_capture(cs, &tg.exec);
    o.stream_destroy(cs);
    if (!ce) {
        err = std::string("session_capture_token: end capture: ") + o.last_error();
        return false;
    }
    tg.captured = true;
    tg.n_layers = g.n_layers;
    tg.y_src = y_miss_host;
    tg.parts_bytes = parts_bytes;
    return true;
}

/// Replays the token graph; the host only polls rings, runs the pool and writes the flag the device waits on.
template <class Ops, class G, class S, class Tg>
inline bool run_token(Ops& o, const G& g, int64_t pos, int32_t pos_base, S& s, Tg& tg, float* y_miss_host,
                      void* cs, std::string& err) {
    if (!tg.captured) { err = "session_run_token: not captured"; return false; }
    if (y_miss_host != tg.y_src) { err = "session_run_token: the staging buffer is not the captured one"; return false; }
    ++tg.calls;
    stage_token(o, g, pos, pos_base, s);
    o.doorbell_reset();
    if (!o.graph_launch(tg.exec, cs)) { err = std::string("session_run_token: launch: ") + o.last_error(); return false; }
    (void) o.stream_idle(cs);   // enter the driver before polling the mapped doorbell
    const int flush_us = o.flush_us();
    volatile uint32_t* const seq = s.db->h_seq;
    volatile uint32_t* const flag = s.db->h_flag;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const uint32_t want = (uint32_t) (l + 1);
        const auto t0 = Clock::now();
        auto last_flush = t0;
        uint32_t spins = 0;
        o.progress_at("token: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            cpu_relax();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(flush_us)) {
                // a slow ring: flush the queue once more, and notice a fault or a finished graph
                last_flush = now;
                ++tg.flushes;
                const Status st = o.stream_status(cs);
                if (st == Status::Failed) {
                    err = "session_run_token: layer " + std::to_string(l) + ": " + o.last_error();
                    return false;
                }
                if (st == Status::Done && *seq < want) {
                    err = "session_run_token: layer " + std::to_string(l) + " never rang (graph finished)";
                    return false;
                }
            }
            if (now - t0 > std::chrono::seconds(20)) {
                err = "session_run_token: timed out waiting for layer " + std::to_string(l);
                return false;
            }
        }
        const auto t1 = Clock::now();
        o.progress_at("token: the CPU experts of layer", l);
        if (o.has_pool()) o.pool(s.db->h_x_f, s.db->h_ids, s.db->h_weights, g.n_embd, s.k, y_miss_host);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        store_fence();
        *flag = want;
        const auto t2 = Clock::now();
        tg.ms_wait += ms_between(t0, t1);
        tg.ms_pool += ms_between(t1, t2);
    }
    o.progress_at("token: waiting for the GPU to finish the token");
    if (!o.stream_sync(cs)) { err = std::string("session_run_token: ") + o.last_error(); return false; }
    o.progress_at("decode");
    o.progress_beat();
    return true;
}

}  // namespace archi_own::session_driver_b70
