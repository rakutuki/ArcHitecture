// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/graph_registry_b70.hpp - CapturedGraph state machine (move/reset/begin/end/abandon/launch/wait_ms)
// and GraphRegistry (record/find/launch) via Ops callbacks.  Header-only, C++20, zero strata/ or SYCL dependency.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace archi_own::graph_registry_b70 {

enum class EventStatus { Done, Pending, Failed };

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

template <class GraphT, class EventT>
struct CapturedGraphFields {
    GraphT*& exec;
    EventT*& done;
    bool& capturing;
    void*& capture_stream;
    size_t& nodes;
};

template <class GraphT, class EventT>
struct CapturedGraphConstFields {
    GraphT* exec;
    EventT* done;
};

template <class Ops>
inline bool fail(std::string& err, const char* what) {
    err = std::string(what) + ": " + Ops::last_error();
    return false;
}

template <class Ops, class GraphT, class EventT>
inline void reset(CapturedGraphFields<GraphT, EventT> f) {
    if (f.capturing) {
        Ops::abandon_capture(f.capture_stream);
        f.capturing = false;
        f.capture_stream = nullptr;
    }
    if (f.exec) {
        Ops::graph_destroy(f.exec);
        f.exec = nullptr;
    }
    if (f.done) {
        Ops::event_destroy(f.done);
        f.done = nullptr;
    }
    f.nodes = 0;
}

template <class Ops, class GraphT, class EventT>
inline void move_assign(CapturedGraphFields<GraphT, EventT> dst, CapturedGraphFields<GraphT, EventT> src) {
    reset<Ops>(dst);
    dst.exec = src.exec;
    dst.done = src.done;
    dst.nodes = src.nodes;
    dst.capturing = src.capturing;
    dst.capture_stream = src.capture_stream;
    src.exec = nullptr;
    src.done = nullptr;
    src.nodes = 0;
    src.capturing = false;
    src.capture_stream = nullptr;
}

template <class Ops, class GraphT, class EventT>
inline bool begin(CapturedGraphFields<GraphT, EventT> f, void* stream, std::string& err) {
    if (f.exec || f.capturing) {
        err = "begin: this CapturedGraph is already recorded";
        return false;
    }
    if (!Ops::begin_capture(stream)) return fail<Ops>(err, "begin_capture");
    f.capturing = true;
    f.capture_stream = stream;
    return true;
}

template <class Ops, class GraphT, class EventT>
inline bool end(CapturedGraphFields<GraphT, EventT> f, void* stream, std::string& err) {
    f.capturing = false;
    f.capture_stream = nullptr;
    if (!Ops::end_capture(stream, &f.exec)) return fail<Ops>(err, "end_capture");
    f.nodes = Ops::graph_nodes(f.exec);
    if (!Ops::event_create(&f.done)) return fail<Ops>(err, "event_create");
    return true;
}

template <class Ops, class GraphT, class EventT>
inline void abandon(CapturedGraphFields<GraphT, EventT> f, void* stream) {
    Ops::abandon_capture(stream);
    f.capturing = false;
    f.capture_stream = nullptr;
    reset<Ops>(f);
}

template <class Ops, class GraphT, class EventT>
inline bool launch(CapturedGraphConstFields<GraphT, EventT> f, void* stream, std::string& err) {
    if (!f.exec) {
        err = "launch: not recorded";
        return false;
    }
    if (!Ops::graph_launch(f.exec, stream)) return fail<Ops>(err, "graph_launch");
    if (!Ops::event_record(f.done, stream)) return fail<Ops>(err, "event_record");
    return true;
}

template <class Ops, class EventT>
inline bool wait_ms(const EventT* done, int timeout_ms, std::string& err) {
    if (!done) {
        err = "launch: not recorded";
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const EventStatus st = Ops::event_status(done);
        if (st == EventStatus::Done) return true;
        if (st == EventStatus::Failed) return fail<Ops>(err, "launch: the graph");
        if (std::chrono::steady_clock::now() >= deadline) {
            err = "launch: timed out waiting for the graph to complete";
            return false;
        }
        for (int i = 0; i < 64; ++i) cpu_pause();
    }
}

template <class MapT, class CapturedGraphT>
inline bool registry_record(MapT& graphs, size_t& captures, void* stream,
                            int type_id, int n_tokens,
                            const std::function<void()>& body, std::string& err) {
    const typename MapT::key_type k{type_id, n_tokens};
    if (graphs.count(k)) return true;

    CapturedGraphT g;
    if (!g.begin(stream, err)) return false;
    try {
        body();
    } catch (const std::exception& e) {
        g.abandon(stream);
        err = std::string("the capture body failed: ") + e.what();
        return false;
    }
    if (!g.end(stream, err)) return false;

    graphs.emplace(k, std::move(g));
    ++captures;
    return true;
}

template <class MapT>
inline const typename MapT::mapped_type* registry_find(const MapT& graphs, int type_id, int n_tokens) {
    const auto it = graphs.find(typename MapT::key_type{type_id, n_tokens});
    return it == graphs.end() ? nullptr : &it->second;
}

template <class MapT>
inline bool registry_launch(const MapT& graphs, void* stream,
                            int type_id, const char* type_name, int n_tokens,
                            int timeout_ms, std::string& err) {
    const auto* g = registry_find(graphs, type_id, n_tokens);
    if (!g) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "launch: no graph recorded for %s n=%d",
                      type_name != nullptr ? type_name : "?", n_tokens);
        err = buf;
        return false;
    }
    if (!g->launch(stream, err)) return false;
    return g->wait_ms(timeout_ms, err);
}

}  // namespace archi_own::graph_registry_b70
