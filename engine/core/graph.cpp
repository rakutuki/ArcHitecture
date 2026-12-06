// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/graph.hpp"
#include "runtime/core_adapters_m19_b70.hpp"
#include "runtime/generate_m17_b70.hpp"
#include "runtime/graph_registry_b70.hpp"
#include "runtime/conv_misc_m20_b70.hpp"

namespace archi::core {
namespace {
namespace gr = archi_own::graph_registry_b70;
namespace ca19 = archi_own::core_adapters_m19_b70;

struct GpuApi {
    ARCHI_FWD_EACH(, gpu, last_error, begin_capture, end_capture, abandon_capture, graph_nodes, graph_destroy, graph_launch, event_create, event_destroy,
                   event_record, event_status)
};
using GraphOps = ca19::CapturedGraphOpsT<gpu::Graph, gpu::Event, gr::EventStatus, gpu::Status, GpuApi>;
using Fields = gr::CapturedGraphFields<gpu::Graph, gpu::Event>;
using ConstFields = gr::CapturedGraphConstFields<gpu::Graph, gpu::Event>;
}

#define ARCHI_GRAPH_FIELDS(o) Fields{o exec_, o done_, o capturing_, o capture_stream_, o nodes_}
CapturedGraph& CapturedGraph::operator=(CapturedGraph&& o) noexcept {
    return archi_own::conv_misc_m20_b70::assign_unless_self(*this, o, [&] { gr::move_assign<GraphOps>(ARCHI_GRAPH_FIELDS(), ARCHI_GRAPH_FIELDS(o.)); });
}
void CapturedGraph::reset() { gr::reset<GraphOps>(ARCHI_GRAPH_FIELDS()); }
bool CapturedGraph::begin(void* stream, std::string& err) { return gr::begin<GraphOps>(ARCHI_GRAPH_FIELDS(), stream, err); }
bool CapturedGraph::end(void* stream, std::string& err) { return gr::end<GraphOps>(ARCHI_GRAPH_FIELDS(), stream, err); }
void CapturedGraph::abandon(void* stream) { gr::abandon<GraphOps>(ARCHI_GRAPH_FIELDS(), stream); }
#undef ARCHI_GRAPH_FIELDS
bool CapturedGraph::launch(void* stream, std::string& err) const { return gr::launch<GraphOps>(ConstFields{exec_, done_}, stream, err); }
bool CapturedGraph::wait_ms(int timeout_ms, std::string& err) const { return gr::wait_ms<GraphOps>(done_, timeout_ms, err); }

bool GraphRegistry::record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err) {
    return gr::registry_record<std::map<Key, CapturedGraph>, CapturedGraph>(graphs_, captures_, stream_, static_cast<int>(type), n_tokens, body, err);
}
const CapturedGraph* GraphRegistry::find(LayerType type, int n_tokens) const { return gr::registry_find(graphs_, static_cast<int>(type), n_tokens); }
bool GraphRegistry::launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const {
    return gr::registry_launch(graphs_, stream_, static_cast<int>(type), to_string(type), n_tokens, timeout_ms, err);
}

}
