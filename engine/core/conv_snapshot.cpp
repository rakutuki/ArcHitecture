// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/conversation_snapshot.hpp"
#include "runtime/conv_state_m17_b70.hpp"
#include "runtime/conv_misc_m20_b70.hpp"
#include "archi/core/gpu.hpp"
#include "archi/core/progress.hpp"
#include "archi/kernels/kv_q4.hpp"
#include "archi/kernels/kv_stream.hpp"
#include "archi/kernels/ngram.hpp"
#include "archi/kernels/qsa.hpp"

namespace archi::core {
namespace cs = archi_own::conv_state;
namespace cm = archi_own::conv_state_m17;
static_assert(sizeof(archi::kernels::block_q4_0) == 18 && archi::kernels::QK4_0 == 32, "q4_0 block layout");

namespace conversation_detail {

cs::KvGeomDesc geom_desc(const ModelGeometry& g);
cs::KvLayerDesc kv_desc(const QsaState& st);
cs::GpuTransferOps device_ops(const ModelGeometry& g, void* stream = nullptr, bool on_stream = false);

cs::KvGeomDesc geom_desc(const ModelGeometry& g) {
    const auto s = archi::kernels::qsa_real_shapes();
    return cm::geom_desc(g, s, archi::kernels::NG_HIST, archi::kernels::NG_HC_DIM, archi::kernels::QK4_0,
                         (int64_t) sizeof(archi::kernels::block_q4_0));
}

cs::KvLayerDesc kv_desc(const QsaState& st) { return cm::kv_layer_desc(st); }

cs::GpuTransferOps device_ops(const ModelGeometry& g, void* stream, bool on_stream) {
    cs::GpuTransferOps o;
    const auto copy = [](void* dst, const void* src, size_t n) { return archi::gpu::copy(dst, src, n); };
    o.copy_d2h = copy; o.copy_h2d = copy;
    const auto copy_async = [stream](void* dst, const void* src, size_t n) {
        return archi::gpu::copy_async(dst, src, n, stream);
    };
    o.copy_d2h_async = copy_async; o.copy_h2d_async = copy_async;
    o.fence = [stream, on_stream] { return on_stream ? archi::gpu::stream_sync(stream) : archi::gpu::device_sync(); };
    o.last_error = [] { return std::string(archi::gpu::last_error()); };
    o.reset_stream_map = [](const void* layer) {
        archi::kernels::kv_stream_reset(static_cast<const QsaState*>(layer)->map, nullptr);
    };
    o.restore_ring = [heads = g.n_head_kv, dim = g.head_dim](const void* layer, int64_t b0, int64_t b1, int64_t slots) {
        const auto& st = *static_cast<const QsaState*>(layer);
        auto shapes = archi::kernels::qsa_real_shapes();
        shapes.n_head_kv = heads; shapes.head_dim = dim;
        archi::kernels::kv_ring_restore(qsa_attn_pools(st), st.host, qsa_kv_format(st), b0, b1, slots, shapes, nullptr);
    };
    o.beat = [] { progress_beat(); };
    return o;
}
}

using conversation_detail::device_ops;
using conversation_detail::geom_desc;
using conversation_detail::kv_desc;

size_t conversation_kv_bytes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index) {
    return cs::kv_capture_estimate<ConversationKv>(kv_desc(st), geom_desc(g), upto, index);
}
bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, size_t& bytes, std::string& error) {
    return cs::kv_capture_bytes(image, kv_desc(st), geom_desc(g), upto, index, bytes, error);
}
bool conversation_kv_save(ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, std::string& error, int64_t unchanged_tokens, size_t* reused_bytes) {
    return cs::kv_save_image(image, kv_desc(st), geom_desc(g), upto, index, device_ops(g), error, unchanged_tokens,
                             reused_bytes);
}
bool conversation_kv_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, std::string& error) {
    return cs::kv_validate_image(image, kv_desc(st), geom_desc(g), upto, index, error);
}
bool conversation_kv_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, std::string& error) {
    return cs::kv_restore_image(image, kv_desc(st), geom_desc(g), upto, index, device_ops(g), error);
}
bool conversation_kv_restore_prefix(const ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t captured, int64_t upto, bool index, std::string& error) {
    return cs::kv_restore_prefix_image(image, kv_desc(st), geom_desc(g), captured, upto, index, device_ops(g), error);
}
bool conversation_kv_part_sizes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, std::array<uint64_t, 5>& sizes, std::string& error) {
    return cs::kv_part_sizes(kv_desc(st), geom_desc(g), upto, index, sizes, error);
}
bool conversation_kv_verify(const ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, uint64_t& fingerprint, std::string& error) {
    return cs::kv_verify_image(image, kv_desc(st), geom_desc(g), upto, index, device_ops(g), fingerprint, error);
}
bool conversation_kv_source(SessionKvSource& source, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, std::string& error) {
    return archi_own::conv_misc_m20_b70::kv_source_into<cs::KvSourceDesc>(
        source, [&](cs::KvSourceDesc& d) { return cs::make_kv_source(d, kv_desc(st), geom_desc(g), upto, index, device_ops(g), error); },
        [](cs::KvSourceDesc& d) { return cm::make_source<SessionKvSource>(d); });
}

}
