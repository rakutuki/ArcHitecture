// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/conversation_snapshot.hpp"
#include "runtime/conv_state_m19_b70.hpp"
#include "runtime/conv_misc_m20_b70.hpp"
#include "archi/core/on_device.hpp"
#include "archi/kernels/native_qsa_indexer.hpp"

namespace archi::core {
namespace cs = archi_own::conv_state;
namespace cm = archi_own::conv_state_m17;
namespace c19 = archi_own::conv_state_m19;
namespace mm = archi_own::conv_misc_m20_b70;

namespace conversation_detail {
cs::KvGeomDesc geom_desc(const ModelGeometry& g);
cs::KvLayerDesc kv_desc(const QsaState& st);
cs::GpuTransferOps device_ops(const ModelGeometry& g, void* stream = nullptr, bool on_stream = false);
}

namespace {
using conversation_detail::device_ops;
using conversation_detail::geom_desc;
using conversation_detail::kv_desc;

static_assert((int) cs::Restore::restored == (int) ConversationRestore::restored && (int) cs::Restore::invalid == (int) ConversationRestore::invalid &&
              (int) cs::Restore::transfer_failed == (int) ConversationRestore::transfer_failed);
ConversationRestore to_restore(cs::Restore r) { return static_cast<ConversationRestore>(r); }

cs::StateLayoutDesc layout_desc(const SessionState& ss, const cs::KvGeomDesc& gd, bool with_layers = true) {
    return cm::layout_desc(ss, gd.n_qsa_layers(), [](const QsaState& st) { return kv_desc(st); }, with_layers);
}
cs::StateLayoutDesc layout_desc_rw(SessionState& ss, const cs::KvGeomDesc& gd) {
    auto d = layout_desc(ss, gd);
    d.ple_prev = ss.ple_prev;
    return d;
}
std::vector<cs::StageDesc> stage_descs(const std::vector<ConversationStage>& stages, const cs::KvGeomDesc& gd) {
    return cm::stage_descs(stages, [&](SessionState& ss) { return layout_desc_rw(ss, gd); });
}
cs::GpuTransferOps split_ops(const ModelGeometry& g) { return c19::make_split_ops(device_ops(g), current_device, set_current_device, restore_current_device); }
void sync_pooled_mirrors(const SessionState& ss, const cs::KvGeomDesc& gd) {
    mm::sync_if_states(ss.qsa_states, [&] {
        cm::sync_pooled_mirrors(ss, gd.n_qsa_layers(), gd.idx_key_dim(), layout_desc(ss, gd, false).carved(),
                                [](const float* src, uint16_t* dst, int64_t n) { archi::kernels::native_qsa_sync_pooled_bf16(src, dst, n, nullptr); });
    });
}
}

bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& z, std::string& error) {
    cs::StateSizes s;
    const bool ok = cs::state_sizes(geom_desc(g), s, error);
    z = c19::copy_state_sizes<ConversationStateSizes>(s);
    return ok;
}
bool conversation_session_sizes(const ModelGeometry& g, const SessionState& ss, ConversationStateSizes& z, std::string& error) {
    const auto gd = geom_desc(g);
    cs::StateSizes s;
    const bool ok = cs::session_sizes(gd, layout_desc(ss, gd, false), s, error);
    z = c19::copy_state_sizes<ConversationStateSizes>(s);
    return ok;
}

bool conversation_checkpoint_validate(const ConversationCheckpoint& c, const SessionState& ss, const ModelGeometry& g, std::string& error) {
    const auto gd = geom_desc(g);
    return cs::validate_checkpoint(c, layout_desc(ss, gd), gd, error);
}
bool conversation_checkpoint_save(ConversationCheckpoint& c, const SessionState& ss, const ModelGeometry& g, std::string& error) {
    const auto gd = geom_desc(g);
    return cs::save_checkpoint(c, layout_desc(ss, gd), gd, device_ops(g), error);
}
bool conversation_checkpoint_restore(const ConversationCheckpoint& c, SessionState& ss, const ModelGeometry& g, std::string& error) {
    const auto gd = geom_desc(g);
    return c19::restore_bool_and_sync([&] { return cs::restore_checkpoint(c, layout_desc_rw(ss, gd), gd, device_ops(g), error); }, [&] { sync_pooled_mirrors(ss, gd); });
}
size_t conversation_checkpoint_staged_bytes(const SessionState& ss, const ModelGeometry& g) {
    const auto gd = geom_desc(g);
    return cs::staged_bytes(layout_desc(ss, gd, false), gd);
}
bool conversation_checkpoint_stage(void* staging, void* stream, const SessionState& ss, const ModelGeometry& g, size_t tokens, std::string& error) {
    const auto gd = geom_desc(g);
    return cs::stage_checkpoint(staging, layout_desc(ss, gd), gd, tokens, device_ops(g, stream, true), error);
}
bool conversation_checkpoint_unstage(ConversationCheckpoint& c, const void* staging, const SessionState& ss, const ModelGeometry& g, std::string& error) {
    const auto gd = geom_desc(g);
    return cs::unstage_checkpoint(c, staging, layout_desc(ss, gd), gd, error);
}

bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss, const ModelGeometry& g, const QsaState& draft, size_t& bytes,
                                 std::string& error) {
    const auto gd = geom_desc(g);
    return cs::snapshot_bytes<ConversationKv>(view, layout_desc(ss, gd), gd, kv_desc(draft), bytes, error);
}
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                         const QsaState& draft, size_t& bytes, std::string& error) {
    const auto gd = geom_desc(g);
    return cs::snapshot_capture_bytes(reuse, view, layout_desc(ss, gd), gd, kv_desc(draft), bytes, error);
}
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& ss, const ModelGeometry& g, const QsaState& draft,
                                std::string& error, ConversationKvReuse reuse, size_t* reused_bytes) {
    const auto gd = geom_desc(g);
    return cs::snapshot_save(image, view, layout_desc(ss, gd), gd, kv_desc(draft), device_ops(g), error, std::move(reuse), reused_bytes);
}
bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources, const ConversationView& view, const SessionState& ss,
                                   const ModelGeometry& g, const QsaState& draft, std::string& error) {
    const auto gd = geom_desc(g);
    return c19::collect_snapshot_sources<SessionKvSource, cs::KvSourceDesc>(sources, [&](auto& made) {
        return cs::snapshot_sources(meta, made, view, layout_desc(ss, gd), gd, kv_desc(draft), device_ops(g), error);
    });
}
bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& ss, const ModelGeometry& g, const QsaState& draft, uint64_t max_tokens,
                                      uint64_t max_checkpoints, std::string& error) {
    const auto gd = geom_desc(g);
    return mm::read_limits_into<cs::ReadLimitsDesc>(
        limits, [&](cs::ReadLimitsDesc& d) { return cs::read_limits(d, layout_desc(ss, gd), gd, kv_desc(draft), max_tokens, max_checkpoints, error); },
        [](SessionReadLimits& l, cs::ReadLimitsDesc&& d) { c19::apply_read_limits(l, std::move(d)); });
}
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss, const ModelGeometry& g, const QsaState& draft, std::string& error) {
    const auto gd = geom_desc(g);
    return cs::snapshot_validate(image, layout_desc(ss, gd), gd, kv_desc(draft), error);
}
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss, const ModelGeometry& g, const QsaState& draft,
                                                  std::string& error) {
    const auto gd = geom_desc(g);
    return c19::restore_and_sync([&] { return to_restore(cs::snapshot_restore(image, layout_desc_rw(ss, gd), gd, kv_desc(draft), device_ops(g), error)); },
                                 ConversationRestore::restored, [&] { sync_pooled_mirrors(ss, gd); });
}
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto, SessionState& ss, const ModelGeometry& g,
                                                         const QsaState& draft, std::string& error) {
    const auto gd = geom_desc(g);
    return c19::restore_and_sync(
        [&] { return to_restore(cs::snapshot_restore_prefix(image, upto, layout_desc_rw(ss, gd), gd, kv_desc(draft), device_ops(g), error)); },
        ConversationRestore::restored, [&] { sync_pooled_mirrors(ss, gd); });
}

bool conversation_split_bytes(const ConversationView& view, const std::vector<ConversationStage>& stages, const ModelGeometry& g, const QsaState& draft,
                              size_t& bytes, std::string& error) {
    const auto gd = geom_desc(g);
    return cs::split_bytes<ConversationKv>(view, stage_descs(stages, gd), gd, kv_desc(draft), bytes, error);
}
bool conversation_split_save(SavedConversation& image, const ConversationView& view, const std::vector<ConversationStage>& stages, const ModelGeometry& g,
                             const QsaState& draft, std::string& error) {
    const auto gd = geom_desc(g);
    return cs::split_save(image, view, stage_descs(stages, gd), gd, kv_desc(draft), split_ops(g), error);
}
bool conversation_split_validate(const SavedConversation& image, const std::vector<ConversationStage>& stages, const ModelGeometry& g, const QsaState& draft,
                                 std::string& error) {
    const auto gd = geom_desc(g);
    return cs::split_validate(image, stage_descs(stages, gd), gd, kv_desc(draft), error);
}
ConversationRestore conversation_split_restore(const SavedConversation& image, const std::vector<ConversationStage>& stages, const ModelGeometry& g,
                                               const QsaState& draft, std::string& error) {
    const auto gd = geom_desc(g);
    const auto ops = split_ops(g);
    return c19::split_restore_and_sync([&] { return to_restore(cs::split_restore(image, stage_descs(stages, gd), gd, kv_desc(draft), ops, error)); },
                                       ConversationRestore::restored, stages, ops, [&](const SessionState& ss) { sync_pooled_mirrors(ss, gd); });
}

}
