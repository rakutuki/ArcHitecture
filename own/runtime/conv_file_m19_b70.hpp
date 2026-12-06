// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "conversation_file_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace archi_own::conv_file_m19 {

namespace cf = archi_own::conv_file;

template <class PublicId>
inline cf::Identity to_own_identity(const PublicId& id) {
    return {id.model, id.config};
}

template <class PublicLive>
inline cf::SaveLive to_own_save_live(const PublicLive& l) {
    return {l.state_bytes, l.tokens, l.images, l.kv_layers};
}

template <class PublicOpts>
inline cf::WriteOptions to_own_write_options(const PublicOpts& o) {
    cf::WriteOptions out;
    out.min_free_bytes = o.min_free_bytes;
    out.durable = o.durable;
    out.progress = o.progress;
    out.phase = o.phase;
    out.fault = o.fault;
    return out;
}

template <class PublicLimits>
inline cf::ReadLimits to_own_read_limits(const PublicLimits& l) {
    cf::ReadLimits out;
    out.max_file_bytes = l.max_file_bytes;
    out.max_tokens = l.max_tokens;
    out.max_checkpoints = l.max_checkpoints;
    out.max_kv_layers = l.max_kv_layers;
    out.geometry = l.geometry;
    out.layer_range = l.layer_range;
    out.max_state_bytes = l.max_state_bytes;
    out.max_kv_bytes = l.max_kv_bytes;
    out.admit = l.admit;
    out.progress = l.progress;
    return out;
}

template <class PublicError>
inline PublicError to_public_error(cf::Error e) {
    return static_cast<PublicError>(static_cast<int>(e));
}

template <class PublicError, class PublicStatus>
inline void to_public_status(const cf::Status& st, PublicStatus* out) {
    if (!out) return;
    out->error = to_public_error<PublicError>(st.error);
    out->published = st.published;
    out->dir_flush_unsupported = st.dir_flush_unsupported;
}

template <class HasherT>
inline void identity_f64(HasherT& hash, const std::string& tag, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    cf::identity_field(hash, tag, 'f', &bits, 8);
}

template <class CkptT>
inline std::vector<CkptT> deepest_checkpoint_vec(const std::vector<CkptT>& chain) {
    const CkptT* deepest = cf::deepest_checkpoint(chain);
    if (!deepest) return {};
    return {*deepest};
}

template <class PublicError, class SavedT, class SourceT, class PublicId, class PublicOpts, class PublicStatus>
inline bool write_file_mapped(const std::string& path, const SavedT& meta, const std::vector<SourceT>* kv,
                              const PublicId& id, size_t& bytes, std::string& error,
                              const PublicOpts& options, PublicStatus* status) {
    cf::Status st;
    const bool ok = cf::write_file<SavedT, SourceT>(
        path, meta, kv, to_own_identity(id), bytes, error, to_own_write_options(options), &st);
    to_public_status<PublicError>(st, status);
    return ok;
}

template <class PublicError, class SavedT, class PublicId, class PublicLimits, class PublicStatus>
inline bool read_file_mapped(const std::string& path, const PublicId& id, SavedT& image,
                             size_t& bytes, std::string& error,
                             const PublicLimits& limits, PublicStatus* status) {
    cf::Status st;
    const bool ok = cf::read_file(path, to_own_identity(id), image, bytes, error, to_own_read_limits(limits), &st);
    to_public_status<PublicError>(st, status);
    return ok;
}

} // namespace archi_own::conv_file_m19
