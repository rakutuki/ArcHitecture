// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/conversation_file.hpp"
#include "runtime/conv_file_m19_b70.hpp"
#include "runtime/conv_misc_m20_b70.hpp"

namespace archi::core {
namespace cf = archi_own::conv_file;
namespace cf19 = archi_own::conv_file_m19;
namespace mm = archi_own::conv_misc_m20_b70;
static_assert(static_cast<int>(SessionError::none) == static_cast<int>(cf::Error::none) && static_cast<int>(SessionError::invalid) == static_cast<int>(cf::Error::invalid) &&
                  static_cast<int>(SessionError::storage) == static_cast<int>(cf::Error::storage) && static_cast<int>(SessionError::memory) == static_cast<int>(cf::Error::memory) &&
                  static_cast<int>(SessionError::io) == static_cast<int>(cf::Error::io),
              "SessionError must stay in step with archi_own::conv_file::Error");

SessionHasher::SessionHasher(uint64_t seed) : pending_{} { cf::hash_init(lane_, seed); }
void SessionHasher::block(const uint8_t*) {}
void SessionHasher::update(const void* data, size_t n) { cf::hash_update(lane_, pending_, npending_, total_, data, n); }
uint64_t SessionHasher::digest() const { return cf::hash_digest(lane_, pending_, npending_, total_); }
uint64_t session_hash64(const void* data, size_t n, uint64_t seed) { return cf::hash64(data, n, seed); }

void SessionIdentityBuilder::field(const std::string& tag, uint8_t type, const void* data, uint64_t n) { cf::identity_field(hash_, tag, type, data, n); }
void SessionIdentityBuilder::str(const std::string& tag, const std::string& v) { field(tag, 's', v.data(), v.size()); }
void SessionIdentityBuilder::i64(const std::string& tag, int64_t v) { field(tag, 'i', &v, 8); }
void SessionIdentityBuilder::u64(const std::string& tag, uint64_t v) { field(tag, 'u', &v, 8); }
void SessionIdentityBuilder::f64(const std::string& tag, double v) { cf19::identity_f64(hash_, tag, v); }
void SessionIdentityBuilder::bytes(const std::string& tag, const void* data, size_t n) { field(tag, 'b', data, n); }

uint64_t session_config_fingerprint(const SessionConfig& c) { return cf::config_fingerprint(c); }
const char* session_error_name(SessionError e) { return cf::error_name(static_cast<cf::Error>(static_cast<int>(e))); }
std::string session_free_space_dir(const std::string& path, bool windows_rules) { return cf::free_space_dir(path, windows_rules); }
int64_t session_phase_limit_s(uint64_t bytes) { return cf::phase_limit_s(bytes); }
std::vector<SessionModelFile> session_model_inputs(const SessionInputs& in) { return cf::model_inputs<SessionModelFile>(in); }
bool session_model_fingerprint(const std::vector<SessionModelFile>& files, uint64_t& fingerprint, std::string& error, const std::function<void()>& beat) {
    return cf::model_fingerprint(files, fingerprint, error, beat);
}
uint64_t session_read_max_file_bytes(const SessionReadLimits& l) { return cf::read_max_file_bytes(cf19::to_own_read_limits(l)); }
uint64_t session_read_peak_bytes(uint64_t file_bytes) { return cf::read_peak_bytes(file_bytes); }
std::vector<ConversationCheckpoint> session_checkpoints_to_save(const std::vector<ConversationCheckpoint>& chain) { return cf19::deepest_checkpoint_vec(chain); }
const ConversationCheckpoint* session_deepest_checkpoint(const std::vector<ConversationCheckpoint>& chain) { return cf::deepest_checkpoint(chain); }

uint64_t session_save_peak_bytes(const ConversationCheckpoint* deepest, const SessionSaveLive& live) {
    return cf::save_peak_bytes(mm::deepest_bytes(deepest), cf19::to_own_save_live(live), sizeof(ConversationImageKey), sizeof(SessionKvSource));
}
bool session_save_checkpoints(const std::vector<ConversationCheckpoint>& chain, const SessionSaveLive& live,
                              const std::function<bool(uint64_t need_bytes, std::string& why)>& admit, std::vector<ConversationCheckpoint>& out,
                              std::string& why) {
    return cf::save_checkpoints(chain, cf19::to_own_save_live(live), sizeof(ConversationImageKey), sizeof(SessionKvSource), admit, out, why);
}

bool session_file_write(const std::string& path, const SavedConversation& meta, const std::vector<SessionKvSource>& kv, const SessionFileIdentity& id,
                        size_t& bytes, std::string& error, const SessionWriteOptions& options, SessionStatus* status) {
    return cf19::write_file_mapped<SessionError, SavedConversation, SessionKvSource>(path, meta, &kv, id, bytes, error, options, status);
}
bool session_file_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options, SessionStatus* status) {
    return cf19::write_file_mapped<SessionError, SavedConversation, cf::detail::NoSource>(path, image, nullptr, id, bytes, error, options, status);
}
bool session_file_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& image, size_t& bytes, std::string& error,
                       const SessionReadLimits& limits, SessionStatus* status) {
    return cf19::read_file_mapped<SessionError>(path, id, image, bytes, error, limits, status);
}

}
