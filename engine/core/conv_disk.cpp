// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/conversation_disk.hpp"
#include "archi/kernels/kv_stream.hpp"
#include "runtime/conv_disk_codec_b70.hpp"

namespace archi::core {
namespace {
namespace cd = archi_own::conv_disk;
namespace cdb = archi_own::conv_disk_codec;

cd::Codec make_codec() { return cdb::make_codec(ConversationBuffer::segment_bytes, archi::kernels::kKvF16); }
bool chain_holds(const ConversationCheckpoint& c, const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                 const std::vector<ConversationCheckpoint>& cps) {
    return conversation_chain_holds(c, ids, images, cps);
}
}

bool conversation_disk_can_compress() { return cdb::can_compress(); }
std::string conversation_file_identity(const std::string& path) { return cd::file_identity(path); }

bool ConversationDisk::open(ConversationDiskOptions options, std::string& error) {
    return cdb::open_disk(enabled_, options_, entries_, folder_bytes_, std::move(options), make_codec(), error);
}
bool ConversationDisk::remove_file(const std::filesystem::path& path) { return cd::remove_file(entries_, path); }
size_t ConversationDisk::expire() { return cdb::expire_disk(enabled_, options_, entries_, folder_bytes_); }
void ConversationDisk::touch(size_t index) { cd::touch(entries_, index); }
bool ConversationDisk::load(size_t index, SavedConversation& image, std::string& error) { return cd::load(options_, entries_, index, image, make_codec(), error); }
bool ConversationDisk::save(const SavedConversation& image, size_t& written, std::string& error) {
    return cdb::save_disk(enabled_, options_, entries_, folder_bytes_, image, make_codec(), chain_holds, written, error);
}
bool ConversationDisk::save_streamed(const SavedConversation& meta, const std::vector<SessionKvSource>& kv, size_t& written, std::string& error) {
    return cdb::save_streamed_disk(enabled_, options_, entries_, folder_bytes_, meta, kv, make_codec(), chain_holds, written, error);
}

}
