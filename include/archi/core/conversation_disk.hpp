// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/core/conversation_cache.hpp"
#include "archi/core/conversation_file.hpp"
#include "runtime/conversation_disk_iface_b70.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace archi::core {

bool conversation_disk_can_compress();

std::string conversation_file_identity(const std::string& path);

using ConversationDiskOptions = archi::runtime::ConversationDiskOptions;

class ConversationDisk {
public:
    using Match = archi::runtime::ConversationDiskMatch;

    bool enabled() const { return enabled_; }

    bool open(ConversationDiskOptions options, std::string& error);
    size_t size() const { return entries_.size(); }
    size_t folder_bytes() const { return folder_bytes_; }

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
        return archi::runtime::conversation_disk_best(entries_, prompt, images, cvec);
    }

    size_t load_bytes(size_t index) const { return entries_.at(index).payload; }

    bool load(size_t index, SavedConversation& image, std::string& error);

    void touch(size_t index);

    bool save(const SavedConversation& image, size_t& written, std::string& error);

    bool save_streamed(const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                       size_t& written, std::string& error);

    size_t expire();

private:
    using Entry = archi::runtime::ConversationDiskEntry;
    bool remove_file(const std::filesystem::path& path);
    bool enabled_ = false;
    ConversationDiskOptions options_;
    std::vector<Entry> entries_;
    size_t folder_bytes_ = 0;
};

}
