// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/conversation_disk_iface_b70.hpp - the parked-conversation disk index: options, entry, match and the
// best-prefix search (pure MIT).  The ConversationDisk class itself stays in the engine's header (its file-format
// methods are defined by the ABI entry); this holds everything that decides anything.
#pragma once

#include "runtime/conversation_cache_b70.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace archi::runtime {

struct ConversationDiskOptions {
    std::filesystem::path dir;
    std::string fingerprint;       // the model, engine and settings the files must have been written with
    size_t budget = 0;             // bytes of .xsc files the folder may hold
    std::chrono::seconds max_age{0};  // since the file was last written or restored
    size_t checkpoints = 2;        // checkpoints written per conversation: deepest, chain root, then newest use
    bool compress = false;         // the floating-point parts through the built-in ACZ1 codec (needs conversation_disk_can_compress)
    size_t stage_parts = 0;        // a layer split's later GPUs: each state is followed by theirs (the fingerprint
                                   // names the split, so a file is read only by an engine split the same way)
};

struct ConversationDiskMatch {
    size_t index = 0;
    int64_t tokens = 0;
    bool live = false;
};

struct ConversationDiskEntry {
    std::filesystem::path path;
    ConversationCheckpoint live;              // ids and image keys only
    std::vector<ConversationCheckpoint> checkpoints;
    bool cvec = true;
    size_t payload = 0;
};

template<class Token>
ConversationDiskMatch conversation_disk_best(const std::vector<ConversationDiskEntry>& entries,
                                             const std::vector<Token>& prompt,
                                             const std::vector<ConversationImageKey>& images, bool cvec) {
    ConversationDiskMatch best;
    // ties prefer the most recently written or restored file
    for (size_t i = entries.size(); i-- > 0;) {
        const auto& e = entries[i];
        if (e.cvec != cvec) continue;
        const int64_t n = conversation_prefix(e.live, prompt, images);
        if (n > best.tokens) best = {i, n, true};
        for (const auto& c : e.checkpoints) {
            const int64_t k = conversation_prefix(c, prompt, images);
            if (k > best.tokens) best = {i, k, false};
        }
    }
    return best;
}

}  // namespace archi::runtime
