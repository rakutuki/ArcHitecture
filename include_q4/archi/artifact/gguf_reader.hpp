// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// include_q4/archi/artifact/gguf_reader.hpp - Wave 3b: Q4 (Qwen4-35B-A3B) GGUF reader & architecture guard overlay.
#pragma once

#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "archi/artifact/gguf_split.hpp"
#include "weights/gguf_reader_q4.hpp"

namespace archi {
using archi::weights::ggml_type_name;
using archi::weights::block_geometry;
using archi::weights::TensorInfo;
using archi::weights::Cursor;
using archi::weights::MetaType;
using archi::weights::MetaValue;
using archi::weights::read_value;
using archi::weights::GgufFile;
using Qwen4ExpGuard = archi::weights::Qwen4ExpGuardQ4;
inline std::string check_architecture(const GgufFile& g, const Qwen4ExpGuard& want = {}) {
    return archi::weights::check_architecture_q4(g, want);
}
using archi::weights::tensor_payload_bytes;

// Wave 3b-3 Step 1-b: exact shard-1 path explicitly authorized by Q4 startup after verifying that a standalone PLE GGUF
// was given AND all body layers (blk.0..N-1 + token_embd/output_norm/output) are complete in shard 1.
// Empty by default, so any unauthorized path keeps gguf_split_paths() and split.count validation's strict errors.
inline std::string& standalone_body_shard_slot() {
    static std::string path;
    return path;
}
inline void allow_standalone_body_shard(const std::string& path) { standalone_body_shard_slot() = path; }

class GgufModel {
public:
    explicit GgufModel(const std::vector<std::string>& paths) {
        if (paths.empty()) throw std::runtime_error("GGUF: a model needs at least one shard");
        for (const auto& p : paths) shards_.push_back(std::make_unique<GgufFile>(p));
        validate_split();
        for (size_t i = 0; i < shards_.size(); ++i)
            for (const auto& t : shards_[i]->tensors()) {
                const auto ins = index_.emplace(t.name, std::make_pair(i, &t));
                if (!ins.second)
                    throw std::runtime_error("GGUF: tensor " + t.name + " is in two shards (" +
                                             shards_[ins.first->second.first]->path() + " and " +
                                             shards_[i]->path() + ")");
            }
    }

    static GgufModel open(const std::string& any_shard) {
        try {
            return GgufModel(archi::weights::gguf_split_paths(any_shard));
        } catch (const std::exception&) {
            const auto& allowed = standalone_body_shard_slot();
            if (!allowed.empty() && any_shard == allowed)
                return GgufModel(std::vector<std::string>{any_shard});
            throw;
        }
    }

    size_t size() const { return shards_.size(); }
    const GgufFile& shard(size_t i) const { return *shards_[i]; }
    const GgufFile& meta() const { return *shards_[0]; }
    const TensorInfo* find(const std::string& name, size_t* shard = nullptr) const {
        const auto it = index_.find(name);
        if (it == index_.end()) return nullptr;
        if (shard) *shard = it->second.first;
        return it->second.second;
    }
    bool in_bounds(const TensorInfo& t, size_t s) const {
        const GgufFile& g = *shards_[s];
        const uint64_t bytes = tensor_payload_bytes(t);
        const uint64_t payload = g.file_size() - g.data_start();
        return bytes != 0 && t.offset <= payload && bytes <= payload - t.offset;
    }

private:
    void validate_split() const {
        const size_t n = shards_.size();
        const MetaValue* count0 = shards_[0]->get("split.count");
        if (n == 1) {
            if (count0 && count0->u > 1) {
                const auto& allowed = standalone_body_shard_slot();
                if (!allowed.empty() && shards_[0]->path() == allowed) return;
                throw std::runtime_error("GGUF: " + shards_[0]->path() + " is shard 1 of " + std::to_string(count0->u) +
                                         ", but it was opened as a whole model");
            }
            return;
        }
        if (!shards_[0]->get("general.architecture"))
            throw std::runtime_error("GGUF: " + shards_[0]->path() + " has no general.architecture; the first shard "
                                     "of a split model carries the metadata");
        const MetaValue* total = shards_[0]->get("split.tensors.count");
        uint64_t tensors = 0;
        for (size_t i = 0; i < n; ++i) {
            const GgufFile& g = *shards_[i];
            const MetaValue* count = g.get("split.count");
            const MetaValue* no = g.get("split.no");
            const MetaValue* tc = g.get("split.tensors.count");
            if (!count || !no || count->u != n || no->u != i || (total && (!tc || tc->u != total->u)))
                throw std::runtime_error("GGUF: " + g.path() + " does not declare itself shard " + std::to_string(i + 1) +
                                         " of " + std::to_string(n) + " of this model (split.count / split.no / "
                                         "split.tensors.count)");
            tensors += g.tensors().size();
        }
        if (total && tensors != total->u)
            throw std::runtime_error("GGUF: the " + std::to_string(n) + " shards hold " + std::to_string(tensors) +
                                     " tensors, but split.tensors.count is " + std::to_string(total->u));
    }

    std::vector<std::unique_ptr<GgufFile>> shards_;
    std::map<std::string, std::pair<size_t, const TensorInfo*>> index_;
};
}  // namespace archi
