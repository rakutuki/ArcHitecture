// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace archi::core {
class WeightTable;
struct WeightRef;

const uint16_t* hc_bf16_view(const WeightRef* w, int slot, void* stream);

class NativeDense {
public:
    NativeDense() = default;
    ~NativeDense();
    NativeDense(const NativeDense&) = delete;
    NativeDense& operator=(const NativeDense&) = delete;
    bool load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
              bool include_ple_key = false);

    static bool served_names(const std::vector<std::string>& shards, bool include_ple_key,
                             std::set<std::string>& out, std::string& err);

    static void set_layer_range(int lb, int le);

    static bool layer_bytes(const std::vector<std::string>& shards, bool include_ple_key, int64_t n_layers,
                            std::vector<uint64_t>& per_layer, uint64_t& shared, std::string& err);

    static bool keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip, std::string& err);

    static bool hc_q8_wanted();

    static bool hc_side_names(const std::string& pack_dir, std::set<std::string>& hc, std::set<std::string>& others,
                              std::string& err);

    static void adopt(WeightTable& main, const WeightTable& side);

    void set_hc_side(bool on) { hc_side_ = on; }

    bool hc_q8_chosen() const { return !hc_q8_.empty(); }

    bool drop_hc_bf16(WeightTable& table, std::string& err);
    uint64_t weight_bytes() const { return bytes_; }
    size_t tensor_count() const { return weights_.size(); }

    void set_staging_view(const void* borrowed_slab, size_t borrowed_slab_bytes, const uint64_t* borrowed_events,
                          size_t borrowed_event_count) {
        staging_slab_ = const_cast<void*>(borrowed_slab);
        staging_slab_bytes_ = borrowed_slab_bytes;
        staging_events_ = borrowed_events;
        staging_event_count_ = borrowed_event_count;
    }

private:

    void* dense_arena_ = nullptr;
    void* hc_q8_arena_ = nullptr;
    std::vector<void*> loose_;
    std::vector<void*> weights_;
    std::vector<void*> hc_q8_;
    void* scratch_ = nullptr;
    uint64_t bytes_ = 0;
    bool hc_side_ = false;
    void* staging_slab_ = nullptr;
    size_t staging_slab_bytes_ = 0;
    const uint64_t* staging_events_ = nullptr;
    size_t staging_event_count_ = 0;
};
}
