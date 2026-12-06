// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "runtime/host_iface_helpers_b70.hpp"
#include "archi/core/expert_cache.hpp"
#include "archi/core/expert_source.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifndef STRATA_MULTI_GPU
#define STRATA_MULTI_GPU 1
#endif

namespace archi::core {

class RemoteExperts {
public:
    RemoteExperts() = default;
    ~RemoteExperts() = default;
    RemoteExperts(const RemoteExperts&) = delete;
    RemoteExperts& operator=(const RemoteExperts&) = delete;

    static bool preflight(int device, double& free_gib, std::string& err);
    bool open(int device, int slots, int64_t layers, int64_t experts,
              const std::vector<std::pair<int32_t, int32_t>>& ranked,
              const ExpertCache& primary, ExpertSource& source,
              std::vector<uint8_t>& claimed, std::string& err);
    void close();

    bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
               int64_t k, const int32_t* kind, const int32_t* primary_res,
               std::string& err);
    bool owns(int64_t index) const { return owned_[(size_t) index] != 0; }

    bool holds(int64_t layer, int32_t expert) const { return cache_.slot_of(layer, expert) >= 0; }

    int device() const { return device_; }

    const uint8_t* blob_on_device(int64_t layer, int32_t expert) const {
        const int32_t slot = cache_.slot_of(layer, expert);
        return slot >= 0 ? cache_.device_slot(slot) : nullptr;
    }
    bool finish(float* out, std::string& err);
    int64_t resident() const { return cache_.resident(); }
    int64_t computed() const { return computed_; }
    int64_t launched_layers() const { return launched_layers_; }
    double gib() const { return cache_.gib(); }
    uint64_t returned_bytes() const { return returned_bytes_; }
    uint64_t full_row_bytes() const { return full_row_bytes_; }

    bool copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n,
                           uint8_t* hit, std::string& err);

    double ms_begin() const { return ms_begin_; }
    double ms_wait() const { return ms_wait_; }

private:
    int device_ = -1;
    int64_t computed_ = 0;
    int64_t launched_layers_ = 0;
    uint64_t returned_bytes_ = 0;
    uint64_t full_row_bytes_ = 0;
    double ms_begin_ = 0, ms_wait_ = 0;
    ExpertCache cache_;
    std::vector<uint8_t> owned_;
};

class RemotePrefillSource final : public ExpertSource {
public:
    RemotePrefillSource(ExpertSource& fallback, const std::vector<RemoteExperts*>& helpers)
        : fallback_(fallback), helpers_(helpers) {}

    bool from_helper(int64_t layer, int64_t expert) const {
        return archi::runtime::any_helper_holds(helpers_, layer, (int32_t) expert);
    }

    uint64_t helper_blobs() const { return helper_blobs_.load(std::memory_order_relaxed); }
    uint64_t helper_bytes() const { return helper_bytes_.load(std::memory_order_relaxed); }

    const uint8_t* blob(int64_t layer, int64_t expert) override { return fallback_.blob(layer, expert); }
    int64_t reads() const override { return fallback_.reads(); }
    bool pinned(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? false : fallback_.pinned(layer, expert);
    }
    void begin_layer(int64_t layer, const int32_t* ids, int64_t k) override {
        fallback_.begin_layer(layer, ids, k);
    }
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? nullptr : fallback_.device_alias(layer, expert);
    }
    bool make_kernel_readable(std::string& err) override { return fallback_.make_kernel_readable(err); }
    void prefetch(int64_t layer, int64_t expert) override { fallback_.prefetch(layer, expert); }
    uint64_t release(int64_t layer, int64_t expert) override {
        return from_helper(layer, expert) ? 0 : fallback_.release(layer, expert);
    }
    bool pcie_layer(int64_t layer) const override { return fallback_.pcie_layer(layer); }

    bool transient(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? true : fallback_.transient(layer, expert);
    }
    double cached_share(int64_t samples) const override { return fallback_.cached_share(samples); }
    bool register_on(int device, std::string& err) override { return fallback_.register_on(device, err); }
    bool registered_on(int device) const override { return fallback_.registered_on(device); }
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const override {
        return fallback_.advise_pairs(pairs, n);
    }
    void prefetch(int64_t layer, const int64_t* experts, int64_t n) override {
        fallback_.prefetch(layer, experts, n);
    }

private:
    void warn(const std::string& err);
    ExpertSource& fallback_;
    std::vector<RemoteExperts*> helpers_;
    std::atomic<uint64_t> helper_blobs_{0}, helper_bytes_{0};
    std::atomic<bool> warned_{false};
};

}

namespace archi::core {
inline bool RemoteExperts::preflight(int, double& free_gib, std::string& err) {
    free_gib = 0;
    err = "multi-GPU disabled (STRATA_MULTI_GPU=OFF)";
    return false;
}
inline bool RemoteExperts::open(int, int, int64_t, int64_t, const std::vector<std::pair<int32_t, int32_t>>&,
                                const ExpertCache&, ExpertSource&, std::vector<uint8_t>&, std::string& err) {
    err = "multi-GPU disabled (STRATA_MULTI_GPU=OFF)";
    return false;
}
inline void RemoteExperts::close() {}
inline bool RemoteExperts::begin(int64_t, const float*, const int32_t*, int64_t, int64_t, const int32_t*,
                                 const int32_t*, std::string& err) {
    err = "multi-GPU disabled (STRATA_MULTI_GPU=OFF)";
    return false;
}
inline bool RemoteExperts::finish(float*, std::string& err) {
    err = "multi-GPU disabled (STRATA_MULTI_GPU=OFF)";
    return false;
}
inline bool RemoteExperts::copy_cached_blobs(const int32_t*, const int32_t*, uint8_t* const*, size_t n, uint8_t* hit,
                                             std::string&) {
    archi::runtime::zero_hits(hit, n);
    return true;
}
inline bool RemotePrefillSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    return fallback_.copy_blob(layer, expert, dst);
}
inline void RemotePrefillSource::warn(const std::string&) {}
}
