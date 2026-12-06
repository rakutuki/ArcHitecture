// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "runtime/host_iface_helpers_b70.hpp"

namespace archi::core {

void arena_copy_devices(const std::vector<int>& devices);

enum class PageBacking { LargePages, NormalPages };

struct PinnedArena {
    void* base = nullptr;
    uint64_t capacity = 0;
    PageBacking backing = PageBacking::NormalPages;
    std::string note;
    uint64_t locked_bytes = 0;
    uint64_t registered_bytes = 0;
    uint64_t slice_bytes = 0;
    int registered_slices = 0;

    PinnedArena() = default;

    explicit PinnedArena(uint64_t bytes, uint64_t slice = 0);

    PinnedArena(uint64_t bytes, uint64_t slice, const std::vector<uint64_t>& cuts);

    PinnedArena(uint64_t bytes, const std::vector<uint64_t>& bounds, uint64_t pad = 0, bool host_usm = false,
                const std::vector<uint64_t>& cuts = {});
    PinnedArena(uint64_t bytes, const std::vector<uint64_t>& bounds, uint64_t max_pinned_bytes,
                const std::string& shared_file, uint64_t pack_hash, const std::vector<uint64_t>& cuts = {});

    bool begin_shared_population();
    void publish_shared();
    std::vector<uint64_t> slice_starts;
    ~PinnedArena();
    PinnedArena(const PinnedArena&) = delete;
    PinnedArena& operator=(const PinnedArena&) = delete;

    bool register_on(int device, std::string& err);

    bool registered_on(int device) const {
        return archi::runtime::device_registered(other_reg_, device);
    }

    bool to_host_usm(uint64_t pad, std::string& err, const std::function<uint64_t()>& ram_available = {});
    bool valid() const { return base != nullptr; }
    uint8_t* data() const { return (uint8_t*) base; }

    uint8_t* at(uint64_t off) const;
    std::vector<uint8_t*> layer_base;

private:
    void unmap(bool file_view);
    int shared_fd_ = -1;
    bool shared_locked_ = false;
    std::vector<uint64_t> bounds_;
    void* map_ = nullptr;
    size_t map_bytes_ = 0;
    std::vector<void*> reg_;
    std::vector<std::pair<void*, size_t>> pieces_;
    std::vector<std::pair<int, std::vector<void*>>> other_reg_;
};

struct LoadStats {
    double seconds = 0.0;

    double read_seconds = 0.0;
    double copy_seconds = 0.0;

    bool ok = true;
    std::string error;
    uint64_t bytes = 0;
    uint64_t layers = 0;
    std::vector<uint64_t> layer_checksums;
    double gib_per_second() const { return seconds > 0 ? (double) bytes / (1024.0 * 1024 * 1024) / seconds : 0.0; }

    double read_gib_per_second(int threads) const {
        return archi::runtime::read_gib_per_second(bytes, read_seconds, threads);
    }
};

LoadStats load_experts(const std::string& path, uint8_t* dst, uint64_t blob_bytes, uint64_t blobs_per_layer,
                       uint64_t layers, int threads, uint64_t chunk);

LoadStats load_experts_ranges(const std::string& path, const std::vector<uint8_t*>& layer_dst,
                              const std::vector<uint64_t>& layer_off, const std::vector<uint64_t>& layer_bytes,
                              int threads, uint64_t chunk);

uint64_t fnv1a64(const uint8_t* p, uint64_t n, uint64_t seed = 1469598103934665603ull);

struct StreamStats {
    double seconds = 0.0;
    uint64_t bytes = 0;
    uint64_t chunk = 0;
    double gib_per_second() const { return seconds > 0 ? (double) bytes / (1024.0 * 1024 * 1024) / seconds : 0.0; }
};

StreamStats stream_bandwidth(const uint8_t* src, uint64_t bytes, uint64_t chunk, int iters);

}
