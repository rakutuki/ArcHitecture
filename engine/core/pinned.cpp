// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/pinned.hpp"
#include "archi/core/device.hpp"
#include "archi/core/runtime.hpp"
#include "archi/platform/memory.hpp"
#include "memory/pinned_sycl_ops_b70.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace archi::core {
namespace pb = archi_own::pinned_arena_b70;
namespace pd = archi_own::pinned_arena_driver_b70;
namespace pso = archi_own::pinned_sycl_ops_b70;

uint64_t fnv1a64(const uint8_t* p, uint64_t n, uint64_t seed) { return pb::fnv1a64(p, n, seed); }

namespace {
std::vector<int> g_copy_devices;

struct PinnedBridge {
    static uint64_t max_alloc_bytes() { return archi::core::max_alloc_bytes(); }
    static Runtime& rt_get() { return Runtime::get(); }
    static Runtime& rt_at(int d) { return Runtime::at(d); }
    static bool lock_resident(uint8_t* base, uint64_t bytes, std::string& note) {
        const archi::platform::LockResult lr = archi::platform::lock_resident(base, bytes);
        note = lr.note;
        return lr.ok;
    }
};

pd::DriverOps driver_ops() { return pso::make_driver_ops<PinnedBridge>(&g_copy_devices); }
}

void arena_copy_devices(const std::vector<int>& devices) { g_copy_devices = devices; }

#define STRATA_PINNED_VIEW() \
    pd::ArenaView<PageBacking> { \
        base, capacity, backing, PageBacking::LargePages, PageBacking::NormalPages, note, registered_bytes, \
        slice_bytes, registered_slices, slice_starts, layer_base, shared_fd_, shared_locked_, bounds_, \
        map_, map_bytes_, reg_, pieces_, other_reg_ \
    }

PinnedArena::PinnedArena(uint64_t bytes, uint64_t slice) : PinnedArena(bytes, slice, std::vector<uint64_t>{}) {}

PinnedArena::PinnedArena(uint64_t bytes, uint64_t slice, const std::vector<uint64_t>& cuts) : capacity(bytes) {
    (void) slice;
    std::string err;
    pso::throw_if_failed<DeviceError>(pd::init_private(STRATA_PINNED_VIEW(), bytes, cuts, driver_ops(), err), err);
}

PinnedArena::PinnedArena(uint64_t bytes, const std::vector<uint64_t>& bounds, uint64_t pad, bool host_usm,
                         const std::vector<uint64_t>& cuts)
    : capacity(bytes), bounds_(bounds) {
    std::string err;
    pso::throw_if_failed<DeviceError>(
        pd::init_bounded(STRATA_PINNED_VIEW(), bytes, bounds, pad, host_usm, cuts, driver_ops(), err), err);
}

PinnedArena::PinnedArena(uint64_t bytes, const std::vector<uint64_t>& bounds, uint64_t max_pinned_bytes,
                         const std::string& file, uint64_t pack_hash, const std::vector<uint64_t>& cuts)
    : capacity(bytes), bounds_(bounds) {
    (void) max_pinned_bytes;
    std::string err;
    pso::throw_if_failed<DeviceError>(
        pd::init_shared(STRATA_PINNED_VIEW(), bytes, bounds, file, pack_hash, cuts, driver_ops(), err), err);
}

bool PinnedArena::begin_shared_population() {
    bool needs_populate = true;
    std::string err;
    pso::throw_if_failed<DeviceError>(pd::begin_shared_population(STRATA_PINNED_VIEW(), needs_populate, err), err);
    return needs_populate;
}

void PinnedArena::publish_shared() {
    std::string err;
    pso::throw_if_failed<DeviceError>(pd::publish_shared(STRATA_PINNED_VIEW(), err), err);
}

bool PinnedArena::to_host_usm(uint64_t pad, std::string& err, const std::function<uint64_t()>& ram_available) {
    return pd::to_host_usm(STRATA_PINNED_VIEW(), pad, driver_ops(), ram_available, err);
}

uint8_t* PinnedArena::at(uint64_t off) const { return pb::arena_at(static_cast<uint8_t*>(base), layer_base, bounds_, off); }

bool PinnedArena::register_on(int device, std::string& err) {
    return pd::register_on(device, pieces_, other_reg_, driver_ops(), err);
}

void PinnedArena::unmap(bool file_view) {
    pb::unmap_region(map_, map_bytes_, file_view);
    map_ = base = nullptr;
}

PinnedArena::~PinnedArena() { pd::teardown(STRATA_PINNED_VIEW(), driver_ops()); }

#undef STRATA_PINNED_VIEW

LoadStats load_experts(const std::string& path, uint8_t* dst, uint64_t blob_bytes, uint64_t blobs_per_layer,
                       uint64_t layers, int threads, uint64_t chunk) {
    return pb::load_experts<LoadStats>(path, dst, blob_bytes, blobs_per_layer, layers, threads, chunk);
}

LoadStats load_experts_ranges(const std::string& path, const std::vector<uint8_t*>& layer_dst,
                              const std::vector<uint64_t>& layer_off, const std::vector<uint64_t>& layer_bytes,
                              int threads, uint64_t chunk) {
    return pb::load_experts_ranges<LoadStats>(path, layer_dst, layer_off, layer_bytes, threads, chunk);
}

StreamStats stream_bandwidth(const uint8_t* src, uint64_t bytes, uint64_t chunk, int iters) {
    return pso::run_stream_bandwidth<DeviceArena, DeviceError, PinnedBridge, StreamStats>(src, bytes, chunk, iters);
}

}
