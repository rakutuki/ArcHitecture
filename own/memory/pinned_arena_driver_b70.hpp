// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/memory/pinned_arena_driver_b70.hpp - Phase 16 H1-B2: runtime-agnostic driver for the host expert arena.
//
// Owns the private, bounded/host-USM, and shared-file arena construction flows, piece registration planning,
// secondary-GPU registration verification, host-USM migration, shared population locking, and exception-safe
// teardown via an injected DriverOps table.
#pragma once

#include "pinned_arena_b70.hpp"
#include "runtime/env_b70.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::pinned_arena_driver_b70 {

namespace pb = archi_own::pinned_arena_b70;

struct DriverOps {
    void* ctx = nullptr;
    const std::vector<int>* copy_devices = nullptr;

    uint64_t (*primary_max_alloc)(void* ctx) = nullptr;
    uint64_t (*device_max_alloc)(void* ctx, int device) = nullptr;

    void (*prepare_copy_primary)(void* ctx, void* ptr, size_t n) = nullptr;
    void (*release_copy_primary)(void* ctx, void* ptr) = nullptr;
    void (*finish_primary)(void* ctx) = nullptr;

    void (*prepare_copy_device)(void* ctx, int device, void* ptr, size_t n) = nullptr;
    void (*release_copy_device)(void* ctx, int device, void* ptr) = nullptr;
    void (*finish_device)(void* ctx, int device) = nullptr;

    void* (*alloc_host)(void* ctx, size_t n) = nullptr;
    void (*free_host)(void* ctx, void* ptr) = nullptr;

    uint8_t* (*alloc_device)(void* ctx, int device, size_t n) = nullptr;
    void (*free_device)(void* ctx, int device, void* ptr) = nullptr;
    void (*device_roundtrip)(void* ctx, int device, uint8_t* dev_buf, const uint8_t* src, uint8_t* back,
                             size_t n) = nullptr;

    // Windows ARCHI_ARENA_NO_REGISTER=1 path: keep ordinary mapping resident.
    bool (*lock_resident)(void* ctx, uint8_t* base, uint64_t bytes, std::string& note) = nullptr;
};

template <typename BackingT>
struct ArenaView {
    void*& base;
    uint64_t& capacity;
    BackingT& backing;
    BackingT large_pages;
    BackingT normal_pages;
    std::string& note;
    uint64_t& registered_bytes;
    uint64_t& slice_bytes;
    int& registered_slices;
    std::vector<uint64_t>& slice_starts;
    std::vector<uint8_t*>& layer_base;
    int& shared_fd;
    bool& shared_locked;
    std::vector<uint64_t>& bounds;
    void*& map;
    size_t& map_bytes;
    std::vector<void*>& reg;
    std::vector<std::pair<void*, size_t>>& pieces;
    std::vector<std::pair<int, std::vector<void*>>>& other_reg;
};

inline void register_pieces(uint8_t* base, uint64_t bytes, const std::vector<uint64_t>& cuts, std::vector<void*>& reg,
                            std::vector<std::pair<void*, size_t>>& pieces, const DriverOps& ops) {
    uint64_t limit = ops.primary_max_alloc(ops.ctx);
    if (ops.copy_devices != nullptr) {
        for (int d : *ops.copy_devices) limit = std::min(limit, ops.device_max_alloc(ops.ctx, d));
    }
    for (const auto& pc : pb::plan_pieces(bytes, cuts, limit)) {
        ops.prepare_copy_primary(ops.ctx, base + pc.first, (size_t) pc.second);
        reg.push_back(base + pc.first);
        pieces.emplace_back(base + pc.first, (size_t) pc.second);
    }
}

inline void release_all(std::vector<void*>& reg, const DriverOps& ops) {
    for (void* r : reg) ops.release_copy_primary(ops.ctx, r);
    reg.clear();
}

template <typename BackingT>
inline bool init_private(const ArenaView<BackingT>& s, uint64_t bytes, const std::vector<uint64_t>& cuts,
                         const DriverOps& ops, std::string& err) {
    if (!bytes || bytes > std::numeric_limits<size_t>::max() - pb::kHugePage) {
        err = "the expert arena requires a nonzero size";
        return false;
    }
    std::string map_err;
    if (!pb::map_private(bytes, s.map, s.map_bytes, s.base, map_err)) {
        err = std::move(map_err);
        return false;
    }
    bool huge = false;
    std::string thp_skip;
#if defined(_WIN32)
    if (const char* e = archi::env::get("ARCHI_ARENA_NO_REGISTER"); e && *e == '1') {
        std::string lock_note;
        const bool ok =
            ops.lock_resident && ops.lock_resident(ops.ctx, static_cast<uint8_t*>(s.base), bytes, lock_note);
        if (!ok) {
            pb::unmap_region(s.map, s.map_bytes, false);
            s.map = s.base = nullptr;
            err = "ARCHI_ARENA_NO_REGISTER: keeping the expert arena resident failed: " + lock_note;
            return false;
        }
        s.backing = s.normal_pages;
        s.registered_bytes = 0;
        s.registered_slices = 0;
        s.note = "registration skipped (ARCHI_ARENA_NO_REGISTER); " + lock_note + "; 4 KB pages";
        return true;
    }
#else
    thp_skip = pb::thp_request_skipped(bytes);
    huge = thp_skip.empty() && pb::advise_hugepage(s.base, bytes);
#endif
    try {
        register_pieces(static_cast<uint8_t*>(s.base), bytes, cuts, s.reg, s.pieces, ops);
    } catch (const std::exception& e) {
        release_all(s.reg, ops);
        s.pieces.clear();
        pb::unmap_region(s.map, s.map_bytes, false);
        s.map = s.base = nullptr;
        err = std::string("registering the expert arena for device copies failed: ") + e.what();
        return false;
    }
    s.backing = huge ? s.large_pages : s.normal_pages;
    s.registered_bytes = bytes;
    s.registered_slices = 1;
    s.slice_starts = {0};
    s.note = std::string("one mapping registered for device copies") +
             (s.reg.size() > 1 ? " in " + std::to_string(s.reg.size()) + " pieces (the GPU's largest allocation)" : "") +
             "; " +
#if defined(_WIN32)
             "4 KB pages; no VirtualLock";
#else
             (!thp_skip.empty() ? thp_skip
              : huge             ? "transparent huge pages requested (madvise)"
                                 : "madvise(MADV_HUGEPAGE) refused: 4 KB pages") +
             "; no mlock";
#endif
    return true;
}

template <typename BackingT>
inline bool init_bounded(const ArenaView<BackingT>& s, uint64_t bytes, const std::vector<uint64_t>& bounds,
                         uint64_t pad, bool host_usm, const std::vector<uint64_t>& cuts, const DriverOps& ops,
                         std::string& err) {
    if (!host_usm) {
        const std::vector<uint64_t> eff_cuts =
            cuts.empty()
                ? (bounds.empty() ? std::vector<uint64_t>{}
                                  : std::vector<uint64_t>(bounds.begin() + 1, bounds.end()))
                : cuts;
        return init_private(s, bytes, eff_cuts, ops, err);
    }
    if (bounds.size() < 2 || bounds.back() > bytes) {
        err = "the expert arena's layer bounds are invalid";
        return false;
    }
    for (size_t l = 0; l + 1 < bounds.size(); ++l) {
        const uint64_t n = bounds[l + 1] - bounds[l] + pad;
        void* p = ops.alloc_host(ops.ctx, (size_t) n);
        if (!p) {
            for (uint8_t* q : s.layer_base) ops.free_host(ops.ctx, q);
            s.layer_base.clear();
            s.pieces.clear();
            s.slice_starts.clear();
            err = "host USM for the expert arena refused at layer " + std::to_string(l) + " (" + std::to_string(n) +
                  " B)";
            return false;
        }
        s.layer_base.push_back(static_cast<uint8_t*>(p));
        s.pieces.emplace_back(p, (size_t) n);
        s.slice_starts.push_back(bounds[l]);
    }
    s.base = s.layer_base[0];
    s.backing = s.normal_pages;
    s.registered_bytes = bytes;
    s.slice_bytes = 1;
    s.registered_slices = (int) s.layer_base.size();
    s.note = "host USM, one block per layer (" + std::to_string(s.layer_base.size()) +
             "): pinned and readable by GPU kernels";
    return true;
}

template <typename BackingT>
inline bool init_shared(const ArenaView<BackingT>& s, uint64_t bytes, const std::vector<uint64_t>& bounds,
                        const std::string& file, uint64_t pack_hash, const std::vector<uint64_t>& cuts,
                        const DriverOps& ops, std::string& err) {
    if (!bytes || bytes > (uint64_t) std::numeric_limits<int64_t>::max() - pb::kArenaHeaderBytes - pb::kHugePage) {
        err = "shared arena: invalid size";
        return false;
    }
    s.shared_fd = pb::open_file(file);
    if (s.shared_fd < 0) {
        err = "shared arena: cannot open backing file";
        return false;
    }
    auto cleanup = [&]() {
        release_all(s.reg, ops);
        pb::unmap_region(s.map, s.map_bytes, true);
        s.map = s.base = nullptr;
        pb::close_file(s.shared_fd);
        s.shared_fd = -1;
    };
    try {
        if (const char* e = pb::arena_lock(s.shared_fd)) {
            err = e;
            cleanup();
            return false;
        }
        s.shared_locked = true;
        const pb::SharedInspect in = pb::inspect_shared(s.shared_fd, bytes, pack_hash);
        if (in.fatal != nullptr) {
            err = in.fatal;
            cleanup();
            return false;
        }
        if (in.incompatible) {
            s.note = in.note;
            pb::unlock(s.shared_fd);
            s.shared_locked = false;
            pb::close_file(s.shared_fd);
            s.shared_fd = -1;
            return true;
        }
        std::string map_err;
        if (!pb::map_shared(s.shared_fd, bytes, s.map, s.map_bytes, s.base, map_err)) {
            err = std::move(map_err);
            cleanup();
            return false;
        }
#if defined(_WIN32)
        const bool huge = false;
#else
        const bool huge = pb::thp_request_skipped(bytes).empty() && pb::advise_hugepage(s.base, bytes);
#endif
        register_pieces(static_cast<uint8_t*>(s.base), bytes, cuts.empty() ? bounds : cuts, s.reg, s.pieces, ops);
        s.registered_bytes = bytes;
        s.registered_slices = 1;
        s.slice_starts = {0};
        s.backing = huge ? s.large_pages : s.normal_pages;
        s.note = "shared file mapping registered in device-sized slices; no mlock";
        pb::unlock(s.shared_fd);
        s.shared_locked = false;
        return true;
    } catch (...) {
        cleanup();
        throw;
    }
}

template <typename BackingT>
inline bool begin_shared_population(const ArenaView<BackingT>& s, bool& needs_populate, std::string& err) {
    if (s.shared_fd < 0) {
        needs_populate = true;
        return true;
    }
    if (const char* e = pb::arena_lock(s.shared_fd)) {
        err = e;
        return false;
    }
    s.shared_locked = true;
    const int state = pb::population_state(s.shared_fd);
    if (state < 0) {
        err = "shared arena: cannot read population state";
        return false;
    }
    if (state == 1) {
        pb::unlock(s.shared_fd);
        s.shared_locked = false;
        needs_populate = false;
        return true;
    }
    needs_populate = true;
    return true;
}

template <typename BackingT>
inline bool publish_shared(const ArenaView<BackingT>& s, std::string& err) {
    if (s.shared_fd < 0) return true;
    if (!s.shared_locked) {
        err = "shared arena: population lock is not held";
        return false;
    }
    if (const char* e = pb::publish_population(s.shared_fd, s.base, s.capacity)) {
        err = e;
        return false;
    }
    pb::unlock(s.shared_fd);
    s.shared_locked = false;
    return true;
}

template <typename BackingT>
inline bool to_host_usm(const ArenaView<BackingT>& s, uint64_t pad, const DriverOps& ops,
                        const std::function<uint64_t()>& ram_available, std::string& err) {
    if (!s.layer_base.empty()) return true;
    if (s.base == nullptr || s.map == nullptr || s.shared_fd >= 0 || s.bounds.size() < 2) {
        err = "only a private mapping with layer bounds moves into host USM";
        return false;
    }
    try {
        ops.finish_primary(ops.ctx);
        for (auto& o : s.other_reg) {
            ops.finish_device(ops.ctx, o.first);
            for (void* q : o.second) ops.release_copy_device(ops.ctx, o.first, q);
        }
        s.other_reg.clear();
        release_all(s.reg, ops);
    } catch (const std::exception& e) {
        err = std::string("releasing the arena's registrations: ") + e.what();
        return false;
    }
    struct MoveCtx {
        const DriverOps& drv;
        const std::vector<std::pair<void*, size_t>>& pieces;
        std::vector<void*>& reg;
        const std::function<uint64_t()>& ram;
    } mctx{ops, s.pieces, s.reg, ram_available};
    pb::HostUsmOps hops;
    hops.ctx = &mctx;
    hops.alloc_host = [](void* x, size_t n) {
        const auto& d = static_cast<MoveCtx*>(x)->drv;
        return d.alloc_host(d.ctx, n);
    };
    hops.free_host = [](void* x, void* p) {
        const auto& d = static_cast<MoveCtx*>(x)->drv;
        d.free_host(d.ctx, p);
    };
    hops.reregister = [](void* x, std::string& why) {
        auto* c = static_cast<MoveCtx*>(x);
        try {
            for (const auto& pc : c->pieces) {
                c->drv.prepare_copy_primary(c->drv.ctx, pc.first, pc.second);
                c->reg.push_back(pc.first);
            }
        } catch (const std::exception& e) {
            why = e.what();
            return false;
        }
        return true;
    };
    if (ram_available) hops.ram_available = [](void* x) { return static_cast<MoveCtx*>(x)->ram(); };
    std::vector<uint8_t*> blocks;
    if (!pb::move_layers_to_host_usm(static_cast<uint8_t*>(s.base), s.bounds, pad, s.shared_fd >= 0, hops, blocks, err))
        return false;
    const size_t layers = s.bounds.size() - 1;
    pb::unmap_region(s.map, s.map_bytes, s.shared_fd >= 0);
    s.map = s.base = nullptr;
    s.map_bytes = 0;
    s.layer_base = std::move(blocks);
    s.pieces.clear();
    s.slice_starts.clear();
    for (size_t l = 0; l < layers; ++l) {
        s.pieces.emplace_back(s.layer_base[l], (size_t) (s.bounds[l + 1] - s.bounds[l] + pad));
        s.slice_starts.push_back(s.bounds[l]);
    }
    s.base = s.layer_base[0];
    s.backing = s.normal_pages;
    s.slice_bytes = 1;
    s.registered_slices = (int) layers;
    s.note = "host USM, one block per layer (" + std::to_string(layers) +
             "), moved from the registered mapping: readable by GPU kernels for the PCIe share";
    return true;
}

inline bool register_on(int device, const std::vector<std::pair<void*, size_t>>& pieces,
                        std::vector<std::pair<int, std::vector<void*>>>& other_reg, const DriverOps& ops,
                        std::string& err) {
    for (const auto& o : other_reg)
        if (o.first == device) return true;
    std::vector<void*> regs;
    try {
        for (const auto& p : pieces) {
            ops.prepare_copy_device(ops.ctx, device, p.first, p.second);
            regs.push_back(p.first);
        }
        uint8_t* d = ops.alloc_device(ops.ctx, device, 64 << 10);
        if (d == nullptr) throw std::runtime_error("no device memory to check the registration");
        struct Probe {
            const DriverOps& ops;
            int device;
            uint8_t* d;
        } probe{ops, device, d};
        pb::ProbeOps pops;
        pops.ctx = &probe;
        pops.roundtrip = [](void* x, const uint8_t* src, uint8_t* back, size_t n) {
            Probe* p = static_cast<Probe*>(x);
            p->ops.device_roundtrip(p->ops.ctx, p->device, p->d, src, back, n);
        };
        const std::string wrong = pb::verify_registration(pieces, pops);
        ops.free_device(ops.ctx, device, d);
        if (!wrong.empty()) throw std::runtime_error(wrong);
    } catch (const std::exception& e) {
        for (void* r : regs) ops.release_copy_device(ops.ctx, device, r);
        err = std::string("registering the expert arena on GPU ") + std::to_string(device) + ": " + e.what();
        return false;
    }
    other_reg.emplace_back(device, std::move(regs));
    return true;
}

template <typename BackingT>
inline void teardown(const ArenaView<BackingT>& s, const DriverOps& ops) {
    const bool file_view = s.shared_fd >= 0;
    if (s.shared_fd >= 0) pb::close_file(s.shared_fd);
    for (auto& o : s.other_reg) {
        try {
            ops.finish_device(ops.ctx, o.first);
            for (void* p : o.second) ops.release_copy_device(ops.ctx, o.first, p);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Xe runtime: releasing the expert arena on GPU %d failed: %s; the exit continues "
                                 "(the driver reclaims it with the process)\n", o.first, e.what());
            std::fflush(stderr);
        }
    }
    if (!s.layer_base.empty()) {
        for (uint8_t* p : s.layer_base) ops.free_host(ops.ctx, p);
        return;
    }
    if (!s.base) return;
    try {
        ops.finish_primary(ops.ctx);
        for (void* r : s.reg) ops.release_copy_primary(ops.ctx, r);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Xe runtime: releasing the expert arena failed: %s; the exit continues (the driver "
                             "reclaims it with the process)\n", e.what());
        std::fflush(stderr);
    }
    pb::unmap_region(s.map, s.map_bytes, file_view);
    s.map = s.base = nullptr;
}

}  // namespace archi_own::pinned_arena_driver_b70
