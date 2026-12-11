// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// engine_q4/core/expert_cache_q4.cpp - Wave 6 Stage S1-2: Q4-isolated ExpertCache.
// Discrete GPUs (Arc Pro B70 / B65 / B580 / B570 / Pro B50 / Pro B60): 100% identical to engine/core/expert_cache.cpp.
// Integrated GPUs (Core Ultra 200V / Arc 140V UMA) when ARCHI_UMA_DISABLE!=1 and ARCHI_UMA_ZEROCOPY_SLAB!=0:
//   - Allocates the expert cache slab in 4 KiB-aligned `usm_host` (`archi::gpu::alloc_host`), bypassing the legacy
//     50% WDDM `apply_uma_limit` clamp while staying strictly within `max_alloc_bytes` and real-time OS `avail_phys`.
//   - Allows the GPU to read every expert directly at 86+ GB/s AND the CPU to load straight from NVMe into the slab
//     via FILE_FLAG_NO_BUFFERING (0 H2D DMA copies, 0 OS page-cache duplication, true 1x zero-copy residency).

#include "archi/core/expert_cache.hpp"
#include "archi/core/device.hpp"
#include "archi/core/gpu.hpp"
#include "archi/core/on_device.hpp"
#include "archi/core/runtime.hpp"
#include "memory/expert_cache_b70.hpp"
#include "runtime/core_adapters_m19_b70.hpp"
#include "runtime/expert_profile_io.hpp"
#include "runtime/generate_m17_b70.hpp"
#include "runtime/q4_uma_policy_q4.hpp"

#include <algorithm>
#include <cstring>
#include <memory>

namespace archi::core {

bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err) {
    return archi_own::expert_profile::read(path, n_layers, n_expert, ranked, slots, err);
}

std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior) {
    return archi_own::expert_profile::rank_learned(n_layers, n_expert, resident, heat, prior);
}

bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    return archi_own::expert_profile::write(path, n_layers, n_expert, ranked, err);
}

namespace {
bool g_cache_vmm = false;

using Core = archi_own::expert_cache_b70::ExpertCacheCore<archi::gpu::VmemSegment>;
using Refs = archi_own::expert_cache_b70::ExpertCacheRefs<archi::gpu::VmemSegment>;
using archi_own::expert_cache_b70::CacheMemOps;

inline bool current_dev_uma_slab_on() {
    const int dev = archi::core::current_device();
    return archi_own::q4_uma::uma_zerocopy_slab_enabled(archi::core::device_info(dev).integrated);
}

struct GpuApi {
    static bool mem_info(size_t* free_bytes, size_t* total_bytes) {
        if (current_dev_uma_slab_on()) {
            const auto osm = archi_own::q4_uma::query_os_memory();
            const uint64_t max_al = archi::core::max_alloc_bytes();
            if (osm.valid && max_al > 0) {
                const uint64_t cap = std::min<uint64_t>(osm.avail_phys_bytes, max_al);
                if (free_bytes != nullptr) *free_bytes = (size_t) cap;
                if (total_bytes != nullptr) *total_bytes = (size_t) max_al;
                return true;
            }
        }
        return archi::gpu::mem_info(free_bytes, total_bytes);
    }

    static void* alloc_device(size_t bytes) {
        if (current_dev_uma_slab_on()) {
            // Allocate in host USM: 1x physical RAM, 4 KiB-aligned, directly readable by Arc 140V Xe2 at ~87 GB/s
            // and directly writable by Windows FILE_FLAG_NO_BUFFERING ReadFile with 0 H2D DMA copies.
            return archi::gpu::alloc_host(bytes);
        }
        return archi::gpu::alloc_device(bytes);
    }

    static bool memset(void* dst, int value, size_t bytes) {
        if (current_dev_uma_slab_on() && dst != nullptr && archi::gpu::is_host_usm(dst)) {
            std::memset(dst, value, bytes);
            return true;
        }
        return archi::gpu::memset(dst, value, bytes);
    }

    static bool copy(void* dst, const void* src, size_t bytes) {
        if (current_dev_uma_slab_on() && dst != nullptr && src != nullptr &&
            (archi::gpu::is_host_usm(dst) || archi::gpu::is_host_usm(src))) {
            std::memcpy(dst, src, bytes);
            return true;
        }
        return archi::gpu::copy(dst, src, bytes);
    }

    ARCHI_FWD_EACH(, archi::gpu, free, copy_async, stream_sync, device_sync, last_error)
    ARCHI_FWD_EACH(, archi::gpu, vmem_supported, vmem_granularity, vmem_reserve, vmem_free, vmem_map, vmem_unmap, vmem_new, vmem_delete)
};

struct DeviceApi {
    ARCHI_FWD_EACH(, archi::core, max_alloc_bytes, vmm_available)
};

CacheMemOps cache_ops(std::unique_ptr<VmmRange>* vmm) {
    return archi_own::core_adapters_m19_b70::make_expert_cache_ops<
        CacheMemOps, archi::gpu::VmemSegment, VmmRange, VmmChunk, GpuApi, DeviceApi>(vmm);
}
}

#define ARCHI_CORE(S) \
    Core core(Refs{S->base_, S->live_slots_, S->seg_req_, S->seg_, S->reserved_, S->segs_, S->seg_size_, \
                   S->mapped_segs_, S->residency_, S->slots_, S->n_layers_, S->n_expert_, S->blob_, S->next_free_, \
                   S->fills_, S->per_layer_, S->layer_next_, S->off_, S->admitted_, S->piece_max_, \
                   S->alloc_refused_, S->pieces_, S->size_off_, S->last_piece_first_}, \
              cache_ops(&S->vmm_), g_cache_vmm, S->skip_initial_zero_)

#define ARCHI_CORE_M auto* s = this; ARCHI_CORE(s)
#define ARCHI_CORE_C auto* s = const_cast<ExpertCache*>(this); ARCHI_CORE(s)

ExpertCache::~ExpertCache() { close(); }

bool ExpertCache::open_segmented(uint64_t want, std::string& err) { ARCHI_CORE_M; return core.open_segmented(want, err); }
void ExpertCache::release_segmented() { ARCHI_CORE_M; core.release_segmented(); }
int64_t ExpertCache::mapped_bytes() const { ARCHI_CORE_C; return core.mapped_bytes(); }
int64_t ExpertCache::slots_within(int64_t bytes) const { ARCHI_CORE_C; return core.slots_within(bytes); }
bool ExpertCache::shrink(int64_t keep_bytes, std::string& err) { ARCHI_CORE_M; return core.shrink(keep_bytes, err); }
bool ExpertCache::grow(int64_t want_bytes, std::string& err) { ARCHI_CORE_M; return core.grow(want_bytes, err); }
void ExpertCache::set_vmm(bool enabled) { g_cache_vmm = enabled; }

bool ExpertCache::open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err) {
    ARCHI_CORE_M; return core.open(n_slots, n_layers, n_expert, blob_bytes, err);
}
void ExpertCache::start_tables(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes) {
    ARCHI_CORE_M; core.start_tables(n_slots, n_layers, n_expert, blob_bytes);
}
bool ExpertCache::alloc_pieces(const std::vector<uint64_t>& size_off, uint64_t piece_max, bool best_effort,
                               int64_t* fitted, std::string& err) {
    ARCHI_CORE_M; return core.alloc_pieces(size_off, piece_max, best_effort, fitted, err);
}
bool ExpertCache::open_pieces(const std::vector<uint64_t>& size_off, std::string& err) { ARCHI_CORE_M; return core.open_pieces(size_off, err); }
bool ExpertCache::zero_arena() { ARCHI_CORE_M; return core.zero_arena(); }
bool ExpertCache::zero_slot(int32_t slot) { ARCHI_CORE_M; return core.zero_slot(slot); }
bool ExpertCache::open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert, std::string& err) {
    ARCHI_CORE_M; return core.open_sized(slot_bytes, n_layers, n_expert, err);
}
void ExpertCache::close() { ARCHI_CORE_M; core.close(); }

void ExpertCache::layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const { ARCHI_CORE_C; core.layer_slot_range(layer, lo, hi); }
int32_t ExpertCache::slot_of(int64_t layer, int64_t expert) const { ARCHI_CORE_C; return core.slot_of(layer, expert); }
int32_t ExpertCache::admit(int64_t layer, int64_t expert) { ARCHI_CORE_M; return core.admit(layer, expert); }
uint8_t* ExpertCache::device_slot(int32_t slot) { ARCHI_CORE_M; return core.device_slot(slot); }
const uint8_t* ExpertCache::device_slot(int32_t slot) const { ARCHI_CORE_C; return core.device_slot(slot); }

bool ExpertCache::fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes) {
    ARCHI_CORE_M; return core.fill_slot_async(slot, host_blob, stream, err, bytes);
}
bool ExpertCache::fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    ARCHI_CORE_M; return core.fill_slot(slot, host_blob, err, bytes);
}
bool ExpertCache::fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    ARCHI_CORE_M; return core.fill_slot_queued(slot, host_blob, err, bytes);
}
bool ExpertCache::sync_queued(std::string& err) { ARCHI_CORE_M; return core.sync_queued(err); }
bool ExpertCache::verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    ARCHI_CORE_M; return core.verify_slot(slot, host_blob, err, bytes);
}

#undef ARCHI_CORE_M
#undef ARCHI_CORE_C
#undef ARCHI_CORE

}  // namespace archi::core
