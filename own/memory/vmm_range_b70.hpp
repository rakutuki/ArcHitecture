// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/vmm_range_b70.hpp - Virtual memory chunk rounding (2 MiB minimum), one-time capability probe cache, and
// VmmRange reserve/release/map_one/unmap/commit_run helpers via Ops callbacks.  Header-only, C++20, zero strata/ or
// SYCL header dependency.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace archi_own::vmm_range_b70 {

using ChunkHandle = unsigned long long;

// Device granularity rounded up to at least 2 MiB (maps 64 KiB Level Zero granularity to 2 MiB chunks).
inline constexpr uint64_t kMinChunk = uint64_t(2) << 20;

struct ApiInfo {
    bool ok = false;
    uint64_t gran = 0;
    uint64_t device_gran = 0;
};

template <class Ops>
inline const ApiInfo& api_info() {
    static ApiInfo a;
    static std::once_flag once;
    std::call_once(once, [] {
        if (!Ops::vmem_supported()) return;
        const uint64_t g = static_cast<uint64_t>(Ops::vmem_granularity());
        if (g == 0) return;
        a.device_gran = g;
        a.gran = (kMinChunk + g - 1) / g * g;
        a.ok = true;
    });
    return a;
}

template <class Ops>
inline bool available() {
    return api_info<Ops>().ok;
}

template <class Ops>
inline uint64_t granularity() {
    const ApiInfo& a = api_info<Ops>();
    return a.ok ? a.gran : 0;
}

template <class Ops>
inline bool large_pages() {
    const ApiInfo& a = api_info<Ops>();
    return a.ok && a.device_gran >= kMinChunk;
}

template <class Ops>
inline ChunkHandle chunk_new() {
    const ApiInfo& a = api_info<Ops>();
    if (!a.ok) return 0;
    return Ops::vmem_new(static_cast<size_t>(a.gran));
}

template <class Ops>
inline void chunk_free(ChunkHandle h) {
    if (h != 0) Ops::vmem_delete(h);
}

inline int64_t range_mapped_count(const std::vector<ChunkHandle>& h) {
    int64_t n = 0;
    for (const ChunkHandle x : h) n += (x != 0);
    return n;
}

template <class Ops>
inline ChunkHandle range_unmap(unsigned long long base, std::vector<ChunkHandle>& h, int64_t i) {
    if (i < 0 || i >= static_cast<int64_t>(h.size()) || h[static_cast<size_t>(i)] == 0) return 0;
    const uint64_t G = api_info<Ops>().gran;
    if (!Ops::vmem_detach(reinterpret_cast<void*>(static_cast<uintptr_t>(base + static_cast<uint64_t>(i) * G)),
                          static_cast<size_t>(G)))
        return 0;
    const ChunkHandle old = h[static_cast<size_t>(i)];
    h[static_cast<size_t>(i)] = 0;
    return old;
}

template <class Ops>
inline void range_release(unsigned long long& base, std::vector<ChunkHandle>& h) {
    if (base == 0) return;
    const int64_t count = static_cast<int64_t>(h.size());
    for (int64_t i = 0; i < count; ++i) chunk_free<Ops>(range_unmap<Ops>(base, h, i));
    Ops::vmem_free(reinterpret_cast<void*>(static_cast<uintptr_t>(base)),
                   static_cast<size_t>(static_cast<uint64_t>(h.size()) * api_info<Ops>().gran));
    base = 0;
    h.clear();
}

template <class Ops>
inline bool range_reserve(unsigned long long& base, std::vector<ChunkHandle>& h, uint64_t bytes) {
    range_release<Ops>(base, h);
    const ApiInfo& a = api_info<Ops>();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    void* p = Ops::vmem_reserve(static_cast<size_t>(n * a.gran));
    if (p == nullptr) return false;
    base = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
    h.assign(static_cast<size_t>(n), 0);
    return true;
}

template <class Ops>
inline bool range_map_one(unsigned long long base, std::vector<ChunkHandle>& h, int64_t i, ChunkHandle chunk) {
    const uint64_t G = api_info<Ops>().gran;
    if (!Ops::vmem_attach(chunk,
                          reinterpret_cast<void*>(static_cast<uintptr_t>(base + static_cast<uint64_t>(i) * G)),
                          static_cast<size_t>(G)))
        return false;
    h[static_cast<size_t>(i)] = chunk;
    return true;
}

template <class Ops, class SetAccessFn>
inline bool range_commit_run(unsigned long long base, std::vector<ChunkHandle>& h,
                             int64_t lo, int64_t hi, SetAccessFn&& set_access) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) chunk_free<Ops>(range_unmap<Ops>(base, h, c));
    return false;
}

}  // namespace archi_own::vmm_range_b70
