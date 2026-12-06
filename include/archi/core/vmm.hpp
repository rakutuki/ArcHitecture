// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "memory/vmm_b70.hpp"

#include <cstdint>
#include <vector>

namespace archi::core {

using VmmChunk = unsigned long long;

bool vmm_available();

uint64_t vmm_granularity();

bool vmm_large_pages();

VmmChunk vmm_chunk_new();
void vmm_chunk_free(VmmChunk h);

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    bool reserve(uint64_t bytes);

    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    int64_t mapped_count() const;

    template <class Take> bool map_range(int64_t lo, int64_t hi, const Take& take);

    VmmChunk unmap(int64_t i);

private:
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);

    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    std::vector<VmmChunk> h_;
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, const Take& take) {
    return archi::memory::vmm_map_range(
        lo, hi, chunks(), take, [this](int64_t i) { return mapped(i); },
        [this](int64_t i, VmmChunk h) { return map_one(i, h); },
        [this](int64_t a, int64_t b) { return commit_run(a, b); }, []() { return vmm_chunk_new(); },
        [](VmmChunk h) { vmm_chunk_free(h); });
}

}
