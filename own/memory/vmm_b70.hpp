// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/memory/vmm_b70.hpp - the elastic K/V's VmmRange::map_range algorithm (pure MIT, callbacks in, no device dependency).
// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
// Access is set once per run of newly mapped chunks (it costs as much as the map).
#pragma once

#include <cstdint>

namespace archi::memory {

using VmmChunkHandle = unsigned long long;

template <class Take, class Mapped, class MapOne, class Commit, class NewChunk, class FreeChunk>
bool vmm_map_range(int64_t lo, int64_t hi, int64_t chunks, const Take& take, Mapped mapped, MapOne map_one,
                   Commit commit_run, NewChunk chunk_new, FreeChunk chunk_free) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks ? chunks : hi;
    int64_t run = -1;
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunkHandle h = take();
        if (h == 0) h = chunk_new();
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

}  // namespace archi::memory
