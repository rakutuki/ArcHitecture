// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/generate_m18_b70.hpp - ArcHitecture Phase 18 Wave 2 (Track H1): the Ops mix-ins that src/program/generate.cpp
// re-spelled in several bridge structs (progress readers, expert-layout blob sizes).  Templates over a tiny source
// struct supplied by the caller (zero strata/, zero SYCL).
#pragma once

#include <cstdint>

namespace archi_own::generate_m18_b70 {

// Src::get() -> a const reference to an object with atomic `where` / `detail` / `chunk` members.
template <class Src>
struct ProgressReadOps {
    static const char* where() { return Src::get().where.load(); }
    static auto detail() { return Src::get().detail.load(); }
    static auto chunk() { return Src::get().chunk.load(); }
};

// Src::get() -> the expert layout (blob_bytes(layer)).
template <class Src>
struct BlobBytesOps {
    static auto blob_bytes(int64_t layer) { return Src::get().blob_bytes(layer); }
};

}  // namespace archi_own::generate_m18_b70
