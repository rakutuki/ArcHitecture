// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/pinned_copy_hook.hpp - ArcHitecture-H: the run-time registration slot of the AVX-512 NT pinned copy.
// ISA-neutral on purpose (nothing here depends on __AVX512F__), so the -mavx512f TU
// (engine/platform/pinned_copy_avx512.cpp) and every generic TU see identical inline definitions.
#pragma once

#include <atomic>
#include <cstddef>

namespace archi_own::prefill_stager_b70 {

using CopyNtFn = void (*)(void* dst, const void* src, size_t bytes);

inline std::atomic<CopyNtFn>& avx512_nt_fn_slot() {
    static std::atomic<CopyNtFn> slot{nullptr};
    return slot;
}
inline void register_avx512_nt_copy(CopyNtFn fn) { avx512_nt_fn_slot().store(fn, std::memory_order_release); }

}  // namespace archi_own::prefill_stager_b70
