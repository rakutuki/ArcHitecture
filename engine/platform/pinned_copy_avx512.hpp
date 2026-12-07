// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine/platform/pinned_copy_avx512.hpp - ArcHitecture-H: the AVX-512 non-temporal pinned-buffer copy, compiled in its
// own TU (-mavx512f) so a generic x86-64-v3 build keeps every other TU free of 512-bit instructions.  Registered into
// archi_own::prefill_stager_b70 and called only after a CPUID/XCR0 check (have_avx512_runtime()).
#pragma once

#include <cstddef>

namespace archi_own::prefill_stager_b70 {

/// dst 64-byte aligned, bytes >= 64 expected (any size is correct).  NT stores + sfence.  Needs AVX-512F at run time.
void copy_to_pinned_avx512_nt_impl(void* dst, const void* src, size_t bytes);

/// Register copy_to_pinned_avx512_nt_impl as the AVX-512 NT copy.  Idempotent; also done by a static initializer.
void ensure_avx512_nt_registered();

}  // namespace archi_own::prefill_stager_b70
