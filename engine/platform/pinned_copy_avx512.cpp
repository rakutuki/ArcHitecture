// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine/platform/pinned_copy_avx512.cpp - ArcHitecture-H: AVX-512 NT copy TU (compiled with -mavx512f only).
// Only ISA-neutral declarations are pulled in (no inline function that differs by __AVX512F__), so no ODR hazard.
#include "pinned_copy_avx512.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "memory/pinned_copy_hook.hpp"

namespace archi_own::prefill_stager_b70 {

void copy_to_pinned_avx512_nt_impl(void* dst, const void* src, size_t bytes) {
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    size_t i = 0;
    for (; i + 256 <= bytes; i += 256) {
        const __m512i a = _mm512_loadu_si512(static_cast<const void*>(s + i));
        const __m512i b = _mm512_loadu_si512(static_cast<const void*>(s + i + 64));
        const __m512i c = _mm512_loadu_si512(static_cast<const void*>(s + i + 128));
        const __m512i e = _mm512_loadu_si512(static_cast<const void*>(s + i + 192));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i), a);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i + 64), b);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i + 128), c);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i + 192), e);
    }
    for (; i + 64 <= bytes; i += 64)
        _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i), _mm512_loadu_si512(static_cast<const void*>(s + i)));
    if (i < bytes) std::memcpy(d + i, s + i, bytes - i);
    _mm_sfence();
}

void ensure_avx512_nt_registered() { register_avx512_nt_copy(&copy_to_pinned_avx512_nt_impl); }

namespace {
[[maybe_unused]] const bool g_registered = (ensure_avx512_nt_registered(), true);
}

}  // namespace archi_own::prefill_stager_b70
