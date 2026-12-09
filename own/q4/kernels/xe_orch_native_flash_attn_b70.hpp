// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/xe_orch_native_flash_attn_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/xe_orch_native_flash_attn_b70.hpp - ArcHitecture Phase 18 Batch 2E: the argument checks and the launch of the short-context
// native FlashAttention step (src/kernels/xe/native_flash_attn.cpp used to hold them).  Pure MIT, header only.
#pragma once

#include "qsa_core_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace own::xe_orch::native_flash_attn {

namespace detail {
struct Span { const void* p; std::size_t n, alignment; };
inline void validate_spans(const Span* spans, int count) {
    for (int i = 0; i < count; ++i) {
        const auto a = reinterpret_cast<std::uintptr_t>(spans[i].p);
        if (!a || a % spans[i].alignment || spans[i].n > UINTPTR_MAX - a)
            throw std::invalid_argument("native FlashAttention requires nonnull aligned bounded spans");
        for (int j = 0; j < i; ++j) {
            const auto b = reinterpret_cast<std::uintptr_t>(spans[j].p);
            if (a < b + spans[j].n && b < a + spans[i].n)
                throw std::invalid_argument("native FlashAttention requires disjoint buffers");
        }
    }
}
}  // namespace detail

/// Q16x256 over KV2x256 at capacity >= 256 and a context of 1..256 on an explicit stream; `step_ints`: the step record's ints.
inline void short_step(sycl::queue& queue, const float* q, const uint16_t* k, const uint16_t* v, const int32_t* step, int64_t capacity,
                       int max_context, int64_t n_head, int64_t n_head_kv, int64_t head_dim, int64_t idx_block, int64_t idx_top_k,
                       int step_ints, float* out, int32_t* status, const uint16_t* mask, bool has_stream) {
    if (!has_stream || n_head != 16 || n_head_kv != 2 || head_dim != 256 || idx_block != 4 || idx_top_k < 256 || capacity < 256 ||
        uint64_t(capacity) > std::numeric_limits<std::size_t>::max() / 1024 || max_context < 1 || max_context > 256)
        throw std::invalid_argument("native FlashAttention supports only Q16x256/KV2x256, capacity>=256 and context1..256 on an explicit stream");
    const std::size_t kv_bytes = std::size_t(capacity) * 1024;
    const detail::Span spans[] = {{q, 16 * 256 * 4, 4}, {k, kv_bytes, 2}, {v, kv_bytes, 2},
                                  {step, std::size_t(step_ints) * 4, 4}, {out, 16 * 256 * 4, 4},
                                  {status, 4, 4}, {mask, 256 * 2, 2}};
    detail::validate_spans(spans, mask ? 7 : 6);
    ::own::qsa_core_b70::native_flash_attn_short_step(queue, q, k, v, step, max_context, out, status, mask);
}

}  // namespace own::xe_orch::native_flash_attn
