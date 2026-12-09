// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_native_moe_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_native_moe_b70.hpp - ArcHitecture Phase 18 Batch 2B: the host-side orchestration of the MoE weighted
// combination (what the native_moe shim held: the argument checks and the launches).  The arithmetic is that of ggml-cuda's
// moe-weighted-reduction.cu at pinned llama.cpp 3cf03257 (MIT, Copyright (c) 2023-2026 The ggml authors): parts[0] * w[0], then each
// further expert's product added in order, then the shared output - in own/kernels/decode_ops_b70.hpp.  Pure MIT, header only.
// Includes exactly the kernel header native_moe.cpp included for its launches (decode_ops_b70.hpp).
#pragma once

#include <sycl/sycl.hpp>
#include "../../runtime/env_b70.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "decode_ops_b70.hpp"

namespace own::xe_orch::native_moe {

inline std::atomic<bool>& enabled() {
    static std::atomic<bool> value{false};
    return value;
}

inline bool valid_span(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % alignof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
inline bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}

/// ARCHI_FUSE_HITS (default on): the combine reads the hit table.
inline bool fuse_hits() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_FUSE_HITS");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

inline void launch(sycl::queue& q, void* stream, const float* parts, const float* weights, const float* shared, float* output,
                   int64_t n_embd, int k, int n_tok, const float* shared_gate = nullptr) {
    if (!stream) throw ::own::xe_shim::DeviceError("native MoE combine requires an explicit stream");
    ::own::decode_ops_b70::moe_combine_multi_b70(q, parts, weights, shared, output, n_embd, k, n_tok, shared_gate);
}

/// The combine with the hit table as a work-group mask.
inline void combine_multi_hits(sycl::queue& q, const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                               const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k, int n_tok,
                               void* stream, const float* shared_gate, bool skip_hit_parts) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || (shared_gate && !shared) || !hits || !dst || !count)
        throw std::invalid_argument("native MoE combine (hits) requires a stream, width, 1..15 experts, tokens, hits");
    ::own::decode_ops_b70::moe_combine_multi_hits_b70(q, parts, hits, dst, count, weights, shared, output, n_embd, k, n_tok,
                                                      shared_gate, skip_hit_parts);
}

inline void combine(sycl::queue& q, const float* parts, const float* weights, const float* shared, float* output, int64_t n_embd,
                    int64_t k, void* stream) {
    if (!stream || n_embd <= 0 || n_embd > std::numeric_limits<int>::max() || k < 1 || k > 15)
        throw std::invalid_argument("native MoE combine requires a stream, positive width and 1..15 experts");
    const size_t row_bytes = size_t(n_embd) * sizeof(float);
    const size_t part_bytes = row_bytes * size_t(k), weight_bytes = size_t(k) * sizeof(float);
    if (!valid_span(parts, part_bytes) || !valid_span(weights, weight_bytes) || !valid_span(output, row_bytes)
            || (shared && !valid_span(shared, row_bytes))
            || overlap(output, row_bytes, parts, part_bytes)
            || overlap(output, row_bytes, weights, weight_bytes)
            || (shared && overlap(output, row_bytes, shared, row_bytes)))
        throw std::invalid_argument("native MoE combine requires aligned spans and disjoint output");
    launch(q, stream, parts, weights, shared, output, n_embd, int(k), 1);
}

inline void combine_multi(sycl::queue& q, const float* parts, const float* weights, const float* shared, float* output, int64_t n_embd,
                          int64_t k, int n_tok, void* stream, const float* shared_gate) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || (shared_gate && !shared))
        throw std::invalid_argument("native MoE combine (multi) requires a stream, width, 1..15 experts, tokens");
    launch(q, stream, parts, weights, shared, output, n_embd, int(k), n_tok, shared_gate);
}

}  // namespace own::xe_orch::native_moe
