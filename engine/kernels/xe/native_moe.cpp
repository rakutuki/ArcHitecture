// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/native_moe.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_native_moe_b70.hpp"
namespace archi::kernels {
namespace om = ::own::xe_orch::native_moe;
namespace { sycl::queue& Q(void* s) { return core::Runtime::get().stream(s); } }
bool native_moe_fuse_hits() { return om::fuse_hits(); }
void native_moe_combine_multi_hits(const float* parts, const float* hits, const int32_t* dst, const int32_t* count, const float* weights,
                                   const float* shared, float* output, int64_t n_embd, int64_t k, int n_tok, void* stream, const float* shared_gate, bool skip_hit_parts) {
    om::combine_multi_hits(Q(stream), parts, hits, dst, count, weights, shared, output, n_embd, k, n_tok, stream, shared_gate, skip_hit_parts);
}
void native_moe_combine_set_enabled(bool value) { om::enabled().store(value, std::memory_order_relaxed); }
bool native_moe_combine_enabled() { return om::enabled().load(std::memory_order_relaxed); }
void native_moe_combine(const float* parts, const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k, void* stream) {
    om::combine(Q(stream), parts, weights, shared, output, n_embd, k, stream);
}
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k, int n_tok,
                              void* stream, const float* shared_gate) { om::combine_multi(Q(stream), parts, weights, shared, output, n_embd, k, n_tok, stream, shared_gate); }
}
