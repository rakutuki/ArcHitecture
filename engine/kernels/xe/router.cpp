// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/router_top10.hpp"
#include "archi/kernels/native_router.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_router_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
#include <atomic>
namespace archi::kernels {
namespace {
namespace xo = ::own::xe_orch::router;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
std::atomic<bool> native_enabled{false};
}
void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream) {
    xo::router_top10<RT>(stream, logits, n_tokens, n_expert, k, ids, weights);
}
int router_own_mode() { return xo::router_own_mode(); }
void router_own_override(int mode) { xo::router_own_override(mode); }
void native_router_set_enabled(bool value) { native_enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return native_enabled.load(std::memory_order_relaxed); }
void native_router_top10_publish(const float* logits, int32_t* ids, float* weights, int n_tok, const float* x, int64_t n_x, float* x_out,
                                 int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream) {
    xo::top10_publish(RT::q(stream), stream != nullptr, logits, ids, weights, n_tok, x, n_x, x_out, ids_out, weights_out, d_seq);
}
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) { xo::top10(RT::q(stream), stream != nullptr, logits, ids, weights); }
void route_prior_top10(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights, int n_tok, void* stream) {
    xo::route_prior<RT>(stream, logits, res_layer, lambda, ids, weights, n_tok);
}
void native_router_top10_prior_publish(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights, int n_tok,
                                       const float* x, int64_t n_x, float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream) {
    xo::prior_publish(RT::q(stream), stream != nullptr, logits, res_layer, lambda, ids, weights, n_tok, x, n_x, x_out, ids_out, weights_out, d_seq);
}
void native_router_top10_prior_publish2(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights, int n_tok,
                                        const float* x, int64_t n_x, float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq,
                                        uint32_t* d_ctr, void* stream) {
    xo::prior_publish2(RT::q(stream), stream != nullptr, logits, res_layer, lambda, ids, weights, n_tok, x, n_x, x_out, ids_out, weights_out, d_seq, d_ctr);
}
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin, int rank_lo,
                           int rank_hi, unsigned long long* stats, void* stream) {
    xo::route_resident(RT::q(stream), stream != nullptr, logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    xo::top10_multi(RT::q(stream), stream != nullptr, logits, ids, weights, n_tok);
}
}
