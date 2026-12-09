// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_router_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
// own/q4/kernels/xe_orch_router_b70.hpp - ArcHitecture Phase 18 Batch 2C: the orchestration of src/kernels/xe/router.cpp (argument checks, the
// ARCHI_ROUTER_OWN mode, the 16 / 32-lane choice, launch) in pure MIT.  Includes only what that translation unit always had, so
// the SPIR-V of the TU does not change.  The functions take the queue the shim looked up and whether the caller gave a stream.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include "router_ext_b70.hpp"
#include "router_prior_top10.hpp"
#include "router_top10.hpp"
#include "../../kernels/xe_device_helpers_b70.hpp"
#include "../../kernels/xe_scratch_calc_b70.hpp"
#include "../../kernels/xe_shim_helpers_b70.hpp"

namespace own::xe_orch::router {

namespace router_detail {
constexpr int kRtMaxThreads = 512;
constexpr int kWarp = 32;
inline int& mode_override() {
    static int v = -1;   // the test hook (router_own_override), -1 = the env
    return v;
}
inline bool valid(const void* p, std::size_t bytes) { return ::own::xe_scratch_calc::router_ptr_valid(p, bytes); }
inline bool overlap(const void* a, std::size_t an, const void* b, std::size_t bn) {
    return ::own::xe_scratch_calc::router_overlap(a, an, b, bn);
}
}  // namespace router_detail

/// ARCHI_ROUTER_OWN=N (unset or empty = 1; 0 = the engine's).  N's last digit picks the router GEMV's layout (own/kernels/router_gemv_bf16.hpp),
/// its tens digit the top-10's sub-group (0: 32 lanes; 1: 16 lanes, the same bits), a hundreds digit of 1 keeps the engine's route-prior.
inline int router_own_mode() {
    const int o = router_detail::mode_override();
    return o >= 0 ? o : ::own::xe_scratch_calc::router_own_mode_env();
}
inline void router_own_override(int mode) { router_detail::mode_override() = mode; }
inline bool sub_group_16() { return (router_own_mode() / 10) % 10 == 1; }

/// The reference-faithful router, one work-group per token; nullopt when there is nothing to do.  The caller waits on the
/// event when it was called without a stream.
inline std::optional<sycl::event> router_top10(sycl::queue& q, const float* logits, int n_tokens, int n_expert, int k, int* ids,
                                               float* weights) {
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return std::nullopt;
    if (k > 64) throw xe_shim::DeviceError("router_top10: k " + std::to_string(k) + " exceeds the kernel's 64");
    if (n_expert > router_detail::kRtMaxThreads * 64)
        throw xe_shim::DeviceError("router_top10: n_expert " + std::to_string(n_expert) + " is past the kernel's " +
                                   std::to_string(router_detail::kRtMaxThreads * 64));
    return ::own::router_ext_b70::router_top10_generic_b70(q, ::own::xe_dev::has_fp64(q), logits, n_tokens, n_expert, k, ids, weights);
}

inline void top10_publish(sycl::queue& q, bool has_stream, const float* logits, std::int32_t* ids, float* weights, int n_tok,
                          const float* x, std::int64_t n_x, float* x_out, std::int32_t* ids_out, float* weights_out,
                          std::uint32_t* d_seq) {
    using namespace router_detail;
    if (!has_stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 256 * 4) || !valid(ids, (size_t) n_tok * 8 * 4) ||
        !valid(weights, (size_t) n_tok * 8 * 4))
        throw std::invalid_argument("native router (publish) requires a stream and aligned [n,256]/[n,8] buffers");
    const int wg = ::own::xe_dev::work_group_upto_1024(q);
    if (n_tok * kWarp > wg) throw std::invalid_argument("native router (publish): more tokens than the work-group's sub-groups");
    archi_own::RouterPublishArgs a;
    a.logits = logits; a.ids = ids; a.weights = weights; a.n_tok = n_tok; a.x = x; a.n_x = n_x; a.x_out = x_out;
    a.ids_out = ids_out; a.weights_out = weights_out; a.seq = d_seq;
    if (sub_group_16()) archi_own::router_top10_publish<16>(q, a, wg);
    else archi_own::router_top10_publish<32>(q, a, wg);
}

inline void top10(sycl::queue& q, bool has_stream, const float* logits, std::int32_t* ids, float* weights) {
    using namespace router_detail;
    if (!has_stream || !valid(logits, 256 * 4) || !valid(ids, 8 * 4) || !valid(weights, 8 * 4) || overlap(logits, 256 * 4, ids, 8 * 4) ||
        overlap(logits, 256 * 4, weights, 8 * 4) || overlap(ids, 8 * 4, weights, 8 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    if (sub_group_16()) archi_own::router_top10<16>(q, logits, ids, weights, 1);
    else archi_own::router_top10<32>(q, logits, ids, weights, 1);
}

inline void top10_multi(sycl::queue& q, bool has_stream, const float* logits, std::int32_t* ids, float* weights, int n_tok) {
    using namespace router_detail;
    if (!has_stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 256 * 4) || !valid(ids, (size_t) n_tok * 8 * 4) ||
        !valid(weights, (size_t) n_tok * 8 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,256]/[n,8] buffers");
    if (sub_group_16()) archi_own::router_top10<16>(q, logits, ids, weights, n_tok);
    else archi_own::router_top10<32>(q, logits, ids, weights, n_tok);
}

/// ARCHI_ROUTE_PRIOR=lambda: cache-conditioned routing (an expert already in VRAM gets a `lambda` bonus on its logit for the selection).
inline void route_prior(sycl::queue& q, bool has_stream, const float* logits, const std::int32_t* res_layer, float lambda,
                        std::int32_t* ids, float* weights, int n_tok) {
    if (!has_stream || res_layer == nullptr) throw std::invalid_argument("route-prior requires a stream and the residency row");
    if (sub_group_16()) archi_own::router_prior_top10<16>(q, logits, res_layer, lambda, ids, weights, n_tok);
    else archi_own::router_prior_top10<32>(q, logits, res_layer, lambda, ids, weights, n_tok);
}

/// ARCHI_ROUTE_FUSE=1: route_prior and the doorbell in one launch.
inline void prior_publish(sycl::queue& q, bool has_stream, const float* logits, const std::int32_t* res_layer, float lambda,
                          std::int32_t* ids, float* weights, int n_tok, const float* x, std::int64_t n_x, float* x_out,
                          std::int32_t* ids_out, float* weights_out, std::uint32_t* d_seq) {
    if (!has_stream || n_tok < 1 || res_layer == nullptr)
        throw std::invalid_argument("route-prior (publish) requires a stream, tokens and the residency row");
    const int wg = ::own::xe_dev::work_group_upto_1024(q);
    if (n_tok * router_detail::kWarp > wg) throw std::invalid_argument("route-prior (publish): more tokens than the work-group's sub-groups");
    archi_own::RouterPriorPublishArgs a;
    a.logits = logits; a.resident = res_layer; a.lambda = lambda; a.ids = ids; a.weights = weights; a.n_tok = n_tok;
    a.x = x; a.n_x = n_x; a.x_out = x_out; a.ids_out = ids_out; a.weights_out = weights_out; a.seq = d_seq;
    if (sub_group_16()) archi_own::router_prior_top10_publish<16>(q, a, wg);
    else archi_own::router_prior_top10_publish<32>(q, a, wg);
}

/// ARCHI_ROUTE_FUSE=2: one launch, one work-group a token, the last one to finish bumps the host's seq.
inline void prior_publish2(sycl::queue& q, bool has_stream, const float* logits, const std::int32_t* res_layer, float lambda,
                           std::int32_t* ids, float* weights, int n_tok, const float* x, std::int64_t n_x, float* x_out,
                           std::int32_t* ids_out, float* weights_out, std::uint32_t* d_seq, std::uint32_t* d_ctr) {
    if (!has_stream || n_tok < 1 || res_layer == nullptr || d_ctr == nullptr)
        throw std::invalid_argument("route-prior (publish2) requires a stream, tokens, the residency row and the counter");
    if (n_x % n_tok != 0) throw std::invalid_argument("route-prior (publish2): x is not n_tok equal rows");
    archi_own::RouterPriorPublishArgs a;
    a.logits = logits; a.resident = res_layer; a.lambda = lambda; a.ids = ids; a.weights = weights; a.n_tok = n_tok;
    a.x = x; a.n_x = n_x; a.x_out = x_out; a.ids_out = ids_out; a.weights_out = weights_out; a.seq = d_seq; a.ctr = d_ctr;
    if (sub_group_16()) archi_own::router_prior_top10_publish2<16>(q, a);
    else archi_own::router_prior_top10_publish2<32>(q, a);
}

/// ARCHI_ROUTE_RESIDENT (experimental, opt-in): residency-biased routing for 256 x 8; stats = 4 x uint64 on the device.
inline void route_resident(sycl::queue& q, bool has_stream, const float* logits, std::int32_t* ids, float* weights,
                           const std::int32_t* res_layer, int n_tok, float margin, int rank_lo, int rank_hi,
                           unsigned long long* stats) {
    if (!has_stream || n_tok < 1 || res_layer == nullptr)
        throw std::invalid_argument("route-resident requires a stream, tokens and the residency row");
    ::own::router_ext_b70::route_resident_b70(q, logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
}

// Phase 20 (Track 2 round 2): stream-aware forms.  `RT`: the shim's tail::Rt<runtime>.
/// router_top10 that waits on its event unless a stream was given.
template <class RT>
inline void router_top10(void* stream, const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights) {
    RT::sync(stream, router_top10(RT::q(stream), logits, n_tokens, n_expert, k, ids, weights), "router_top10");
}
/// route_prior with nothing to do for n_tok <= 0.
template <class RT>
inline void route_prior(void* stream, const float* logits, const std::int32_t* res_layer, float lambda, std::int32_t* ids, float* weights,
                        int n_tok) {
    if (n_tok <= 0) return;
    route_prior(RT::q(stream), stream != nullptr, logits, res_layer, lambda, ids, weights, n_tok);
}

}  // namespace own::xe_orch::router
