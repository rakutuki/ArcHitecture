// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_verify_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_verify_b70.hpp - ArcHitecture Phase 18 Batch 2A: the production logic of src/kernels/xe/verify_kernels.cpp
// (argument checks, env switches, scratch, per-device caches and the dispatch to the own/ kernels), free of any engine header.
// The engine's shim passes the resolved queue, "was no stream given" (is_sync) and a wait functor `wait(event, what)`.
// Errors are own::xe_shim::DeviceError (the shim maps them to core::DeviceError) or std::invalid_argument.
// Pure MIT, header only (SYCL 2020).  Every own/ kernel is launched with the template arguments and in the order it had.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// sycl_ext_oneapi_clock is newer than some DPC++ releases: without it there is no stamp
#if __has_include(<sycl/ext/oneapi/experimental/clock.hpp>)
#include <sycl/ext/oneapi/experimental/clock.hpp>
#endif

#include "../../kernels/decode_gdn_b70.hpp"
#include "decode_ops_b70.hpp"
#include "head_embed_ple_b70.hpp"
#include "../../kernels/m52_m53_flags_b70.hpp"
#include "../../kernels/verify_ops_b70.hpp"
#include "../../kernels/xe_device_helpers_b70.hpp"
#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "../../kernels/xe_verify_host_b70.hpp"
#include "../runtime/b70_startup_policy.hpp"

namespace own::xe_orch::verify {

namespace sh = ::own::xe_shim;

constexpr int kVerifyMaxT = 8;   // the verify window's longest (the engine's kVerifyMaxT)
constexpr int kGdnS = 128;       // GDN state size

[[noreturn]] inline void fail(const std::string& what) { throw sh::DeviceError(what); }

template <class WaitFn>
inline void done(bool is_sync, const sycl::event& e, const char* what, WaitFn&& wait) {
    if (is_sync) wait(e, what);
}

// ---- GDN -------------------------------------------------------------------------------------------------------------
template <class WaitFn>
inline void gdn_conv_l2_multi(sycl::queue& q, bool is_sync, WaitFn&& wait, const float* history, const float* qkv,
                              const float* conv_w, float* h, int channels, int qk_heads, float eps, int n_tok, int t_begin,
                              bool commit) {
    if (!history || !qkv || !conv_w || !h || channels % kGdnS != 0 || n_tok < 1 || n_tok > kVerifyMaxT ||
        (commit && (n_tok != 1 || t_begin != 0)))
        fail("gdn_conv_l2_multi: invalid arguments");
    done(is_sync, own::decode_gdn_b70::gdn_conv_l2_multi_b70(q, history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, t_begin, commit),
         "gdn_conv_l2_multi (own)", wait);
}

// the layered commit with one layer: the same integer copy of the last three of [hist(3) | x_0..x_{n-1}]
template <class WaitFn>
inline void gdn_conv_commit(sycl::queue& q, bool is_sync, WaitFn&& wait, float* history, const float* qkv, int channels,
                            const int32_t* n_keep) {
    done(is_sync, own::decode_gdn_b70::gdn_conv_commit_layers_b70(q, history, 0, qkv, 0, channels, 1, n_keep),
         "gdn_conv_commit (own)", wait);
}

// gdn_conv_commit for `n_layers` layers in one launch
template <class WaitFn>
inline void gdn_conv_commit_layers(sycl::queue& q, bool is_sync, WaitFn&& wait, float* hist0, int64_t hist_stride,
                                   const float* qkv0, int64_t qkv_stride, int channels, int n_layers, const int32_t* n_keep) {
    done(is_sync, own::decode_gdn_b70::gdn_conv_commit_layers_b70(q, hist0, hist_stride, qkv0, qkv_stride, channels, n_layers, n_keep),
         "gdn_conv_commit_layers (own)", wait);
}

template <class WaitFn>
inline void gdn_ab_multi(sycl::queue& q, bool is_sync, WaitFn&& wait, const float* x, const uint16_t* w_alpha,
                         const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                         int h_v, int n_tok) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) fail("gdn_ab_multi: invalid arguments");
    done(is_sync, own::decode_gdn_b70::gdn_ab_multi_b70(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok),
         "gdn_ab_multi (own)", wait);
}

// ARCHI_DBG_GDN=1: the window count a commit-only launch reads from device memory is checked first by a one-work-item
// kernel (a count past the window's rows becomes 0, the commit skipped) and left in host memory: the next call reports it.
struct GdnDbg { int32_t* keep; int32_t* bad; };
inline const int32_t* gdn_dbg_keep(sycl::queue& q, const int32_t* n_keep, int n_max) {
    static const bool dbg = ::own::xe_verify_host::gdn_dbg_env();
    if (!dbg) return n_keep;
    static sh::DeviceCache<GdnDbg> per_device;
    const GdnDbg d = per_device.get(q.get_device(), [&q] {
        GdnDbg r{sycl::malloc_device<int32_t>(1, q.get_device(), q.get_context()),
                 sycl::malloc_host<int32_t>(2, q.get_context())};
        if (!r.keep || !r.bad) throw sh::DeviceError("gdn_step_norm_multi: allocation failed");
        r.bad[0] = r.bad[1] = 0;
        return r;
    });
    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::system> seen(d.bad[0]);
    if (const int32_t n = seen.exchange(0); n != 0)
        std::fprintf(stderr, "architec DBG: gdn_step commit: n_keep %d is past the window's %d rows: commit skipped (#937)\n",
                     n, d.bad[1]);
    int32_t *keep = d.keep, *bad = d.bad;
    own::verify_ops_b70::gdn_dbg_keep_b70(q, n_keep, n_max, keep, bad);
    return keep;
}

template <class WaitFn>
inline void gdn_step_norm_multi(sycl::queue& q, bool is_sync, WaitFn&& wait, bool silu_gate, float* state, const float* hbuf,
                                int C, const float* gate, const float* beta, const float* z, const float* gamma, float eps,
                                float* y, int h_k, int h_v, int n_tok, const int32_t* n_keep, int t_out_begin, void* y_q8_1) {
    if (!state || !hbuf || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 || n_tok > kVerifyMaxT)
        fail("gdn_step_norm_multi: invalid arguments");
    if (y_q8_1 != nullptr && (kGdnS * h_v) % 32 != 0) fail("gdn_step_norm_multi: q8_1 blocks need 32 | value_dim");
    if (n_keep != nullptr && t_out_begin >= n_tok) n_keep = gdn_dbg_keep(q, n_keep, n_tok);
    if (n_keep != nullptr && t_out_begin >= n_tok) {   // the commit: no outputs
        done(is_sync, own::decode_gdn_b70::gdn_state_commit_b70(q, state, hbuf, C, gate, beta, h_k, h_v, n_keep),
             "gdn_step_norm_multi (own commit)", wait);
        return;
    }
    done(is_sync, own::decode_gdn_b70::gdn_step_norm_multi_b70(q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok,
                                                               n_keep, t_out_begin, static_cast<uint8_t*>(y_q8_1), silu_gate),
         "gdn_step_norm_multi (own)", wait);
}

template <class WaitFn>
inline bool gdn_commit_layers(sycl::queue& q, bool is_sync, WaitFn&& wait, float* state, int64_t state_stride, int64_t conv_off,
                              const float* qkv, int64_t qkv_stride, const float* h, int64_t h_stride, const float* gate,
                              const float* beta, int64_t gb_stride, int conv_channels, int h_k, int h_v, int n_max,
                              int n_layers, const int32_t* n_keep) {
    // only the per-layer commit's state-only kernel is batched: its other choices keep the loop
    static const bool per_layer = ::own::xe_verify_host::gdn_commit_per_layer_env();
    if (per_layer || n_layers <= 0 || n_max < 1 || n_max > kVerifyMaxT || n_keep == nullptr || h_v <= 0 || h_k <= 0 ||
        h_v % h_k != 0)
        return false;
    gdn_conv_commit_layers(q, is_sync, wait, state + conv_off, state_stride, qkv, qkv_stride, conv_channels, n_layers, n_keep);
    done(is_sync, own::decode_gdn_b70::gdn_state_commit_b70(q, state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_layers,
                                                            state_stride, h_stride, gb_stride),
         "gdn_commit_layers (own)", wait);
    return true;
}

// ---- graph branches, doorbell, flag waits ---------------------------------------------------------------------------
inline bool graph_branch_pays(sycl::queue& q, sycl::queue& side0, sycl::queue& side1) {
    namespace sx = sycl::ext::oneapi::experimental;
    sycl::queue* side[2] = {&side0, &side1};
    float* buf = sycl::malloc_device<float>((size_t) 3 * 16 * 256, q);
    if (buf == nullptr) return false;
    // a kernel of a small projection's size (16 work-groups, a few microseconds)
    auto small = [](sycl::queue& on, float* p) { own::verify_ops_b70::graph_small_b70(on, p); };
    std::vector<sx::command_graph<sx::graph_state::executable>> exec;
    for (int branched = 0; branched < 2; ++branched) {
        sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
        graph.begin_recording(q);
        if (branched) {
            graph.begin_recording(*side[0]);
            graph.begin_recording(*side[1]);
        }
        for (int r = 0; r < 16; ++r) {
            // the rest of a layer's launches, in a row in both graphs (a graph with branches may run all its nodes differently)
            for (int i = 0; i < 8; ++i) small(q, buf);
            if (branched) {
                for (int i = 0; i < 2; ++i) {
                    const sycl::event e = q.ext_oneapi_submit_barrier();
                    side[i]->ext_oneapi_submit_barrier({e});
                    small(*side[i], buf + (size_t) (1 + i) * 16 * 256);
                }
                small(q, buf);
                for (int i = 0; i < 2; ++i) {
                    const sycl::event e = side[i]->ext_oneapi_submit_barrier();
                    q.ext_oneapi_submit_barrier({e});
                }
            } else {
                for (int i = 0; i < 3; ++i) small(q, buf + (size_t) i * 16 * 256);
            }
        }
        if (branched) {
            graph.end_recording(*side[0]);
            graph.end_recording(*side[1]);
        }
        graph.end_recording(q);
        exec.push_back(graph.finalize());
    }
    double t_min[2] = {};
    for (int round = 0; round < 6; ++round)
        for (int v = 0; v < 2; ++v) {
            const auto t0 = std::chrono::steady_clock::now();
            q.ext_oneapi_graph(exec[v]);
            q.wait();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (round > 0 && (t_min[v] == 0.0 || us < t_min[v])) t_min[v] = us;
        }
    sycl::free(buf, q);
    std::fprintf(stderr, "architec: graph side branches: %.1f us in a row, %.1f us branched: %s\n", t_min[0], t_min[1],
                 t_min[1] <= 0.95 * t_min[0] ? "used" : "not used");
    return t_min[1] <= 0.95 * t_min[0];
}

inline void wait_flag_ge(sycl::queue& q, const uint32_t* flag, uint32_t value) {
    own::verify_ops_b70::wait_flag_ge_b70(q, flag, value);
}

inline bool doorbell_visible(sycl::queue& q) {
    auto* m = sycl::malloc_host<uint32_t>(4, q);
    if (m == nullptr) return false;
    volatile uint32_t* hm = m;
    hm[0] = 0;
    hm[1] = 0;
    hm[2] = 0;
    uint32_t* ring = m;
    uint32_t* flag = m + 1;
    uint32_t* seen = m + 2;
    // at most 2^21 reads (well under a second on the UHD 770, a few microseconds where the flag arrives)
    own::verify_ops_b70::doorbell_probe_b70(q, ring, flag, seen);
    const auto t0 = std::chrono::steady_clock::now();
    bool rang = false;
    while (!(rang = hm[0] == 1u) && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) {}
    std::atomic_thread_fence(std::memory_order_seq_cst);
    hm[1] = 1u;
    q.wait();
    const bool ok = rang && hm[2] == 1u;
    sycl::free(m, q);
    return ok;
}

template <class WaitFn>
inline void resident_plan(sycl::queue& q, bool is_sync, WaitFn&& wait, const int32_t* ids, int n, int k, const int32_t* res,
                          int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                          int32_t* pl, long long capx, uint32_t* skip, uint32_t ring) {
    // One work-item per entry (at most kVerifyMaxT * 10 of them).  The plan is the host loop's exactly: groups in order of
    // first occurrence, entries in a group in index order.
    constexpr int WG = 128;
    if (n > WG) throw std::invalid_argument("resident_plan: more entries than a work-group");
    done(is_sync, own::decode_ops_b70::resident_plan_b70(q, ids, n, k, res, n_expert, cache_base, slot_off, blob, pl, capx, skip, ring),
         "resident_plan (own)", wait);
}

inline void wait_flag_ge_or(sycl::queue& q, const uint32_t* flag, uint32_t value, const uint32_t* skip) {
    own::verify_ops_b70::wait_flag_ge_or_b70(q, flag, value, skip);
}

inline void copy_i32_from_mapped_unless(sycl::queue& q, int32_t* dst, const int32_t* src, long long n, const uint32_t* skip,
                                        uint32_t value) {
    if (n <= 0) return;
    const int ni = (int) n;
    own::verify_ops_b70::copy_i32_from_mapped_unless_b70(q, dst, src, ni, skip, value);
}

inline void wait_and_copy_i32_from_mapped(sycl::queue& q, const uint32_t* flag, uint32_t value, int32_t* dst,
                                          const int32_t* src, int64_t n) {
    own::decode_ops_b70::wait_and_copy_i32_from_mapped_b70(q, flag, value, dst, src, n);
}

inline void wait_and_copy_i32_from_mapped_unless(sycl::queue& q, const uint32_t* flag, uint32_t value, const uint32_t* skip,
                                                 int32_t* dst, const int32_t* src, int64_t n) {
    own::decode_ops_b70::wait_and_copy_i32_from_mapped_unless_b70(q, flag, value, skip, dst, src, n);
}

inline void wait_and_copy_rows_from_mapped(sycl::queue& q, const uint32_t* flag, uint32_t value, float* dst, const float* src,
                                           int64_t rows, int64_t width, const int32_t* hit_rows, const int32_t* count,
                                           bool skip_hit_zero) {
    own::decode_ops_b70::wait_and_copy_rows_from_mapped_b70(q, flag, value, dst, src, rows, width, hit_rows, count, skip_hit_zero);
}

inline void copy_or_zero_from_mapped(sycl::queue& q, float* dst, const float* src, long long n, const uint32_t* skip,
                                     uint32_t value) {
    if (n <= 0) return;
    // own/ whenever the shape is its own (the callers' always are); the 16-byte reads below stay for any other
    if (n % 4 == 0 && reinterpret_cast<uintptr_t>(dst) % 16 == 0 && reinterpret_cast<uintptr_t>(src) % 16 == 0) {
        own::decode_ops_b70::copy_or_zero_from_mapped_b70(q, dst, src, n, skip, value);
        return;
    }
    // 16-byte reads, and `skip` read once a group
    own::verify_ops_b70::copy_or_zero_f32x4_b70(q, dst, src, n, skip, value);
}

template <class WaitFn>
inline void embedding_gather_dev(sycl::queue& q, bool is_sync, WaitFn&& wait, const uint8_t* codes, const float* scales,
                                 const float* offsets, const int32_t* tokens, int n_tok, int64_t n, int code_bits,
                                 int code_bias, int group_elems, uint64_t row_codes, uint64_t row_groups, float* out) {
    done(is_sync, own::verify_ops_b70::embedding_gather_dev_b70(q, codes, scales, offsets, tokens, n_tok, n, code_bits, code_bias,
                                                                group_elems, row_codes, row_groups, out),
         "embedding_gather_dev", wait);
}

template <class WaitFn>
inline void broadcast_streams(sycl::queue& q, bool is_sync, WaitFn&& wait, const float* x, float* R, int64_t n_embd, int hc,
                              int n_tok) {
    done(is_sync, own::head_embed_ple_b70::broadcast_streams_b70(q, x, R, n_embd, hc, n_tok), "broadcast_streams", wait);
}

template <class WaitFn>
inline void copy_indexed(sycl::queue& q, bool is_sync, WaitFn&& wait, float* dst, const float* src, int64_t stride,
                         const int32_t* index, int64_t n) {
    done(is_sync, own::head_embed_ple_b70::copy_indexed_b70(q, dst, src, stride, index, n), "copy_indexed", wait);
}

// ---- fetch_blobs -----------------------------------------------------------------------------------------------------
// fetch_blobs' work-groups (of 256): the loads wait on the link, not the GPU, so a few work-groups keep enough in flight.
// fetch_blobs_tune measures the device once; until then two a compute unit.  ARCHI_FETCH_GROUPS=N fixes the count.
inline sh::DeviceCache<int>& fetch_groups() {
    static sh::DeviceCache<int> groups;
    return groups;
}
inline int fetch_groups_fixed() {
    static const int fixed = ::own::xe_verify_host::fetch_groups_fixed_env();
    return fixed;
}
inline int fetch_groups_default(sycl::queue& q) {
    return ::own::xe_verify_host::fetch_groups_default(q.get_device().get_info<sycl::info::device::max_compute_units>());
}
inline sycl::event fetch_blobs_on(sycl::queue& q, const unsigned long long* src, const int32_t* n, uint8_t* dst, long long per,
                                  size_t groups) {
    return own::verify_ops_b70::fetch_blobs_b70(q, src, n, dst, per, groups);
}

inline void fetch_blobs_tune(sycl::queue& q) {
    fetch_groups().get(q.get_device(), [&] {
        if (const int fixed = fetch_groups_fixed(); fixed > 0) return fixed;
        // ArcHitecture M7-1 (B2): the Arc Pro B70 has picked 18 work-groups at every logged start (53.6 GB/s; 512: 53.5)
        if (const auto wg = archi_own::b70_startup::fetch_blobs_wg_policy(
                q.get_device().get_info<sycl::info::device::name>(), false)) {
            std::fprintf(stderr, "architec: b70_startup_policy: the PCIe share's fetch runs %d work-groups [bench skipped]\n", *wg);
            return *wg;
        }
        // two blobs of 2 MiB from host memory, as a layer's PCIe share; each count 8 launches in a row, the best of
        // 4 rounds after a warm-up; the smallest count within 2% of the fastest is kept
        constexpr long long blob = 2ll << 20, per = blob / 16;
        constexpr int nb = 2;
        const int most = fetch_groups_default(q);
        auto* host = static_cast<uint8_t*>(sycl::malloc_host((size_t) nb * blob, q.get_context()));
        auto* dst = sycl::malloc_device<uint8_t>((size_t) nb * blob, q);
        auto* src = sycl::malloc_device<unsigned long long>(nb, q);
        auto* n = sycl::malloc_device<int32_t>(1, q);
        if (host == nullptr || dst == nullptr || src == nullptr || n == nullptr) {
            sycl::free(host, q); sycl::free(dst, q); sycl::free(src, q); sycl::free(n, q);
            return most;
        }
        std::memset(host, 1, (size_t) nb * blob);
        unsigned long long tab[nb];
        for (int k = 0; k < nb; ++k) tab[k] = (unsigned long long) (host + (size_t) k * blob);
        q.memcpy(src, tab, sizeof tab);
        q.memcpy(n, &nb, sizeof nb).wait();
        std::vector<int> counts;
        for (int g = 4; g < most; g = g < 8 ? g + 2 : g + g / 2) counts.push_back(g);
        counts.push_back(most);
        std::vector<double> t_min(counts.size(), 0.0);
        for (int round = 0; round < 5; ++round)
            for (size_t c = 0; c < counts.size(); ++c) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 8; ++i) fetch_blobs_on(q, src, n, dst, per, (size_t) counts[c]);
                q.wait();
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (round > 0 && (t_min[c] == 0.0 || us < t_min[c])) t_min[c] = us;
            }
        sycl::free(host, q); sycl::free(dst, q); sycl::free(src, q); sycl::free(n, q);
        const double best = *std::min_element(t_min.begin(), t_min.end());
        size_t pick = counts.size() - 1;
        for (size_t c = 0; c < counts.size(); ++c)
            if (t_min[c] <= best * 1.02) { pick = c; break; }
        std::fprintf(stderr, "architec: the PCIe share's fetch runs %d work-groups (%.1f GB/s; %d: %.1f GB/s)\n", counts[pick],
                     (double) nb * blob * 8 / t_min[pick] / 1e3, most, (double) nb * blob * 8 / t_min.back() / 1e3);
        return counts[pick];
    });
}

template <class WaitFn>
inline void fetch_blobs(sycl::queue& q, bool is_sync, WaitFn&& wait, const unsigned long long* src, const int32_t* n,
                        uint8_t* dst, int64_t blob_bytes, int cap) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) fail("fetch_blobs: blob size must be a multiple of 16");
    const int fixed = fetch_groups_fixed();
    const int groups = fixed > 0 ? fixed : fetch_groups().get(q.get_device(), [&] { return fetch_groups_default(q); });
    done(is_sync, fetch_blobs_on(q, src, n, dst, (long long) (blob_bytes / 16), (size_t) groups), "fetch_blobs", wait);
}

template <class WaitFn>
inline void rebase_ptrs(sycl::queue& q, bool is_sync, WaitFn&& wait, unsigned long long* ptr, const int32_t* n, uint8_t* base,
                        int64_t blob_bytes) {
    const unsigned long long b = (unsigned long long) base;
    const long long bytes = (long long) blob_bytes;
    done(is_sync, own::verify_ops_b70::rebase_ptrs_b70(q, ptr, n, b, bytes), "rebase_ptrs", wait);
}

template <class WaitFn>
inline void add_streams_broadcast(sycl::queue& q, bool is_sync, WaitFn&& wait, const float* h, const float* ex, float* R,
                                  int64_t n_embd, int hc, int n_tok) {
    done(is_sync, own::verify_ops_b70::add_streams_broadcast_b70(q, h, ex, R, n_embd, hc, n_tok), "add_streams_broadcast", wait);
}

template <class WaitFn>
inline void mtp_select(sycl::queue& q, bool is_sync, WaitFn&& wait, const float* R_src, int64_t R_stride, const int32_t* ids,
                       const int32_t* row_dev, float* R_dst, int32_t* tok_dst, int32_t* out, int j, const float* probs,
                       float* out_p) {
    done(is_sync, own::verify_ops_b70::mtp_select_b70(q, R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j, probs, out_p),
         "mtp_select", wait);
}

template <class WaitFn>
inline void force_token(sycl::queue& q, bool is_sync, WaitFn&& wait, int32_t* tok, const int32_t* force, int j) {
    done(is_sync, own::verify_ops_b70::force_token_b70(q, tok, force, j), "force_token", wait);
}

template <class WaitFn>
inline void copy_row_to_first(sycl::queue& q, bool is_sync, WaitFn&& wait, const int32_t* row_dev, float* a, int64_t a_n,
                              float* b, int64_t b_n, float* c, int64_t c_n) {
    done(is_sync, own::verify_ops_b70::copy_row_to_first_b70(q, row_dev, a, a_n, b, b_n, c, c_n), "copy_row_to_first", wait);
}

template <class WaitFn>
inline void gather_rows(sycl::queue& q, bool is_sync, WaitFn&& wait, const uint8_t* src, int64_t row_bytes, const int32_t* ids,
                        int64_t n, uint8_t* dst) {
    if (n <= 0) return;
    done(is_sync, own::verify_ops_b70::gather_rows_b70(q, src, row_bytes, ids, n, dst), "gather_rows", wait);
}

template <class WaitFn>
inline void map_ids(sycl::queue& q, bool is_sync, WaitFn&& wait, int32_t* ids, const int32_t* table, int n) {
    done(is_sync, own::verify_ops_b70::map_ids_b70(q, ids, table, n), "map_ids", wait);
}

// row_top_prob over SPLIT work-groups a row: device scratch holds the per-row partial sums and completion counters.
struct TopScratch { float* part; uint32_t* count; };
inline TopScratch top_scratch(sycl::queue& q) {
    static sh::DeviceCache<TopScratch> per_device;
    return per_device.get(q.get_device(), [&q] {
        const size_t rows = kVerifyMaxT;
        TopScratch t{};
        t.part = sycl::malloc_device<float>(::own::xe_verify_host::top_scratch_part_elems(rows), q.get_device(), q.get_context());
        t.count = sycl::malloc_device<uint32_t>(::own::xe_verify_host::top_scratch_count_elems(rows), q.get_device(), q.get_context());
        if (!t.part || !t.count) throw sh::DeviceError("row_top_prob: device allocation failed");
        sycl::queue init(q.get_context(), q.get_device());   // not the caller's queue: it may be recording a graph
        init.memset(t.count, 0, rows * sizeof(uint32_t)).wait();
        return t;
    });
}

template <class WaitFn>
inline void row_top_prob(sycl::queue& q, bool is_sync, WaitFn&& wait, const float* logits, int n_rows, int n_vocab,
                         const int32_t* ids, float* probs) {
    const int wg = ::own::xe_dev::work_group_upto_1024(q);   // the draft probabilities sum in another order below 1024
    static const bool split = ::own::xe_verify_host::top_prob_split_env();   // ARCHI_TOP_PROB_SPLIT=0: one work-group a row
    // the split for the main model's head, not for a draft head's subset
    if (::own::xe_verify_host::top_prob_split_applies(split, n_rows, n_vocab, kVerifyMaxT)) {
        const TopScratch sc = top_scratch(q);
        done(is_sync, own::verify_ops_b70::row_top_prob_split_b70(q, wg, logits, n_rows, n_vocab, ids, probs, sc.part, sc.count),
             "row_top_prob", wait);
        return;
    }
    done(is_sync, own::verify_ops_b70::row_top_prob_b70(q, wg, logits, n_rows, n_vocab, ids, probs), "row_top_prob", wait);
}

template <class WaitFn>
inline void logits_nonfinite_rows(sycl::queue& q, bool is_sync, WaitFn&& wait, const float* logits, int n_rows, int n,
                                  uint32_t* flags) {
    if (n_rows <= 0 || n <= 0) return;
    done(is_sync, own::head_embed_ple_b70::logits_nonfinite_rows_b70(q, logits, n_rows, n, flags), "logits_nonfinite_rows", wait);
}

template <class WaitFn>
inline bool sample_greedy_nonfinite(sycl::queue& q, bool is_sync, WaitFn&& wait, const float* logits, int n_tokens, int n_vocab,
                                    int* out, uint32_t* flags) {
    if (n_tokens <= 0 || n_vocab <= 0 || !::own::flags::head_embed_own_on(4)) return false;
    own::head_embed_ple_b70::GreedyParams gp;   // no penalties, no bias
    done(is_sync, own::head_embed_ple_b70::sample_greedy_and_nonfinite_b70(q, logits, n_tokens, n_vocab, nullptr, 0, gp, out, flags),
         "sample_greedy_nonfinite", wait);
    return true;
}

template <class WaitFn>
inline void window_ids(sycl::queue& q, bool is_sync, WaitFn&& wait, int32_t* steps, int n, int window, int32_t* ids,
                       int64_t ids_stride) {
    const long long stride = (long long) ids_stride;
    done(is_sync, own::verify_ops_b70::window_ids_b70(q, steps, n, window, ids, stride), "window_ids", wait);
}

// ---- the device clock ------------------------------------------------------------------------------------------------
// A Level Zero device may not list the clock aspect yet run the clock's SPIR-V (the B70 with IGC 2.28), so where the aspect is
// missing the stamp kernel is built once for the device, and the clock is there when the build goes through.  The HIP backend's
// clock reads 0 (the extension's own stub): no stamps.  `compute` is the engine's compute queue.
inline bool gpu_stamp_available(sycl::queue& compute) {
    static sh::DeviceCache<bool> per_device;
    const sycl::device d = compute.get_device();
    if (d.get_backend() == sycl::backend::ext_oneapi_cuda) return true;   // %globaltimer
    if (d.get_backend() == sycl::backend::ext_oneapi_hip) return false;
#ifdef SYCL_EXT_ONEAPI_CLOCK
    return per_device.get(d, [&d, &compute] {
        if (d.has(sycl::aspect::ext_oneapi_clock_device)) return true;
        try {
            const auto ctx = compute.get_context();
            return own::verify_ops_b70::stamp_kernel_buildable_b70(ctx, d);
        } catch (const sycl::exception& e) {
            std::fprintf(stderr, "architec verify: the stamp kernel does not build on this device (%s)\n", e.what());
            return false;
        }
    });
#else
    return false;
#endif
}

inline void gpu_stamp(sycl::queue& q, sycl::queue& compute, unsigned long long* buf, int i) {
    if (!gpu_stamp_available(compute)) fail("gpu_stamp: the device has no clock a kernel reads");
    own::verify_ops_b70::gpu_stamp_b70(q, buf, i);
}

}  // namespace own::xe_orch::verify
