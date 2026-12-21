// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/generate_helpers_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/runtime/generate_helpers_b70.hpp - the host helpers of `strata generate`, moved out of src/program/generate.cpp.
//
// Independent of strata/, sycl and ggml: every engine type comes in as a template parameter and every engine call
// through an `Ops` struct of static functions the program supplies.  The logic, the messages and the order of calls
// are those of generate.cpp before the move (0 ULP; the binary's behaviour is unchanged).
//   * resident RAM mode:   helper_holds, resident_stage_swaps (SwapHomeT)
//   * the pool's drivers:  DriveT / drive_pool / drive_pool_multi, SplitDriveT / drive_pool_split, GpuStageT
//   * start-up policy:     load_control_vectors, setup_pcie_split, pcie_move_if_pays, cpu_share_default_ok,
//                          attach_prompt_helper, kernel_bench, ple_direct_rows_per_s
//   * diagnostics:         stall_report, mem_mark, report_and_end, route_stop_signals
#pragma once

#include "../../runtime/adapt_tier_b70.hpp"
#include "../../runtime/env_b70.hpp"
#include "../../runtime/kv_grow_b70.hpp"
#include "../../weights/gguf_reader_b70.hpp"
#include "../../runtime/watchdog_b70.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#endif

namespace archi_own::generate_helpers_b70 {

// ======================================================================= resident RAM mode
// The resident RAM mode and the adaptive tier.  A swap copies `in` (held in RAM) into the slot of `out` (held only
// by that slot).  Before the slot is overwritten, `out`'s bytes are copied back from it into an exchange buffer, so
// the CPU computes `out` from RAM while the swap is in flight; when the swap has landed, `commit_exchanges` moves
// them into `in`'s place in RAM.  The RAM copy then again holds exactly the experts no core slot does, and no swap
// reads the file.  Swaps that need no exchange (`out` in the lend region is held in RAM already; or `in` is not) go
// on as before; ones beyond the buffers' room wait for a later round.  Runs on the adaptive tier's thread while the
// GPU commits and drafts: the copies back are on its stream, and waited for before the refills are queued.
//
// With a layer split, `host_res` holds slot numbers of WHICHEVER cache owns the layer, so the copy back reads the
// owning card's cache on that card's stream: `locate(layer)` names them (upstream fe9c10ca: reading a later stage's
// slot number out of the first card's cache put another expert's bytes in RAM, and the answers turned to garbage).
// Upstream #731 (opt-in, ARCHI_DISJOINT_ADAPT=1): the adaptive tier leaves an expert a helper GPU holds out of the
// primary's promotion candidates (it would sit in both caches).  Asked live, from the helper's own cache
// (RemoteExperts::holds), so an expert the helper's tier swaps in or out later is followed.
// `D`: the dispatch (remote_count, remote[i]->holds(layer, expert)).
template <class D>
bool helper_holds(const D& d, int64_t layer, int32_t expert) {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_DISJOINT_ADAPT");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    if (!on) return false;
    for (int r = 0; r < d.remote_count; ++r)
        if (d.remote[r]->holds(layer, expert)) return true;
    return false;
}

template <class Cache, class Stream>
struct SwapHomeT {
    Cache* cache;
    Stream stream;
    int dev;   ///< -1: the first card
};

/// `Src`: the file expert source (complement_ready, has_resident, exchange_capacity, exchange_buffer, stage_exchange).
/// `Ops` (static): `OnDevice` (RAII device scope, constructed from the device number), `copy_async(dst, src, bytes,
/// stream)` and `stream_sync(stream)` (true on success), `blob_bytes(layer)`, `device_slot(home, slot)`.
template <class Ops, class Src, class Swap, class Locate>
bool resident_stage_swaps(Src& src, const std::vector<int32_t>& host_res, int64_t n_expert, std::vector<Swap>& swaps,
                          Locate locate) {
    if (!src.complement_ready() || swaps.empty()) return true;
    using Home = std::decay_t<decltype(locate(int32_t{}))>;
    struct Staged { int32_t layer, in, out; int64_t q; };
    std::vector<Staged> staged;
    std::vector<Home> used;   // the streams the copies back went on
    std::vector<Swap> kept;
    kept.reserve(swaps.size());
    for (const Swap& s : swaps) {
        if (!src.has_resident(s.layer, s.in) || src.has_resident(s.layer, s.out)) { kept.push_back(s); continue; }
        const int64_t q = (int64_t) staged.size();
        if (q >= src.exchange_capacity()) continue;
        const int32_t slot = host_res[(size_t) s.layer * (size_t) n_expert + (size_t) s.out];
        if (slot < 0) continue;
        const Home home = locate(s.layer);
        const typename Ops::OnDevice on(home.dev);
        if (!Ops::copy_async(src.exchange_buffer(q, s.layer), Ops::device_slot(home, slot),
                             (size_t) Ops::blob_bytes(s.layer), home.stream))
            return false;
        if (std::find_if(used.begin(), used.end(), [&](const Home& h) { return h.stream == home.stream; }) == used.end())
            used.push_back(home);
        staged.push_back({s.layer, s.in, s.out, q});
        kept.push_back(s);
    }
    if (!staged.empty()) {
        for (const Home& h : used) {
            const typename Ops::OnDevice on(h.dev);
            if (!Ops::stream_sync(h.stream)) return false;
        }
        for (const Staged& x : staged)
            if (!src.stage_exchange(x.layer, x.in, x.out, x.q)) return false;
    }
    swaps.swap(kept);
    return true;
}

// ======================================================================= the pool's drivers
/// The pool's adapter plus the wall-clock it spent, so the report can say how much of the token was the CPU.
template <class Dispatch>
struct DriveT {
    Dispatch d;
    double cpu_ms = 0;
    int64_t calls = 0;
    /// THE ROUTING TRACE, which is P0.S8 and a stated prerequisite of Phase 3.  `drive_pool` is called once
    /// per layer from the main loop - the workers live inside `expert_pool_dispatch` - so a single FILE* here
    /// needs no locking.  `d.layers` is the CURRENT layer on entry (the adapter increments it as it walks the
    /// blob), which is why the layer index comes from there rather than from a counter of our own.
    std::FILE* routing = nullptr;
};

using Clock = std::chrono::steady_clock;

/// `Ops` (static): `dispatch(&d, x, ids, weights, n_embd, k, out)` and `dispatch_multi(d, x, ids, n_tok, k, out)`.
template <class Drive, class Ops>
void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out) {
    Drive* t = (Drive*) user;
    const Clock::time_point a = Clock::now();
    Ops::dispatch(&t->d, x_f, ids, weights, n_embd, k, out);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // THE ROUTING TRACE.  Written AFTER the dispatch so the layer index is still this layer's: `d.layers` is
    // advanced by the adapter as it consumes the blob, and reading it after the call is the same value the
    // dispatch used.  Record = int32 layer, int32 k, k int32 ids, k float weights.
    if (t->routing != nullptr) {
        // **`d.layers` HAS ALREADY BEEN ADVANCED BY THE TIME THIS RUNS, AND THE FIRST TRACE WAS OFF BY ONE
        // BECAUSE OF IT.**  The adapter walks the blob by incrementing `d.layers` as it consumes each layer's
        // experts, so after the dispatch it holds the NEXT layer's index.  `tools/make_profile.py` caught it
        // with a bounds check when the trace turned out to span 1..48 instead of 0..47.  The hit-rate CURVE was
        // unaffected - it is a per-layer split, and shifting every layer by one preserves both metrics - but
        // anything keyed on the layer index, which is exactly what a cache profile is, would have been wrong.
        const int32_t layer_idx = (int32_t) (t->d.layers - 1);
        if (layer_idx < 0 || layer_idx >= 40) {
            std::fprintf(stderr, "architec generate: the routing trace saw layer %d, outside 0..39\n", layer_idx);
            return;
        }
        const int32_t rec[2] = {layer_idx, (int32_t) k};
        std::fwrite(rec, sizeof rec, 1, t->routing);
        std::fwrite(ids, sizeof(int32_t), (size_t) k, t->routing);
        std::fwrite(weights, sizeof(float), (size_t) k, t->routing);
    }
}

/// Plan v0.3 P6: the pool for a verify window.
template <class Drive, class Ops>
void drive_pool_multi(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                      int64_t layer) {
    Drive* t = (Drive*) user;
    t->d.layers = layer;
    const Clock::time_point a = Clock::now();
    Ops::dispatch_multi(t->d, x_f, ids, n_tok, k, out);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // the routing trace for the serve path: the same record format drive_pool writes (layer, k, ids, weights),
    // one record per token.  The multi dispatch fuses the router weights into the kernel and does not surface
    // them, so records carry unit weights: tools/make_profile.py ranks pairs by routed frequency, which is the
    // signal that matters; a one-shot --dump-routing run records true weights if a weighted ranking is wanted.
    if (t->routing != nullptr && layer >= 0 && layer < 40) {
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            const int32_t rec[2] = {(int32_t) layer, (int32_t) k};
            std::fwrite(rec, sizeof rec, 1, t->routing);
            std::fwrite(ids + tok * k, sizeof(int32_t), (size_t) k, t->routing);
            static const float one[64] = {};   // k <= 64 in a verify window; zeros read as unit weights
            std::fwrite(one, sizeof(float), (size_t) k, t->routing);
        }
    }
}

/// Layer split: every verify stage shares one Drive (its counters, usage and failure flags); the GPU plan, the expert
/// cache and the PCIe share the pool uses for a layer are those of the stage that runs it.
/// LAYER SPLIT, same process only: one CPU pool, one residency table (Drive::host_res) and one adaptive tier for every
/// stage; a stage in another process would serve its layers with its own.
template <class Drive, class PlanSink>
struct SplitDriveT {
    static constexpr int kMax = 8;
    Drive* base = nullptr;
    int n = 0;                                    ///< stages
    int64_t end[kMax] = {};                       ///< stage i runs the layers from end[i - 1] (0) below end[i]
    PlanSink* plan[kMax] = {};
    const uint8_t* cache_base[kMax] = {};
    const uint64_t* cache_slot_off[kMax] = {};
    int pcie_num[kMax] = {};
};

/// `Ops` (static): `drive_multi(base, x, ids, n_tok, k, out, layer)`, the stage-less verify driver.
template <class Split, class Ops>
void drive_pool_split(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                      int64_t layer) {
    Split* s = (Split*) user;
    int st = 0;
    while (st + 1 < s->n && layer >= s->end[st]) ++st;
    auto& d = *s->base;
    d.d.plan = s->plan[st];
    d.d.cache_base = s->cache_base[st];
    d.d.cache_slot_off = s->cache_slot_off[st];
    d.d.pcie_num = s->pcie_num[st];
    Ops::drive_multi(s->base, x_f, ids, n_tok, k, out, layer);
}

/// Layer split across GPUs: a later stage on its own device, with its own copy of the dense weights, a session, an
/// expert cache for its layers, a verify window and a prompt path; the last one also holds the head (the drafter
/// lives on its device too).  `T` names the engine's types: WeightTable, NativeDense, NativeHead, SessionState, Stream,
/// ExpertCache, Verifier, Prefill, Event.
template <class T>
struct GpuStageT {
    int dev = 0;
    int64_t lb = 0, le = 0;
    double pcie_frac = 0.0;
    bool pcie_reads = true;   // its kernels can read the missed experts in host memory (gpu::kernels_read_host)
    typename T::WeightTable wt;
    typename T::NativeDense dense;
    typename T::NativeHead head;
    typename T::SessionState ss;
    typename T::Stream stream = nullptr;
    typename T::ExpertCache cache;
    std::vector<std::pair<int32_t, int32_t>> profile;   ///< its layers' share of the profile, hottest first
    int64_t held = 0;                                    ///< the first `held` pairs of `profile` fill its cache
    std::vector<std::unique_ptr<typename T::SessionState>> bslots;   ///< --batch: the slots' sessions on its GPU
    std::vector<void*> bslot_buf;
    int32_t* d_res = nullptr;                            ///< the residency table on its device
    typename T::Verifier ver;
    typename T::Verifier ver_b;                          ///< --pipeline-windows: the odd windows' verifier
    typename T::Prefill sp;
    typename T::Stream adapt_stream = nullptr;
    typename T::Event* adapt_ev = nullptr;
    bool adapt_live = false;                             ///< swaps of this request are in flight on it
    int32_t* mrope = nullptr;                            ///< --vision: the image-position table on its device
};

// ======================================================================= start-up policy
// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports;
// `digest` identifies the uploaded tables, mode and range exactly (a session file is bound to it).
// `Opts`: cvec_files (path, scale), cvec_mode, cvec_first, cvec_last, cvec_single; `Geo`: n_layers, n_embd, hc.
// `Ops` (static): `file_ops()` -> kv_grow_b70::ControlVecFileOps, `upload(res, mode, n_embd, hc, err)`, and
// `IdentityBuilder` (constructed from a seed; i64(name, v), bytes(name, p, n), digest()).
// Q4 pre-load safety guard (keeps shared own/runtime/kv_grow_b70.hpp untouched for architec.exe):
// 1. Rejects out-of-range / inverted layer ranges cleanly before clamping produces "41..39".
// 2. Inspects GGUF direction.<l> tensors for strict decimal layer suffix and exact 1D [n_embd] shape.
inline bool validate_control_vector_inputs_q4(const std::vector<archi_own::kv_grow_b70::ControlVecSpec>& specs,
                                              int64_t n_layers, int64_t n_embd, int cvec_first, int cvec_last,
                                              std::string& err) {
    if (n_layers <= 1 || n_embd <= 0) {
        err = "control vector: invalid model geometry";
        return false;
    }
    if (cvec_first >= n_layers) {
        err = "control vector layer range start (" + std::to_string(cvec_first) +
              ") exceeds model layers (1.." + std::to_string(n_layers - 1) + ")";
        return false;
    }
    if (cvec_first >= 0 && cvec_last >= 0 && cvec_last < cvec_first) {
        err = "control vector layer range is inverted (" + std::to_string(cvec_first) +
              ".." + std::to_string(cvec_last) + ")";
        return false;
    }
    for (const auto& sp : specs) {
        try {
            archi::weights::GgufFile f(sp.path);
            for (const auto& t : f.tensors()) {
                const bool is_d1 = (t.name.rfind("direction.", 0) == 0);
                const bool is_dk = (!is_d1 && t.name.size() > 11 &&
                                    t.name.rfind("direction", 0) == 0 &&
                                    t.name[9] >= '2' && t.name[9] <= '6' &&
                                    t.name[10] == '.');
                if (!is_d1 && !is_dk) continue;
                const std::string suffix = t.name.substr(is_d1 ? 10 : 11);
                if (suffix.empty()) {
                    err = sp.path + ": invalid control vector tensor name '" + t.name + "' (empty layer index)";
                    return false;
                }
                for (char ch : suffix) {
                    if (ch < '0' || ch > '9') {
                        err = sp.path + ": invalid control vector tensor name '" + t.name + "' (non-numeric layer suffix)";
                        return false;
                    }
                }
                if (t.shape.size() != 1 || t.shape[0] != static_cast<uint64_t>(n_embd)) {
                    std::string got = std::to_string(t.shape.size()) + "D [";
                    for (size_t di = 0; di < t.shape.size(); ++di) {
                        if (di > 0) got += ", ";
                        got += std::to_string(t.shape[di]);
                    }
                    got += "]";
                    err = sp.path + ": " + t.name + " must be 1D [" + std::to_string(n_embd) + "], got " + got;
                    return false;
                }
            }
        } catch (const std::exception& ex) {
            err = sp.path + ": " + ex.what();
            return false;
        }
    }
    return true;
}

template <class Ops, class Opts, class Geo>
bool load_control_vectors(const Opts& o, const Geo& g, std::string& summary, uint64_t& digest, std::string& err) {
    namespace kvb = archi_own::kv_grow_b70;
    std::vector<kvb::ControlVecSpec> specs;
    specs.reserve(o.cvec_files.size());
    for (const auto& [path, scale] : o.cvec_files) specs.push_back({path, scale});
    if (!validate_control_vector_inputs_q4(specs, g.n_layers, g.n_embd, o.cvec_first, o.cvec_last, err)) return false;
    const kvb::ControlVecFileOps ops = Ops::file_ops();
    kvb::ControlVecHostResult res;
    bool has_sc2 = false;
    float sc2 = 0.0f;
    if constexpr (requires { o.cvec_scale2_set; o.cvec_scale2; }) {
        has_sc2 = o.cvec_scale2_set;
        sc2 = o.cvec_scale2;
    }
    if (!kvb::load_control_vectors_host(specs, g.n_layers, g.n_embd, o.cvec_mode, o.cvec_first, o.cvec_last,
                                        o.cvec_single, ops, res, err, has_sc2, sc2)) return false;
    if (!Ops::upload(res, o.cvec_mode, g.n_embd, g.hc, err)) return false;
    {
        typename Ops::IdentityBuilder b(0x43564543ull);   // "CVEC"
        b.i64("mode", o.cvec_mode);
        b.i64("first", res.first);
        b.i64("last", res.last);
        b.i64("single", res.single);
        b.bytes("dir", res.dir.data(), res.dir.size() * sizeof(float));
        b.bytes("scale", res.scales.data(), res.scales.size() * sizeof(float));
        if (res.rank >= 2 && !res.dir2.empty() && !res.scales2.empty()) {
            b.i64("rank", res.rank);
            b.bytes("dir2", res.dir2.data(), res.dir2.size() * sizeof(float));
            b.bytes("scale2", res.scales2.data(), res.scales2.size() * sizeof(float));
            for (int ax = 0; ax < 4; ++ax) {
                if (!res.extra_dirs[(size_t) ax].empty() && !res.extra_scales[(size_t) ax].empty()) {
                    const std::string dn = "dir" + std::to_string(ax + 3);
                    const std::string sn = "scale" + std::to_string(ax + 3);
                    b.bytes(dn.c_str(), res.extra_dirs[(size_t) ax].data(), res.extra_dirs[(size_t) ax].size() * sizeof(float));
                    b.bytes(sn.c_str(), res.extra_scales[(size_t) ax].data(), res.extra_scales[(size_t) ax].size() * sizeof(float));
                }
            }
        }
        if (res.apply_target != 0) {
            b.i64("apply_target", res.apply_target);
        }
        digest = b.digest();
        if (digest == 0) digest = 1;   // 0 means "none loaded"
    }
    summary = res.summary;
    return true;
}

/// The prompt path's share for a helper GPU: rows of a chunk's experts it computes, from ARCHI_PREFILL_HELPER_ROWS or
/// from the two links' speeds (`links`: each GPU's last PCIe reading).  `Ops` (static): `native_layers(n)` (false when
/// the layout is not a native one), `blob_bytes(layer)`, `current_device()`, `kH` (the hidden width of the rows).
template <class Ops, class Prefill, class Helper>
void attach_prompt_helper(Prefill& sp, Helper& helper, const char* who, const std::map<int, double>& links) {
    size_t n_layers = 0;
    if (!Ops::native_layers(n_layers)) return;
    int64_t rows = -1;
    double l0 = 0, lh = 0;
    if (const char* v = archi::env::get("ARCHI_PREFILL_HELPER_ROWS")) rows = std::strtoll(v, nullptr, 10);
    if (rows < 0) {
        auto link = [&](int dev) {
            const auto it = links.find(dev);
            return it != links.end() ? it->second : -1.0;
        };
        l0 = link(Ops::current_device());
        lh = link(helper.device());
        double blob = 0;
        for (size_t l = 0; l < n_layers; ++l) blob += (double) Ops::blob_bytes((int64_t) l);
        blob /= (double) n_layers;
        rows = l0 > 0.0 && lh > 0.0 ? (int64_t) (blob / (2.0 * Ops::kH * 4) * lh / l0) : 0;
    }
    if (rows <= 0) {
        if (l0 <= 0.0 || lh <= 0.0)
            std::fprintf(stderr, "architec %s: the helper GPU takes no share of the prompt's experts%s\n", who,
                         archi::env::get("ARCHI_PREFILL_HELPER_ROWS") ? " (ARCHI_PREFILL_HELPER_ROWS)" : ": a link was not read");
        return;
    }
    std::string err;
    if (!sp.set_helper(&helper, rows, err)) {
        std::fprintf(stderr, "architec %s: the helper GPU's prompt share: %s; this GPU streams those experts\n", who,
                     err.c_str());
        return;
    }
    std::fprintf(stderr, "architec %s: the helper GPU computes the prompt's experts it holds that at most %lld of a chunk's "
                         "tokens route to (links %.1f and %.1f GB/s)\n", who, (long long) rows, l0, lh);
}

/// `--kernel-bench PACK`: the dense BF16 projection and the expert int8-matrix products, timed on the GPU.
/// `Ops` (static): hidden(pack), expert_type(pack); stream_create/stream_destroy, alloc_device(&p, bytes), memset,
/// copy, free; `Gemm` (prepare, settle, path; init(cs, 0, err), bf16(X, W, Y, T, N, K)); mmq_built, mmq_supported,
/// matrix_bytes, q8_bytes, quantize(...); `MmqContext` (run(product, cs)) and `MmqProduct`; bench_us(cs, fn).
template <class Ops>
int kernel_bench(const std::string& pack) {
    const int64_t K = Ops::hidden(pack);
    const int expert_type = Ops::expert_type(pack);
    if (K <= 0 || K % 128 != 0) {
        std::fprintf(stderr, "architec --kernel-bench: no hidden size in %s/index.txt\n", pack.c_str());
        return 2;
    }
    void* cs = Ops::stream_create();
    Ops::Gemm::prepare();
    Ops::Gemm::settle();
    {   // the dense projection: Y[T, 4K] = X[T, K] . W^T in BF16, as the attention's and the FFN's projections
        constexpr int64_t T = 4096;
        const int64_t N = 4 * K;
        uint16_t *X = nullptr, *W = nullptr;
        float* Y = nullptr;
        typename Ops::Gemm g;
        std::string err;
        if (Ops::alloc_device(&X, T * K * 2) && Ops::alloc_device(&W, N * K * 2) && Ops::alloc_device(&Y, T * N * 4) &&
            g.init(cs, 0, err)) {
            Ops::memset(X, 0x3c, T * K * 2);   // 0x3c3c: about 1.0 in both FP16 and BF16
            Ops::memset(W, 0x3c, N * K * 2);
            const double us = Ops::bench_us(cs, [&] { g.bf16(X, W, Y, T, N, K); });
            std::printf("KB dense-bf16 %s %lldx%lldx%lld %.1f\n", Ops::Gemm::path(), (long long) T, (long long) N,
                        (long long) K, us);
        } else {
            std::printf("KB dense-bf16 - - -\n");
        }
        Ops::free(X);
        Ops::free(W);
        Ops::free(Y);
    }
    if (!Ops::mmq_built() || !Ops::mmq_supported(expert_type)) {
        const char* why = !Ops::mmq_built() ? "off" : expert_type < 0 ? "no-native-pack" : "unsupported-type";
        std::printf("KB expert-gate-up %s - -\n", why);
        std::printf("KB expert-down %s - -\n", why);
    } else {
        constexpr int kN = 16;
        constexpr int64_t kRows = 64, kGU = 1024, kFF = 512;   // the prompt path's shapes (prefill.cpp)
        const int64_t rows = kN * kRows;
        const size_t gub = Ops::matrix_bytes(expert_type, kGU, K), db = Ops::matrix_bytes(expert_type, K, kFF);
        uint8_t *wgu = nullptr, *wd = nullptr, *xq = nullptr, *hq = nullptr;
        float *x = nullptr, *gu = nullptr, *dn = nullptr;
        int32_t *bounds = nullptr, *ids = nullptr;
        bool ok = Ops::alloc_device(&wgu, gub * kN) && Ops::alloc_device(&wd, db * kN) &&
                  Ops::alloc_device(&xq, Ops::q8_bytes(rows, K)) && Ops::alloc_device(&hq, Ops::q8_bytes(rows, kFF)) &&
                  Ops::alloc_device(&x, rows * K * 4) && Ops::alloc_device(&gu, rows * kGU * 4) &&
                  Ops::alloc_device(&dn, rows * K * 4) && Ops::alloc_device(&bounds, (size_t) (kN + 1) * 4) &&
                  Ops::alloc_device(&ids, rows * 4);
        if (ok) {
            std::vector<int32_t> b(kN + 1), id((size_t) rows);
            for (int e = 0; e <= kN; ++e) b[(size_t) e] = (int32_t) (e * kRows);
            for (int64_t r = 0; r < rows; ++r) id[(size_t) r] = (int32_t) r;
            Ops::copy(bounds, b.data(), b.size() * 4);
            Ops::copy(ids, id.data(), id.size() * 4);
            Ops::memset(wgu, 0x11, gub * kN);   // any bits are valid blocks; the values do not change the time
            Ops::memset(wd, 0x11, db * kN);
            Ops::memset(x, 0, rows * K * 4);
            Ops::quantize(x, nullptr, xq, expert_type, K, K, rows, cs);
            Ops::quantize(x, nullptr, hq, expert_type, kFF, K, rows, cs);
            typename Ops::MmqContext ctx;
            typename Ops::MmqProduct p;
            p.w = wgu; p.type = expert_type; p.w_rows = kGU; p.w_cols = K; p.expert_bytes = gub; p.n = kN;
            p.xq = xq; p.bounds = bounds; p.ids = ids; p.total_rows = rows; p.max_rows = kRows; p.dst = gu;
            p.ld_dst = kGU;
            const double us_gu = Ops::bench_us(cs, [&] { ctx.run(p, cs); });
            p.w = wd; p.w_rows = K; p.w_cols = kFF; p.expert_bytes = db; p.xq = hq; p.dst = dn; p.ld_dst = K;
            const double us_d = Ops::bench_us(cs, [&] { ctx.run(p, cs); });
            std::printf("KB expert-gate-up int8-matrix %dx%lldx%lldx%lld:t%d %.1f\n", kN, (long long) kRows,
                        (long long) kGU, (long long) K, expert_type, us_gu);
            std::printf("KB expert-down int8-matrix %dx%lldx%lldx%lld:t%d %.1f\n", kN, (long long) kRows, (long long) K,
                        (long long) kFF, expert_type, us_d);
        } else {
            std::printf("KB expert-gate-up int8-matrix - -\n");
            std::printf("KB expert-down int8-matrix - -\n");
        }
        for (const void* q : {(const void*) wgu, (const void*) wd, (const void*) xq, (const void*) hq, (const void*) x,
                              (const void*) gu, (const void*) dn, (const void*) bounds, (const void*) ids})
            Ops::free(q);
    }
    Ops::stream_destroy(cs);
    return 0;
}

/// The PCIe split's measurement at start-up (kv_grow_b70's policy).  `Ops` (static): `measure(d, n_layers, times, why)`
/// (true when measured) and `split_m(times, overlap, f, h)`; `Times`: c, cb, p, pb, q, layer.
template <class Ops, class Dispatch, class Opts, class Times>
void setup_pcie_split(Dispatch& d, int64_t n_layers, const Opts& o, bool pcie_given, bool layer_split, bool overlap,
                      Times& t) {
    namespace kvb = archi_own::kv_grow_b70;
    struct Ctx { Dispatch* d; Times* t; } ctx{&d, &t};
    kvb::PcieSplitTimes own_t{};
    kvb::PcieSplitPolicyOps ops;
    ops.ctx = &ctx;
    ops.measure = [](int64_t nl, kvb::PcieSplitTimes* out, std::string* why, void* c) -> bool {
        auto* x = static_cast<Ctx*>(c);
        if (!Ops::measure(*x->d, nl, *x->t, *why)) return false;
        out->c = x->t->c; out->cb = x->t->cb; out->p = x->t->p;
        out->pb = x->t->pb; out->q = x->t->q; out->layer = x->t->layer;
        return true;
    };
    ops.format_row = [](const kvb::PcieSplitTimes*, bool ov, void* c) -> std::string {
        auto* x = static_cast<Ctx*>(c);
        struct SplitCtx { const Times* t; bool ov; } sc{x->t, ov};
        return archi_own::adapt_tier_b70::pcie_split_row({&sc, [](void* sc_p, int f, int h) {
            const auto& y = *static_cast<const SplitCtx*>(sc_p);
            return Ops::split_m(*y.t, y.ov, f, h);
        }});
    };
    if (kvb::setup_pcie_split_policy(n_layers, o.pcie_frac, o.pcie_mode, pcie_given, layer_split, overlap, own_t, ops)) {
        d.pcie_split = &t;
        d.pcie_overlap = overlap;
    }
}

/// After a prompt: whether the arena moves into host USM for the PCIe share.  `Ops` (static): `has_device_alias(d, l, e)`,
/// `prior_tokens(spec)`, `split_m(times, overlap, f, h)`, `make_kernel_readable(d, err)`; `Stats`: routed, routed_k.
template <class Ops, class Dispatch, class Stats>
bool pcie_move_if_pays(Dispatch& d, bool overlap, const Stats& ps, const std::vector<int32_t>& host_res, int spec) {
    namespace kvb = archi_own::kv_grow_b70;
    if (d.pcie_split == nullptr) return false;
    kvb::PcieSplitTimes own_t{d.pcie_split->c, d.pcie_split->cb, d.pcie_split->p,
                              d.pcie_split->pb, d.pcie_split->q, d.pcie_split->layer};
    using Times = std::decay_t<decltype(*d.pcie_split)>;
    struct Ctx {
        Dispatch* d;
        const Stats* ps;
        const std::vector<int32_t>* host_res;
        int spec;
    } ctx{&d, &ps, &host_res, spec};
    kvb::PcieMovePolicyOps ops;
    ops.ctx = &ctx;
    ops.has_device_alias = [](int64_t l, int64_t e, void* c) { return Ops::has_device_alias(*static_cast<Ctx*>(c)->d, l, e); };
    ops.plan_move = [](const kvb::PcieSplitTimes*, bool ov, void* c) -> kvb::PcieMovePlan {
        auto* x = static_cast<Ctx*>(c);
        struct SplitCtx { const Times* t; bool ov; } sc{x->d->pcie_split, ov};
        const auto p = archi_own::adapt_tier_b70::plan_pcie_move(
            x->ps->routed, x->ps->routed_k, *x->host_res, Ops::prior_tokens(x->spec),
            {&sc, [](void* sc_p, int f, int h) {
                const auto& y = *static_cast<const SplitCtx*>(sc_p);
                return Ops::split_m(*y.t, y.ov, f, h);
            }});
        return {p.valid, p.f, p.m};
    };
    ops.make_kernel_readable = [](std::string* err, void* c) { return Ops::make_kernel_readable(*static_cast<Ctx*>(c)->d, *err); };
    return kvb::pcie_move_if_pays_policy(&own_t, overlap, !ps.routed.empty() && ps.routed_k > 0, ops);
}

/// Whether the prompt path gets the CPU pool for its share (ARCHI_PREFILL_CPU_SHARE, auto by default).  An explicit
/// setting is the user's: the pool is given (0 turns the share off in the prompt path), with a warning when host memory
/// is short.  The default is not armed when the expert cache holds every expert (upstream eaaa237e, #1595: nothing
/// streams, so nothing to take) or when the host lacks the memory for it (upstream 04dbe561: chats failed on a machine
/// with tight RAM).  `src`: the file source when it is the one in use (its experts the CPU would read as file pages).
/// `Ops` (static): default_share_has_work(slots, pairs), available_host_bytes(uint64_t*), layer_blob_bytes(l),
/// memory_verdict(has_avail, avail, buffer, inplace) -> kv_grow_b70::CpuShareVerdict.
template <class Ops, class Geo, class Cache, class Src>
bool cpu_share_default_ok(const Geo& g, const Cache& xcache, const Src* src) {
    namespace kvb = archi_own::kv_grow_b70;
    struct Ctx { const Cache* xcache; const Src* src; } ctx{&xcache, src};
    kvb::CpuShareOps ops;
    ops.ctx = &ctx;
    ops.default_share_has_work = [](int64_t slots, int64_t pairs, void*) { return Ops::default_share_has_work(slots, pairs); };
    ops.available_host_bytes = [](uint64_t* out, void*) { return Ops::available_host_bytes(out); };
    ops.is_file_inplace_candidate = [](int64_t l, int64_t e, void* c) {
        auto* x = static_cast<Ctx*>(c);
        return x->xcache->slot_of(l, e) < 0 && x->src->resident_blob(l, e) == nullptr && !x->src->transient(l, e);
    };
    ops.layer_blob_bytes = [](int64_t l, void*) { return static_cast<uint64_t>(Ops::layer_blob_bytes(l)); };
    ops.memory_verdict = [](bool has_avail, uint64_t avail, uint64_t buf, uint64_t inp, void*) -> kvb::CpuShareVerdict {
        return Ops::memory_verdict(has_avail, avail, buf, inp);
    };
    return kvb::cpu_share_default_ok_check(g.n_layers, g.n_expert, g.n_embd, xcache.slots(), src != nullptr, ops);
}

/// #1425 #1549 #1629 (upstream 30017336): --ple-io direct (the default) does unbuffered random reads of the n-gram
/// table; on some drives (DRAM-less NVMe) they run at 34 MB/s and a prompt reads layer 1 for minutes.  Rows per second
/// of a short cold probe: a few batches of random rows through the same batched reader a prompt chunk uses, stopped
/// after ~0.6 s.  Returns <= 0 when nothing could be measured.  `Table`: rows(), gather_batch(rows, ntok, out, err).
template <class Table>
double ple_direct_rows_per_s(Table& t) {
    const uint64_t n = t.rows();
    if (n < 4096) return -1.0;
    constexpr size_t kTok = 4;   // 64 rows a batch
    std::vector<uint32_t> rows(kTok * 16);
    std::vector<float> out(kTok * 2048);
    uint64_t x = 0x9E3779B97F4A7C15ull ^ n;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t done = 0;
    double el = 0;
    for (int b = 0; b < 64; ++b) {
        for (auto& r : rows) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; r = (uint32_t) (x % n); }
        std::string e;
        if (!t.gather_batch(rows.data(), kTok, out.data(), e)) return -1.0;
        done += rows.size();
        el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > 0.6) break;
    }
    return el > 0 ? (double) done / el : -1.0;
}

// ======================================================================= diagnostics
/// issue #31: the watchdog's stall report.  `Ops` (static): version(), where(), detail(), chunk(), elapsed_s(),
/// diag_pool(FILE*), diag_verify(FILE*), diag_pipeline(FILE*).
template <class Ops>
void stall_report(std::FILE* f, uint64_t layers_during, const std::atomic<int64_t>& req_vram_free_mib) {
    namespace wd = archi_own::watchdog_b70;
    wd::StallReportOps ops;
    ops.version = Ops::version();
    ops.where = Ops::where();
    ops.detail = Ops::detail();
    ops.chunk = Ops::chunk();
    ops.elapsed_s = Ops::elapsed_s();
    ops.req_vram_free_mib = req_vram_free_mib.load();
    ops.layers_during = layers_during;
    ops.diag_pool = [](std::FILE* fp, void*) { Ops::diag_pool(fp); };
    ops.diag_verify = [](std::FILE* fp, void*) { Ops::diag_verify(fp); };
    ops.diag_pipeline = [](std::FILE* fp, void*) { Ops::diag_pipeline(fp); };
    wd::emit_stall_report(f, ops);
}

/// ARCHI_TRACE=1: the VRAM left at a step of the startup (finds what fills the card after the cache is sized).
/// `Ops` (static): device_sync(), last_error(), mem_info(&free, &total).
template <class Ops>
void mem_mark(const char* where) {
    static const char* const env = archi::env::get("ARCHI_TRACE");
    if (env == nullptr) return;
    // ARCHI_TRACE=2 (upstream #2013): also wait for the device here and name the first step after which it reports
    // an error, so a failure that surfaces in a later, unrelated call is pinned to the step that ran the faulting work.
    // Only a diagnostic: it adds a synchronisation per mark.
    if (env[0] == '2') {
        const bool ok = Ops::device_sync();
        std::fprintf(stderr, "architec trace: device %s after %s%s%s\n", ok ? "ok" : "ERROR", where, ok ? "" : ": ",
                     ok ? "" : Ops::last_error());
    }
    size_t free_b = 0, total_b = 0;
    Ops::mem_info(&free_b, &total_b);
    std::fprintf(stderr, "architec trace: %lld MiB free after %s\n", (long long) (free_b >> 20), where);
}

// Issue #10: an exception that leaves the engine (a kernel launch the GPU runtime refused, a GPU that fell off the
// bus) ended it through std::terminate with only the exception's text.  This handler reports it instead: one stderr
// line and one ERR line on stdout, which the server keeps as the engine's last words (death_note) and shows in the web
// app, with what the engine was doing, the SYCL and Unified Runtime codes, the VRAM free and whether the GPU still
// answers.  A handler rather than a catch in main: an uncaught exception reaches it without unwinding the stack, whose
// destructors would wait on a GPU that may be gone, and it covers the engine's own threads too.  The engine then ends;
// the server starts it again for the next request.
// `Ops` (static): failure_report(const std::exception&), where(), detail(), chunk(), release_gpu_waits(FILE*).
template <class Ops>
[[noreturn]] void report_and_end() {
    std::string report = "an unknown exception";
    if (const std::exception_ptr ep = std::current_exception()) {
        try { std::rethrow_exception(ep); }
        catch (const std::exception& e) { report = Ops::failure_report(e); }
        catch (...) { report = "an unknown exception"; }
    } else {
        report = "std::terminate without an exception";
    }
    archi_own::watchdog_b70::emit_fatal_exception_lines(stderr, stdout, Ops::where(), Ops::detail(), Ops::chunk(), report);
    Ops::release_gpu_waits(stderr);
    std::_Exit(3);
}

// SIGTERM and SIGINT end the engine at once, as their default action does, but on a thread of their own.  While the GPU
// compiler (IGC) translates a kernel it takes them over and longjmps to the translating thread, so one delivered to any
// other thread aborted the engine ("longjmp causes uninitialized stack frame"; the server's SIGTERM after a QUIT, or a
// stop while the kernels are built).  Blocked before any thread exists, so every thread inherits the mask.
// `Ops` (static): finish_all() (the GPUs' queues, drained).
template <class Ops>
void route_stop_signals() {
#if defined(_WIN32)
    // Windows has no signal masks; Ctrl+C reaches a thread of its own already, and the server ends the engine with
    // taskkill, not a signal
#else
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGTERM);
    sigaddset(&set, SIGINT);
    if (pthread_sigmask(SIG_BLOCK, &set, nullptr) != 0) return;
    // The GPUs' queues are drained first, for at most 5 s: on the B70 (xe driver) a copy-engine job still queued when
    // the process ended read memory the exit had unmapped (an engine memory fault, and a reset).  Of 7 engines ended
    // as everyday use's bench ends them (the server's process group at once) 4 faulted, with ARCHI_COPY_ENGINE=0 as
    // well (the runtime's own copies), and none once drained, 2026-10-15.
    std::thread([set] {
        int sig = 0;
        while (sigwait(&set, &sig) != 0) {}
        std::thread([sig] {
            std::this_thread::sleep_for(std::chrono::seconds(5));
            _exit(128 + sig);
        }).detach();
        Ops::finish_all();
        _exit(128 + sig);
    }).detach();
#endif
}

}  // namespace archi_own::generate_helpers_b70
