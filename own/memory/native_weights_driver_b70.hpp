// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/native_weights_driver_b70.hpp - ArcHitecture Phase 12 (A2): the host drivers of NativeDense
// (src/core/native_dense.cpp) and NativeHead / NativeEmbed (src/core/native_head.cpp) as MIT code.  Header only, C++20,
// no strata/ and no sycl/ include.  Everything that touches the GPU, the GGUF reader, the weight table or the kernels
// arrives through an `Ops` type the engine file defines (static functions over strata::gpu / strata::kernels, plus the
// engine's own objects passed by reference); the GGUF / TensorInfo / WeightRef objects are used by their member names
// only (duck typing), so nothing here knows their types.
//
//   1. the parallel loader's ops over an `Ops` GPU facade (shared by the dense, head and MTP loads)
//   2. NativeDense: the plan queries (served names, layer bytes, PLE key, HC side names), the ARCHI_HC_Q8 timing,
//      the HC BF16 scratch, and `load_dense` (2-pass arena plan -> arenas -> parallel / serial upload -> publish)
//   3. NativeHead: `upload_head_with_loader`, `load_head`, `run_head`
//   4. NativeEmbed: the 4-thread NT table copy, `embed_load`, `embed_load_async`, `embed_wait_ready`, `embed_table_for`,
//      the gathers
//
// Behaviour is the engine file's, line for line: allocation order, VRAM layout, kernel launches, queue waits, stderr
// text and the STRATA_* switches are unchanged.
#pragma once

#include "native_dense_loader_b70.hpp"
#include "runtime/env_b70.hpp"
#include "native_dense_plan_b70.hpp"
#include "prefill_stager_b70.hpp"
#include "../runtime/b70_startup_policy.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace archi_own::native_weights_b70 {

namespace dl = archi_own::dense_loader_b70;
namespace ndp = archi_own::native_dense_plan_b70;

// ---- 1. the loader's ops over the engine's GPU facade ------------------------------------------------------------
//
// `G` provides: `using Event`, and static `void* alloc_host(size_t)`, `void free(void*)`, `bool event_create(Event**)`,
// `void event_destroy(Event*)`, `bool copy_async(void* dst, const void* src, size_t n)` (the in-order compute queue),
// `bool event_record(Event*)`, `bool event_sync(const Event*)`, `bool copy_async_after(void*, const void*, size_t, Event*)`,
// `bool stream_sync()`.  The copies and events ride the compute queue (null stream), which is in order.
// The caller sets `enqueue_post_op` and `ctx` when it has a row rewrite to queue.
template <class G>
void fill_loader_ops(dl::DenseLoaderOps& o) {
    using Event = typename G::Event;
    o.alloc_host = [](void*, size_t bytes) { return G::alloc_host(bytes); };
    o.free_host = [](void*, void* p) { G::free(p); };
    o.copy_h2d_async = [](void*, void* dst, const void* src, size_t bytes, uint64_t* out) {
        Event* e = nullptr;
        if (!G::event_create(&e)) return false;
        if (!G::copy_async(dst, src, bytes) || !G::event_record(e)) {
            G::event_destroy(e);
            return false;
        }
        *out = (uint64_t) (uintptr_t) e;
        return true;
    };
    o.wait_event = [](void*, uint64_t h) { return G::event_sync((const Event*) (uintptr_t) h); };
    o.release_event = [](void*, uint64_t h) { G::event_destroy((Event*) (uintptr_t) h); };
    o.wait_queue = [](void*) { return G::stream_sync(); };
    o.event_create = [](void*) -> uint64_t {
        Event* e = nullptr;
        return G::event_create(&e) ? (uint64_t) (uintptr_t) e : 0;
    };
    o.event_destroy = [](void*, uint64_t h) { G::event_destroy((Event*) (uintptr_t) h); };
    o.copy_h2d_async_ev = [](void*, void* dst, const void* src, size_t bytes, uint64_t h) {
        return G::copy_async_after(dst, src, bytes, (Event*) (uintptr_t) h);
    };
    o.copy_h2d_async_nodone = [](void*, void* dst, const void* src, size_t bytes) {   // M7-7: same in-order queue, no event
        return G::copy_async(dst, src, bytes);
    };
}

// ---- 2. NativeDense -------------------------------------------------------------------------------------------------

// ARCHI_HC_Q8 (upstream fe6c5260, 58729711): the hyper-connection down and up projections (the final mixer's too)
// as the GGUF's Q8_0 values for the verify window's read, beside the pack's BF16 rounding of them.  The GGUF's inject
// rows are F32 holding BF16 values, so the read keeps the pack's BF16 for them.  Another summation order and other
// weights: the output changes (KL 0.025-0.031 against the BF16 read, IQ3_XXS, 2026-10-14).  =1 always, =0 never;
// unset, the read is timed in both forms at load and the Q8_0 one kept only where it is faster (the user's decision
// of 2026-10-15: 32K decode B70 +3.7%, RX 9060 XT -2.9% with it).
using HcQ8 = ndp::HcQ8Mode;
inline HcQ8 hc_q8_mode() {
    static const HcQ8 mode = ndp::parse_hc_q8_env(archi::env::get("ARCHI_HC_Q8"));
    return mode;
}
inline bool hc_q8_requested() { return hc_q8_mode() != HcQ8::Off; }
inline bool env_on(const char* name, bool dflt) { return ndp::parse_env_on(archi::env::get(name), dflt); }

/// One tensor's upload.  The allocation was made on the main thread in the GGUF scan order (the VRAM layout is the
/// serial path's); the bytes follow (own/memory/native_dense_loader_b70.hpp), then the row rewrite.
struct DenseJob {
    void* dev;
    uint32_t shard;
    uint64_t file_offset, bytes;
    int ne0, ne1;
    uint8_t post;
    bool hc;          // an ARCHI_HC_Q8 copy (dropped with the others when the VRAM runs short)
    std::string name;
};
template <class Ops>
struct LoaderCtx {
    const std::vector<DenseJob>* jobs;
    Ops* ops;
};

// Plan v0.3 P1: the canonical tensor names `load` would serve natively from these shards, from the GGUF headers only.
template <class Ops>
bool served_names(const std::vector<std::string>& shards, bool include_ple_key, std::set<std::string>& out,
                  std::string& err) {
    try {
        for (const auto& path : shards) {
            typename Ops::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors())
                if (dl::eligible_dense_tensor(tensor.name, (int) tensor.type, include_ple_key) &&
                    Ops::mmvq_supported((int) tensor.type) && tensor.shape.size() == 2)
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

// The bytes `load` would upload for each layer, and for the tensors every stage loads (the PLE ones: `shared`).
template <class Ops>
bool layer_bytes(const std::vector<std::string>& shards, bool include_ple_key, int64_t n_layers,
                 std::vector<uint64_t>& per_layer, uint64_t& shared, std::string& err) {
    per_layer.assign((size_t) std::max<int64_t>(n_layers, 0), 0);
    shared = 0;
    try {
        for (const auto& path : shards) {
            typename Ops::GgufFile gguf(path);
            ndp::accumulate_layer_bytes(
                gguf.tensors(), n_layers,
                [include_ple_key](const auto& t) { return dl::eligible_dense_tensor(t.name, (int) t.type, include_ple_key); },
                [](int tp) { return Ops::mmvq_supported(tp); },
                [](int tp, int n0, int n1) { return Ops::mmvq_weight_bytes(tp, n0, n1); },
                [](const std::string& nm) { return dl::layer_index_of(nm); },
                per_layer, shared);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

// #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena.
template <class Ops>
bool keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip, std::string& err) {
    const std::string ple_tensor = "blk.1.ple_key.weight";
    if (!skip.count(ple_tensor)) return true;
    int code_bits = -1;
    if (!Ops::index_code_bits(pack_dir, ple_tensor, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(ple_tensor);
    return true;
}

inline bool hc_side_names(const std::string& pack_dir, std::set<std::string>& hc, std::set<std::string>& others,
                          std::string& err) {
    return ndp::scan_hc_side_names(pack_dir, [](const std::string& n) { return dl::hc_side_tensor_name(n); }, hc, others, err);
}

// hc_bf16_view's scratch (drop_hc_bf16 allocates it): four matrices of the largest down / up size.
template <class Ops, class TableMap>
bool drop_hc_bf16(TableMap& table_map, void* (&scratch)[4], std::string& err) {
    const uint64_t largest = ndp::detach_hc_bf16_entries(table_map);
    for (void*& p : scratch) {
        if (p == nullptr && !Ops::alloc_device(&p, largest)) {
            err = std::string("native dense (ARCHI_HC_Q8): the BF16 scratch: ") + Ops::last_error();
            return false;
        }
    }
    return true;
}

// ARCHI_HC_Q8 unset: the first layer's attention-half read timed with its Q8_0 copies and without, on one token and
// on a window of four; true when the Q8_0 read is faster over both.  Said either way.
// `ops` also provides `find(name)` (the weight table's), `device_name()`, `set_q8_fuse(bool)` and `time_q8(...)`.
template <class Ops, class Ref>
bool hc_q8_faster(Ops& ops, const std::vector<std::pair<Ref*, const void*>>& q8, void* stream) {
    // ArcHitecture M7-1 (B2): on the Arc Pro B70 the timing below has always picked the Q8_0 read with the q8_1 written
    // in it (AD-419); ARCHI_OWN_STARTUP_POLICY=0, another device, or ARCHI_HC_Q8_FUSE set runs the timing.
    {
        const char* fuse_v = archi::env::get("ARCHI_HC_Q8_FUSE");
        const auto dec = archi_own::b70_startup::hc_q8_policy(ops.device_name(), false, fuse_v != nullptr && *fuse_v != 0);
        if (dec) {
            ops.set_q8_fuse(dec->fuse_q8_1);
            std::fprintf(stderr, "architec: b70_startup_policy: ARCHI_HC_Q8 -> Q8_0 (q8_1 in the read) [bench skipped]\n");
            return dec->use_q8;
        }
    }
    auto copy_of = [&q8](const Ref* ref) -> const uint8_t* {
        for (const auto& [r, data] : q8)
            if (r == ref) return static_cast<const uint8_t*>(data);
        return nullptr;
    };
    for (int l = 0; l < 1024; ++l) {
        const std::string layer = "blk." + std::to_string(l) + ".";
        const Ref* down = ops.find(layer + "hc_attn_down.weight");
        const Ref* up = ops.find(layer + "hc_attn_up.weight");
        const Ref* norm = ops.find(layer + "hc_attn_norm.weight");
        const Ref* inject = ops.find(layer + "hc_attn_inject.weight");
        if (down == nullptr || up == nullptr || norm == nullptr || inject == nullptr || copy_of(down) == nullptr ||
            copy_of(up) == nullptr)
            continue;
        typename Ops::FusedGrArgs w;
        w.w_norm = static_cast<const float*>(norm->data);
        w.w_down = static_cast<const uint16_t*>(down->data);
        w.w_up = static_cast<const uint16_t*>(up->data);
        w.w_inject = static_cast<const uint16_t*>(inject->data);
        w.q8_down = copy_of(down);
        w.q8_up = copy_of(up);
        double b1 = 0, q1 = 0, f1 = 0, b4 = 0, q4 = 0, f4 = 0;
        try {
            ops.time_q8(w, 1, 20, stream, b1, q1, f1);
            ops.time_q8(w, 4, 20, stream, b4, q4, f4);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "architec: ARCHI_HC_Q8: timing the read failed (%s): the BF16 read\n", e.what());
            return false;
        }
        // the read with the launch that quantizes mixed after it, or (the 32-column Q8_0 up) writing the q8_1 itself
        // ARCHI_HC_Q8_FUSE=0/1 overrides the choice between the two Q8_0 forms (the same bits either way)
        static const int fuse_env = [] {
            const char* v = archi::env::get("ARCHI_HC_Q8_FUSE");
            return v == nullptr || *v == 0 ? -1 : (int) (std::strtol(v, nullptr, 10) != 0);
        }();
        const auto out = ndp::evaluate_hc_q8_timing(b1, b4, q1, q4, f1, f4, fuse_env);
        const bool fuse = out.fuse, faster = out.faster;
        ops.set_q8_fuse(out.fuse);
        std::fprintf(stderr, "architec: ARCHI_HC_Q8: the hyper-connection read and mixed's q8_1, 1 and 4 tokens: BF16 "
                             "%.1f + %.1f us, Q8_0 %.1f + %.1f us, Q8_0 writing the q8_1 %.1f + %.1f us: the %s read "
                             "(ARCHI_HC_Q8=0/1 picks one)\n",
                     b1, b4, q1, q4, f1, f4, faster ? (fuse ? "Q8_0 (q8_1 in the read)" : "Q8_0") : "BF16");
        return faster;
    }
    return false;
}

template <class Ops>
struct DeviceFree {
    void operator()(void* p) const { if (p) Ops::free_device(p); }
};

/// NativeDense's state `load_dense` reads and publishes (references to the engine object's members).
struct DenseMembers {
    void*& scratch;
    void*& dense_arena;
    void*& hc_q8_arena;
    std::vector<void*>& loose;
    std::vector<void*>& weights;
    std::vector<void*>& hc_q8;
    uint64_t& bytes;
    bool hc_side;
    void* staging_slab;
    size_t staging_slab_bytes;
    const uint64_t* staging_events;
    size_t staging_event_count;
};

// NativeDense::load: ---- pass 1: validate and plan (no device allocation) ---- pass 2: ONE device arena per kind, then
// the bytes ----.  `ops` provides the GgufFile list (`open_shard`, `shard_count`, `shard_file`), the GPU / kernel calls
// and `check_architecture`; `table_map` is the weight table's name -> WeightRef map.
template <class Ops, class TableMap>
bool load_dense(Ops& ops, DenseMembers& mem, TableMap& table_map, const std::vector<std::string>& shards,
                std::string& err, bool include_ple_key) {
    using Ref = typename TableMap::mapped_type;
    using DensePlan = ndp::DensePlanItem<Ref>;
    using HcPlan = ndp::HcPlanItem<Ref>;
    using DevicePtr = std::unique_ptr<void, DeviceFree<Ops>>;
    using ndp::arena_place;
    using ndp::kPostQ8Rows;
    if (mem.scratch || !mem.weights.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    try {
        void* const compute = ops.compute_stream();
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0;
        bool hc_q8_short = false;   // ARCHI_HC_Q8 unset: no VRAM for the Q8_0 copies, the BF16 read
        std::vector<DensePlan> dense;
        std::vector<HcPlan> hcs;
        uint64_t dense_total = 0, hc_total = 0;
        uint32_t seq = 0;
        ndp::SplitShardValidator shard_val;
        const bool own_loader = env_on("ARCHI_OWN_DENSE_LOADER", true);
        // ---------------- pass 1: validate and plan (no device allocation) ----------------
        for (const auto& path : shards) {
            const auto& gguf = ops.open_shard(path);   // the mappings outlive the scan: the loader reads them
            const uint32_t shard_id = (uint32_t) ops.shard_count() - 1;
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (!shard_val.validate_shard(
                    gguf.get("general.architecture") != nullptr,
                    count != nullptr, count ? count->u : 0,
                    number != nullptr, number ? number->u : 0,
                    tensors != nullptr, tensors ? tensors->u : 0,
                    [&]() { return ops.check_architecture(gguf); }, err))
                return false;
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            if (!ndp::validate_shard_payloads(
                    gguf.tensors(), payload,
                    [](uint32_t tp, int& be, int& bb) { return Ops::block_geometry(tp, be, bb); },
                    [&](const auto& tensor, uint64_t bytes) {
                        if (!own_loader && dl::eligible_dense_tensor(tensor.name, (int) tensor.type, include_ple_key) &&
                            (ops.in_range(tensor.name) || tensor.name.find("ple") != std::string::npos) &&
                            Ops::mmvq_supported((int) tensor.type))
                            Ops::advise_willneed(gguf.tensor_data(tensor), bytes);
                    }, err))
                return false;
            for (const auto& tensor : gguf.tensors()) {
                if (!dl::eligible_dense_tensor(tensor.name, (int) tensor.type, include_ple_key)) continue;
                if (!ops.in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto found = table_map.find(tensor.name);
                if (found == table_map.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                if (!Ops::mmvq_supported((int) tensor.type)) continue;
                // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                const auto bytes = Ops::mmvq_weight_bytes((int) tensor.type, (int) ref.ne0, (int) ref.ne1);
                const auto pc = ndp::select_dense_post_op(
                    (int) tensor.type,
                    Ops::q6k_rows_ok((int) ref.ne0), Ops::kQ6KRows,
                    Ops::q8_rows_ok((int) ref.ne0), Ops::kQ8Rows);
                const int type = pc.type;
                const uint8_t post = pc.post;
                dense.push_back(DensePlan{&ref, type, bytes, arena_place(dense_total, bytes), seq++, shard_id,
                                          gguf.data_start() + tensor.offset, gguf.tensor_data(tensor),
                                          (int) ref.ne0, (int) ref.ne1, post, tensor.name});
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
            }
            for (const auto& tensor : gguf.tensors()) {
                if (!hc_q8_requested() || tensor.type != 8 || !dl::hc_q8_tensor_name(tensor.name) ||
                    !ops.in_range(tensor.name))
                    continue;
                auto found = table_map.find(tensor.name);
                if (found == table_map.end()) continue;
                auto& ref = found->second;
                if (ndp::is_duplicate_hc_q8(ref, hcs)) { err = "native dense: duplicate tensor " + tensor.name; return false; }
                if (tensor.shape.size() != 2 || tensor.shape[0] != (uint64_t) ref.ne0 ||
                    tensor.shape[1] != (uint64_t) ref.ne1 || ref.ne0 > INT_MAX || ref.ne1 > INT_MAX ||
                    !Ops::q8_rows_ok((int) ref.ne0)) {
                    err = "native dense (ARCHI_HC_Q8): incompatible matrix " + tensor.name; return false;
                }
                const uint64_t bytes = (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                hcs.push_back(HcPlan{&ref, bytes, arena_place(hc_total, bytes), seq++, true, shard_id,
                                     gguf.data_start() + tensor.offset, gguf.tensor_data(tensor),
                                     (int) ref.ne0, (int) ref.ne1, tensor.name});
            }
        }
        // upstream 0a379a1f: a pack whose GGUF has no Q8_0 copy of the layers' hyper-connection down / up projections
        // (the GSQ-RCO files store them in BF16): quantized to Q8_0 from the arena's BF16 at load, then into
        // kNativeQ8Rows' layout as the GGUF's copies are.  The inject rows and the final mixer stay BF16 (the inject
        // rows are 82 KB, the mixer runs once a window).
        if (hc_q8_requested() &&
            !ndp::plan_bf16_hc_q8_entries(
                table_map, [&ops](const std::string& n) { return ops.in_range(n); },
                [](const std::string& n) { return dl::hc_q8_tensor_name(n); },
                [](int n0) { return Ops::q8_rows_ok(n0); },
                hcs, hc_total, seq, err))
            return false;
        // ---------------- pass 2: ONE device arena per kind, then the bytes ----------------
        // dense first (it always needs its VRAM), the Q8_0 copies after (they are given up when the VRAM runs short)
        DevicePtr dense_arena, hc_arena;
        std::vector<DevicePtr> loose_dense, loose_hc;
        // M7-6 Audit #2: ensure queued device kernels finish before any arena/loose USM frees on error or exception.
        struct QueueWaitGuard {
            Ops& o;
            bool armed = true;
            ~QueueWaitGuard() {
                if (armed) { try { o.compute_wait(); } catch (...) {} }
            }
        } queue_guard{ops};
        if (!dense.empty()) {
            void* a = nullptr;
            const bool ok = Ops::alloc_device(&a, dense_total);
            DevicePtr holder(a);
            if (ok) {
                dense_arena = std::move(holder);
                ndp::bind_arena_pointers(dense, dense_arena.get());
            } else {
                holder.reset();
                // one allocation refused (a size limit, or the VRAM): the former path, tensor by tensor
                for (auto& p : dense) {
                    void* q = nullptr;
                    const bool ok1 = Ops::alloc_device(&q, p.bytes);
                    loose_dense.emplace_back(q);
                    if (!ok1) { err = "native dense upload " + p.name + ": " + Ops::last_error(); return false; }
                    p.dev = q;
                }
            }
        }
        if (!hcs.empty()) {
            void* a = nullptr;
            const bool ok = Ops::alloc_device(&a, hc_total);
            DevicePtr holder(a);
            if (ok) {
                hc_arena = std::move(holder);
                ndp::bind_arena_pointers(hcs, hc_arena.get());
            } else {
                holder.reset();
                for (auto& h : hcs) {
                    void* q = nullptr;
                    const bool ok1 = Ops::alloc_device(&q, h.bytes);
                    loose_hc.emplace_back(q);
                    if (!ok1) {
                        if (hc_q8_mode() == HcQ8::Auto) { hc_q8_short = true; break; }
                        err = std::string(h.from_gguf ? "native dense (ARCHI_HC_Q8) upload " : "native dense (ARCHI_HC_Q8) alloc ") +
                              h.name + ": " + Ops::last_error();
                        return false;
                    }
                    h.dev = q;
                }
            }
        }
        if (hc_q8_short) { loose_hc.clear(); hc_arena.reset(); }
        // the serial path (ARCHI_OWN_DENSE_LOADER=0): the copy and the row rewrite, tensor by tensor, as before
        if (!own_loader) {
            for (const DensePlan& p : dense) {
                if (!Ops::copy(p.dev, p.src, p.bytes)) {
                    err = "native dense upload " + p.name + ": " + Ops::last_error(); return false;
                }
                ops.run_post(p.dev, p.ne0, p.ne1, p.post);
            }
            if (!hc_q8_short)
                for (const HcPlan& h : hcs) {
                    if (!h.from_gguf) continue;
                    if (!Ops::copy(h.dev, h.src, h.bytes)) {
                        if (hc_q8_mode() == HcQ8::Auto) { hc_q8_short = true; break; }
                        err = "native dense (ARCHI_HC_Q8) upload " + h.name + ": " + Ops::last_error();
                        return false;
                    }
                    ops.run_post(h.dev, h.ne0, h.ne1, kPostQ8Rows);
                }
            if (hc_q8_short) { ops.compute_wait(); loose_hc.clear(); hc_arena.reset(); }
        }
        if (hc_q8_short) hcs.clear();
        // the BF16-sourced copies: quantized on the device from the pack's arena (overlaps with ReadFile startup below)
        for (const HcPlan& h : hcs) {
            if (h.from_gguf) continue;
            const uint64_t nb = h.bytes / 34;
            ops.hc_quantize(static_cast<const uint16_t*>(h.ref->data), static_cast<uint8_t*>(h.dev), (int64_t) nb);
            ops.run_post(h.dev, h.ne0, h.ne1, kPostQ8Rows);
        }
        for (const HcPlan& h : hcs) hc_q8_bytes += h.bytes;
        // ArcHitecture M7-3 (A): every device buffer above was allocated in the scan order; now the bytes, in parallel
        // (reads on worker threads, the copies and the row rewrites in order on the compute queue)
        std::string loader_note;
        std::vector<DenseJob> djobs;
        bool parallel_wait_done = false;
        if (own_loader) {
            djobs = ndp::build_scan_ordered_jobs<decltype(dense), decltype(hcs), DenseJob>(
                dense, hcs,
                [](const DensePlan& p) { return DenseJob{p.dev, p.shard, p.file_offset, p.bytes, p.ne0, p.ne1, p.post, false, p.name}; },
                [](const HcPlan& h) { return DenseJob{h.dev, h.shard, h.file_offset, h.bytes, h.ne0, h.ne1, kPostQ8Rows, true, h.name}; });
        }
        if (!djobs.empty()) {
            std::vector<dl::ShardFile> shard_files;
            for (size_t i = 0; i < ops.shard_count(); ++i) shard_files.push_back(ops.shard_file(i));
            std::vector<dl::DenseLoadJob> lj;
            for (size_t i = 0; i < djobs.size(); ++i)
                lj.push_back({(uint32_t) i, djobs[i].shard, djobs[i].file_offset, djobs[i].bytes, djobs[i].dev,
                              djobs[i].post});
            dl::DenseLoaderConfig lcfg;
            lcfg.num_workers = 16;
            lcfg.ring_slots = 32;
            lcfg.chunk_bytes = 4ull << 20;
            lcfg.contiguous_slab = true;
            lcfg.max_inflight = 12;   // M7-8: F + B + W = 12 + 2 + 16 = 30 <= S = 32: no worker stall; 32 x 4 MiB = 128 MiB <= 132 MiB pool
            lcfg.sync_batch = 2;
            lcfg.borrowed_slab = mem.staging_slab;
            lcfg.borrowed_slab_bytes = mem.staging_slab_bytes;
            lcfg.borrowed_events = mem.staging_events;
            lcfg.borrowed_event_count = mem.staging_event_count;
            dl::apply_env(lcfg);
            LoaderCtx<Ops> lctx{&djobs, &ops};
            dl::DenseLoaderOps lops;
            fill_loader_ops<Ops>(lops);
            lops.ctx = &lctx;
            lops.enqueue_post_op = [](void* ctx, uint32_t i) {
                auto* c = static_cast<LoaderCtx<Ops>*>(ctx);
                const DenseJob& j = (*c->jobs)[i];
                c->ops->run_post(j.dev, j.ne0, j.ne1, j.post);
                return true;
            };
            dl::DenseLoadStats lstats;
            std::string why;
            const auto status = dl::run_parallel_load(shard_files, lj, lcfg, lops, lstats, &why);
            if (status == dl::DenseLoadStatus::Ok) {
                // M7-8: run_parallel_load drained the in-order compute queue (every earlier BF16 hc quantize and post-op)
                parallel_wait_done = dl::skip_redundant_wait(lstats);
                char note[96];
                std::snprintf(note, sizeof note, " [own-dense w=%zu s=%zu io=%s]", lstats.workers, lstats.slots,
                              lstats.used_readfile ? "rf" : "mmap");
                loader_note = note;
            } else {
                // some destinations may be written: redo every one from the mapping, as the serial path does
                std::fprintf(stderr, "architec: own dense loader: %s (%s): the serial upload\n",
                             status == dl::DenseLoadStatus::Error ? "failed" : "not started", why.c_str());
                ops.compute_wait();
                for (const DenseJob& j : djobs) {
                    if (j.shard >= shard_files.size() || shard_files[j.shard].mmap_base == nullptr ||
                        j.file_offset > shard_files[j.shard].mmap_size ||
                        j.bytes > shard_files[j.shard].mmap_size - j.file_offset) {
                        err = "native dense upload " + j.name + ": invalid shard mapping range";
                        return false;
                    }
                    const uint8_t* src = shard_files[j.shard].mmap_base + j.file_offset;
                    if (!Ops::copy(j.dev, src, j.bytes)) {
                        err = "native dense upload " + j.name + ": " + Ops::last_error(); return false;
                    }
                    ops.run_post(j.dev, j.ne0, j.ne1, j.post);
                }
            }
        }
        if (!parallel_wait_done) ops.compute_wait();   // the Q6_K rewrites, before any other queue reads the weights
        queue_guard.armed = false;
        std::vector<std::pair<Ref*, const void*>> hc_q8;   // the copies kept (their device addresses)
        for (const HcPlan& h : hcs) hc_q8.emplace_back(h.ref, h.dev);
        if (hc_q8_mode() == HcQ8::Auto && !hc_q8_short && !hc_q8.empty()) {
            // the copies' VRAM is the expert cache's: on the RTX 4070 (12 GB, IQ3_XXS) they were 9.7% of the VRAM
            // free here and took 14% of its slots, and the decode lost 3% though the read itself was 18% faster; on
            // the B70 (32 GB) 2.4% and +3.3% (2026-10-15).  So the read is timed only where they are under 5% - unless
            // the BF16 copies are in a side allocation the caller frees on the Q8_0 read (set_hc_side): the Q8_0
            // copies then take less VRAM than they give back.
            uint64_t q8_bytes = 0;
            for (const auto& h : hc_q8) q8_bytes += (uint64_t) h.first->ne0 / 32 * 34 * (uint64_t) h.first->ne1;
            size_t free_b = 0, total_b = 0;
            const double share = Ops::mem_info(&free_b, &total_b) && free_b + q8_bytes > 0
                                     ? (double) q8_bytes / (double) (free_b + q8_bytes) : 1.0;
            if (mem.hc_side && ndp::uma_auto_hc_q8()) {
                // Phase Q-UMA1: on UMA iGPU with side-loaded BF16 HC projections, keeping Q8_0 frees ~0.62 GiB back
                // to the expert cache (critical for 10,240/10,240 all-resident exec_res_ on 24 GiB shared UMA).
                std::fprintf(stderr, "architec: ARCHI_HC_Q8: UMA auto-enabled (side BF16 projections will be freed back to expert cache)\n");
            } else if (!mem.hc_side && share > 0.05) {
                std::fprintf(stderr, "architec: ARCHI_HC_Q8: the Q8_0 hyper-connection projections would take %.1f%% "
                                     "of the free VRAM from the expert cache: the BF16 read (ARCHI_HC_Q8=1 keeps "
                                     "them)\n", 100.0 * share);
                hc_q8.clear();
            } else if (!hc_q8_faster(ops, hc_q8, compute)) {
                hc_q8.clear();
            }
        }
        if (hc_q8_short) hc_q8.clear();
        if (hc_q8.empty()) {   // the copies are not used: their VRAM goes back (the expert cache's)
            hc_arena.reset();
            loose_hc.clear();
        }
        hc_q8_bytes = 0;
        for (const auto& h : hc_q8) hc_q8_bytes += (uint64_t) h.first->ne0 / 32 * 34 * (uint64_t) h.first->ne1;
        if (dense.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const bool status = Ops::alloc_device(&allocation, Ops::q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (!status) { err = std::string("native dense scratch: ") + Ops::last_error(); return false; }
        // All checks and allocations finish before publishing any reference (M7-6 Audit #7: reserve all vectors first).
        mem.weights.reserve(dense.size());
        mem.loose.reserve(mem.loose.size() + loose_dense.size() + loose_hc.size());
        mem.hc_q8.reserve(mem.hc_q8.size() + hc_q8.size());
        for (auto& p : dense) {
            p.ref->native_data = p.dev;
            p.ref->native_type = p.type;
            p.ref->native_q8_1 = scratch.get();
            mem.weights.push_back(p.dev);
        }
        mem.scratch = scratch.release();
        mem.dense_arena = dense_arena.release();
        for (auto& d : loose_dense) mem.loose.push_back(d.release());
        for (auto& [ref, data] : hc_q8) {
            ref->hc_q8 = const_cast<void*>(data);
            mem.hc_q8.push_back(const_cast<void*>(data));
        }
        mem.hc_q8_arena = hc_arena.release();
        for (auto& d : loose_hc) mem.loose.push_back(d.release());
        mem.bytes = total + hc_q8_bytes;
        if (!loader_note.empty()) std::fprintf(stderr, "architec: native dense:%s\n", loader_note.c_str());
        if (!mem.hc_q8.empty())
            std::fprintf(stderr, "architec: ARCHI_HC_Q8: %.2f GiB of Q8_0 hyper-connection projections (%zu)\n",
                         (double) hc_q8_bytes / 1073741824.0, mem.hc_q8.size());
        else if (hc_q8_short)
            std::fprintf(stderr, "architec: ARCHI_HC_Q8: no VRAM for the Q8_0 hyper-connection projections, the BF16 "
                                 "read\n");
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

// ---- 3. NativeHead ------------------------------------------------------------------------------------------------

// ArcHitecture M7-4 (A5b): the head's one big tensor (output.weight, 521 MB Q5_K) through the own dense loader with
// FILE_FLAG_NO_BUFFERING reads (parallel 4 MiB chunks -> pinned ring -> in-order H2D on the compute queue).  The device
// buffer was allocated by the caller first, so the VRAM layout is the serial path's.  True: the bytes are in VRAM and the
// compute queue is drained.  False (off, not Windows, any failure): nothing is promised about the buffer; the caller
// copies the whole tensor from the mapping as before.
template <class Ops, class Gguf, class Tensor>
bool upload_head_with_loader(const Gguf& gguf, const Tensor& tensor, void* weights, uint64_t bytes,
                             void* borrowed_slab = nullptr, size_t borrowed_slab_bytes = 0,
                             const uint64_t* borrowed_events = nullptr, size_t borrowed_event_count = 0) {
#ifdef _WIN32
    const char* on = archi::env::get("ARCHI_OWN_DENSE_LOADER");
    if (on != nullptr && *on != 0 && std::strtol(on, nullptr, 10) == 0) return false;
    try {
        const uint64_t file_offset = gguf.data_start() + tensor.offset;
        const uint8_t* base = gguf.tensor_data(tensor) - file_offset;
        std::vector<dl::ShardFile> shards;
        shards.push_back({gguf.path(), base, (size_t) gguf.file_size()});
        std::vector<dl::DenseLoadJob> jobs;
        jobs.push_back({0, 0, file_offset, bytes, weights, 0});
        dl::DenseLoaderConfig cfg;
        // M7-6d: FILE_FLAG_NO_BUFFERING (io=direct) beats mmap by -62 ms when experts.bin evicts GGUF pages.
        cfg.unbuffered = true;    // M7-8c: keep io=direct (beats cached by -37ms post-252K & avoids evicting experts.bin cache)
        cfg.num_workers = 16;
        cfg.ring_slots = 32;
        cfg.chunk_bytes = 4ull << 20;
        cfg.contiguous_slab = true;
        cfg.max_inflight = 12;   // M7-8: F + B + W = 12 + 2 + 16 = 30 <= S = 32: no worker stall; 32 x 4 MiB = 128 MiB <= 132 MiB pool
        cfg.sync_batch = 2;
        cfg.borrowed_slab = borrowed_slab;
        cfg.borrowed_slab_bytes = borrowed_slab_bytes;
        cfg.borrowed_events = borrowed_events;
        cfg.borrowed_event_count = borrowed_event_count;
        dl::apply_env(cfg);   // ARCHI_DENSE_LOADER_UNBUF=0 / _IO=mmap / _WORKERS / _SLOTS still win
        dl::DenseLoaderOps ops;
        fill_loader_ops<Ops>(ops);
        dl::DenseLoadStats stats;
        std::string why;
        if (dl::run_parallel_load(shards, jobs, cfg, ops, stats, &why) != dl::DenseLoadStatus::Ok) {
            std::fprintf(stderr, "architec: own head loader: %s: the serial upload\n", why.c_str());
            return false;
        }
        if (!dl::skip_redundant_wait(stats)) Ops::compute_wait();   // M7-8
        std::fprintf(stderr, "architec: own head loader [w=%zu s=%zu io=%s]\n", stats.workers, stats.slots,
                     stats.used_readfile ? (cfg.unbuffered ? "direct" : "rf") : "mmap");
        return true;
    } catch (const std::exception&) {
        return false;
    }
#else
    (void) gguf; (void) tensor; (void) weights; (void) bytes;
    (void) borrowed_slab; (void) borrowed_slab_bytes; (void) borrowed_events; (void) borrowed_event_count;
    return false;
#endif
}

/// NativeHead's state `load_head` publishes (references to the engine object's members).
struct HeadMembers {
    void*& weights;
    void*& scratch;
    uint64_t& bytes;
    int& n_in;
    int& n_out;
    int& type;
    void* staging_slab;
    size_t staging_slab_bytes;
    const uint64_t* staging_events;
    size_t staging_event_count;
};

template <class Ops>
bool load_head(HeadMembers& m, const std::string& path, int64_t n_in, int64_t n_out, std::string& err) {
    if (m.weights != nullptr) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard of `path`'s model
        // holds it (shard 2 of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor; upstream 02cfe36).  GgufModel
        // refuses a missing shard and a duplicate across shards.
        const typename Ops::GgufModel model = Ops::GgufModel::open(path);
        err = Ops::check_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const auto* tensor = model.find("output.weight", &at);
        const auto& gguf = model.shard(at);
        if (!tensor || !Ops::mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = Ops::mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        void* weights = nullptr;
        void* scratch = nullptr;
        bool status = Ops::alloc_device(&weights, bytes);
        if (status)
            status = Ops::alloc_device(&scratch, Ops::q8_1_bytes_rows((int) n_in, 1));
        if (status && !upload_head_with_loader<Ops>(gguf, *tensor, weights, bytes, m.staging_slab, m.staging_slab_bytes,
                                                    m.staging_events, m.staging_event_count)) {
            Ops::advise_willneed(gguf.tensor_data(*tensor), bytes);
            status = Ops::copy(weights, gguf.tensor_data(*tensor), bytes);
        }
        if (!status) {
            if (scratch) Ops::free_device(scratch);
            if (weights) Ops::free_device(weights);
            err = std::string("native head upload: ") + Ops::last_error();
            return false;
        }
        int type = (int) tensor->type;
        if (type == 14 && Ops::q6k_rows_ok((int) n_in)) {   // aligned loads (native_mmvq.hpp)
            Ops::q6k_to_rows(weights, (int) n_in, (int) n_out);
            Ops::compute_wait();
            type = Ops::kQ6KRows;
        } else if (type == 8 && Ops::q8_rows_ok((int) n_in)) {
            Ops::q8_to_rows(weights, (int) n_in, (int) n_out);
            Ops::compute_wait();
            type = Ops::kQ8Rows;
        }
        m.weights = weights;
        m.scratch = scratch;
        m.bytes = bytes;
        m.n_in = (int) n_in;
        m.n_out = (int) n_out;
        m.type = type;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

template <class Ops>
bool run_head(bool loaded, int type, const void* weights, void* scratch, int n_in, int n_out, const float* mixed,
              float* logits, void* stream, std::string& err) {
    if (!loaded || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (type == 13) {
            Ops::q5_k_f32(weights, mixed, scratch, logits, n_in, n_out, 1, stream);
        } else {
            Ops::quantize_q8_1(mixed, scratch, n_in, 1, stream);
            Ops::mmvq(type, weights, scratch, logits, n_in, n_out, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    return true;
}

// ---- 4. NativeEmbed ------------------------------------------------------------------------------------------------

// M7-5 (A4) / M7-6 (A2): the 4-thread parallel AVX-512 NT copy of the 322 MiB embedding table, shared by the synchronous
// `load` and the background copy of `load_async`.  Each slice starts at a 64B-aligned offset and calls copy_to_pinned_b70
// (which executes _mm_sfence() on each worker thread before exit).  RAII guard joins all spawned threads even on exception.
inline void copy_embed_table(uint8_t* const dst_ptr, const uint8_t* const src_ptr, const uint64_t bytes_) {
    constexpr size_t kMinParallel = 8ull << 20;
    constexpr int kWorkers = 4;
    if (bytes_ >= kMinParallel) {
        struct JoinGuard {
            std::vector<std::thread> th;
            ~JoinGuard() { for (auto& x : th) if (x.joinable()) x.join(); }
        } guard;
        const size_t chunk = ((size_t) bytes_ / kWorkers) & ~size_t{63};
        bool spawned = true;
        try {
            for (int w = 0; w < kWorkers; ++w) {
                const size_t off = (size_t) w * chunk;
                const size_t len = (w + 1 == kWorkers) ? ((size_t) bytes_ - off) : chunk;
                guard.th.emplace_back([dst_ptr, src_ptr, off, len]() {
                    archi_own::prefill_stager_b70::copy_to_pinned_b70(dst_ptr + off, src_ptr + off, len, true);
                });
            }
        } catch (...) {
            spawned = false;
        }
        if (!spawned) {
            for (auto& x : guard.th) if (x.joinable()) x.join();
            guard.th.clear();
            std::memcpy(dst_ptr, src_ptr, (size_t) bytes_);
        }
    } else {
        std::memcpy(dst_ptr, src_ptr, (size_t) bytes_);
    }
}

template <class Ops>
struct HostUsmGuard {
    void* ptr = nullptr;
    ~HostUsmGuard() { if (ptr) Ops::free_device(ptr); }
    void* release() { void* p = ptr; ptr = nullptr; return p; }
};

/// NativeEmbed's state (references to the engine object's members).
struct EmbedMembers {
    void*& host;
    std::atomic<bool>& copy_pending;
    std::mutex& ready_mutex;
    std::thread& copy_thread;
    std::atomic<bool>& copy_ok;
    std::string& copy_err;
    const void*& dev;
    uint64_t& bytes;
    size_t& row;
    int64_t& n_embd;
    int64_t& n_vocab;
    int& type;
};

/// Waits for the background copy (throws std::runtime_error when it failed); lock-free once it is done.
/// `wait_ready(std::string&)` is the object's own.
template <class WaitReady>
void embed_ensure_ready(const std::atomic<bool>& copy_pending, const std::atomic<bool>& copy_ok,
                        const std::string& copy_err, WaitReady&& wait_ready) {
    if (!copy_pending.load(std::memory_order_acquire)) {
        if (!copy_ok.load(std::memory_order_acquire)) throw std::runtime_error("native embedding: " + copy_err);
        return;
    }
    std::string e;
    if (!wait_ready(e)) throw std::runtime_error(e);
}

inline bool embed_wait_ready(EmbedMembers& m, std::string& err) {
    std::lock_guard<std::mutex> lock(m.ready_mutex);
    if (m.copy_thread.joinable()) m.copy_thread.join();
    m.copy_pending.store(false, std::memory_order_release);
    if (!m.copy_ok.load(std::memory_order_acquire)) {
        err = "native embedding: " + m.copy_err;
        return false;
    }
    return true;
}

/// The table as the GPU that runs `stream` reads it (`ensure_ready` was called).
template <class Ops>
const void* embed_table_for(void* host, const void* dev, uint64_t bytes, std::mutex& copies_mutex,
                            std::vector<void*>& copies, void* stream) {
    const auto* table_rt = Ops::owner(host);
    const auto* run_rt = stream ? Ops::owner_of_stream(stream) : Ops::current_runtime();
    if (!table_rt || !run_rt || table_rt == run_rt) return dev;
    const int ordinal = run_rt->ordinal();
    std::lock_guard<std::mutex> lock(copies_mutex);
    if (copies.size() <= (size_t) ordinal) copies.resize((size_t) ordinal + 1, nullptr);
    if (!copies[(size_t) ordinal]) {
        const typename Ops::OnDevice on(ordinal);
        void* c = nullptr;
        if (!Ops::alloc_host(&c, bytes))
            throw std::runtime_error("native embedding: cannot pin a copy of " + std::to_string(bytes >> 20) +
                                     " MiB for GPU " + std::to_string(ordinal));
        std::memcpy(c, host, bytes);
        copies[(size_t) ordinal] = c;
    }
    return copies[(size_t) ordinal];
}

template <class Ops>
bool embed_load(EmbedMembers& m, const std::string& path, int64_t n_embd, int64_t n_vocab, std::string& err) {
    if (m.host != nullptr || m.copy_thread.joinable()) {
        err = "native embedding: already loaded";
        return false;
    }
    try {
        const typename Ops::GgufModel model = Ops::GgufModel::open(path);
        size_t at = 0;
        const auto* t = model.find("token_embd.weight", &at);
        const auto& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !Ops::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        const int64_t row = Ops::iq_row_bytes((int) t->type, n_embd);
        const uint64_t nbytes = (uint64_t) row * (uint64_t) n_vocab;
        if (!model.in_bounds(*t, at) || Ops::tensor_payload_bytes(*t) != nbytes) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(nbytes) +
                  " B (" + gguf.path() + ")";
            return false;
        }
        Ops::advise_willneed(gguf.tensor_data(*t), nbytes);
        HostUsmGuard<Ops> host_guard;
        if (!Ops::alloc_host(&host_guard.ptr, nbytes)) {
            err = "native embedding: cannot pin " + std::to_string(nbytes >> 20) + " MiB";
            return false;
        }
        copy_embed_table(static_cast<uint8_t*>(host_guard.ptr), static_cast<const uint8_t*>(gguf.tensor_data(*t)), nbytes);
        void* d = nullptr;
        if (!Ops::device_pointer(&d, host_guard.ptr)) {
            err = "native embedding: no device alias for the mapped table";
            return false;
        }
        m.host = host_guard.release();
        m.dev = d;
        m.row = (size_t) row;
        m.bytes = nbytes;
        m.type = (int) t->type;
        m.n_embd = n_embd;
        m.n_vocab = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

template <class Ops>
bool embed_load_async(EmbedMembers& m, const std::string& path, int64_t n_embd, int64_t n_vocab, std::string& err) {
    if (m.host != nullptr || m.copy_thread.joinable()) {
        err = "native embedding: already loaded";
        return false;
    }
    const char* on = archi::env::get("ARCHI_OWN_EMBED_ASYNC");
    if (on != nullptr && on[0] == '0') return embed_load<Ops>(m, path, n_embd, n_vocab, err);
    try {
        auto model = std::make_unique<typename Ops::GgufModel>(Ops::GgufModel::open(path));
        size_t at = 0;
        const auto* t = model->find("token_embd.weight", &at);
        const auto& gguf = model->shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !Ops::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        const int64_t row = Ops::iq_row_bytes((int) t->type, n_embd);
        const uint64_t nbytes = (uint64_t) row * (uint64_t) n_vocab;
        if (!model->in_bounds(*t, at) || Ops::tensor_payload_bytes(*t) != nbytes) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(nbytes) +
                  " B (" + gguf.path() + ")";
            return false;
        }
        Ops::advise_willneed(gguf.tensor_data(*t), nbytes);
        HostUsmGuard<Ops> host_guard;
        if (!Ops::alloc_host(&host_guard.ptr, nbytes)) {
            err = "native embedding: cannot pin " + std::to_string(nbytes >> 20) + " MiB";
            return false;
        }
        void* d = nullptr;
        if (!Ops::device_pointer(&d, host_guard.ptr)) {
            err = "native embedding: no device alias for the mapped table";
            return false;
        }
        const uint8_t* const src_ptr = static_cast<const uint8_t*>(gguf.tensor_data(*t));
        const int ttype = (int) t->type;
        auto shared_model = std::shared_ptr<typename Ops::GgufModel>(std::move(model));
        uint8_t* const dst_ptr = static_cast<uint8_t*>(host_guard.ptr);
        m.copy_ok.store(true, std::memory_order_release);
        m.copy_err.clear();
        std::atomic<bool>* const ok_flag = &m.copy_ok;
        std::string* const err_str = &m.copy_err;
        auto body = [ok_flag, err_str, mod = std::move(shared_model), dst_ptr, src_ptr, nbytes]() mutable {
            try {
                copy_embed_table(dst_ptr, src_ptr, nbytes);
            } catch (const std::exception& e) {
                *err_str = std::string("background copy: ") + e.what();
                ok_flag->store(false, std::memory_order_release);
            } catch (...) {
                *err_str = "background copy: unknown exception";
                ok_flag->store(false, std::memory_order_release);
            }
            mod.reset();
        };
        // Publish members only after all fallible allocations (alloc_host, device_pointer, shared_ptr) succeeded.
        m.host = host_guard.release();
        m.dev = d;
        m.row = (size_t) row;
        m.bytes = nbytes;
        m.type = ttype;
        m.n_embd = n_embd;
        m.n_vocab = n_vocab;
        m.copy_pending.store(true, std::memory_order_release);
        try {
            m.copy_thread = std::thread(body);
        } catch (...) {
            m.copy_pending.store(false, std::memory_order_release);
            body();
            if (!m.copy_ok.load(std::memory_order_acquire)) {
                Ops::free_device(m.host);
                m.host = nullptr;
                m.dev = nullptr;
                m.row = 0;
                m.bytes = 0;
                m.type = 0;
                m.n_embd = 0;
                m.n_vocab = 0;
                err = "native embedding: " + m.copy_err;
                return false;
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

template <class Ops>
void embed_gather_dev(int type, const void* table, size_t row, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                      float* out, void* stream) {
    Ops::iq_embed_rows(type, table, row, tokens, n_tok, n_embd, out, stream);
}

template <class Ops>
void embed_gather_one(int type, const void* table, size_t row, int64_t token, int64_t n_embd, float* out, void* stream) {
    Ops::iq_dequant_f32(type, (const uint8_t*) table + (size_t) token * row, n_embd, out, stream);
}

}  // namespace archi_own::native_weights_b70
