// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/memory/native_weights_driver_q4.hpp - Wave 3b (Package B1): the Q4 (Qwen4-35B-A3B) dense-weights driver.
//
// Derived from own/memory/native_weights_driver_b70.hpp, which is NOT modified: the shared pieces (loader ops, DenseJob,
// DenseMembers, HC_Q8 policy, ...) are re-used from it, and only the three scan-dependent entry points are re-written:
//   served_names_q4 / layer_bytes_q4 / load_dense_q4
// What differs from the base:
//   1. `blk.L.attn_qkv_gate.weight` (L < 40, [2048, 12288]) is accepted and served as the two logical tensors
//      `blk.L.attn_qkv.weight` [2048, 8192] and `blk.L.attn_gate.weight` [2048, 4096], ZERO-COPY: two DensePlans whose
//      file ranges are the two row ranges of the fused tensor (qkv at +0, gate at +qkv_bytes).  Any mmvq type
//      (Q5_K, Q8_0, Q4_K, IQ4_XS, ...) works because each half is a whole number of rows.  No requantization,
//      no extra VRAM: the dense arena holds exactly qkv_bytes + gate_bytes, the fused tensor's payload.
//   2. `blk.40.*` and above (the MTP / nextn block) are skipped in all three entry points.
#pragma once

#include "native_dense_loader_q4.hpp"
#include "../../memory/native_weights_driver_b70.hpp"

namespace archi_own::native_weights_q4 {

namespace dl = archi_own::dense_loader_b70;
namespace dq = archi_own::dense_loader_q4;
namespace ndp = archi_own::native_dense_plan_b70;

// shared, unchanged pieces of the base driver
using archi_own::native_weights_b70::DenseJob;
using archi_own::native_weights_b70::DenseMembers;
using archi_own::native_weights_b70::DeviceFree;
using archi_own::native_weights_b70::LoaderCtx;
using archi_own::native_weights_b70::env_on;
using archi_own::native_weights_b70::fill_loader_ops;
using archi_own::native_weights_b70::hc_q8_faster;
using archi_own::native_weights_b70::hc_q8_mode;
using archi_own::native_weights_b70::hc_q8_requested;
using archi_own::native_weights_b70::HcQ8;

/// The canonical tensor names `load_dense_q4` would serve natively from these shards (headers only).
/// A fused attn_qkv_gate contributes both logical names.
template <class Ops>
bool served_names_q4(const std::vector<std::string>& shards, bool include_ple_key, std::set<std::string>& out,
                     std::string& err, int n_layers = dq::kQ4Layers) {
    try {
        for (const auto& path : shards) {
            typename Ops::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                if (!dq::eligible_dense_tensor(tensor.name, (int) tensor.type, include_ple_key, n_layers) ||
                    !Ops::mmvq_supported((int) tensor.type) || tensor.shape.size() != 2)
                    continue;
                if (dq::is_fused_qkv_gate_name(tensor.name)) {
                    out.insert(dq::fused_qkv_name(tensor.name));
                    out.insert(dq::fused_gate_name(tensor.name));
                } else {
                    out.insert(tensor.name);
                }
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

/// The bytes `load_dense_q4` would upload for each layer (< n_layers), and for the shared tensors (PLE).
/// A fused attn_qkv_gate counts qkv_bytes + gate_bytes (= its payload) into its layer.
template <class Ops>
bool layer_bytes_q4(const std::vector<std::string>& shards, bool include_ple_key, int64_t n_layers,
                    std::vector<uint64_t>& per_layer, uint64_t& shared, std::string& err) {
    per_layer.assign((size_t) std::max<int64_t>(n_layers, 0), 0);
    shared = 0;
    const int nl = (int) std::min<int64_t>(n_layers, dq::kQ4Layers);
    try {
        for (const auto& path : shards) {
            typename Ops::GgufFile gguf(path);
            ndp::accumulate_layer_bytes(
                gguf.tensors(), n_layers,
                [include_ple_key, nl](const auto& t) {
                    return !dq::is_fused_qkv_gate_name(t.name) &&
                           dq::eligible_dense_tensor(t.name, (int) t.type, include_ple_key, nl);
                },
                [](int tp) { return Ops::mmvq_supported(tp); },
                [](int tp, int n0, int n1) { return Ops::mmvq_weight_bytes(tp, n0, n1); },
                [](const std::string& nm) { return dl::layer_index_of(nm); },
                per_layer, shared);
            for (const auto& t : gguf.tensors()) {
                if (!dq::is_fused_qkv_gate_name(t.name) || !dq::eligible_dense_tensor(t.name, (int) t.type, include_ple_key, nl) ||
                    !Ops::mmvq_supported((int) t.type) || t.shape.size() != 2)
                    continue;
                const long l = dl::layer_index_of(t.name);
                if (l < 0 || l >= n_layers) continue;
                if (t.shape[0] > (uint64_t) INT_MAX || t.shape[1] != (uint64_t) (dq::kFusedQkvRows + dq::kFusedGateRows)) {
                    err = "native dense: unexpected fused matrix shape " + t.name;
                    return false;
                }
                per_layer[(size_t) l] += Ops::mmvq_weight_bytes((int) t.type, (int) t.shape[0], dq::kFusedQkvRows) +
                                         Ops::mmvq_weight_bytes((int) t.type, (int) t.shape[0], dq::kFusedGateRows);
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

// load_dense_q4: NativeDense::load with the Q4 rules (see the file header).  Everything not marked "Q4" is the base body.
// NativeDense::load: ---- pass 1: validate and plan (no device allocation) ---- pass 2: ONE device arena per kind, then
// the bytes ----.  `ops` provides the GgufFile list (`open_shard`, `shard_count`, `shard_file`), the GPU / kernel calls
// and `check_architecture`; `table_map` is the weight table's name -> WeightRef map.
template <class Ops, class TableMap>
bool load_dense_q4(Ops& ops, DenseMembers& mem, TableMap& table_map, const std::vector<std::string>& shards,
                   std::string& err, bool include_ple_key, int n_layers = dq::kQ4Layers) {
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
                        if (!own_loader && dq::eligible_dense_tensor(tensor.name, (int) tensor.type, include_ple_key, n_layers) &&
                            !dq::is_fused_qkv_gate_name(tensor.name) &&
                            (ops.in_range(tensor.name) || tensor.name.find("ple") != std::string::npos) &&
                            Ops::mmvq_supported((int) tensor.type))
                            Ops::advise_willneed(gguf.tensor_data(tensor), bytes);
                    }, err))
                return false;
            for (const auto& tensor : gguf.tensors()) {
                if (!dq::eligible_dense_tensor(tensor.name, (int) tensor.type, include_ple_key, n_layers)) continue;   // blk.>=n_layers (MTP) is out
                if (!ops.in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (dq::is_fused_qkv_gate_name(tensor.name)) {
                    // Q4 zero-copy split: one fused [ne0, qkv+gate] tensor feeds two logical tensors, as two plans over
                    // contiguous row ranges of the same file bytes (no copy, no requantization, no extra VRAM)
                    if (!seen.insert(tensor.name).second) { err = "native dense: duplicate tensor " + tensor.name; return false; }
                    if (!Ops::mmvq_supported((int) tensor.type)) continue;
                    const std::string qkv_name = dq::fused_qkv_name(tensor.name);
                    const std::string gate_name = dq::fused_gate_name(tensor.name);
                    auto f_qkv = table_map.find(qkv_name);
                    auto f_gate = table_map.find(gate_name);
                    if (f_qkv == table_map.end() || f_gate == table_map.end()) {
                        err = "native dense: tensor absent from canonical table: " +
                              (f_qkv == table_map.end() ? qkv_name : gate_name);
                        return false;
                    }
                    if (!seen.insert(qkv_name).second || !seen.insert(gate_name).second) {
                        err = "native dense: duplicate tensor " + tensor.name + " (split halves also present)"; return false;
                    }
                    auto& ref_qkv = f_qkv->second;
                    auto& ref_gate = f_gate->second;
                    if (ref_qkv.native_data || ref_gate.native_data) { err = "native dense: override already attached"; return false; }
                    if (!ref_qkv.quantized() || !ref_gate.quantized() || tensor.shape.size() != 2 ||
                        ref_qkv.ne0 <= 0 || ref_qkv.ne0 > INT_MAX || ref_qkv.ne1 <= 0 || ref_qkv.ne1 > INT_MAX ||
                        ref_gate.ne0 <= 0 || ref_gate.ne0 > INT_MAX || ref_gate.ne1 <= 0 || ref_gate.ne1 > INT_MAX ||
                        ref_gate.ne0 != ref_qkv.ne0 ||
                        tensor.shape[0] != (uint64_t) ref_qkv.ne0 ||
                        tensor.shape[1] != (uint64_t) ref_qkv.ne1 + (uint64_t) ref_gate.ne1) {
                        err = "native dense: incompatible fused matrix " + tensor.name; return false;
                    }
                    const uint64_t qkv_bytes = Ops::mmvq_weight_bytes((int) tensor.type, (int) ref_qkv.ne0, (int) ref_qkv.ne1);
                    const uint64_t gate_bytes = Ops::mmvq_weight_bytes((int) tensor.type, (int) ref_gate.ne0, (int) ref_gate.ne1);
                    int be = 0, bb = 0;   // the fused tensor's payload from its shape and block geometry
                    const uint64_t payload_bytes =
                        Ops::block_geometry((uint32_t) tensor.type, be, bb) && be > 0 && tensor.shape[0] % (uint64_t) be == 0
                            ? tensor.shape[0] * tensor.shape[1] / (uint64_t) be * (uint64_t) bb
                            : 0;
                    if (qkv_bytes == 0 || gate_bytes == 0 || qkv_bytes + gate_bytes != payload_bytes) {
                        err = "native dense: fused matrix " + tensor.name + ": qkv + gate bytes != tensor payload"; return false;
                    }
                    const uint8_t* fused_src = static_cast<const uint8_t*>(gguf.tensor_data(tensor));
                    const uint64_t fused_off = gguf.data_start() + tensor.offset;
                    struct Half { Ref* ref; const std::string* name; uint64_t bytes, rel; };
                    const Half halves[2] = {{&ref_qkv, &qkv_name, qkv_bytes, 0}, {&ref_gate, &gate_name, gate_bytes, qkv_bytes}};
                    for (const Half& h : halves) {
                        const auto pc = ndp::select_dense_post_op(
                            (int) tensor.type,
                            Ops::q6k_rows_ok((int) h.ref->ne0), Ops::kQ6KRows,
                            Ops::q8_rows_ok((int) h.ref->ne0), Ops::kQ8Rows);
                        dense.push_back(DensePlan{h.ref, pc.type, h.bytes, arena_place(dense_total, h.bytes), seq++, shard_id,
                                                  fused_off + h.rel, fused_src + h.rel,
                                                  (int) h.ref->ne0, (int) h.ref->ne1, pc.post, *h.name});
                        max_in = (std::max)(max_in, (int) h.ref->ne0);
                        total += h.bytes;
                    }
                    continue;
                }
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
            lcfg.unbuffered = !env_on("ARCHI_Q4_BUFFERED_IO", false);   // Post-v1.15.1 Stage 1: zero OS Standby pollution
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
            if (mem.hc_side && archi_own::native_dense_plan_b70::uma_auto_hc_q8()) {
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

}  // namespace archi_own::native_weights_q4
