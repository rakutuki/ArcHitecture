// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include "runtime/env_b70.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace archi_own::expert_source_ext_b70 {

template <typename IoStatsT, typename DecodeGateT, typename StageRingT, typename IoPrefetchQueueT>
struct FileTierState {
    IoStatsT io;
    DecodeGateT gate;
    StageRingT ring;
    IoPrefetchQueueT queue;
};

template <typename DstStatT, typename SrcStatT, typename Fn>
inline bool cgroup_available_bytes_bridge(uint64_t limit, const SrcStatT& stat, uint64_t& bytes, Fn&& fn) {
    const DstStatT s{stat.current, stat.inactive_file, stat.file_dirty, stat.file_writeback, stat.valid, stat.file};
    return fn(limit, s, bytes);
}

template <typename CoreMemT, typename PubMemT, typename Fn>
inline bool host_available_memory_bridge(PubMemT& m, const std::string& meminfo, const std::string& self_cgroup,
                                         const std::string& cgroup_root, Fn&& fn) {
    CoreMemT em;
    const bool ok = fn(em, meminfo, self_cgroup, cgroup_root);
    m.available = em.available;
    m.cgroup_limit = em.cgroup_limit;
    return ok;
}

template <typename ExchangeStorageT, typename RotationOpsT>
inline RotationOpsT make_rotation_ops(ExchangeStorageT* storage) {
    return RotationOpsT{
        storage,
        [](void* ctx) -> bool { return static_cast<const ExchangeStorageT*>(ctx)->active(); },
        [](void* ctx, size_t q, size_t blob_bytes) -> uint8_t* {
            const auto* s = static_cast<const ExchangeStorageT*>(ctx);
            return blob_bytes ? s->spare(q, blob_bytes).host : s->spare(q).host;
        },
        [](void* ctx, size_t index) -> const uint8_t* {
            return static_cast<const ExchangeStorageT*>(ctx)->resident(index).host;
        },
        [](void* ctx, size_t in, size_t out, size_t q, const uint8_t* src, size_t bytes) -> bool {
            return static_cast<ExchangeStorageT*>(ctx)->commit(in, out, q, src, bytes);
        },
        [](void*, const std::vector<uint64_t>& layer_blob_bytes, size_t n, size_t bounce) -> uint64_t {
            return ExchangeStorageT::exchange_bytes_needed(layer_blob_bytes, n, bounce);
        },
        [](void* ctx, const std::vector<uint64_t>& offsets, const std::vector<uint64_t>& sizes, uint8_t* host,
           const uint8_t* device, uint64_t bytes, uint8_t* xhost, const uint8_t* xdevice, uint64_t xtotal, size_t n,
           size_t bounce, std::string& reason) -> bool {
            return static_cast<ExchangeStorageT*>(ctx)->initialize_sized(
                offsets, sizes, host, device, bytes, xhost, xdevice, xtotal, n, bounce, reason);
        },
        [](void* ctx) -> size_t { return static_cast<const ExchangeStorageT*>(ctx)->block_sizes(); },
        [](void* ctx) -> void { static_cast<ExchangeStorageT*>(ctx)->clear(); }
    };
}

template <typename FillT, typename BlobFillT>
inline std::vector<FillT> convert_fills(const BlobFillT* f, size_t n) {
    std::vector<FillT> v;
    v.reserve(n);
    for (size_t i = 0; i < n; ++i) v.push_back(FillT{f[i].v, f[i].layer, f[i].e, f[i].dst});
    return v;
}

inline bool copy_blob_bytes(const uint8_t* src, uint8_t* dst, size_t bytes) {
    if (src == nullptr || dst == nullptr) return false;
    std::memcpy(dst, src, bytes);
    return true;
}

inline bool env_exchange_rotate() {
    const char* v = archi::env::get("ARCHI_EXCHANGE_ROTATE");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline int env_cold_overlap() {
    static const int v = [] {
        const char* e = archi::env::get("ARCHI_COLD_OVERLAP");
        return e == nullptr || e[0] == '\0' ? -1 : (std::strtol(e, nullptr, 10) == 4 ? 4 : 0);
    }();
    return v;
}

inline bool env_dec_batch() {
    static const bool v = [] {
        const char* e = archi::env::get("ARCHI_DEC_BATCH");
        return e == nullptr || std::strtol(e, nullptr, 10) != 0;
    }();
    return v;
}

inline bool env_verify_device_plan() {
    static const bool v = [] {
        const char* e = archi::env::get("ARCHI_VERIFY_DEVICE_PLAN");
        return e != nullptr && std::strtol(e, nullptr, 10) != 0;
    }();
    return v;
}

inline bool env_arena_mmap() {
    static const bool v = [] {
        const char* e = archi::env::get("ARCHI_ARENA_MMAP");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

inline bool env_arena_own_pager() {
    static const bool v = [] {
        const char* e = archi::env::get("ARCHI_ARENA_OWN_PAGER");
        return !(e != nullptr && e[0] == '0');
    }();
    return v;
}

inline bool env_arena_host_usm() {
    static const bool v = [] {
        const char* e = archi::env::get("ARCHI_ARENA_HOST_USM");
        return e != nullptr && *e == '1';
    }();
    return v;
}

inline void pool_trace_log(int64_t layer, const char* what, long long a) {
    static const bool ptrace = archi::env::get("ARCHI_POOL_TRACE") != nullptr;
    if (ptrace) {
        std::fprintf(stderr, "pool trace: layer %lld %s %lld\n", (long long) layer, what, a);
        std::fflush(stderr);
    }
}

template <typename CoreT>
inline uint64_t file_pinned_bytes(const CoreT& core) {
    return core.pinned() ? core.pin_limit() : 0;
}

template <typename CoreT>
inline bool file_resident_locked(const CoreT& core, uint64_t complement_locked) {
    return complement_locked == core.bytes() || core.pinned();
}

inline bool file_registered_on(const std::vector<std::pair<int, std::vector<void*>>>& stage_reg, int device) {
    for (const auto& o : stage_reg)
        if (o.first == device) return true;
    return false;
}

template <typename CoreT, typename Ops>
inline bool file_register_on(const CoreT& core, void* complement_arena,
                             std::vector<std::pair<int, std::vector<void*>>>& stage_reg, int device, const Ops& ops,
                             std::string& err) {
    if (file_registered_on(stage_reg, device) || (!core.ready() && core.exchange_base() == nullptr)) return true;
    std::vector<std::pair<void*, size_t>> blocks;
    if (!core.chunks().empty())
        for (const auto& c : core.chunks()) blocks.emplace_back(c.host, (size_t) (c.end - c.start));
    else if (complement_arena != nullptr && core.bytes() > 0)
        blocks.emplace_back(complement_arena, (size_t) core.bytes());
    if (core.exchange_base() != nullptr && core.exchange_capacity() > 0)
        blocks.emplace_back(core.exchange_base(), (size_t) core.exchange_capacity() * (size_t) core.exchange_blob());
    std::vector<void*> regs;
    for (const auto& [p, n] : blocks) {
        if (!ops.host_register_on(device, p, n)) {
            for (void* r : regs) ops.host_unregister_on(device, r);
            err = std::string("registering the RAM copy on GPU ") + std::to_string(device) + ": " + ops.gpu_error();
            return false;
        }
        regs.push_back(p);
    }
    stage_reg.emplace_back(device, std::move(regs));
    return true;
}

template <typename CoreT, typename Ops>
inline void file_close_complement(CoreT& core, void*& complement_arena, uint64_t& complement_lock_off,
                                  uint64_t& complement_locked, int64_t& complement_lent_slots,
                                  std::vector<std::pair<int, std::vector<void*>>>& stage_reg,
                                  std::vector<std::pair<std::string, std::string>>& inputs, const Ops& ops) {
    if (complement_arena || !core.chunks().empty() || core.exchange_base()) (void) ops.device_sync();
    for (auto& s : stage_reg) ops.unregister_stage(s.first, s.second);
    stage_reg.clear();
    inputs.clear();
    if (!core.chunks().empty()) {
        for (const auto& c : core.chunks()) ops.gpu_free(c.host);
    } else if (complement_arena != nullptr) {
        if (core.pinned() && !core.partial()) {
            ops.gpu_free(complement_arena);
        } else {
            if (core.partial()) ops.host_unregister(complement_arena);
            if (complement_locked > 0)
                ops.unlock_resident(static_cast<uint8_t*>(complement_arena) + complement_lock_off, complement_locked);
            std::free(complement_arena);
        }
    }
    core.clear_exchanges();
    core.clear_copy();
    complement_arena = nullptr;
    complement_lock_off = 0;
    complement_locked = 0;
    complement_lent_slots = 0;
}

template <typename CacheT>
inline bool collect_cache_complement_pairs(const CacheT& cache, int64_t n_layers, int64_t n_expert,
                                           int32_t not_resident,
                                           std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
                                           std::vector<int32_t>& pair_slot, std::string& err) {
    err.clear();
    if (!cache.valid()) {
        err = "FileExpertSource: the GPU expert cache is not open";
        return false;
    }
    if (cache.fills() != cache.resident()) {
        err = "FileExpertSource: the GPU expert cache is not fully filled";
        return false;
    }
    primary_gpu_pairs.clear();
    pair_slot.clear();
    primary_gpu_pairs.reserve((size_t) cache.resident());
    pair_slot.reserve((size_t) cache.resident());
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const int32_t slot = cache.slot_of(layer, expert);
            if (slot == not_resident) continue;
            primary_gpu_pairs.emplace_back((int32_t) layer, (int32_t) expert);
            pair_slot.push_back(slot);
        }
    }
    return true;
}

template <typename PinArgsT>
inline PinArgsT make_pin_args(int64_t n_slots, const std::vector<std::pair<int32_t, int32_t>>& primary,
                              const std::vector<int32_t>& pair_slot, int pin_mode,
                              const std::vector<std::pair<int32_t, int32_t>>& additional, int64_t lend_from_slot,
                              uint64_t headroom_bytes, uint64_t budget_bytes,
                              const std::vector<std::pair<int32_t, int32_t>>* rank,
                              const std::vector<std::vector<std::pair<int32_t, int32_t>>>& stage_lend_regions) {
    PinArgsT a;
    a.n_slots = n_slots;
    a.primary = &primary;
    a.pair_slot = &pair_slot;
    a.pin_mode = pin_mode;
    a.additional = &additional;
    a.lend_from_slot = lend_from_slot;
    a.headroom_bytes = headroom_bytes;
    a.budget_bytes = budget_bytes;
    a.rank = rank;
    a.stage_lend_regions = &stage_lend_regions;
    return a;
}

template <typename CoreT, typename FillT, typename GpuOpsT, typename CopyFn, typename ReadDirectFn, typename AdviseFn>
struct PinComplementEnv {
    CoreT& core;
    void*& complement_arena;
    uint64_t& complement_locked;
    uint64_t& complement_lock_off;
    int64_t& complement_lent_slots;
    const uint8_t* base_v;
    int64_t n_layers_v;
    int64_t n_expert_v;
    uint64_t mapped_bytes_v;
    int fd_v;
    bool direct_v;
    bool gguf_in_place_v;
    const std::vector<uint64_t>& layer_offsets_v;
    const std::vector<uint64_t>& layer_blob_bytes_v;
    GpuOpsT gpu;
    CopyFn copy_fn;
    ReadDirectFn read_direct_fn;
    AdviseFn advise_fn;

    bool mapped() const { return base_v != nullptr; }
    bool ready() const { return core.ready(); }
    int64_t n_layers() const { return n_layers_v; }
    int64_t n_expert() const { return n_expert_v; }
    const std::vector<uint64_t>& layer_blob_bytes() const { return layer_blob_bytes_v; }
    bool device_sync() const { return gpu.device_sync(); }
    std::string gpu_error() const { return gpu.gpu_error(); }
    bool alloc_host(void** p, size_t n) const { return gpu.alloc_host(nullptr, p, n); }
    bool device_pointer(void** dev, void* host) const { return gpu.device_pointer(nullptr, dev, host); }
    void free_host(void* p) const { gpu.gpu_free(p); }
    void host_unregister(void* p) const { gpu.host_unregister(p); }
    void unlock_resident(uint8_t* p, uint64_t n) const { gpu.unlock_resident(p, n); }
    bool copy_from_files(int64_t l, int64_t e, uint8_t* dst) const { return copy_fn(l, e, dst); }
    bool direct() const { return direct_v; }
    template <typename BlobFillT>
    bool read_direct(const BlobFillT* f, size_t n) const {
        const auto v = convert_fills<FillT>(f, n);
        return read_direct_fn(v.data(), n);
    }
    void advise(const std::pair<int32_t, int32_t>* p, int64_t n) const { advise_fn(p, n); }
    bool gguf_in_place() const { return gguf_in_place_v; }
    const uint8_t* base() const { return base_v; }
    uint64_t mapped_bytes() const { return mapped_bytes_v; }
    int fd() const { return fd_v; }
    uint64_t layer_offset(int64_t l) const { return layer_offsets_v[(size_t) l]; }
    uint64_t resident_bytes() const { return core.bytes(); }
    uint64_t pinned_bytes() const { return file_pinned_bytes(core); }
    template <typename OutcomeT>
    void commit(OutcomeT&& o) const {
        complement_arena = o.arena;
        core.set_geometry(n_layers_v, n_expert_v, layer_blob_bytes_v);
        core.set_copy(std::move(o.offsets), (uint8_t*) o.host, o.device, o.bytes, std::move(o.chunks), o.pinned,
                      o.partial, o.pin_limit);
        core.set_ready(true);
        complement_locked = o.locked;
        complement_lock_off = o.lock_off;
        complement_lent_slots = o.lent_slots;
    }
};

template <typename FillT, typename CoreT, typename GpuOpsT, typename CopyFn, typename ReadDirectFn, typename AdviseFn>
inline PinComplementEnv<CoreT, FillT, std::decay_t<GpuOpsT>, std::decay_t<CopyFn>, std::decay_t<ReadDirectFn>,
                        std::decay_t<AdviseFn>>
make_pin_complement_env(CoreT& core, void*& complement_arena, uint64_t& complement_locked,
                        uint64_t& complement_lock_off, int64_t& complement_lent_slots, const uint8_t* base_v,
                        int64_t n_layers_v, int64_t n_expert_v, uint64_t mapped_bytes_v, int fd_v, bool direct_v,
                        bool gguf_in_place_v, const std::vector<uint64_t>& layer_offsets_v,
                        const std::vector<uint64_t>& layer_blob_bytes_v, GpuOpsT&& gpu, CopyFn&& copy_fn,
                        ReadDirectFn&& read_direct_fn, AdviseFn&& advise_fn) {
    return {core,
            complement_arena,
            complement_locked,
            complement_lock_off,
            complement_lent_slots,
            base_v,
            n_layers_v,
            n_expert_v,
            mapped_bytes_v,
            fd_v,
            direct_v,
            gguf_in_place_v,
            layer_offsets_v,
            layer_blob_bytes_v,
            std::forward<GpuOpsT>(gpu),
            std::forward<CopyFn>(copy_fn),
            std::forward<ReadDirectFn>(read_direct_fn),
            std::forward<AdviseFn>(advise_fn)};
}

template <typename CoreT, typename CopyFn>
inline bool file_replace_resident(CoreT& core, int64_t layer, int64_t in, int64_t out,
                                  const std::vector<uint64_t>& layer_blob_bytes, std::atomic<uint64_t>& file_us,
                                  std::atomic<uint64_t>& file_read_bytes, CopyFn&& copy_fn) {
    struct Ctx {
        const std::vector<uint64_t>& layer_blob_bytes;
        std::atomic<uint64_t>& file_us;
        std::atomic<uint64_t>& file_read_bytes;
        CopyFn& copy_fn;
    } ctx{layer_blob_bytes, file_us, file_read_bytes, copy_fn};
    auto read_fn = [](void* p, int64_t l, int64_t e, uint8_t* dst) -> bool {
        auto* c = static_cast<Ctx*>(p);
        const auto t0 = std::chrono::steady_clock::now();
        if (!c->copy_fn(l, e, dst)) return false;
        c->file_us.fetch_add(
            (uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
            std::memory_order_relaxed);
        c->file_read_bytes.fetch_add(c->layer_blob_bytes[(size_t) l], std::memory_order_relaxed);
        return true;
    };
    return core.replace_resident(layer, in, out, read_fn, &ctx);
}

template <typename CoreT, typename ExchangeStorageT>
inline bool file_pinned(const CoreT& core, const ExchangeStorageT& exchange_storage, int64_t n_layers,
                        int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes, uint64_t no_complement,
                        int64_t layer, int64_t expert) {
    if (!core.ready() || !core.pinned() || core.host() == nullptr || layer < 0 || expert < 0 || layer >= n_layers ||
        expert >= n_expert)
        return false;
    const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
    if (exchange_storage.active()) return exchange_storage.resident(index).host != nullptr;
    const auto& offsets = core.offsets();
    if (index >= offsets.size() || offsets[index] == no_complement) return false;
    return !core.partial() || offsets[index] + layer_blob_bytes[(size_t) layer] <= core.pin_limit();
}

template <typename CoreT, typename ExchangeStorageT>
inline const uint8_t* file_device_alias(const CoreT& core, const ExchangeStorageT& exchange_storage, int64_t n_layers,
                                        int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
                                        uint64_t no_complement, int64_t layer, int64_t expert) {
    if (!file_pinned(core, exchange_storage, n_layers, n_expert, layer_blob_bytes, no_complement, layer, expert) ||
        core.device() == nullptr)
        return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
    if (exchange_storage.active()) return exchange_storage.resident(index).device;
    const auto& chunks = core.chunks();
    const auto& offsets = core.offsets();
    if (!chunks.empty()) {
        const uint64_t off = offsets[index];
        const auto& c = *CoreT::chunk_of(chunks, off);
        return c.device + (size_t) (off - c.start);
    }
    return core.device() + (size_t) offsets[index];
}

template <typename CoreT, typename ExchangeStorageT>
inline bool file_pcie_layer(const CoreT& core, const ExchangeStorageT& exchange_storage, int64_t n_layers,
                            int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes, uint64_t no_complement,
                            int64_t layer) {
    if (core.ready() && core.pinned() && core.device() != nullptr) return layer >= 0 && layer < n_layers;
    return file_device_alias(core, exchange_storage, n_layers, n_expert, layer_blob_bytes, no_complement, layer, 0) !=
           nullptr;
}

template <typename CoreT, typename OpsT, typename SourceT>
inline bool router_lookahead_start(void*& core_ptr, std::vector<std::vector<uint16_t>>&& routers, int64_t n_embd,
                                   int64_t n_expert, int k, SourceT* src, int depth, bool (*avx2_ok)(void*),
                                   void (*dot)(const uint16_t*, int, int, const float*, int, float*, void*),
                                   std::string& err) {
    if (src == nullptr) {
        err = "RouterLookahead: the expert source does not warm";
        return false;
    }
    if (core_ptr == nullptr) core_ptr = new CoreT;
    const OpsT ops{avx2_ok,
                   dot,
                   [](void* ctx) -> bool { return static_cast<SourceT*>(ctx)->warms(); },
                   [](void* ctx) -> bool { return static_cast<SourceT*>(ctx)->read_ahead_open(); },
                   [](int64_t layer, const int64_t* experts, int64_t n, void* ctx) -> void {
                       static_cast<SourceT*>(ctx)->warm(layer, experts, n);
                   },
                   src};
    return static_cast<CoreT*>(core_ptr)->start(std::move(routers), n_embd, n_expert, k, ops, err, depth);
}

template <typename CoreT>
inline void router_lookahead_set_depth(void* core_ptr, int& depth_out, int d) {
    depth_out = d < 1 ? 1 : d > 4 ? 4 : d;
    if (core_ptr != nullptr) static_cast<CoreT*>(core_ptr)->set_depth(depth_out);
}

template <typename ExpertJobMultiT, typename CpuCalJobT>
inline void fill_cal_jobs(ExpertJobMultiT* ej, const CpuCalJobT* jobs, int k) {
    for (int j = 0; j < k; ++j) {
        ej[j] = ExpertJobMultiT{};
        ej[j].blob = jobs[j].blob;
        ej[j].nt = jobs[j].nt;
        ej[j].nact[0] = jobs[j].nact;
        ej[j].out[0] = jobs[j].out;
    }
}

template <typename LayoutT, typename GgufFileFn>
inline void record_model_inputs(std::vector<std::pair<std::string, std::string>>& inputs,
                                const std::string& pack_experts, const std::string& gguf, const LayoutT& lay,
                                bool from_gguf, GgufFileFn&& gguf_file_fn) {
    static const char* roles[3] = {"gate", "up", "down"};
    inputs.clear();
    if (!from_gguf) {
        inputs.push_back({"pack experts.bin", pack_experts});
        return;
    }
    for (int64_t l = 0; l < lay.n_layers; ++l)
        for (int r = 0; r < 3; ++r)
            inputs.push_back(
                {"expert blk." + std::to_string(lay.block_of(l)) + ".ffn_" + roles[r], gguf_file_fn(gguf, lay, l, r)});
}

template <typename PackHashInputT, typename LayoutT>
inline PackHashInputT build_pack_hash_input(const std::string& pack_dir, const std::string& experts_path,
                                            const std::string& gguf, const LayoutT& lay) {
    PackHashInputT in;
    in.pack_dir = pack_dir;
    in.experts_path = experts_path;
    in.gguf = gguf;
    in.n_layers = lay.n_layers;
    in.n_expert = lay.n_expert;
    in.total = lay.total;
    in.max_blob = lay.max_blob;
    in.native = lay.native;
    in.gguf_file = lay.gguf_file;
    return in;
}

template <typename GgufModelT, typename TensorFactsT, typename NativeFmtT, typename LayoutT, typename PayloadFn,
          typename NativeFmtFn, typename SetLayoutFn>
struct GgufLayoutEnvAdapter {
    const GgufModelT& model;
    PayloadFn payload_fn;
    NativeFmtFn native_fmt_fn;
    SetLayoutFn set_layout_fn;

    bool hadamard() const { return model.shard(0).metadata().count("prism.hadamard.version") != 0; }
    bool tensor(const std::string& name, TensorFactsT& t) const {
        size_t shard = 0;
        const auto* ti = model.find(name, &shard);
        if (ti == nullptr) return false;
        t.found = true;
        t.type = (uint64_t) ti->type;
        t.shape = ti->shape;
        t.in_bounds = model.in_bounds(*ti, shard);
        const auto& file = model.shard(shard);
        t.file_offset = file.data_start() + ti->offset;
        const std::string& path = file.path();
        const size_t cut = path.find_last_of("/\\");
        t.file_name = cut == std::string::npos ? path : path.substr(cut + 1);
        return true;
    }
    uint64_t payload_bytes(const std::string& name) const {
        size_t shard = 0;
        return payload_fn(*model.find(name, &shard));
    }
    bool native_fmt(int gate_type, int down_type, int64_t n_embd, int64_t n_ff, NativeFmtT& f, std::string& err,
                    int up_type) const {
        return native_fmt_fn(gate_type, down_type, n_embd, n_ff, f, err, up_type);
    }
    void set_layout(const LayoutT& L) const { set_layout_fn(L); }
};

template <typename GgufModelT, typename TensorFactsT, typename NativeFmtT, typename LayoutT, typename GeomOkFn,
          typename BuildFn, typename PayloadFn, typename NativeFmtFn, typename SetLayoutFn>
inline bool run_expert_layout_from_gguf(const std::string& gguf, const std::vector<int64_t>& moe_blocks,
                                        int64_t n_expert, int64_t n_embd, int64_t n_ff, GeomOkFn&& geom_ok_fn,
                                        BuildFn&& build_fn, PayloadFn&& payload_fn, NativeFmtFn&& native_fmt_fn,
                                        SetLayoutFn&& set_layout_fn, std::string& err) {
    if (!geom_ok_fn(moe_blocks, n_expert, n_embd, n_ff, err)) return false;
    try {
        const GgufModelT model = GgufModelT::open(gguf);
        const GgufLayoutEnvAdapter<GgufModelT, TensorFactsT, NativeFmtT, LayoutT, std::decay_t<PayloadFn>,
                                   std::decay_t<NativeFmtFn>, std::decay_t<SetLayoutFn>>
            env{model, std::forward<PayloadFn>(payload_fn), std::forward<NativeFmtFn>(native_fmt_fn),
                std::forward<SetLayoutFn>(set_layout_fn)};
        return build_fn(env, moe_blocks, n_expert, n_embd, n_ff, err);
    } catch (const std::exception& e) {
        err = std::string("experts from the GGUF: ") + e.what();
        return false;
    }
}

template <typename GgufFileT, typename ProbeT, typename LayoutT, typename CheckFn, typename PayloadBytesFn>
inline bool check_experts_gguf_cached(const std::string& gguf, const LayoutT& lay, CheckFn&& check_fn,
                                      PayloadBytesFn&& payload_bytes_fn, std::string& err) {
    std::map<std::string, std::unique_ptr<GgufFileT>> files;
    return check_fn(
        gguf, lay,
        [&files, &payload_bytes_fn](const std::string& path, const std::string& name, ProbeT& p) {
            auto& f = files[path];
            if (!f) f = std::make_unique<GgufFileT>(path);
            p.data_start = f->data_start();
            p.file_size = f->file_size();
            const auto* t = f->find(name);
            if (t == nullptr) return;
            p.found = true;
            p.type = t->type;
            p.type_name = t->type_name();
            p.shape = t->shape;
            p.payload_bytes = payload_bytes_fn(*t);
            p.offset = t->offset;
        },
        err);
}

template <typename LoadStatsT, typename LoadResultT, typename LayoutT>
inline LoadStatsT gguf_load_result_to_stats(const LoadResultT& r, const LayoutT& lay) {
    LoadStatsT st;
    st.layers = (uint64_t) lay.n_layers;
    if (!r.ok) {
        st.seconds = -1.0;
        st.ok = false;
        st.error = "short read or unreadable shard while reading the experts from the GGUF";
        return st;
    }
    st.bytes = lay.total;
    st.seconds = r.seconds;
    return st;
}

template <typename LayoutT>
inline std::vector<uint8_t*> build_layer_dst_ptrs(uint8_t* dst, const LayoutT& lay) {
    std::vector<uint8_t*> layers;
    layers.reserve((size_t) lay.n_layers);
    for (int64_t l = 0; l < lay.n_layers; ++l) layers.push_back(dst + lay.layer_offset(l));
    return layers;
}

template <typename ArenaT, typename LoadStatsT, typename PackHashFn, typename DevPtrFn, typename LoadFn>
struct ArenaOpenEnvAdapter {
    using Stats = LoadStatsT;
    PackHashFn pack_hash_fn;
    DevPtrFn dev_ptr_fn;
    LoadFn load_fn;

    static ArenaT* A(void* p) { return static_cast<ArenaT*>(p); }
    bool pack_hash(uint64_t& h, std::string& e) const { return pack_hash_fn(h, e); }
    void* new_arena(uint64_t bytes, const std::vector<uint64_t>& bounds, uint64_t blob, bool host_usm,
                    const std::vector<uint64_t>& cuts, const std::string& shared_file, uint64_t hash) const {
        return shared_file.empty() ? new ArenaT(bytes, bounds, blob, host_usm, cuts)
                                   : new ArenaT(bytes, bounds, 0, shared_file, hash, cuts);
    }
    void* new_arena_usm(uint64_t bytes, const std::vector<uint64_t>& bounds, uint64_t blob) const {
        return new ArenaT(bytes, bounds, blob, /*host_usm=*/true);
    }
    bool arena_valid(void* p) const { return A(p)->valid(); }
    void delete_arena(void* p) const { delete A(p); }
    uint8_t* arena_at(void* p, uint64_t off) const { return A(p)->at(off); }
    const uint8_t* arena_data(void* p) const { return A(p)->data(); }
    bool begin_shared_population(void* p) const { return A(p)->begin_shared_population(); }
    void publish_shared(void* p) const { A(p)->publish_shared(); }
    uint64_t registered_bytes(void* p) const { return A(p)->registered_bytes; }
    uint64_t slice_bytes(void* p) const { return A(p)->slice_bytes; }
    bool has_layer_base(void* p) const { return !A(p)->layer_base.empty(); }
    std::vector<uint64_t> slice_starts(void* p) const { return A(p)->slice_starts; }
    std::string arena_note(void* p) const { return A(p)->note; }
    bool device_pointer(void** d, void* h) const { return dev_ptr_fn(d, h); }
    LoadStatsT load(void* p, bool from_gguf, const std::vector<uint8_t*>& ldst, const std::vector<uint64_t>& loff,
                    const std::vector<uint64_t>& lbytes, int th) const {
        return load_fn(p, from_gguf, ldst, loff, lbytes, th);
    }
};

template <typename ArenaT, typename LoadStatsT, typename PackHashFn, typename DevPtrFn, typename LoadFn>
inline ArenaOpenEnvAdapter<ArenaT, LoadStatsT, std::decay_t<PackHashFn>, std::decay_t<DevPtrFn>, std::decay_t<LoadFn>>
make_arena_open_env(PackHashFn&& pack_hash_fn, DevPtrFn&& dev_ptr_fn, LoadFn&& load_fn) {
    return {std::forward<PackHashFn>(pack_hash_fn), std::forward<DevPtrFn>(dev_ptr_fn), std::forward<LoadFn>(load_fn)};
}

template <typename ArenaOpenArgsT>
inline ArenaOpenArgsT make_arena_open_args(const std::string& pack_dir, const std::string& path,
                                           const std::string& gguf, const std::string& shared_arena_file,
                                           int64_t n_layers, int64_t n_expert, int threads) {
    ArenaOpenArgsT a;
    a.pack_dir = pack_dir;
    a.path = path;
    a.gguf = gguf;
    a.shared_arena_file = shared_arena_file;
    a.n_layers = n_layers;
    a.n_expert = n_expert;
    a.threads = threads;
    a.arena_mmap = env_arena_mmap();
    a.own_pager_on = env_arena_own_pager();
    a.host_usm = env_arena_host_usm();
    return a;
}

template <typename ArenaOpenedT>
inline bool apply_arena_opened(bool ok, ArenaOpenedT& r, std::string& ram_warning, void*& map, uint64_t& map_bytes,
                               void*& own_pager, void*& arena, const uint8_t*& base, uint64_t& pinned_bytes,
                               std::vector<const uint8_t*>& dev_slice, uint64_t& slice_bytes, int64_t& blobs,
                               int64_t& n_expert, int64_t& reads, std::string& note, double& gib_per_s,
                               double& load_seconds, double& load_read_s, double& load_copy_s) {
    if (r.touch_ram_warning) ram_warning = std::move(r.ram_warning);
    if (!ok) return false;
    map = r.map;
    map_bytes = r.map_bytes;
    own_pager = r.own_pager;
    arena = r.arena;
    base = r.base;
    pinned_bytes = r.pinned_bytes;
    dev_slice = std::move(r.dev_slice);
    slice_bytes = r.slice_bytes;
    blobs = r.blobs;
    n_expert = r.n_expert;
    reads = 0;
    note = std::move(r.note);
    gib_per_s = r.gib_per_s;
    load_seconds = r.load_seconds;
    load_read_s = r.load_read_s;
    load_copy_s = r.load_copy_s;
    return true;
}

template <typename ArenaT>
struct ArenaPtrOps {
    const uint8_t* arena_at(void* a, uint64_t off) const { return static_cast<const ArenaT*>(a)->at(off); }
    void delete_arena(void* a) const { delete static_cast<ArenaT*>(a); }
};

template <typename ArenaT, typename RamFn, typename DevPtrFn>
inline bool arena_make_kernel_readable(ArenaT* arena, uint64_t max_blob, const uint8_t*& base, uint64_t& pinned_bytes,
                                       uint64_t& slice_bytes, std::vector<const uint8_t*>& dev_slice,
                                       std::string& note, RamFn&& ram_fn, DevPtrFn&& device_pointer, std::string& err) {
    if (!dev_slice.empty()) return true;
    if (arena == nullptr) {
        err = "the arena is a file mapping";
        return false;
    }
    if (!arena->to_host_usm(max_blob, err, ram_fn)) return false;
    base = arena->data();
    pinned_bytes = arena->registered_bytes;
    slice_bytes = arena->slice_bytes;
    for (uint64_t off : arena->slice_starts) {
        void* d = nullptr;
        if (!device_pointer(&d, (void*) arena->at(off))) {
            dev_slice.clear();
            err = "the host USM blocks have no device address";
            return false;
        }
        dev_slice.push_back(static_cast<const uint8_t*>(d));
    }
    note = arena->note;
    return true;
}

template <typename PagerT>
inline bool pager_apply_host_pin_budget(void* own_pager,
                                        const std::vector<std::pair<int32_t, int32_t>>& ranked_non_vram,
                                        uint64_t budget_bytes, uint64_t min_os_headroom_bytes, uint64_t& locked_out,
                                        std::string& summary_out, bool async_mode) {
    if (own_pager == nullptr) {
        locked_out = 0;
        summary_out = "the arena is not the own pager";
        return false;
    }
    return static_cast<PagerT*>(own_pager)->apply_host_pin_budget(
        ranked_non_vram, budget_bytes, min_os_headroom_bytes, locked_out, summary_out, async_mode);
}

template <typename PagerT>
inline const std::string& pager_arena_file_path(const void* own_pager) {
    static const std::string none;
    return own_pager != nullptr ? static_cast<const PagerT*>(own_pager)->arena_file_path() : none;
}

template <typename PagerT>
inline uint64_t pager_mapped_bytes(const void* own_pager) {
    return own_pager != nullptr ? static_cast<const PagerT*>(own_pager)->mapped_bytes() : 0;
}

template <typename PagerT>
inline void pager_set_host_pin_paused(void* own_pager, bool paused) {
    if (own_pager != nullptr) static_cast<PagerT*>(own_pager)->set_host_pin_paused(paused);
}

template <typename PagerT>
inline uint64_t pager_total_locked_bytes(const void* own_pager) {
    return own_pager != nullptr ? static_cast<const PagerT*>(own_pager)->total_locked_bytes() : 0;
}

template <typename PagerT>
inline uint64_t pager_yield_cold_locked_bytes(void* own_pager, uint64_t target_bytes) {
    return own_pager != nullptr ? static_cast<PagerT*>(own_pager)->yield_cold_locked_bytes(target_bytes) : 0;
}

template <typename PagerT>
inline bool pager_advise_pairs(const void* own_pager, const std::pair<int32_t, int32_t>* pairs, int64_t n) {
    return own_pager != nullptr && static_cast<const PagerT*>(own_pager)->advise_pairs(pairs, n);
}

}  // namespace archi_own::expert_source_ext_b70
