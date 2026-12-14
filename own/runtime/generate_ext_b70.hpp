// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/generate_ext_b70.hpp - ArcHitecture Phase 16 Wave 2 (Track H2-C2):
// host utility, diagnostic, and adapter helpers extracted from `generate` (zero strata/, zero SYCL).
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "runtime/adapt_tier_b70.hpp"
#include "runtime/cli_bench_diag_b70.hpp"
#include "runtime/kv_grow_b70.hpp"
#include "runtime/serve_loop_b70.hpp"
#include "runtime/watchdog_b70.hpp"

namespace archi_own::generate_ext_b70 {

// A dump file closed on whichever return leaves the function that opened it.
struct CloseFile {
    void operator()(std::FILE* f) const { std::fclose(f); }
};
using DumpFile = std::unique_ptr<std::FILE, CloseFile>;
using Clock = std::chrono::steady_clock;

// " (N MiB of M MiB VRAM free on this GPU)" for an allocation's failure message.
template <class MemInfoFn>
inline std::string vram_free_note(MemInfoFn&& mem_info) {
    size_t free_b = 0, total_b = 0;
    if (!mem_info(&free_b, &total_b)) return {};
    char buf[96];
    std::snprintf(buf, sizeof buf, " (%llu MiB of %llu MiB VRAM free on this GPU)",
                  static_cast<unsigned long long>(free_b >> 20),
                  static_cast<unsigned long long>(total_b >> 20));
    return buf;
}

// Lent slots are refilled with queued copies and one wait; ARCHI_REFILL_BLOCKING=1 waits on each.
inline bool refill_blocking() {
    static const bool v = archi::env::get("ARCHI_REFILL_BLOCKING") != nullptr;
    return v;
}

// --pipeline-windows: ARCHI_PIPELINE_* test/tuning variables are read only with ARCHI_PIPELINE_DEBUG=1.
inline const char* pipe_dbg_env(const char* name) {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_PIPELINE_DEBUG");
        return v != nullptr && v[0] != 0 && v[0] != '0';
    }();
    return on ? archi::env::get(name) : nullptr;
}

// A blob for an asynchronous/queued copy: source pointer directly, or a copy into `tmp` for transient sources.
template <class Src, class MaxBlobFn>
inline const uint8_t* blob_to_copy(Src* src, int64_t layer, int64_t expert, std::vector<uint8_t>& tmp,
                                   MaxBlobFn&& max_blob) {
    if (!src->transient(layer, expert)) return src->blob(layer, expert);
    tmp.resize(static_cast<size_t>(max_blob()));
    return src->copy_blob(layer, expert, tmp.data()) ? tmp.data() : nullptr;
}

// --lookup-chain: the context's last tokens for the draft sources (at most 64), pending drafts last.
template <class SuffixDrafter>
inline int chain_tail(const SuffixDrafter& sfx, const int32_t* pending, int n_pending, std::vector<int32_t>& tail) {
    const std::vector<int32_t>& h = sfx.history();
    const int keep = std::max(0, std::min(static_cast<int>(h.size()), 64 - n_pending));
    tail.assign(h.end() - keep, h.end());
    tail.insert(tail.end(), pending, pending + n_pending);
    return static_cast<int>(tail.size());
}

// --lookup-chain: keep registered extra draft sources in sync with committed context.
template <class Sources>
inline void extra_sources_reset(Sources&& sources) {
    for (auto& src : sources) src->reset();
}

template <class Sources>
inline void extra_sources_append(Sources&& sources, const int32_t* t, size_t n) {
    for (auto& src : sources) src->append(t, n);
}

// RAM guard diagnostic note: "N MiB available, source <name>".
template <class OptReading, class SourceNameFn>
inline std::string ram_note(const OptReading& mem, SourceNameFn&& source_name) {
    if (!mem) return "RAM telemetry unavailable";
    return std::to_string(mem->available >> 20) + " MiB available, source " + source_name(mem->source);
}

// Format current progress stage text for watchdog diagnostics.
template <class Progress>
inline std::string stage_text(const Progress& p) {
    return archi_own::watchdog_b70::format_stage_text(p.where.load(), p.detail.load(), p.chunk.load());
}

// Pipelined-window diagnostic state and printer.
template <class Verifier>
struct PlDiagT {
    Verifier* v[2][2] = {};
    std::atomic<int> a_seq{0}, a_bits{0}, b_bits{0}, d_bits{0}, chain_kind{0}, doomed{0}, ending{0}, chain_live{0};
    std::atomic<long long> iters{0};
};

template <class Verifier>
inline void pl_diag_print(std::FILE* f, PlDiagT<Verifier>& d) {
    archi_own::watchdog_b70::print_pipeline_diag_header(
        f, {d.iters.load(), d.a_seq.load(), d.a_bits.load(), d.b_bits.load(), d.d_bits.load(),
            d.chain_kind.load(), d.chain_live.load(), d.doomed.load(), d.ending.load()});
    const char* names[2][2] = {{"stage 0 even", "stage 0 odd"}, {"stage 1 even", "stage 1 odd"}};
    for (int st = 0; st < 2; ++st)
        for (int par = 0; par < 2; ++par)
            if (d.v[st][par] != nullptr) d.v[st][par]->diag_pipelined(f, names[st][par]);
}

// --adapt-async background job thread affinity initialization and typed wrapper.
template <class Ops>
inline void job_thread_init(int cpu, bool env_given) {
    if (cpu >= 0) Ops::pin_current_thread(cpu);
    if (env_given) Ops::note_owned_thread();
    else Ops::aux_pin_current_thread();
}

template <class Ops>
class JobThreadT : public archi_own::serve_loop_b70::JobThread {
public:
    JobThreadT() : archi_own::serve_loop_b70::JobThread(&init, nullptr) {}
private:
    static void init(void*, int cpu, bool env_given) { job_thread_init<Ops>(cpu, env_given); }
};

// Check whether expert layout allows adaptive window cutting.
template <class Layout, class CanonFn>
inline bool adapt_layout_cuts_windows(const Layout& lay, CanonFn&& canon_layer) {
    if (!lay.native || lay.fmt.empty()) return true;
    const auto trellis = [](int t) { return t == 144 || t == 145 || t == 146; };
    for (const auto& f : lay.fmt)
        if ((f.had_gu || !canon_layer(f)) && !trellis(f.gu_type)) return true;
    return false;
}

template <class LayoutFn, class CanonFn>
inline bool adapt_cuts_windows(LayoutFn&& get_layout, CanonFn&& canon_layer) {
    struct Ctx {
        LayoutFn& get_layout;
        CanonFn& canon_layer;
    } ctx{get_layout, canon_layer};
    return archi_own::serve_loop_b70::adapt_cuts_windows(
        [](void* p) -> bool {
            auto* c = static_cast<Ctx*>(p);
            return adapt_layout_cuts_windows(c->get_layout(), c->canon_layer);
        },
        &ctx);
}

inline uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

template <class Sizes, class Geom, class Fn>
inline Sizes conv_state_sizes(const Geom& g, Fn&& fn) {
    Sizes z;
    std::string error;
    fn(g, z, error);
    return z;
}

template <class Ckpt, class SessionState, class Geom, class Fn>
inline bool checkpoint_io(const char* what, Ckpt&& c, SessionState&& ss, const Geom& g, Fn&& fn) {
    std::string error;
    if (fn(c, ss, g, error)) return true;
    std::fprintf(stderr, "architec serve: checkpoint %s: %s\n", what, error.c_str());
    return false;
}

// Control vector GGUF file adapter for own/runtime/kv_grow_b70.hpp.
template <class GgufFile>
inline archi_own::kv_grow_b70::ControlVecFileOps make_control_vec_file_ops() {
    namespace kvb = archi_own::kv_grow_b70;
    kvb::ControlVecFileOps ops;
    ops.open_file = [](const char* path, std::string* e, void*) -> void* {
        try { return new GgufFile(path); }
        catch (const std::exception& ex) { if (e) *e = ex.what(); return nullptr; }
    };
    ops.close_file = [](void* h, void*) { delete static_cast<GgufFile*>(h); };
    ops.get_meta_string = [](void* h, const char* key, std::string* out, void*) -> bool {
        const auto* m = static_cast<GgufFile*>(h)->get(key);
        if (m == nullptr) return false;
        *out = m->s;
        return true;
    };
    ops.get_meta_num = [](void* h, const char* key, double* out, void*) -> bool {
        const auto* m = static_cast<GgufFile*>(h)->get(key);
        if (m == nullptr || !m->is_num()) return false;
        *out = m->num();
        return true;
    };
    ops.tensor_count = [](void* h, void*) -> int64_t {
        return static_cast<int64_t>(static_cast<GgufFile*>(h)->tensors().size());
    };
    ops.get_tensor = [](void* h, int64_t idx, kvb::ControlVecTensorInfo* out, std::string*, void*) -> bool {
        auto* f = static_cast<GgufFile*>(h);
        const auto& t = f->tensors()[static_cast<size_t>(idx)];
        out->name = t.name.c_str();
        out->type = static_cast<int32_t>(t.type);
        out->n_elements = t.elements();
        const void* ptr = f->tensor_data(t);
        out->data = reinterpret_cast<const float*>(ptr);
        out->raw_data = ptr;
        return true;
    };
    return ops;
}

// Each GPU's last PCIe H2D link reading (GB/s).
inline std::map<int, double>& link_readings() {
    static std::map<int, double> seen;
    return seen;
}

// Hardware micro-benchmark ops bridge for own/runtime/cli_bench_diag_b70.hpp.
template <class Ops>
inline archi_own::cli_bench_diag_b70::HwBenchOps make_hw_bench_ops() {
    using Event = typename Ops::Event;
    using OnDevice = typename Ops::OnDevice;
    archi_own::cli_bench_diag_b70::HwBenchOps o;
    o.alloc_aligned = [](size_t n, void*) { return Ops::alloc_aligned(n); };
    o.free_aligned = [](void* p, void*) { Ops::free_aligned(p); };
    o.alloc_host = [](void** out, size_t n, void*) { *out = Ops::gpu_alloc_host(n); return *out != nullptr; };
    o.alloc_device = [](void** out, size_t n, void*) { *out = Ops::gpu_alloc_device(n); return *out != nullptr; };
    o.free_gpu = [](void* p, void*) { Ops::gpu_free(p); };
    o.copy = [](void* d, const void* s, size_t n, void*) { return Ops::gpu_copy(d, s, n); };
    o.copy_async = [](void* d, const void* s, size_t n, void* st, void*) { return Ops::gpu_copy_async(d, s, n, st); };
    o.memset = [](void* d, int v, size_t n, void*) { return Ops::gpu_memset(d, v, n); };
    o.event_create = [](void** out, bool timing, void*) {
        Event* e = nullptr;
        if (!Ops::gpu_event_create(&e, timing)) return false;
        *out = e;
        return true;
    };
    o.event_record = [](void* e, void* st, void*) { return Ops::gpu_event_record(static_cast<Event*>(e), st); };
    o.event_sync = [](void* e, void*) { return Ops::gpu_event_sync(static_cast<const Event*>(e)); };
    o.event_elapsed_ms = [](float* ms, void* a, void* b, void*) {
        return Ops::gpu_event_elapsed_ms(ms, static_cast<const Event*>(a), static_cast<const Event*>(b));
    };
    o.event_destroy = [](void* e, void*) { Ops::gpu_event_destroy(static_cast<Event*>(e)); };
    o.stream_create = [](void*) { return Ops::gpu_stream_create(); };
    o.stream_sync = [](void* st, void*) { return Ops::gpu_stream_sync(st); };
    o.stream_destroy = [](void* st, void*) { Ops::gpu_stream_destroy(st); };
    o.pin_thread = [](int c, void*) { Ops::pin_thread(c); };
    o.physical_cores = [](bool smt, void*) { return Ops::physical_cores(smt); };
    o.total_physical_memory = [](void*) { return Ops::total_physical_memory(); };
    o.gpu_count = [](void*) { return Ops::gpu_count(); };
    o.current_device = [](void*) { return Ops::current_device(); };
    o.set_device = [](int d, void*) { Ops::set_device(d); };
    o.device_name = [](int d, void*) { return Ops::gpu_device_name(d); };
    o.host_register = [](int d, void* p, size_t n, void*) { OnDevice on(d); return Ops::gpu_host_register(p, n); };
    o.host_unregister = [](int d, void* p, void*) { OnDevice on(d); Ops::gpu_host_unregister(p); };
    o.peer_access_test = [](int d0, int d1, void*) { return Ops::gpu_peer_access(d0, d1); };
    return o;
}

// Seed adaptive tier usage counts from prompt routing unless ARCHI_USAGE_SEED=0.
template <class PrefillStats>
inline void seed_usage_from_prompt(std::vector<float>& usage, const PrefillStats& ps,
                                   std::vector<int64_t>& seen, int64_t n_expert, int64_t period, double decay) {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_USAGE_SEED");
        return v == nullptr || *v != '0';
    }();
    archi_own::adapt_tier_b70::seed_usage_from_prompt(on, usage, ps.routed, ps.routed_k, seen, n_expert, period, decay);
}

// Adapter converting a ShareMemory verdict to own/runtime/kv_grow_b70.hpp's CpuShareVerdict.
template <class ShareMemory, class VerdictFn>
inline archi_own::kv_grow_b70::CpuShareVerdict make_cpu_share_verdict(bool has_avail, uint64_t avail, uint64_t buf,
                                                                      uint64_t inp, VerdictFn&& fn) {
    ShareMemory sm;
    if (has_avail) sm.avail_ram = avail;
    sm.buffer_bytes = buf;
    sm.inplace_bytes = inp;
    const auto v = fn(sm);
    return {v.arm, v.why};
}

}  // namespace archi_own::generate_ext_b70
