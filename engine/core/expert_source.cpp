// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/expert_source.hpp"
#include "archi/core/stall_hook.hpp"
#include "archi/core/remote_experts.hpp"
#include "archi/core/pinned.hpp"
#include "archi/core/gpu.hpp"
#include "archi/core/on_device.hpp"
#include "archi/kernels/cpu/expert_layout.hpp"
#include "archi/kernels/cpu/kq_avx2.hpp"
#include "archi/kernels/elementwise.hpp"
#include "archi/kernels/quantize_act.hpp"
#include "archi/kernels/s2_expert_grouped.hpp"
#include "archi/artifact/gguf_reader.hpp"
#include "archi/platform/memory.hpp"
#include "archi/platform/thread_name.hpp"

#include "memory/expert_source_m20_b70.hpp"

namespace archi::core {

namespace es = archi_own::expert_source_b70;
namespace fe = archi_own::file_expert_source_b70;
namespace edp = archi_own::expert_dispatch_b70;
namespace ads = archi_own::arena_source_driver_b70;
namespace ed = archi_own::expert_source_driver_b70;
namespace ad = archi_own::expert_source_adapter_b70;
namespace ext = archi_own::expert_source_ext_b70;
namespace em = archi_own::expert_source_m17_b70;
namespace e19 = archi_own::expert_source_m19_b70;
namespace e20 = archi_own::expert_source_m20_b70;

namespace detail {

using PairList = std::vector<std::pair<int32_t, int32_t>>;

bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes) {
    return ext::cgroup_available_bytes_bridge<es::CgroupMemoryStat>(
        limit, stat, bytes, [](uint64_t l, const es::CgroupMemoryStat& s, uint64_t& b) { return es::cgroup_available_bytes(l, s, b); });
}

bool make_cache_complement_plan(int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
                                const PairList& primary_gpu_pairs, const PairList& additional_gpu_pairs,
                                std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    static_assert(kNoCacheComplement == es::kNoCacheComplement);
    return es::make_cache_complement_plan(n_layers, n_expert, layer_blob_bytes, primary_gpu_pairs, additional_gpu_pairs,
                                          offsets, bytes, err);
}

ARCHI_DEF_FWD(const uint8_t*, cache_complement_blob_or_fallback,
              (size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host, const uint8_t* mapped_fallback),
              (index, offsets, complement_host, mapped_fallback), es::cache_complement_blob_or_fallback)
ARCHI_DEF_FWD(int64_t, choose_resident_keep_from,
              (const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget, int64_t lend_from),
              (slot_bytes, base_bytes, budget, lend_from), es::choose_resident_keep_from)
ARCHI_DEF_FWD(int64_t, append_stage_lend_regions,
              (int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes, std::vector<uint64_t>& offsets,
               uint64_t& bytes, uint64_t cap_bytes, const std::vector<PairList>& regions, std::string& err),
              (n_layers, n_expert, layer_blob_bytes, offsets, bytes, cap_bytes, regions, err), es::append_stage_lend_regions)
ARCHI_DEF_FWD(bool, exchange_cache_complement, (std::vector<uint64_t>& offsets, size_t in, size_t out), (offsets, in, out),
              es::exchange_cache_complement)

bool host_available_memory(HostMemory& m, const std::string& meminfo, const std::string& self_cgroup, const std::string& cgroup_root) {
    return ext::host_available_memory_bridge<es::HostMemory>(
        m, meminfo, self_cgroup, cgroup_root,
        [](es::HostMemory& hm, const std::string& mi, const std::string& sc, const std::string& cr) {
            return es::host_available_memory(hm, mi, sc, cr);
        });
}

ARCHI_DEF_FWD(bool, resident_pin_fits, (uint64_t copy, uint64_t in_place, uint64_t headroom, uint64_t available, std::string& why),
              (copy, in_place, headroom, available, why), es::resident_pin_fits)
ARCHI_DEF_FWD(std::string, page_cache_hint, (const std::string& meminfo_text), (meminfo_text), es::page_cache_hint)

}

namespace {

inline const auto& cpu_layout() { return archi::kernels::cpu::expert_layout(); }
using e20::FileTier;
using e20::ft_ref;
using e20::cx_ref;

struct GpuApi {
    ARCHI_FWD_EACH(, archi::gpu, alloc_host, free, device_pointer, device_sync, last_error, host_unregister,
                   host_register_on, host_unregister_on)
};
struct PlatformApi {
    static void run_stall_hook() { archi::core::run_stall_hook(); }
    static void unlock_resident(uint8_t* p, uint64_t n) { archi::platform::unlock_resident(p, n); }
    static void name_io_thread() { archi::platform::name_this_thread("strata-io"); }
    static bool read_ahead_enabled() { return archi::platform::read_ahead_enabled(); }
    static void advise_willneed(const void* p, uint64_t n) { archi::platform::advise_willneed(p, n); }
};
struct LayoutSrc {
    static constexpr auto kH = archi::kernels::cpu::H;
    static const auto& layout() { return cpu_layout(); }
};

using FesGpuOps = e19::FesGpuOpsT<GpuApi, PlatformApi, OnDevice>;

}

#define FES_BIND(R, O, SELF) ARCHI_FES_BIND(R, O, SELF, PlatformApi, LayoutSrc)
#define FES_BIND_THIS(R, O) FES_BIND(R, O, *this)
#define FES_BIND_CONST(R, O) FES_BIND(R, O, const_cast<FileExpertSource&>(*this))

FileExpertSource::FileExpertSource() {
    e19::init_file_source_state<FileTier, detail::ExchangeStorage, FesGpuOps>(ft_, cx_, &exchange_storage_);
}
FileExpertSource::~FileExpertSource() {
    close();
    e19::destroy_file_source_state<FileTier>(ft_, cx_);
}

uint64_t FileExpertSource::pinned_bytes() const { return ext::file_pinned_bytes(cx_ref(cx_)); }
uint64_t FileExpertSource::resident_bytes() const { return cx_ref(cx_).bytes(); }
bool FileExpertSource::complement_pinned() const { return cx_ref(cx_).pinned(); }
bool FileExpertSource::complement_ready() const { return cx_ref(cx_).ready(); }
bool FileExpertSource::resident_locked() const { return ext::file_resident_locked(cx_ref(cx_), complement_locked_); }
int64_t FileExpertSource::exchange_capacity() const { return cx_ref(cx_).exchange_capacity(); }
bool FileExpertSource::exchange_pinned() const { return cx_ref(cx_).exchange_pinned(); }
int64_t FileExpertSource::exchanges() const { return cx_ref(cx_).exchanges(); }
int64_t FileExpertSource::ram_adapts() const { return cx_ref(cx_).ram_adapts(); }

int FileExpertSource::spans(int64_t layer, int64_t expert, Span* out) const { FES_BIND_CONST(r, o); return ed::spans(r, layer, expert, out); }
uint64_t FileExpertSource::cached_bytes(int64_t layer, int64_t expert, uint64_t& total, bool exact) const { FES_BIND_CONST(r, o); return ed::cached_bytes(r, layer, expert, total, exact); }
uint64_t FileExpertSource::expert_bytes() const { FES_BIND_CONST(r, o); return ed::expert_bytes(r); }
double FileExpertSource::cache_room_ratio() const { FES_BIND_CONST(r, o); return ed::cache_room_ratio(r); }

FileExpertSource::IoCounters FileExpertSource::io_counters() const {
    IoCounters c;
    ft_ref(ft_).io.snapshot(c, ft_ref(ft_).queue.dropped.load(std::memory_order_relaxed));
    return c;
}

void FileExpertSource::set_io_prefetch(bool on, int threads) { FES_BIND_THIS(r, o); ed::set_io_prefetch(r, o, on, threads); }
FileExpertSource::DecodeScope::DecodeScope() : prev(ed::tl_decode) { ed::tl_decode = true; }
FileExpertSource::DecodeScope::~DecodeScope() { ed::tl_decode = prev; }
bool FileExpertSource::in_decode() { return ed::tl_decode; }
bool FileExpertSource::gate_open() const { FES_BIND_CONST(r, o); return ed::gate_open(r); }
bool FileExpertSource::gate_on() const { return ft_ref(ft_).gate.on; }
double FileExpertSource::gate_ratio() const { return ft_ref(ft_).gate.ratio; }
double FileExpertSource::gate_held() const { return ft_ref(ft_).gate.ewma; }
double FileExpertSource::gate_useful() const { return ft_ref(ft_).gate.useful; }
int64_t FileExpertSource::gate_closed_windows() const { return ft_ref(ft_).gate.closed_w; }
int64_t FileExpertSource::gate_flips() const { return ft_ref(ft_).gate.flips; }

bool FileExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    const auto& layout = cpu_layout();
    FES_BIND_THIS(r, o);
    bool from_gguf = false;
    std::string path;
    return e20::cg::then_do(
        ed::open_pack(
            r, layout, static_cast<uint64_t>(archi::kernels::cpu::BLOB), pack_dir, gguf_, n_layers, n_expert,
            [this] { close(); }, [this](std::string& e) { return check_experts_gguf(gguf_, cpu_layout(), e); },
            from_gguf, path, err),
        [&] { record_inputs(path, gguf_, layout, from_gguf); });
}

bool FileExpertSource::register_on(int device, std::string& err) {
    return ext::file_register_on(cx_ref(cx_), complement_arena_, stage_reg_, device, FesGpuOps{}, err);
}
bool FileExpertSource::registered_on(int device) const { return ext::file_registered_on(stage_reg_, device); }

void FileExpertSource::close() {
    FES_BIND_THIS(r, o);
    ed::io_stop(r);
    ext::file_close_complement(cx_ref(cx_), complement_arena_, complement_lock_off_, complement_locked_,
                               complement_lent_slots_, stage_reg_, inputs_, FesGpuOps{});
    ed::close_files(r);
}

bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    return ext::copy_blob_bytes(blob(layer, expert), dst, static_cast<size_t>(cpu_layout().blob_bytes(layer)));
}

bool FileExpertSource::copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const { FES_BIND_CONST(r, o); return ed::copy_from_files(r, o, layer, expert, dst); }
void FileExpertSource::prefetch(int64_t layer, const int64_t* experts, int64_t n) { FES_BIND_THIS(r, o); ed::prefetch(r, o, layer, experts, n); }
int64_t FileExpertSource::prefetch_begin(int64_t layer, const int64_t* experts, int64_t n) { FES_BIND_THIS(r, o); return ed::prefetch_begin(r, o, layer, experts, n); }
bool FileExpertSource::zc_roles(int64_t layer, int64_t expert, const uint8_t** p) { FES_BIND_THIS(r, o); return ed::zc_roles(r, layer, expert, p); }
void FileExpertSource::prefetch_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) { FES_BIND_THIS(r, o); ed::prefetch_pairs(r, o, pairs, n); }
bool FileExpertSource::advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const { FES_BIND_CONST(r, o); return ed::advise_pairs(r, o, pairs, n); }
void FileExpertSource::warm(int64_t layer, const int64_t* experts, int64_t n) { FES_BIND_THIS(r, o); ed::warm(r, o, layer, experts, n); }

bool FileExpertSource::set_unbuffered(uint64_t ram_bytes, std::string& why) {
    (void) ram_bytes;
    why = "through the file cache (not Windows)";
    return false;
}
bool FileExpertSource::read_direct(const Fill* fills, size_t n) const { (void) fills; (void) n; return false; }

RouterLookahead::~RouterLookahead() { delete static_cast<edp::RouterLookaheadCore*>(core_); }

bool RouterLookahead::start(std::vector<std::vector<uint16_t>> routers, int64_t n_embd, int64_t n_expert, int k,
                            ExpertSource* src, std::string& err) {
    return ext::router_lookahead_start<edp::RouterLookaheadCore, edp::RouterLookaheadOps>(
        core_, std::move(routers), n_embd, n_expert, k, src, depth_,
        [](void*) -> bool { return archi::kernels::cpu::cpu_avx2_ok(); },
        [](const uint16_t* r, int ne, int h, const float* x, int nt, float* l, void*) -> void {
            archi::kernels::cpu::bf16_rows_dot_multi(r, ne, h, x, nt, l);
        },
        err);
}

void RouterLookahead::submit(int64_t layer, const float* x, int64_t n_tok, const int32_t* host_res) {
    e20::cg::with_ptr(static_cast<edp::RouterLookaheadCore*>(core_), [&](auto* c) { c->submit(layer, x, n_tok, host_res); });
}
void RouterLookahead::set_depth(int d) { ext::router_lookahead_set_depth<edp::RouterLookaheadCore>(core_, depth_, d); }
int64_t RouterLookahead::predicted() const { return em::core_or(static_cast<const edp::RouterLookaheadCore*>(core_), int64_t{0}, [](const auto& c) { return c.predicted(); }); }
int64_t RouterLookahead::skipped() const { return em::core_or(static_cast<const edp::RouterLookaheadCore*>(core_), int64_t{0}, [](const auto& c) { return c.skipped(); }); }
double RouterLookahead::busy_ms() const { return em::core_or(static_cast<const edp::RouterLookaheadCore*>(core_), 0.0, [](const auto& c) { return em::busy_ms_from_us(c.busy_us()); }); }

void FileExpertSource::begin_layer(int64_t layer, const int32_t* ids, int64_t k) { (void) ids; (void) k; FES_BIND_THIS(r, o); ed::begin_layer(r, layer); }
bool FileExpertSource::transient(int64_t layer, int64_t expert) const { FES_BIND_CONST(r, o); return ed::transient(r, layer, expert); }
double FileExpertSource::cached_share(int64_t samples) const { FES_BIND_CONST(r, o); return ed::cached_share(r, samples); }
bool FileExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) { FES_BIND_THIS(r, o); return ed::copy_blob(r, o, layer, expert, dst); }
const uint8_t* FileExpertSource::mapped_blob(int64_t layer, int64_t expert) const { FES_BIND_CONST(r, o); return ed::mapped_blob(r, layer, expert); }

bool FileExpertSource::pin_cache_complement(
    const ExpertCache& cache, std::string& err, Pin pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    std::vector<std::pair<int32_t, int32_t>> primary_gpu_pairs;
    std::vector<int32_t> pair_slot;
    return e20::cg::then_ret(
        ext::collect_cache_complement_pairs(cache, n_layers_, n_expert_, kNotResident, primary_gpu_pairs, pair_slot, err),
        [&] {
            return pin_complement(cache.slots(), primary_gpu_pairs, pair_slot, err, pin, additional_gpu_pairs, lend_from_slot,
                                  headroom_bytes, budget_bytes, rank);
        });
}

bool FileExpertSource::pin_complement(
    int64_t n_slots, const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<int32_t>& pair_slot, std::string& err, Pin pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    static_assert(kResidentWhatFits == fe::kResidentWhatFits && (int) Pin::off == 0 && (int) Pin::automatic == 1 &&
                      (int) Pin::on == 2, "own/ mirrors these values");
    const auto env = ext::make_pin_complement_env<Fill>(
        cx_ref(cx_), complement_arena_, complement_locked_, complement_lock_off_, complement_lent_slots_, base_,
        n_layers_, n_expert_, mapped_bytes_, fd_, !direct_.empty(), !role_ptr_.empty(), layer_offsets_,
        layer_blob_bytes_, FesGpuOps{},
        [this](int64_t l, int64_t e, uint8_t* dst) { return copy_from_files(l, e, dst); },
        [this](const Fill* v, size_t n) { return read_direct(v, n); },
        [this](const std::pair<int32_t, int32_t>* p, int64_t n) { (void) advise_pairs(p, n); });
    const auto a = ext::make_pin_args<fe::PinArgs>(n_slots, primary_gpu_pairs, pair_slot, static_cast<int>(pin),
                                                   additional_gpu_pairs, lend_from_slot, headroom_bytes, budget_bytes,
                                                   rank, stage_lend_regions_);
    return fe::pin_complement_run(env, a, err);
}

int64_t FileExpertSource::resident_count() const { return cx_ref(cx_).resident_count(); }
bool FileExpertSource::has_resident(int64_t layer, int64_t expert) const { return cx_ref(cx_).has_resident(layer, expert); }
bool FileExpertSource::reserve_exchanges(int64_t n, std::string& err, int64_t bounce) { return cx_ref(cx_).reserve_exchanges(n, err, bounce, ext::env_exchange_rotate()); }
uint8_t* FileExpertSource::exchange_buffer(int64_t q, int64_t layer) const { return cx_ref(cx_).exchange_buffer(q, layer); }
bool FileExpertSource::stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q) { return cx_ref(cx_).stage_exchange(layer, in, out, q); }
int64_t FileExpertSource::commit_exchanges() { return cx_ref(cx_).commit_exchanges(); }
void FileExpertSource::commit_copies() { cx_ref(cx_).commit_copies(); }
int64_t FileExpertSource::commit_flip() { return cx_ref(cx_).commit_flip(); }
const uint8_t* FileExpertSource::resident_blob(int64_t layer, int64_t expert) const { return cx_ref(cx_).resident_blob(layer, expert); }
const uint8_t* FileExpertSource::resident_blob(size_t index) const { return cx_ref(cx_).resident_blob(index); }
const uint8_t* FileExpertSource::blob(int64_t layer, int64_t expert) { FES_BIND_THIS(r, o); return ed::blob(r, o, layer, expert); }

bool FileExpertSource::replace_resident(int64_t layer, int64_t in, int64_t out) {
    return ext::file_replace_resident(cx_ref(cx_), layer, in, out, layer_blob_bytes_, file_us_, file_read_bytes_,
                                      [this](int64_t l, int64_t e, uint8_t* dst) { return copy_from_files(l, e, dst); });
}
bool FileExpertSource::pinned(int64_t layer, int64_t expert) const {
    return ext::file_pinned(cx_ref(cx_), exchange_storage_, n_layers_, n_expert_, layer_blob_bytes_, kNoComplement, layer, expert);
}
const uint8_t* FileExpertSource::device_alias(int64_t layer, int64_t expert) const {
    return ext::file_device_alias(cx_ref(cx_), exchange_storage_, n_layers_, n_expert_, layer_blob_bytes_, kNoComplement, layer, expert);
}
bool FileExpertSource::pcie_layer(int64_t layer) const {
    return ext::file_pcie_layer(cx_ref(cx_), exchange_storage_, n_layers_, n_expert_, layer_blob_bytes_, kNoComplement, layer);
}

namespace {

static_assert(em::window_entries_fit(archi::kernels::cpu::MAXT, 10, edp::kMaxWindowEntries),
              "a verify window's entries overflow the tables");

struct SingleTag {};
struct MultiTag {};

struct CpuQuantApi {
    static int64_t max_tok() { return archi::kernels::cpu::MAXT; }
    ARCHI_FWD_EACH(, archi::kernels::cpu, act_quant_q8_1, native_quant_act)
};
struct PlanApi {
    static int64_t max_tok() { return archi::kernels::cpu::MAXT; }
    ARCHI_FWD_EACH(, archi::core, tail_skip_rank, pcie_split_m)
};
struct HitApi {
    ARCHI_FWD_EACH(, archi::gpu, memset_async, copy_async, event_record, event_query)
    ARCHI_FWD_EACH(, archi::kernels, moe_hit_grouped_s2_cpu_order, moe_hit_grouped_s2, add_inplace)
    static void quantize_q8_0_scaled(const float* m, uint8_t* xq, float* xs, archi::gpu::Stream cs) {
        archi::kernels::quantize_q8_0_scaled(m, xq, xs, archi::kernels::cpu::H, cs);
    }
};

using SingleOps = e19::SingleOpsT<LayoutSrc, archi::kernels::cpu::ActQ, CpuQuantApi, SingleTag>;
using CalEnv = e19::CalEnvT<ExpertDispatch, archi::kernels::cpu::ExpertJobMulti, archi::kernels::cpu::NativeAct, LayoutSrc, CpuQuantApi>;
using PlanEnv = e19::PlanEnvT<ExpertDispatch, PcieSplitTimes, PlanApi>;
using MultiOps = e19::MultiOpsT<ExpertDispatch, FileExpertSource::DecodeScope, LayoutSrc, archi::kernels::cpu::ActQ, PlanEnv, CpuQuantApi, MultiTag>;
using HitOps = e19::HitOpsT<ExpertDispatch, archi::gpu::Stream, archi::gpu::Event, LayoutSrc, archi::core::kNotResident, HitApi>;

}

void expert_pool_dispatch(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd,
                          int64_t k, float* out) {
    (void) weights;
    SingleOps ops{}; edp::pool_dispatch_single(*static_cast<ExpertDispatch*>(user), x_f, ids, n_embd, k, out, ops);
}
bool measure_cpu_expert_ms(ExpertDispatch& d, int64_t n_layers, double& c0, double& c, int64_t& layer, std::string& why) {
    return ad::measure_cpu_expert_ms<ExpertDispatch, CalEnv>(d, n_layers, c0, c, layer, why);
}
int pcie_split_m(const PcieSplitTimes& t, bool overlap, int f, int h) { return ad::pcie_split_m(t, overlap, f, h); }
int tail_skip_rank() { return ad::tail_skip_rank(); }
void set_tail_skip_rank(int r) { ad::set_tail_skip_rank(r); }
void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out) {
    MultiOps ops{}; edp::pool_dispatch_multi(d, x_f, ids, n_tok, k, out, ops);
}
void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k) {
    HitOps ops{}; edp::hit_run(*static_cast<ExpertDispatch*>(user), stream, phase == HitPhase::Launch, ids, k, ops);
}

void ExpertSource::record_inputs(const std::string& pack_experts, const std::string& gguf,
                                 const archi::kernels::cpu::ExpertLayout& lay, bool from_gguf) {
    ext::record_model_inputs(
        inputs_, pack_experts, gguf, lay, from_gguf,
        [](const std::string& g, const archi::kernels::cpu::ExpertLayout& l, int64_t layer, int r) {
            return fe::expert_gguf_file(g, l, layer, r);
        });
}

bool expert_layout_from_gguf(const std::string& gguf, const std::vector<int64_t>& moe_blocks, int64_t n_expert,
                             int64_t n_embd, int64_t n_ff, std::string& err) {
    return ext::run_expert_layout_from_gguf<archi::GgufModel, ads::TensorFacts, archi::kernels::cpu::NativeFmt,
                                            archi::kernels::cpu::ExpertLayout>(
        gguf, moe_blocks, n_expert, n_embd, n_ff,
        [](const std::vector<int64_t>& b, int64_t ne, int64_t h, int64_t ff, std::string& e) {
            return ads::layout_geometry_ok(b, ne, h, ff, e);
        },
        [](const auto& env, const std::vector<int64_t>& b, int64_t ne, int64_t h, int64_t ff, std::string& e) {
            return ads::build_layout_from_gguf<archi::kernels::cpu::ExpertLayout>(env, b, ne, h, ff, e);
        },
        [](const archi::TensorInfo& t) { return archi::tensor_payload_bytes(t); },
        [](int gt, int dt, int64_t h, int64_t ff, archi::kernels::cpu::NativeFmt& f, std::string& e, int ut) {
            return archi::kernels::cpu::native_fmt(gt, dt, h, ff, f, e, ut);
        },
        [](const archi::kernels::cpu::ExpertLayout& L) { archi::kernels::cpu::expert_layout_set(L); }, err);
}

bool check_experts_gguf(const std::string& gguf, const archi::kernels::cpu::ExpertLayout& lay, std::string& err) {
    return ext::check_experts_gguf_cached<archi::GgufFile, fe::GgufTensorProbe>(
        gguf, lay,
        [](const std::string& g, const archi::kernels::cpu::ExpertLayout& l, auto&& probe, std::string& e) {
            return fe::check_experts_gguf(g, l, std::forward<decltype(probe)>(probe), e);
        },
        [](const archi::TensorInfo& t) { return archi::tensor_payload_bytes(t); }, err);
}

LoadStats load_experts_gguf(const std::string& gguf, const std::vector<uint8_t*>& layer_dst,
                            const archi::kernels::cpu::ExpertLayout& lay, int threads) {
    return ext::gguf_load_result_to_stats<LoadStats>(fe::load_gguf_experts(gguf, layer_dst, lay, threads), lay);
}
LoadStats load_experts_gguf(const std::string& gguf, uint8_t* dst,
                            const archi::kernels::cpu::ExpertLayout& lay, int threads) {
    return load_experts_gguf(gguf, ext::build_layer_dst_ptrs(dst, lay), lay, threads);
}

ArenaExpertSource::~ArenaExpertSource() { close(); }
bool ArenaExpertSource::register_on(int device, std::string& err) { return arena_ == nullptr || static_cast<PinnedArena*>(arena_)->register_on(device, err); }
bool ArenaExpertSource::registered_on(int device) const { return arena_ != nullptr && static_cast<PinnedArena*>(arena_)->registered_on(device); }

bool ArenaExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, int threads,
                             std::string& err, const std::string& shared_arena_file) {
    close();
    const std::string path = pack_dir + "/experts.bin";
    const archi::kernels::cpu::ExpertLayout& lay = cpu_layout();
    const auto env = ext::make_arena_open_env<PinnedArena, LoadStats>(
        [&](uint64_t& h, std::string& e) {
            return es::compute_shared_arena_pack_hash(ext::build_pack_hash_input<es::PackHashInput>(pack_dir, path, gguf_, lay), h, e);
        },
        [](void** d, void* h) { return FesGpuOps::device_pointer(nullptr, d, h); },
        [&](void*, bool from_gguf, const std::vector<uint8_t*>& ldst, const std::vector<uint64_t>& loff,
            const std::vector<uint64_t>& lbytes, int th) {
            return from_gguf ? load_experts_gguf(gguf_, ldst, lay, th)
                             : load_experts_ranges(path, ldst, loff, lbytes, th, 8u << 20);
        });
    const auto a = ext::make_arena_open_args<ads::ArenaOpenArgs>(pack_dir, path, gguf_, shared_arena_file, n_layers, n_expert, threads);
    ads::ArenaOpened r;
    const bool ok = ads::arena_open_run(env, lay, a, r, err);
    return e20::cg::then_do(
        ext::apply_arena_opened(ok, r, ram_warning_, map_, map_bytes_, own_pager_, arena_, base_, pinned_bytes_,
                                dev_slice_, slice_bytes_, blobs_, n_expert_, reads_, note_, gib_per_s_, load_seconds_,
                                load_read_s_, load_copy_s_),
        [&] { record_inputs(path, gguf_, lay, r.from_gguf); });
}

void ArenaExpertSource::close() { ARCHI_ARENA_REFS(r, *this); inputs_.clear(); ad::arena_close(r, ext::ArenaPtrOps<PinnedArena>{}); }
void ArenaExpertSource::prefetch(int64_t layer, int64_t expert) { ARCHI_ARENA_REFS(r, *this); ad::arena_prefetch(r, cpu_layout(), layer, expert); }
uint64_t ArenaExpertSource::release(int64_t layer, int64_t expert) { ARCHI_ARENA_REFS(r, *this); return ad::arena_release(r, cpu_layout(), layer, expert); }
bool ArenaExpertSource::pinned(int64_t layer, int64_t expert) const { ARCHI_ARENA_REFS(r, const_cast<ArenaExpertSource&>(*this)); return ad::arena_pinned(r, cpu_layout(), layer, expert); }
const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const { ARCHI_ARENA_REFS(r, const_cast<ArenaExpertSource&>(*this)); return ad::arena_device_alias(r, cpu_layout(), layer, expert); }
const uint8_t* ArenaExpertSource::blob(int64_t layer, int64_t expert) { ARCHI_ARENA_REFS(r, *this); return ad::arena_blob(r, cpu_layout(), ext::ArenaPtrOps<PinnedArena>{}, layer, expert, true); }
const uint8_t* ArenaExpertSource::blob_at(int64_t layer, int64_t expert) const { ARCHI_ARENA_REFS(r, const_cast<ArenaExpertSource&>(*this)); return ad::arena_blob(r, cpu_layout(), ext::ArenaPtrOps<PinnedArena>{}, layer, expert, false); }

bool ArenaExpertSource::make_kernel_readable(std::string& err) {
    return ext::arena_make_kernel_readable(
        static_cast<PinnedArena*>(arena_), cpu_layout().max_blob, base_, pinned_bytes_, slice_bytes_, dev_slice_, note_,
        [] { detail::HostMemory hm; return detail::host_available_memory(hm) ? hm.available : UINT64_MAX; },
        [](void** d, void* h) { return FesGpuOps::device_pointer(nullptr, d, h); }, err);
}
bool ArenaExpertSource::apply_host_pin_budget(const std::vector<std::pair<int32_t, int32_t>>& ranked_non_vram,
                                              uint64_t budget_bytes, uint64_t min_os_headroom_bytes,
                                              uint64_t& locked_out, std::string& summary_out, bool async_mode) {
    return ext::pager_apply_host_pin_budget<es::ArenaPagerBridge>(
        own_pager_, ranked_non_vram, budget_bytes, min_os_headroom_bytes, locked_out, summary_out, async_mode);
}
const std::string& ArenaExpertSource::arena_file_path() const { return ext::pager_arena_file_path<es::ArenaPagerBridge>(own_pager_); }
uint64_t ArenaExpertSource::arena_mapped_bytes() const { return ext::pager_mapped_bytes<es::ArenaPagerBridge>(own_pager_); }
void ArenaExpertSource::set_host_pin_paused(bool paused) { ext::pager_set_host_pin_paused<es::ArenaPagerBridge>(own_pager_, paused); }
uint64_t ArenaExpertSource::host_pin_locked_bytes() const { return ext::pager_total_locked_bytes<es::ArenaPagerBridge>(own_pager_); }
uint64_t ArenaExpertSource::yield_cold_host_pin_bytes(uint64_t target_bytes) { return ext::pager_yield_cold_locked_bytes<es::ArenaPagerBridge>(own_pager_, target_bytes); }
bool ArenaExpertSource::advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const { return ext::pager_advise_pairs<es::ArenaPagerBridge>(own_pager_, pairs, n); }

}
