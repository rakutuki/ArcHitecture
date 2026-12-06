// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "expert_source_adapter_b70.hpp"
#include "expert_source_b70.hpp"
#include "expert_source_driver_b70.hpp"
#include "expert_source_ext_b70.hpp"
#include "expert_source_m17_b70.hpp"
#include "expert_source_m18_b70.hpp"
#include "file_expert_source_b70.hpp"
#include "../runtime/expert_dispatch_planner_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace archi_own::expert_source_m19_b70 {

namespace es = archi_own::expert_source_b70;
namespace fe = archi_own::file_expert_source_b70;
namespace edp = archi_own::expert_dispatch_b70;
namespace ad = archi_own::expert_source_adapter_b70;
namespace ext = archi_own::expert_source_ext_b70;
namespace em = archi_own::expert_source_m17_b70;
namespace e8 = archi_own::expert_source_m18_b70;

template <class GpuApi, class PlatformApi, class OnDeviceT>
struct FesGpuOpsT {
    static bool alloc_host(void*, void** p, size_t n) { return GpuApi::alloc_host(p, n) == true; }
    static void gpu_free(void* p) { (void) GpuApi::free(p); }
    static void free_host(void*, void* p) { gpu_free(p); }
    static bool device_pointer(void*, void** dev, void* host) { return GpuApi::device_pointer(dev, host) == true; }
    static void stall_hook(void*) { PlatformApi::run_stall_hook(); }
    static bool device_sync() { return GpuApi::device_sync() == true; }
    static std::string gpu_error() { return GpuApi::last_error(); }
    static void host_unregister(void* p) { (void) GpuApi::host_unregister(p); }
    static void unlock_resident(uint8_t* p, uint64_t n) { PlatformApi::unlock_resident(p, n); }
    static bool host_register_on(int dev, void* p, size_t n) { return GpuApi::host_register_on(dev, p, n); }
    static void host_unregister_on(int dev, void* p) { GpuApi::host_unregister_on(dev, p); }
    static void unregister_stage(int dev, const std::vector<void*>& ptrs) {
        const OnDeviceT on(dev);
        (void) GpuApi::device_sync();
        for (void* p : ptrs) GpuApi::host_unregister_on(dev, p);
    }
};

template <class FillT, class ReadDirectFn, class PlatformApi, class LayoutSrcT>
struct FesOpsT {
    ReadDirectFn read_direct_fn;
    bool read_direct(const fe::BlobFill* f, size_t n) const {
        const auto v = ext::convert_fills<FillT>(f, n);
        return read_direct_fn(v.data(), n);
    }
    void name_thread() const { PlatformApi::name_io_thread(); }
    bool read_ahead() const { return PlatformApi::read_ahead_enabled(); }
    void willneed(const void* p, uint64_t n) const { PlatformApi::advise_willneed(p, n); }
    bool zc_layer(int64_t layer) const {
        const auto& lay = LayoutSrcT::layout();
        return lay.native && lay.fmt[static_cast<size_t>(layer)].tail_off == 0;
    }
};

template <class LayoutSrcT, class ActQT, class QuantApi, class Tag>
struct SingleOpsT : e8::LayoutOpsT<LayoutSrcT> {
    void quant_act(const float* x, int n, ActQT& a) const { QuantApi::act_quant_q8_1(x, n, a); }
    std::string& remote_error() const { return em::tl_string<Tag>(); }
};

template <class ExpertDispatchT, class ExpertJobMultiT, class NativeActT, class LayoutSrcT, class NativeApi>
struct CalEnvT {
    static bool is_native_pack() {
        const auto& lay = LayoutSrcT::layout();
        return lay.native && !lay.fmt.empty();
    }
    static int64_t layer_n_embd(int64_t l) { return LayoutSrcT::layout().fmt[static_cast<size_t>(l)].n_embd; }
    static size_t native_act_bytes() { return sizeof(NativeActT::bytes); }
    static void native_quant_act(int64_t l, const float* x, uint8_t* act_out) {
        NativeApi::native_quant_act(LayoutSrcT::layout().fmt[static_cast<size_t>(l)], x, act_out);
    }
    static void run_split_multi_native(ExpertDispatchT& dd, int64_t l, const edp::CpuCalJob* jobs, int k) {
        ExpertJobMultiT ej[8];
        ext::fill_cal_jobs(ej, jobs, k);
        dd.pool->run_split_multi_native(LayoutSrcT::layout().fmt[static_cast<size_t>(l)], ej, k);
    }
};

template <class ExpertDispatchT, class PcieSplitTimesT, class PlanApi>
struct PlanEnvT {
    static int64_t max_tok() { return PlanApi::max_tok(); }
    static int64_t max_window_entries() { return edp::kMaxWindowEntries; }
    static int tail_skip_rank() { return PlanApi::tail_skip_rank(); }
    static int pcie_split_m(const PcieSplitTimesT& t, bool overlap, int f, int h) {
        return PlanApi::pcie_split_m(t, overlap, f, h);
    }
    static void trace(const ExpertDispatchT& d, const char* what, long long a) {
        ext::pool_trace_log(d.layers, what, a);
    }
};

template <class ExpertDispatchT, class DecodeScopeT, class LayoutSrcT, class ActQT,
          class PlanEnvType, class MultiApi, class Tag>
struct MultiOpsT : e8::LayoutOpsT<LayoutSrcT> {
    using DecodeScope = DecodeScopeT;
    int64_t max_tok() const { return MultiApi::max_tok(); }
    void quant_act(const float* x, int n, ActQT& a) const { MultiApi::act_quant_q8_1(x, n, a); }
    void quant_native(int64_t layer, const float* x, uint8_t* bytes) const {
        MultiApi::native_quant_act(LayoutSrcT::layout().fmt[static_cast<size_t>(layer)], x, bytes);
    }
    void run_native(ExpertDispatchT& d, int64_t layer, int njobs) const {
        d.pool->run_split_multi_native(LayoutSrcT::layout().fmt[static_cast<size_t>(layer)],
                                       d.jobs_multi.data(), njobs);
    }
    int cold_env() const { return ext::env_cold_overlap(); }
    bool dec_batch() const { return ext::env_dec_batch(); }
    bool device_plan() const { return ext::env_verify_device_plan(); }
    int plan(ExpertDispatchT& d, const int32_t* ids, int64_t n_tok, int64_t k, uint64_t blob, int32_t* kind) const {
        return ad::plan_multi_window<ExpertDispatchT, PlanEnvType>(d, ids, n_tok, k, blob, kind);
    }
    void refine(ExpertDispatchT& d, bool both, int experts, double ms) const { ad::refine_split(d, both, experts, ms); }
    void trace(ExpertDispatchT& d, const char* what, long long a) const { ext::pool_trace_log(d.layers, what, a); }
    std::vector<int64_t>& miss_scratch() const { return em::tl_vector<Tag, int64_t>(); }
    std::string& remote_error() const { return em::tl_string<Tag>(); }
};

template <class ExpertDispatchT, class StreamT, class EventT, class LayoutSrcT, int32_t kNotResVal, class HitApi>
struct HitOpsT {
    static constexpr int32_t kNotResident = kNotResVal;
    StreamT stream(void* s) const { return s; }
    uint64_t blob_bytes(int64_t layer) const { return LayoutSrcT::layout().blob_bytes(layer); }
    bool stage_hits(ExpertDispatchT& d, StreamT cs, size_t list_bytes) const {
        return HitApi::memset_async(d.hit_out, 0, static_cast<size_t>(d.parts_elems) * sizeof(float), cs) &&
               HitApi::copy_async(d.d_slot, d.h_slot.data(), list_bytes, cs) &&
               HitApi::copy_async(d.d_dst, d.h_dst.data(), list_bytes, cs);
    }
    void launch_hits(ExpertDispatchT& d, StreamT cs) const {
        HitApi::quantize_q8_0_scaled(d.mixed, d.x_q8_0_hit, d.x_q8_0_hit_scale, cs);
        if (d.hit_cpu_order) {
            HitApi::moe_hit_grouped_s2_cpu_order(d.cache_base, d.d_slot, d.d_dst, d.n_hits,
                                                 d.cache_blob, d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs,
                                                 d.x_q8_0_hit_scale);
        } else {
            HitApi::moe_hit_grouped_s2(d.cache_base, d.d_slot, d.d_dst, d.n_hits, d.cache_blob,
                                       d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        }
    }
    void record_hit_done(ExpertDispatchT& d, StreamT cs) const {
        HitApi::event_record(static_cast<EventT*>(d.hit_done), cs);
    }
    void poke(ExpertDispatchT& d) const { (void) HitApi::event_query(static_cast<EventT*>(d.hit_done)); }
    bool hit_done_ready(ExpertDispatchT& d) const { return HitApi::event_query(static_cast<EventT*>(d.hit_done)); }
    void combine(ExpertDispatchT& d, StreamT cs) const {
        HitApi::add_inplace(d.parts_out, d.hit_out, d.parts_elems, cs);
    }
};

template <class FileTierT, class ExchangeStorageT, class FesGpuOps>
inline void init_file_source_state(void*& ft, void*& cx, ExchangeStorageT* exchange_storage) {
    ft = new FileTierT;
    auto* core = new es::ComplementExchangeCore();
    const es::HostMemOps mem{nullptr, &FesGpuOps::alloc_host, &FesGpuOps::free_host,
                             &FesGpuOps::device_pointer, &FesGpuOps::stall_hook};
    core->set_ops(mem, ext::make_rotation_ops<ExchangeStorageT, es::RotationOps>(exchange_storage));
    cx = core;
}

template <class FileTierT>
inline void destroy_file_source_state(void*& ft, void*& cx) {
    delete static_cast<es::ComplementExchangeCore*>(cx);
    cx = nullptr;
    delete static_cast<FileTierT*>(ft);
    ft = nullptr;
}

} // namespace archi_own::expert_source_m19_b70
