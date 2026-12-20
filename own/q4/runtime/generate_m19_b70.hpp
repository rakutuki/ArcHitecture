// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/generate_m19_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
#pragma once

#include "../../runtime/generate_ext_b70.hpp"
#include "generate_helpers_b70.hpp"
#include "../../runtime/generate_m18_b70.hpp"
#include "../../runtime/kv_grow_b70.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace archi_own::generate_m19_b70 {

namespace ge = archi_own::generate_ext_b70;
namespace g8 = archi_own::generate_m18_b70;

template <class SwapHomeT, class StreamT, class OnDeviceT, class GpuApi, class LayoutSrcT>
struct SwapOpsT {
    using OnDevice = OnDeviceT;
    static bool copy_async(void* d, const void* s, size_t n, StreamT st) {
        return GpuApi::copy_async(d, s, n, st) == true;
    }
    static bool stream_sync(StreamT st) { return GpuApi::stream_sync(st) == true; }
    static auto blob_bytes(int64_t layer) { return g8::BlobBytesOps<LayoutSrcT>::blob_bytes(layer); }
    static auto device_slot(const SwapHomeT& h, int32_t slot) { return h.cache->device_slot(slot); }
};

template <class ProgressSrcT, class StallApi>
struct StallOpsT : g8::ProgressReadOps<ProgressSrcT> {
    static const char* version() { return StallApi::version(); }
    static int64_t elapsed_s() {
        return (StallApi::progress_now_ms() - ProgressSrcT::get().since_ms.load()) / 1000;
    }
    static void diag_pool(std::FILE* fp) { if (auto fn = StallApi::diag_pool_fn().load()) fn(fp); }
    static void diag_verify(std::FILE* fp) { if (auto fn = StallApi::diag_verify_fn().load()) fn(fp); }
    static void diag_pipeline(std::FILE* fp) { if (auto fn = StallApi::diag_pipeline_fn().load()) fn(fp); }
};

template <class ThreadApi>
struct JobThreadOpsT {
    static void pin_current_thread(int cpu) { (void) ThreadApi::pin_current_thread(cpu); }
    static void note_owned_thread() { ThreadApi::note_owned_thread(); }
    static void aux_pin_current_thread() { ThreadApi::aux_pin_current_thread(); }
};

template <class GpuApi>
struct TraceOpsT {
    static auto device_sync() { return GpuApi::device_sync(); }
    static auto last_error() { return GpuApi::last_error(); }
    static void mem_info(size_t* free_b, size_t* total_b) { GpuApi::mem_info(free_b, total_b); }
};

template <class IdentityBuilderT, class GgufFileT, class UploadFn>
struct CvecOpsT {
    using IdentityBuilder = IdentityBuilderT;
    static archi_own::kv_grow_b70::ControlVecFileOps file_ops() { return ge::make_control_vec_file_ops<GgufFileT>(); }
    template <class M, class E, class Hc>
    static bool upload(const archi_own::kv_grow_b70::ControlVecHostResult& res, M mode, E n_embd, Hc hc, std::string& err) {
        if (res.rank >= 3 || res.apply_target != 0) {
            return UploadFn::upload(res.dir, res.scales, res.dir2, res.scales2,
                                    res.extra_dirs, res.extra_scales, res.apply_target,
                                    mode, res.first, res.last, n_embd, hc, err);
        }
        if (res.rank == 2 && !res.dir2.empty() && !res.scales2.empty()) {
            return UploadFn::upload(res.dir, res.scales, res.dir2, res.scales2, mode, res.first, res.last, n_embd, hc, err);
        }
        return UploadFn::upload(res.dir, res.scales, mode, res.first, res.last, n_embd, hc, err);
    }
};

template <class LayoutSrcT, class DeviceApi, int kHVal>
struct HelperOpsT {
    static constexpr int kH = kHVal;
    static bool native_layers(size_t& n) {
        const auto& lay = LayoutSrcT::get();
        if (!lay.native || lay.fmt.empty()) return false;
        n = lay.fmt.size();
        return true;
    }
    static auto blob_bytes(int64_t l) { return g8::BlobBytesOps<LayoutSrcT>::blob_bytes(l); }
    static int current_device() { return DeviceApi::current_device(); }
};

template <class ExpertDispatchT, class PcieSplitTimesT, class PcieApi>
struct PcieOpsT {
    static bool measure(ExpertDispatchT& d, int64_t nl, PcieSplitTimesT& t, std::string& why) {
        return PcieApi::measure(d, nl, t, why);
    }
    static int split_m(const PcieSplitTimesT& t, bool ov, int f, int h) { return PcieApi::split_m(t, ov, f, h); }
    static auto prior_tokens(int spec) { return PcieApi::prior_tokens(spec); }
    static bool has_device_alias(ExpertDispatchT& d, int64_t l, int64_t e) { return d.src->device_alias(l, e) != nullptr; }
    static bool make_kernel_readable(ExpertDispatchT& d, std::string& err) { return d.src->make_kernel_readable(err); }
};

template <class ShareApi, class ShareMemoryT>
struct ShareOpsT {
    template <class... A>
    static decltype(auto) default_share_has_work(A&&... a) {
        return ShareApi::default_share_has_work(std::forward<A>(a)...);
    }
    static bool available_host_bytes(uint64_t* out) {
        if (const auto avail = ShareApi::available_host_bytes()) {
            *out = *avail;
            return true;
        }
        return false;
    }
    static auto layer_blob_bytes(int64_t l) { return ShareApi::layer_blob_bytes(l); }
    static archi_own::kv_grow_b70::CpuShareVerdict memory_verdict(bool has_avail, uint64_t avail,
                                                                  uint64_t buf, uint64_t inp) {
        return ge::make_cpu_share_verdict<ShareMemoryT>(has_avail, avail, buf, inp, [](const ShareMemoryT& sm) {
            return ShareApi::default_share_memory_verdict(sm);
        });
    }
};

template <class ProgressSrcT, class EndApi>
struct EndOpsT : g8::ProgressReadOps<ProgressSrcT> {
    static std::string failure_report(const std::exception& e) { return EndApi::failure_report(e); }
    static void release_gpu_waits(std::FILE* f) { EndApi::release_gpu_waits(f); }
};

template <class StopApi>
struct StopOpsT {
    static void finish_all() { StopApi::finish_all(); }
};

} // namespace archi_own::generate_m19_b70
