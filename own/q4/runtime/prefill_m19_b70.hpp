// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/prefill_m19_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
#pragma once

#include "../../memory/prefill_stager_b70.hpp"
#include "prefill_driver_b70.hpp"
#include "../../runtime/prefill_ext_b70.hpp"
#include "../../runtime/prefill_m18_b70.hpp"
#include "prefill_planner_b70.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#if __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#define ARCHI_OWN_HAS_SYCL_PREFILL_M19 1
#else
#define ARCHI_OWN_HAS_SYCL_PREFILL_M19 0
#endif

namespace archi_own::prefill_m19_b70 {

namespace psb = archi_own::prefill_stager_b70;
namespace ppl = archi_own::prefill_planner_b70;
namespace drv = archi_own::prefill_driver_b70;
namespace p8 = archi_own::prefill_m18_b70;

struct PrefillGeomConstants {
    static constexpr float EPS = 1e-6f;
    static constexpr int64_t N = 2048, HC = 4, D = N * HC, LR = 256, K = 8, C = 8192, ZV = 4096, HV = 32;
    static constexpr int64_t STREAM_ALL_MIN = 2048, GU_ELEMS = 1024ll * 2048, D_ELEMS = 2048ll * 512, GEMM_SCRATCH = 32ll << 20;
    static constexpr int STAGE = 8, RING_MAX = 1024, MMQ_GROUP = 16, MMQ_RING = 2 * MMQ_GROUP, kHandPiecesMax = 16;
};

inline size_t align_mmq_slot(int64_t max_blob) noexcept {
    return (static_cast<size_t>(max_blob) + 255u) & ~static_cast<size_t>(255u);
}

template <class GpuApi>
inline psb::HostAllocOps make_host_alloc_ops(bool force_pageable) {
    psb::HostAllocOps h;
    h.alloc_host = [](void*, void** out, size_t b) { *out = GpuApi::alloc_host(b); return *out != nullptr; };
    h.free_host = [](void*, void* p) { GpuApi::free(p); };
    h.force_pageable = force_pageable;
    return h;
}

template <class StreamT, class GpuApi, class KernelApi>
struct HostCopyOpsT {
    static psb::HostAllocOps host_ops() { return make_host_alloc_ops<GpuApi>(drv::force_pageable()); }
    template <class T>
    static void copy_i32_from_mapped(T* d, const T* s, int64_t n, StreamT st) {
        KernelApi::copy_i32_from_mapped(d, s, n, st);
    }
    static void copy_async(void* d, const void* s, size_t b, StreamT st) { GpuApi::copy_async(d, s, b, st); }
};

template <class OnDeviceT, class ExpertSourceT, class AuxApi>
struct StagerAdapterOpsT {
    using OnDevice = OnDeviceT;
    static bool copy_from_source(void* from, int64_t l, int32_t e, uint8_t* dst) {
        return static_cast<ExpertSourceT*>(from)->copy_blob(l, e, dst);
    }
    static void copy_to_pinned(uint8_t* dst, const uint8_t* src, uint64_t bytes, bool nt) {
        psb::copy_to_pinned_b70(dst, src, bytes, nt);
    }
    static void note_owned_thread() { AuxApi::note_owned_thread(); }
    static void pin_current_thread() { AuxApi::pin_current_thread(); }
};

template <class OnDeviceT, class GpuApi, class PlatformApi>
struct HelperShareOpsT {
    using OnDevice = OnDeviceT;
    static void stream_sync(auto s) { GpuApi::stream_sync(s); }
    static void free(const void* p) { GpuApi::free(p); }
    static void stream_destroy(auto s) { GpuApi::stream_destroy(s); }
    static void device_sync() { GpuApi::device_sync(); }
    static void host_unregister_on(int d, void* p) { GpuApi::host_unregister_on(d, p); }
    static void free_aligned(void* p) { PlatformApi::free_aligned(p); }
    static void log_release_err(const char* w) { std::fprintf(stderr, "prefill: releasing the helper share: %s\n", w); }
};

template <class ExpertSourceT, class ExpertLayoutT>
struct SeqCtxT {
    ExpertSourceT* src;
    const int32_t* host_res;
    bool has_cache;
    int32_t n_expert;
    const ExpertLayoutT* lay;
};

template <class TotalBytesFn>
inline int compute_ring_slots(size_t T, int64_t max_blob, TotalBytesFn&& total_bytes_fn) {
    const auto& c = p8::config();
    return drv::ring_slots(T, static_cast<uint64_t>(max_blob > 1 ? max_blob : int64_t{1}),
                           std::forward<TotalBytesFn>(total_bytes_fn),
                           c.pinned_share, c.ring_override,
                           PrefillGeomConstants::RING_MAX, PrefillGeomConstants::STREAM_ALL_MIN,
                           PrefillGeomConstants::STAGE);
}

#if ARCHI_OWN_HAS_SYCL_PREFILL_M19
template <size_t kMaxLayers>
inline uint32_t* hcf_counters_sycl(sycl::queue& q) {
    static uint32_t* p = [&q] {
        uint32_t* x = sycl::malloc_device<uint32_t>(kMaxLayers * 6, q);
        if (x) q.memset(x, 0, kMaxLayers * 6 * sizeof(uint32_t)).wait();
        return x;
    }();
    return p;
}
#endif

} // namespace archi_own::prefill_m19_b70
