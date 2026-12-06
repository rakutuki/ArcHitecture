// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "pinned_arena_b70.hpp"
#include "pinned_arena_driver_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#define ARCHI_OWN_HAS_SYCL_PINNED_OPS 1
#else
#define ARCHI_OWN_HAS_SYCL_PINNED_OPS 0
#endif

namespace archi_own::pinned_sycl_ops_b70 {

namespace pb = archi_own::pinned_arena_b70;
namespace pd = archi_own::pinned_arena_driver_b70;

template <class ErrorT>
inline void throw_if_failed(bool ok, const std::string& err) {
    if (!ok) throw ErrorT(err);
}

template <class ErrorT, class StreamStatsT>
inline StreamStatsT stream_bandwidth_with_ops(const uint8_t* src, uint64_t bytes, uint64_t chunk, int iters,
                                              const pb::StreamOps& ops) {
    StreamStatsT st{};
    if (!pb::stream_bandwidth(src, bytes, chunk, iters, ops, st))
        throw ErrorT("invalid stream bandwidth arguments");
    return st;
}

#if ARCHI_OWN_HAS_SYCL_PINNED_OPS
namespace sx = sycl::ext::oneapi::experimental;

template <class Bridge>
inline pd::DriverOps make_driver_ops(std::vector<int>* copy_devices) {
    pd::DriverOps ops;
    ops.copy_devices = copy_devices;
    ops.primary_max_alloc = [](void*) { return Bridge::max_alloc_bytes(); };
    ops.device_max_alloc = [](void*, int d) -> uint64_t {
        return Bridge::rt_at(d).device().template get_info<sycl::info::device::max_mem_alloc_size>();
    };
    ops.prepare_copy_primary = [](void*, void* p, size_t n) {
        sx::prepare_for_device_copy(p, n, Bridge::rt_get().context());
    };
    ops.release_copy_primary = [](void*, void* p) {
        sx::release_from_device_copy(p, Bridge::rt_get().context());
    };
    ops.finish_primary = [](void*) { Bridge::rt_get().finish(); };
    ops.prepare_copy_device = [](void*, int d, void* p, size_t n) {
        sx::prepare_for_device_copy(p, n, Bridge::rt_at(d).context());
    };
    ops.release_copy_device = [](void*, int d, void* p) {
        sx::release_from_device_copy(p, Bridge::rt_at(d).context());
    };
    ops.finish_device = [](void*, int d) { Bridge::rt_at(d).finish(); };
    ops.alloc_host = [](void*, size_t n) { return sycl::malloc_host(n, Bridge::rt_get().context()); };
    ops.free_host = [](void*, void* p) { Bridge::rt_get().free(p); };
    ops.alloc_device = [](void*, int d, size_t n) {
        auto& rt = Bridge::rt_at(d);
        return static_cast<uint8_t*>(sycl::malloc_device(n, rt.device(), rt.context()));
    };
    ops.free_device = [](void*, int d, void* p) { Bridge::rt_at(d).free(p); };
    ops.device_roundtrip = [](void*, int d, uint8_t* buf, const uint8_t* src, uint8_t* back, size_t n) {
        auto& rt = Bridge::rt_at(d);
        rt.compute().memcpy(buf, src, n).wait();
        rt.compute().memcpy(back, buf, n).wait();
    };
    ops.lock_resident = [](void*, uint8_t* base, uint64_t bytes, std::string& note) {
        return Bridge::lock_resident(base, bytes, note);
    };
    return ops;
}

template <class DeviceArenaT, class ErrorT, class Bridge, class StreamStatsT>
inline StreamStatsT run_stream_bandwidth(const uint8_t* src, uint64_t bytes, uint64_t chunk, int iters) {
    struct Ctx {
        std::unique_ptr<DeviceArenaT> held;
    } ctx;
    pb::StreamOps ops;
    ops.ctx = &ctx;
    ops.open = [](void* x, uint64_t n, std::string& why) {
        try {
            static_cast<Ctx*>(x)->held = std::make_unique<DeviceArenaT>(n);
        } catch (const ErrorT& e) {
            why = e.what();
            return false;
        }
        return true;
    };
    ops.copy = [](void* x, const uint8_t* s, uint64_t n) {
        Bridge::rt_get().copy_async(static_cast<Ctx*>(x)->held->base(), s, n);
    };
    ops.finish = [](void*) {
        auto& rt = Bridge::rt_get();
        rt.finish(rt.transfer());
    };
    return stream_bandwidth_with_ops<ErrorT, StreamStatsT>(src, bytes, chunk, iters, ops);
}
#endif // ARCHI_OWN_HAS_SYCL_PINNED_OPS

} // namespace archi_own::pinned_sycl_ops_b70
