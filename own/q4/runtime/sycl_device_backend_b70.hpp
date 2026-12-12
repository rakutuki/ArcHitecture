// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/sycl_device_backend_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
#pragma once

#include "../../runtime/core_gpu_m18_b70.hpp"
#include "../../runtime/device_host_b70.hpp"
#include "../../runtime/device_runtime_b70.hpp"
#include "device_runtime_ext_b70.hpp"
#include "q4_selective_spirv_q4.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#define ARCHI_OWN_HAS_SYCL_DEVICE_BACKEND 1
#else
#define ARCHI_OWN_HAS_SYCL_DEVICE_BACKEND 0
#endif

namespace archi_own::sycl_device_backend_b70 {

namespace devrt = archi_own::device_runtime_b70;
namespace devext = archi_own::device_runtime_ext_b70;
namespace dh = archi_own::device_host_b70;

inline void check_async_error(std::mutex& error_mutex, std::exception_ptr& error) {
    std::lock_guard<std::mutex> lock(error_mutex);
    if (error) std::rethrow_exception(error);
}

template <class ErrorT>
inline void require_owned_queue(bool owned) {
    if (!owned) throw ErrorT("cannot drain a queue not owned by the Xe runtime");
}

inline const char* select_queue_drain_label(bool is_compute, bool is_transfer) noexcept {
    return devrt::queue_drain_label(is_compute, is_transfer);
}

template <class StallHookFn>
[[noreturn]] inline void fatal_terminate(const char* message, StallHookFn&& run_stall_hook) {
    std::fputs(dh::format_fatal_message(message).c_str(), stderr);
    std::fflush(stderr);
    run_stall_hook();
    std::_Exit(1);
}

#if ARCHI_OWN_HAS_SYCL_DEVICE_BACKEND

inline devrt::BackendKind classify_backend(const sycl::device& d) {
    const auto b = d.get_backend();
    if (b == sycl::backend::ext_oneapi_level_zero) return devrt::BackendKind::LevelZero;
    if (b == sycl::backend::ext_oneapi_cuda) return devrt::BackendKind::Cuda;
    if (b == sycl::backend::ext_oneapi_hip) return devrt::BackendKind::Hip;
    return devrt::BackendKind::Other;
}

inline bool integrated_gpu(const sycl::device& d) {
    return d.has(sycl::aspect::ext_oneapi_is_integrated_gpu);
}

inline std::string pci_of(const sycl::device& d) {
    const bool has_pci = d.has(sycl::aspect::ext_intel_pci_address);
    return devrt::normalize_pci_address(
        has_pci, has_pci ? d.get_info<sycl::ext::intel::info::device::pci_address>() : std::string{});
}

template <class ProbeKernel, class ErrorT>
inline std::vector<sycl::device> find_devices() {
    struct EnumOps {
        std::vector<sycl::device> list_gpus() const { return sycl::device::get_devices(sycl::info::device_type::gpu); }
        bool is_engine_backend(const sycl::device& d) const { return devrt::is_engine_backend(classify_backend(d)); }
        std::string name(const sycl::device& d) const { return d.get_info<sycl::info::device::name>(); }
        std::string pci(const sycl::device& d) const { return pci_of(d); }
        bool is_integrated(const sycl::device& d) const { return integrated_gpu(d); }
        bool is_level_zero(const sycl::device& d) const {
            return d.get_backend() == sycl::backend::ext_oneapi_level_zero;
        }
        bool is_gpu(const sycl::device& d) const { return d.is_gpu(); }
        bool has_usm_device(const sycl::device& d) const { return d.has(sycl::aspect::usm_device_allocations); }
        bool has_usm_host(const sycl::device& d) const { return d.has(sycl::aspect::usm_host_allocations); }
        bool has_fp16(const sycl::device& d) const { return d.has(sycl::aspect::fp16); }
        std::vector<size_t> subgroup_sizes(const sycl::device& d) const {
            return d.get_info<sycl::info::device::sub_group_sizes>();
        }
        uint32_t compute_units(const sycl::device& d) const {
            return d.get_info<sycl::info::device::max_compute_units>();
        }
        uint64_t global_mem_bytes(const sycl::device& d) const {
            return d.get_info<sycl::info::device::global_mem_size>();
        }
        std::string run_probe(const sycl::device& d) const {
            try {
                const sycl::context ctx(d);
                (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(
                    ctx, {d}, {sycl::get_kernel_id<ProbeKernel>()});
                return {};
            } catch (const sycl::exception& e) {
                return e.what();
            }
        }
        std::vector<std::string> platform_names() const {
            std::vector<std::string> out;
            for (const auto& p : sycl::platform::get_platforms()) {
                out.push_back(p.get_info<sycl::info::platform::name>());
            }
            return out;
        }
        void fail(const std::string& msg) const { throw ErrorT(msg); }
    };
    return devext::discover_and_select_devices<sycl::device>(EnumOps{});
}

template <class ProbeKernel, class ErrorT>
inline std::vector<sycl::device> init_engine_devices(std::string& workaround_version) {
    devext::enable_sycl_code_cache_env();
    const auto w = devext::detect_intel_compiler_workaround();
    std::vector<sycl::device> found = find_devices<ProbeKernel, ErrorT>();
    const bool has_l0 = std::any_of(found.begin(), found.end(), [](const sycl::device& d) {
        return d.get_backend() == sycl::backend::ext_oneapi_level_zero;
    });
    devext::finalize_igc_workaround_warning(w, has_l0, workaround_version);
    return found;
}

inline sycl::async_handler make_async_handler(std::mutex& error_mutex, std::exception_ptr& error) {
    return [&error_mutex, &error](sycl::exception_list errors) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error && errors.size()) error = *errors.begin();
    };
}

inline bool measure_marks(const sycl::device& device, const sycl::context& context, sycl::queue& compute) {
    return devext::resolve_event_mark_mode(
        [&] { return device.get_info<sycl::info::device::name>(); },
        [&] { compute.ext_oneapi_submit_barrier().wait(); },
        [&](const devrt::MarkBenchConfig& cfg) {
            sycl::queue q(context, device, sycl::property::queue::in_order{});
            std::vector<sycl::event> held(static_cast<size_t>(cfg.marks_per_round));
            struct BenchOps {
                sycl::queue& q;
                std::vector<sycl::event>& held;
                double cost_us(bool tag) {
                    q.wait();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (auto& e : held)
                        e = tag ? sycl::ext::oneapi::experimental::submit_profiling_tag(q)
                                : q.ext_oneapi_submit_barrier();
                    q.ext_oneapi_submit_barrier().wait();
                    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                }
            };
            return devrt::run_mark_benchmark(BenchOps{q, held}, cfg);
        });
}

inline sycl::queue* create_stream(std::mutex& streams_mutex, std::list<sycl::queue>& streams,
                                  const sycl::context& context, const sycl::device& device,
                                  sycl::async_handler handler, bool high_priority) {
    std::lock_guard<std::mutex> lock(streams_mutex);
#if defined(SYCL_EXT_ONEAPI_QUEUE_PRIORITY)
    if (high_priority) {
        return &streams.emplace_back(context, device, std::move(handler),
                                     sycl::property_list{sycl::property::queue::in_order{},
                                                         sycl::ext::oneapi::property::queue::priority_high{}});
    }
#else
    (void) high_priority;
#endif
    return &streams.emplace_back(context, device, std::move(handler), sycl::property::queue::in_order{});
}

inline void preload_kernels(std::thread& preload, std::atomic<bool>& preload_stop,
                            const sycl::context& context, const sycl::device& device) {
    namespace qsel = archi_own::q4_selective_spirv;
    const bool sel_on = qsel::selective_spirv_enabled();
    const qsel::SelectiveSpirvConfig cfg = qsel::active_config();
    if (!sel_on || !cfg.configured) {
        std::fprintf(stderr, "architec: selective_spirv: active=0 reason=%s\n",
                     !sel_on ? "kill-switch" : "unconfigured");
        devext::launch_kernel_preload(
            preload, preload_stop,
            [] { return sycl::get_kernel_ids(); },
            [&context, &device](const sycl::kernel_id& id) {
                (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(context, {device}, {id});
                return true;
            });
        return;
    }
    if (preload.joinable()) return;
    std::vector<sycl::kernel_id> all_ids = sycl::get_kernel_ids();
    std::vector<sycl::kernel_id> selected;
    selected.reserve(all_ids.size());
    for (const auto& id : all_ids) {
        const char* nm = id.get_name();
        if (nm == nullptr || qsel::should_preload_kernel(nm, cfg)) selected.push_back(id);
    }
    const size_t n_all = all_ids.size(), n_sel = selected.size(), n_skip = n_all - n_sel;
    const std::string qtypes_str = qsel::format_qtypes_summary(cfg);
    std::fprintf(stderr,
                 "architec: selective_spirv: active=1 selected=%zu/%zu skipped=%zu loop=%d cvec=%d had=%d qtypes=[%s]\n",
                 n_sel, n_all, n_skip, cfg.loop_active ? 1 : 0, cfg.cvec_active ? 1 : 0,
                 cfg.hadamard_active ? 1 : 0, qtypes_str.c_str());

    preload = std::thread([&preload_stop, context, device, ids = std::move(selected), n_skip]() {
        const auto t0 = std::chrono::steady_clock::now();
        int built = 0, not_for_gpu = 0;
        bool stopped = false;
        constexpr size_t kChunk = 64;
        std::vector<sycl::kernel_id> chunk;
        chunk.reserve(kChunk);
        for (size_t base = 0; base < ids.size(); base += kChunk) {
            if (preload_stop.load(std::memory_order_relaxed)) { stopped = true; break; }
            const size_t end = std::min(ids.size(), base + kChunk);
            chunk.assign(ids.begin() + static_cast<std::ptrdiff_t>(base),
                         ids.begin() + static_cast<std::ptrdiff_t>(end));
            try {
                (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(context, {device}, chunk);
                built += static_cast<int>(chunk.size());
            } catch (const std::exception&) {
                for (const auto& id : chunk) {
                    if (preload_stop.load(std::memory_order_relaxed)) { stopped = true; break; }
                    try {
                        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(context, {device}, {id});
                        ++built;
                    } catch (const std::exception&) {
                        ++not_for_gpu;
                    }
                }
            }
        }
        if (!stopped && archi::env::get("ARCHI_TRACE") != nullptr) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                         "architec trace: %d kernels built ahead in %.1f ms (%zu skipped by selective_spirv, %d not for this GPU)\n",
                         built, ms, n_skip, not_for_gpu);
        }
    });
}

template <class RuntimeT>
inline RuntimeT* owner_of_ptr(devext::RuntimeRegistry<RuntimeT>& reg, const void* pointer) {
    if (!pointer) return nullptr;
    return reg.find_if([pointer](const RuntimeT& r) {
        return sycl::get_pointer_type(pointer, r.context()) != sycl::usm::alloc::unknown;
    });
}

template <class RuntimeT, class OwnsFn>
inline RuntimeT* owner_of_stream(devext::RuntimeRegistry<RuntimeT>& reg, const void* stream, OwnsFn&& owns_fn) {
    return reg.find_if([stream, &owns_fn](RuntimeT& r) {
        return owns_fn(r, static_cast<const sycl::queue*>(stream));
    });
}

inline sycl::event copy_async(std::mutex& error_mutex, std::exception_ptr& error, sycl::queue& transfer,
                              void* dst, const void* src, uint64_t bytes,
                              const std::vector<sycl::event>& dependencies) {
    check_async_error(error_mutex, error);
    return transfer.memcpy(dst, src, bytes, dependencies);
}

inline sycl::event compute_after(std::mutex& error_mutex, std::exception_ptr& error, sycl::queue& compute,
                                 const std::vector<sycl::event>& dependencies) {
    check_async_error(error_mutex, error);
    return compute.ext_oneapi_submit_barrier(dependencies);
}

template <class WaiterT>
inline void wait_event(std::mutex& watch_mutex, std::list<WaiterT>& waiters,
                       std::mutex& error_mutex, std::exception_ptr& error,
                       sycl::event event, const char* what) {
    devext::ScopedWaiter<WaiterT> guard(watch_mutex, waiters, what);
    event.wait_and_throw();
    check_async_error(error_mutex, error);
}

template <class ErrorT, class WaitFn>
inline void finish_queue(bool owned, sycl::queue& queue, const sycl::queue& compute, const sycl::queue& transfer,
                         WaitFn&& wait_fn) {
    require_owned_queue<ErrorT>(owned);
    wait_fn(queue.ext_oneapi_submit_barrier(), select_queue_drain_label(&queue == &compute, &queue == &transfer));
}

template <class FinishFn, class FatalFn>
inline void free_usm(void* pointer, const sycl::context& context, FinishFn&& finish_fn, FatalFn&& fatal_fn) noexcept {
    devext::safe_free_after_finish(
        pointer,
        std::forward<FinishFn>(finish_fn),
        [&context](void* p) { sycl::free(p, context); },
        std::forward<FatalFn>(fatal_fn));
}

inline uint64_t max_alloc_bytes_of(const sycl::device& d, uint64_t limit_bytes) {
    const uint64_t dev = d.get_info<sycl::info::device::max_mem_alloc_size>();
    return devrt::clamp_max_alloc_bytes(dev, limit_bytes);
}

template <class DeviceInfoT>
inline DeviceInfoT collect_device_info(int ordinal, const sycl::device& d, uint64_t vram_limit) {
    devext::RawDeviceFacts f;
    f.ordinal = ordinal;
    f.name = d.get_info<sycl::info::device::name>();
    f.backend = classify_backend(d);
    f.vendor_id = d.get_info<sycl::info::device::vendor_id>();
    f.device_id = d.has(sycl::aspect::ext_intel_device_id)
                      ? d.get_info<sycl::ext::intel::info::device::device_id>()
                      : 0;
    f.driver_version = d.get_info<sycl::info::device::driver_version>();
    f.platform_version = d.get_platform().get_info<sycl::info::platform::version>();
    f.total_bytes = d.get_info<sycl::info::device::global_mem_size>();
    if (d.has(sycl::aspect::ext_intel_free_memory)) {
        try {
            f.free_bytes = d.get_info<sycl::ext::intel::info::device::free_memory>();
            f.free_bytes_known = true;
        } catch (const sycl::exception&) {
        }
    }
    f.compute_units = d.get_info<sycl::info::device::max_compute_units>();
    f.pci = pci_of(d);
    f.integrated = integrated_gpu(d);
    f.subgroup_sizes = d.get_info<sycl::info::device::sub_group_sizes>();
    f.fp64 = d.has(sycl::aspect::fp64);
    f.host_usm = d.has(sycl::aspect::usm_host_allocations);
    f.device_usm = d.has(sycl::aspect::usm_device_allocations);
    return devext::assemble_device_info<DeviceInfoT>(f, vram_limit);
}

template <class RuntimeT, class ErrorT, class GetRuntimeFn>
inline devrt::ArenaAllocation arena_create(uint64_t bytes, bool poison, GetRuntimeFn&& get_rt) {
    struct ArenaOps {
        RuntimeT& rt;
        sycl::event last_event{};
        void fail(const std::string& msg) { throw ErrorT(msg); }
        void* allocate(uint64_t n) { return sycl::malloc_device(n, rt.device(), rt.context()); }
        void poison_chunk(uint8_t* ptr, int byte_val, uint64_t n) {
            last_event = rt.compute().memset(ptr, byte_val, n);
        }
        void wait_poison(const char* what) { rt.wait(last_event, what); }
        void free_raw(void* ptr) { rt.free(ptr); }
    };
    constexpr archi_own::core_gpu_m18_b70::Thrower<ErrorT> raise{};
    return devext::arena_create_checked(
        bytes, poison,
        std::forward<GetRuntimeFn>(get_rt),
        [](RuntimeT& rt) { return ArenaOps{rt}; },
        raise);
}

#endif // ARCHI_OWN_HAS_SYCL_DEVICE_BACKEND

} // namespace archi_own::sycl_device_backend_b70
