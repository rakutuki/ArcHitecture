// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/device_runtime_ext_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/runtime/device_runtime_ext_b70.hpp - Host/state helpers extracted from device.cpp.
#pragma once

#include "b70_startup_policy.hpp"
#include "../../runtime/env_b70.hpp"
#include "../../runtime/device_runtime_b70.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <link.h>
#include <sys/ioctl.h>
#include <unistd.h>
#if defined(__has_include)
#if __has_include(<drm/xe_drm.h>)
#include <drm/drm.h>
#include <drm/xe_drm.h>
#define ARCHI_OWN_HAVE_XE_DRM 1
#endif
#endif
#endif

namespace archi_own::device_runtime_ext_b70 {

namespace devrt = archi_own::device_runtime_b70;

// -----------------------------------------------------------------------------
// Waiter registry RAII & watchdog / thread lifecycle helpers
// -----------------------------------------------------------------------------

template <class WaiterT>
class ScopedWaiter {
public:
    ScopedWaiter(std::mutex& mutex, std::list<WaiterT>& waiters, const char* what)
        : mutex_(mutex), waiters_(waiters) {
        std::lock_guard<std::mutex> lock(mutex_);
        it_ = waiters_.insert(waiters_.end(), WaiterT{std::chrono::steady_clock::now(), what});
    }
    ~ScopedWaiter() {
        std::lock_guard<std::mutex> lock(mutex_);
        waiters_.erase(it_);
    }
    ScopedWaiter(const ScopedWaiter&) = delete;
    ScopedWaiter& operator=(const ScopedWaiter&) = delete;

private:
    std::mutex& mutex_;
    std::list<WaiterT>& waiters_;
    typename std::list<WaiterT>::iterator it_;
};

template <class WaiterT, class FatalFn>
inline void run_watchdog(std::mutex& watch_mutex,
                         std::condition_variable& watch_cv,
                         const bool& stop_flag,
                         const std::list<WaiterT>& waiters,
                         FatalFn&& on_fatal) {
    std::unique_lock<std::mutex> lock(watch_mutex);
    struct WatchOps {
        std::condition_variable& cv;
        std::unique_lock<std::mutex>& lock;
        const bool& stop;
        const std::list<WaiterT>& list;
        const FatalFn& fatal;
        bool wait_stop(std::chrono::seconds interval) {
            return cv.wait_for(lock, interval, [this] { return stop; });
        }
        const std::list<WaiterT>& waiters() const { return list; }
        std::chrono::steady_clock::time_point now() const { return std::chrono::steady_clock::now(); }
        void on_hang(const devrt::HangReport& hang) const {
            const std::string msg = devrt::format_hang_diagnostic(hang);
            std::fputs(msg.c_str(), stderr);
            fatal("GPU wait exceeded the hang limit");
        }
    };
    devrt::WatchdogDriver<WatchOps> driver(WatchOps{watch_cv, lock, stop_flag, waiters, on_fatal});
    driver.run();
}

inline void stop_watchdog(std::mutex& watch_mutex,
                          std::condition_variable& watch_cv,
                          bool& stop_flag,
                          std::thread& watchdog) {
    {
        std::lock_guard<std::mutex> lock(watch_mutex);
        stop_flag = true;
    }
    watch_cv.notify_all();
    if (watchdog.joinable()) watchdog.join();
}

template <class FinishFn, class FatalFn>
inline void teardown_runtime(std::atomic<bool>& preload_stop,
                             std::thread& preload_thread,
                             FinishFn&& finish_fn,
                             FatalFn&& fatal_fn,
                             std::mutex& watch_mutex,
                             std::condition_variable& watch_cv,
                             bool& watch_stop,
                             std::thread& watchdog) {
    preload_stop.store(true, std::memory_order_relaxed);
    if (preload_thread.joinable()) preload_thread.join();
    try {
        finish_fn();
    } catch (const std::exception& e) {
        fatal_fn(e.what());
    }
    stop_watchdog(watch_mutex, watch_cv, watch_stop, watchdog);
}

template <class BuildOneFn>
struct KernelPreloadOps {
    std::atomic<bool>& stop;
    BuildOneFn& build;
    bool should_stop() const { return stop.load(std::memory_order_relaxed); }
    template <class KernelIdT>
    bool build_one(const KernelIdT& id) {
        try {
            return build(id);
        } catch (const std::exception&) {
            return false;
        }
    }
    bool trace_enabled() const { return archi::env::get("ARCHI_TRACE") != nullptr; }
    void emit_trace(const std::string& line) const { std::fputs(line.c_str(), stderr); }
};

template <class KernelIdsFn, class BuildOneFn>
inline void launch_kernel_preload(std::thread& preload_thread,
                                  std::atomic<bool>& preload_stop,
                                  KernelIdsFn&& get_ids,
                                  BuildOneFn&& build_one) {
    if (preload_thread.joinable()) return;
    preload_thread = std::thread(
        [&preload_stop, get_ids = std::forward<KernelIdsFn>(get_ids),
         build_one = std::forward<BuildOneFn>(build_one)]() mutable {
            KernelPreloadOps<decltype(build_one)> ops{preload_stop, build_one};
            (void) devrt::run_kernel_preload(get_ids(), ops);
        });
}

template <class FinishFn, class FreeFn, class FatalFn>
inline void safe_free_after_finish(void* pointer,
                                   FinishFn&& finish_fn,
                                   FreeFn&& free_fn,
                                   FatalFn&& fatal_fn) noexcept {
    if (!pointer) return;
    try {
        finish_fn();
        free_fn(pointer);
    } catch (const std::exception& e) {
        fatal_fn(e.what());
    }
}

// -----------------------------------------------------------------------------
// Runtime table & stream-owner lookup / stream pool registry helpers
// -----------------------------------------------------------------------------

template <class FailFn>
inline void validate_ordinal_full(int ordinal, int count, FailFn&& fail) {
    if (!devrt::valid_device_ordinal(ordinal, count)) {
        fail(devrt::format_invalid_device_error(ordinal, count));
    }
}

template <class FailFn>
inline void validate_ordinal_short(int ordinal, int count, FailFn&& fail) {
    if (!devrt::valid_device_ordinal(ordinal, count)) {
        fail(devrt::format_invalid_device_short_error(ordinal));
    }
}

template <class RuntimeT>
class RuntimeRegistry {
public:
    template <class FactoryFn, class FailFn>
    RuntimeT& get_or_create(int ordinal, int device_count, FactoryFn&& make_runtime, FailFn&& fail) {
        validate_ordinal_full(ordinal, device_count, fail);
        std::lock_guard<std::mutex> lock(mutex_);
        if (slots_.size() < static_cast<size_t>(device_count)) {
            slots_.resize(static_cast<size_t>(device_count));
        }
        auto& slot = slots_[static_cast<size_t>(ordinal)];
        if (!slot) slot.reset(make_runtime(ordinal));
        return *slot;
    }

    template <class PredFn>
    RuntimeT* find_if(PredFn&& pred) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& slot : slots_) {
            if (slot && pred(*slot)) return slot.get();
        }
        return nullptr;
    }

    std::vector<RuntimeT*> snapshot() {
        std::vector<RuntimeT*> out;
        std::lock_guard<std::mutex> lock(mutex_);
        out.reserve(slots_.size());
        for (auto& slot : slots_) {
            if (slot) out.push_back(slot.get());
        }
        return out;
    }

    template <class DrainFn, class OrdinalFn>
    void drain_all_noexcept(DrainFn&& drain, OrdinalFn&& ordinal_of) noexcept {
        std::vector<RuntimeT*> made;
        try {
            made = snapshot();
        } catch (...) {
            return;
        }
        for (RuntimeT* r : made) {
            try {
                drain(*r);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "Xe runtime: GPU %d not drained before the exit: %s\n",
                             ordinal_of(*r), e.what());
            }
        }
    }

private:
    std::mutex mutex_;
    std::vector<std::unique_ptr<RuntimeT>> slots_;
};

template <class QueueT>
inline bool stream_pool_owns(const QueueT* candidate,
                             const QueueT* compute,
                             const QueueT* transfer,
                             std::mutex& streams_mutex,
                             const std::list<QueueT>& streams) {
    if (candidate == compute || candidate == transfer) return true;
    std::lock_guard<std::mutex> lock(streams_mutex);
    for (const auto& q : streams) {
        if (&q == candidate) return true;
    }
    return false;
}

template <class QueueT, class FinishFn, class FailFn>
inline void stream_pool_destroy(QueueT* target,
                                const QueueT* compute,
                                const QueueT* transfer,
                                std::mutex& streams_mutex,
                                std::list<QueueT>& streams,
                                FinishFn&& finish_fn,
                                FailFn&& fail_fn) {
    if (!target) return;
    if (!stream_pool_owns(target, compute, transfer, streams_mutex, streams) ||
        target == compute || target == transfer) {
        fail_fn("destroy_stream: not an engine stream of the Xe runtime");
        return;
    }
    finish_fn(*target);
    std::lock_guard<std::mutex> lock(streams_mutex);
    streams.remove_if([target](const QueueT& q) { return &q == target; });
}

template <class QueueT, class OwnsFn, class GlobalOwnerFn, class FailFn>
inline QueueT& stream_pool_resolve(void* raw_stream,
                                   QueueT& compute,
                                   OwnsFn&& owns_fn,
                                   GlobalOwnerFn&& global_owner_fn,
                                   FailFn&& fail_fn) {
    if (!raw_stream) return compute;
    auto* q = static_cast<QueueT*>(raw_stream);
    if (!owns_fn(q) && global_owner_fn(q) == nullptr) {
        fail_fn("the stream is not a queue of the Xe runtime");
    }
    return *q;
}

template <class QueueT, class FinishFn>
inline void stream_pool_finish_all(QueueT& compute,
                                   QueueT& transfer,
                                   std::mutex& streams_mutex,
                                   std::list<QueueT>& streams,
                                   FinishFn&& finish_fn) {
    finish_fn(compute);
    finish_fn(transfer);
    std::vector<QueueT*> snapshot;
    {
        std::lock_guard<std::mutex> lock(streams_mutex);
        snapshot.reserve(streams.size());
        for (auto& q : streams) snapshot.push_back(&q);
    }
    for (auto* q : snapshot) finish_fn(*q);
}

// -----------------------------------------------------------------------------
// Host OS / environment helpers (libsycl path, IGC workaround, code cache, UMA)
// -----------------------------------------------------------------------------

inline std::string find_libsycl_path() {
    std::string lib = "?";
#ifndef _WIN32
    dl_iterate_phdr([](dl_phdr_info* info, size_t, void* out) {
        if (info->dlpi_name == nullptr || std::strstr(info->dlpi_name, "/libsycl.so") == nullptr) return 0;
        *static_cast<std::string*>(out) = info->dlpi_name;
        return 1;
    }, &lib);
#endif
    return lib;
}

inline std::string build_no_gpu_listed_message(const std::vector<std::string>& platform_names) {
    return devrt::format_no_gpu_listed(platform_names, find_libsycl_path());
}

struct CompilerWorkaroundState {
    bool set = false;      // the engine set IGC_EnableGEPSimplification=0
    std::string version;   // IGC's, when known
};

#if !defined(_WIN32)
inline bool detect_xe_gpu_from_xe2() {
#if defined(ARCHI_OWN_HAVE_XE_DRM)
    for (int minor = 128; minor < 192; ++minor) {
        const std::string node = "/dev/dri/renderD" + std::to_string(minor);
        const int fd = open(node.c_str(), O_RDWR | O_CLOEXEC);
        if (fd < 0) continue;
        char name[16] = {};
        drm_version ver{};
        ver.name_len = sizeof(name) - 1;
        ver.name = name;
        bool found = false;
        if (ioctl(fd, DRM_IOCTL_VERSION, &ver) == 0 && std::strcmp(name, "xe") == 0) {
            drm_xe_device_query q{};
            q.query = DRM_XE_DEVICE_QUERY_GT_LIST;
            if (ioctl(fd, DRM_IOCTL_XE_DEVICE_QUERY, &q) == 0 && q.size >= sizeof(drm_xe_query_gt_list)) {
                std::vector<uint64_t> buf((q.size + 7) / 8);
                q.data = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buf.data()));
                if (ioctl(fd, DRM_IOCTL_XE_DEVICE_QUERY, &q) == 0) {
                    const auto* list = reinterpret_cast<const drm_xe_query_gt_list*>(buf.data());
                    for (uint32_t i = 0; i < list->num_gt; ++i) {
                        if (list->gt_list[i].type == DRM_XE_QUERY_GT_TYPE_MAIN &&
                            list->gt_list[i].ip_ver_major >= 20) {
                            found = true;
                        }
                    }
                }
            }
        }
        close(fd);
        if (found) return true;
    }
#endif
    return false;
}
#endif

inline CompilerWorkaroundState detect_intel_compiler_workaround() {
    static const CompilerWorkaroundState done = [] {
        CompilerWorkaroundState w;
#if !defined(_WIN32)
        if (archi::env::get("IGC_EnableGEPSimplification") != nullptr || !detect_xe_gpu_from_xe2()) return w;
        void* lib = dlopen("libigc.so.2", RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) return w;
        devrt::IgcVersionCheck check;
        link_map* map = nullptr;
        char path[PATH_MAX];
        if (dlinfo(lib, RTLD_DI_LINKMAP, static_cast<void*>(&map)) == 0 && map != nullptr &&
            map->l_name != nullptr && realpath(map->l_name, path) != nullptr) {
            check = devrt::inspect_igc_library_path(path);
        }
        w.version = check.version;
        if (check.affected) setenv("IGC_EnableGEPSimplification", "0", 0);
        w.set = check.affected;
#endif
        return w;
    }();
    return done;
}

inline void enable_sycl_code_cache_env() {
    if (!devrt::should_enable_sycl_cache(archi::env::get("SYCL_CACHE_PERSISTENT"))) return;
#if defined(_WIN32)
    _putenv_s("SYCL_CACHE_PERSISTENT", "1");
#else
    setenv("SYCL_CACHE_PERSISTENT", "1", 0);
#endif
}

inline void finalize_igc_workaround_warning(const CompilerWorkaroundState& w,
                                            bool any_level_zero,
                                            std::string& workaround_version_out) {
    if (w.set && any_level_zero) {
        workaround_version_out = w.version.empty() ? "unknown" : w.version;
        const std::string msg = devrt::format_igc_workaround_warning(workaround_version_out);
        std::fputs(msg.c_str(), stderr);
    }
}

inline void apply_host_uma_limit(uint64_t& free_bytes) {
    static const uint64_t headroom = devrt::parse_uma_headroom_bytes(archi::env::get("ARCHI_UMA_HEADROOM_GIB"));
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        devrt::apply_uma_available_bytes(free_bytes, static_cast<uint64_t>(ms.ullAvailPhys), headroom);
    }
#else
    std::ifstream meminfo("/proc/meminfo");
    uint64_t avail = 0;
    if (devrt::parse_proc_meminfo_available_bytes(meminfo, avail)) {
        devrt::apply_uma_available_bytes(free_bytes, avail, headroom);
    }
#endif
}

// -----------------------------------------------------------------------------
// Device filtering, unusable reason formatting, selection & startup policy
// -----------------------------------------------------------------------------

inline std::string format_static_unusable_reason(bool has_usm_device,
                                                 bool has_usm_host,
                                                 bool has_fp16,
                                                 const std::vector<size_t>& subgroup_sizes) {
    if (std::string why = devrt::check_device_usm_and_fp16(has_usm_device, has_usm_host, has_fp16); !why.empty()) {
        return why;
    }
    if (!devrt::has_subgroup_size(subgroup_sizes, 32)) return "no 32-wide sub-groups";
    return {};
}

template <class DeviceT, class Ops>
inline std::string evaluate_device_unusable(const DeviceT& d,
                                            Ops& ops,
                                            bool skip_non_target_probe = false,
                                            double* probe_ms_out = nullptr) {
    if (std::string why = format_static_unusable_reason(ops.has_usm_device(d),
                                                        ops.has_usm_host(d),
                                                        ops.has_fp16(d),
                                                        ops.subgroup_sizes(d));
        !why.empty()) {
        return why;
    }
    const bool force_probe = devrt::env_flag_is_one(archi::env::get("ARCHI_FORCE_PROBE_KERNEL"));
    const bool skip_probe = skip_non_target_probe || archi_own::b70_startup::skip_probe_kernel_policy(
        ops.name(d),
        ops.is_level_zero(d),
        ops.is_gpu(d),
        static_cast<uint64_t>(ops.compute_units(d)),
        ops.global_mem_bytes(d),
        force_probe);
    if (!skip_probe) {
        const auto tp0 = std::chrono::steady_clock::now();
        const std::string err = ops.run_probe(d);
        if (probe_ms_out) {
            *probe_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
        if (!err.empty()) return devrt::format_probe_failure(err.c_str());
    }
    return {};
}

inline bool pci_matches_filter(const char* pci_env, bool pci_filter_set, const std::string& pci) {
    return !pci_filter_set || (!pci.empty() && std::string_view(pci_env).find(pci) != std::string_view::npos);
}

template <class DeviceT, class Ops>
inline std::vector<DeviceT> discover_and_select_devices(Ops&& ops) {
    const auto t_enum0 = std::chrono::steady_clock::now();
    std::vector<DeviceT> raw_devices;
    std::vector<devrt::DeviceCandidateMeta> meta;
    const auto all_gpus = ops.list_gpus();
    const double get_dev_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enum0).count();
    const char* pci_env = archi::env::get("ARCHI_GPU_PCI");
    const bool pci_filter_set = (pci_env != nullptr && *pci_env != '\0');
    const bool force_probe = devrt::env_flag_is_one(archi::env::get("ARCHI_FORCE_PROBE_KERNEL"));
    const char* env_skip_nt = archi::env::get("ARCHI_SKIP_NON_TARGET_PROBE");
    std::string dev_detail;
    for (const auto& d : all_gpus) {
        if (!ops.is_engine_backend(d)) continue;
        const auto td0 = std::chrono::steady_clock::now();
        devrt::DeviceCandidateMeta m;
        m.source_index = raw_devices.size();
        m.name = ops.name(d);
        m.pci = ops.pci(d);
        const bool is_igpu = ops.is_integrated(d);
        const bool pci_matches = pci_matches_filter(pci_env, pci_filter_set, m.pci);
        const bool skip_nt = archi_own::b70_startup::skip_non_target_probe_policy(
            is_igpu, pci_filter_set, pci_matches, force_probe, env_skip_nt);
        double probe_ms = 0.0;
        m.unusable_reason = evaluate_device_unusable(d, ops, skip_nt, &probe_ms);
        if (m.unusable_reason.empty()) {
            m.integrated = is_igpu;
            m.global_mem_bytes = ops.global_mem_bytes(d);
            m.compute_units = ops.compute_units(d);
        }
        const double dev_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        char dbuf[160];
        std::snprintf(dbuf, sizeof dbuf, " dev%zu=%.1f(probe=%.1f,igpu=%d)",
                      raw_devices.size(), dev_ms, probe_ms, is_igpu ? 1 : 0);
        dev_detail += dbuf;
        raw_devices.push_back(d);
        meta.push_back(std::move(m));
    }
    if (archi_own::b70_startup::subchrono_enabled()) {
        const double total_enum_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enum0).count();
        std::fprintf(stderr, "architec: device_enum_ms: get_devices=%.1f%s total=%.1f\n",
                     get_dev_ms, dev_detail.c_str(), total_enum_ms);
    }
    const devrt::DeviceSelectionResult sel = devrt::select_and_rank_devices(meta, pci_env);
    if (sel.no_candidates_listed) {
        ops.fail(build_no_gpu_listed_message(ops.platform_names()));
        return {};
    }
    if (!sel.error_message.empty()) {
        ops.fail(sel.error_message);
        return {};
    }
    std::vector<DeviceT> ordered;
    ordered.reserve(sel.ordered_indices.size());
    for (size_t idx : sel.ordered_indices) ordered.push_back(raw_devices[idx]);
    return ordered;
}

template <class MeasureFn>
inline bool measure_marks_with_subchrono(int ordinal, MeasureFn&& measure_fn) {
    const auto tm0 = std::chrono::steady_clock::now();
    const bool result = measure_fn();
    if (archi_own::b70_startup::subchrono_enabled()) {
        const double marks_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
        std::fprintf(stderr, "architec: runtime_init_ms: ordinal=%d measure_marks=%.1f\n", ordinal, marks_ms);
    }
    return result;
}

template <class NameFn, class WarmupFn, class BenchFn>
inline bool resolve_event_mark_mode(NameFn&& device_name, WarmupFn&& warmup_barrier, BenchFn&& run_bench) {
    if (const auto env_choice = devrt::parse_event_mark_env(archi::env::get("ARCHI_EVENT_MARK"))) return *env_choice;
    try {
        const auto dec = archi_own::b70_startup::event_mark_policy(device_name(), false);
        if (dec.has_value()) {
            // one cheap submit keeps the Level Zero lazy init here, not in the first cold prefill
            warmup_barrier();
            std::fputs("architec: b70_startup_policy: event mark -> barrier [bench skipped]\n", stderr);
            std::fflush(stderr);
            return *dec;
        }
    } catch (const std::exception&) {
    }
    constexpr devrt::MarkBenchConfig kCfg{};
    try {
        return run_bench(kCfg);
    } catch (const std::exception&) {
        return false;
    }
}

// -----------------------------------------------------------------------------
// DeviceInfo assembly & capability summary formatting
// -----------------------------------------------------------------------------

struct RawDeviceFacts {
    int ordinal = -1;
    std::string name;
    devrt::BackendKind backend = devrt::BackendKind::Other;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    std::string driver_version;
    std::string platform_version;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    bool free_bytes_known = false;
    uint32_t compute_units = 0;
    std::string pci;
    bool integrated = false;
    std::vector<size_t> subgroup_sizes;
    bool fp64 = false;
    bool host_usm = false;
    bool device_usm = false;
};

template <class DeviceInfoT>
inline DeviceInfoT assemble_device_info(const RawDeviceFacts& facts, uint64_t vram_limit) {
    DeviceInfoT out;
    out.ordinal = facts.ordinal;
    out.name = facts.name;
    out.backend = devrt::backend_display_name(facts.backend);
    out.vendor_id = facts.vendor_id;
    out.device_id = facts.device_id;
    out.driver_version = facts.driver_version;
    out.platform_version = facts.platform_version;
    out.total_bytes = facts.total_bytes;
    out.free_bytes = facts.free_bytes;
    out.free_bytes_known = facts.free_bytes_known;
    uint64_t free = out.free_bytes_known ? out.free_bytes : out.total_bytes;
    devrt::apply_vram_limit_math(free, out.total_bytes, vram_limit, 0);
    if (out.free_bytes_known) out.free_bytes = free;
    out.compute_units = facts.compute_units;
    out.pci = facts.pci;
    out.integrated = facts.integrated;
    out.subgroup_sizes = facts.subgroup_sizes;
    out.fp64 = facts.fp64;
    out.host_usm = facts.host_usm;
    out.device_usm = facts.device_usm;
    return out;
}

template <class DeviceInfoT>
inline std::string format_capability_summary(const DeviceInfoT& info) {
    std::string sg_list;
    for (size_t i = 0; i < info.subgroup_sizes.size(); ++i) {
        if (i != 0) sg_list += ',';
        sg_list += std::to_string(info.subgroup_sizes[i]);
    }
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "[%d] %s (%s, pci=%s, cu=%u, vram=%.1f MiB, igpu=%d, fp64=%d, usm=%d/%d, sg=[%s])",
                  info.ordinal, info.name.c_str(), info.backend.c_str(), info.pci.c_str(),
                  info.compute_units, static_cast<double>(info.total_bytes) / (1024.0 * 1024.0),
                  info.integrated ? 1 : 0, info.fp64 ? 1 : 0,
                  info.device_usm ? 1 : 0, info.host_usm ? 1 : 0, sg_list.c_str());
    return std::string(buf);
}

// -----------------------------------------------------------------------------
// DeviceArena RAII bookkeeping (cursor, alignment, capacity check, overflow)
// -----------------------------------------------------------------------------

class ArenaBookkeeper {
public:
    ArenaBookkeeper() = default;
    ArenaBookkeeper(void* base, uint64_t capacity) noexcept : base_(base), capacity_(capacity), used_(0) {}

    static constexpr bool is_power_of_two(uint64_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }

    static std::string format_overflow_error(uint64_t requested, uint64_t align, uint64_t used, uint64_t capacity) {
        char buf[192];
        std::snprintf(buf, sizeof buf,
                      "DeviceArena overflow: requested %llu bytes (align %llu), used %llu / %llu bytes",
                      static_cast<unsigned long long>(requested),
                      static_cast<unsigned long long>(align),
                      static_cast<unsigned long long>(used),
                      static_cast<unsigned long long>(capacity));
        return std::string(buf);
    }

    devrt::ArenaBumpResult bump(uint64_t bytes, uint64_t align = 256) noexcept {
        return devrt::arena_bump_alloc(base_, capacity_, used_, bytes, align);
    }

    void* base() const noexcept { return base_; }
    uint64_t capacity() const noexcept { return capacity_; }
    uint64_t used() const noexcept { return used_; }
    uint64_t remaining() const noexcept { return capacity_ >= used_ ? (capacity_ - used_) : 0; }

private:
    void* base_ = nullptr;
    uint64_t capacity_ = 0;
    uint64_t used_ = 0;
};

template <class GetRuntimeFn, class MakeOpsFn, class FailFn>
inline devrt::ArenaAllocation arena_create_checked(uint64_t bytes,
                                                   bool poison,
                                                   GetRuntimeFn&& get_runtime,
                                                   MakeOpsFn&& make_ops,
                                                   FailFn&& fail) {
    if (!devrt::valid_arena_bytes(bytes)) fail("DeviceArena requires nonzero bytes");
    auto& rt = get_runtime();
    return devrt::arena_initialize(bytes, poison, make_ops(rt));
}

template <class FailFn>
inline void* arena_alloc_checked(void* base,
                                 uint64_t capacity,
                                 uint64_t& used,
                                 uint64_t bytes,
                                 uint64_t align,
                                 FailFn&& fail) {
    const devrt::ArenaBumpResult res = devrt::arena_bump_alloc(base, capacity, used, bytes, align);
    if (res.error != nullptr) fail(res.error);
    return res.ptr;
}

}  // namespace archi_own::device_runtime_ext_b70
