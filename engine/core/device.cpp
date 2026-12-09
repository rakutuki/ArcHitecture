// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/on_device.hpp"
#include "runtime/env_b70.hpp"
#include "archi/core/runtime.hpp"
#include "archi/core/stall_hook.hpp"
#include "runtime/sycl_device_backend_b70.hpp"

#include <cstdlib>
#include <string>
#include <vector>

namespace archi::core {
namespace {

namespace devrt = archi_own::device_runtime_b70;
namespace devext = archi_own::device_runtime_ext_b70;
namespace sdb = archi_own::sycl_device_backend_b70;
constexpr archi_own::core_gpu_m18_b70::Thrower<DeviceError> kRaise{};

struct ProbeKernel;

std::string g_workaround_version;

const std::vector<sycl::device>& engine_devices() {
    static const std::vector<sycl::device> devices =
        sdb::init_engine_devices<ProbeKernel, DeviceError>(g_workaround_version);
    return devices;
}

thread_local int t_current = 0;

[[maybe_unused]] void probe_kernel_instance(sycl::queue& q) { q.single_task<ProbeKernel>([] {}); }

[[noreturn]] void fatal(const char* message) {
    sdb::fatal_terminate(message, [] { archi::core::run_stall_hook(); });
}

devext::RuntimeRegistry<Runtime>& runtime_registry() {
    static devext::RuntimeRegistry<Runtime> reg;
    return reg;
}

}

std::string compiler_workaround() {
    (void) engine_devices();
    return g_workaround_version;
}

int current_device() { return t_current; }

void set_current_device(int device) {
    devext::validate_ordinal_full(device, Runtime::count(), kRaise);
    t_current = device;
}

void restore_current_device(int device) noexcept { t_current = device; }

int Runtime::count() { return static_cast<int>(engine_devices().size()); }
Runtime& Runtime::get() { return at(t_current); }

Runtime& Runtime::at(int ordinal) {
    return runtime_registry().get_or_create(
        ordinal, count(),
        [](int ord) { return new Runtime(ord, engine_devices()[static_cast<size_t>(ord)]); },
        kRaise);
}

Runtime* Runtime::owner(const void* pointer) { return sdb::owner_of_ptr(runtime_registry(), pointer); }

Runtime* Runtime::owner_of_stream(const void* stream) {
    return sdb::owner_of_stream(runtime_registry(), stream, [](Runtime& r, const sycl::queue* q) { return r.owns(q); });
}

sycl::async_handler Runtime::handler() { return sdb::make_async_handler(error_mutex_, error_); }

Runtime::Runtime(int ordinal, const sycl::device& device)
    : ordinal_(ordinal), device_(device), context_(device_),
      compute_(context_, device_, handler(), sycl::property::queue::in_order{}),
      transfer_(context_, device_, handler(), sycl::property::queue::in_order{}),
      watchdog_([this] { watch(); }) {
    marks_by_barrier_ = devext::measure_marks_with_subchrono(ordinal, [this] { return measure_marks(); });
}

bool Runtime::measure_marks() { return sdb::measure_marks(device_, context_, compute_); }

sycl::queue* Runtime::create_stream(bool high_priority) {
    return sdb::create_stream(streams_mutex_, streams_, context_, device_, handler(), high_priority);
}

sycl::queue* Runtime::create_copy_stream() { return create_stream(); }
std::string Runtime::device_status() { return archi_own::device_host_b70::device_status_unknown(); }

void Runtime::destroy_stream(sycl::queue* stream) {
    devext::stream_pool_destroy(stream, &compute_, &transfer_, streams_mutex_, streams_,
                                [this](sycl::queue& q) { finish(q); }, kRaise);
}

bool Runtime::owns(const sycl::queue* queue) {
    return devext::stream_pool_owns(queue, &compute_, &transfer_, streams_mutex_, streams_);
}

sycl::queue& Runtime::stream(void* stream) {
    return devext::stream_pool_resolve(stream, compute_,
                                       [this](const sycl::queue* q) { return owns(q); },
                                       [](const sycl::queue* q) { return owner_of_stream(q); }, kRaise);
}

void Runtime::preload_kernels() { sdb::preload_kernels(preload_, preload_stop_, context_, device_); }

Runtime::~Runtime() {
    devext::teardown_runtime(preload_stop_, preload_, [this] { finish(); }, [](const char* m) { fatal(m); },
                             watch_mutex_, watch_cv_, stop_, watchdog_);
}

void Runtime::watch() {
    devext::run_watchdog(watch_mutex_, watch_cv_, stop_, waiters_, [](const char* m) { fatal(m); });
}

void Runtime::check_async() { sdb::check_async_error(error_mutex_, error_); }

sycl::event Runtime::copy_async(void* dst, const void* src, uint64_t bytes,
                                const std::vector<sycl::event>& dependencies) {
    return sdb::copy_async(error_mutex_, error_, transfer_, dst, src, bytes, dependencies);
}

sycl::event Runtime::compute_after(const std::vector<sycl::event>& dependencies) {
    return sdb::compute_after(error_mutex_, error_, compute_, dependencies);
}

void Runtime::wait(sycl::event event, const char* what) {
    sdb::wait_event(watch_mutex_, waiters_, error_mutex_, error_, std::move(event), what);
}

void Runtime::finish(sycl::queue& queue) {
    sdb::finish_queue<DeviceError>(owns(&queue), queue, compute_, transfer_,
                                   [this](sycl::event ev, const char* lbl) { wait(std::move(ev), lbl); });
}

void Runtime::finish() {
    devext::stream_pool_finish_all(compute_, transfer_, streams_mutex_, streams_, [this](sycl::queue& q) { finish(q); });
}

void Runtime::finish_all() noexcept {
    runtime_registry().drain_all_noexcept([](Runtime& r) { r.finish(); }, [](const Runtime& r) { return r.ordinal(); });
}

void Runtime::free(void* pointer) noexcept {
    sdb::free_usm(pointer, context_, [this] { finish(); }, [](const char* m) { fatal(m); });
}

uint64_t vram_limit_bytes() {
    static const uint64_t v = devrt::parse_env_mib(archi::env::get("ARCHI_VRAM_LIMIT_MIB"));
    return v;
}

uint64_t max_alloc_limit_bytes() {
    static const uint64_t v = devrt::parse_env_mib(archi::env::get("ARCHI_MAX_ALLOC_MIB"));
    return v;
}

bool integrated_gpu(const sycl::device& d) { return sdb::integrated_gpu(d); }
void apply_uma_limit(uint64_t& free) { devext::apply_host_uma_limit(free); }
void apply_vram_limit(uint64_t& free, uint64_t& total, uint64_t held) {
    devrt::apply_vram_limit_math(free, total, vram_limit_bytes(), held);
}
uint64_t max_alloc_bytes() { return sdb::max_alloc_bytes_of(Runtime::get().device(), max_alloc_limit_bytes()); }

DeviceInfo device_info(int ordinal) {
    devext::validate_ordinal_short(ordinal, Runtime::count(), kRaise);
    return sdb::collect_device_info<DeviceInfo>(ordinal, engine_devices()[static_cast<size_t>(ordinal)], vram_limit_bytes());
}

DeviceArena::DeviceArena(uint64_t bytes, int ordinal, bool poison) : capacity_(bytes), ordinal_(ordinal) {
    const devrt::ArenaAllocation alloc = sdb::arena_create<Runtime, DeviceError>(
        bytes, poison, [this, ordinal]() -> Runtime& { runtime_ = &Runtime::at(ordinal); return *runtime_; });
    raw_ = alloc.raw;
    base_ = alloc.base;
}

DeviceArena::~DeviceArena() { runtime_->free(raw_); }

void* DeviceArena::alloc(uint64_t bytes, uint64_t align) {
    return devext::arena_alloc_checked(base_, capacity_, used_, bytes, align, kRaise);
}

}
