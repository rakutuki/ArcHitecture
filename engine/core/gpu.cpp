// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/gpu.hpp"
#include "archi/core/device.hpp"
#include "archi/core/on_device.hpp"
#include "archi/core/runtime.hpp"
#include "archi/platform/memory.hpp"

#include "runtime/sycl_gpu_backend_b70.hpp"

namespace archi::gpu {

namespace sb = archi_own::sycl_gpu_backend_b70;
namespace grc = archi_own::gpu_runtime_core_b70;

struct Event : sb::SyclEvent {};
struct Graph : sb::SyclGraph {};
struct VmemSegment : sb::SyclVmemSegment {};

namespace {

sb::BackendState g_state;

struct GpuBridge {
    using Status = archi::gpu::Status;
    using Stream = archi::gpu::Stream;
    static core::Runtime& rt() { return core::Runtime::get(); }
    static core::Runtime& rt_at(int device) { return core::Runtime::at(device); }
    static core::Runtime* owner_of_ptr(const void* p) { return core::Runtime::owner(p); }
    static core::Runtime* owner_of_stream(Stream s) { return core::Runtime::owner_of_stream(s); }
    static int current_device() { return core::current_device(); }
    static bool integrated_gpu(const sycl::device& d) { return core::integrated_gpu(d); }
    static void apply_uma_limit(uint64_t& free) { core::apply_uma_limit(free); }
    static void apply_vram_limit(uint64_t& free, uint64_t& total, uint64_t held) {
        core::apply_vram_limit(free, total, held);
    }
    static bool free_and_cached(uint64_t& mem_free, uint64_t& cached) {
        return archi::platform::free_and_cached(mem_free, cached);
    }
    [[noreturn]] static void throw_invalid_stream() {
        throw core::DeviceError("the stream is not a queue of the Xe runtime");
    }
};

}

const char* last_error() { return grc::last_error(); }
std::string failure_report(const std::exception& e) { return sb::failure_report<GpuBridge>(g_state, e); }

Stream stream_create(bool high_priority) { return sb::stream_create<GpuBridge>(high_priority); }
Stream stream_create_copy() { return sb::stream_create_copy<GpuBridge>(); }
void stream_destroy(Stream s) { sb::stream_destroy<GpuBridge>(s); }
bool stream_sync(Stream s) { return sb::stream_sync<GpuBridge>(s); }
Status stream_status(Stream s) { return sb::stream_status<GpuBridge>(s); }
bool stream_idle(Stream s) { return sb::stream_idle<GpuBridge>(s); }
bool device_sync() { return sb::device_sync<GpuBridge>(); }

void* alloc_device(size_t bytes) { return sb::alloc_device<GpuBridge>(g_state, bytes); }
void* alloc_host(size_t bytes) { return sb::alloc_host<GpuBridge>(g_state, bytes); }
void pin_reserve_take() { sb::pin_reserve_take<GpuBridge>(g_state); }
void pin_reserve_release_soft() { sb::pin_reserve_release_soft<GpuBridge>(g_state); }
void pin_reserve_release() { sb::pin_reserve_release<GpuBridge>(g_state); }
void free(const void* p) { sb::free_usm<GpuBridge>(g_state, p); }

bool vmem_supported() { return sb::vmem_supported<GpuBridge>(); }
size_t vmem_granularity() { return sb::vmem_granularity<GpuBridge>(); }
void* vmem_reserve(size_t bytes) { return sb::vmem_reserve<GpuBridge>(bytes); }
void vmem_free(void* va, size_t bytes) { sb::vmem_free<GpuBridge>(va, bytes); }
VmemSegment* vmem_map(void* va, size_t bytes) { return sb::vmem_map<GpuBridge, VmemSegment>(va, bytes); }
void vmem_unmap(void* va, size_t bytes, VmemSegment* seg) { sb::vmem_unmap<GpuBridge>(va, bytes, seg); }
VmemSegment* vmem_new(size_t bytes) { return sb::vmem_new<GpuBridge, VmemSegment>(bytes); }
bool vmem_attach(VmemSegment* seg, void* va, size_t bytes) { return sb::vmem_attach(seg, va, bytes); }
bool vmem_detach(void* va, size_t bytes) { return sb::vmem_detach<GpuBridge>(va, bytes); }
void vmem_delete(VmemSegment* seg) { sb::vmem_delete(seg); }

bool is_host_usm(const void* p) { return sb::is_host_usm<GpuBridge>(p); }
bool kernels_read_host(const void* p) { return sb::kernels_read_host<GpuBridge>(p); }
bool kernels_read_registered() { return sb::kernels_read_registered<GpuBridge>(); }

bool copy(void* dst, const void* src, size_t bytes) { return sb::copy<GpuBridge>(dst, src, bytes); }
bool copy_async(void* dst, const void* src, size_t bytes, Stream s) { return sb::copy_async<GpuBridge>(dst, src, bytes, s); }
bool copy_async_after(void* dst, const void* src, size_t bytes, Stream s, const Event* after, Event* done) {
    return sb::copy_async_after<GpuBridge>(dst, src, bytes, s, after, done);
}
bool copy2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, Stream s) {
    return sb::copy2d_async<GpuBridge>(dst, dpitch, src, spitch, width, height, s);
}
bool memset(void* dst, int value, size_t bytes) { return sb::memset_sync<GpuBridge>(dst, value, bytes); }
bool memset_async(void* dst, int value, size_t bytes, Stream s) { return sb::memset_async<GpuBridge>(dst, value, bytes, s); }

bool mem_info(size_t* free_bytes, size_t* total_bytes) { return sb::mem_info<GpuBridge>(g_state, free_bytes, total_bytes); }
bool device_speed(int device, int* units, int* khz) { return sb::device_speed<GpuBridge>(device, units, khz); }
bool host_register(void* p, size_t bytes) { return sb::host_register<GpuBridge>(p, bytes); }
bool host_register_on(int device, void* p, size_t bytes) { return sb::host_register_on<GpuBridge>(device, p, bytes); }
bool peer_access(int a, int b) { return sb::peer_access<GpuBridge>(a, b); }
std::string device_name(int device) { return sb::device_name<GpuBridge>(device); }
void host_unregister_on(int device, void* p) { sb::host_unregister_on<GpuBridge>(device, p); }
void host_unregister(void* p) { sb::host_unregister<GpuBridge>(p); }
bool launch_host(Stream s, std::function<void()> fn) { return sb::launch_host<GpuBridge>(s, std::move(fn)); }

bool event_create(Event** e, bool timing) { return sb::event_create(e, timing); }
void event_destroy(Event* e) { sb::event_destroy(e); }
bool event_record(Event* e, Stream s) { return sb::event_record<GpuBridge>(e, s); }
Status event_status(const Event* e) { return sb::event_status<GpuBridge>(e); }
bool event_query(const Event* e) { return sb::event_query<GpuBridge>(e); }
bool event_sync(const Event* e) { return sb::event_sync<GpuBridge>(e); }
bool stream_wait_event(Stream s, const Event* e) { return sb::stream_wait_event<GpuBridge>(s, e); }
bool event_elapsed_ms(float* ms, const Event* from, const Event* to) { return sb::event_elapsed_ms(ms, from, to); }

bool begin_capture(Stream s) { return sb::begin_capture<GpuBridge>(g_state, s); }
bool end_capture(Stream s, Graph** out) { return sb::end_capture<GpuBridge>(g_state, s, out); }
void abandon_capture(Stream s) { sb::abandon_capture<GpuBridge>(g_state, s); }
bool stream_fork(Stream from, Stream to) { return sb::stream_fork<GpuBridge>(g_state, from, to); }
bool stream_join(Stream into, Stream from) { return sb::stream_join<GpuBridge>(g_state, into, from); }
bool is_capturing(Stream s) { return sb::is_capturing<GpuBridge>(g_state, s); }
bool graph_launch(const Graph* g, Stream s) { return sb::graph_launch<GpuBridge>(g, s); }
size_t graph_nodes(const Graph* g) { return sb::graph_node_count(g); }
void graph_destroy(Graph* g) { sb::graph_destroy<GpuBridge>(g); }

}
