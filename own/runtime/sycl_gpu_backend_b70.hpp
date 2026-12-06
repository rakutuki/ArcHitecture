// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "gpu_host_m17_b70.hpp"
#include "gpu_runtime_core_b70.hpp"
#include "../kernels/copy2d_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <utility>

#if __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>
#include <sycl/ext/oneapi/virtual_mem/physical_mem.hpp>
#include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>
#define ARCHI_OWN_HAS_SYCL_GPU_BACKEND 1
#else
#define ARCHI_OWN_HAS_SYCL_GPU_BACKEND 0
#endif

namespace archi_own::sycl_gpu_backend_b70 {

namespace grc = archi_own::gpu_runtime_core_b70;
namespace gh = archi_own::gpu_host_m17_b70;

inline constexpr int select_device_ordinal(int device, int current) noexcept {
    return device < 0 ? current : device;
}

inline constexpr int mhz_to_khz(uint32_t mhz) noexcept {
    return static_cast<int>(mhz) * 1000;
}

inline constexpr bool should_use_profiling_tag(bool timing, bool marks_by_barrier) noexcept {
    return timing || !marks_by_barrier;
}

inline constexpr bool should_skip_copy(size_t bytes) noexcept {
    return bytes == 0;
}

inline constexpr bool should_skip_copy2d(size_t width, size_t height) noexcept {
    return width == 0 || height == 0;
}

template <class GraphT>
inline size_t graph_node_count(const GraphT* g) noexcept {
    return g ? g->nodes : 0;
}

inline bool is_null_graph_error(const void* g) {
    if (g != nullptr) return false;
    grc::set_error("graph_launch: null graph");
    return true;
}

#if ARCHI_OWN_HAS_SYCL_GPU_BACKEND
namespace sx = sycl::ext::oneapi::experimental;

struct SyclEvent {
    std::optional<sycl::event> ev;
    bool timing = false;
};

struct SyclGraph {
    sx::command_graph<sx::graph_state::executable> exec;
    size_t nodes = 0;
};

struct SyclVmemSegment {
    sx::physical_mem mem;
};

struct BackendState {
    grc::LiveLedger live;
    grc::PinReserve pin;
    grc::CaptureRegistry<sycl::queue, sx::command_graph<sx::graph_state::modifiable>> captures;
};

template <class Bridge>
inline sycl::queue& queue_of(typename Bridge::Stream s) {
    if (!s) return Bridge::rt().compute();
    auto* owner = Bridge::owner_of_stream(s);
    if (!owner) Bridge::throw_invalid_stream();
    return owner->stream(s);
}

template <class Bridge>
inline auto& rt_of(typename Bridge::Stream s) {
    if (!s) return Bridge::rt();
    auto* owner = Bridge::owner_of_stream(s);
    return owner ? *owner : Bridge::rt();
}

template <class Bridge>
inline std::string refusal_state(const BackendState& st) {
    return st.live.refusal_state(
        [](uint64_t& free_bytes) {
            const auto& d = Bridge::rt().device();
            if (!d.has(sycl::aspect::ext_intel_free_memory)) return false;
            free_bytes = d.template get_info<sycl::ext::intel::info::device::free_memory>();
            return true;
        },
        [](uint64_t& mem_free, uint64_t& cached) {
            return Bridge::rt().device().get_backend() == sycl::backend::ext_oneapi_level_zero &&
                   Bridge::free_and_cached(mem_free, cached);
        });
}

template <class Bridge>
inline typename Bridge::Status fail_query(const char* what, const std::exception& e) {
    return grc::fail_query(what, e, Bridge::Status::Failed, [](const std::exception& ex, int& ur) {
        if (const auto* se = dynamic_cast<const sycl::exception*>(&ex)) {
            ur = static_cast<int>(sycl::detail::get_ur_error(*se));
            return true;
        }
        return false;
    });
}

inline sycl::event memset_pieces(sycl::queue& queue, void* dst, int value, size_t bytes) {
    return grc::memset_pieces<sycl::event>(dst, value, bytes, [&](uint8_t* p, int v, size_t n) {
        return queue.memset(p, v, n);
    });
}

template <class Bridge>
inline void* host_usm_nothrow(size_t bytes) {
    try {
        return sycl::malloc_host(bytes, Bridge::rt().context());
    } catch (const std::exception&) {
        return nullptr;
    }
}

template <class Bridge>
inline bool mem_info(const BackendState& st, size_t* free_bytes, size_t* total_bytes) {
    return gh::guarded<bool>("mem_info", false, [&] {
        const auto& d = Bridge::rt().device();
        if (!d.has(sycl::aspect::ext_intel_free_memory)) {
            grc::set_error(gh::kMemInfoNoReport);
            return false;
        }
        uint64_t free = d.template get_info<sycl::ext::intel::info::device::free_memory>();
        uint64_t total = d.template get_info<sycl::info::device::global_mem_size>();
        if (Bridge::integrated_gpu(d)) Bridge::apply_uma_limit(free);
        Bridge::apply_vram_limit(free, total, st.live.held_on(Bridge::rt().ordinal()));
        if (free_bytes) *free_bytes = static_cast<size_t>(free);
        if (total_bytes) *total_bytes = static_cast<size_t>(total);
        return true;
    });
}

template <class Bridge>
inline std::string failure_report(const BackendState& st, const std::exception& e) {
    return grc::failure_report(
        e,
        [](const std::exception& ex, int& sycl_code, int& ur_result) {
            if (const auto* se = dynamic_cast<const sycl::exception*>(&ex)) {
                sycl_code = se->code().value();
                ur_result = static_cast<int>(sycl::detail::get_ur_error(*se));
                return true;
            }
            return false;
        },
        []() { return Bridge::rt().device_status(); },
        [&st](size_t* free_b, size_t* total_b) { return mem_info<Bridge>(st, free_b, total_b); });
}

template <class Bridge>
inline typename Bridge::Stream stream_create(bool high_priority) {
    return gh::guarded<typename Bridge::Stream>("stream_create", nullptr, [&] {
        return Bridge::rt().create_stream(high_priority);
    });
}

template <class Bridge>
inline typename Bridge::Stream stream_create_copy() {
    return gh::guarded<typename Bridge::Stream>("stream_create_copy", nullptr, [] {
        return Bridge::rt().create_copy_stream();
    });
}

template <class Bridge>
inline void stream_destroy(typename Bridge::Stream s) {
    gh::run("stream_destroy", [&] { rt_of<Bridge>(s).destroy_stream(static_cast<sycl::queue*>(s)); });
}

template <class Bridge>
inline bool stream_sync(typename Bridge::Stream s) {
    return gh::ok("stream_sync", [&] { rt_of<Bridge>(s).finish(queue_of<Bridge>(s)); });
}

template <class Bridge>
inline typename Bridge::Status stream_status(typename Bridge::Stream s) {
    try {
        return queue_of<Bridge>(s).ext_oneapi_empty() ? Bridge::Status::Done : Bridge::Status::Pending;
    } catch (const std::exception& e) {
        return fail_query<Bridge>("stream query", e);
    }
}

template <class Bridge>
inline bool stream_idle(typename Bridge::Stream s) {
    return stream_status<Bridge>(s) == Bridge::Status::Done;
}

template <class Bridge>
inline bool device_sync() {
    return gh::ok("device_sync", [] { Bridge::rt().finish(); });
}

template <class Bridge>
inline void free_usm(BackendState& st, const void* p) {
    st.live.record_free(p);
    auto* owner = Bridge::owner_of_ptr(p);
    (owner ? *owner : Bridge::rt()).free(const_cast<void*>(p));
}

template <class Bridge>
inline void* alloc_device(BackendState& st, size_t bytes) {
    return gh::guarded<void*>("alloc_device", nullptr, [&]() -> void* {
        void* p = sycl::malloc_device(bytes, Bridge::rt().device(), Bridge::rt().context());
        if (!p) {
            grc::set_error(gh::alloc_refused("alloc_device", bytes, refusal_state<Bridge>(st)));
            return nullptr;
        }
        st.live.record_alloc(p, bytes, Bridge::rt().ordinal());
        return p;
    });
}

template <class Bridge>
inline void* alloc_host(BackendState& st, size_t bytes) {
    return gh::guarded<void*>("alloc_host", nullptr, [&]() -> void* {
        void* p = st.pin.alloc_with_fallback(
            bytes,
            [](size_t n) { return sycl::malloc_host(n, Bridge::rt().context()); },
            [&st](const void* ptr) { free_usm<Bridge>(st, ptr); });
        if (!p) grc::set_error(gh::alloc_refused("alloc_host", bytes));
        return p;
    });
}

template <class Bridge>
inline void pin_reserve_take(BackendState& st) {
    st.pin.take(
        []() -> uint64_t {
            bool cuda = false;
            try {
                cuda = Bridge::rt().device().get_backend() == sycl::backend::ext_oneapi_cuda;
            } catch (const std::exception&) {
            }
            return gh::pin_reserve_mib(true, cuda);
        },
        host_usm_nothrow<Bridge>);
}

template <class Bridge>
inline void pin_reserve_release_soft(BackendState& st) {
    st.pin.release_soft([&st](const void* p) { free_usm<Bridge>(st, p); });
}

template <class Bridge>
inline void pin_reserve_release(BackendState& st) {
    st.pin.release_all([&st](const void* p) { free_usm<Bridge>(st, p); });
}

template <class Bridge>
inline bool vmem_supported() {
    return gh::guarded<bool>("vmem_supported", false, [] {
        return Bridge::rt().device().has(sycl::aspect::ext_oneapi_virtual_mem);
    });
}

template <class Bridge>
inline size_t vmem_granularity() {
    return gh::guarded<size_t>("vmem_granularity", 0, [] {
        return sx::get_mem_granularity(Bridge::rt().device(), Bridge::rt().context(),
                                       sx::granularity_mode::recommended);
    });
}

template <class Bridge>
inline void* vmem_reserve(size_t bytes) {
    return gh::guarded<void*>("vmem_reserve", nullptr, [&] {
        return reinterpret_cast<void*>(sx::reserve_virtual_mem(bytes, Bridge::rt().context()));
    });
}

template <class Bridge>
inline void vmem_free(void* va, size_t bytes) {
    gh::run("vmem_free", [&] {
        sx::free_virtual_mem(reinterpret_cast<uintptr_t>(va), bytes, Bridge::rt().context());
    });
}

template <class Bridge, class SegT>
inline SegT* vmem_map(void* va, size_t bytes) {
    return gh::guarded<SegT*>("vmem_map", nullptr, [&] {
        auto* seg = new SegT{{sx::physical_mem(Bridge::rt().device(), Bridge::rt().context(), bytes)}};
        try {
            seg->mem.map(reinterpret_cast<uintptr_t>(va), bytes, sx::address_access_mode::read_write);
        } catch (...) {
            delete seg;
            throw;
        }
        return seg;
    });
}

template <class Bridge, class SegT>
inline void vmem_unmap(void* va, size_t bytes, SegT* seg) {
    gh::run("vmem_unmap", [&] { sx::unmap(va, bytes, Bridge::rt().context()); });
    delete seg;
}

template <class Bridge, class SegT>
inline SegT* vmem_new(size_t bytes) {
    return gh::guarded<SegT*>("vmem_new", nullptr, [&] {
        return new SegT{{sx::physical_mem(Bridge::rt().device(), Bridge::rt().context(), bytes)}};
    });
}

template <class SegT>
inline bool vmem_attach(SegT* seg, void* va, size_t bytes) {
    return gh::ok("vmem_attach", [&] {
        seg->mem.map(reinterpret_cast<uintptr_t>(va), bytes, sx::address_access_mode::read_write);
    });
}

template <class Bridge>
inline bool vmem_detach(void* va, size_t bytes) {
    return gh::ok("vmem_detach", [&] { sx::unmap(va, bytes, Bridge::rt().context()); });
}

template <class SegT>
inline void vmem_delete(SegT* seg) {
    delete seg;
}

template <class Bridge>
inline bool is_host_usm(const void* p) {
    if (!p) return false;
    return gh::guarded<bool>("is_host_usm", false, [&] {
        const auto* owner = Bridge::owner_of_ptr(p);
        return owner && sycl::get_pointer_type(p, owner->context()) == sycl::usm::alloc::host;
    });
}

template <class Bridge>
inline bool kernels_read_host(const void* p) {
    if (!p) return false;
    return gh::guarded<bool>("kernels_read_host", false, [&] {
        return Bridge::owner_of_ptr(p) == &Bridge::rt() &&
               sycl::get_pointer_type(p, Bridge::rt().context()) == sycl::usm::alloc::host;
    });
}

template <class Bridge>
inline bool kernels_read_registered() {
    return Bridge::rt().device().get_backend() != sycl::backend::ext_oneapi_level_zero;
}

template <class Bridge>
inline bool copy(void* dst, const void* src, size_t bytes) {
    return should_skip_copy(bytes) ||
           gh::ok("copy", [&] { Bridge::rt().wait(Bridge::rt().compute().memcpy(dst, src, bytes), "synchronous copy"); });
}

template <class Bridge>
inline bool copy_async(void* dst, const void* src, size_t bytes, typename Bridge::Stream s) {
    return should_skip_copy(bytes) || gh::ok("copy_async", [&] { queue_of<Bridge>(s).memcpy(dst, src, bytes); });
}

template <class Bridge, class EventT>
inline bool copy_async_after(void* dst, const void* src, size_t bytes, typename Bridge::Stream s,
                             const EventT* after, EventT* done) {
    return gh::ok("copy_async_after", [&] {
        const sycl::event e = queue_of<Bridge>(s).submit([&](sycl::handler& h) {
            if (after != nullptr && after->ev) h.depends_on(*after->ev);
            if (bytes > 0) h.memcpy(dst, src, bytes);
        });
        if (done != nullptr) done->ev = e;
    });
}

template <class Bridge>
inline bool copy2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                         typename Bridge::Stream s) {
    return should_skip_copy2d(width, height) ||
           gh::ok("copy2d_async", [&] {
               archi_own::copy2d_b70::launch_copy2d_async(queue_of<Bridge>(s), dst, dpitch, src, spitch, width, height);
           });
}

template <class Bridge>
inline bool memset_sync(void* dst, int value, size_t bytes) {
    return should_skip_copy(bytes) ||
           gh::ok("memset", [&] {
               Bridge::rt().wait(memset_pieces(Bridge::rt().compute(), dst, value, bytes), "synchronous memset");
           });
}

template <class Bridge>
inline bool memset_async(void* dst, int value, size_t bytes, typename Bridge::Stream s) {
    return should_skip_copy(bytes) ||
           gh::ok("memset_async", [&] { memset_pieces(queue_of<Bridge>(s), dst, value, bytes); });
}

template <class Bridge>
inline bool device_speed(int device, int* units, int* khz) {
    return gh::ok("device_speed", [&] {
        const int ord = select_device_ordinal(device, Bridge::current_device());
        const auto& d = Bridge::rt_at(ord).device();
        *units = static_cast<int>(d.template get_info<sycl::info::device::max_compute_units>());
        *khz = mhz_to_khz(d.template get_info<sycl::info::device::max_clock_frequency>());
    });
}

template <class Bridge>
inline bool host_register(void* p, size_t bytes) {
    return gh::ok("host_register", [&] { sx::prepare_for_device_copy(p, bytes, Bridge::rt().context()); });
}

template <class Bridge>
inline bool host_register_on(int device, void* p, size_t bytes) {
    return gh::ok("host_register_on", [&] { sx::prepare_for_device_copy(p, bytes, Bridge::rt_at(device).context()); });
}

template <class Bridge>
inline bool peer_access(int a, int b) {
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
    try {
        sycl::device da = Bridge::rt_at(a).device();
        const sycl::device& db = Bridge::rt_at(b).device();
        if (da.get_backend() != db.get_backend()) return false;
        return da.ext_oneapi_can_access_peer(db, sycl::ext::oneapi::peer_access::access_supported);
    } catch (const std::exception&) {
        return false;
    }
#else
    (void) a;
    (void) b;
    return false;
#endif
}

template <class Bridge>
inline std::string device_name(int device) {
    return gh::guarded<std::string>("device_name", {}, [&] {
        return Bridge::rt_at(device).device().template get_info<sycl::info::device::name>();
    });
}

template <class Bridge>
inline void host_unregister_on(int device, void* p) {
    gh::run("host_unregister_on", [&] { sx::release_from_device_copy(p, Bridge::rt_at(device).context()); });
}

template <class Bridge>
inline void host_unregister(void* p) {
    gh::run("host_unregister", [&] { sx::release_from_device_copy(p, Bridge::rt().context()); });
}

template <class Bridge>
inline bool launch_host(typename Bridge::Stream s, std::function<void()> fn) {
    return gh::ok("launch_host", [&] {
        queue_of<Bridge>(s).submit([&](sycl::handler& h) { h.host_task([fn = std::move(fn)] { fn(); }); });
    });
}

template <class EventT>
inline bool event_create(EventT** e, bool timing) {
    *e = new EventT();
    (*e)->timing = timing;
    return true;
}

template <class EventT>
inline void event_destroy(EventT* e) {
    delete e;
}

template <class Bridge, class EventT>
inline bool event_record(EventT* e, typename Bridge::Stream s) {
    return gh::ok("event_record", [&] {
        auto& queue = queue_of<Bridge>(s);
        e->ev = should_use_profiling_tag(e->timing, rt_of<Bridge>(s).marks_by_barrier())
                    ? sx::submit_profiling_tag(queue)
                    : queue.ext_oneapi_submit_barrier();
    });
}

template <class Bridge, class EventT>
inline typename Bridge::Status event_status(const EventT* e) {
    if (!e->ev) return Bridge::Status::Done;
    try {
        return e->ev->template get_info<sycl::info::event::command_execution_status>() ==
                       sycl::info::event_command_status::complete
                   ? Bridge::Status::Done
                   : Bridge::Status::Pending;
    } catch (const std::exception& ex) {
        return fail_query<Bridge>("event query", ex);
    }
}

template <class Bridge, class EventT>
inline bool event_query(const EventT* e) {
    return event_status<Bridge>(e) == Bridge::Status::Done;
}

template <class Bridge, class EventT>
inline bool event_sync(const EventT* e) {
    return !e->ev || gh::ok("event_sync", [&] { Bridge::rt().wait(*e->ev, "event sync"); });
}

template <class Bridge, class EventT>
inline bool stream_wait_event(typename Bridge::Stream s, const EventT* e) {
    return !e->ev || gh::ok("stream_wait_event", [&] { queue_of<Bridge>(s).ext_oneapi_submit_barrier({*e->ev}); });
}

template <class EventT>
inline bool event_elapsed_ms(float* ms, const EventT* from, const EventT* to) {
    const std::string why = gh::elapsed_check(static_cast<bool>(from->ev), static_cast<bool>(to->ev),
                                              from->timing, to->timing);
    if (!why.empty()) {
        grc::set_error(why);
        return false;
    }
    return gh::ok("event_elapsed_ms", [&] {
        *ms = gh::ns_to_ms(from->ev->template get_profiling_info<sycl::info::event_profiling::command_end>(),
                           to->ev->template get_profiling_info<sycl::info::event_profiling::command_end>());
    });
}

template <class Bridge>
inline bool begin_capture(BackendState& st, typename Bridge::Stream s) {
    return gh::guarded<bool>("begin_capture", false, [&] {
        std::string err;
        if (st.captures.begin(
                queue_of<Bridge>(s),
                [](sycl::queue& q_ref) {
                    return sx::command_graph<sx::graph_state::modifiable>(q_ref.get_context(), q_ref.get_device());
                },
                err))
            return true;
        grc::set_error(std::move(err));
        return false;
    });
}

template <class Bridge, class GraphT>
inline bool end_capture(BackendState& st, typename Bridge::Stream s, GraphT** out) {
    *out = nullptr;
    return gh::guarded<bool>("end_capture", false, [&] {
        std::string err;
        if (st.captures.end(
                queue_of<Bridge>(s),
                [out](auto& graph, size_t nodes) { *out = new GraphT{{graph.finalize(), nodes}}; },
                err))
            return true;
        grc::set_error(std::move(err));
        return false;
    });
}

template <class Bridge>
inline void abandon_capture(BackendState& st, typename Bridge::Stream s) {
    gh::run("abandon_capture", [&] { st.captures.abandon(queue_of<Bridge>(s)); });
}

template <class Bridge>
inline bool stream_fork(BackendState& st, typename Bridge::Stream from, typename Bridge::Stream to) {
    return gh::guarded<bool>("stream_fork", false, [&] {
        auto& a = queue_of<Bridge>(from);
        auto& b = queue_of<Bridge>(to);
        std::string err;
        if (!st.captures.fork_if_capturing(a, b, err)) {
            grc::set_error(std::move(err));
            return false;
        }
        const sycl::event e = a.ext_oneapi_submit_barrier();
        b.ext_oneapi_submit_barrier({e});
        return true;
    });
}

template <class Bridge>
inline bool stream_join(BackendState& st, typename Bridge::Stream into, typename Bridge::Stream from) {
    return gh::ok("stream_join", [&] {
        auto& a = queue_of<Bridge>(into);
        auto& b = queue_of<Bridge>(from);
        const sycl::event e = b.ext_oneapi_submit_barrier();
        a.ext_oneapi_submit_barrier({e});
        st.captures.join_if_capturing(b);
    });
}

template <class Bridge>
inline bool is_capturing(const BackendState& st, typename Bridge::Stream s) {
    return gh::guarded<bool>("is_capturing", false, [&] { return st.captures.is_capturing(queue_of<Bridge>(s)); });
}

template <class Bridge, class GraphT>
inline bool graph_launch(const GraphT* g, typename Bridge::Stream s) {
    if (is_null_graph_error(g)) return false;
    return gh::ok("graph_launch", [&] { queue_of<Bridge>(s).ext_oneapi_graph(g->exec); });
}

template <class Bridge, class GraphT>
inline void graph_destroy(GraphT* g) {
    if (!g) return;
    gh::run("graph_destroy", [] { Bridge::rt().finish(); });
    delete g;
}
#endif // ARCHI_OWN_HAS_SYCL_GPU_BACKEND

} // namespace archi_own::sycl_gpu_backend_b70
