// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <string>

namespace archi::gpu {

using Stream = void*;
struct Event;
struct Graph;

const char* last_error();

std::string failure_report(const std::exception& e);

Stream stream_create(bool high_priority = false);

Stream stream_create_copy();
void stream_destroy(Stream s);
bool stream_sync(Stream s);

enum class Status { Done, Pending, Failed };

Status stream_status(Stream s);

bool stream_idle(Stream s);
bool device_sync();

void* alloc_device(size_t bytes);

void* alloc_host(size_t bytes);

void pin_reserve_take();
void pin_reserve_release_soft();
void pin_reserve_release();
template <class T> bool alloc_device(T** p, size_t bytes) { *p = static_cast<T*>(alloc_device(bytes)); return *p; }
template <class T> bool alloc_host(T** p, size_t bytes) { *p = static_cast<T*>(alloc_host(bytes)); return *p; }

void free(const void* p);

bool is_host_usm(const void* p);
inline bool device_pointer(void** d, const void* h) {
    *d = is_host_usm(h) ? const_cast<void*>(h) : nullptr;
    return *d != nullptr;
}

bool kernels_read_host(const void* p);
bool kernels_read_registered();

bool copy(void* dst, const void* src, size_t bytes);
bool copy_async(void* dst, const void* src, size_t bytes, Stream s);

bool copy_async_after(void* dst, const void* src, size_t bytes, Stream s, const Event* after, Event* done);

bool copy2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, Stream s);
bool memset(void* dst, int value, size_t bytes);
bool memset_async(void* dst, int value, size_t bytes, Stream s);

bool mem_info(size_t* free_bytes, size_t* total_bytes);

struct VmemSegment;
bool vmem_supported();
size_t vmem_granularity();
void* vmem_reserve(size_t bytes);
void vmem_free(void* va, size_t bytes);

VmemSegment* vmem_map(void* va, size_t bytes);

void vmem_unmap(void* va, size_t bytes, VmemSegment* seg);

VmemSegment* vmem_new(size_t bytes);
bool vmem_attach(VmemSegment* seg, void* va, size_t bytes);
bool vmem_detach(void* va, size_t bytes);
void vmem_delete(VmemSegment* seg);

bool device_speed(int device, int* units, int* khz);

bool host_register(void* p, size_t bytes);

bool host_register_on(int device, void* p, size_t bytes);

bool peer_access(int a, int b);

std::string device_name(int device);
void host_unregister_on(int device, void* p);
void host_unregister(void* p);

bool launch_host(Stream s, std::function<void()> fn);

bool event_create(Event** e, bool timing = false);
void event_destroy(Event* e);

bool event_record(Event* e, Stream s);

Status event_status(const Event* e);

bool event_query(const Event* e);
bool event_sync(const Event* e);

bool stream_wait_event(Stream s, const Event* e);

bool event_elapsed_ms(float* ms, const Event* from, const Event* to);

bool begin_capture(Stream s);

bool end_capture(Stream s, Graph** out);

void abandon_capture(Stream s);

bool stream_fork(Stream from, Stream to);

bool stream_join(Stream into, Stream from);
bool is_capturing(Stream s);
bool graph_launch(const Graph* g, Stream s);
size_t graph_nodes(const Graph* g);

void graph_destroy(Graph* g);

}
