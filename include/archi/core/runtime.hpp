// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/core/device.hpp"
#include "runtime/host_iface_helpers_b70.hpp"
#include <sycl/sycl.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <list>
#include <mutex>
#include <string>
#include <thread>

namespace archi::core {

bool integrated_gpu(const sycl::device& d);

std::string compiler_workaround();

class Runtime {
public:

    static Runtime& get();
    static Runtime& at(int ordinal);

    static int count();

    static Runtime* owner(const void* pointer);

    static Runtime* owner_of_stream(const void* stream);
    int ordinal() const { return ordinal_; }
    ~Runtime();
    sycl::queue& compute() { return compute_; }
    sycl::queue& transfer() { return transfer_; }
    const sycl::device& device() const { return device_; }
    const sycl::context& context() const { return context_; }

    sycl::queue* create_stream(bool high_priority = false);

    sycl::queue* create_copy_stream();

    std::string device_status();
    void destroy_stream(sycl::queue* stream);
    sycl::queue& stream(void* stream);

    sycl::event copy_async(void* dst, const void* src, uint64_t bytes,
                           const std::vector<sycl::event>& dependencies = {});
    sycl::event compute_after(const std::vector<sycl::event>& dependencies);

    void wait(sycl::event event, const char* what = "event");
    void finish(sycl::queue& queue);

    void finish();

    static void finish_all() noexcept;

    void free(void* pointer) noexcept;

    void preload_kernels();

    void wait_preload() { archi::runtime::join_if_joinable(preload_); }

    void stop_preload() {
        preload_stop_.store(true, std::memory_order_relaxed);
        wait_preload();
    }

    bool marks_by_barrier() const { return marks_by_barrier_; }

private:
    struct Waiter {
        std::chrono::steady_clock::time_point since;
        const char* what;
    };
    Runtime(int ordinal, const sycl::device& device);
    void check_async();
    sycl::async_handler handler();
    bool owns(const sycl::queue* queue);
    void watch();
    bool measure_marks();
    int ordinal_;
    std::mutex error_mutex_;
    std::exception_ptr error_;
    sycl::device device_;
    sycl::context context_;
    sycl::queue compute_, transfer_;
    std::mutex streams_mutex_;
    std::list<sycl::queue> streams_;
    std::mutex watch_mutex_;
    std::condition_variable watch_cv_;
    std::list<Waiter> waiters_;
    bool stop_ = false;
    std::thread watchdog_;
    std::atomic<bool> preload_stop_{false};
    std::thread preload_;
    bool marks_by_barrier_ = false;
};

}
