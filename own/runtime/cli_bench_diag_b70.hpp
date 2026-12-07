// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOGDI
#    define NOGDI
#  endif
#  pragma push_macro("near")
#  pragma push_macro("far")
#  pragma push_macro("ERROR")
#  include <windows.h>
#  undef near
#  undef far
#  undef ERROR
#  pragma pop_macro("ERROR")
#  pragma pop_macro("far")
#  pragma pop_macro("near")
#else
#  include <fcntl.h>
#  include <unistd.h>
#endif

namespace archi_own::cli_bench_diag_b70 {

struct HwBenchOps {
    void* (*alloc_aligned)(size_t bytes, void* ctx) = nullptr;
    void (*free_aligned)(void* ptr, void* ctx) = nullptr;
    bool (*alloc_host)(void** out, size_t bytes, void* ctx) = nullptr;
    bool (*alloc_device)(void** out, size_t bytes, void* ctx) = nullptr;
    void (*free_gpu)(void* ptr, void* ctx) = nullptr;
    bool (*copy)(void* dst, const void* src, size_t bytes, void* ctx) = nullptr;
    bool (*copy_async)(void* dst, const void* src, size_t bytes, void* stream, void* ctx) = nullptr;
    bool (*memset)(void* dst, int value, size_t bytes, void* ctx) = nullptr;
    bool (*event_create)(void** out_event, bool timing, void* ctx) = nullptr;
    bool (*event_record)(void* event, void* stream, void* ctx) = nullptr;
    bool (*event_sync)(void* event, void* ctx) = nullptr;
    bool (*event_elapsed_ms)(float* out_ms, void* start_ev, void* end_ev, void* ctx) = nullptr;
    void (*event_destroy)(void* event, void* ctx) = nullptr;
    void* (*stream_create)(void* ctx) = nullptr;
    bool (*stream_sync)(void* stream, void* ctx) = nullptr;
    void (*stream_destroy)(void* stream, void* ctx) = nullptr;
    void (*pin_thread)(int core, void* ctx) = nullptr;
    std::vector<int> (*physical_cores)(bool include_smt, void* ctx) = nullptr;
    uint64_t (*total_physical_memory)(void* ctx) = nullptr;
    int (*gpu_count)(void* ctx) = nullptr;
    int (*current_device)(void* ctx) = nullptr;
    void (*set_device)(int dev, void* ctx) = nullptr;
    std::string (*device_name)(int dev, void* ctx) = nullptr;
    bool (*host_register)(int dev, void* ptr, size_t bytes, void* ctx) = nullptr;
    void (*host_unregister)(int dev, void* ptr, void* ctx) = nullptr;
    bool (*peer_access_test)(int dev0, int dev1, void* ctx) = nullptr;
    void (*record_link_reading)(int dev, double gbps, void* ctx) = nullptr;
    int (*kernel_bench_run)(const std::string& pack, void* ctx) = nullptr;
    void* ctx = nullptr;
};

namespace detail {

struct DeviceScope {
    const HwBenchOps& ops;
    int prev = 0;
    bool restore = false;

    DeviceScope(const HwBenchOps& o, int dev) : ops(o) {
        if (ops.current_device && ops.set_device) {
            prev = ops.current_device(ops.ctx);
            if (prev != dev) {
                ops.set_device(dev, ops.ctx);
                restore = true;
            }
        } else if (ops.set_device) {
            ops.set_device(dev, ops.ctx);
        }
    }

    ~DeviceScope() {
        if (restore && ops.set_device) ops.set_device(prev, ops.ctx);
    }

    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
};

}   // namespace detail

inline double probe_pcie_h2d_gbps(const HwBenchOps& ops, std::string* bursts_out = nullptr) {
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kBursts = 4;
    void* h = nullptr;
    void* d = nullptr;
    if (!ops.alloc_host || !ops.alloc_host(&h, kBytes, ops.ctx)) return -1.0;
    if (!ops.alloc_device || !ops.alloc_device(&d, kBytes, ops.ctx)) {
        if (ops.free_gpu) ops.free_gpu(h, ops.ctx);
        return -1.0;
    }
    std::memset(h, 0, kBytes);   // fault the pages in before timing
    if (ops.copy_async) ops.copy_async(d, h, kBytes, nullptr, ops.ctx);   // warmup: context up, copy engine primed
    // the bursts run back to back on the stream, an event between each two
    void* ev[kBursts + 1] = {};
    int n_ev = 0;
    while (n_ev <= kBursts && ops.event_create && ops.event_create(&ev[n_ev], true, ops.ctx)) ++n_ev;
    bool ok = n_ev == kBursts + 1;
    float ms[kBursts] = {};
    if (ok && (!ops.event_record || !ops.copy_async || !ops.event_sync || !ops.event_elapsed_ms)) ok = false;
    if (ok) {
        ops.event_record(ev[0], nullptr, ops.ctx);
        for (int b = 0; b < kBursts; ++b) {
            ops.copy_async(d, h, kBytes, nullptr, ops.ctx);
            ops.event_record(ev[b + 1], nullptr, ops.ctx);
        }
        ok = ops.event_sync(ev[kBursts], ops.ctx);
        for (int b = 0; b < kBursts && ok; ++b) ok = ops.event_elapsed_ms(&ms[b], ev[b], ev[b + 1], ops.ctx);
    }
    if (ops.event_destroy) {
        for (int i = 0; i < n_ev; ++i) ops.event_destroy(ev[i], ops.ctx);
    }
    double bw = -1.0;
    if (bursts_out != nullptr) bursts_out->clear();
    for (int b = 0; b < kBursts && ok; ++b) {
        const double sv = ms[b] > 0.01f ? (double) kBytes / (ms[b] * 1e-3) / 1e9 : -1.0;
        bw = (std::max)(bw, sv);
        if (bursts_out != nullptr) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%s%.1f", b == 0 ? "" : " ", sv);
            *bursts_out += buf;
        }
    }
    if (ops.free_gpu) {
        ops.free_gpu(d, ops.ctx);
        ops.free_gpu(h, ops.ctx);
    }
    if (bw > 0.0 && ops.record_link_reading && ops.current_device) {
        ops.record_link_reading(ops.current_device(ops.ctx), bw, ops.ctx);
    }
    return bw;
}

// The time of one small host->device copy (64 KiB by default, the median of 16 after a warmup): the fixed part of
// a layer split's hand-off on this GPU's link, for --layer-split auto.  < 0 when the probe cannot run.
inline double probe_copy_latency_ms(const HwBenchOps& ops, size_t bytes = (size_t) 64 << 10) {
    void* h = nullptr;
    void* d = nullptr;
    if (!ops.alloc_host || !ops.alloc_host(&h, bytes, ops.ctx)) return -1.0;
    if (!ops.alloc_device || !ops.alloc_device(&d, bytes, ops.ctx)) {
        if (ops.free_gpu) ops.free_gpu(h, ops.ctx);
        return -1.0;
    }
    std::memset(h, 0, bytes);
    std::vector<double> ms;
    for (int i = 0; i < 17; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!ops.copy || !ops.copy(d, h, bytes, ops.ctx)) break;
        if (i > 0) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    if (ops.free_gpu) {
        ops.free_gpu(d, ops.ctx);
        ops.free_gpu(h, ops.ctx);
    }
    if (ms.empty()) return -1.0;
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

// The PCIe share of the missed experts for a link measured at `gbps`: `base` (the share measured on x16 links) from
// 20 GB/s up, and below that in proportion to the bandwidth, so the time the link spends on its share stays about
// what the x16 share costs.
inline double pcie_frac_for_gbps(double gbps, double base) {
    return gbps <= 0.0 ? base : base * (std::min)(1.0, gbps / 20.0);
}

// The RAM's read bandwidth with `cores.size()` threads, each pinned to one of `cores` and reading its share of
// `bytes`: the best of three passes, in GB/s.
inline double bench_ram_read_gbps(const HwBenchOps& ops, const std::vector<int>& cores, size_t bytes) {
    const size_t n = cores.size();
    if (n == 0 || !ops.alloc_aligned || !ops.free_aligned) return -1.0;
    const size_t words = bytes / 8 / n * n;
    auto* buf = static_cast<uint64_t*>(ops.alloc_aligned(words * 8, ops.ctx));
    if (buf == nullptr) return -1.0;
    std::memset(buf, 1, words * 8);   // fault the pages in before timing
    std::atomic<uint64_t> sink{0};
    double best = -1.0;
    for (int pass = 0; pass < 3; ++pass) {
        std::atomic<size_t> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> th;
        th.reserve(n);
        for (size_t t = 0; t < n; ++t)
            th.emplace_back([&, t] {
                if (ops.pin_thread) ops.pin_thread(cores[t], ops.ctx);
                const uint64_t* p = buf + words / n * t;
                const size_t m = words / n;
                ready.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) {}
                uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (size_t i = 0; i + 4 <= m; i += 4) { s0 += p[i]; s1 += p[i + 1]; s2 += p[i + 2]; s3 += p[i + 3]; }
                sink.fetch_add(s0 + s1 + s2 + s3, std::memory_order_relaxed);
            });
        while (ready.load() < n) {}
        const auto t0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        for (auto& x : th) x.join();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best = (std::max)(best, (double) (words * 8) / s / 1e9);
    }
    ops.free_aligned(buf, ops.ctx);
    return best;   // `sink` only keeps the reads from being optimized away
}

// Copies of 256 MiB between the device and the host, four timed back to back after a warm-up (as
// probe_pcie_h2d_gbps), the fastest: `pinned` host USM as the expert arena's reads use, else pageable memory.
inline double bench_copy_gbps(const HwBenchOps& ops, bool to_device, bool pinned) {
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kBursts = 4;
    void* h = nullptr;
    if (pinned) {
        if (ops.alloc_host) ops.alloc_host(&h, kBytes, ops.ctx);
    } else {
        if (ops.alloc_aligned) h = ops.alloc_aligned(kBytes, ops.ctx);
    }
    void* d = nullptr;
    if (ops.alloc_device) ops.alloc_device(&d, kBytes, ops.ctx);
    double bw = -1.0;
    if (h != nullptr && d != nullptr && ops.copy_async && ops.event_create && ops.event_record &&
        ops.event_sync && ops.event_elapsed_ms && ops.event_destroy) {
        std::memset(h, 0, kBytes);
        void* dst = to_device ? d : h;
        const void* src = to_device ? h : d;
        ops.copy_async(dst, src, kBytes, nullptr, ops.ctx);
        void* ev[kBursts + 1] = {};
        int n_ev = 0;
        while (n_ev <= kBursts && ops.event_create(&ev[n_ev], true, ops.ctx)) ++n_ev;
        bool ok = n_ev == kBursts + 1 && ops.event_record(ev[0], nullptr, ops.ctx);
        for (int b = 0; b < kBursts && ok; ++b)
            ok = ops.copy_async(dst, src, kBytes, nullptr, ops.ctx) && ops.event_record(ev[b + 1], nullptr, ops.ctx);
        ok = ok && ops.event_sync(ev[kBursts], ops.ctx);
        for (int b = 0; b < kBursts && ok; ++b) {
            float ms = 0.0f;
            if (ops.event_elapsed_ms(&ms, ev[b], ev[b + 1], ops.ctx) && ms > 0.01f)
                bw = (std::max)(bw, (double) kBytes / (ms * 1e-3) / 1e9);
        }
        for (int i = 0; i < n_ev; ++i) ops.event_destroy(ev[i], ops.ctx);
    }
    if (d != nullptr && ops.free_gpu) ops.free_gpu(d, ops.ctx);
    if (h != nullptr) {
        if (pinned) {
            if (ops.free_gpu) ops.free_gpu(h, ops.ctx);
        } else {
            if (ops.free_aligned) ops.free_aligned(h, ops.ctx);
        }
    }
    return bw;
}

// The median of `n` timed runs of `fn` (each one synchronous), in microseconds.
template <class F> double median_us(int n, F fn) {
    std::vector<double> t;
    for (int i = 0; i < n; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!fn()) return -1.0;
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// Multi-GPU (a layer split, a peer tier): each GPU's link both ways and the fixed cost of a small copy and of a
// launch waited for; for each later GPU with device 0, what moving activations from one to the other through the host
// takes (a D2H on 0 and an H2D on the other, 64 KiB and 1 MiB) and the bandwidth when both read one RAM region at
// once (does the RAM cap them?), and whether they can reach each other's memory directly.  `HW gpuN_...` and
// `HW pair0N_...` lines; nothing on one GPU but its own.
inline void hw_bench_gpus(const HwBenchOps& ops) {
    const int n = ops.gpu_count ? ops.gpu_count(ops.ctx) : 0;
    std::printf("HW gpus %d\n", n);
    for (int d = 0; d < n; ++d) {
        detail::DeviceScope on(ops, d);
        std::string name = ops.device_name ? ops.device_name(d, ops.ctx) : std::string();
        std::replace(name.begin(), name.end(), ' ', '_');
        std::printf("HW gpu%d_name %s\n", d, name.c_str());
        std::printf("HW gpu%d_h2d_gb_s %.2f\n", d, bench_copy_gbps(ops, true, true));
        std::printf("HW gpu%d_d2h_gb_s %.2f\n", d, bench_copy_gbps(ops, false, true));
        constexpr size_t kSmall = 64 << 10;
        void* h = nullptr;
        void* dv = nullptr;
        if (ops.alloc_host) ops.alloc_host(&h, kSmall, ops.ctx);
        if (ops.alloc_device) ops.alloc_device(&dv, kSmall, ops.ctx);
        if (h != nullptr && dv != nullptr) {
            std::printf("HW gpu%d_copy_64k_us %.1f\n", d,
                        median_us(64, [&] { return ops.copy && ops.copy(dv, h, kSmall, ops.ctx); }));
            std::printf("HW gpu%d_launch_us %.1f\n", d,
                        median_us(64, [&] { return ops.memset && ops.memset(dv, 0, 4, ops.ctx); }));
        }
        if (dv != nullptr && ops.free_gpu) ops.free_gpu(dv, ops.ctx);
        if (h != nullptr && ops.free_gpu) ops.free_gpu(h, ops.ctx);
    }
    for (int d = 1; d < n; ++d) {
        constexpr size_t kBig = 256ull << 20;
        // ordinary memory registered on both GPUs, as a layer split's arena is (one runtime's host USM is not
        // another's: a Level Zero GPU's host memory cannot be registered on a CUDA one)
        void* host = ops.alloc_aligned ? ops.alloc_aligned(kBig, ops.ctx) : nullptr;
        void *d0 = nullptr, *d1 = nullptr;
        {
            detail::DeviceScope on(ops, 0);
            if (ops.alloc_device) ops.alloc_device(&d0, kBig, ops.ctx);
        }
        {
            detail::DeviceScope on(ops, d);
            if (ops.alloc_device) ops.alloc_device(&d1, kBig, ops.ctx);
        }
        const bool reg0 = host != nullptr && ops.host_register && ops.host_register(0, host, kBig, ops.ctx);
        const bool reg = reg0 && ops.host_register(d, host, kBig, ops.ctx);
        if (host != nullptr && d0 != nullptr && d1 != nullptr && reg) {
            std::memset(host, 0, kBig);
            for (size_t bytes : {(size_t) 64 << 10, (size_t) 1 << 20}) {
                const double us = median_us(32, [&] {
                    bool ok;
                    {
                        detail::DeviceScope on(ops, 0);
                        ok = ops.copy && ops.copy(host, d0, bytes, ops.ctx);
                    }
                    detail::DeviceScope on(ops, d);
                    return ok && ops.copy && ops.copy(d1, host, bytes, ops.ctx);
                });
                std::printf("HW pair0%d_relay_%zuk_us %.1f\n", d, bytes >> 10, us);
            }
            // both GPUs copy the same RAM region to themselves at once, four times each
            auto stream_in = [&](int dev, void* dst, double* secs) {
                detail::DeviceScope on(ops, dev);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 4; ++i) {
                    if (ops.copy) ops.copy(dst, host, kBig, ops.ctx);
                }
                *secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            };
            double s0 = 0, s1 = 0;
            std::thread a(stream_in, 0, d0, &s0), b(stream_in, d, d1, &s1);
            a.join();
            b.join();
            // each GPU's own rate while the other reads too (a share of the RAM's, or its link's)
            std::printf("HW pair0%d_both_h2d_gb_s %.2f %.2f\n", d, (double) (4 * kBig) / s0 / 1e9,
                        (double) (4 * kBig) / s1 / 1e9);
        }
        std::printf("HW pair0%d_peer_access %d\n", d,
                    (ops.peer_access_test && ops.peer_access_test(0, d, ops.ctx)) ? 1 : 0);
        if (reg && ops.host_unregister) ops.host_unregister(d, host, ops.ctx);
        if (reg0 && ops.host_unregister) ops.host_unregister(0, host, ops.ctx);
        {
            detail::DeviceScope on(ops, d);
            if (d1 != nullptr && ops.free_gpu) ops.free_gpu(d1, ops.ctx);
        }
        {
            detail::DeviceScope on(ops, 0);
            if (d0 != nullptr && ops.free_gpu) ops.free_gpu(d0, ops.ctx);
        }
        if (host != nullptr && ops.free_aligned) ops.free_aligned(host, ops.ctx);
    }
}

// The SSD under the model: `path` read with O_DIRECT (past the page cache) in 8 MiB blocks by four threads, up to
// 4 GiB of it, in GB/s.
inline double bench_ssd_read_gbps(const HwBenchOps& ops, const std::string& path, double* gib_read) {
    constexpr size_t kBlock = 8ull << 20;
    constexpr int kThreads = 4;
    if (!ops.alloc_aligned || !ops.free_aligned) return -1.0;
#if defined(_WIN32)
    // unbuffered, as O_DIRECT; positioned reads through an OVERLAPPED offset on a synchronous handle
    const HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_NO_BUFFERING, nullptr);
    LARGE_INTEGER sz{};
    if (fh == INVALID_HANDLE_VALUE || !GetFileSizeEx(fh, &sz)) {
        if (fh != INVALID_HANDLE_VALUE) CloseHandle(fh);
        return -1.0;
    }
    const size_t blocks = (size_t) std::min<long long>(sz.QuadPart, 4ll << 30) / kBlock;
    auto read_block = [&](void* b, size_t i) {
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (i * kBlock);
        ov.OffsetHigh = (DWORD) ((uint64_t) (i * kBlock) >> 32);
        DWORD got = 0;
        return ReadFile(fh, b, (DWORD) kBlock, &got, &ov) && got == kBlock;
    };
#else
#  ifdef O_DIRECT
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#  else
    const int fd = ::open(path.c_str(), O_RDONLY);
#  endif
    if (fd < 0) return -1.0;
    const off_t size = ::lseek(fd, 0, SEEK_END);
    const size_t blocks = (size_t) std::min<off_t>(size, (off_t) 4 << 30) / kBlock;
    auto read_block = [&](void* b, size_t i) { return ::pread(fd, b, kBlock, (off_t) (i * kBlock)) == (ssize_t) kBlock; };
#endif
    std::atomic<size_t> next{0}, done{0};
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    th.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t)
        th.emplace_back([&] {
            void* b = ops.alloc_aligned(kBlock, ops.ctx);
            if (b == nullptr) return;
            for (size_t i; (i = next.fetch_add(1)) < blocks;)
                if (read_block(b, i)) done.fetch_add(1);
            ops.free_aligned(b, ops.ctx);
        });
    for (auto& x : th) x.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
#if defined(_WIN32)
    CloseHandle(fh);
#else
    ::close(fd);
#endif
    *gib_read = (double) (done.load() * kBlock) / (1ull << 30);
    return done.load() > 0 ? (double) (done.load() * kBlock) / s / 1e9 : -1.0;
}

// `strata --hw-bench [--native GGUF | --pack DIR]`: the RAM with the expert pool's threads (every physical core, as
// the pool and the host thread take them) and with one, the PCIe copies each way, every GPU's and every pair's
// (hw_bench_gpus), the SSD under the model (the native GGUF, else the pack's largest file).
inline int run_hw_bench(const HwBenchOps& ops, const std::string& ple_gguf, const std::string& pack_dir) {
    const std::vector<int> cores = ops.physical_cores ? ops.physical_cores(false, ops.ctx) : std::vector<int>{};
    const size_t ram = ops.total_physical_memory ? (size_t) ops.total_physical_memory(ops.ctx) : 0;
    const size_t bytes = std::min<size_t>(4ull << 30, ram / 8);
    std::printf("HW ram_threads %zu\n", cores.size());
    std::printf("HW ram_read_gb_s %.2f\n", bench_ram_read_gbps(ops, cores, bytes));
    std::printf("HW ram_read_1t_gb_s %.2f\n", bench_ram_read_gbps(ops, {cores.empty() ? 0 : cores[0]}, bytes / 4));
    std::printf("HW h2d_gb_s %.2f\n", bench_copy_gbps(ops, true, true));
    std::printf("HW d2h_gb_s %.2f\n", bench_copy_gbps(ops, false, true));
    std::printf("HW h2d_pageable_gb_s %.2f\n", bench_copy_gbps(ops, true, false));
    std::printf("HW d2h_pageable_gb_s %.2f\n", bench_copy_gbps(ops, false, false));
    hw_bench_gpus(ops);
    std::string file = ple_gguf;
    if (file.empty() && !pack_dir.empty()) {
        std::error_code ec;
        uintmax_t biggest = 0;
        for (const auto& e : std::filesystem::directory_iterator(pack_dir, ec))
            if (e.is_regular_file(ec) && e.file_size(ec) > biggest) {
                biggest = e.file_size(ec);
                file = e.path().string();
            }
    }
    if (!file.empty()) {
        double gib = 0.0;
        const double bw = bench_ssd_read_gbps(ops, file, &gib);
        std::printf("HW ssd_read_gb_s %.2f\n", bw);
        std::printf("HW ssd_read_gib %.2f\n", gib);
    }
    return 0;
}

// The hidden size of the pack's model (the token embedding's row length in index.txt), 0 when it cannot be read.
inline int64_t bench_hidden(const std::string& pack) {
    std::ifstream f(pack + "/index.txt");
    for (std::string line; std::getline(f, line);) {
        std::istringstream s(line);
        std::string name;
        s >> name;
        if (name != "token_embd.weight") continue;
        int64_t v[8] = {};
        for (auto& x : v) s >> x;
        return v[6];
    }
    return 0;
}

// The ggml type of the first layer's gate/up experts in a native pack (native_experts.txt), -1 without one.
inline int bench_expert_type(const std::string& pack) {
    std::ifstream f(pack + "/native_experts.txt");
    for (std::string line; std::getline(f, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        int layer = -1, gu = -1;
        s >> layer >> gu;
        return gu;
    }
    return -1;
}

// The products' time on `stream`: three warm-ups, then the median of ten, in microseconds.
template <class F> double bench_us(const HwBenchOps& ops, void* stream, F&& run) {
    for (int i = 0; i < 3; ++i) run();
    if (ops.stream_sync) ops.stream_sync(stream, ops.ctx);
    std::vector<double> us;
    for (int i = 0; i < 10; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        run();
        if (ops.stream_sync) ops.stream_sync(stream, ops.ctx);
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

inline int run_kernel_bench(const HwBenchOps& ops, const std::string& pack) {
    return ops.kernel_bench_run ? ops.kernel_bench_run(pack, ops.ctx) : -1;
}

// ---- Non-serve GPU diagnostic modes ----

struct StageDiagOps {
    void (*doorbell_reset)(void* ctx) = nullptr;
    bool (*replay_stages)(double& mix, double& ffn, double& post, std::string& err, void* ctx) = nullptr;
    bool (*replay_stages_per_layer)(std::vector<double>& per, double& ffn, double& post, std::string& err, void* ctx) = nullptr;
    bool (*is_qsa_layer)(int64_t layer, void* ctx) = nullptr;
    bool (*replay_stage_prefixes)(std::vector<double>& s5, std::vector<double>& per, std::string& err, void* ctx) = nullptr;
    bool (*replay_stage_sweep)(int k, double& one, std::string& err, void* ctx) = nullptr;
    bool (*replay_pre)(std::string& err, void* ctx) = nullptr;
    bool (*replay_full)(std::string& err, void* ctx) = nullptr;
    bool (*run_head)(std::string& err, void* ctx) = nullptr;
    bool (*device_sync)(void* ctx) = nullptr;
    bool (*stream_sync)(void* ctx) = nullptr;
    const char* (*last_error)(void* ctx) = nullptr;
    void (*cleanup)(void* ctx) = nullptr;
    void* ctx = nullptr;
};

inline int run_gpu_stages_diag(const StageDiagOps& ops, int64_t n_layers) {
    if (ops.doorbell_reset) ops.doorbell_reset(ops.ctx);
    std::string err;
    double mix = 0, ffn = 0, post = 0;
    if (!ops.replay_stages || !ops.replay_stages(mix, ffn, post, err, ops.ctx)) {
        std::fprintf(stderr, "architec generate: %s\n", err.c_str());
        return 1;
    }
    const int reps = 20;
    double t_mix = 0, t_ffn = 0, t_post = 0;
    for (int r = 0; r < reps; ++r) {
        if (!ops.replay_stages(mix, ffn, post, err, ops.ctx)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        t_mix += mix;
        t_ffn += ffn;
        t_post += post;
    }
    const double tot = t_mix + t_ffn + t_post;
    std::printf("\nper-stage GPU time on the CAPTURED graph, one token over %lld layers\n",
                (long long) n_layers);
    std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "mixer (gr_read+attn+gr_write)",
                t_mix / reps, t_mix / reps / (double) n_layers, 100.0 * t_mix / tot);
    std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "ffn front + router",
                t_ffn / reps, t_ffn / reps / (double) n_layers, 100.0 * t_ffn / tot);
    std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "post (moe_finish+gr_write)",
                t_post / reps, t_post / reps / (double) n_layers, 100.0 * t_post / tot);
    std::printf("  %-22s %9.3f ms/token\n", "sum of the three", tot / reps);

    {
        std::vector<double> acc((size_t) n_layers, 0.0), per;
        double f2 = 0, p2 = 0;
        for (int r = 0; r < reps; ++r) {
            if (!ops.replay_stages_per_layer || !ops.replay_stages_per_layer(per, f2, p2, err, ops.ctx)) {
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
            for (int64_t l = 0; l < n_layers; ++l) acc[(size_t) l] += per[(size_t) l];
        }
        double gdn = 0, qsa = 0, worst = 0;
        int64_t ng = 0, nq = 0, worst_l = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            const double v = acc[(size_t) l] / reps;
            if (ops.is_qsa_layer && ops.is_qsa_layer(l, ops.ctx)) { qsa += v; ++nq; }
            else { gdn += v; ++ng; }
            if (v > worst) { worst = v; worst_l = l; }
        }
        std::printf("\n  the mixer by layer kind, averaged over %d runs\n", reps);
        std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  (%lld layers)\n", "GDN layers",
                    gdn, ng ? gdn / (double) ng : 0.0, (long long) ng);
        std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  (%lld layers)\n", "QSA layers",
                    qsa, nq ? qsa / (double) nq : 0.0, (long long) nq);
        std::printf("  %-22s layer %lld at %.3f ms\n", "worst mixer layer", (long long) worst_l, worst);
        std::printf("  %-22s %9.3f ms/token (must equal the mixer above)\n", "GDN + QSA", gdn + qsa);
    }

    {
        std::vector<double> acc5(5, 0.0), per, s5;
        for (int r = 0; r < reps; ++r) {
            if (!ops.replay_stage_prefixes || !ops.replay_stage_prefixes(s5, per, err, ops.ctx)) {
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
            for (int k = 0; k < 5; ++k) acc5[(size_t) k] += s5[(size_t) k];
        }
        const char* const sn[5] = {"0 gr_read (attn)", "1 attention", "2 gr_write (attn)",
                                   "3 gr_read (ffn)", "4 moe_route (router)"};
        const char* const kind[5] = {"GR", "ATTN", "GR", "GR", "ROUTER"};
        double tot5 = 0, gr_ms = 0;
        std::printf("\n  the five stages separately, by differencing prefixes\n");
        std::printf("  %-24s %-8s %10s %10s %8s\n", "stage", "kind", "ms/token", "ms/layer", "share");
        for (int k = 0; k < 5; ++k) {
            const double v = acc5[(size_t) k] / reps;
            tot5 += v;
            if (k != 1 && k != 4) gr_ms += v;
            std::printf("  %-24s %-8s %10.3f %10.4f %7.1f%%\n", sn[k], kind[k], v,
                        v / (double) n_layers, 0.0);
        }
        for (int k = 0; k < 5; ++k) {
            const double v = acc5[(size_t) k] / reps;
            (void) v;
        }
        std::printf("  %-24s %-8s %10.3f\n", "sum of the five", "", tot5);
        std::printf("  %-24s %-8s %10.3f   <- R3.3's target is <= 3 ms for all four passes\n",
                    "GR passes (0,2,3)", "GR", gr_ms);
        std::printf("\n  the three-graph total above was %.3f ms/token; the five must account for it.\n",
                    tot / reps);

        {
            double sweep[6] = {0, 0, 0, 0, 0, 0};
            for (int k = 1; k <= 5; ++k) {
                double acc = 0, one = 0;
                for (int r = 0; r < reps; ++r) {
                    if (!ops.replay_stage_sweep || !ops.replay_stage_sweep(k, one, err, ops.ctx)) {
                        std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                        return 1;
                    }
                    acc += one;
                }
                sweep[k] = acc / reps;
            }
            std::printf("\n  the same five stages, by SWEEPING each prefix back to back (no graph switching)\n");
            std::printf("  %-24s %10s %10s %12s\n", "stage", "prefix sweep", "difference", "bias");
            const char* const sn2[5] = {"0 gr_read (attn)", "1 attention", "2 gr_write (attn)",
                                        "3 gr_read (ffn)", "4 moe_route (router)"};
            for (int k = 0; k < 5; ++k) {
                const double sw = sweep[k + 1] - sweep[k];
                const double df = acc5[(size_t) k] / reps;
                std::printf("  %-24s %10.3f %10.3f %11.1f%%\n", sn2[k], sw, df,
                            sw != 0.0 ? 100.0 * (df / sw - 1.0) : 0.0);
            }
            std::printf("  %-24s %10.3f   (full pre, 48 layers)\n", "prefix 5 total", sweep[5]);
        }
    }
    std::printf("\n  compare `--gpu-only-full`, which replays the same work as TWO graphs per layer.  The\n");
    std::printf("  three sum slightly above it because each launch carries the driver's gap.\n");
    if (ops.cleanup) ops.cleanup(ops.ctx);
    return 0;
}

inline int run_graph_only_diag(const StageDiagOps& ops, int64_t n_layers) {
    if (ops.doorbell_reset) ops.doorbell_reset(ops.ctx);
    std::string err;
    // one warm pass so the first launch does not pay for page mapping
    if (!ops.replay_pre || !ops.replay_pre(err, ops.ctx)) {
        std::fprintf(stderr, "architec generate: session_replay warm: %s\n", err.c_str());
        return 1;
    }
    if (!ops.device_sync || !ops.device_sync(ops.ctx)) {
        std::fprintf(stderr, "architec generate: session_replay warm faulted\n");
        return 1;
    }
    const int reps = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        if (!ops.replay_pre(err, ops.ctx)) {
            std::fprintf(stderr, "architec generate: session_replay: %s\n", err.c_str());
            return 1;
        }
    }
    if (!ops.device_sync(ops.ctx)) {
        const char* le = ops.last_error ? ops.last_error(ops.ctx) : "";
        std::fprintf(stderr, "architec generate: session_replay faulted: %s\n", le ? le : "");
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (double) reps;
    std::printf("pre graphs only   %8.2f ms per token over %lld layers  ->  %.2f tok/s of GPU work\n", ms,
                (long long) n_layers, ms > 0 ? 1000.0 / ms : 0.0);
    std::printf("                  %8.3f ms per layer\n", ms / (double) n_layers);
    return 0;
}

inline int run_gpu_only_full_diag(const StageDiagOps& ops, int64_t n_layers,
                                  double* out_ms_layers = nullptr, double* out_ms_head = nullptr) {
    if (ops.doorbell_reset) ops.doorbell_reset(ops.ctx);
    std::string err;
    const int reps = 20;
    double ms_layers = 0, ms_head = 0;
    for (int r = -1; r < reps; ++r) {   // r == -1 is the warm pass, not counted
        const auto t0 = std::chrono::steady_clock::now();
        if (!ops.replay_full || !ops.replay_full(err, ops.ctx)) {
            std::fprintf(stderr, "architec generate: session_replay_full: %s\n", err.c_str());
            return 1;
        }
        // The sync is INSIDE the interval on purpose: it is the wait for the GPU, so t1 - t0 is GPU time.
        if (!ops.stream_sync || !ops.stream_sync(ops.ctx)) {
            const char* le = ops.last_error ? ops.last_error(ops.ctx) : "";
            std::fprintf(stderr, "architec generate: gpu-only-full layers faulted: %s\n", le ? le : "");
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (!ops.run_head || !ops.run_head(err, ops.ctx)) {
            std::fprintf(stderr, "architec generate: gpu-only-full lm_head: %s\n", err.c_str());
            return 1;
        }
        if (!ops.stream_sync(ops.ctx)) {
            const char* le = ops.last_error ? ops.last_error(ops.ctx) : "";
            std::fprintf(stderr, "architec generate: gpu-only-full head faulted: %s\n", le ? le : "");
            return 1;
        }
        const auto t2 = std::chrono::steady_clock::now();
        if (r < 0) continue;
        ms_layers += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ms_head += std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    ms_layers /= (double) reps;
    ms_head /= (double) reps;
    const double ms = ms_layers + ms_head;
    std::printf("GPU floor pre+post+head %7.2f ms per token  ->  %.2f tok/s of GPU work\n", ms,
                ms > 0 ? 1000.0 / ms : 0.0);
    std::printf("                  %8.3f ms layers (%lld x pre+post)\n", ms_layers, (long long) n_layers);
    if (out_ms_layers != nullptr) *out_ms_layers = ms_layers;
    if (out_ms_head != nullptr) *out_ms_head = ms_head;
    return 0;
}

}   // namespace archi_own::cli_bench_diag_b70
