// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// own/runtime/pcie_split_b70.hpp - Host timing, probing, and memory-rate contention model for
// splitting missed MoE experts between the CPU pool and PCIe fetch.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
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
#include <pthread.h>
#include <sched.h>
#endif

namespace archi_own::pcie_split_b70 {

/// Per-layer GPU geometry returned by Ops::prepare_gpu_layer(layer, cap).
struct GpuLayerGeom {
    int64_t n_embd = 0;
    int64_t bytes = 0;
    size_t scratch = 0;
};

/// Standalone split-timing record matching strata::core::PcieSplitTimes.
struct SplitTimes {
    double c0 = 0.0, c = 0.0, p0 = 0.0, p = 0.0, q0 = 0.0, q = 0.0;
    double cb0 = 0.0, cb = 0.0, pb0 = 0.0, pb = 0.0;
    int64_t layer = -1;
};

/// PCIe copy-kernel probe: times 1 and 2 experts per launch over a ring of 32 non-resident
/// pinned experts (copying into temporary host USM when the source has no device alias),
/// 8 back-to-back launches per round, best of 3 rounds (or mean of 6 when `mean` is true)
/// after a 4-launch warm-up.
template <class Ops>
struct PcieFetchProbe {
    static constexpr int kRing = 32;
    using Stream = typename Ops::Stream;

    Ops& ops;
    uint8_t* buf = nullptr;
    uint8_t* host = nullptr;
    unsigned long long* d_src = nullptr;
    int32_t* d_n = nullptr;
    uint8_t* d_dst = nullptr;
    int64_t bytes = 0;
    int turn = 0;
    Stream s = nullptr;

    explicit PcieFetchProbe(Ops& ops_ref) : ops(ops_ref) {}
    PcieFetchProbe(const PcieFetchProbe&) = delete;
    PcieFetchProbe& operator=(const PcieFetchProbe&) = delete;

    bool open(int64_t layer, std::string& why) {
        bytes = ops.blob_bytes(layer);
        unsigned long long src[kRing] = {};
        int n = 0, aliased = 0;
        const int64_t n_expert = ops.n_expert();
        for (int64_t e = 0; e < n_expert && n < kRing; ++e) {
            if (ops.is_resident(layer, e) || !ops.is_pinned(layer, e)) continue;
            const uint8_t* a = ops.device_alias(layer, e);
            if (a == nullptr) {
                const uint8_t* b = ops.blob(layer, e);
                if (b == nullptr) continue;
                if (host == nullptr && !ops.alloc_host(&host, static_cast<size_t>(kRing * bytes))) {
                    why = "no host USM for the timing";
                    return false;
                }
                std::memcpy(host + static_cast<size_t>(n) * static_cast<size_t>(bytes), b, static_cast<size_t>(bytes));
                a = host + static_cast<size_t>(n) * static_cast<size_t>(bytes);
            } else {
                ++aliased;
            }
            src[n++] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(a));
        }
        if (n < kRing || (aliased > 0 && aliased < n)) {
            why = "no layer part with 32 experts to time over PCIe";
            return false;
        }
        if (!ops.alloc_device(&buf, static_cast<size_t>(16 + 8 * kRing + 2 * bytes + 256))) {
            why = "no device memory for the timing";
            return false;
        }
        d_n = reinterpret_cast<int32_t*>(buf);
        d_src = reinterpret_cast<unsigned long long*>(buf + 16);
        d_dst = buf + static_cast<size_t>((16 + 8 * kRing + 255) / 256) * 256;
        s = ops.stream_create();
        if (s == nullptr || !ops.copy(d_src, src, sizeof src)) {
            why = std::string("the timing failed: ") + ops.last_error();
            return false;
        }
        return true;
    }

    bool launch(int count, int times) {
        if (!ops.copy(d_n, &count, sizeof count)) return false;
        for (int i = 0; i < times; ++i, ++turn)
            ops.fetch_blobs(d_src + static_cast<size_t>((2 * turn) % kRing), d_n, d_dst, bytes, 2, s);
        return ops.stream_sync(s);
    }

    // `mean`: the mean of 6 rounds instead of the best of 3 - beside a load that comes and goes
    // the best round is one the load left alone.
    bool time(double& p0, double& p, std::string& why, bool mean = false) {
        double ms[2] = {};
        const int rounds = mean ? 6 : 3;
        for (int w = 0; w < 2; ++w) {
            if (!launch(w + 1, 4)) {
                why = std::string("the timing failed: ") + ops.last_error();
                return false;
            }
            for (int round = 0; round < rounds; ++round) {
                const auto t0 = std::chrono::steady_clock::now();
                if (!launch(w + 1, 8)) {
                    why = std::string("the timing failed: ") + ops.last_error();
                    return false;
                }
                const double one =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8.0;
                if (mean) ms[w] += one / rounds;
                else if (round == 0 || one < ms[w]) ms[w] = one;
            }
        }
        p = ms[1] - ms[0];
        p0 = std::max(0.0, ms[0] - p);
        if (!(p > 0.0)) {
            why = "the PCIe times did not grow with the experts";
            return false;
        }
        return true;
    }

    ~PcieFetchProbe() {
        if (s != nullptr) ops.stream_destroy(s);
        if (buf != nullptr) ops.free_gpu(buf);
        if (host != nullptr) ops.free_gpu(host);
    }
};

/// Time the GPU computing 1 and 8 single-token expert groups from device memory over a ring of
/// 16 experts of `layer`, 8 back-to-back launches per round, best of 3 rounds after warm-up.
template <class Ops>
bool measure_gpu_expert_ms(Ops& ops, int64_t layer, double& q0, double& q, std::string& why) {
    using Stream = typename Ops::Stream;
    constexpr int kRing = 16, kCap = 8;
    const GpuLayerGeom geom = ops.prepare_gpu_layer(layer, kCap);
    const int64_t bytes = geom.bytes;
    const size_t xq = static_cast<size_t>(geom.n_embd / 32) * 36;
    const size_t out = static_cast<size_t>(kCap) * static_cast<size_t>(geom.n_embd) * 4;
    const size_t off_ptr = 0;
    const size_t off_i32 = 256;
    const size_t off_x = 1024;
    const size_t off_out = off_x + ((xq + 255) / 256) * 256;
    const size_t off_scr = off_out + ((out + 255) / 256) * 256;
    const size_t off_blob = off_scr + ((geom.scratch + 255) / 256) * 256;

    uint8_t* buf = nullptr;
    if (!ops.alloc_device(&buf, off_blob + static_cast<size_t>(kRing) * static_cast<size_t>(bytes))) {
        why = "no device memory for the GPU timing";
        return false;
    }
    bool ok = ops.zero_device(buf, off_blob);
    unsigned long long ptr[2 * kRing] = {};
    int n = 0;
    const int64_t n_expert = ops.n_expert();
    for (int64_t e = 0; ok && e < n_expert && n < kRing; ++e) {
        if (ops.is_resident(layer, e) || !ops.is_pinned(layer, e)) continue;
        const uint8_t* b = ops.blob(layer, e);
        if (b == nullptr) continue;
        uint8_t* dst = buf + off_blob + static_cast<size_t>(n) * static_cast<size_t>(bytes);
        ok = ops.copy(dst, b, static_cast<size_t>(bytes));
        // Stored twice so a launch's 8 groups can read contiguously from any ring start.
        ptr[n] = ptr[n + kRing] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(dst));
        ++n;
    }
    if (ok && n < kRing) {
        ops.free_gpu(buf);
        why = "too few experts in RAM to time the GPU";
        return false;
    }

    // Groups g of one entry each: start[g] = g, dst = g, tok = 0.
    int32_t i32[1 + (kCap + 1) + 2 * kCap] = {};
    int32_t* cnt = i32;
    int32_t* start = i32 + 1;
    int32_t* dst = start + kCap + 1;   // followed by kCap entries' tokens, all 0 (one token)
    for (int g = 0; g <= kCap; ++g) start[g] = g;
    for (int g = 0; g < kCap; ++g) dst[g] = g;

    ok = ok && ops.copy(buf + off_ptr, ptr, sizeof ptr);
    Stream s = ok ? ops.stream_create() : nullptr;
    ok = ok && s != nullptr;
    auto* d_ptr = reinterpret_cast<unsigned long long*>(buf + off_ptr);
    auto* d_i32 = reinterpret_cast<int32_t*>(buf + off_i32);
    double ms[2] = {};
    int turn = 0;
    try {
        for (int w = 0; ok && w < 2; ++w) {
            cnt[0] = w == 0 ? 1 : kCap;
            ok = ops.copy(d_i32, i32, sizeof i32);
            auto run = [&](int times) {
                for (int i = 0; i < times; ++i, turn = (turn + kCap) % kRing)
                    ops.launch_gpu_experts(d_ptr + turn, d_i32 + 1, d_i32, d_i32 + 1 + kCap + 1,
                                           d_i32 + 1 + kCap + 1 + kCap, kCap, kCap, buf + off_x, buf + off_scr,
                                           reinterpret_cast<float*>(buf + off_out), s);
                return ops.stream_sync(s);
            };
            ok = ok && run(4);
            for (int round = 0; ok && round < 3; ++round) {
                const auto t0 = std::chrono::steady_clock::now();
                ok = run(8);
                const double one =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8.0;
                if (round == 0 || one < ms[w]) ms[w] = one;
            }
        }
    } catch (const std::exception& e) {
        why = std::string("the GPU timing failed: ") + e.what();
        ok = false;
    }

    if (s != nullptr) ops.stream_destroy(s);
    ops.free_gpu(buf);
    if (!ok) {
        if (why.empty()) why = std::string("the GPU timing failed: ") + ops.last_error();
        return false;
    }
    q = (ms[1] - ms[0]) / (kCap - 1);
    q0 = std::max(0.0, ms[0] - q);
    if (!(q > 0.0)) {
        why = "the GPU times did not grow with the experts";
        return false;
    }
    return true;
}

/// Measure host memory read rate (bytes/ms) across `blobs` (`bytes` each) on `threads` pinned
/// to `cores`, reading one 8-byte word per 64-byte cache line for 200 ms after a 50 ms warm-up.
inline double memory_read_rate(const std::vector<const uint8_t*>& blobs, size_t bytes, int threads,
                               const std::vector<int>& cores) {
    if (blobs.empty()) return 0.0;
    threads = std::max(1, std::min<int>(threads, cores.empty() ? 1 : static_cast<int>(cores.size())));
    std::atomic<int> phase{0};   // 0 warming, 1 counting, 2 done
    std::atomic<uint64_t> read{0}, sink{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads));
    for (int w = 0; w < threads; ++w)
        pool.emplace_back([&, w] {
            if (!cores.empty()) {
#if defined(_WIN32)
                const int core = cores[static_cast<size_t>(w) % cores.size()];
                GROUP_AFFINITY one{};
                one.Group = static_cast<WORD>(core / 64);
                one.Mask = KAFFINITY(1) << (core & 63);
                SetThreadGroupAffinity(GetCurrentThread(), &one, nullptr);
#else
                cpu_set_t one;
                CPU_ZERO(&one);
                CPU_SET(cores[static_cast<size_t>(w) % cores.size()], &one);
                pthread_setaffinity_np(pthread_self(), sizeof one, &one);
#endif
            }
            uint64_t x = 0, counted = 0;
            for (size_t i = static_cast<size_t>(w); phase.load(std::memory_order_relaxed) < 2;
                 i += static_cast<size_t>(threads)) {
                const bool counting = phase.load(std::memory_order_relaxed) == 1;
                const auto* q = reinterpret_cast<const uint64_t*>(blobs[i % blobs.size()]);
                for (size_t j = 0; j < bytes / 8; j += 8) x += q[j];
                if (counting) counted += bytes;
            }
            read += counted;
            sink += x;
        });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    phase = 1;
    const auto t0 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    phase = 2;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (auto& th : pool) th.join();
    return ms > 0.0 ? static_cast<double>(read.load()) / ms : 0.0;
}

/// Collect up to 64 non-resident pinned expert blobs of `layer` for host-bandwidth probing.
template <class Ops>
std::vector<const uint8_t*> split_blobs(Ops& ops, int64_t layer) {
    std::vector<const uint8_t*> blobs;
    const int64_t n_expert = ops.n_expert();
    for (int64_t e = 0; e < n_expert && blobs.size() < 64; ++e)
        if (!ops.is_resident(layer, e) && ops.is_pinned(layer, e))
            if (const uint8_t* b = ops.blob(layer, e)) blobs.push_back(b);
    return blobs;
}

/// Best of 5 memory-rate readings spaced 100 ms apart to reject transient background load.
template <class Ops>
double split_memory_rate(Ops& ops, const std::vector<const uint8_t*>& blobs, size_t bytes) {
    double mem = 0.0;
    for (int i = 0; i < 5 && !blobs.empty(); ++i) {
        if (i > 0) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        mem = std::max(mem, memory_read_rate(blobs, bytes, ops.pool_workers(), ops.physical_cores()));
    }
    return mem;
}

/// Sample host memory rate before a long prompt when at least 16 pinned non-resident blobs exist.
template <class Ops>
void read_memory_rate_before(Ops& ops, int64_t n_layers, double& memory_rate_before) {
    if (!ops.ready()) return;
    ops.wait_preload();
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const std::vector<const uint8_t*> blobs = split_blobs(ops, layer);
        if (blobs.size() < 16) continue;
        memory_rate_before = split_memory_rate(ops, blobs, static_cast<size_t>(ops.blob_bytes(layer)));
        return;
    }
}

/// Measure CPU, GPU, and PCIe expert times and derive the contended CPU/PCIe rates from the
/// aggregate host memory bandwidth ceiling.
template <class Ops, class Times>
bool measure_pcie_split(Ops& ops, int64_t n_layers, double memory_rate_before, Times& t, std::string& why) {
    ops.wait_preload();
    int64_t layer = -1;
    if (!ops.measure_cpu_expert_ms(n_layers, t.c0, t.c, layer, why)) return false;
    t.layer = layer;
    if (!measure_gpu_expert_ms(ops, layer, t.q0, t.q, why)) return false;
    PcieFetchProbe<Ops> probe(ops);
    if (!probe.open(layer, why) || !probe.time(t.p0, t.p, why)) return false;
    const double bytes = static_cast<double>(ops.blob_bytes(layer));
    const double mem =
        std::max(memory_rate_before, split_memory_rate(ops, split_blobs(ops, layer), static_cast<size_t>(bytes)));
    const double cpu_rate = bytes / t.c, link_rate = bytes / t.p;   // bytes a ms
    const double factor = mem > 0.0 ? std::max(1.0, (cpu_rate + link_rate) / mem) : 1.0;
    t.cb0 = t.c0;
    t.cb = t.c * factor;
    t.pb0 = t.p0;
    t.pb = t.p * factor;
    return true;
}

}  // namespace archi_own::pcie_split_b70
