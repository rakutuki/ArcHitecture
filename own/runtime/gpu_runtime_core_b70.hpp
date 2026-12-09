// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/gpu_runtime_core_b70.hpp - Host-side GPU runtime bookkeeping: live VRAM block ledger, pinned memory
// reserve state machine, thread-local error/failure reporting, stream capture registry, and 1 GiB chunked memset
// dispatcher.  Header-only, C++20, zero strata/ or SYCL header dependency.
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace archi_own::gpu_runtime_core_b70 {

// ---------------------------------------------------------------- thread-local error & failure reporting
inline std::string& thread_error() {
    thread_local std::string g_error;
    return g_error;
}

inline const char* last_error() { return thread_error().c_str(); }

inline void set_error(std::string msg) { thread_error() = std::move(msg); }

inline bool fail(const char* what, const std::exception& e) {
    thread_error() = std::string(what) + ": " + e.what();
    return false;
}

template <class StatusT, class UrProbe>
inline StatusT fail_query(const char* what, const std::exception& e, StatusT failed_status, UrProbe&& probe) {
    std::string err = std::string(what) + ": " + e.what();
    int ur = 0;
    if (probe(e, ur)) err += " [UR result " + std::to_string(ur) + "]";
    thread_error() = std::move(err);
    return failed_status;
}

template <class SyclProbe, class DeviceStatusFn, class MemInfoFn>
inline std::string failure_report(const std::exception& e, SyclProbe&& sycl_probe,
                                  DeviceStatusFn&& device_status, MemInfoFn&& mem_info_fn) {
    std::string r = e.what();
    int sycl_code = 0, ur_result = 0;
    if (sycl_probe(e, sycl_code, ur_result)) {
        char buf[96];
        std::snprintf(buf, sizeof buf, " [SYCL code %d, UR result %d]", sycl_code, ur_result);
        r += buf;
    }
    try {
        const std::string status = device_status();
        r += "; the GPU: " + status;
        size_t free_b = 0, total_b = 0;
        if (status != "lost" && mem_info_fn(&free_b, &total_b)) {
            char buf[64];
            std::snprintf(buf, sizeof buf, ", %zu MiB of VRAM free", free_b >> 20);
            r += buf;
        }
    } catch (const std::exception&) {
        r += "; the GPU: unknown";
    }
    return r;
}

// ---------------------------------------------------------------- live VRAM block ledger
class LiveLedger {
public:
    void record_alloc(const void* p, size_t bytes, int ordinal) {
        std::lock_guard<std::mutex> lock(mu_);
        live_[p] = {bytes, ordinal};
        live_bytes_ += bytes;
        live_on_[ordinal] += bytes;
    }

    void record_free(const void* p) {
        std::lock_guard<std::mutex> lock(mu_);
        if (auto it = live_.find(p); it != live_.end()) {
            live_bytes_ -= it->second.first;
            live_on_[it->second.second] -= it->second.first;
            live_.erase(it);
        }
    }

    size_t held_on(int ordinal) const {
        std::lock_guard<std::mutex> lock(mu_);
        if (auto it = live_on_.find(ordinal); it != live_on_.end()) return it->second;
        return 0;
    }

    void snapshot(size_t& held_bytes, size_t& block_count) const {
        std::lock_guard<std::mutex> lock(mu_);
        held_bytes = live_bytes_;
        block_count = live_.size();
    }

    template <class FreeBytesFn, class FileCacheFn>
    std::string refusal_state(FreeBytesFn&& query_free_bytes, FileCacheFn&& query_file_cache) const {
        size_t held = 0, n = 0;
        snapshot(held, n);
        std::string free_mib = "unknown (set ZES_ENABLE_SYSMAN=1)";
        try {
            uint64_t free_bytes = 0;
            if (query_free_bytes(free_bytes))
                free_mib = std::to_string(free_bytes >> 20) + " MiB";
        } catch (const std::exception& e) {
            free_mib = std::string("unreadable: ") + e.what();
        }
        std::string ram;
        uint64_t mem_free = 0, cached = 0;
        if (query_file_cache(mem_free, cached) && cached > mem_free)
            ram = "; the RAM free is " + std::to_string(mem_free >> 30) + " GiB and the file cache holds " +
                  std::to_string(cached >> 30) + " GiB, which this GPU's driver does not take as free: "
                  "`sync; echo 1 | sudo tee /proc/sys/vm/drop_caches` empties it";
        return "; device free " + free_mib + ", this process holds " + std::to_string(held >> 20) + " MiB in " +
               std::to_string(n) + " blocks" + ram;
    }

private:
    mutable std::mutex mu_;
    std::map<const void*, std::pair<size_t, int>> live_;
    size_t live_bytes_ = 0;
    std::map<int, size_t> live_on_;
};

// ---------------------------------------------------------------- pinned host memory reserve state machine
class PinReserve {
public:
    template <class DefaultMibFn, class AllocHostNoThrowFn>
    void take(DefaultMibFn&& default_mib, AllocHostNoThrowFn&& host_usm) {
        uint64_t mib = 0;
        if (const char* e = archi::env::get("ARCHI_PIN_RESERVE_MIB"); e != nullptr && *e != '\0') {
            mib = std::strtoull(e, nullptr, 10);
        } else {
            mib = default_mib();
        }
        if (mib == 0) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (soft_ != nullptr || hard_ != nullptr) return;
        auto try_take = [&](uint64_t want) -> void* {
            for (uint64_t b = want << 20; b >= (16ull << 20); b /= 2)
                if (void* p = host_usm(static_cast<size_t>(b))) return p;
            return nullptr;
        };
        soft_ = try_take(mib);
        hard_ = try_take((std::max)(mib / 4, static_cast<std::uint64_t>(64)));
    }

    template <class FreeFn>
    void release_soft(FreeFn&& free_fn) {
        void* p = nullptr;
        {
            std::lock_guard<std::mutex> lock(mu_);
            std::swap(p, soft_);
        }
        if (p != nullptr) free_fn(p);
    }

    template <class FreeFn>
    void release_all(FreeFn&& free_fn) {
        release_soft(free_fn);
        void* p = nullptr;
        {
            std::lock_guard<std::mutex> lock(mu_);
            std::swap(p, hard_);
        }
        if (p != nullptr) free_fn(p);
    }

    template <class AllocHostFn, class FreeFn>
    void* alloc_with_fallback(size_t bytes, AllocHostFn&& alloc_fn, FreeFn&& free_fn) {
        void* p = alloc_fn(bytes);
        if (p == nullptr) {
            void* hard = nullptr;
            {
                std::lock_guard<std::mutex> lock(mu_);
                std::swap(hard, hard_);
            }
            if (hard != nullptr) {
                free_fn(hard);
                std::fprintf(stderr, "architec: pinned memory: %zu bytes refused, the reserve given back for them\n", bytes);
                p = alloc_fn(bytes);
            }
        }
        return p;
    }

private:
    std::mutex mu_;
    void* soft_ = nullptr;
    void* hard_ = nullptr;
};

// ---------------------------------------------------------------- stream capture registry
template <class QueueT, class GraphT>
class CaptureRegistry {
public:
    template <class CreateGraphFn>
    bool begin(QueueT& queue, CreateGraphFn&& create_graph, std::string& err) {
        std::lock_guard<std::mutex> lock(mu_);
        if (captures_.count(&queue)) {
            err = "begin_capture: the stream is already recording";
            return false;
        }
        auto it = captures_.emplace(&queue, create_graph(queue)).first;
        it->second.begin_recording(queue);
        return true;
    }

    template <class FinalizeFn>
    bool end(QueueT& queue, FinalizeFn&& on_finalize, std::string& err) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = captures_.find(&queue);
        if (it == captures_.end()) {
            err = "end_capture: the stream is not recording";
            return false;
        }
        auto graph = std::move(it->second);
        captures_.erase(it);
        graph.end_recording(queue);
        const size_t nodes = graph.get_nodes().size();
        if (nodes == 0) {
            err = "end_capture: the recording holds ZERO nodes - the body submitted nothing";
            return false;
        }
        on_finalize(graph, nodes);
        return true;
    }

    void abandon(QueueT& queue) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = captures_.find(&queue);
        if (it == captures_.end()) return;
        const auto graph = it->second;
        for (auto b = captures_.begin(); b != captures_.end();) {
            if (b->second == graph) {
                b->second.end_recording(*const_cast<QueueT*>(b->first));
                b = captures_.erase(b);
            } else {
                ++b;
            }
        }
    }

    bool fork_if_capturing(QueueT& from, QueueT& to, std::string& err) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = captures_.find(&from);
        if (it != captures_.end()) {
            if (captures_.count(&to)) {
                err = "stream_fork: the branch is already recording";
                return false;
            }
            auto graph = it->second;
            graph.begin_recording(to);
            captures_.emplace(&to, graph);
        }
        return true;
    }

    void join_if_capturing(QueueT& from) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = captures_.find(&from);
        if (it != captures_.end()) {
            it->second.end_recording(from);
            captures_.erase(it);
        }
    }

    bool is_capturing(const QueueT& queue) const {
        std::lock_guard<std::mutex> lock(mu_);
        return captures_.count(&queue) != 0;
    }

private:
    mutable std::mutex mu_;
    std::map<const QueueT*, GraphT> captures_;
};

// ---------------------------------------------------------------- chunked memset (1 GiB pieces for >4 GiB safety)
inline constexpr size_t kMemsetPieceBytes = size_t(1) << 30;

template <class EventT, class SubmitPieceFn>
inline EventT memset_pieces(void* dst, int value, size_t bytes, SubmitPieceFn&& submit_piece) {
    EventT e{};
    for (size_t o = 0; o < bytes; o += kMemsetPieceBytes)
        e = submit_piece(static_cast<uint8_t*>(dst) + o, value, (std::min)(kMemsetPieceBytes, bytes - o));
    return e;
}

}  // namespace archi_own::gpu_runtime_core_b70
