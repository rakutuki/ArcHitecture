// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/cpu_pool_b70.hpp - the CPU expert pool's machinery, without the expert kernels.
//
// include/strata/kernels/cpu/pool.hpp fixes the ExpertPool class (its members, one cache line per atomic), so the
// class stays where it is.  What moved here is everything that does not need strata/ (no strata, sycl or ggml
// header is included):
//   * the claim protocol: `head` = epoch << 32 | njobs << 16 | next index, a claim is a CAS that only succeeds for
//     the epoch the worker woke for (issue #29), `drain_jobs` is the one claim loop of workers and host;
//   * the park (spin on _mm_pause or UMONITOR/UMWAIT, then sleep on a condition variable) and `publish`'s
//     lost-wakeup argument (both sides seq_cst), `begin_batch`, the host's two bounded waits;
//   * the row split of the batched phases (`split_range`, `for_each_row_span`) and the task counts;
//   * placement: physical cores, logical CPU layout, thread pinning and restoring (Windows CPU Sets / Linux
//     affinity), the default worker cap (cgroup quota), the thread name (Windows), and wide-affinity guard;
//   * the watchdog's diag text.
// What needs the engine (the stall hook, the GPU wait release) comes in through `Ops` (static members
// `release_gpu_waits(std::FILE*)` and `run_stall_hook()`).  Every statement is the engine's, in the engine's order.
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>   // __cpuidex (ARCHI_POOL_UMWAIT)
#else
#include <cpuid.h>    // __cpuid_count (ARCHI_POOL_UMWAIT)
#endif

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

namespace archi_own::cpu_pool_b70 {

// ---------------------------------------------------------------- claim protocol
constexpr uint64_t pack_head(uint32_t epoch, uint32_t n, uint32_t i) {
    return ((uint64_t) epoch << 32) | ((uint64_t) n << 16) | (uint64_t) i;
}
constexpr uint32_t head_epoch(uint64_t h) { return (uint32_t) (h >> 32); }
constexpr uint32_t head_jobs(uint64_t h) { return (uint32_t) (h >> 16) & 0xffffu; }
constexpr uint32_t head_next(uint64_t h) { return (uint32_t) h & 0xffffu; }

/// Claim the next job of batch `epoch`, or -1 (that batch is exhausted, or it is not the current one).
inline int claim(std::atomic<uint64_t>& head, uint32_t epoch) {
    uint64_t h = head.load(std::memory_order_acquire);
    for (;;) {
        if (head_epoch(h) != epoch) return -1;               // not the batch this thread woke for
        const uint32_t n = head_jobs(h), i = head_next(h);
        if (i >= n) return -1;                                // exhausted
        if (head.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return (int) i;
    }
}

inline int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

/// One claim loop, for a worker (`wstate_i` its state word) or the host (`wstate_i` null: hstate/hstate_ms).  Each
/// claimed job index goes to `run`; `done` is released after it (the device reads the output after the pool returns).
template <class RunJob>
inline void drain_jobs(std::atomic<uint64_t>& head, std::atomic<uint32_t>& done, uint32_t epoch,
                       std::atomic<int32_t>* wstate_i, std::atomic<int32_t>& hstate, std::atomic<int64_t>& hstate_ms,
                       RunJob&& run) {
    for (;;) {
        const int ci = claim(head, epoch);
        if (ci < 0) break;
        if (wstate_i != nullptr) wstate_i->store(ci, std::memory_order_relaxed);
        else { hstate.store(ci, std::memory_order_relaxed); hstate_ms.store(now_ms(), std::memory_order_relaxed); }
        run((uint32_t) ci);
        done.fetch_add(1, std::memory_order_release);
    }
}

/// Task `i` of `tasks` takes rows [rows*i/tasks, rows*(i+1)/tasks) of a phase of `rows` rows.
inline void split_range(int64_t rows, uint32_t i, int64_t tasks, int64_t& g0, int64_t& g1) {
    g0 = rows * (int64_t) i / tasks;
    g1 = rows * (int64_t) (i + 1) / tasks;
}

/// The rows of task `i`, cut at expert boundaries (`per` rows an expert): fn(expert, row0, row1) for each piece.
template <class Fn>
inline void for_each_row_span(int64_t rows, uint32_t i, int64_t tasks, int per, Fn&& fn) {
    int64_t g0 = 0, g1 = 0;
    split_range(rows, i, tasks, g0, g1);
    for (int64_t r = g0; r < g1;) {
        const int e = (int) (r / per), r0 = (int) (r % per);
        const int r1 = (int) std::min<int64_t>(per, r0 + (g1 - r));
        fn(e, r0, r1);
        r += r1 - r0;
    }
}

/// The row tasks of a batched phase: `tasks` of them (--pool-tasks) capped by the rows, 0 = three per thread.
inline int phase_tasks(int tasks, int64_t rows, int n_workers, bool host_works) {
    return tasks == 0 ? 3 * (n_workers + (host_works ? 1 : 0)) : (int) (std::min)(rows, (int64_t) tasks);
}
/// run_split's row parts per expert: about three tasks per thread in each phase, so the tail is short.
inline int split_parts(int threads, int n_experts) { return (std::max)(1, (3 * threads + n_experts - 1) / n_experts); }
/// The worker count: the caller's, else the explicit core list's length, else the cores up to `cap`; at least 1.
inline int choose_workers(int requested, bool explicit_cores, size_t n_cores, int cap) {
    int n = requested > 0 ? requested : explicit_cores ? (int) n_cores : (int) std::min<size_t>(n_cores, (size_t) cap);
    return n < 1 ? 1 : n;
}

// ---------------------------------------------------------------- sleeping, parking, waiting
/// Bump `epoch`, and wake the workers that went to sleep.  Both sides are seq_cst, and that is the whole lost-wakeup
/// argument: a worker going to sleep does `sleepers++` and then reads `epoch`, the host does `epoch++` and then reads
/// `sleepers`.  In one total order at least one of them sees the other's write.
inline void publish(std::atomic<uint32_t>& epoch, std::atomic<uint32_t>& sleepers, std::mutex& mu,
                    std::condition_variable& cv) {
    epoch.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers.load(std::memory_order_seq_cst) != 0) {
        std::lock_guard<std::mutex> lk(mu);
        cv.notify_all();
    }
}

/// Publish the batch whose description the caller has just written: reset `done`, then `head` (release), then the
/// epoch (`do_publish`).  Every job of the previous batch has completed, so nothing adds to `done` until this
/// batch's first claim.  Aborts (after the stall hook) for a batch outside 0..65535 jobs.
template <class Ops, class DoPublish>
inline uint32_t begin_batch(std::atomic<uint32_t>& done, std::atomic<uint32_t>& epoch, std::atomic<uint64_t>& head, int n,
                            DoPublish&& do_publish) {
    if (n < 0 || n > 0xffff) {
        std::fprintf(stderr, "architec: expert pool batch of %d jobs is out of range\n", n);
        Ops::run_stall_hook();   // R2
        std::abort();
    }
    done.store(0, std::memory_order_relaxed);
    const uint32_t e = epoch.load(std::memory_order_relaxed) + 1;   // only the host bumps the epoch
    head.store(pack_head(e, (uint32_t) n, 0), std::memory_order_release);
    do_publish();
    return e;
}

// ARCHI_POOL_UMWAIT=<TSC cycles> (opt-in): a parked worker waits with UMONITOR/UMWAIT on the epoch's cache line
// instead of spinning on _mm_pause.  0, unset, or a CPU without WAITPKG (CPUID.7.0:ECX bit 5): the spin, unchanged.
// ARCHI_POOL_UMWAIT_C02=1: the deeper C0.2 state; ARCHI_POOL_UMWAIT_ESC=<cycles>: C0.1 first, C0.2 after.
inline bool cpu_waitpkg() {
    unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, 0, 0);
    if (x[0] < 7) return false;
    __cpuidex(x, 7, 0);
    r[2] = (unsigned) x[2];
#else
    __cpuid_count(0, 0, r[0], r[1], r[2], r[3]);
    if (r[0] < 7) return false;
    __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
#endif
    return ((r[2] >> 5) & 1u) != 0;
}
inline uint64_t umwait_cycles() {
    static const uint64_t c = [] {
        const char* e = archi::env::get("ARCHI_POOL_UMWAIT");
        if (e == nullptr || std::strtoll(e, nullptr, 10) <= 0) return (uint64_t) 0;
        if (!cpu_waitpkg()) {
            std::fprintf(stderr, "architec: ARCHI_POOL_UMWAIT: this CPU has no WAITPKG, the workers spin\n");
            return (uint64_t) 0;
        }
        std::fprintf(stderr, "architec: ARCHI_POOL_UMWAIT: parked workers wait with UMWAIT (%lld cycles)\n", std::strtoll(e, nullptr, 10));
        return (uint64_t) std::strtoll(e, nullptr, 10);
    }();
    return c;
}
inline unsigned umwait_state() {   // 1 = C0.1 (light), 0 = C0.2
    static const unsigned s = [] { const char* e = archi::env::get("ARCHI_POOL_UMWAIT_C02"); return e && *e == '1' ? 0u : 1u; }();
    return s;
}
inline uint64_t umwait_escalate() {   // a park that has lasted this long is a GPU phase, where a slower wake costs little
    static const uint64_t c = [] {
        const char* e = archi::env::get("ARCHI_POOL_UMWAIT_ESC");
        return e ? (uint64_t) (std::max)(0LL, std::strtoll(e, nullptr, 10)) : (uint64_t) 0;
    }();
    return c;
}
// false when `epoch` moved before the wait (the monitor is armed first, so a publish after the check wakes it).  The
// instructions are compiled for this one function (clang and GCC), not for the file.
#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("waitpkg")))
#endif
inline bool umwait_unless_moved(const std::atomic<uint32_t>& epoch, uint32_t seen, unsigned state, uint64_t until) {
    _umonitor((void*) &epoch);
    if (epoch.load(std::memory_order_acquire) != seen) return false;
    _umwait(state, until);
    return true;
}

/// A parked worker's wait for the next epoch.  Spins (`_mm_pause`, or UMWAIT) and AFTER `spin_before_sleep` with no
/// work sleeps on `cv` (issue #4); the clock is read once every 1024 pauses, so the spin itself is unchanged.
/// NOTHING ELSE HAPPENS IN THE SPIN: it used to count pauses with a locked read-modify-write, and the workers
/// invalidated the very line the host writes to publish.  Returns true when a new epoch arrived (the caller reads
/// it), false when the pool is stopping.
inline bool park_until_work(const std::atomic<uint32_t>& epoch, const std::atomic<bool>& stop, uint32_t seen,
                            std::chrono::microseconds spin_before_sleep, std::atomic<int32_t>& wstate_i,
                            int32_t code_parked, int32_t code_sleeping, std::atomic<uint32_t>& sleepers, std::mutex& mu,
                            std::condition_variable& cv) {
    const auto parked_at = std::chrono::steady_clock::now();
    uint32_t spins = 0;
    const uint64_t um = umwait_cycles(), um_esc = umwait_escalate();
    const uint64_t um_t0 = um != 0 && um_esc != 0 ? __rdtsc() : 0;
    while (epoch.load(std::memory_order_acquire) == seen) {
        if (stop.load(std::memory_order_relaxed)) return false;
        if (um != 0) {   // wake on the publish's write to the epoch, or after `um` cycles
            const uint64_t now = __rdtsc();
            const unsigned st = um_esc != 0 ? (now - um_t0 < um_esc ? 1u : 0u) : umwait_state();
            if (!umwait_unless_moved(epoch, seen, st, now + um)) break;
            if ((++spins & 15u) != 0) continue;   // each wait is ~um cycles: look at the clock more often
        } else {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
        }
        if (std::chrono::steady_clock::now() - parked_at < spin_before_sleep) continue;
        std::unique_lock<std::mutex> lk(mu);
        wstate_i.store(code_sleeping, std::memory_order_relaxed);
        sleepers.fetch_add(1, std::memory_order_seq_cst);
        cv.wait(lk, [&] { return epoch.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed); });
        sleepers.fetch_sub(1, std::memory_order_relaxed);
        wstate_i.store(code_parked, std::memory_order_relaxed);
    }
    return !stop.load(std::memory_order_acquire);
}

/// The host waits for every one of `n` workers to be parked, bounded by `stall` (issue #29): a stall tells the GPU
/// waits to let go, runs the stall hook and aborts, so the server can start the engine again.
template <class Ops>
inline void wait_parked(const std::atomic<uint32_t>& parked, int n, std::atomic<int32_t>& hstate, std::atomic<int64_t>& hstate_ms,
                        int32_t code_wait_parked, const char* what, std::chrono::seconds stall) {
    hstate.store(code_wait_parked, std::memory_order_relaxed);
    hstate_ms.store(now_ms(), std::memory_order_relaxed);
    uint32_t spins = 0;
    std::chrono::steady_clock::time_point t0{};
    while (parked.load(std::memory_order_acquire) != (uint32_t) n) {
        _mm_pause();
        if ((++spins & 1023u) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (spins == 1024u) t0 = now;
        else if (now - t0 > stall) {
            std::fprintf(stderr, "architec: the CPU expert pool stalled %s (%u of %d workers parked) - stopping the engine "
                                 "so the server can start it again (issue #29)\n",
                         what, parked.load(), n);
            Ops::release_gpu_waits(stderr);   // #267: the GPU may be spinning on this layer's flag
            std::fflush(stderr);
            Ops::run_stall_hook();   // R2
            std::abort();
        }
    }
}

/// The host waits for `n` jobs to be done (`>=`: never a wait that an overshoot outlives); progress restarts the clock.
template <class Ops>
inline void wait_done(const std::atomic<uint32_t>& done, const std::atomic<uint32_t>& parked, int n_workers, int n,
                      std::atomic<int32_t>& hstate, std::atomic<int64_t>& hstate_ms, int32_t code_wait_done,
                      std::chrono::seconds stall) {
    hstate.store(code_wait_done, std::memory_order_relaxed);
    hstate_ms.store(now_ms(), std::memory_order_relaxed);
    uint32_t spins = 0, seen = 0;
    std::chrono::steady_clock::time_point t0{};
    for (;;) {
        const uint32_t d = done.load(std::memory_order_acquire);
        if (d >= (uint32_t) n) return;
        _mm_pause();
        if ((++spins & 1023u) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (spins == 1024u || d != seen) { t0 = now; seen = d; }     // progress restarts the clock
        else if (now - t0 > stall) {
            std::fprintf(stderr, "architec: the CPU expert pool stalled: %u of %d jobs done, %u of %d workers parked - "
                                 "stopping the engine so the server can start it again (issue #29)\n",
                         d, n, parked.load(), n_workers);
            Ops::release_gpu_waits(stderr);   // #267
            std::fflush(stderr);
            Ops::run_stall_hook();   // R2
            std::abort();
        }
    }
}

// ---------------------------------------------------------------- the watchdog's diag text (issue #31)
struct StateCodes {
    int32_t parked, sleeping, between, idle, wait_parked, wait_done;
};
inline void diag_text(std::FILE* f, uint32_t epoch, uint64_t head, uint32_t done, uint32_t parked, int n, uint32_t sleepers,
                      int mode, const std::atomic<int32_t>* wstate, int32_t hs, int64_t hstate_ms, const StateCodes& c) {
    std::fprintf(f, "  expert pool: epoch %u, batch epoch %u: %u of %u jobs claimed, %u done; %u of %d workers parked, "
                    "%u sleeping; mode %d\n", epoch, head_epoch(head), head_next(head), head_jobs(head), done, parked, n,
                 sleepers, mode);
    std::fprintf(f, "  expert pool threads:");
    for (int i = 0; i < n; ++i) {
        const int32_t s = wstate[(size_t) i].load();
        if (s == c.parked) std::fprintf(f, " w%d=parked", i);
        else if (s == c.sleeping) std::fprintf(f, " w%d=sleeping", i);
        else if (s == c.between) std::fprintf(f, " w%d=draining", i);
        else std::fprintf(f, " w%d=job%d", i, s);
    }
    const char* hn = hs == c.idle ? "idle" : hs == c.wait_parked ? "waiting for the workers to park"
                   : hs == c.wait_done ? "waiting for the jobs to finish" : "running a job";
    std::fprintf(f, "; host %s", hn);
    if (hs >= 0) std::fprintf(f, " %d", hs);
    std::fprintf(f, " for %lld ms\n", (long long) (now_ms() - hstate_ms));
}

// ---------------------------------------------------------------- placement
/// One logical processor and the physical core it belongs to (the same two fields as the engine's LogicalCpuInfo).
struct LogicalCpu {
    int cpu = -1;
    long core = -1;
};

/// The thread's placement before pin_current_thread (the same fields as the engine's ThreadAffinity).
struct AffinityB70 {
#if defined(_WIN32)
    std::vector<unsigned long> cpu_sets;
#else
    unsigned long mask = 0;
#endif
    bool valid = false;
};

#if !defined(_WIN32)
inline long cpu_topology(int cpu, const char* what) {
    char path[96];
    std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, what);
    long v = -1;
    if (std::FILE* f = std::fopen(path, "r")) {
        if (std::fscanf(f, "%ld", &v) != 1) v = -1;
        std::fclose(f);
    }
    return v;
}
#endif

/// One logical processor per PHYSICAL core, so a worker is never scheduled onto an SMT sibling of another worker;
/// `skip_first` drops the first (the host loop's).  Numbered group * 64 + the bit on Windows, the CPU id on Linux.
inline std::vector<int> physical_cores(bool skip_first) {
    std::vector<int> cores;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len);
    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
    if (len != 0 && GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) {
        for (const char* p = buf.data(); p < buf.data() + len;) {
            const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(p);
            if (e->Relationship == RelationProcessorCore && e->Processor.GroupCount > 0) {
                const GROUP_AFFINITY& g = e->Processor.GroupMask[0];
                for (int bit = 0; bit < 64; ++bit)
                    if (g.Mask & (KAFFINITY(1) << bit)) {
                        cores.push_back((int) g.Group * 64 + bit);
                        break;
                    }
            }
            p += e->Size;
        }
    } else {   // an old Windows: every active processor counts, group by group
        for (WORD group = 0; group < GetActiveProcessorGroupCount(); ++group) {
            const DWORD count = GetActiveProcessorCount(group);
            for (DWORD i = 0; i < count && i < 64; ++i) cores.push_back((int) group * 64 + (int) i);
        }
    }
#else
    // The logical CPUs this process may run on, ONE PER PHYSICAL CORE (issue #40): sysfs names each CPU's (package,
    // core); the first allowed CPU of each pair is kept.  Without sysfs every allowed CPU counts.
    std::vector<int> allowed;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, &set)) allowed.push_back(i);
    } else {
        for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) allowed.push_back((int) i);
    }
    std::vector<std::pair<long, long>> seen;
    for (int cpu : allowed) {
        const long pkg = cpu_topology(cpu, "physical_package_id"), core = cpu_topology(cpu, "core_id");
        if (pkg >= 0 && core >= 0) {
            const std::pair<long, long> key{pkg, core};
            if (std::find(seen.begin(), seen.end(), key) != seen.end()) continue;   // an SMT sibling
            seen.push_back(key);
        }
        cores.push_back(cpu);
    }
#endif
    if (skip_first && !cores.empty()) cores.erase(cores.begin());
    return cores;
}

/// Every logical processor this process may run on and the physical core it belongs to.  Empty when the system does not say.
inline std::vector<LogicalCpu> logical_cpu_layout() {
    std::vector<LogicalCpu> out;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return out;
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len))
        return out;
    // a `start /affinity` or a job limit on a PC with one processor group: only those processors are the process's
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    const bool limited = GetActiveProcessorGroupCount() == 1 && GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask);
    long core = 0;
    for (const char* p = buf.data(); p < buf.data() + len; p += ((const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p)->Size) {
        const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
        if (e->Relationship != RelationProcessorCore) continue;
        for (WORD group = 0; group < e->Processor.GroupCount; ++group) {
            const GROUP_AFFINITY& g = e->Processor.GroupMask[group];
            for (int bit = 0; bit < 64; ++bit)
                if ((g.Mask & (KAFFINITY(1) << bit)) && (!limited || (proc_mask & (DWORD_PTR(1) << bit))))
                    out.push_back({(int) (g.Group * 64 + bit), core});
        }
        ++core;
    }
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return out;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) continue;
        const long pkg = cpu_topology(cpu, "physical_package_id"), core = cpu_topology(cpu, "core_id");
        out.push_back({cpu, pkg >= 0 && core >= 0 ? pkg * 1000000 + core : -1});
    }
#endif
    return out;
}

#if defined(_WIN32)
// The CPU Set of a processor numbered group * 64 + index: CPU Set IDs are opaque, so the entry is found by its group
// and group-relative index.
inline bool cpu_set_for_core(int core, ULONG& id) {
    ULONG bytes = 0;
    if (!GetSystemCpuSetInformation(nullptr, 0, &bytes, GetCurrentProcess(), 0) && GetLastError() != ERROR_INSUFFICIENT_BUFFER)
        return false;
    std::vector<unsigned char> buffer(bytes);
    if (bytes && !GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buffer.data()), bytes, &bytes,
                                            GetCurrentProcess(), 0)) return false;
    constexpr size_t header_size = offsetof(SYSTEM_CPU_SET_INFORMATION, CpuSet);
    for (size_t offset = 0; offset + header_size <= bytes;) {
        const auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + offset);
        if (info->Size < header_size || info->Size > bytes - offset) break;
        if (info->Type == CpuSetInformation && info->Size >= sizeof(SYSTEM_CPU_SET_INFORMATION) &&
            info->CpuSet.Group == core / 64 && info->CpuSet.LogicalProcessorIndex == (core & 63) &&
            (!info->CpuSet.Allocated || info->CpuSet.AllocatedToTargetProcess)) {
            id = info->CpuSet.Id;
            return true;
        }
        offset += info->Size;
    }
    SetLastError(ERROR_NOT_FOUND);
    return false;
}
#endif

/// Hard affinity: a pool worker keeps it until it ends.  Negative core: nothing.
inline void pin_this_thread(int core) {
    if (core < 0) return;
#if defined(_WIN32)
    GROUP_AFFINITY target{};
    target.Group = (WORD) (core / 64);
    target.Mask = KAFFINITY(1) << (core & 63);
    if (!SetThreadGroupAffinity(GetCurrentThread(), &target, nullptr))
        std::fprintf(stderr, "architec cpu pool: affinity for processor %d failed: %lu; previous affinity kept\n", core,
                     (unsigned long) GetLastError());
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#endif
}

/// Pins the calling thread to `core` and returns the placement before (`valid` false if the platform refused).
/// Windows selects a CPU Set, which can be undone; Linux saves the mask.  `Aff`: AffinityB70 or the engine's
/// ThreadAffinity (same fields).
template <class Aff = AffinityB70>
inline Aff pin_current_thread(int core) {
    if (core < 0) return {};
    Aff previous;
#if defined(_WIN32)
    ULONG count = 0, target = 0;
    if (!GetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0, &count) && GetLastError() != ERROR_INSUFFICIENT_BUFFER)
        return {};
    previous.cpu_sets.resize(count);
    if ((count != 0 && !GetThreadSelectedCpuSets(GetCurrentThread(), previous.cpu_sets.data(), count, &count)) ||
        !cpu_set_for_core(core, target) || !SetThreadSelectedCpuSets(GetCurrentThread(), &target, 1)) {
        std::fprintf(stderr, "architec cpu pool: host CPU Set selection for processor %d failed: %lu; previous placement "
                             "kept\n", core, (unsigned long) GetLastError());
        return {};
    }
    previous.cpu_sets.resize(count);
#else
    cpu_set_t prev;
    CPU_ZERO(&prev);
    if (pthread_getaffinity_np(pthread_self(), sizeof prev, &prev) != 0) return {};
    for (int i = 0; i < CPU_SETSIZE && i < 64; ++i)
        if (CPU_ISSET(i, &prev)) previous.mask |= 1ul << i;
    pin_this_thread(core);
#endif
    previous.valid = true;
    return previous;
}

template <class Aff>
inline void restore_thread_affinity(const Aff& previous) {
    if (!previous.valid) return;
#if defined(_WIN32)
    // an empty selection puts the thread back on the process defaults
    if (!SetThreadSelectedCpuSets(GetCurrentThread(), previous.cpu_sets.empty() ? nullptr : previous.cpu_sets.data(),
                                  (ULONG) previous.cpu_sets.size()))
        std::fprintf(stderr, "architec cpu pool: host CPU Set restoration failed: %lu\n", (unsigned long) GetLastError());
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < 64; ++i)
        if ((previous.mask >> i) & 1) CPU_SET(i, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#endif
}

// ---------------------------------------------------------------- process-wide affinity capture & RAII widening guard
// The CPUs the process may use, taken before main: a pinned serve loop thread can temporarily widen its affinity
// (and that of any worker threads it spawns, e.g. the ACZ1 codec's) and restore its prior pin on scope exit.
#if defined(_WIN32)
struct StartAffinity {
    WORD group = 0;
    KAFFINITY mask = 0;
    bool ok = false;
    StartAffinity() noexcept {
        KAFFINITY sys = 0;   // the process mask lives in group 0 on a single-group machine
        ok = GetProcessAffinityMask(GetCurrentProcess(), &mask, &sys) && mask != 0;
        if (!ok) mask = 0;
    }
    int count() const {
        int n = 0;
        for (int i = 0; i < 64; ++i) if (((uint64_t) mask >> i) & 1) ++n;
        return n;
    }
};
inline const StartAffinity g_start_affinity{};

class WideAffinity {
public:
    WideAffinity() {
        restore_ = g_start_affinity.ok && GetThreadGroupAffinity(GetCurrentThread(), &saved_) && [&] {
            GROUP_AFFINITY ga{};
            ga.Group = g_start_affinity.group;
            ga.Mask = g_start_affinity.mask;
            return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
        }();
    }
    WideAffinity(const WideAffinity&) = delete;
    WideAffinity& operator=(const WideAffinity&) = delete;
    ~WideAffinity() { if (restore_) SetThreadGroupAffinity(GetCurrentThread(), &saved_, nullptr); }
private:
    GROUP_AFFINITY saved_{};
    bool restore_ = false;
};
#else
struct StartAffinity {
    cpu_set_t set;
    bool ok = false;
    StartAffinity() noexcept {
        CPU_ZERO(&set);
        ok = sched_getaffinity(0, sizeof set, &set) == 0 && CPU_COUNT(&set) > 0;
    }
    int count() const { return ok ? CPU_COUNT(&set) : 0; }
};
inline const StartAffinity g_start_affinity{};

class WideAffinity {
public:
    WideAffinity() {
        restore_ = g_start_affinity.ok && pthread_getaffinity_np(pthread_self(), sizeof saved_, &saved_) == 0 &&
                   pthread_setaffinity_np(pthread_self(), sizeof g_start_affinity.set, &g_start_affinity.set) == 0;
    }
    WideAffinity(const WideAffinity&) = delete;
    WideAffinity& operator=(const WideAffinity&) = delete;
    ~WideAffinity() { if (restore_) pthread_setaffinity_np(pthread_self(), sizeof saved_, &saved_); }
private:
    cpu_set_t saved_{};
    bool restore_ = false;
};
#endif

inline int start_affinity_cpu_count() {
    return g_start_affinity.ok ? g_start_affinity.count() : (int) std::thread::hardware_concurrency();
}

/// The CPU quota of a container in cores (cgroup v2 cpu.max, v1 cfs quota / period), 0 = none or not Linux.
inline double cgroup_cpu_quota() {
    double quota = 0;
#if defined(__linux__)
    auto first_line = [](const char* path) {
        std::string line;
        if (std::FILE* f = std::fopen(path, "r")) {
            char buf[64] = {0};
            if (std::fgets(buf, sizeof buf, f) != nullptr) line = buf;
            std::fclose(f);
        }
        return line;
    };
    const std::string v2 = first_line("/sys/fs/cgroup/cpu.max");   // "max 100000" or "<quota> <period>"
    if (!v2.empty()) {
        char* end = nullptr;
        const double q = std::strtod(v2.c_str(), &end);
        const double period = end != v2.c_str() ? std::strtod(end, nullptr) : 0;
        if (end != v2.c_str() && q > 0 && period > 0) quota = q / period;
    } else {   // v1: cpu.cfs_quota_us (-1: none) / cpu.cfs_period_us
        const double q = std::strtod(first_line("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").c_str(), nullptr);
        const double period = std::strtod(first_line("/sys/fs/cgroup/cpu/cpu.cfs_period_us").c_str(), nullptr);
        if (q > 0 && period > 0) quota = q / period;
    }
#endif
    return quota;
}

/// The cap on the default worker count: 32 (a 32-core EPYC: 24 lost 2-5% of the decode, 32 and 48 were equal, 63
/// oversubscribed lost 35%), and no more than the container's CPU quota less the host loop's core.
inline int worker_cap(double quota) {
    int cap = 32;
    if (quota > 0) cap = std::min(cap, std::max(1, (int) std::floor(quota) - 1));
    return cap;
}
inline int default_worker_cap() { return worker_cap(cgroup_cpu_quota()); }

#if defined(_WIN32)
/// Names the calling thread "<base>-<index>" ("<base>" for a negative index) for debuggers and profilers.
/// SetThreadDescription (Windows 10 1607 and later) is looked up, not linked: older SDKs and toolchains lack it.
inline void set_thread_name(const char* base, int index) {
    char name[64];
    if (index >= 0) std::snprintf(name, sizeof name, "%s-%d", base, index);
    else std::snprintf(name, sizeof name, "%s", base);
    using SetDesc = HRESULT(WINAPI*)(HANDLE, PCWSTR);
    static const SetDesc fn = (SetDesc) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetThreadDescription");
    if (fn == nullptr) return;
    wchar_t wide[64];
    int i = 0;
    for (; name[i] != '\0' && i < 63; ++i) wide[i] = (wchar_t) (unsigned char) name[i];
    wide[i] = L'\0';
    (void) fn(GetCurrentThread(), wide);
}
#endif

// ---------------------------------------------------------------- pool glue (Phase 17 Track C4: moved out of pool.cpp)
/// A worker thread's whole life after it is pinned: ARRIVE at the park before the first wait, so `parked == n` is true from
/// construction (counting only on the RETURN from a drain leaves it at 0 until each worker has finished one batch, and the first
/// `run()` - which waits for `parked == n` before publishing - then deadlocks on the very first call); wait for an epoch;
/// leave the park; `drain(epoch)` (one claim per iteration, only this epoch's jobs: if the host has moved on the claims fail);
/// back to the park.
template <class Drain>
inline void worker_loop(const std::atomic<uint32_t>& epoch, const std::atomic<bool>& stop,
                        std::chrono::microseconds spin_before_sleep, std::atomic<int32_t>& wstate_i, int32_t code_parked,
                        int32_t code_sleeping, int32_t code_between, std::atomic<uint32_t>& parked,
                        std::atomic<uint32_t>& sleepers, std::mutex& mu, std::condition_variable& cv, Drain&& drain) {
    uint32_t seen = 0;
    parked.fetch_add(1, std::memory_order_acq_rel);
    for (;;) {
        if (!park_until_work(epoch, stop, seen, spin_before_sleep, wstate_i, code_parked, code_sleeping, sleepers, mu, cv))
            return;
        // acquire: the batch this epoch published (`head`, and the description before it) is visible from here
        seen = epoch.load(std::memory_order_acquire);
        parked.fetch_sub(1, std::memory_order_acq_rel);   // leaving the park
        wstate_i.store(code_between, std::memory_order_relaxed);
        drain(seen);
        wstate_i.store(code_parked, std::memory_order_relaxed);
        parked.fetch_add(1, std::memory_order_acq_rel);   // back at the park
    }
}

/// --pool-cores (experimental, off by default): the person's own list of logical processors for the workers, in its order.
/// `check(list, host_cpu)` is the engine's check_pool_cores (cpus, warnings).  Fills `cores` and returns true when the list
/// gave usable processors; says what is wrong with it once per process (a second pool, --batch-cpu-split's, checks it again).
template <class Check>
inline bool select_pool_cores(const std::vector<int>& setting, Check&& check, std::vector<int>& cores) {
    if (setting.empty()) return false;
    const std::vector<int> all = physical_cores(false);   // the host takes the first one (SessionLoopScratch)
    const auto chk = check(setting, all.empty() ? -1 : all[0]);
    static std::atomic<bool> told{false};
    const bool say = !told.exchange(true);
    if (say)
        for (const std::string& w : chk.warnings) std::fprintf(stderr, "architec cpu pool: --pool-cores: %s\n", w.c_str());
    if (chk.cpus.empty()) {
        if (say)
            std::fprintf(stderr, "architec cpu pool: --pool-cores: no usable logical processor in the list; the pool "
                                 "uses its default placement\n");
        return false;
    }
    cores = chk.cpus;
    return true;
}

/// The start-up placement line; `describe(host_cpu)` is the engine's describe_worker_placement over the pinned workers.
template <class Describe>
inline std::string placement_text(bool pinned, int n, int n_pinned, Describe&& describe) {
    if (n <= 0) return "";
    if (!pinned)
        return "CPU workers: " + std::to_string(n) + " workers, not pinned to logical processors (the OS places them)";
    const std::vector<int> all = physical_cores(false);   // the host takes the first one (SessionLoopScratch)
    std::string s = describe(all.empty() ? -1 : all[0]);
    // a worker beyond the cores listed runs unpinned (more --pool-workers than logical processors)
    if (n_pinned < n) s += "; " + std::to_string(n - n_pinned) + " more not pinned";
    return s;
}

/// The multi-token jobs as single-token ones (the oracle contract has no multi kernel; too many experts for the buffers).
template <class Job, class JobMulti>
inline std::vector<Job> single_token_jobs(const JobMulti* jobs, int n) {
    std::vector<Job> single;
    for (int e = 0; e < n; ++e)
        for (int t = 0; t < jobs[e].nt; ++t) {
            Job j;
            j.blob = jobs[e].blob;
            j.act = jobs[e].act[t];
            j.out = jobs[e].out[t];
            single.push_back(j);
        }
    return single;
}

/// The host is idle again (after a batch / a phase): state and the clock the watchdog reads.
inline void mark_host_idle(std::atomic<int32_t>& hstate, std::atomic<int64_t>& hstate_ms, int32_t code_idle) {
    hstate.store(code_idle, std::memory_order_relaxed);
    hstate_ms.store(now_ms(), std::memory_order_relaxed);
}

// ---------------------------------------------------------------- batch / phase flows (Phase 18 Track C1: moved out of pool.cpp)
/// Consecutive laps of one steady clock, in ms (`next()` returns the time since the previous lap).
struct Lap {
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    double next() {
        const auto n = std::chrono::steady_clock::now();
        const double d = ms_between(t, n);
        t = n;
        return d;
    }
};

/// a[t] = f(t) for t < nt.
template <class T, class F>
inline void fill_ptrs(T* a, int nt, F&& f) {
    for (int t = 0; t < nt; ++t) a[t] = f(t);
}

/// Part `part` of `parts` of `rows` rows: [r0, r1).
inline void part_rows(int rows, int part, int parts, int& r0, int& r1) {
    r0 = rows * part / parts;
    r1 = rows * (part + 1) / parts;
}

/// The pool core for worker slot `c` (the pool's first_core + i): -1 when not pinned or past the cores listed.
inline int worker_core(bool pin, const std::vector<int>& cores, int c) {
    return pin && c < (int) cores.size() ? cores[(size_t) c] : -1;
}

/// One batch or phase: wait for every worker to park, describe and publish the batch (`begin() -> epoch`), the host drains
/// too (`host_drain(epoch)`, when it works), wait for the jobs, park again.  `ms` (nullable: wait_park, drain, repark) times
/// the three stages separately: a pool slow at the WORK and one slow at the SYNCHRONISATION need opposite fixes.
template <class WaitParked, class Begin, class HostDrain, class WaitDone>
inline void run_flow(std::atomic<int32_t>& hstate, std::atomic<int64_t>& hstate_ms, int32_t code_idle, bool host_works, int n,
                     const char* before, const char* after, double* const* ms, WaitParked&& wait_parked, Begin&& begin,
                     HostDrain&& host_drain, WaitDone&& wait_done) {
    Lap lap;
    wait_parked(before);
    const double w = lap.next();
    const uint32_t e = begin();
    if (host_works) host_drain(e);
    wait_done(n);
    const double d = lap.next();
    wait_parked(after);   // so the next batch starts from a known state
    mark_host_idle(hstate, hstate_ms, code_idle);
    if (ms != nullptr) { *ms[0] += w; *ms[1] += d; *ms[2] += lap.next(); }
}

/// The multi-token jobs one token at a time, `max_split` at a time through `run_single(jobs, n)`.
template <class Job, class JobMulti, class RunSingle>
inline void run_as_single(const JobMulti* jobs, int n, size_t max_split, RunSingle&& run_single) {
    std::vector<Job> single = single_token_jobs<Job>(jobs, n);
    for (size_t i = 0; i < single.size(); i += max_split)
        run_single(single.data() + i, (int) (std::min)(max_split, single.size() - i));
}

}  // namespace archi_own::cpu_pool_b70
