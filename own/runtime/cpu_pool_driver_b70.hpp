// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "cpu_pool_b70.hpp"
#include "runtime/env_b70.hpp"
#include "ops_fwd_b70.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace archi_own::cpu_pool_driver_b70 {

namespace cp = archi_own::cpu_pool_b70;

inline constexpr int kNativeQ2Type = 42;

template <class Pool>
inline void dispatch_diag_pool(const std::atomic<const Pool*>& slot, std::FILE* f) {
    if (const Pool* p = slot.load()) p->diag(f);
}

template <class Out, class In>
inline std::vector<Out> convert_logical_cpu_layout(const std::vector<In>& src) {
    std::vector<Out> out;
    out.reserve(src.size());
    for (const In& c : src) out.push_back(Out{c.cpu, c.core});
    return out;
}

inline void validate_task_count(int tasks, int max_tasks) {
    if (tasks < 0 || tasks > max_tasks)
        throw std::invalid_argument("expert pool tasks must be in 0..4096");
}

inline std::chrono::microseconds resolve_spin_before_sleep(std::chrono::microseconds default_spin,
                                                           const char* env_val) noexcept {
    if (env_val != nullptr) {
        return std::chrono::microseconds((std::max)(0, std::atoi(env_val)));
    }
    return default_spin;
}

template <class CheckCoresFn, class OnRegisterDiagFn, class SpawnWorkerFn,
          class ScratchT, class SplitBufT, class SplitBufMultiT>
inline void init_pool(int n_workers, bool pin, int first_core, int tasks, int max_tasks,
                      int max_split, int max_split_multi, int32_t k_parked,
                      const std::vector<int>& pool_cores_setting,
                      std::chrono::microseconds& spin_before_sleep,
                      bool& pinned, bool& explicit_cores, int& n,
                      std::vector<ScratchT>& scratch,
                      std::unique_ptr<std::atomic<int32_t>[]>& wstate,
                      std::atomic<int64_t>& hstate_ms,
                      std::vector<SplitBufT>& split,
                      std::vector<SplitBufMultiT>& split_multi,
                      std::vector<std::thread>& threads,
                      std::vector<int>& worker_cpus,
                      CheckCoresFn&& check_cores,
                      OnRegisterDiagFn&& register_diag,
                      SpawnWorkerFn&& spawn_worker) {
    validate_task_count(tasks, max_tasks);
    spin_before_sleep = resolve_spin_before_sleep(spin_before_sleep, archi::env::get("ARCHI_POOL_SPIN_US"));
    pinned = pin;
    std::vector<int> cores = cp::physical_cores(true);
    explicit_cores = cp::select_pool_cores(pool_cores_setting, std::forward<CheckCoresFn>(check_cores), cores);
    n = cp::choose_workers(n_workers, explicit_cores, cores.size(),
                           n_workers > 0 || explicit_cores ? 32 : cp::default_worker_cap());
    scratch.resize(static_cast<size_t>(n));
    wstate.reset(new std::atomic<int32_t>[static_cast<size_t>(n)]);
    for (int i = 0; i < n; ++i) wstate[static_cast<size_t>(i)].store(k_parked);
    hstate_ms.store(cp::now_ms());
    register_diag();
    split.resize(static_cast<size_t>(max_split));
    split_multi.resize(static_cast<size_t>(max_split_multi));
    threads.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int c = first_core + i;
        const int core = cp::worker_core(pin, cores, c);
        if (core >= 0) worker_cpus.push_back(core);
        threads.emplace_back([spawn_worker, i, core] {
            cp::pin_this_thread(core);
            spawn_worker(i);
        });
    }
}

template <class UnregisterDiagFn, class PublishFn>
inline void teardown_pool(std::atomic<bool>& stop, std::vector<std::thread>& threads,
                          UnregisterDiagFn&& unregister_diag, PublishFn&& publish) {
    unregister_diag();
    stop.store(true, std::memory_order_release);
    publish();
    for (auto& t : threads) t.join();
}

template <int FF, int H, int MAXT, class ActQT, class ExpertJobT, class ExpertJobMultiT,
          class NativeFmtT, class SplitBufT, class SplitBufMultiT, class ScratchT, class KernelOps>
inline void drain_dispatch(int id, ScratchT& scratch, uint32_t epoch,
                           std::atomic<uint64_t>& head, std::atomic<uint32_t>& done,
                           std::atomic<int32_t>* wstate, std::atomic<int32_t>& hstate,
                           std::atomic<int64_t>& hstate_ms,
                           int mode, int parts_a, int parts_b,
                           ExpertJobT* jobs, std::vector<SplitBufT>& split,
                           ExpertJobMultiT* mjobs, int64_t mrows, int mtasks,
                           const NativeFmtT* nfmt_default, std::vector<SplitBufMultiT>& split_multi,
                           const KernelOps& ops) {
    cp::drain_jobs(head, done, epoch, id >= 0 ? &wstate[static_cast<size_t>(id)] : nullptr, hstate, hstate_ms,
                   [&](uint32_t i) {
                       int g0 = 0, g1 = 0;
                       if (mode == 0) {
                           const ExpertJobT& j = jobs[i];
                           ops.vnni_q(j.blob, *j.act, j.out, scratch);
                       } else if (mode == 1) {
                           const int e = static_cast<int>(i) / parts_a;
                           cp::part_rows(FF, static_cast<int>(i) % parts_a, parts_a, g0, g1);
                           ops.gu_rows(jobs[e].blob, *jobs[e].act, split[static_cast<size_t>(e)].ff, g0, g1);
                       } else if (mode == 2) {
                           const int e = static_cast<int>(i) / parts_b;
                           cp::part_rows(H, static_cast<int>(i) % parts_b, parts_b, g0, g1);
                           ops.down_rows(jobs[e].blob, split[static_cast<size_t>(e)].a2, jobs[e].out, g0, g1);
                       } else {
                           const int per = mode >= 5
                                               ? static_cast<int>(mode == 5 ? nfmt_default->n_ff : nfmt_default->n_embd)
                                               : (mode == 3 ? FF : H);
                           cp::for_each_row_span(mrows, i, mtasks, per, [&](int e, int r0, int r1) {
                               SplitBufMultiT& sb = split_multi[static_cast<size_t>(e)];
                               ExpertJobMultiT& mj = mjobs[e];
                               const NativeFmtT* const nfmt = mj.fmt != nullptr ? mj.fmt : nfmt_default;
                               float* ff[MAXT];
                               const ActQT* a2[MAXT];
                               const void* hq[MAXT];
                               if (mode == 3 || mode == 5)
                                   cp::fill_ptrs(ff, mj.nt, [&](int t) { return sb.ff[t]; });
                               else
                                   cp::fill_ptrs(a2, mj.nt, [&](int t) { return &sb.a2[t]; });
                               if (mode == 3) {
                                   ops.gu_rows_multi(mj.blob, mj.act, mj.nt, ff, r0, r1);
                               } else if (mode == 4) {
                                   ops.down_rows_multi(mj.blob, a2, mj.nt, mj.out, r0, r1);
                               } else if (mode == 5) {
                                   ops.native_gu_rows(*nfmt, mj.blob, mj.nact, mj.nt, ff, r0, r1);
                               } else if (nfmt->d_type == kNativeQ2Type && !ops.canon_layer(*nfmt)) {
                                   ops.q2_rows_any(mj.blob + nfmt->down_off, nfmt->d_row,
                                                   static_cast<int>(nfmt->n_ff / 64), a2, mj.nt, mj.out, r0, r1);
                               } else {
                                   cp::fill_ptrs(hq, mj.nt, [&](int t) { return static_cast<const void*>(sb.hq[t]); });
                                   ops.native_down_rows(*nfmt, mj.blob, hq, mj.nt, mj.out, r0, r1);
                               }
                           });
                       }
                   });
}

template <class WaitParkedFn, class BeginBatchFn, class DrainHostFn, class WaitDoneFn>
inline void run_phase_flow(std::atomic<int32_t>& hstate, std::atomic<int64_t>& hstate_ms, int32_t k_idle,
                           bool host_works, int& mode_field, int& njobs_field, int mode, int n_tasks,
                           WaitParkedFn&& wait_parked, BeginBatchFn&& begin_batch,
                           DrainHostFn&& drain_host, WaitDoneFn&& wait_done) {
    cp::run_flow(hstate, hstate_ms, k_idle, host_works, n_tasks, "before a phase", "after a phase", nullptr,
                 std::forward<WaitParkedFn>(wait_parked),
                 [&] {
                     mode_field = mode;
                     njobs_field = n_tasks;
                     return begin_batch(n_tasks);
                 },
                 std::forward<DrainHostFn>(drain_host),
                 std::forward<WaitDoneFn>(wait_done));
}

template <int FF, int kMaxSplit, class ExpertJobT, class SplitBufT,
          class RunSingleFn, class RunPhaseFn, class QuantQ81Fn>
inline void run_split_flow(ExpertJobT* jobs, int n, int n_workers, bool host_works, bool oracle_enabled,
                           ExpertJobT*& jobs_field, int& parts_a, int& parts_b, int& mode_field,
                           std::vector<SplitBufT>& split, double& ms_drain,
                           RunSingleFn&& run_single, RunPhaseFn&& run_phase, QuantQ81Fn&& quant_q8_1) {
    if (n <= 0) return;
    if (n > kMaxSplit || n_workers == 1 || oracle_enabled) {
        run_single(jobs, n);
        return;
    }
    cp::Lap all;
    jobs_field = jobs;
    parts_a = cp::split_parts(n_workers + (host_works ? 1 : 0), n);
    parts_b = parts_a;
    run_phase(1, n * parts_a);
    for (int e = 0; e < n; ++e) quant_q8_1(split[static_cast<size_t>(e)].ff, FF, split[static_cast<size_t>(e)].a2);
    run_phase(2, n * parts_b);
    mode_field = 0;
    ms_drain += all.next();
}

template <int FF, int H, int kMaxSplit, int kMaxSplitMulti, uint64_t kBlobBytes,
          class ExpertJobT, class ExpertJobMultiT, class SplitBufMultiT,
          class RunSplitFn, class PhaseTasksFn, class RunPhaseFn, class QuantQ81Fn>
inline void run_split_multi_flow(ExpertJobMultiT* jobs, int n, bool oracle_enabled,
                                 ExpertJobMultiT*& mjobs, int64_t& mrows, int& mtasks, int& mode_field,
                                 std::vector<SplitBufMultiT>& split_multi,
                                 double& ms_multi_gu, double& ms_multi_q, double& ms_multi_down,
                                 int64_t& multi_bytes, double& ms_drain,
                                 RunSplitFn&& run_split, PhaseTasksFn&& phase_tasks,
                                 RunPhaseFn&& run_phase, QuantQ81Fn&& quant_q8_1) {
    if (n <= 0) return;
    if (n > kMaxSplitMulti || oracle_enabled) {
        cp::run_as_single<ExpertJobT>(jobs, n, static_cast<size_t>(kMaxSplit), std::forward<RunSplitFn>(run_split));
        return;
    }
    cp::Lap all, lap;
    mjobs = jobs;
    mrows = static_cast<int64_t>(n) * FF;
    mtasks = phase_tasks(mrows);
    run_phase(3, mtasks);
    ms_multi_gu += lap.next();
    for (int e = 0; e < n; ++e)
        for (int t = 0; t < jobs[e].nt; ++t)
            quant_q8_1(split_multi[static_cast<size_t>(e)].ff[t], FF, split_multi[static_cast<size_t>(e)].a2[t]);
    ms_multi_q += lap.next();
    mrows = static_cast<int64_t>(n) * H;
    mtasks = phase_tasks(mrows);
    run_phase(4, mtasks);
    ms_multi_down += lap.next();
    multi_bytes += static_cast<int64_t>(n) * static_cast<int64_t>(kBlobBytes);
    mode_field = 0;
    ms_drain += all.next();
}

template <int kMaxSplitMulti, class NativeFmtT, class ExpertJobMultiT, class SplitBufMultiT,
          class PhaseTasksFn, class RunPhaseFn, class CanonLayerFn, class QuantAnyFn, class NativeQuantHFn>
inline void run_split_multi_native_flow(const NativeFmtT& f, ExpertJobMultiT* jobs, int n,
                                        ExpertJobMultiT*& mjobs, const NativeFmtT*& nfmt,
                                        int64_t& mrows, int& mtasks, int& mode_field,
                                        std::vector<SplitBufMultiT>& split_multi,
                                        double& ms_multi_gu, double& ms_multi_q, double& ms_multi_down,
                                        int64_t& multi_bytes, double& ms_drain,
                                        PhaseTasksFn&& phase_tasks, RunPhaseFn&& run_phase,
                                        CanonLayerFn&& canon_layer, QuantAnyFn&& quant_any,
                                        NativeQuantHFn&& native_quant_h) {
    if (n <= 0) return;
    cp::Lap all;
    for (int b0 = 0; b0 < n; b0 += kMaxSplitMulti) {
        const int nb = (std::min)(kMaxSplitMulti, n - b0);
        cp::Lap lap;
        mjobs = jobs + b0;
        nfmt = &f;
        mrows = static_cast<int64_t>(nb) * f.n_ff;
        mtasks = phase_tasks(mrows);
        run_phase(5, mtasks);
        ms_multi_gu += lap.next();
        const bool q2 = f.d_type == kNativeQ2Type && !canon_layer(f);
        for (int e = 0; e < nb; ++e)
            for (int t = 0; t < mjobs[e].nt; ++t)
                if (q2)
                    quant_any(split_multi[static_cast<size_t>(e)].ff[t], static_cast<int>(f.n_ff),
                              split_multi[static_cast<size_t>(e)].a2[t]);
                else
                    native_quant_h(f, split_multi[static_cast<size_t>(e)].ff[t],
                                   split_multi[static_cast<size_t>(e)].hq[t]);
        ms_multi_q += lap.next();
        mrows = static_cast<int64_t>(nb) * f.n_embd;
        mtasks = phase_tasks(mrows);
        run_phase(6, mtasks);
        ms_multi_down += lap.next();
    }
    multi_bytes += static_cast<int64_t>(n) * static_cast<int64_t>(f.bytes);
    mode_field = 0;
    ms_drain += all.next();
}

template <class ExpertJobT, class ScratchT, class VnniQFn,
          class WaitParkedFn, class BeginBatchFn, class DrainHostFn, class WaitDoneFn>
inline void run_single_flow(ExpertJobT* jobs, int n, int n_workers, bool host_works,
                            std::vector<ScratchT>& scratch,
                            std::atomic<int32_t>& hstate, std::atomic<int64_t>& hstate_ms, int32_t k_idle,
                            double& ms_wait_park, double& ms_drain, double& ms_repark,
                            ExpertJobT*& jobs_field, int& njobs_field, int& mode_field,
                            VnniQFn&& vnni_q, WaitParkedFn&& wait_parked, BeginBatchFn&& begin_batch,
                            DrainHostFn&& drain_host, WaitDoneFn&& wait_done) {
    if (n <= 0) return;
    if (n_workers == 1) {
        for (int i = 0; i < n; ++i) vnni_q(jobs[i].blob, *jobs[i].act, jobs[i].out, scratch[0]);
        return;
    }
    double* const ms[3] = {&ms_wait_park, &ms_drain, &ms_repark};
    cp::run_flow(hstate, hstate_ms, k_idle, host_works, n, "before a batch", "after a batch", ms,
                 std::forward<WaitParkedFn>(wait_parked),
                 [&] {
                     jobs_field = jobs;
                     njobs_field = n;
                     mode_field = 0;
                     return begin_batch(n);
                 },
                 std::forward<DrainHostFn>(drain_host),
                 std::forward<WaitDoneFn>(wait_done));
}

// ---- Phase 20 (Track 2A): the pool's private entry points and the kernel Ops bound once, so the shim states each flow in one call.

/// The ExpertPool members every flow below calls back into.  Built inside a member function (ARCHI_POOL_HOOKS), which is how the
/// private members are reachable without the shim repeating one lambda per flow.
template <class Pool, class Scratch>
struct PoolHooks {
    Pool* p;
    Scratch* host;
    void (Pool::*wait_parked_)(const char*);
    uint32_t (Pool::*begin_batch_)(int);
    void (Pool::*wait_done_)(int);
    void (Pool::*run_phase_)(int, int);
    int (Pool::*phase_tasks_)(int64_t) const;
    void (Pool::*drain_)(int, Scratch&, uint32_t);
    void wait_parked(const char* what) const { (p->*wait_parked_)(what); }
    uint32_t begin_batch(int n) const { return (p->*begin_batch_)(n); }
    void wait_done(int n) const { (p->*wait_done_)(n); }
    void run_phase(int mode, int tasks) const { (p->*run_phase_)(mode, tasks); }
    int phase_tasks(int64_t rows) const { return (p->*phase_tasks_)(rows); }
    void drain_host(uint32_t epoch) const { (p->*drain_)(-1, *host, epoch); }
    template <class J> void run(J* jobs, int n) const { p->run(jobs, n); }
    template <class J> void run_split(J* jobs, int n) const { p->run_split(jobs, n); }
};
#define ARCHI_POOL_HOOKS(Pool, host)                                                                                    ::archi_own::cpu_pool_driver_b70::PoolHooks<Pool, decltype(host)> {                                                    this, &(host), &Pool::wait_parked, &Pool::begin_batch, &Pool::wait_done, &Pool::run_phase, &Pool::phase_tasks,             &Pool::drain                                                                                                }

template <class H>
inline void run_phase_h(const H& h, std::atomic<int32_t>& hstate, std::atomic<int64_t>& hstate_ms, int32_t k_idle,
                        bool host_works, int& mode_field, int& njobs_field, int mode, int n_tasks) {
    run_phase_flow(hstate, hstate_ms, k_idle, host_works, mode_field, njobs_field, mode, n_tasks,
                   [&](const char* w) { h.wait_parked(w); }, [&](int n) { return h.begin_batch(n); },
                   [&](uint32_t e) { h.drain_host(e); }, [&](int n) { h.wait_done(n); });
}

template <class H, class Ops, class ExpertJobT, class ScratchT>
inline void run_single_h(const H& h, const Ops& ops, ExpertJobT* jobs, int n, int n_workers, bool host_works,
                         std::vector<ScratchT>& scratch, std::atomic<int32_t>& hstate, std::atomic<int64_t>& hstate_ms,
                         int32_t k_idle, double& ms_wait_park, double& ms_drain, double& ms_repark,
                         ExpertJobT*& jobs_field, int& njobs_field, int& mode_field) {
    run_single_flow(jobs, n, n_workers, host_works, scratch, hstate, hstate_ms, k_idle, ms_wait_park, ms_drain, ms_repark,
                    jobs_field, njobs_field, mode_field,
                    [&](auto&&... a) { ops.vnni_q(static_cast<decltype(a)&&>(a)...); },
                    [&](const char* w) { h.wait_parked(w); }, [&](int m) { return h.begin_batch(m); },
                    [&](uint32_t e) { h.drain_host(e); }, [&](int m) { h.wait_done(m); });
}

template <int FF, int kMaxSplit, class H, class Ops, class ExpertJobT, class SplitBufT>
inline void run_split_h(const H& h, const Ops& ops, ExpertJobT* jobs, int n, int n_workers, bool host_works,
                        bool oracle_enabled, ExpertJobT*& jobs_field, int& parts_a, int& parts_b, int& mode_field,
                        std::vector<SplitBufT>& split, double& ms_drain) {
    run_split_flow<FF, kMaxSplit>(jobs, n, n_workers, host_works, oracle_enabled, jobs_field, parts_a, parts_b, mode_field,
                                  split, ms_drain, [&](ExpertJobT* j, int m) { h.run(j, m); },
                                  [&](int mode, int tasks) { h.run_phase(mode, tasks); },
                                  [&](const float* ff, int n_ff, auto& a2) { ops.quant_q8_1(ff, n_ff, a2); });
}

template <int FF, int H, int kMaxSplit, int kMaxSplitMulti, uint64_t kBlobBytes, class ExpertJobT, class Hk, class Ops,
          class ExpertJobMultiT, class SplitBufMultiT>
inline void run_split_multi_h(const Hk& h, const Ops& ops, ExpertJobMultiT* jobs, int n, bool oracle_enabled,
                              ExpertJobMultiT*& mjobs, int64_t& mrows, int& mtasks, int& mode_field,
                              std::vector<SplitBufMultiT>& split_multi, double& ms_multi_gu, double& ms_multi_q,
                              double& ms_multi_down, int64_t& multi_bytes, double& ms_drain) {
    run_split_multi_flow<FF, H, kMaxSplit, kMaxSplitMulti, kBlobBytes, ExpertJobT>(
        jobs, n, oracle_enabled, mjobs, mrows, mtasks, mode_field, split_multi, ms_multi_gu, ms_multi_q, ms_multi_down,
        multi_bytes, ms_drain, [&](ExpertJobT* j, int m) { h.run_split(j, m); },
        [&](int64_t rows) { return h.phase_tasks(rows); }, [&](int mode, int tasks) { h.run_phase(mode, tasks); },
        [&](const float* ff, int n_ff, auto& a2) { ops.quant_q8_1(ff, n_ff, a2); });
}

template <int kMaxSplitMulti, class Hk, class Ops, class NativeFmtT, class ExpertJobMultiT, class SplitBufMultiT>
inline void run_split_multi_native_h(const Hk& h, const Ops& ops, const NativeFmtT& f, ExpertJobMultiT* jobs, int n,
                                     ExpertJobMultiT*& mjobs, const NativeFmtT*& nfmt, int64_t& mrows, int& mtasks,
                                     int& mode_field, std::vector<SplitBufMultiT>& split_multi, double& ms_multi_gu,
                                     double& ms_multi_q, double& ms_multi_down, int64_t& multi_bytes, double& ms_drain) {
    run_split_multi_native_flow<kMaxSplitMulti>(
        f, jobs, n, mjobs, nfmt, mrows, mtasks, mode_field, split_multi, ms_multi_gu, ms_multi_q, ms_multi_down,
        multi_bytes, ms_drain, [&](int64_t rows) { return h.phase_tasks(rows); },
        [&](int mode, int tasks) { h.run_phase(mode, tasks); }, [&](const NativeFmtT& nf) { return ops.canon_layer(nf); },
        [&](const float* ff, int n_ff, auto& a2) { ops.quant_any(ff, n_ff, a2); },
        [&](const NativeFmtT& nf, const float* ff, uint8_t* hq) { ops.native_quant_h(nf, ff, hq); });
}

} // namespace archi_own::cpu_pool_driver_b70
