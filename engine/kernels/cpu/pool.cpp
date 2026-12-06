// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/pool.hpp"
#include "archi/platform/aux_cpus.hpp"
#include "archi/platform/thread_name.hpp"
#include "archi/core/progress.hpp"
#include "archi/core/stall_hook.hpp"
#include "archi/kernels/cpu/canon_expert.hpp"
#include "archi/kernels/cpu/expert_layout.hpp"
#include "runtime/cpu_pool_driver_b70.hpp"

#include <atomic>
#include <cstdio>
#include <string>
#include <vector>

namespace archi::kernels::cpu {

namespace cp = archi_own::cpu_pool_b70;
namespace cpd = archi_own::cpu_pool_driver_b70;

namespace {
struct StallOps {
    static void release_gpu_waits(std::FILE* f) { archi::core::release_gpu_waits(f); }
    static void run_stall_hook() { archi::core::run_stall_hook(); }
};

struct KernelOps {
#define KFN(m, f) ARCHI_FWD_FN(m, archi::kernels::cpu::f)
    KFN(vnni_q, s2_expert_vnni_q) KFN(gu_rows, s2_expert_gu_rows) KFN(down_rows, s2_expert_down_rows)
    KFN(gu_rows_multi, s2_expert_gu_rows_multi) KFN(down_rows_multi, s2_expert_down_rows_multi)
    KFN(native_gu_rows, native_gu_rows) KFN(canon_layer, canon_layer) KFN(q2_rows_any, q2_rows_any)
    KFN(native_down_rows, native_down_rows) KFN(quant_q8_1, act_quant_q8_1) KFN(quant_any, act_quant_any)
    KFN(native_quant_h, native_quant_h)
#undef KFN
};

std::vector<int> g_pool_cores;
std::atomic<const ExpertPool*> g_diag_pool{nullptr};
void diag_active_pool(std::FILE* f) {
    cpd::dispatch_diag_pool(g_diag_pool, f);
}
}

std::vector<int> physical_cores(bool skip_first) { return cp::physical_cores(skip_first); }
void set_pool_cores(const std::vector<int>& cpus) { g_pool_cores = cpus; }
const std::vector<int>& pool_cores_setting() { return g_pool_cores; }

std::vector<LogicalCpuInfo> logical_cpu_layout() {
    return cpd::convert_logical_cpu_layout<LogicalCpuInfo>(cp::logical_cpu_layout());
}

ThreadAffinity pin_current_thread(int core) { return cp::pin_current_thread<ThreadAffinity>(core); }
void restore_thread_affinity(const ThreadAffinity& previous) { cp::restore_thread_affinity(previous); }

void ExpertPool::diag(std::FILE* f) const {
    cp::diag_text(f, epoch_.load(), head_.load(), done_.load(), parked_.load(), n_, sleepers_.load(), mode_, wstate_.get(),
                  hstate_.load(), hstate_ms_.load(), {kParked, kSleeping, kBetween, kIdle, kWaitParked, kWaitDone});
}

ExpertPool::ExpertPool(int n_workers, bool pin, bool host_works, int first_core, int tasks)
    : tasks_(tasks), host_works_(host_works) {
    cpd::init_pool(
        n_workers, pin, first_core, tasks, kMaxTasks, kMaxSplit, kMaxSplitMulti, kParked, pool_cores_setting(),
        spin_before_sleep_, pinned_, explicit_cores_, n_, scratch_, wstate_, hstate_ms_, split_, split_multi_,
        threads_, worker_cpus_,
        [](const std::vector<int>& list, int host) { return check_pool_cores(list, logical_cpu_layout(), host); },
        [this] {
            g_diag_pool.store(this);
            archi::core::diag_pool_fn().store(&diag_active_pool);
        },
        [this](int i) {
            archi::platform::name_this_thread("strata-pool", i);
            archi::aux_cpus::note_owned_thread();
            worker(i);
        });
}

std::string ExpertPool::placement_line() const {
    return cp::placement_text(pinned_, n_, static_cast<int>(worker_cpus_.size()), [&](int host_cpu) {
        return describe_worker_placement(worker_cpus_, host_cpu, logical_cpu_layout(), explicit_cores_);
    });
}

ExpertPool::~ExpertPool() {
    cpd::teardown_pool(
        stop_, threads_,
        [this] {
            const ExpertPool* self = this;
            g_diag_pool.compare_exchange_strong(self, nullptr);
        },
        [this] { publish(); });
}

void ExpertPool::publish() { cp::publish(epoch_, sleepers_, sleep_mu_, sleep_cv_); }

void ExpertPool::worker(int id) {
    cp::worker_loop(epoch_, stop_, spin_before_sleep_, wstate_[static_cast<size_t>(id)], kParked, kSleeping, kBetween,
                    parked_, sleepers_, sleep_mu_, sleep_cv_,
                    [&](uint32_t epoch) { drain(id, scratch_[static_cast<size_t>(id)], epoch); });
}

uint32_t ExpertPool::begin_batch(int n) { return cp::begin_batch<StallOps>(done_, epoch_, head_, n, [this] { publish(); }); }

void ExpertPool::wait_parked(const char* what) { cp::wait_parked<StallOps>(parked_, n_, hstate_, hstate_ms_, kWaitParked, what, kStall); }
void ExpertPool::wait_done(int n) { cp::wait_done<StallOps>(done_, parked_, n_, n, hstate_, hstate_ms_, kWaitDone, kStall); }

void ExpertPool::drain(int id, ExpertScratch& scratch, uint32_t epoch) {
    cpd::drain_dispatch<FF, H, MAXT, ActQ>(
        id, scratch, epoch, head_, done_, wstate_.get(), hstate_, hstate_ms_, mode_, parts_a_, parts_b_,
        jobs_, split_, mjobs_, mrows_, mtasks_, nfmt_, split_multi_, KernelOps{});
}

void ExpertPool::run_phase(int mode, int n_tasks) {
    cpd::run_phase_h(ARCHI_POOL_HOOKS(ExpertPool, host_scratch_), hstate_, hstate_ms_, kIdle, host_works_, mode_, njobs_, mode,
                     n_tasks);
}

int ExpertPool::phase_tasks(int64_t rows) const { return cp::phase_tasks(tasks_, rows, n_, host_works_); }

void ExpertPool::run_split(ExpertJob* jobs, int n) {
    cpd::run_split_h<FF, kMaxSplit>(ARCHI_POOL_HOOKS(ExpertPool, host_scratch_), KernelOps{}, jobs, n, n_, host_works_,
                                    expert_oracle_q8_0_enabled(), jobs_, parts_a_, parts_b_, mode_, split_, ms_drain_);
}

void ExpertPool::run_split_multi(ExpertJobMulti* jobs, int n) {
    cpd::run_split_multi_h<FF, H, kMaxSplit, kMaxSplitMulti, BLOB, ExpertJob>(
        ARCHI_POOL_HOOKS(ExpertPool, host_scratch_), KernelOps{}, jobs, n, expert_oracle_q8_0_enabled(), mjobs_, mrows_,
        mtasks_, mode_, split_multi_, ms_multi_gu, ms_multi_q, ms_multi_down, multi_bytes, ms_drain_);
}

void ExpertPool::run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n) {
    cpd::run_split_multi_native_h<kMaxSplitMulti>(ARCHI_POOL_HOOKS(ExpertPool, host_scratch_), KernelOps{}, f, jobs, n, mjobs_,
                                                  nfmt_, mrows_, mtasks_, mode_, split_multi_, ms_multi_gu, ms_multi_q,
                                                  ms_multi_down, multi_bytes, ms_drain_);
}

void ExpertPool::run(ExpertJob* jobs, int n) {
    cpd::run_single_h(ARCHI_POOL_HOOKS(ExpertPool, host_scratch_), KernelOps{}, jobs, n, n_, host_works_, scratch_, hstate_,
                      hstate_ms_, kIdle, ms_wait_park_, ms_drain_, ms_repark_, jobs_, njobs_, mode_);
}

}

#if defined(_WIN32)
namespace archi::platform {
void name_this_thread(const char* base, int index) { archi_own::cpu_pool_b70::set_thread_name(base, index); }
}
#endif
