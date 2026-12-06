// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/kernels/cpu/expert.hpp"
#include "archi/kernels/cpu/native_expert.hpp"
#include "archi/kernels/cpu/pool_cores.hpp"

#include <atomic>
#include <cstdio>
#include <memory>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace archi::kernels::cpu {

struct ExpertJob {
    const uint8_t* blob = nullptr;
    const ActQ* act = nullptr;
    float* out = nullptr;
    float weight = 1.0f;
    int slot = -1;
};

struct ExpertJobMulti {
    const uint8_t* blob = nullptr;
    int nt = 0;
    const ActQ* act[MAXT] = {};
    float* out[MAXT] = {};

    const void* nact[MAXT] = {};

    const NativeFmt* fmt = nullptr;
};

std::vector<int> physical_cores(bool skip_first);

void set_pool_cores(const std::vector<int>& cpus);
const std::vector<int>& pool_cores_setting();

std::vector<LogicalCpuInfo> logical_cpu_layout();

struct ThreadAffinity {
#if defined(_WIN32)
    std::vector<unsigned long> cpu_sets;
#else
    unsigned long mask = 0;
#endif
    bool valid = false;
};
ThreadAffinity pin_current_thread(int core);
void restore_thread_affinity(const ThreadAffinity& previous);

class ExpertPool {
public:

    explicit ExpertPool(int n_workers = 0, bool pin = true, bool host_works = true, int first_core = 0, int tasks = 0);
    static constexpr int kMaxTasks = 4096;

    void diag(std::FILE* f) const;
    ~ExpertPool();
    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;

    int workers() const { return n_; }

    bool host_works() const { return host_works_; }

    const std::vector<int>& worker_cpus() const { return worker_cpus_; }

    bool explicit_cores() const { return explicit_cores_; }

    std::string placement_line() const;

    void run(ExpertJob* jobs, int n);

    void run_split(ExpertJob* jobs, int n);
    static constexpr int kMaxSplit = 16;

    void run_split_multi(ExpertJobMulti* jobs, int n);

    void run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n);
    static constexpr int kMaxSplitMulti = 96;

    double ms_multi_gu = 0, ms_multi_q = 0, ms_multi_down = 0;
    int64_t multi_bytes = 0;

    long long pauses() const { return 0; }

    void phase_ms(double& wait_park, double& drain, double& repark) const {
        wait_park = ms_wait_park_;
        drain = ms_drain_;
        repark = ms_repark_;
    }

    static constexpr std::chrono::milliseconds kSpinBeforeSleep{20};

    static constexpr std::chrono::seconds kStall{60};

private:
    int phase_tasks(int64_t rows) const;
    int tasks_ = 0;
    void worker(int id);
    void drain(int id, ExpertScratch& scratch, uint32_t epoch);
    void run_phase(int mode, int n_tasks);

    uint32_t begin_batch(int n);

    void wait_parked(const char* what);
    void wait_done(int n);

    void publish();

    int n_ = 0;
    bool host_works_ = true;
    ExpertJob* jobs_ = nullptr;
    int njobs_ = 0;

    ExpertScratch host_scratch_;

    double ms_wait_park_ = 0.0;
    double ms_drain_ = 0.0;
    double ms_repark_ = 0.0;

    static constexpr int32_t kParked = -1, kSleeping = -2, kBetween = -3, kIdle = -10, kWaitParked = -11,
                             kWaitDone = -12;
    std::unique_ptr<std::atomic<int32_t>[]> wstate_;
    std::atomic<int32_t> hstate_{kIdle};
    std::atomic<int64_t> hstate_ms_{0};
    alignas(64) std::atomic<uint64_t> head_{0};
    alignas(64) std::atomic<uint32_t> done_{0};
    alignas(64) std::atomic<uint32_t> parked_{0};
    alignas(64) std::atomic<uint32_t> epoch_{0};
    alignas(64) std::atomic<bool> stop_{false};

    alignas(64) std::atomic<uint32_t> sleepers_{0};
    std::mutex sleep_mu_;
    std::condition_variable sleep_cv_;
    std::chrono::microseconds spin_before_sleep_{kSpinBeforeSleep};
    std::vector<std::thread> threads_;
    std::vector<int> worker_cpus_;
    bool explicit_cores_ = false;
    bool pinned_ = true;
    std::vector<ExpertScratch> scratch_;

    int mode_ = 0;
    int parts_a_ = 1, parts_b_ = 1;
    struct SplitBuf {
        alignas(64) float ff[FF];
        ActQ a2;
    };
    std::vector<SplitBuf> split_;

    ExpertJobMulti* mjobs_ = nullptr;
    int64_t mrows_ = 0;

    int mtasks_ = 1;
    struct SplitBufMulti {
        alignas(64) float ff[MAXT][FF > kNativeMaxFF ? FF : kNativeMaxFF];
        ActQ a2[MAXT];
        alignas(64) uint8_t hq[MAXT][kNativeHBytes];
    };
    const NativeFmt* nfmt_ = nullptr;
    std::vector<SplitBufMulti> split_multi_;
};

}
