// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/core/expert_cache.hpp"
#include "archi/core/exchange_storage.hpp"
#include "archi/core/hit_hook.hpp"
#include "archi/kernels/cpu/pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <string>
#include <algorithm>
#include <vector>

namespace archi::kernels::cpu {
struct ExpertLayout;
}

namespace archi::core {

class RemoteExperts;
struct LoadStats;

namespace detail {

inline constexpr uint64_t kNoCacheComplement = ~uint64_t{0};

struct CgroupMemoryStat {
    uint64_t current = 0;
    uint64_t inactive_file = 0;
    uint64_t file_dirty = 0;
    uint64_t file_writeback = 0;
    bool valid = false;
    uint64_t file = 0;
};

bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes);

struct HostMemory {
    uint64_t available = 0;
    uint64_t cgroup_limit = ~uint64_t{0};
};

bool host_available_memory(HostMemory& m, const std::string& meminfo = "/proc/meminfo",
                           const std::string& self_cgroup = "/proc/self/cgroup",
                           const std::string& cgroup_root = "/sys/fs/cgroup");

bool resident_pin_fits(uint64_t copy, uint64_t in_place, uint64_t headroom, uint64_t available, std::string& why);

bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err);

const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback);

int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from);

bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out);

int64_t append_stage_lend_regions(int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
                                  std::vector<uint64_t>& offsets, uint64_t& bytes, uint64_t cap_bytes,
                                  const std::vector<std::vector<std::pair<int32_t, int32_t>>>& regions,
                                  std::string& err);

std::string page_cache_hint(const std::string& meminfo_text);

}

class ExpertSource {
public:
    virtual ~ExpertSource() = default;

    virtual const uint8_t* blob(int64_t layer, int64_t expert) = 0;

    virtual int64_t reads() const { return 0; }

    virtual bool pinned(int64_t layer, int64_t expert) const { (void) layer; (void) expert; return false; }

    virtual void begin_layer(int64_t layer, const int32_t* ids, int64_t k) { (void) layer; (void) ids; (void) k; }

    virtual const uint8_t* device_alias(int64_t layer, int64_t expert) const { (void) layer; (void) expert; return nullptr; }

    virtual bool make_kernel_readable(std::string& err) { err = "this expert source has no such memory"; return false; }

    virtual void prefetch(int64_t layer, int64_t expert) { (void) layer; (void) expert; }

    virtual uint64_t release(int64_t layer, int64_t expert) { (void) layer; (void) expert; return 0; }

    virtual bool pcie_layer(int64_t layer) const { return device_alias(layer, 0) != nullptr; }

    virtual bool transient(int64_t layer, int64_t expert) const { (void) layer; (void) expert; return false; }

    virtual double cached_share(int64_t samples) const { (void) samples; return -1.0; }

    virtual bool register_on(int device, std::string& err) { (void) device; (void) err; return true; }

    virtual bool registered_on(int device) const { (void) device; return false; }

    const std::vector<std::pair<std::string, std::string>>& model_inputs() const { return inputs_; }

    virtual bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst);

    virtual bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
        (void) pairs; (void) n; return false;
    }

    virtual void prefetch(int64_t layer, const int64_t* experts, int64_t n) { (void) layer; (void) experts; (void) n; }

    virtual int64_t prefetch_begin(int64_t layer, const int64_t* experts, int64_t n) {
        prefetch(layer, experts, n);
        return 0;
    }

    virtual bool zc_roles(int64_t layer, int64_t expert, const uint8_t** p) { (void) layer; (void) expert; (void) p; return false; }

    virtual bool linux_file_defaults() const { return false; }

    virtual void warm(int64_t layer, const int64_t* experts, int64_t n) { (void) layer; (void) experts; (void) n; }

    virtual bool warms() const { return false; }

    virtual bool read_ahead_open() const { return true; }
protected:

    void record_inputs(const std::string& pack_experts, const std::string& gguf,
                       const archi::kernels::cpu::ExpertLayout& lay, bool from_gguf);
    std::vector<std::pair<std::string, std::string>> inputs_;
};

class RouterLookahead {
public:
    RouterLookahead() = default;
    ~RouterLookahead();
    RouterLookahead(const RouterLookahead&) = delete;
    RouterLookahead& operator=(const RouterLookahead&) = delete;

    bool start(std::vector<std::vector<uint16_t>> routers, int64_t n_embd, int64_t n_expert, int k, ExpertSource* src,
               std::string& err);

    void submit(int64_t layer, const float* x, int64_t n_tok, const int32_t* host_res);

    void set_depth(int d);
    int depth() const { return depth_; }
    int64_t predicted() const;
    int64_t skipped() const;
    double busy_ms() const;

private:
    void* core_ = nullptr;
    int depth_ = 1;
};

struct GpuPlanSink {
    int32_t* counts = nullptr;
    int32_t* start = nullptr;
    int32_t* dst = nullptr;
    int32_t* tok = nullptr;
    unsigned long long* ptr = nullptr;

    unsigned long long* ptr2 = nullptr;
    int32_t* start2 = nullptr;
    unsigned long long staging = 0;
    int64_t staging_cap = 0;
    int64_t cap = 0;
    void (*publish)(void* ctx) = nullptr;

    void (*fetch)(void* ctx, const uint8_t* const* src, int n, size_t bytes) = nullptr;
    void* ctx = nullptr;

    int pcie_mode = 0;
};

struct PcieSplitTimes;

struct ExpertDispatch {
    archi::kernels::cpu::ExpertPool* pool = nullptr;
    ExpertSource* src = nullptr;
    RouterLookahead* lookahead = nullptr;
    RemoteExperts* remote[3] = {};
    int remote_count = 0;
    int64_t n_expert = archi::kernels::cpu::NE;

    int64_t layers = 0;
    int64_t experts = 0;
    int64_t missing = 0;

    ExpertCache* cache = nullptr;
    int64_t cache_hits = 0;
    int64_t cache_admitted = 0;
    int64_t cache_refused = 0;
    void* cache_stream = nullptr;
    const char* cache_fail = nullptr;

    const uint8_t* cache_base = nullptr;
    int64_t cache_blob = 0;
    const uint64_t* cache_slot_off = nullptr;
    void* hit_scratch = nullptr;
    float* parts_out = nullptr;

    float* hit_out = nullptr;
    int64_t parts_elems = 0;
    const float* mixed = nullptr;
    uint8_t* x_q8_0_hit = nullptr;

    float* x_q8_0_hit_scale = nullptr;
    int32_t* d_slot = nullptr;
    int32_t* d_dst = nullptr;
    std::vector<int32_t> h_slot, h_dst;

    std::vector<uint8_t> is_hit;
    bool decided = false;

    const int32_t* host_res = nullptr;

    bool split_rows = true;

    void* hit_done = nullptr;
    int64_t hit_ready = 0;
    int64_t hit_late = 0;

    bool hit_poke = false;
    bool hit_cpu_order = false;
    int64_t n_hits = 0;

    bool hit_pending = false;
    const char* hit_fail = nullptr;

    bool hits_ready() const {
        return cache != nullptr && cache_base != nullptr && parts_out != nullptr && hit_out != nullptr &&
               mixed != nullptr &&
               hit_scratch != nullptr && x_q8_0_hit != nullptr && x_q8_0_hit_scale != nullptr && d_slot != nullptr && d_dst != nullptr;
    }

    std::vector<archi::kernels::cpu::ExpertJob> jobs;
    archi::kernels::cpu::ActQ act;

    std::vector<archi::kernels::cpu::ActQ> act_multi;

    std::vector<archi::kernels::cpu::NativeAct> nact_multi;
    std::vector<archi::kernels::cpu::ExpertJobMulti> jobs_multi;
    std::vector<int16_t> job_of;

    GpuPlanSink* plan = nullptr;
    int pcie_num = 0;

    PcieSplitTimes* pcie_split = nullptr;
    bool pcie_overlap = false;

    struct SplitRefine {
        double ms = 0.0, ms_model = 0.0;
        int64_t calls = 0, experts = 0;
        int updates = 0;
    } split_refine;
    int64_t pcie_experts = 0;

    int64_t tail_skipped = 0;
    int64_t tail_experts = 0;

    int64_t offload_entries = 0;
    double ms_plan = 0, ms_actq = 0, ms_jobs = 0, ms_run = 0;

    int cold_mode = 0;
    std::vector<archi::kernels::cpu::NativeFmt> zc_fmt;
    int64_t cold_zc = 0;

    std::vector<float> usage;

    bool usage_by_window = false;
    int64_t multi_misses = 0;
    int64_t multi_entries = 0;

    bool failed = false;
    const char* fail = nullptr;
    int64_t fail_layer = -1;
    int64_t fail_expert = -1;
};

void expert_pool_dispatch(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd,
                          int64_t k, float* out);

struct PcieSplitTimes {
    double c0 = 0.0, c = 0.0, p0 = 0.0, p = 0.0, q0 = 0.0, q = 0.0;
    double cb0 = 0.0, cb = 0.0, pb0 = 0.0, pb = 0.0;
    int64_t layer = -1;
};

bool measure_cpu_expert_ms(ExpertDispatch& d, int64_t n_layers, double& c0, double& c, int64_t& layer, std::string& why);

int pcie_split_m(const PcieSplitTimes& t, bool overlap, int f, int h);

bool measure_pcie_split(ExpertDispatch& d, int64_t n_layers, PcieSplitTimes& t, std::string& why);

void read_memory_rate_before(const ExpertDispatch& d, int64_t n_layers);

int tail_skip_rank();
void set_tail_skip_rank(int r);
void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out);

void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k);

class FileExpertSource : public ExpertSource {
public:

    bool register_on(int device, std::string& err) override;
    bool registered_on(int device) const override;
    FileExpertSource();
    ~FileExpertSource() override;
    FileExpertSource(const FileExpertSource&) = delete;
    FileExpertSource& operator=(const FileExpertSource&) = delete;

    bool open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err);

    void set_gguf(const std::string& native) { gguf_ = native; }

    bool gguf_mode() const { return !role_ptr_.empty(); }

    static constexpr uint64_t kResidentWhatFits = ~0ull;
    enum class Pin { off, automatic, on };
    bool pin_cache_complement(
        const ExpertCache& cache, std::string& err, Pin pin = Pin::automatic,
        const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs = {}, int64_t lend_from_slot = -1,
        uint64_t headroom_bytes = 8ull << 30, uint64_t budget_bytes = 0,
        const std::vector<std::pair<int32_t, int32_t>>* rank = nullptr);

    bool pin_complement(
        int64_t n_slots, const std::vector<std::pair<int32_t, int32_t>>& gpu_pairs,
        const std::vector<int32_t>& pair_slot, std::string& err, Pin pin = Pin::automatic,
        const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs = {}, int64_t lend_from_slot = -1,
        uint64_t headroom_bytes = 8ull << 30, uint64_t budget_bytes = 0,
        const std::vector<std::pair<int32_t, int32_t>>* rank = nullptr);

    void stage_lend_regions(std::vector<std::vector<std::pair<int32_t, int32_t>>> regions) {
        stage_lend_regions_ = std::move(regions);
    }
    void close();

    bool mapped() const { return base_ != nullptr; }
    int64_t blobs() const { return blobs_; }
    uint64_t pinned_bytes() const;
    uint64_t resident_bytes() const;
    bool complement_pinned() const;
    bool complement_ready() const;
    uint64_t locked_bytes() const { return complement_locked_; }
    bool resident_locked() const;
    int64_t resident_count() const;

    int64_t resident_lent_slots() const { return complement_lent_slots_; }

    bool has_resident(int64_t layer, int64_t expert) const;

    bool reserve_exchanges(int64_t n, std::string& err, int64_t bounce = 0);
    int64_t exchange_capacity() const;

    bool exchange_pinned() const;

    uint8_t* exchange_buffer(int64_t q, int64_t layer = -1) const;

    bool stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q);

    int64_t commit_exchanges();

    void commit_copies();
    int64_t commit_flip();

    const uint8_t* resident_blob(int64_t layer, int64_t expert) const;
    int64_t exchanges() const;

    bool replace_resident(int64_t layer, int64_t in, int64_t out);
    int64_t ram_adapts() const;

    bool exchange_rotation() const { return exchange_storage_.active(); }
    uint64_t rotated_exchanges() const { return exchange_storage_.exchanges(); }
    uint64_t avoided_exchange_copy_bytes() const { return exchange_storage_.avoided_bytes(); }

    int64_t file_reads() const { return file_reads_.load(std::memory_order_relaxed); }

    int64_t ram_reads() const { return ram_reads_.load(std::memory_order_relaxed); }
    uint64_t file_read_bytes() const { return file_read_bytes_.load(std::memory_order_relaxed); }

    uint64_t file_blob_bytes() const { return file_blob_bytes_.load(std::memory_order_relaxed); }
    double file_ms() const { return (double) file_us_.load(std::memory_order_relaxed) / 1000.0; }

    void set_fetch_threads(int n) { fetch_threads_ = n < 1 ? 1 : n; }

    bool set_unbuffered(uint64_t ram_bytes, std::string& why);
    bool unbuffered() const { return !direct_.empty(); }

    void prefetch_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n);

    bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const override;

    const uint8_t* blob(int64_t layer, int64_t expert) override;
    bool pinned(int64_t layer, int64_t expert) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    bool pcie_layer(int64_t layer) const override;
    bool transient(int64_t layer, int64_t expert) const override;
    double cached_share(int64_t samples) const override;
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;

    void begin_layer(int64_t layer, const int32_t* ids, int64_t k) override;

    void prefetch(int64_t layer, const int64_t* experts, int64_t n) override;

    int64_t prefetch_begin(int64_t layer, const int64_t* experts, int64_t n) override;
    bool zc_roles(int64_t layer, int64_t expert, const uint8_t** p) override;

    void warm(int64_t layer, const int64_t* experts, int64_t n) override;

    bool warms() const override { return (!role_ptr_.empty() || io_pf_) && direct_.empty(); }

    int64_t warmed_hits() const { return warm_hits_.load(std::memory_order_relaxed); }
    int64_t warmed() const { return warm_count_.load(std::memory_order_relaxed); }

    int64_t reads() const override { return reads_; }

    void set_io_prefetch(bool on, int threads);
    bool io_prefetch() const { return io_pf_; }

    void set_io_stats(bool on) { io_stats_ = on || io_pf_; }
    bool io_stats() const { return io_stats_; }
    struct IoCounters {
        uint64_t cached_bytes = 0, uncached_bytes = 0;
        uint64_t pread_bytes = 0, pread_us = 0, pread_n = 0;
        uint64_t pf_jobs = 0, pf_demand = 0, pf_read_blobs = 0, pf_resident_skips = 0, pf_dropped = 0;
        uint64_t pf_used = 0, pf_unused = 0;
        uint64_t pf_bytes = 0, pf_used_bytes = 0;
        uint64_t crit_us = 0;
        uint64_t crit_n = 0;
    };
    IoCounters io_counters() const;

    int64_t zero_copies() const { return zc_count_.load(std::memory_order_relaxed); }

    struct DecodeScope {
        bool prev;
        DecodeScope();
        ~DecodeScope();
    };
    static bool in_decode();
    bool gate_open() const;
    bool read_ahead_open() const override { return gate_open(); }
    bool gate_on() const;
    double gate_ratio() const;
    double gate_held() const;
    double gate_useful() const;
    int64_t gate_closed_windows() const;
    int64_t gate_flips() const;
#if defined(__linux__)

    bool linux_file_defaults() const override { return !role_ptr_.empty(); }
#endif

    bool linux_io_defaults() const {
#if defined(__linux__)
        return role_ptr_.empty() ? cache_room_ratio() >= 0.55 : true;
#else
        return false;
#endif
    }

    double cache_room_ratio() const;

private:

    const uint8_t* resident_blob(size_t index) const;
    const uint8_t* mapped_blob(int64_t layer, int64_t expert) const;

    bool copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const;
    bool open_gguf(std::string& err);
    const uint8_t* staged_blob(int64_t layer, int64_t expert);
    bool claim_stage(int64_t key, size_t& v, bool& fill, bool ahead = false);
    bool fill_stage(size_t v, int64_t layer, int64_t expert, uint8_t* dst);
    void publish_stage(size_t v, int64_t layer, bool ok, double us);
    struct Fill { size_t v; int64_t layer, e; uint8_t* dst; };

    void fill_many(const std::vector<Fill>& todo);

    bool read_direct(const Fill* fills, size_t n) const;
    std::vector<std::string> paths_;
    std::vector<void*> direct_;
    std::vector<int> role_file_;

    bool staged() const { return !role_ptr_.empty() || !direct_.empty(); }

    uint64_t expert_bytes() const;

    void claim_todo(int64_t layer, const int64_t* experts, int64_t n, std::vector<Fill>& todo, bool zc);
    std::vector<int64_t> zc_keys_;
    std::atomic<int64_t> zc_count_{0};

    bool io_pf_ = false;
    bool io_fill_ = false;
    bool io_ahead_ = true;
    bool io_stats_ = false;
    int io_threads_ = 8;
    std::vector<std::thread> io_workers_;
    std::unique_ptr<std::atomic<uint8_t>[]> pf_mark_;
    std::vector<int> io_fds_;
    std::string bin_path_;
    void* ft_ = nullptr;
    struct Span { const uint8_t* p; uint64_t n; int fd; uint64_t off; uint64_t at; };

    int spans(int64_t layer, int64_t expert, Span* out) const;

    uint64_t cached_bytes(int64_t layer, int64_t expert, uint64_t& total, bool exact = true) const;
    void io_worker();
    void io_enqueue(int64_t layer, int64_t expert, bool ahead);
    void io_stop();

    void gate_tick();
    void gate_capacity();
    static constexpr uint64_t kNoComplement = detail::kNoCacheComplement;

    std::string gguf_;
    struct Map {
        const uint8_t* base = nullptr;
        uint64_t bytes = 0;
        int fd = -1;
    };
    std::vector<Map> maps_;
    std::vector<const uint8_t*> role_ptr_;
    std::vector<uint64_t> role_bytes_;

    int fetch_threads_ = 8;
    std::atomic<uint64_t> file_blob_bytes_{0}, file_us_{0};
    std::unique_ptr<std::atomic<uint32_t>[]> warm_stamp_;
    std::atomic<int64_t> warm_hits_{0}, warm_count_{0};
    std::atomic<int64_t> ram_reads_{0};
    std::atomic<uint64_t> file_read_bytes_{0};
    const uint8_t* base_ = nullptr;
    int64_t blobs_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    uint64_t mapped_bytes_ = 0;
    std::vector<uint64_t> layer_offsets_, layer_blob_bytes_;
    void* complement_arena_ = nullptr;
    void* cx_ = nullptr;
    detail::ExchangeStorage exchange_storage_;
    uint64_t complement_lock_off_ = 0;
    uint64_t complement_locked_ = 0;
    int64_t complement_lent_slots_ = 0;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> stage_lend_regions_;
    std::vector<std::pair<int, std::vector<void*>>> stage_reg_;
    std::atomic<int64_t> file_reads_{0};
    int64_t reads_ = 0;
    int fd_ = -1;
};

class ArenaExpertSource : public ExpertSource {
public:
    bool register_on(int device, std::string& err) override;
    bool registered_on(int device) const override;
    ArenaExpertSource() = default;
    ~ArenaExpertSource() override;
    ArenaExpertSource(const ArenaExpertSource&) = delete;
    ArenaExpertSource& operator=(const ArenaExpertSource&) = delete;

    bool open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, int threads, std::string& err,
              const std::string& shared_arena_file = {});

    void set_gguf(const std::string& shard1) { gguf_ = shard1; }
    void close();

    bool mapped() const { return base_ != nullptr; }
    int64_t blobs() const { return blobs_; }
    const uint8_t* blob(int64_t layer, int64_t expert) override;

    const uint8_t* blob_at(int64_t layer, int64_t expert) const;
    int64_t reads() const override { return reads_; }
    bool pinned(int64_t layer, int64_t expert) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    bool make_kernel_readable(std::string& err) override;
    void prefetch(int64_t layer, int64_t expert) override;

    bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const override;
    uint64_t release(int64_t layer, int64_t expert) override;

    const std::string& note() const { return note_; }

    const std::string& ram_warning() const { return ram_warning_; }
    double load_gib_per_second() const { return gib_per_s_; }

    double load_seconds() const { return load_seconds_; }
    double load_read_seconds() const { return load_read_s_; }
    double load_copy_seconds() const { return load_copy_s_; }

    bool is_own_pager() const { return own_pager_ != nullptr; }

    bool apply_host_pin_budget(const std::vector<std::pair<int32_t, int32_t>>& ranked_non_vram, uint64_t budget_bytes,
                               uint64_t min_os_headroom_bytes, uint64_t& locked_out, std::string& summary_out,
                               bool async_mode = false);

    const std::string& arena_file_path() const;
    uint64_t arena_mapped_bytes() const;

    void set_host_pin_paused(bool paused);
    /// Phase E1-B: bytes VirtualLock-ed by the own pager (atomic read) and Stage 1 cold-side release.
    uint64_t host_pin_locked_bytes() const;
    uint64_t yield_cold_host_pin_bytes(uint64_t target_bytes);

private:
    void* arena_ = nullptr;
    void* own_pager_ = nullptr;
    void* map_ = nullptr;
    uint64_t map_bytes_ = 0;
    std::vector<const uint8_t*> dev_slice_;
    uint64_t slice_bytes_ = 0;
    const uint8_t* base_ = nullptr;
    int64_t blobs_ = 0;
    int64_t n_expert_ = 0;
    int64_t reads_ = 0;
    std::string note_;
    std::string ram_warning_;
    double gib_per_s_ = 0.0;
    double load_seconds_ = 0.0;
    double load_read_s_ = 0.0;
    double load_copy_s_ = 0.0;
    uint64_t pinned_bytes_ = 0;
    std::string gguf_;
};

bool check_experts_gguf(const std::string& gguf, const archi::kernels::cpu::ExpertLayout& lay, std::string& err);

bool expert_layout_from_gguf(const std::string& gguf, const std::vector<int64_t>& moe_blocks, int64_t n_expert,
                             int64_t n_embd, int64_t n_ff, std::string& err);
LoadStats load_experts_gguf(const std::string& gguf, uint8_t* dst,
                          const archi::kernels::cpu::ExpertLayout& lay, int threads);

}
