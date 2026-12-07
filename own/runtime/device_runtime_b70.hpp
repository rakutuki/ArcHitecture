// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/device_runtime_b70.hpp - Pure host-side runtime policy, device selection/ranking,
// watchdog driver, event-mark benchmark decision, kernel preload loop control, and arena
// allocation/alignment state machine.  Header-only C++20, zero SYCL/Strata dependencies,
// no mutable static state.
#pragma once

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <istream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace archi_own::device_runtime_b70 {

// -----------------------------------------------------------------------------
// Backend classification, ASCII normalization, and environment value parsing
// -----------------------------------------------------------------------------

enum class BackendKind {
    LevelZero,
    Cuda,
    Hip,
    Other,
};

inline bool is_engine_backend(BackendKind kind) {
    return kind == BackendKind::LevelZero || kind == BackendKind::Cuda || kind == BackendKind::Hip;
}

inline const char* backend_display_name(BackendKind kind) {
    switch (kind) {
        case BackendKind::LevelZero: return "Level Zero";
        case BackendKind::Cuda: return "CUDA";
        case BackendKind::Hip: return "HIP";
        case BackendKind::Other: return "other";
    }
    return "other";
}

inline std::string to_lower_ascii(std::string_view text) {
    std::string out(text);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

inline std::string_view trim_ascii(std::string_view text) {
    size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
    size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    return text.substr(begin, end - begin);
}

inline bool env_flag_is_one(const char* env_val) {
    return env_val != nullptr && env_val[0] == '1';
}

inline bool env_copy_engine_disabled(const char* env_val) {
    return env_val != nullptr && std::strtol(env_val, nullptr, 10) == 0;
}

inline bool should_enable_sycl_cache(const char* current_env_val) {
    return current_env_val == nullptr;
}

inline std::string normalize_pci_address(bool has_pci, std::string_view raw_pci) {
    if (!has_pci) return "?";
    return to_lower_ascii(raw_pci);
}

inline std::string parse_gpu_pci_filter(const char* env_gpu_pci) {
    if (env_gpu_pci == nullptr || *env_gpu_pci == '\0') return {};
    return to_lower_ascii(env_gpu_pci);
}

/// Parses comma/semicolon-separated non-negative device ordinals (e.g. STRATA_DEVICES="0,1" or STRATA_GPU="0").
inline std::vector<int> parse_device_ordinal_list(std::string_view spec) {
    std::vector<int> ordinals;
    size_t pos = 0;
    while (pos < spec.size()) {
        size_t sep = spec.find_first_of(",;", pos);
        if (sep == std::string_view::npos) sep = spec.size();
        const std::string_view token = trim_ascii(spec.substr(pos, sep - pos));
        if (!token.empty()) {
            std::string owned(token);
            char* end = nullptr;
            const long val = std::strtol(owned.c_str(), &end, 10);
            if (end != owned.c_str() && *end == '\0' && val >= 0 &&
                val <= static_cast<long>((std::numeric_limits<int>::max)())) {
                const int ord = static_cast<int>(val);
                if (std::find(ordinals.begin(), ordinals.end(), ord) == ordinals.end()) {
                    ordinals.push_back(ord);
                }
            }
        }
        pos = (sep < spec.size()) ? (sep + 1) : spec.size();
    }
    return ordinals;
}

struct DeviceEnvSelection {
    std::string gpu_pci;
    std::vector<int> gpu_ordinals;
};

inline DeviceEnvSelection parse_device_env_selection(const char* env_gpu_pci,
                                                     const char* env_gpu,
                                                     const char* env_devices) {
    DeviceEnvSelection sel;
    sel.gpu_pci = parse_gpu_pci_filter(env_gpu_pci);
    if (env_devices != nullptr && *env_devices != '\0') {
        sel.gpu_ordinals = parse_device_ordinal_list(env_devices);
    } else if (env_gpu != nullptr && *env_gpu != '\0') {
        sel.gpu_ordinals = parse_device_ordinal_list(env_gpu);
    }
    return sel;
}

// -----------------------------------------------------------------------------
// Device capability filtering, ranking, and diagnostics
// -----------------------------------------------------------------------------

struct DeviceCapabilities {
    bool has_device_usm = false;
    bool has_host_usm = false;
    bool has_fp16 = false;
    std::vector<size_t> subgroup_sizes;
};

inline std::string check_device_usm_and_fp16(bool has_device_usm, bool has_host_usm, bool has_fp16) {
    if (!has_device_usm || !has_host_usm) return "no device and host USM";
    if (!has_fp16) return "no FP16";
    return {};
}

inline bool has_subgroup_size(const std::vector<size_t>& subgroup_sizes, size_t required = 32) {
    return std::find(subgroup_sizes.begin(), subgroup_sizes.end(), required) != subgroup_sizes.end();
}

inline std::string check_device_capabilities(const DeviceCapabilities& caps) {
    if (std::string why = check_device_usm_and_fp16(caps.has_device_usm, caps.has_host_usm, caps.has_fp16);
        !why.empty()) {
        return why;
    }
    if (!has_subgroup_size(caps.subgroup_sizes, 32)) return "no 32-wide sub-groups";
    return {};
}

inline std::string format_probe_failure(std::string_view err) {
    return std::string("this build has no code for it (") + std::string(err) + ")";
}

inline std::string format_no_gpu_listed(const std::vector<std::string>& platform_names,
                                        std::string_view libsycl_path) {
    std::string seen;
    for (const std::string& name : platform_names) {
        if (!seen.empty()) seen += ", ";
        seen += name;
    }
    return "the SYCL runtime lists no GPU on Level Zero, CUDA or HIP (platforms: " +
           (seen.empty() ? std::string("none") : seen) + "; libsycl: " + std::string(libsycl_path) +
           "): the GPU driver is missing, or the runtime did not load its adapter for the GPU. "
           "Started by hand, the engine needs the lib_dirs of its config in LD_LIBRARY_PATH (the server sets it); "
           "SYCL_UR_TRACE=1 shows which adapters load";
}

struct DeviceCandidateMeta {
    size_t source_index = 0;
    std::string name;
    std::string pci;
    bool integrated = false;
    uint64_t global_mem_bytes = 0;
    uint32_t compute_units = 0;
    std::string unusable_reason;
};

inline std::string format_device_description(const DeviceCandidateMeta& d) {
    const uint64_t mib = d.global_mem_bytes >> 20;
    return d.name + " (" + d.pci + ", " + std::to_string(mib) + " MiB, " +
           std::to_string(d.compute_units) + " CUs, " +
           (d.integrated ? "integrated" : "discrete") + ")";
}

struct DeviceSelectionResult {
    std::vector<size_t> ordered_indices;
    std::string refused_summary;
    std::string error_message;
    bool no_candidates_listed = false;
};

inline DeviceSelectionResult select_and_rank_devices(const std::vector<DeviceCandidateMeta>& raw_candidates,
                                                     const char* env_gpu_pci) {
    DeviceSelectionResult out;
    std::vector<const DeviceCandidateMeta*> usable;
    usable.reserve(raw_candidates.size());

    for (const DeviceCandidateMeta& c : raw_candidates) {
        if (!c.unusable_reason.empty()) {
            out.refused_summary += "; " + c.name + " (" + c.pci + "): " + c.unusable_reason;
            continue;
        }
        usable.push_back(&c);
    }

    if (usable.empty()) {
        if (out.refused_summary.empty()) {
            out.no_candidates_listed = true;
        } else {
            out.error_message = "no usable GPU" + out.refused_summary;
        }
        return out;
    }

    const std::string want_pci = parse_gpu_pci_filter(env_gpu_pci);
    if (!want_pci.empty()) {
        size_t matches = 0;
        for (const DeviceCandidateMeta* c : usable) {
            if (c->pci == want_pci) ++matches;
        }
        if (matches != 1) {
            out.error_message = std::string("STRATA_GPU_PCI=") + env_gpu_pci +
                                ": no usable GPU at that PCI address" + out.refused_summary;
            return out;
        }
    }

    std::stable_sort(usable.begin(), usable.end(),
                     [&want_pci](const DeviceCandidateMeta* x, const DeviceCandidateMeta* y) {
                         if (!want_pci.empty() && (x->pci == want_pci) != (y->pci == want_pci)) {
                             return x->pci == want_pci;
                         }
                         if (x->integrated != y->integrated) return y->integrated;
                         if (x->global_mem_bytes != y->global_mem_bytes) {
                             return x->global_mem_bytes > y->global_mem_bytes;
                         }
                         return x->compute_units > y->compute_units;
                     });

    out.ordered_indices.reserve(usable.size());
    for (const DeviceCandidateMeta* c : usable) {
        out.ordered_indices.push_back(c->source_index);
    }
    return out;
}

inline bool valid_device_ordinal(int ordinal, int count) {
    return ordinal >= 0 && ordinal < count;
}

inline std::string format_invalid_device_error(int ordinal, int count) {
    return "no engine device " + std::to_string(ordinal) + " (" + std::to_string(count) + " usable)";
}

inline std::string format_invalid_device_short_error(int ordinal) {
    return "no engine device " + std::to_string(ordinal);
}

// -----------------------------------------------------------------------------
// Intel IGC workaround parsing and Level Zero queue/status formatting
// -----------------------------------------------------------------------------

struct IgcVersionCheck {
    std::string version;
    bool affected = true;   // a file name with no version is treated as affected
};

inline IgcVersionCheck inspect_igc_library_path(std::string_view real_path) {
    IgcVersionCheck out;
    const size_t slash = real_path.rfind('/');
    const std::string_view name = (slash == std::string_view::npos) ? real_path : real_path.substr(slash + 1);
    constexpr std::string_view kPrefix = "libigc.so.";
    if (name.size() >= kPrefix.size() && name.substr(0, kPrefix.size()) == kPrefix) {
        const std::string_view tail = name.substr(kPrefix.size());
        size_t n = 0;
        while (n < tail.size() && (std::isdigit(static_cast<unsigned char>(tail[n])) || tail[n] == '.')) ++n;
        out.version.assign(tail.data(), n);
        char* rest = nullptr;
        const long major = std::strtol(out.version.c_str(), &rest, 10);
        const long minor = (rest != nullptr && *rest == '.') ? std::strtol(rest + 1, nullptr, 10) : -1;
        if (minor >= 0) out.affected = (major == 2 && minor >= 25 && minor < 32);
    }
    return out;
}

inline std::string format_igc_workaround_warning(std::string_view version) {
    const std::string ver = version.empty() ? std::string("unknown") : std::string(version);
    return "Xe runtime: IGC's GEP simplification is off (IGC_EnableGEPSimplification=0; IGC " + ver +
           "): 2.27 to 2.30 miscompile some reads for Xe2 and later GPUs. The decode of short "
           "prompts is up to 10% slower. For full speed, use Fedora 44 (its IGC is 2.32 or "
           "later), or install with Podman (Fedora 44 inside)\n";
}

struct QueueGroupInfo {
    bool has_copy = false;
    bool has_compute = false;
    uint32_t num_queues = 0;
};

inline std::optional<uint32_t> select_copy_only_queue_group(const std::vector<QueueGroupInfo>& groups) {
    for (uint32_t i = 0; i < static_cast<uint32_t>(groups.size()); ++i) {
        if (groups[i].has_copy && !groups[i].has_compute && groups[i].num_queues > 0) return i;
    }
    return std::nullopt;
}

inline std::string format_ze_device_status(uint32_t result, uint32_t ze_success, uint32_t ze_device_lost) {
    if (result == ze_success) return "answers";
    if (result == ze_device_lost) return "lost";
    char buf[48];
    std::snprintf(buf, sizeof(buf), "Level Zero result 0x%x", static_cast<unsigned>(result));
    return std::string(buf);
}

inline const char* queue_drain_label(bool is_compute, bool is_transfer) {
    if (is_compute) return "compute queue drain";
    if (is_transfer) return "transfer queue drain";
    return "engine stream drain";
}

// -----------------------------------------------------------------------------
// VRAM / UMA / max-allocation limit math
// -----------------------------------------------------------------------------

inline uint64_t parse_env_mib(const char* env_val) {
    return env_val ? (static_cast<uint64_t>(std::strtoull(env_val, nullptr, 10)) << 20) : 0;
}

inline uint64_t parse_uma_headroom_bytes(const char* env_val, long long default_gib = 6) {
    const long long g = (env_val != nullptr) ? std::strtoll(env_val, nullptr, 10) : default_gib;
    return static_cast<uint64_t>((std::max)(0LL, g)) << 30;
}

inline void apply_uma_available_bytes(uint64_t& free_bytes, uint64_t os_avail_bytes, uint64_t headroom_bytes) {
    const uint64_t usable = os_avail_bytes > headroom_bytes ? os_avail_bytes - headroom_bytes : 0;
    free_bytes = (std::min)(free_bytes, usable);
}

inline bool parse_proc_meminfo_available_bytes(std::istream& in, uint64_t& avail_bytes) {
    std::string key;
    uint64_t kb = 0;
    while (in >> key >> kb) {
        if (key == "MemAvailable:") {
            avail_bytes = kb << 10;
            return true;
        }
        in.ignore((std::numeric_limits<std::streamsize>::max)(), '\n');
    }
    return false;
}

inline void apply_vram_limit_math(uint64_t& free_bytes, uint64_t& total_bytes, uint64_t limit_bytes,
                                  uint64_t held_bytes = 0) {
    if (limit_bytes == 0 || limit_bytes >= total_bytes) return;
    const uint64_t reported_used = total_bytes > free_bytes ? total_bytes - free_bytes : 0;
    const uint64_t used = (std::max)(reported_used, held_bytes);
    total_bytes = limit_bytes;
    free_bytes = limit_bytes > used ? limit_bytes - used : 0;
}

inline uint64_t clamp_max_alloc_bytes(uint64_t device_max_alloc, uint64_t limit_bytes) {
    return (limit_bytes != 0 && limit_bytes < device_max_alloc) ? limit_bytes : device_max_alloc;
}

// -----------------------------------------------------------------------------
// Event-mark benchmark decision math (Runtime::measure_marks)
// -----------------------------------------------------------------------------

struct MarkBenchConfig {
    int marks_per_round = 64;
    int rounds = 3;
    double threshold_us_per_mark = 6.0;
};

struct MarkRoundSample {
    double tag_us = 0.0;
    double barrier_us = 0.0;
};

inline std::optional<bool> parse_event_mark_env(const char* env_val) {
    if (env_val == nullptr) return std::nullopt;
    return std::string_view(env_val) == "barrier";
}

inline bool choose_barrier_from_rounds(const std::vector<MarkRoundSample>& samples,
                                       int marks_per_round = 64,
                                       double threshold_us_per_mark = 6.0) {
    double min_tag = 1e30;
    double min_barrier = 1e30;
    for (const MarkRoundSample& s : samples) {
        min_tag = (std::min)(min_tag, s.tag_us);
        min_barrier = (std::min)(min_barrier, s.barrier_us);
    }
    return (min_tag - min_barrier) > static_cast<double>(marks_per_round) * threshold_us_per_mark;
}

template <typename Ops>
bool run_mark_benchmark(Ops&& ops, MarkBenchConfig cfg = {}) {
    std::vector<MarkRoundSample> samples;
    samples.reserve(cfg.rounds > 0 ? static_cast<size_t>(cfg.rounds) : 0);
    for (int round = 0; round < cfg.rounds; ++round) {
        const double tag_us = ops.cost_us(true);
        const double barrier_us = ops.cost_us(false);
        samples.push_back(MarkRoundSample{tag_us, barrier_us});
    }
    return choose_barrier_from_rounds(samples, cfg.marks_per_round, cfg.threshold_us_per_mark);
}

// -----------------------------------------------------------------------------
// GPU stall watchdog state machine (Runtime::watch)
// -----------------------------------------------------------------------------

struct WatchdogConfig {
    std::chrono::seconds poll_interval{1};
    std::chrono::seconds hang_limit{120};
};

struct WaitEntryView {
    std::chrono::steady_clock::time_point since{};
    const char* what = nullptr;
};

struct HangReport {
    std::string what;
    long long elapsed_seconds = 0;
    size_t active_waits = 0;
};

template <typename WaiterRange>
std::optional<HangReport> inspect_waiters_for_hang(const WaiterRange& waiters,
                                                   std::chrono::steady_clock::time_point now,
                                                   std::chrono::seconds hang_limit) {
    for (const auto& w : waiters) {
        if (now - w.since < hang_limit) continue;
        const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(now - w.since).count();
        return HangReport{w.what ? std::string(w.what) : std::string("?"),
                          static_cast<long long>(seconds),
                          waiters.size()};
    }
    return std::nullopt;
}

inline std::string format_hang_diagnostic(const HangReport& report) {
    char buf[256];
    const int n = std::snprintf(buf, sizeof(buf), "Xe runtime: waiting for %s for %lld s (%zu waits in progress)\n",
                                report.what.c_str(), report.elapsed_seconds, report.active_waits);
    if (n >= 0 && static_cast<size_t>(n) < sizeof(buf)) return std::string(buf, static_cast<size_t>(n));
    return "Xe runtime: waiting for " + report.what + " for " + std::to_string(report.elapsed_seconds) + " s (" +
           std::to_string(report.active_waits) + " waits in progress)\n";
}

template <typename Ops>
class WatchdogDriver {
public:
    explicit WatchdogDriver(Ops ops, WatchdogConfig cfg = {})
        : ops_(std::move(ops)), cfg_(cfg) {}

    void run() {
        while (true) {
            if (ops_.wait_stop(cfg_.poll_interval)) return;
            const std::optional<HangReport> hang =
                inspect_waiters_for_hang(ops_.waiters(), ops_.now(), cfg_.hang_limit);
            if (hang.has_value()) {
                ops_.on_hang(*hang);
                return;
            }
        }
    }

private:
    Ops ops_;
    WatchdogConfig cfg_;
};

// -----------------------------------------------------------------------------
// Background kernel preload loop control (Runtime::preload_kernels)
// -----------------------------------------------------------------------------

struct PreloadStats {
    int built = 0;
    int skipped = 0;
    bool stopped_early = false;
};

inline std::string format_preload_trace(const PreloadStats& stats) {
    char buf[128];
    const int n = std::snprintf(buf, sizeof(buf),
                                "architec trace: %d kernels built ahead, %d not for this GPU\n",
                                stats.built, stats.skipped);
    if (n >= 0 && static_cast<size_t>(n) < sizeof(buf)) return std::string(buf, static_cast<size_t>(n));
    return "architec trace: " + std::to_string(stats.built) + " kernels built ahead, " +
           std::to_string(stats.skipped) + " not for this GPU\n";
}

template <typename IdRange, typename Ops>
PreloadStats run_kernel_preload(const IdRange& ids, Ops&& ops) {
    PreloadStats stats;
    for (const auto& id : ids) {
        if (ops.should_stop()) {
            stats.stopped_early = true;
            return stats;
        }
        if (ops.build_one(id)) {
            ++stats.built;
        } else {
            ++stats.skipped;
        }
    }
    if (ops.trace_enabled()) {
        ops.emit_trace(format_preload_trace(stats));
    }
    return stats;
}

// -----------------------------------------------------------------------------
// DeviceArena bump / alignment / capacity / chunked-poison host logic
// -----------------------------------------------------------------------------

inline constexpr uint64_t kArenaBaseAlign = 4096;
inline constexpr uint64_t kArenaPoisonChunkBytes = 1ull << 30;

inline bool valid_arena_bytes(uint64_t bytes) {
    return bytes != 0 && bytes <= (std::numeric_limits<size_t>::max)();
}

inline uint64_t arena_raw_alloc_bytes(uint64_t capacity) {
    return capacity + (kArenaBaseAlign - 1);
}

inline void* arena_align_base(void* raw) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t mask = static_cast<uintptr_t>(kArenaBaseAlign - 1);
    return reinterpret_cast<void*>((addr + mask) & ~mask);
}

struct ArenaChunk {
    uint64_t offset = 0;
    uint64_t size = 0;
};

inline std::vector<ArenaChunk> plan_arena_poison_chunks(uint64_t total_bytes,
                                                        uint64_t chunk_bytes = kArenaPoisonChunkBytes) {
    std::vector<ArenaChunk> chunks;
    if (total_bytes == 0 || chunk_bytes == 0) return chunks;
    for (uint64_t offset = 0; offset < total_bytes; offset += chunk_bytes) {
        chunks.push_back(ArenaChunk{offset, std::min<uint64_t>(chunk_bytes, total_bytes - offset)});
    }
    return chunks;
}

struct ArenaBumpResult {
    void* ptr = nullptr;
    const char* error = nullptr;
};

inline ArenaBumpResult arena_bump_alloc(void* base, uint64_t capacity, uint64_t& used,
                                        uint64_t bytes, uint64_t align = 256) {
    if (align == 0 || (align & (align - 1)) != 0) {
        return {nullptr, "alignment must be a power of two"};
    }
    const uintptr_t address = reinterpret_cast<uintptr_t>(base) + static_cast<uintptr_t>(used);
    const uint64_t padding = (align - (static_cast<uint64_t>(address) & (align - 1))) & (align - 1);
    if (padding > capacity - used || bytes > capacity - used - padding) {
        return {nullptr, "DeviceArena capacity exceeded"};
    }
    const uint64_t offset = used + padding;
    used = offset + bytes;
    return {static_cast<uint8_t*>(base) + offset, nullptr};
}

struct ArenaAllocation {
    void* raw = nullptr;
    void* base = nullptr;
    uint64_t capacity = 0;
    uint64_t used = 0;
};

template <typename Ops>
ArenaAllocation arena_initialize(uint64_t bytes, bool poison, Ops&& ops) {
    if (!valid_arena_bytes(bytes)) {
        ops.fail("DeviceArena requires nonzero bytes");
        return {};
    }
    ArenaAllocation alloc;
    alloc.capacity = bytes;
    alloc.raw = ops.allocate(arena_raw_alloc_bytes(bytes));
    if (!alloc.raw) {
        ops.fail("device USM allocation failed for " + std::to_string(bytes) + " bytes");
        return {};
    }
    alloc.base = arena_align_base(alloc.raw);
    try {
        if (poison) {
            const std::vector<ArenaChunk> chunks = plan_arena_poison_chunks(bytes);
            for (const ArenaChunk& c : chunks) {
                ops.poison_chunk(static_cast<uint8_t*>(alloc.base) + c.offset, 0xff, c.size);
            }
            if (!chunks.empty()) {
                ops.wait_poison("arena poison fill");
            }
        }
    } catch (...) {
        ops.free_raw(alloc.raw);
        alloc.raw = nullptr;
        alloc.base = nullptr;
        throw;
    }
    return alloc;
}

template <typename Ops>
class ArenaDriver {
public:
    ArenaDriver(uint64_t bytes, bool poison, Ops ops) : ops_(std::move(ops)) {
        state_ = arena_initialize(bytes, poison, ops_);
    }

    ~ArenaDriver() {
        if (state_.raw != nullptr) ops_.free_raw(state_.raw);
    }

    ArenaDriver(const ArenaDriver&) = delete;
    ArenaDriver& operator=(const ArenaDriver&) = delete;

    void* alloc(uint64_t bytes, uint64_t align = 256) {
        const ArenaBumpResult res = arena_bump_alloc(state_.base, state_.capacity, state_.used, bytes, align);
        if (res.error != nullptr) {
            ops_.fail(res.error);
            return nullptr;
        }
        return res.ptr;
    }

    uint64_t capacity() const { return state_.capacity; }
    uint64_t used() const { return state_.used; }
    uint64_t peak() const { return state_.used; }
    void* base() const { return state_.base; }
    void* raw() const { return state_.raw; }

private:
    Ops ops_;
    ArenaAllocation state_{};
};

}  // namespace archi_own::device_runtime_b70
