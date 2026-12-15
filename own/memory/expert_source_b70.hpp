// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/expert_source_b70.hpp - ArcHitecture M7-3 (Track B): the pure-host / Ops-injected parts of the expert
// source (src/core/expert_source.cpp), as MIT code.  Header only, C++20, no strata/ include.  The engine's
// strata::core::detail::* functions and the *ExpertSource classes delegate here; nothing in this file knows a GPU,
// the engine's ExpertLayout, ExchangeStorage or the stall hook - those arrive as function pointers + `void* ctx`.
//
//   1. OS memory and planning helpers   (cgroup / MemAvailable, resident-pin rule, complement planner, PCIe split)
//   2. FNV-1a 64 and the shared-arena pack hash
//   3. ReadOnlyFileMap                  (Win32 CreateFileMappingW / POSIX mmap, RAII, UTF-8 paths)
//   4. ArenaPagerBridge                 (HostArenaPager lifecycle of ArenaExpertSource, reused advise scratch)
//   5. StagePool                        (the GGUF-in-place 3-role slice copy and the staged-blob pool)
//   6. ComplementExchangeCore           (the RAM copy's residency, the exchange buffers, the adaptive-tier commits)
#pragma once

#include "host_arena_pager.hpp"
#include "runtime/env_b70.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#if defined(_WIN32)
#  pragma push_macro("near")
#  pragma push_macro("far")
#  pragma push_macro("ERROR")
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <io.h>
#  pragma pop_macro("ERROR")
#  pragma pop_macro("far")
#  pragma pop_macro("near")
#else
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace archi_own::expert_source_b70 {

// ============================ 1. OS memory and planning helpers ============================

/// Sentinel of the complement planner for a blob that stays in the mapped-file fallback.
inline constexpr uint64_t kNoCacheComplement = ~uint64_t{0};

/// Required cgroup-v2 usage counters for the conservative cache-reclaim allowance.
struct CgroupMemoryStat {
    uint64_t current = 0;
    uint64_t inactive_file = 0;
    uint64_t file_dirty = 0;
    uint64_t file_writeback = 0;
    bool valid = false;
    uint64_t file = 0;   ///< every file page of the group (memory.stat "file"; 0: not given)
};

/// The RAM this process can get: `available` (MemAvailable lowered to the room under the tightest cgroup limit) and
/// `cgroup_limit` (that limit itself, ~0 when there is none).
struct HostMemory {
    uint64_t available = 0;
    uint64_t cgroup_limit = ~uint64_t{0};
};

/// Additional bytes under a finite cgroup limit after reclaiming only clean file cache.  False without the counters.
inline bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes) {
    bytes = 0;
    if (!stat.valid) return false;
    // memory.stat's counters can race memory.current, so bound them to charged usage first.  The whole clean page
    // cache is reclaimable (MemAvailable counts active file pages too), less what the kernel keeps.
    uint64_t reclaimable = std::min(std::max(stat.file, stat.inactive_file), stat.current);
    reclaimable = stat.file_dirty >= reclaimable ? 0 : reclaimable - stat.file_dirty;
    reclaimable = stat.file_writeback >= reclaimable ? 0 : reclaimable - stat.file_writeback;
    reclaimable -= std::min(reclaimable / 2, limit / 64);
    const uint64_t usage_after_reclaim = stat.current - reclaimable;
    bytes = usage_after_reclaim < limit ? limit - usage_after_reclaim : 0;
    return true;
}

/// Reads `<path>/memory.stat` of a cgroup-v2 group.  False when a required counter is missing or malformed.
inline bool read_cgroup_memory_stat(const std::filesystem::path& path, uint64_t current, CgroupMemoryStat& stat) {
    std::ifstream input(path / "memory.stat");
    if (!input) return false;
    bool inactive_file = false, file_dirty = false, file_writeback = false, file = false;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string key;
        uint64_t value = 0;
        if (!(fields >> key >> value)) return false;
        fields >> std::ws;
        if (!fields.eof()) return false;
        if (key == "inactive_file") {
            if (inactive_file) return false;
            inactive_file = true;
            stat.inactive_file = value;
        } else if (key == "file_dirty") {
            if (file_dirty) return false;
            file_dirty = true;
            stat.file_dirty = value;
        } else if (key == "file_writeback") {
            if (file_writeback) return false;
            file_writeback = true;
            stat.file_writeback = value;
        } else if (key == "file") {   // optional (every v2 kernel has it)
            if (file) return false;
            file = true;
            stat.file = value;
        }
    }
    if (!input.eof() || !inactive_file || !file_dirty || !file_writeback) return false;
    stat.current = current;
    stat.valid = true;
    return true;
}

/// Windows: GlobalMemoryStatusEx.  Elsewhere `meminfo`, `self_cgroup` and the cgroup tree under `cgroup_root` (the
/// parameters are for tests): cgroup v2, cgroup v1's memory controller, or MemAvailable alone.  False when unknown.
inline bool host_available_memory(HostMemory& m, const std::string& meminfo = "/proc/meminfo",
                                  const std::string& self_cgroup = "/proc/self/cgroup",
                                  const std::string& cgroup_root = "/sys/fs/cgroup") {
    m = HostMemory{};
#if defined(_WIN32)
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return false;
    m.available = (uint64_t) status.ullAvailPhys;
    return m.available > 0;
#else
    // MemAvailable includes reclaimable page cache, unlike _SC_AVPHYS_PAGES.
    std::ifstream info(meminfo);
    std::string line;
    uint64_t bytes = 0;
    while (std::getline(info, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t value = 0;
        if (fields >> key >> value >> unit && key == "MemAvailable:" && unit == "kB" &&
            value <= std::numeric_limits<uint64_t>::max() / 1024) bytes = value * 1024;
    }
    if (bytes == 0) return false;
    // The tightest cgroup ancestor limit, when its normal mount is visible (a point-in-time guard).
    std::ifstream groups(self_cgroup);
    if (!groups) return false;
    const std::filesystem::path root(cgroup_root);
    bool v2 = false;
    std::string v1_path;   // the memory controller's group (cgroup v1), when there is no v2 line
    while (std::getline(groups, line)) {
        if (line.rfind("0::/", 0) != 0) {
            // v1: "N:controller[,controller]:/path"
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            std::istringstream ctl(line.substr(c1 + 1, c2 - c1 - 1));
            for (std::string c; std::getline(ctl, c, ',');)
                if (c == "memory") v1_path = line.substr(c2 + 1);
            continue;
        }
        auto path = (root / line.substr(4)).lexically_normal();
        if (path.string().rfind(root.string(), 0) != 0 || !std::filesystem::is_directory(path)) return false;
        v2 = true;
        while (path.string().rfind(root.string(), 0) == 0) {
            std::ifstream limit_file(path / "memory.max"), current_file(path / "memory.current");
            std::string limit;
            uint64_t current = 0;
            const bool readable = bool(limit_file >> limit) && bool(current_file >> current);
            // The host's root cgroup has no memory.max; ordinary child groups must expose their limits.
            if (!readable && !(path == root && !std::filesystem::exists(path / "memory.max") &&
                               std::filesystem::exists(path / "cgroup.controllers"))) return false;
            if (readable && limit != "max") {
                try {
                    size_t consumed = 0;
                    const uint64_t cap = std::stoull(limit, &consumed);
                    if (consumed != limit.size()) return false;
                    CgroupMemoryStat stat;
                    if (!read_cgroup_memory_stat(path, current, stat)) return false;
                    uint64_t cgroup_available = 0;
                    if (!cgroup_available_bytes(cap, stat, cgroup_available)) return false;
                    bytes = std::min(bytes, cgroup_available);
                    m.cgroup_limit = std::min(m.cgroup_limit, cap);
                } catch (...) { return false; }
            }
            if (path == root) break;
            path = path.parent_path();
        }
    }
    if (!v2 && !v1_path.empty()) {
        // cgroup v1 (older Docker hosts, RHEL 7/8): the memory controller's group and its ancestors.  An unlimited
        // group says a number near 2^63; a group whose files are not visible is skipped.
        const std::filesystem::path mroot = root / "memory";
        auto path = (mroot / v1_path.substr(v1_path.rfind('/', 0) == 0 ? 1 : 0)).lexically_normal();
        while (path.string().rfind(mroot.string(), 0) == 0) {
            std::ifstream limit_file(path / "memory.limit_in_bytes"), usage_file(path / "memory.usage_in_bytes");
            uint64_t cap = 0, usage = 0;
            if (limit_file >> cap && usage_file >> usage && cap < (1ull << 62)) {
                bytes = std::min(bytes, usage < cap ? cap - usage : 0);
                m.cgroup_limit = std::min(m.cgroup_limit, cap);
            }
            if (path == mroot) break;
            path = path.parent_path();
        }
    }
    m.available = bytes;
    return true;
#endif
}

/// The RAM available now (the default sources), > 0.
inline bool available_memory_bytes(uint64_t& bytes) {
    HostMemory m;
    if (!host_available_memory(m)) return false;
    bytes = m.available;
    return bytes > 0;
}

/// Whether a RAM copy of `copy` bytes may be page-locked: the RAM `available` before it, less the copy, still holds
/// `headroom` and `in_place` (the bytes read from the files through the page cache).  `why` gets the numbers.
inline bool resident_pin_fits(uint64_t copy, uint64_t in_place, uint64_t headroom, uint64_t available,
                              std::string& why) {
    const double gib = 1073741824.0;
    const uint64_t left = available > copy ? available - copy : 0;
    const bool fits = available > 0 && left >= headroom && left - headroom >= in_place;
    char b[512];
    std::snprintf(b, sizeof b,
                  fits ? "the %.2f GiB RAM copy is page-locked: of %.2f GiB available, %.2f GiB stays beside it for the "
                         "%.2f GiB still read from the model's files and the %.0f GiB headroom"
                       : "the %.2f GiB RAM copy stays pageable (#11): of %.2f GiB available, %.2f GiB stays beside it, "
                         "less than the %.2f GiB still read from the model's files and the %.0f GiB headroom (memory "
                         "page-locked there faulted the GPU's copies when the files paged; ARCHI_RESIDENT_PIN=1 locks it "
                         "anyway)",
                  (double) copy / gib, (double) available / gib, (double) left / gib, (double) in_place / gib,
                  (double) headroom / gib);
    why = b;
    return fits;
}

/// The sentence appended to a "not enough RAM" start failure: how much of the RAM is file cache; "" under 1 GiB.
inline std::string page_cache_hint(const std::string& meminfo_text) {
    const auto kib = [&](const char* key) -> uint64_t {
        std::istringstream in(meminfo_text);
        std::string line;
        const std::string want = std::string(key) + ":";
        while (std::getline(in, line)) {
            std::istringstream f(line);
            std::string k;
            uint64_t v = 0;
            if (f >> k >> v && k == want) return v;
        }
        return 0;
    };
    const uint64_t cache = (kib("Cached") + kib("Buffers")) * 1024;
    if (cache < (1ull << 30)) return "";
    char msg[420];
    std::snprintf(msg, sizeof msg,
                  "; %.1f GiB of the RAM is file cache (earlier runs' model files, which Linux gives back on demand - "
                  "'free' showing little is normal). If the start still fails, free it with: "
                  "sync; echo 1 | sudo tee /proc/sys/vm/drop_caches   (or start the server with "
                  "ARCHI_DROP_CACHE_ON_EXIT=1 so it releases its model files when it stops)",
                  (double) cache / 1073741824.0);
    return msg;
}

/// Compact offsets for the experts absent from both GPU tiers.  CPU-only, so it is testable without a GPU.
inline bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers) {
        err = "FileExpertSource: invalid geometry for the cache complement plan";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: cache complement index table is too large";
        return false;
    }
    const size_t count = (size_t) n_layers * (size_t) n_expert;
    std::vector<uint8_t> omitted(count, 0);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("FileExpertSource: ") + label + " pair is outside the expert geometry";
                return false;
            }
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if ((omitted[index] & bit) != 0) {
                err = std::string("FileExpertSource: duplicate ") + label + " pair in the cache complement plan";
                return false;
            }
            if (bit == 2 && (omitted[index] & 1) != 0) {
                err = "FileExpertSource: the primary and additional GPU expert tiers overlap";
                return false;
            }
            omitted[index] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2, "additional GPU")) return false;
    for (uint64_t blob_bytes : layer_blob_bytes) {
        if (blob_bytes == 0) {
            err = "FileExpertSource: cache complement layer has zero-sized expert blobs";
            return false;
        }
    }
    offsets.assign(count, kNoCacheComplement);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const uint64_t blob_bytes = layer_blob_bytes[(size_t) layer];
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
            if (omitted[index] != 0) continue;
            if (bytes > std::numeric_limits<uint64_t>::max() - blob_bytes) {
                offsets.clear();
                bytes = 0;
                err = "FileExpertSource: cache complement size overflows";
                return false;
            }
            offsets[index] = bytes;
            bytes += blob_bytes;
        }
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        offsets.clear();
        bytes = 0;
        err = "FileExpertSource: cache complement exceeds the host address space";
        return false;
    }
    return true;
}

/// One blob through the compact copy when present, otherwise the exact mapped-file fallback.
inline const uint8_t* cache_complement_blob_or_fallback(size_t index, const std::vector<uint64_t>& offsets,
                                                        const uint8_t* complement_host,
                                                        const uint8_t* mapped_fallback) {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement)
        return complement_host + (size_t) offsets[index];
    return mapped_fallback;
}

/// The resident RAM mode: the first GPU-cache slot kept in RAM too (`slot_bytes.size()` = none), or -1 when
/// `base_bytes` alone exceeds `budget`.  Slots are added from the end down to `lend_from` while they still fit.
inline int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes,
                                         uint64_t budget, int64_t lend_from) {
    if (base_bytes > budget) return -1;
    const int64_t slots = (int64_t) slot_bytes.size();
    if (lend_from < 0 || lend_from > slots) lend_from = slots;   // no lend region: only the experts no slot holds
    int64_t keep = slots;
    uint64_t bytes = base_bytes;
    while (keep > lend_from) {
        const uint64_t b = slot_bytes[(size_t) keep - 1];
        if (b > budget - bytes) break;
        bytes += b;
        --keep;
    }
    return keep;
}

/// A layer split: adds each stage's lend region to a plan.  Returns the pairs added, or -1 (plan untouched).
inline int64_t append_stage_lend_regions(int64_t n_layers, int64_t n_expert,
                                         const std::vector<uint64_t>& layer_blob_bytes,
                                         std::vector<uint64_t>& offsets, uint64_t& bytes, uint64_t cap_bytes,
                                         const std::vector<std::vector<std::pair<int32_t, int32_t>>>& regions,
                                         std::string& err) {
    const size_t blobs = (size_t) (n_layers * n_expert);
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers || offsets.size() != blobs) {
        err = "append_stage_lend_regions: the plan does not match the geometry";
        return -1;
    }
    std::vector<std::pair<int32_t, int32_t>> sorted;
    for (const auto& region : regions) {   // the whole request is checked before the plan is touched
        for (const auto& pair : region)
            if (pair.first < 0 || pair.first >= n_layers || pair.second < 0 || pair.second >= n_expert) {
                err = "append_stage_lend_regions: a lend-region expert is outside the model";
                return -1;
            }
        sorted = region;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            err = "append_stage_lend_regions: a stage's lend region repeats an expert";
            return -1;
        }
    }
    int64_t kept = 0;
    for (const auto& region : regions) {
        for (const auto& pair : region) {
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if (offsets[index] != kNoCacheComplement) continue;   // already in the copy
            const uint64_t b = layer_blob_bytes[(size_t) pair.first];
            if (b > cap_bytes - bytes) break;                     // this stage's rest keeps the file fallback
            offsets[index] = bytes;
            bytes += b;
            ++kept;
        }
    }
    return kept;
}

/// The adaptive tier swapped `in` into a GPU slot and `out` out: `out` takes `in`'s place in the compact copy.
/// False, nothing changed, unless `in` is in the copy and `out` is not.
inline bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNoCacheComplement ||
        offsets[out] != kNoCacheComplement) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNoCacheComplement;
    return true;
}

/// An expert's time on each side of the PCIe split, in ms (see ExpertDispatch / measure_pcie_split).
struct PcieSplitTimes {
    double c0 = 0.0, c = 0.0, p0 = 0.0, p = 0.0, q0 = 0.0, q = 0.0;
    double cb0 = 0.0, cb = 0.0, pb0 = 0.0, pb = 0.0;
    int64_t layer = -1;
};

/// Of `f` missed experts of a group with `h` VRAM hits: the number read over PCIe (0 unless it is >= 10% earlier
/// than the CPU taking all `f`).
inline int pcie_split_m(const PcieSplitTimes& t, bool overlap, int f, int h) {
    if (f <= 0) return 0;
    const double hits = h > 0 ? t.q0 + t.q * h : 0.0;
    auto cost = [&](int m) {
        const int k = f - m;
        const bool both = m > 0 && k > 0;
        const double fetch = m > 0 ? (both ? t.pb0 + t.pb * m : t.p0 + t.p * m) : 0.0;
        const double after = m > 0 ? (h > 0 ? t.q * m : t.q0 + t.q * m) : 0.0;   // the fetched experts' compute
        const double gpu = (overlap ? std::max(hits, fetch) : hits + fetch) + after;
        const double cpu = k > 0 ? (both ? t.cb0 + t.cb * k : t.c0 + t.c * k) : 0.0;
        return std::max(gpu, cpu);
    };
    const double all_cpu = cost(0);
    double best = all_cpu;
    int pick = 0;
    for (int m = 1; m <= f; ++m)
        if (const double c = cost(m); c < best) { best = c; pick = m; }
    return best <= 0.9 * all_cpu ? pick : 0;
}

/// The pool calls the split's CPU times are checked against (ExpertDispatch::SplitRefine, field for field).
struct SplitRefineState {
    double ms = 0.0, ms_model = 0.0;
    int64_t calls = 0, experts = 0;
    int updates = 0;
};

/// Checks the decode's own pool calls against the start-up CPU times and rescales them (three updates at most,
/// up to 8x an update).  ARCHI_PCIE_SPLIT_REFINE=0 keeps the start-up times.
inline void refine_split(SplitRefineState& r, PcieSplitTimes& t, bool both, int experts, double ms) {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_PCIE_SPLIT_REFINE");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    if (!on || r.updates >= 3) return;
    r.ms += ms;
    r.ms_model += both ? t.cb0 + t.cb * experts : t.c0 + t.c * experts;
    ++r.calls;
    r.experts += experts;
    if (r.calls < (int64_t) 512 << r.updates || r.experts < 300) return;
    const double ratio = r.ms_model > 0.0 ? r.ms / r.ms_model : 1.0;
    ++r.updates;
    r = SplitRefineState{0.0, 0.0, 0, 0, r.updates};
    if (!(ratio > 0.0) || (ratio >= 1.0 / 1.15 && ratio <= 1.15)) return;
    const double f = std::min(8.0, std::max(0.125, ratio));
    t.c0 *= f;
    t.c *= f;
    t.cb0 *= f;
    t.cb *= f;
    std::fprintf(stderr, "architec: PCIe split: the decode's CPU pool calls took %.2fx the start-up times; an expert on "
                         "the CPU is now %.3f ms (%.3f beside the link), update %d of 3\n", ratio, t.c, t.cb, r.updates);
}

// ============================ 2. FNV-1a 64 and the shared-arena pack hash ============================

inline constexpr uint64_t kFnv64Offset = 1469598103934665603ull;
inline constexpr uint64_t kFnv64Prime = 1099511628211ull;

/// FNV-1a over `n` bytes, continuing from `seed`.
inline uint64_t fnv1a64_bytes(const uint8_t* p, uint64_t n, uint64_t seed = kFnv64Offset) {
    for (uint64_t i = 0; i < n; ++i) { seed ^= p[i]; seed *= kFnv64Prime; }
    return seed;
}
/// Mixes `v`'s eight bytes (host order) into `h`.
inline void fnv1a64_u64(uint64_t& h, uint64_t v) { h = fnv1a64_bytes(reinterpret_cast<const uint8_t*>(&v), sizeof v, h); }
inline void fnv1a64_text(uint64_t& h, const std::string& s) { h = fnv1a64_bytes((const uint8_t*) s.data(), (uint64_t) s.size(), h); }

namespace detail {
#if defined(_WIN32)
/// Strict UTF-8 -> UTF-16; false when `s` is not valid UTF-8 (the caller then takes the ANSI spelling).
inline bool utf8_to_wide(const std::string& s, std::wstring& out) {
    out.clear();
    if (s.empty()) return true;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), (int) s.size(), nullptr, 0);
    if (n <= 0) return false;
    out.assign((size_t) n, L'\0');
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), (int) s.size(), out.data(), n) == n;
}
#endif
/// fopen "rb" with a UTF-8 path on Windows (ANSI as the fallback, as before), plain fopen elsewhere.
inline std::FILE* fopen_read(const std::string& path) {
#if defined(_WIN32)
    std::wstring w;
    if (utf8_to_wide(path, w)) return ::_wfopen(w.c_str(), L"rb");
#endif
    return std::fopen(path.c_str(), "rb");
}
inline bool seek64(std::FILE* f, uint64_t off, int whence) {
#if defined(_WIN32)
    return ::_fseeki64(f, (long long) off, whence) == 0;
#else
    return ::fseeko(f, (off_t) off, whence) == 0;
#endif
}
inline int64_t tell64(std::FILE* f) {
#if defined(_WIN32)
    return (int64_t) ::_ftelli64(f);
#else
    return (int64_t) ::ftello(f);
#endif
}
struct FileCloser { void operator()(std::FILE* f) const { if (f) std::fclose(f); } };
using FilePtr = std::unique_ptr<std::FILE, FileCloser>;
}  // namespace detail

/// A pack's small metadata file (manifest.json, index.txt ...): its name, whether it exists, and its bytes.
inline bool hash_small_file(const std::filesystem::path& path, uint64_t& h, std::string& err) {
    fnv1a64_text(h, path.filename().string());
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fnv1a64_u64(h, 0);
        return true;
    }
    fnv1a64_u64(h, 1);
    std::vector<uint8_t> buf(64u << 10);
    for (;;) {
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        const std::streamsize n = f.gcount();
        if (n > 0) h = fnv1a64_bytes(buf.data(), (uint64_t) n, h);
        if (f.eof()) break;
        if (!f) {
            err = "ArenaExpertSource: cannot hash pack metadata " + path.string();
            return false;
        }
    }
    return true;
}

/// A big source file's fingerprint: its name, its size and three 64 KiB samples (start, middle, end).
inline bool hash_sampled_file_64k(const std::string& path, uint64_t& h, std::string& err) {
    detail::FilePtr f(detail::fopen_read(path));
    if (!f) {
        err = "ArenaExpertSource: cannot sample pack source " + path;
        return false;
    }
    int64_t end = -1;
    if (detail::seek64(f.get(), 0, SEEK_END)) end = detail::tell64(f.get());
    if (end < 0) {
        err = "ArenaExpertSource: cannot size pack source " + path;
        return false;
    }
    const uint64_t bytes = (uint64_t) end;
    fnv1a64_text(h, std::filesystem::path(path).filename().string());
    fnv1a64_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(sample, bytes));
    for (uint64_t off : starts) {
        if (buf.empty()) break;
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) buf.size());
        if (!detail::seek64(f.get(), at, SEEK_SET) ||
            std::fread(buf.data(), 1, buf.size(), f.get()) != buf.size()) {
            err = "ArenaExpertSource: short read while hashing pack source " + path;
            return false;
        }
        fnv1a64_u64(h, at);
        h = fnv1a64_bytes(buf.data(), (uint64_t) buf.size(), h);
    }
    return true;
}

/// What the pack hash covers, as primitives (the engine's ExpertLayout fields).
struct PackHashInput {
    std::string pack_dir;       ///< manifest.json, index.txt and native_experts.txt are read from here
    std::string experts_path;   ///< experts.bin
    std::string gguf;           ///< the --native shard ("" when the pack has experts.bin only)
    int64_t n_layers = 0, n_expert = 0;
    uint64_t total = 0, max_blob = 0;
    bool native = false;
    std::vector<std::string> gguf_file;   ///< the layout's per-role file names beside `gguf`
};

/// The fingerprint a shared expert arena is keyed by.  Never 0.
inline bool compute_shared_arena_pack_hash(const PackHashInput& in, uint64_t& out, std::string& err) {
    uint64_t h = kFnv64Offset;
    fnv1a64_text(h, "strata-shared-expert-arena-pack-v1");
    fnv1a64_u64(h, (uint64_t) in.n_layers);
    fnv1a64_u64(h, (uint64_t) in.n_expert);
    fnv1a64_u64(h, in.total);
    fnv1a64_u64(h, in.max_blob);
    fnv1a64_u64(h, in.native ? 1 : 0);

    const std::filesystem::path pack(in.pack_dir);
    for (const char* name : {"manifest.json", "index.txt", "native_experts.txt"}) {
        if (!hash_small_file(pack / name, h, err)) return false;
    }
    if (std::filesystem::exists(in.experts_path)) {
        if (!hash_sampled_file_64k(in.experts_path, h, err)) return false;
    } else if (!in.gguf.empty()) {
        // Native packs may read experts straight from one or more GGUF shards: sample every distinct source file.
        const std::filesystem::path first(in.gguf);
        std::vector<std::filesystem::path> sources{first};
        for (const std::string& name : in.gguf_file) {
            if (name.empty()) continue;
            const std::filesystem::path p = first.parent_path() / name;
            if (std::find(sources.begin(), sources.end(), p) == sources.end()) sources.push_back(p);
        }
        for (const auto& p : sources) {
            if (!hash_sampled_file_64k(p.string(), h, err)) return false;
        }
    }
    out = h == 0 ? 1 : h;
    return true;
}

// ============================ 3. ReadOnlyFileMap ============================

/// A whole file mapped read-only: the descriptor is the C runtime's on both systems, the view MapViewOfFile's on
/// Windows and mmap's elsewhere.  The free functions are the primitives (the engine keeps descriptors in its own
/// tables); ReadOnlyFileMap is the RAII owner of one file.
#if defined(_WIN32)
inline int open_read_only(const std::string& path) {
    std::wstring w;
    if (detail::utf8_to_wide(path, w)) return ::_wopen(w.c_str(), _O_RDONLY | _O_BINARY | _O_NOINHERIT);
    return ::_open(path.c_str(), _O_RDONLY | _O_BINARY | _O_NOINHERIT);   // not UTF-8: the ANSI spelling
}
inline bool file_bytes(int fd, uint64_t& bytes) {
    struct _stat64 st{};
    if (::_fstat64(fd, &st) != 0 || st.st_size < 0) return false;
    bytes = (uint64_t) st.st_size;
    return true;
}
inline const uint8_t* map_read_only(int fd, uint64_t bytes) {
    HANDLE mapping = CreateFileMappingW((HANDLE) ::_get_osfhandle(fd), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping == nullptr) return nullptr;
    void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, (SIZE_T) bytes);
    CloseHandle(mapping);   // the view keeps the mapping
    return (const uint8_t*) view;
}
inline void unmap_read_only(const uint8_t* view, uint64_t) { UnmapViewOfFile(view); }
inline void close_file(int fd) { ::_close(fd); }
#else
inline int open_read_only(const std::string& path) { return ::open(path.c_str(), O_RDONLY); }
inline bool file_bytes(int fd, uint64_t& bytes) {
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 0) return false;
    bytes = (uint64_t) st.st_size;
    return true;
}
inline const uint8_t* map_read_only(int fd, uint64_t bytes) {
    void* view = mmap(nullptr, (size_t) bytes, PROT_READ, MAP_SHARED, fd, 0);
    return view == MAP_FAILED ? nullptr : (const uint8_t*) view;
}
inline void unmap_read_only(const uint8_t* view, uint64_t bytes) { munmap((void*) view, (size_t) bytes); }
inline void close_file(int fd) { ::close(fd); }
#endif

/// The blob of `expert` in a layer that starts at `layer_offset` of a view of `mapped_bytes`, every blob
/// `blob_bytes` long; nullptr when any part of it lies outside the view (or the arithmetic would overflow).
inline const uint8_t* mapped_blob_ptr(const uint8_t* base, uint64_t mapped_bytes, uint64_t layer_offset,
                                      uint64_t expert, uint64_t blob_bytes) {
    if (base == nullptr || blob_bytes == 0 || expert > std::numeric_limits<uint64_t>::max() / blob_bytes) return nullptr;
    const uint64_t expert_offset = expert * blob_bytes;
    if (layer_offset > mapped_bytes || expert_offset > mapped_bytes - layer_offset) return nullptr;
    const uint64_t offset = layer_offset + expert_offset;
    if (blob_bytes > mapped_bytes - offset) return nullptr;
    return base + (size_t) offset;
}

class ReadOnlyFileMap {
public:
    ReadOnlyFileMap() = default;
    ~ReadOnlyFileMap() { close(); }
    ReadOnlyFileMap(const ReadOnlyFileMap&) = delete;
    ReadOnlyFileMap& operator=(const ReadOnlyFileMap&) = delete;
    ReadOnlyFileMap(ReadOnlyFileMap&& o) noexcept { take(o); }
    ReadOnlyFileMap& operator=(ReadOnlyFileMap&& o) noexcept {
        if (this != &o) { close(); take(o); }
        return *this;
    }

    /// Opens and maps `path`.  `expected_bytes` > 0: the file must be exactly that long.  `err` names what failed.
    bool open(const std::string& path, std::string& err, uint64_t expected_bytes = 0) {
        close();
        fd_ = open_read_only(path);
        if (fd_ < 0) { err = "cannot open " + path; return false; }
        uint64_t have = 0;
        if (!file_bytes(fd_, have) || have == 0) { close(); err = "cannot stat " + path; return false; }
        if (expected_bytes != 0 && have != expected_bytes) {
            char buf[320];
            std::snprintf(buf, sizeof buf, "%s is %llu B, expected %llu B", path.c_str(), (unsigned long long) have,
                          (unsigned long long) expected_bytes);
            close();
            err = buf;
            return false;
        }
        base_ = map_read_only(fd_, have);
        if (base_ == nullptr) { close(); err = "mmap failed on " + path; return false; }
        bytes_ = have;
        return true;
    }
    void close() {
        if (base_ != nullptr) unmap_read_only(base_, bytes_);
        if (fd_ >= 0) close_file(fd_);
        base_ = nullptr;
        bytes_ = 0;
        fd_ = -1;
    }
    bool is_open() const { return base_ != nullptr; }
    const uint8_t* data() const { return base_; }
    uint64_t bytes() const { return bytes_; }
    int fd() const { return fd_; }
    /// See mapped_blob_ptr.
    const uint8_t* mapped_blob_ptr(uint64_t layer_offset, uint64_t expert_idx, uint64_t blob_bytes) const {
        return archi_own::expert_source_b70::mapped_blob_ptr(base_, bytes_, layer_offset, expert_idx, blob_bytes);
    }

private:
    void take(ReadOnlyFileMap& o) {
        base_ = o.base_; bytes_ = o.bytes_; fd_ = o.fd_;
        o.base_ = nullptr; o.bytes_ = 0; o.fd_ = -1;
    }
    const uint8_t* base_ = nullptr;
    uint64_t bytes_ = 0;
    int fd_ = -1;
};

// ============================ 4. ArenaPagerBridge ============================

/// The expert layout as the bridge needs it: function pointers + context (no ExpertLayout, no std::function).
struct LayoutView {
    void* ctx = nullptr;
    int64_t n_layers = 0, n_expert = 0;
    uint64_t max_blob = 0;
    uint64_t (*blob_offset)(void* ctx, int64_t layer, int64_t expert) = nullptr;
    uint64_t (*blob_bytes)(void* ctx, int64_t layer) = nullptr;
};

/// The HostArenaPager lifecycle of ArenaExpertSource: open, close, read-ahead of experts' pages, the pin budget.
class ArenaPagerBridge {
public:
    ArenaPagerBridge() = default;
    ArenaPagerBridge(const ArenaPagerBridge&) = delete;
    ArenaPagerBridge& operator=(const ArenaPagerBridge&) = delete;

    /// Maps `path` read-only; the file must be `expected_bytes` or `expected_bytes + view.max_blob`.  `err` is the
    /// pager's own message.
    bool open(const std::string& path, uint64_t expected_bytes, const LayoutView& view, std::string& err) {
        close();
        view_ = view;
        const auto t0 = std::chrono::steady_clock::now();
        if (!pager_.open(path, expected_bytes, view.max_blob, err)) return false;
        path_ = path;
        open_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
    void close() {
        pager_.close();
        path_.clear();
        open_seconds_ = 0.0;
        view_ = LayoutView{};
    }
    bool is_open() const { return pager_.is_open(); }
    const uint8_t* base() const { return pager_.base(); }
    uint64_t mapped_bytes() const { return pager_.mapped_bytes(); }
    double open_seconds() const { return open_seconds_; }
    /// The path of the mapped arena file (experts.bin; empty when not open): the cache loader's direct reads open it.
    const std::string& arena_file_path() const { return path_; }
    /// Pauses / resumes the background pin (the cold prefill pauses it).
    void set_host_pin_paused(bool paused) { pager_.set_paused(paused); }
    bool host_pin_done() const { return pager_.is_pin_done(); }
    uint64_t host_pin_async_locked_bytes() const { return pager_.async_locked_bytes(); }
    void stop_host_pin() { pager_.stop_async_pin(); }
    /// Phase E1-B: locked bytes (pure atomic read) and Stage 1 cold-side yield.
    uint64_t total_locked_bytes() const noexcept { return pager_.total_locked_bytes(); }
    uint64_t yield_cold_locked_bytes(uint64_t target_bytes) { return pager_.yield_cold_locked_bytes(target_bytes); }

    /// The blob of (layer, expert) inside the view, or nullptr (not open, outside the geometry, outside the file).
    const uint8_t* blob_at(int64_t layer, int64_t expert) const {
        if (!pager_.is_open() || !in_geometry(layer, expert)) return nullptr;
        return pager_.at(view_.blob_offset(view_.ctx, layer, expert), view_.blob_bytes(view_.ctx, layer));
    }

    /// Asks the OS to read these blobs in (a layer's chosen experts).  False when nothing was asked.
    bool prefetch_experts(int64_t layer, const int64_t* experts, int64_t n) const {
        if (!pager_.is_open() || experts == nullptr || n <= 0 || layer < 0 || layer >= view_.n_layers) return false;
        std::unique_lock<std::mutex> lk(scratch_mu_, std::try_to_lock);
        std::vector<HostArenaPager::Range> local;
        std::vector<HostArenaPager::Range>& r = lk.owns_lock() ? scratch_ : local;
        r.clear();
        for (int64_t i = 0; i < n; ++i)
            if (experts[i] >= 0 && experts[i] < view_.n_expert)
                r.emplace_back(view_.blob_offset(view_.ctx, layer, experts[i]), view_.blob_bytes(view_.ctx, layer));
        return flush(r);
    }
    /// One expert (ArenaExpertSource::prefetch).  Returns without effect outside the geometry.
    void prefetch_expert(int64_t layer, int64_t expert) const {
        if (!pager_.is_open() || !in_geometry(layer, expert)) return;
        pager_.prefetch_ranges({{view_.blob_offset(view_.ctx, layer, expert), view_.blob_bytes(view_.ctx, layer)}});
    }
    /// The cache loader's read-ahead: these (layer, expert) pairs' blobs.  False when nothing was asked.
    /// Thread-safe: one shared scratch vector, taken with try_lock; a concurrent caller uses a local one instead.
    bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
        if (!pager_.is_open() || pairs == nullptr || n <= 0) return false;
        std::unique_lock<std::mutex> lk(scratch_mu_, std::try_to_lock);
        std::vector<HostArenaPager::Range> local;
        std::vector<HostArenaPager::Range>& r = lk.owns_lock() ? scratch_ : local;
        r.clear();
        if (r.capacity() < (size_t) n) r.reserve((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t layer = pairs[i].first, expert = pairs[i].second;
            if (!in_geometry(layer, expert)) continue;
            r.emplace_back(view_.blob_offset(view_.ctx, layer, expert), view_.blob_bytes(view_.ctx, layer));
        }
        return flush(r);
    }

    /// Prefetches and locks the ranked non-VRAM experts' pages under `budget_bytes` (never below
    /// `min_os_headroom_bytes` of free RAM).  `locked_out` = bytes locked; `summary_out` = one line for the log.
    bool apply_host_pin_budget(const std::vector<std::pair<int32_t, int32_t>>& ranked_non_vram, uint64_t budget_bytes,
                               uint64_t min_os_headroom_bytes, uint64_t& locked_out, std::string& summary_out,
                               bool async_mode = false) {
        locked_out = 0;
        if (!pager_.is_open()) { summary_out = "the arena is not the own pager"; return false; }
        std::vector<HostArenaPager::Range> ranges;
        ranges.reserve(ranked_non_vram.size());
        for (const auto& p : ranked_non_vram) {
            if (!in_geometry(p.first, p.second)) continue;
            ranges.emplace_back(view_.blob_offset(view_.ctx, p.first, p.second), view_.blob_bytes(view_.ctx, p.first));
        }
        PinStats st;
        // async: a background thread pins in small steps and never trims the working set (the pages already warm stay warm)
        const bool ok = async_mode ? pager_.apply_pin_budget_async(ranges, budget_bytes, min_os_headroom_bytes, st)
                                   : pager_.apply_pin_budget(ranges, budget_bytes, min_os_headroom_bytes, /*trim_ws=*/true, st);
        locked_out = st.locked_bytes;
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "requested %.2f GiB, locked %.2f GiB in %llu ranges, OS available %.2f -> %.2f GiB%s%s (%s)",
                      (double) st.requested_bytes / 1073741824.0, (double) st.locked_bytes / 1073741824.0,
                      (unsigned long long) st.ranges_locked, (double) st.os_avail_before / 1073741824.0,
                      (double) st.os_avail_after / 1073741824.0, st.trimmed_ws ? ", working set trimmed" : "",
                      st.truncated_by_os ? ", stopped by the OS" : "", st.note.c_str());
        summary_out = buf;
        return ok;
    }

private:
    bool in_geometry(int64_t layer, int64_t expert) const {
        return layer >= 0 && expert >= 0 && layer < view_.n_layers && expert < view_.n_expert &&
               view_.blob_offset != nullptr && view_.blob_bytes != nullptr;
    }
    bool flush(std::vector<HostArenaPager::Range>& r) const {
        if (r.empty()) return false;
        pager_.prefetch_ranges(r);
        if (r.capacity() > 4096) std::vector<HostArenaPager::Range>().swap(r);   // do not keep a huge batch's memory
        return true;
    }
    HostArenaPager pager_;
    std::string path_;
    LayoutView view_;
    double open_seconds_ = 0.0;
    mutable std::mutex scratch_mu_;
    mutable std::vector<HostArenaPager::Range> scratch_;
};

// ============================ 5. StagePool (the GGUF read in place) ============================

/// Advises the OS that [ptr, ptr+len) will be read (PrefetchVirtualMemory / madvise); the engine passes
/// strata::platform::advise_willneed through a thunk.
using AdviseFn = void (*)(void* ctx, const void* ptr, size_t len);

/// One role (gate / up / down) of one layer in a mapped GGUF file: expert 0's slice and the bytes per expert.
struct RoleSliceDesc {
    const uint8_t* ptr = nullptr;
    uint64_t bytes = 0;
    int file = 0;   ///< index into StagePool's files
};
/// A mapped file the roles live in (pread on POSIX when `fd`/`io_fd` is set).
struct StageFile {
    const uint8_t* base = nullptr;
    int fd = -1;
    int io_fd = -1;   ///< preferred descriptor for preads (POSIX_FADV_RANDOM), -1: use `fd`
};
/// A buffer a blob is assembled into.
struct StageFill { size_t v; int64_t layer, e; uint8_t* dst; };

/// The owner's side of the pool: all function pointers + `ctx` (no heap allocation on a hot path).
struct StageHooks {
    void* ctx = nullptr;
    /// (layer, expert) is served from the RAM copy (`with_override` false) or from the copy or an exchange buffer
    /// (true), not from the files.  null: never.
    bool (*held)(void* ctx, int64_t layer, int64_t expert, bool with_override) = nullptr;
    /// Unbuffered batch read into the fills' buffers; false: fall back to the mapping.  null: not unbuffered.
    bool (*read_direct)(void* ctx, const StageFill* f, size_t n) = nullptr;
    /// Bytes of (layer, expert) in the page cache, `*total` its size; null: unknown (total 0).
    uint64_t (*cached_bytes)(void* ctx, int64_t layer, int64_t expert, uint64_t* total, bool exact) = nullptr;
    /// The decode gate's thread mark (carried to the fetch threads); null: not used.
    bool (*decode_get)(void* ctx) = nullptr;
    void (*decode_set)(void* ctx, bool on) = nullptr;
    /// warm(): the owner took this expert itself (the I/O threads' read ahead); true: nothing more to do.
    bool (*warm_handled)(void* ctx, int64_t layer, int64_t expert) = nullptr;
    AdviseFn advise = nullptr;
};

struct StageCounters {
    std::atomic<uint64_t> file_blob_bytes{0}, file_read_bytes{0}, file_us{0};
    std::atomic<uint64_t> pf_used{0}, pf_unused{0}, pf_used_bytes{0};   ///< read-ahead blobs a layer then used / never used
    std::atomic<int64_t> warm_hits{0}, warm_count{0}, zc_count{0};
    std::atomic<uint64_t> crit_us{0}, crit_n{0};
    void clear() {
        file_blob_bytes = 0; file_read_bytes = 0; file_us = 0; pf_used = 0; pf_unused = 0; pf_used_bytes = 0;
        warm_hits = 0; warm_count = 0; zc_count = 0; crit_us = 0; crit_n = 0;
    }
};

class StagePool {
public:
    /// A buffer is reused only once kStageAge layer changes have passed since its blob was last asked for.
    static constexpr uint64_t kStageAge = 3;

    StagePool() = default;
    StagePool(const StagePool&) = delete;
    StagePool& operator=(const StagePool&) = delete;

    /// Role mode: 3 x n_layers slices over `files`; `layer_blob_bytes` per layer.  Resets the pool.
    void configure(int64_t n_layers, int64_t n_expert, std::vector<uint64_t> layer_blob_bytes,
                   std::vector<RoleSliceDesc> roles, std::vector<StageFile> files, const StageHooks& hooks) {
        reset();
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        layer_blob_bytes_ = std::move(layer_blob_bytes);
        roles_ = std::move(roles);
        files_ = std::move(files);
        hooks_ = hooks;
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
        if (!roles_.empty()) warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    }
    /// The unbuffered / experts.bin owners have no roles, only a blob size.
    void configure_blobs(int64_t n_layers, int64_t n_expert, std::vector<uint64_t> layer_blob_bytes,
                         const StageHooks& hooks) {
        configure(n_layers, n_expert, std::move(layer_blob_bytes), {}, {}, hooks);
    }
    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        buf_.clear(); key_.clear(); epoch_of_.clear(); used_.clear(); busy_.clear(); pf_.clear(); of_.clear();
        stage_blob_ = 0; seq_ = 0; epoch_ = 0; last_layer_ = -1; grew_ = false;
        roles_.clear(); files_.clear(); layer_blob_bytes_.clear(); zc_keys_.clear();
        warm_stamp_.reset();
        n_layers_ = n_expert_ = 0;
        counters.clear();
    }

    bool role_mode() const { return !roles_.empty(); }
    bool staged() const { return role_mode() || hooks_.read_direct != nullptr; }
    void set_fetch_threads(int n) { fetch_threads_ = n < 1 ? 1 : n; }
    int fetch_threads() const { return fetch_threads_; }
    void set_track_critical(bool on) { track_crit_ = on; }
    const RoleSliceDesc& role(int64_t layer, int r) const { return roles_[(size_t) (3 * layer + r)]; }
    std::mutex& mutex() { return mu_; }
    uint64_t epoch() const { std::lock_guard<std::mutex> lk(mu_); return epoch_; }
    size_t buffers() const { std::lock_guard<std::mutex> lk(mu_); return buf_.size(); }

    StageCounters counters;

    /// The blob's bytes from the mapped role slices into `dst` (a failed direct read falls back to the mapping).
    /// False when not in role mode or outside the geometry.
    bool copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const {
        if (dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
        if (hooks_.read_direct != nullptr) {
            const StageFill f{0, layer, expert, dst};
            if (hooks_.read_direct(hooks_.ctx, &f, 1)) return true;
        }
        if (roles_.empty()) return false;
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const RoleSliceDesc& d = roles_[(size_t) (3 * layer + r)];
            const uint64_t per = d.bytes;
            const uint8_t* src = d.ptr + (size_t) ((uint64_t) expert * per);
#if !defined(_WIN32)
            // read, not copied from the mapping: a slice of megabytes in one request instead of a fault a page
            const StageFile& m = files_[(size_t) d.file];
            const int fd = m.io_fd >= 0 ? m.io_fd : m.fd;
            if (fd >= 0) {
                uint64_t done = 0;
                while (done < per) {
                    const ssize_t n = ::pread(fd, dst + at + done, (size_t) (per - done),
                                              (off_t) ((uint64_t) (src - m.base) + done));
                    if (n <= 0) break;
                    done += (uint64_t) n;
                }
                if (done == per) { at += per; continue; }
            }
#endif
            std::memcpy(dst + at, src, (size_t) per);
            at += per;
        }
        return true;
    }

    /// Finds or reserves the buffer of `key` (mu_ held).  True: already there (or being filled by another thread -
    /// the caller waits); false: the caller must fill buffer `v` when `fill` is set.  `ahead`: a read ahead, not a
    /// layer's own ask.
    bool claim_stage(int64_t key, size_t& v, bool& fill, bool ahead = false) {
        constexpr uint64_t kStageSeq = 256;
        const uint64_t seq = ++seq_;
        auto it = of_.find(key);
        fill = false;
        if (it != of_.end()) {
            v = it->second;
            epoch_of_[v] = epoch_;
            used_[v] = seq;
            if (!ahead && pf_[v]) {   // a layer asked for what was read ahead
                pf_[v] = 0;
                counters.pf_used.fetch_add(1, std::memory_order_relaxed);
                counters.pf_used_bytes.fetch_add(layer_blob_bytes_[(size_t) (key / n_expert_)], std::memory_order_relaxed);
            }
            return true;
        }
        v = buf_.size();
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < buf_.size(); ++i)
            if (!busy_[i] && (epoch_of_[i] + kStageAge <= epoch_ || used_[i] + kStageSeq <= seq) && used_[i] < oldest) {
                oldest = used_[i];
                v = i;
            }
        if (v == buf_.size()) {
            buf_.emplace_back(new (std::nothrow) uint8_t[(size_t) stage_blob_]);
            if (!buf_.back()) { buf_.pop_back(); return false; }
            key_.push_back(-1);
            epoch_of_.push_back(0);
            used_.push_back(0);
            busy_.push_back(0);
            pf_.push_back(0);
            if (buf_.size() == 512 && !grew_) {
                grew_ = true;
                std::fprintf(stderr, "FileExpertSource: %zu blobs assembled from the GGUF are in use at once (%.2f GiB)\n",
                             buf_.size(), (double) buf_.size() * (double) stage_blob_ / 1073741824.0);
            }
        } else {
            of_.erase(key_[v]);
            if (pf_[v]) { pf_[v] = 0; counters.pf_unused.fetch_add(1, std::memory_order_relaxed); }   // never asked for
        }
        key_[v] = key;
        epoch_of_[v] = epoch_;
        used_[v] = seq;
        busy_[v] = 1;
        of_[key] = v;
        fill = true;
        return false;
    }
    /// Marks buffer `v` as read ahead and not yet used by a layer (the I/O threads).
    void mark_prefetched(size_t v) { pf_[v] = 1; }
    uint8_t* buffer(size_t v) { return buf_[v].get(); }

    /// Fills buffer `v` (reserved by claim_stage) outside the lock, then publishes it.
    bool fill_stage(size_t v, int64_t layer, int64_t expert, uint8_t* dst) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = copy_from_files(layer, expert, dst);
        publish_stage(v, layer, ok, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        return ok;
    }
    void publish_stage(size_t v, int64_t layer, bool ok, double us) {
        counters.file_us.fetch_add((uint64_t) us, std::memory_order_relaxed);
        if (ok) {
            counters.file_read_bytes.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
            counters.file_blob_bytes.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            busy_[v] = 0;
            if (!ok) {
                of_.erase(key_[v]);
                key_[v] = -1;
            }
        }
        cv_.notify_all();
    }

    /// The assembled blob of (layer, expert): found, waited for (another thread fills it) or filled here.
    const uint8_t* staged_blob(int64_t layer, int64_t expert) {
        const int64_t key = layer * n_expert_ + expert;
        size_t v = 0;
        bool fill = false;
        uint8_t* dst = nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        auto crit = [&] {
            if (!track_crit_) return;
            counters.crit_us.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                       std::memory_order_relaxed);
            counters.crit_n.fetch_add(1, std::memory_order_relaxed);
        };
        {
            std::unique_lock<std::mutex> lk(mu_);
            const bool have = claim_stage(key, v, fill);
            if (!have && !fill) return nullptr;
            dst = buf_[v].get();
            if (have) {
                cv_.wait(lk, [&] { return !busy_[v] || key_[v] != key; });
                if (key_[v] != key) return nullptr;   // its fill failed
                lk.unlock();
                crit();
                return dst;
            }
        }
        const bool ok = fill_stage(v, layer, expert, dst);
        crit();
        return ok ? dst : nullptr;
    }

    /// Advances the age of the assembled blobs.  True when the layer order wrapped (a new decode window).
    bool begin_layer(int64_t layer) {
        std::lock_guard<std::mutex> lk(mu_);
        if (layer == last_layer_) return false;
        ++epoch_;
        const bool new_window = layer < last_layer_;
        last_layer_ = layer;
        return new_window;
    }

    /// The claim half of a prefetch: the blobs this call must fill.  `zc`: leave the experts the page cache holds
    /// whole in the mapping (their keys in zc_keys()).
    void claim_todo(int64_t layer, const int64_t* experts, int64_t n, std::vector<StageFill>& todo, bool zc,
                    bool native_zero_copy_layout) {
        zc_keys_.clear();
        std::vector<char> zc_ok;
        if (zc && !roles_.empty() && hooks_.read_direct == nullptr && native_zero_copy_layout) {
            zc_ok.assign((size_t) n, 0);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t e = experts[i];
                if (e < 0 || e >= n_expert_) continue;
                if (held(layer, e, true)) continue;
                uint64_t total = 0;
                const uint64_t c = hooks_.cached_bytes ? hooks_.cached_bytes(hooks_.ctx, layer, e, &total, true) : 0;
                zc_ok[(size_t) i] = total > 0 && c >= total ? 1 : 0;   // no residency query: never
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (held(layer, e, true)) continue;
            if (!zc_ok.empty() && zc_ok[(size_t) i] && of_.find(layer * n_expert_ + e) == of_.end()) {
                zc_keys_.push_back(layer * n_expert_ + e);   // read from the mapping by the kernels themselves
                continue;
            }
            size_t v = 0;
            bool fill = false;
            if (!claim_stage(layer * n_expert_ + e, v, fill) && fill) {
                todo.push_back({v, layer, e, buf_[v].get()});
                if (warm_stamp_) {
                    const uint32_t s = warm_stamp_[index].load(std::memory_order_relaxed);
                    if (s != 0 && (uint64_t) s + 3 >= epoch_ + 1) counters.warm_hits.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }
    const std::vector<int64_t>& zc_keys() const { return zc_keys_; }

    /// After claim_todo(zc): the expert's gate, up and down rows in place (`p[3]`) when it was left in the mapping.
    /// `account` (owner): called once for each expert answered, with its blob bytes.
    bool zc_roles(int64_t layer, int64_t expert, const uint8_t** p, uint64_t* blob_bytes_out = nullptr) {
        const int64_t key = layer * n_expert_ + expert;
        if (std::find(zc_keys_.begin(), zc_keys_.end(), key) == zc_keys_.end()) return false;
        for (int r = 0; r < 3; ++r) {
            const RoleSliceDesc& d = roles_[(size_t) (3 * layer + r)];
            p[r] = d.ptr + (size_t) ((uint64_t) expert * d.bytes);
        }
        const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
        counters.file_read_bytes.fetch_add(bytes, std::memory_order_relaxed);
        counters.zc_count.fetch_add(1, std::memory_order_relaxed);
        if (blob_bytes_out != nullptr) *blob_bytes_out = bytes;
        return true;
    }

    /// Unbuffered only: claims and fills the blobs of up to 64 pairs ahead of the `blob` calls that ask for them.
    void prefetch_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) {
        if (hooks_.read_direct == nullptr || pairs == nullptr || n <= 0) return;
        std::vector<StageFill> todo;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int64_t i = 0; i < std::min<int64_t>(n, 64); ++i) {
                const int64_t l = pairs[i].first, e = pairs[i].second;
                if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
                size_t v = 0;
                bool fill = false;
                if (!claim_stage(l * n_expert_ + e, v, fill) && fill) todo.push_back({v, l, e, buf_[v].get()});
            }
        }
        fill_many(todo);
    }

    /// The claimed buffers' blobs: one overlapped batch when unbuffered, else the fetch threads' mapped copies.
    void fill_many(const std::vector<StageFill>& todo) {
        if (todo.empty()) return;
        if (hooks_.read_direct != nullptr) {
            // overlapped batches - every role window of 16 blobs in flight at once; a big batch on up to 4 threads
            std::atomic<size_t> next{0};
            auto work = [&] {
                for (size_t at; (at = next.fetch_add(16)) < todo.size();) {
                    const size_t k = std::min<size_t>(16, todo.size() - at);
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool ok = hooks_.read_direct(hooks_.ctx, todo.data() + at, k);
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    for (size_t i = at; i < at + k; ++i) {
                        const StageFill& f = todo[i];
                        // a failed batch: each blob again on its own (copy_from_files falls back to the mapping)
                        if (ok) publish_stage(f.v, f.layer, true, us / (double) k);
                        else (void) fill_stage(f.v, f.layer, f.e, f.dst);
                    }
                }
            };
            const size_t nt = std::min<size_t>(4, (todo.size() + 15) / 16);
            std::vector<std::thread> th;
            for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
            work();
            for (auto& t : th) t.join();
            return;
        }
        // the page faults of a mapped read are one outstanding request each: several threads keep the SSD's queue full
        std::atomic<size_t> next{0};
        const bool dec = hooks_.decode_get ? hooks_.decode_get(hooks_.ctx) : false;   // the decode gate counts these reads
        auto work = [&] {
            if (hooks_.decode_set) hooks_.decode_set(hooks_.ctx, dec);
            for (size_t i; (i = next.fetch_add(1)) < todo.size();)
                (void) fill_stage(todo[i].v, todo[i].layer, todo[i].e, todo[i].dst);
        };
        const size_t nt = std::min<size_t>(todo.size(), (size_t) fetch_threads_);
        std::vector<std::thread> th;
        for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
        work();
        for (auto& t : th) t.join();
    }

    /// Asks the OS for the predicted experts' pages and stamps them, so a later read of one counts as warmed.
    /// The caller has checked its own preconditions (role mode or the I/O path; layer in range).
    void warm(int64_t layer, const int64_t* experts, int64_t n) {
        if (n <= 0 || layer < 0 || layer >= n_layers_) return;
        uint32_t stamp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stamp = (uint32_t) epoch_ + 1;
        }
        for (int64_t j = 0; j < n; ++j) {
            const int64_t e = experts[j];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (held(layer, e, false)) continue;   // in the RAM copy
            if (warm_stamp_) warm_stamp_[index].store(stamp, std::memory_order_relaxed);
            counters.warm_count.fetch_add(1, std::memory_order_relaxed);
            if (hooks_.warm_handled != nullptr && hooks_.warm_handled(hooks_.ctx, layer, e)) continue;
            if (roles_.empty() || hooks_.advise == nullptr) continue;
            for (int r = 0; r < 3; ++r) {
                const RoleSliceDesc& d = roles_[(size_t) (3 * layer + r)];
                hooks_.advise(hooks_.ctx, d.ptr + (size_t) ((uint64_t) e * d.bytes), (size_t) d.bytes);
            }
        }
    }

private:
    bool held(int64_t layer, int64_t expert, bool with_override) const {
        return hooks_.held != nullptr && hooks_.held(hooks_.ctx, layer, expert, with_override);
    }
    int64_t n_layers_ = 0, n_expert_ = 0;
    std::vector<uint64_t> layer_blob_bytes_;
    std::vector<RoleSliceDesc> roles_;
    std::vector<StageFile> files_;
    StageHooks hooks_;
    int fetch_threads_ = 8;
    bool track_crit_ = false;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::unique_ptr<uint8_t[]>> buf_;
    std::vector<int64_t> key_;
    std::vector<uint64_t> epoch_of_, used_;
    std::vector<char> busy_, pf_;
    std::unordered_map<int64_t, size_t> of_;
    std::unique_ptr<std::atomic<uint32_t>[]> warm_stamp_;
    std::vector<int64_t> zc_keys_;
    uint64_t stage_blob_ = 0, seq_ = 0, epoch_ = 0;
    int64_t last_layer_ = -1;
    bool grew_ = false;
};

// ============================ 6. ComplementExchangeCore ============================

/// The host-memory side of the RAM copy: all function pointers + `ctx` (the engine passes strata::gpu through
/// thunks; a test passes malloc).  Any pointer may be null (then: no page-locked allocation / no device address).
struct HostMemOps {
    void* ctx = nullptr;
    bool (*alloc_host)(void* ctx, void** p, size_t bytes) = nullptr;           ///< page-locked, false when refused
    void (*free_host)(void* ctx, void* p) = nullptr;                           ///< frees an alloc_host block
    bool (*device_pointer)(void* ctx, void** dev, void* host) = nullptr;       ///< host USM: the device's address
    void (*stall_hook)(void* ctx) = nullptr;                                   ///< before an abort on corrupt residency
};

/// ARCHI_EXCHANGE_ROTATE's ownership table (the engine's ExchangeStorage) behind function pointers.
struct RotationOps {
    void* ctx = nullptr;
    bool (*active)(void* ctx) = nullptr;
    uint8_t* (*spare_host)(void* ctx, size_t q, size_t blob_bytes /*0: any block size*/) = nullptr;
    const uint8_t* (*resident_host)(void* ctx, size_t index) = nullptr;
    bool (*commit)(void* ctx, size_t in, size_t out, size_t q, const uint8_t* src, size_t bytes) = nullptr;
    /// Layers of several block sizes: the bytes the exchange buffers need for `n` buffers, `bounce` of them staged only.
    uint64_t (*bytes_needed)(void* ctx, const std::vector<uint64_t>& layer_blob_bytes, size_t n, size_t bounce) = nullptr;
    /// Takes over the ownership table; false (and `reason`) when it cannot.  `xdevice`: the buffers' device address.
    bool (*initialize)(void* ctx, const std::vector<uint64_t>& offsets, const std::vector<uint64_t>& sizes,
                       uint8_t* host, const uint8_t* device, uint64_t bytes, uint8_t* xhost, const uint8_t* xdevice,
                       uint64_t xtotal, size_t n, size_t bounce, std::string& reason) = nullptr;
    size_t (*block_sizes)(void* ctx) = nullptr;
    void (*clear)(void* ctx) = nullptr;
    bool is_active() const { return active != nullptr && active(ctx); }
};

/// The copy of the experts no GPU tier holds, and the exchange buffers the adaptive tier swaps through: the part of
/// FileExpertSource that moves bytes around once the copy exists.  Single writer (the caller's thread between
/// windows, or the adaptive job thread for commit_copies); resident_blob() is const and safe from any thread.
class ComplementExchangeCore {
public:
    struct Exchange { size_t in, out; int64_t q; uint64_t bytes; };
    /// The copy in page-locked parts when one host allocation of it was refused: [start, end) of the offsets.
    struct Chunk { uint64_t start, end; uint8_t* host; const uint8_t* device; };
    /// The owner's file read for replace_resident (it counts its own bytes and time).
    using ReadFn = bool (*)(void* ctx, int64_t layer, int64_t expert, uint8_t* dst);

    ComplementExchangeCore() = default;
    ComplementExchangeCore(const ComplementExchangeCore&) = delete;
    ComplementExchangeCore& operator=(const ComplementExchangeCore&) = delete;

    void set_ops(const HostMemOps& m, const RotationOps& r) { mem_ = m; rot_ = r; }

    // ---- geometry and the copy (set by the owner once the copy is built)
    void set_geometry(int64_t n_layers, int64_t n_expert, std::vector<uint64_t> layer_blob_bytes) {
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        layer_blob_bytes_ = std::move(layer_blob_bytes);
        blobs_ = n_layers * n_expert;
    }
    void set_copy(std::vector<uint64_t> offsets, uint8_t* host, const uint8_t* device, uint64_t bytes,
                  std::vector<Chunk> chunks, bool pinned, bool partial, uint64_t pin_limit) {
        offsets_ = std::move(offsets);
        host_ = host;
        device_ = device;
        bytes_ = bytes;
        chunks_ = std::move(chunks);
        pinned_ = pinned;
        partial_ = partial;
        pin_limit_ = pin_limit;
    }
    void set_ready(bool ready) { ready_ = ready; }
    bool ready() const { return ready_; }
    const std::vector<uint64_t>& offsets() const { return offsets_; }
    std::vector<uint64_t>& offsets() { return offsets_; }
    uint64_t bytes() const { return bytes_; }
    const uint8_t* host() const { return host_; }
    const uint8_t* device() const { return device_; }
    bool pinned() const { return pinned_; }
    bool partial() const { return partial_; }
    uint64_t pin_limit() const { return pin_limit_; }
    const std::vector<Chunk>& chunks() const { return chunks_; }

    /// Releases the exchange buffers and every exchange / override table (the copy itself is the owner's to free).
    void clear_exchanges() {
        if (xstage_ != nullptr) free_xstage();
        override_.clear();
        staged_.clear();
        if (rot_.clear != nullptr) rot_.clear(rot_.ctx);
        exchanges_ = 0;
        ram_adapts_ = 0;
    }
    void clear_copy() {
        offsets_.clear(); chunks_.clear();
        host_ = nullptr; device_ = nullptr; bytes_ = 0;
        pinned_ = partial_ = ready_ = false;
        pin_limit_ = 0;
    }

    // ---- lookups
    static const Chunk* chunk_of(const std::vector<Chunk>& chunks, uint64_t offset) {
        auto it = std::upper_bound(chunks.begin(), chunks.end(), offset,
                                   [](uint64_t o, const Chunk& c) { return o < c.start; });
        return &*(it - 1);
    }
    uint8_t* at(uint64_t offset) const {
        if (chunks_.empty()) return host_ + (size_t) offset;
        const Chunk* c = chunk_of(chunks_, offset);
        return c->host + (size_t) (offset - c->start);
    }
    int64_t resident_count() const {
        return (int64_t) std::count_if(offsets_.begin(), offsets_.end(), [](uint64_t off) { return off != kNoCacheComplement; });
    }
    /// The RAM copy's blob of residency index `index` (through the rotation's table when it is on), or null.
    const uint8_t* resident_blob(size_t index) const {
        if (rot_.is_active()) return rot_.resident_host(rot_.ctx, index);
        if (!chunks_.empty())
            return index < offsets_.size() && offsets_[index] != kNoCacheComplement ? at(offsets_[index]) : nullptr;
        return cache_complement_blob_or_fallback(index, offsets_, host_, nullptr);
    }
    const uint8_t* resident_blob(int64_t layer, int64_t expert) const {
        if (!ready_ || host_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
            return nullptr;
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        if (index >= offsets_.size()) return nullptr;
        return resident_blob(index);
    }
    bool has_resident(int64_t layer, int64_t expert) const {
        if (!ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
        return resident_blob((size_t) layer * (size_t) n_expert_ + (size_t) expert) != nullptr;
    }
    /// An evicted expert read from its exchange buffer (staged exchanges), or null.
    const uint8_t* override_blob(size_t index) const {
        return override_.empty() || index >= override_.size() ? nullptr : override_[index];
    }
    bool has_override() const { return !override_.empty(); }
    const uint8_t* held_blob(size_t index) const {
        const uint8_t* b = ready_ ? resident_blob(index) : nullptr;
        return b != nullptr ? b : override_blob(index);
    }

    // ---- the exchange buffers
    int64_t exchange_capacity() const { return xstage_cap_; }
    bool exchange_pinned() const { return xstage_pinned_; }
    uint8_t* exchange_base() const { return xstage_; }
    uint64_t exchange_blob() const { return xstage_blob_; }
    size_t staged_count() const { return staged_.size(); }
    int64_t exchanges() const { return exchanges_; }
    int64_t ram_adapts() const { return ram_adapts_; }

    /// Host room for `n` evicted blobs (page-locked when possible).  Idempotent for the same or a smaller `n`.
    /// `rotate_requested`: ARCHI_EXCHANGE_ROTATE=1 (the owner reads the environment).
    bool reserve_exchanges(int64_t n, std::string& err, int64_t bounce, bool rotate_requested) {
        err.clear();
        if (n <= xstage_cap_) return true;
        if (!staged_.empty()) { err = "FileExpertSource: exchange buffers are in use"; return false; }
        if (rot_.is_active()) {   // the first allocation may now hold live resident experts
            err = "FileExpertSource: reserve the most exchange buffers before the rotation is on";
            return false;
        }
        uint64_t blob = 0;
        for (const uint64_t b : layer_blob_bytes_) blob = std::max(blob, b);
        if (blob == 0 || n <= 0) { err = "FileExpertSource: no expert geometry for the exchange buffers"; return false; }
        if (xstage_ != nullptr) free_xstage();
        if ((uint64_t) n > std::numeric_limits<size_t>::max() / blob) {
            err = "FileExpertSource: the exchange buffers' size overflows";
            return false;
        }
        const bool requested = rotate_requested && rot_.bytes_needed != nullptr;
        // layers of several block sizes (a GGUF's mixed i-quants): spares of every size
        bounce = std::max<int64_t>(0, std::min(bounce, n));
        const uint64_t rotate_total =
            requested ? rot_.bytes_needed(rot_.ctx, layer_blob_bytes_, (size_t) n, (size_t) bounce) : 0;
        const bool eligible = requested && rotate_total != 0 && rotate_total <= std::numeric_limits<size_t>::max() &&
                              pinned_ && !partial_ && host_ != nullptr && device_ != nullptr && bytes_ > 0 &&
                              chunks_.empty();
        const size_t total = eligible ? (size_t) rotate_total : (size_t) n * (size_t) blob;
        void* p = nullptr;
        if (mem_.alloc_host != nullptr && mem_.alloc_host(mem_.ctx, &p, total) && p != nullptr) {
            xstage_pinned_ = true;
        } else {
            p = std::malloc(total);
            xstage_pinned_ = false;
            if (p == nullptr) { err = "FileExpertSource: cannot allocate the exchange buffers"; return false; }
        }
        xstage_ = (uint8_t*) p;
        xstage_cap_ = n;
        xstage_blob_ = blob;
        if (requested) {
            std::string reason = "it needs a fully page-locked RAM copy in one part";
            void* device = nullptr;   // host USM: the device reads it at the same address
            if (eligible && xstage_pinned_ && mem_.device_pointer != nullptr &&
                mem_.device_pointer(mem_.ctx, &device, p) && device != nullptr && rot_.initialize != nullptr) {
                try {
                    std::vector<uint64_t> sizes(offsets_.size(), 0);
                    for (size_t i = 0; i < sizes.size(); ++i) {
                        const size_t layer = n_expert_ > 0 ? i / (size_t) n_expert_ : 0;
                        sizes[i] = layer < layer_blob_bytes_.size() ? layer_blob_bytes_[layer] : 0;
                    }
                    if (rot_.initialize(rot_.ctx, offsets_, sizes, host_, device_, bytes_, xstage_,
                                        (const uint8_t*) device, (uint64_t) total, (size_t) n, (size_t) bounce, reason))
                        std::fprintf(stderr, "FileExpertSource: exchange buffer rotation on: %lld buffers in %zu block "
                                             "sizes (largest %llu bytes, %.2f GiB page-locked); no host copy at a commit\n",
                                     (long long) n, rot_.block_sizes ? rot_.block_sizes(rot_.ctx) : (size_t) 0,
                                     (unsigned long long) blob, (double) total / 1073741824.0);
                } catch (const std::bad_alloc&) { reason = "its tables could not be allocated"; }
            } else if (eligible) {
                reason = "the exchange buffers could not be page-locked";
            }
            if (!rot_.is_active())
                std::fprintf(stderr, "FileExpertSource: exchange buffer rotation is off (%s): the copying exchanges\n",
                             reason.c_str());
        }
        return true;
    }

    /// Buffer `q`.  `layer` >= 0: the buffer an exchange of that layer's experts stages into (rotation with several
    /// block sizes keeps one per size); without it, one that holds any layer's block.
    uint8_t* exchange_buffer(int64_t q, int64_t layer = -1) const {
        if (xstage_ == nullptr || q < 0 || q >= xstage_cap_) return nullptr;
        if (rot_.is_active())
            return layer >= 0 && layer < n_layers_
                       ? rot_.spare_host(rot_.ctx, (size_t) q, (size_t) layer_blob_bytes_[(size_t) layer])
                       : rot_.spare_host(rot_.ctx, (size_t) q, 0);
        return xstage_ + (size_t) q * (size_t) xstage_blob_;
    }

    /// Requires has_resident(layer, in), !has_resident(layer, out) and exchange_buffer(q) holding out's blob.
    bool stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q) {
        if (out < 0 || out >= n_expert_ || !has_resident(layer, in) || has_resident(layer, out) ||
            exchange_buffer(q, layer) == nullptr)
            return false;
        const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
        const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
        if (override_.empty()) override_.assign((size_t) blobs_, nullptr);
        if (override_[i_out] != nullptr) return false;
        for (const Exchange& x : staged_)
            if (x.in == i_in || x.q == q) return false;
        override_[i_out] = exchange_buffer(q, layer);
        staged_.push_back({i_in, i_out, q, layer_blob_bytes_[(size_t) layer]});
        return true;
    }

    /// After the GPU copies of every staged swap have landed.  Returns how many exchanges were applied.
    int64_t commit_exchanges() {
        int64_t n = 0;
        for (const Exchange& x : staged_) {
            const uint8_t* src = override_[x.out];
            if (rot_.is_active()) {
                rotate_commit_or_abort(x, src);
                ++n;
                override_[x.out] = nullptr;
                continue;
            }
            const uint64_t at = offsets_[x.in];
            if (copy_fits(src, at, x.bytes)) {
                std::memcpy(this->at(at), src, (size_t) x.bytes);
                if (exchange_cache_complement(offsets_, x.in, x.out)) ++n;
            }
            override_[x.out] = nullptr;
        }
        staged_.clear();
        exchanges_ += n;
        return n;
    }
    /// commit_exchanges in two halves for the asynchronous adaptive tier: the copies (the job thread) ...
    void commit_copies() {
        if (rot_.is_active()) return;   // rotation: ownership moves in commit_flip, nothing to copy
        for (const Exchange& x : staged_) {
            const uint8_t* src = override_.empty() ? nullptr : override_[x.out];
            const uint64_t at = offsets_[x.in];
            if (copy_fits(src, at, x.bytes)) std::memcpy(this->at(at), src, (size_t) x.bytes);
        }
    }
    /// ... then the flip (the caller's thread, between windows).  Returns how many were applied.
    int64_t commit_flip() {
        int64_t n = 0;
        for (const Exchange& x : staged_) {
            const uint8_t* src = override_[x.out];
            if (rot_.is_active()) {   // the same ownership transfer as commit_exchanges
                rotate_commit_or_abort(x, src);
                ++n;
                override_[x.out] = nullptr;
                continue;
            }
            const uint64_t at = offsets_[x.in];
            // the same test as commit_copies: an exchange whose bytes were copied is the one that flips
            if (copy_fits(src, at, x.bytes) && exchange_cache_complement(offsets_, x.in, x.out)) ++n;
            override_[x.out] = nullptr;
        }
        staged_.clear();
        exchanges_ += n;
        return n;
    }

    /// ARCHI_RAM_ADAPT: the copy gives `out`'s place to `in`, read from the file (`read`).  Both are experts of
    /// `layer`; `out` is held by the copy and `in` is not; no exchange is staged; nothing may be reading `out`.
    /// A failed read leaves the copy as it was.  Not with the rotation (false, nothing changes).
    bool replace_resident(int64_t layer, int64_t in, int64_t out, ReadFn read, void* read_ctx) {
        if (!ready_ || host_ == nullptr || rot_.is_active() || !staged_.empty() || layer < 0 || layer >= n_layers_ ||
            in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out || read == nullptr)
            return false;
        const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
        const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
        if (i_in >= offsets_.size() || i_out >= offsets_.size()) return false;
        if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
        const uint64_t at = offsets_[i_out], bytes = layer_blob_bytes_[(size_t) layer];
        if (at == kNoCacheComplement || offsets_[i_in] != kNoCacheComplement || at > bytes_ || bytes > bytes_ - at)
            return false;
        // read beside the copy first: a failed read leaves `out` where it was
        if (ram_adapt_buf_.size() < (size_t) bytes) ram_adapt_buf_.resize((size_t) bytes);
        if (!read(read_ctx, layer, in, ram_adapt_buf_.data())) return false;
        std::memcpy(host_ + (size_t) at, ram_adapt_buf_.data(), (size_t) bytes);
        if (!exchange_cache_complement(offsets_, i_out, i_in)) return false;
        ++ram_adapts_;
        return true;
    }

private:
    bool copy_fits(const uint8_t* src, uint64_t at, uint64_t bytes) const {
        return src != nullptr && at != kNoCacheComplement && at <= bytes_ && bytes <= bytes_ - at && host_ != nullptr;
    }
    void rotate_commit_or_abort(const Exchange& x, const uint8_t* src) {
        if (!rot_.commit(rot_.ctx, x.in, x.out, (size_t) x.q, src, (size_t) x.bytes)) {
            // admitting the GPU swap after a failed RAM ownership update would lose an expert
            std::fprintf(stderr, "FileExpertSource: invalid exchange rotation commit; refusing corrupt residency\n");
            if (mem_.stall_hook != nullptr) mem_.stall_hook(mem_.ctx);
            std::abort();
        }
    }
    void free_xstage() {
        if (xstage_pinned_ && mem_.free_host != nullptr) mem_.free_host(mem_.ctx, xstage_);
        else std::free(xstage_);
        xstage_ = nullptr;
        xstage_cap_ = 0;
        xstage_blob_ = 0;
        xstage_pinned_ = false;
    }

    HostMemOps mem_;
    RotationOps rot_;
    int64_t n_layers_ = 0, n_expert_ = 0, blobs_ = 0;
    std::vector<uint64_t> layer_blob_bytes_;
    std::vector<uint64_t> offsets_;
    uint8_t* host_ = nullptr;
    const uint8_t* device_ = nullptr;
    uint64_t bytes_ = 0;
    std::vector<Chunk> chunks_;
    bool pinned_ = false, partial_ = false, ready_ = false;
    uint64_t pin_limit_ = 0;
    std::vector<const uint8_t*> override_;   ///< staged exchanges: an evicted expert read from its exchange buffer
    std::vector<Exchange> staged_;
    uint8_t* xstage_ = nullptr;
    bool xstage_pinned_ = false;
    int64_t xstage_cap_ = 0;
    uint64_t xstage_blob_ = 0;
    int64_t exchanges_ = 0, ram_adapts_ = 0;
    std::vector<uint8_t> ram_adapt_buf_;
};

}  // namespace archi_own::expert_source_b70
