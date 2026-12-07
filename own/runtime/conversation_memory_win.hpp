// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/conversation_memory_win.hpp - ArcHitecture M7-1 (B4): the host-RAM guard of the conversation cache and
// of session save / restore.  Header only, C++20.  Self-contained: it knows nothing of the engine's types, and
// src/core/conversation_memory.cpp maps it onto strata::core's public API.
//
//   * Windows 11 live host sample (GlobalMemoryStatusEx): available = min(ullAvailPhys, ullAvailPageFile).  The
//     commit clamp matters because a pinned / VRAM-evicting workload can exhaust the commit limit while physical
//     memory still looks free; the operator's cap (--memory-limit-mib / STRATA_MEMORY_LIMIT_MIB) is measured against
//     ullTotalPhys - ullAvailPhys and is applied strictly (a tie goes to the cap).
//   * The pure combination step is platform independent (combine_windows) so it is tested everywhere.
//   * The Linux sources (/proc/meminfo, cgroup v1/v2 limits, the reclaimable-cache credit) stay available through
//     sample_from_files, which the fixture tests drive on every platform.
//   * admit(): the conversation cache's admission rule, overflow-safe and fail-closed on unknown telemetry.
#pragma once

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace archi_own::conv_mem {

namespace fs = std::filesystem;

enum class Source { meminfo, cgroup, flag };

inline const char* source_name(Source source) {
    switch (source) {
    case Source::flag: return "flag";
    case Source::cgroup: return "cgroup";
    default: return "meminfo";
    }
}

/// One sample.  `available` is the smallest term; `source` / `limit` / `current` describe that term.
struct Reading {
    uint64_t available = 0;
    Source source = Source::meminfo;
    uint64_t limit = 0;
    uint64_t current = 0;       ///< memory.current (meminfo / Windows: total - available), before the credit
    uint64_t credit = 0;        ///< clean inactive file cache counted as reclaimable (0 for meminfo / Windows)
    uint64_t mem_available = 0; ///< MemAvailable / ullAvailPhys by itself
};

struct ProbePaths {
    std::string meminfo = "/proc/meminfo";
    std::string self_cgroup = "/proc/self/cgroup";
    std::string cgroup_root = "/sys/fs/cgroup";
};

// ---- the operator's cap ---------------------------------------------------------------------------------------------

/// STRATA_MEMORY_LIMIT_MIB: a nonnegative integer that fits in bytes.  Empty / null = 0 (no cap).  False with `err`
/// on anything else (the caller refuses to start rather than guard against the wrong number).
inline bool parse_limit_mib(const char* text, int64_t& mib, std::string& err) {
    if (text == nullptr || text[0] == '\0') { mib = 0; return true; }
    const size_t len = std::strlen(text);
    int64_t v = 0;
    const auto parsed = std::from_chars(text, text + len, v);
    if (parsed.ec != std::errc{} || parsed.ptr != text + len || v < 0 || v > INT64_MAX / (1024LL * 1024)) {
        err = std::string("STRATA_MEMORY_LIMIT_MIB needs a nonnegative integer within range (got \"") + text + "\")";
        return false;
    }
    mib = v;
    return true;
}

inline std::atomic<uint64_t>& limit_bytes_cell() {
    static std::atomic<uint64_t> cell{0};
    return cell;
}
inline void set_limit_bytes(uint64_t bytes) { limit_bytes_cell().store(bytes, std::memory_order_relaxed); }
inline uint64_t limit_bytes() { return limit_bytes_cell().load(std::memory_order_relaxed); }

// ---- admission ------------------------------------------------------------------------------------------------------

/// A conversation / session allocation of `allocation` bytes is admitted when `floor` bytes stay free afterwards.
/// Unknown telemetry (nullopt) is never admitted, not even with a zero floor; no sum here can overflow.
inline bool admit(std::optional<uint64_t> available, uint64_t allocation, uint64_t floor) {
    return available && *available >= floor && allocation <= *available - floor;
}

// ---- Windows --------------------------------------------------------------------------------------------------------

/// The four numbers GlobalMemoryStatusEx reports, in bytes.
struct WinStatus {
    uint64_t avail_phys = 0, total_phys = 0, avail_commit = 0, total_commit = 0;
};

/// available = min(avail_phys, avail_commit, operator cap room).  The cap's room is explicit_limit minus the physical
/// memory in use; a tie goes to the operator's number.  Where the commit clamp is the smallest term it names itself
/// (source meminfo, limit = the commit limit, current = the commit charge).
inline std::optional<Reading> combine_windows(const WinStatus& w, uint64_t explicit_limit) {
    if (w.total_phys < w.avail_phys) return {};   // not a sample we can trust
    Reading r;
    r.mem_available = w.avail_phys;
    r.available = w.avail_phys;
    r.source = Source::meminfo;
    r.limit = w.total_phys;
    r.current = w.total_phys - w.avail_phys;
    if (explicit_limit != 0) {
        const uint64_t room = explicit_limit > r.current ? explicit_limit - r.current : 0;
        if (room <= r.available) {
            r.available = room;
            r.source = Source::flag;
            r.limit = explicit_limit;
        }
    }
    if (w.avail_commit < r.available) {   // strictly smaller: the commit limit is what runs out first
        r.available = w.avail_commit;
        r.source = Source::meminfo;
        r.limit = w.total_commit;
        r.current = w.total_commit >= w.avail_commit ? w.total_commit - w.avail_commit : 0;
    }
    return r;
}

#ifdef _WIN32
/// The live Windows sample; nullopt when GlobalMemoryStatusEx fails.
inline std::optional<Reading> sample_windows(uint64_t explicit_limit) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return {};
    WinStatus w;
    w.avail_phys = (uint64_t) ms.ullAvailPhys;
    w.total_phys = (uint64_t) ms.ullTotalPhys;
    w.avail_commit = (uint64_t) ms.ullAvailPageFile;
    w.total_commit = (uint64_t) ms.ullTotalPageFile;
    return combine_windows(w, explicit_limit);
}
#endif

// ---- Linux files (also the fixtures' view on every platform) ---------------------------------------------------------

namespace detail {

// "<key> <n> kB", exactly once, nothing else on the line; the value in bytes.  Anything else is unknown.
inline std::optional<uint64_t> meminfo_kb_bytes(std::istream& meminfo, const char* wanted) {
    std::optional<uint64_t> result;
    std::string line;
    while (std::getline(meminfo, line)) {
        std::istringstream fields(line);
        std::string key, value, unit, extra;
        if (!(fields >> key) || key != wanted) continue;
        if (result || !(fields >> value >> unit) || unit != "kB" || (fields >> extra)) return {};
        uint64_t kb = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), kb);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
            kb > std::numeric_limits<uint64_t>::max() / 1024) return {};
        result = kb * 1024;
    }
    if (meminfo.bad() || (meminfo.fail() && !meminfo.eof())) return {};
    return result;
}

// One cgroup control file: absent (no such file), a number, "max", or unusable (unreadable, empty, not a number).
struct Value {
    enum Kind { absent, bad, max, number } kind = absent;
    uint64_t n = 0;
};

inline Value read_value(const fs::path& path) {
    std::error_code ec;
    const bool there = fs::exists(path, ec);
    if (ec) return {Value::bad, 0};
    if (!there) return {};
    std::ifstream file(path);
    if (!file) return {Value::bad, 0};
    char buf[64];
    file.read(buf, sizeof buf);
    if (file.bad()) return {Value::bad, 0};
    size_t len = (size_t) file.gcount();
    if (len == sizeof buf) return {Value::bad, 0};
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' || buf[len - 1] == ' ' || buf[len - 1] == '\t')) --len;
    if (len == 0) return {Value::bad, 0};
    if (len == 3 && std::string(buf, 3) == "max") return {Value::max, 0};
    Value v{Value::number, 0};
    const auto parsed = std::from_chars(buf, buf + len, v.n);
    if (parsed.ec != std::errc{} || parsed.ptr != buf + len) return {Value::bad, 0};
    return v;
}

// The one reclaimable kind that is credited: clean inactive file cache of the same group (v2 inactive_file, v1
// total_inactive_file), less its dirty and writeback pages when listed, never more than the group's charged usage.
// active_file (it holds mlocked pages) and shmem (pinned complements, the KV pool) are not credited.  A memory.stat
// that is missing or unparsable gives no credit - not an unknown sample.
inline uint64_t reclaimable_cache(const fs::path& dir, uint64_t current, bool v1) {
    std::ifstream stat(dir / "memory.stat");
    if (!stat) return 0;
    const char* inactive_key = v1 ? "total_inactive_file" : "inactive_file";
    const char* dirty_key = v1 ? "total_dirty" : "file_dirty";
    const char* writeback_key = v1 ? "total_writeback" : "file_writeback";
    std::optional<uint64_t> inactive;
    uint64_t dirty = 0, writeback = 0;
    std::string line;
    while (std::getline(stat, line)) {
        std::istringstream fields(line);
        std::string key, value, extra;
        if (!(fields >> key >> value) || (fields >> extra)) continue;
        uint64_t* target = key == dirty_key ? &dirty : key == writeback_key ? &writeback : nullptr;
        uint64_t n = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), n);
        const bool ok = parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size();
        if (key == inactive_key) { if (!ok || inactive) return 0; inactive = n; }
        else if (target != nullptr) { if (!ok) return 0; *target = n; }
    }
    if (!inactive) return 0;
    uint64_t credit = std::min(*inactive, current);
    credit = dirty >= credit ? 0 : credit - dirty;
    credit = writeback >= credit ? 0 : credit - writeback;
    return credit;
}

// Every finite limit with the usage charged against it (and that group's cache credit), and the usage and credit of
// the topmost visible group (the root of this namespace - what a container's own limit is measured over).
struct CgroupScan {
    struct Limit { uint64_t limit, current, credit; };
    std::vector<Limit> limits;
    std::optional<uint64_t> root_current;
    uint64_t root_credit = 0;
    bool any_files = false;
};

// `dirs` runs from the top visible group down to the process's own.  False when a file that is there cannot be used.
inline bool scan_levels(const std::vector<fs::path>& dirs, const char* const* limit_names, size_t n_limits,
                        const char* current_name, bool v1, CgroupScan& out) {
    for (size_t i = 0; i < dirs.size(); ++i) {
        const Value current = read_value(dirs[i] / current_name);
        std::vector<Value> limits;
        for (size_t k = 0; k < n_limits; ++k) limits.push_back(read_value(dirs[i] / limit_names[k]));
        bool unusable = current.kind == Value::bad || current.kind == Value::max;
        bool finite_limit = false;
        for (const Value& v : limits) {
            unusable = unusable || v.kind == Value::bad;
            finite_limit = finite_limit || v.kind == Value::number;
        }
        if (unusable) return false;
        if (current.kind == Value::absent) {
            if (finite_limit) return false;   // a limit with no usage beside it: the room cannot be told
            continue;                          // no memory controller at this level (e.g. the host's root group)
        }
        out.any_files = true;
        const uint64_t credit = reclaimable_cache(dirs[i], current.n, v1);
        if (i == 0) { out.root_current = current.n; out.root_credit = credit; }
        for (const Value& v : limits) {
            if (v.kind != Value::number) continue;
            if (v1 && v.n >= (1ull << 62)) continue;   // v1's "unlimited" is a number near 2^63
            out.limits.push_back({v.n, current.n, credit});
        }
    }
    return true;
}

// "/a/b/c" -> root, root/a, root/a/b, root/a/b/c, cut at the first one that is not a directory here: a container
// without its own cgroup namespace sees its group's host path in /proc/self/cgroup, but only its own subtree under
// the mount, so the deepest one that exists (at worst the mount itself) is the nearest group we can read.
inline bool group_dirs(const fs::path& root, const std::string& group, std::vector<fs::path>& dirs) {
    dirs.clear();
    std::vector<std::string> names;
    std::istringstream parts(group);
    for (std::string part; std::getline(parts, part, '/');) {
        if (part.empty()) continue;
        if (part == "." || part == "..") return false;   // never walk out of the mount, nor trust a path that tries
        names.push_back(part);
    }
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return true;   // nothing mounted: no cgroup terms
    dirs.push_back(root);
    fs::path at = root;
    for (const std::string& part : names) {
        at /= part;
        if (!fs::is_directory(at, ec)) break;
        dirs.push_back(at);
    }
    return true;
}

inline bool scan_cgroups(const ProbePaths& paths, CgroupScan& out) {
    std::optional<std::string> v2_group, v1_group;
    std::ifstream groups(paths.self_cgroup);
    if (!groups) {
        v2_group = "/";   // no /proc/self/cgroup: the mount's own top group is still readable
    } else {
        std::string line;
        while (std::getline(groups, line)) {
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            const std::string controllers = line.substr(c1 + 1, c2 - c1 - 1), group = line.substr(c2 + 1);
            if (line.compare(0, c1, "0") == 0 && controllers.empty()) { v2_group = group; continue; }
            std::istringstream names(controllers);
            for (std::string name; std::getline(names, name, ',');)
                if (name == "memory") v1_group = group;
        }
    }
    std::vector<fs::path> dirs;
    if (v2_group) {
        if (!group_dirs(paths.cgroup_root, *v2_group, dirs)) return false;
        static const char* const names[] = {"memory.max", "memory.high"};
        if (!scan_levels(dirs, names, 2, "memory.current", false, out)) return false;
    }
    if (!out.any_files && v1_group) {   // cgroup v1: the memory controller's own tree
        if (!group_dirs(fs::path(paths.cgroup_root) / "memory", *v1_group, dirs)) return false;
        static const char* const names[] = {"memory.limit_in_bytes"};
        if (!scan_levels(dirs, names, 1, "memory.usage_in_bytes", true, out)) return false;
    }
    return true;
}

inline std::optional<Reading> combine(std::optional<uint64_t> available, std::optional<uint64_t> total,
                                      const CgroupScan& cg, uint64_t explicit_limit) {
    if (!available) return {};
    Reading r;
    r.mem_available = *available;
    r.available = *available;
    r.source = Source::meminfo;
    r.limit = total.value_or(0);
    r.current = total && *total >= *available ? *total - *available : 0;
    for (const CgroupScan::Limit& l : cg.limits) {
        const uint64_t used = l.current - l.credit;   // credit <= current
        const uint64_t room = l.limit > used ? l.limit - used : 0;
        if (room < r.available) {
            r.available = room;
            r.source = Source::cgroup;
            r.limit = l.limit;
            r.current = l.current;
            r.credit = l.credit;
        }
    }
    if (explicit_limit != 0) {
        uint64_t used = 0, credit = 0;
        if (cg.root_current) { used = *cg.root_current; credit = cg.root_credit; }
        else if (total && *total >= *available) used = *total - *available;
        else return {};
        const uint64_t net = used - credit;
        const uint64_t room = explicit_limit > net ? explicit_limit - net : 0;
        if (room <= r.available) {   // a tie goes to the operator's number: it is the one that names the real cap
            r.available = room;
            r.source = Source::flag;
            r.limit = explicit_limit;
            r.current = used;
            r.credit = credit;
        }
    }
    return r;
}

}  // namespace detail

/// "MemAvailable: <n> kB" exactly once and nothing else on that line; anything else is unknown.
inline std::optional<uint64_t> parse_mem_available(std::istream& meminfo) {
    return detail::meminfo_kb_bytes(meminfo, "MemAvailable:");
}

/// Reads `paths` (the real /proc and /sys/fs/cgroup by default, a fixture directory in tests), on any platform.
inline std::optional<Reading> sample_from_files(const ProbePaths& paths, uint64_t explicit_limit) {
    std::ifstream avail_file(paths.meminfo);
    if (!avail_file) return {};
    const std::optional<uint64_t> available = parse_mem_available(avail_file);
    if (!available) return {};
    std::ifstream total_file(paths.meminfo);
    std::optional<uint64_t> total;
    if (total_file) total = detail::meminfo_kb_bytes(total_file, "MemTotal:");
    detail::CgroupScan cg;
    if (!detail::scan_cgroups(paths, cg)) {
        // Without an operator cap the cgroup files are only an extra: the guard falls back to MemAvailable alone,
        // once-warned.  With a cap the usage cannot be told, so the sample stays unknown.
        if (explicit_limit != 0) return {};
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "[architec] memory guard: the cgroup memory files could not be read or parsed, using "
                                 "MemAvailable; set --memory-limit-mib to the container's limit\n");
        cg = detail::CgroupScan{};
    }
    return detail::combine(available, total, cg, explicit_limit);
}

/// The host's live sample with the process-wide cap: Windows -> GlobalMemoryStatusEx, elsewhere -> the real files.
inline std::optional<Reading> sample_live(uint64_t explicit_limit) {
#ifdef _WIN32
    return sample_windows(explicit_limit);
#else
    return sample_from_files(ProbePaths{}, explicit_limit);
#endif
}

}  // namespace archi_own::conv_mem
