// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)

#pragma once

// M7-6 B2: the host side of FileExpertSource (src/core/expert_source.cpp) as header-only, engine-free code:
//   1. page-cache probes and the gate's cache-room reading (Linux; mincore / pread / cgroup v2)
//   2. IoStats, DecodeGate, StageRing: the state of the file tier (I/O counters, the decode gate, the stage buffers)
//   3. layer geometry of a pack, the GGUF expert-layout check and the chunked GGUF expert reader
// The engine's types (ExpertLayout, GgufFile) never appear here: the layout is a duck-typed template parameter and
// the GGUF reader is a callable that fills a GgufTensorProbe.  Every function is a move of the former
// expert_source.cpp body; nothing here changes what is computed or read.

#include "expert_source_b70.hpp"
#include "runtime/env_b70.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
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

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>
#endif
#if !defined(_WIN32)
#include <fcntl.h>   // posix_fadvise (pin_complement_run's page release)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace archi_own::file_expert_source_b70 {

// ============================================================================
// 1. Page-cache probes (Linux only; the callers keep their own #if)
// ============================================================================
#if defined(__linux__)

/// Bytes of [p, p + n) whose pages are in the page cache (mincore, page-granular); 0 when the call fails.
/// `vec` is the caller's scratch (a thread_local at the call site).
inline uint64_t resident_in(const uint8_t* p, uint64_t n, std::vector<unsigned char>& vec) {
    if (n == 0) return 0;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, e = ((uintptr_t) p + (uintptr_t) n + 4095) & ~(uintptr_t) 4095;
    vec.resize((size_t) ((e - a) / 4096));
    if (mincore((void*) a, (size_t) (e - a), vec.data()) != 0) return 0;
    uint64_t pages = 0;
    for (unsigned char c : vec) pages += c & 1;
    return std::min<uint64_t>(n, pages * 4096);
}

/// A cheap residency probe: the first, last and two inner pages; the bytes of the range when all four are cached, else 0.
inline uint64_t resident_sampled(const uint8_t* p, uint64_t n) {
    if (n == 0) return 0;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, e = ((uintptr_t) p + (uintptr_t) n - 1) & ~(uintptr_t) 4095;
    const uintptr_t pages = (e - a) / 4096;
    const uintptr_t at[4] = {a, a + (pages / 3) * 4096, a + (pages * 2 / 3) * 4096, e};
    for (uintptr_t x : at) {
        unsigned char v = 0;
        if (mincore((void*) x, 4096, &v) != 0 || (v & 1) == 0) return 0;
    }
    return n;
}

/// The whole range with pread (a short read continues); false on an error or an end of file.
inline bool pread_full(int fd, uint8_t* dst, uint64_t n, uint64_t off) {
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, (size_t) (n - done), (off_t) (off + done));
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (uint64_t) r;
    }
    return true;
}

/// The room the page cache has for the experts: in a memory-limited cgroup (v2; the tightest limit of the group and its
/// ancestors) the limit less what is not page cache (the group's memory.current less its "file" pages); otherwise
/// MemAvailable (free + reclaimable cache).  0 when unknown.
inline uint64_t gate_cache_room() {
    auto read_u64 = [](const std::string& path, uint64_t& v) {
        std::ifstream f(path);
        std::string s;
        if (!(f >> s) || s == "max") return false;
        v = std::strtoull(s.c_str(), nullptr, 10);
        return v > 0;
    };
    std::string rel;
    {
        std::ifstream g("/proc/self/cgroup");
        std::string line;
        while (std::getline(g, line))
            if (line.rfind("0::", 0) == 0) { rel = line.substr(3); break; }
    }
    uint64_t best = 0;
    if (!rel.empty()) {
        const std::string base = "/sys/fs/cgroup";
        for (std::string at = rel;;) {
            const std::string dir = base + (at == "/" ? std::string() : at);
            uint64_t mx = 0, cur = 0, file = 0;
            if (read_u64(dir + "/memory.max", mx) && read_u64(dir + "/memory.current", cur)) {
                std::ifstream st(dir + "/memory.stat");
                std::string k;
                uint64_t v = 0;
                while (st >> k >> v)
                    if (k == "file") { file = v; break; }
                const uint64_t used = cur > file ? cur - file : 0;
                const uint64_t room = mx > used ? mx - used : 0;
                if (best == 0 || room < best) best = room;
            }
            if (at.empty() || at == "/") break;
            const size_t cut = at.find_last_of('/');
            at = cut == 0 || cut == std::string::npos ? std::string("/") : at.substr(0, cut);
        }
    }
    if (best > 0) return best;
    std::ifstream info("/proc/meminfo");
    std::string key, unit;
    uint64_t value = 0;
    while (info >> key >> value >> unit)
        if (key == "MemAvailable:") return value * 1024;
    return 0;
}

/// The share of an even spread of `samples` (layer, expert) pairs whose three role slices the page cache holds
/// (every page, mincore); -1 when unknown.  `transient(layer, expert)`: whether the pair is read from the files.
template <class Transient>
inline double sampled_cached_share(int64_t n_layers, int64_t n_expert, int64_t samples,
                                   const std::vector<const uint8_t*>& role_ptr, const std::vector<uint64_t>& role_bytes,
                                   Transient&& transient) {
    if (role_ptr.empty() || samples <= 0 || n_layers <= 0 || n_expert <= 0) return -1.0;
    // an even spread over the (layer, expert) grid, every page of each of the expert's three slices through mincore
    const int64_t total = n_layers * n_expert;
    const int64_t n = std::min<int64_t>(samples, total);
    uint64_t pages = 0, resident = 0;
    std::vector<unsigned char> vec;
    for (int64_t s = 0; s < n; ++s) {
        const int64_t idx = std::min<int64_t>(total - 1, (s * total) / n + (s * 7919) % std::max<int64_t>(1, total / n));
        const int64_t layer = idx / n_expert, expert = idx % n_expert;
        if (!transient(layer, expert)) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (role_ptr[i] == nullptr || role_bytes[i] == 0) continue;
            const uint8_t* p = role_ptr[i] + (size_t) ((uint64_t) expert * role_bytes[i]);
            const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1);
            const size_t len = (size_t) ((uintptr_t) p + role_bytes[i] - a), np = (len + pg - 1) / pg;
            vec.assign(np, 0);
            if (mincore((void*) a, len, vec.data()) != 0) return -1.0;
            pages += np;
            for (unsigned char v : vec) resident += v & 1;
        }
    }
    return pages ? (double) resident / (double) pages : -1.0;
}

#endif  // __linux__

// ============================================================================
// 2. The file tier's state: I/O counters, the decode gate, the stage buffers
// ============================================================================

/// The Linux I/O path's counters (set_io_prefetch / io_counters).
struct IoStats {
    mutable std::atomic<uint64_t> cached{0}, uncached{0}, pread_bytes{0}, pread_us{0}, pread_n{0};
    std::atomic<uint64_t> pf_jobs{0}, pf_demand{0}, pf_blobs{0}, pf_skips{0}, pf_used{0}, pf_unused{0}, pf_bytes{0},
        pf_used_bytes{0}, crit_us{0}, crit_n{0};

    void clear() {
        cached.store(0); uncached.store(0); pread_bytes.store(0); pread_us.store(0); pread_n.store(0);
        pf_jobs.store(0); pf_demand.store(0); pf_blobs.store(0); pf_skips.store(0);
        pf_used.store(0); pf_unused.store(0); pf_bytes.store(0); pf_used_bytes.store(0);
        crit_us.store(0); crit_n.store(0);
    }
    /// Fills a struct with the engine's IoCounters field names; `dropped`: the prefetch queue's drop count.
    template <class C>
    void snapshot(C& c, uint64_t dropped) const {
        constexpr auto rx = std::memory_order_relaxed;
        c.cached_bytes = cached.load(rx);
        c.uncached_bytes = uncached.load(rx);
        c.pread_bytes = pread_bytes.load(rx);
        c.pread_us = pread_us.load(rx);
        c.pread_n = pread_n.load(rx);
        c.pf_jobs = pf_jobs.load(rx);
        c.pf_demand = pf_demand.load(rx);
        c.pf_read_blobs = pf_blobs.load(rx);
        c.pf_resident_skips = pf_skips.load(rx);
        c.pf_dropped = dropped;
        c.pf_used = pf_used.load(rx);
        c.pf_unused = pf_unused.load(rx);
        c.pf_bytes = pf_bytes.load(rx);
        c.pf_used_bytes = pf_used_bytes.load(rx);
        c.crit_us = crit_us.load(rx);
        c.crit_n = crit_n.load(rx);
    }
};

/// The decode gate (ARCHI_IO_PF_GATE): whether the decode's read-ahead and pread demand reads run.
struct DecodeGate {
    bool on = false;
    double lo = 0.55, hi = 0.65, ewma = -1.0, ratio = -1.0;
    int64_t win = 0, useless_since = 0, closed_w = 0, flips = 0;
    uint64_t prev_pf = 0, prev_used = 0, prev_c = 0, prev_u = 0;
    double useful = 1.0, min_useful = 0.10;
    bool useless = false;
    std::atomic<bool> open{true};
    mutable std::atomic<uint64_t> c{0}, u{0};   ///< demand bytes the page cache held / did not hold

    /// What close() resets (the thresholds stay).
    void reset() {
        on = false;
        open.store(true);
        c.store(0); u.store(0);
        prev_c = prev_u = prev_pf = prev_used = 0;
        win = useless_since = closed_w = flips = 0;
        ewma = ratio = -1.0;
        useful = 1.0;
        useless = false;
    }
    /// On with io prefetch; the ARCHI_IO_PF_GATE* environment values (null: unset) adjust it.
    void configure(const char* gate, const char* gate_lo, const char* gate_hi, const char* gate_useful) {
        on = true;
        if (gate != nullptr && gate[0] != '\0') on = std::strtol(gate, nullptr, 10) != 0;
        if (gate_lo != nullptr) lo = std::clamp(std::strtod(gate_lo, nullptr), 0.0, 1.0);
        if (gate_hi != nullptr) hi = std::clamp(std::strtod(gate_hi, nullptr), lo, 1.0);
        if (gate_useful != nullptr) min_useful = std::clamp(std::strtod(gate_useful, nullptr), 0.0, 1.0);
    }
    /// Once a decode window: the share of the window's demand bytes the page cache held (an EWMA, reported only).
    void tick() {
        if (!on) return;
        const uint64_t cc = c.load(std::memory_order_relaxed), uu = u.load(std::memory_order_relaxed);
        const uint64_t dc = cc - prev_c, du = uu - prev_u;
        prev_c = cc;
        prev_u = uu;
        if (!open.load(std::memory_order_relaxed)) ++closed_w;
        if (dc + du < (64ull << 20)) return;   // too few bytes read this window to judge
        const double h = (double) dc / (double) (dc + du);
        ewma = ewma < 0.0 ? h : 0.8 * ewma + 0.2 * h;
    }
    /// Every 16 decode windows: the page cache's room for the experts, and whether the read-ahead pays (the share of its
    /// bytes a layer then used, 64 MB at least read ahead to judge).  Closed for not paying, the gate opens again for a
    /// probe every 256 windows.  `total_fn` / `room_fn` are read only on the windows that judge.
    template <class Total, class Room>
    void capacity(uint64_t pf, uint64_t used, Total&& total_fn, Room&& room_fn) {
        if (!on || (win++ % 16) != 0) return;
        const uint64_t total = total_fn(), room = room_fn();
        if (total == 0 || room == 0) return;   // unknown: the state stays
        ratio = (double) room / (double) total;
        const uint64_t dpf = pf - prev_pf, dused = used - prev_used;
        prev_pf = pf;
        prev_used = used;
        if (dpf >= (64ull << 20)) useful = (double) dused / (double) dpf;
        const bool is_open = open.load(std::memory_order_relaxed);
        const bool room_ok = is_open ? ratio >= lo : ratio > hi;
        bool want = room_ok;
        if (room_ok && is_open && win > 16 && (dpf < (128ull << 20) || useful < min_useful)) {
            want = false;
            useless = true;
            useless_since = win;
        } else if (room_ok && !is_open && useless) {
            want = win - useless_since >= 256;   // the probe
            if (want) useless = false;
        }
        if (!room_ok) useless = false;
        if (want != is_open) { open.store(want, std::memory_order_relaxed); ++flips; }
    }
};

/// The blobs assembled for `blob()`: a small pool of buffers, one per recent (layer, expert).  A buffer is reused only
/// once `kStageAge` layer changes have passed since its blob was last asked for (or 256 assemblies), and never while
/// it is being filled.  Every field is guarded by `mu` except where the owner says otherwise.
struct StageRing {
    static constexpr uint64_t kStageAge = 3, kStageSeq = 256;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::unique_ptr<uint8_t[]>> buf;
    std::vector<int64_t> key;
    std::vector<uint64_t> epoch_of, used;
    std::vector<char> busy;   ///< being filled (outside mu): never a victim
    std::vector<char> pf;     ///< per buffer: read ahead, not yet used by a layer
    std::unordered_map<int64_t, size_t> of;
    uint64_t blob = 0, seq = 0, epoch = 0;
    int64_t last_layer = -1;
    bool grew = false;

    /// What close() resets.
    void reset() {
        std::lock_guard<std::mutex> lk(mu);
        buf.clear(); key.clear(); epoch_of.clear(); used.clear(); busy.clear(); pf.clear(); of.clear();
        blob = 0; seq = 0; epoch = 0; last_layer = -1; grew = false;
    }

    /// Finds or reserves the buffer of `k` (mu held): true when the blob is already there (or being filled by another
    /// thread - the caller then waits), false when the caller must fill buffer `v` (`fill`).
    bool claim(IoStats& io, const std::vector<uint64_t>& layer_blob_bytes, int64_t n_expert, int64_t k, size_t& v,
               bool& fill, bool ahead) {
        const uint64_t sq = ++seq;
        auto it = of.find(k);
        fill = false;
        if (it != of.end()) {
            v = it->second;
            epoch_of[v] = epoch;
            used[v] = sq;
            if (!ahead && pf[v]) {   // a layer asked for what was read ahead
                pf[v] = 0;
                io.pf_used.fetch_add(1, std::memory_order_relaxed);
                io.pf_used_bytes.fetch_add(layer_blob_bytes[(size_t) (k / n_expert)], std::memory_order_relaxed);
            }
            return true;
        }
        v = buf.size();
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < buf.size(); ++i)
            if (!busy[i] && (epoch_of[i] + kStageAge <= epoch || used[i] + kStageSeq <= sq) && used[i] < oldest) {
                oldest = used[i];
                v = i;
            }
        if (v == buf.size()) {
            buf.emplace_back(new (std::nothrow) uint8_t[(size_t) blob]);
            if (!buf.back()) { buf.pop_back(); return false; }
            key.push_back(-1);
            epoch_of.push_back(0);
            used.push_back(0);
            busy.push_back(0);
            pf.push_back(0);
            if (buf.size() == 512 && !grew) {
                grew = true;
                std::fprintf(stderr, "FileExpertSource: %zu blobs assembled from the GGUF are in use at once (%.2f GiB)\n",
                             buf.size(), (double) buf.size() * (double) blob / 1073741824.0);
            }
        } else {
            of.erase(key[v]);
            if (pf[v]) { pf[v] = 0; io.pf_unused.fetch_add(1, std::memory_order_relaxed); }   // never asked for
        }
        key[v] = k;
        epoch_of[v] = epoch;
        used[v] = sq;
        busy[v] = 1;
        of[k] = v;
        fill = true;
        return false;
    }

    /// Buffer `v` is filled (or the fill failed): not busy any more; a failed one is forgotten (`drop_pf`: and its
    /// read-ahead mark cleared).  Wakes the threads waiting for it.
    void release(size_t v, bool ok, bool drop_pf) {
        {
            std::lock_guard<std::mutex> lk(mu);
            busy[v] = 0;
            if (!ok) {
                of.erase(key[v]);
                key[v] = -1;
                if (drop_pf) pf[v] = 0;
            }
        }
        cv.notify_all();
    }

    /// A layer is about to be computed: advances the age of the buffers.  True when the layer order wrapped (a new
    /// decode window).
    bool begin_layer(int64_t layer) {
        std::lock_guard<std::mutex> lk(mu);
        if (layer == last_layer) return false;
        ++epoch;
        const bool wrapped = layer < last_layer;
        last_layer = layer;
        return wrapped;
    }
};

// ============================================================================
// 3. Pack geometry, the GGUF expert-layout check, the chunked GGUF reader
// ============================================================================

/// The per-layer offsets and blob sizes of a pack from the loaded expert layout (a duck-typed `Layout`:
/// n_layers, n_expert, total, native, offset[], bytes[], fmt[].bytes), with every overflow and consistency check the
/// open path makes.  `canonical_blob`: the size of a canonical pack's blob.  False with `err` set.
template <class Layout>
inline bool plan_layer_geometry(const Layout& layout, int64_t n_layers, int64_t n_expert, uint64_t canonical_blob,
                                std::vector<uint64_t>& layer_offsets, std::vector<uint64_t>& layer_blob_bytes,
                                uint64_t& blob_count, std::string& err) {
    if (n_layers <= 0 || n_expert <= 0) { err = "FileExpertSource: the geometry is empty"; return false; }
    if (layout.n_layers != n_layers || layout.n_expert != n_expert) {
        err = "FileExpertSource: the requested geometry does not match the loaded expert layout";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }
    blob_count = (uint64_t) n_layers * (uint64_t) n_expert;
    if (blob_count > (uint64_t) std::numeric_limits<int64_t>::max() ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }
    layer_offsets.assign((size_t) n_layers, 0);
    layer_blob_bytes.assign((size_t) n_layers, 0);
    const uint64_t want = layout.total;
    if (want == 0 || want > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the loaded expert layout has an invalid size";
        return false;
    }
    if (!layout.native) {
        if (blob_count > std::numeric_limits<uint64_t>::max() / canonical_blob) {
            err = "FileExpertSource: the canonical expert size overflows";
            return false;
        }
        const uint64_t canonical_size = blob_count * canonical_blob;
        if (want != canonical_size) {
            err = "FileExpertSource: the canonical expert layout has an inconsistent size";
            return false;
        }
        const uint64_t layer_bytes = (uint64_t) n_expert * canonical_blob;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            layer_offsets[(size_t) layer] = (uint64_t) layer * layer_bytes;
            layer_blob_bytes[(size_t) layer] = canonical_blob;
        }
        return true;
    }
    if (layout.offset.size() != (size_t) n_layers || layout.bytes.size() != (size_t) n_layers ||
        layout.fmt.size() != (size_t) n_layers) {
        err = "FileExpertSource: the native expert layout is incomplete";
        return false;
    }
    uint64_t at = 0;
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const size_t i = (size_t) layer;
        const uint64_t bytes = (uint64_t) layout.fmt[i].bytes;
        if (layout.offset[i] != at || bytes == 0 || layout.bytes[i] != bytes ||
            bytes > std::numeric_limits<uint64_t>::max() / (uint64_t) n_expert) {
            err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer);
            return false;
        }
        const uint64_t layer_bytes = bytes * (uint64_t) n_expert;
        if (at > want || layer_bytes > want - at) {
            err = "FileExpertSource: the native expert layout exceeds its declared size at layer " +
                  std::to_string(layer);
            return false;
        }
        layer_offsets[i] = layout.offset[i];
        layer_blob_bytes[i] = bytes;
        at += layer_bytes;
    }
    if (at != want) {
        err = "FileExpertSource: the native expert layout has an inconsistent size";
        return false;
    }
    return true;
}

/// The GGUF file that holds role `r` (0 gate, 1 up, 2 down) of layer `l`: a name beside the --native shard
/// (native_experts.txt v3 per layer, v4 per role), or the --native shard itself.
template <class Layout>
inline std::string expert_gguf_file(const std::string& gguf, const Layout& lay, int64_t l, int r) {
    const size_t i = (size_t) (3 * l + r);
    if (lay.gguf_file.size() <= i || lay.gguf_file[i].empty()) return gguf;
    const size_t cut = gguf.find_last_of("/\\");
    return (cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1)) + lay.gguf_file[i];
}

/// What the check needs of one tensor of a GGUF file (the engine fills it from its GgufFile).
struct GgufTensorProbe {
    bool found = false;
    uint64_t type = 0;
    std::string type_name;
    std::vector<uint64_t> shape;   ///< GGUF order: dim 0 is the row
    uint64_t payload_bytes = 0;    ///< the tensor's bytes in the file
    uint64_t offset = 0;           ///< from the data section
    uint64_t data_start = 0, file_size = 0;
};

/// `check_experts_gguf`: every (layer, role) tensor of the pack's layout is in its file with the type, shape, size and
/// offset the layout says, and inside the file.  `probe(path, name, GgufTensorProbe&)` opens the file (cached by the
/// caller) and may throw; a throw is the error.
template <class Layout, class Probe>
inline bool check_experts_gguf(const std::string& gguf, const Layout& lay, Probe&& probe, std::string& err) {
    static constexpr const char* roles[3] = {"gate", "up", "down"};
    if (lay.gguf_off.size() != (size_t) (3 * lay.n_layers)) {
        err = "native_experts.txt has no GGUF offsets (a pack older than v2): repack it with tools/iq_pack.py";
        return false;
    }
    try {
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, blob - fm.down_off};
            for (int r = 0; r < 3; ++r) {
                const std::string path = expert_gguf_file(gguf, lay, l, r);
                const std::string name = "blk." + std::to_string(lay.block_of(l)) + ".ffn_" + roles[r] + "_exps.weight";
                GgufTensorProbe t;
                probe(path, name, t);
                const uint64_t want_type = (uint64_t) (r < 2 ? fm.gu_type : fm.d_type);
                // GGUF order: dim 0 is the row (the input), dim 1 the rows, dim 2 the experts
                const uint64_t cols = (uint64_t) (r < 2 ? fm.n_embd : fm.n_ff);
                const uint64_t rows = (uint64_t) (r < 2 ? fm.n_ff : fm.n_embd);
                const uint64_t bytes = per[r] * (uint64_t) lay.n_expert;
                const uint64_t payload = t.file_size - t.data_start;
                std::string why;
                if (!t.found) why = "is not in it";
                else if (t.type != want_type)
                    why = std::string("is ") + t.type_name + ", the pack says type " + std::to_string(want_type);
                else if (t.shape.size() != 3 || t.shape[0] != cols || t.shape[1] != rows ||
                         t.shape[2] != (uint64_t) lay.n_expert)
                    why = "is not [" + std::to_string(cols) + ", " + std::to_string(rows) + ", " +
                          std::to_string(lay.n_expert) + "]";
                else if (t.payload_bytes != bytes)
                    why = "is not " + std::to_string(per[r]) + " B per expert";
                else if (t.data_start + t.offset != lay.gguf_off[(size_t) (3 * l + r)])
                    why = "starts at byte " + std::to_string(t.data_start + t.offset) + ", the pack says " +
                          std::to_string(lay.gguf_off[(size_t) (3 * l + r)]);
                else if (t.offset > payload || bytes > payload - t.offset)
                    why = "runs past the end of the file (a truncated shard?)";
                if (!why.empty()) {
                    err = "the pack's native_experts.txt does not match the model: ";
                    err += name; err += " in "; err += path; err += " "; err += why;
                    err += " - repack with tools/iq_pack.py from this model's shards";
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("native experts from the GGUF: ") + e.what();
        return false;
    }
}

struct GgufLoadResult {
    bool ok = true;
    double seconds = 0.0;
};

/// Plan v0.3 P6: the arena from the model's shards.  Each layer's gate, up and down tensors hold the experts one after
/// another; they are read in chunks (16 experts a read) on `threads` threads and each expert's slice lands at its place
/// in the blob [gate rows | up rows | down rows] - the layout tools/iq_pack.py would have written to experts.bin.
/// `Layout` is duck-typed (n_layers, n_expert, fmt[].up_off / down_off, bytes[], gguf_off[], gguf_file[],
/// layer_offset(l), blob_offset(l, e)).
template <class Layout>
inline GgufLoadResult load_gguf_experts(const std::string& gguf, const std::vector<uint8_t*>& layer_dst,
                                        const Layout& lay, int threads) {
    GgufLoadResult res;
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int64_t> next{0};
    std::atomic<bool> bad{false};
    // a layer's tensors may sit in other shards of the model (native_experts.txt v3/v4): names beside `gguf`
    const size_t cut = gguf.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1);
    auto file_of = [&](int64_t l, int r) -> std::string {
        if (lay.gguf_file.empty() || lay.gguf_file[(size_t) (3 * l + r)].empty()) return gguf;
        return dir + lay.gguf_file[(size_t) (3 * l + r)];
    };
    auto worker = [&]() {
        std::ifstream f;
        std::string open_name;
        std::vector<uint8_t> buf;
        for (;;) {
            const int64_t l = next.fetch_add(1);
            if (l >= lay.n_layers || bad) break;
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, blob - fm.down_off};
            const uint64_t at[3] = {0, fm.up_off, fm.down_off};
            for (int r = 0; r < 3; ++r) {
                const std::string name = file_of(l, r);
                if (name != open_name) {
                    f.close();
                    f.clear();
                    f.open(name, std::ios::binary);
                    if (!f) { bad = true; return; }
                    open_name = name;
                }
                const uint64_t src = lay.gguf_off[(size_t) (3 * l + r)];
                const uint64_t total = per[r] * (uint64_t) lay.n_expert;
                const uint64_t chunk = per[r] * 16;           // 16 experts per read
                buf.resize((size_t) chunk);
                for (uint64_t done = 0; done < total; done += chunk) {
                    const uint64_t n = std::min<uint64_t>(chunk, total - done);
                    f.seekg((std::streamoff) (src + done));
                    f.read((char*) buf.data(), (std::streamsize) n);
                    if ((uint64_t) f.gcount() != n) { bad = true; return; }
                    for (uint64_t k = 0; k < n / per[r]; ++k) {
                        const uint64_t e = done / per[r] + k;
                        std::memcpy(layer_dst[(size_t) l] + (lay.blob_offset(l, (int64_t) e) - lay.layer_offset(l)) + at[r],
                                    buf.data() + k * per[r], (size_t) per[r]);
                    }
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
    if (bad) {
        res.ok = false;
        res.seconds = -1.0;
        return res;
    }
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ============================================================================
// 4. pin_complement: the host-side orchestration of FileExpertSource::pin_complement
// ============================================================================
//
// The budget (--resident-budget-gib, the expert profile's rank), the stage / prompt lend regions, the Pin::automatic
// decision, the page-locked allocation (one block, the parts, or the pageable copy) and the layer-by-layer copy with its
// page release.  Every engine call goes through `Env` (a duck-typed adapter the owner defines next to its private
// members): gpu alloc / free / device alias, the file reads, the page release's descriptor, and the final hand-over of
// the copy to the exchange core.  Nothing here changes what is allocated, read or copied.

using PairVec = std::vector<std::pair<int32_t, int32_t>>;

/// `FileExpertSource::kResidentWhatFits`: the soft mode's budget sized by the RAM alone.
constexpr uint64_t kResidentWhatFits = ~0ull;

/// One blob read: the stage buffer `v`, the (layer, expert) and where it lands (the owner's `Fill`).
struct BlobFill {
    size_t v;
    int64_t layer, e;
    uint8_t* dst;
};

/// The arguments of `pin_complement` (pointers are borrowed for the call).
struct PinArgs {
    int64_t n_slots = 0;
    const PairVec* primary = nullptr;                    ///< the GPU cache's experts
    const std::vector<int32_t>* pair_slot = nullptr;     ///< each one's slot
    int pin_mode = 1;                                    ///< 0 off, 1 automatic, 2 on (FileExpertSource::Pin)
    const PairVec* additional = nullptr;                 ///< the helper GPUs' experts (stay on the mapped files)
    int64_t lend_from_slot = -1;
    uint64_t headroom_bytes = 8ull << 30, budget_bytes = 0;
    const PairVec* rank = nullptr;                       ///< the expert profile, hottest first
    const std::vector<PairVec>* stage_lend_regions = nullptr;
};

/// What `Env::commit` takes over (the arena and the copy's description).
template <class Chunk>
struct PinOutcome {
    void* arena = nullptr;
    const uint8_t* host = nullptr;
    const uint8_t* device = nullptr;
    uint64_t bytes = 0, locked = 0, lock_off = 0, pin_limit = 0;
    std::vector<uint64_t> offsets;
    std::vector<Chunk> chunks;
    bool pinned = false, partial = false;
    int64_t lent_slots = 0;
};

/// `Env`:
///   bool mapped(); bool ready(); int64_t n_layers(); int64_t n_expert(); const std::vector<uint64_t>& layer_blob_bytes();
///   bool device_sync(); std::string gpu_error();
///   bool alloc_host(void**, size_t); bool device_pointer(void** dev, void* host); void free_host(void*);
///   void host_unregister(void*); void unlock_resident(uint8_t*, uint64_t);
///   bool copy_from_files(int64_t layer, int64_t expert, uint8_t* dst); bool direct(); bool read_direct(const BlobFill*, size_t);
///   void advise(const std::pair<int32_t, int32_t>*, int64_t); bool gguf_in_place();
///   const uint8_t* base(); uint64_t mapped_bytes(); int fd(); uint64_t layer_offset(int64_t layer);
///   void commit(PinOutcome<Chunk>&&); uint64_t resident_bytes(); uint64_t pinned_bytes();
template <class Env>
inline bool pin_complement_run(Env& env, const PinArgs& a, std::string& err) {
    namespace es = archi_own::expert_source_b70;
    using Chunk = es::ComplementExchangeCore::Chunk;
    constexpr uint64_t kNo = es::kNoCacheComplement;
    err.clear();
    const auto pin_t0 = std::chrono::steady_clock::now();
    const int64_t n_layers = env.n_layers(), n_expert = env.n_expert(), n_slots = a.n_slots;
    const std::vector<uint64_t>& layer_blob_bytes = env.layer_blob_bytes();
    const PairVec& primary_gpu_pairs = *a.primary;
    const std::vector<int32_t>& pair_slot = *a.pair_slot;
    const PairVec& additional_gpu_pairs = *a.additional;
    const uint64_t headroom_bytes = a.headroom_bytes;
    uint64_t budget_bytes = a.budget_bytes;
    int64_t lend_from_slot = a.lend_from_slot;
    if (!env.mapped()) { err = "FileExpertSource: open the mapped experts before pinning a complement"; return false; }
    if (env.ready()) { err = "FileExpertSource: the cache complement is already pinned"; return false; }
    if (primary_gpu_pairs.size() != pair_slot.size()) {
        err = "FileExpertSource: a slot for each GPU expert";
        return false;
    }
    if (env.device_sync() != true) {
        err = std::string("FileExpertSource: GPU expert cache is not ready: ") + env.gpu_error();
        return false;
    }

    // the bytes each slot's expert takes here (for the lend region below)
    std::vector<uint64_t> slot_bytes((size_t) std::max<int64_t>(n_slots, 0), 0);
    for (size_t i = 0; i < pair_slot.size(); ++i)
        if (pair_slot[i] >= 0 && pair_slot[i] < n_slots)
            slot_bytes[(size_t) pair_slot[i]] = layer_blob_bytes[(size_t) primary_gpu_pairs[i].first];
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    if (!es::make_cache_complement_plan(n_layers, n_expert, layer_blob_bytes, primary_gpu_pairs, additional_gpu_pairs,
                                        offsets, bytes, err)) return false;
    const bool what_fits = budget_bytes == kResidentWhatFits;   // #467: the soft mode's second try
    const int64_t lend_asked = lend_from_slot;   // #11: the lent slots whose experts stay on the files are read again
    int64_t budget_lent = 0, budget_lendable = 0;   // the lend region's slots kept by a budget (below), and its size
    uint64_t budget_physical = 0;   // #403: the RAM reading a budget was sized from (0: no budget)
    if (budget_bytes > 0) {
        // CS-T: a RAM budget.  The complement's experts in `rank` order (the expert profile, hottest first) while
        // they fit, the rest left on the mapped files; clamped to what the RAM has room for.
        uint64_t physical = 0;
        if (!es::available_memory_bytes(physical)) {
            err = "FileExpertSource: cannot determine available RAM for --resident-budget-gib";
            return false;
        }
        budget_physical = physical;
        const uint64_t room = physical > headroom_bytes ? physical - headroom_bytes : 0;
        if (budget_bytes > room) {
            // #403: 256 MiB under the room, so the engine's own allocations after this reading still leave the
            // headroom (a budget clamped to exactly the room failed the safety check below on a reading a few MB
            // lower).  An unclamped budget is unchanged.
            const uint64_t margin = 256ull << 20;
            const uint64_t clamped = room > margin ? room - margin : 0;
            if (what_fits)
                std::fprintf(stderr, "FileExpertSource: RAM room for the complement: %.2f GiB (%.2f GiB available "
                                     "minus %.0f GiB headroom and a 0.25 GiB margin)\n",
                             (double) clamped / 1073741824.0, (double) physical / 1073741824.0,
                             (double) headroom_bytes / 1073741824.0);
            else
                std::fprintf(stderr, "FileExpertSource: --resident-budget-gib %.2f is more than the RAM has room for "
                                     "(%.2f GiB available minus %.0f GiB headroom and a 0.25 GiB margin): %.2f GiB\n",
                             (double) budget_bytes / 1073741824.0, (double) physical / 1073741824.0,
                             (double) headroom_bytes / 1073741824.0, (double) clamped / 1073741824.0);
            budget_bytes = clamped;
        }
        std::vector<uint64_t> ranked(offsets.size(), kNo);
        uint64_t at = 0;
        int64_t held = 0;
        int64_t wanted = 0;   // the ranked experts no GPU holds
        if (a.rank != nullptr)
            for (const auto& pr : *a.rank) {
                if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers || pr.second >= n_expert) continue;
                const size_t i = (size_t) pr.first * (size_t) n_expert + (size_t) pr.second;
                if (offsets[i] == kNo || ranked[i] != kNo) continue;   // on a GPU, or twice
                ++wanted;
                const uint64_t b = layer_blob_bytes[(size_t) pr.first];
                if (b > budget_bytes - at) continue;
                ranked[i] = at;
                at += b;
                ++held;
            }
        // #467: none of them fits - the caller's plain mmap fallback, not an empty copy.  None to keep (the GPUs of a
        // layer split hold every ranked expert) is not that: the copy goes on empty, and keeps the stages' lend regions.
        if (what_fits && wanted > 0 && held == 0) {
            err = "FileExpertSource: the RAM has no room for any expert of the complement";
            return false;
        }
        std::fprintf(stderr, "FileExpertSource: RAM budget %.2f GiB: %lld of the %.2f GiB of experts the GPU cache does "
                             "not hold, by profile rank; the rest are read from the files\n",
                     (double) budget_bytes / 1073741824.0, (long long) held, (double) bytes / 1073741824.0);
        // The prompt path's lend region under a budget: its experts from the last slot down (the order the borrowing
        // takes them) while they fit in what the budget has left; the ones past it keep the file fallback, and `rank`
        // keeps its precedence (the hottest experts first).
        if (lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty()) {
            budget_lendable = n_slots - lend_from_slot;
            std::vector<size_t> order;   // the pairs in the lend region, highest slot first
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] >= lend_from_slot && pair_slot[i] < n_slots) order.push_back(i);
            std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return pair_slot[x] > pair_slot[y]; });
            const uint64_t at0 = at;
            for (size_t i : order) {
                const auto& pr = primary_gpu_pairs[i];
                const size_t idx = (size_t) pr.first * (size_t) n_expert + (size_t) pr.second;
                const uint64_t b = layer_blob_bytes[(size_t) pr.first];
                if (b > budget_bytes - at) break;   // a contiguous tail of the region: a short prompt lends only the last few
                if (ranked[idx] != kNo) continue;
                ranked[idx] = at;
                at += b;
                ++budget_lent;
            }
            std::fprintf(stderr, "FileExpertSource: the prompt path's lend region: %lld of its %lld slots keep their experts "
                                 "in RAM too (%.2f GiB of the budget's remaining %.2f GiB)\n",
                         (long long) budget_lent, (long long) budget_lendable, (double) (at - at0) / 1073741824.0,
                         (double) (budget_bytes - at0) / 1073741824.0);
        }
        offsets.swap(ranked);
        bytes = at;
        lend_from_slot = -1;
    }

    const bool lend = lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty();
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    uint64_t physical = budget_physical;
    if (bytes > 0 || lend) {
        // #403: with a budget, the reading it was sized from - a second reading a few MB lower (the engine's own
        // allocations, the file cache) failed a budget the first one had clamped.  (A budget turns `lend` off.)
        if (physical == 0 && !es::available_memory_bytes(physical)) {
            err = "FileExpertSource: cannot determine available RAM for the resident-memory safety check";
            return false;
        }
        budget = physical > headroom_bytes ? physical - headroom_bytes : 0;
        if (bytes > budget) {
            char message[320];
            std::snprintf(message, sizeof message,
                          "FileExpertSource: resident complement %.2f GiB exceeds available RAM (%.2f GiB) minus the "
                          "%.0f GiB safety headroom",
                          (double) bytes / 1073741824.0, (double) physical / 1073741824.0,
                          (double) headroom_bytes / 1073741824.0);
            err = message;
#if defined(__linux__)
            if (std::ifstream mi("/proc/meminfo"); mi) {
                std::stringstream mt;
                mt << mi.rdbuf();
                err += es::page_cache_hint(mt.str());
            }
#endif
            return false;
        }
    }
    // The prompt path's lend region: its slots' experts are streamed from here during a prompt and copied back into
    // their slots after it, so the ones that fit are kept here too (from the last slot down: a short prompt lends
    // only the last few).  The rest keep the mapped-file fallback.
    int64_t keep_from = n_slots;
    if (lend) {
        keep_from = es::choose_resident_keep_from(slot_bytes, bytes, budget, lend_from_slot);
        if (keep_from < 0) keep_from = n_slots;
        if (keep_from < n_slots) {
            PairVec core;
            core.reserve(primary_gpu_pairs.size());
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] < keep_from) core.push_back(primary_gpu_pairs[i]);
            if (!es::make_cache_complement_plan(n_layers, n_expert, layer_blob_bytes, core, additional_gpu_pairs,
                                                offsets, bytes, err)) return false;
        }
    }

    // A layer split: every stage's lend region (`stage_lend_regions`, set before the call).  The prompt path borrows
    // the tail slots of every part's cache, and with `additional_gpu_pairs` the single lend region above is off.  The
    // regions walk each stage's highest slots first, as the borrowing does; the whole copy, complement and regions
    // together, stays within one budget, and experts past it keep the file fallback they had.
    const std::vector<PairVec>& stage_regions = *a.stage_lend_regions;
    int64_t stage_lent = 0;
    uint64_t stage_lent_bytes = 0;
    if (!stage_regions.empty()) {
        if (budget == std::numeric_limits<uint64_t>::max()) {   // #403: the one reading, taken now
            if (physical == 0 && !es::available_memory_bytes(physical)) {
                err = "FileExpertSource: cannot determine available RAM for the stage lend regions";
                return false;
            }
            budget = physical > headroom_bytes ? physical - headroom_bytes : 0;
        }
        uint64_t cap = budget;   // a RAM budget (--resident-budget-gib) caps the whole copy, regions included
        if (budget_bytes > 0 && budget_bytes != kResidentWhatFits && budget_bytes < cap) cap = budget_bytes;
        const uint64_t before = bytes;
        stage_lent = es::append_stage_lend_regions(n_layers, n_expert, layer_blob_bytes, offsets, bytes, cap,
                                                   stage_regions, err);
        if (stage_lent < 0) return false;
        stage_lent_bytes = bytes - before;
    }
    // #11: page-locked only when the RAM beside the copy holds what is still read from the files - the experts neither
    // on a GPU nor in the copy, and the prompt's lent slots' experts the copy does not keep
    bool lock = a.pin_mode == 2;
    if (a.pin_mode == 1 && bytes > 0) {
        std::vector<char> on_gpu((size_t) (n_layers * n_expert), 0);
        for (const PairVec* pairs : {&primary_gpu_pairs, &additional_gpu_pairs})
            for (const auto& [l, e] : *pairs)
                if (l >= 0 && e >= 0 && l < n_layers && e < n_expert) on_gpu[(size_t) l * (size_t) n_expert + (size_t) e] = 1;
        uint64_t in_place = 0;
        for (size_t i = 0; i < on_gpu.size(); ++i)
            if (!on_gpu[i] && offsets[i] == kNo) in_place += layer_blob_bytes[i / (size_t) n_expert];
        if (lend_asked >= 0)
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i) {
                const auto [l, e] = primary_gpu_pairs[i];
                if (pair_slot[i] >= lend_asked && offsets[(size_t) l * (size_t) n_expert + (size_t) e] == kNo)
                    in_place += layer_blob_bytes[(size_t) l];
            }
        if (physical == 0 && !es::available_memory_bytes(physical)) physical = 0;
        std::string why;
        lock = es::resident_pin_fits(bytes, in_place, headroom_bytes, physical, why);
        std::fprintf(stderr, "FileExpertSource: %s\n", why.c_str());
    }

    void* arena = nullptr;
    const uint8_t* host = nullptr;
    const uint8_t* device = nullptr;
    bool pinned_ok = false;
    uint64_t locked = 0;
    uint64_t partial_pin = 0;   ///< CS-T: a registered prefix of a locked arena
    uint64_t lock_off = 0;      ///< where the working-set lock starts (after the registered prefix)
    std::string note;
    std::vector<Chunk> chunks;   ///< the arena in parts when one allocation was refused
    bool heap = false;           ///< the arena is std::malloc's (the pageable copy)
    auto release = [&]() {
        if (arena == nullptr) return;
        if (heap) {
            if (partial_pin > 0) env.host_unregister(arena);
            if (locked > 0) env.unlock_resident((uint8_t*) arena + lock_off, locked);
            std::free(arena);
        } else if (!chunks.empty()) {
            for (const Chunk& c : chunks) env.free_host(c.host);
            chunks.clear();
        } else env.free_host(arena);
        arena = nullptr;
    };
    if (bytes > 0) {
        std::fprintf(stderr, "FileExpertSource: allocating %.2f GiB %s cache complement\n",
                     (double) bytes / 1073741824.0, lock ? "page-locked" : "pageable resident");
        std::fflush(stderr);
        if (lock) {
            if (env.alloc_host(&arena, (size_t) bytes)) {
                void* alias = nullptr;
                if (env.device_pointer(&alias, arena) && alias != nullptr) {
                    device = (const uint8_t*) alias;
                    pinned_ok = true;
                    note = "page-locked and mapped";
                } else {
                    note = std::string("no device alias (") + env.gpu_error() + ")";
                    env.free_host(arena);
                    arena = nullptr;
                }
            } else {
                // Refused: a single host allocation has a ceiling below the RAM (the B70's Level Zero took 30 GiB and
                // refused 32, 2026-10-11), so the same bytes in parts, each page-locked and mapped, cut between
                // blobs; the experts stay where the PCIe share reads them.  Only when the parts are refused too: the
                // same bytes in ordinary memory, copied by the CPU instead of by DMA, not locked in the working set
                // (on the B70 the locked copy read a 32K prompt 1.6% slower than the plain one).
                note = std::string("page-locking refused (") + env.gpu_error() + ")";
                arena = nullptr;
                std::vector<std::pair<uint64_t, uint64_t>> blobs;   // (offset, bytes), in arena order
                for (size_t i = 0; i < offsets.size(); ++i)
                    if (offsets[i] != kNo) blobs.emplace_back(offsets[i], layer_blob_bytes[i / (size_t) n_expert]);
                std::sort(blobs.begin(), blobs.end());
                const char* parts_env = archi::env::get("ARCHI_PIN_PARTS");   // 0: one allocation or none (A/B)
                const int max_parts = parts_env != nullptr ? (int) std::strtol(parts_env, nullptr, 10) : 32;
                for (int parts = 2; parts <= max_parts && chunks.empty(); ++parts) {
                    std::vector<Chunk> got;
                    uint64_t start = 0;
                    bool ok = true;
                    for (size_t b = 0; b <= blobs.size() && ok; ++b) {
                        const uint64_t at = b < blobs.size() ? blobs[b].first : bytes;
                        const bool cut = b == blobs.size() ||
                                         at - start >= (bytes + (uint64_t) parts - 1) / (uint64_t) parts;
                        if (!cut || at == start) continue;
                        Chunk c{start, at, nullptr, nullptr};
                        void* h = nullptr;
                        void* d = nullptr;
                        ok = env.alloc_host(&h, (size_t) (at - start));
                        if (ok) c.host = (uint8_t*) h;
                        ok = ok && env.device_pointer(&d, h) && d != nullptr;
                        if (h != nullptr) got.push_back(c);
                        if (ok) got.back().device = (const uint8_t*) d;
                        start = at;
                    }
                    if (ok) chunks.swap(got);
                    else
                        for (const Chunk& c : got) env.free_host(c.host);
                }
                if (!chunks.empty()) {
                    pinned_ok = true;
                    note = "page-locked and mapped in " + std::to_string(chunks.size()) + " parts (one " +
                           std::to_string(bytes) + "-byte allocation refused)";
                }
            }
        }
        if (!chunks.empty()) {
            arena = chunks[0].host;
            device = chunks[0].device;
        } else if (arena == nullptr) {
            arena = std::malloc((size_t) bytes);
            if (arena == nullptr) {
                err = "FileExpertSource: pageable resident complement allocation failed";
                return false;
            }
            heap = true;
        }
        host = (const uint8_t*) arena;
    }

    // Copied layer by layer on a few threads: the page faults of the mapped file are the cost, and they overlap.
#if !defined(_WIN32)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        err = "FileExpertSource: cannot determine page size for mapped-page release";
        release();
        return false;
    }
#endif
    std::atomic<int64_t> next_layer{0}, layers_done{0};
    std::atomic<uint64_t> copied{0};
    std::atomic<bool> failed{false};
    std::mutex fail_mu;
    const auto copy_t0 = std::chrono::steady_clock::now();
    std::string fail_msg;
    auto fail = [&](const std::string& m) {
        std::lock_guard<std::mutex> lock_(fail_mu);
        if (fail_msg.empty()) fail_msg = m;
        failed.store(true);
    };
    const bool direct = env.direct();
    auto worker = [&]() {
        for (;;) {
            const int64_t layer = next_layer.fetch_add(1);
            if (layer >= n_layers || failed.load()) return;
            const uint64_t blob_bytes = layer_blob_bytes[(size_t) layer];
            std::vector<BlobFill> batch;   // #286, unbuffered: 32 blobs' reads in flight at once, merged where near
            auto flush = [&]() {
                if (batch.empty()) return true;
                bool ok = env.read_direct(batch.data(), batch.size());
                for (size_t i = 0; !ok && i < batch.size(); ++i)
                    if (!env.copy_from_files(batch[i].layer, batch[i].e, batch[i].dst)) return false;
                copied.fetch_add(blob_bytes * (uint64_t) batch.size());
                batch.clear();
                return true;
            };
            if (!direct) {   // mapped reads: ask for the layer's blobs before copying them
                PairVec ahead;
                for (int64_t expert = 0; expert < n_expert; ++expert)
                    if (offsets[(size_t) layer * (size_t) n_expert + (size_t) expert] != kNo)
                        ahead.emplace_back((int32_t) layer, (int32_t) expert);
                env.advise(ahead.data(), (int64_t) ahead.size());
            }
            for (int64_t expert = 0; expert < n_expert; ++expert) {
                const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
                const uint64_t offset = offsets[index];
                if (offset == kNo) continue;
                if (offset > bytes || blob_bytes > bytes - offset) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                const auto* chunk_ptr = chunks.empty() ? nullptr : es::ComplementExchangeCore::chunk_of(chunks, offset);
                uint8_t* dst = chunks.empty() ? (uint8_t*) host + (size_t) offset
                                              : chunk_ptr->host + (size_t) (offset - chunk_ptr->start);
                if (direct) {
                    batch.push_back({0, layer, expert, dst});
                    if (batch.size() == 32 && !flush()) {
                        fail("FileExpertSource: an expert could not be read while building the cache complement");
                        return;
                    }
                    continue;
                }
                if (!env.copy_from_files(layer, expert, dst)) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                copied.fetch_add(blob_bytes);
            }
            if (!flush()) {
                fail("FileExpertSource: an expert could not be read while building the cache complement");
                return;
            }
#if !defined(_WIN32)
            // a copied layer's pages handed back; Windows leaves them to its memory manager, as upstream does
            if (!env.gguf_in_place()) {   // experts.bin; the GGUF in place leaves its pages to the OS
                const uint64_t layer_offset = env.layer_offset(layer);
                const uint64_t layer_bytes = blob_bytes * (uint64_t) n_expert;
                const uint64_t layer_end = layer_offset + layer_bytes;
                const uint64_t page = (uint64_t) page_size;
                const uint64_t advice_start = layer_offset - layer_offset % page;
                const uint64_t end_remainder = layer_end % page;
                const uint64_t extra = end_remainder == 0 ? 0 : page - end_remainder;
                const uint64_t advice_end = extra > env.mapped_bytes() - layer_end ? env.mapped_bytes() : layer_end + extra;
                if (advice_end > advice_start &&
                    madvise((void*) (env.base() + (size_t) advice_start), (size_t) (advice_end - advice_start),
                            MADV_DONTNEED) != 0) {
                    fail("FileExpertSource: madvise could not release mapped expert layer " + std::to_string(layer));
                    return;
                }
                if (posix_fadvise(env.fd(), (off_t) layer_offset, (off_t) layer_bytes, POSIX_FADV_DONTNEED) != 0) {
                    fail("FileExpertSource: posix_fadvise could not release expert layer " + std::to_string(layer));
                    return;
                }
            }
#endif
            const int64_t done = layers_done.fetch_add(1) + 1;
            if (done % 8 == 0 || done == n_layers)
                std::fprintf(stderr, "FileExpertSource: copied cache complement through layer %lld/%lld (%.2f GiB, %.0f s)\n",
                             (long long) done, (long long) n_layers, (double) copied.load() / 1073741824.0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - copy_t0).count());
        }
    };
    {
        const int threads = (int) std::max<int64_t>(1, std::min<int64_t>(6, n_layers));
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
    }
    std::fflush(stderr);
    if (failed.load()) {
        err = fail_msg;
        release();
        return false;
    }

    PinOutcome<Chunk> out;
    out.arena = arena;
    out.host = host;
    out.device = device;
    out.bytes = bytes;
    out.locked = locked;
    out.lock_off = lock_off;
    out.pinned = (pinned_ok || partial_pin > 0) && bytes > 0;
    out.pin_limit = pinned_ok ? bytes : partial_pin;
    out.partial = !pinned_ok && partial_pin > 0;
    out.offsets = std::move(offsets);
    out.chunks = std::move(chunks);
    // a budget keeps its own tail of the region; and the split stages' regions: the pairs the copy kept of them
    out.lent_slots = (lend ? n_slots - keep_from : budget_lent) + stage_lent;
    const bool pinned_flag = out.pinned;
    env.commit(std::move(out));
    std::fprintf(stderr, "FileExpertSource: %s cache complement ready: resident %.2f GiB, pinned %.2f GiB in %.0f s%s%s\n",
                 pinned_flag ? "mapped pinned" : "pageable resident",
                 (double) env.resident_bytes() / 1073741824.0, (double) env.pinned_bytes() / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count(),
                 note.empty() ? "" : "; ", note.c_str());
    const int64_t kept_lent = lend ? n_slots - keep_from : budget_lent;
    const int64_t lendable_all = lend ? n_slots - lend_from_slot : budget_lendable;   // 0: no lend region at all
    if (lendable_all > 0)
        std::fprintf(stderr, "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM "
                             "too%s\n", (long long) kept_lent, (long long) lendable_all,
                     kept_lent < lendable_all ? " (the others are read from the file when lent: not enough RAM for them)" : "");
    if (lendable_all > 0 && kept_lent < lendable_all) {
        // below full coverage the uncovered experts are read from the files during a long prompt, which routes
        // through nearly all of them, so the reads repeat (upstream 14d9d2e1, f780961c, #1389: 18% uncovered cost 26%
        // of the prompt speed on a gfx1100; short prompts barely touch them).  A warning, not a refusal.
        const long long lendable = (long long) lendable_all;
        const long long missing = lendable - (long long) kept_lent;
        std::fprintf(stderr, "FileExpertSource: WARNING: %lld of %lld lendable slots (%.0f%%) will read their experts "
                             "from the files during a long prompt; expect a slower prompt read on 50K+ token prompts "
                             "(one measurement: 18%% uncovered cost 26%%).  %s and restart; the line above should read "
                             "N of N\n",
                     missing, lendable, 100.0 * (double) missing / (double) std::max<long long>(1, lendable),
                     lend ? "Free RAM" : "Raise --resident-budget-gib (the lend region comes after the ranked experts)");
    }
    if (!stage_regions.empty()) {
        int64_t offered = 0;
        for (const auto& region : stage_regions) offered += (int64_t) region.size();
        std::fprintf(stderr, "FileExpertSource: the split stages lend %lld slots to the prompt path: %lld keep their "
                             "experts in RAM too (%.2f GiB)%s\n",
                     (long long) offered, (long long) stage_lent, (double) stage_lent_bytes / 1073741824.0,
                     stage_lent < offered ? " (the rest are read from the file when lent: not enough RAM for them)" : "");
    }
    if (!additional_gpu_pairs.empty()) {
        std::fprintf(stderr, "FileExpertSource: %zu verified additional-GPU experts remain on the mmap fallback\n",
                     additional_gpu_pairs.size());
    }
    std::fflush(stderr);
    return true;
}

// ============================================================================
// 5. The file tier's I/O: the GGUF map plan, a blob's read, the batched fills, the prefetch worker
// ============================================================================
//
// Same convention as section 4: `Env` is the owner's adapter over its private state.  A move of the former
// FileExpertSource bodies (open_gguf, copy_from_files, fill_many, io_worker).

/// One mapped file of the GGUF in place.
struct MappedFile {
    const uint8_t* base = nullptr;
    uint64_t bytes = 0;
    int fd = -1;
};

/// The (up to 3) file ranges of a blob: pointer in the mapping, size, descriptor and file offset, offset in the blob.
struct FileSpan {
    const uint8_t* p;
    uint64_t n;
    int fd;
    uint64_t off;
    uint64_t at;
};

/// `FileExpertSource::open_gguf`'s mapping: every file the layout names is opened and mapped once (`env.open_map`), and
/// each (layer, role) tensor gets its pointer, bytes per expert and file index.  `maps` keeps what was mapped even on
/// a failure (the owner's close() unmaps it).  `Layout`: n_layers, fmt[].up_off / down_off, bytes[], gguf_off[], gguf_file[].
/// `Env`: bool open_map(const std::string& path, MappedFile&, std::string& err).
template <class Layout, class Env>
inline bool map_gguf_roles(const Layout& lay, const std::string& gguf, int64_t n_layers, int64_t n_expert, Env& env,
                           std::vector<MappedFile>& maps, std::vector<std::string>& paths,
                           std::vector<const uint8_t*>& role_ptr, std::vector<uint64_t>& role_bytes,
                           std::vector<int>& role_file, std::string& err) {
    const size_t cut = gguf.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1);
    std::unordered_map<std::string, size_t> index;
    role_ptr.assign((size_t) (3 * n_layers), nullptr);
    role_bytes.assign((size_t) (3 * n_layers), 0);
    role_file.assign((size_t) (3 * n_layers), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        const auto& fm = lay.fmt[(size_t) l];
        const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, lay.bytes[(size_t) l] - fm.down_off};
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * l + r);
            const std::string path = lay.gguf_file.size() > i && !lay.gguf_file[i].empty() ? dir + lay.gguf_file[i]
                                                                                            : gguf;
            auto it = index.find(path);
            if (it == index.end()) {
                MappedFile m;
                if (!env.open_map(path, m, err)) return false;
                maps.push_back(m);
                paths.push_back(path);
                it = index.emplace(path, maps.size() - 1).first;
            }
            const MappedFile& m = maps[it->second];
            role_file[i] = (int) it->second;
            const uint64_t at = lay.gguf_off[i], bytes = per[r] * (uint64_t) n_expert;
            if (at > m.bytes || bytes > m.bytes - at) {   // check_experts_gguf proved it; the mapping must agree
                err = "FileExpertSource: an expert span runs past the end of " + path;
                return false;
            }
            role_ptr[i] = m.base + (size_t) at;
            role_bytes[i] = per[r];
        }
    }
    return true;
}

/// `FileExpertSource::copy_from_files`: a blob's bytes from the mapped file(s) into `dst` - one read of each role slice
/// (pread, through the I/O path's own descriptor when there is one) or a copy from the mapping.  `Env`:
///   int64_t n_layers(); int64_t n_expert(); bool direct(); bool read_one(layer, expert, dst);
///   bool io_stats(); IoStats& io(); DecodeGate& gate(); bool in_decode(); int spans(layer, expert, FileSpan*);
///   uint64_t resident(const uint8_t*, uint64_t); bool gguf(); const uint8_t* role_ptr(size_t i); uint64_t role_bytes(size_t i);
///   int role_fd(size_t i); uint64_t role_off(size_t i, const uint8_t* src); const uint8_t* mapped_blob(layer, expert);
///   uint64_t blob_bytes(layer).
template <class Env>
inline bool copy_blob_from_files(Env& env, int64_t layer, int64_t expert, uint8_t* dst) {
    constexpr auto rx = std::memory_order_relaxed;
    if (dst == nullptr || layer < 0 || expert < 0 || layer >= env.n_layers() || expert >= env.n_expert()) return false;
    if (env.direct()) {   // #286: from the drive; a failed read falls back to the mapping below
        if (env.read_one(layer, expert, dst)) return true;
    }
#if defined(__linux__)
    if (env.io_stats()) {   // what the page cache held of the blob (and, in the decode, for the gate)
        FileSpan sp[3];
        const int ns = env.spans(layer, expert, sp);
        for (int i = 0; i < ns; ++i) {
            const uint64_t res = env.resident(sp[i].p, sp[i].n);
            env.io().cached.fetch_add(res, rx);
            env.io().uncached.fetch_add(sp[i].n - res, rx);
            if (env.gate().on && env.in_decode()) {
                env.gate().c.fetch_add(res, rx);
                env.gate().u.fetch_add(sp[i].n - res, rx);
            }
        }
    }
#endif
    if (env.gguf()) {
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint64_t per = env.role_bytes(i);
            const uint8_t* src = env.role_ptr(i) + (size_t) ((uint64_t) expert * per);
#if !defined(_WIN32)
            // read, not copied from the mapping: a slice of megabytes in one request instead of a fault a page (the
            // resident copy of GLM-5.3-Flash's 88 GiB from the drive: 0.65 GB/s through the mapping, 2026-10-19)
            // with the I/O path on, through its own descriptor: POSIX_FADV_RANDOM reads exactly the slice, where the
            // mapping's descriptor would read ahead past it (and that read-ahead advice is the mapping's as well)
            const int fd = env.role_fd(i);
            if (fd >= 0) {
                uint64_t done = 0;
                while (done < per) {
                    const ssize_t n = ::pread(fd, dst + at + done, (size_t) (per - done),
                                              (off_t) (env.role_off(i, src) + done));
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
    const uint8_t* b = env.mapped_blob(layer, expert);
    if (b == nullptr) return false;
    std::memcpy(dst, b, (size_t) env.blob_bytes(layer));
    return true;
}

/// `FileExpertSource::fill_many`: the claimed buffers' blobs.  `Fill` (v, layer, e, dst).  `Env`:
///   bool direct(); bool read_direct(const Fill*, size_t); void publish(size_t v, int64_t layer, bool ok, double us);
///   bool fill(size_t v, int64_t layer, int64_t e, uint8_t* dst); bool decode(); void set_decode(bool); int fetch_threads().
template <class Env, class Fill>
inline void fill_many_run(Env& env, const std::vector<Fill>& todo) {
    if (todo.empty()) return;
    if (env.direct()) {
        // #286: overlapped batches - every role window of 16 blobs in flight at once; a big batch (the profile
        // fill) on up to 4 threads, a decode layer's few misses on this one
        std::atomic<size_t> next{0};
        auto work = [&] {
            for (size_t at; (at = next.fetch_add(16)) < todo.size();) {
                const size_t k = std::min<size_t>(16, todo.size() - at);
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = env.read_direct(todo.data() + at, k);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                for (size_t i = at; i < at + k; ++i) {
                    const Fill& f = todo[i];
                    // a failed batch: each blob again on its own (copy_from_files falls back to the mapping)
                    if (ok) env.publish(f.v, f.layer, true, us / (double) k);
                    else (void) env.fill(f.v, f.layer, f.e, f.dst);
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
    const bool dec = env.decode();   // the decode gate counts the reads of the threads a decode layer starts
    auto work = [&] {
        env.set_decode(dec);
        for (size_t i; (i = next.fetch_add(1)) < todo.size();)
            (void) env.fill(todo[i].v, todo[i].layer, todo[i].e, todo[i].dst);
    };
    const size_t nt = std::min<size_t>(todo.size(), (size_t) env.fetch_threads());
    std::vector<std::thread> th;
    for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

/// `FileExpertSource::io_worker`: an I/O thread takes a (layer, expert), the newest first, and skips it when its pages
/// are cached or it is already staged.  The GGUF in place reads the whole blob into a stage buffer (copy_from_files);
/// experts.bin reads what is not cached into a scratch buffer, so its pages are cached when the kernels read the
/// mapping.  `Env`: using Job (layer, expert, ahead); void name_thread(); bool pop(Job&); IoStats& io(); StageRing& ring();
///   int64_t n_expert(); bool held(size_t index); bool io_fill(); int spans(layer, expert, FileSpan*);
///   bool has_mark(); void mark(size_t index); uint64_t cached(layer, expert, uint64_t& total);
///   bool claim(int64_t key, size_t& v, bool& fill) (ring.mu held; ahead); bool copy(layer, expert, uint8_t*);
///   void add_read_bytes(uint64_t); uint64_t blob_bytes(layer); std::vector<uint8_t>& scratch().
template <class Env>
inline void io_worker_run(Env& env) {
    constexpr auto rx = std::memory_order_relaxed;
    env.name_thread();
    typename Env::Job job;
    auto& io = env.io();
    auto& ring = env.ring();
    while (env.pop(job)) {   // the newest first: it is the layer that comes next
        const int32_t layer = job.layer, expert = job.expert;
        const bool ahead = job.ahead;
        io.pf_jobs.fetch_add(1, rx);
        const size_t index = (size_t) layer * (size_t) env.n_expert() + (size_t) expert;
        if (env.held(index)) continue;
#if defined(__linux__)
        if (env.io_fill()) {
            std::vector<uint8_t>& scratch = env.scratch();
            FileSpan sp[3];
            const int ns = env.spans(layer, expert, sp);
            uint64_t got = 0;
            for (int i = 0; i < ns; ++i) {
                if (sp[i].fd < 0 || resident_sampled(sp[i].p, sp[i].n) >= sp[i].n) continue;
                if (scratch.size() < sp[i].n) scratch.resize((size_t) sp[i].n);
                const auto t0 = std::chrono::steady_clock::now();
                if (pread_full(sp[i].fd, scratch.data(), sp[i].n, sp[i].off)) {
                    io.pread_bytes.fetch_add(sp[i].n, rx);
                    io.pread_us.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(), rx);
                    io.pread_n.fetch_add(1, rx);
                    got += sp[i].n;
                }
            }
            if (got > 0) {
                io.pf_blobs.fetch_add(1, rx);
                io.pf_bytes.fetch_add(got, rx);
                if (env.has_mark() && ahead) env.mark(index);   // scored at the demand
            } else {
                io.pf_skips.fetch_add(1, rx);
            }
            continue;
        }
#endif
        uint64_t total = 0;
        if (env.cached(layer, expert, total) >= total) {
            io.pf_skips.fetch_add(1, rx);
            continue;
        }
        size_t v = 0;
        bool fill = false;
        uint8_t* dst = nullptr;
        {
            std::lock_guard<std::mutex> lk(ring.mu);
            if (ring.blob == 0) continue;
            const bool have = env.claim((int64_t) layer * env.n_expert() + expert, v, fill);
            if (have || !fill) continue;   // already staged or being read, or no buffer
            ring.pf[v] = ahead ? 1 : 0;
            dst = ring.buf[v].get();
        }
        const bool ok = env.copy(layer, expert, dst);
        io.pf_blobs.fetch_add(1, rx);
        if (ok) {
            env.add_read_bytes(env.blob_bytes(layer));
            io.pf_bytes.fetch_add(env.blob_bytes(layer), rx);
        }
        ring.release(v, ok, /*drop_pf=*/true);
    }
}

}  // namespace archi_own::file_expert_source_b70
