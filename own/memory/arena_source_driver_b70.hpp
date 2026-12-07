// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)

#pragma once

// M7-7 B3a: the host side of the arena expert source (src/core/expert_source.cpp) as header-only, engine-free code:
//   1. `build_layout_from_gguf`: the geometry validation of `expert_layout_from_gguf` (the model's tensors against the
//      requested geometry), with the layout, the GGUF model and the format probe behind a duck-typed `Env`
//   2. `arena_open_run`: the state machine of `ArenaExpertSource::open` - the size check, STRATA_ARENA_MMAP's read-only
//      map, the own pager (HostArenaPager through ArenaPagerBridge), the RAM / cgroup refusal and warning, the
//      PinnedArena (shared, registered, or host USM) with its bounds and cuts, the load, and the experts.bin write
// Every function is a move of the former expert_source.cpp body; nothing here changes what is mapped, read or written.
// The engine types (ExpertLayout, GgufModel, PinnedArena, LoadStats) never appear here: `Layout` and `Env` are
// duck-typed template parameters, the engine's calls are `Env` methods.

#include "expert_source_b70.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace archi_own::arena_source_driver_b70 {

namespace es = archi_own::expert_source_b70;

// ============================================================================
// 1. The expert layout of a GGUF model read in place
// ============================================================================

/// What the layout builder needs of one `blk.N.ffn_{gate,up,down}_exps.weight` tensor (the engine fills it).
struct TensorFacts {
    bool found = false;
    bool in_bounds = false;            ///< the tensor lies inside its shard
    uint64_t type = 0;
    std::vector<uint64_t> shape;       ///< GGUF order: dim 0 is the row
    uint64_t file_offset = 0;          ///< from the start of the file: the shard's data start plus the tensor's offset
    std::string file_name;             ///< the shard's file name, without its directory
};

/// The requested geometry is not empty (the check `expert_layout_from_gguf` makes before it opens the model).
inline bool layout_geometry_ok(const std::vector<int64_t>& moe_blocks, int64_t n_expert, int64_t n_embd, int64_t n_ff,
                               std::string& err) {
    if (moe_blocks.empty() || n_expert <= 0 || n_embd <= 0 || n_ff <= 0) {
        err = "experts from the GGUF: the geometry is empty";
        return false;
    }
    return true;
}

/// Builds the process-wide expert layout of a GGUF model: per MoE layer i (the model's block moe_blocks[i]) the gate /
/// up / down types, the blob, and the tensors' files and offsets.  `Layout` (default-constructible; native, n_layers,
/// n_expert, fmt[], offset[], bytes[], gguf_off[], gguf_file[], block, max_blob, total).  `Env`:
///   bool hadamard(); bool tensor(const std::string& name, TensorFacts&); uint64_t payload_bytes(const std::string& name);
///   bool native_fmt(int gate_type, int down_type, int64_t n_embd, int64_t n_ff, Fmt&, std::string& err, int up_type);
///   void set_layout(const Layout&).
/// May throw what the Env throws (the caller catches).
template <class Layout, class Env>
inline bool build_layout_from_gguf(Env& env, const std::vector<int64_t>& moe_blocks, int64_t n_expert, int64_t n_embd,
                                   int64_t n_ff, std::string& err) {
    static constexpr const char* roles[3] = {"gate", "up", "down"};
    if (env.hadamard()) {   // APR: hadamard.txt comes with a pack only
        err = "experts from the GGUF: its experts are Hadamard-folded (prism.hadamard); make a pack with "
              "tools/iq_pack.py";
        return false;
    }
    const int64_t n_layers = (int64_t) moe_blocks.size();
    Layout L;
    L.native = true;
    L.n_layers = n_layers;
    L.n_expert = n_expert;
    L.fmt.resize((size_t) n_layers);
    L.offset.assign((size_t) n_layers, 0);
    L.bytes.assign((size_t) n_layers, 0);
    L.gguf_off.assign((size_t) (3 * n_layers), 0);
    L.gguf_file.assign((size_t) (3 * n_layers), std::string());
    L.block = moe_blocks;
    L.max_blob = 0;
    uint64_t at = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        TensorFacts t[3];
        std::string names[3];
        for (int r = 0; r < 3; ++r) {
            const std::string& name = names[r] = "blk." + std::to_string(moe_blocks[(size_t) l]) + ".ffn_" + roles[r] +
                                                 "_exps.weight";
            if (!env.tensor(name, t[r])) t[r].found = false;
            const uint64_t cols = (uint64_t) (r < 2 ? n_embd : n_ff), rows = (uint64_t) (r < 2 ? n_ff : n_embd);
            if (!t[r].found || t[r].shape.size() != 3 || t[r].shape[0] != cols || t[r].shape[1] != rows ||
                t[r].shape[2] != (uint64_t) n_expert) {
                err = "experts from the GGUF: " + name + " is missing or not [" + std::to_string(cols) + ", " +
                      std::to_string(rows) + ", " + std::to_string(n_expert) + "]";
                return false;
            }
            if (!t[r].in_bounds) {
                err = "experts from the GGUF: " + name + " runs past the end of its file (a truncated shard?)";
                return false;
            }
        }
        // gate and up may differ in type (native_mixed_gu), as long as they read the same activation
        auto& f = L.fmt[(size_t) l];
        if (!env.native_fmt((int) t[0].type, (int) t[2].type, n_embd, n_ff, f, err, (int) t[1].type)) {
            std::string where = "experts from the GGUF: block ";
            where += std::to_string(moe_blocks[(size_t) l]);
            where += ": ";
            err.insert(0, where);
            return false;
        }
        const uint64_t per[3] = {f.up_off, f.up_row * (uint64_t) n_ff, f.bytes - f.down_off};
        for (int r = 0; r < 3; ++r) {
            if (env.payload_bytes(names[r]) != per[r] * (uint64_t) n_expert) {
                err = "experts from the GGUF: block " + std::to_string(moe_blocks[(size_t) l]) + "'s " + roles[r] +
                      " tensor is not " + std::to_string(per[r]) + " B per expert";
                return false;
            }
            L.gguf_off[(size_t) (3 * l + r)] = t[r].file_offset;
            L.gguf_file[(size_t) (3 * l + r)] = t[r].file_name;
        }
        L.offset[(size_t) l] = at;
        L.bytes[(size_t) l] = f.bytes;
        L.max_blob = std::max<uint64_t>(L.max_blob, f.bytes);
        at += (uint64_t) f.bytes * (uint64_t) n_expert;
    }
    L.total = at;
    env.set_layout(L);
    return true;
}

// ============================================================================
// 2. ArenaExpertSource::open
// ============================================================================

/// The inputs of `arena_open_run`.  The three switches are the environment's (read once by the owner).
struct ArenaOpenArgs {
    std::string pack_dir, path, gguf, shared_arena_file;
    int64_t n_layers = 0, n_expert = 0;
    int threads = 0;
    bool arena_mmap = false;      ///< STRATA_ARENA_MMAP=1 (not on Windows)
    bool own_pager_on = true;     ///< STRATA_ARENA_OWN_PAGER is not 0
    bool host_usm = false;        ///< STRATA_ARENA_HOST_USM=1
};

/// What a successful open hands the owner (it assigns its members from this).
struct ArenaOpened {
    bool from_gguf = false;
    bool touch_ram_warning = false;   ///< `ram_warning` replaces the owner's (set once the open got past the map path)
    std::string ram_warning, note;
    void* map = nullptr;              ///< STRATA_ARENA_MMAP's read-only mapping
    uint64_t map_bytes = 0;
    void* own_pager = nullptr;        ///< an ArenaPagerBridge
    void* arena = nullptr;            ///< the PinnedArena
    const uint8_t* base = nullptr;
    uint64_t pinned_bytes = 0, slice_bytes = 0;
    std::vector<const uint8_t*> dev_slice;
    int64_t blobs = 0, n_expert = 0;
    double gib_per_s = 0.0, load_seconds = 0.0, load_read_s = 0.0, load_copy_s = 0.0;
};

/// `Layout`: n_layers, n_expert, max_blob, total, native, gguf_off, layer_offset(l), blob_bytes(l), blob_offset(l, e).
/// `Env`:
///   using Stats (ok, error, bytes, layers, seconds, read_seconds, copy_seconds, gib_per_second());
///   bool pack_hash(uint64_t& hash, std::string& err);   // the shared arena's pack hash
///   void* new_arena(bytes, bounds, blob_align, host_usm, cuts, shared_file, pack_hash);   // PinnedArena, may throw
///   void* new_arena_usm(bytes, bounds, blob_align);                                         // host USM, may throw
///   bool arena_valid(void*); void delete_arena(void*); uint8_t* arena_at(void*, uint64_t); const uint8_t* arena_data(void*);
///   bool begin_shared_population(void*); void publish_shared(void*);
///   uint64_t registered_bytes(void*); uint64_t slice_bytes(void*); bool has_layer_base(void*);
///   std::vector<uint64_t> slice_starts(void*); std::string arena_note(void*); bool device_pointer(void**, void*);
///   Stats load(void* arena, bool from_gguf, const std::vector<uint8_t*>& layer_dst, loff, lbytes, threads).
template <class Layout, class Env>
inline bool arena_open_run(Env& env, const Layout& lay, const ArenaOpenArgs& a, ArenaOpened& r, std::string& err) {
    const std::string& path = a.path;
    const int64_t n_layers = a.n_layers, n_expert = a.n_expert;
    if (lay.n_layers != n_layers || lay.n_expert != n_expert) {
        err = "ArenaExpertSource: the expert layout was loaded for a different geometry";
        return false;
    }
    const int64_t blob = (int64_t) lay.max_blob;
    const uint64_t want = lay.total;

    // plan v0.3 P6: no experts.bin in a native pack -> the experts come straight from the GGUF
    const bool from_gguf = !std::ifstream(path, std::ios::binary) && lay.native && !lay.gguf_off.empty() && !a.gguf.empty();
    r.from_gguf = from_gguf;
    // SIZE CHECK BEFORE THE ALLOCATION, not after.  A wrong pack should name the two numbers rather than spend
    // 34 GB and a minute of loading first.
    if (!from_gguf) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "ArenaExpertSource: cannot open " + path; return false; }
        const uint64_t got = (uint64_t) f.tellg();
        if (got != want && got != want + (uint64_t) blob) {   // + one blob: STRATA_ARENA_MMAP's padded file
            char buf[400];
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: %s is %llu B but %lld layers x %lld experts (blobs up to %lld B) "
                          "make %llu B - this is not the pack this geometry came from",
                          path.c_str(), (unsigned long long) got, (long long) n_layers, (long long) n_expert,
                          (long long) blob, (unsigned long long) want);
            err = buf;
            return false;
        }
    }

    // STRATA_ARENA_MMAP=1 (a small-RAM machine whose GPUs hold most experts): the arena is the pack's experts.bin
    // mapped READ-ONLY - not locked, not pinned.  The page cache keeps what the CPU pool and the prompt path
    // actually read (the experts no VRAM cache holds) and gives back the rest under memory pressure; a page
    // dropped is re-read from the file, so a result never depends on what is resident.  The GPUs then get no
    // mapped alias: run with --pcie-frac 0.  The first start writes experts.bin (arena layout, padded by one blob
    // so a whole-slot copy may start at any expert), later ones map it.
#if defined(_WIN32)
    const bool arena_mmap = false;   // POSIX mmap/madvise: Linux only for now
#else
    const bool arena_mmap = a.arena_mmap;
    if (arena_mmap) {
        const uint64_t file_bytes = want + (uint64_t) blob;
        uint64_t have = 0;
        {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (f) have = (uint64_t) f.tellg();
        }
        if (have == file_bytes) {
            const int fd = ::open(path.c_str(), O_RDONLY);
            void* v = fd >= 0 ? mmap(nullptr, (size_t) file_bytes, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
            if (fd >= 0) ::close(fd);
            if (v == MAP_FAILED) { err = "ArenaExpertSource: mmap of " + path + " failed"; return false; }
            r.map = v;
            r.map_bytes = file_bytes;
            r.base = (const uint8_t*) v;
            r.blobs = n_layers * n_expert;
            r.n_expert = n_expert;
            r.note = "mapped read-only from " + path + " (STRATA_ARENA_MMAP: not locked, not pinned)";
            return true;
        }
    }
#endif
    // #633: THE RAM BEFORE THE ALLOCATION.  On Linux the arena is an anonymous mapping that succeeds whatever the host
    // has; its pages are committed as the load writes them, so a container whose memory limit is below the arena was
    // killed by the OOM killer part-way through the load, without a message.  A hard cgroup limit below it is
    // certain to end that way: refused, with the numbers.  Less RAM available than the arena (another program, an
    // engine still exiting) is only a warning - the OS may make room - per the recommend-not-force rule.
    r.touch_ram_warning = true;
    // M3-1: the arena as archi_own::HostArenaPager's read-only mapping (no copy into anonymous memory); the hottest
    // non-VRAM ranges are locked later by apply_host_pin_budget.  STRATA_ARENA_OWN_PAGER=0 keeps the PinnedArena.
    if (!from_gguf && a.shared_arena_file.empty() && !a.host_usm && a.own_pager_on) {
        if (!std::filesystem::exists(path)) { err = "ArenaExpertSource: cannot open " + path; return false; }
        const es::LayoutView view{
            const_cast<Layout*>(&lay),
            lay.n_layers,
            lay.n_expert,
            lay.max_blob,
            [](void* c, int64_t l, int64_t e) -> uint64_t { return static_cast<const Layout*>(c)->blob_offset(l, e); },
            [](void* c, int64_t l) -> uint64_t { return static_cast<const Layout*>(c)->blob_bytes(l); },
        };
        auto* bridge = new es::ArenaPagerBridge();
        std::string perr;
        if (!bridge->open(path, want, view, perr)) {
            delete bridge;
            err = "ArenaExpertSource: " + perr;
            return false;
        }
        const double secs = bridge->open_seconds();
        r.own_pager = bridge;
        r.base = bridge->base();
        r.blobs = n_layers * n_expert;
        r.n_expert = n_expert;
        r.load_seconds = secs;
        r.gib_per_s = secs > 0.0 ? (double) bridge->mapped_bytes() / 1073741824.0 / secs : 0.0;
        r.note = "own-pager: " + path + " mapped read-only (not copied, not registered; STRATA_ARENA_OWN_PAGER=0 for the PinnedArena)";
        return true;
    }
    // (a shared arena, --shared-expert-arena, may already be in RAM for another engine: not checked)
    if (es::HostMemory hm; a.shared_arena_file.empty() && es::host_available_memory(hm)) {
        const uint64_t need = want + (uint64_t) blob;
        const double gib = 1073741824.0;
        char buf[512];
        if (hm.cgroup_limit < need) {
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: the expert arena needs %.2f GiB of RAM but this process's memory limit "
                          "(cgroup memory.max / memory.limit_in_bytes) is %.2f GiB: it would be killed while loading. "
                          "Raise the container's limit, or run with less RAM: --mmap-experts with "
                          "--resident-budget-gib N keeps only the hottest experts in RAM",
                          (double) need / gib, (double) hm.cgroup_limit / gib);
            err = buf;
            return false;
        }
        if (hm.available < need) {
            std::snprintf(buf, sizeof buf,
                          "the expert arena needs %.2f GiB of RAM but %.2f GiB is available (%.2f GiB short): the load "
                          "may swap or be stopped by the OS. Close other programs (or wait for an engine that is "
                          "still exiting), or run with less RAM: --mmap-experts with --resident-budget-gib N",
                          (double) need / gib, (double) hm.available / gib, (double) (need - hm.available) / gib);
            r.ram_warning = buf;
        }
    }

    // The registrations for device copies end at expert starts, so no expert straddles two: a layer larger than the
    // device's largest allocation is cut inside (IQ3_XXS's on the RX 9060 XT; a copy across two registrations failed
    // there with an invalid value).  The arena is one blob longer than the file: a copy of a whole VRAM slot (the
    // largest blob) may then start at any expert.
    std::vector<uint64_t> bounds, loff, lbytes, cuts;
    for (int64_t l = 0; l < n_layers; ++l) {
        bounds.push_back(lay.layer_offset(l));
        loff.push_back(lay.layer_offset(l));
        lbytes.push_back(lay.blob_bytes(l) * (uint64_t) n_expert);
        for (int64_t e = 0; e < n_expert; ++e) cuts.push_back(lay.blob_offset(l, e));
    }
    bounds.push_back(want);
    cuts.push_back(want);
    // STRATA_ARENA_HOST_USM=1: every layer in its own host USM block, which GPU kernels can read (the PCIe share).
    // Without it the one registered mapping, moved into host USM later only when the measured split reads experts
    // over PCIe and the runtime's registration is for copies only (Level Zero's): make_kernel_readable.
    const bool host_usm = a.host_usm;
    if (!a.shared_arena_file.empty() && host_usm) {
        err = "shared arena cannot use layer-separated host USM"; return false;
    }
    uint64_t pack_hash = 0;
    if (!a.shared_arena_file.empty() && !env.pack_hash(pack_hash, err)) return false;
    void* arena = nullptr;
    try {
        arena = env.new_arena(want + (uint64_t) blob, bounds, (uint64_t) blob, host_usm, cuts, a.shared_arena_file,
                              pack_hash);
    } catch (const std::exception& e) {
        // a runtime without the registration (intel/llvm's CUDA adapter has no urUSMImportExp) takes host USM
        if (!a.shared_arena_file.empty() || host_usm) {
            err = std::string("ArenaExpertSource: ") + e.what();
            return false;
        }
        std::fprintf(stderr, "architec: %s; the expert arena takes host USM instead\n", e.what());
        try {
            arena = env.new_arena_usm(want + (uint64_t) blob, bounds, (uint64_t) blob);
        } catch (const std::exception& e2) {
            err = std::string("ArenaExpertSource: ") + e.what() + "; host USM: " + e2.what();
            return false;
        }
    }
    if (!env.arena_valid(arena)) {
        env.delete_arena(arena);
        err = "ArenaExpertSource: the arena could not be reserved (" + std::to_string(want) + " B)";
        return false;
    }
    std::vector<uint8_t*> ldst;
    ldst.reserve((size_t) n_layers);
    for (int64_t l = 0; l < n_layers; ++l) ldst.push_back(env.arena_at(arena, lay.layer_offset(l)));
    typename Env::Stats st;
    try {
        if (env.begin_shared_population(arena)) {
            st = env.load(arena, from_gguf, ldst, loff, lbytes, a.threads);
            if (st.ok && st.bytes == want) env.publish_shared(arena);
        } else { st.bytes = want; st.layers = (uint64_t) n_layers; }
    } catch (const std::exception& e) {
        env.delete_arena(arena); err = std::string("ArenaExpertSource: ") + e.what(); return false;
    }
    if (!st.ok) {
        env.delete_arena(arena);
        err = "ArenaExpertSource: the expert load was refused: " + (st.error.empty() ? std::string("unknown") : st.error);
        return false;
    }
    if (st.bytes != want) {
        env.delete_arena(arena);
        err = "ArenaExpertSource: the load read " + std::to_string(st.bytes) + " B of " + std::to_string(want);
        return false;
    }
    // the first start: write experts.bin for the mapped starts after this one - only when the drive has room for it
    // and 2 GiB more (a full drive fails other writes too); otherwise this start says so and runs pinned as before
    std::error_code space_ec;
    const uint64_t free_disk = arena_mmap && from_gguf ? (uint64_t) std::filesystem::space(
        std::filesystem::path(path).parent_path(), space_ec).available : 0;
    const bool room = !space_ec && free_disk >= want + (uint64_t) blob + (2ull << 30);
    if (arena_mmap && from_gguf && !room)
        std::fprintf(stderr, "architec generate: STRATA_ARENA_MMAP: NOT writing %s - %.1f GiB free on that drive, it needs "
                             "%.1f GiB plus 2 GiB to spare; this start keeps the arena in RAM\n", path.c_str(),
                     (double) free_disk / 1073741824.0, (double) (want + (uint64_t) blob) / 1073741824.0);
    if (arena_mmap && from_gguf && room) {
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        bool ok = f != nullptr && std::fwrite(env.arena_data(arena), 1, (size_t) want, f) == (size_t) want;
        if (ok) {
            std::vector<uint8_t> pad((size_t) blob, 0);
            ok = std::fwrite(pad.data(), 1, pad.size(), f) == pad.size();
        }
        if (f) ok = std::fclose(f) == 0 && ok;
        if (ok) ok = std::rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) std::remove(tmp.c_str());
        std::fprintf(stderr, "architec generate: STRATA_ARENA_MMAP: %s %s (the next start maps it)\n",
                     ok ? "wrote" : "could NOT write", path.c_str());
    }
    r.arena = arena;
    r.base = env.arena_data(arena);
    r.pinned_bytes = env.registered_bytes(arena);
    // plan v0.3 P6: device aliases of the mapped registration, for the PCIe share of the misses
    r.slice_bytes = env.slice_bytes(arena);
    // Windows: CUDA gives registered memory a device address of its own, not the host's (the RTX 3050 Laptop read the
    // host address and faulted), so a registration there is for copies only, as Level Zero's: make_kernel_readable
    // moves the arena into host USM when the PCIe share needs it.  Host USM is the same address on both sides.
#if defined(_WIN32)
    if (env.registered_bytes(arena) > 0 && env.has_layer_base(arena)) {
#else
    if (env.registered_bytes(arena) > 0) {
#endif
        std::vector<uint64_t> starts = r.slice_bytes > 0 ? env.slice_starts(arena) : std::vector<uint64_t>{0};
        for (uint64_t off : starts) {
            void* d = nullptr;
            if (!env.device_pointer(&d, (void*) env.arena_at(arena, off))) {
                r.dev_slice.clear();
                break;
            }
            r.dev_slice.push_back((const uint8_t*) d);
        }
    }
    r.blobs = n_layers * n_expert;
    r.n_expert = n_expert;
    r.note = env.arena_note(arena);
    r.gib_per_s = st.gib_per_second();
    r.load_seconds = st.seconds;
    r.load_read_s = st.read_seconds;
    r.load_copy_s = st.copy_seconds;
    return true;
}

}  // namespace archi_own::arena_source_driver_b70
