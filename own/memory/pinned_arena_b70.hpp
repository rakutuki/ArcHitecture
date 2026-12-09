// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/pinned_arena_b70.hpp - ArcHitecture M7-6 (B4a): the host side of the expert arena (src/core/pinned.cpp)
// as MIT code.  Header only, C++20, no strata/ include; every GPU / SYCL / runtime step arrives through a small
// function-pointer Ops struct (`void* ctx` first), so the engine file keeps only the registrations.
//
//   1. FNV-1a 64 and the device-copy piece planner (where a registration may end)
//   2. Transparent huge pages policy (Linux: /proc/buddyinfo, /sys/.../enabled; Windows has none)
//   3. The private anonymous mapping and the shared backing-file view (VirtualAlloc/MapViewOfFile | mmap)
//   4. The shared arena's file: lock, header, population record, positioned I/O
//   5. The private mapping's move into per-layer host blocks (`move_layers_to_host_usm`)
//   6. The multi-threaded expert loader (`load_experts_ranges`) and the registration read-back probe
//   7. The host -> device stream bandwidth loop
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <cerrno>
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
#  ifndef NOGDI
#    define NOGDI
#  endif
#  include <windows.h>
#  include <io.h>
#  pragma pop_macro("ERROR")
#  pragma pop_macro("far")
#  pragma pop_macro("near")
#else
#  include <sys/file.h>
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace archi_own::pinned_arena_b70 {

inline constexpr uint64_t kHugePage = 2ull << 20;
inline constexpr uint64_t kArenaHeaderBytes = 4096;
inline constexpr uint64_t kFnvBasis = 1469598103934665603ull;

// ---- 1. hashing and the registration pieces ---------------------------------------------------------------------

inline uint64_t fnv1a64(const uint8_t* p, uint64_t n, uint64_t seed = kFnvBasis) {
    for (uint64_t i = 0; i < n; ++i) { seed ^= p[i]; seed *= 1099511628211ull; }
    return seed;
}

/// The (offset, length) pieces a mapping of `bytes` is registered in for device copies: none longer than `limit` (the
/// device's largest allocation), each ending at the last of `cuts` (a layer's start, so no expert crosses two
/// registrations) that keeps it within the limit - or at the limit when no cut does.  `cuts` empty: every `limit`.
inline std::vector<std::pair<uint64_t, uint64_t>> plan_pieces(uint64_t bytes, const std::vector<uint64_t>& cuts,
                                                             uint64_t limit) {
    std::vector<uint64_t> ends, c;
    for (uint64_t x : cuts)
        if (x > 0 && x < bytes) c.push_back(x);
    c.push_back(bytes);
    for (uint64_t start = 0; start < bytes;) {
        size_t i = 0;
        while (i < c.size() && c[i] <= start) ++i;
        uint64_t prev = start;
        while (i < c.size() && c[i] - start <= limit) prev = c[i++];
        const uint64_t end = prev > start ? prev : std::min(bytes, start + limit);
        ends.push_back(end);
        start = end;
    }
    std::vector<std::pair<uint64_t, uint64_t>> pieces;
    uint64_t start = 0;
    for (uint64_t end : ends) {
        pieces.emplace_back(start, end - start);
        start = end;
    }
    return pieces;
}

// ---- 2. transparent huge pages (Linux only: Windows has none) ---------------------------------------------------

/// Bytes in free blocks of 2 MiB or more (/proc/buddyinfo, order >= 9): what MADV_HUGEPAGE gets without compaction.
inline uint64_t free_huge_bytes() {
    uint64_t total = 0;
    if (std::FILE* f = std::fopen("/proc/buddyinfo", "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            const char* z = std::strstr(line, "zone");
            if (z == nullptr) continue;
            const char* q = z + 4;
            while (*q == ' ') ++q;
            while (*q != '\0' && *q != ' ') ++q;   // the zone's name
            unsigned long long c[11] = {0};
            int n = 0;
            for (; n < 11; ++n) {
                char* e = nullptr;
                const unsigned long long v = std::strtoull(q, &e, 10);
                if (e == q) break;
                c[n] = v;
                q = e;
            }
            for (int o = 9; o < n; ++o) total += c[o] * (4096ull << o);
        }
        std::fclose(f);
    }
    return total;
}

/// Why MADV_HUGEPAGE should not be asked for (an empty string: ask).  Upstream #771: with THP "always" the kernel
/// backs a mapping with huge pages anyway and an extra madvise only adds direct reclaim; upstream 6b395578: with
/// defrag "madvise" and under half the arena in free 2 MiB blocks every fault compacts, minutes per GiB.
/// ARCHI_NO_ARENA_THP=1 skips it anywhere, ARCHI_ARENA_THP=1 asks for it anyway.
inline std::string thp_request_skipped(uint64_t bytes) {
    if (archi::env::get("ARCHI_NO_ARENA_THP") != nullptr) return "transparent huge pages skipped (ARCHI_NO_ARENA_THP)";
    std::string mode;
    if (std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r")) {
        char line[128] = {0};
        if (std::fgets(line, sizeof line, f) != nullptr) {
            const char* open = std::strchr(line, '[');
            const char* close = open ? std::strchr(open, ']') : nullptr;
            if (open && close) mode.assign(open + 1, close);
        }
        std::fclose(f);
    }
    if (mode == "always")
        return "transparent huge pages are on for every mapping (THP always): MADV_HUGEPAGE not requested";
    if (archi::env::get("ARCHI_ARENA_THP") == nullptr) {
        const uint64_t free_huge = free_huge_bytes();
        if (free_huge < bytes / 2) {
            std::string why = "transparent huge pages NOT requested: only " + std::to_string(free_huge >> 30) +
                              " GiB of free 2 MiB blocks for a " + std::to_string(bytes >> 30) +
                              " GiB arena, compaction would stall the load (ARCHI_ARENA_THP=1 requests them anyway)";
            std::fprintf(stderr, "architec: expert arena: %s\n", why.c_str());   // now: the load that follows can be long
            return why;
        }
    }
    return std::string();
}

// ---- 3. the mappings --------------------------------------------------------------------------------------------

inline void* align_to_huge(void* p) {
    return (void*) (((uintptr_t) p + kHugePage - 1) & ~(uintptr_t) (kHugePage - 1));
}

/// A private anonymous mapping of `bytes`.  Windows: committed against the page file up front (4 KB pages, there is
/// no MAP_NORESERVE).  Linux: over-mapped by one huge page so `base` starts on a 2 MB boundary and THP can back it
/// from the first byte.  False with `err` (the engine's message) when the OS refuses.
inline bool map_private(uint64_t bytes, void*& map, size_t& map_bytes, void*& base, std::string& err) {
#if defined(_WIN32)
    map_bytes = (size_t) bytes;
    map = VirtualAlloc(nullptr, map_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (map == nullptr) {
        err = "VirtualAlloc of the expert arena failed for " + std::to_string(bytes) + " bytes (error " +
              std::to_string(GetLastError()) + ")";
        return false;
    }
    base = map;
#else
    map_bytes = (size_t) bytes + kHugePage;
    map = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (map == MAP_FAILED) {
        map = nullptr;
        err = "mmap of the expert arena failed for " + std::to_string(bytes) + " bytes";
        return false;
    }
    base = align_to_huge(map);
#endif
    return true;
}

/// MADV_HUGEPAGE on `[base, base + bytes)`; false on Windows (no THP) and when the kernel refuses.
inline bool advise_hugepage(void* base, uint64_t bytes) {
#if defined(_WIN32)
    (void) base; (void) bytes;
    return false;
#else
    return madvise(base, (size_t) bytes, MADV_HUGEPAGE) == 0;
#endif
}

/// Drops a mapping (a shared file's view, or a private region); leaves the pointers to the caller.
inline void unmap_region(void* map, size_t map_bytes, bool file_view) {
    if (map == nullptr) return;
#if defined(_WIN32)
    (void) map_bytes;
    if (file_view) UnmapViewOfFile(map);
    else VirtualFree(map, 0, MEM_RELEASE);
#else
    (void) file_view;
    munmap(map, map_bytes);
#endif
}

/// Gives a moved layer's whole pages `[a, b)` back to the system (MADV_DONTNEED on a private mapping drops them;
/// Windows decommits, never from a file view).
inline void release_pages(uintptr_t a, uintptr_t b, bool file_view) {
    if (b <= a) return;
#if defined(_WIN32)
    if (!file_view) VirtualFree((void*) a, (size_t) (b - a), MEM_DECOMMIT);
#else
    (void) file_view;
    madvise((void*) a, (size_t) (b - a), MADV_DONTNEED);
#endif
}

// ---- 4. the shared arena's backing file -------------------------------------------------------------------------

struct SharedArenaHeader {
    char magic[16] = "STRATA-ARENA-V1";
    uint32_t version = 1, header_bytes = (uint32_t) kArenaHeaderBytes;
    uint64_t arena_bytes = 0, pack_hash = 0;
    uint64_t reserved[4] = {};   // reserved[0]: durable population completion
};

#if defined(_WIN32)
// The backing file is a CRT descriptor, as on Linux; its handle does the locking, the mapping and the positioned I/O.
inline HANDLE os_handle(int fd) { return (HANDLE) _get_osfhandle(fd); }
inline int open_file(const std::string& path) {
    return _open(path.c_str(), _O_RDWR | _O_CREAT | _O_BINARY | _O_NOINHERIT, _S_IREAD | _S_IWRITE);
}
inline bool try_lock(int fd) {
    OVERLAPPED ov{};
    return LockFileEx(os_handle(fd), LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, MAXDWORD, MAXDWORD, &ov);
}
inline bool lock_busy() { return GetLastError() == ERROR_LOCK_VIOLATION; }
inline void unlock(int fd) {
    OVERLAPPED ov{};
    UnlockFileEx(os_handle(fd), 0, MAXDWORD, MAXDWORD, &ov);
}
inline bool pread_all(int fd, void* p, uint64_t n, uint64_t off) {
    OVERLAPPED ov{};
    ov.Offset = (DWORD) off;
    ov.OffsetHigh = (DWORD) (off >> 32);
    DWORD got = 0;
    return ReadFile(os_handle(fd), p, (DWORD) n, &got, &ov) && got == n;
}
inline bool pwrite_all(int fd, const void* p, uint64_t n, uint64_t off) {
    OVERLAPPED ov{};
    ov.Offset = (DWORD) off;
    ov.OffsetHigh = (DWORD) (off >> 32);
    DWORD put = 0;
    return WriteFile(os_handle(fd), p, (DWORD) n, &put, &ov) && put == n;
}
inline bool sync_file(int fd) { return FlushFileBuffers(os_handle(fd)) != 0; }
inline bool file_bytes(int fd, uint64_t& size) {
    struct _stat64 st{};
    if (_fstat64(fd, &st) != 0) return false;
    size = (uint64_t) st.st_size;
    return true;
}
inline bool resize_file(int fd, uint64_t size) { return _chsize_s(fd, (long long) size) == 0; }
inline void close_file(int fd) { _close(fd); }
#else
inline int open_file(const std::string& path) { return open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600); }
inline bool try_lock(int fd) { return flock(fd, LOCK_EX | LOCK_NB) == 0; }
inline bool lock_busy() { return errno == EWOULDBLOCK || errno == EINTR; }
inline void unlock(int fd) { flock(fd, LOCK_UN); }
inline bool pread_all(int fd, void* p, uint64_t n, uint64_t off) { return pread(fd, p, n, (off_t) off) == (ssize_t) n; }
inline bool pwrite_all(int fd, const void* p, uint64_t n, uint64_t off) {
    return pwrite(fd, p, n, (off_t) off) == (ssize_t) n;
}
inline bool sync_file(int fd) { return fdatasync(fd) == 0; }
inline bool file_bytes(int fd, uint64_t& size) {
    struct stat st{};
    if (fstat(fd, &st) != 0) return false;
    size = (uint64_t) st.st_size;
    return true;
}
inline bool resize_file(int fd, uint64_t size) { return ftruncate(fd, (off_t) size) == 0; }
inline void close_file(int fd) { ::close(fd); }
#endif

/// The population lock, retried for 120 s.  nullptr: held; otherwise the engine's error message.
inline const char* arena_lock(int fd) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (!try_lock(fd)) {
        if (!lock_busy()) return "shared arena: file lock failed";
        if (std::chrono::steady_clock::now() >= end) return "shared arena: population lock timed out";
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return nullptr;
}

/// What the locked backing file holds.  `fatal` set: the caller throws it.  `incompatible`: `note` says why - the
/// caller unlocks, closes and leaves the arena unmapped.  Otherwise the file is a fresh header or a matching one.
struct SharedInspect {
    const char* fatal = nullptr;
    bool incompatible = false;
    std::string note;
};

inline SharedInspect inspect_shared(int fd, uint64_t bytes, uint64_t pack_hash) {
    SharedInspect r;
    uint64_t file_size = 0;
    if (!file_bytes(fd, file_size)) { r.fatal = "shared arena: cannot size backing file"; return r; }
    SharedArenaHeader hdr;
    if (file_size == 0) {
        hdr.arena_bytes = bytes;
        hdr.pack_hash = pack_hash;
        if (!resize_file(fd, bytes + kArenaHeaderBytes) || !pwrite_all(fd, &hdr, sizeof hdr, 0) || !sync_file(fd))
            r.fatal = "shared arena: cannot initialize header";
        return r;
    }
    if (file_size != bytes + kArenaHeaderBytes) {
        r.note = "shared arena: file size differs from expected arena size";
    } else if (!pread_all(fd, &hdr, sizeof hdr, 0) || std::memcmp(hdr.magic, "STRATA-ARENA-V1", 16) != 0 ||
               hdr.version != 1 || hdr.header_bytes != kArenaHeaderBytes || hdr.arena_bytes != bytes) {
        r.note = "shared arena: incompatible header";
    } else if (hdr.pack_hash != pack_hash) {
        r.note = "shared arena: pack hash mismatch";
    }
    r.incompatible = !r.note.empty();
    return r;
}

/// The file mapped as the arena: the header is mapped with it and the arena starts 4 KiB in (a Windows view starts
/// at the 64 KiB allocation granularity); Linux reserves the address range first so file offset 4096 can still start
/// at a 2 MiB-aligned address.  False with `err`; on Linux a failed file mapping leaves `map` set (the caller unmaps).
inline bool map_shared(int fd, uint64_t bytes, void*& map, size_t& map_bytes, void*& base, std::string& err) {
#if defined(_WIN32)
    HANDLE mapping = CreateFileMappingW(os_handle(fd), nullptr, PAGE_READWRITE, 0, 0, nullptr);
    if (mapping == nullptr) { err = "shared arena: mapping failed"; return false; }
    map_bytes = (size_t) (bytes + kArenaHeaderBytes);
    map = MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, map_bytes);
    CloseHandle(mapping);   // the view keeps the mapping object
    if (map == nullptr) { err = "shared arena: mapping failed"; return false; }
    base = (uint8_t*) map + kArenaHeaderBytes;
#else
    map_bytes = (size_t) bytes + kHugePage;
    map = mmap(nullptr, map_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (map == MAP_FAILED) { map = nullptr; err = "shared arena: address reservation failed"; return false; }
    base = align_to_huge(map);
    if (mmap(base, (size_t) bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, (off_t) kArenaHeaderBytes) ==
        MAP_FAILED) {
        base = nullptr;
        err = "shared arena: mapping failed";
        return false;
    }
#endif
    return true;
}

/// The population record: 1 complete, 0 not yet, -1 unreadable.
inline int population_state(int fd) {
    SharedArenaHeader hdr;
    if (!pread_all(fd, &hdr, sizeof hdr, 0)) return -1;
    return hdr.reserved[0] == 1 ? 1 : 0;
}

/// The complete body reaches storage, then the completion record does, so no other process sees one without the other.
/// nullptr: published; otherwise the engine's error message.
inline const char* publish_population(int fd, void* base, uint64_t capacity) {
#if defined(_WIN32)
    const bool flushed = FlushViewOfFile(base, (size_t) capacity) != 0;
#else
    const bool flushed = msync(base, (size_t) capacity, MS_SYNC) == 0;
#endif
    if (!flushed || !sync_file(fd)) return "shared arena: cannot persist populated weights";
    const uint64_t complete = 1;
    if (!pwrite_all(fd, &complete, sizeof complete, offsetof(SharedArenaHeader, reserved)) || !sync_file(fd))
        return "shared arena: cannot publish completed weights";
    return nullptr;
}

// ---- 5. the private mapping moved into per-layer host blocks ----------------------------------------------------

struct HostUsmOps {
    void* ctx = nullptr;
    void* (*alloc_host)(void* ctx, size_t bytes) = nullptr;   ///< nullptr: refused
    void (*free_host)(void* ctx, void* p) = nullptr;
    /// Registers the mapping's pieces for device copies again (the move failed and went back).  False with `why`.
    bool (*reregister)(void* ctx, std::string& why) = nullptr;
    uint64_t (*ram_available)(void* ctx) = nullptr;           ///< null: unknown (no limit)
};

inline uint64_t host_usm_reserve_bytes() {
    const char* v = archi::env::get("ARCHI_HOST_USM_RESERVE_MIB");
    return (uint64_t) (v != nullptr ? std::strtoull(v, nullptr, 10) : 1024) << 20;
}

/// Moves each layer of the mapping at `base` (`bounds`: each layer's start, then the end) into its own host block of
/// its bytes plus `pad`, a layer at a time and its pages given back once copied, so the arena is never held twice.
/// Issue #10: host USM is GPU driver memory the OS cannot take back, so a layer moves only while the RAM has room for
/// it plus ARCHI_HOST_USM_RESERVE_MIB (default 1024).  On a refusal the moved layers go back into the mapping and
/// its registrations are made again (`ops.reregister`): false, `err` says which layer.
inline bool move_layers_to_host_usm(uint8_t* base, const std::vector<uint64_t>& bounds, uint64_t pad, bool file_view,
                                    const HostUsmOps& ops, std::vector<uint8_t*>& blocks, std::string& err) {
    const size_t layers = bounds.size() - 1;
    const uint64_t reserve = host_usm_reserve_bytes();
    blocks.clear();
    for (size_t l = 0; l < layers; ++l) {
        const uint64_t n = bounds[l + 1] - bounds[l];
        const uint64_t avail = ops.ram_available ? ops.ram_available(ops.ctx) : UINT64_MAX;
        const bool room = avail >= n + pad + reserve;
        void* q = room ? ops.alloc_host(ops.ctx, (size_t) (n + pad)) : nullptr;
        if (q == nullptr) {   // back as it was: the moved layers into the mapping, then its registrations
            for (size_t k = 0; k < blocks.size(); ++k) {
                std::memcpy(base + bounds[k], blocks[k], (size_t) (bounds[k + 1] - bounds[k]));
                ops.free_host(ops.ctx, blocks[k]);
            }
            blocks.clear();
            std::string why;
            if (!ops.reregister(ops.ctx, why)) {
                err = std::string("host USM refused at layer ") + std::to_string(l) + ", and the mapping's registration " +
                      "again failed (" + why + "): its copies are slower";
                return false;
            }
            err = room ? "host USM refused at layer " + std::to_string(l) + " (" + std::to_string(n + pad) + " B)"
                       : "the RAM has no room for layer " + std::to_string(l) + " in host USM (" +
                             std::to_string(avail >> 20) + " MiB available)";
            return false;
        }
        std::memcpy(q, base + bounds[l], (size_t) n);
        if (pad > 0) std::memset((uint8_t*) q + n, 0, (size_t) pad);
        blocks.push_back((uint8_t*) q);
        release_pages(((uintptr_t) base + bounds[l] + 4095) & ~(uintptr_t) 4095,
                      ((uintptr_t) base + bounds[l + 1]) & ~(uintptr_t) 4095, file_view);
    }
    return true;
}

/// The host block of arena offset `off`: one mapping at `base`, or the block of the layer that holds it.
inline uint8_t* arena_at(uint8_t* base, const std::vector<uint8_t*>& layer_base, const std::vector<uint64_t>& bounds,
                         uint64_t off) {
    if (layer_base.empty()) return base + off;
    size_t l = (size_t) (std::upper_bound(bounds.begin(), bounds.end() - 1, off) - bounds.begin());
    l = l == 0 ? 0 : l - 1;
    return layer_base[l] + (off - bounds[l]);
}

// ---- 6. the expert loader and the registration probe ------------------------------------------------------------

/// A 64-bit seek: the pack is 42.9 GB, the 32-bit `fseek` would wrap past 4 GiB.
inline int seek64(std::FILE* f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (long long) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

/// The fields `LoadStats` (core/pinned.hpp) has; the engine passes its own type and gets that back.
struct LoadStats {
    double seconds = 0.0, read_seconds = 0.0, copy_seconds = 0.0;
    bool ok = true;
    std::string error;
    uint64_t bytes = 0, layers = 0;
    std::vector<uint64_t> layer_checksums;
};

/// `layer_off[L]`, `layer_bytes[L]` of `path`, each read into `layer_dst[L]` by `threads` readers `chunk` bytes at a
/// time, hashed per layer (FNV-1a).  One handle per thread, seeked once per layer (a shared handle would need a lock
/// around the seek); `fread` on a `FILE*` rather than `std::ifstream`, which keeps the requested chunk size and the OS
/// cache.  A short read is not a slow load but a WRONG one: it says WHERE and HOW SHORT and the load is refused.
template <class Stats = LoadStats>
Stats load_experts_ranges(const std::string& path, const std::vector<uint8_t*>& layer_dst,
                          const std::vector<uint64_t>& layer_off, const std::vector<uint64_t>& layer_bytes, int threads,
                          uint64_t chunk) {
    Stats st;
    if (!chunk || layer_off.size() != layer_bytes.size() || layer_dst.size() != layer_off.size() ||
        std::find(layer_dst.begin(), layer_dst.end(), nullptr) != layer_dst.end()) {
        st.ok = false;
        st.error = "invalid destination, chunk size, or layer ranges";
        st.seconds = -1.0;
        return st;
    }
    const uint64_t layers = (uint64_t) layer_off.size();
    st.layers = layers;
    st.bytes = 0;
    for (uint64_t b : layer_bytes) st.bytes += b;
    if (threads < 1) threads = 1;

    using clock = std::chrono::steady_clock;
    auto ns_since = [](clock::time_point t) {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t).count();
    };
    const auto t0 = clock::now();
    std::vector<uint64_t> layer_hash((size_t) layers, kFnvBasis);
    std::atomic<uint64_t> next_layer{0};
    std::atomic<uint64_t> read_ns_sum{0};   // summed over the threads: see LoadStats::read_seconds
    std::atomic<uint64_t> copy_ns_sum{0};
    std::mutex err_mu;
    std::string err;
    auto fail = [&](const std::string& what) {
        std::lock_guard<std::mutex> g(err_mu);
        err = what;
    };

    auto worker = [&]() {
        std::vector<uint8_t> buf((size_t) chunk);
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) return fail("cannot open " + path);
        // a `FILE*` has no destructor and this function returns early (open, seek, short read): the guard closes it
        struct Closer {
            std::FILE* f;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } closer{f};
        uint64_t read_ns = 0, copy_ns = 0;
        for (;;) {
            const uint64_t L = next_layer.fetch_add(1);
            if (L >= layers) break;
            const uint64_t off = layer_off[(size_t) L];
            uint64_t remaining = layer_bytes[(size_t) L], pos = 0, h = kFnvBasis;
            if (seek64(f, off) != 0)
                return fail("seek to " + std::to_string(off) + " B failed in layer " + std::to_string(L));
            while (remaining > 0) {
                const uint64_t n = remaining < chunk ? remaining : chunk;
                const auto t_read = clock::now();
                const size_t got = std::fread(buf.data(), 1, (size_t) n, f);
                read_ns += ns_since(t_read);
                if (got != (size_t) n)
                    return fail("short read in layer " + std::to_string(L) + ": got " + std::to_string(got) + " of " +
                                std::to_string(n) + " B at offset " + std::to_string(off + pos) +
                                (std::ferror(f) != 0 ? " (ferror set)" : ""));
                const auto t_copy = clock::now();
                std::memcpy(layer_dst[(size_t) L] + pos, buf.data(), (size_t) n);
                h = fnv1a64(buf.data(), n, h);
                copy_ns += ns_since(t_copy);
                pos += n;
                remaining -= n;
            }
            layer_hash[(size_t) L] = h;
        }
        read_ns_sum.fetch_add(read_ns);
        copy_ns_sum.fetch_add(copy_ns);
    };

    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();

    if (!err.empty()) {
        std::fprintf(stderr, "load_experts: %s\n", err.c_str());
        st.seconds = -1.0;
        st.ok = false;
        st.error = err;
        return st;
    }
    st.read_seconds = (double) read_ns_sum.load() / 1e9;
    st.copy_seconds = (double) copy_ns_sum.load() / 1e9;
    st.layer_checksums = std::move(layer_hash);
    st.seconds = std::chrono::duration<double>(clock::now() - t0).count();
    return st;
}

/// One range per layer from the blob geometry: layer L at file offset L * blobs_per_layer * blob_bytes, into `dst` at
/// the same offset (a null `dst` is refused by `load_experts_ranges`).
template <class Stats = LoadStats>
Stats load_experts(const std::string& path, uint8_t* dst, uint64_t blob_bytes, uint64_t blobs_per_layer,
                   uint64_t layers, int threads, uint64_t chunk) {
    std::vector<uint64_t> off((size_t) layers), n((size_t) layers, blobs_per_layer * blob_bytes);
    std::vector<uint8_t*> to((size_t) layers);
    for (uint64_t L = 0; L < layers; ++L) {
        off[(size_t) L] = L * blobs_per_layer * blob_bytes;
        to[(size_t) L] = dst == nullptr ? nullptr : dst + off[(size_t) L];
    }
    return load_experts_ranges<Stats>(path, to, off, n, threads, chunk);
}

/// A copy of `n` bytes through the registration and back: the engine's host -> device -> host round trip.
struct ProbeOps {
    void* ctx = nullptr;
    void (*roundtrip)(void* ctx, const uint8_t* src, uint8_t* back, size_t n) = nullptr;
};

/// The registration read-back (UHD 770 beside a B70, Level Zero, 2026-10-15: a registration on the second GPU was
/// taken without an error and that GPU's copies from the arena came back wrong): both ends of every piece, up to 64
/// KiB each.  Empty: right; otherwise what came back wrong.  Such a GPU copies from the arena unregistered.
inline std::string verify_registration(const std::vector<std::pair<void*, size_t>>& pieces, const ProbeOps& ops,
                                       size_t probe = 64 << 10) {
    std::vector<uint8_t> back(probe);
    std::string wrong;
    for (const auto& p : pieces) {
        const size_t n = std::min(probe, p.second);
        for (const size_t off : {(size_t) 0, p.second - n}) {
            const uint8_t* src = static_cast<const uint8_t*>(p.first) + off;
            ops.roundtrip(ops.ctx, src, back.data(), n);
            if (wrong.empty() && std::memcmp(back.data(), src, n) != 0)
                wrong = "copies through it came back wrong (byte " + std::to_string(off) + " of a " +
                        std::to_string(p.second) + "-byte piece)";
        }
    }
    return wrong;
}

// ---- 7. host -> device stream bandwidth -------------------------------------------------------------------------

struct StreamOps {
    void* ctx = nullptr;
    bool (*open)(void* ctx, uint64_t bytes, std::string& why) = nullptr;   ///< the destination, once; false: skipped
    void (*copy)(void* ctx, const uint8_t* src, uint64_t n) = nullptr;     ///< one asynchronous chunk
    void (*finish)(void* ctx) = nullptr;                                   ///< the transfer queue drained
};

/// `bytes` from `src` in `chunk`-sized transfers, `iters` times, into ONE reused destination (this measures the bus,
/// not allocation).  False: the arguments are invalid (the engine throws).  A destination that does not fit leaves
/// `st.seconds` at -1 and returns true.
template <class Stats>
bool stream_bandwidth(const uint8_t* src, uint64_t bytes, uint64_t chunk, int iters, const StreamOps& ops, Stats& st) {
    if (!src || !bytes || !chunk || iters <= 0 ||
        bytes > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(iters))
        return false;
    st.bytes = bytes * static_cast<uint64_t>(iters);
    st.chunk = chunk;
    std::string why;
    if (!ops.open(ops.ctx, std::min(bytes, chunk), why)) {
        // a granularity that does not fit in VRAM (the whole arena of a large model) is skipped, not fatal
        std::fprintf(stderr, "stream_bandwidth: %s\n", why.c_str());
        st.seconds = -1.0;
        return true;
    }
    auto pass = [&] {
        for (uint64_t off = 0; off < bytes;) {
            const uint64_t n = std::min(chunk, bytes - off);
            ops.copy(ops.ctx, src + off, n);
            off += n;
        }
        ops.finish(ops.ctx);
    };
    pass();   // untimed page-fault and transfer setup warm-up
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) pass();
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace archi_own::pinned_arena_b70
