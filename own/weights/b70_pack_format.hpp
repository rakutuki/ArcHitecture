// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/weights/b70_pack_format.hpp - B70 (Xe2 / sg=16) specialized offline planar-tiled weight pack (.b70w v1).
//
// Design:
//   - 4096-byte page-aligned header ("B70W", version=1) + 2 MiB-aligned blob payload for direct MapViewOfFile.
//   - Planar separation of scales (fp16 per 32-element block) and int8 weights (pre-unpacked from GGUF IQ/Q2 blocks).
//   - Coalesced sg=16 tile layout per matrix [rows, cols] (rows % 16 == 0, cols % 32 == 0):
//       Let row_tiles = rows / 16, k_blks = cols / 32.
//       For each tile (rt in 0..row_tiles-1, kb in 0..k_blks-1):
//         scales_f16: 16 uint16 values for lane=0..15 (32 B contiguous per tile-k)
//         qs_i8:      for c in 0..7 (each c = 4 consecutive k-elements = 1 int32):
//                       16 int32 words for lane=0..15 (64 B cache-line coalesced per step!)
//     Thus one matrix blob is:
//       - scales_bytes = row_tiles * k_blks * 16 * 2
//       - qs_bytes     = row_tiles * k_blks * 8 * 16 * 4 = rows * cols
//     Aligned to 64 B between planes (scales_bytes is already 32-B * n; padded to 64 B before qs_i8).

#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace archi_own {

inline constexpr uint32_t kB70wVersion = 1;
inline constexpr uint64_t kB70wHeaderBytes = 4096;
inline constexpr uint64_t kB70wDefaultAlign = 2ull << 20;  // 2 MiB boundary for Xe2 / WDDM
inline constexpr int32_t kB70wRowTile = 16;               // Xe2 sg=16
inline constexpr int32_t kB70wKBlock = 32;                // matches q8_1 activation block size

enum class B70Role : uint32_t {
    Down = 0,
    Gate = 1,
    Up = 2,
};

#pragma pack(push, 1)
struct B70wHeader {
    char magic[4];              // "B70W"
    uint32_t version;           // kB70wVersion = 1
    uint32_t flags;             // bit0: down present, bit1: gate_up present
    uint32_t n_layers;          // number of MoE layers in source model
    uint32_t n_expert;          // experts per layer (512)
    uint32_t n_embd;            // hidden dim (2560)
    uint32_t n_ff;              // FFN intermediate dim (640)
    uint32_t entry_count;       // number of stored B70wEntry records
    uint64_t alignment;         // payload alignment (default 2 MiB)
    uint64_t table_offset;      // byte offset of B70wEntry[entry_count]
    uint64_t payload_offset;    // byte offset where aligned weight payloads start
    uint64_t total_bytes;       // expected file size
    uint8_t source_sha256[8];   // first 8 bytes of source metadata digest (or 0)
    uint8_t reserved[4096 - 4 - 7 * 4 - 4 * 8 - 8];
};

struct B70wEntry {
    uint32_t layer;
    uint32_t expert;
    uint32_t role;              // B70Role
    uint32_t src_ggml_type;     // original ggml type id (e.g. 20=IQ4_NL, 42=Q2_0)
    uint32_t rows;
    uint32_t cols;
    uint64_t data_offset;       // absolute byte offset in file (2 MiB or 64 B aligned)
    uint64_t scales_bytes;      // size of fp16 scales plane
    uint64_t qs_offset_in_blob; // 64-byte aligned offset from data_offset to int8 qs plane
    uint64_t qs_bytes;          // rows * cols
};
#pragma pack(pop)

static_assert(sizeof(B70wHeader) == 4096, "B70wHeader must be 4096 bytes");
static_assert(sizeof(B70wEntry) == 56, "B70wEntry size check");

inline uint64_t b70w_align_up(uint64_t v, uint64_t a) {
    return a > 0 ? ((v + a - 1) / a * a) : v;
}

inline void b70w_plane_sizes(uint32_t rows, uint32_t cols, uint64_t& scales_bytes, uint64_t& qs_offset, uint64_t& qs_bytes,
                             uint64_t& blob_bytes) {
    const uint64_t rt = rows / kB70wRowTile;
    const uint64_t kb = cols / kB70wKBlock;
    scales_bytes = rt * kb * kB70wRowTile * sizeof(uint16_t);
    qs_offset = b70w_align_up(scales_bytes, 64);
    qs_bytes = (uint64_t) rows * (uint64_t) cols;
    blob_bytes = qs_offset + qs_bytes;
}

class B70wMappedFile {
public:
    B70wMappedFile() = default;
    ~B70wMappedFile() { close(); }
    B70wMappedFile(const B70wMappedFile&) = delete;
    B70wMappedFile& operator=(const B70wMappedFile&) = delete;

    bool open(const std::string& path, std::string& err) {
        close();
        uint64_t fsz = 0;
        const uint8_t* p = nullptr;
#if defined(_WIN32)
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen <= 0) { err = "B70wMappedFile: UTF-8 conversion failed"; return false; }
        std::wstring wp((size_t) wlen, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wp.data(), wlen);
        HANDLE hf = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (hf == INVALID_HANDLE_VALUE) {
            err = "B70wMappedFile: cannot open " + path + " (winerr=" + std::to_string(GetLastError()) + ")";
            return false;
        }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hf, &li) || li.QuadPart < (LONGLONG) kB70wHeaderBytes) {
            CloseHandle(hf);
            err = "B70wMappedFile: file too small";
            return false;
        }
        fsz = (uint64_t) li.QuadPart;
        HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (hm == nullptr) {
            CloseHandle(hf);
            err = "B70wMappedFile: CreateFileMappingW failed";
            return false;
        }
        void* view = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (view == nullptr) {
            CloseHandle(hm);
            CloseHandle(hf);
            err = "B70wMappedFile: MapViewOfFile failed";
            return false;
        }
        hfile_ = hf;
        hmap_ = hm;
        p = static_cast<const uint8_t*>(view);
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "B70wMappedFile: cannot open " + path; return false; }
        struct stat st{};
        if (fstat(fd, &st) != 0 || (uint64_t) st.st_size < kB70wHeaderBytes) {
            ::close(fd);
            err = "B70wMappedFile: file too small";
            return false;
        }
        fsz = (uint64_t) st.st_size;
        void* view = mmap(nullptr, (size_t) fsz, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (view == MAP_FAILED) { err = "B70wMappedFile: mmap failed"; return false; }
        p = static_cast<const uint8_t*>(view);
#endif
        base_ = p;
        bytes_ = fsz;

        std::memcpy(&hdr_, base_, sizeof(hdr_));
        if (std::memcmp(hdr_.magic, "B70W", 4) != 0 || hdr_.version != kB70wVersion) {
            close();
            err = "B70wMappedFile: invalid B70W header/version";
            return false;
        }
        if (hdr_.total_bytes != bytes_ ||
            hdr_.table_offset + (uint64_t) hdr_.entry_count * sizeof(B70wEntry) > bytes_) {
            close();
            err = "B70wMappedFile: truncated B70W table";
            return false;
        }
        entries_.resize(hdr_.entry_count);
        if (hdr_.entry_count > 0) {
            std::memcpy(entries_.data(), base_ + hdr_.table_offset, entries_.size() * sizeof(B70wEntry));
        }
        for (const auto& e : entries_) {
            if (e.data_offset + e.qs_offset_in_blob + e.qs_bytes > bytes_) {
                close();
                err = "B70wMappedFile: entry out of file bounds";
                return false;
            }
        }
        return true;
    }

    void close() {
#if defined(_WIN32)
        if (base_ != nullptr) UnmapViewOfFile(base_);
        if (hmap_ != nullptr) CloseHandle(static_cast<HANDLE>(hmap_));
        if (hfile_ != nullptr) CloseHandle(static_cast<HANDLE>(hfile_));
        hmap_ = nullptr;
        hfile_ = nullptr;
#else
        if (base_ != nullptr && bytes_ > 0) munmap(const_cast<uint8_t*>(base_), (size_t) bytes_);
#endif
        base_ = nullptr;
        bytes_ = 0;
        entries_.clear();
    }

    const B70wHeader& header() const { return hdr_; }
    const std::vector<B70wEntry>& entries() const { return entries_; }

    const B70wEntry* find(uint32_t layer, uint32_t expert, B70Role role) const {
        for (const auto& e : entries_) {
            if (e.layer == layer && e.expert == expert && e.role == static_cast<uint32_t>(role)) return &e;
        }
        return nullptr;
    }

    const uint16_t* scales_ptr(const B70wEntry& e) const {
        return reinterpret_cast<const uint16_t*>(base_ + e.data_offset);
    }
    const int8_t* qs_ptr(const B70wEntry& e) const {
        return reinterpret_cast<const int8_t*>(base_ + e.data_offset + e.qs_offset_in_blob);
    }

private:
    const uint8_t* base_ = nullptr;
    uint64_t bytes_ = 0;
    B70wHeader hdr_{};
    std::vector<B70wEntry> entries_;
#if defined(_WIN32)
    void* hfile_ = nullptr;
    void* hmap_ = nullptr;
#endif
};

}  // namespace archi_own
