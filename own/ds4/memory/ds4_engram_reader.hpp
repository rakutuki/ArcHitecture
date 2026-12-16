// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/memory/ds4_engram_reader.hpp - Phase DS-1: 48-Head L01/L14 Engram Q5_K asynchronous Direct I/O reader
// (header-only, C++20, zero SYCL / external dependencies).
//
// Design contracts (ENGINE_DS4_DETAILED_SPEC.md §1.2, §3.1, §3.2 & Report 02):
//   * Table layout: X:\ArcHitecture-ds4\engram_q5_k.gguf (table_offset=192, n_rows=768,022,850, row_bytes=176 B).
//   * Metadata: engram_token_map.bin (int32[129280]) + model_config.json (ple.head_offsets[48],
//     ple.head_vocab_sizes[48], ple.layer_multipliers[8], engram.pad_token_id=2).
//   * Computes 48 row IDs per token: L01 (2/3/4-gram x 8 heads = 24) + L14 (2/3/4-gram x 8 heads = 24).
//   * Fixed-capacity 8-way set-associative true-LRU row cache (default max 2,048 MiB, configurable small size for
//     unit tests): pre-allocated once via VirtualAlloc -> 0 B runtime heap growth / WorkingSet bloat.
//   * Separate file handle & dedicated IOCP (max_qd=64) completely isolated from X:\experts.bin.
//   * Anti-HMB-thrashing: sorts all cache-miss rows by ascending file offset (LBA) and coalesces multiple rows
//     falling in the same 4096 B (or boundary-straddling 8192 B) sector window into a single Direct I/O Read.
//   * Atomically publishes in-flight Engram I/O count via n_engram_inflight() / engram_inflight_atomic() for
//     DualNvmeExpertReader's T_est(d) penalty & window-head temporal separation gate.
//   * Safe shutdown: CancelIoEx + full IOCP drain before freeing aligned slabs.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ds4_io_common.hpp"

namespace archi_own::ds4_io {

inline constexpr uint64_t kDs4EngramDefaultTableOffset = 192ull;
inline constexpr uint64_t kDs4EngramDefaultRows = 768022850ull;
inline constexpr uint32_t kDs4EngramDefaultRowBytes = 176u;  // Q5_K 256 elements = 176 B
inline constexpr uint32_t kDs4EngramMxfp8RowBytes = 264u;    // MXFP8: 256 B F8_E4M3FN + 8 B UE8M0 = 264 B
inline constexpr uint32_t kDs4EngramMxfp8SlotStride = 272u;  // 16 B-aligned GPU pinned slot stride
inline constexpr uint64_t kDs4EngramMxfp8HeaderBytes = 4096ull;
inline constexpr uint32_t kDs4EngramHeads = 48u;             // 2 layers (L01, L14) x 3 ngrams (2,3,4) x 8 heads
inline constexpr uint32_t kDs4EngramLayers = 2u;
inline constexpr uint32_t kDs4EngramMaxNgram = 4u;
inline constexpr uint32_t kDs4EngramHeadsPerNgram = 8u;
inline constexpr uint32_t kDs4EngramDefaultMaxQd = 64u;
inline constexpr uint64_t kDs4EngramDefaultCacheBytes = 2048ull << 20;  // 2,048 MiB

enum class Ds4EngramFormat : uint8_t {
    Auto = 0,
    Q5_K = 1,   // 176 B/row (GGUF table_offset=192)
    MXFP8 = 2,  // 264 B/row ([256 B F8_E4M3FN + 8 B UE8M0], DS4ENGM8 header table_offset=4096 or raw)
};

struct Ds4EngramConfig {
    Ds4EngramFormat format = Ds4EngramFormat::Auto;
    uint64_t table_offset = kDs4EngramDefaultTableOffset;
    uint64_t n_rows = kDs4EngramDefaultRows;
    uint32_t row_bytes = kDs4EngramDefaultRowBytes;
    uint32_t max_qd = kDs4EngramDefaultMaxQd;
    uint64_t lru_cache_max_bytes = kDs4EngramDefaultCacheBytes;
    int32_t pad_token_id = 2;
    int32_t eos_token_id = 1;
    std::array<uint64_t, 48> head_offsets{};
    std::array<uint64_t, 48> head_vocab_sizes{};
    std::array<uint64_t, 8> layer_multipliers{};
    std::vector<int32_t> token_map;
};

struct Ds4EngramStats {
    uint64_t row_requests = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t coalesced_rows = 0;   // miss rows satisfied by sharing an already-opened sector window
    uint64_t physical_reads = 0;
    uint64_t bytes_read = 0;
    double elapsed_us = 0.0;
    double p50_read_us = 0.0;
    double p99_read_us = 0.0;
};

/// Fixed-capacity 8-way set-associative true-LRU row cache backed by a single VirtualAlloc slab (0 B runtime alloc).
class FixedEngramLruCache {
public:
    static constexpr uint32_t kWays = 8u;
    static constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;

    FixedEngramLruCache() = default;
    FixedEngramLruCache(const FixedEngramLruCache&) = delete;
    FixedEngramLruCache& operator=(const FixedEngramLruCache&) = delete;
    ~FixedEngramLruCache() { release(); }

    bool init(uint64_t max_bytes, uint32_t row_bytes) {
        release();
        row_bytes_ = row_bytes;
        if (max_bytes == 0 || row_bytes == 0) return true;
        // Each slot stores: uint32_t key (4 B) + uint8_t lru_order (1 B) + uint8_t data[row_bytes].
        const uint64_t per_set_bytes = (uint64_t) kWays * (4ull + 1ull + (uint64_t) row_bytes);
        const uint64_t n_sets = max_bytes / per_set_bytes;
        if (n_sets == 0) return true;

        const size_t keys_bytes = align_up_sz((size_t) (n_sets * kWays * sizeof(uint32_t)), kSectorBytes);
        const size_t lru_bytes = align_up_sz((size_t) (n_sets * kWays * sizeof(uint8_t)), kSectorBytes);
        const size_t data_bytes = align_up_sz((size_t) (n_sets * kWays * row_bytes), kSectorBytes);
        const size_t total = keys_bytes + lru_bytes + data_bytes;

        uint8_t* raw = static_cast<uint8_t*>(alloc_aligned_slab(total));
        if (raw == nullptr) return false;
        slab_ = raw;
        slab_bytes_ = total;
        keys_ = reinterpret_cast<uint32_t*>(raw);
        lru_ = raw + keys_bytes;
        data_ = raw + keys_bytes + lru_bytes;
        sets_ = n_sets;
        used_ = 0;

        // Initialize keys to kEmptyKey and per-set LRU order to [0, 1, 2, 3, 4, 5, 6, 7] (0=MRU, 7=LRU).
        std::fill_n(keys_, (size_t) (sets_ * kWays), kEmptyKey);
        for (uint64_t s = 0; s < sets_; ++s) {
            uint8_t* ord = lru_ + (size_t) s * kWays;
            for (uint8_t w = 0; w < kWays; ++w) ord[w] = w;
        }
        // Pre-fault every 4 KiB page of data_ once at init so steady-state WorkingSet drift stays strictly 0 B.
        for (size_t off = 0; off < data_bytes; off += kSectorBytes) {
            data_[off] = 0;
        }
        return true;
    }

    void release() noexcept {
        if (slab_ != nullptr) {
            free_aligned_slab(slab_);
            slab_ = nullptr;
        }
        keys_ = nullptr;
        lru_ = nullptr;
        data_ = nullptr;
        sets_ = 0;
        used_ = 0;
        slab_bytes_ = 0;
    }

    bool lookup(uint32_t row_id, uint8_t* dst) noexcept {
        if (sets_ == 0) return false;
        const uint64_t s = mix(row_id) % sets_;
        const size_t base = (size_t) s * kWays;
        for (uint32_t w = 0; w < kWays; ++w) {
            if (keys_[base + w] == row_id) {
                promote_mru(base, (uint8_t) w);
                std::memcpy(dst, data_ + (base + w) * row_bytes_, row_bytes_);
                return true;
            }
        }
        return false;
    }

    void insert(uint32_t row_id, const uint8_t* src) noexcept {
        if (sets_ == 0) return;
        const uint64_t s = mix(row_id) % sets_;
        const size_t base = (size_t) s * kWays;
        for (uint32_t w = 0; w < kWays; ++w) {
            if (keys_[base + w] == row_id) {
                promote_mru(base, (uint8_t) w);
                std::memcpy(data_ + (base + w) * row_bytes_, src, row_bytes_);
                return;
            }
        }
        // Choose an empty way if available; otherwise evict the true LRU way (lru_[base + kWays - 1]).
        uint8_t victim = lru_[base + kWays - 1];
        for (uint32_t w = 0; w < kWays; ++w) {
            if (keys_[base + w] == kEmptyKey) {
                victim = (uint8_t) w;
                ++used_;
                break;
            }
        }
        keys_[base + victim] = row_id;
        std::memcpy(data_ + (base + victim) * row_bytes_, src, row_bytes_);
        promote_mru(base, victim);
    }

    uint64_t capacity_rows() const noexcept { return sets_ * kWays; }
    uint64_t used_rows() const noexcept { return used_; }
    size_t allocated_bytes() const noexcept { return slab_bytes_; }

private:
    static inline uint64_t mix(uint32_t r) noexcept {
        uint64_t x = (uint64_t) r * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 29);
    }

    inline void promote_mru(size_t base, uint8_t way) noexcept {
        uint8_t* ord = lru_ + base;
        uint32_t pos = kWays - 1;
        for (uint32_t i = 0; i < kWays; ++i) {
            if (ord[i] == way) { pos = i; break; }
        }
        for (uint32_t i = pos; i > 0; --i) ord[i] = ord[i - 1];
        ord[0] = way;
    }

    uint8_t* slab_ = nullptr;
    size_t slab_bytes_ = 0;
    uint32_t* keys_ = nullptr;
    uint8_t* lru_ = nullptr;
    uint8_t* data_ = nullptr;
    uint64_t sets_ = 0;
    uint64_t used_ = 0;
    uint32_t row_bytes_ = kDs4EngramDefaultRowBytes;
};

class Ds4EngramReader {
public:
    Ds4EngramReader() = default;
    Ds4EngramReader(const Ds4EngramReader&) = delete;
    Ds4EngramReader& operator=(const Ds4EngramReader&) = delete;
    ~Ds4EngramReader() { close(); }

    /// Load model_config.json + engram_token_map.bin into `cfg` (preserving table_offset / n_rows / cache cap).
    static bool load_metadata_from_pack(const std::string& model_config_json_path,
                                        const std::string& token_map_bin_path,
                                        Ds4EngramConfig& cfg, std::string& err) {
        std::string jtxt;
        if (!json_mini::read_file_text(model_config_json_path, jtxt)) {
            err = "Ds4EngramReader: cannot read " + model_config_json_path;
            return false;
        }
        std::vector<uint64_t> offs, vocs, mults;
        if (!json_mini::extract_u64_array(jtxt, "deepseek41.ple.head_offsets", offs, true) || offs.size() != 48) {
            err = "Ds4EngramReader: missing or invalid deepseek41.ple.head_offsets[48]";
            return false;
        }
        if (!json_mini::extract_u64_array(jtxt, "deepseek41.ple.head_vocab_sizes", vocs, true) || vocs.size() != 48) {
            err = "Ds4EngramReader: missing or invalid deepseek41.ple.head_vocab_sizes[48]";
            return false;
        }
        if (!json_mini::extract_u64_array(jtxt, "deepseek41.ple.layer_multipliers", mults, true) || mults.size() != 8) {
            err = "Ds4EngramReader: missing or invalid deepseek41.ple.layer_multipliers[8]";
            return false;
        }
        int64_t pad_id = cfg.pad_token_id;
        if (json_mini::extract_i64(jtxt, "deepseek41.engram.pad_token_id", pad_id, true)) {
            cfg.pad_token_id = (int32_t) pad_id;
        }
        int64_t eos_id = cfg.eos_token_id;
        if (json_mini::extract_i64(jtxt, "tokenizer.ggml.eos_token_id", eos_id, true)) {
            cfg.eos_token_id = (int32_t) eos_id;
        }
        for (size_t i = 0; i < 48; ++i) {
            cfg.head_offsets[i] = offs[i];
            cfg.head_vocab_sizes[i] = vocs[i];
        }
        for (size_t i = 0; i < 8; ++i) cfg.layer_multipliers[i] = mults[i];

        if (!token_map_bin_path.empty()) {
            std::ifstream tf(token_map_bin_path, std::ios::binary | std::ios::ate);
            if (!tf) {
                err = "Ds4EngramReader: cannot open " + token_map_bin_path;
                return false;
            }
            const std::streamsize sz = tf.tellg();
            if (sz <= 0 || (sz % 4) != 0) {
                err = "Ds4EngramReader: invalid engram_token_map.bin size";
                return false;
            }
            cfg.token_map.resize((size_t) (sz / 4));
            tf.seekg(0, std::ios::beg);
            if (!tf.read(reinterpret_cast<char*>(cfg.token_map.data()), sz)) {
                err = "Ds4EngramReader: failed reading engram_token_map.bin";
                return false;
            }
        }
        return true;
    }

    /// Auto-detect Q5_K (176 B/row) vs MXFP8 (264 B/row) from magic header ("DS4ENGM8" / "GGUF") or file size.
    static bool detect_file_format(const std::string& path, Ds4EngramConfig& cfg, std::string& err) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "Ds4EngramReader: cannot probe " + path;
            return false;
        }
        const uint64_t fsz = (uint64_t) f.tellg();
        f.seekg(0, std::ios::beg);
        uint8_t hdr[64]{};
        const size_t nread = (size_t) (std::min<uint64_t>)(fsz, sizeof(hdr));
        if (nread > 0u) f.read(reinterpret_cast<char*>(hdr), (std::streamsize) nread);

        if (nread >= 60u && std::memcmp(hdr, "DS4ENGM8", 8) == 0) {
            uint32_t ver = 0, rb = 0, dim = 0, gs = 0;
            uint64_t toff = 0, n1 = 0, n14 = 0, ntot = 0;
            std::memcpy(&ver, hdr + 8, 4);
            std::memcpy(&rb, hdr + 12, 4);
            std::memcpy(&dim, hdr + 16, 4);
            std::memcpy(&gs, hdr + 20, 4);
            std::memcpy(&toff, hdr + 24, 8);
            std::memcpy(&n1, hdr + 32, 8);
            std::memcpy(&n14, hdr + 40, 8);
            std::memcpy(&ntot, hdr + 48, 8);
            if (ver != 1u || rb != kDs4EngramMxfp8RowBytes || dim != 256u || gs != 32u || ntot == 0ull) {
                err = "Ds4EngramReader: invalid DS4ENGM8 header";
                return false;
            }
            cfg.format = Ds4EngramFormat::MXFP8;
            cfg.row_bytes = rb;
            cfg.table_offset = toff;
            cfg.n_rows = ntot;
            return true;
        }
        if (nread >= 4u && std::memcmp(hdr, "GGUF", 4) == 0) {
            cfg.format = Ds4EngramFormat::Q5_K;
            if (cfg.row_bytes == 0u) cfg.row_bytes = kDs4EngramDefaultRowBytes;
            return true;
        }
        // Fallback by exact file size (for headerless raw MXFP8 or raw Q5_K synthetic tests)
        if (cfg.format == Ds4EngramFormat::Auto) {
            if (cfg.n_rows > 0ull && fsz == cfg.n_rows * (uint64_t) kDs4EngramMxfp8RowBytes) {
                cfg.format = Ds4EngramFormat::MXFP8;
                cfg.row_bytes = kDs4EngramMxfp8RowBytes;
                cfg.table_offset = 0ull;
            } else if (cfg.n_rows > 0ull && fsz == cfg.table_offset + cfg.n_rows * (uint64_t) kDs4EngramMxfp8RowBytes) {
                cfg.format = Ds4EngramFormat::MXFP8;
                cfg.row_bytes = kDs4EngramMxfp8RowBytes;
            } else {
                cfg.format = (cfg.row_bytes == kDs4EngramMxfp8RowBytes) ? Ds4EngramFormat::MXFP8 : Ds4EngramFormat::Q5_K;
            }
        }
        return true;
    }

    bool open(const std::string& engram_gguf_path, const Ds4EngramConfig& cfg, std::string& err) {
        close();
        cfg_ = cfg;
        if (cfg_.format == Ds4EngramFormat::Auto) {
            if (!detect_file_format(engram_gguf_path, cfg_, err)) return false;
        }
        if (cfg_.max_qd == 0 || cfg_.max_qd > 256) {
            err = "Ds4EngramReader: max_qd must be 1..256";
            return false;
        }
        if (cfg_.row_bytes == 0 || cfg_.row_bytes > kSectorBytes) {
            err = "Ds4EngramReader: row_bytes must be 1..4096";
            return false;
        }
        // Validate head offsets/vocab sizes fit within n_rows when populated.
        for (size_t i = 0; i < 48; ++i) {
            if (cfg_.head_vocab_sizes[i] > 0 && cfg_.head_offsets[i] + cfg_.head_vocab_sizes[i] > cfg_.n_rows) {
                err = "Ds4EngramReader: head_offsets[" + std::to_string(i) + "] + vocab exceeds n_rows";
                return false;
            }
        }

#if defined(_WIN32)
        const std::wstring wp = widen_utf8(engram_gguf_path);
        if (wp.empty()) { err = "Ds4EngramReader: invalid UTF-8 path"; return false; }
        h_ov_ = ::CreateFileW(
            wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
        if (h_ov_ == INVALID_HANDLE_VALUE) {
            h_ov_ = nullptr;
            err = "Ds4EngramReader: CreateFileW failed for " + engram_gguf_path +
                  " (win32=" + std::to_string(::GetLastError()) + ")";
            return false;
        }
        LARGE_INTEGER fsz{};
        if (!::GetFileSizeEx(h_ov_, &fsz) || fsz.QuadPart <= 0) {
            close();
            err = "Ds4EngramReader: GetFileSizeEx failed";
            return false;
        }
        file_size_ = (uint64_t) fsz.QuadPart;
        const uint64_t table_end = cfg_.table_offset + cfg_.n_rows * (uint64_t) cfg_.row_bytes;
        if (table_end > file_size_) {
            close();
            err = "Ds4EngramReader: table extends past EOF (" + std::to_string(table_end) + " > " +
                  std::to_string(file_size_) + ")";
            return false;
        }
        iocp_ = ::CreateIoCompletionPort(h_ov_, nullptr, 0, 1);
        if (iocp_ == nullptr) {
            close();
            err = "Ds4EngramReader: CreateIoCompletionPort failed";
            return false;
        }
#else
        (void) engram_gguf_path;
        err = "Ds4EngramReader: Windows OVERLAPPED/IOCP required";
        return false;
#endif

        // Fixed pre-allocated 4096 B-aligned read slab: max_qd * 2 * 4096 B (straddling rows need 8192 B).
        io_slab_bytes_ = (size_t) cfg_.max_qd * 2u * kSectorBytes;
        io_slab_ = static_cast<uint8_t*>(alloc_aligned_slab(io_slab_bytes_));
        if (io_slab_ == nullptr) {
            close();
            err = "Ds4EngramReader: VirtualAlloc failed for Direct I/O read slab";
            return false;
        }
        if (!cache_.init(cfg_.lru_cache_max_bytes, cfg_.row_bytes)) {
            close();
            err = "Ds4EngramReader: VirtualAlloc failed for fixed LRU row cache";
            return false;
        }

        ops_.reset(new EngramOp[cfg_.max_qd]());
        free_slots_.clear();
        free_slots_.reserve(cfg_.max_qd);
        for (uint32_t s = cfg_.max_qd; s-- > 0;) free_slots_.push_back(s);

        n_engram_inflight_.store(0, std::memory_order_release);
        stop_.store(false, std::memory_order_release);
        reaper_ = std::thread([this] { reaper_loop(); });
        open_ = true;
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            pending_windows_.clear();
        }
        cv_done_.notify_all();
#if defined(_WIN32)
        if (h_ov_ != nullptr) {
            ::CancelIoEx(h_ov_, nullptr);
        }
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this] { return n_engram_inflight_.load(std::memory_order_acquire) == 0; });
        }
        if (iocp_ != nullptr) {
            ::PostQueuedCompletionStatus(iocp_, 0, 0, nullptr);
        }
        if (reaper_.joinable()) reaper_.join();
        if (iocp_ != nullptr) { ::CloseHandle(iocp_); iocp_ = nullptr; }
        if (h_ov_ != nullptr) { ::CloseHandle(h_ov_); h_ov_ = nullptr; }
#endif
        if (io_slab_ != nullptr) {
            free_aligned_slab(io_slab_);
            io_slab_ = nullptr;
        }
        io_slab_bytes_ = 0;
        cache_.release();
        ops_.reset();
        free_slots_.clear();
        tickets_.clear();
        pending_windows_.clear();
        file_size_ = 0;
        open_ = false;
    }

    bool is_open() const noexcept { return open_; }
    uint32_t n_engram_inflight() const noexcept { return n_engram_inflight_.load(std::memory_order_acquire); }
    const std::atomic<uint32_t>* engram_inflight_atomic() const noexcept { return &n_engram_inflight_; }
    uint64_t cache_capacity_rows() const noexcept { return cache_.capacity_rows(); }
    uint64_t cache_used_rows() const noexcept { return cache_.used_rows(); }
    size_t cache_allocated_bytes() const noexcept { return cache_.allocated_bytes(); }
    const Ds4EngramConfig& config() const noexcept { return cfg_; }
    Ds4EngramFormat format() const noexcept { return cfg_.format; }
    bool is_mxfp8() const noexcept { return cfg_.format == Ds4EngramFormat::MXFP8; }
    uint32_t gpu_slot_stride() const noexcept {
        return is_mxfp8() ? kDs4EngramMxfp8SlotStride : cfg_.row_bytes;
    }

    /// Compressed representation of pad_token_id (P0-2: token_map[pad_token_id], falling back to raw pad_token_id only
    /// when token_map is empty or out of bounds).
    int32_t compressed_pad_token_id() const noexcept {
        if (!cfg_.token_map.empty() && cfg_.pad_token_id >= 0 &&
            (size_t) cfg_.pad_token_id < cfg_.token_map.size()) {
            return cfg_.token_map[(size_t) cfg_.pad_token_id];
        }
        return cfg_.pad_token_id;
    }

    /// Map a raw token ID through engram_token_map.bin -> compressed token ID (compressed_pad_token_id on negative/OOB).
    int32_t compress_token(int32_t raw_tok) const noexcept {
        if (raw_tok < 0) return compressed_pad_token_id();
        if (cfg_.token_map.empty()) return raw_tok;
        if ((size_t) raw_tok >= cfg_.token_map.size()) return compressed_pad_token_id();
        return cfg_.token_map[(size_t) raw_tok];
    }

    /// Compute 48 Engram row IDs for one token (L01: out48[0..23], L14: out48[24..47]) from 2/3/4-gram context.
    /// `prev3` holds up to 3 predecessors OLDEST FIRST: [t-3, t-2, t-1] (negative = sequence start).
    /// P0-2 ground truth:
    ///   (1) Padding value is `compress_token(cfg_.pad_token_id)` (NOT raw pad_token_id).
    ///   (2) Lookback cuts ONLY at sequence start (`raw_p < 0`) or DEAD/image tokens (`prev3_dead[3-s] != 0`),
    ///       NEVER at `eos_token_id`.
    void compute_row_ids_one(int32_t token, const int32_t prev3[3], uint32_t out48[48],
                             bool token_is_dead = false, const uint8_t prev3_dead[3] = nullptr) const noexcept {
        const int64_t comp_pad = (int64_t) compressed_pad_token_id();
        int64_t ctx[4];
        ctx[0] = token_is_dead ? comp_pad : (int64_t) compress_token(token);
        bool cut = token_is_dead;
        for (int s = 1; s < 4; ++s) {
            const int idx_prev = 3 - s;  // s=1 -> prev3[2] (t-1), s=2 -> prev3[1], s=3 -> prev3[0]
            const int32_t raw_p = cut ? -1 : prev3[idx_prev];
            const bool p_dead = (prev3_dead != nullptr) && (prev3_dead[idx_prev] != 0);
            cut = cut || raw_p < 0 || p_dead;
            ctx[s] = cut ? comp_pad : (int64_t) compress_token(raw_p);
        }
        for (uint32_t layer_slot = 0; layer_slot < kDs4EngramLayers; ++layer_slot) {
            const uint64_t* mult = cfg_.layer_multipliers.data() + layer_slot * kDs4EngramMaxNgram;
            for (int n = 2; n <= (int) kDs4EngramMaxNgram; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * mult[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
                const uint32_t base_h = layer_slot * 24u + (uint32_t) (n - 2) * kDs4EngramHeadsPerNgram;
                for (uint32_t g = 0; g < kDs4EngramHeadsPerNgram; ++g) {
                    const uint32_t h = base_h + g;
                    const uint64_t vocab = cfg_.head_vocab_sizes[h];
                    const uint64_t idx = vocab > 0 ? (cfg_.head_offsets[h] + (mixed % vocab)) : 0ull;
                    out48[h] = (uint32_t) idx;
                }
            }
        }
    }

    /// Compute 48 row IDs/token for a sequence of `n_tokens` tokens (using `hist3` = 3 tokens before `tokens[0]`).
    void compute_row_ids_batch(const int32_t* tokens, size_t n_tokens, const int32_t hist3[3],
                               uint32_t* out_rows_48xN, const uint8_t* is_dead = nullptr,
                               const uint8_t hist3_dead[3] = nullptr) const noexcept {
        for (size_t i = 0; i < n_tokens; ++i) {
            int32_t p3[3];
            uint8_t d3[3];
            for (int k = 0; k < 3; ++k) {
                const int64_t pos = (int64_t) i - (3 - k);
                if (pos < 0) {
                    p3[k] = hist3 != nullptr ? hist3[3 + pos] : -1;
                    d3[k] = hist3_dead != nullptr ? hist3_dead[3 + pos] : 0u;
                } else {
                    p3[k] = tokens[(size_t) pos];
                    d3[k] = is_dead != nullptr ? is_dead[(size_t) pos] : 0u;
                }
            }
            const bool cur_dead = (is_dead != nullptr) && (is_dead[i] != 0);
            compute_row_ids_one(tokens[i], p3, out_rows_48xN + i * kDs4EngramHeads, cur_dead, d3);
        }
    }

    /// Build LBA-sorted, sector-coalesced Direct I/O read plan from miss rows (also exposed for unit testing).
    struct CoalescedUse {
        uint32_t row_id = 0;
        uint32_t in_window_off = 0;
        uint8_t* dst = nullptr;
    };
    struct CoalescedWindow {
        uint64_t file_offset = 0;  // 4096 B aligned
        uint32_t length = 0;       // 4096 or 8192 B
        uint64_t ticket_id = 0;
        std::vector<CoalescedUse> uses;
    };

    static void build_coalesced_windows(const std::vector<std::pair<uint32_t, uint8_t*>>& misses,
                                        uint64_t table_offset, uint32_t row_bytes, uint64_t ticket_id,
                                        std::vector<CoalescedWindow>& out_windows, uint64_t& out_coalesced_rows) {
        out_windows.clear();
        out_coalesced_rows = 0;
        if (misses.empty()) return;

        struct MissSpan {
            uint64_t byte_off;
            uint32_t row_id;
            uint8_t* dst;
        };
        std::vector<MissSpan> spans;
        spans.reserve(misses.size());
        for (const auto& m : misses) {
            spans.push_back(MissSpan{table_offset + (uint64_t) m.first * (uint64_t) row_bytes, m.first, m.second});
        }
        // Sort strictly ascending by file offset (LBA) to maximize HMB L2P cache locality.
        std::sort(spans.begin(), spans.end(), [](const MissSpan& a, const MissSpan& b) {
            return a.byte_off < b.byte_off;
        });

        for (const MissSpan& sp : spans) {
            const uint64_t sec_start = align_down_u64(sp.byte_off, kSectorBytes);
            const uint64_t sec_end = align_up_u64(sp.byte_off + row_bytes, kSectorBytes);
            const uint32_t need_len = (uint32_t) (sec_end - sec_start);  // 4096 or 8192

            if (!out_windows.empty()) {
                CoalescedWindow& prev = out_windows.back();
                const uint64_t prev_end = prev.file_offset + prev.length;
                if (sp.byte_off >= prev.file_offset && (sp.byte_off + row_bytes) <= prev_end) {
                    // Fits inside the already-opened 4096/8192 B window: 0 extra I/O!
                    prev.uses.push_back(CoalescedUse{sp.row_id, (uint32_t) (sp.byte_off - prev.file_offset), sp.dst});
                    ++out_coalesced_rows;
                    continue;
                }
                if (sec_start == prev.file_offset && need_len > prev.length && need_len <= 2u * kSectorBytes) {
                    // Same starting 4K sector, row straddles into next 4K sector -> upgrade window to 8K.
                    prev.length = need_len;
                    prev.uses.push_back(CoalescedUse{sp.row_id, (uint32_t) (sp.byte_off - prev.file_offset), sp.dst});
                    ++out_coalesced_rows;
                    continue;
                }
            }
            CoalescedWindow w{};
            w.file_offset = sec_start;
            w.length = need_len;
            w.ticket_id = ticket_id;
            w.uses.push_back(CoalescedUse{sp.row_id, (uint32_t) (sp.byte_off - sec_start), sp.dst});
            out_windows.push_back(std::move(w));
        }
    }

    /// Issue async Direct I/O reads for `n_rows` row IDs (writing raw Q5_K or MXFP8 bytes into
    /// `out_raw[i * out_stride]`, where `out_stride == 0` defaults to `cfg_.row_bytes`, e.g. 272 B for MXFP8).
    uint64_t issue_rows_async(const uint32_t* row_ids, size_t n_rows, uint8_t* out_raw, uint32_t out_row_stride = 0u) {
        if (!open_ || (n_rows > 0 && (row_ids == nullptr || out_raw == nullptr))) return 0;
        const uint32_t stride = (out_row_stride >= cfg_.row_bytes) ? out_row_stride : cfg_.row_bytes;
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t tid = next_ticket_++;
        if (next_ticket_ == 0) next_ticket_ = 1;

        TicketState& ts = tickets_[tid];
        ts.start_us = now_us();
        ts.row_requests = n_rows;

        std::vector<std::pair<uint32_t, uint8_t*>> misses;
        misses.reserve(n_rows);
        for (size_t i = 0; i < n_rows; ++i) {
            uint8_t* dst = out_raw + i * (size_t) stride;
            const uint32_t rid = row_ids[i];
            if (rid >= cfg_.n_rows) {
                std::memset(dst, 0, stride);
                continue;
            }
            if (cache_.lookup(rid, dst)) {
                ++ts.cache_hits;
                continue;
            }
            ++ts.cache_misses;
            misses.emplace_back(rid, dst);
        }

        std::vector<CoalescedWindow> wins;
        uint64_t coalesced = 0;
        build_coalesced_windows(misses, cfg_.table_offset, cfg_.row_bytes, tid, wins, coalesced);
        ts.coalesced_rows = coalesced;
        ts.remaining_windows = wins.size();
        ts.latencies_us.reserve(wins.size());
        for (auto& w : wins) pending_windows_.push_back(std::move(w));

        pump_locked();
        return tid;
    }

    bool collect_rows(uint64_t ticket_id, Ds4EngramStats* stats = nullptr, uint32_t timeout_ms = 30000) {
        if (ticket_id == 0) return false;
        std::unique_lock<std::mutex> lk(mu_);
        auto it = tickets_.find(ticket_id);
        if (it == tickets_.end()) return false;
        const bool ok_wait = cv_done_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
            auto cur = tickets_.find(ticket_id);
            return cur == tickets_.end() || cur->second.remaining_windows == 0 ||
                   stop_.load(std::memory_order_acquire);
        });
        it = tickets_.find(ticket_id);
        if (it == tickets_.end()) return false;
        if (!ok_wait || it->second.remaining_windows != 0) return false;

        TicketState ts = std::move(it->second);
        tickets_.erase(it);
        if (stats != nullptr) {
            stats->row_requests = ts.row_requests;
            stats->cache_hits = ts.cache_hits;
            stats->cache_misses = ts.cache_misses;
            stats->coalesced_rows = ts.coalesced_rows;
            stats->physical_reads = ts.physical_reads;
            stats->bytes_read = ts.bytes_read;
            stats->elapsed_us = now_us() - ts.start_us;
            stats->p50_read_us = percentile_vec(ts.latencies_us, 0.50);
            stats->p99_read_us = percentile_vec(ts.latencies_us, 0.99);
        }
        return !ts.failed;
    }

    bool fetch_rows_sync(const uint32_t* row_ids, size_t n_rows, uint8_t* out_raw, Ds4EngramStats* stats = nullptr,
                         uint32_t timeout_ms = 30000, uint32_t out_row_stride = 0u) {
        const uint64_t tid = issue_rows_async(row_ids, n_rows, out_raw, out_row_stride);
        if (tid == 0) return false;
        return collect_rows(tid, stats, timeout_ms);
    }

private:
    struct EngramOp {
#if defined(_WIN32)
        OVERLAPPED ov{};  // MUST be first member for lpOverlapped -> EngramOp* cast
#endif
        uint32_t slot = 0;
        CoalescedWindow win{};
        double issued_us = 0.0;
    };

    struct TicketState {
        size_t remaining_windows = 0;
        bool failed = false;
        double start_us = 0.0;
        uint64_t row_requests = 0;
        uint64_t cache_hits = 0;
        uint64_t cache_misses = 0;
        uint64_t coalesced_rows = 0;
        uint64_t physical_reads = 0;
        uint64_t bytes_read = 0;
        std::vector<double> latencies_us;
    };

    uint8_t* slot_buf(uint32_t slot) noexcept { return io_slab_ + (size_t) slot * 2u * kSectorBytes; }

    void pump_locked() {
#if defined(_WIN32)
        while (!pending_windows_.empty() && !free_slots_.empty()) {
            const uint32_t s = free_slots_.back();
            free_slots_.pop_back();
            EngramOp& op = ops_[s];
            op.slot = s;
            op.win = std::move(pending_windows_.front());
            pending_windows_.pop_front();

            std::memset(&op.ov, 0, sizeof(op.ov));
            op.ov.Offset = (DWORD) (op.win.file_offset & 0xFFFFFFFFull);
            op.ov.OffsetHigh = (DWORD) (op.win.file_offset >> 32);
            op.issued_us = now_us();

            n_engram_inflight_.fetch_add(1, std::memory_order_acq_rel);
            const BOOL ok = ::ReadFile(h_ov_, slot_buf(s), (DWORD) op.win.length, nullptr, &op.ov);
            if (!ok) {
                const DWORD gle = ::GetLastError();
                if (gle != ERROR_IO_PENDING) {
                    n_engram_inflight_.fetch_sub(1, std::memory_order_acq_rel);
                    auto it = tickets_.find(op.win.ticket_id);
                    if (it != tickets_.end()) {
                        it->second.failed = true;
                        if (it->second.remaining_windows > 0) --it->second.remaining_windows;
                        if (it->second.remaining_windows == 0) cv_done_.notify_all();
                    }
                    op.win.uses.clear();
                    free_slots_.push_back(s);
                }
            }
        }
#endif
    }

#if defined(_WIN32)
    void reaper_loop() {
        OVERLAPPED_ENTRY entries[64];
        for (;;) {
            ULONG got = 0;
            const BOOL ok = ::GetQueuedCompletionStatusEx(iocp_, entries, 64, &got, INFINITE, FALSE);
            if (!ok) {
                if (stop_.load(std::memory_order_acquire) && n_engram_inflight_.load(std::memory_order_acquire) == 0)
                    break;
                continue;
            }
            bool saw_wake = false;
            const double t_done = now_us();
            std::lock_guard<std::mutex> lk(mu_);
            for (ULONG i = 0; i < got; ++i) {
                if (entries[i].lpOverlapped == nullptr) {
                    saw_wake = true;
                    continue;
                }
                EngramOp* op = reinterpret_cast<EngramOp*>(entries[i].lpOverlapped);
                const uint32_t ntstatus = (uint32_t) op->ov.Internal;
                const uint32_t xfer = entries[i].dwNumberOfBytesTransferred;
                n_engram_inflight_.fetch_sub(1, std::memory_order_acq_rel);

                const bool status_ok = (ntstatus == 0u || ntstatus == 0xC0000011u) &&
                                       !stop_.load(std::memory_order_acquire);
                auto it = tickets_.find(op->win.ticket_id);
                if (status_ok && it != tickets_.end()) {
                    const uint8_t* buf = slot_buf(op->slot);
                    bool short_err = false;
                    for (const CoalescedUse& u : op->win.uses) {
                        if (u.in_window_off + cfg_.row_bytes > xfer) {
                            short_err = true;
                            break;
                        }
                    }
                    if (short_err) {
                        it->second.failed = true;
                    } else {
                        for (const CoalescedUse& u : op->win.uses) {
                            std::memcpy(u.dst, buf + u.in_window_off, cfg_.row_bytes);
                            cache_.insert(u.row_id, buf + u.in_window_off);
                        }
                        ++it->second.physical_reads;
                        it->second.bytes_read += xfer;
                        it->second.latencies_us.push_back((std::max)(t_done - op->issued_us, 0.5));
                    }
                } else if (it != tickets_.end()) {
                    it->second.failed = true;
                }
                if (it != tickets_.end()) {
                    if (it->second.remaining_windows > 0) --it->second.remaining_windows;
                    if (it->second.remaining_windows == 0) cv_done_.notify_all();
                }
                op->win.uses.clear();
                free_slots_.push_back(op->slot);
            }
            if (!stop_.load(std::memory_order_acquire)) {
                pump_locked();
            } else if (n_engram_inflight_.load(std::memory_order_acquire) == 0) {
                cv_done_.notify_all();
            }
            if (saw_wake && stop_.load(std::memory_order_acquire) &&
                n_engram_inflight_.load(std::memory_order_acquire) == 0) {
                break;
            }
        }
    }
#endif

    Ds4EngramConfig cfg_{};
    uint64_t file_size_ = 0;
    bool open_ = false;
#if defined(_WIN32)
    HANDLE h_ov_ = nullptr;
    HANDLE iocp_ = nullptr;
#endif
    uint8_t* io_slab_ = nullptr;
    size_t io_slab_bytes_ = 0;
    FixedEngramLruCache cache_;
    std::unique_ptr<EngramOp[]> ops_;
    std::vector<uint32_t> free_slots_;

    std::atomic<uint32_t> n_engram_inflight_{0};
    std::atomic<bool> stop_{false};

    std::mutex mu_;
    std::condition_variable cv_done_;
    std::deque<CoalescedWindow> pending_windows_;
    std::unordered_map<uint64_t, TicketState> tickets_;
    uint64_t next_ticket_ = 1;
    std::thread reaper_;
};

}  // namespace archi_own::ds4_io
