// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/memory/ds4_arena_source.hpp - Phase DS-1: 3-tier memory pool (L1 VRAM slot table / L2 host DDR5
// VirtualAlloc+VirtualLock slab array / L3 DualNvmeExpertReader) + AD-492 ServeEvictionGuard integration.
// Header-only, C++20, zero SYCL dependency (GPU touch ops arrive via template parameter O).
//
// Key Windows memory contract (0 MiB pagefile swap guarantee):
//   * L2 semi-hot experts are packed hot->cold (STRP v1 rank order) into 64..256 MiB VirtualAlloc slabs loaded
//     directly via FILE_FLAG_NO_BUFFERING parallel reads (0 OS page-cache copy) and VirtualLock-ed.
//   * When AD-492 Stage 1 calls yield_cold_host_pin_bytes(target_bytes):
//       1. Atomically demote all experts in the coldest live slab from Tier::L2 -> Tier::L3.
//       2. Mark slab.resident = false and wait for slab.active_readers == 0 (lock-free reader drain).
//       3. Call VirtualUnlock + VirtualFree(slab.ptr, slab.commit_bytes, MEM_DECOMMIT) so dirty private pages are
//          physically discarded (0 B swap-out to pagefile.sys) and OS free physical RAM recovers immediately.
//       4. Subsequent reads for demoted experts transparently fall back to L3 (DualNvmeExpertReader).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ds4_io_common.hpp"
#include "dual_nvme_expert_reader.hpp"
#include "../../runtime/eviction_guard_b70.hpp"
#include "../../runtime/expert_profile_io.hpp"

namespace archi_own::ds4_io {

enum class ExpertTier : uint8_t {
    L3 = 0,  // Cold on Dual-NVMe (C: + X:)
    L2 = 1,  // Semi-hot in host DDR5 VirtualAlloc+VirtualLock slab
    L1 = 2,  // Hot in B70 VRAM (SYCL usm_device slot table)
};

struct Ds4DenseTensorEntry {
    std::string name;
    int32_t ggml_type = 0;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    std::vector<uint64_t> dims;
};

struct Ds4LayerExpertMeta {
    int32_t layer = 0;
    int32_t gu_type = 0;
    int32_t d_type = 0;
    uint64_t layer_offset = 0;  // base offset of expert 0 in experts.bin
    uint32_t blob_bytes = 0;
    uint32_t stride_bytes = 0;  // 4096 B aligned
};

struct Ds4PackMetadata {
    uint32_t index_version = 0;
    uint32_t native_experts_version = 0;
    uint32_t n_layers = 0;
    uint32_t n_expert = 0;
    uint64_t dense_pool_bytes = 0;
    uint64_t experts_total_bytes = 0;
    std::vector<Ds4DenseTensorEntry> dense_tensors;
    std::vector<Ds4LayerExpertMeta> layers;
    archi_own::expert_profile::Ranked ranked;  // STRP v1 hot -> cold order

    uint64_t expert_offset(int32_t layer, int32_t expert) const noexcept {
        const auto& lm = layers[(size_t) layer];
        return lm.layer_offset + (uint64_t) expert * (uint64_t) lm.stride_bytes;
    }
    uint32_t expert_stride(int32_t layer) const noexcept { return layers[(size_t) layer].stride_bytes; }
    uint32_t expert_blob(int32_t layer) const noexcept { return layers[(size_t) layer].blob_bytes; }
    std::string loaded_profile_path;
};

struct Ds4ArenaConfig {
    uint32_t l1_slot_count = 0;                   // Hot VRAM slots reserved at STRP ranks [0, l1_slot_count)
    uint64_t l2_budget_bytes = 0;                 // Total L2 host DDR5 slab budget (e.g. 44 GiB or test size)
    uint64_t l2_slab_bytes = 128ull << 20;        // 64..256 MiB per L2 slab (configurable small for tests)
    int l2_load_workers = 4;                      // Parallel workers for L2 preload
    bool try_virtual_lock = true;                 // Apply VirtualLock on Private VirtualAlloc slabs (ignored for RO map)
    bool use_ro_file_map = true;                  // Win32 PAGE_READONLY file-backed L2 (0 B Private/Pagefile Commit!)
    // Phase XT-4 Step 3: Optional Direct Pinned Host USM allocator for hottest L2 slabs (zero-copy PCIe H2D DMA!).
    // Keeps Ds4ArenaSource 100% SYCL-free via function pointers; any failure/overflow falls back to RO file map.
    uint64_t l2_direct_pinned_budget_bytes = 0;   // 0 = disabled (legacy RO-map only)
    void* (*pinned_alloc_fn)(size_t bytes, void* user) = nullptr;
    void (*pinned_free_fn)(void* ptr, void* user) = nullptr;
    void* pinned_alloc_user = nullptr;
    DualNvmeConfig l3_cfg{};
};

struct Ds4ArenaStats {
    uint32_t total_experts = 0;
    uint32_t l1_experts = 0;
    uint32_t l2_experts = 0;
    uint32_t l3_experts = 0;
    uint32_t l2_direct_pinned_experts = 0;
    uint32_t l2_slabs_allocated = 0;
    uint32_t l2_slabs_live = 0;
    uint32_t l2_slabs_decommitted = 0;
    uint64_t l2_committed_bytes = 0;
    uint64_t l2_direct_pinned_bytes = 0;
    uint64_t l2_vlocked_bytes = 0;
    uint64_t l2_yielded_bytes = 0;
    uint64_t l2_load_elapsed_us = 0;
};

/// Minimal progress record compatible with archi_own::eviction_guard_b70::ServeEvictionGuard<O, ArenaSrc>.
struct Ds4Progress {
    std::atomic<uint64_t> beats{0};
    std::atomic<bool> busy{false};
};

class Ds4ArenaSource {
private:
    struct L2SlabItem {
        int32_t layer = 0;
        int32_t expert = 0;
        uint64_t file_offset = 0;
        uint32_t stride_bytes = 0;
        uint32_t in_slab_offset = 0;
    };

    struct L2RoView {
        void* view_base = nullptr;
        uint8_t* data_ptr = nullptr;
        size_t view_size = 0;
        uint32_t stride_bytes = 0;
    };

    struct L2Slab {
        uint8_t* ptr = nullptr;
        uint64_t reserve_bytes = 0;
        uint64_t commit_bytes = 0;
        bool vlocked = false;
        bool ro_mapped = false;
        bool direct_pinned = false;
        std::atomic<bool> resident{false};
        std::atomic<uint32_t> active_readers{0};
        std::vector<L2SlabItem> experts;
        std::vector<L2RoView> ro_views;
    };

public:
    Ds4ArenaSource() = default;
    Ds4ArenaSource(const Ds4ArenaSource&) = delete;
    Ds4ArenaSource& operator=(const Ds4ArenaSource&) = delete;
    ~Ds4ArenaSource() { close(); }

    /// Parse index.txt (v4), native_experts.txt (v6), and optional expert-profile-init.bin (STRP v1).
    static bool parse_pack_metadata(const std::string& pack_dir, Ds4PackMetadata& out, std::string& err,
                                    const std::string& profile_override_path = "",
                                    const std::string& dense_index_override_path = "") {
        out = Ds4PackMetadata{};
        const std::filesystem::path dir(pack_dir);

        // 1. Parse index.txt v4 (honoring optional Phase XT-11C --dense-index override)
        const std::filesystem::path idx_path =
            dense_index_override_path.empty() ? (dir / "index.txt") : std::filesystem::path(dense_index_override_path);
        {
            std::ifstream f(idx_path);
            if (!f) {
                err = "Ds4ArenaSource: cannot open " + idx_path.string();
                return false;
            }
            std::string line;
            while (std::getline(f, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                if (line[0] == '#') {
                    if (line.find("pack index v4") != std::string::npos) out.index_version = 4;
                    const size_t ppos = line.find("pool ");
                    if (ppos != std::string::npos) {
                        out.dense_pool_bytes = std::strtoull(line.c_str() + ppos + 5, nullptr, 10);
                    }
                    continue;
                }
                std::istringstream iss(line);
                Ds4DenseTensorEntry e{};
                size_t ndims = 0;
                if (!(iss >> e.name >> e.ggml_type >> e.offset >> e.nbytes >> ndims)) continue;
                e.dims.resize(ndims);
                for (size_t i = 0; i < ndims; ++i) iss >> e.dims[i];
                out.dense_tensors.push_back(std::move(e));
            }
            if (out.index_version != 4) {
                err = "Ds4ArenaSource: index.txt is not pack index v4";
                return false;
            }
        }

        // 2. Parse native_experts.txt v6
        const std::filesystem::path nex_path = dir / "native_experts.txt";
        {
            std::ifstream f(nex_path);
            if (!f) {
                err = "Ds4ArenaSource: cannot open " + nex_path.string();
                return false;
            }
            std::string line;
            while (std::getline(f, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                if (line[0] == '#') {
                    if (line.find("native experts v6") != std::string::npos) out.native_experts_version = 6;
                    const size_t nep = line.find("n_expert ");
                    if (nep != std::string::npos) {
                        out.n_expert = (uint32_t) std::strtoul(line.c_str() + nep + 9, nullptr, 10);
                    }
                    const size_t tp = line.find("total ");
                    if (tp != std::string::npos) {
                        out.experts_total_bytes = std::strtoull(line.c_str() + tp + 6, nullptr, 10);
                    }
                    continue;
                }
                std::istringstream iss(line);
                Ds4LayerExpertMeta lm{};
                if (!(iss >> lm.layer >> lm.gu_type >> lm.d_type >> lm.layer_offset >> lm.blob_bytes >>
                      lm.stride_bytes)) {
                    continue;
                }
                if (lm.stride_bytes == 0 || (lm.stride_bytes % kSectorBytes) != 0 ||
                    (lm.layer_offset % kSectorBytes) != 0) {
                    err = "Ds4ArenaSource: native_experts.txt v6 entry is not 4096 B aligned at layer " +
                          std::to_string(lm.layer);
                    return false;
                }
                out.layers.push_back(lm);
            }
            if (out.native_experts_version != 6 || out.layers.empty() || out.n_expert == 0) {
                err = "Ds4ArenaSource: invalid native_experts.txt v6";
                return false;
            }
            std::sort(out.layers.begin(), out.layers.end(),
                      [](const Ds4LayerExpertMeta& a, const Ds4LayerExpertMeta& b) { return a.layer < b.layer; });
            out.n_layers = (uint32_t) out.layers.size();
            for (uint32_t l = 0; l < out.n_layers; ++l) {
                if (out.layers[l].layer != (int32_t) l) {
                    err = "Ds4ArenaSource: non-contiguous layers in native_experts.txt v6";
                    return false;
                }
            }
        }

        // 3. Load STRP v1 expert profile (explicit override > learned > ja-v1 > init)
        std::error_code ec;
        std::string prof_path;
        if (!profile_override_path.empty()) {
            prof_path = profile_override_path;
        } else {
            const std::filesystem::path candidates[3] = {
                dir / "expert-profile-learned.bin",
                dir / "expert-profile-ja-v1.bin",
                dir / "expert-profile-init.bin",
            };
            for (const auto& c : candidates) {
                if (std::filesystem::is_regular_file(c, ec)) {
                    prof_path = c.string();
                    break;
                }
            }
            if (prof_path.empty()) {
                prof_path = (dir / "expert-profile-init.bin").string();
            }
        }
        if (std::filesystem::is_regular_file(prof_path, ec)) {
            int64_t slots = 0;
            if (!archi_own::expert_profile::read(prof_path, (int64_t) out.n_layers, (int64_t) out.n_expert, out.ranked,
                                                 slots, err)) {
                return false;
            }
            out.loaded_profile_path = prof_path;
        } else {
            // Deterministic fallback ordering if STRP file is absent in a synthetic test.
            out.ranked.reserve((size_t) out.n_layers * (size_t) out.n_expert);
            for (uint32_t e = 0; e < out.n_expert; ++e) {
                for (uint32_t l = 0; l < out.n_layers; ++l) {
                    out.ranked.emplace_back((int32_t) l, (int32_t) e);
                }
            }
        }
        return true;
    }

    /// Open 3-tier pool: parse pack/, open DualNvmeExpertReader (L3), assign L1 slots, and direct-load L2 slabs.
    bool open(const std::string& pack_dir, const std::string& mirror_experts_path, const Ds4ArenaConfig& cfg,
              std::string& err, const std::string& profile_override_path = "") {
        close();
        cfg_ = cfg;
        if (!parse_pack_metadata(pack_dir, meta_, err, profile_override_path)) return false;

        const std::string primary_experts = (std::filesystem::path(pack_dir) / "experts.bin").string();
        // Phase XT-6 Guard 1: Fail-Closed exact file byte size check between primary_experts and mirror_experts.
        if (!mirror_experts_path.empty()) {
            std::error_code sz_ec;
            if (std::filesystem::is_regular_file(mirror_experts_path, sz_ec)) {
                std::error_code p_ec;
                const uint64_t p_sz = std::filesystem::file_size(primary_experts, p_ec);
                const uint64_t m_sz = std::filesystem::file_size(mirror_experts_path, sz_ec);
                if (!p_ec && !sz_ec && p_sz != m_sz) {
                    err = "Ds4ArenaSource: primary_experts and mirror_experts file size mismatch (primary=" +
                          std::to_string(p_sz) + " B, mirror=" + std::to_string(m_sz) + " B)";
                    return false;
                }
            }
        }
        if (!l3_reader_.open(primary_experts, mirror_experts_path, err, cfg_.l3_cfg)) {
            return false;
        }

        const size_t total_exp = (size_t) meta_.n_layers * (size_t) meta_.n_expert;
        loc_table_.reset(new std::atomic<uint64_t>[total_exp]);
        backing_loc_table_.assign(total_exp, encode_loc(ExpertTier::L3, 0, 0));
        for (size_t i = 0; i < total_exp; ++i) {
            loc_table_[i].store(encode_loc(ExpertTier::L3, 0, 0), std::memory_order_relaxed);
        }

        // Partition STRP rank list: [0, l1_n) -> L1, [l1_n, l1_n + l2_n) -> L2 slabs (hot -> cold), rest -> L3.
        const size_t n_ranked = meta_.ranked.size();
        const size_t l1_n = (std::min)((size_t) cfg_.l1_slot_count, n_ranked);
        l1_count_ = (uint32_t) l1_n;
        for (size_t r = 0; r < l1_n; ++r) {
            const auto [l, e] = meta_.ranked[r];
            const size_t idx = expert_flat_idx(l, e);
            loc_table_[idx].store(encode_loc(ExpertTier::L1, (uint32_t) r, 0), std::memory_order_relaxed);
        }

        // Pack L2 semi-hot experts into slabs of size ~cfg_.l2_slab_bytes (hot -> cold).
        if (cfg_.l2_budget_bytes > 0 && l1_n < n_ranked) {
            const uint64_t t0_us = (uint64_t) now_us();
            if (!build_and_load_l2_slabs(primary_experts, l1_n, err)) {
                close();
                return false;
            }
            l2_load_elapsed_us_ = (uint64_t) now_us() - t0_us;
        }

        // Snapshot permanent host backing (L2 slab location if resident in L2, else L3 NVMe) for O(1) dynamic L1 swap.
        for (size_t i = 0; i < total_exp; ++i) {
            const uint64_t enc = loc_table_[i].load(std::memory_order_acquire);
            if (decode_tier(enc) == ExpertTier::L2) {
                backing_loc_table_[i] = enc;
            }
        }

        open_ = true;
        return true;
    }

    void close() {
        open_ = false;
        // Demote every remaining L2 slab and free all VirtualAlloc reservations cleanly.
        {
            std::lock_guard<std::mutex> lk(yield_mu_);
            for (auto& sp : slabs_) {
                if (!sp) continue;
                demote_slab_locked(*sp, true);
                if (!sp->direct_pinned && sp->ptr != nullptr) {
#if defined(_WIN32)
                    ::VirtualFree(sp->ptr, 0, MEM_RELEASE);
#else
                    free_aligned_slab(sp->ptr);
#endif
                    sp->ptr = nullptr;
                }
            }
            slabs_.clear();
#if defined(_WIN32)
            if (ro_map_ != nullptr) {
                ::CloseHandle(ro_map_);
                ro_map_ = nullptr;
            }
            if (ro_file_ != INVALID_HANDLE_VALUE) {
                ::CloseHandle(ro_file_);
                ro_file_ = INVALID_HANDLE_VALUE;
            }
#endif
        }
        l3_reader_.close();
        loc_table_.reset();
        backing_loc_table_.clear();
        l1_count_ = 0;
        l2_count_ = 0;
        l2_committed_bytes_.store(0, std::memory_order_release);
        l2_direct_pinned_bytes_.store(0, std::memory_order_release);
        l2_vlocked_bytes_.store(0, std::memory_order_release);
        l2_yielded_bytes_.store(0, std::memory_order_release);
        l2_slabs_decommitted_.store(0, std::memory_order_release);
    }

    bool is_open() const noexcept { return open_; }
    const Ds4PackMetadata& metadata() const noexcept { return meta_; }
    DualNvmeExpertReader& l3_reader() noexcept { return l3_reader_; }
    const DualNvmeExpertReader& l3_reader() const noexcept { return l3_reader_; }

    /// Current tier of (layer, expert) via pure lock-free atomic load.
    ExpertTier locate_tier(int32_t layer, int32_t expert) const noexcept {
        if (!loc_table_ || layer < 0 || (uint32_t) layer >= meta_.n_layers || expert < 0 ||
            (uint32_t) expert >= meta_.n_expert) {
            return ExpertTier::L3;
        }
        return decode_tier(loc_table_[expert_flat_idx(layer, expert)].load(std::memory_order_acquire));
    }

    /// Phase XT-6 Track 1: O(1) dynamic L1 VRAM working-set promotion (0 B D2H writeback; backing L2/L3 stays intact).
    void dynamic_promote_to_l1(int32_t layer, int32_t expert, uint32_t l1_slot) noexcept {
        if (!loc_table_ || layer < 0 || (uint32_t) layer >= meta_.n_layers || expert < 0 ||
            (uint32_t) expert >= meta_.n_expert) {
            return;
        }
        loc_table_[expert_flat_idx(layer, expert)].store(encode_loc(ExpertTier::L1, l1_slot, 0),
                                                         std::memory_order_release);
    }

    /// Phase XT-6 Track 1: O(1) dynamic L1 eviction back to permanent backing tier (L2 if slab still resident, else L3).
    ExpertTier dynamic_demote_from_l1(int32_t layer, int32_t expert) noexcept {
        if (!loc_table_ || layer < 0 || (uint32_t) layer >= meta_.n_layers || expert < 0 ||
            (uint32_t) expert >= meta_.n_expert) {
            return ExpertTier::L3;
        }
        const size_t idx = expert_flat_idx(layer, expert);
        uint64_t back = (idx < backing_loc_table_.size()) ? backing_loc_table_[idx]
                                                          : encode_loc(ExpertTier::L3, 0, 0);
        if (decode_tier(back) == ExpertTier::L2) {
            const uint32_t si = decode_slot(back);
            if (si >= slabs_.size() || !slabs_[si] || !slabs_[si]->resident.load(std::memory_order_acquire)) {
                back = encode_loc(ExpertTier::L3, 0, 0);
            }
        }
        loc_table_[idx].store(back, std::memory_order_release);
        return decode_tier(back);
    }

    /// True if (layer, expert) has a live resident L2 slab backing even if currently promoted into L1.
    bool has_live_l2_backing(int32_t layer, int32_t expert) const noexcept {
        if (layer < 0 || (uint32_t) layer >= meta_.n_layers || expert < 0 || (uint32_t) expert >= meta_.n_expert) {
            return false;
        }
        const size_t idx = expert_flat_idx(layer, expert);
        if (idx >= backing_loc_table_.size()) return false;
        const uint64_t back = backing_loc_table_[idx];
        if (decode_tier(back) != ExpertTier::L2) return false;
        const uint32_t si = decode_slot(back);
        return si < slabs_.size() && slabs_[si] && slabs_[si]->resident.load(std::memory_order_acquire);
    }

    /// RAII pinned view into an L2 slab (guarantees MEM_DECOMMIT waits until this view goes out of scope).
    class L2View {
    public:
        L2View() = default;
        L2View(const L2View&) = delete;
        L2View& operator=(const L2View&) = delete;
        L2View(L2View&& o) noexcept
            : slab_(o.slab_), data_(o.data_), blob_bytes_(o.blob_bytes_), stride_bytes_(o.stride_bytes_),
              direct_pinned_(o.direct_pinned_) {
            o.slab_ = nullptr;
            o.data_ = nullptr;
            o.blob_bytes_ = 0;
            o.stride_bytes_ = 0;
            o.direct_pinned_ = false;
        }
        L2View& operator=(L2View&& o) noexcept {
            if (this != &o) {
                reset();
                slab_ = o.slab_;
                data_ = o.data_;
                blob_bytes_ = o.blob_bytes_;
                stride_bytes_ = o.stride_bytes_;
                direct_pinned_ = o.direct_pinned_;
                o.slab_ = nullptr;
                o.data_ = nullptr;
                o.blob_bytes_ = 0;
                o.stride_bytes_ = 0;
                o.direct_pinned_ = false;
            }
            return *this;
        }
        ~L2View() { reset(); }

        void reset() noexcept {
            if (slab_ != nullptr) {
                slab_->active_readers.fetch_sub(1, std::memory_order_release);
                slab_ = nullptr;
            }
            data_ = nullptr;
            blob_bytes_ = 0;
            stride_bytes_ = 0;
            direct_pinned_ = false;
        }

        explicit operator bool() const noexcept { return data_ != nullptr; }
        const uint8_t* data() const noexcept { return data_; }
        uint32_t blob_bytes() const noexcept { return blob_bytes_; }
        uint32_t stride_bytes() const noexcept { return stride_bytes_; }
        bool is_direct_pinned() const noexcept { return direct_pinned_; }

    private:
        friend class Ds4ArenaSource;
        L2Slab* slab_ = nullptr;
        const uint8_t* data_ = nullptr;
        uint32_t blob_bytes_ = 0;
        uint32_t stride_bytes_ = 0;
        bool direct_pinned_ = false;
    };

    /// Acquire a zero-copy pinned pointer to an L2 resident expert; returns empty L2View if demoted to L3 or in L1.
    L2View acquire_l2_view(int32_t layer, int32_t expert) const noexcept {
        L2View v{};
        if (!open_ || layer < 0 || (uint32_t) layer >= meta_.n_layers || expert < 0 ||
            (uint32_t) expert >= meta_.n_expert) {
            return v;
        }
        const uint64_t enc = loc_table_[expert_flat_idx(layer, expert)].load(std::memory_order_acquire);
        if (decode_tier(enc) != ExpertTier::L2) return v;
        const uint32_t slab_idx = decode_slot(enc);
        const uint32_t in_slab_pages = decode_pages(enc);
        if (slab_idx >= slabs_.size()) return v;
        L2Slab* s = slabs_[slab_idx].get();
        if (s == nullptr) return v;

        s->active_readers.fetch_add(1, std::memory_order_acq_rel);
        if (!s->resident.load(std::memory_order_acquire)) {
            s->active_readers.fetch_sub(1, std::memory_order_release);
            return v;  // Slab was demoted concurrently -> caller falls back to L3
        }
        v.slab_ = s;
        if (s->ro_mapped) {
            if (in_slab_pages >= s->ro_views.size() || s->ro_views[in_slab_pages].data_ptr == nullptr) {
                s->active_readers.fetch_sub(1, std::memory_order_release);
                v.slab_ = nullptr;
                return v;
            }
            v.data_ = s->ro_views[in_slab_pages].data_ptr;
        } else {
            v.data_ = s->ptr + (uint64_t) in_slab_pages * (uint64_t) kSectorBytes;
            v.direct_pinned_ = s->direct_pinned;
        }
        v.blob_bytes_ = meta_.expert_blob(layer);
        v.stride_bytes_ = meta_.expert_stride(layer);
        return v;
    }

    /// Read an expert into `dst` (must be 4096 B aligned for L3 zero-copy): L2 zero-copy memcpy if resident, else L3
    /// DualNvmeExpertReader automatic fallback.  Sets `*from_l2` when satisfied from L2.
    bool read_expert_host(int32_t layer, int32_t expert, uint8_t* dst, bool* from_l2 = nullptr,
                          IoStats* l3_stats = nullptr) {
        if (from_l2) *from_l2 = false;
        if (!open_ || dst == nullptr || layer < 0 || (uint32_t) layer >= meta_.n_layers || expert < 0 ||
            (uint32_t) expert >= meta_.n_expert) {
            return false;
        }
        if (L2View view = acquire_l2_view(layer, expert)) {
            std::memcpy(dst, view.data(), view.stride_bytes());
            if (from_l2) *from_l2 = true;
            return true;
        }
        ReadReq req{};
        req.file_offset = meta_.expert_offset(layer, expert);
        req.stride_bytes = meta_.expert_stride(layer);
        req.blob_bytes = meta_.expert_blob(layer);
        req.dst = dst;
        req.layer = layer;
        req.expert = expert;
        return l3_reader_.read_batch_async(&req, 1, l3_stats);
    }

    // ---- AD-492 ServeEvictionGuard<Ds4Ops, Ds4ArenaSource> contract -----------------------------------------------
    /// Pure atomic read of committed L2 host slab bytes (prevents false 1-B WS spike triggers during L2 residency).
    uint64_t host_pin_locked_bytes() const noexcept {
        return l2_committed_bytes_.load(std::memory_order_acquire);
    }

    uint64_t host_vlocked_bytes() const noexcept {
        return l2_vlocked_bytes_.load(std::memory_order_acquire);
    }

    /// AD-492 Stage 1 soft relief: atomically demote coldest L2 slabs (L2 -> L3), drain active readers, VirtualUnlock,
    /// and VirtualFree(..., MEM_DECOMMIT) to discard dirty private pages (0 B swap-out to pagefile.sys) and restore OS
    /// free physical RAM immediately.  Returns total bytes physically decommitted.
    uint64_t yield_cold_host_pin_bytes(uint64_t target_bytes) {
        if (target_bytes == 0) return 0;
        std::lock_guard<std::mutex> lk(yield_mu_);
        uint64_t freed = 0;
        for (size_t i = slabs_.size(); i-- > 0 && freed < target_bytes;) {
            L2Slab* s = slabs_[i].get();
            if (s == nullptr || !s->resident.load(std::memory_order_acquire)) continue;
            freed += demote_slab_locked(*s, false);
        }
        return freed;
    }

    Ds4ArenaStats stats() const noexcept {
        Ds4ArenaStats st{};
        st.total_experts = meta_.n_layers * meta_.n_expert;
        st.l1_experts = l1_count_;
        uint32_t live_slabs = 0;
        uint32_t live_l2_exp = 0;
        uint32_t live_pin_exp = 0;
        for (const auto& sp : slabs_) {
            if (sp && sp->resident.load(std::memory_order_acquire)) {
                ++live_slabs;
                live_l2_exp += (uint32_t) sp->experts.size();
                if (sp->direct_pinned) live_pin_exp += (uint32_t) sp->experts.size();
            }
        }
        st.l2_experts = live_l2_exp;
        st.l2_direct_pinned_experts = live_pin_exp;
        st.l3_experts = st.total_experts >= (st.l1_experts + st.l2_experts)
                            ? (st.total_experts - st.l1_experts - st.l2_experts)
                            : 0u;
        st.l2_slabs_allocated = (uint32_t) slabs_.size();
        st.l2_slabs_live = live_slabs;
        st.l2_slabs_decommitted = l2_slabs_decommitted_.load(std::memory_order_acquire);
        st.l2_committed_bytes = l2_committed_bytes_.load(std::memory_order_acquire);
        st.l2_direct_pinned_bytes = l2_direct_pinned_bytes_.load(std::memory_order_acquire);
        st.l2_vlocked_bytes = l2_vlocked_bytes_.load(std::memory_order_acquire);
        st.l2_yielded_bytes = l2_yielded_bytes_.load(std::memory_order_acquire);
        st.l2_load_elapsed_us = l2_load_elapsed_us_;
        return st;
    }

private:
    size_t expert_flat_idx(int32_t layer, int32_t expert) const noexcept {
        return (size_t) layer * (size_t) meta_.n_expert + (size_t) expert;
    }

    // Pack {tier (2 bits), slab_or_l1_slot (22 bits), in_slab_4k_pages (40 bits)} into 1 atomic uint64_t.
    static constexpr uint64_t encode_loc(ExpertTier tier, uint32_t slot, uint32_t in_slab_pages) noexcept {
        return ((uint64_t) static_cast<uint8_t>(tier) << 62) | (((uint64_t) (slot & 0x3FFFFFu)) << 40) |
               ((uint64_t) in_slab_pages & 0xFFFFFFFFFFull);
    }
    static constexpr ExpertTier decode_tier(uint64_t enc) noexcept {
        return static_cast<ExpertTier>((enc >> 62) & 0x3ull);
    }
    static constexpr uint32_t decode_slot(uint64_t enc) noexcept {
        return (uint32_t) ((enc >> 40) & 0x3FFFFFu);
    }
    static constexpr uint32_t decode_pages(uint64_t enc) noexcept {
        return (uint32_t) (enc & 0xFFFFFFFFFFull);
    }

    // yield_mu_ held: demote slab experts L2 -> L3, drain readers, VirtualUnlock + MEM_DECOMMIT.
    uint64_t demote_slab_locked(L2Slab& s, bool closing) noexcept {
        if (!s.resident.load(std::memory_order_acquire)) return 0;
        // 1. Atomically demote every expert in this slab to Tier::L3 BEFORE flipping slab.resident=false.
        //    (Keep any dynamically L1-promoted expert in L1; only clear its L2 backing entry.)
        for (const auto& item : s.experts) {
            const size_t idx = expert_flat_idx(item.layer, item.expert);
            if (idx < backing_loc_table_.size()) {
                backing_loc_table_[idx] = encode_loc(ExpertTier::L3, 0, 0);
            }
            uint64_t cur = loc_table_[idx].load(std::memory_order_acquire);
            if (decode_tier(cur) == ExpertTier::L2) {
                loc_table_[idx].store(encode_loc(ExpertTier::L3, 0, 0), std::memory_order_release);
            }
        }
        // 2. Prevent any new reader from entering this slab.
        s.resident.store(false, std::memory_order_release);
        // 3. Drain all in-flight L2View readers before unmapping/decommitting pages.
        while (s.active_readers.load(std::memory_order_acquire) != 0) {
            std::this_thread::yield();
        }
        const uint64_t bytes = s.commit_bytes;
        if (s.direct_pinned) {
            if (s.ptr != nullptr && cfg_.pinned_free_fn != nullptr) {
                cfg_.pinned_free_fn(s.ptr, cfg_.pinned_alloc_user);
                s.ptr = nullptr;
            }
            if (bytes > 0) {
                l2_direct_pinned_bytes_.fetch_sub(bytes, std::memory_order_acq_rel);
                l2_vlocked_bytes_.fetch_sub(bytes, std::memory_order_acq_rel);
            }
        } else {
#if defined(_WIN32)
            if (s.ro_mapped) {
                for (auto& rv : s.ro_views) {
                    if (rv.view_base != nullptr) {
                        ::UnmapViewOfFile(rv.view_base);
                        rv.view_base = nullptr;
                        rv.data_ptr = nullptr;
                    }
                }
            } else {
                if (s.vlocked && s.ptr != nullptr && bytes > 0) {
                    ::VirtualUnlock(s.ptr, (SIZE_T) bytes);
                    s.vlocked = false;
                    l2_vlocked_bytes_.fetch_sub(bytes, std::memory_order_acq_rel);
                }
                if (s.ptr != nullptr && bytes > 0) {
                    // MEM_DECOMMIT discards dirty private pages outright -> 0 B written to pagefile.sys!
                    ::VirtualFree(s.ptr, (SIZE_T) bytes, MEM_DECOMMIT);
                }
            }
#endif
        }
        s.commit_bytes = 0;
        if (bytes > 0) {
            l2_committed_bytes_.fetch_sub(bytes, std::memory_order_acq_rel);
            if (!closing) {
                l2_yielded_bytes_.fetch_add(bytes, std::memory_order_acq_rel);
                l2_slabs_decommitted_.fetch_add(1, std::memory_order_acq_rel);
            }
        }
        return bytes;
    }

    bool build_and_load_l2_slabs(const std::string& experts_path, size_t start_rank, std::string& err) {
        const uint64_t slab_cap = (std::max<uint64_t>)(align_up_u64(cfg_.l2_slab_bytes, kSectorBytes), kSectorBytes);
        uint64_t budget_left = cfg_.l2_budget_bytes;
        size_t cur_rank = start_rank;

        struct LoadTask {
            uint64_t file_offset = 0;
            uint32_t stride_bytes = 0;
            uint8_t* dst = nullptr;
        };

        // Phase XT-4 Step 3 (Phase A): Allocate hottest L2 slabs directly in Level Zero Host Pinned USM
        // (`sycl::aligned_alloc_host(4096, ...)` via SYCL-free callback) so `q_copy_->memcpy` executes
        // zero-copy PCIe H2D DMA straight from L2 without any CPU DDR5 staging copy!
        // Any allocation failure or budget cap stops cleanly and lets Phase B fill remaining L2 via RO file-map.
        if (cfg_.l2_direct_pinned_budget_bytes > 0 && cfg_.pinned_alloc_fn != nullptr && cfg_.pinned_free_fn != nullptr) {
            uint64_t pin_budget = (std::min)(cfg_.l2_direct_pinned_budget_bytes, budget_left);
            std::vector<LoadTask> pin_tasks;
            std::unique_ptr<L2Slab> cur;
            uint64_t cur_used = 0;
            size_t slab_start_rank = cur_rank;
            bool pin_oom = false;

            auto flush_pinned_slab = [&]() -> bool {
                if (!cur || cur->experts.empty()) return true;
                const uint64_t commit_b = align_up_u64(cur_used, kSectorBytes);
                void* p = cfg_.pinned_alloc_fn((size_t) commit_b, cfg_.pinned_alloc_user);
                if (p == nullptr) {
                    // Graceful fallback: rewind rank to start of this failed slab so Phase B (RO-map) picks it up.
                    cur_rank = slab_start_rank;
                    budget_left += cur_used;
                    cur.reset();
                    cur_used = 0;
                    pin_oom = true;
                    return false;
                }
                cur->ptr = static_cast<uint8_t*>(p);
                cur->reserve_bytes = commit_b;
                cur->commit_bytes = commit_b;
                cur->direct_pinned = true;
                for (const auto& item : cur->experts) {
                    pin_tasks.push_back(LoadTask{item.file_offset, item.stride_bytes, cur->ptr + item.in_slab_offset});
                }
                slabs_.push_back(std::move(cur));
                cur_used = 0;
                return true;
            };

            while (cur_rank < meta_.ranked.size()) {
                const auto [l, e] = meta_.ranked[cur_rank];
                const uint32_t stride = meta_.expert_stride(l);
                if ((uint64_t) stride > pin_budget || (uint64_t) stride > budget_left) break;
                if (!cur) {
                    cur = std::make_unique<L2Slab>();
                    slab_start_rank = cur_rank;
                }
                if (!cur->experts.empty() && cur_used + stride > slab_cap) {
                    if (!flush_pinned_slab()) break;
                    cur = std::make_unique<L2Slab>();
                    slab_start_rank = cur_rank;
                }
                L2SlabItem it{};
                it.layer = l;
                it.expert = e;
                it.file_offset = meta_.expert_offset(l, e);
                it.stride_bytes = stride;
                it.in_slab_offset = (uint32_t) cur_used;
                cur->experts.push_back(it);
                cur_used += stride;
                pin_budget -= stride;
                budget_left -= stride;
                ++cur_rank;
            }
            if (!pin_oom && cur && !cur->experts.empty()) {
                (void) flush_pinned_slab();
            }

            if (!pin_tasks.empty()) {
                std::sort(pin_tasks.begin(), pin_tasks.end(),
                          [](const LoadTask& a, const LoadTask& b) { return a.file_offset < b.file_offset; });
                if (!parallel_direct_read_tasks(experts_path, pin_tasks, cfg_.l2_load_workers, err)) {
                    return false;
                }
                uint64_t total_pin_bytes = 0;
                uint32_t total_pin_exp = 0;
                for (size_t si = 0; si < slabs_.size(); ++si) {
                    L2Slab& s = *slabs_[si];
                    s.resident.store(true, std::memory_order_release);
                    total_pin_bytes += s.commit_bytes;
                    for (const auto& item : s.experts) {
                        loc_table_[expert_flat_idx(item.layer, item.expert)].store(
                            encode_loc(ExpertTier::L2, (uint32_t) si, item.in_slab_offset / kSectorBytes),
                            std::memory_order_release);
                        ++total_pin_exp;
                    }
                }
                l2_count_ += total_pin_exp;
                l2_committed_bytes_.fetch_add(total_pin_bytes, std::memory_order_release);
                l2_direct_pinned_bytes_.fetch_add(total_pin_bytes, std::memory_order_release);
                l2_vlocked_bytes_.fetch_add(total_pin_bytes, std::memory_order_release);
            }
        }

        if (budget_left == 0 || cur_rank >= meta_.ranked.size()) return true;
        const size_t fallback_slab_begin = slabs_.size();

#if defined(_WIN32)
        // Win32 PAGE_READONLY file-backed L2 mapping (Phase B fallback for remaining L2 budget):
        //   * Consumes 0 B of Private/Pagefile Commit Charge and 0 B of Windows Job Object Commit Limit!
        //   * Completely eliminates WDDM VRAM Commit mirror collisions, enabling L2 = 42..44 GiB on 64 GB DDR5.
        //   * 0 B pagefile swap-out guaranteed (clean read-only pages); Stage 1 UnmapViewOfFile returns physical RAM immediately.
        if (cfg_.use_ro_file_map) {
            const std::wstring wp = widen_utf8(experts_path);
            if (wp.empty()) { err = "Ds4ArenaSource: invalid UTF-8 experts path for RO map"; return false; }
            ro_file_ = ::CreateFileW(wp.c_str(), GENERIC_READ,
                                     FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (ro_file_ == INVALID_HANDLE_VALUE) {
                err = "Ds4ArenaSource: CreateFileW failed for RO L2 map (win32=" + std::to_string(::GetLastError()) + ")";
                return false;
            }
            ro_map_ = ::CreateFileMappingW(ro_file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (ro_map_ == nullptr) {
                err = "Ds4ArenaSource: CreateFileMappingW(PAGE_READONLY) failed (win32=" + std::to_string(::GetLastError()) + ")";
                return false;
            }
            SYSTEM_INFO si{};
            ::GetSystemInfo(&si);
            const uint64_t gran = (si.dwAllocationGranularity > 0u) ? (uint64_t) si.dwAllocationGranularity : 65536ull;

            struct RoPrefetchTask {
                uint64_t file_offset = 0;
                void* view_base = nullptr;
                uint8_t* data_ptr = nullptr;
                size_t view_size = 0;
                uint32_t stride_bytes = 0;
            };
            std::vector<RoPrefetchTask> ptasks;

            std::unique_ptr<L2Slab> cur;
            uint64_t cur_used = 0;
            auto flush_ro_slab = [&]() -> bool {
                if (!cur || cur->experts.empty()) return true;
                cur->ro_mapped = true;
                cur->reserve_bytes = align_up_u64(cur_used, kSectorBytes);
                cur->commit_bytes = cur->reserve_bytes;
                cur->ro_views.reserve(cur->experts.size());
                for (const auto& item : cur->experts) {
                    const uint64_t map_off = (item.file_offset / gran) * gran;
                    const uint64_t delta = item.file_offset - map_off;
                    const size_t view_sz = (size_t) (delta + item.stride_bytes);
                    void* vb = ::MapViewOfFile(ro_map_, FILE_MAP_READ,
                                               (DWORD) (map_off >> 32), (DWORD) (map_off & 0xFFFFFFFFull), view_sz);
                    if (vb == nullptr) {
                        err = "Ds4ArenaSource: MapViewOfFile(FILE_MAP_READ) failed (win32=" +
                              std::to_string(::GetLastError()) + ", off=" + std::to_string(map_off) + ")";
                        return false;
                    }
                    uint8_t* dp = static_cast<uint8_t*>(vb) + delta;
                    cur->ro_views.push_back(L2RoView{vb, dp, view_sz, item.stride_bytes});
                    ptasks.push_back(RoPrefetchTask{item.file_offset, vb, dp, view_sz, item.stride_bytes});
                }
                slabs_.push_back(std::move(cur));
                cur_used = 0;
                return true;
            };

            for (size_t r = cur_rank; r < meta_.ranked.size(); ++r) {
                const auto [l, e] = meta_.ranked[r];
                const uint32_t stride = meta_.expert_stride(l);
                if ((uint64_t) stride > budget_left) break;
                if (!cur) cur = std::make_unique<L2Slab>();
                if (!cur->experts.empty() && cur_used + stride > slab_cap) {
                    if (!flush_ro_slab()) return false;
                    cur = std::make_unique<L2Slab>();
                }
                L2SlabItem it{};
                it.layer = l;
                it.expert = e;
                it.file_offset = meta_.expert_offset(l, e);
                it.stride_bytes = stride;
                it.in_slab_offset = (uint32_t) cur->experts.size();  // view index within slab
                cur->experts.push_back(it);
                cur_used += stride;
                budget_left -= stride;
            }
            if (!flush_ro_slab()) return false;
            if (slabs_.size() <= fallback_slab_begin) return true;

            // Sort in ascending file-offset order and issue OS PrefetchVirtualMemory + parallel page fault-in.
            std::sort(ptasks.begin(), ptasks.end(),
                      [](const RoPrefetchTask& a, const RoPrefetchTask& b) { return a.file_offset < b.file_offset; });

            struct WinMemRangeEntry {
                PVOID VirtualAddress;
                SIZE_T NumberOfBytes;
            };
            using PrefetchFn = BOOL(*)(HANDLE, ULONG_PTR, WinMemRangeEntry*, ULONG);
            PrefetchFn pfn_prefetch = nullptr;
            if (HMODULE hk32 = ::GetModuleHandleW(L"kernel32.dll")) {
                void* sym = reinterpret_cast<void*>(::GetProcAddress(hk32, "PrefetchVirtualMemory"));
                pfn_prefetch = reinterpret_cast<PrefetchFn>(sym);
            }

            const int eff_w = std::clamp(cfg_.l2_load_workers > 0 ? cfg_.l2_load_workers : 4, 1,
                                         (int) (std::min<size_t>)(8, ptasks.size()));
            std::atomic<size_t> next{0};
            std::atomic<uint64_t> sink_acc{0};
            HANDLE self = ::GetCurrentProcess();
            auto touch_worker = [&]() {
                uint64_t local_acc = 0;
                constexpr size_t kBatch = 16;
                WinMemRangeEntry ranges[kBatch];
                for (;;) {
                    const size_t k0 = next.fetch_add(kBatch, std::memory_order_relaxed);
                    if (k0 >= ptasks.size()) break;
                    const size_t k1 = (std::min)(k0 + kBatch, ptasks.size());
                    if (pfn_prefetch != nullptr) {
                        for (size_t k = k0; k < k1; ++k) {
                            ranges[k - k0].VirtualAddress = ptasks[k].data_ptr;
                            ranges[k - k0].NumberOfBytes = ptasks[k].stride_bytes;
                        }
                        pfn_prefetch(self, (ULONG_PTR) (k1 - k0), ranges, 0);
                    }
                    for (size_t k = k0; k < k1; ++k) {
                        const volatile uint8_t* p = ptasks[k].data_ptr;
                        const size_t n = ptasks[k].stride_bytes;
                        for (size_t off = 0; off < n; off += kSectorBytes) {
                            local_acc += p[off];
                        }
                    }
                }
                sink_acc.fetch_add(local_acc, std::memory_order_relaxed);
            };
            std::vector<std::thread> th;
            th.reserve((size_t) eff_w);
            for (int i = 0; i < eff_w; ++i) th.emplace_back(touch_worker);
            for (auto& t : th)
                if (t.joinable()) t.join();
            (void) sink_acc.load(std::memory_order_relaxed);

            uint64_t total_commit = 0;
            uint32_t total_l2_exp = 0;
            for (size_t si = fallback_slab_begin; si < slabs_.size(); ++si) {
                L2Slab& s = *slabs_[si];
                s.resident.store(true, std::memory_order_release);
                total_commit += s.commit_bytes;
                for (size_t vi = 0; vi < s.experts.size(); ++vi) {
                    const auto& item = s.experts[vi];
                    loc_table_[expert_flat_idx(item.layer, item.expert)].store(
                        encode_loc(ExpertTier::L2, (uint32_t) si, (uint32_t) vi),
                        std::memory_order_release);
                    ++total_l2_exp;
                }
            }
            l2_count_ += total_l2_exp;
            l2_committed_bytes_.fetch_add(total_commit, std::memory_order_release);
            return true;
        }
#endif

        std::vector<LoadTask> tasks;

        // Plan slab packing in hot -> cold STRP rank order.
        std::unique_ptr<L2Slab> cur;
        uint64_t cur_used = 0;

        auto flush_slab = [&]() -> bool {
            if (!cur || cur->experts.empty()) return true;
            const uint64_t commit_b = align_up_u64(cur_used, kSectorBytes);
#if defined(_WIN32)
            void* p = ::VirtualAlloc(nullptr, (SIZE_T) commit_b, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
            void* p = alloc_aligned_slab((size_t) commit_b);
#endif
            if (p == nullptr) {
                err = "Ds4ArenaSource: VirtualAlloc failed for L2 slab (" + std::to_string(commit_b) + " B)";
                return false;
            }
            cur->ptr = static_cast<uint8_t*>(p);
            cur->reserve_bytes = commit_b;
            cur->commit_bytes = commit_b;
            const uint32_t slab_idx = (uint32_t) slabs_.size();
            for (const auto& item : cur->experts) {
                tasks.push_back(LoadTask{item.file_offset, item.stride_bytes, cur->ptr + item.in_slab_offset});
            }
            slabs_.push_back(std::move(cur));
            (void) slab_idx;
            cur_used = 0;
            return true;
        };

        for (size_t r = cur_rank; r < meta_.ranked.size(); ++r) {
            const auto [l, e] = meta_.ranked[r];
            const uint32_t stride = meta_.expert_stride(l);
            if ((uint64_t) stride > budget_left) break;
            if (!cur) cur = std::make_unique<L2Slab>();
            if (!cur->experts.empty() && cur_used + stride > slab_cap) {
                if (!flush_slab()) return false;
                cur = std::make_unique<L2Slab>();
            }
            L2SlabItem it{};
            it.layer = l;
            it.expert = e;
            it.file_offset = meta_.expert_offset(l, e);
            it.stride_bytes = stride;
            it.in_slab_offset = (uint32_t) cur_used;
            cur->experts.push_back(it);
            cur_used += stride;
            budget_left -= stride;
        }
        if (!flush_slab()) return false;
        if (slabs_.size() <= fallback_slab_begin) return true;

        // Load all L2 slabs in ascending file-offset order via parallel FILE_FLAG_NO_BUFFERING reads (0 page-cache).
        std::sort(tasks.begin(), tasks.end(),
                  [](const LoadTask& a, const LoadTask& b) { return a.file_offset < b.file_offset; });
        if (!parallel_direct_read_tasks(experts_path, tasks, cfg_.l2_load_workers, err)) {
            return false;
        }

        // Raise soft minimum working set once so VirtualLock succeeds cleanly for multi-GiB L2 slabs.
#if defined(_WIN32)
        if (cfg_.try_virtual_lock) {
            uint64_t planned_commit = 0;
            for (size_t si = fallback_slab_begin; si < slabs_.size(); ++si) planned_commit += slabs_[si]->commit_bytes;
            if (planned_commit > 0) {
                HANDLE self = ::GetCurrentProcess();
                SIZE_T min_ws = 0, max_ws = 0;
                DWORD flags = 0;
                if (::GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
                    const SIZE_T margin = (SIZE_T) 512 << 20;
                    const SIZE_T new_min = min_ws + (SIZE_T) planned_commit + margin;
                    const SIZE_T new_max = max_ws > new_min + margin ? max_ws : new_min + margin;
                    ::SetProcessWorkingSetSizeEx(self, new_min, new_max,
                                                 QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
                }
            }
        }
#endif

        // Apply VirtualLock (best effort) and publish L2 entries in the lock-free location table.
        uint64_t total_commit = 0;
        uint64_t total_vlock = 0;
        uint32_t total_l2_exp = 0;
        for (size_t si = fallback_slab_begin; si < slabs_.size(); ++si) {
            L2Slab& s = *slabs_[si];
#if defined(_WIN32)
            if (cfg_.try_virtual_lock && s.commit_bytes > 0) {
                if (::VirtualLock(s.ptr, (SIZE_T) s.commit_bytes)) {
                    s.vlocked = true;
                    total_vlock += s.commit_bytes;
                }
            }
#endif
            s.resident.store(true, std::memory_order_release);
            total_commit += s.commit_bytes;
            for (const auto& item : s.experts) {
                loc_table_[expert_flat_idx(item.layer, item.expert)].store(
                    encode_loc(ExpertTier::L2, (uint32_t) si, item.in_slab_offset / kSectorBytes),
                    std::memory_order_release);
                ++total_l2_exp;
            }
        }
        l2_count_ += total_l2_exp;
        l2_committed_bytes_.fetch_add(total_commit, std::memory_order_release);
        l2_vlocked_bytes_.fetch_add(total_vlock, std::memory_order_release);
        return true;
    }

    template <class TaskVec>
    static bool parallel_direct_read_tasks(const std::string& path, const TaskVec& tasks, int workers,
                                           std::string& err) {
        if (tasks.empty()) return true;
#if !defined(_WIN32)
        (void) path; (void) workers;
        err = "Ds4ArenaSource: Windows FILE_FLAG_NO_BUFFERING required";
        return false;
#else
        const std::wstring wp = widen_utf8(path);
        if (wp.empty()) { err = "Ds4ArenaSource: invalid UTF-8 experts path"; return false; }
        const int eff_w = std::clamp(workers > 0 ? workers : 4, 1, (int) (std::min<size_t>)(8, tasks.size()));
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        std::mutex emu;
        std::string first_err;

        auto worker = [&]() {
            HANDLE h = ::CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                     nullptr, OPEN_EXISTING,
                                     FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
                                     nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                std::lock_guard<std::mutex> lk(emu);
                if (first_err.empty()) first_err = "Ds4ArenaSource: CreateFileW(NO_BUFFERING) failed for L2 load";
                failed.store(true, std::memory_order_release);
                return;
            }
            for (;;) {
                if (failed.load(std::memory_order_acquire)) break;
                const size_t k = next.fetch_add(1, std::memory_order_relaxed);
                if (k >= tasks.size()) break;
                const auto& t = tasks[k];
                LARGE_INTEGER pos{};
                pos.QuadPart = (LONGLONG) t.file_offset;
                if (!::SetFilePointerEx(h, pos, nullptr, FILE_BEGIN)) {
                    std::lock_guard<std::mutex> lk(emu);
                    if (first_err.empty()) first_err = "Ds4ArenaSource: SetFilePointerEx failed during L2 load";
                    failed.store(true, std::memory_order_release);
                    break;
                }
                size_t done = 0;
                while (done < t.stride_bytes) {
                    const DWORD chunk = (DWORD) (std::min<size_t>)(t.stride_bytes - done, 16u << 20);
                    DWORD got = 0;
                    if (!::ReadFile(h, t.dst + done, chunk, &got, nullptr) || got == 0) {
                        std::lock_guard<std::mutex> lk(emu);
                        if (first_err.empty()) {
                            first_err = "Ds4ArenaSource: ReadFile(NO_BUFFERING) failed during L2 load (win32=" +
                                        std::to_string(::GetLastError()) + ")";
                        }
                        failed.store(true, std::memory_order_release);
                        break;
                    }
                    done += (size_t) got;
                }
            }
            ::CloseHandle(h);
        };

        std::vector<std::thread> th;
        th.reserve((size_t) eff_w);
        for (int i = 0; i < eff_w; ++i) th.emplace_back(worker);
        for (auto& t : th)
            if (t.joinable()) t.join();
        if (failed.load(std::memory_order_acquire)) {
            err = first_err.empty() ? "Ds4ArenaSource: L2 direct load failed" : first_err;
            return false;
        }
        return true;
#endif
    }

    Ds4ArenaConfig cfg_{};
    Ds4PackMetadata meta_{};
    DualNvmeExpertReader l3_reader_;
    std::unique_ptr<std::atomic<uint64_t>[]> loc_table_;
    std::vector<uint64_t> backing_loc_table_;
    std::vector<std::unique_ptr<L2Slab>> slabs_;
    mutable std::mutex yield_mu_;
#if defined(_WIN32)
    HANDLE ro_file_ = INVALID_HANDLE_VALUE;
    HANDLE ro_map_ = nullptr;
#endif

    uint32_t l1_count_ = 0;
    uint32_t l2_count_ = 0;
    std::atomic<uint64_t> l2_committed_bytes_{0};
    std::atomic<uint64_t> l2_direct_pinned_bytes_{0};
    std::atomic<uint64_t> l2_vlocked_bytes_{0};
    std::atomic<uint64_t> l2_yielded_bytes_{0};
    std::atomic<uint32_t> l2_slabs_decommitted_{0};
    uint64_t l2_load_elapsed_us_ = 0;
    bool open_ = false;
};

/// Direct alias binding unmodified AD-492 ServeEvictionGuard to Ds4ArenaSource.
template <class Ds4Ops>
using Ds4ServeEvictionGuard = archi_own::eviction_guard_b70::ServeEvictionGuard<Ds4Ops, Ds4ArenaSource>;

}  // namespace archi_own::ds4_io
