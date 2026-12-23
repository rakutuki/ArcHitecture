// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/native_dense_plan_b70.hpp - ArcHitecture M7-6 (Track B): host-side GGUF shard validation,
// split metadata checking, 2-pass 256-byte aligned VRAM arena planning, and hyper-connection / PLE-key
// index helpers for NativeDense.  Header only, C++20, zero strata/ dependency, no mutable statics.
#pragma once

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::native_dense_plan_b70 {

inline constexpr uint64_t kArenaAlign = 256;
inline constexpr uint8_t kPostNone = 0;
inline constexpr uint8_t kPostQ6KRows = 1;
inline constexpr uint8_t kPostQ8Rows = 2;

enum class HcQ8Mode { Off, On, Auto };

inline HcQ8Mode parse_hc_q8_env(const char* v) {
    if (v == nullptr || *v == 0) return HcQ8Mode::Auto;
    return std::strtol(v, nullptr, 10) != 0 ? HcQ8Mode::On : HcQ8Mode::Off;
}

/// Phase Q-UMA1: process-wide hint set on UMA iGPU startup (especially 24 GiB+ shared cap) so `ARCHI_HC_Q8=Auto`
/// with `hc_side` unconditionally frees BF16 HC projections back to the expert cache (never overrides `ARCHI_HC_Q8=0`).
inline std::atomic<bool>& uma_auto_hc_q8_slot() {
    static std::atomic<bool> flag{false};
    return flag;
}
inline void set_uma_auto_hc_q8(bool v) { uma_auto_hc_q8_slot().store(v, std::memory_order_relaxed); }
inline bool uma_auto_hc_q8() { return uma_auto_hc_q8_slot().load(std::memory_order_relaxed); }

inline bool parse_env_on(const char* v, bool dflt) {
    return v == nullptr || *v == 0 ? dflt : std::strtol(v, nullptr, 10) != 0;
}

inline uint64_t arena_place(uint64_t& cursor, uint64_t bytes) {
    const uint64_t off = (cursor + (kArenaAlign - 1)) & ~(kArenaAlign - 1);
    cursor = off + bytes;
    return off;
}

/// Split metadata tracker across GGUF shards in a single NativeDense::load call.
struct SplitShardValidator {
    uint64_t split_count = 0;
    uint64_t split_tensors = 0;
    std::set<uint64_t> split_numbers;
    bool have_architecture = false;

    template <class CheckArchFn>
    bool validate_shard(bool has_arch, bool has_count, uint64_t count_val,
                        bool has_number, uint64_t number_val,
                        bool has_tensors, uint64_t tensors_val,
                        CheckArchFn&& check_arch, std::string& err) {
        if (has_arch && (!has_number || number_val == 0)) {
            err = check_arch();
            if (!err.empty()) return false;
            have_architecture = true;
            if (has_count && has_number && has_tensors && number_val == 0 && count_val > 1) {
                split_count = count_val;
                split_tensors = tensors_val;
            }
        } else if (!have_architecture || !split_count || !has_count || !has_number || !has_tensors ||
                   count_val != split_count || number_val == 0 || number_val >= split_count ||
                   tensors_val != split_tensors) {
            err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
            return false;
        }
        if (has_number && !split_numbers.insert(number_val).second) {
            err = "native dense: duplicate split shard number";
            return false;
        }
        return true;
    }
};

/// Validates every tensor payload span in a shard for block geometry, overflow, truncation, and overlap.
/// Calls `on_valid_tensor(tensor, bytes)` for each validated tensor (e.g. for optional read-ahead hint).
template <class TensorRange, class BlockGeomFn, class OnValidFn>
inline bool validate_shard_payloads(const TensorRange& tensors, uint64_t payload_bytes,
                                    BlockGeomFn&& block_geom, OnValidFn&& on_valid, std::string& err) {
    std::vector<uint64_t> offsets;
    offsets.reserve(tensors.size());
    for (const auto& t : tensors) offsets.push_back(t.offset);
    std::sort(offsets.begin(), offsets.end());
    if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
        err = "native dense: tensor payload offsets overlap";
        return false;
    }
    for (const auto& tensor : tensors) {
        int block_elements = 0, block_bytes = 0;
        uint64_t elements = 1;
        if (tensor.shape.empty() || !block_geom(tensor.type, block_elements, block_bytes) ||
            tensor.shape[0] % (uint64_t) block_elements != 0) {
            err = "native dense: invalid block geometry " + tensor.name;
            return false;
        }
        for (uint64_t dimension : tensor.shape) {
            if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                err = "native dense: invalid tensor extent " + tensor.name;
                return false;
            }
            elements *= dimension;
        }
        const uint64_t blocks = elements / (uint64_t) block_elements;
        if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
            err = "native dense: tensor byte count overflow " + tensor.name;
            return false;
        }
        const uint64_t bytes = blocks * (uint64_t) block_bytes;
        if (tensor.offset > payload_bytes || bytes > payload_bytes - tensor.offset) {
            err = "native dense: truncated payload " + tensor.name;
            return false;
        }
        const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
        if (next != offsets.end() && bytes > *next - tensor.offset) {
            err = "native dense: overlapping payload " + tensor.name;
            return false;
        }
        on_valid(tensor, bytes);
    }
    return true;
}

/// Splits `<pack_dir>/index.txt` tensor names into hyper-connection side tensors vs all others.
template <class IsHcSideFn>
inline bool scan_hc_side_names(const std::string& pack_dir, IsHcSideFn&& is_hc_side,
                               std::set<std::string>& hc, std::set<std::string>& others, std::string& err) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open " + pack_dir + "/index.txt";
        return false;
    }
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        (is_hc_side(n) ? hc : others).insert(n);
    }
    std::fclose(f);
    return true;
}

/// Adopts resident entries from `side_map` into `main_map` (pointer + resident flag).
template <class TableMap>
inline void adopt_side_table(TableMap& main_map, const TableMap& side_map) {
    for (const auto& [name, ref] : side_map) {
        if (!ref.resident || ref.data == nullptr) continue;
        auto it = main_map.find(name);
        if (it == main_map.end()) continue;
        it->second.data = ref.data;
        it->second.resident = true;
    }
}

/// Marks BF16 hyper-connection entries non-resident in `table_map` and returns the largest BF16 matrix size in bytes.
template <class TableMap>
inline uint64_t detach_hc_bf16_entries(TableMap& table_map) {
    uint64_t largest = 0;
    for (auto& [name, ref] : table_map) {
        if (name.rfind("blk.", 0) != 0 || ref.hc_q8 == nullptr) continue;
        const uint64_t sz = (uint64_t) ref.ne0 * (uint64_t) ref.ne1 * 2;
        if (sz > largest) largest = sz;
        ref.data = nullptr;
        ref.resident = false;
    }
    return largest;
}

/// Computes per-layer and shared native dense byte totals across a set of GGUF tensor descriptors.
template <class TensorRange, class EligibleFn, class SupportedFn, class WeightBytesFn, class LayerIdxFn>
inline void accumulate_layer_bytes(const TensorRange& tensors, int64_t n_layers,
                                   EligibleFn&& is_eligible, SupportedFn&& is_supported,
                                   WeightBytesFn&& weight_bytes, LayerIdxFn&& layer_index_of,
                                   std::vector<uint64_t>& per_layer, uint64_t& shared) {
    for (const auto& tensor : tensors) {
        if (!is_eligible(tensor) || !is_supported((int) tensor.type) ||
            tensor.shape.size() != 2 || tensor.shape[0] > (uint64_t) INT_MAX ||
            tensor.shape[1] > (uint64_t) INT_MAX)
            continue;
        const uint64_t b = weight_bytes((int) tensor.type, (int) tensor.shape[0], (int) tensor.shape[1]);
        const long l = layer_index_of(tensor.name);
        if (tensor.name.find("ple") != std::string::npos || l < 0 || l >= n_layers) shared += b;
        else per_layer[(size_t) l] += b;
    }
}

/// Decides row-rewrite post-op and effective native type for a quantized dense matrix.
struct PostOpChoice {
    int type = 0;
    uint8_t post = kPostNone;
};

inline PostOpChoice select_dense_post_op(int raw_type, bool q6k_rows_ok, int q6k_rows_type,
                                         bool q8_rows_ok, int q8_rows_type) {
    if (raw_type == 14 && q6k_rows_ok) return {q6k_rows_type, kPostQ6KRows};
    if (raw_type == 8 && q8_rows_ok) return {q8_rows_type, kPostQ8Rows};
    return {raw_type, kPostNone};
}

/// Evaluates whether the Q8_0 hyper-connection read beats BF16 and whether fused q8_1 wins.
struct HcQ8BenchOutcome {
    bool faster = false;
    bool fuse = false;
};

inline HcQ8BenchOutcome evaluate_hc_q8_timing(double b1, double b4, double q1, double q4,
                                              double f1, double f4, int fuse_env) {
    const bool fuse = fuse_env >= 0 ? (fuse_env == 1) : (f1 + f4 < q1 + q4);
    const double best = fuse ? (f1 + f4) : (q1 + q4);
    const bool faster = best < 0.99 * (b1 + b4);
    return {faster, faster && fuse};
}

/// Plan entry for one dense matrix (generic over WeightRefT*).
template <class WeightRefT>
struct DensePlanItem {
    WeightRefT* ref = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    uint64_t off = 0;
    uint32_t seq = 0;
    uint32_t shard = 0;
    uint64_t file_offset = 0;
    const void* src = nullptr;
    int ne0 = 0, ne1 = 0;
    uint8_t post = kPostNone;
    std::string name;
    void* dev = nullptr;
};

/// Plan entry for one Q8_0 hyper-connection matrix (from GGUF or quantized from arena BF16).
template <class WeightRefT>
struct HcPlanItem {
    WeightRefT* ref = nullptr;
    uint64_t bytes = 0;
    uint64_t off = 0;
    uint32_t seq = 0;
    bool from_gguf = false;
    uint32_t shard = 0;
    uint64_t file_offset = 0;
    const void* src = nullptr;
    int ne0 = 0, ne1 = 0;
    std::string name;
    void* dev = nullptr;
};

/// Assigns contiguous 256B-aligned offsets inside an arena base pointer to every item.
template <class PlanVec>
inline void bind_arena_pointers(PlanVec& items, void* arena_base) {
    auto* base = static_cast<uint8_t*>(arena_base);
    for (auto& it : items) it.dev = base + it.off;
}

/// Appends BF16-sourced hyper-connection Q8_0 plans from the canonical weight table for tensors not already in `hcs`.
template <class TableMap, class WeightRefT, class InRangeFn, class IsHcNameFn, class Q8RowsOkFn>
inline bool plan_bf16_hc_q8_entries(TableMap& table_map, InRangeFn&& in_range, IsHcNameFn&& is_hc_name,
                                    Q8RowsOkFn&& q8_rows_ok,
                                    std::vector<HcPlanItem<WeightRefT>>& hcs,
                                    uint64_t& hc_total, uint32_t& seq, std::string& err) {
    for (auto& [name, ref] : table_map) {
        if (name.rfind("blk.", 0) != 0 || !in_range(name) || !is_hc_name(name) || ref.data == nullptr ||
            std::any_of(hcs.begin(), hcs.end(), [&ref](const HcPlanItem<WeightRefT>& h) { return h.ref == &ref; }))
            continue;
        if (ref.ne0 > INT_MAX || ref.ne1 > INT_MAX || ref.elements != ref.ne0 * ref.ne1 ||
            ref.bytes != (uint64_t) ref.elements * 2 || !q8_rows_ok((int) ref.ne0)) {
            err = "native dense (ARCHI_HC_Q8): the arena copy of " + name + " is not a BF16 matrix";
            return false;
        }
        const uint64_t nb = (uint64_t) ref.elements / 32;
        const uint64_t bytes = nb * 34;
        hcs.push_back(HcPlanItem<WeightRefT>{&ref, bytes, arena_place(hc_total, bytes), seq++, false, 0, 0, nullptr,
                                             (int) ref.ne0, (int) ref.ne1, name, nullptr});
    }
    return true;
}

/// Checks whether a GGUF hc_q8 tensor is already present on `ref` or in the pending `hcs` plan (M7-6 Audit #3).
template <class WeightRefT>
inline bool is_duplicate_hc_q8(const WeightRefT& ref, const std::vector<HcPlanItem<WeightRefT>>& hcs) {
    return ref.hc_q8 != nullptr ||
           std::any_of(hcs.begin(), hcs.end(), [&ref](const HcPlanItem<WeightRefT>& h) { return h.ref == &ref; });
}

/// Computes total Q8_0 byte footprint of kept hyper-connection entries.
template <class PairVec>
inline uint64_t sum_hc_q8_bytes(const PairVec& kept) {
    uint64_t q8_bytes = 0;
    for (const auto& h : kept) q8_bytes += (uint64_t) h.first->ne0 / 32 * 34 * (uint64_t) h.first->ne1;
    return q8_bytes;
}

/// Merges dense and GGUF-sourced hc_q8 plan items into scan (`seq`) order for the parallel loader.
template <class DenseVec, class HcVec, class JobT, class MakeDenseJobFn, class MakeHcJobFn>
inline std::vector<JobT> build_scan_ordered_jobs(const DenseVec& dense, const HcVec& hcs,
                                                 MakeDenseJobFn&& make_dense, MakeHcJobFn&& make_hc) {
    std::vector<std::pair<uint32_t, JobT>> ordered;
    ordered.reserve(dense.size() + hcs.size());
    for (const auto& p : dense) ordered.emplace_back(p.seq, make_dense(p));
    for (const auto& h : hcs)
        if (h.from_gguf) ordered.emplace_back(h.seq, make_hc(h));
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<JobT> jobs;
    jobs.reserve(ordered.size());
    for (auto& o : ordered) jobs.push_back(std::move(o.second));
    return jobs;
}

}  // namespace archi_own::native_dense_plan_b70
