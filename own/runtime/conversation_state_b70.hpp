// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/conversation_state_b70.hpp - ArcHitecture M7-2 (B3): the parked-conversation state and snapshot logic
// (running-state sizing, checkpoint save / stage / restore, K/V image layout for fp16 / int8 / q4_0 / k8v4, whole-image
// validation, capture estimates, restore with the invalid / transfer_failed split, prefix restore, disk-source
// readers, read limits and the multi-stage (layer split) variants).  Header only, C++20, standard library only.
//
// Self-contained: it knows no engine type.  src/core/conversation_state.cpp and conversation_snapshot.cpp turn the
// engine's QsaState / SessionState / ModelGeometry into the descriptors below (KvGeomDesc, KvLayerDesc,
// StateLayoutDesc) and the engine's GPU calls into GpuTransferOps, then delegate here.  The host images
// (checkpoint, K/V image, saved conversation, view, reuse) are template parameters used structurally, so the engine's
// ConversationCheckpoint / ConversationKv / SavedConversation / ConversationBuffer plug in without being named.
//
// Contracts kept from the engine code this replaces:
//   * every size is computed with checked_mul / checked_add; an overflow is a refusal, never a wrapped number;
//   * validation (validate_* / snapshot_validate) makes no device call and no write: an invalid image is rejected
//     before the first transfer (Restore::invalid); a failure after the first transfer is Restore::transfer_failed
//     and may leave partial state, so the caller must not continue inference from that session;
//   * GPU transfers go through GpuTransferOps.  copy_d2h / copy_h2d are synchronous: the bytes are in place when
//     they return true.  copy_d2h_async / copy_h2d_async only enqueue: the destination is undefined until fence()
//     returned true.  Every batch of async copies is closed by exactly one fence() - also after a failed enqueue, so
//     no copy outlives the call that issued it.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace archi_own::conv_state {

// ---------------------------------------------------------------------------------------------------------------
// 1. overflow-safe size arithmetic

inline bool checked_add(size_t& total, size_t n) {
    if (n > SIZE_MAX - total) return false;
    total += n;
    return true;
}
// out = the product of the factors; false (out untouched) when it does not fit in size_t.
inline bool checked_mul(size_t& out, std::initializer_list<uint64_t> factors) {
    size_t value = 1;
    for (uint64_t factor : factors) {
        if (factor > SIZE_MAX || (factor && value > SIZE_MAX / factor)) return false;
        value *= static_cast<size_t>(factor);
    }
    out = value;
    return true;
}

inline bool fail(std::string& error, const char* message) {
    error = std::string("conversation snapshot: ") + message;
    return false;
}

// ---------------------------------------------------------------------------------------------------------------
// 2. descriptors

// The model geometry, as the runtime-compatibility key of a snapshot (the order is fixed: n_embd, n_layers,
// qsa_interval, ssm_state_size, ssm_k_heads, ssm_v_heads, ssm_d_conv, ssm_conv_channels, ssm_value_dim, n_head,
// n_head_kv, head_dim, idx_q_heads, idx_key_dim, hc, hc_lr, n_expert, n_ff), plus the engine constants the layouts
// depend on.
struct KvGeomDesc {
    std::array<int64_t, 18> key{};
    int64_t page_size = 4;          // KV page granule in cells
    int64_t idx_block = 4;          // the indexer pools one key per idx_block cells
    uint64_t ng_hist = 0, ng_hc_dim = 0;   // the PLE history: ng_hist rows of ng_hc_dim floats
    int64_t q4_block_elems = 32, q4_block_bytes = 18;   // one q4_0 block: 32 values in 18 bytes

    int64_t n_layers() const { return key[1]; }
    int64_t qsa_interval() const { return key[2]; }
    int64_t n_head_kv() const { return key[10]; }
    int64_t head_dim() const { return key[11]; }
    int64_t idx_key_dim() const { return key[13]; }
    int64_t n_qsa_layers() const { return key[2] > 0 ? key[1] / key[2] : 0; }
    int64_t n_gdn_layers() const { return key[1] - n_qsa_layers(); }
    uint64_t q4_bytes_per_head(int64_t head_dim_) const {
        return static_cast<uint64_t>(head_dim_ / q4_block_elems) * static_cast<uint64_t>(q4_block_bytes);
    }
};

// One QSA state's K/V layer: the format flags, the residency mode, the extents and the buffers.  `pools` are the
// authoritative k, v, k_scale, v_scale, pooled buffers (the host copy of a streamed layer); `resident_pools` are the
// VRAM slots (read back only by kv_verify for a ring).  `handle` is handed back to the residency callbacks.
struct KvLayerDesc {
    int kv_mode = 0;                // 0 all resident, 1 streamed, 2 a ring (the drafter's window)
    bool kv_int8 = false, kv_q4 = false, kv_hybrid = false, kv_rot = false;
    int64_t max_cells = 0, n_pages = 0, n_slots = 0, idx_pooled_rows = 0;
    bool host_present = false;      // the authoritative host pools exist
    bool stream_map_ok = false;     // kv_mode 1: the streaming map is complete and matches the pages and slots
    bool ring_ok = false;           // kv_mode 2: the ring's page table and slot pools exist
    std::array<void*, 5> pools{}, resident_pools{};
    const void* handle = nullptr;
    int format() const { return kv_hybrid ? 3 : kv_q4 ? 2 : kv_int8 ? 1 : 0; }
};

// One owned QSA layer: its K/V layer and the indexer's running state.
struct QsaLayerDesc {
    KvLayerDesc kv;
    void* idx_tail = nullptr;
    void* idx_dead = nullptr;
    void* idx_pooled = nullptr;
    void* idx_block_pos = nullptr;
};

// A session (its carve of the layers): the running-state buffers and the owned QSA layers in order.  `layers` is
// filled only for the layers the carve really owns; carve and sizes are re-validated here before it is read.
struct StateLayoutDesc {
    int64_t max_cells = 0;
    int64_t layer_lo = 0, layer_hi = 0, qsa_ord0 = 0, qsa_alloc = 0, gdn_alloc = 0;
    void* gdn_state = nullptr;
    void* ple_hist = nullptr;
    int32_t* ple_prev = nullptr;    // two entries, written by a checkpoint restore; null: not tracked
    bool has_qsa_states = false;
    std::vector<QsaLayerDesc> layers;
    // A session put together by hand (layer_hi 0) owns every layer.
    bool carved() const { return layer_hi > 0; }
};

struct StateSizes {
    size_t gdn = 0, ple = 0, tail = 0, dead = 0, block_pos = 0;
};

// One stage of a layer split: its session, on its device.
struct StageDesc {
    StateLayoutDesc session;
    bool has_session = true;
    int device = 0;
};

// The limits a session file read is held to (see the engine's SessionReadLimits).
struct ReadLimitsDesc {
    uint64_t max_tokens = 0, max_checkpoints = 0, max_kv_layers = 0;
    std::array<int64_t, 18> geometry{};
    std::pair<int64_t, int64_t> layer_range{};
    std::array<uint64_t, 5> max_state_bytes{};
    std::vector<std::array<uint64_t, 5>> max_kv_bytes;
};

// One K/V layer streamed to a file without a host copy (the engine's SessionKvSource).
struct KvSourceDesc {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    std::array<size_t, 5> sizes{};
    std::function<bool(size_t part, size_t offset, void* dst, size_t n)> read;
    std::function<std::string()> error;
};

enum class Restore { restored, invalid, transfer_failed };

// ---------------------------------------------------------------------------------------------------------------
// 3. the GPU boundary

struct GpuTransferOps {
    using CopyFn = std::function<bool(void* dst, const void* src, size_t bytes)>;
    CopyFn copy_d2h, copy_h2d;                  // synchronous
    CopyFn copy_d2h_async, copy_h2d_async;      // enqueue only; complete after fence()
    std::function<bool()> fence;                // every outstanding copy and residency step is done
    std::function<std::string()> last_error;    // the text of the last failed op
    std::function<int(int device)> enter_device;        // makes `device` current, returns the previous one
    std::function<void(int previous)> leave_device;
    // residency steps after a restore: a streamed layer's slots hold the outgoing conversation (map reset); a ring
    // is refilled from the host copy for pages [begin, end)
    std::function<void(const void* layer)> reset_stream_map;
    std::function<void(const void* layer, int64_t begin, int64_t end, int64_t n_slots)> restore_ring;
    std::function<void()> beat;                 // progress heartbeat for long host copies (optional)
};

inline std::string op_error(const GpuTransferOps& ops) {
    return ops.last_error ? ops.last_error() : std::string("no error text");
}

inline bool sync(const GpuTransferOps& ops, std::string& error, const char* prefix = "conversation snapshot synchronize: ") {
    if (ops.fence && ops.fence()) return true;
    error = std::string(prefix) + (ops.fence ? op_error(ops) : std::string("no fence op"));
    return false;
}

// RAII: the device a stage's state lives on, current for a scope.
class DeviceGuard {
public:
    DeviceGuard(const GpuTransferOps& ops, int device) : ops_(ops) {
        if (ops_.enter_device) { previous_ = ops_.enter_device(device); active_ = true; }
    }
    ~DeviceGuard() { if (active_ && ops_.leave_device) ops_.leave_device(previous_); }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
private:
    const GpuTransferOps& ops_;
    int previous_ = 0;
    bool active_ = false;
};

namespace detail {
// a running-state copy: nothing to do for 0 bytes, a missing buffer is a refusal
inline bool state_copy(const GpuTransferOps& ops, const GpuTransferOps::CopyFn& fn, void* dst, const void* src,
                       size_t bytes, std::string& error) {
    if (!bytes) return true;
    if (!dst || !src) return fail(error, "missing running-state buffer");
    if (fn && fn(dst, src, bytes)) return true;
    error = "conversation snapshot running-state copy: " + (fn ? op_error(ops) : std::string("missing copy op"));
    return false;
}
// a K/V copy (device USM, host USM of a streamed layer or plain host memory alike)
inline bool kv_transfer(const GpuTransferOps& ops, const GpuTransferOps::CopyFn& fn, void* dst, const void* src,
                        size_t n, std::string& error) {
    if (!n) return true;
    if (!src || !dst) { error = "conversation snapshot: missing state buffer"; return false; }
    if (fn && fn(dst, src, n)) return true;
    error = "conversation snapshot copy: " + (fn ? op_error(ops) : std::string("missing copy op"));
    return false;
}
template <class T> constexpr T max_of(T a, T b) { return a < b ? b : a; }
template <class T> constexpr T min_of(T a, T b) { return b < a ? b : a; }
inline uint8_t* at(void* base, size_t offset) { return static_cast<uint8_t*>(base) + offset; }
inline const uint8_t* at(const void* base, size_t offset) { return static_cast<const uint8_t*>(base) + offset; }
template <class V> constexpr size_t elem_size = sizeof(typename std::decay_t<V>::value_type);
template <class R> using reuse_kv_t = typename std::decay_t<decltype(std::declval<R&>().kv)>::value_type;
template <class S> using saved_kv_t = typename std::decay_t<decltype(std::declval<S&>().kv)>::value_type;
} // namespace detail

// ---------------------------------------------------------------------------------------------------------------
// 4. K/V image layout and validation

struct KvLayout {
    int format = 0;
    int64_t cells = 0, pooled_rows = 0, page_size = 0;
    size_t data = 0, scales = 0, pooled = 0, value_data = 0, value_scales = 0;
    std::array<size_t, 5> parts() const { return {data, value_data, scales, value_scales, pooled}; }
};

inline bool kv_layout(const KvLayerDesc& st, const KvGeomDesc& g, int64_t upto, bool index, KvLayout& l,
                      std::string& error) {
    const int64_t page = g.page_size;
    if (page <= 0 || g.idx_block <= 0 || g.q4_block_elems <= 0 || g.q4_block_bytes <= 0)
        return fail(error, "invalid K/V geometry");
    if (upto < 0 || upto > st.max_cells || upto > INT64_MAX - (page - 1)) return fail(error, "invalid K/V extent");
    if (st.kv_hybrid && (st.kv_mode == 2 || st.kv_q4 || st.kv_int8))   // a streamed one reads its host copy
        return fail(error, "hybrid K8V4 cannot be a ring and needs distinct format flags");
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    const int64_t heads = g.n_head_kv(), dim = g.head_dim(), idx_dim = g.idx_key_dim();
    if (heads <= 0 || dim <= 0 || dim > INT32_MAX || idx_dim <= 0 ||
        (st.kv_q4 && dim % g.q4_block_elems) || (int8_keys && !st.kv_q4 && dim % 64))
        return fail(error, "invalid K/V geometry");
    const int64_t cells = ((upto + page - 1) / page) * page;
    const size_t per = st.kv_q4 ? static_cast<size_t>(g.q4_bytes_per_head(dim))
                                : static_cast<size_t>(dim) * (int8_keys ? 1 : 2);
    // Include the moving spare row, not only completed blocks: the checkpoint restore reconstructs that row when
    // rewinding to an earlier prefix.
    const int64_t pooled = index && upto > 0 ? upto / g.idx_block + 1 : 0;
    // Format 3 identifies snapshot K8V4 only.  Rotated INT8 K/V (STRATA_KV_ROT=1) is another format (+16): its bytes
    // mean nothing to a state that does not rotate, so an image never restores across the two.  (Q4_0 is always
    // rotated: nothing to tell apart.)
    const int rotated = st.kv_rot && !st.kv_q4 && !st.kv_hybrid ? 16 : 0;
    l = KvLayout{};
    l.format = st.format() + rotated;
    l.cells = cells; l.pooled_rows = pooled; l.page_size = page;
    if (!checked_mul(l.data, {static_cast<uint64_t>(cells), static_cast<uint64_t>(heads), per}) ||
        !checked_mul(l.scales, {static_cast<uint64_t>(cells), static_cast<uint64_t>(heads),
                                int8_keys && !st.kv_q4 ? static_cast<uint64_t>(dim / 64) * 2 : 0}) ||
        !checked_mul(l.pooled, {static_cast<uint64_t>(pooled), static_cast<uint64_t>(idx_dim), sizeof(float)}))
        return fail(error, "K/V byte count overflow");
    l.value_data = l.data;
    l.value_scales = l.scales;
    if (st.kv_hybrid) {
        if (!checked_mul(l.value_data, {static_cast<uint64_t>(cells), static_cast<uint64_t>(heads),
                                        g.q4_bytes_per_head(dim)}))
            return fail(error, "hybrid V byte count overflow");
        l.value_scales = 0;
    }
    return true;
}

// the layer is usable for this extent: pages, slots, residency mode and its buffers
inline bool kv_valid(const KvLayerDesc& st, const KvLayout& l, int64_t upto, std::string& error) {
    if (upto < 0 || upto > st.max_cells || st.n_pages < 0 || l.cells / l.page_size > st.n_pages ||
        st.kv_mode < 0 || st.kv_mode > 2 || st.n_slots <= 0 ||
        (st.kv_mode == 0 && st.n_slots < st.n_pages) ||
        l.pooled_rows > st.idx_pooled_rows || (st.kv_mode != 0 && !st.host_present))
        return fail(error, "invalid K/V extent or missing authoritative host pool");
    if (st.kv_mode == 1 && !st.stream_map_ok) return fail(error, "invalid streaming map");
    if (st.kv_mode == 2 && !st.ring_ok) return fail(error, "invalid draft ring");
    return true;
}

// The bytes of each K/V part (k, v, k_scale, v_scale, pooled) a snapshot of `upto` tokens holds: no state read.
inline bool kv_part_sizes(const KvLayerDesc& st, const KvGeomDesc& g, int64_t upto, bool index,
                          std::array<uint64_t, 5>& sizes, std::string& error) {
    KvLayout l;
    if (!kv_layout(st, g, upto, index, l, error)) return false;
    const auto p = l.parts();
    for (size_t i = 0; i < p.size(); ++i) sizes[i] = p[i];
    return true;
}

// The payload bytes of a whole image of `upto` tokens (no allocation overhead); 0 when the extent is invalid.
inline size_t kv_total_bytes(const KvLayerDesc& st, const KvGeomDesc& g, int64_t upto, bool index) {
    KvLayout l;
    std::string error;
    if (!kv_layout(st, g, upto, index, l, error) || !kv_valid(st, l, upto, error)) return 0;
    size_t total = 0;
    for (size_t n : l.parts())
        if (!checked_add(total, n)) return 0;
    return total;
}

// The bytes a capture of `upto` tokens allocates into `image` (retained capacity counted: the buffers' own
// allocation_peak), refused on overflow.
template <class Kv>
bool kv_capture_bytes(const Kv& image, const KvLayerDesc& st, const KvGeomDesc& g, int64_t upto, bool index,
                      size_t& bytes, std::string& error) {
    KvLayout l;
    if (!kv_layout(st, g, upto, index, l, error) || !kv_valid(st, l, upto, error)) return false;
    const auto sizes = l.parts();
    const std::array<const decltype(image.k)*, 5> buffers = {&image.k, &image.v, &image.k_scale, &image.v_scale,
                                                              &image.pooled};
    bytes = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const size_t n = buffers[i]->allocation_peak(sizes[i]);
        if (n == SIZE_MAX || !checked_add(bytes, n)) return fail(error, "segmented K/V allocation overflow");
    }
    return true;
}

// The estimate of a capture into an empty image; 0 when it cannot be made.
template <class Kv>
size_t kv_capture_estimate(const KvLayerDesc& st, const KvGeomDesc& g, int64_t upto, bool index) {
    size_t bytes = 0;
    std::string error;
    return kv_capture_bytes(Kv{}, st, g, upto, index, bytes, error) ? bytes : 0;
}

// Device (or host-pool) to host image.  A nonzero unchanged_tokens is valid only for storage retained from an image
// actually restored into this session, bounded by every subsequent rewrite.
template <class Kv>
bool kv_save_image(Kv& image, const KvLayerDesc& st, const KvGeomDesc& g, int64_t upto, bool index,
                   const GpuTransferOps& ops, std::string& error, int64_t unchanged_tokens = 0,
                   size_t* reused_bytes = nullptr) {
    KvLayout l;
    if (!kv_layout(st, g, upto, index, l, error) || !kv_valid(st, l, upto, error)) return false;
    if (unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells)
        return fail(error, "invalid unchanged prefix");
    const int64_t whole_cells = (unchanged_tokens / l.page_size) * l.page_size;
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv();
    image.head_dim = g.head_dim();
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim();
    const auto sizes = l.parts();
    const std::array<decltype(&image.k), 5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    for (size_t i = 0; i < dst.size(); ++i) {
        // Recopy the partial page and the indexer's moving spare row.  Completed pages/rows strictly before the
        // first rewritten token remain identical.
        const size_t keep = i == 4 ? (index ? static_cast<size_t>(unchanged_tokens / g.idx_block) *
                                                  static_cast<size_t>(g.idx_key_dim()) * sizeof(float) : 0)
                                   : l.cells ? (sizes[i] / static_cast<size_t>(l.cells)) * static_cast<size_t>(whole_cells) : 0;
        if (keep > dst[i]->size()) return fail(error, "missing reusable prefix");
        dst[i]->resize(sizes[i]);
        const void* src = st.pools[i];
        if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                return detail::kv_transfer(ops, ops.copy_d2h, p, src ? detail::at(src, at) : nullptr, n, error);
            })) return false;
        if (reused_bytes) *reused_bytes += keep;
    }
    return true;
}

// No device calls or destination writes: the image against the layer, for whole-session prevalidation.
template <class Kv>
bool kv_validate_image(const Kv& image, const KvLayerDesc& st, const KvGeomDesc& g, int64_t upto, bool index,
                       std::string& error) {
    KvLayout l;
    if (!kv_layout(st, g, upto, index, l, error) || !kv_valid(st, l, upto, error)) return false;
    const auto sizes = l.parts();
    const std::array<decltype(&image.k), 5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (image.format != l.format || image.cells != l.cells || image.heads != g.n_head_kv() ||
        image.head_dim != g.head_dim() || image.page_size != l.page_size || image.pooled_rows != l.pooled_rows ||
        image.idx_dim != g.idx_key_dim())
        return fail(error, "incompatible K/V geometry");
    for (size_t i = 0; i < src.size(); ++i)
        if (src[i]->size() != sizes[i]) return fail(error, "invalid K/V payload size");
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] && !st.pools[i]) return fail(error, "missing target state buffer");
    return true;
}

// The first `upto` tokens of an image captured at `captured` tokens: the leading bytes of each buffer.  Cells and
// indexer rows past `upto` hold the image's later tokens until a request writes them.
template <class Kv>
bool kv_restore_prefix_image(const Kv& image, const KvLayerDesc& st, const KvGeomDesc& g, int64_t captured,
                             int64_t upto, bool index, const GpuTransferOps& ops, std::string& error) {
    if (upto < 0 || upto > captured) return fail(error, "prefix beyond the captured K/V");
    if (!kv_validate_image(image, st, g, captured, index, error)) return false;
    KvLayout l;   // the prefix's extent; the validation above checked the image against the captured one
    if (!kv_layout(st, g, upto, index, l, error) || !kv_valid(st, l, upto, error)) return false;
    const auto sizes = l.parts();
    const std::array<decltype(&image.k), 5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] > src[i]->size()) return fail(error, "prefix beyond the K/V payload");
    for (size_t i = 0; i < src.size(); ++i) {
        void* dst = st.pools[i];
        if (!src[i]->visit(0, sizes[i], [&](const uint8_t* p, size_t n, size_t at) {
                return detail::kv_transfer(ops, ops.copy_h2d, dst ? detail::at(dst, at) : nullptr, p, n, error);
            })) return false;
    }
    // VRAM slots still contain the outgoing conversation: refill them from the restored authoritative pools before
    // any attention reads.
    if (st.kv_mode == 1 && ops.reset_stream_map) ops.reset_stream_map(st.handle);
    if (st.kv_mode == 2 && upto > 0 && ops.restore_ring) {
        const int64_t end = (upto + l.page_size - 1) / l.page_size;
        ops.restore_ring(st.handle, detail::max_of<int64_t>(0, end - st.n_slots), end, st.n_slots);
    }
    return sync(ops, error, "conversation snapshot residency restore: ");
}

template <class Kv>
bool kv_restore_image(const Kv& image, const KvLayerDesc& st, const KvGeomDesc& g, int64_t upto, bool index,
                      const GpuTransferOps& ops, std::string& error) {
    return kv_restore_prefix_image(image, st, g, upto, upto, index, ops, error);
}

// Diagnostic read-back after a synchronized restore: compares authoritative bytes and the resident ring pages with
// the image through a 64 KiB stack buffer and fingerprints the authoritative payload.  Never changes model state.
template <class Kv>
bool kv_verify_image(const Kv& image, const KvLayerDesc& st, const KvGeomDesc& g, int64_t upto, bool index,
                     const GpuTransferOps& ops, uint64_t& fingerprint, std::string& error) {
    if (!kv_validate_image(image, st, g, upto, index, error)) return false;
    std::array<uint8_t, 65536> buffer;
    uint64_t hash = 1469598103934665603ull;
    auto compare = [&](const void* device, const uint8_t* expected, size_t bytes, bool include_hash) {
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = (std::min)(buffer.size(), bytes - offset);
            if (!detail::kv_transfer(ops, ops.copy_d2h, buffer.data(), detail::at(device, offset), n, error)) return false;
            if (std::memcmp(buffer.data(), expected + offset, n) != 0) return fail(error, "restored K/V bytes differ");
            if (include_hash) for (size_t i = 0; i < n; ++i) { hash ^= buffer[i]; hash *= 1099511628211ull; }
            offset += n;
        }
        return true;
    };
    const std::array<decltype(&image.k), 5> saved = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    for (size_t i = 0; i < saved.size(); ++i) {
        const void* authoritative = st.pools[i];
        if (!saved[i]->visit(0, saved[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return compare(detail::at(authoritative, at), p, n, true);
            })) return false;
    }
    if (st.kv_mode == 2 && image.cells > 0) {
        const int64_t end = image.cells / image.page_size;
        const int64_t begin = detail::max_of<int64_t>(0, end - st.n_slots);
        for (size_t i = 0; i < 4; ++i) {
            if (saved[i]->empty()) continue;
            const size_t page_bytes = saved[i]->size() / static_cast<size_t>(end);
            const void* resident = st.resident_pools[i];
            for (int64_t page = begin; page < end; ++page)
                if (!saved[i]->visit(static_cast<size_t>(page) * page_bytes, page_bytes,
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = static_cast<size_t>(page % st.n_slots) * page_bytes + at -
                                                  static_cast<size_t>(page) * page_bytes;
                            return compare(detail::at(resident, offset), p, n, false);
                        })) return false;
        }
    }
    fingerprint = hash;
    return true;
}

// Disk save without a host copy: the layer's authoritative K/V as a streamed source (same bytes and metadata as
// kv_save_image).  The caller synchronizes first and keeps the state untouched while it is read.  `ops` is kept by
// the source's reader.
inline bool make_kv_source(KvSourceDesc& out, const KvLayerDesc& st, const KvGeomDesc& g, int64_t upto, bool index,
                           const GpuTransferOps& ops, std::string& error) {
    KvLayout l;
    if (!kv_layout(st, g, upto, index, l, error) || !kv_valid(st, l, upto, error)) return false;
    KvSourceDesc s;
    s.format = l.format; s.cells = l.cells; s.heads = g.n_head_kv(); s.head_dim = g.head_dim();
    s.page_size = l.page_size; s.pooled_rows = l.pooled_rows; s.idx_dim = g.idx_key_dim();
    s.sizes = l.parts();
    const auto src = st.pools;
    const auto sizes = s.sizes;
    auto why = std::make_shared<std::string>();
    s.read = [src, sizes, why, ops](size_t part, size_t offset, void* dst, size_t n) {
        if (part >= 5 || offset > sizes[part] || n > sizes[part] - offset) { *why = "K/V read out of range"; return false; }
        return detail::kv_transfer(ops, ops.copy_d2h, dst, src[part] ? detail::at(src[part], offset) : nullptr, n, *why);
    };
    s.error = [why] { return *why; };
    out = std::move(s);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// 5. running-state sizes and targets

inline size_t owned_qsa(const StateLayoutDesc& ss, const KvGeomDesc& g) {
    return static_cast<size_t>(detail::max_of<int64_t>(ss.carved() ? ss.qsa_alloc : g.n_qsa_layers(), 0));
}

// Whole-model sizes: `gdn` covers every GDN layer, the indexer sizes are per QSA layer.
inline bool state_sizes(const KvGeomDesc& g, StateSizes& z, std::string& error) {
    z = {};
    for (size_t i = 0; i < g.key.size(); ++i)
        if (g.key[i] < 0 || (i != 1 && g.key[i] == 0)) return fail(error, "invalid model geometry");
    if (g.idx_block <= 0) return fail(error, "invalid model geometry");
    const uint64_t ssm_state = static_cast<uint64_t>(g.key[3]), ssm_v_heads = static_cast<uint64_t>(g.key[5]);
    const uint64_t d_conv = static_cast<uint64_t>(g.key[6]), conv_channels = static_cast<uint64_t>(g.key[7]);
    const uint64_t idx_dim = static_cast<uint64_t>(g.idx_key_dim());
    size_t recurrence = 0, convolution = 0;
    if (!checked_mul(recurrence, {ssm_state, ssm_v_heads, ssm_state}) ||
        !checked_mul(convolution, {conv_channels, d_conv - 1}) ||
        !checked_add(recurrence, convolution) ||
        !checked_mul(z.gdn, {static_cast<uint64_t>(g.n_gdn_layers()), recurrence, sizeof(float)}) ||
        !checked_mul(z.ple, {g.ng_hist, g.ng_hc_dim, sizeof(float)}) ||
        !checked_mul(z.tail, {static_cast<uint64_t>(g.idx_block - 1), idx_dim, sizeof(float)}) ||
        !checked_mul(z.dead, {idx_dim, sizeof(float)}))
        return fail(error, "running-state byte count overflow");
    z.block_pos = sizeof(int32_t);
    size_t total = 0;
    const uint64_t n_qsa = static_cast<uint64_t>(g.n_qsa_layers());
    if (!checked_mul(total, {n_qsa, z.tail}) || !checked_mul(total, {n_qsa, z.dead}) ||
        !checked_mul(total, {n_qsa, z.block_pos}))
        return fail(error, "indexer byte count overflow");
    return true;
}

// The same for the layers `ss` owns (its carve): `gdn` holds its GDN rows only.
inline bool session_sizes(const KvGeomDesc& g, const StateLayoutDesc& ss, StateSizes& z, std::string& error) {
    if (!state_sizes(g, z, error)) return false;
    const int64_t n_gdn = g.n_gdn_layers(), n_qsa = g.n_qsa_layers();
    if (!ss.carved()) return true;   // every layer
    if (ss.gdn_alloc < 0 || ss.gdn_alloc > n_gdn || ss.qsa_ord0 < 0 || ss.qsa_alloc < 0 ||
        ss.qsa_ord0 > n_qsa || ss.qsa_alloc > n_qsa - ss.qsa_ord0)
        return fail(error, "invalid session layer carve");
    // z.gdn is n_gdn whole rows; the session holds gdn_alloc of them
    z.gdn = n_gdn > 0 ? z.gdn / static_cast<size_t>(n_gdn) * static_cast<size_t>(ss.gdn_alloc) : 0;
    return true;
}

// sizes plus the proof that the session's buffers can hold `tokens` tokens of running state
inline bool checkpoint_targets(const StateLayoutDesc& ss, const KvGeomDesc& g, size_t tokens, StateSizes& z,
                               std::string& error) {
    if (!session_sizes(g, ss, z, error)) return false;
    const size_t owned = owned_qsa(ss, g);
    if (ss.max_cells < 0 || tokens > static_cast<uint64_t>(ss.max_cells) || (z.gdn && !ss.gdn_state) ||
        (owned && (!ss.has_qsa_states || ss.layers.size() < owned)))
        return fail(error, "invalid session running-state targets");
    const uint64_t block = static_cast<uint64_t>(g.idx_block);
    for (size_t j = 0; j < owned; ++j) {
        const auto& st = ss.layers[j];
        size_t pooled_bytes = 0;
        if (!st.idx_tail || !st.idx_dead || !st.idx_block_pos || !st.idx_pooled ||
            st.kv.max_cells < 0 || tokens > static_cast<uint64_t>(st.kv.max_cells) ||
            (tokens && tokens / block >= static_cast<uint64_t>(detail::max_of<int64_t>(0, st.kv.idx_pooled_rows))) ||
            !checked_mul(pooled_bytes, {tokens / block + 1, static_cast<uint64_t>(g.idx_key_dim()), sizeof(float)}))
            return fail(error, "invalid indexer running-state target");
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// 6. checkpoints  (Ckpt: ids, imgs, gdn, ple, tails, dead, block_pos, stage_parts, used, pinned)

template <class Imgs>
bool image_keys(const Imgs& images, size_t tokens) {
    int64_t previous = -1;
    for (const auto& image : images) {
        if (image.start <= previous || image.start < 0 || static_cast<uint64_t>(image.start) >= tokens) return false;
        previous = image.start;
    }
    return true;
}

template <class Ckpt>
bool validate_checkpoint(const Ckpt& c, const StateLayoutDesc& ss, const KvGeomDesc& g, std::string& error) {
    StateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss, g);
    if (c.gdn.size() != z.gdn || c.ple.size() != (ss.ple_hist ? z.ple : 0) ||
        c.tails.size() != layers * z.tail || c.dead.size() != layers * z.dead ||
        c.block_pos.size() != layers * z.block_pos || !image_keys(c.imgs, c.ids.size()))
        return fail(error, "invalid checkpoint running-state payload");
    return true;
}

// the running state, device to host, into `c` (its ids set)
template <class Ckpt>
bool save_checkpoint(Ckpt& c, const StateLayoutDesc& ss, const KvGeomDesc& g, const GpuTransferOps& ops,
                     std::string& error) {
    StateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss, g);
    c.gdn.resize(z.gdn); c.ple.resize(ss.ple_hist ? z.ple : 0);
    c.tails.resize(layers * z.tail); c.dead.resize(layers * z.dead); c.block_pos.resize(layers * z.block_pos);
    if (!detail::state_copy(ops, ops.copy_d2h, c.gdn.data(), ss.gdn_state, c.gdn.size(), error) ||
        !detail::state_copy(ops, ops.copy_d2h, c.ple.data(), ss.ple_hist, c.ple.size(), error)) return false;
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = ss.layers[j];
        if (!detail::state_copy(ops, ops.copy_d2h, c.tails.data() + j * z.tail, st.idx_tail, z.tail, error) ||
            !detail::state_copy(ops, ops.copy_d2h, c.dead.data() + j * z.dead, st.idx_dead, z.dead, error) ||
            !detail::state_copy(ops, ops.copy_d2h, c.block_pos.data() + j * z.block_pos, st.idx_block_pos,
                                z.block_pos, error)) return false;
    }
    return true;
}

// The bytes of a staging area for stage_checkpoint (0 when the session's sizes are invalid).
inline size_t staged_bytes(const StateLayoutDesc& ss, const KvGeomDesc& g) {
    StateSizes z;
    std::string error;
    if (!session_sizes(g, ss, z, error)) return 0;
    return z.gdn + (ss.ple_hist ? z.ple : 0) + owned_qsa(ss, g) * (z.tail + z.dead + z.block_pos);
}

// A checkpoint's save in two steps.  stage copies the running state into `staging` (pinned host memory of staged_bytes;
// the caller has synchronized the device) as one batch of async copies and WAITS for them (one fence, also after a
// failed enqueue); unstage later fills the checkpoint from it on the host.  The order and sizes are those of
// save_checkpoint, packed one after another.
inline bool stage_checkpoint(void* staging, const StateLayoutDesc& ss, const KvGeomDesc& g, size_t tokens,
                             const GpuTransferOps& ops, std::string& error) {
    StateSizes z;
    if (!checkpoint_targets(ss, g, tokens, z, error)) return false;
    if (staged_bytes(ss, g) && staging == nullptr) return fail(error, "missing checkpoint staging");
    auto* p = static_cast<uint8_t*>(staging);
    bool ok = true;
    const char* why = nullptr;
    auto put = [&](size_t offset, const void* src, size_t bytes) {
        if (bytes == 0 || !ok) return;
        if (!src) { ok = false; why = "missing running-state buffer"; return; }
        ok = ops.copy_d2h_async && ops.copy_d2h_async(p + offset, src, bytes);
    };
    const size_t ple = ss.ple_hist ? z.ple : 0;
    size_t at = 0;
    put(at, ss.gdn_state, z.gdn);
    put(at + z.gdn, ss.ple_hist, ple);
    at += z.gdn + ple;
    for (size_t j = 0; j < owned_qsa(ss, g); ++j) {
        const auto& st = ss.layers[j];
        put(at, st.idx_tail, z.tail);
        put(at + z.tail, st.idx_dead, z.dead);
        put(at + z.tail + z.dead, st.idx_block_pos, z.block_pos);
        at += z.tail + z.dead + z.block_pos;
    }
    // close the batch even when an enqueue failed: no copy may outlive this call
    const bool fenced = ops.fence && ops.fence();
    if (ok && fenced) return true;
    error = "conversation checkpoint stage: " +
            (why ? std::string(why) : ops.fence ? op_error(ops) : std::string("no fence op"));
    return false;
}

template <class Ckpt>
bool unstage_checkpoint(Ckpt& c, const void* staging, const StateLayoutDesc& ss, const KvGeomDesc& g,
                        std::string& error) {
    StateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss, g);
    c.gdn.resize(z.gdn); c.ple.resize(ss.ple_hist ? z.ple : 0);
    c.tails.resize(layers * z.tail); c.dead.resize(layers * z.dead); c.block_pos.resize(layers * z.block_pos);
    const auto* p = static_cast<const uint8_t*>(staging);
    if (p == nullptr) return fail(error, "missing checkpoint staging");
    auto take = [&](void* dst, size_t bytes) {
        if (bytes) std::memcpy(dst, p, bytes);
        p += bytes;
    };
    take(c.gdn.data(), c.gdn.size());
    take(c.ple.data(), c.ple.size());
    for (size_t j = 0; j < layers; ++j) {
        take(c.tails.data() + j * z.tail, z.tail);
        take(c.dead.data() + j * z.dead, z.dead);
        take(c.block_pos.data() + j * z.block_pos, z.block_pos);
    }
    return true;
}

// host to device; the session's two-token PLE window follows the checkpoint's last ids.  Ends with a fence.
template <class Ckpt>
bool restore_checkpoint(const Ckpt& c, const StateLayoutDesc& ss, const KvGeomDesc& g, const GpuTransferOps& ops,
                        std::string& error) {
    if (!validate_checkpoint(c, ss, g, error)) return false;
    StateSizes z;
    if (!session_sizes(g, ss, z, error)) return false;
    if (!detail::state_copy(ops, ops.copy_h2d, ss.gdn_state, c.gdn.data(), c.gdn.size(), error) ||
        !detail::state_copy(ops, ops.copy_h2d, ss.ple_hist, c.ple.data(), c.ple.size(), error)) return false;
    for (size_t j = 0; j < owned_qsa(ss, g); ++j) {
        const auto& st = ss.layers[j];
        if (!detail::state_copy(ops, ops.copy_h2d, st.idx_tail, c.tails.data() + j * z.tail, z.tail, error) ||
            !detail::state_copy(ops, ops.copy_h2d, st.idx_dead, c.dead.data() + j * z.dead, z.dead, error) ||
            !detail::state_copy(ops, ops.copy_h2d, st.idx_block_pos, c.block_pos.data() + j * z.block_pos,
                                z.block_pos, error)) return false;
        if (!c.ids.empty()) {
            const size_t row = c.ids.size() / static_cast<size_t>(g.idx_block);
            // the pooled spare row of the block being filled is the (constant) dead key
            if (!detail::state_copy(ops, ops.copy_h2d,
                                    st.idx_pooled ? detail::at(st.idx_pooled, row * static_cast<size_t>(g.idx_key_dim()) * sizeof(float)) : nullptr,
                                    c.dead.data() + j * z.dead, z.dead, error)) return false;
        }
    }
    if (ss.ple_prev) {
        const size_t tokens = c.ids.size();
        ss.ple_prev[0] = tokens >= 2 ? c.ids[tokens - 2] : -1;
        ss.ple_prev[1] = tokens >= 1 ? c.ids[tokens - 1] : -1;
    }
    return sync(ops, error);
}

// A copy of a host vector that beats the watchdog once per 1 MiB slice: parked state sits in pageable memory, and
// a copy that waits on page-in must not look like a stall.
template <class T>
std::vector<T> copy_beating(const std::vector<T>& src, const GpuTransferOps& ops) {
    std::vector<T> out;
    out.reserve(src.size());
    const size_t step = detail::max_of<size_t>(1, (static_cast<size_t>(1) << 20) / sizeof(T));
    for (size_t at = 0; at < src.size(); at += step) {
        out.insert(out.end(), src.begin() + static_cast<std::ptrdiff_t>(at),
                   src.begin() + static_cast<std::ptrdiff_t>((std::min)(src.size(), at + step)));
        if (ops.beat) ops.beat();
    }
    return out;
}

template <class Ckpt>
Ckpt copy_checkpoint_beating(const Ckpt& c, const GpuTransferOps& ops) {
    Ckpt o;
    o.ids = copy_beating(c.ids, ops);
    o.imgs = c.imgs;
    o.used = c.used;
    o.pinned = c.pinned;
    o.gdn = copy_beating(c.gdn, ops);
    o.ple = copy_beating(c.ple, ops);
    o.tails = copy_beating(c.tails, ops);
    o.dead = copy_beating(c.dead, ops);
    o.block_pos = copy_beating(c.block_pos, ops);
    o.stage_parts.reserve(c.stage_parts.size());
    for (const auto& part : c.stage_parts) o.stage_parts.push_back(copy_checkpoint_beating(part, ops));
    return o;
}

template <class Ckpts>
Ckpts copy_checkpoints_beating(const Ckpts& cs, const GpuTransferOps& ops) {
    Ckpts out;
    out.reserve(cs.size());
    for (const auto& c : cs) out.push_back(copy_checkpoint_beating(c, ops));
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// 7. whole snapshots  (View: ids, images, checkpoints, cvec;  Saved: geometry, layer_lo, layer_hi, live, checkpoints,
//    kv, cvec;  Reuse: kv, captured_tokens, unchanged_tokens)

template <class View>
bool live_valid(const View& view, std::string& error) {
    if (view.ids.empty() || !image_keys(view.images, view.ids.size()) ||
        std::any_of(view.ids.begin(), view.ids.end(), [](int32_t id) { return id < 0; }))
        return fail(error, "invalid live token/image metadata");
    return true;
}

// a checkpoint's tokens and pictures start the live ones
template <class Ckpt, class View>
bool checkpoint_prefix(const Ckpt& c, const View& view, std::string& error) {
    if (c.ids.empty() || c.ids.size() > view.ids.size() || !std::equal(c.ids.begin(), c.ids.end(), view.ids.begin()))
        return fail(error, "checkpoint is not a live token prefix");
    size_t image = 0;
    for (const auto& key : view.images) {
        if (static_cast<uint64_t>(key.start) >= c.ids.size()) break;
        if (image >= c.imgs.size() || !(c.imgs[image] == key)) return fail(error, "checkpoint image identity differs");
        ++image;
    }
    if (image != c.imgs.size()) return fail(error, "checkpoint image prefix differs");
    return true;
}

template <class View>
bool view_validate(const View& view, const StateLayoutDesc& ss, const KvGeomDesc& g, std::string& error) {
    StateSizes z;
    if (!checkpoint_targets(ss, g, view.ids.size(), z, error)) return false;
    if (!live_valid(view, error)) return false;
    for (const auto& c : view.checkpoints) {
        if (!c.stage_parts.empty()) return fail(error, "checkpoint is not a live token prefix");
        if (!checkpoint_prefix(c, view, error) || !validate_checkpoint(c, ss, g, error)) return false;
    }
    return true;
}

template <class Ckpt>
bool checkpoint_metadata_bytes(const Ckpt& c, size_t& total) {
    size_t ids = 0, images = 0;
    if (!checked_mul(ids, {c.ids.size(), sizeof(int32_t)}) ||
        !checked_mul(images, {c.imgs.size(), detail::elem_size<decltype(c.imgs)>})) return false;
    for (size_t n : {ids, images, c.gdn.size(), c.ple.size(), c.tails.size(), c.dead.size(), c.block_pos.size()})
        if (!checked_add(total, n)) return false;
    return true;
}

// What a capture of the view allocates (K/V counted as empty images), checkpoint and indexer payloads included.
template <class Kv, class View>
bool snapshot_bytes(const View& view, const StateLayoutDesc& ss, const KvGeomDesc& g, const KvLayerDesc& draft,
                    size_t& bytes, std::string& error) {
    bytes = 0;
    if (!view_validate(view, ss, g, error)) return false;
    StateSizes z;
    if (!session_sizes(g, ss, z, error)) return false;
    size_t ids = 0, images = 0, checkpoints = 0, layers = 0, tails = 0, dead = 0, positions = 0;
    const uint64_t qsa = owned_qsa(ss, g);
    if (!checked_mul(ids, {view.ids.size(), sizeof(int32_t)}) ||
        !checked_mul(images, {view.images.size(), detail::elem_size<decltype(view.images)>}) ||
        !checked_mul(checkpoints, {view.checkpoints.size(), detail::elem_size<decltype(view.checkpoints)>}) ||
        !checked_mul(layers, {qsa + 1, sizeof(Kv)}) ||
        !checked_mul(tails, {qsa, z.tail}) || !checked_mul(dead, {qsa, z.dead}) ||
        !checked_mul(positions, {qsa, z.block_pos})) return fail(error, "snapshot metadata byte count overflow");
    for (size_t n : {ids, images, checkpoints, layers, tails, dead, positions, z.gdn, ss.ple_hist ? z.ple : 0})
        if (!checked_add(bytes, n)) return fail(error, "snapshot byte count overflow");
    for (const auto& c : view.checkpoints)
        if (!checkpoint_metadata_bytes(c, bytes)) return fail(error, "checkpoint byte count overflow");
    const int64_t upto = static_cast<int64_t>(view.ids.size());   // view_validate bounds this by signed max_cells
    for (uint64_t i = 0; i <= qsa; ++i) {
        const auto& st = i == qsa ? draft : ss.layers[static_cast<size_t>(i)].kv;
        const size_t n = kv_capture_estimate<Kv>(st, g, upto, i != qsa);
        if (!n || !checked_add(bytes, n)) return fail(error, "invalid or overflowing K/V byte estimate");
    }
    return true;
}

// The capture estimate includes retained capacity and transient segment directories; it is only an estimate -
// reuse.bytes() requires additional physical RAM.
template <class Reuse, class View>
bool snapshot_capture_bytes(const Reuse& reuse, const View& view, const StateLayoutDesc& ss, const KvGeomDesc& g,
                            const KvLayerDesc& draft, size_t& bytes, std::string& error) {
    using Kv = detail::reuse_kv_t<Reuse>;
    if (!snapshot_bytes<Kv>(view, ss, g, draft, bytes, error)) return false;
    if (reuse.kv.empty()) return true;
    const size_t layers = owned_qsa(ss, g) + 1;
    if (reuse.kv.size() != layers || reuse.unchanged_tokens < 0 ||
        reuse.unchanged_tokens > reuse.captured_tokens || reuse.unchanged_tokens > static_cast<int64_t>(view.ids.size()))
        return fail(error, "invalid retained K/V prefix");
    for (size_t i = 0; i < layers; ++i) {
        const bool index = i + 1 != layers;
        const auto& st = index ? ss.layers[i].kv : draft;
        if (!kv_validate_image(reuse.kv[i], st, g, reuse.captured_tokens, index, error)) return false;
        const size_t fresh = kv_capture_estimate<Kv>(st, g, static_cast<int64_t>(view.ids.size()), index);
        size_t retained = 0;
        if (!kv_capture_bytes(reuse.kv[i], st, g, static_cast<int64_t>(view.ids.size()), index, retained, error))
            return false;
        bytes -= fresh;
        if (!checked_add(bytes, retained)) return fail(error, "retained K/V allocation overflow");
    }
    size_t directory = 0;
    if (!checked_mul(directory, {reuse.kv.capacity() - layers, sizeof(Kv)}) || !checked_add(bytes, directory))
        return fail(error, "retained K/V directory overflow");
    return true;
}

// Capture into a new object so a failure cannot publish a partial snapshot.  The caller admits the estimate and has
// the device idle; this synchronizes once more before reading.  `reuse` is consumed, also on failure.
template <class Saved, class View, class Reuse>
bool snapshot_save(Saved& image, const View& view, const StateLayoutDesc& ss, const KvGeomDesc& g,
                   const KvLayerDesc& draft, const GpuTransferOps& ops, std::string& error, Reuse reuse,
                   size_t* reused_bytes) {
    size_t estimate = 0;
    if (!snapshot_capture_bytes(reuse, view, ss, g, draft, estimate, error) || !sync(ops, error)) return false;
    Saved captured;
    captured.geometry = g.key;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec; captured.checkpoints = copy_checkpoints_beating(view.checkpoints, ops);
    const int64_t unchanged = reuse.kv.empty() ? 0 : reuse.unchanged_tokens;
    captured.kv = std::move(reuse.kv);
    const size_t layers = owned_qsa(ss, g);
    captured.kv.resize(layers + 1);
    if (!save_checkpoint(captured.live, ss, g, ops, error)) return false;
    const int64_t upto = static_cast<int64_t>(view.ids.size());
    for (size_t j = 0; j < layers; ++j)
        if (!kv_save_image(captured.kv[j], ss.layers[j].kv, g, upto, true, ops, error, unchanged, reused_bytes))
            return false;
    // The draft's final cell may not have been computed when the output cap was reached: refresh that page even
    // when the main prefix continued unchanged.
    if (!kv_save_image(captured.kv.back(), draft, g, upto, false, ops, error,
                       detail::max_of<int64_t>(0, unchanged - 1), reused_bytes)) return false;
    image = std::move(captured);
    return true;
}

// Disk save without capturing the K/V on the host: `meta` gets everything but the K/V, `sources` one streamed source
// per QSA layer then the draft.  Nothing is published unless every source was made.
template <class Saved, class View>
bool snapshot_sources(Saved& meta, std::vector<KvSourceDesc>& sources, const View& view, const StateLayoutDesc& ss,
                      const KvGeomDesc& g, const KvLayerDesc& draft, const GpuTransferOps& ops, std::string& error) {
    if (!view_validate(view, ss, g, error) || !sync(ops, error)) return false;
    Saved captured;
    captured.geometry = g.key;
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec; captured.checkpoints = copy_checkpoints_beating(view.checkpoints, ops);
    if (!save_checkpoint(captured.live, ss, g, ops, error)) return false;
    const int64_t upto = static_cast<int64_t>(view.ids.size());
    const size_t layers = owned_qsa(ss, g);
    std::vector<KvSourceDesc> out(layers + 1);
    for (size_t j = 0; j < layers; ++j)
        if (!make_kv_source(out[j], ss.layers[j].kv, g, upto, true, ops, error)) return false;
    if (!make_kv_source(out.back(), draft, g, upto, false, ops, error)) return false;
    meta = std::move(captured);
    sources = std::move(out);
    return true;
}

// Disk sessions: the read limits this session can ever restore - its geometry and layer range, at most
// min(max_tokens, its cells) tokens, `max_checkpoints` checkpoints, the exact running-state sizes and the K/V part
// sizes at that many tokens.  `limits` is written only on success.
inline bool read_limits(ReadLimitsDesc& limits, const StateLayoutDesc& ss, const KvGeomDesc& g,
                        const KvLayerDesc& draft, uint64_t max_tokens, uint64_t max_checkpoints, std::string& error) {
    StateSizes z;
    if (!session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0) return fail(error, "invalid session cells");
    const uint64_t tokens = detail::min_of<uint64_t>(max_tokens, static_cast<uint64_t>(ss.max_cells));
    const size_t layers = owned_qsa(ss, g);
    if (layers && (!ss.has_qsa_states || ss.layers.size() < layers)) return fail(error, "invalid session running-state targets");
    size_t tails = 0, dead = 0, block_pos = 0;
    if (!checked_mul(tails, {layers, z.tail}) || !checked_mul(dead, {layers, z.dead}) ||
        !checked_mul(block_pos, {layers, z.block_pos})) return fail(error, "indexer byte count overflow");
    ReadLimitsDesc l;
    l.max_tokens = tokens;
    l.max_checkpoints = max_checkpoints;
    l.max_kv_layers = layers + 1;
    l.geometry = g.key;
    l.layer_range = std::make_pair(ss.layer_lo, ss.layer_hi);
    l.max_state_bytes = {z.gdn, ss.ple_hist ? z.ple : 0, tails, dead, block_pos};
    l.max_kv_bytes.assign(layers + 1, {});
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = ss.layers[j].kv;
        const int64_t upto = static_cast<int64_t>(detail::min_of<uint64_t>(tokens, static_cast<uint64_t>(detail::max_of<int64_t>(st.max_cells, 0))));
        if (!kv_part_sizes(st, g, upto, true, l.max_kv_bytes[j], error)) return false;
    }
    const int64_t dupto = static_cast<int64_t>(detail::min_of<uint64_t>(tokens, static_cast<uint64_t>(detail::max_of<int64_t>(draft.max_cells, 0))));
    if (!kv_part_sizes(draft, g, dupto, false, l.max_kv_bytes.back(), error)) return false;
    limits = std::move(l);
    return true;
}

// The whole image against the session, without a device call or a write.
template <class Saved>
bool snapshot_validate(const Saved& image, const StateLayoutDesc& ss, const KvGeomDesc& g, const KvLayerDesc& draft,
                       std::string& error) {
    if (!image.live.stage_parts.empty()) return fail(error, "layer-split parking is not supported");
    if (image.geometry != g.key) return fail(error, "incompatible runtime geometry");
    struct Ref { const decltype(image.live.ids)& ids; const decltype(image.live.imgs)& images;
                 const decltype(image.checkpoints)& checkpoints; bool cvec; };
    const Ref view{image.live.ids, image.live.imgs, image.checkpoints, image.cvec};
    if (!view_validate(view, ss, g, error) || !validate_checkpoint(image.live, ss, g, error)) return false;
    const size_t layers = owned_qsa(ss, g);
    if (image.kv.size() != layers + 1) return fail(error, "invalid K/V layer count");
    const int64_t upto = static_cast<int64_t>(image.live.ids.size());
    for (size_t j = 0; j < layers; ++j)
        if (!kv_validate_image(image.kv[j], ss.layers[j].kv, g, upto, true, error)) return false;
    return kv_validate_image(image.kv.back(), draft, g, upto, false, error);
}

// Invalid images are rejected before any device call or write.  A transfer failure may leave partial state: the
// caller MUST NOT continue inference from that session.
template <class Saved>
Restore snapshot_restore(const Saved& image, const StateLayoutDesc& ss, const KvGeomDesc& g, const KvLayerDesc& draft,
                         const GpuTransferOps& ops, std::string& error) {
    if (!snapshot_validate(image, ss, g, draft, error)) return Restore::invalid;
    if (!sync(ops, error)) return Restore::transfer_failed;
    const int64_t upto = static_cast<int64_t>(image.live.ids.size());
    for (size_t j = 0; j < owned_qsa(ss, g); ++j)
        if (!kv_restore_image(image.kv[j], ss.layers[j].kv, g, upto, true, ops, error)) return Restore::transfer_failed;
    if (!kv_restore_image(image.kv.back(), draft, g, upto, false, ops, error) ||
        !restore_checkpoint(image.live, ss, g, ops, error)) return Restore::transfer_failed;
    return Restore::restored;
}

// The K/V of the image's first `upto` tokens (main layers and the draft layer), not its running state: the caller
// mounts a checkpoint taken at `upto`.  The image stays as it is.
template <class Saved>
Restore snapshot_restore_prefix(const Saved& image, int64_t upto, const StateLayoutDesc& ss, const KvGeomDesc& g,
                                const KvLayerDesc& draft, const GpuTransferOps& ops, std::string& error) {
    if (!snapshot_validate(image, ss, g, draft, error)) return Restore::invalid;
    const int64_t captured = static_cast<int64_t>(image.live.ids.size());
    if (upto < 1 || upto > captured) {
        fail(error, "the borrowed prefix is not inside the parked conversation");
        return Restore::invalid;
    }
    if (!sync(ops, error)) return Restore::transfer_failed;
    for (size_t j = 0; j < owned_qsa(ss, g); ++j)
        if (!kv_restore_prefix_image(image.kv[j], ss.layers[j].kv, g, captured, upto, true, ops, error))
            return Restore::transfer_failed;
    if (!kv_restore_prefix_image(image.kv.back(), draft, g, captured, upto, false, ops, error))
        return Restore::transfer_failed;
    return Restore::restored;
}

// ---------------------------------------------------------------------------------------------------------------
// 8. a layer split: each GPU's session (its carve) on its device, in layer order; the draft layer is on the last
// one's.  The image is the one-GPU image's layout - the QSA layers' K/V in layer order, then the draft's - with each
// later GPU's running state in live.stage_parts (and every checkpoint's).  Device calls run on the device that holds
// the state; the caller does not synchronize.

namespace detail {
// the stages' QSA layers in layer order, each with its stage
inline std::vector<std::pair<const KvLayerDesc*, size_t>> split_layers(const std::vector<StageDesc>& stages,
                                                                       const KvGeomDesc& g) {
    std::vector<std::pair<const KvLayerDesc*, size_t>> out;
    for (size_t i = 0; i < stages.size(); ++i)
        for (size_t j = 0; j < owned_qsa(stages[i].session, g) && j < stages[i].session.layers.size(); ++j)
            out.emplace_back(&stages[i].session.layers[j].kv, i);
    return out;
}
inline bool split_stages(const std::vector<StageDesc>& stages, std::string& error) {
    if (stages.size() < 2) return fail(error, "a layer split needs two or more stages");
    for (const auto& st : stages)
        if (!st.has_session) return fail(error, "a layer split stage has no session");
    return true;
}
inline bool sync_on(const GpuTransferOps& ops, int device, std::string& error) {
    const DeviceGuard on(ops, device);
    return sync(ops, error);
}
// the live state and every checkpoint of a split view: a part for each later stage, each valid for its session
template <class View, class Ckpt>
bool split_view_validate(const View& view, const Ckpt* live, const std::vector<StageDesc>& stages,
                         const KvGeomDesc& g, std::string& error) {
    if (!split_stages(stages, error) || !live_valid(view, error)) return false;
    StateSizes z;
    for (const auto& st : stages)
        if (!checkpoint_targets(st.session, g, view.ids.size(), z, error)) return false;
    auto parts_valid = [&](const Ckpt& c) {
        if (c.stage_parts.size() + 1 != stages.size()) return fail(error, "checkpoint parts differ from the split");
        if (!validate_checkpoint(c, stages[0].session, g, error)) return false;
        for (size_t i = 0; i < c.stage_parts.size(); ++i)
            if (c.stage_parts[i].ids.size() != c.ids.size() ||
                !validate_checkpoint(c.stage_parts[i], stages[i + 1].session, g, error))
                return false;
        return true;
    };
    for (const auto& c : view.checkpoints)
        if (!checkpoint_prefix(c, view, error) || !parts_valid(c)) return false;
    return live == nullptr || parts_valid(*live);
}
} // namespace detail

template <class Kv, class View>
bool split_bytes(const View& view, const std::vector<StageDesc>& stages, const KvGeomDesc& g, const KvLayerDesc& draft,
                 size_t& bytes, std::string& error) {
    using Ckpt = typename std::decay_t<decltype(view.checkpoints)>::value_type;
    bytes = 0;
    if (!detail::split_view_validate<View, Ckpt>(view, nullptr, stages, g, error)) return false;
    size_t ids = 0, images = 0, checkpoints = 0, layers = 0;
    const auto qsa = detail::split_layers(stages, g);
    if (!checked_mul(ids, {view.ids.size(), sizeof(int32_t)}) ||
        !checked_mul(images, {view.images.size(), detail::elem_size<decltype(view.images)>}) ||
        !checked_mul(checkpoints, {view.checkpoints.size(), detail::elem_size<decltype(view.checkpoints)>}) ||
        !checked_mul(layers, {static_cast<uint64_t>(qsa.size()) + 1, sizeof(Kv)}))
        return fail(error, "snapshot metadata byte count overflow");
    for (size_t n : {ids, images, checkpoints, layers})
        if (!checked_add(bytes, n)) return fail(error, "snapshot byte count overflow");
    for (const auto& st : stages) {   // each stage's running state, and its tokens again (its part's)
        StateSizes z;
        if (!session_sizes(g, st.session, z, error)) return false;
        const uint64_t n = owned_qsa(st.session, g);
        size_t tails = 0, dead = 0, positions = 0;
        if (!checked_mul(tails, {n, z.tail}) || !checked_mul(dead, {n, z.dead}) || !checked_mul(positions, {n, z.block_pos}))
            return fail(error, "snapshot byte count overflow");
        for (size_t k : {tails, dead, positions, z.gdn, st.session.ple_hist ? z.ple : 0, ids})
            if (!checked_add(bytes, k)) return fail(error, "snapshot byte count overflow");
    }
    for (const auto& c : view.checkpoints) {
        if (!checkpoint_metadata_bytes(c, bytes)) return fail(error, "checkpoint byte count overflow");
        for (const auto& part : c.stage_parts)
            if (!checkpoint_metadata_bytes(part, bytes)) return fail(error, "checkpoint byte count overflow");
    }
    const int64_t upto = static_cast<int64_t>(view.ids.size());
    for (const auto& entry : qsa) {
        const size_t n = kv_capture_estimate<Kv>(*entry.first, g, upto, true);
        if (!n || !checked_add(bytes, n)) return fail(error, "invalid or overflowing K/V byte estimate");
    }
    const size_t n = kv_capture_estimate<Kv>(draft, g, upto, false);
    if (!n || !checked_add(bytes, n)) return fail(error, "invalid or overflowing K/V byte estimate");
    return true;
}

template <class Saved, class View>
bool split_save(Saved& image, const View& view, const std::vector<StageDesc>& stages, const KvGeomDesc& g,
                const KvLayerDesc& draft, const GpuTransferOps& ops, std::string& error) {
    using Kv = detail::saved_kv_t<Saved>;
    size_t estimate = 0;
    if (!split_bytes<Kv>(view, stages, g, draft, estimate, error)) return false;
    for (const auto& st : stages)
        if (!detail::sync_on(ops, st.device, error)) return false;
    Saved captured;
    captured.geometry = g.key;
    captured.live.ids = view.ids;
    captured.live.imgs = view.images;
    captured.cvec = view.cvec;
    captured.checkpoints = copy_checkpoints_beating(view.checkpoints, ops);
    for (size_t i = 0; i < stages.size(); ++i) {
        const DeviceGuard on(ops, stages[i].device);
        std::decay_t<decltype(captured.live)> part;
        part.ids = view.ids;
        part.imgs = view.images;
        auto& target = i == 0 ? captured.live : part;
        if (!save_checkpoint(target, stages[i].session, g, ops, error)) return false;
        if (i > 0) captured.live.stage_parts.push_back(std::move(part));
    }
    const int64_t upto = static_cast<int64_t>(view.ids.size());
    const auto qsa = detail::split_layers(stages, g);
    captured.kv.resize(qsa.size() + 1);
    for (size_t j = 0; j < qsa.size(); ++j) {
        const DeviceGuard on(ops, stages[qsa[j].second].device);
        if (!kv_save_image(captured.kv[j], *qsa[j].first, g, upto, true, ops, error)) return false;
    }
    {
        const DeviceGuard on(ops, stages.back().device);
        if (!kv_save_image(captured.kv.back(), draft, g, upto, false, ops, error)) return false;
    }
    image = std::move(captured);
    return true;
}

template <class Saved>
bool split_validate(const Saved& image, const std::vector<StageDesc>& stages, const KvGeomDesc& g,
                    const KvLayerDesc& draft, std::string& error) {
    if (image.geometry != g.key) return fail(error, "incompatible runtime geometry");
    struct Ref { const decltype(image.live.ids)& ids; const decltype(image.live.imgs)& images;
                 const decltype(image.checkpoints)& checkpoints; bool cvec; };
    const Ref view{image.live.ids, image.live.imgs, image.checkpoints, image.cvec};
    if (!detail::split_view_validate(view, &image.live, stages, g, error)) return false;
    const auto qsa = detail::split_layers(stages, g);
    if (image.kv.size() != qsa.size() + 1) return fail(error, "invalid K/V layer count");
    const int64_t upto = static_cast<int64_t>(image.live.ids.size());
    for (size_t j = 0; j < qsa.size(); ++j)
        if (!kv_validate_image(image.kv[j], *qsa[j].first, g, upto, true, error)) return false;
    return kv_validate_image(image.kv.back(), draft, g, upto, false, error);
}

template <class Saved>
Restore split_restore(const Saved& image, const std::vector<StageDesc>& stages, const KvGeomDesc& g,
                      const KvLayerDesc& draft, const GpuTransferOps& ops, std::string& error) {
    if (!split_validate(image, stages, g, draft, error)) return Restore::invalid;
    for (const auto& st : stages)
        if (!detail::sync_on(ops, st.device, error)) return Restore::transfer_failed;
    const int64_t upto = static_cast<int64_t>(image.live.ids.size());
    const auto qsa = detail::split_layers(stages, g);
    for (size_t j = 0; j < qsa.size(); ++j) {
        const DeviceGuard on(ops, stages[qsa[j].second].device);
        if (!kv_restore_image(image.kv[j], *qsa[j].first, g, upto, true, ops, error)) return Restore::transfer_failed;
    }
    {
        const DeviceGuard on(ops, stages.back().device);
        if (!kv_restore_image(image.kv.back(), draft, g, upto, false, ops, error)) return Restore::transfer_failed;
    }
    for (size_t i = 0; i < stages.size(); ++i) {   // restore_checkpoint synchronizes its device
        const DeviceGuard on(ops, stages[i].device);
        if (!restore_checkpoint(i == 0 ? image.live : image.live.stage_parts[i - 1], stages[i].session, g, ops, error))
            return Restore::transfer_failed;
    }
    return Restore::restored;
}

} // namespace archi_own::conv_state
