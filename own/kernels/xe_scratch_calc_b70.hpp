// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_scratch_calc_b70.hpp - Phase 17 Track X2: the host-side pure logic of src/kernels/xe/{qsa,gr,shared_expert,
// kv_stream,qsa_select,router}.cpp: geometry validation, scratch / workspace / block sizes and offsets, pointer checks,
// override state and env switches.  Standard library only (no SYCL, no strata/ headers).
#pragma once

#include <cstddef>
#include "runtime/env_b70.hpp"
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

#include "kernels/xe_host_meta_b70.hpp"

namespace own::xe_scratch_calc {

using own::xe_host_meta::env_default_on;
using own::xe_host_meta::env_int_or;

// ---- qsa.cpp: QsaShapes' mirror and its validation ------------------------------------------------------------------
struct QsaGeom {
    int64_t n_head, n_head_kv, head_dim, n_rot, idx_n_head, idx_dim, idx_block, idx_top_k, page_size;
};
// "" when the geometry is usable, else the message (without the "qsa: " prefix the bridge adds)
inline std::string qsa_geom_error(const QsaGeom& s, const char* who) {
    const std::string w = who;
    if (s.n_head <= 0 || s.n_head_kv <= 0 || s.head_dim <= 0 || s.idx_dim <= 0 || s.idx_n_head <= 0 || s.idx_block < 2 ||
        s.page_size < 1)
        return w + ": geometry is not set up";
    if (s.n_head % s.n_head_kv != 0)
        return w + ": n_head " + std::to_string(s.n_head) + " is not a multiple of n_head_kv " + std::to_string(s.n_head_kv);
    if (s.head_dim % 4 != 0)
        return w + ": head_dim " + std::to_string(s.head_dim) + " must be a multiple of 4 (the gather copies 8 bytes)";
    if (s.n_rot <= 0 || s.n_rot % 2 != 0 || s.n_rot > s.head_dim || s.n_rot > s.idx_dim)
        return w + ": n_rot " + std::to_string(s.n_rot) + " must be even and <= head_dim and idx_dim";
    if (s.idx_n_head > 32) return w + ": idx_n_head " + std::to_string(s.idx_n_head) + " > 32 (one warp per indexer head)";
    return {};
}

// ---- gr.cpp: gr_workspace_init's one table of five regions (xn, xq, lq, gated, lo), each 16-byte aligned ------------------
struct GrWorkspaceCalc {
    std::size_t offset[5];
    std::size_t bytes;
};
inline GrWorkspaceCalc gr_workspace_calc(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    const std::size_t hc_dim = (std::size_t) hc * (std::size_t) n_embd;
    const std::size_t sz[5] = {
        hc_dim * sizeof(float),                  // 0: xn
        hc_dim * sizeof(std::uint16_t),          // 1: xq
        (std::size_t) hc_lr * sizeof(std::uint16_t),  // 2: lq
        hc_dim * sizeof(float),                  // 3: gated
        (std::size_t) hc_lr * sizeof(float),     // 4: lo (FP32 activation experiment)
    };
    GrWorkspaceCalc c{};
    for (int k = 0; k < 5; ++k) {
        c.offset[k] = c.bytes;
        c.bytes += (sz[k] + 15) & ~(std::size_t) 15;
    }
    return c;
}

// ---- shared_expert.cpp ----------------------------------------------------------------------------------------------
inline std::size_t round_up(std::size_t n, std::size_t b) { return (n + b - 1) / b * b; }
// gate (n_ff f32) | up (n_ff f32) | q8_0 (n_ff/32*34) | q8k (n_ff/256*292) | g (1 f32), 16-byte aligned
struct SharedExpertScratch {
    std::uint64_t gate_off, up_off, q8_0_off, q8k_off, g_off, bytes;
};
inline SharedExpertScratch shared_expert_scratch(int64_t n_ff) {
    const std::uint64_t a = round_up((std::uint64_t) n_ff * 4, 16);
    const std::uint64_t q0 = round_up((std::uint64_t) (n_ff / 32) * 34, 16);
    const std::uint64_t qk = round_up((std::uint64_t) (n_ff / 256) * 292, 16);
    return {0, a, a * 2, a * 2 + q0, a * 2 + q0 + qk, a * 2 + q0 + qk + 32};
}
inline std::uint64_t shared_expert_scratch_bytes(int64_t n_ff) { return shared_expert_scratch(n_ff).bytes; }

// ---- kv_stream.cpp: kv_block_bytes (fmt: 0 F16, 1 INT8, 2 Q4, 3 hybrid) ---------------------------------------------------
constexpr int kKvQ8Group = 64, kKvQk4 = 32;
constexpr std::size_t kKvBlockQ4Bytes = 18;   // block_q4_0
inline std::uint64_t kv_q4_bytes_per_head(int head_dim) { return (std::uint64_t) (head_dim / kKvQk4) * kKvBlockQ4Bytes; }
inline std::uint64_t kv_block_bytes(int64_t n_head_kv, int64_t page_size, int64_t head_dim, int fmt) {
    const std::uint64_t rows = (std::uint64_t) (n_head_kv * page_size);
    if (fmt == 3)
        return rows * (std::uint64_t) head_dim + rows * (std::uint64_t) (head_dim / kKvQ8Group) * 2 +
               rows * kv_q4_bytes_per_head((int) head_dim);
    if (fmt == 2) return rows * kv_q4_bytes_per_head((int) head_dim) * 2;
    return fmt == 1 ? rows * (std::uint64_t) head_dim * 2 + rows * (std::uint64_t) (head_dim / kKvQ8Group) * 2 * 2
                    : rows * (std::uint64_t) head_dim * 2 * 2;
}

// ---- qsa_select.cpp -------------------------------------------------------------------------------------------------
// ARCHI_QSA_SEL_OWN / _OWN_VAR (read at each call; the prof override, >= 0, takes precedence)
struct SelOverride {
    int own = -1, var = -1;
    bool own_on() const {
        if (own >= 0) return own != 0;
        return env_int_or("ARCHI_QSA_SEL_OWN", 1) != 0;
    }
    int own_var(int n_variants) const {
        int v = var;
        if (v < 0) v = env_int_or("ARCHI_QSA_SEL_OWN_VAR", 0);
        return v >= 0 && v < n_variants ? v : 0;
    }
};
// ARCHI_QSA_ROWS=1 (exactly "1"), ARCHI_SELECT_SIMT (unset = on, strtol != 0), ARCHI_TOPK_OLD (set at all)
inline bool qsa_rows_env() {
    const char* v = archi::env::get("ARCHI_QSA_ROWS");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline bool select_simt_env() {
    const char* v = archi::env::get("ARCHI_SELECT_SIMT");
    return v == nullptr || std::strtol(v, nullptr, 10) != 0;
}
inline bool topk_old_env() { return archi::env::get("ARCHI_TOPK_OLD") != nullptr; }

// the per-device memo of topk_b70_1024_fits: `probe` asks the kernel once a device
template <class Dev>
class DeviceFlagMemo {
public:
    template <class Probe>
    bool get(const Dev& dev, Probe&& probe) {
        std::lock_guard<std::mutex> lock(mu_);
        if (auto it = memo_.find(dev); it != memo_.end()) return it->second;
        return memo_.emplace(dev, (bool) probe()).first->second;
    }

private:
    std::mutex mu_;
    std::unordered_map<Dev, bool> memo_;
};

// ---- router.cpp -----------------------------------------------------------------------------------------------------
inline bool router_ptr_valid(const void* p, std::size_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
inline bool router_overlap(const void* a, std::size_t an, const void* b, std::size_t bn) {
    const auto ap = reinterpret_cast<std::uintptr_t>(a), bp = reinterpret_cast<std::uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
// ARCHI_ROUTER_OWN (unset or empty = 1), read once; the test hook (router_own_override, >= 0) takes precedence
inline int router_own_mode_env() {
    static const int v = env_int_or("ARCHI_ROUTER_OWN", 1);
    return v;
}

}  // namespace own::xe_scratch_calc
