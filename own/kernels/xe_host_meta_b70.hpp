// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/xe_host_meta_b70.hpp - Phase 17 Track X2: the host-side pure logic of src/kernels/xe/{iq_kernels,iq_mmq,
// native_mmvq,matrix_report}.cpp (row geometry, support predicates, layout sizes, shape validation, override state, env
// switches).  Standard library only: no SYCL, no strata/ headers; the .cpp bridges keep the launches and static_assert the
// block sizes below against the real block structs.
#pragma once

#include <cstddef>
#include "runtime/env_b70.hpp"
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>

namespace own::xe_host_meta {

// ---- env helpers (the three spellings the bridges used) -------------------------------------------------------------
// unset or empty -> def, else atoi
inline int env_int_or(const char* name, int def) {
    const char* e = archi::env::get(name);
    return e != nullptr && e[0] != 0 ? std::atoi(e) : def;
}
// strtol != 0 (unset -> false)
inline bool env_nonzero(const char* name) {
    const char* v = archi::env::get(name);
    return v != nullptr && std::strtol(v, nullptr, 10) != 0;
}
// unset or empty -> true, else first char != '0'
inline bool env_default_on(const char* name) {
    const char* v = archi::env::get(name);
    return v == nullptr || v[0] == '\0' || v[0] != '0';
}

// ---- the engine's own type ids (include/strata/kernels/native_mmvq.hpp: kXeTypeBase + 1 / + 2) -------------------------
constexpr int kTypeQ6KRows = 0x58530001, kTypeQ8Rows = 0x58530002;
constexpr std::size_t kQ81Bytes = 36;   // block_q8_1: half2 ds + 32 x int8

// ---- iq_kernels.cpp: block geometry ---------------------------------------------------------------------------------
constexpr std::size_t kBlkIq2xxs = 66, kBlkIq2xs = 74, kBlkIq3xxs = 98, kBlkIq4nl = 18, kBlkIq3s = 110, kBlkIq2s = 82,
                      kBlkIq1m = 56, kBlkIq1s = 50, kBlkIq4xs = 136, kBlkQ2K = 84, kBlkQ3K = 110, kBlkQ2_0 = 18,
                      kBlkQ4K = 144, kBlkQ5K = 176, kBlkQ51 = 24, kBlkQ80 = 34, kBlkQ50 = 22, kBlkQ40 = 18, kBlkQ41 = 20,
                      kBlkQ6K = 210, kBlkTq2t = 34, kBlkTqk6 = 26, kBlkTqk7 = 30;

inline std::size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 16: return (std::size_t) (n / 256) * kBlkIq2xxs;
        case 17: return (std::size_t) (n / 256) * kBlkIq2xs;
        case 18: return (std::size_t) (n / 256) * kBlkIq3xxs;
        case 20: return (std::size_t) (n / 32) * kBlkIq4nl;
        case 21: return (std::size_t) (n / 256) * kBlkIq3s;
        case 22: return (std::size_t) (n / 256) * kBlkIq2s;
        case 29: return (std::size_t) (n / 256) * kBlkIq1m;
        case 19: return (std::size_t) (n / 256) * kBlkIq1s;
        case 23: return (std::size_t) (n / 256) * kBlkIq4xs;
        case 10: return (std::size_t) (n / 256) * kBlkQ2K;
        case 11: return (std::size_t) (n / 256) * kBlkQ3K;
        case 42: return (std::size_t) (n / 64) * kBlkQ2_0;
        case 12: return (std::size_t) (n / 256) * kBlkQ4K;
        case 13: return (std::size_t) (n / 256) * kBlkQ5K;
        case 7: return (std::size_t) (n / 32) * kBlkQ51;
        case 8: return (std::size_t) (n / 32) * kBlkQ80;
        case 6: return (std::size_t) (n / 32) * kBlkQ50;
        case 2: return (std::size_t) (n / 32) * kBlkQ40;
        case 3: return (std::size_t) (n / 32) * kBlkQ41;
        case 14: return (std::size_t) (n / 256) * kBlkQ6K;
        case 30: return (std::size_t) n * 2;   // BF16
        case 144: return (std::size_t) (n / 128) * kBlkTq2t;
        case 145: return (std::size_t) (n / 128) * kBlkTqk6;
        case 146: return (std::size_t) (n / 128) * kBlkTqk7;
        default: return 0;
    }
}

// the formats iq_gemm_grouped_f16 dequantizes into its tile (the same list is in iq_gemm_f16.cpp)
inline bool in_iq_gemm(int t) {
    return t == 16 || t == 17 || t == 18 || t == 19 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 ||
           t == 144 || t == 145 || t == 146;
}
inline bool is_iq(int t) {
    return in_iq_gemm(t) || t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 6 || t == 7 || t == 8 || t == 2 ||
           t == 3;
}

inline bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type = -1) noexcept {
    if (up_type >= 0 && up_type != gu_type)   // a mixed layer: each of gate and up as a gate/up type of its own
        return up_type != 30 && gu_type != 30 && native_expert_supported(gu_type, d_type, n_embd, n_ff) &&
               native_expert_supported(up_type, d_type, n_embd, n_ff);
    if (gu_type == 30 || d_type == 30)   // BF16: both sides, rows of whole value pairs
        return gu_type == 30 && d_type == 30 && n_embd > 0 && n_ff > 0 && n_embd % 32 == 0 && n_ff % 32 == 0;
    const bool gu = in_iq_gemm(gu_type) ? gu_type != 20
                                        : gu_type == 12 || gu_type == 13 || gu_type == 14 || gu_type == 8 ||
                                          gu_type == 6 || gu_type == 2 || gu_type == 3 || gu_type == 10 || gu_type == 11;
    const bool d = d_type == 20 || d_type == 23 || d_type == 42 || d_type == 6 || d_type == 7 || d_type == 8 ||
                   d_type == 2 || d_type == 3 || d_type == 14 || d_type == 10 || d_type == 11 || d_type == 12 ||
                   d_type == 13 || d_type == 16 || d_type == 17 || d_type == 18 || d_type == 21 || d_type == 22 ||
                   d_type == 144 || d_type == 145 || d_type == 146;
    const auto qk = [](int t) {
        return t == 20 || t == 6 || t == 7 || t == 8 || t == 2 || t == 3 ? 32 : t == 42 ? 64 : t >= 144 && t <= 146 ? 128 : 256;
    };
    return gu && d && n_embd > 0 && n_ff > 0 && n_embd % qk(gu_type) == 0 && n_ff % qk(d_type) == 0 &&
           n_embd % 256 == 0;   // the dequantizers write whole 256-value pieces of a gate/up row
}

// the byte layout of one expert (gate | up | down) the engine's NativeExpertLayout copies
struct ExpertLayoutCalc {
    int gu_type = 0, up_type = 0, d_type = 0;
    int64_t n_embd = 0, n_ff = 0;
    std::size_t gu_row = 0, up_row = 0, d_row = 0, up_off = 0, down_off = 0, bytes = 0;
};
inline ExpertLayoutCalc expert_layout_calc(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type = -1) {
    ExpertLayoutCalc L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.up_type = up_type >= 0 ? up_type : gu_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.up_row = iq_row_bytes(L.up_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (std::size_t) n_ff * L.gu_row;
    L.down_off = L.up_off + (std::size_t) n_ff * L.up_row;
    L.bytes = L.down_off + (std::size_t) n_embd * L.d_row;
    return L;
}

inline std::size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const std::size_t f = (std::size_t) cap * (std::size_t) n_ff * sizeof(float);
    return 3 * ((f + 255) & ~(std::size_t) 255) +
           (((std::size_t) cap * (std::size_t) (n_ff / 32) * kQ81Bytes + 255) & ~(std::size_t) 255);
}

// ARCHI_EXP_MODE: unset/<0 or 8 = mode 8 allowed (upstream's modes 1-7 are gfx906's and not here)
inline bool exp_mode8_env() {
    static const int env = [] {
        const char* v = archi::env::get("ARCHI_EXP_MODE");
        return v != nullptr ? (int) std::strtol(v, nullptr, 10) : -1;
    }();
    return env < 0 || env == 8;
}
inline bool grouped_v1_env() {
    static const bool v1 = [] {
        const char* v = archi::env::get("ARCHI_GROUPED_V1");
        return v != nullptr && v[0] == '1';
    }();
    return v1;
}

// hadamard_device_signs' host cache: one device vector a (engine device, host vector, width); `make` runs under the lock
// the first time a key is asked and returns the device pointer
template <class Ptr>
class SignTable {
public:
    template <class Make>
    Ptr get(int device, const float* host, int width, Make&& make) {
        std::lock_guard<std::mutex> lock(mu_);
        Ptr& d = table_[std::make_tuple(device, host, width)];
        if (d == nullptr) d = make();
        return d;
    }

private:
    std::mutex mu_;
    std::map<std::tuple<int, const float*, int>, Ptr> table_;
};

// ---- iq_mmq.cpp -----------------------------------------------------------------------------------------------------
// the types' row geometry (QK values a block of BSZ bytes); Q2_K reads 512 values per 256 of the row, but
// iq_mmq_row_bytes counts the row's own 256 a block
struct MmqGeo { int qk; std::size_t bsz; };
inline MmqGeo mmq_geo(int t) {
    switch (t) {
        case 16: return {256, kBlkIq2xxs};
        case 17: return {256, kBlkIq2xs};
        case 18: return {256, kBlkIq3xxs};
        case 19: return {256, kBlkIq1s};
        case 20: return {32, kBlkIq4nl};
        case 21: return {256, kBlkIq3s};
        case 22: return {256, kBlkIq2s};
        case 23: return {256, kBlkIq4xs};
        case 29: return {256, kBlkIq1m};
        case 42: return {64, kBlkQ2_0};
        case 8: return {32, kBlkQ80};
        case 14: return {256, kBlkQ6K};
        case 6: return {32, kBlkQ50};
        case 12: return {256, kBlkQ4K};
        case 13: return {256, kBlkQ5K};
        case 11: return {256, kBlkQ3K};
        case 10: return {256, kBlkQ2K};   // row bytes use cols / 256 (see iq_mmq_row_bytes)
        case kTypeQ6KRows: return {256, kBlkQ6K};
        case kTypeQ8Rows: return {32, kBlkQ80};
        default: return {0, 0};
    }
}
inline bool iq_mmq_type_sums(int t) { return t == 12 || t == 13; }   // has_min
inline bool iq_mmq_type_dup(int t) { return t == 10; }
inline bool iq_mmq_type_ok(int t) { return mmq_geo(t).qk != 0; }
inline std::size_t iq_mmq_row_bytes(int t, int64_t cols) {
    if (!iq_mmq_type_ok(t)) return 0;
    const MmqGeo g = mmq_geo(t);
    return (std::size_t) (cols / (t == 10 ? 256 : g.qk)) * g.bsz;
}
inline std::size_t iq_mmq_act_bytes(int64_t rows, int64_t cols) { return (std::size_t) (rows * cols + 2 * rows * (cols / 32) * 4); }

// intel_shape_of's int8 XMX combination test (a combination's m/n/k fields, 0 = a range up to max_*)
inline bool int8_xmx_dim_ok(std::size_t size, std::size_t max_size, std::size_t want) {
    return size == want || (size == 0 && max_size >= want);
}
// ARCHI_NO_XMX=1 -> shape 0 (the strtol != 0 spelling)
inline bool no_xmx_env() { return env_nonzero("ARCHI_NO_XMX"); }
inline bool force_probe_kernel_env() {
    const char* fp = archi::env::get("ARCHI_FORCE_PROBE_KERNEL");
    return fp != nullptr && fp[0] == '1' && fp[1] == '\0';
}

// ARCHI_IQ_MMQ_OWN / _OWN_VAR with the prof override (mode >= 0 takes precedence), read at each call
struct MmqOverride {
    int mode = -1, var = 0;
    bool own_env() const {
        if (mode >= 0) return mode != 0;
        return env_int_or("ARCHI_IQ_MMQ_OWN", 1) != 0;
    }
    int own_var(int n_variants) const {
        int v = var;
        if (mode < 0) v = env_int_or("ARCHI_IQ_MMQ_OWN_VAR", 0);
        return v < 0 ? 0 : v > n_variants - 1 ? n_variants - 1 : v;
    }
};

// ---- native_mmvq.cpp ------------------------------------------------------------------------------------------------
constexpr int kMmvqBlock = 32, kMmvqMaxNcols = 8;

inline void validate_shape(int n_in, int ncols, int block_elems = kMmvqBlock) {
    if (n_in <= 0 || n_in % block_elems != 0)
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    if (ncols < 1 || ncols > kMmvqMaxNcols) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
}
inline void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0)
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
}

// the five formats own::mmvq_b70 covers, and the divisor n_in must have for them
constexpr bool is_own5(int t) { return t == kTypeQ8Rows || t == kTypeQ6KRows || t == 12 || t == 13 || t == 23; }
constexpr int own5_div(int t) { return t == kTypeQ8Rows ? kMmvqBlock : 256; }
inline bool q6_k_rows_ok(int n_in) noexcept { return n_in > 0 && n_in % 512 == 0; }
inline bool q8_0_rows_ok(int n_in) noexcept { return n_in > 0 && n_in % 64 == 0; }

inline bool mmvq_supported(int t) noexcept {
    return t == kTypeQ6KRows || t == kTypeQ8Rows || t == 2 || t == 6 || t == 7 || t == 8 || t == 10 || t == 11 || t == 12 ||
           t == 13 || t == 14 || t == 20 || t == 23 || t == 42 || t == 16 || t == 17 || t == 18 || t == 21 || t == 22 ||
           t == 29 || t == 19;
}

inline std::size_t q8_1_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / kMmvqBlock) * kQ81Bytes;
}
inline std::size_t q8_1_rows_bytes(int n_in, int64_t rows) {
    if (n_in <= 0 || n_in % kMmvqBlock != 0 || rows < 0)
        throw std::invalid_argument("native Q8_1 rows require n_in > 0 and divisible by 32, and rows >= 0");
    return std::size_t(rows) * std::size_t(n_in / kMmvqBlock) * kQ81Bytes;
}

inline std::size_t mmvq_weight_bytes(int t, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (t) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;   // Q5_1
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 10: block_elems = 256; block_bytes = 84; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case kTypeQ6KRows: block_elems = 512; block_bytes = 420; break;   // whole rows of an even block count
    case kTypeQ8Rows: block_elems = 64; block_bytes = 68; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 16: case 17: case 18: case 19: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(t, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out))
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    return row_bytes * std::size_t(n_out);
}

// ARCHI_MMVQ_OWN / _OWN_VAR with native_mmvq_prof_override (>= 0 takes precedence), read at each call
struct MmvqOverride {
    int own = -1, var = -1;
    bool own_on() const {
        if (own >= 0) return own != 0;
        return env_int_or("ARCHI_MMVQ_OWN", 1) != 0;
    }
    int own_var(int n_variants) const {
        int v = var;
        if (v < 0) v = env_int_or("ARCHI_MMVQ_OWN_VAR", 0);
        return v >= 0 && v < n_variants ? v : 0;
    }
};

// ---- matrix_report.cpp ----------------------------------------------------------------------------------------------
inline bool no_bf16_mma_env() {
    static const bool v = env_nonzero("ARCHI_NO_BF16_MMA");
    return v;
}
inline bool no_int8_mma_env() {
    static const bool v = env_nonzero("ARCHI_NO_INT8_MMA");
    return v;
}
// a combination with a bf16 / int8 operand is hidden when its ARCHI_NO_* switch is set
inline bool matrix_combination_hidden(bool has_bf16, bool has_int8) {
    return (has_bf16 && no_bf16_mma_env()) || (has_int8 && no_int8_mma_env());
}

}  // namespace own::xe_host_meta
