// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/weights/artifact_dequant_b70.hpp - pure host dequantization math, cross-check verification,
// and GGUF model/shard layout & geometry validation helpers extracted from
// src/artifact/dequant.cpp and src/artifact/gguf_reader.cpp.
// Header-only C++20, zero strata/ or sycl/ dependencies, no mutable static state.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace archi_own::artifact_dequant_b70 {

// GGML quantization type identifiers exercised by host dequant & GGUF validation.
inline constexpr int kTypeQ5_0 = 6;
inline constexpr int kTypeQ3_K = 11;
inline constexpr int kTypeQ4_K = 12;
inline constexpr int kTypeQ5_K = 13;
inline constexpr int kTypeQ6_K = 14;
inline constexpr int kTypeIQ4_NL = 20;
inline constexpr int kTypeIQ4_XS = 23;
inline constexpr int kTypeQ2_0 = 42;

inline constexpr int kQ2_0BlockBytes = 18;
inline constexpr int kQ2_0BlockElems = 64;
inline constexpr int kMaxSpotCheckQ2_0Tensors = 8;
inline constexpr int kMaxReportedQ2_0Violations = 3;
inline constexpr uint64_t kCrossCheckWindowBlocks = 64;
inline constexpr uint64_t kGgufDefaultAlignment = 32;

// IQ4 non-linear 4-bit lookup table (standard GGML values).
inline constexpr int8_t kIq4NlTable[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

// Little-endian integer readers (alignment-safe).
inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8));
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

// IEEE-754 binary16 -> binary32 conversion (0-ULP exact for all 65536 bit patterns).
inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 113u;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// BF16 -> binary32 conversion (exact bit shift).
inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Unpack 6-bit scale and min from K-quant 12-byte scale block (Q4_K / Q5_K).
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63u);
        m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Host block dequantizers for standard GGML quant formats (0-ULP reference math).
inline void dequantize_q5_0(const uint8_t* blk, float* out) noexcept {
    const float d = fp16_to_fp32(read_u16_le(blk));
    const uint32_t qh = read_u32_le(blk + 2);
    const uint8_t* qs = blk + 6;
    for (int j = 0; j < 16; ++j) {
        const uint32_t xh_0 = ((qh >> j) & 1u) << 4;
        const uint32_t xh_1 = ((qh >> (j + 16)) & 1u) << 4;
        const int x0 = static_cast<int>((static_cast<uint32_t>(qs[j]) & 0x0Fu) | xh_0) - 16;
        const int x1 = static_cast<int>((static_cast<uint32_t>(qs[j]) >> 4) | xh_1) - 16;
        out[j] = static_cast<float>(x0) * d;
        out[j + 16] = static_cast<float>(x1) * d;
    }
}

inline void dequantize_iq4_nl(const uint8_t* blk, float* out) noexcept {
    const float d = fp16_to_fp32(read_u16_le(blk));
    const uint8_t* qs = blk + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = d * static_cast<float>(kIq4NlTable[qs[j] & 0x0Fu]);
        out[j + 16] = d * static_cast<float>(kIq4NlTable[qs[j] >> 4]);
    }
}

inline void dequantize_iq4_xs(const uint8_t* blk, float* out) noexcept {
    const float d = fp16_to_fp32(read_u16_le(blk));
    const uint16_t scales_h = read_u16_le(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = static_cast<int>((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                       static_cast<int>(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t* q = qs + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            out[32 * ib + j] = dl * static_cast<float>(kIq4NlTable[q[j] & 0x0Fu]);
            out[32 * ib + j + 16] = dl * static_cast<float>(kIq4NlTable[q[j] >> 4]);
        }
    }
}

inline void dequantize_q3_K(const uint8_t* blk, float* out) noexcept {
    const uint8_t* hm = blk;
    const uint8_t* q = blk + 32;
    uint32_t aux[4] = {};
    std::memcpy(aux, blk + 96, 12);
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0F0F0F0Fu;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    uint8_t scales[16] = {};
    std::memcpy(scales, aux, 16);

    const float d_all = fp16_to_fp32(read_u16_le(blk + 108));
    float* y = out;
    int is = 0;
    uint8_t m = 1u;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
            for (int l = 0; l < 16; ++l) {
                const int qv = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                *y++ = dl * static_cast<float>(qv);
            }
            dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
            for (int l = 0; l < 16; ++l) {
                const int qv = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                *y++ = dl * static_cast<float>(qv);
            }
            shift += 2;
            m = static_cast<uint8_t>(m << 1);
        }
        q += 32;
    }
}

inline void dequantize_q4_K(const uint8_t* blk, float* out) noexcept {
    const float d = fp16_to_fp32(read_u16_le(blk));
    const float min_val = fp16_to_fp32(read_u16_le(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* q = blk + 16;
    int is = 0;
    uint8_t sc = 0;
    uint8_t m = 0;
    float* y = out;
    for (int j = 0; j < 256; j += 64) {
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = min_val * static_cast<float>(m);
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = min_val * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

inline void dequantize_q5_K(const uint8_t* blk, float* out) noexcept {
    const float d = fp16_to_fp32(read_u16_le(blk));
    const float min_val = fp16_to_fp32(read_u16_le(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* ql = blk + 48;
    int is = 0;
    uint8_t sc = 0;
    uint8_t m = 0;
    uint8_t u1 = 1u;
    uint8_t u2 = 2u;
    float* y = out;
    for (int j = 0; j < 256; j += 64) {
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = min_val * static_cast<float>(m);
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = min_val * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) {
            const int qv = static_cast<int>(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
            *y++ = d1 * static_cast<float>(qv) - m1;
        }
        for (int l = 0; l < 32; ++l) {
            const int qv = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
            *y++ = d2 * static_cast<float>(qv) - m2;
        }
        ql += 32;
        is += 2;
        u1 = static_cast<uint8_t>(u1 << 2);
        u2 = static_cast<uint8_t>(u2 << 2);
    }
}

inline void dequantize_q6_K(const uint8_t* blk, float* out) noexcept {
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = fp16_to_fp32(read_u16_le(blk + 208));
    float* y = out;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// Block geometry descriptor for the cross-checked quant types in strata-dequant.
struct QuantBlockGeom {
    int block_bytes = 0;
    int block_elems = 0;
};

inline std::optional<QuantBlockGeom> crosscheck_geometry(int type) noexcept {
    switch (type) {
        case kTypeQ5_0: return QuantBlockGeom{22, 32};
        case kTypeIQ4_NL: return QuantBlockGeom{18, 32};
        case kTypeQ3_K: return QuantBlockGeom{110, 256};
        case kTypeQ4_K: return QuantBlockGeom{144, 256};
        case kTypeQ5_K: return QuantBlockGeom{176, 256};
        case kTypeQ6_K: return QuantBlockGeom{210, 256};
        case kTypeIQ4_XS: return QuantBlockGeom{136, 256};
        default: return std::nullopt;
    }
}

inline bool is_crosscheck_type(int type) noexcept {
    return crosscheck_geometry(type).has_value();
}

inline bool crosscheck_should_stop(int type) noexcept {
    return type == kTypeIQ4_XS;
}

// Q2_0 structural invariant: every dequantized value must be exactly one of {-d, 0, d, 2d} (or d == 0).
inline bool q2_0_value_satisfies_invariant(float v, float d) noexcept {
    return (v == -d) || (v == 0.0f) || (v == d) || (v == 2.0f * d) || (d == 0.0f);
}

using BlockDequantFn = void (*)(const uint8_t*, float*);
using BlockScaleFn = float (*)(const uint8_t*);

struct WindowChecksum {
    double sum = 0.0;
    double sumabs = 0.0;
};

inline void accumulate_checksum(WindowChecksum& acc, const float* vals, int count) noexcept {
    for (int j = 0; j < count; ++j) {
        acc.sum += vals[j];
        acc.sumabs += std::fabs(vals[j]);
    }
}

inline WindowChecksum compute_window_checksum(const uint8_t* base, uint64_t nblocks, uint64_t max_blocks,
                                              int block_bytes, int block_elems,
                                              BlockDequantFn dequant_fn) noexcept {
    WindowChecksum acc{};
    const uint64_t limit = nblocks < max_blocks ? nblocks : max_blocks;
    float out[256];
    for (uint64_t b = 0; b < limit; ++b) {
        dequant_fn(base + b * static_cast<uint64_t>(block_bytes), out);
        accumulate_checksum(acc, out, block_elems);
    }
    return acc;
}

template <typename ViolationCallback>
inline void check_q2_0_tensor_window(const uint8_t* base, uint64_t nblocks, uint64_t max_blocks,
                                     BlockDequantFn dequant_q2_0, BlockScaleFn read_scale, int& total_bad,
                                     ViolationCallback&& on_violation) {
    const uint64_t limit = nblocks < max_blocks ? nblocks : max_blocks;
    for (uint64_t b = 0; b < limit; ++b) {
        const uint8_t* blk = base + b * static_cast<uint64_t>(kQ2_0BlockBytes);
        float out[kQ2_0BlockElems];
        dequant_q2_0(blk, out);
        const float d = read_scale(blk);
        for (int j = 0; j < kQ2_0BlockElems; ++j) {
            const float v = out[j];
            if (!q2_0_value_satisfies_invariant(v, d)) {
                ++total_bad;
                if (total_bad <= kMaxReportedQ2_0Violations) {
                    on_violation(b, j, v, d);
                }
            }
        }
    }
}

struct CrossCheckDispatch {
    BlockDequantFn q5_0 = &dequantize_q5_0;
    BlockDequantFn q3_K = &dequantize_q3_K;
    BlockDequantFn q4_K = &dequantize_q4_K;
    BlockDequantFn q5_K = &dequantize_q5_K;
    BlockDequantFn q6_K = &dequantize_q6_K;
    BlockDequantFn iq4_nl = &dequantize_iq4_nl;
    BlockDequantFn iq4_xs = &dequantize_iq4_xs;
};

inline BlockDequantFn select_crosscheck_fn(int type, const CrossCheckDispatch& dispatch) noexcept {
    switch (type) {
        case kTypeIQ4_NL: return dispatch.iq4_nl;
        case kTypeQ6_K: return dispatch.q6_K;
        case kTypeQ4_K: return dispatch.q4_K;
        case kTypeQ5_K: return dispatch.q5_K;
        case kTypeQ3_K: return dispatch.q3_K;
        case kTypeIQ4_XS: return dispatch.iq4_xs;
        case kTypeQ5_0: return dispatch.q5_0;
        default: return nullptr;
    }
}

struct CrossCheckWindowResult {
    bool valid = false;
    WindowChecksum checksum{};
    float ref_first8[8] = {};
};

inline CrossCheckWindowResult run_crosscheck_window(const uint8_t* base, uint64_t total_elements, int type,
                                                    const CrossCheckDispatch& dispatch,
                                                    uint64_t max_blocks = kCrossCheckWindowBlocks) noexcept {
    const auto geom = crosscheck_geometry(type);
    const BlockDequantFn fn = select_crosscheck_fn(type, dispatch);
    if (!geom.has_value() || fn == nullptr) return {};

    CrossCheckWindowResult res{};
    res.valid = true;
    const uint64_t nb = total_elements / static_cast<uint64_t>(geom->block_elems);
    res.checksum = compute_window_checksum(base, nb, max_blocks, geom->block_bytes, geom->block_elems, fn);

    float first_block[256] = {};
    fn(base, first_block);
    for (int j = 0; j < 8; ++j) res.ref_first8[j] = first_block[j];
    return res;
}

// GGUF CLI & model/shard validation helpers (from src/artifact/gguf_reader.cpp).
struct GgufCliArgs {
    bool valid = false;
    const char* path = nullptr;
    bool check = false;
};

inline GgufCliArgs parse_gguf_cli_args(int argc, char** argv) noexcept {
    if (argc < 2 || argv == nullptr || argv[1] == nullptr) return {};
    const bool check = (argc > 2 && argv[2] != nullptr && std::string_view(argv[2]) == "--check");
    return GgufCliArgs{true, argv[1], check};
}

inline bool is_block_tensor_name(std::string_view name) noexcept {
    return name.size() >= 4 && name.substr(0, 4) == "blk.";
}

inline bool has_gguf_extension(std::string_view path) noexcept {
    if (path.size() < 5) return false;
    const std::string_view tail = path.substr(path.size() - 5);
    return (tail[0] == '.') &&
           (std::tolower(static_cast<unsigned char>(tail[1])) == 'g') &&
           (std::tolower(static_cast<unsigned char>(tail[2])) == 'g') &&
           (std::tolower(static_cast<unsigned char>(tail[3])) == 'u') &&
           (std::tolower(static_cast<unsigned char>(tail[4])) == 'f');
}

// Parse standard sharded GGUF filenames of the form "<prefix>-00001-of-00004.gguf".
struct GgufShardSpec {
    std::string prefix;
    int shard_index = 1;   // 1-based
    int shard_count = 1;
    int digits = 5;
};

inline std::optional<GgufShardSpec> parse_gguf_shard_path(std::string_view path) {
    if (!has_gguf_extension(path)) return std::nullopt;
    const std::string_view stem = path.substr(0, path.size() - 5);
    const size_t of_pos = stem.rfind("-of-");
    if (of_pos == std::string_view::npos || of_pos == 0) return std::nullopt;
    const std::string_view total_str = stem.substr(of_pos + 4);
    const size_t idx_dash = stem.rfind('-', of_pos - 1);
    if (idx_dash == std::string_view::npos) return std::nullopt;
    const std::string_view idx_str = stem.substr(idx_dash + 1, of_pos - idx_dash - 1);
    if (idx_str.empty() || total_str.empty() || idx_str.size() != total_str.size()) return std::nullopt;
    auto parse_digits = [](std::string_view s) -> int {
        int val = 0;
        for (char c : s) {
            if (c < '0' || c > '9') return -1;
            val = val * 10 + (c - '0');
        }
        return val;
    };
    const int idx = parse_digits(idx_str);
    const int count = parse_digits(total_str);
    if (idx < 1 || count < 1 || idx > count) return std::nullopt;
    return GgufShardSpec{std::string(stem.substr(0, idx_dash)), idx, count, static_cast<int>(idx_str.size())};
}

inline std::string format_gguf_shard_path(const GgufShardSpec& spec, int shard_index) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "-%0*d-of-%0*d.gguf", spec.digits, shard_index, spec.digits, spec.shard_count);
    return spec.prefix + buf;
}

struct TensorLayoutSpan {
    uint64_t offset = 0;
    uint64_t elements = 0;
    int type = 0;
};

struct GeometryBracketReport {
    size_t out_of_range = 0;
    size_t unknown_types = 0;
};

template <typename BlockGeomFn>
inline GeometryBracketReport validate_geometry_brackets(std::vector<TensorLayoutSpan> spans, uint64_t data_start,
                                                        uint64_t file_size, BlockGeomFn&& block_geometry_fn,
                                                        uint64_t alignment = kGgufDefaultAlignment) {
    std::sort(spans.begin(), spans.end(),
              [](const TensorLayoutSpan& a, const TensorLayoutSpan& b) { return a.offset < b.offset; });
    GeometryBracketReport report{};
    for (size_t i = 0; i < spans.size(); ++i) {
        const TensorLayoutSpan& t = spans[i];
        int el = 0;
        int by = 0;
        if (!block_geometry_fn(t.type, el, by)) {
            ++report.unknown_types;
            continue;
        }
        if (el <= 0 || (t.elements % static_cast<uint64_t>(el)) != 0u) {
            ++report.out_of_range;
            continue;
        }
        const uint64_t nb = (t.elements / static_cast<uint64_t>(el)) * static_cast<uint64_t>(by);
        const uint64_t end = (i + 1 < spans.size()) ? (spans[i + 1].offset - t.offset)
                                                    : (file_size - data_start - t.offset);
        if (!(nb <= end && end < nb + alignment)) ++report.out_of_range;
    }
    return report;
}

}  // namespace archi_own::artifact_dequant_b70
