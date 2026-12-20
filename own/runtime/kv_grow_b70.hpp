// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
#pragma once

#include <algorithm>
#include <array>
#include "runtime/env_b70.hpp"
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace archi_own::kv_grow_b70 {

// ============================================================================
// 1. Control vector file parser & host loader
// ============================================================================

struct ControlVecSpec {
    std::string path;
    float scale = 1.0f;
};

struct ControlVecTensorInfo {
    const char* name = nullptr;
    int32_t type = 0;         // 0 == f32, 1 == f16, 30 == bf16
    uint64_t n_elements = 0;
    const float* data = nullptr;
    const void* raw_data = nullptr;   // optional raw bytes for f16/bf16 (nullptr keeps legacy f32-only contract)
};

namespace detail {

inline float cvec_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float cvec_bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

}  // namespace detail

struct ControlVecFileOps {
    void* (*open_file)(const char* path, std::string* err, void* ctx) = nullptr;
    void (*close_file)(void* file, void* ctx) = nullptr;
    bool (*get_meta_string)(void* file, const char* key, std::string* out, void* ctx) = nullptr;
    int64_t (*tensor_count)(void* file, void* ctx) = nullptr;
    bool (*get_tensor)(void* file, int64_t index, ControlVecTensorInfo* out, std::string* err, void* ctx) = nullptr;
    void* ctx = nullptr;
    // Wave 10: optional numeric metadata reader (UINT32/FLOAT32/etc.); nullptr keeps legacy v1 contract.
    bool (*get_meta_num)(void* file, const char* key, double* out, void* ctx) = nullptr;
};

struct ControlVecHostResult {
    std::vector<float> dir;                  // L * N flattened table (0.0f for unsteered layers)
    std::vector<float> scales;               // L per-layer scales (0.0f for unsteered layers)
    std::vector<std::vector<float>> layers;  // L per-layer vectors (N floats if steered, empty otherwise)
    std::vector<uint8_t> active;             // L flags (1 if steered, 0 otherwise)
    int first = 1;
    int last = 0;
    int single = -1;
    int steered = 0;
    std::string summary;
    // Wave 10: optional Rank-2 second orthonormal basis (empty when rank == 1 or all layers degenerate)
    std::vector<float> dir2;                  // L * N flattened table (empty if rank == 1)
    std::vector<float> scales2;               // L per-layer 2nd-axis scales (empty if rank == 1)
    std::vector<std::vector<float>> layers2;  // L per-layer 2nd-axis vectors
    std::vector<uint8_t> active2;             // L flags (1 if 2nd axis steered on layer l)
    // Stage 5B (v4): optional Rank-3..6 orthonormal bases (index 0..3 => direction3..6, empty when unused)
    static constexpr int kMaxRank = 6;
    std::array<std::vector<float>, 4> extra_dirs;
    std::array<std::vector<float>, 4> extra_scales;
    std::array<int, 4> steered_extra{};
    std::array<float, 4> recommended_scales_extra{};
    std::array<float, 4> scale_ratios_extra{1.0f, 1.0f, 1.0f, 1.0f};
    int apply_target = 0;                     // 0 = block_end (default), 1 = branch_writes
    std::string apply_target_str;             // KV cvec.apply_target / controlvector.apply_target
    int rank = 1;                             // effective rank uploaded (1..6)
    int steered_rank2 = 0;                    // number of layers with active 2nd basis
    int meta_rank = 1;                        // KV controlvector.rank / cvec.rank (default 1)
    int meta_layer_start = -1;                // KV controlvector.layer_start / cvec.layer_start (-1 if absent)
    int meta_layer_end = -1;                  // KV controlvector.layer_end / cvec.layer_end (-1 if absent)
    float recommended_scale = 0.0f;           // KV controlvector.recommended_scale / cvec.recommended_scale (0 if absent)
    float recommended_scale2 = 0.0f;          // KV controlvector.recommended_scale2 / cvec.recommended_scale2 (0 if absent)
    float scale2_ratio = 1.0f;                // KV controlvector.scale2_ratio / cvec.scale2_ratio (or rec2/rec1, default 1.0f)
    std::string basis_type;                   // KV controlvector.basis_type / cvec.basis_type (optional)
};

inline bool parse_control_vector_spec(std::string_view spec, ControlVecSpec& out, std::string& err) {
    if (spec.empty()) {
        err = "empty control vector specification";
        return false;
    }
    const size_t colon = spec.rfind(':');
    const bool is_win_drive = (colon == 1 && spec.size() >= 3 &&
                               std::isalpha(static_cast<unsigned char>(spec[0])) != 0 &&
                               (spec[2] == '\\' || spec[2] == '/'));
    if (colon != std::string_view::npos && !is_win_drive) {
        if (colon == 0 || colon + 1 >= spec.size()) {
            err = "invalid control vector specification: " + std::string(spec);
            return false;
        }
        const std::string scale_str(spec.substr(colon + 1));
        char* end = nullptr;
        const float scale = std::strtof(scale_str.c_str(), &end);
        if (end == scale_str.c_str() || *end != '\0' || !std::isfinite(scale)) {
            err = "invalid control vector scale in specification: " + std::string(spec);
            return false;
        }
        out.path = std::string(spec.substr(0, colon));
        out.scale = scale;
        return true;
    }
    out.path = std::string(spec);
    out.scale = 1.0f;
    return true;
}

inline bool parse_control_vector_spec(std::string_view path, std::string_view scale_str,
                                      ControlVecSpec& out, std::string& err) {
    if (path.empty()) {
        err = "empty control vector path";
        return false;
    }
    if (scale_str.empty()) {
        out.path = std::string(path);
        out.scale = 1.0f;
        return true;
    }
    const std::string s(scale_str);
    char* end = nullptr;
    const float scale = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(scale)) {
        err = "invalid control vector scale: " + s;
        return false;
    }
    out.path = std::string(path);
    out.scale = scale;
    return true;
}

inline bool load_control_vectors_host(const std::vector<ControlVecSpec>& cvec_files,
                                      int64_t n_layers, int64_t n_embd,
                                      int cvec_mode, int cvec_first, int cvec_last, int cvec_single,
                                      const ControlVecFileOps& ops,
                                      ControlVecHostResult& out, std::string& err,
                                      bool has_cvec_scale2 = false, float cvec_scale2 = 0.0f) {
    out = ControlVecHostResult{};
    if (ops.open_file == nullptr || ops.close_file == nullptr || ops.get_meta_string == nullptr ||
        ops.tensor_count == nullptr || ops.get_tensor == nullptr) {
        err = "control vector loader callbacks are not configured";
        return false;
    }
    const int64_t L = n_layers;
    const int64_t N = n_embd;
    std::vector<float> data(static_cast<size_t>(L * N), 0.0f);
    std::vector<bool> have(static_cast<size_t>(L), false);
    std::vector<double> data2(static_cast<size_t>(L * N), 0.0);
    std::vector<bool> have2(static_cast<size_t>(L), false);
    std::array<std::vector<double>, 4> extra_data;
    std::array<std::vector<bool>, 4> extra_have;

    int meta_rank = 1;
    int meta_layer_start = -1;
    int meta_layer_end = -1;
    bool have_rec_scale = false;
    float rec_scale = 0.0f;
    bool have_rec_scale2 = false;
    float rec_scale2 = 0.0f;
    bool have_scale2_ratio = false;
    float scale2_ratio = 1.0f;
    std::array<bool, 4> have_rec_extra{};
    std::array<float, 4> rec_extra{};
    std::array<bool, 4> have_ratio_extra{};
    std::array<float, 4> ratio_extra{1.0f, 1.0f, 1.0f, 1.0f};
    std::string basis_type;
    std::string apply_target_str;
    int apply_target = 0;

    struct FileGuard {
        void* handle = nullptr;
        void (*close_fn)(void*, void*) = nullptr;
        void* ctx = nullptr;
        ~FileGuard() {
            if (handle != nullptr && close_fn != nullptr) close_fn(handle, ctx);
        }
    };

    for (const auto& spec : cvec_files) {
        const std::string& path = spec.path;
        const float scale = spec.scale;
        try {
            FileGuard fg{nullptr, ops.close_file, ops.ctx};
            std::string open_err;
            fg.handle = ops.open_file(path.c_str(), &open_err, ops.ctx);
            if (fg.handle == nullptr) {
                err = open_err.empty() ? (path + ": failed to open control vector GGUF") : open_err;
                return false;
            }
            std::string arch;
            if (!ops.get_meta_string(fg.handle, "general.architecture", &arch, ops.ctx) || arch != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            std::string hint;
            if (ops.get_meta_string(fg.handle, "controlvector.model_hint", &hint, ops.ctx) && hint != "qwen4exp") {
                std::fprintf(stderr, "architec generate: %s was made for '%s', not qwen4exp\n",
                             path.c_str(), hint.c_str());
            }
            std::string bt;
            if ((ops.get_meta_string(fg.handle, "controlvector.basis_type", &bt, ops.ctx) ||
                 ops.get_meta_string(fg.handle, "cvec.basis_type", &bt, ops.ctx)) && !bt.empty()) {
                basis_type = bt;
            }
            std::string at;
            if ((ops.get_meta_string(fg.handle, "cvec.apply_target", &at, ops.ctx) ||
                 ops.get_meta_string(fg.handle, "controlvector.apply_target", &at, ops.ctx)) && !at.empty()) {
                apply_target_str = at;
                apply_target = (at == "branch_writes") ? 1 : 0;
            }
            if (ops.get_meta_num != nullptr) {
                auto read_meta_num = [&](const char* k1, const char* k2, double& mv_out) -> bool {
                    double mv = 0.0;
                    if (ops.get_meta_num(fg.handle, k1, &mv, ops.ctx) && std::isfinite(mv)) { mv_out = mv; return true; }
                    if (k2 != nullptr && ops.get_meta_num(fg.handle, k2, &mv, ops.ctx) && std::isfinite(mv)) { mv_out = mv; return true; }
                    return false;
                };
                double mv = 0.0;
                if (read_meta_num("controlvector.rank", "cvec.rank", mv)) {
                    const int r = static_cast<int>(std::llround(mv));
                    if (r >= 2) meta_rank = std::max(meta_rank, std::min(r, ControlVecHostResult::kMaxRank));
                }
                if (read_meta_num("controlvector.layer_start", "cvec.layer_start", mv)) {
                    const int ls = static_cast<int>(std::llround(mv));
                    if (ls >= 0) meta_layer_start = (meta_layer_start < 0) ? ls : std::min(meta_layer_start, ls);
                }
                if (read_meta_num("controlvector.layer_end", "cvec.layer_end", mv)) {
                    const int le = static_cast<int>(std::llround(mv));
                    if (le >= 0) meta_layer_end = (meta_layer_end < 0) ? le : std::max(meta_layer_end, le);
                }
                if (read_meta_num("controlvector.recommended_scale", "cvec.recommended_scale", mv)) {
                    rec_scale = static_cast<float>(mv);
                    have_rec_scale = true;
                }
                if (read_meta_num("controlvector.recommended_scale2", "cvec.recommended_scale2", mv)) {
                    rec_scale2 = static_cast<float>(mv);
                    have_rec_scale2 = true;
                }
                if (read_meta_num("controlvector.scale2_ratio", "cvec.scale2_ratio", mv)) {
                    scale2_ratio = static_cast<float>(mv);
                    have_scale2_ratio = true;
                }
                for (int ax = 0; ax < 4; ++ax) {
                    const int k_idx = ax + 3;
                    const std::string k_rec1 = "controlvector.recommended_scale" + std::to_string(k_idx);
                    const std::string k_rec2 = "cvec.recommended_scale" + std::to_string(k_idx);
                    if (read_meta_num(k_rec1.c_str(), k_rec2.c_str(), mv)) {
                        rec_extra[(size_t) ax] = static_cast<float>(mv);
                        have_rec_extra[(size_t) ax] = true;
                    }
                    const std::string k_rat1 = "controlvector.scale" + std::to_string(k_idx) + "_ratio";
                    const std::string k_rat2 = "cvec.scale" + std::to_string(k_idx) + "_ratio";
                    if (read_meta_num(k_rat1.c_str(), k_rat2.c_str(), mv)) {
                        ratio_extra[(size_t) ax] = static_cast<float>(mv);
                        have_ratio_extra[(size_t) ax] = true;
                    }
                }
            }
            int found = 0;
            const int64_t n_tensors = ops.tensor_count(fg.handle, ops.ctx);
            for (int64_t ti = 0; ti < n_tensors; ++ti) {
                ControlVecTensorInfo t{};
                std::string t_err;
                if (!ops.get_tensor(fg.handle, ti, &t, &t_err, ops.ctx)) {
                    err = t_err.empty() ? (path + ": failed to read tensor info") : t_err;
                    return false;
                }
                const std::string tname = t.name != nullptr ? t.name : "";
                int axis_idx = -1;   // 0 = direction., 1 = direction2., 2..5 = direction3..6.
                const char* num_str = nullptr;
                if (tname.rfind("direction.", 0) == 0) {
                    axis_idx = 0;
                    num_str = tname.c_str() + 10;
                } else if (tname.size() > 11 && tname.rfind("direction", 0) == 0 &&
                           tname[9] >= '2' && tname[9] <= '6' && tname[10] == '.') {
                    axis_idx = (tname[9] - '1');
                    num_str = tname.c_str() + 11;
                } else {
                    continue;
                }
                const bool is_dir1 = (axis_idx == 0);
                char* num_end = nullptr;
                const long l = std::strtol(num_str, &num_end, 10);
                if (num_end == num_str || *num_end != '\0') continue;
                if (l < 1 || l >= L) continue;  // layer 0 has no vector; past the model is ignored, as in llama.cpp
                const bool supported_type =
                    (t.type == 0) ||
                    ((t.type == 1 || t.type == 30) && t.raw_data != nullptr);
                if (!supported_type || t.n_elements != static_cast<uint64_t>(N)) {
                    err = path + ": " + tname + " must be " + std::to_string(static_cast<long long>(N)) + " f32";
                    return false;
                }
                const void* raw_ptr = t.raw_data != nullptr ? t.raw_data : static_cast<const void*>(t.data);
                if (raw_ptr == nullptr) {
                    err = path + ": " + tname + " has null tensor data";
                    return false;
                }
                if (is_dir1) {
                    std::vector<float> tmp(static_cast<size_t>(N));
                    bool all_finite = std::isfinite(scale);
                    if (t.type == 0) {
                        const float* src = static_cast<const float*>(raw_ptr);
                        for (int64_t j = 0; j < N; ++j) {
                            const float v = src[j];
                            if (!std::isfinite(v)) { all_finite = false; break; }
                            tmp[static_cast<size_t>(j)] = scale * v;
                        }
                    } else if (t.type == 1) {
                        const uint16_t* src = static_cast<const uint16_t*>(raw_ptr);
                        for (int64_t j = 0; j < N; ++j) {
                            const float v = detail::cvec_f16_to_f32(src[j]);
                            if (!std::isfinite(v)) { all_finite = false; break; }
                            tmp[static_cast<size_t>(j)] = scale * v;
                        }
                    } else {
                        const uint16_t* src = static_cast<const uint16_t*>(raw_ptr);
                        for (int64_t j = 0; j < N; ++j) {
                            const float v = detail::cvec_bf16_to_f32(src[j]);
                            if (!std::isfinite(v)) { all_finite = false; break; }
                            tmp[static_cast<size_t>(j)] = scale * v;
                        }
                    }
                    if (!all_finite) {
                        std::fprintf(stderr, "architec generate: control vector warning: skipping non-finite layer %ld in %s\n",
                                     l, path.c_str());
                        continue;
                    }
                    for (int64_t j = 0; j < N; ++j) {
                        data[static_cast<size_t>(l * N + j)] += tmp[static_cast<size_t>(j)];
                    }
                    have[static_cast<size_t>(l)] = true;
                    ++found;
                } else {
                    std::vector<double> tmp2(static_cast<size_t>(N));
                    bool all_finite = true;
                    if (t.type == 0) {
                        const float* src = static_cast<const float*>(raw_ptr);
                        for (int64_t j = 0; j < N; ++j) {
                            const double v = static_cast<double>(src[j]);
                            if (!std::isfinite(v)) { all_finite = false; break; }
                            tmp2[static_cast<size_t>(j)] = v;
                        }
                    } else if (t.type == 1) {
                        const uint16_t* src = static_cast<const uint16_t*>(raw_ptr);
                        for (int64_t j = 0; j < N; ++j) {
                            const double v = static_cast<double>(detail::cvec_f16_to_f32(src[j]));
                            if (!std::isfinite(v)) { all_finite = false; break; }
                            tmp2[static_cast<size_t>(j)] = v;
                        }
                    } else {
                        const uint16_t* src = static_cast<const uint16_t*>(raw_ptr);
                        for (int64_t j = 0; j < N; ++j) {
                            const double v = static_cast<double>(detail::cvec_bf16_to_f32(src[j]));
                            if (!std::isfinite(v)) { all_finite = false; break; }
                            tmp2[static_cast<size_t>(j)] = v;
                        }
                    }
                    if (!all_finite) {
                        std::fprintf(stderr, "architec generate: control vector warning: skipping non-finite direction%d layer %ld in %s\n",
                                     axis_idx + 1, l, path.c_str());
                        continue;
                    }
                    if (axis_idx == 1) {
                        for (int64_t j = 0; j < N; ++j) {
                            data2[static_cast<size_t>(l * N + j)] += tmp2[static_cast<size_t>(j)];
                        }
                        have2[static_cast<size_t>(l)] = true;
                    } else {
                        const size_t ax = static_cast<size_t>(axis_idx - 2);
                        if (extra_data[ax].empty()) {
                            extra_data[ax].assign(static_cast<size_t>(L * N), 0.0);
                            extra_have[ax].assign(static_cast<size_t>(L), false);
                        }
                        for (int64_t j = 0; j < N; ++j) {
                            extra_data[ax][static_cast<size_t>(l * N + j)] += tmp2[static_cast<size_t>(j)];
                        }
                        extra_have[ax][static_cast<size_t>(l)] = true;
                    }
                }
            }
            if (found == 0) {
                err = path + ": no direction.<layer> tensors";
                return false;
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    if (!have_scale2_ratio) {
        if (have_rec_scale && have_rec_scale2 && std::fabs(rec_scale) > 1e-12f) {
            const double r = static_cast<double>(rec_scale2) / static_cast<double>(rec_scale);
            scale2_ratio = std::isfinite(r) ? static_cast<float>(r) : 1.0f;
        } else {
            scale2_ratio = 1.0f;
        }
    }
    for (int ax = 0; ax < 4; ++ax) {
        if (!have_ratio_extra[(size_t) ax]) {
            if (have_rec_scale && have_rec_extra[(size_t) ax] && std::fabs(rec_scale) > 1e-12f) {
                const double r = static_cast<double>(rec_extra[(size_t) ax]) / static_cast<double>(rec_scale);
                ratio_extra[(size_t) ax] = std::isfinite(r) ? static_cast<float>(r) : 1.0f;
            } else {
                ratio_extra[(size_t) ax] = 1.0f;
            }
        }
    }

    int first = cvec_first <= 0 ? 1 : cvec_first;
    int last = (cvec_last <= 0 || cvec_last >= L) ? static_cast<int>(L) - 1 : cvec_last;
    if (cvec_first <= 0 && cvec_last <= 0 && meta_layer_start >= 0 && meta_layer_end >= meta_layer_start) {
        const int mf = std::max(1, meta_layer_start);
        const int ml = std::min(static_cast<int>(L) - 1, meta_layer_end);
        if (mf <= ml) {
            first = mf;
            last = ml;
        }
    }
    int single = cvec_mode == 0 ? cvec_single : -1;
    if (cvec_single == -2) {
        // --cvec-dir shared: pick the first available direction layer (preferring [first..last])
        int picked = -1;
        for (int64_t l = first; l <= last; ++l) {
            if (have[static_cast<size_t>(l)]) { picked = static_cast<int>(l); break; }
        }
        if (picked < 0) {
            for (int64_t l = 1; l < L; ++l) {
                if (have[static_cast<size_t>(l)]) { picked = static_cast<int>(l); break; }
            }
        }
        if (picked < 0) {
            err = "--cvec-dir shared: the vector has no valid direction layer";
            return false;
        }
        single = picked;
    } else if (single >= 0 && (single >= L || !have[static_cast<size_t>(single)])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }

    std::vector<float> dir(static_cast<size_t>(L * N), 0.0f);
    std::vector<float> s(static_cast<size_t>(L), 0.0f);
    std::vector<std::vector<float>> layers(static_cast<size_t>(L));
    std::vector<uint8_t> active(static_cast<size_t>(L), 0);

    std::vector<float> dir2(static_cast<size_t>(L * N), 0.0f);
    std::vector<float> s2(static_cast<size_t>(L), 0.0f);
    std::vector<std::vector<float>> layers2(static_cast<size_t>(L));
    std::vector<uint8_t> active2(static_cast<size_t>(L), 0);

    std::array<std::vector<float>, 4> extra_dirs_out;
    std::array<std::vector<float>, 4> extra_s_out;
    std::array<int, 4> steered_extra{};
    bool any_extra_input = false;
    for (int ax = 0; ax < 4; ++ax) {
        if (!extra_data[(size_t) ax].empty()) {
            any_extra_input = true;
            extra_dirs_out[(size_t) ax].assign(static_cast<size_t>(L * N), 0.0f);
            extra_s_out[(size_t) ax].assign(static_cast<size_t>(L), 0.0f);
        }
    }

    int steered = 0;
    int steered_rank2 = 0;
    constexpr double kMinNorm = 1e-6;
    std::vector<double> u1_f64(static_cast<size_t>(N));
    std::vector<double> u2_f64(static_cast<size_t>(N));
    std::vector<double> uk_f64(any_extra_input ? static_cast<size_t>(N) : 0u);
    std::vector<std::vector<double>> mgs_basis;

    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[static_cast<size_t>(src)]) continue;
        const float* d = data.data() + static_cast<size_t>(src * N);
        double nrm2 = 0.0;
        bool finite_ok = true;
        for (int64_t j = 0; j < N; ++j) {
            const double dj = static_cast<double>(d[j]);
            if (!std::isfinite(dj)) { finite_ok = false; break; }
            nrm2 += dj * dj;
        }
        const double nrm = finite_ok ? std::sqrt(nrm2) : 0.0;
        if (!finite_ok || !std::isfinite(nrm) || nrm < kMinNorm) {
            std::fprintf(stderr, "architec generate: control vector warning: skipping zero/non-finite layer %lld (norm=%.3e)\n",
                         static_cast<long long>(l), nrm);
            continue;
        }
        for (int64_t j = 0; j < N; ++j) {
            u1_f64[static_cast<size_t>(j)] = static_cast<double>(d[j]) / nrm;
        }
        if (cvec_mode == 0) {
            s[static_cast<size_t>(l)] = static_cast<float>(nrm);
            for (int64_t j = 0; j < N; ++j) {
                dir[static_cast<size_t>(l * N + j)] = static_cast<float>(d[j] / nrm);
            }
        } else {
            s[static_cast<size_t>(l)] = 1.0f;
            std::copy(d, d + N, dir.begin() + static_cast<std::ptrdiff_t>(l * N));
        }
        layers[static_cast<size_t>(l)].assign(
            dir.begin() + static_cast<std::ptrdiff_t>(l * N),
            dir.begin() + static_cast<std::ptrdiff_t>((l + 1) * N));
        active[static_cast<size_t>(l)] = 1;
        ++steered;

        // Wave 10: optional Rank-2 second basis validation, float64 re-orthogonalization & re-normalization.
        if (have2[static_cast<size_t>(src)]) {
            const double* d2 = data2.data() + static_cast<size_t>(src * N);
            double nrm2_raw2 = 0.0;
            bool fin2 = true;
            for (int64_t j = 0; j < N; ++j) {
                const double v = d2[j];
                if (!std::isfinite(v)) { fin2 = false; break; }
                nrm2_raw2 += v * v;
            }
            const double nrm2_raw = fin2 ? std::sqrt(nrm2_raw2) : 0.0;
            if (fin2 && std::isfinite(nrm2_raw) && nrm2_raw >= kMinNorm) {
                // Normalize raw u2 first so orthogonality check is scale-invariant, then u2 <- u2 - (u1 . u2) u1.
                double proj = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double v = d2[j] / nrm2_raw;
                    u2_f64[static_cast<size_t>(j)] = v;
                    proj += u1_f64[static_cast<size_t>(j)] * v;
                }
                double orth_nrm2 = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double o = u2_f64[static_cast<size_t>(j)] - proj * u1_f64[static_cast<size_t>(j)];
                    u2_f64[static_cast<size_t>(j)] = o;
                    orth_nrm2 += o * o;
                }
                const double orth_nrm = std::sqrt(orth_nrm2);
                if (std::isfinite(orth_nrm) && orth_nrm >= kMinNorm) {
                    for (int64_t j = 0; j < N; ++j) {
                        u2_f64[static_cast<size_t>(j)] /= orth_nrm;
                    }
                    float eff_s2 = 0.0f;
                    if (has_cvec_scale2) {
                        eff_s2 = std::isfinite(cvec_scale2) ? cvec_scale2 : 0.0f;
                    } else if (cvec_mode == 0) {
                        eff_s2 = static_cast<float>(nrm * static_cast<double>(scale2_ratio));
                    } else {
                        eff_s2 = 0.0f;  // mode=add defaults s2=0 unless --cvec-scale2 is explicitly specified
                    }
                    if (std::isfinite(eff_s2) && eff_s2 != 0.0f) {
                        if (cvec_mode == 0) {
                            s2[static_cast<size_t>(l)] = eff_s2;
                            for (int64_t j = 0; j < N; ++j) {
                                dir2[static_cast<size_t>(l * N + j)] = static_cast<float>(u2_f64[static_cast<size_t>(j)]);
                            }
                        } else {
                            s2[static_cast<size_t>(l)] = 1.0f;
                            for (int64_t j = 0; j < N; ++j) {
                                dir2[static_cast<size_t>(l * N + j)] =
                                    static_cast<float>(u2_f64[static_cast<size_t>(j)] * static_cast<double>(eff_s2));
                            }
                        }
                        layers2[static_cast<size_t>(l)].assign(
                            dir2.begin() + static_cast<std::ptrdiff_t>(l * N),
                            dir2.begin() + static_cast<std::ptrdiff_t>((l + 1) * N));
                        active2[static_cast<size_t>(l)] = 1;
                        ++steered_rank2;
                    }
                }
            }
        }

        // Stage 5B (v4): optional Rank-3..6 orthonormalization via FP64 2-pass Modified Gram-Schmidt.
        if (any_extra_input) {
            mgs_basis.clear();
            mgs_basis.push_back(u1_f64);
            if (active2[static_cast<size_t>(l)] != 0) mgs_basis.push_back(u2_f64);
            for (int ax = 0; ax < 4; ++ax) {
                if (extra_have[(size_t) ax].empty() || !extra_have[(size_t) ax][static_cast<size_t>(src)]) continue;
                const double* dk = extra_data[(size_t) ax].data() + static_cast<size_t>(src * N);
                double raw_nrm2 = 0.0;
                bool fink = true;
                for (int64_t j = 0; j < N; ++j) {
                    const double v = dk[j];
                    if (!std::isfinite(v)) { fink = false; break; }
                    raw_nrm2 += v * v;
                }
                const double raw_nrm = fink ? std::sqrt(raw_nrm2) : 0.0;
                if (!fink || !std::isfinite(raw_nrm) || raw_nrm < kMinNorm) continue;
                for (int64_t j = 0; j < N; ++j) uk_f64[static_cast<size_t>(j)] = dk[j] / raw_nrm;
                // 2-pass Modified Gram-Schmidt in FP64 against all accepted earlier orthonormal axes.
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& ub : mgs_basis) {
                        double proj = 0.0;
                        for (int64_t j = 0; j < N; ++j) proj += ub[static_cast<size_t>(j)] * uk_f64[static_cast<size_t>(j)];
                        for (int64_t j = 0; j < N; ++j) uk_f64[static_cast<size_t>(j)] -= proj * ub[static_cast<size_t>(j)];
                    }
                }
                double orth_nrm2 = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double o = uk_f64[static_cast<size_t>(j)];
                    orth_nrm2 += o * o;
                }
                const double orth_nrm = std::sqrt(orth_nrm2);
                if (!std::isfinite(orth_nrm) || orth_nrm < kMinNorm) continue;
                for (int64_t j = 0; j < N; ++j) uk_f64[static_cast<size_t>(j)] /= orth_nrm;

                float eff_sk = 0.0f;
                if (cvec_mode == 0) {
                    eff_sk = static_cast<float>(nrm * static_cast<double>(ratio_extra[(size_t) ax]));
                } else if (has_cvec_scale2 && std::isfinite(cvec_scale2) && cvec_scale2 != 0.0f) {
                    const double denom = std::fabs(scale2_ratio) > 1e-6f ? static_cast<double>(scale2_ratio) : 1.0;
                    eff_sk = static_cast<float>(static_cast<double>(cvec_scale2) * static_cast<double>(ratio_extra[(size_t) ax]) / denom);
                }
                if (std::isfinite(eff_sk) && eff_sk != 0.0f) {
                    auto& dst_dir = extra_dirs_out[(size_t) ax];
                    auto& dst_s = extra_s_out[(size_t) ax];
                    if (cvec_mode == 0) {
                        dst_s[static_cast<size_t>(l)] = eff_sk;
                        for (int64_t j = 0; j < N; ++j) {
                            dst_dir[static_cast<size_t>(l * N + j)] = static_cast<float>(uk_f64[static_cast<size_t>(j)]);
                        }
                    } else {
                        dst_s[static_cast<size_t>(l)] = 1.0f;
                        for (int64_t j = 0; j < N; ++j) {
                            dst_dir[static_cast<size_t>(l * N + j)] =
                                static_cast<float>(uk_f64[static_cast<size_t>(j)] * static_cast<double>(eff_sk));
                        }
                    }
                    ++steered_extra[(size_t) ax];
                    mgs_basis.push_back(uk_f64);
                }
            }
        }
    }

    if (steered == 0) {
        err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last);
        return false;
    }

    out.dir = std::move(dir);
    out.scales = std::move(s);
    out.layers = std::move(layers);
    out.active = std::move(active);
    out.first = first;
    out.last = last;
    out.single = single;
    out.steered = steered;
    out.meta_rank = meta_rank;
    out.meta_layer_start = meta_layer_start;
    out.meta_layer_end = meta_layer_end;
    out.recommended_scale = have_rec_scale ? rec_scale : 0.0f;
    out.recommended_scale2 = have_rec_scale2 ? rec_scale2 : 0.0f;
    out.scale2_ratio = scale2_ratio;
    out.basis_type = std::move(basis_type);
    out.steered_rank2 = steered_rank2;
    out.apply_target = apply_target;
    out.apply_target_str = std::move(apply_target_str);
    out.recommended_scales_extra = rec_extra;
    out.scale_ratios_extra = ratio_extra;
    out.steered_extra = steered_extra;

    int eff_rank = (steered_rank2 > 0) ? 2 : 1;
    for (int ax = 0; ax < 4; ++ax) {
        if (steered_extra[(size_t) ax] > 0) {
            out.extra_dirs[(size_t) ax] = std::move(extra_dirs_out[(size_t) ax]);
            out.extra_scales[(size_t) ax] = std::move(extra_s_out[(size_t) ax]);
            eff_rank = std::max(eff_rank, ax + 3);
        } else {
            out.extra_dirs[(size_t) ax].clear();
            out.extra_scales[(size_t) ax].clear();
        }
    }

    if (steered_rank2 > 0) {
        out.dir2 = std::move(dir2);
        out.scales2 = std::move(s2);
        out.layers2 = std::move(layers2);
        out.active2 = std::move(active2);
    } else {
        out.dir2.clear();
        out.scales2.clear();
        out.layers2.clear();
        out.active2.clear();
    }
    out.rank = eff_rank;

    out.summary = std::string(cvec_mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" +
                  std::to_string(last) + (single >= 0 ? ":single" + std::to_string(single) : "") +
                  (out.rank >= 2 ? (":r" + std::to_string(out.rank)) : "") +
                  (out.apply_target == 1 ? ":bw" : "");

    const float log_scale = cvec_files.empty() ? 1.0f : cvec_files.front().scale;
    if (out.rank >= 2) {
        const float log_scale2 = has_cvec_scale2 ? cvec_scale2 : (cvec_mode == 0 ? log_scale * scale2_ratio : 0.0f);
        std::fprintf(stderr,
                     "architec generate: control vector mode = %s, rank = %d (%d layers r2), dir = %s, layers %d..%d (%d steered), scale = %.3f, scale2 = %.3f%s\n",
                     cvec_mode == 0 ? "project" : "add", out.rank, steered_rank2,
                     cvec_single == -2 ? "shared" : (single >= 0 ? "single" : "per-layer"),
                     first, last, steered, log_scale, log_scale2,
                     out.apply_target == 1 ? ", target = branch_writes" : "");
    } else {
        // compatible with llama.cpp / Strata control-vector startup log
        std::fprintf(stderr, "architec generate: control vector mode = %s, dir = %s, layers %d..%d (%d steered), scale = %.3f\n",
                     cvec_mode == 0 ? "project" : "add",
                     cvec_single == -2 ? "shared" : (single >= 0 ? "single" : "per-layer"),
                     first, last, steered, log_scale);
    }
    return true;
}

// ============================================================================
// 2. PCIe split / adaptive-period / prompt-usage / CPU-share policy helpers
// ============================================================================

struct PcieSplitTimes {
    double c = 0.0;
    double cb = 0.0;
    double p = 0.0;
    double pb = 0.0;
    double q = 0.0;
    int64_t layer = 0;
};

struct PcieSplitPolicyOps {
    bool (*measure)(int64_t n_layers, PcieSplitTimes* out_times, std::string* out_why, void* ctx) = nullptr;
    std::string (*format_row)(const PcieSplitTimes* t, bool overlap, void* ctx) = nullptr;
    int (*split_m)(const PcieSplitTimes* t, bool overlap, int f, int h, void* ctx) = nullptr;
    void* ctx = nullptr;
};

inline bool setup_pcie_split_policy(int64_t n_layers, double pcie_frac, const std::string& pcie_mode,
                                    bool pcie_given, bool layer_split, bool overlap,
                                    PcieSplitTimes& t, const PcieSplitPolicyOps& ops) {
    const char* keep = pcie_given ? "--pcie-frac is given"
                       : layer_split ? "a layer split (each GPU's link)"
                       : (pcie_mode == "dma" || pcie_mode == "direct") ? "--pcie-mode is not the copy kernel"
                                                                        : nullptr;
    std::string why;
    if (keep == nullptr && (ops.measure == nullptr || !ops.measure(n_layers, &t, &why, ops.ctx))) {
        keep = ops.measure == nullptr ? "no measure callback" : why.c_str();
    }
    if (keep != nullptr) {
        std::fprintf(stderr, "architec generate: PCIe split: the share %.2f of the missed experts (%s)\n",
                     pcie_frac, keep);
        return false;
    }
    std::string row;
    if (ops.format_row != nullptr) {
        row = ops.format_row(&t, overlap, ops.ctx);
    } else if (ops.split_m != nullptr) {
        for (int f = 1; f <= 16; ++f) {
            row += ' ';
            row += std::to_string(ops.split_m(&t, overlap, f, f, ops.ctx));
        }
    }
    std::fprintf(stderr, "architec generate: PCIe split, measured: an expert %.3f ms on the CPU (%.3f beside the link), "
                         "%.3f ms over PCIe (%.3f beside the CPU), %.3f ms on the GPU, layer %lld -> of 1..16 missed "
                         "experts (as many hits) PCIe takes%s%s\n",
                 t.c, t.cb, t.p, t.pb, t.q, static_cast<long long>(t.layer),
                 row.c_str(), overlap ? " (beside the hits)" : "");
    return true;
}

struct PcieMovePlan {
    bool valid = false;
    double f = 0.0;
    int m = 0;
};

struct PcieMovePolicyOps {
    bool (*has_device_alias)(int64_t layer, int64_t expert, void* ctx) = nullptr;
    PcieMovePlan (*plan_move)(const PcieSplitTimes* t, bool overlap, void* ctx) = nullptr;
    bool (*make_kernel_readable)(std::string* out_err, void* ctx) = nullptr;
    void* ctx = nullptr;
};

inline bool pcie_move_if_pays_policy(const PcieSplitTimes* t, bool overlap, bool has_routed,
                                     const PcieMovePolicyOps& ops) {
    if (t == nullptr || !has_routed || ops.has_device_alias == nullptr ||
        ops.has_device_alias(t->layer, 0, ops.ctx)) {
        return false;
    }
    const PcieMovePlan plan = ops.plan_move != nullptr ? ops.plan_move(t, overlap, ops.ctx) : PcieMovePlan{};
    if (!plan.valid) return false;
    const double f = plan.f;
    const int m = plan.m;
    if (m <= 0) {
        std::fprintf(stderr, "architec generate: PCIe split: the prompt routes %.2f missed experts a layer a window, which "
                             "the CPU takes: the expert arena stays registered for copies\n", f);
        return true;
    }
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (ops.make_kernel_readable != nullptr && ops.make_kernel_readable(&err, ops.ctx)) {
        std::fprintf(stderr, "architec generate: the expert arena moved into host USM for the PCIe share (%.1f s; the "
                             "prompt routes %.2f missed experts a layer a window, %d of them over PCIe)\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), f, m);
    } else {
        std::fprintf(stderr, "architec generate: the expert arena stays registered for copies (%s): the CPU takes every "
                             "missed expert\n", err.c_str());
    }
    return true;
}

struct AdaptPeriodOps {
    int64_t (*calc)(double ms_wait, double ms_pool, double ms_host, double ms_commit,
                    int64_t period, bool from_files, const char* who, void* ctx) = nullptr;
    void* ctx = nullptr;
};

inline int64_t auto_adapt_period_calc(double ms_wait, double ms_pool, double ms_host, double ms_commit,
                                      int64_t period, bool from_files, const char* who,
                                      const AdaptPeriodOps& ops) {
    if (ops.calc != nullptr) {
        return ops.calc(ms_wait, ms_pool, ms_host, ms_commit, period, from_files, who, ops.ctx);
    }
    return period;
}

struct SeedUsageOps {
    void (*seed_fn)(bool on, std::vector<float>& usage, const int32_t* routed, size_t routed_count,
                    int32_t routed_k, std::vector<int64_t>& seen, int64_t n_expert,
                    int64_t period, double decay, void* ctx) = nullptr;
    void* ctx = nullptr;
};

inline void seed_usage_from_prompt_calc(std::vector<float>& usage, const std::vector<int32_t>& routed,
                                        int32_t routed_k, std::vector<int64_t>& seen,
                                        int64_t n_expert, int64_t period, double decay,
                                        const SeedUsageOps& ops) {
    const char* v = archi::env::get("ARCHI_USAGE_SEED");
    const bool on = (v == nullptr || *v != '0');
    if (ops.seed_fn != nullptr) {
        ops.seed_fn(on, usage, routed.data(), routed.size(), routed_k, seen, n_expert, period, decay, ops.ctx);
    }
}

struct CpuShareVerdict {
    bool arm = true;
    std::string why;
};

struct CpuShareOps {
    bool (*default_share_has_work)(int64_t slots, int64_t pairs, void* ctx) = nullptr;
    bool (*available_host_bytes)(uint64_t* out_bytes, void* ctx) = nullptr;
    bool (*is_file_inplace_candidate)(int64_t layer, int64_t expert, void* ctx) = nullptr;
    uint64_t (*layer_blob_bytes)(int64_t layer, void* ctx) = nullptr;
    CpuShareVerdict (*memory_verdict)(bool has_avail_ram, uint64_t avail_ram,
                                      uint64_t buffer_bytes, uint64_t inplace_bytes, void* ctx) = nullptr;
    void* ctx = nullptr;
};

inline bool cpu_share_default_ok_check(int64_t n_layers, int64_t n_expert, int64_t n_embd,
                                       int64_t xcache_slots, bool has_file_source,
                                       const CpuShareOps& ops) {
    const char* ev = archi::env::get("ARCHI_PREFILL_CPU_SHARE");
    const int64_t pairs = n_layers * n_expert;
    const bool has_work = ops.default_share_has_work != nullptr
                          ? ops.default_share_has_work(xcache_slots, pairs, ops.ctx)
                          : (xcache_slots < pairs);
    if (ev == nullptr && !has_work) {
        std::fprintf(stderr, "architec: every expert is in the GPU cache (%lld of %lld): the CPU prefill share has nothing "
                             "to take, so it is not armed by default (ARCHI_PREFILL_CPU_SHARE=auto forces it)\n",
                     static_cast<long long>(xcache_slots), static_cast<long long>(pairs));
        return false;
    }

    uint64_t avail_ram = 0;
    const bool has_avail = ops.available_host_bytes != nullptr && ops.available_host_bytes(&avail_ram, ops.ctx);
    const uint64_t buffer_bytes =
        static_cast<uint64_t>(1024 + 8 * n_expert) * static_cast<uint64_t>(n_embd) * 4 + (256ull << 20);
    uint64_t inplace_bytes = 0;
    if (has_file_source && ops.is_file_inplace_candidate != nullptr && ops.layer_blob_bytes != nullptr) {
        for (int64_t l = 0; l < n_layers; ++l) {
            const uint64_t blob_bytes = ops.layer_blob_bytes(l, ops.ctx);
            for (int64_t e = 0; e < n_expert; ++e) {
                if (ops.is_file_inplace_candidate(l, e, ops.ctx)) {
                    inplace_bytes += blob_bytes;
                }
            }
        }
    }

    const CpuShareVerdict v = ops.memory_verdict != nullptr
                              ? ops.memory_verdict(has_avail, avail_ram, buffer_bytes, inplace_bytes, ops.ctx)
                              : CpuShareVerdict{true, {}};
    if (v.arm) return true;
    if (ev == nullptr) {
        std::fprintf(stderr, "architec: the CPU prefill share is not armed by default: %s. ARCHI_PREFILL_CPU_SHARE=auto "
                             "turns it on anyway\n", v.why.c_str());
        return false;
    }
    if (std::strcmp(ev, "0") != 0) {
        std::fprintf(stderr, "architec: WARNING ARCHI_PREFILL_CPU_SHARE=%s is set and kept, but %s: the share can slow "
                             "prompts or fail on a machine this short of memory (ARCHI_PREFILL_CPU_SHARE=0 turns it off)\n",
                     ev, v.why.c_str());
    }
    return true;
}

// ============================================================================
// 3. Elastic K/V state machine (KvGrowState & KvGrowOps)
// ============================================================================

struct KvGrowProfileEntry {
    int64_t layer = 0;
    int64_t expert = 0;
};

struct KvGrowState {
    bool on = false;
    int64_t top = 0, lo = 0;          // slots [lo, top) hold no expert; their whole chunks may be with the K/V
    int64_t floor = 128;              // the cache keeps at least these slots
    int64_t step = 8192;              // the K/V grows in whole steps of cells
    int64_t cells = 0;                // what every K/V pool holds now
    std::vector<uint64_t> spare;      // VmmChunk handles out of the cache, not (yet) in the K/V
    int64_t grows = 0, trims = 0, fresh = 0, evicted = 0, refilled = 0;
};

struct KvGrowOps {
    bool (*kv_elastic_enabled)(void* ctx) = nullptr;
    bool (*has_vmm_range)(void* ctx) = nullptr;
    int64_t (*kv_elastic_cells)(void* ctx) = nullptr;
    uint64_t (*kv_elastic_mapped_bytes)(void* ctx) = nullptr;
    uint64_t (*kv_elastic_full_bytes)(void* ctx) = nullptr;
    int64_t (*kv_elastic_need)(int64_t target_cells, void* ctx) = nullptr;
    bool (*kv_elastic_grow)(int64_t target_cells, uint64_t (*next_chunk)(void* chunk_ctx),
                            void* chunk_ctx, void* ctx) = nullptr;
    void (*kv_elastic_shrink)(int64_t target_cells, void (*give_chunk)(uint64_t h, void* chunk_ctx),
                              void* chunk_ctx, void* ctx) = nullptr;
    void (*quiesce)(void* ctx) = nullptr;
    uint64_t (*vmm_granularity)(void* ctx) = nullptr;
    uint64_t (*slot_offset)(int64_t slot, void* ctx) = nullptr;
    bool (*vmm_mapped)(int64_t chunk, void* ctx) = nullptr;
    uint64_t (*vmm_unmap)(int64_t chunk, void* ctx) = nullptr;
    bool (*vmm_map_range)(int64_t c0, int64_t cend, uint64_t (*next_chunk)(void* chunk_ctx),
                          void* chunk_ctx, void* ctx) = nullptr;
    uint64_t (*blob_bytes)(int64_t layer, void* ctx) = nullptr;
    bool (*copy_slot)(int32_t dst_slot, int32_t src_slot, size_t bytes, void* ctx) = nullptr;
    bool (*refill_slot)(int32_t dst_slot, int64_t layer, int64_t expert, void* ctx) = nullptr;
    bool (*device_sync)(void* ctx) = nullptr;
    bool (*upload_res)(const int32_t* host_res, size_t count, void* ctx) = nullptr;
    const char* (*last_error)(void* ctx) = nullptr;
    void* ctx = nullptr;
};

inline void start(KvGrowState& kvg, int64_t top, int64_t max_context, int64_t xcache_slots,
                  bool has_d_res, bool has_host_res, bool has_src, const KvGrowOps& ops) {
    const bool elastic = ops.kv_elastic_enabled != nullptr && ops.kv_elastic_enabled(ops.ctx);
    const bool has_vmm = ops.has_vmm_range != nullptr && ops.has_vmm_range(ops.ctx);
    kvg.on = elastic && has_vmm && has_d_res && has_host_res && has_src && top > kvg.floor;
    if (!kvg.on) return;
    kvg.top = kvg.lo = top;
    kvg.cells = ops.kv_elastic_cells != nullptr ? ops.kv_elastic_cells(ops.ctx) : 0;
    if (const char* v = archi::env::get("ARCHI_KV_GROW_STEP"); v != nullptr && std::strtoll(v, nullptr, 10) > 0) {
        kvg.step = std::strtoll(v, nullptr, 10);
    }
    // tests: the cache keeps this many slots (its size: the K/V grows into new VRAM only)
    if (const char* v = archi::env::get("ARCHI_KV_GROW_FLOOR"); v != nullptr && std::strtoll(v, nullptr, 10) > 0) {
        kvg.floor = std::strtoll(v, nullptr, 10);
    }
    const double mapped_gib = ops.kv_elastic_mapped_bytes != nullptr
                              ? static_cast<double>(ops.kv_elastic_mapped_bytes(ops.ctx)) / 1073741824.0
                              : 0.0;
    const double full_gib = ops.kv_elastic_full_bytes != nullptr
                            ? static_cast<double>(ops.kv_elastic_full_bytes(ops.ctx)) / 1073741824.0
                            : 0.0;
    std::fprintf(stderr, "architec generate: elastic K/V: %lld of %lld cells in VRAM (%.2f of %.2f GiB); the expert "
                         "cache (%lld slots) gives the K/V room below slot %lld as the context grows\n",
                 static_cast<long long>(kvg.cells), static_cast<long long>(max_context),
                 mapped_gib, full_gib, static_cast<long long>(xcache_slots), static_cast<long long>(top));
}

inline bool ensure_cells(KvGrowState& kvg, int64_t cells, int64_t max_context, int64_t xcache_slots,
                         int64_t n_expert, std::vector<int32_t>& host_res, const std::vector<float>& usage,
                         const KvGrowProfileEntry* profile, size_t profile_count,
                         const KvGrowOps& ops, int32_t not_resident = -1) {
    if (!kvg.on || cells <= kvg.cells) return true;
    const int64_t target = std::min<int64_t>(max_context, (cells + kvg.step - 1) / kvg.step * kvg.step);
    const int64_t need = ops.kv_elastic_need != nullptr ? ops.kv_elastic_need(target, ops.ctx) : 0;
    if (need == 0) {
        kvg.cells = ops.kv_elastic_cells != nullptr ? ops.kv_elastic_cells(ops.ctx) : kvg.cells;
        return true;
    }
    if (ops.quiesce != nullptr) ops.quiesce(ops.ctx);
    const uint64_t G = ops.vmm_granularity(ops.ctx);
    std::vector<int32_t> owner;  // slot -> residency index
    std::vector<int32_t> rank;
    std::vector<std::pair<float, int32_t>> cold;  // the loan region's residents, hottest first
    auto heat = [&](int32_t i) -> float {
        const float u = usage.empty() ? 0.0f : usage[static_cast<size_t>(i)];
        return u * 1048576.0f - static_cast<float>(rank[static_cast<size_t>(i)]);
    };
    int64_t gave = 0, moved = 0;
    auto freeable = [&]() -> int64_t {  // mapped chunks wholly inside [lo, top): a chunk a live slot shares stays
        const int64_t c0 = static_cast<int64_t>((ops.slot_offset(kvg.lo, ops.ctx) + G - 1) / G);
        const int64_t c1 = static_cast<int64_t>(ops.slot_offset(kvg.top, ops.ctx) / G);
        int64_t k = 0;
        for (int64_t c = c0; c < c1; ++c) k += ops.vmm_mapped(c, ops.ctx) ? 1 : 0;
        return k;
    };

    while (static_cast<int64_t>(kvg.spare.size()) + freeable() < need && kvg.lo > kvg.floor) {
        if (owner.empty()) {
            owner.assign(static_cast<size_t>(xcache_slots), -1);
            for (size_t i = 0; i < host_res.size(); ++i) {
                if (host_res[i] >= 0 && host_res[i] < xcache_slots) {
                    owner[static_cast<size_t>(host_res[i])] = static_cast<int32_t>(i);
                }
            }
            rank.assign(host_res.size(), static_cast<int32_t>(profile_count));
            for (size_t q = 0; q < profile_count; ++q) {
                rank[static_cast<size_t>(profile[q].layer) * static_cast<size_t>(n_expert) +
                     static_cast<size_t>(profile[q].expert)] = static_cast<int32_t>(q);
            }
            for (size_t i = 0; i < host_res.size(); ++i) {
                if (host_res[i] >= kvg.top) cold.emplace_back(heat(static_cast<int32_t>(i)), static_cast<int32_t>(i));
            }
            std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        --kvg.lo;
        ++gave;
        if (const int32_t oi = owner[static_cast<size_t>(kvg.lo)]; oi >= 0) {
            const int64_t layer = oi / n_expert;
            int32_t vi = -1;
            if (!cold.empty() && cold.back().first < heat(oi)) {
                vi = cold.back().second;
                const int32_t vs = host_res[static_cast<size_t>(vi)];
                const uint64_t bytes = ops.blob_bytes(layer, ops.ctx);
                if (ops.slot_offset(vs + 1, ops.ctx) - ops.slot_offset(vs, ops.ctx) < bytes ||
                    ops.copy_slot == nullptr ||
                    !ops.copy_slot(vs, static_cast<int32_t>(kvg.lo), static_cast<size_t>(bytes), ops.ctx)) {
                    vi = -1;
                } else {
                    cold.pop_back();
                    host_res[static_cast<size_t>(oi)] = vs;
                    host_res[static_cast<size_t>(vi)] = not_resident;
                    ++moved;
                }
            }
            if (vi < 0) host_res[static_cast<size_t>(oi)] = not_resident;
            ++kvg.evicted;
        }
    }

    // the moves still read the slots given up, and a chunk unmapped under a copy would fault it
    if (gave > 0 && ops.device_sync != nullptr && !ops.device_sync(ops.ctx)) {
        std::fprintf(stderr, "architec: moving experts for the K/V failed: %s\n",
                     ops.last_error != nullptr ? ops.last_error(ops.ctx) : "unknown error");
        return false;
    }

    {
        const int64_t c0 = static_cast<int64_t>((ops.slot_offset(kvg.lo, ops.ctx) + G - 1) / G);
        const int64_t c1 = static_cast<int64_t>(ops.slot_offset(kvg.top, ops.ctx) / G);
        for (int64_t c = c0; c < c1; ++c) {
            if (ops.vmm_mapped(c, ops.ctx)) {
                if (const uint64_t h = ops.vmm_unmap(c, ops.ctx)) kvg.spare.push_back(h);
            }
        }
    }

    if (gave > 0 && ops.upload_res != nullptr && !ops.upload_res(host_res.data(), host_res.size(), ops.ctx)) {
        std::fprintf(stderr, "architec: the residency table upload failed: %s\n",
                     ops.last_error != nullptr ? ops.last_error(ops.ctx) : "unknown error");
        return false;
    }

    int64_t fresh = 0;
    struct GrowChunkCtx {
        std::vector<uint64_t>* spare;
        int64_t* fresh;
    } grow_ctx{&kvg.spare, &fresh};
    const bool ok = ops.kv_elastic_grow != nullptr && ops.kv_elastic_grow(
        target,
        [](void* c) -> uint64_t {
            auto* x = static_cast<GrowChunkCtx*>(c);
            if (x->spare->empty()) {
                ++(*x->fresh);
                return 0;
            }
            const uint64_t h = x->spare->back();
            x->spare->pop_back();
            return h;
        },
        &grow_ctx, ops.ctx);

    kvg.fresh += fresh;
    kvg.cells = ops.kv_elastic_cells != nullptr ? ops.kv_elastic_cells(ops.ctx) : kvg.cells;
    ++kvg.grows;
    const double mapped_gib = ops.kv_elastic_mapped_bytes != nullptr
                              ? static_cast<double>(ops.kv_elastic_mapped_bytes(ops.ctx)) / 1073741824.0
                              : 0.0;
    std::fprintf(stderr, "architec: K/V grown to %lld cells (%.2f GiB); the expert cache gave %lld slots for it, "
                         "%lld hotter experts moved to colder ones' slots (%lld of %lld slots hold experts)%s\n",
                 static_cast<long long>(kvg.cells), mapped_gib,
                 static_cast<long long>(gave), static_cast<long long>(moved),
                 static_cast<long long>(kvg.lo) + static_cast<long long>(xcache_slots - kvg.top),
                 static_cast<long long>(xcache_slots),
                 fresh > 0 ? " - and new VRAM, the cache being at its floor" : "");
    if (!ok) {
        std::fprintf(stderr, "architec: the K/V could not grow to %lld cells (%s)\n",
                     static_cast<long long>(target),
                     ops.last_error != nullptr ? ops.last_error(ops.ctx) : "unknown error");
    }
    return ok;
}

inline bool trim_to_cells(KvGrowState& kvg, int64_t cells, int64_t hold, int64_t xcache_slots,
                          int64_t n_expert, std::vector<int32_t>& host_res,
                          const KvGrowProfileEntry* profile, size_t profile_count,
                          const KvGrowOps& ops) {
    if (!kvg.on) return true;
    // #1128: a parked conversation comes back through kvg_ensure's grow, so a K/V that fell to a short request's
    // size is grown again (its experts shuffled again) after every short request in between: with
    // ARCHI_KV_GROW_HOLD=1 the K/V keeps the longest parked conversation's cells while it is parked
    const int64_t want = std::max<int64_t>(cells, hold);
    const int64_t target = std::max<int64_t>(kvg.step, (want + kvg.step - 1) / kvg.step * kvg.step);
    if (kvg.cells < target + 2 * kvg.step || kvg.lo >= kvg.top) return true;

    if (ops.kv_elastic_shrink != nullptr) {
        ops.kv_elastic_shrink(
            target,
            [](uint64_t h, void* c) {
                static_cast<std::vector<uint64_t>*>(c)->push_back(h);
            },
            &kvg.spare, ops.ctx);
    }
    kvg.cells = ops.kv_elastic_cells != nullptr ? ops.kv_elastic_cells(ops.ctx) : kvg.cells;

    const uint64_t G = ops.vmm_granularity(ops.ctx);
    const int64_t c1 = static_cast<int64_t>(ops.slot_offset(kvg.top, ops.ctx) / G);
    {  // one run from the lowest unmapped chunk, as long as the chunks handed back last
        const int64_t c0 = static_cast<int64_t>(ops.slot_offset(kvg.lo, ops.ctx) / G);
        int64_t cend = c0, need = static_cast<int64_t>(kvg.spare.size());
        while (cend < c1 && need > 0) need -= ops.vmm_mapped(cend++, ops.ctx) ? 0 : 1;
        if (ops.vmm_map_range == nullptr ||
            !ops.vmm_map_range(
                c0, cend,
                [](void* c) -> uint64_t {
                    auto* sp = static_cast<std::vector<uint64_t>*>(c);
                    if (sp->empty()) return 0;
                    const uint64_t h = sp->back();
                    sp->pop_back();
                    return h;
                },
                &kvg.spare, ops.ctx)) {
            std::fprintf(stderr, "architec: the expert cache could not take its VRAM back from the K/V\n");
        }
    }

    const int64_t lo0 = kvg.lo;
    size_t p_idx = 0;
    int64_t refilled = 0;
    while (kvg.lo < kvg.top) {  // a slot whose chunks are all mapped again holds an expert again
        const int64_t a = static_cast<int64_t>(ops.slot_offset(kvg.lo, ops.ctx) / G);
        const int64_t b = static_cast<int64_t>((ops.slot_offset(kvg.lo + 1, ops.ctx) + G - 1) / G);
        bool all = true;
        for (int64_t c = a; c < b && all; ++c) all = ops.vmm_mapped(c, ops.ctx);
        if (!all) break;

        const uint64_t cap = ops.slot_offset(kvg.lo + 1, ops.ctx) - ops.slot_offset(kvg.lo, ops.ctx);
        while (p_idx < profile_count) {
            const int64_t layer = profile[p_idx].layer;
            const int64_t expert = profile[p_idx].expert;
            ++p_idx;
            const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(n_expert) +
                               static_cast<size_t>(expert);
            if (idx >= host_res.size() || host_res[idx] >= 0) continue;
            if (ops.blob_bytes != nullptr && ops.blob_bytes(layer, ops.ctx) > cap) continue;
            if (ops.refill_slot != nullptr &&
                ops.refill_slot(static_cast<int32_t>(kvg.lo), layer, expert, ops.ctx)) {
                host_res[idx] = static_cast<int32_t>(kvg.lo);
                ++refilled;
                ++kvg.refilled;
                break;
            }
        }
        ++kvg.lo;
    }

    if (refilled > 0 && ops.device_sync != nullptr && !ops.device_sync(ops.ctx)) {
        std::fprintf(stderr, "architec: refilling experts from the K/V failed: %s\n",
                     ops.last_error != nullptr ? ops.last_error(ops.ctx) : "unknown error");
        return false;
    }
    if (refilled > 0 && ops.upload_res != nullptr && !ops.upload_res(host_res.data(), host_res.size(), ops.ctx)) {
        std::fprintf(stderr, "architec: the residency table upload failed: %s\n",
                     ops.last_error != nullptr ? ops.last_error(ops.ctx) : "unknown error");
        return false;
    }

    ++kvg.trims;
    const double mapped_gib = ops.kv_elastic_mapped_bytes != nullptr
                              ? static_cast<double>(ops.kv_elastic_mapped_bytes(ops.ctx)) / 1073741824.0
                              : 0.0;
    std::fprintf(stderr, "architec: K/V trimmed to %lld cells (%.2f GiB); %lld slots back to the expert cache, "
                         "%lld experts refilled (%lld of %lld slots hold experts)\n",
                 static_cast<long long>(kvg.cells), mapped_gib,
                 static_cast<long long>(kvg.lo - lo0), static_cast<long long>(refilled),
                 static_cast<long long>(kvg.lo) + static_cast<long long>(xcache_slots - kvg.top),
                 static_cast<long long>(xcache_slots));
    return true;
}

}  // namespace archi_own::kv_grow_b70
