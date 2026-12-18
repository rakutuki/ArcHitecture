// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/runtime/cvec_tap_m5.hpp - Mistral 5 Nano (NemoChonk, 3072d / 3-stream Wide Residual / 40 layers)
// Control Vector GGUF v2/v3 loader, ACVI/ACVT v1 residual-tap codec (3-stream average),
// per-stream Rank-1/Rank-2 CPU steering reference, and TurnCheckpoint state-match guard.
// Header-only pure C++20 (zero SYCL / external dependencies).
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "../../ds4/runtime/cvec_tap_ds4.hpp"

namespace archi_own::m5_cvec {

// Reuse exact ACVI/ACVT v1 binary types & GGUF parser from ds4_cvec (pure MIT, zero modification).
using AcviSample = archi_own::ds4_cvec::AcviSample;
using AcviFile = archi_own::ds4_cvec::AcviFile;
using AcvtHeader = archi_own::ds4_cvec::AcvtHeader;
using AcvtSample = archi_own::ds4_cvec::AcvtSample;
using AcvtFile = archi_own::ds4_cvec::AcvtFile;
using AcvtWriter = archi_own::ds4_cvec::AcvtWriter;
using M5CvecFileSpec = archi_own::ds4_cvec::Ds4CvecFileSpec;
using M5CvecHostData = archi_own::ds4_cvec::Ds4CvecHostData;
using M5TapSink = archi_own::ds4_cvec::Ds4TapSink;

inline constexpr uint32_t kFlagStreamAveraged = archi_own::ds4_cvec::kFlagStreamAveraged;

struct M5CvecLoadOptions {
    std::vector<M5CvecFileSpec> files;
    int layer_start = 4;
    int layer_end = 35;            // Default M5 steering range: layers 4..35 (40 trunk blocks)
    int mode = 0;                  // 0 = project, 1 = add
    std::string dir = "per-layer"; // "per-layer" | "shared" | "single:L"
    float scale2 = 1.0f;
    bool scale2_set = false;
};

inline bool parse_cvec_scaled_arg(const std::string& raw, M5CvecFileSpec& out, std::string& err) {
    return archi_own::ds4_cvec::parse_cvec_scaled_arg(raw, out, err);
}

inline bool read_acvi(const std::string& path, AcviFile& out, std::string& err) {
    return archi_own::ds4_cvec::read_acvi(path, out, err);
}

inline bool write_acvi(const std::string& path, const AcviFile& in, std::string& err) {
    return archi_own::ds4_cvec::write_acvi(path, in, err);
}

inline bool read_acvt(const std::string& path, AcvtFile& out, std::string& err) {
    return archi_own::ds4_cvec::read_acvt(path, out, err);
}

/// Average 3-stream Wide Residual [n_layers, 3, n_embd] -> [n_layers, n_embd] in FP64 accumulation.
inline void average_3streams_to_f32(const float* raw_l_3_d, uint32_t n_layers, uint32_t n_embd, float* out_l_d) {
    archi_own::ds4_cvec::average_streams_to_f32(raw_l_3_d, n_layers, 3u, n_embd, out_l_d);
}

inline bool load_m5_cvec_gguf(const M5CvecLoadOptions& opts, uint32_t n_layers, uint32_t n_embd,
                              M5CvecHostData& out, std::string& err) {
    archi_own::ds4_cvec::Ds4CvecLoadOptions dopt{};
    dopt.files = opts.files;
    dopt.layer_start = opts.layer_start;
    dopt.layer_end = opts.layer_end;
    dopt.mode = opts.mode;
    dopt.dir = opts.dir;
    dopt.scale2 = opts.scale2;
    dopt.scale2_set = opts.scale2_set;
    return archi_own::ds4_cvec::load_ds4_cvec_gguf(dopt, n_layers, n_embd, out, err);
}

/// Pure CPU reference for Mistral 5 Nano 3-stream per-stream Rank-1/Rank-2 ControlVector steering.
/// Applied at every block end `l_out` (after hc_ffn_write if FFN exists, or after hc_attn_write for GdpOnly):
///   * project mode (mode == 0): for each stream s in {0, 1, 2} independently:
///       h_s' = h_s - (sv1 * req_s1) * (h_s . u1) * u1 - (sv2 * req_s2) * (h_s . u2) * u2
///   * add mode     (mode == 1): for each stream s in {0, 1, 2}:
///       h_s' = h_s + (sv1 * req_s1) * v1 + (sv2 * req_s2) * v2
inline void apply_m5_cvec_cpu(float* H_tc_3_d, uint32_t tc, uint32_t n_stream, uint32_t D, int mode,
                              const float* v1, float sv1, float req_s1,
                              const float* v2, float sv2, float req_s2) noexcept {
    const bool steer1 = (v1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
    const bool steer2 = (v2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
    if (!steer1 && !steer2) return;

    for (uint32_t t = 0; t < tc; ++t) {
        for (uint32_t s = 0; s < n_stream; ++s) {
            float* hs = H_tc_3_d + ((size_t) t * n_stream + s) * D;
            float dot1 = 0.0f, dot2 = 0.0f;
            if (mode == 0) {
                for (uint32_t d = 0; d < D; ++d) {
                    if (steer1) dot1 += hs[d] * v1[d];
                    if (steer2) dot2 += hs[d] * v2[d];
                }
            }
            const float c1 = steer1 ? (mode == 0 ? (-dot1 * sv1 * req_s1) : (sv1 * req_s1)) : 0.0f;
            const float c2 = steer2 ? (mode == 0 ? (-dot2 * sv2 * req_s2) : (sv2 * req_s2)) : 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                float delta = 0.0f;
                if (steer1) delta += c1 * v1[d];
                if (steer2) delta += c2 * v2[d];
                hs[d] += delta;
            }
        }
    }
}

/// ControlVector state key matcher for M5 TurnCheckpoint:
///   key = (cvec_on, cvec_mode, cvec_scale1, cvec_scale2)
/// Guarantees that toggling ControlVector ON/OFF, switching mode (project vs add), or changing scale1/scale2
/// never reuses DSA FP8 KV or 32-layer GDP/Conv states computed under a different steering configuration.
inline bool turn_checkpoint_cvec_matches(bool cp_on, int cp_mode, float cp_scale1, float cp_scale2,
                                         bool req_on, int req_mode, float req_scale1, float req_scale2) noexcept {
    if (cp_on != req_on) return false;
    if (!req_on) return true;
    if (cp_mode != req_mode) return false;
    constexpr float kScaleEps = 1e-6f;
    return std::isfinite(cp_scale1) && std::isfinite(req_scale1) &&
           std::isfinite(cp_scale2) && std::isfinite(req_scale2) &&
           (std::fabs(cp_scale1 - req_scale1) <= kScaleEps) &&
           (std::fabs(cp_scale2 - req_scale2) <= kScaleEps);
}

/// Pure-CPU TurnCheckpoint slot selector shared by M5Engine and unit tests.
template <typename CpT>
inline int select_best_m5_checkpoint_slot(const CpT* slots, size_t n_slots,
                                          const std::vector<int32_t>& prompt_tokens,
                                          bool req_cvec_on, int req_cvec_mode,
                                          float req_cvec_scale1, float req_cvec_scale2) noexcept {
    int best_slot = -1;
    int32_t best_pos = 0;
    const size_t T = prompt_tokens.size();
    for (size_t i = 0; i < n_slots; ++i) {
        const auto& cp = slots[i];
        if (!cp.valid || cp.pos <= 0 || (size_t) cp.pos >= T) continue;
        if (!turn_checkpoint_cvec_matches(cp.cvec_on, cp.cvec_mode, cp.cvec_scale1, cp.cvec_scale2,
                                          req_cvec_on, req_cvec_mode, req_cvec_scale1, req_cvec_scale2)) {
            continue;
        }
        if (cp.tokens.size() != (size_t) cp.pos) continue;
        if (std::memcmp(cp.tokens.data(), prompt_tokens.data(), (size_t) cp.pos * sizeof(int32_t)) != 0) continue;
        if (cp.pos > best_pos) {
            best_pos = cp.pos;
            best_slot = (int) i;
        }
    }
    return best_slot;
}

}  // namespace archi_own::m5_cvec
