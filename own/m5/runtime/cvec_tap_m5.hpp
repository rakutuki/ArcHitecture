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
using M5TapSink = archi_own::ds4_cvec::Ds4TapSink;

inline constexpr uint32_t kFlagStreamAveraged = archi_own::ds4_cvec::kFlagStreamAveraged;
inline constexpr uint32_t kFlagRolloutTap = 1u << 1;

inline constexpr int kCvecTargetBlockEnd = 0;      // Legacy: project/add on 3-stream d_streams_ at block end
inline constexpr int kCvecTargetBranchWrites = 1;  // v2: project/add on 1-stream mixer/ffn outputs before hc_write

struct M5CvecHostData : public archi_own::ds4_cvec::Ds4CvecHostData {
    int apply_target = kCvecTargetBlockEnd;  // 0 = block_end, 1 = branch_writes
    std::vector<float> s_mixer1;             // [n_layers] branch_writes mixer scale for axis 1
    std::vector<float> s_mixer2;             // [n_layers] branch_writes mixer scale for axis 2
    std::vector<float> s_ffn1;               // [n_layers] branch_writes ffn/moe scale for axis 1
    std::vector<float> s_ffn2;               // [n_layers] branch_writes ffn/moe scale for axis 2

    std::string info_summary() const {
        std::string base = archi_own::ds4_cvec::Ds4CvecHostData::info_summary();
        if (base != "off" && apply_target == kCvecTargetBranchWrites) {
            base += ":bw";
        }
        return base;
    }
};

struct M5CvecLoadOptions {
    std::vector<M5CvecFileSpec> files;
    int layer_start = 4;
    int layer_end = 38;            // Default M5 steering range: layers 4..38 (40 trunk blocks, 0..39)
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

namespace detail_m5_cvec_meta {

struct M5CvecBranchMeta {
    int apply_target = kCvecTargetBlockEnd;
    bool has_target = false;
    std::vector<float> s_mixer;
    std::vector<float> s_ffn;
    int meta_layer_start = -1;
};

inline bool read_m5_cvec_branch_meta(const std::string& path, M5CvecBranchMeta& out, std::string& err) {
    out = M5CvecBranchMeta{};
    archi_own::ds4_cvec::detail::File fp;
    if (!fp.open(path, "rb")) {
        err = "cvec: cannot open GGUF for M5 metadata: " + path;
        return false;
    }
    auto rd_u32 = [&](uint32_t& v) { return archi_own::ds4_cvec::detail::rd(fp.f, &v, 4); };
    auto rd_u64 = [&](uint64_t& v) { return archi_own::ds4_cvec::detail::rd(fp.f, &v, 8); };
    auto rd_str = [&](std::string& s) -> bool {
        uint64_t len = 0u;
        if (!rd_u64(len) || len > (64ull << 20)) return false;
        s.resize((size_t) len);
        return len == 0u || archi_own::ds4_cvec::detail::rd(fp.f, s.data(), (size_t) len);
    };
    auto skip_bytes = [&](uint64_t n) -> bool {
        return n == 0u || std::fseek(fp.f, (long) n, SEEK_CUR) == 0;
    };
    auto skip_val = [&](auto&& self, uint32_t vt, int depth) -> bool {
        if (depth > 4) return false;
        switch (vt) {
            case 0: case 1: case 7: return skip_bytes(1);
            case 2: case 3: return skip_bytes(2);
            case 4: case 5: case 6: return skip_bytes(4);
            case 10: case 11: case 12: return skip_bytes(8);
            case 8: {
                uint64_t ln = 0u;
                return rd_u64(ln) && ln <= (64ull << 20) && skip_bytes(ln);
            }
            case 9: {
                uint32_t et = 0u;
                uint64_t cnt = 0u;
                if (!rd_u32(et) || !rd_u64(cnt) || cnt > 1000000ull) return false;
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (!self(self, et, depth + 1)) return false;
                }
                return true;
            }
            default: return false;
        }
    };
    auto read_float_array = [&](std::vector<float>& dst) -> bool {
        uint32_t et = 0u;
        uint64_t cnt = 0u;
        if (!rd_u32(et) || !rd_u64(cnt) || cnt > 10000ull) return false;
        dst.clear();
        dst.reserve((size_t) cnt);
        if (et == 6u) {
            for (uint64_t i = 0; i < cnt; ++i) {
                float fv = 0.0f;
                if (!archi_own::ds4_cvec::detail::rd(fp.f, &fv, 4)) return false;
                dst.push_back(std::isfinite(fv) ? fv : 0.0f);
            }
            return true;
        }
        if (et == 12u) {
            for (uint64_t i = 0; i < cnt; ++i) {
                double dv = 0.0;
                if (!archi_own::ds4_cvec::detail::rd(fp.f, &dv, 8)) return false;
                dst.push_back(std::isfinite(dv) ? (float) dv : 0.0f);
            }
            return true;
        }
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_val(skip_val, et, 1)) return false;
        }
        return true;
    };

    char magic[4]{};
    uint32_t ver = 0u;
    uint64_t n_tensors = 0u, n_kv = 0u;
    if (!archi_own::ds4_cvec::detail::rd(fp.f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return false;
    if (!rd_u32(ver) || (ver != 2u && ver != 3u)) return false;
    if (!rd_u64(n_tensors) || !rd_u64(n_kv) || n_kv > 16384ull) return false;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0u;
        if (!rd_str(key) || !rd_u32(vt)) return false;
        if ((key == "cvec.apply_target" || key == "controlvector.apply_target") && vt == 8u) {
            std::string val;
            if (!rd_str(val)) return false;
            const std::string low = archi_own::ds4_cvec::detail::to_lower_ascii(val);
            out.apply_target = (low == "branch_writes") ? kCvecTargetBranchWrites : kCvecTargetBlockEnd;
            out.has_target = true;
        } else if ((key == "cvec.s_mixer" || key == "controlvector.s_mixer") && vt == 9u) {
            if (!read_float_array(out.s_mixer)) return false;
        } else if ((key == "cvec.s_ffn" || key == "controlvector.s_ffn") && vt == 9u) {
            if (!read_float_array(out.s_ffn)) return false;
        } else if (key == "controlvector.layer_start" && (vt == 4u || vt == 5u)) {
            uint32_t v32 = 0u;
            if (!rd_u32(v32)) return false;
            if (v32 <= 10000u) out.meta_layer_start = (int) v32;
        } else {
            if (!skip_val(skip_val, vt, 0)) return false;
        }
    }
    return true;
}

}  // namespace detail_m5_cvec_meta

inline bool load_m5_cvec_gguf(const M5CvecLoadOptions& opts, uint32_t n_layers, uint32_t n_embd,
                              M5CvecHostData& out, std::string& err) {
    out = M5CvecHostData{};
    archi_own::ds4_cvec::Ds4CvecLoadOptions dopt{};
    dopt.files = opts.files;
    dopt.layer_start = opts.layer_start;
    dopt.layer_end = opts.layer_end;
    dopt.mode = opts.mode;
    dopt.dir = opts.dir;
    dopt.scale2 = opts.scale2;
    dopt.scale2_set = opts.scale2_set;
    archi_own::ds4_cvec::Ds4CvecHostData base{};
    if (!archi_own::ds4_cvec::load_ds4_cvec_gguf(dopt, n_layers, n_embd, base, err)) {
        return false;
    }
    static_cast<archi_own::ds4_cvec::Ds4CvecHostData&>(out) = std::move(base);
    if (!out.loaded) return true;

    out.apply_target = kCvecTargetBlockEnd;
    out.s_mixer1.assign(n_layers, 0.0f);
    out.s_mixer2.assign(n_layers, 0.0f);
    out.s_ffn1.assign(n_layers, 0.0f);
    out.s_ffn2.assign(n_layers, 0.0f);

    // Parse optional v2 branch_writes metadata from GGUF file(s)
    detail_m5_cvec_meta::M5CvecBranchMeta merged{};
    for (const auto& fspec : opts.files) {
        detail_m5_cvec_meta::M5CvecBranchMeta bm{};
        std::string merr;
        if (!detail_m5_cvec_meta::read_m5_cvec_branch_meta(fspec.path, bm, merr)) {
            continue;
        }
        if (bm.has_target && bm.apply_target == kCvecTargetBranchWrites) {
            merged.apply_target = kCvecTargetBranchWrites;
            merged.has_target = true;
        }
        if (!bm.s_mixer.empty()) merged.s_mixer = std::move(bm.s_mixer);
        if (!bm.s_ffn.empty()) merged.s_ffn = std::move(bm.s_ffn);
        if (bm.meta_layer_start >= 0) merged.meta_layer_start = bm.meta_layer_start;
    }

    if (merged.apply_target == kCvecTargetBranchWrites) {
        out.apply_target = kCvecTargetBranchWrites;
        const int lo = std::max(0, opts.layer_start);
        const int hi = std::min((int) n_layers - 1, opts.layer_end);
        auto expand_layer_scales = [&](const std::vector<float>& src, float default_val) -> std::vector<float> {
            std::vector<float> full(n_layers, 0.0f);
            if (src.empty()) {
                for (int l = lo; l <= hi; ++l) full[(size_t) l] = default_val;
                return full;
            }
            if (src.size() == (size_t) n_layers) {
                for (int l = lo; l <= hi; ++l) full[(size_t) l] = src[(size_t) l];
                return full;
            }
            const int base_l = (merged.meta_layer_start >= 0) ? merged.meta_layer_start : lo;
            for (size_t k = 0; k < src.size(); ++k) {
                const int l = base_l + (int) k;
                if (l >= lo && l <= hi) full[(size_t) l] = src[k];
            }
            return full;
        };
        const std::vector<float> raw_mixer = expand_layer_scales(merged.s_mixer, 0.0f);
        const std::vector<float> raw_ffn = expand_layer_scales(merged.s_ffn, 1.0f);
        int min_act = (int) n_layers;
        int max_act = -1;
        for (int l = lo; l <= hi; ++l) {
            const float b1 = (l < (int) out.s1.size()) ? out.s1[(size_t) l] : 0.0f;
            const float b2 = (out.rank >= 2 && l < (int) out.s2.size()) ? out.s2[(size_t) l] : 0.0f;
            out.s_mixer1[(size_t) l] = b1 * raw_mixer[(size_t) l];
            out.s_ffn1[(size_t) l] = b1 * raw_ffn[(size_t) l];
            out.s_mixer2[(size_t) l] = b2 * raw_mixer[(size_t) l];
            out.s_ffn2[(size_t) l] = b2 * raw_ffn[(size_t) l];
            if (out.s_mixer1[(size_t) l] != 0.0f || out.s_ffn1[(size_t) l] != 0.0f ||
                out.s_mixer2[(size_t) l] != 0.0f || out.s_ffn2[(size_t) l] != 0.0f) {
                min_act = std::min(min_act, l);
                max_act = std::max(max_act, l);
            }
        }
        if (max_act >= min_act) {
            out.first_layer = min_act;
            out.last_layer = max_act;
        }
    }
    return true;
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
///   key = (cvec_on, cvec_mode, cvec_apply_target, cvec_epoch, cvec_scale1, cvec_scale2)
/// Guarantees that toggling ControlVector ON/OFF, switching mode (project vs add), switching apply_target
/// (block_end vs branch_writes), reloading a different GGUF (cvec_epoch), or changing scale1/scale2
/// never reuses DSA FP8 KV or 32-layer GDP/Conv states computed under a different steering configuration.
inline bool turn_checkpoint_cvec_matches(bool cp_on, int cp_mode, float cp_scale1, float cp_scale2,
                                         bool req_on, int req_mode, float req_scale1, float req_scale2,
                                         int cp_apply_target = kCvecTargetBlockEnd,
                                         int req_apply_target = kCvecTargetBlockEnd,
                                         uint64_t cp_epoch = 0u, uint64_t req_epoch = 0u) noexcept {
    if (cp_on != req_on) return false;
    if (!req_on) return true;
    if (cp_mode != req_mode) return false;
    if (cp_apply_target != req_apply_target) return false;
    if (cp_epoch != req_epoch) return false;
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
                                          float req_cvec_scale1, float req_cvec_scale2,
                                          int req_cvec_apply_target = kCvecTargetBlockEnd,
                                          uint64_t req_cvec_epoch = 0u) noexcept {
    int best_slot = -1;
    int32_t best_pos = 0;
    const size_t T = prompt_tokens.size();
    for (size_t i = 0; i < n_slots; ++i) {
        const auto& cp = slots[i];
        if (!cp.valid || cp.pos <= 0 || (size_t) cp.pos >= T) continue;
        if (!turn_checkpoint_cvec_matches(cp.cvec_on, cp.cvec_mode, cp.cvec_scale1, cp.cvec_scale2,
                                          req_cvec_on, req_cvec_mode, req_cvec_scale1, req_cvec_scale2,
                                          cp.cvec_apply_target, req_cvec_apply_target,
                                          cp.cvec_epoch, req_cvec_epoch)) {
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
