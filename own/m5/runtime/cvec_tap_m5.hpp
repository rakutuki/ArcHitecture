// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/runtime/cvec_tap_m5.hpp - Mistral 5 Nano (NemoChonk, 3072d / 3-stream Wide Residual / 40 layers)
// Control Vector GGUF v2/v3/v4 loader (Rank-1..6 orthonormal subspace, FP64 Gram-Schmidt, branch_writes),
// ACVI/ACVT v1 residual-tap codec (hc_head_read weighted 3-stream readout, up to 256 rollout probe tokens,
// optional On-Policy steered tap), per-stream Rank-1..6 CPU steering reference, and TurnCheckpoint state-match guard.
// Header-only pure C++20 (zero SYCL / external dependencies).
#pragma once

#include <algorithm>
#include <array>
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

// Reuse exact ACVI/ACVT v1 binary types & helpers from ds4_cvec (pure MIT, zero modification to own/ds4).
using AcviSample = archi_own::ds4_cvec::AcviSample;
using AcviFile = archi_own::ds4_cvec::AcviFile;
using AcvtHeader = archi_own::ds4_cvec::AcvtHeader;
using AcvtSample = archi_own::ds4_cvec::AcvtSample;
using AcvtFile = archi_own::ds4_cvec::AcvtFile;
using M5CvecFileSpec = archi_own::ds4_cvec::Ds4CvecFileSpec;
using M5TapSink = archi_own::ds4_cvec::Ds4TapSink;

inline constexpr uint32_t kFormatVersion = archi_own::ds4_cvec::kFormatVersion;
inline constexpr uint32_t kMaxSamples = archi_own::ds4_cvec::kMaxSamples;
inline constexpr uint32_t kMaxProbeTokens = 256u;  // v3: extended for long Thinking deliberation rollouts
inline constexpr uint32_t kMaxPromptTokens = archi_own::ds4_cvec::kMaxPromptTokens;
inline constexpr uint32_t kFlagStreamAveraged = archi_own::ds4_cvec::kFlagStreamAveraged;
inline constexpr uint32_t kFlagRolloutTap = 1u << 1;
inline constexpr uint32_t kFlagRolloutWindowed = 1u << 2;
inline constexpr uint32_t kFlagHeadReadoutWeighted = 1u << 3;
inline constexpr uint32_t kFlagSteeredTap = 1u << 4;

inline constexpr int kMaxCvecRank = 6;
inline constexpr int kCvecTargetBlockEnd = 0;      // Legacy: project/add on 3-stream d_streams_ at block end
inline constexpr int kCvecTargetBranchWrites = 1;  // v2/v3/v4: project/add on 1-stream mixer/ffn outputs before hc_write

struct M5CvecHostData : public archi_own::ds4_cvec::Ds4CvecHostData {
    int apply_target = kCvecTargetBlockEnd;  // 0 = block_end, 1 = branch_writes
    float scale3_ratio = 1.0f;
    float scale4_ratio = 1.0f;
    float scale5_ratio = 1.0f;
    float scale6_ratio = 1.0f;
    std::vector<float> dir3;                 // [n_layers, n_embd] (empty when rank < 3)
    std::vector<float> s3;                   // [n_layers] (empty when rank < 3)
    std::vector<float> dir4;                 // [n_layers, n_embd] (empty when rank < 4)
    std::vector<float> s4;                   // [n_layers] (empty when rank < 4)
    std::vector<float> dir5;                 // [n_layers, n_embd] (empty when rank < 5)
    std::vector<float> s5;                   // [n_layers] (empty when rank < 5)
    std::vector<float> dir6;                 // [n_layers, n_embd] (empty when rank < 6)
    std::vector<float> s6;                   // [n_layers] (empty when rank < 6)
    std::vector<float> s_mixer1;             // [n_layers] branch_writes mixer scale for axis 1
    std::vector<float> s_mixer2;             // [n_layers] branch_writes mixer scale for axis 2
    std::vector<float> s_mixer3;             // [n_layers] branch_writes mixer scale for axis 3
    std::vector<float> s_mixer4;             // [n_layers] branch_writes mixer scale for axis 4
    std::vector<float> s_mixer5;             // [n_layers] branch_writes mixer scale for axis 5
    std::vector<float> s_mixer6;             // [n_layers] branch_writes mixer scale for axis 6
    std::vector<float> s_ffn1;               // [n_layers] branch_writes ffn/moe scale for axis 1
    std::vector<float> s_ffn2;               // [n_layers] branch_writes ffn/moe scale for axis 2
    std::vector<float> s_ffn3;               // [n_layers] branch_writes ffn/moe scale for axis 3
    std::vector<float> s_ffn4;               // [n_layers] branch_writes ffn/moe scale for axis 4
    std::vector<float> s_ffn5;               // [n_layers] branch_writes ffn/moe scale for axis 5
    std::vector<float> s_ffn6;               // [n_layers] branch_writes ffn/moe scale for axis 6

    std::string info_summary() const {
        if (!loaded || last_layer < first_layer) return "off";
        std::string s = (mode == 1 ? "add:" : "project:") +
                        std::to_string(first_layer) + "-" + std::to_string(last_layer);
        if (dir_mode == "shared") s += ":shared";
        else if (dir_mode.rfind("single:", 0) == 0) s += ":single" + dir_mode.substr(7);
        if (rank >= 2) s += ":r" + std::to_string(rank);
        if (apply_target == kCvecTargetBranchWrites) s += ":bw";
        return s;
    }
};

struct M5CvecLoadOptions {
    std::vector<M5CvecFileSpec> files;
    int layer_start = 1;
    int layer_end = 39;            // Default M5 v3 range: layers 1..39 (40 trunk blocks, 0..39)
    int mode = 0;                  // 0 = project, 1 = add
    std::string dir = "per-layer"; // "per-layer" | "shared" | "single:L"
    float scale2 = 1.0f;
    bool scale2_set = false;
    float scale3 = 1.0f;
    bool scale3_set = false;
    float scale4 = 1.0f;
    bool scale4_set = false;
    float scale5 = 1.0f;
    bool scale5_set = false;
    float scale6 = 1.0f;
    bool scale6_set = false;
};

inline bool parse_cvec_scaled_arg(const std::string& raw, M5CvecFileSpec& out, std::string& err) {
    return archi_own::ds4_cvec::parse_cvec_scaled_arg(raw, out, err);
}

// ---- M5 ACVI / ACVT v1 codec (byte-identical wire format, extended kMaxProbeTokens = 256) ----

inline bool read_acvi(const std::string& path, AcviFile& out, std::string& err) {
    out = AcviFile{};
    archi_own::ds4_cvec::detail::File fp;
    if (!fp.open(path, "rb")) {
        err = "cannot open ACVI file: " + path;
        return false;
    }
    char magic[4]{};
    uint32_t hdr[3]{};
    if (!archi_own::ds4_cvec::detail::rd(fp.f, magic, 4) ||
        !archi_own::ds4_cvec::detail::rd(fp.f, hdr, sizeof(hdr))) {
        err = "ACVI: truncated header";
        return false;
    }
    if (std::memcmp(magic, archi_own::ds4_cvec::kAcviMagic, 4) != 0) {
        err = "ACVI: bad magic";
        return false;
    }
    if (hdr[0] != kFormatVersion) {
        err = "ACVI: unsupported version " + std::to_string(hdr[0]);
        return false;
    }
    const uint32_t n_samples = hdr[1];
    if (n_samples < 1u || n_samples > kMaxSamples) {
        err = "ACVI: n_samples out of range";
        return false;
    }
    if (hdr[2] > kMaxProbeTokens) {
        err = "ACVI: max_probe_tokens out of range";
        return false;
    }
    out.max_probe_tokens = hdr[2];
    out.samples.resize(n_samples);
    for (uint32_t i = 0; i < n_samples; ++i) {
        uint32_t n = 0u;
        if (!archi_own::ds4_cvec::detail::rd(fp.f, &n, 4)) {
            err = "ACVI: truncated record " + std::to_string(i);
            return false;
        }
        if (n < 1u || n > kMaxPromptTokens) {
            err = "ACVI: n_tokens out of range in record " + std::to_string(i);
            return false;
        }
        out.samples[i].tokens.resize(n);
        if (!archi_own::ds4_cvec::detail::rd(fp.f, out.samples[i].tokens.data(), (size_t) n * 4u)) {
            err = "ACVI: truncated tokens in record " + std::to_string(i);
            return false;
        }
    }
    if (!archi_own::ds4_cvec::detail::at_eof(fp.f)) {
        err = "ACVI: trailing bytes after the last record";
        return false;
    }
    return true;
}

inline bool write_acvi(const std::string& path, const AcviFile& in, std::string& err) {
    if (in.samples.empty() || in.samples.size() > kMaxSamples) {
        err = "ACVI: n_samples out of range";
        return false;
    }
    if (in.max_probe_tokens > kMaxProbeTokens) {
        err = "ACVI: max_probe_tokens out of range";
        return false;
    }
    for (const auto& s : in.samples) {
        if (s.tokens.empty() || s.tokens.size() > kMaxPromptTokens) {
            err = "ACVI: sample length out of range";
            return false;
        }
    }
    archi_own::ds4_cvec::detail::File fp;
    if (!fp.open(path, "wb")) {
        err = "cannot create ACVI file: " + path;
        return false;
    }
    const uint32_t hdr[3] = {kFormatVersion, (uint32_t) in.samples.size(), in.max_probe_tokens};
    bool ok = archi_own::ds4_cvec::detail::wr(fp.f, archi_own::ds4_cvec::kAcviMagic, 4) &&
              archi_own::ds4_cvec::detail::wr(fp.f, hdr, sizeof(hdr));
    for (const auto& s : in.samples) {
        const uint32_t n = (uint32_t) s.tokens.size();
        ok = ok && archi_own::ds4_cvec::detail::wr(fp.f, &n, 4) &&
             archi_own::ds4_cvec::detail::wr(fp.f, s.tokens.data(), (size_t) n * 4u);
    }
    if (!ok || std::fflush(fp.f) != 0 || std::ferror(fp.f)) {
        err = "ACVI: write failed: " + path;
        return false;
    }
    return true;
}

class AcvtWriter {
public:
    AcvtWriter() = default;
    AcvtWriter(const AcvtWriter&) = delete;
    AcvtWriter& operator=(const AcvtWriter&) = delete;
    ~AcvtWriter() {
        if (f_ != nullptr) {
            std::fflush(f_);
            std::fclose(f_);
            f_ = nullptr;
        }
    }

    bool open(const std::string& path, uint32_t n_samples, uint32_t n_layers, uint32_t n_embd,
              uint32_t n_probe_tokens, uint32_t flags, std::string& err) {
        if (f_ != nullptr) {
            err = "ACVT: writer already open";
            return false;
        }
        if (n_samples < 1u || n_samples > kMaxSamples || n_layers == 0u || n_embd == 0u ||
            n_probe_tokens > kMaxProbeTokens) {
            err = "ACVT: header fields out of range";
            return false;
        }
        f_ = std::fopen(path.c_str(), "wb");
        if (f_ == nullptr) {
            err = "cannot create ACVT file: " + path;
            return false;
        }
        AcvtHeader h{};
        h.n_samples = n_samples;
        h.n_layers = n_layers;
        h.n_embd = n_embd;
        h.n_probe_tokens = n_probe_tokens;
        h.flags = flags;
        if (!archi_own::ds4_cvec::detail::wr(f_, &h, sizeof(h))) {
            err = "ACVT: header write failed";
            std::fclose(f_);
            f_ = nullptr;
            return false;
        }
        n_samples_ = n_samples;
        n_probe_ = n_probe_tokens;
        n_floats_ = (size_t) n_layers * (size_t) n_embd;
        written_ = 0u;
        return true;
    }

    bool write_sample(const int32_t* probe_ids, size_t n_probe, const float* residuals, size_t n_floats,
                      std::string& err) {
        if (f_ == nullptr) {
            err = "ACVT: writer not open";
            return false;
        }
        if (written_ >= n_samples_) {
            err = "ACVT: more samples than declared";
            return false;
        }
        if (n_probe != n_probe_ || n_floats != n_floats_ || (n_probe > 0u && probe_ids == nullptr) ||
            residuals == nullptr) {
            err = "ACVT: sample shape does not match header";
            return false;
        }
        if (!archi_own::ds4_cvec::detail::wr(f_, probe_ids, n_probe * 4u) ||
            !archi_own::ds4_cvec::detail::wr(f_, residuals, n_floats * 4u)) {
            err = "ACVT: sample write failed";
            return false;
        }
        ++written_;
        return true;
    }

    bool close(std::string& err) {
        if (f_ == nullptr) return true;
        const bool ok = (std::fflush(f_) == 0) && !std::ferror(f_);
        std::fclose(f_);
        f_ = nullptr;
        if (!ok) {
            err = "ACVT: flush failed";
            return false;
        }
        if (written_ != n_samples_) {
            err = "ACVT: fewer samples than declared";
            return false;
        }
        return true;
    }

private:
    std::FILE* f_ = nullptr;
    uint32_t n_samples_ = 0u, n_probe_ = 0u, written_ = 0u;
    size_t n_floats_ = 0u;
};

inline bool read_acvt(const std::string& path, AcvtFile& out, std::string& err) {
    out = AcvtFile{};
    archi_own::ds4_cvec::detail::File fp;
    if (!fp.open(path, "rb")) {
        err = "cannot open ACVT file: " + path;
        return false;
    }
    if (!archi_own::ds4_cvec::detail::rd(fp.f, &out.hdr, sizeof(out.hdr))) {
        err = "ACVT: truncated header";
        return false;
    }
    const AcvtHeader& h = out.hdr;
    if (std::memcmp(h.magic, archi_own::ds4_cvec::kAcvtMagic, 4) != 0) {
        err = "ACVT: bad magic";
        return false;
    }
    if (h.version != kFormatVersion) {
        err = "ACVT: unsupported version";
        return false;
    }
    if (h.n_samples < 1u || h.n_samples > kMaxSamples || h.n_layers == 0u || h.n_embd == 0u ||
        h.n_probe_tokens > kMaxProbeTokens) {
        err = "ACVT: header fields out of range";
        return false;
    }
    out.samples.resize(h.n_samples);
    for (uint32_t i = 0; i < h.n_samples; ++i) {
        AcvtSample& s = out.samples[i];
        s.probe_ids.resize(h.n_probe_tokens);
        s.residuals.resize((size_t) h.n_layers * (size_t) h.n_embd);
        if (!archi_own::ds4_cvec::detail::rd(fp.f, s.probe_ids.data(), s.probe_ids.size() * 4u) ||
            !archi_own::ds4_cvec::detail::rd(fp.f, s.residuals.data(), s.residuals.size() * 4u)) {
            err = "ACVT: truncated sample " + std::to_string(i);
            return false;
        }
    }
    if (!archi_own::ds4_cvec::detail::at_eof(fp.f)) {
        err = "ACVT: trailing bytes after the last sample";
        return false;
    }
    return true;
}

/// Average 3-stream Wide Residual [n_layers, 3, n_embd] -> [n_layers, n_embd] in FP64 accumulation.
inline void average_3streams_to_f32(const float* raw_l_3_d, uint32_t n_layers, uint32_t n_embd, float* out_l_d) {
    archi_own::ds4_cvec::average_streams_to_f32(raw_l_3_d, n_layers, 3u, n_embd, out_l_d);
}

/// Weighted 3-stream Wide Residual readout [n_layers, 3, n_embd] -> [n_layers, n_embd] aligned with
/// `model.hc_head_read()` (L1-normalized in FP64). Falls back to uniform [1/3, 1/3, 1/3] when
/// `hc_head_read_3` is null, non-finite, or zero-L1 (e.g. minimal unit tests).
inline void readout_3streams_to_f32(const float* raw_l_3_d, uint32_t n_layers, uint32_t n_embd,
                                    const float* hc_head_read_3, float* out_l_d) {
    double w0 = 1.0 / 3.0, w1 = 1.0 / 3.0, w2 = 1.0 / 3.0;
    if (hc_head_read_3 != nullptr &&
        std::isfinite(hc_head_read_3[0]) && std::isfinite(hc_head_read_3[1]) && std::isfinite(hc_head_read_3[2])) {
        const double l1 = std::fabs((double) hc_head_read_3[0]) +
                          std::fabs((double) hc_head_read_3[1]) +
                          std::fabs((double) hc_head_read_3[2]);
        if (l1 > 1e-12 && std::isfinite(l1)) {
            w0 = (double) hc_head_read_3[0] / l1;
            w1 = (double) hc_head_read_3[1] / l1;
            w2 = (double) hc_head_read_3[2] / l1;
        }
    }
    const size_t stride_d = (size_t) n_embd;
    for (uint32_t l = 0; l < n_layers; ++l) {
        const float* s0 = raw_l_3_d + ((size_t) l * 3u + 0u) * stride_d;
        const float* s1 = raw_l_3_d + ((size_t) l * 3u + 1u) * stride_d;
        const float* s2 = raw_l_3_d + ((size_t) l * 3u + 2u) * stride_d;
        float* dst = out_l_d + (size_t) l * stride_d;
        for (uint32_t d = 0; d < n_embd; ++d) {
            dst[d] = (float) (w0 * (double) s0[d] + w1 * (double) s1[d] + w2 * (double) s2[d]);
        }
    }
}

// ---- Rank-1..6 GGUF v2/v3/v4 loader with FP64 2-pass Modified Gram-Schmidt & branch_writes metadata ----

inline bool load_m5_cvec_gguf(const M5CvecLoadOptions& opts, uint32_t n_layers, uint32_t n_embd,
                              M5CvecHostData& out, std::string& err) {
    out = M5CvecHostData{};
    if (opts.files.empty()) {
        return true;
    }
    if (n_layers == 0u || n_embd == 0u) {
        err = "cvec: invalid model geometry";
        return false;
    }

    const int lo = std::max(0, opts.layer_start);
    const int hi = std::min((int) n_layers - 1, opts.layer_end);
    if (lo > hi) {
        err = "cvec: empty layer range";
        return false;
    }

    std::array<std::vector<double>, kMaxCvecRank> acc;
    std::array<std::vector<uint8_t>, kMaxCvecRank> has;
    std::array<bool, kMaxCvecRank> any_axis{false, false, false, false, false, false};
    for (int k = 0; k < kMaxCvecRank; ++k) {
        acc[(size_t) k].assign((size_t) n_layers * n_embd, 0.0);
        has[(size_t) k].assign(n_layers, 0u);
    }

    std::array<double, kMaxCvecRank> meta_ratio{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    std::array<bool, kMaxCvecRank> has_meta_ratio{true, false, false, false, false, false};
    int merged_apply_target = kCvecTargetBlockEnd;
    bool merged_has_target = false;
    std::vector<float> merged_s_mixer;
    std::vector<float> merged_s_ffn;
    int merged_meta_layer_start = -1;

    for (const auto& fspec : opts.files) {
        archi_own::ds4_cvec::detail::File fp;
        if (!fp.open(fspec.path, "rb")) {
            err = "cvec: cannot open GGUF: " + fspec.path;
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
        auto rd_num_f64 = [&](uint32_t vt, double& dv) -> bool {
            if (vt == 6u) {
                float fv = 0.0f;
                if (!archi_own::ds4_cvec::detail::rd(fp.f, &fv, 4)) return false;
                dv = (double) fv;
                return true;
            }
            if (vt == 12u) {
                return archi_own::ds4_cvec::detail::rd(fp.f, &dv, 8);
            }
            return false;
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
        if (!archi_own::ds4_cvec::detail::rd(fp.f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
            err = "cvec: bad GGUF magic in " + fspec.path;
            return false;
        }
        if (!rd_u32(ver) || (ver != 2u && ver != 3u)) {
            err = "cvec: unsupported GGUF version in " + fspec.path;
            return false;
        }
        if (!rd_u64(n_tensors) || !rd_u64(n_kv) || n_tensors > 16384ull || n_kv > 16384ull) {
            err = "cvec: header counts out of range in " + fspec.path;
            return false;
        }

        uint64_t alignment = 32ull;
        std::array<double, kMaxCvecRank> rec_s{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        std::array<bool, kMaxCvecRank> has_rec_s{false, false, false, false, false, false};

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0u;
            if (!rd_str(key) || !rd_u32(vt)) {
                err = "cvec: truncated metadata in " + fspec.path;
                return false;
            }
            if (key == "general.architecture" && vt == 8u) {
                std::string arch;
                if (!rd_str(arch)) { err = "cvec: bad arch string"; return false; }
                if (!arch.empty() && archi_own::ds4_cvec::detail::to_lower_ascii(arch) != "controlvector") {
                    err = "cvec: general.architecture must be controlvector, got " + arch;
                    return false;
                }
            } else if (key == "general.alignment" && (vt == 4u || vt == 10u)) {
                if (vt == 4u) {
                    uint32_t a32 = 32u;
                    if (!rd_u32(a32)) return false;
                    if (a32 > 0u) alignment = a32;
                } else {
                    uint64_t a64 = 32u;
                    if (!rd_u64(a64)) return false;
                    if (a64 > 0u) alignment = a64;
                }
            } else if ((key == "cvec.apply_target" || key == "controlvector.apply_target") && vt == 8u) {
                std::string val;
                if (!rd_str(val)) return false;
                const std::string low = archi_own::ds4_cvec::detail::to_lower_ascii(val);
                if (low == "branch_writes") {
                    merged_apply_target = kCvecTargetBranchWrites;
                    merged_has_target = true;
                } else if (!merged_has_target) {
                    merged_apply_target = kCvecTargetBlockEnd;
                    merged_has_target = true;
                }
            } else if ((key == "cvec.s_mixer" || key == "controlvector.s_mixer") && vt == 9u) {
                std::vector<float> tmp;
                if (!read_float_array(tmp)) return false;
                if (!tmp.empty()) merged_s_mixer = std::move(tmp);
            } else if ((key == "cvec.s_ffn" || key == "controlvector.s_ffn") && vt == 9u) {
                std::vector<float> tmp;
                if (!read_float_array(tmp)) return false;
                if (!tmp.empty()) merged_s_ffn = std::move(tmp);
            } else if (key == "controlvector.layer_start" && (vt == 4u || vt == 5u)) {
                uint32_t v32 = 0u;
                if (!rd_u32(v32)) return false;
                if (v32 <= 10000u) merged_meta_layer_start = (int) v32;
            } else if ((key == "controlvector.scale2_ratio" || key == "controlvector.scale3_ratio" ||
                        key == "controlvector.scale4_ratio" || key == "controlvector.scale5_ratio" ||
                        key == "controlvector.scale6_ratio" || key == "controlvector.recommended_scale" ||
                        key == "controlvector.recommended_scale2" || key == "controlvector.recommended_scale3" ||
                        key == "controlvector.recommended_scale4" || key == "controlvector.recommended_scale5" ||
                        key == "controlvector.recommended_scale6") &&
                       (vt == 6u || vt == 12u)) {
                double dv = 0.0;
                if (!rd_num_f64(vt, dv)) return false;
                if (std::isfinite(dv)) {
                    if (key == "controlvector.scale2_ratio") { meta_ratio[1] = dv; has_meta_ratio[1] = true; }
                    else if (key == "controlvector.scale3_ratio") { meta_ratio[2] = dv; has_meta_ratio[2] = true; }
                    else if (key == "controlvector.scale4_ratio") { meta_ratio[3] = dv; has_meta_ratio[3] = true; }
                    else if (key == "controlvector.scale5_ratio") { meta_ratio[4] = dv; has_meta_ratio[4] = true; }
                    else if (key == "controlvector.scale6_ratio") { meta_ratio[5] = dv; has_meta_ratio[5] = true; }
                    else if (key == "controlvector.recommended_scale") { rec_s[0] = dv; has_rec_s[0] = true; }
                    else if (key == "controlvector.recommended_scale2") { rec_s[1] = dv; has_rec_s[1] = true; }
                    else if (key == "controlvector.recommended_scale3") { rec_s[2] = dv; has_rec_s[2] = true; }
                    else if (key == "controlvector.recommended_scale4") { rec_s[3] = dv; has_rec_s[3] = true; }
                    else if (key == "controlvector.recommended_scale5") { rec_s[4] = dv; has_rec_s[4] = true; }
                    else if (key == "controlvector.recommended_scale6") { rec_s[5] = dv; has_rec_s[5] = true; }
                }
            } else {
                if (!skip_val(skip_val, vt, 0)) {
                    err = "cvec: unsupported metadata type in " + fspec.path;
                    return false;
                }
            }
        }
        for (int k = 1; k < kMaxCvecRank; ++k) {
            if (!has_meta_ratio[(size_t) k] && has_rec_s[0] && has_rec_s[(size_t) k] &&
                std::fabs(rec_s[0]) > 1e-12) {
                meta_ratio[(size_t) k] = rec_s[(size_t) k] / rec_s[0];
                has_meta_ratio[(size_t) k] = true;
            }
        }

        struct TInfo {
            int layer = -1;
            int axis = 0;  // 0..5 -> direction., direction2..6.
            uint32_t gtype = 0u;
            uint64_t offset = 0u;
        };
        std::vector<TInfo> tinfos;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            std::string name;
            uint32_t nd = 0u;
            if (!rd_str(name) || !rd_u32(nd) || nd == 0u || nd > 4u) {
                err = "cvec: malformed tensor header in " + fspec.path;
                return false;
            }
            uint64_t ne[4]{};
            for (uint32_t d = 0; d < nd; ++d) {
                if (!rd_u64(ne[d])) { err = "cvec: truncated tensor dims"; return false; }
            }
            uint32_t gtype = 0u;
            uint64_t off = 0u;
            if (!rd_u32(gtype) || !rd_u64(off)) {
                err = "cvec: truncated tensor offset";
                return false;
            }
            int axis = -1;
            size_t plen = 0u;
            if (name.rfind("direction.", 0) == 0) { axis = 0; plen = 10u; }
            else if (name.rfind("direction2.", 0) == 0) { axis = 1; plen = 11u; }
            else if (name.rfind("direction3.", 0) == 0) { axis = 2; plen = 11u; }
            else if (name.rfind("direction4.", 0) == 0) { axis = 3; plen = 11u; }
            else if (name.rfind("direction5.", 0) == 0) { axis = 4; plen = 11u; }
            else if (name.rfind("direction6.", 0) == 0) { axis = 5; plen = 11u; }
            if (axis < 0) continue;

            const std::string suf = name.substr(plen);
            if (suf.empty()) { err = "cvec: empty layer suffix: " + name; return false; }
            int lay = 0;
            for (char ch : suf) {
                if (ch < '0' || ch > '9') { err = "cvec: non-decimal layer: " + name; return false; }
                lay = lay * 10 + (ch - '0');
                if (lay > 10000) { err = "cvec: layer index overflow: " + name; return false; }
            }
            if (nd != 1u || ne[0] != (uint64_t) n_embd) {
                err = "cvec: tensor " + name + " must be 1D [" + std::to_string(n_embd) + "], got " +
                      std::to_string(nd) + "D [" + std::to_string(ne[0]) + "]";
                return false;
            }
            if (gtype != 0u && gtype != 1u && gtype != 30u) {
                err = "cvec: unsupported tensor dtype " + std::to_string(gtype) + " for " + name;
                return false;
            }
            tinfos.push_back(TInfo{lay, axis, gtype, off});
        }

        const long cur_pos = std::ftell(fp.f);
        if (cur_pos < 0) {
            err = "cvec: ftell failed";
            return false;
        }
        const uint64_t data_base = (((uint64_t) cur_pos + alignment - 1ull) / alignment) * alignment;

        std::vector<float> buf_f32(n_embd);
        std::vector<uint16_t> buf_u16(n_embd);
        for (const auto& ti : tinfos) {
            if (ti.layer < 0 || (uint32_t) ti.layer >= n_layers) continue;
            if (std::fseek(fp.f, (long) (data_base + ti.offset), SEEK_SET) != 0) {
                err = "cvec: seek failed for layer " + std::to_string(ti.layer);
                return false;
            }
            if (ti.gtype == 0u) {
                if (!archi_own::ds4_cvec::detail::rd(fp.f, buf_f32.data(), (size_t) n_embd * 4u)) {
                    err = "cvec: truncated F32 payload";
                    return false;
                }
            } else {
                if (!archi_own::ds4_cvec::detail::rd(fp.f, buf_u16.data(), (size_t) n_embd * 2u)) {
                    err = "cvec: truncated F16/BF16 payload";
                    return false;
                }
                for (uint32_t d = 0; d < n_embd; ++d) {
                    buf_f32[d] = (ti.gtype == 1u)
                                     ? archi_own::ds4_cvec::detail::fp16_to_f32(buf_u16[d])
                                     : archi_own::ds4_cvec::detail::bf16_to_f32(buf_u16[d]);
                }
            }
            for (uint32_t d = 0; d < n_embd; ++d) {
                if (!std::isfinite(buf_f32[d])) {
                    err = "cvec: non-finite element in layer " + std::to_string(ti.layer);
                    return false;
                }
            }
            const size_t base = (size_t) ti.layer * n_embd;
            auto& dst_acc = acc[(size_t) ti.axis];
            for (uint32_t d = 0; d < n_embd; ++d) {
                dst_acc[base + d] += (double) buf_f32[d] * (double) fspec.scale;
            }
            has[(size_t) ti.axis][(size_t) ti.layer] = 1u;
            any_axis[(size_t) ti.axis] = true;
        }
    }

    const std::string dm = archi_own::ds4_cvec::detail::to_lower_ascii(opts.dir.empty() ? "per-layer" : opts.dir);
    const int eff_mode = (opts.mode == 1) ? 1 : 0;

    // Expand per-layer raw FP64 vectors according to dir mode (per-layer | shared | single:L)
    auto resolve_layer_raw = [&](int axis_idx, std::vector<double>& out_raw, std::vector<uint8_t>& out_has) -> bool {
        out_raw.assign((size_t) n_layers * n_embd, 0.0);
        out_has.assign(n_layers, 0u);
        std::vector<double> shared_v;
        if (dm == "shared") {
            shared_v.assign(n_embd, 0.0);
            int cnt = 0;
            for (int l = lo; l <= hi; ++l) {
                if (!has[(size_t) axis_idx][(size_t) l]) continue;
                const size_t base = (size_t) l * n_embd;
                for (uint32_t d = 0; d < n_embd; ++d) shared_v[d] += acc[(size_t) axis_idx][base + d];
                ++cnt;
            }
            if (cnt == 0) return false;
            const double inv = 1.0 / (double) cnt;
            for (uint32_t d = 0; d < n_embd; ++d) shared_v[d] *= inv;
        } else if (dm.rfind("single:", 0) == 0) {
            const int src_l = std::atoi(dm.c_str() + 7);
            if (src_l < 0 || (uint32_t) src_l >= n_layers || !has[(size_t) axis_idx][(size_t) src_l]) return false;
            shared_v.assign(acc[(size_t) axis_idx].begin() + (ptrdiff_t) ((size_t) src_l * n_embd),
                            acc[(size_t) axis_idx].begin() + (ptrdiff_t) ((size_t) (src_l + 1) * n_embd));
        }
        bool any = false;
        for (int l = lo; l <= hi; ++l) {
            const double* src = nullptr;
            if (!shared_v.empty()) src = shared_v.data();
            else if (has[(size_t) axis_idx][(size_t) l]) src = acc[(size_t) axis_idx].data() + (size_t) l * n_embd;
            else continue;
            std::memcpy(out_raw.data() + (size_t) l * n_embd, src, (size_t) n_embd * sizeof(double));
            out_has[(size_t) l] = 1u;
            any = true;
        }
        return any;
    };

    const std::array<float, kMaxCvecRank> axis_mul = {
        1.0f,
        opts.scale2_set ? opts.scale2 : (eff_mode == 0 ? (float) meta_ratio[1] : 0.0f),
        opts.scale3_set ? opts.scale3 : (eff_mode == 0 ? (float) meta_ratio[2] : 0.0f),
        opts.scale4_set ? opts.scale4 : (eff_mode == 0 ? (float) meta_ratio[3] : 0.0f),
        opts.scale5_set ? opts.scale5 : (eff_mode == 0 ? (float) meta_ratio[4] : 0.0f),
        opts.scale6_set ? opts.scale6 : (eff_mode == 0 ? (float) meta_ratio[5] : 0.0f),
    };

    // Build orthonormal basis [u1..ur] per layer in FP64 (2-pass Modified Gram-Schmidt in project mode)
    std::array<std::vector<double>, kMaxCvecRank> ortho_u_f64;
    std::array<std::vector<float>*, kMaxCvecRank> dir_ptrs = {&out.dir1, &out.dir2, &out.dir3, &out.dir4, &out.dir5, &out.dir6};
    std::array<std::vector<float>*, kMaxCvecRank> s_ptrs = {&out.s1, &out.s2, &out.s3, &out.s4, &out.s5, &out.s6};
    std::array<bool, kMaxCvecRank> axis_built{false, false, false, false, false, false};

    int min_act = (int) n_layers;
    int max_act = -1;

    for (int k = 0; k < kMaxCvecRank; ++k) {
        if (k > 0 && (!any_axis[(size_t) k] || axis_mul[(size_t) k] == 0.0f)) continue;
        std::vector<double> raw_k;
        std::vector<uint8_t> has_k;
        if (!resolve_layer_raw(k, raw_k, has_k)) {
            if (k == 0) {
                err = "cvec: no non-zero direction.<layer> tensors found in active layer range " +
                      std::to_string(lo) + ".." + std::to_string(hi);
                return false;
            }
            continue;
        }
        auto& dst_dir = *dir_ptrs[(size_t) k];
        auto& dst_s = *s_ptrs[(size_t) k];
        dst_dir.assign((size_t) n_layers * n_embd, 0.0f);
        dst_s.assign(n_layers, 0.0f);
        ortho_u_f64[(size_t) k].assign((size_t) n_layers * n_embd, 0.0);

        int k_min = (int) n_layers, k_max = -1;
        for (int l = lo; l <= hi; ++l) {
            if (!has_k[(size_t) l]) continue;
            const size_t base = (size_t) l * n_embd;
            std::vector<double> v(raw_k.begin() + (ptrdiff_t) base,
                                  raw_k.begin() + (ptrdiff_t) (base + n_embd));
            if (eff_mode == 0) {
                // 2-pass FP64 Modified Gram-Schmidt against all previously built active axes [0..k-1]
                for (int pass = 0; pass < 2; ++pass) {
                    for (int j = 0; j < k; ++j) {
                        if (!axis_built[(size_t) j] || (*s_ptrs[(size_t) j])[(size_t) l] == 0.0f) continue;
                        const double* uj = ortho_u_f64[(size_t) j].data() + base;
                        double dot = 0.0;
                        for (uint32_t d = 0; d < n_embd; ++d) dot += v[d] * uj[d];
                        for (uint32_t d = 0; d < n_embd; ++d) v[d] -= dot * uj[d];
                    }
                }
                double norm2 = 0.0;
                for (uint32_t d = 0; d < n_embd; ++d) norm2 += v[d] * v[d];
                const double norm = std::sqrt(norm2);
                const double min_norm = (k == 0) ? 1e-12 : 1e-8;
                if (!(norm > min_norm) || !std::isfinite(norm)) continue;
                const double inv_n = 1.0 / norm;
                double* u_f64 = ortho_u_f64[(size_t) k].data() + base;
                float* u_f32 = dst_dir.data() + base;
                for (uint32_t d = 0; d < n_embd; ++d) {
                    const double val = v[d] * inv_n;
                    u_f64[d] = val;
                    u_f32[d] = (float) val;
                }
                dst_s[(size_t) l] = (float) (norm * (double) axis_mul[(size_t) k]);
            } else {
                double norm2 = 0.0;
                for (uint32_t d = 0; d < n_embd; ++d) norm2 += v[d] * v[d];
                const double norm = std::sqrt(norm2);
                if (!(norm > 1e-12) || !std::isfinite(norm)) continue;
                float* dst = dst_dir.data() + base;
                for (uint32_t d = 0; d < n_embd; ++d) dst[d] = (float) (v[d] * (double) axis_mul[(size_t) k]);
                dst_s[(size_t) l] = 1.0f;
            }
            k_min = std::min(k_min, l);
            k_max = std::max(k_max, l);
        }
        if (k_max >= k_min) {
            axis_built[(size_t) k] = true;
            min_act = std::min(min_act, k_min);
            max_act = std::max(max_act, k_max);
        } else if (k == 0) {
            err = "cvec: no non-zero direction.<layer> tensors found in active layer range " +
                  std::to_string(lo) + ".." + std::to_string(hi);
            return false;
        } else {
            dst_dir.clear();
            dst_s.clear();
        }
    }

    int eff_rank = 1;
    for (int k = 1; k < kMaxCvecRank; ++k) {
        if (axis_built[(size_t) k]) eff_rank = k + 1;
    }

    out.loaded = true;
    out.mode = eff_mode;
    out.first_layer = min_act;
    out.last_layer = max_act;
    out.n_layers = n_layers;
    out.n_embd = n_embd;
    out.dir_mode = dm;
    out.rank = eff_rank;
    out.scale2_ratio = (float) meta_ratio[1];
    out.scale3_ratio = (float) meta_ratio[2];
    out.scale4_ratio = (float) meta_ratio[3];
    out.scale5_ratio = (float) meta_ratio[4];
    out.scale6_ratio = (float) meta_ratio[5];
    out.apply_target = kCvecTargetBlockEnd;
    out.s_mixer1.assign(n_layers, 0.0f);
    out.s_mixer2.assign(n_layers, 0.0f);
    out.s_mixer3.assign(n_layers, 0.0f);
    out.s_mixer4.assign(n_layers, 0.0f);
    out.s_mixer5.assign(n_layers, 0.0f);
    out.s_mixer6.assign(n_layers, 0.0f);
    out.s_ffn1.assign(n_layers, 0.0f);
    out.s_ffn2.assign(n_layers, 0.0f);
    out.s_ffn3.assign(n_layers, 0.0f);
    out.s_ffn4.assign(n_layers, 0.0f);
    out.s_ffn5.assign(n_layers, 0.0f);
    out.s_ffn6.assign(n_layers, 0.0f);

    if (merged_apply_target == kCvecTargetBranchWrites) {
        out.apply_target = kCvecTargetBranchWrites;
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
            const int base_l = (merged_meta_layer_start >= 0) ? merged_meta_layer_start : lo;
            for (size_t idx = 0; idx < src.size(); ++idx) {
                const int l = base_l + (int) idx;
                if (l >= lo && l <= hi) full[(size_t) l] = src[idx];
            }
            return full;
        };
        const std::vector<float> raw_mixer = expand_layer_scales(merged_s_mixer, 0.0f);
        const std::vector<float> raw_ffn = expand_layer_scales(merged_s_ffn, 1.0f);
        int bw_min = (int) n_layers;
        int bw_max = -1;
        std::array<std::vector<float>*, kMaxCvecRank> sm_ptrs = {&out.s_mixer1, &out.s_mixer2, &out.s_mixer3, &out.s_mixer4, &out.s_mixer5, &out.s_mixer6};
        std::array<std::vector<float>*, kMaxCvecRank> sf_ptrs = {&out.s_ffn1, &out.s_ffn2, &out.s_ffn3, &out.s_ffn4, &out.s_ffn5, &out.s_ffn6};
        for (int l = lo; l <= hi; ++l) {
            bool any_nz = false;
            for (int k = 0; k < kMaxCvecRank; ++k) {
                const auto& sv = *s_ptrs[(size_t) k];
                const float bk = (axis_built[(size_t) k] && l < (int) sv.size()) ? sv[(size_t) l] : 0.0f;
                const float sm = bk * raw_mixer[(size_t) l];
                const float sf = bk * raw_ffn[(size_t) l];
                (*sm_ptrs[(size_t) k])[(size_t) l] = sm;
                (*sf_ptrs[(size_t) k])[(size_t) l] = sf;
                if (sm != 0.0f || sf != 0.0f) any_nz = true;
            }
            if (any_nz) {
                bw_min = std::min(bw_min, l);
                bw_max = std::max(bw_max, l);
            }
        }
        if (bw_max >= bw_min) {
            out.first_layer = bw_min;
            out.last_layer = bw_max;
        }
    }
    return true;
}

/// Pure CPU reference for Mistral 5 Nano per-stream Rank-1..6 ControlVector steering.
///   * project mode (mode == 0): y' = y - sum_{k=1..6} (sv_k * req_sk) * <y, u_k> * u_k
///   * add mode     (mode == 1): y' = y + sum_{k=1..6} (sv_k * req_sk) * v_k
inline void apply_m5_cvec_cpu_r6(float* H_tc_s_d, uint32_t tc, uint32_t n_stream, uint32_t D, int mode,
                                 const float* const v[kMaxCvecRank], const float sv[kMaxCvecRank],
                                 const float req_s[kMaxCvecRank]) noexcept {
    bool steer[kMaxCvecRank];
    bool any = false;
    for (int k = 0; k < kMaxCvecRank; ++k) {
        steer[k] = (v[k] != nullptr) && (sv[k] != 0.0f) && (req_s[k] != 0.0f);
        any = any || steer[k];
    }
    if (!any) return;

    for (uint32_t t = 0; t < tc; ++t) {
        for (uint32_t s = 0; s < n_stream; ++s) {
            float* hs = H_tc_s_d + ((size_t) t * n_stream + s) * D;
            float dots[kMaxCvecRank] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (mode == 0) {
                for (uint32_t d = 0; d < D; ++d) {
                    const float x = hs[d];
                    for (int k = 0; k < kMaxCvecRank; ++k) {
                        if (steer[k]) dots[k] += x * v[k][d];
                    }
                }
            }
            float c[kMaxCvecRank] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k < kMaxCvecRank; ++k) {
                if (steer[k]) c[k] = (mode == 0) ? (-dots[k] * sv[k] * req_s[k]) : (sv[k] * req_s[k]);
            }
            for (uint32_t d = 0; d < D; ++d) {
                float delta = 0.0f;
                for (int k = 0; k < kMaxCvecRank; ++k) {
                    if (steer[k]) delta += c[k] * v[k][d];
                }
                hs[d] += delta;
            }
        }
    }
}

/// Backward-compatible Rank-1..4 CPU reference wrapper.
inline void apply_m5_cvec_cpu_r4(float* H_tc_s_d, uint32_t tc, uint32_t n_stream, uint32_t D, int mode,
                                 const float* const v[4], const float sv[4], const float req_s[4]) noexcept {
    const float* v6[kMaxCvecRank] = {v[0], v[1], v[2], v[3], nullptr, nullptr};
    const float sv6[kMaxCvecRank] = {sv[0], sv[1], sv[2], sv[3], 0.0f, 0.0f};
    const float rs6[kMaxCvecRank] = {req_s[0], req_s[1], req_s[2], req_s[3], 0.0f, 0.0f};
    apply_m5_cvec_cpu_r6(H_tc_s_d, tc, n_stream, D, mode, v6, sv6, rs6);
}

/// Backward-compatible Rank-1/Rank-2 CPU reference wrapper.
inline void apply_m5_cvec_cpu(float* H_tc_3_d, uint32_t tc, uint32_t n_stream, uint32_t D, int mode,
                              const float* v1, float sv1, float req_s1,
                              const float* v2, float sv2, float req_s2) noexcept {
    const float* v[kMaxCvecRank] = {v1, v2, nullptr, nullptr, nullptr, nullptr};
    const float sv[kMaxCvecRank] = {sv1, sv2, 0.0f, 0.0f, 0.0f, 0.0f};
    const float req_s[kMaxCvecRank] = {req_s1, req_s2, 0.0f, 0.0f, 0.0f, 0.0f};
    apply_m5_cvec_cpu_r6(H_tc_3_d, tc, n_stream, D, mode, v, sv, req_s);
}

/// ControlVector state key matcher for M5 TurnCheckpoint:
///   key = (cvec_on, cvec_mode, cvec_apply_target, cvec_epoch, cvec_scale1..6)
inline bool turn_checkpoint_cvec_matches(bool cp_on, int cp_mode, float cp_scale1, float cp_scale2,
                                         bool req_on, int req_mode, float req_scale1, float req_scale2,
                                         int cp_apply_target = kCvecTargetBlockEnd,
                                         int req_apply_target = kCvecTargetBlockEnd,
                                         uint64_t cp_epoch = 0u, uint64_t req_epoch = 0u,
                                         float cp_scale3 = 1.0f, float req_scale3 = 1.0f,
                                         float cp_scale4 = 1.0f, float req_scale4 = 1.0f,
                                         float cp_scale5 = 1.0f, float req_scale5 = 1.0f,
                                         float cp_scale6 = 1.0f, float req_scale6 = 1.0f) noexcept {
    if (cp_on != req_on) return false;
    if (!req_on) return true;
    if (cp_mode != req_mode) return false;
    if (cp_apply_target != req_apply_target) return false;
    if (cp_epoch != req_epoch) return false;
    constexpr float kScaleEps = 1e-6f;
    return std::isfinite(cp_scale1) && std::isfinite(req_scale1) &&
           std::isfinite(cp_scale2) && std::isfinite(req_scale2) &&
           std::isfinite(cp_scale3) && std::isfinite(req_scale3) &&
           std::isfinite(cp_scale4) && std::isfinite(req_scale4) &&
           std::isfinite(cp_scale5) && std::isfinite(req_scale5) &&
           std::isfinite(cp_scale6) && std::isfinite(req_scale6) &&
           (std::fabs(cp_scale1 - req_scale1) <= kScaleEps) &&
           (std::fabs(cp_scale2 - req_scale2) <= kScaleEps) &&
           (std::fabs(cp_scale3 - req_scale3) <= kScaleEps) &&
           (std::fabs(cp_scale4 - req_scale4) <= kScaleEps) &&
           (std::fabs(cp_scale5 - req_scale5) <= kScaleEps) &&
           (std::fabs(cp_scale6 - req_scale6) <= kScaleEps);
}

/// Pure-CPU TurnCheckpoint slot selector shared by M5Engine and unit tests.
template <typename CpT>
inline int select_best_m5_checkpoint_slot(const CpT* slots, size_t n_slots,
                                          const std::vector<int32_t>& prompt_tokens,
                                          bool req_cvec_on, int req_cvec_mode,
                                          float req_cvec_scale1, float req_cvec_scale2,
                                          int req_cvec_apply_target = kCvecTargetBlockEnd,
                                          uint64_t req_cvec_epoch = 0u,
                                          float req_cvec_scale3 = 1.0f,
                                          float req_cvec_scale4 = 1.0f,
                                          float req_cvec_scale5 = 1.0f,
                                          float req_cvec_scale6 = 1.0f) noexcept {
    int best_slot = -1;
    int32_t best_pos = 0;
    const size_t T = prompt_tokens.size();
    for (size_t i = 0; i < n_slots; ++i) {
        const auto& cp = slots[i];
        if (!cp.valid || cp.pos <= 0 || (size_t) cp.pos >= T) continue;
        float cp_s3 = 1.0f, cp_s4 = 1.0f, cp_s5 = 1.0f, cp_s6 = 1.0f;
        if constexpr (requires { cp.cvec_scale3; cp.cvec_scale4; }) {
            cp_s3 = cp.cvec_scale3;
            cp_s4 = cp.cvec_scale4;
        }
        if constexpr (requires { cp.cvec_scale5; cp.cvec_scale6; }) {
            cp_s5 = cp.cvec_scale5;
            cp_s6 = cp.cvec_scale6;
        }
        if (!turn_checkpoint_cvec_matches(cp.cvec_on, cp.cvec_mode, cp.cvec_scale1, cp.cvec_scale2,
                                          req_cvec_on, req_cvec_mode, req_cvec_scale1, req_cvec_scale2,
                                          cp.cvec_apply_target, req_cvec_apply_target,
                                          cp.cvec_epoch, req_cvec_epoch,
                                          cp_s3, req_cvec_scale3, cp_s4, req_cvec_scale4,
                                          cp_s5, req_cvec_scale5, cp_s6, req_cvec_scale6)) {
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
