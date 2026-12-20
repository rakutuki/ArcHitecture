// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// include_mg/architec_mg/mg_cvec_io.hpp - Pure C++20 header-only Dual-Mode ControlVector
// (6656d, Rank-1..6, additive_rms + project_orth) GGUF v2/v3 loader, ACVI/ACVT v1 residual-tap
// binary codec, FP64 2-pass Modified Gram-Schmidt orthonormalizer, and CPU reference kernels
// for ArcHitecture-MG (Meta Muse Glimmer 1.5 30B).
//
// Zero SYCL / external dependencies. Zero modifications to protected paths.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "architec_mg/mg_config.hpp"

namespace archi_mg::cvec {

inline constexpr uint32_t kAcviAcvtVersion     = 1u;
inline constexpr uint32_t kMaxTapSamples       = 65536u;
inline constexpr uint32_t kMaxTapPromptTokens  = 1u << 20;
inline constexpr uint32_t kMaxTapProbeTokens   = 256u;
inline constexpr uint32_t kFlagTapPromptEnd    = 1u << 0;
inline constexpr uint32_t kFlagTapRollout      = 1u << 1;
inline constexpr uint32_t kFlagTapSteered      = 1u << 4; // On-Policy Pass-2 (--cvec-tap-with-cvec)
inline constexpr uint32_t kFlagTapThinkEnd     = 1u << 5; // Captured at self thinking channel close

inline constexpr char kAcviMagic[4] = {'A', 'C', 'V', 'I'};
inline constexpr char kAcvtMagic[4] = {'A', 'C', 'V', 'T'};

inline constexpr uint32_t kMaxRank    = kMgCvecMaxRank; // 6
inline constexpr uint32_t kMaxLayers  = 128u;           // Covers 52 layers with headroom

enum class MgCvecApplyTarget : uint8_t {
    BlockEnd     = 0, // Post-FFW RMSNorm + Residual Add (layer-end residual stream h_l; matches alesha-pro direction.1..51)
    BranchWrites = 1, // Post-Attention / Post-FFW RMSNorm branch write dh_l immediately before residual add
};

struct MgCvecHostData {
    bool loaded = false;
    MgCvecMode mode = MgCvecMode::Off;
    MgCvecApplyTarget apply_target = MgCvecApplyTarget::BlockEnd;
    uint32_t n_layers = 0u;
    uint32_t hidden_size = 0u;
    uint32_t first_layer = 0u;
    uint32_t last_layer = 0u;
    uint32_t rank = 1u; // 1..6
    float recommended_scale = 1.0f;
    std::string method;
    std::string preset;

    // Flat arrays [n_layers * hidden_size] per axis (empty if axis unused)
    std::array<std::vector<float>, kMaxRank> dirs;
    // Per-layer axis scales [n_layers]
    std::array<std::vector<float>, kMaxRank> s_attn;
    std::array<std::vector<float>, kMaxRank> s_ffn;
    std::array<std::vector<float>, kMaxRank> s_block;
    // Per-layer reference RMS sigma_{l,ref} for additive_rms [n_layers] (0.0 => fallback 1.0)
    std::vector<float> sigma_ref;

    std::string summary() const {
        if (!loaded) return "off";
        const char* m = (mode == MgCvecMode::AdditiveRms) ? "additive_rms"
                      : (mode == MgCvecMode::ProjectOrth) ? "project_orth"
                                                          : "off";
        const char* t = (apply_target == MgCvecApplyTarget::BranchWrites) ? "branch_writes" : "block_end";
        return std::string(m) + ":" + t + ":L" + std::to_string(first_layer) + "-" +
               std::to_string(last_layer) + ":r" + std::to_string(rank);
    }
};

struct MgCvecLoadOptions {
    std::string path;
    MgCvecMode mode_override = MgCvecMode::Off; // Off => use GGUF metadata or default ProjectOrth
    bool has_mode_override = false;
    MgCvecApplyTarget target_override = MgCvecApplyTarget::BlockEnd;
    bool has_target_override = false;
    uint32_t first_layer = 0u;
    uint32_t last_layer = 0u;
    bool has_layer_override = false;
    float file_scale = 1.0f;
    bool orthonormalize = true; // FP64 2-pass Modified Gram-Schmidt per layer
};

// ---- ACVI / ACVT v1 structs (byte-identical wire format with tools/calibrate_cvec.py) ----

struct MgAcviSample {
    std::vector<int32_t> tokens;
};

struct MgAcviFile {
    uint32_t max_probe_tokens = 0u;
    std::vector<MgAcviSample> samples;
};

struct MgAcvtHeader {
    char magic[4] = {'A', 'C', 'V', 'T'};
    uint32_t version = kAcviAcvtVersion;
    uint32_t n_samples = 0u;
    uint32_t n_layers = 0u;
    uint32_t n_embd = 0u;
    uint32_t n_probe_tokens = 0u;
    uint32_t flags = 0u;
    uint32_t reserved = 0u;
};
static_assert(sizeof(MgAcvtHeader) == 32u, "ACVT header must be 32 bytes");

struct MgAcvtSample {
    std::vector<int32_t> probe_ids;
    std::vector<float> residuals; // [n_layers * n_embd]
};

struct MgAcvtFile {
    MgAcvtHeader hdr{};
    std::vector<MgAcvtSample> samples;
};

namespace detail_mg_cvec_io {

struct ScopedFile {
    std::FILE* f = nullptr;
    ~ScopedFile() { if (f) std::fclose(f); }
    bool open(const std::string& p, const char* mode) {
        if (f) { std::fclose(f); f = nullptr; }
        f = std::fopen(p.c_str(), mode);
        return f != nullptr;
    }
};

inline bool rd(std::FILE* f, void* dst, size_t n) noexcept {
    return n == 0u || std::fread(dst, 1u, n, f) == n;
}

inline bool wr(std::FILE* f, const void* src, size_t n) noexcept {
    return n == 0u || std::fwrite(src, 1u, n, f) == n;
}

inline bool at_eof(std::FILE* f) noexcept {
    int c = std::fgetc(f);
    if (c == EOF) return true;
    std::ungetc(c, f);
    return false;
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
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

inline bool read_u32_le(const uint8_t* buf, size_t len, size_t& pos, uint32_t& out) noexcept {
    if (pos + 4u > len) return false;
    std::memcpy(&out, buf + pos, 4u);
    pos += 4u;
    return true;
}

inline bool read_u64_le(const uint8_t* buf, size_t len, size_t& pos, uint64_t& out) noexcept {
    if (pos + 8u > len) return false;
    std::memcpy(&out, buf + pos, 8u);
    pos += 8u;
    return true;
}

inline bool read_f32_le(const uint8_t* buf, size_t len, size_t& pos, float& out) noexcept {
    if (pos + 4u > len) return false;
    std::memcpy(&out, buf + pos, 4u);
    pos += 4u;
    return true;
}

inline bool read_gstr(const uint8_t* buf, size_t len, size_t& pos, std::string& out) {
    uint64_t n = 0u;
    if (!read_u64_le(buf, len, pos, n) || n > (1ull << 24) || pos + n > len) return false;
    out.assign(reinterpret_cast<const char*>(buf + pos), static_cast<size_t>(n));
    pos += static_cast<size_t>(n);
    return true;
}

inline bool skip_gguf_val(const uint8_t* buf, size_t len, size_t& pos, uint32_t vt, int depth = 0) {
    if (depth > 4) return false;
    switch (vt) {
        case 0: case 1: case 7: if (pos + 1u > len) return false; pos += 1u; return true;
        case 2: case 3:         if (pos + 2u > len) return false; pos += 2u; return true;
        case 4: case 5: case 6: if (pos + 4u > len) return false; pos += 4u; return true;
        case 10: case 11: case 12: if (pos + 8u > len) return false; pos += 8u; return true;
        case 8: { std::string tmp; return read_gstr(buf, len, pos, tmp); }
        case 9: {
            uint32_t et = 0u;
            uint64_t cnt = 0u;
            if (!read_u32_le(buf, len, pos, et) || !read_u64_le(buf, len, pos, cnt)) return false;
            if (cnt > (1ull << 22)) return false;
            for (uint64_t i = 0u; i < cnt; ++i) {
                if (!skip_gguf_val(buf, len, pos, et, depth + 1)) return false;
            }
            return true;
        }
        default: return false;
    }
}

inline bool read_f32_array_val(const uint8_t* buf, size_t len, size_t& pos, uint32_t vt, std::vector<float>& out) {
    out.clear();
    if (vt != 9u) return false;
    uint32_t et = 0u;
    uint64_t cnt = 0u;
    if (!read_u32_le(buf, len, pos, et) || !read_u64_le(buf, len, pos, cnt) || cnt > 65536u) return false;
    out.resize(static_cast<size_t>(cnt));
    for (uint64_t i = 0u; i < cnt; ++i) {
        if (et == 6u) {
            float v = 0.0f;
            if (!read_f32_le(buf, len, pos, v)) return false;
            out[static_cast<size_t>(i)] = v;
        } else if (et == 12u) {
            if (pos + 8u > len) return false;
            double v = 0.0;
            std::memcpy(&v, buf + pos, 8u);
            pos += 8u;
            out[static_cast<size_t>(i)] = static_cast<float>(v);
        } else {
            return false;
        }
    }
    return true;
}

inline bool parse_direction_tensor_name(std::string_view name, uint32_t& out_axis, uint32_t& out_layer) noexcept {
    // Accepts "direction.<L>", "direction2.<L>" .. "direction6.<L>"
    if (name.rfind("direction", 0) != 0) return false;
    size_t p = 9u;
    uint32_t ax = 0u;
    if (p < name.size() && name[p] >= '2' && name[p] <= '6') {
        ax = static_cast<uint32_t>(name[p] - '1');
        ++p;
    }
    if (p >= name.size() || name[p] != '.') return false;
    ++p;
    if (p >= name.size()) return false;
    uint32_t lay = 0u;
    for (; p < name.size(); ++p) {
        if (name[p] < '0' || name[p] > '9') return false;
        lay = lay * 10u + static_cast<uint32_t>(name[p] - '0');
        if (lay > 4096u) return false;
    }
    out_axis = ax;
    out_layer = lay;
    return true;
}

} // namespace detail_mg_cvec_io

// ---- ACVI / ACVT v1 Read & Write ----

inline bool read_acvi(const std::string& path, MgAcviFile& out, std::string& err) {
    out = MgAcviFile{};
    detail_mg_cvec_io::ScopedFile fp;
    if (!fp.open(path, "rb")) { err = "ACVI: cannot open " + path; return false; }
    char magic[4]{};
    uint32_t hdr[3]{};
    if (!detail_mg_cvec_io::rd(fp.f, magic, 4u) || !detail_mg_cvec_io::rd(fp.f, hdr, sizeof(hdr))) {
        err = "ACVI: truncated header"; return false;
    }
    if (std::memcmp(magic, kAcviMagic, 4u) != 0 || hdr[0] != kAcviAcvtVersion) {
        err = "ACVI: bad magic or version"; return false;
    }
    const uint32_t n = hdr[1];
    if (n == 0u || n > kMaxTapSamples || hdr[2] > kMaxTapProbeTokens) {
        err = "ACVI: header out of range"; return false;
    }
    out.max_probe_tokens = hdr[2];
    out.samples.resize(n);
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t cnt = 0u;
        if (!detail_mg_cvec_io::rd(fp.f, &cnt, 4u) || cnt == 0u || cnt > kMaxTapPromptTokens) {
            err = "ACVI: bad token count at sample " + std::to_string(i); return false;
        }
        out.samples[i].tokens.resize(cnt);
        if (!detail_mg_cvec_io::rd(fp.f, out.samples[i].tokens.data(), static_cast<size_t>(cnt) * 4u)) {
            err = "ACVI: truncated sample " + std::to_string(i); return false;
        }
    }
    if (!detail_mg_cvec_io::at_eof(fp.f)) { err = "ACVI: trailing bytes"; return false; }
    return true;
}

inline bool write_acvi(const std::string& path, const MgAcviFile& in, std::string& err) {
    if (in.samples.empty() || in.samples.size() > kMaxTapSamples || in.max_probe_tokens > kMaxTapProbeTokens) {
        err = "ACVI: invalid header"; return false;
    }
    detail_mg_cvec_io::ScopedFile fp;
    if (!fp.open(path, "wb")) { err = "ACVI: cannot create " + path; return false; }
    const uint32_t hdr[3] = {kAcviAcvtVersion, static_cast<uint32_t>(in.samples.size()), in.max_probe_tokens};
    bool ok = detail_mg_cvec_io::wr(fp.f, kAcviMagic, 4u) && detail_mg_cvec_io::wr(fp.f, hdr, sizeof(hdr));
    for (const auto& s : in.samples) {
        if (s.tokens.empty() || s.tokens.size() > kMaxTapPromptTokens) { err = "ACVI: bad sample len"; return false; }
        const uint32_t cnt = static_cast<uint32_t>(s.tokens.size());
        ok = ok && detail_mg_cvec_io::wr(fp.f, &cnt, 4u) &&
             detail_mg_cvec_io::wr(fp.f, s.tokens.data(), static_cast<size_t>(cnt) * 4u);
    }
    if (!ok || std::fflush(fp.f) != 0 || std::ferror(fp.f)) { err = "ACVI: write error"; return false; }
    return true;
}

class MgAcvtWriter {
public:
    MgAcvtWriter() = default;
    ~MgAcvtWriter() { if (f_) { std::fflush(f_); std::fclose(f_); f_ = nullptr; } }
    MgAcvtWriter(const MgAcvtWriter&) = delete;
    MgAcvtWriter& operator=(const MgAcvtWriter&) = delete;

    bool open(const std::string& path, uint32_t n_samples, uint32_t n_layers, uint32_t n_embd,
              uint32_t n_probe_tokens, uint32_t flags, std::string& err) {
        if (f_) { err = "ACVT: already open"; return false; }
        if (n_samples == 0u || n_samples > kMaxTapSamples || n_layers == 0u || n_embd == 0u ||
            n_probe_tokens > kMaxTapProbeTokens) {
            err = "ACVT: header out of range"; return false;
        }
        f_ = std::fopen(path.c_str(), "wb");
        if (!f_) { err = "ACVT: cannot create " + path; return false; }
        MgAcvtHeader h{};
        h.n_samples = n_samples;
        h.n_layers = n_layers;
        h.n_embd = n_embd;
        h.n_probe_tokens = n_probe_tokens;
        h.flags = flags;
        if (!detail_mg_cvec_io::wr(f_, &h, sizeof(h))) {
            err = "ACVT: header write failed"; std::fclose(f_); f_ = nullptr; return false;
        }
        n_samples_ = n_samples;
        n_probe_ = n_probe_tokens;
        n_floats_ = static_cast<size_t>(n_layers) * static_cast<size_t>(n_embd);
        written_ = 0u;
        return true;
    }

    bool write_sample(const int32_t* probe_ids, size_t n_probe, const float* residuals, size_t n_floats, std::string& err) {
        if (!f_ || written_ >= n_samples_ || n_probe != n_probe_ || n_floats != n_floats_) {
            err = "ACVT: sample mismatch"; return false;
        }
        if ((n_probe > 0u && !detail_mg_cvec_io::wr(f_, probe_ids, n_probe * 4u)) ||
            !detail_mg_cvec_io::wr(f_, residuals, n_floats * 4u)) {
            err = "ACVT: sample write failed"; return false;
        }
        ++written_;
        return true;
    }

    bool close(std::string& err) {
        if (!f_) return true;
        const bool ok = (std::fflush(f_) == 0) && !std::ferror(f_);
        std::fclose(f_);
        f_ = nullptr;
        if (!ok || written_ != n_samples_) { err = "ACVT: close/count mismatch"; return false; }
        return true;
    }

private:
    std::FILE* f_ = nullptr;
    uint32_t n_samples_ = 0u, n_probe_ = 0u, written_ = 0u;
    size_t n_floats_ = 0u;
};

inline bool read_acvt(const std::string& path, MgAcvtFile& out, std::string& err) {
    out = MgAcvtFile{};
    detail_mg_cvec_io::ScopedFile fp;
    if (!fp.open(path, "rb")) { err = "ACVT: cannot open " + path; return false; }
    if (!detail_mg_cvec_io::rd(fp.f, &out.hdr, sizeof(out.hdr))) { err = "ACVT: truncated header"; return false; }
    const auto& h = out.hdr;
    if (std::memcmp(h.magic, kAcvtMagic, 4u) != 0 || h.version != kAcviAcvtVersion || h.reserved != 0u ||
        h.n_samples == 0u || h.n_samples > kMaxTapSamples || h.n_layers == 0u || h.n_embd == 0u ||
        h.n_probe_tokens > kMaxTapProbeTokens) {
        err = "ACVT: invalid header"; return false;
    }
    out.samples.resize(h.n_samples);
    for (uint32_t i = 0u; i < h.n_samples; ++i) {
        auto& s = out.samples[i];
        s.probe_ids.resize(h.n_probe_tokens);
        s.residuals.resize(static_cast<size_t>(h.n_layers) * static_cast<size_t>(h.n_embd));
        if ((h.n_probe_tokens > 0u && !detail_mg_cvec_io::rd(fp.f, s.probe_ids.data(), s.probe_ids.size() * 4u)) ||
            !detail_mg_cvec_io::rd(fp.f, s.residuals.data(), s.residuals.size() * 4u)) {
            err = "ACVT: truncated sample " + std::to_string(i); return false;
        }
    }
    if (!detail_mg_cvec_io::at_eof(fp.f)) { err = "ACVT: trailing bytes"; return false; }
    return true;
}

// ---- Dual-Mode ControlVector GGUF v2/v3 Loader ----

inline bool load_mg_cvec_gguf(const MgCvecLoadOptions& opts, uint32_t n_layers, uint32_t hidden_size,
                              MgCvecHostData& out, std::string& err) {
    out = MgCvecHostData{};
    if (opts.path.empty()) return true;
    if (n_layers == 0u || n_layers > kMaxLayers || hidden_size == 0u) {
        err = "mg_cvec: invalid model geometry"; return false;
    }

    detail_mg_cvec_io::ScopedFile fp;
    if (!fp.open(opts.path, "rb")) { err = "mg_cvec: cannot open " + opts.path; return false; }
    std::fseek(fp.f, 0, SEEK_END);
    const long fsz = std::ftell(fp.f);
    std::fseek(fp.f, 0, SEEK_SET);
    if (fsz < 24L || fsz > (512L << 20)) { err = "mg_cvec: invalid GGUF file size"; return false; }
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    if (!detail_mg_cvec_io::rd(fp.f, buf.data(), buf.size())) { err = "mg_cvec: read failed"; return false; }
    if (std::memcmp(buf.data(), "GGUF", 4u) != 0) { err = "mg_cvec: bad GGUF magic"; return false; }

    size_t pos = 4u;
    uint32_t ver = 0u;
    uint64_t n_tensors = 0u, n_kv = 0u;
    if (!detail_mg_cvec_io::read_u32_le(buf.data(), buf.size(), pos, ver) ||
        !detail_mg_cvec_io::read_u64_le(buf.data(), buf.size(), pos, n_tensors) ||
        !detail_mg_cvec_io::read_u64_le(buf.data(), buf.size(), pos, n_kv)) {
        err = "mg_cvec: truncated GGUF header"; return false;
    }
    if (ver != 2u && ver != 3u) { err = "mg_cvec: unsupported GGUF version"; return false; }

    uint64_t alignment = 32u;
    std::string meta_mode, meta_target;
    uint32_t meta_first = 0u, meta_last = n_layers - 1u;
    bool has_meta_first = false, has_meta_last = false;
    float rec_scale = 1.0f;
    std::vector<float> meta_s_attn, meta_s_ffn, meta_s_block, meta_sigma_ref;
    std::array<std::vector<float>, kMaxRank> meta_axis_scale;

    for (uint64_t i = 0u; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0u;
        if (!detail_mg_cvec_io::read_gstr(buf.data(), buf.size(), pos, key) ||
            !detail_mg_cvec_io::read_u32_le(buf.data(), buf.size(), pos, vt)) {
            err = "mg_cvec: truncated KV entry"; return false;
        }
        if (key == "general.alignment" && (vt == 4u || vt == 5u)) {
            uint32_t a = 32u;
            if (!detail_mg_cvec_io::read_u32_le(buf.data(), buf.size(), pos, a)) return false;
            if (a >= 1u) alignment = a;
        } else if ((key == "cvec.mode" || key == "controlvector.mode") && vt == 8u) {
            if (!detail_mg_cvec_io::read_gstr(buf.data(), buf.size(), pos, meta_mode)) return false;
        } else if ((key == "cvec.apply_target" || key == "controlvector.apply_target") && vt == 8u) {
            if (!detail_mg_cvec_io::read_gstr(buf.data(), buf.size(), pos, meta_target)) return false;
        } else if ((key == "cvec.method" || key == "controlvector.method") && vt == 8u) {
            if (!detail_mg_cvec_io::read_gstr(buf.data(), buf.size(), pos, out.method)) return false;
        } else if ((key == "cvec.preset" || key == "controlvector.preset") && vt == 8u) {
            if (!detail_mg_cvec_io::read_gstr(buf.data(), buf.size(), pos, out.preset)) return false;
        } else if ((key == "cvec.layer_start" || key == "controlvector.layer_start") && (vt == 4u || vt == 5u)) {
            uint32_t v = 0u;
            if (!detail_mg_cvec_io::read_u32_le(buf.data(), buf.size(), pos, v)) return false;
            meta_first = v; has_meta_first = true;
        } else if ((key == "cvec.layer_end" || key == "controlvector.layer_end") && (vt == 4u || vt == 5u)) {
            uint32_t v = 0u;
            if (!detail_mg_cvec_io::read_u32_le(buf.data(), buf.size(), pos, v)) return false;
            meta_last = v; has_meta_last = true;
        } else if ((key == "cvec.recommended_scale" || key == "controlvector.recommended_scale") && vt == 6u) {
            if (!detail_mg_cvec_io::read_f32_le(buf.data(), buf.size(), pos, rec_scale)) return false;
        } else if (key == "cvec.s_attn" || key == "cvec.s_mixer" || key == "controlvector.s_mixer") {
            if (!detail_mg_cvec_io::read_f32_array_val(buf.data(), buf.size(), pos, vt, meta_s_attn)) return false;
        } else if (key == "cvec.s_ffn" || key == "controlvector.s_ffn") {
            if (!detail_mg_cvec_io::read_f32_array_val(buf.data(), buf.size(), pos, vt, meta_s_ffn)) return false;
        } else if (key == "cvec.s_block" || key == "controlvector.s_block") {
            if (!detail_mg_cvec_io::read_f32_array_val(buf.data(), buf.size(), pos, vt, meta_s_block)) return false;
        } else if (key == "cvec.sigma_ref" || key == "controlvector.sigma_ref") {
            if (!detail_mg_cvec_io::read_f32_array_val(buf.data(), buf.size(), pos, vt, meta_sigma_ref)) return false;
        } else {
            if (!detail_mg_cvec_io::skip_gguf_val(buf.data(), buf.size(), pos, vt)) {
                err = "mg_cvec: failed to skip KV " + key; return false;
            }
        }
    }

    struct TInfo { std::string name; uint32_t gtype; uint64_t dim; uint64_t off; };
    std::vector<TInfo> tinfos;
    tinfos.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0u; i < n_tensors; ++i) {
        std::string name;
        uint32_t nd = 0u;
        if (!detail_mg_cvec_io::read_gstr(buf.data(), buf.size(), pos, name) ||
            !detail_mg_cvec_io::read_u32_le(buf.data(), buf.size(), pos, nd) || nd == 0u || nd > 4u) {
            err = "mg_cvec: bad tensor header"; return false;
        }
        uint64_t ne0 = 0u;
        for (uint32_t d = 0u; d < nd; ++d) {
            uint64_t v = 0u;
            if (!detail_mg_cvec_io::read_u64_le(buf.data(), buf.size(), pos, v)) return false;
            if (d == 0u) ne0 = v;
        }
        uint32_t gt = 0u;
        uint64_t off = 0u;
        if (!detail_mg_cvec_io::read_u32_le(buf.data(), buf.size(), pos, gt) ||
            !detail_mg_cvec_io::read_u64_le(buf.data(), buf.size(), pos, off)) {
            err = "mg_cvec: truncated tensor meta"; return false;
        }
        if (nd == 1u) tinfos.push_back(TInfo{std::move(name), gt, ne0, off});
    }

    const size_t data_base = static_cast<size_t>(((pos + alignment - 1u) / alignment) * alignment);
    if (data_base > buf.size()) { err = "mg_cvec: data_base past EOF"; return false; }

    std::array<std::vector<double>, kMaxRank> acc;
    std::array<std::vector<uint8_t>, kMaxRank> present;
    for (uint32_t r = 0u; r < kMaxRank; ++r) {
        acc[r].assign(static_cast<size_t>(n_layers) * hidden_size, 0.0);
        present[r].assign(n_layers, 0u);
    }

    uint32_t min_found_layer = n_layers;
    uint32_t max_found_layer = 0u;
    uint32_t any_found = 0u;

    for (const auto& ti : tinfos) {
        uint32_t ax = 0u, lay = 0u;
        if (!detail_mg_cvec_io::parse_direction_tensor_name(ti.name, ax, lay)) continue;
        if (ax >= kMaxRank || lay >= n_layers) continue;
        if (ti.dim != hidden_size) {
            err = "mg_cvec: dim mismatch in " + ti.name + " (got " + std::to_string(ti.dim) +
                  ", expected " + std::to_string(hidden_size) + ")";
            return false;
        }
        const size_t elem_bytes = (ti.gtype == 0u) ? 4u : ((ti.gtype == 1u || ti.gtype == 30u) ? 2u : 0u);
        if (elem_bytes == 0u) { err = "mg_cvec: unsupported tensor dtype in " + ti.name; return false; }
        const size_t byte_off = data_base + static_cast<size_t>(ti.off);
        const size_t byte_len = static_cast<size_t>(hidden_size) * elem_bytes;
        if (byte_off + byte_len > buf.size()) { err = "mg_cvec: tensor payload out of bounds: " + ti.name; return false; }

        double* dst = acc[ax].data() + static_cast<size_t>(lay) * hidden_size;
        const uint8_t* src = buf.data() + byte_off;
        for (uint32_t d = 0u; d < hidden_size; ++d) {
            float v = 0.0f;
            if (ti.gtype == 0u) {
                std::memcpy(&v, src + static_cast<size_t>(d) * 4u, 4u);
            } else if (ti.gtype == 1u) {
                uint16_t h = 0u;
                std::memcpy(&h, src + static_cast<size_t>(d) * 2u, 2u);
                v = detail_mg_cvec_io::f16_bits_to_f32(h);
            } else {
                uint16_t b = 0u;
                std::memcpy(&b, src + static_cast<size_t>(d) * 2u, 2u);
                v = bf16_to_f32(b);
            }
            if (!std::isfinite(v)) { err = "mg_cvec: non-finite element in " + ti.name; return false; }
            dst[d] = static_cast<double>(v);
        }
        present[ax][lay] = 1u;
        min_found_layer = (std::min)(min_found_layer, lay);
        max_found_layer = (std::max)(max_found_layer, lay);
        ++any_found;
    }

    if (any_found == 0u) { err = "mg_cvec: no direction.* tensors found in " + opts.path; return false; }

    // Resolve mode, target, layer bounds
    MgCvecMode mode = MgCvecMode::ProjectOrth;
    if (meta_mode == "additive_rms" || meta_mode == "add_rms" || meta_mode == "add") {
        mode = MgCvecMode::AdditiveRms;
    } else if (meta_mode == "project_orth" || meta_mode == "project") {
        mode = MgCvecMode::ProjectOrth;
    }
    if (opts.has_mode_override) mode = opts.mode_override;

    MgCvecApplyTarget target = (mode == MgCvecMode::AdditiveRms)
                                   ? MgCvecApplyTarget::BlockEnd
                                   : MgCvecApplyTarget::BlockEnd;
    if (meta_target == "branch_writes") target = MgCvecApplyTarget::BranchWrites;
    else if (meta_target == "block_end") target = MgCvecApplyTarget::BlockEnd;
    if (opts.has_target_override) target = opts.target_override;
    // Enforce Sandwich Post-Norm contract: additive_rms always operates on post-FFW layer-end residual stream
    if (mode == MgCvecMode::AdditiveRms) target = MgCvecApplyTarget::BlockEnd;

    uint32_t lo = has_meta_first ? meta_first : min_found_layer;
    uint32_t hi = has_meta_last ? meta_last : max_found_layer;
    if (opts.has_layer_override) { lo = opts.first_layer; hi = opts.last_layer; }
    lo = (std::min)(lo, n_layers - 1u);
    hi = (std::min)(hi, n_layers - 1u);
    if (lo > hi) { err = "mg_cvec: empty layer range"; return false; }

    // Determine effective rank and apply FP64 2-pass Modified Gram-Schmidt orthonormalization per layer
    uint32_t eff_rank = 1u;
    for (uint32_t r = 1u; r < kMaxRank; ++r) {
        for (uint32_t l = lo; l <= hi; ++l) {
            if (present[r][l]) { eff_rank = r + 1u; break; }
        }
    }

    out.loaded = true;
    out.mode = mode;
    out.apply_target = target;
    out.n_layers = n_layers;
    out.hidden_size = hidden_size;
    out.first_layer = lo;
    out.last_layer = hi;
    out.rank = eff_rank;
    out.recommended_scale = rec_scale;
    out.sigma_ref.assign(n_layers, 0.0f);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        if (l < meta_sigma_ref.size() && std::isfinite(meta_sigma_ref[l]) && meta_sigma_ref[l] > 1e-6f) {
            out.sigma_ref[l] = meta_sigma_ref[l];
        }
    }

    for (uint32_t r = 0u; r < eff_rank; ++r) {
        out.dirs[r].assign(static_cast<size_t>(n_layers) * hidden_size, 0.0f);
        out.s_attn[r].assign(n_layers, 0.0f);
        out.s_ffn[r].assign(n_layers, 0.0f);
        out.s_block[r].assign(n_layers, 0.0f);
    }

    for (uint32_t l = lo; l <= hi; ++l) {
        std::vector<std::vector<double>> basis;
        for (uint32_t r = 0u; r < eff_rank; ++r) {
            if (!present[r][l]) continue;
            const double* raw = acc[r].data() + static_cast<size_t>(l) * hidden_size;
            std::vector<double> v(raw, raw + hidden_size);
            if (opts.orthonormalize) {
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& b : basis) {
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < hidden_size; ++d) dot += v[d] * b[d];
                        for (uint32_t d = 0u; d < hidden_size; ++d) v[d] -= dot * b[d];
                    }
                }
            }
            double sq = 0.0;
            for (uint32_t d = 0u; d < hidden_size; ++d) sq += v[d] * v[d];
            const double nrm = std::sqrt(sq);
            if (!(nrm > 1e-8 && std::isfinite(nrm))) continue;
            const double inv = 1.0 / nrm;
            for (uint32_t d = 0u; d < hidden_size; ++d) v[d] *= inv;
            basis.push_back(v);

            float* dst = out.dirs[r].data() + static_cast<size_t>(l) * hidden_size;
            for (uint32_t d = 0u; d < hidden_size; ++d) dst[d] = static_cast<float>(v[d]);

            const float sa = (l < meta_s_attn.size()) ? meta_s_attn[l] : 1.0f;
            const float sf = (l < meta_s_ffn.size()) ? meta_s_ffn[l] : 1.0f;
            const float sb = (l < meta_s_block.size()) ? meta_s_block[l] : 1.0f;
            out.s_attn[r][l]  = sa * opts.file_scale;
            out.s_ffn[r][l]   = sf * opts.file_scale;
            out.s_block[r][l] = sb * opts.file_scale;
        }
    }
    return true;
}

// ---- Exact CPU Reference for Fused Post-RMSNorm + Sandwich-Post Dual-Mode CVec + Residual Add ----
// Mathematical contract:
//   1) Always compute Post-RMSNorm(branch, w_post, eps=1e-8) first -> bw[d].
//   2) If mode == ProjectOrth && target == BranchWrites && layer active:
//        bw <- bw - sum_{r=1..rank} (s_branch[r] * req_s[r]) * <bw, v_r> * v_r
//   3) Residual add: h <- h + bw
//   4) If is_ffn && layer active:
//        - If mode == AdditiveRms:
//            ratio = clamp(rms(h) / sigma_ref, 0.25, 4.0)  (or 1.0 if sigma_ref <= 0)
//            h <- h + sum_{r=1..rank} (s_block[r] * req_s[r] * ratio) * u_r
//        - Else if mode == ProjectOrth && target == BlockEnd:
//            h <- h - sum_{r=1..rank} (s_block[r] * req_s[r]) * <h, v_r> * v_r
inline void mg_post_rmsnorm_cvec_residual_add_cpu(
    const float* branch, const float* w_post, float* residual,
    uint32_t T, uint32_t D, float post_eps,
    MgCvecMode mode, MgCvecApplyTarget target, bool is_ffn,
    uint32_t rank,
    const std::array<const float*, kMaxRank>& dirs,
    const std::array<float, kMaxRank>& eff_branch_scales,
    const std::array<float, kMaxRank>& eff_block_scales,
    float sigma_ref,
    float* tap_out_last_tok = nullptr,
    bool tap_with_cvec = false) noexcept
{
    const uint32_t use_rank = (std::min)(rank, kMaxRank);
    std::vector<float> bw(D);

    for (uint32_t t = 0u; t < T; ++t) {
        const float* bt = branch + static_cast<size_t>(t) * D;
        float* rt = residual + static_cast<size_t>(t) * D;

        // Step 1: Sandwich Post-RMSNorm (eps = 1e-8)
        double sq = 0.0;
        for (uint32_t d = 0u; d < D; ++d) sq += static_cast<double>(bt[d]) * static_cast<double>(bt[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + post_eps);

        // Fast bypass when OFF -> 0-ULP identical with MG-1 mg_post_rmsnorm_residual_add_cpu
        if (mode == MgCvecMode::Off) {
            for (uint32_t d = 0u; d < D; ++d) rt[d] += bt[d] * inv * w_post[d];
            if (is_ffn && tap_out_last_tok != nullptr && t + 1u == T) {
                std::memcpy(tap_out_last_tok, rt, static_cast<size_t>(D) * sizeof(float));
            }
            continue;
        }

        for (uint32_t d = 0u; d < D; ++d) bw[d] = bt[d] * inv * w_post[d];

        // Step 2: Post-Norm Branch-Write ProjectOrth (before residual add)
        if (mode == MgCvecMode::ProjectOrth && target == MgCvecApplyTarget::BranchWrites) {
            std::array<float, kMaxRank> coeff{};
            bool any = false;
            for (uint32_t r = 0u; r < use_rank; ++r) {
                if (dirs[r] != nullptr && eff_branch_scales[r] != 0.0f) {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) dot += static_cast<double>(bw[d]) * static_cast<double>(dirs[r][d]);
                    coeff[r] = static_cast<float>(-dot * static_cast<double>(eff_branch_scales[r]));
                    any = true;
                }
            }
            if (any) {
                for (uint32_t d = 0u; d < D; ++d) {
                    float delta = 0.0f;
                    for (uint32_t r = 0u; r < use_rank; ++r) {
                        if (coeff[r] != 0.0f) delta += coeff[r] * dirs[r][d];
                    }
                    bw[d] += delta;
                }
            }
        }

        // Step 3: Residual Add
        for (uint32_t d = 0u; d < D; ++d) rt[d] += bw[d];

        // Pre-steering layer-end tap (Pass-1)
        if (is_ffn && tap_out_last_tok != nullptr && !tap_with_cvec && t + 1u == T) {
            std::memcpy(tap_out_last_tok, rt, static_cast<size_t>(D) * sizeof(float));
        }

        // Step 4: Layer-end steering (Post-FFW residual stream h_l)
        if (is_ffn) {
            if (mode == MgCvecMode::AdditiveRms) {
                bool any = false;
                for (uint32_t r = 0u; r < use_rank; ++r) {
                    if (dirs[r] != nullptr && eff_block_scales[r] != 0.0f) { any = true; break; }
                }
                if (any) {
                    double hsq = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) hsq += static_cast<double>(rt[d]) * static_cast<double>(rt[d]);
                    const float h_rms = std::sqrt(static_cast<float>(hsq / static_cast<double>(D)) + post_eps);
                    float ratio = (sigma_ref > 1e-6f) ? (h_rms / sigma_ref) : 1.0f;
                    ratio = (std::max)(0.25f, (std::min)(4.0f, ratio));
                    for (uint32_t d = 0u; d < D; ++d) {
                        float delta = 0.0f;
                        for (uint32_t r = 0u; r < use_rank; ++r) {
                            if (dirs[r] != nullptr && eff_block_scales[r] != 0.0f) {
                                delta += (eff_block_scales[r] * ratio) * dirs[r][d];
                            }
                        }
                        rt[d] += delta;
                    }
                }
            } else if (mode == MgCvecMode::ProjectOrth && target == MgCvecApplyTarget::BlockEnd) {
                std::array<float, kMaxRank> coeff{};
                bool any = false;
                for (uint32_t r = 0u; r < use_rank; ++r) {
                    if (dirs[r] != nullptr && eff_block_scales[r] != 0.0f) {
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < D; ++d) dot += static_cast<double>(rt[d]) * static_cast<double>(dirs[r][d]);
                        coeff[r] = static_cast<float>(-dot * static_cast<double>(eff_block_scales[r]));
                        any = true;
                    }
                }
                if (any) {
                    for (uint32_t d = 0u; d < D; ++d) {
                        float delta = 0.0f;
                        for (uint32_t r = 0u; r < use_rank; ++r) {
                            if (coeff[r] != 0.0f) delta += coeff[r] * dirs[r][d];
                        }
                        rt[d] += delta;
                    }
                }
            }

            // Post-steering layer-end tap (On-Policy Pass-2)
            if (tap_out_last_tok != nullptr && tap_with_cvec && t + 1u == T) {
                std::memcpy(tap_out_last_tok, rt, static_cast<size_t>(D) * sizeof(float));
            }
        }
    }
}

} // namespace archi_mg::cvec
