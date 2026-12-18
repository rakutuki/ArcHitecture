// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/runtime/cvec_tap_ds4.hpp - DeepSeek-V4.1-Flash-1214 (5120d / mHC 4-stream / 40-layer)
// Control Vector GGUF v2/v3 loader, ACVI/ACVT v1 residual-tap binary codec, and 4-stream mean
// projection/addition CPU reference. Header-only pure C++20 (zero SYCL / external dependencies).
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace archi_own::ds4_cvec {

static_assert(std::endian::native == std::endian::little, "ACVI/ACVT/GGUF are little-endian");

// ---- ACVI / ACVT v1 binary contract (byte-identical to own/runtime/cvec_tap_b70.hpp) ----
inline constexpr char kAcviMagic[4] = {'A', 'C', 'V', 'I'};
inline constexpr char kAcvtMagic[4] = {'A', 'C', 'V', 'T'};
inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr uint32_t kMaxSamples = 4096u;
inline constexpr uint32_t kMaxProbeTokens = 64u;
inline constexpr uint32_t kMaxPromptTokens = 8192u;
inline constexpr uint32_t kFlagStreamAveraged = 1u << 0;

namespace detail {

struct File {
    std::FILE* f = nullptr;
    File() = default;
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() {
        if (f != nullptr) std::fclose(f);
    }
    bool open(const std::string& path, const char* mode) {
        f = std::fopen(path.c_str(), mode);
        return f != nullptr;
    }
};

inline bool rd(std::FILE* f, void* p, size_t n) { return n == 0u || std::fread(p, 1, n, f) == n; }
inline bool wr(std::FILE* f, const void* p, size_t n) { return n == 0u || std::fwrite(p, 1, n, f) == n; }

inline bool at_eof(std::FILE* f) {
    const int c = std::fgetc(f);
    if (c == EOF) return true;
    std::ungetc(c, f);
    return false;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            uint32_t mant = m;
            int32_t exp = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = s | ((uint32_t) (exp + 127) << 23) | (mant << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = ((uint32_t) b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    for (size_t i = 0; i < sv.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(sv[i]);
        out[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
    }
    return out;
}

}  // namespace detail

struct AcviSample {
    std::vector<int32_t> tokens;
};

struct AcviFile {
    uint32_t max_probe_tokens = 4u;
    std::vector<AcviSample> samples;
};

inline bool read_acvi(const std::string& path, AcviFile& out, std::string& err) {
    out = AcviFile{};
    detail::File fp;
    if (!fp.open(path, "rb")) {
        err = "cannot open ACVI file: " + path;
        return false;
    }
    char magic[4]{};
    uint32_t hdr[3]{};
    if (!detail::rd(fp.f, magic, 4) || !detail::rd(fp.f, hdr, sizeof(hdr))) {
        err = "ACVI: truncated header";
        return false;
    }
    if (std::memcmp(magic, kAcviMagic, 4) != 0) {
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
        if (!detail::rd(fp.f, &n, 4)) {
            err = "ACVI: truncated record " + std::to_string(i);
            return false;
        }
        if (n < 1u || n > kMaxPromptTokens) {
            err = "ACVI: n_tokens out of range in record " + std::to_string(i);
            return false;
        }
        out.samples[i].tokens.resize(n);
        if (!detail::rd(fp.f, out.samples[i].tokens.data(), (size_t) n * 4u)) {
            err = "ACVI: truncated tokens in record " + std::to_string(i);
            return false;
        }
    }
    if (!detail::at_eof(fp.f)) {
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
    detail::File fp;
    if (!fp.open(path, "wb")) {
        err = "cannot create ACVI file: " + path;
        return false;
    }
    const uint32_t hdr[3] = {kFormatVersion, (uint32_t) in.samples.size(), in.max_probe_tokens};
    bool ok = detail::wr(fp.f, kAcviMagic, 4) && detail::wr(fp.f, hdr, sizeof(hdr));
    for (const auto& s : in.samples) {
        const uint32_t n = (uint32_t) s.tokens.size();
        ok = ok && detail::wr(fp.f, &n, 4) && detail::wr(fp.f, s.tokens.data(), (size_t) n * 4u);
    }
    if (!ok || std::fflush(fp.f) != 0 || std::ferror(fp.f)) {
        err = "ACVI: write failed: " + path;
        return false;
    }
    return true;
}

struct AcvtHeader {
    char magic[4] = {'A', 'C', 'V', 'T'};
    uint32_t version = kFormatVersion;
    uint32_t n_samples = 0u;
    uint32_t n_layers = 0u;
    uint32_t n_embd = 0u;
    uint32_t n_probe_tokens = 0u;
    uint32_t flags = 0u;
    uint32_t reserved = 0u;
};
static_assert(sizeof(AcvtHeader) == 32u, "ACVT header must be 32 bytes");

struct AcvtSample {
    std::vector<int32_t> probe_ids;
    std::vector<float> residuals;  // n_layers * n_embd
};

struct AcvtFile {
    AcvtHeader hdr{};
    std::vector<AcvtSample> samples;
};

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
        if (!detail::wr(f_, &h, sizeof(h))) {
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
        if (!detail::wr(f_, probe_ids, n_probe * 4u) || !detail::wr(f_, residuals, n_floats * 4u)) {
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
    detail::File fp;
    if (!fp.open(path, "rb")) {
        err = "cannot open ACVT file: " + path;
        return false;
    }
    if (!detail::rd(fp.f, &out.hdr, sizeof(out.hdr))) {
        err = "ACVT: truncated header";
        return false;
    }
    const AcvtHeader& h = out.hdr;
    if (std::memcmp(h.magic, kAcvtMagic, 4) != 0) {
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
        if (!detail::rd(fp.f, s.probe_ids.data(), s.probe_ids.size() * 4u) ||
            !detail::rd(fp.f, s.residuals.data(), s.residuals.size() * 4u)) {
            err = "ACVT: truncated sample " + std::to_string(i);
            return false;
        }
    }
    if (!detail::at_eof(fp.f)) {
        err = "ACVT: trailing bytes after the last sample";
        return false;
    }
    return true;
}

/// Average mHC 4-stream residuals [n_layers, hc, n_embd] -> [n_layers, n_embd] in FP64 accumulation.
inline void average_streams_to_f32(const float* raw_l_hc_d, uint32_t n_layers, uint32_t hc, uint32_t n_embd,
                                   float* out_l_d) {
    const double inv_hc = 1.0 / (double) hc;
    for (uint32_t l = 0; l < n_layers; ++l) {
        for (uint32_t d = 0; d < n_embd; ++d) {
            double sum = 0.0;
            for (uint32_t s = 0; s < hc; ++s) {
                sum += (double) raw_l_hc_d[((size_t) l * hc + s) * n_embd + d];
            }
            out_l_d[(size_t) l * n_embd + d] = (float) (sum * inv_hc);
        }
    }
}

/// Tap capture sink for DeepSeek-V4.1 (all 40 layers, last prompt token pos = T - 1).
struct Ds4TapSink {
    uint32_t n_layers = 0u;
    uint32_t hc = 4u;
    uint32_t n_embd = 5120u;
    int32_t target_pos = -1;
    std::vector<float> raw_stage;    // [n_layers, hc, n_embd]
    std::vector<uint8_t> captured;   // [n_layers]
    bool armed = false;

    void init(uint32_t layers, uint32_t streams, uint32_t embd) {
        n_layers = layers;
        hc = streams;
        n_embd = embd;
        raw_stage.assign((size_t) layers * streams * embd, 0.0f);
        captured.assign(layers, 0u);
        target_pos = -1;
        armed = false;
    }

    void arm_for_pos(int32_t pos) {
        std::fill(captured.begin(), captured.end(), (uint8_t) 0u);
        target_pos = pos;
        armed = true;
    }

    void disarm() noexcept { armed = false; }

    float* layer_dst(uint32_t layer) noexcept {
        if (!armed || layer >= n_layers) return nullptr;
        captured[layer] = 1u;
        return raw_stage.data() + (size_t) layer * hc * n_embd;
    }

    bool all_captured() const noexcept {
        if (n_layers == 0u || captured.size() != n_layers) return false;
        for (uint8_t c : captured) {
            if (c == 0u) return false;
        }
        return true;
    }
};

// ---- Control Vector GGUF v2/v3 loader for DeepSeek-V4.1 (5120d, 40 layers, Rank-1 & Rank-2) ----
struct Ds4CvecFileSpec {
    std::string path;
    float scale = 1.0f;
};

struct Ds4CvecLoadOptions {
    std::vector<Ds4CvecFileSpec> files;
    int layer_start = 4;
    int layer_end = 36;
    int mode = 0;               // 0 = project, 1 = add
    std::string dir = "per-layer";  // "per-layer" | "shared" | "single:L"
    float scale2 = 1.0f;
    bool scale2_set = false;
};

struct Ds4CvecHostData {
    bool loaded = false;
    int mode = 0;               // 0 = project, 1 = add
    int first_layer = 0;
    int last_layer = -1;
    uint32_t n_layers = 0u;
    uint32_t n_embd = 0u;
    int rank = 1;               // 1 or 2
    float scale2_ratio = 1.0f;
    std::string dir_mode = "per-layer";
    std::vector<float> dir1;    // [n_layers, n_embd] (unit vec in project mode, scaled vec in add mode)
    std::vector<float> s1;      // [n_layers] (0.0f on inactive layers)
    std::vector<float> dir2;    // [n_layers, n_embd] (empty when rank == 1)
    std::vector<float> s2;      // [n_layers] (empty when rank == 1)

    std::string info_summary() const {
        if (!loaded || last_layer < first_layer) return "off";
        std::string s = (mode == 1 ? "add:" : "project:") +
                        std::to_string(first_layer) + "-" + std::to_string(last_layer);
        if (dir_mode == "shared") s += ":shared";
        else if (dir_mode.rfind("single:", 0) == 0) s += ":single" + dir_mode.substr(7);
        if (rank >= 2) s += ":r2";
        return s;
    }
};

/// Parse "<path>:<scale>" (respecting Windows drive letters like "C:\foo\bar.gguf:1.0").
inline bool parse_cvec_scaled_arg(const std::string& raw, Ds4CvecFileSpec& out, std::string& err) {
    const size_t colon = raw.rfind(':');
    if (colon == std::string::npos || colon <= 1u || colon + 1u >= raw.size()) {
        err = "invalid --control-vector-scaled format (expected <path>:<scale>): " + raw;
        return false;
    }
    const std::string sc_str = raw.substr(colon + 1u);
    char* endp = nullptr;
    const float sc = std::strtof(sc_str.c_str(), &endp);
    if (endp == sc_str.c_str() || *endp != '\0' || !std::isfinite(sc)) {
        err = "invalid scale in --control-vector-scaled: " + raw;
        return false;
    }
    out.path = raw.substr(0, colon);
    out.scale = sc;
    return true;
}

inline bool load_ds4_cvec_gguf(const Ds4CvecLoadOptions& opts, uint32_t n_layers, uint32_t n_embd,
                               Ds4CvecHostData& out, std::string& err) {
    out = Ds4CvecHostData{};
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

    std::vector<double> acc1((size_t) n_layers * n_embd, 0.0);
    std::vector<double> acc2((size_t) n_layers * n_embd, 0.0);
    std::vector<uint8_t> has1(n_layers, 0u);
    std::vector<uint8_t> has2(n_layers, 0u);
    bool any_dir2 = false;
    double meta_scale2_ratio = 1.0;
    bool has_meta_ratio = false;

    for (const auto& fspec : opts.files) {
        detail::File fp;
        if (!fp.open(fspec.path, "rb")) {
            err = "cvec: cannot open GGUF: " + fspec.path;
            return false;
        }
        auto rd_u32 = [&](uint32_t& v) { return detail::rd(fp.f, &v, 4); };
        auto rd_u64 = [&](uint64_t& v) { return detail::rd(fp.f, &v, 8); };
        auto rd_str = [&](std::string& s) -> bool {
            uint64_t len = 0u;
            if (!rd_u64(len) || len > (64ull << 20)) return false;
            s.resize((size_t) len);
            return len == 0u || detail::rd(fp.f, s.data(), (size_t) len);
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

        char magic[4]{};
        uint32_t ver = 0u;
        uint64_t n_tensors = 0u, n_kv = 0u;
        if (!detail::rd(fp.f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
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
        double rec_s1 = 0.0, rec_s2 = 0.0;
        bool has_rec_s1 = false, has_rec_s2 = false;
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
                if (!arch.empty() && detail::to_lower_ascii(arch) != "controlvector") {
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
            } else if ((key == "controlvector.scale2_ratio" || key == "controlvector.recommended_scale" ||
                        key == "controlvector.recommended_scale2") &&
                       (vt == 6u || vt == 12u)) {
                double dv = 0.0;
                if (vt == 6u) {
                    float fv = 0.0f;
                    if (!detail::rd(fp.f, &fv, 4)) return false;
                    dv = (double) fv;
                } else {
                    if (!detail::rd(fp.f, &dv, 8)) return false;
                }
                if (std::isfinite(dv)) {
                    if (key == "controlvector.scale2_ratio") {
                        meta_scale2_ratio = dv;
                        has_meta_ratio = true;
                    } else if (key == "controlvector.recommended_scale") {
                        rec_s1 = dv;
                        has_rec_s1 = true;
                    } else {
                        rec_s2 = dv;
                        has_rec_s2 = true;
                    }
                }
            } else {
                if (!skip_val(skip_val, vt, 0)) {
                    err = "cvec: unsupported metadata type in " + fspec.path;
                    return false;
                }
            }
        }
        if (!has_meta_ratio && has_rec_s1 && has_rec_s2 && std::fabs(rec_s1) > 1e-12) {
            meta_scale2_ratio = rec_s2 / rec_s1;
            has_meta_ratio = true;
        }

        struct TInfo {
            int layer = -1;
            bool is_dir2 = false;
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
            const bool is_d1 = (name.rfind("direction.", 0) == 0);
            const bool is_d2 = !is_d1 && (name.rfind("direction2.", 0) == 0);
            if (!is_d1 && !is_d2) continue;
            const std::string suf = name.substr(is_d1 ? 10u : 11u);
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
            tinfos.push_back(TInfo{lay, is_d2, gtype, off});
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
                if (!detail::rd(fp.f, buf_f32.data(), (size_t) n_embd * 4u)) {
                    err = "cvec: truncated F32 payload";
                    return false;
                }
            } else {
                if (!detail::rd(fp.f, buf_u16.data(), (size_t) n_embd * 2u)) {
                    err = "cvec: truncated F16/BF16 payload";
                    return false;
                }
                for (uint32_t d = 0; d < n_embd; ++d) {
                    buf_f32[d] = (ti.gtype == 1u) ? detail::fp16_to_f32(buf_u16[d]) : detail::bf16_to_f32(buf_u16[d]);
                }
            }
            for (uint32_t d = 0; d < n_embd; ++d) {
                if (!std::isfinite(buf_f32[d])) {
                    err = "cvec: non-finite element in layer " + std::to_string(ti.layer);
                    return false;
                }
            }
            const size_t base = (size_t) ti.layer * n_embd;
            if (!ti.is_dir2) {
                for (uint32_t d = 0; d < n_embd; ++d) acc1[base + d] += (double) buf_f32[d] * (double) fspec.scale;
                has1[(size_t) ti.layer] = 1u;
            } else {
                for (uint32_t d = 0; d < n_embd; ++d) acc2[base + d] += (double) buf_f32[d] * (double) fspec.scale;
                has2[(size_t) ti.layer] = 1u;
                any_dir2 = true;
            }
        }
    }

    // Apply dir mode (per-layer | shared | single:L) over active range [lo..hi]
    const std::string dm = detail::to_lower_ascii(opts.dir.empty() ? "per-layer" : opts.dir);
    auto build_axis = [&](const std::vector<double>& acc, const std::vector<uint8_t>& has,
                          std::vector<float>& out_dir, std::vector<float>& out_s,
                          float scale_mul, int& min_act, int& max_act) -> bool {
        out_dir.assign((size_t) n_layers * n_embd, 0.0f);
        out_s.assign(n_layers, 0.0f);
        min_act = (int) n_layers;
        max_act = -1;

        std::vector<double> shared_v;
        if (dm == "shared") {
            shared_v.assign(n_embd, 0.0);
            int cnt = 0;
            for (int l = lo; l <= hi; ++l) {
                if (!has[(size_t) l]) continue;
                const size_t base = (size_t) l * n_embd;
                for (uint32_t d = 0; d < n_embd; ++d) shared_v[d] += acc[base + d];
                ++cnt;
            }
            if (cnt == 0) return false;
            const double inv = 1.0 / (double) cnt;
            for (uint32_t d = 0; d < n_embd; ++d) shared_v[d] *= inv;
        } else if (dm.rfind("single:", 0) == 0) {
            const int src_l = std::atoi(dm.c_str() + 7);
            if (src_l < 0 || (uint32_t) src_l >= n_layers || !has[(size_t) src_l]) return false;
            shared_v.assign(acc.begin() + (ptrdiff_t) ((size_t) src_l * n_embd),
                            acc.begin() + (ptrdiff_t) ((size_t) (src_l + 1) * n_embd));
        }

        for (int l = lo; l <= hi; ++l) {
            const double* src = nullptr;
            if (!shared_v.empty()) {
                src = shared_v.data();
            } else if (has[(size_t) l]) {
                src = acc.data() + (size_t) l * n_embd;
            } else {
                continue;
            }
            double norm2 = 0.0;
            for (uint32_t d = 0; d < n_embd; ++d) norm2 += src[d] * src[d];
            const double norm = std::sqrt(norm2);
            if (!(norm > 1e-12) || !std::isfinite(norm)) continue;

            float* dst = out_dir.data() + (size_t) l * n_embd;
            if (opts.mode == 0) {
                // project mode: unit vector + scalar gain (norm * scale_mul) matching mainline cvec contract
                const double inv_n = 1.0 / norm;
                for (uint32_t d = 0; d < n_embd; ++d) dst[d] = (float) (src[d] * inv_n);
                out_s[(size_t) l] = (float) (norm * (double) scale_mul);
            } else {
                // add mode: keep vector magnitude scaled by scale_mul, s[l] = 1.0f
                for (uint32_t d = 0; d < n_embd; ++d) dst[d] = (float) (src[d] * (double) scale_mul);
                out_s[(size_t) l] = 1.0f;
            }
            min_act = std::min(min_act, l);
            max_act = std::max(max_act, l);
        }
        return max_act >= min_act;
    };

    int min1 = 0, max1 = -1;
    if (!build_axis(acc1, has1, out.dir1, out.s1, 1.0f, min1, max1)) {
        err = "cvec: no non-zero direction.<layer> tensors found in active layer range " +
              std::to_string(lo) + ".." + std::to_string(hi);
        return false;
    }

    out.loaded = true;
    out.mode = (opts.mode == 1) ? 1 : 0;
    out.first_layer = min1;
    out.last_layer = max1;
    out.n_layers = n_layers;
    out.n_embd = n_embd;
    out.dir_mode = dm;
    out.rank = 1;
    out.scale2_ratio = (float) meta_scale2_ratio;

    if (any_dir2) {
        // Load-time FP64 Gram-Schmidt re-orthogonalization against dir1 (matches mainline Rank-2 contract).
        if (out.mode == 0) {
            for (int l = lo; l <= hi; ++l) {
                if (!has2[(size_t) l] || out.s1[(size_t) l] == 0.0f) continue;
                double* v2 = acc2.data() + (size_t) l * n_embd;
                const float* u1 = out.dir1.data() + (size_t) l * n_embd;
                double dot = 0.0;
                for (uint32_t d = 0; d < n_embd; ++d) dot += v2[d] * (double) u1[d];
                for (uint32_t d = 0; d < n_embd; ++d) v2[d] -= dot * (double) u1[d];
            }
        }
        const float eff_s2_mul = opts.scale2_set
                                     ? opts.scale2
                                     : (out.mode == 0 ? (float) meta_scale2_ratio : 0.0f);
        int min2 = 0, max2 = -1;
        if (eff_s2_mul != 0.0f && build_axis(acc2, has2, out.dir2, out.s2, eff_s2_mul, min2, max2)) {
            out.rank = 2;
            out.first_layer = std::min(out.first_layer, min2);
            out.last_layer = std::max(out.last_layer, max2);
        }
    }
    return true;
}

/// Pure CPU reference for DeepSeek-V4.1 mHC 4-stream Control Vector steering:
///   - Computes 4-stream mean h_bar = (1/HC) * sum_{s=0..HC-1} H[t, s, :]
///   - Computes dot products against h_bar in project mode (never per-stream)
///   - Uniformly broadcasts the same delta vector delta_v to all HC streams (prevents 4x scale / stream imbalance)
inline void apply_mhc4_cvec_cpu(float* H_tc_hc_d, uint32_t tc, uint32_t hc, uint32_t D, int mode,
                                const float* v1, float sv1, float req_s1,
                                const float* v2, float sv2, float req_s2) {
    const bool steer1 = (v1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
    const bool steer2 = (v2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
    if (!steer1 && !steer2) return;

    const float inv_hc = 1.0f / (float) hc;
    for (uint32_t t = 0; t < tc; ++t) {
        float* H_t = H_tc_hc_d + (size_t) t * hc * D;
        float dot1 = 0.0f;
        float dot2 = 0.0f;
        if (mode == 0) {
            for (uint32_t d = 0; d < D; ++d) {
                float hbar = 0.0f;
                for (uint32_t s = 0; s < hc; ++s) hbar += H_t[(size_t) s * D + d];
                hbar *= inv_hc;
                if (steer1) dot1 += hbar * v1[d];
                if (steer2) dot2 += hbar * v2[d];
            }
        }
        const float c1 = steer1 ? (mode == 0 ? (-dot1 * sv1 * req_s1) : (sv1 * req_s1)) : 0.0f;
        const float c2 = steer2 ? (mode == 0 ? (-dot2 * sv2 * req_s2) : (sv2 * req_s2)) : 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            float delta = 0.0f;
            if (steer1) delta += c1 * v1[d];
            if (steer2) delta += c2 * v2[d];
            for (uint32_t s = 0; s < hc; ++s) {
                H_t[(size_t) s * D + d] += delta;
            }
        }
    }
}

/// ControlVector state key matcher used by Ds4Engine::TurnCheckpoint so that
/// switching ControlVector ON/OFF or changing scale1/scale2 within the same
/// conversation never reuses SWA-128 / CSA2 KV snapshots computed under a
/// different steering state (parity with mainline conversation_cache_b70.hpp).
inline bool turn_checkpoint_cvec_matches(bool cp_on, float cp_scale1, float cp_scale2,
                                         bool req_on, float req_scale1, float req_scale2) noexcept {
    if (cp_on != req_on) return false;
    if (!req_on) return true;
    constexpr float kScaleEps = 1e-6f;
    return std::isfinite(cp_scale1) && std::isfinite(req_scale1) &&
           std::isfinite(cp_scale2) && std::isfinite(req_scale2) &&
           (std::fabs(cp_scale1 - req_scale1) <= kScaleEps) &&
           (std::fabs(cp_scale2 - req_scale2) <= kScaleEps);
}

/// Pure-CPU TurnCheckpoint slot selector shared directly by Ds4Engine::find_best_turn_checkpoint()
/// and unit tests (archi_ds4_cvec_test).
template <typename CpT>
inline int select_best_turn_checkpoint_slot(const CpT* slots,
                                            size_t n_slots,
                                            const std::vector<int32_t>& prompt_tokens,
                                            const std::vector<uint8_t>& prompt_dead,
                                            bool has_vl,
                                            uint32_t vl_count,
                                            uint64_t vl_hash,
                                            bool req_cvec_on,
                                            float req_cvec_scale1,
                                            float req_cvec_scale2) noexcept {
    int best_slot = -1;
    int32_t best_pos = 0;
    const size_t T = prompt_tokens.size();
    for (size_t i = 0; i < n_slots; ++i) {
        const auto& cp = slots[i];
        if (!cp.valid || cp.pos <= 0 || (size_t) cp.pos >= T) continue;
        if (cp.has_vl != has_vl || cp.vl_token_count != vl_count || cp.vl_hash != vl_hash) continue;
        if (!turn_checkpoint_cvec_matches(cp.cvec_on, cp.cvec_scale1, cp.cvec_scale2,
                                          req_cvec_on, req_cvec_scale1, req_cvec_scale2)) {
            continue;
        }
        if (cp.tokens.size() != (size_t) cp.pos || cp.dead.size() != (size_t) cp.pos) continue;
        if (std::memcmp(cp.tokens.data(), prompt_tokens.data(), (size_t) cp.pos * sizeof(int32_t)) != 0) continue;
        bool dead_ok = true;
        if (has_vl) {
            if (prompt_dead.size() < (size_t) cp.pos ||
                std::memcmp(cp.dead.data(), prompt_dead.data(), (size_t) cp.pos) != 0) {
                dead_ok = false;
            }
        } else {
            for (int32_t p = 0; p < cp.pos; ++p) {
                if (cp.dead[(size_t) p] != 0u) { dead_ok = false; break; }
            }
        }
        if (!dead_ok) continue;
        if (cp.pos > best_pos) {
            best_pos = cp.pos;
            best_slot = (int) i;
        }
    }
    return best_slot;
}

}  // namespace archi_own::ds4_cvec
