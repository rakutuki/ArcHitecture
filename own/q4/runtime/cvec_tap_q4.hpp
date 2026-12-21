// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/q4/runtime/cvec_tap_q4.hpp - self-calibrated control-vector tap: ACVI/ACVT binary contract, a zero-cost
// prefill-layer TapSink, 4-stream averaging and the in-engine batch driver. Header-only C++20, no SYCL/engine headers.
#pragma once

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::cvec_tap_q4 {

static_assert(std::endian::native == std::endian::little, "ACVI/ACVT are little-endian files");

inline constexpr char kAcviMagic[4] = {'A', 'C', 'V', 'I'};
inline constexpr char kAcvtMagic[4] = {'A', 'C', 'V', 'T'};
inline constexpr uint32_t kFormatVersion = 1;
inline constexpr uint32_t kMaxSamples = 4096;
inline constexpr uint32_t kMaxProbeTokens = 256;
inline constexpr uint32_t kMaxPromptTokens = 8192;
inline constexpr uint32_t kFlagStreamAveraged = 1u << 0;
inline constexpr uint32_t kFlagRolloutTap = 1u << 1;
inline constexpr uint32_t kFlagRolloutWindowed = 1u << 2;
inline constexpr uint32_t kFlagHeadReadoutWeighted = 1u << 3;
inline constexpr uint32_t kFlagSteeredTap = 1u << 4;

/// Post-v1.15.1 Stage 5B (NO-GO 8 mandatory guard):
/// Prevents duplicate ControlVector injection on F-loop Core layers (L12..27) during extra passes (pass_idx > 0).
/// Only Pass-0 injects steering in Core layers so T=2/T=3 iterations never suffer 2x/3x over-steering.
inline constexpr bool floop_cvec_pass_allowed(bool loop_on, int pass_idx, int64_t layer,
                                              int core_begin, int core_end) noexcept {
    return !(loop_on && pass_idx > 0 && layer >= core_begin && layer < core_end);
}

// ------------------------------------------------------------------------------------------------ file helpers
namespace detail {

struct File {
    std::FILE* f = nullptr;
    File() = default;
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() { if (f != nullptr) std::fclose(f); }
    bool open(const std::string& path, const char* mode) { f = std::fopen(path.c_str(), mode); return f != nullptr; }
};

inline bool rd(std::FILE* f, void* p, size_t n) { return n == 0 || std::fread(p, 1, n, f) == n; }
inline bool wr(std::FILE* f, const void* p, size_t n) { return n == 0 || std::fwrite(p, 1, n, f) == n; }

// true when the stream is at EOF (no further byte)
inline bool at_eof(std::FILE* f) {
    const int c = std::fgetc(f);
    if (c == EOF) return true;
    std::ungetc(c, f);
    return false;
}

}  // namespace detail

// ------------------------------------------------------------------------------------------------ ACVI
struct AcviSample { std::vector<int32_t> tokens; };
struct AcviFile {
    uint32_t max_probe_tokens = 4;
    std::vector<AcviSample> samples;
};

inline bool read_acvi(const std::string& path, AcviFile& out, std::string& err) {
    out = AcviFile{};
    detail::File fp;
    if (!fp.open(path, "rb")) { err = "cannot open ACVI file: " + path; return false; }
    char magic[4];
    uint32_t hdr[3];
    if (!detail::rd(fp.f, magic, 4) || !detail::rd(fp.f, hdr, sizeof hdr)) { err = "ACVI: truncated header"; return false; }
    if (std::memcmp(magic, kAcviMagic, 4) != 0) { err = "ACVI: bad magic"; return false; }
    if (hdr[0] != kFormatVersion) { err = "ACVI: unsupported version " + std::to_string(hdr[0]); return false; }
    const uint32_t n_samples = hdr[1];
    if (n_samples < 1 || n_samples > kMaxSamples) { err = "ACVI: n_samples out of range 1.." + std::to_string(kMaxSamples); return false; }
    if (hdr[2] > kMaxProbeTokens) { err = "ACVI: max_probe_tokens out of range 0.." + std::to_string(kMaxProbeTokens); return false; }
    out.max_probe_tokens = hdr[2];
    out.samples.resize(n_samples);
    for (uint32_t i = 0; i < n_samples; ++i) {
        uint32_t n = 0;
        if (!detail::rd(fp.f, &n, 4)) { err = "ACVI: truncated record " + std::to_string(i); return false; }
        if (n < 1 || n > kMaxPromptTokens) { err = "ACVI: n_tokens out of range 1.." + std::to_string(kMaxPromptTokens) + " in record " + std::to_string(i); return false; }
        out.samples[i].tokens.resize(n);
        if (!detail::rd(fp.f, out.samples[i].tokens.data(), (size_t) n * 4)) { err = "ACVI: truncated tokens in record " + std::to_string(i); return false; }
    }
    if (!detail::at_eof(fp.f)) { err = "ACVI: trailing bytes after the last record"; return false; }
    return true;
}

inline bool write_acvi(const std::string& path, const AcviFile& in, std::string& err) {
    if (in.samples.empty() || in.samples.size() > kMaxSamples) { err = "ACVI: n_samples out of range"; return false; }
    if (in.max_probe_tokens > kMaxProbeTokens) { err = "ACVI: max_probe_tokens out of range"; return false; }
    for (const AcviSample& s : in.samples)
        if (s.tokens.empty() || s.tokens.size() > kMaxPromptTokens) { err = "ACVI: sample length out of range"; return false; }
    detail::File fp;
    if (!fp.open(path, "wb")) { err = "cannot create ACVI file: " + path; return false; }
    const uint32_t hdr[3] = {kFormatVersion, (uint32_t) in.samples.size(), in.max_probe_tokens};
    bool ok = detail::wr(fp.f, kAcviMagic, 4) && detail::wr(fp.f, hdr, sizeof hdr);
    for (const AcviSample& s : in.samples) {
        const uint32_t n = (uint32_t) s.tokens.size();
        ok = ok && detail::wr(fp.f, &n, 4) && detail::wr(fp.f, s.tokens.data(), (size_t) n * 4);
    }
    if (!ok || std::fflush(fp.f) != 0 || std::ferror(fp.f)) { err = "ACVI: write failed: " + path; return false; }
    return true;
}

// ------------------------------------------------------------------------------------------------ ACVT
struct AcvtHeader {
    char magic[4] = {'A', 'C', 'V', 'T'};
    uint32_t version = kFormatVersion;
    uint32_t n_samples = 0;
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_probe_tokens = 0;
    uint32_t flags = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(AcvtHeader) == 32, "ACVT header is 32 bytes");

struct AcvtSample {
    std::vector<int32_t> probe_ids;
    std::vector<float> residuals;   // n_layers * n_embd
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
    ~AcvtWriter() { if (f_ != nullptr) { std::fflush(f_); std::fclose(f_); f_ = nullptr; } }

    bool open(const std::string& path, uint32_t n_samples, uint32_t n_layers, uint32_t n_embd, uint32_t n_probe_tokens,
              uint32_t flags, std::string& err) {
        if (f_ != nullptr) { err = "ACVT: writer already open"; return false; }
        if (n_samples < 1 || n_samples > kMaxSamples || n_layers == 0 || n_embd == 0 || n_probe_tokens > kMaxProbeTokens) {
            err = "ACVT: header fields out of range";
            return false;
        }
        f_ = std::fopen(path.c_str(), "wb");
        if (f_ == nullptr) { err = "cannot create ACVT file: " + path; return false; }
        AcvtHeader h;
        h.n_samples = n_samples; h.n_layers = n_layers; h.n_embd = n_embd; h.n_probe_tokens = n_probe_tokens; h.flags = flags;
        if (!detail::wr(f_, &h, sizeof h)) { err = "ACVT: header write failed"; std::fclose(f_); f_ = nullptr; return false; }
        n_samples_ = n_samples; n_probe_ = n_probe_tokens;
        n_floats_ = (size_t) n_layers * (size_t) n_embd;
        written_ = 0;
        return true;
    }

    bool write_sample(const int32_t* probe_ids, size_t n_probe, const float* residuals, size_t n_floats, std::string& err) {
        if (f_ == nullptr) { err = "ACVT: writer not open"; return false; }
        if (written_ >= n_samples_) { err = "ACVT: more samples than declared"; return false; }
        if (n_probe != n_probe_ || n_floats != n_floats_ || (n_probe > 0 && probe_ids == nullptr) || residuals == nullptr) {
            err = "ACVT: sample shape does not match the header";
            return false;
        }
        if (!detail::wr(f_, probe_ids, n_probe * 4) || !detail::wr(f_, residuals, n_floats * 4)) {
            err = "ACVT: sample write failed";
            return false;
        }
        ++written_;
        return true;
    }

    bool close(std::string& err) {
        if (f_ == nullptr) return true;
        const bool ok = std::fflush(f_) == 0 && !std::ferror(f_);
        std::fclose(f_);
        f_ = nullptr;
        if (!ok) { err = "ACVT: flush failed"; return false; }
        if (written_ != n_samples_) { err = "ACVT: fewer samples than declared"; return false; }
        return true;
    }

private:
    std::FILE* f_ = nullptr;
    uint32_t n_samples_ = 0, n_probe_ = 0, written_ = 0;
    size_t n_floats_ = 0;
};

inline bool read_acvt(const std::string& path, AcvtFile& out, std::string& err) {
    out = AcvtFile{};
    detail::File fp;
    if (!fp.open(path, "rb")) { err = "cannot open ACVT file: " + path; return false; }
    if (!detail::rd(fp.f, &out.hdr, sizeof out.hdr)) { err = "ACVT: truncated header"; return false; }
    const AcvtHeader& h = out.hdr;
    if (std::memcmp(h.magic, kAcvtMagic, 4) != 0) { err = "ACVT: bad magic"; return false; }
    if (h.version != kFormatVersion) { err = "ACVT: unsupported version"; return false; }
    if (h.n_samples < 1 || h.n_samples > kMaxSamples || h.n_layers == 0 || h.n_embd == 0 || h.n_probe_tokens > kMaxProbeTokens) {
        err = "ACVT: header fields out of range";
        return false;
    }
    out.samples.resize(h.n_samples);
    for (uint32_t i = 0; i < h.n_samples; ++i) {
        AcvtSample& s = out.samples[i];
        s.probe_ids.resize(h.n_probe_tokens);
        s.residuals.resize((size_t) h.n_layers * h.n_embd);
        if (!detail::rd(fp.f, s.probe_ids.data(), s.probe_ids.size() * 4) ||
            !detail::rd(fp.f, s.residuals.data(), s.residuals.size() * 4)) {
            err = "ACVT: truncated sample " + std::to_string(i);
            return false;
        }
    }
    if (!detail::at_eof(fp.f)) { err = "ACVT: trailing bytes after the last sample"; return false; }
    return true;
}

// ------------------------------------------------------------------------------------------------ TapSink & mode
struct TapSink;
inline TapSink* g_active_sink = nullptr;
inline bool g_tap_mode = false;

inline void set_tap_mode(bool on) noexcept { g_tap_mode = on; }
// true throughout a cvec-tap process (including prefill.init / make_mmq_plan and probe steps), forcing the FP16 path.
inline bool tap_mode_active() noexcept { return g_tap_mode || g_active_sink != nullptr; }

struct ScopedTapModeGuard {
    bool prev = false;
    explicit ScopedTapModeGuard(bool on = true) noexcept : prev(g_tap_mode) { g_tap_mode = on; }
    ScopedTapModeGuard(const ScopedTapModeGuard&) = delete;
    ScopedTapModeGuard& operator=(const ScopedTapModeGuard&) = delete;
    ~ScopedTapModeGuard() { g_tap_mode = prev; }
};

// Normalize CLI options for --cvec-tap-in / --cvec-tap-out before GPU / MMQ / loop / MTP initialization.
// Forces single-pass execution (loop off, MTP off, batch 0, no token graph, FP16 prefill via tap_mode_active).
template <class Opts>
inline bool apply_tap_mode_options(Opts& o, bool& have_tokens, std::string& err, bool* disabled_loop_out = nullptr) {
    if (disabled_loop_out != nullptr) *disabled_loop_out = false;
    if (o.cvec_tap_in.empty() || o.cvec_tap_out.empty()) {
        err = "architec generate: --cvec-tap-in and --cvec-tap-out must both be set";
        return false;
    }
    if (o.serve) {
        err = "architec generate: --cvec-tap-in/--cvec-tap-out cannot be combined with --serve";
        return false;
    }
    // Post-v1.15.1 Stage 5B: On-Policy Pass-2 steered tap allows combining --cvec-tap-in/--cvec-tap-out
    // with --control-vector / --control-vector-scaled / --cvec-scale2 (sets kFlagSteeredTap in ACVT header).
    if (!have_tokens) {
        o.tokens = {248045};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    o.batch = 0;
    o.batch_auto = false;
    o.mtp = "off";
    o.no_token_graph = true;
    if constexpr (requires(Opts& x) { x.loop_adapter; x.loop_mode; x.loop_passes; x.loop_prefill; x.loopcd_omega; }) {
        if (!o.loop_adapter.empty() || o.loop_mode != "off" || o.loop_passes != 1 || o.loop_prefill != "off" ||
            o.loopcd_omega != 0.0f) {
            if (!o.loop_adapter.empty() && disabled_loop_out != nullptr) *disabled_loop_out = true;
            o.loop_adapter.clear();
            o.loop_mode = "off";
            o.loop_passes = 1;
            o.loop_prefill = "off";
            o.loopcd_omega = 0.0f;
        }
    }
    if (!o.vram_reserve_given && o.vram_reserve_mib < 1536) {
        o.vram_reserve_mib = 1536;
        o.vram_reserve_given = true;
    }
    set_tap_mode(true);
    return true;
}

struct TapSink {
    int64_t n_layers = 0;
    int64_t hc = 0;
    int64_t n_embd = 0;
    std::vector<float> raw_stage;     // n_layers * hc * n_embd: each layer's last-token hc*n_embd, received by D2H
    std::vector<uint8_t> captured;    // n_layers
    bool armed = false;

    void init(int64_t layers, int64_t streams, int64_t embd) {
        n_layers = layers; hc = streams; n_embd = embd;
        raw_stage.assign((size_t) (layers * streams * embd), 0.0f);
        captured.assign((size_t) layers, 0);
        armed = false;
    }
    void reset_sample() { std::fill(captured.begin(), captured.end(), (uint8_t) 0); }
    float* layer_dst(int64_t layer, size_t elems) {
        if (!armed || layer < 0 || layer >= n_layers || elems != (size_t) (hc * n_embd)) return nullptr;
        captured[(size_t) layer] = 1;
        return &raw_stage[(size_t) (layer * hc * n_embd)];
    }
    bool all_captured() const {
        if (n_layers <= 0 || captured.size() != (size_t) n_layers) return false;
        for (uint8_t c : captured) if (c == 0) return false;
        return true;
    }
};

inline bool tap_active() noexcept { return g_active_sink != nullptr && g_active_sink->armed; }

inline float* tap_layer_dst(int64_t layer, size_t elems) noexcept {
    return tap_active() ? g_active_sink->layer_dst(layer, elems) : nullptr;
}

struct ScopedTapGuard {
    explicit ScopedTapGuard(TapSink* s) noexcept { g_active_sink = s; }
    ScopedTapGuard(const ScopedTapGuard&) = delete;
    ScopedTapGuard& operator=(const ScopedTapGuard&) = delete;
    ~ScopedTapGuard() { g_active_sink = nullptr; }
};

// ------------------------------------------------------------------------------------------------ stream average & weighted readout
inline void average_streams_to_f32(const float* raw_hc_n, int64_t n_layers, int64_t hc, int64_t n_embd, float* out_l_n) {
    for (int64_t l = 0; l < n_layers; ++l)
        for (int64_t d = 0; d < n_embd; ++d) {
            double sum = 0.0;
            for (int64_t c = 0; c < hc; ++c) sum += (double) raw_hc_n[(size_t) ((l * hc + c) * n_embd + d)];
            out_l_n[(size_t) (l * n_embd + d)] = (float) (sum / (double) hc);
        }
}

/// Weighted hc-stream residual readout [n_layers, hc, n_embd] -> [n_layers, n_embd] (L1-normalized in FP64).
/// Falls back to uniform 1/hc averaging when `stream_weights` is null, non-finite, or zero-L1.
inline void readout_weighted_streams_to_f32(const float* raw_hc_n, int64_t n_layers, int64_t hc, int64_t n_embd,
                                            const float* stream_weights, float* out_l_n) {
    if (hc <= 0 || n_layers <= 0 || n_embd <= 0) return;
    std::vector<double> w((size_t) hc, 1.0 / (double) hc);
    if (stream_weights != nullptr) {
        double l1 = 0.0;
        bool ok = true;
        for (int64_t c = 0; c < hc; ++c) {
            const double wc = (double) stream_weights[c];
            if (!std::isfinite(wc)) { ok = false; break; }
            l1 += std::fabs(wc);
        }
        if (ok && l1 > 1e-12 && std::isfinite(l1)) {
            for (int64_t c = 0; c < hc; ++c) w[(size_t) c] = (double) stream_weights[c] / l1;
        }
    }
    for (int64_t l = 0; l < n_layers; ++l) {
        for (int64_t d = 0; d < n_embd; ++d) {
            double acc = 0.0;
            for (int64_t c = 0; c < hc; ++c) {
                acc += w[(size_t) c] * (double) raw_hc_n[(size_t) ((l * hc + c) * n_embd + d)];
            }
            out_l_n[(size_t) (l * n_embd + d)] = (float) acc;
        }
    }
}

inline bool tap_readout_enabled_env() noexcept {
    const char* v = std::getenv("ARCHI_CVEC_TAP_READOUT");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

// ------------------------------------------------------------------------------------------------ batch driver
// Called from the head of run_cli_exec when `!o.cvec_tap_in.empty()`.  Reads the ACVI prompts, prefills each one
// with the layer tap armed, averages the hc streams of every layer's last-token residual, greedy-probes
// `max_probe_tokens` tokens and writes an ACVT file to `o.cvec_tap_out`.  Returns the process exit code.
template <class O, class B>
inline int run_cvec_tap_batch(B& b) {
    auto& o = b.o;
    auto& g = b.g;
    auto& n_vocab = b.n_vocab;
    auto& wt = b.wt;
    auto& ss = b.ss;
    auto& main_cs = b.main_cs;
    auto& d_logits = b.d_logits;
    auto& d_next = b.d_next;
    auto& err = b.err;
    auto& xcache = b.xcache;
    auto& srcp = b.srcp;
    auto& src = b.src;
    auto& pool = b.pool;
    auto& host_res = b.host_res;
    auto& multi_gpu = b.multi_gpu;
    auto& kvg_start = b.kvg_start;
    auto& kvg_ensure = b.kvg_ensure;
    auto& run_head = b.run_head;

    // the driver's own release sequence, run on every exit path
    struct Release {
        B& b;
        ~Release() {
            O::session_graphs_free(b.gr);
            O::doorbell_free(b.db);
            O::gpu_free(b.d_next);
            O::gpu_free(b.d_logits);
            O::gpu_free(b.d_emb);
            O::gpu_free(b.d_parts);
            O::session_release(b.ss);
            O::gpu_free(b.sbuf);
            O::gpu_free(b.arena);
        }
    } release{b};

    const auto fail = [&](const std::string& msg) {
        std::fprintf(stderr, "architec cvec-tap: %s\n", msg.c_str());
        return 1;
    };

    ScopedTapModeGuard mode_guard(true);
    AcviFile acvi;
    std::string ferr;
    if (!read_acvi(o.cvec_tap_in, acvi, ferr)) return fail(ferr);

    int64_t max_len = 0;
    for (const AcviSample& s : acvi.samples) max_len = std::max<int64_t>(max_len, (int64_t) s.tokens.size());
    if (max_len + (int64_t) acvi.max_probe_tokens >= (int64_t) o.max_context)
        return fail("longest sample (" + std::to_string(max_len) + ") + probe tokens (" +
                    std::to_string(acvi.max_probe_tokens) + ") does not fit --max-context " + std::to_string(o.max_context));

    const int64_t chunk = std::max<int64_t>(
        256, std::min<int64_t>(o.prefill_chunk > 0 ? o.prefill_chunk : 256, (max_len + 255) / 256 * 256));

    kvg_start(xcache.slots());
    if (!kvg_ensure(max_len + (int64_t) acvi.max_probe_tokens + 64, [] { O::gpu_device_sync(); }))
        return fail("cannot reserve the K/V cells");

    typename O::PrefillT prefill;
    if (!multi_gpu && !o.no_pool && O::call_cpu_share_default_ok(g, xcache, srcp == &src ? &src : nullptr))
        prefill.set_cpu_pool(&pool);
    if (!prefill.init(wt, g, ss, srcp, o.expert_cache > 0 ? &xcache : nullptr,
                      host_res.empty() ? nullptr : host_res.data(), chunk, main_cs, err, nullptr, 0))
        return fail(err);

    // the final chunk of the current run copies its last token's residual (hc x n_embd) into ss.R
    int64_t cur_target_end = 0;
    const size_t last_floats = (size_t) (g.hc * g.n_embd);
    prefill.on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {
        if (p0 + T == cur_target_end) {
            if (!O::gpu_copy_async(ss.R, R_rows + (size_t) (T - 1) * last_floats, last_floats * sizeof(float), main_cs)) {
                e = "cannot copy the last token's residual";
                return false;
            }
        }
        return true;
    };

    const bool steered_tap = !o.cvec_files.empty();
    bool use_head_readout = false;
    if (tap_readout_enabled_env()) {
        if constexpr (requires { O::core_lm_head_mix(wt, g, ss.block, main_cs, err); ss.block.mixed; }) {
            use_head_readout = (wt.find("output_hc_norm.weight") != nullptr &&
                                wt.find("output_hc_down.weight") != nullptr &&
                                wt.find("output_hc_up.weight") != nullptr);
        }
    }
    const uint32_t acvt_flags = (use_head_readout ? kFlagHeadReadoutWeighted : kFlagStreamAveraged) |
                                (steered_tap ? kFlagSteeredTap : 0u);

    AcvtWriter writer;
    const uint32_t n_samples = (uint32_t) acvi.samples.size();
    if (!writer.open(o.cvec_tap_out, n_samples, (uint32_t) g.n_layers, (uint32_t) g.n_embd, acvi.max_probe_tokens,
                     acvt_flags, ferr))
        return fail(ferr);

    TapSink sink;
    sink.init(g.n_layers, g.hc, g.n_embd);
    ScopedTapGuard guard(&sink);

    auto sp_greedy = b.sp;
    sp_greedy.greedy = true;
    sp_greedy.temperature = 0.0f;
    sp_greedy.top_nsigma = -1.0f;

    std::vector<float> avg((size_t) (g.n_layers * g.n_embd));
    std::vector<int32_t> probe_ids(acvi.max_probe_tokens);
    const auto t_begin = std::chrono::steady_clock::now();

    // head + greedy sample of the row currently in ss.R; `counter` is the Philox position
    const auto sample_next = [&](uint64_t counter, int32_t& next_id) -> bool {
        if (!run_head(main_cs)) { std::fprintf(stderr, "architec cvec-tap: lm_head: %s\n", err.c_str()); return false; }
        sp_greedy.counter = counter;
        O::sample_tokens(d_logits, 1, (int) n_vocab, nullptr, 0, sp_greedy, d_next, main_cs);
        int next = 0;
        if (!O::gpu_copy_async(&next, d_next, sizeof(int), main_cs) || !O::gpu_stream_sync(main_cs)) {
            std::fprintf(stderr, "architec cvec-tap: reading the sampled token failed: %s\n", O::gpu_last_error());
            return false;
        }
        if (next < 0 || next >= n_vocab) {
            std::fprintf(stderr, "architec cvec-tap: the sampler returned %d, outside 0..%lld\n", next, (long long) (n_vocab - 1));
            return false;
        }
        next_id = (int32_t) next;
        return true;
    };

    for (uint32_t si = 0; si < n_samples; ++si) {
        O::session_zero(ss, g, nullptr, main_cs);
        ss.ple_prev[0] = -1;
        ss.ple_prev[1] = -1;
        std::vector<int64_t> toks64(acvi.samples[si].tokens.begin(), acvi.samples[si].tokens.end());

        sink.reset_sample();
        sink.armed = true;
        cur_target_end = (int64_t) toks64.size();
        const bool pf_ok = prefill.run(toks64.data(), cur_target_end, 0, err);
        sink.armed = false;
        if (!pf_ok) return fail("prefill of sample " + std::to_string(si) + ": " + err);
        if (!O::gpu_stream_sync(main_cs)) return fail(std::string("stream sync failed: ") + O::gpu_last_error());
        if (!sink.all_captured()) return fail("not every layer was tapped in sample " + std::to_string(si));

        if (acvi.max_probe_tokens > 0) {
            if (!sample_next((uint64_t) (cur_target_end - 1), probe_ids[0])) return 1;
            ss.ple_prev[0] = cur_target_end >= 2 ? (int32_t) toks64[(size_t) (cur_target_end - 2)] : -1;
            ss.ple_prev[1] = cur_target_end >= 1 ? (int32_t) toks64[(size_t) (cur_target_end - 1)] : -1;
            for (uint32_t p = 1; p < acvi.max_probe_tokens; ++p) {
                int64_t prev_tok = (int64_t) probe_ids[p - 1];
                const int64_t pos = (int64_t) toks64.size() + (int64_t) (p - 1);
                cur_target_end = pos + 1;
                if (!prefill.run(&prev_tok, 1, pos, err)) return fail("probe step: " + err);   // sink disarmed: no tap
                ss.ple_prev[0] = ss.ple_prev[1];
                ss.ple_prev[1] = (int32_t) prev_tok;
                if (!sample_next((uint64_t) pos, probe_ids[p])) return 1;
            }
        }

        if (use_head_readout) {
            if constexpr (requires { O::core_lm_head_mix(wt, g, ss.block, main_cs, err); ss.block.mixed; }) {
                const size_t layer_bytes = (size_t) (g.hc * g.n_embd) * sizeof(float);
                const size_t out_bytes = (size_t) g.n_embd * sizeof(float);
                for (int64_t l = 0; l < g.n_layers; ++l) {
                    const float* src_l = sink.raw_stage.data() + (size_t) (l * g.hc * g.n_embd);
                    if (!O::gpu_copy_async(ss.R, src_l, layer_bytes, main_cs)) return fail("head readout H2D failed");
                    if (!O::core_lm_head_mix(wt, g, ss.block, main_cs, err)) return fail("head readout mix failed: " + err);
                    if (!O::gpu_copy_async(avg.data() + (size_t) (l * g.n_embd), ss.block.mixed, out_bytes, main_cs))
                        return fail("head readout D2H failed");
                }
                if (!O::gpu_stream_sync(main_cs)) return fail(std::string("head readout sync failed: ") + O::gpu_last_error());
            } else {
                average_streams_to_f32(sink.raw_stage.data(), g.n_layers, g.hc, g.n_embd, avg.data());
            }
        } else {
            average_streams_to_f32(sink.raw_stage.data(), g.n_layers, g.hc, g.n_embd, avg.data());
        }

        if (!writer.write_sample(probe_ids.data(), probe_ids.size(), avg.data(), avg.size(), ferr)) return fail(ferr);
        const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_begin).count();
        std::fprintf(stderr, "[calib %u/%u] tokens=%zu elapsed=%.1fs\n", si + 1, n_samples, toks64.size(), elapsed_s);
        std::fflush(stderr);
    }

    if (!writer.close(ferr)) return fail(ferr);
    return 0;
}

}  // namespace archi_own::cvec_tap_q4
