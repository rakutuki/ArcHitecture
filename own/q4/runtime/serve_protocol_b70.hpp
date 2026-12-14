// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// own/q4/runtime/serve_protocol_b70.hpp (Q4 overlay: + BIAS_CTX, bias_ctx_pen, INFO bias_ctx) - ArcHitecture M7-1 (B5): the `--serve` line protocol's request parsing and the
// server's fixed-format reply lines.  Header only, C++20, no engine types.
//
//   request  GEN <max_new> [key=value ...] <id,id,...>
//            GENI <max_new> [key=value ...] <embeddings file> <id,id,...>
//   replies  READY <ctx> stop | RESUME <n> | PP <done> <total> <ms> <tok/s> | DONE <fields...>
//
// The behaviour is that of generate.cpp's original inline parser, bit for bit: numbers are read with strtol / strtof /
// strtoull (a malformed value is its leading numeric prefix or 0, never an error), unknown keys are skipped, and the
// first token without '=' ends the keys.
//
// M7-3 (Track C): the whole command vocabulary (QUIT, STOP, BSTOP, BYIELD, VRAM, SAVE, RESTORE, BGEN, BGENI, GEN, GENI) is
// classified by parse_serve_command, and every reply line the serve loop writes (INFO, VRAM, SWAIT, SESSION, SAVED,
// RESTORED, SERR, FATAL, T, LP, REUSED, ERR, BADM, BT, BDONE, YIELDED) has a format_* function here.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace archi_own::serve_proto {

// ---- token ids --------------------------------------------------------------------------------------------------------

/// "1,2,3" / "1 2 3" / "1, 2\t3": ids separated by commas and/or whitespace.  Each must be an integer in
/// [0, 2147483647] (std::from_chars: no '+', no trailing characters, no overflow).  Empty input is an error.  On
/// failure `out` is left empty.  No temporary string, no stream: one pass over `csv`.
template <class Int>
inline bool parse_token_ids(std::string_view csv, std::vector<Int>& out, std::string& err) {
    out.clear();
    const char* p = csv.data();
    const char* const end = p + csv.size();
    auto delim = [](char c) { return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; };
    while (p < end) {
        while (p < end && delim(*p)) ++p;
        const char* tok = p;
        while (p < end && !delim(*p)) ++p;
        if (p == tok) break;
        int32_t id = 0;
        const auto parsed = std::from_chars(tok, p, id);
        if (parsed.ec != std::errc{} || parsed.ptr != p || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(static_cast<Int>(id));
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}

// ---- sampling and per-request keys -----------------------------------------------------------------------------------

/// Every key a GEN / GENI line may carry, with the value an absent key leaves: greedy, no penalties, the sampler's own
/// top_k, a loaded control vector on, a checkpoint kept.  `pcie_frac`, `spec_min_p` and `minp_rule` start from the
/// engine's start-up options, so the caller seeds them before parsing.
struct SamplingSpec {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 20;                       // the sampled path REQUIRES top_k in 1..64
    float min_p = 0.0f;
    float top_nsigma = -1.0f;             // Top-n-sigma (<= 0: off); the caller seeds it from the start-up option
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int penalty_last_n = 0;
    unsigned long long seed = 0;          // 0: the caller picks one
    int ckpt = 1;                         // ckpt=0: a one-shot call, no checkpoint kept
    int cvec = 1;                         // cvec=0|1
    int64_t pin = 0;                      // pin=N: the first N prompt tokens are a shared, pinned prefix
    int logprobs = -1;                    // 0..20; -1 (absent): no LP lines
    double pcie_frac = 0.0;               // clamped to [0, 1]
    bool pcie_set = false;                // the request set pcie_frac
    double spec_min_p = 0.0;              // clamped to [0, 1]
    bool minp_rule = false;               // a request's spec_min_p switches the window rule on
    int aux_cpus = -1;                    // 0|1; -1 = the start-up value
    std::string logit_bias;               // the raw text, parsed by the engine (it needs the vocabulary size)
    bool logit_bias_present = false;
    std::string bias_groups;              // Phase 26 (R3): "ja_zh[:pen],ja_ko,..."
    std::string bias_ctx_pen;             // Wave 3b-2: context penalty "default" | <float> | "off" (empty: off)
    std::string bias_allow;               // Phase 26 (R3): conversation whitelist id ranges
    std::string bias_phase;               // Phase 26 (R3): "always" | "after_think" | "think_lite"
    int bias_code_exempt = 1;             // Phase 26 (R3): 0|1 exempt ``` code blocks
    int bias_relax_run = 3;               // Phase 26 (R3): consecutive hit auto-relax (0 = off)
    float cvec_scale = 1.0f;              // Phase 27 (R2): reserved continuous control-vector scale
    bool cvec_scale_set = false;
    float cvec_scale2 = 1.0f;             // optional multiplier for the Rank-2 second axis (linked to cvec_scale when absent)
    bool cvec_scale2_set = false;
    std::vector<uint64_t> img_keys;       // GENI: each picture's key, in prompt order (hex); empty on any bad entry
};

namespace detail {
inline long to_long(const std::string& v) { return std::strtol(v.c_str(), nullptr, 10); }
inline long long to_ll(const std::string& v) { return std::strtoll(v.c_str(), nullptr, 10); }
inline float to_float(const std::string& v) { return std::strtof(v.c_str(), nullptr); }

// "hex,hex,...": any malformed entry empties the list.
inline void parse_img_keys(const std::string& v, std::vector<uint64_t>& out) {
    out.clear();
    const char* q = v.c_str();
    while (*q != '\0') {
        char* qe = nullptr;
        const unsigned long long x = std::strtoull(q, &qe, 16);
        if (qe == q) { out.clear(); break; }
        out.push_back((uint64_t) x);
        q = *qe == ',' ? qe + 1 : qe;
        if (*qe != ',' && *qe != '\0') { out.clear(); break; }
    }
}
}  // namespace detail

/// Applies one `key=value`.  True when `key` is a key of the protocol (its value, however malformed, was read the way
/// strtol / strtof read it).  False for an unknown key, with `err` naming it: the server skips unknown keys, so this
/// is information, not a refusal.
inline bool parse_sampling_kv(std::string_view key, std::string_view val, SamplingSpec& spec, std::string& err) {
    const std::string v(val);
    if (key == "logit_bias") { spec.logit_bias = v; spec.logit_bias_present = true; }
    else if (key == "bias_groups") spec.bias_groups = v;
    else if (key == "bias_ctx_pen") spec.bias_ctx_pen = v;
    else if (key == "bias_allow") spec.bias_allow = v;
    else if (key == "bias_phase") spec.bias_phase = v;
    else if (key == "bias_code_exempt") spec.bias_code_exempt = detail::to_long(v) != 0 ? 1 : 0;
    else if (key == "bias_relax_run") spec.bias_relax_run = std::max(0, (int) detail::to_long(v));
    else if (key == "cvec_scale") { spec.cvec_scale = detail::to_float(v); spec.cvec_scale_set = true; }
    else if (key == "cvec_scale2") { spec.cvec_scale2 = detail::to_float(v); spec.cvec_scale2_set = true; }
    else if (key == "cvec") spec.cvec = (int) detail::to_long(v);
    else if (key == "ckpt") spec.ckpt = detail::to_long(v) != 0;
    else if (key == "pin") spec.pin = std::max<long long>(0, detail::to_ll(v));
    else if (key == "temperature") spec.temperature = detail::to_float(v);
    else if (key == "top_p") spec.top_p = detail::to_float(v);
    else if (key == "top_k") spec.top_k = (int) detail::to_long(v);
    else if (key == "min_p") spec.min_p = detail::to_float(v);
    else if (key == "top_nsigma") spec.top_nsigma = detail::to_float(v);
    else if (key == "penalty_last_n") spec.penalty_last_n = (int) detail::to_long(v);
    else if (key == "logprobs") spec.logprobs = (int) std::clamp(detail::to_long(v), -1L, 20L);
    else if (key == "penalty_repeat") spec.penalty_repeat = detail::to_float(v);
    else if (key == "penalty_freq") spec.penalty_freq = detail::to_float(v);
    else if (key == "penalty_present") spec.penalty_present = detail::to_float(v);
    else if (key == "seed") spec.seed = std::strtoull(v.c_str(), nullptr, 10);
    else if (key == "pcie_frac") { spec.pcie_frac = std::clamp((double) detail::to_float(v), 0.0, 1.0); spec.pcie_set = true; }
    else if (key == "spec_min_p") { spec.spec_min_p = std::clamp((double) detail::to_float(v), 0.0, 1.0); spec.minp_rule = true; }
    else if (key == "aux_cpus") spec.aux_cpus = detail::to_long(v) != 0 ? 1 : 0;
    else if (key == "img_keys") detail::parse_img_keys(v, spec.img_keys);
    else {
        err = "unknown key: " + std::string(key);
        return false;
    }
    return true;
}

/// Reads the keys that follow `<max_new>`.  `p` points at the first byte after max_new; it is moved to the first token
/// without '=' (the ids, or GENI's embeddings file), or to the end of the line.  Unknown keys are skipped.
inline const char* parse_request_keys(const char* p, SamplingSpec& spec) {
    std::string ignored;
    for (;;) {
        while (*p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ' ') ++p;
        if (p == start) break;
        const std::string_view tok(start, (size_t) (p - start));
        const size_t eq = tok.find('=');
        if (eq == std::string_view::npos) return start;
        parse_sampling_kv(tok.substr(0, eq), tok.substr(eq + 1), spec, ignored);
    }
    return p;
}

// ---- reply lines --------------------------------------------------------------------------------------------------------

namespace detail {
template <class... A>
inline std::string fmt(const char* f, A... a) {
    char buf[512];
    const int n = std::snprintf(buf, sizeof buf, f, a...);
    if (n < 0) return {};
    if ((size_t) n < sizeof buf) return std::string(buf, (size_t) n);
    std::string s((size_t) n + 1, '\0');
    std::snprintf(s.data(), s.size(), f, a...);
    s.resize((size_t) n);
    return s;
}
}  // namespace detail

/// "READY <max_context> stop\n": "stop" says this engine honours STOP.
inline std::string format_ready(int64_t max_context) {
    return detail::fmt("READY %lld stop\n", (long long) max_context);
}

/// "RESUME <reused prompt tokens>\n", before the prompt is read.
inline std::string format_resume(int64_t reused) { return detail::fmt("RESUME %lld\n", (long long) reused); }

/// "PP <done> <total> <elapsed ms, %.0f> <tokens/s since `from`, %.1f>\n".
inline std::string format_pp(int64_t done, int64_t total, double elapsed_ms, int64_t from) {
    return detail::fmt("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) total, elapsed_ms,
                       elapsed_ms > 0.0 ? 1000.0 * (double) (done - from) / elapsed_ms : 0.0);
}

/// The fields of a DONE line, in wire order.  The chain group is appended only with --lookup-chain.
struct DoneFields {
    int64_t generated = 0, prompt = 0;
    double prompt_ms = 0, decode_ms = 0;
    const char* finish = "length";
    int64_t draft_accepted = 0, draft_offered = 0, reused = 0, hits = 0, lookups = 0;
    int64_t ram_blobs = 0, file_blobs = 0;
    double file_mb = 0;
    int64_t prompt_read = 0, offloaded = 0;
    bool with_chain = false;
    int64_t chain_accepted = 0, chain_offered = 0, suffix_accepted = 0, suffix_offered = 0, windows = 0;
};

/// "DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused> <hits>
///  <lookups> <RAM blobs> <file blobs> <file MB> <prompt tokens read> <offloaded>[ <chain accepted> <chain offered>
///  <suffix accepted> <suffix offered> <windows>]\n".  New fields are only ever appended, so an older server reads the
/// rest of the line.
inline std::string format_done_line(const DoneFields& d) {
    std::string line = detail::fmt("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld %lld %lld %.1f %lld %lld",
                                   (long long) d.generated, (long long) d.prompt, d.prompt_ms, d.decode_ms, d.finish,
                                   (long long) d.draft_accepted, (long long) d.draft_offered, (long long) d.reused,
                                   (long long) d.hits, (long long) d.lookups, (long long) d.ram_blobs,
                                   (long long) d.file_blobs, d.file_mb, (long long) d.prompt_read,
                                   (long long) d.offloaded);
    if (d.with_chain)
        line += detail::fmt(" %lld %lld %lld %lld %lld", (long long) d.chain_accepted, (long long) d.chain_offered,
                            (long long) d.suffix_accepted, (long long) d.suffix_offered, (long long) d.windows);
    line += '\n';
    return line;
}

// ---- command lines (M7-3, Track C) ---------------------------------------------------------------------------------------
//
// The server's lines to the engine, classified the way generate.cpp's main loop did with its chain of
// `line.rfind("...", 0) == 0` tests (the same order, the same prefixes: "BYIELD" and "VRAM" match as bare prefixes, the
// others carry their space, "QUIT" and "STOP" are whole lines).  Nothing here touches the engine; the numbers are read
// with strtol / strtoll as before (a malformed one is its leading numeric prefix or 0).

/// Drops one trailing '\r' (a CRLF stream or a text-mode descriptor leaves it on every line).
inline void strip_cr(std::string& s) {
    if (!s.empty() && s.back() == '\r') s.pop_back();
}

enum class CommandKind {
    Empty, Unknown, Quit, Stop, BStop, BYield, Vram, Save, Restore,
    BiasDef, BiasMeta, BiasClear, BiasCtx,
    BGen, BGenI, Gen, GenI
};

struct ServeCommand {
    CommandKind kind = CommandKind::Unknown;
    long slot = -1;               ///< BSTOP: (int) strtol; BGEN / BGENI: the slot as read
    long long max_new = 0;        ///< BGEN / BGENI
    size_t rest_pos = 0;          ///< BGEN / BGENI: where the text after max_new starts in the line
    bool syntax_ok = true;        ///< BGEN / BGENI: max_new was read (strtoll consumed something)
    std::string text;             ///< SAVE / RESTORE: the path (to the end of the line)
};

/// True when `line` starts with `prefix`.
inline bool starts_with(std::string_view line, std::string_view prefix) {
    return line.size() >= prefix.size() && line.compare(0, prefix.size(), prefix) == 0;
}

/// Classifies one line (already stripped of '\r' by the reader; a stray one is stripped here too).
inline ServeCommand parse_serve_command(std::string_view raw) {
    ServeCommand c;
    std::string line(raw);
    strip_cr(line);
    if (line.empty()) { c.kind = CommandKind::Empty; return c; }
    if (starts_with(line, "BSTOP ")) {
        c.kind = CommandKind::BStop;
        c.slot = (long) (int) std::strtol(line.c_str() + 6, nullptr, 10);
    } else if (starts_with(line, "BYIELD")) {
        c.kind = CommandKind::BYield;
    } else if (starts_with(line, "BGEN ") || starts_with(line, "BGENI ")) {
        const bool img = starts_with(line, "BGENI ");
        c.kind = img ? CommandKind::BGenI : CommandKind::BGen;
        char* e1 = nullptr;
        c.slot = std::strtol(line.c_str() + (img ? 6 : 5), &e1, 10);
        char* e2 = nullptr;
        c.max_new = std::strtoll(e1, &e2, 10);
        c.syntax_ok = e2 != e1;
        c.rest_pos = (size_t) (e2 - line.c_str());
    } else if (line == "QUIT") {
        c.kind = CommandKind::Quit;
    } else if (line == "STOP") {
        c.kind = CommandKind::Stop;
    } else if (starts_with(line, "VRAM")) {
        c.kind = CommandKind::Vram;
    } else if (starts_with(line, "SAVE ")) {
        c.kind = CommandKind::Save;
        c.text = line.substr(5);
    } else if (starts_with(line, "RESTORE ")) {
        c.kind = CommandKind::Restore;
        c.text = line.substr(8);
    } else if (starts_with(line, "BIAS_DEF ")) {
        c.kind = CommandKind::BiasDef;
        c.text = line.substr(9);
    } else if (starts_with(line, "BIAS_META ")) {
        c.kind = CommandKind::BiasMeta;
        c.text = line.substr(10);
    } else if (starts_with(line, "BIAS_CTX ")) {
        c.kind = CommandKind::BiasCtx;
        c.text = line.substr(9);
    } else if (line == "BIAS_CLEAR") {
        c.kind = CommandKind::BiasClear;
    } else if (starts_with(line, "GENI ")) {
        c.kind = CommandKind::GenI;
    } else if (starts_with(line, "GEN ")) {
        c.kind = CommandKind::Gen;
    }
    return c;
}

/// BGEN / BGENI <slot> <max_new> ...  ->  the GEN 1 / GENI 1 line the request path reads (the first token only; the
/// batch windows continue it).  `rest_pos` is ServeCommand::rest_pos of the parsed line.
inline std::string bgen_to_gen_line(bool img, const std::string& line, size_t rest_pos) {
    return std::string(img ? "GENI 1" : "GEN 1") + line.substr(rest_pos);
}

/// `VRAM [reserve_mib]`: a bare VRAM means `default_reserve` (the engine's --vram-reserve-mib).
inline bool parse_vram_args(const std::string& cmd, long long default_reserve, long long& reserve, std::string& err) {
    char* end = nullptr;
    const bool bare = cmd.find_first_not_of(' ', 4) == std::string::npos;
    reserve = bare ? default_reserve : std::strtoll(cmd.c_str() + 4, &end, 10);
    if (!bare && (end == cmd.c_str() + 4 || reserve < 0)) {
        err = "expected: VRAM [reserve_mib]";
        return false;
    }
    return true;
}

/// What follows "GEN " / "GENI ": `<max_new> [key=value ...] [<embeddings file>] <ids>`.  The keys go into `spec` (which
/// the caller seeded with the start-up defaults); `ids_begin` points into `line` at the first byte of the id list.
struct GenHeader {
    long long max_new = 0;
    const char* ids_begin = nullptr;
    std::string emb_path;         ///< GENI: the first token without '=' after the keys (empty when there is none)
};

inline GenHeader parse_gen_header(const std::string& line, bool geni, SamplingSpec& spec) {
    GenHeader h;
    char* endp = nullptr;
    h.max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &endp, 10);
    const char* p = parse_request_keys(endp, spec);
    if (geni) {
        while (*p == ' ') ++p;
        const char* gap = std::strchr(p, ' ');
        if (gap != nullptr) { h.emb_path.assign(p, (size_t) (gap - p)); p = gap; }
    }
    h.ids_begin = p;
    return h;
}

// ---- more reply lines (M7-3) ---------------------------------------------------------------------------------------------

/// The fields of the INFO line (what the server's Monitor tab shows).  The engine version is the caller's string.
struct InfoFields {
    long long context = 0;
    const char* kv = "";
    long long kv_resident = 0, expert_slots = 0, expert_cache_mib = 0;
    int spec = 0, mtp_max = 0, lookup = 0;
    long long vram_free_mib = 0;
    const char* cvec = "";
    long long arena_mib = 0;
    int pool_workers = 0;
    double pcie_frac = 0.0, spec_min_p = 0.0;
    const char* spec_window = "";
    long long conversation_cache_mib = 0;
    int conversation_cache_slots = 0;
    long long conversation_cache_min_free_mib = 0, conversation_cache_min_tokens = 0, tail_role_token = 0;
    int vram_elastic = 0, batch_slots = 0, batch_groups = 0, slot_cache = 0;
    int rt_ctl = 1, bias_def = 1, bias_ctx = 1, bias_think_lite = 1, cvec_loaded = 0;
    const char* experts_ram = "";
    const char* igc_workaround = "";
    const char* engine = "";
    const char* mtp = "off";   ///< Wave 4a: the MTP draft layer's source: embedded (the body GGUF's blk.40) | external | off
    int batch_mtp = 0;         ///< Wave 3c: 1 when each batch slot also verifies its own drafter's proposals
    int top_nsigma = 1;        ///< Top-n-sigma sampling is supported (a request's top_nsigma=F key)
    const char* loop_mode = "off";   ///< Wave 5b: the effective Adaptive Looped Core mode (off | auto | fixed)
    int loop_passes = 1;             ///< Wave 5b: the effective most passes of the Core (1 while the loop is off)
};

inline std::string format_info(const InfoFields& f) {
    std::string base = detail::fmt("INFO logit_bias=1 context=%lld kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld spec=%d "
                       "mtp_max=%d lookup=%d vram_free_mib=%lld cvec=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                       "spec_min_p=%.2f spec_window=%s conversation_cache_mib=%lld conversation_cache_slots=%d "
                       "conversation_cache_min_free_mib=%lld conversation_cache_min_tokens=%lld tail_role_token=%lld "
                       "vram_elastic=%d batch_slots=%d batch_groups=%d slot_cache=%d rt_ctl=%d bias_def=%d bias_ctx=%d bias_think_lite=%d cvec_loaded=%d "
                       "experts_ram=%s igc_workaround=%s engine=%s mtp=%s batch_mtp=%d top_nsigma=%d\n",
                       f.context, f.kv, f.kv_resident, f.expert_slots, f.expert_cache_mib, f.spec, f.mtp_max, f.lookup,
                       f.vram_free_mib, f.cvec, f.arena_mib, f.pool_workers, f.pcie_frac, f.spec_min_p, f.spec_window,
                       f.conversation_cache_mib, f.conversation_cache_slots, f.conversation_cache_min_free_mib,
                       f.conversation_cache_min_tokens, f.tail_role_token, f.vram_elastic, f.batch_slots, f.batch_groups,
                       f.slot_cache, f.rt_ctl, f.bias_def, f.bias_ctx, f.bias_think_lite, f.cvec_loaded, f.experts_ram, f.igc_workaround, f.engine, f.mtp,
                       f.batch_mtp, f.top_nsigma);
    // Wave 5b: appended only while the loop is on, so the line stays byte-identical to stock when it is off.
    if (f.loop_mode != nullptr && std::strcmp(f.loop_mode, "off") != 0) {
        base.pop_back();   // the '\n'
        base += detail::fmt(" loop_mode=%s loop_passes=%d\n", f.loop_mode, f.loop_passes);
    }
    return base;
}

/// "VRAM reserve_mib=... prompt_chunk=...\n", the answer to a VRAM command.
inline std::string format_vram(long long reserve_mib, long long expert_slots, long long expert_slots_full,
                               long long expert_cache_mib, long long expert_cache_full_mib, long long vram_free_mib,
                               long long prompt_chunk) {
    return detail::fmt("VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld expert_cache_mib=%lld "
                       "expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld\n",
                       reserve_mib, expert_slots, expert_slots_full, expert_cache_mib, expert_cache_full_mib,
                       vram_free_mib, prompt_chunk);
}

/// "SWAIT <phase> <seconds>\n": a step that blocks in one call is allowed this long.
inline std::string format_swait(const char* phase, long long seconds) {
    return detail::fmt("SWAIT %s %lld\n", phase, seconds);
}

/// "SESSION <done> <total>\n": a block of a session file moved.
inline std::string format_session(unsigned long long done, unsigned long long total) {
    return detail::fmt("SESSION %llu %llu\n", done, total);
}

/// "SAVED <tokens> <bytes> <ms>\n".
inline std::string format_saved(unsigned long long tokens, unsigned long long bytes, double ms) {
    return detail::fmt("SAVED %llu %llu %.1f\n", tokens, bytes, ms);
}

/// "RESTORED <tokens> <bytes> <ms>\n".
inline std::string format_restored(unsigned long long tokens, unsigned long long bytes, double ms) {
    return detail::fmt("RESTORED %llu %llu %.1f\n", tokens, bytes, ms);
}

/// "SERR <kind> <published 0|1> <reason on one line>\n": a refused or failed SAVE / RESTORE that leaves the engine in step.
inline std::string format_serr(const char* kind, bool published, const std::string& why) {
    std::string one = why;
    for (char& c : one) if (c == '\n' || c == '\r') c = ' ';
    return "SERR " + std::string(kind) + (published ? " 1 " : " 0 ") + one + "\n";
}

/// "FATAL <reason>\n" (the engine exits after it).
inline std::string format_fatal(const std::string& reason) { return "FATAL " + reason + "\n"; }

/// The FATAL of a restore whose device transfer failed after the state was touched.
inline std::string format_fatal_restore(const std::string& err) {
    return format_fatal("restoring the session file failed after the device state was changed: " + err);
}

/// "T <token id>\n".
inline std::string format_token(int token) { return detail::fmt("T %d\n", token); }

/// "LP nan\n": the window's logits could not be read back.
inline std::string format_logprob_nan() { return "LP nan\n"; }

/// "LP <logprob of the token>[ <id>:<logprob> ...]\n" (the K most likely tokens' ids and log-probabilities follow).
inline std::string format_logprob(double logprob, const int32_t* top_ids, const double* top_lps, int k) {
    std::string s = detail::fmt("LP %.6f", logprob);
    for (int j = 0; j < k; ++j) s += detail::fmt(" %d:%.6f", (int) top_ids[j], top_lps[j]);
    s += '\n';
    return s;
}

/// "REUSED <n>\n": the prompt is read; the first window comes next.
inline std::string format_reused(long long n) { return detail::fmt("REUSED %lld\n", n); }

/// "ERR <message>\n".
inline std::string format_err(std::string_view message) {
    std::string s = "ERR ";
    s.append(message);
    s += '\n';
    return s;
}

/// "BADM <slot> <1 = continues in the batch windows | 0 = done>\n".
inline std::string format_badm(int slot, bool continues) { return detail::fmt("BADM %d %d\n", slot, continues ? 1 : 0); }

/// "BT <slot> <token>\n": a batch slot's token.
inline std::string format_bt(int slot, int token) { return detail::fmt("BT %d %d\n", slot, token); }

/// "BDONE <slot> <produced> <finish> <ms>\n": a batch slot ended (`finish` may be "nonfinite").
inline std::string format_bdone(int slot, long long produced, const char* finish, double ms) {
    return detail::fmt("BDONE %d %lld %s %.1f\n", slot, produced, finish, ms);
}

/// "YIELDED <slot> <tokens>\n": the prompt read gave way (BYIELD) and the slot holds what was read.
inline std::string format_yielded(int slot, long long tokens) { return detail::fmt("YIELDED %d %lld\n", slot, tokens); }

}  // namespace archi_own::serve_proto
