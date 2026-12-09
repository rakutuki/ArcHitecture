// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/resource.h>
#endif

namespace archi_own::cli_runner_b70 {

using Clock = std::chrono::steady_clock;

inline constexpr int64_t kSpecNotStarted = -1;

struct SingleShotConfig {
    // Prompt and model geometry
    std::vector<int64_t> tokens;
    int64_t max_new = 0;
    int64_t max_context = 0;
    int64_t n_vocab = 0;
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int32_t hc = 1;

    // Decode mode and sampling / runtime flags
    bool greedy = true;
    bool native_pack = false;
    bool stream_token = false;
    bool check_logits = false;
    bool native_flash_attn_short = false;

    // Stop conditions
    bool stop_eos = true;
    std::vector<int64_t> eos_ids;

    // Batched prefill configuration
    int64_t prefill_chunk = 0;
    int64_t prefill_until = 0;
    bool prefill_auto = false;
    bool no_prefill_borrow = false;

    // Dump and selection configuration
    bool dump_logits = false;
    int64_t dump_first = 0;
    std::vector<int64_t> dump_positions;
    int64_t logits_stride = 1;
    std::string dump_layers;
    std::string dump_halves;
    size_t half_stride = 0;
    std::string dump_routing;
    std::string dump_mixed;
    std::string dump_residual;
    std::string dump_final_r;
    std::string window_hashes;

    // Speculative decoding configuration
    int spec = 0;
    int mtp_max_t = 0;
    bool use_mtp = false;
    std::string spec_window;
    double spec_min_p = 0.0;
    int suffix_draft = 0;
    int lookup_chain = 0;
    int lookup_chain_min = 0;
    int64_t spec_corrupt = 0;
    std::string spec_oracle;
    std::string spec_follow;

    // Adaptive tier configuration
    int adapt_every = 0;
    bool adapt_every_given = false;
    int adapt_swaps = 0;
    int64_t adapt_decide_at = 64;
    bool adapt_enabled = false;

    // Stats and timing configuration
    bool stats = false;
    bool stage_timing = false;
    int64_t expert_cache = 0;
    int64_t expert_cache_remote[3] = {0, 0, 0};
    bool has_t_start = false;
    Clock::time_point t_start{};
};

struct SingleShotStats {
    // Produced tokens and loop cursors
    std::vector<int64_t> produced;
    int64_t pos_start = 0;
    int64_t last_tok = 0;
    int64_t spec_pos = kSpecNotStarted;
    int64_t phase_tokens = 0;
    bool t_start_set = false;
    Clock::time_point t_start{};

    // Wall-clock and phase timers (ms)
    double prefill_ms = 0.0;
    double prefill_batched_ms = 0.0;
    double total_ms = 0.0;
    double ttft_ms = 0.0;
    double ms_ple = 0.0;
    double ms_embed = 0.0;
    double ms_layers = 0.0;
    double ms_head = 0.0;
    double ms_readback = 0.0;
    double ms_sample = 0.0;
    double ms_adapt = 0.0;

    // Batched prefill counters
    int64_t prefill_tokens = 0;
    int64_t prefill_chunks = 0;
    double prefill_total_ms = 0.0;
    int64_t prefill_experts_streamed = 0;
    int64_t prefill_experts_dma = 0;
    double prefill_ms_experts_host = 0.0;
    int64_t prefill_experts_resident = 0;
    int64_t prefill_experts_cpu = 0;
    double prefill_cpu_share = 0.0;
    double prefill_ms_ple = 0.0;

    // Speculative decode counters
    bool spec_ran = false;
    int64_t windows = 0;
    int64_t drafts_offered = 0;
    int64_t drafts_accepted = 0;
    std::vector<int64_t> window_hist;
    std::vector<int64_t> accepted_hist;
    int64_t sfx_windows = 0;
    int64_t sfx_drafts = 0;
    int64_t sfx_ok = 0;
    int64_t chain_windows = 0;
    int64_t chain_drafts = 0;
    int64_t chain_ok = 0;
    bool follow_enabled = false;
    int64_t follow_differ = 0;
    int64_t follow_emitted = 0;
    int64_t swaps_total = 0;
    int64_t adapt_period = 0;

    // Speculative verifier / tier / IO / pool counters
    std::string verify_profile;
    double ver_ms_wait = 0.0;
    double ver_ms_pool = 0.0;
    double ver_ms_host = 0.0;
    double ver_ms_commit = 0.0;
    int64_t multi_misses_delta = 0;
    int64_t multi_entries_delta = 0;
    int64_t resident_reads_delta = 0;
    int64_t resident_count = 0;
    uint64_t resident_bytes = 0;
    bool gguf_mode = false;
    int64_t file_reads_delta = 0;
    uint64_t file_bytes_delta = 0;
    bool io_stats_on = false;
    uint64_t io_cached_bytes_delta = 0;
    uint64_t io_uncached_bytes_delta = 0;
    int64_t io_zero_copies_delta = 0;
    uint64_t io_pf_read_blobs_delta = 0;
    uint64_t io_pf_used_delta = 0;
    uint64_t io_pf_unused_delta = 0;
    uint64_t io_pf_resident_skips_delta = 0;
    uint64_t io_pf_dropped_delta = 0;
    uint64_t io_pread_bytes_delta = 0;
    uint64_t io_pread_n_delta = 0;
    uint64_t io_crit_us_delta = 0;
    bool io_gate_on = false;
    bool io_gate_open = false;
    double io_gate_ratio = 0.0;
    double io_gate_useful = 0.0;
    int64_t io_gate_closed_windows = 0;
    int64_t io_gate_flips = 0;
    long long major_faults_delta = 0;
    unsigned long long win_commit_mib = 0;
    long long swap_kb = -1;
    double pool_ms_multi_gu = 0.0;
    double pool_ms_multi_q = 0.0;
    double pool_ms_multi_down = 0.0;
    uint64_t pool_multi_bytes = 0;
    double drive_cpu_ms_delta = 0.0;
    double dispatch_ms_plan = 0.0;
    double dispatch_ms_actq = 0.0;
    double dispatch_ms_jobs = 0.0;
    double dispatch_ms_run = 0.0;
    int pcie_num = 0;
    int64_t pcie_experts_delta = 0;
    double mtp_ms_draft = 0.0;
    int64_t mtp_rounds = 0;
    double mtp_ms_prefill = 0.0;
    uint64_t mtp_vram_bytes = 0;

    // Summary / dump / --stats counters
    bool layers_dumped = false;
    bool halves_dumped = false;
    bool routing_dumped = false;
    int64_t drive_calls = 0;
    double drive_cpu_ms = 0.0;
    double pool_wait_park_ms = 0.0;
    double pool_drain_ms = 0.0;
    double pool_repark_ms = 0.0;
    int64_t expert_blobs_read = 0;
    int64_t remote_computed[3] = {0, 0, 0};
    std::string ple_io_report;
    int64_t cache_hits = 0;
    int64_t cache_admitted = 0;
    int64_t cache_refused = 0;
    int64_t hit_ready = 0;
    int64_t hit_late = 0;
    int64_t xcache_resident = 0;
    int64_t xcache_slots = 0;
    bool kvg_on = false;
    int64_t kvg_cells = 0;
    int64_t kvg_grows = 0;
    int64_t kvg_trims = 0;
    int64_t kvg_evicted = 0;
    int64_t kvg_refilled = 0;
    bool tgraph_captured = false;
    int64_t tgraph_calls = 0;
    double tgraph_ms_wait = 0.0;
    double tgraph_ms_pool = 0.0;
    int64_t tgraph_flushes = 0;
    bool mixed_dumped = false;
    double mixed_rms = 0.0;
    double mixed_mean_abs = 0.0;
    bool residual_dumped = false;
    int residual_nonfinite = 0;
    double residual_mean_abs = 0.0;
    double residual_max_abs = 0.0;
};

struct SingleShotOps {
    // Per-token & batched prefill callbacks
    bool (*ensure_kv)(int64_t min_cells, void* ctx) = nullptr;
    int (*prepare_prefill_batched)(int64_t n_batched, void* ctx) = nullptr;
    int (*run_prefill_batched)(int64_t n_batched, SingleShotStats* stats, void* ctx) = nullptr;
    void (*set_ple_prev)(int32_t prev0, int32_t prev1, void* ctx) = nullptr;
    void (*advance_ple_prev)(int32_t tok, void* ctx) = nullptr;
    bool (*ple_issue)(int32_t tok, void* ctx) = nullptr;
    bool (*ple_finish)(void* ctx) = nullptr;
    bool (*put_input)(int64_t tok, int64_t pos, void* ctx) = nullptr;
    bool (*run_layers)(int64_t pos, void* ctx) = nullptr;
    bool (*dump_final_r)(int64_t pos, int64_t tok, void* ctx) = nullptr;
    bool (*dump_layer_row)(int64_t pos, void* ctx) = nullptr;
    bool (*run_head)(int64_t pos, void* ctx) = nullptr;
    bool (*copy_logits)(float* dst, int64_t n_vocab, void* ctx) = nullptr;
    bool (*logit_selected)(int64_t rel_pos, void* ctx) = nullptr;
    bool (*write_logit_row)(int64_t pos, const float* row, int64_t n_vocab, void* ctx) = nullptr;
    bool (*sample_token)(int64_t pos, int* out_next, void* ctx) = nullptr;

    // Speculative decode callbacks
    int (*init_spec)(SingleShotStats* stats, void* ctx) = nullptr;
    bool (*draft_first)(int spec, int32_t tok, int64_t pos, int32_t* drafts, float* dprob, void* ctx) = nullptr;
    int (*policy_mtp_window)(const float* dprob, int s_mtp, void* ctx) = nullptr;
    int (*sfx_propose)(int max_drafts, int32_t* sbuf, int* out_match, void* ctx) = nullptr;
    void (*policy_choose)(int t, int k, int sfx_match, int* out_t, bool* out_lookup, void* ctx) = nullptr;
    bool (*adapt_cuts_windows)(void* ctx) = nullptr;
    bool (*window_fits)(int t, void* ctx) = nullptr;
    int (*chain_propose)(const int32_t* drafts, int n_drafts, int max_chain, const float* dprob, int t, int32_t* cbuf,
                         int* out_cm, void* ctx) = nullptr;
    void (*apply_pending)(int* pending_age, void* ctx) = nullptr;
    bool (*run_verify_window)(int t, const int32_t* window, int64_t pos, int32_t* outv, void* ctx) = nullptr;
    bool (*copy_final_r_all)(float* dst, size_t n_floats, void* ctx) = nullptr;
    void (*policy_observe_mtp)(const float* dprob, int t_mtp, int a, void* ctx) = nullptr;
    void (*add_routing)(int n_commit, void* ctx) = nullptr;
    int64_t (*auto_adapt_period)(int64_t current_period, void* ctx) = nullptr;
    void (*pin_adapt_thread)(void* ctx) = nullptr;
    bool (*adapt_step)(int64_t* adapt_rounds, int64_t* out_swaps, double* out_ms, void* ctx) = nullptr;
    bool (*commit_window)(int n_commit, void* ctx) = nullptr;
    void (*append_token_sources)(int32_t tok, void* ctx) = nullptr;
    bool (*read_window_logits)(int emitted, float* dst, void* ctx) = nullptr;
    bool (*run_draft)(int t, const int32_t* outv, int64_t pos, int a, int32_t* drafts, float* dprob,
                      void* ctx) = nullptr;
    bool (*captured_last)(void* ctx) = nullptr;
    void (*policy_observe)(bool from_sfx, int t, int a, int sfx_match, double round_ms, void* ctx) = nullptr;
    void (*policy_observe_chain)(int t_mtp, int chain_n, int a, int cm, double round_ms, void* ctx) = nullptr;
    bool (*wait_commit)(void* ctx) = nullptr;
    void (*progress_at)(const char* stage, int64_t value, void* ctx) = nullptr;
    void (*check_stall)(int limit_sec, void* ctx) = nullptr;
    void (*collect_spec_stats)(SingleShotStats* stats, void* ctx) = nullptr;

    // Summary & host-memory callbacks
    bool (*sample_host_mem)(uint64_t* out_faults, uint64_t* out_commit_mib, void* ctx) = nullptr;
    void (*stage_timing_report)(int64_t n_layers, void* ctx) = nullptr;
    void (*collect_summary_stats)(SingleShotStats* stats, void* ctx) = nullptr;
    void (*print_extra_stats)(int64_t decoded, void* ctx) = nullptr;

    void* ctx = nullptr;
};

inline bool is_eos_token(const std::vector<int64_t>& eos_ids, int64_t tok) {
    return std::find(eos_ids.begin(), eos_ids.end(), tok) != eos_ids.end();
}

inline bool spec_loop_runs(int64_t spec_pos, int64_t produced_count, int64_t max_new, bool ended) {
    return spec_pos != kSpecNotStarted && !ended && produced_count < max_new;
}

inline bool default_logit_selected(int64_t rel_pos, const std::vector<int64_t>& positions, int64_t stride) {
    if (!positions.empty()) {
        return std::find(positions.begin(), positions.end(), rel_pos) != positions.end();
    }
    if (stride <= 1) return true;
    return rel_pos >= 0 && (rel_pos % stride) == 0;
}

inline bool parse_i64_list(const char* text, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    if (text == nullptr) {
        err = "null token list";
        return false;
    }
    const char* p = text;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p) {
            err = "invalid integer in token list";
            return false;
        }
        out.push_back((int64_t) v);
        p = end;
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
        if (*p == ',') {
            ++p;
        } else if (*p != '\0') {
            if (*p < '0' || *p > '9') {
                if (*p != '-' && *p != '+') {
                    err = "unexpected character in token list";
                    return false;
                }
            }
        }
    }
    return true;
}

inline long long read_major_faults(const SingleShotOps& ops) {
#if defined(_WIN32)
    if (ops.sample_host_mem != nullptr) {
        uint64_t faults = 0, commit_mib = 0;
        if (ops.sample_host_mem(&faults, &commit_mib, ops.ctx)) return (long long) faults;
    }
    return 0;
#else
    (void) ops;
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return (long long) u.ru_majflt;
#endif
}

inline int run_single_shot_per_token(const SingleShotConfig& cfg, SingleShotStats& stats, SingleShotOps ops) {
    const int64_t n_prompt = (int64_t) cfg.tokens.size();
    if (n_prompt <= 0) return 1;

    const Clock::time_point t_start = cfg.has_t_start ? cfg.t_start : Clock::now();
    stats.t_start = t_start;
    stats.t_start_set = true;

    int64_t pos_start = 0;
    int64_t tok = cfg.tokens[0];
    stats.spec_pos = kSpecNotStarted;
    bool kvg_started = false;

    if (cfg.prefill_chunk > 0 && n_prompt > 1 && ops.run_prefill_batched != nullptr) {
        const int64_t n_batched =
            (cfg.prefill_until > 0 && cfg.prefill_until < n_prompt - 1) ? cfg.prefill_until : n_prompt - 1;
        if (ops.prepare_prefill_batched != nullptr) {
            const int prep_rc = ops.prepare_prefill_batched(n_batched, ops.ctx);
            if (prep_rc != 0) return prep_rc;
        }
        kvg_started = true;
        stats.prefill_batched_ms = -1.0;
        const Clock::time_point tp0 = Clock::now();
        const int rc = ops.run_prefill_batched(n_batched, &stats, ops.ctx);
        if (rc != 0) return rc;
        if (stats.prefill_batched_ms < 0.0) {
            stats.prefill_batched_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        }
        stats.prefill_ms += stats.prefill_batched_ms;
        pos_start = n_batched;
        tok = cfg.tokens[(size_t) pos_start];
        if (ops.set_ple_prev != nullptr) {
            const int32_t prev0 = pos_start >= 2 ? (int32_t) cfg.tokens[(size_t) (pos_start - 2)] : -1;
            const int32_t prev1 = pos_start >= 1 ? (int32_t) cfg.tokens[(size_t) (pos_start - 1)] : -1;
            ops.set_ple_prev(prev0, prev1, ops.ctx);
        }
        std::fprintf(stderr,
                     "architec generate: prefill %lld tokens in %lld chunks, %.1f ms (%.1f tok/s); experts "
                     "streamed %lld (%lld by DMA, host %.1f ms), resident %lld, on the CPU %lld (share %.2f); "
                     "PLE %.1f ms\n",
                     (long long) stats.prefill_tokens, (long long) stats.prefill_chunks, stats.prefill_total_ms,
                     stats.prefill_total_ms > 0.0
                         ? 1000.0 * (double) stats.prefill_tokens / stats.prefill_total_ms
                         : 0.0,
                     (long long) stats.prefill_experts_streamed, (long long) stats.prefill_experts_dma,
                     stats.prefill_ms_experts_host, (long long) stats.prefill_experts_resident,
                     (long long) stats.prefill_experts_cpu, stats.prefill_cpu_share, stats.prefill_ms_ple);
    }

    if (!kvg_started && ops.ensure_kv != nullptr) {
        if (!ops.ensure_kv(n_prompt + cfg.max_new + 64, ops.ctx)) return 1;
    }

    std::vector<float> logits;
    const bool needs_logits_buf = cfg.n_vocab > 0 && (!cfg.stream_token || cfg.check_logits || cfg.dump_logits);
    if (needs_logits_buf) logits.resize((size_t) cfg.n_vocab);

    for (int64_t pos = pos_start;; ++pos) {
        if (cfg.native_pack) {
            stats.spec_pos = pos;
            break;
        }
        if (pos >= cfg.max_context) {
            std::fprintf(stderr, "architec generate: ran out of context at position %lld\n", (long long) pos);
            return 2;
        }

        const Clock::time_point t0 = Clock::now();
        Clock::time_point tp = Clock::now();
        if (ops.ple_issue != nullptr && !ops.ple_issue((int32_t) tok, ops.ctx)) return 1;
        {
            const Clock::time_point n = Clock::now();
            stats.ms_ple += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        if (ops.put_input == nullptr || !ops.put_input(tok, pos, ops.ctx)) return 1;
        {
            const Clock::time_point n = Clock::now();
            stats.ms_embed += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        if (ops.ple_finish != nullptr && !ops.ple_finish(ops.ctx)) return 1;
        {
            const Clock::time_point n = Clock::now();
            stats.ms_ple += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        if (pos % 256 == 0 || pos + 1 >= n_prompt - 1) {
            std::fprintf(stderr, "architec generate: position %lld, token %lld%s\n", (long long) pos, (long long) tok,
                         pos < n_prompt ? " (prompt)" : "");
        }

        if (ops.run_layers == nullptr || !ops.run_layers(pos, ops.ctx)) return 1;
        if (ops.dump_final_r != nullptr && !ops.dump_final_r(pos, tok, ops.ctx)) return 1;
        {
            const Clock::time_point n = Clock::now();
            stats.ms_layers += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        if (ops.dump_layer_row != nullptr && !ops.dump_layer_row(pos, ops.ctx)) return 1;
        if (ops.run_head == nullptr || !ops.run_head(pos, ops.ctx)) return 1;
        {
            const Clock::time_point n = Clock::now();
            stats.ms_head += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        const bool emit_logits = cfg.dump_logits &&
            (ops.logit_selected != nullptr
                 ? ops.logit_selected(pos - cfg.dump_first, ops.ctx)
                 : default_logit_selected(pos - cfg.dump_first, cfg.dump_positions, cfg.logits_stride));
        const bool read_logits = !cfg.stream_token || cfg.check_logits || emit_logits;
        if (read_logits) {
            if (logits.size() != (size_t) cfg.n_vocab) logits.resize((size_t) cfg.n_vocab);
            if (ops.copy_logits == nullptr || !ops.copy_logits(logits.data(), cfg.n_vocab, ops.ctx)) {
                return 1;
            }
            int bad = 0;
            for (float v : logits) {
                if (!std::isfinite(v)) ++bad;
            }
            if (bad != 0) {
                std::fprintf(stderr, "architec generate: %d of %lld logits are not finite at position %lld\n", bad,
                             (long long) cfg.n_vocab, (long long) pos);
                return 1;
            }
        }
        if (emit_logits) {
            if (ops.write_logit_row == nullptr ||
                !ops.write_logit_row(pos, logits.data(), cfg.n_vocab, ops.ctx)) {
                return 1;
            }
        }
        {
            const Clock::time_point n = Clock::now();
            stats.ms_readback += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        int next = 0;
        if (ops.sample_token == nullptr || !ops.sample_token(pos, &next, ops.ctx)) return 1;
        if (next < 0 || next >= cfg.n_vocab) {
            std::fprintf(stderr, "architec generate: the sampler returned %d, outside 0..%lld\n", next,
                         (long long) (cfg.n_vocab - 1));
            return 1;
        }
        {
            const Clock::time_point n = Clock::now();
            stats.ms_sample += std::chrono::duration<double, std::milli>(n - tp).count();
            ++stats.phase_tokens;
        }

        const double token_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (pos >= n_prompt - 1) stats.total_ms += token_ms;
        else stats.prefill_ms += token_ms;
        if (pos == n_prompt - 1) {
            stats.ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        }
        if (pos >= n_prompt - 1) stats.produced.push_back(next);
        if ((int64_t) stats.produced.size() >= cfg.max_new) break;
        if (cfg.stop_eos && pos >= n_prompt - 1 && is_eos_token(cfg.eos_ids, (int64_t) next)) break;

        if (ops.advance_ple_prev != nullptr) ops.advance_ple_prev((int32_t) tok, ops.ctx);
        tok = (pos + 1 < n_prompt) ? cfg.tokens[(size_t) (pos + 1)] : next;
        if (cfg.spec > 0 && pos >= n_prompt - 1) {
            stats.spec_pos = pos + 1;
            break;
        }
    }

    stats.pos_start = pos_start;
    stats.last_tok = tok;
    return 0;
}

inline int run_single_shot_spec(const SingleShotConfig& cfg, SingleShotStats& stats, SingleShotOps ops) {
    const bool ended = cfg.stop_eos && !stats.produced.empty() && is_eos_token(cfg.eos_ids, stats.produced.back());
    if (!spec_loop_runs(stats.spec_pos, (int64_t) stats.produced.size(), cfg.max_new, ended)) {
        return 0;
    }

    const Clock::time_point t_start =
        stats.t_start_set ? stats.t_start : (cfg.has_t_start ? cfg.t_start : Clock::now());

    auto read_ids = [](const std::string& path, std::vector<int64_t>& ids) {
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::string e;
        return (bool) in && parse_i64_list(text.c_str(), ids, e);
    };

    std::vector<int64_t> oracle, follow;
    if (!cfg.spec_oracle.empty() && !read_ids(cfg.spec_oracle, oracle)) {
        std::fprintf(stderr, "architec generate: cannot read --spec-oracle %s\n", cfg.spec_oracle.c_str());
        return 2;
    }
    if (!cfg.spec_follow.empty() && !read_ids(cfg.spec_follow, follow)) {
        std::fprintf(stderr, "architec generate: cannot read --spec-follow %s\n", cfg.spec_follow.c_str());
        return 2;
    }

    const int64_t max_new = follow.empty() ? cfg.max_new : std::min<int64_t>(cfg.max_new, (int64_t) follow.size());
    int64_t follow_differ = 0, follow_emitted = 0;

    if (ops.init_spec != nullptr) {
        const int init_rc = ops.init_spec(&stats, ops.ctx);
        if (init_rc != 0) return init_rc;
    }

    int64_t adapt_period = cfg.adapt_enabled ? 4 * (int64_t) cfg.adapt_every : 0;
    bool adapt_auto = adapt_period > 0 && !cfg.adapt_every_given;
    int64_t swaps_total = 0;
    double ms_adapt = 0.0;
    int pending_age = 0;
    int64_t adapt_rounds = 0;

    int64_t p = stats.spec_pos;
    int32_t x = (int32_t) stats.last_tok;
    std::vector<int32_t> drafts((size_t) cfg.spec, 0);
    std::vector<float> dprob((size_t) cfg.spec, 1.0f);
    std::vector<int64_t> window_hist((size_t) cfg.spec + 1, 0);
    bool first_window = cfg.native_pack;
    const int S_mtp = cfg.mtp_max_t > 0 ? std::min(cfg.mtp_max_t, cfg.spec) : cfg.spec;
    const bool use_mtp = cfg.use_mtp;
    const bool minp_rule = cfg.spec_window == "min-p";

    if (use_mtp && !first_window) {
        if (ops.draft_first == nullptr ||
            !ops.draft_first(cfg.spec, x, p - 1, drafts.data(), dprob.data(), ops.ctx)) {
            return 1;
        }
    }

    std::vector<int32_t> window((size_t) cfg.spec), outv((size_t) cfg.spec);
    std::vector<float> window_logits;
    std::vector<uint8_t> fdiff((size_t) cfg.spec, 0);
    std::FILE* hashes = cfg.window_hashes.empty() ? nullptr : std::fopen(cfg.window_hashes.c_str(), "w");
    if (!cfg.window_hashes.empty() && hashes == nullptr) {
        std::fprintf(stderr, "architec generate: cannot write %s\n", cfg.window_hashes.c_str());
        return 1;
    }

    std::vector<float> hash_rows;
    std::vector<int64_t> accepted_hist((size_t) cfg.spec, 0);
    int64_t rounds = 0, drafts_total = 0, drafts_ok = 0, corrupt_counter = 0;
    std::vector<int32_t> sbuf((size_t) cfg.spec, 0);
    int64_t sfx_windows = 0, sfx_drafts = 0, sfx_ok = 0;
    int64_t chain_windows = 0, chain_drafts = 0, chain_ok = 0;
    std::vector<int32_t> cbuf((size_t) cfg.spec, 0);
    const bool sfx_on = cfg.suffix_draft > 0 || cfg.lookup_chain > 0;
    if ((sfx_on || cfg.lookup_chain > 0) && ops.append_token_sources != nullptr) {
        for (int64_t t : cfg.tokens) ops.append_token_sources((int32_t) t, ops.ctx);
        for (int64_t t : stats.produced) ops.append_token_sources((int32_t) t, ops.ctx);
    }

    const long long majflt0 = read_major_faults(ops);

    if (const char* sw = archi::env::get("ARCHI_SPEC_WATCH"); sw != nullptr && std::atoi(sw) > 0) {
        if (ops.check_stall != nullptr) ops.check_stall(std::atoi(sw), ops.ctx);
    }

    while ((int64_t) stats.produced.size() < max_new) {
        const Clock::time_point t0 = Clock::now();
        if (ops.progress_at != nullptr) {
            ops.progress_at("spec loop: choosing the window", (int64_t) stats.produced.size(), ops.ctx);
        }

        int T = S_mtp;
        if (use_mtp && !minp_rule && ops.policy_mtp_window != nullptr) {
            T = ops.policy_mtp_window(dprob.data(), S_mtp, ops.ctx);
        } else if (use_mtp && cfg.spec_min_p > 0.0) {
            T = 1;
            while (T < S_mtp && dprob[(size_t) T - 1] >= (float) cfg.spec_min_p) ++T;
        }
        if (first_window) T = 1;

        bool from_sfx = false;
        int sfx_match = 0;
        if (cfg.suffix_draft > 0 && !first_window && ops.sfx_propose != nullptr) {
            const int k = ops.sfx_propose(cfg.spec - 1, sbuf.data(), &sfx_match, ops.ctx);
            if (k > 0 && (!use_mtp || sbuf[0] == drafts[0]) && ops.policy_choose != nullptr) {
                int pick_t = T;
                bool pick_lookup = false;
                ops.policy_choose(T, k, sfx_match, &pick_t, &pick_lookup, ops.ctx);
                if (pick_lookup) {
                    T = pick_t;
                    from_sfx = true;
                }
            }
        }

        int room = (int) std::min<int64_t>(cfg.spec, cfg.max_context - p);
        if (adapt_period > 0 && ops.adapt_cuts_windows != nullptr && ops.adapt_cuts_windows(ops.ctx)) {
            room = (int) std::min<int64_t>(room, (p / adapt_period + 1) * adapt_period - p);
        }
        T = std::min(T, room);
        while (T > 1 && ops.window_fits != nullptr && !ops.window_fits(T, ops.ctx)) --T;

        int chain_n = 0, cm = 0;
        if (cfg.lookup_chain > 0 && use_mtp && !first_window && !from_sfx && T < room &&
            ops.chain_propose != nullptr) {
            chain_n = ops.chain_propose(drafts.data(), T - 1, std::min(cfg.lookup_chain, room - T), dprob.data(), T,
                                        cbuf.data(), &cm, ops.ctx);
        }

        const int T_mtp = T;
        T += chain_n;
        const bool timed_round = !first_window;
        ++window_hist[(size_t) T];
        if (p + T > cfg.max_context) {
            std::fprintf(stderr, "architec generate: ran out of context at position %lld\n", (long long) p);
            if (hashes != nullptr) std::fclose(hashes);
            return 2;
        }

        window[0] = x;
        for (int i = 1; i < T; ++i) {
            const size_t at = stats.produced.size() - 1 + (size_t) i;
            int32_t d = from_sfx ? sbuf[(size_t) i - 1]
                                 : use_mtp ? drafts[(size_t) i - 1]
                                           : at < oracle.size() ? (int32_t) oracle[at] : 0;
            if (i >= T_mtp) d = cbuf[(size_t) (i - T_mtp)];
            if (cfg.spec_corrupt > 0 && (++corrupt_counter % cfg.spec_corrupt) == 0) {
                d = (d + 1) % (int32_t) cfg.n_vocab;
            }
            window[(size_t) i] = d;
        }

        if (ops.apply_pending != nullptr) ops.apply_pending(&pending_age, ops.ctx);
        if (ops.run_verify_window == nullptr || !ops.run_verify_window(T, window.data(), p, outv.data(), ops.ctx)) {
            if (hashes != nullptr) std::fclose(hashes);
            return 1;
        }

        if (hashes != nullptr) {
            const size_t n_floats = (size_t) T * (size_t) (cfg.hc * cfg.n_embd);
            hash_rows.resize(n_floats);
            if (ops.copy_final_r_all == nullptr || !ops.copy_final_r_all(hash_rows.data(), n_floats, ops.ctx)) {
                std::fclose(hashes);
                return 1;
            }
            uint64_t h = 1469598103934665603ull;
            const auto* bytes = reinterpret_cast<const uint8_t*>(hash_rows.data());
            for (size_t i = 0; i < n_floats * sizeof(float); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
            std::fprintf(hashes, "%lld %lld %d %016llx", (long long) rounds, (long long) p, T,
                         (unsigned long long) h);
            for (int i = 0; i < T; ++i) std::fprintf(hashes, " %d", (int) outv[(size_t) i]);
            std::fprintf(hashes, "\n");
        }

        if (!follow.empty()) {
            const size_t k0 = stats.produced.size();
            for (int i = 0; i < T && k0 + (size_t) i < follow.size(); ++i) {
                fdiff[(size_t) i] = outv[(size_t) i] != (int32_t) follow[k0 + (size_t) i];
                outv[(size_t) i] = (int32_t) follow[k0 + (size_t) i];
            }
        }

        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
        if (!from_sfx && !first_window && ops.policy_observe_mtp != nullptr) {
            ops.policy_observe_mtp(dprob.data(), T_mtp, a, ops.ctx);
        }
        if (first_window) {
            first_window = false;
            stats.ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        }

        std::thread adapt_thr;
        bool adapt_ok = true;
        if (adapt_period > 0 && ops.add_routing != nullptr) ops.add_routing(a + 1, ops.ctx);
        if (adapt_auto && (int64_t) stats.produced.size() >= cfg.adapt_decide_at) {
            adapt_auto = false;
            if (ops.auto_adapt_period != nullptr) adapt_period = ops.auto_adapt_period(adapt_period, ops.ctx);
        }
        if (adapt_period > 0 && (p + a + 1) / adapt_period > p / adapt_period && ops.adapt_step != nullptr) {
            adapt_thr = std::thread([&] {
                if (ops.pin_adapt_thread != nullptr) ops.pin_adapt_thread(ops.ctx);
                int64_t sw = 0;
                double ams = 0.0;
                adapt_ok = ops.adapt_step(&adapt_rounds, &sw, &ams, ops.ctx);
                swaps_total += sw;
                ms_adapt += ams;
            });
        }

        if (ops.progress_at != nullptr) ops.progress_at("spec loop: commit", (int64_t) T, ops.ctx);
        if (ops.commit_window == nullptr || !ops.commit_window(a + 1, ops.ctx)) {
            if (adapt_thr.joinable()) adapt_thr.join();
            if (hashes != nullptr) std::fclose(hashes);
            return 1;
        }

        ++rounds;
        drafts_total += T - 1;
        drafts_ok += a;
        ++accepted_hist[(size_t) a];
        if (from_sfx) {
            ++sfx_windows;
            sfx_drafts += T - 1;
            sfx_ok += a;
        }
        if (chain_n > 0) {
            ++chain_windows;
            chain_drafts += chain_n;
            chain_ok += std::max(0, a - (T_mtp - 1));
        }

        bool eos = false;
        int emitted = 0;
        for (int i = 0; i <= a && (int64_t) stats.produced.size() < max_new && !eos; ++i, ++emitted) {
            stats.produced.push_back(outv[(size_t) i]);
            if ((sfx_on || cfg.lookup_chain > 0) && ops.append_token_sources != nullptr) {
                ops.append_token_sources(outv[(size_t) i], ops.ctx);
            }
            eos = cfg.stop_eos && is_eos_token(cfg.eos_ids, (int64_t) outv[(size_t) i]);
            if (!follow.empty()) {
                follow_differ += fdiff[(size_t) i];
                ++follow_emitted;
            }
        }

        if (cfg.dump_logits && emitted > 0) {
            window_logits.resize((size_t) emitted * (size_t) cfg.n_vocab);
            if (ops.read_window_logits == nullptr ||
                !ops.read_window_logits(emitted, window_logits.data(), ops.ctx)) {
                if (adapt_thr.joinable()) adapt_thr.join();
                if (hashes != nullptr) std::fclose(hashes);
                return 1;
            }
            for (int i = 0; i < emitted; ++i) {
                const bool sel = ops.logit_selected != nullptr
                                     ? ops.logit_selected(p + i - cfg.dump_first, ops.ctx)
                                     : default_logit_selected(p + i - cfg.dump_first, cfg.dump_positions,
                                                              cfg.logits_stride);
                if (!sel) continue;
                const float* row = window_logits.data() + (size_t) i * (size_t) cfg.n_vocab;
                if (ops.write_logit_row == nullptr ||
                    !ops.write_logit_row(p + (int64_t) i, row, cfg.n_vocab, ops.ctx)) {
                    if (adapt_thr.joinable()) adapt_thr.join();
                    if (hashes != nullptr) std::fclose(hashes);
                    return 1;
                }
            }
        }

        if (eos) {
            if (adapt_thr.joinable()) adapt_thr.join();
            stats.total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            break;
        }

        const bool drafted = !use_mtp || (int64_t) stats.produced.size() >= max_new ||
                             (ops.run_draft != nullptr &&
                              ops.run_draft(T, outv.data(), p, a, drafts.data(), dprob.data(), ops.ctx));
        if (adapt_thr.joinable()) adapt_thr.join();
        if (!adapt_ok) {
            if (hashes != nullptr) std::fclose(hashes);
            return 1;
        }
        if (!drafted) {
            if (hashes != nullptr) std::fclose(hashes);
            return 1;
        }

        x = outv[(size_t) a];
        p += a + 1;
        const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        stats.total_ms += round_ms;

        const bool captured_last = ops.captured_last != nullptr && ops.captured_last(ops.ctx);
        const bool timed = timed_round && !captured_last;
        if (timed && chain_n == 0 && ops.policy_observe != nullptr) {
            ops.policy_observe(from_sfx, T, a, sfx_match, round_ms, ops.ctx);
        } else if (timed && ops.policy_observe_chain != nullptr) {
            ops.policy_observe_chain(T_mtp, chain_n, a, cm, round_ms, ops.ctx);
        }
        if (rounds % 64 == 0) {
            std::fprintf(stderr, "architec generate: position %lld, %lld tokens, %lld rounds\n", (long long) p,
                         (long long) stats.produced.size(), (long long) rounds);
        }
    }

    if (ops.wait_commit != nullptr && !ops.wait_commit(ops.ctx)) {
        if (hashes != nullptr) std::fclose(hashes);
        return 1;
    }
    if (hashes != nullptr) std::fclose(hashes);

    stats.spec_ran = true;
    stats.windows = rounds;
    stats.drafts_offered = drafts_total;
    stats.drafts_accepted = drafts_ok;
    stats.window_hist = std::move(window_hist);
    stats.accepted_hist = std::move(accepted_hist);
    stats.sfx_windows = sfx_windows;
    stats.sfx_drafts = sfx_drafts;
    stats.sfx_ok = sfx_ok;
    stats.chain_windows = chain_windows;
    stats.chain_drafts = chain_drafts;
    stats.chain_ok = chain_ok;
    stats.follow_enabled = !follow.empty();
    stats.follow_differ = follow_differ;
    stats.follow_emitted = follow_emitted;
    stats.swaps_total = swaps_total;
    stats.adapt_period = adapt_period;
    stats.ms_adapt = ms_adapt;
    stats.last_tok = x;
    stats.spec_pos = p;

    if (rounds > 0) {
#if defined(_WIN32)
        uint64_t faults1 = 0, commit_mib = 0;
        if (ops.sample_host_mem != nullptr && ops.sample_host_mem(&faults1, &commit_mib, ops.ctx)) {
            stats.major_faults_delta = (long long) faults1 - majflt0;
            stats.win_commit_mib = (unsigned long long) commit_mib;
        }
#else
        stats.major_faults_delta = read_major_faults(ops) - majflt0;
        long long swap_kb = -1;
        std::ifstream st("/proc/self/status");
        for (std::string l; std::getline(st, l);) {
            if (l.rfind("VmSwap:", 0) == 0) swap_kb = std::strtoll(l.c_str() + 7, nullptr, 10);
        }
        stats.swap_kb = swap_kb;
#endif
    }

    if (ops.collect_spec_stats != nullptr) ops.collect_spec_stats(&stats, ops.ctx);
    return 0;
}

inline void print_single_shot_summary(const SingleShotConfig& cfg, SingleShotStats& stats, SingleShotOps ops) {
    if (ops.collect_summary_stats != nullptr) ops.collect_summary_stats(&stats, ops.ctx);

    if (stats.spec_ran) {
        const int64_t rounds = stats.windows;
        if (!stats.verify_profile.empty()) {
            std::printf("%-24s%s\n", "verify profile", stats.verify_profile.c_str());
        }
        std::printf("%-24s %lld rounds of %d, drafts accepted %lld of %lld (%.3f), %.2f tokens per round\n",
                    "speculation", (long long) rounds, cfg.spec, (long long) stats.drafts_accepted,
                    (long long) stats.drafts_offered,
                    stats.drafts_offered > 0 ? (double) stats.drafts_accepted / (double) stats.drafts_offered : 0.0,
                    rounds > 0 ? (double) (stats.drafts_accepted + rounds) / (double) rounds : 0.0);
        if (stats.follow_enabled) {
            std::printf("%-24s %lld of %lld emitted tokens differ from the argmax\n", "follow",
                        (long long) stats.follow_differ, (long long) stats.follow_emitted);
        }
        if (cfg.use_mtp) {
            std::printf("%-24s", "window sizes");
            for (size_t i = 1; i < stats.window_hist.size(); ++i) {
                std::printf(" T%zu:%lld", i, (long long) stats.window_hist[i]);
            }
            if (cfg.spec_window == "min-p") {
                std::printf("  (min draft probability %.2f)\n", cfg.spec_min_p);
            } else {
                std::printf("  (expected tokens per ms at the measured window costs)\n");
            }
        }
        if (cfg.suffix_draft > 0) {
            std::printf("%-24s %lld windows, drafts accepted %lld of %lld\n", "suffix drafts",
                        (long long) stats.sfx_windows, (long long) stats.sfx_ok, (long long) stats.sfx_drafts);
        }
        if (cfg.lookup_chain > 0) {
            std::printf("%-24s %lld windows, chained drafts accepted %lld of %lld\n", "lookup chain",
                        (long long) stats.chain_windows, (long long) stats.chain_ok,
                        (long long) stats.chain_drafts);
        }
        std::printf("%-24s", "accepted per round");
        for (size_t i = 0; i < stats.accepted_hist.size(); ++i) {
            std::printf(" %zu:%lld", i, (long long) stats.accepted_hist[i]);
        }
        std::printf("\n");
        if (rounds > 0) {
            std::printf("%-24s wait for rings %.3f  pool %.3f  host %.3f  commit %.3f ms/round; CPU experts %.2f "
                        "distinct / %.2f routed per layer\n",
                        "verify window", stats.ver_ms_wait / (double) rounds, stats.ver_ms_pool / (double) rounds,
                        stats.ver_ms_host / (double) rounds, stats.ver_ms_commit / (double) rounds,
                        (double) stats.multi_misses_delta / (double) (rounds * cfg.n_layers),
                        (double) stats.multi_entries_delta / (double) (rounds * cfg.n_layers));
        }
        if (rounds > 0 && stats.resident_count > 0) {
            std::printf("%-24s %lld blobs from the resident copy in RAM while decoding (%lld experts, %.2f GiB)\n",
                        "resident tier", (long long) stats.resident_reads_delta, (long long) stats.resident_count,
                        (double) stats.resident_bytes / 1073741824.0);
        }
        if (rounds > 0 && stats.gguf_mode) {
            std::printf("%-24s %lld blobs assembled from the GGUF files while decoding (%.0f MB, %.1f MB/round)\n",
                        "file tier", (long long) stats.file_reads_delta, (double) stats.file_bytes_delta / 1e6,
                        (double) stats.file_bytes_delta / 1e6 / (double) rounds);
        }
        if (rounds > 0 && stats.io_stats_on) {
            std::printf("%-24s file reads: page cache held %.1f MB, not %.1f MB (mincore at the read); %lld computed "
                        "from the mapping (zero-copy); read ahead %llu, used %llu, unused %llu, skipped (cached) "
                        "%llu, dropped %llu; pread %.1f MB in %llu calls; decode waited %.1f ms/round in the fetches",
                        "io path", (double) stats.io_cached_bytes_delta / 1e6,
                        (double) stats.io_uncached_bytes_delta / 1e6, (long long) stats.io_zero_copies_delta,
                        (unsigned long long) stats.io_pf_read_blobs_delta,
                        (unsigned long long) stats.io_pf_used_delta, (unsigned long long) stats.io_pf_unused_delta,
                        (unsigned long long) stats.io_pf_resident_skips_delta,
                        (unsigned long long) stats.io_pf_dropped_delta, (double) stats.io_pread_bytes_delta / 1e6,
                        (unsigned long long) stats.io_pread_n_delta,
                        (double) stats.io_crit_us_delta / 1e3 / (double) rounds);
            if (stats.io_gate_on) {
                std::printf("; gate %s (room %.2f of the experts, read ahead used %.0f%%, closed %lld windows, "
                            "%lld flips)",
                            stats.io_gate_open ? "open" : "closed", stats.io_gate_ratio,
                            100.0 * stats.io_gate_useful, (long long) stats.io_gate_closed_windows,
                            (long long) stats.io_gate_flips);
            }
            std::printf("\n");
        }
        if (rounds > 0) {
#if defined(_WIN32)
            std::printf("%-24s %lld page faults (soft and hard) while decoding; %llu MiB committed by this process\n",
                        "host memory", stats.major_faults_delta, stats.win_commit_mib);
#else
            std::printf("%-24s %lld major page faults while decoding; %lld MiB of this process in swap\n",
                        "host memory", stats.major_faults_delta,
                        stats.swap_kb < 0 ? -1 : stats.swap_kb / 1024);
#endif
        }
        if (rounds > 0) {
            std::printf("%-24s gate/up %.3f  quantize %.3f  down %.3f ms/round; %.1f GB/s over the rows phases; "
                        "CPU pool call %.3f ms/round\n",
                        "pool multi", stats.pool_ms_multi_gu / (double) rounds,
                        stats.pool_ms_multi_q / (double) rounds, stats.pool_ms_multi_down / (double) rounds,
                        (double) stats.pool_multi_bytes / 1e6 /
                            std::max(1e-9, stats.pool_ms_multi_gu + stats.pool_ms_multi_down),
                        stats.drive_cpu_ms_delta / (double) rounds);
        }
        if (rounds > 0) {
            std::printf("%-24s plan %.3f  activation quantize %.3f  jobs %.3f  run %.3f ms/round\n", "dispatch",
                        stats.dispatch_ms_plan / (double) rounds, stats.dispatch_ms_actq / (double) rounds,
                        stats.dispatch_ms_jobs / (double) rounds, stats.dispatch_ms_run / (double) rounds);
        }
        if (rounds > 0 && cfg.adapt_enabled) {
            std::printf("%-24s %lld experts swapped into the VRAM tier (every %lld tokens, %.3f ms/round)\n",
                        "adaptive tier", (long long) stats.swaps_total, (long long) stats.adapt_period,
                        stats.ms_adapt / (double) rounds);
        }
        if (rounds > 0 && stats.pcie_num > 0) {
            std::printf("%-24s %.2f distinct experts per layer read over PCIe (share %d/256 of the misses)\n",
                        "pcie experts",
                        (double) stats.pcie_experts_delta / (double) (rounds * cfg.n_layers), stats.pcie_num);
        }
        if (cfg.use_mtp && rounds > 0) {
            std::printf("%-24s %.3f ms/round drafting (%lld rounds), MTP prompt %.1f ms, %.0f MiB of VRAM\n", "mtp",
                        stats.mtp_ms_draft / (double) stats.mtp_rounds, (long long) stats.mtp_rounds,
                        stats.mtp_ms_prefill, (double) stats.mtp_vram_bytes / 1048576.0);
        }
    }

    if (stats.layers_dumped) {
        std::printf("%-24s %s (%lld layers + the input x %d streams x %lld per position)\n", "layers dumped",
                    cfg.dump_layers.c_str(), (long long) cfg.n_layers, (int) cfg.hc, (long long) cfg.n_embd);
    }
    if (stats.halves_dumped) {
        std::printf("%-24s %s (%lld layers x %llu per position)\n", "halves dumped", cfg.dump_halves.c_str(),
                    (long long) cfg.n_layers, (unsigned long long) cfg.half_stride);
    }
    if (stats.routing_dumped) {
        std::printf("%-24s %s (%lld records of layer, k, ids, weights)\n", "routing dumped",
                    cfg.dump_routing.c_str(), (long long) stats.drive_calls);
    }
    if (cfg.stage_timing && ops.stage_timing_report != nullptr) {
        ops.stage_timing_report(cfg.n_layers, ops.ctx);
    }

    const int64_t n_prompt = (int64_t) cfg.tokens.size();
    const int64_t decoded = (int64_t) stats.produced.size();
    std::printf("prompt  :");
    for (int64_t t : cfg.tokens) std::printf(" %lld", (long long) t);
    std::printf("\noutput  :");
    for (int64_t t : stats.produced) std::printf(" %lld", (long long) t);
    std::printf("\n");
    const double decode_ms = decoded > 0 ? stats.total_ms / (double) decoded : 0.0;
    std::printf("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s\n", "decode", (long long) decoded, stats.total_ms,
                decode_ms > 0.0 ? 1000.0 / decode_ms : 0.0);
    if (n_prompt > 1) {
        std::printf("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s  (time to first token %.1f ms)\n", "prefill",
                    (long long) (n_prompt - 1), stats.prefill_ms,
                    stats.prefill_ms > 0.0 ? 1000.0 * (double) (n_prompt - 1) / stats.prefill_ms : 0.0,
                    stats.ttft_ms);
    }

    if (stats.mixed_dumped) {
        std::printf("%-24s %s (n_embd %lld, rms %.5g, mean|.| %.5g)\n", "mixed dumped", cfg.dump_mixed.c_str(),
                    (long long) cfg.n_embd, stats.mixed_rms, stats.mixed_mean_abs);
    }
    if (stats.residual_dumped) {
        std::printf("%-24s %s (%d x %lld, nonfinite %d, mean|.| %.4g, max|.| %.4g)\n", "residual dumped",
                    cfg.dump_residual.c_str(), (int) cfg.hc, (long long) cfg.n_embd, stats.residual_nonfinite,
                    stats.residual_mean_abs, stats.residual_max_abs);
    }

    if (cfg.stats) {
        std::printf("%-24s %.3f ms/token (WALL CLOCK: embed, layers, head, sample)\n", "  per token", decode_ms);
        if (stats.phase_tokens > 0) {
            const double pt = (double) stats.phase_tokens;
            std::printf("%-24s PLE %.3f  embed %.3f  LAYERS %.3f  head %.3f  readback %.3f  sample %.3f  "
                        "(sum %.3f of %.3f ms)\n",
                        "  token host phases", stats.ms_ple / pt, stats.ms_embed / pt, stats.ms_layers / pt,
                        stats.ms_head / pt, stats.ms_readback / pt, stats.ms_sample / pt,
                        (stats.ms_ple + stats.ms_embed + stats.ms_layers + stats.ms_head + stats.ms_readback +
                         stats.ms_sample) /
                            pt,
                        decode_ms);
        }
        if (!stats.ple_io_report.empty()) std::printf("  %s\n", stats.ple_io_report.c_str());

        const double pool_positions = cfg.n_layers > 0 ? (double) stats.drive_calls / (double) cfg.n_layers : 0.0;
        std::printf("%-24s %.3f ms/token over %lld layers (%.0f positions, %lld dispatches)\n",
                    "  the CPU expert pool", pool_positions > 0.0 ? stats.drive_cpu_ms / pool_positions : 0.0,
                    (long long) cfg.n_layers, pool_positions, (long long) stats.drive_calls);
        if (pool_positions > 0.0) {
            const double per = pool_positions;
            std::printf("%-24s   wait-park %.3f  drain %.3f  re-park %.3f  ms/token\n", "  pool phases",
                        stats.pool_wait_park_ms / per, stats.pool_drain_ms / per, stats.pool_repark_ms / per);
        }
        std::printf("%-24s %lld blobs read\n", "  expert blobs", (long long) stats.expert_blobs_read);
        for (int r = 0; r < 3; ++r) {
            if (cfg.expert_cache_remote[(size_t) r] > 0) {
                std::printf("  CUDA%d experts           %lld routed entries computed\n", r + 1,
                            (long long) stats.remote_computed[(size_t) r]);
            }
        }
        if (cfg.expert_cache > 0) {
            const int64_t look = stats.cache_hits + stats.cache_admitted + stats.cache_refused;
            const int64_t hl = stats.hit_ready + stats.hit_late;
            std::printf("%-24s %lld of %lld layers the hit work was DONE when the pool returned\n", "  R4 overlap",
                        (long long) stats.hit_ready, (long long) hl);
            std::printf("%-24s %lld of %lld = %.4f      (%lld admitted, %lld refused, cache %.4f%% full)\n",
                        "  R4 expert-cache hits", (long long) stats.cache_hits, (long long) look,
                        look > 0 ? (double) stats.cache_hits / (double) look : 0.0, (long long) stats.cache_admitted,
                        (long long) stats.cache_refused,
                        100.0 * (double) (stats.cache_admitted + stats.cache_hits > 0 && stats.xcache_slots > 0
                                              ? (double) stats.xcache_resident / (double) stats.xcache_slots
                                              : 0.0));
        }
        if (stats.kvg_on) {
            std::printf("%-24s %lld cells in VRAM, %lld grows, %lld trims, %lld experts given up, %lld refilled\n",
                        "  elastic K/V", (long long) stats.kvg_cells, (long long) stats.kvg_grows,
                        (long long) stats.kvg_trims, (long long) stats.kvg_evicted,
                        (long long) stats.kvg_refilled);
        }
        if (stats.tgraph_captured && stats.tgraph_calls > 0) {
            const double per = (double) stats.tgraph_calls;
            std::printf("%-24s wait for rings %.3f  pool %.3f ms/token  (%lld flushes over %lld positions)\n",
                        "  token graph", stats.tgraph_ms_wait / per, stats.tgraph_ms_pool / per,
                        (long long) stats.tgraph_flushes, (long long) stats.tgraph_calls);
        }
        if (ops.print_extra_stats != nullptr) {
            ops.print_extra_stats(decoded, ops.ctx);
        }
    }
}

}  // namespace archi_own::cli_runner_b70
