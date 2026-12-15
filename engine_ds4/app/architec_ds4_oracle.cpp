// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_ds4/app/architec_ds4_oracle.cpp - Phase DS-2 CPU layer-streaming golden oracle CLI (0 B VRAM, < 2.2 GiB RAM).
// Safe to run in the background alongside live :8080 (sets BELOW_NORMAL_PRIORITY_CLASS + disables QuickEdit).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "ds4/oracle/ds4_streaming_oracle.hpp"
#include "runtime/eviction_guard_b70.hpp"

namespace {

bool parse_int_list_file(const std::string& path, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    std::ifstream f(path);
    if (!f) { err = "cannot open int list file: " + path; return false; }
    std::string tok;
    while (f >> tok) {
        // Strip optional commas/brackets so plain space/newline/JSON-array files all work.
        std::string clean;
        for (char c : tok) {
            if ((c >= '0' && c <= '9') || c == '-') clean.push_back(c);
        }
        if (!clean.empty()) out.push_back((int32_t) std::strtol(clean.c_str(), nullptr, 10));
    }
    return true;
}

void write_summary_json(const std::string& path, const archi_own::ds4_gold::Ds4GoldFile& g,
                        double elapsed_s, uint64_t peak_ws, bool disable_global_kv) {
    std::ofstream f(path, std::ios::trunc);
    if (!f) return;
    f << "{\n";
    f << "  \"probe_id\": \"" << g.probe_id << "\",\n";
    f << "  \"T\": " << g.tokens.size() << ",\n";
    f << "  \"n_layers\": " << g.n_layers << ",\n";
    f << "  \"n_eval\": " << g.eval_logits.size() << ",\n";
    f << "  \"n_tap\": " << g.tap_positions.size() << ",\n";
    f << "  \"disable_global_kv\": " << (disable_global_kv ? "true" : "false") << ",\n";
    f << "  \"mean_nll\": " << g.mean_nll << ",\n";
    f << "  \"ppl\": " << g.ppl << ",\n";
    f << "  \"elapsed_s\": " << elapsed_s << ",\n";
    f << "  \"peak_ws_mib\": " << ((double) peak_ws / (1024.0 * 1024.0)) << ",\n";
    f << "  \"greedy_tokens\": [";
    for (size_t i = 0; i < g.greedy_tokens.size(); ++i) {
        if (i) f << ", ";
        f << g.greedy_tokens[i];
    }
    f << "],\n";
    f << "  \"tail_eval\": [\n";
    const size_t tail_start = g.eval_logits.size() > 12 ? (g.eval_logits.size() - 12) : 0;
    for (size_t i = tail_start; i < g.eval_logits.size(); ++i) {
        const auto& e = g.eval_logits[i];
        f << "    {\"pos\": " << e.pos << ", \"target\": " << e.target_token
          << ", \"top1\": " << e.top_ids[0] << ", \"top1_val\": " << e.top_vals[0]
          << ", \"target_prob\": " << e.target_prob << "}";
        if (i + 1 < g.eval_logits.size()) f << ",";
        f << "\n";
    }
    f << "  ]\n";
    f << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    // Safety contract: disable console QuickEdit and lower process priority so live :8080 is never starved.
    archi_own::eviction_guard_b70::disable_console_quick_edit();
#if defined(_WIN32)
    ::SetPriorityClass(::GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
#endif

    std::string pack_dir;
    std::string mirror_experts;
    std::string engram_gguf;
    std::string tokens_file;
    std::string eval_pos_file;
    std::string tap_pos_file;
    std::string out_gold;
    std::string out_json;
    std::string probe_id = "probe";
    int n_threads = 0;
    int greedy_steps = 0;
    uint64_t engram_cache_mib = 64;
    bool disable_global_kv = false;
    bool selftest = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next_val = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--selftest") selftest = true;
        else if (a == "--pack-dir") pack_dir = next_val();
        else if (a == "--mirror-experts") mirror_experts = next_val();
        else if (a == "--engram-gguf") engram_gguf = next_val();
        else if (a == "--tokens-file") tokens_file = next_val();
        else if (a == "--eval-pos-file") eval_pos_file = next_val();
        else if (a == "--tap-pos-file") tap_pos_file = next_val();
        else if (a == "--out-gold") out_gold = next_val();
        else if (a == "--out-json") out_json = next_val();
        else if (a == "--probe-id") probe_id = next_val();
        else if (a == "--threads") n_threads = std::atoi(next_val().c_str());
        else if (a == "--greedy-steps") greedy_steps = std::atoi(next_val().c_str());
        else if (a == "--engram-cache-mib") engram_cache_mib = (uint64_t) std::strtoull(next_val().c_str(), nullptr, 10);
        else if (a == "--disable-global-kv") disable_global_kv = true;
    }

    if (selftest) {
        std::printf("architec-ds4-oracle selftest OK (cpu_avx512=%d)\n",
                    archi_own::ds4_cpu::cpu_has_avx512_ds4() ? 1 : 0);
        return 0;
    }
    if (pack_dir.empty() || tokens_file.empty()) {
        std::fprintf(stderr, "Usage: architec-ds4-oracle --pack-dir DIR --tokens-file FILE [--mirror-experts FILE] "
                             "[--engram-gguf FILE] [--eval-pos-file FILE] [--tap-pos-file FILE] [--out-gold FILE] "
                             "[--out-json FILE] [--probe-id ID] [--threads N] [--greedy-steps N] [--disable-global-kv]\n");
        return 2;
    }

    std::string err;
    archi_own::ds4_oracle::Ds4OracleRunOptions opt{};
    opt.probe_id = probe_id;
    opt.n_threads = n_threads;
    opt.greedy_steps = greedy_steps;
    opt.disable_global_kv = disable_global_kv;
    if (!parse_int_list_file(tokens_file, opt.tokens, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }
    if (!eval_pos_file.empty() && !parse_int_list_file(eval_pos_file, opt.eval_positions, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }
    if (!tap_pos_file.empty() && !parse_int_list_file(tap_pos_file, opt.tap_positions, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }

    archi_own::ds4_oracle::Ds4StreamingOracle oracle;
    if (!oracle.open(pack_dir, mirror_experts, engram_gguf, err, engram_cache_mib << 20)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    archi_own::ds4_gold::Ds4GoldFile gold;
    if (!oracle.run_forward(opt, gold, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }
    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto pm = archi_own::ds4_io::sample_process_mem();

    if (!out_gold.empty()) {
        if (!archi_own::ds4_gold::save_ds4gold(out_gold, gold, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
    }
    if (!out_json.empty()) {
        write_summary_json(out_json, gold, elapsed_s, pm.peak_working_set_bytes, disable_global_kv);
    }

    std::printf("DS4_ORACLE_OK probe=%s T=%zu nll=%.5f ppl=%.4f elapsed_s=%.2f peak_ws_mib=%.1f\n",
                gold.probe_id.c_str(), gold.tokens.size(), gold.mean_nll, gold.ppl,
                elapsed_s, (double) pm.peak_working_set_bytes / (1024.0 * 1024.0));
    return 0;
}
