// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/oracle/ds4_gold_format.hpp - Pure-MIT binary golden container (.ds4gold) for Phase DS-2 KL parity
// and Mode 1 (--parity-pin-discrete) / Mode 2 (free-running G-DS2) verification.
//
// Records:
//   * Probe metadata, tokens[T], is_dead[T], eval_positions[], tap_positions[]
//   * Discrete routing pins for Mode 1:
//       - All n_layers * T * expert_used_count expert IDs (int16_t)
//       - All indexer source layers * T selected indices (uint16_t count + int32_t[])
//       - L20 coarse candidate blocks at tap_positions
//   * 8 strategic Golden Taps (Tap-0..7) covering all 6 layer patterns (P1..P6)
//   * Final logits Top-64 IDs & values, LogSumExp, and target next-token logprob / NLL at all eval_positions
//   * Optional greedy continuation tokens (Key 2) and Passkey metrics (Key 3)
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace archi_own::ds4_gold {

inline constexpr char kGoldMagic[8] = {'D', 'S', '4', 'G', 'O', 'L', 'D', '1'};
inline constexpr uint32_t kGoldVersion = 1u;
inline constexpr uint32_t kTopLogitsK = 64u;
inline constexpr uint32_t kNumTaps = 8u;

enum TapId : uint32_t {
    kTap0_L00 = 0,          // P1: r=0 SWA intro, copy-0 mHC, Q2_K + IQ1_S
    kTap1_L01 = 1,          // P2: r=0 + Engram #1, IQ2_XS
    kTap2_L02 = 2,          // P3: r=2 Encoder Full + FP4 KV + Indexer + IQ2_XXS
    kTap3_L03 = 3,          // P1: r=2 Encoder Reuse
    kTap4_L14 = 4,          // P4: r=2 Full + Engram #2 + IQ2_S
    kTap5_L20 = 5,          // P5: r=1 Decoder boundary + cand_blk2048 + IQ3_XXS
    kTap6_L24 = 6,          // P6: r=1 Decoder Reindex
    kTap7_Final = 7,        // L39 collapse + L37..39 mean + Final Logits
};

struct EvalLogitSummary {
    int32_t pos = 0;
    int32_t target_token = -1;       // tokens[pos + 1] or -1 at last pos
    float target_logit = 0.0f;
    float logsumexp = 0.0f;          // full-vocab logsumexp (FP64 computed, stored FP32)
    float target_prob = 0.0f;        // exp(target_logit - logsumexp)
    int32_t top_ids[kTopLogitsK]{};
    float top_vals[kTopLogitsK]{};
};

struct TapTensor {
    uint32_t tap_id = 0;
    int32_t layer = -1;              // actual layer index (-1 for final collapse)
    uint32_t dim_per_pos = 0;        // e.g. 4*d_model or d_model
    std::vector<float> data;         // [n_tap_pos * dim_per_pos]
};

struct IndexerLayerPin {
    int32_t layer = 0;
    std::vector<uint32_t> offsets;   // [T + 1] CSR offsets into indices
    std::vector<int32_t> indices;    // selected global KV entry indices
};

struct Ds4GoldFile {
    std::string probe_id;
    uint32_t n_layers = 40;
    uint32_t d_model = 5120;
    uint32_t hc_count = 4;
    uint32_t vocab_size = 129280;
    uint32_t n_expert = 384;
    uint32_t expert_used = 6;
    double mean_nll = 0.0;
    double ppl = 0.0;

    std::vector<int32_t> tokens;          // [T]
    std::vector<uint8_t> is_dead;         // [T]
    std::vector<int32_t> eval_positions;  // sorted unique positions
    std::vector<int32_t> tap_positions;   // sorted unique positions

    // Discrete pins for Mode 1 (--parity-pin-discrete)
    // router_top_ids: [n_layers * T * expert_used]
    std::vector<int16_t> router_top_ids;
    std::vector<IndexerLayerPin> indexer_pins;

    // Optional L20 coarse candidate blocks at tap_positions (CSR)
    std::vector<uint32_t> l20_cand_offsets;  // [n_tap_pos + 1]
    std::vector<int32_t> l20_cand_blocks;

    // Optional sample of quantized compress_kv (L02 & L20) at tap_positions (raw 288 B/entry or FP32)
    std::vector<float> tap2_comp_kv;  // [n_tap_comp * d_kv]
    std::vector<float> tap5_comp_kv;  // [n_tap_pos * d_kv]

    // 8 Golden Taps (Tap-0..7)
    std::array<TapTensor, kNumTaps> taps;

    // DSpark input tap: mean of L37..L39 collapsed inputs [n_tap_pos * 3 * d_model]
    std::vector<float> dspark_l37_39;

    // Eval logits summaries (length == eval_positions.size())
    std::vector<EvalLogitSummary> eval_logits;

    // Optional greedy continuation tokens (Key 2)
    std::vector<int32_t> greedy_tokens;
};

namespace io_detail {

template <class T>
inline void write_pod(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), (std::streamsize) sizeof(T));
}

template <class T>
inline bool read_pod(std::ifstream& f, T& v) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), (std::streamsize) sizeof(T)));
}

template <class T>
inline void write_vec(std::ofstream& f, const std::vector<T>& v) {
    const uint64_t n = (uint64_t) v.size();
    write_pod(f, n);
    if (n > 0) f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize) (n * sizeof(T)));
}

template <class T>
inline bool read_vec(std::ifstream& f, std::vector<T>& v) {
    uint64_t n = 0;
    if (!read_pod(f, n)) return false;
    if (n > (1ull << 32)) return false;
    v.resize((size_t) n);
    if (n > 0 && !f.read(reinterpret_cast<char*>(v.data()), (std::streamsize) (n * sizeof(T)))) return false;
    return true;
}

inline void write_str(std::ofstream& f, const std::string& s) {
    const uint32_t n = (uint32_t) s.size();
    write_pod(f, n);
    if (n > 0) f.write(s.data(), (std::streamsize) n);
}

inline bool read_str(std::ifstream& f, std::string& s) {
    uint32_t n = 0;
    if (!read_pod(f, n) || n > 65536u) return false;
    s.resize(n);
    if (n > 0 && !f.read(s.data(), (std::streamsize) n)) return false;
    return true;
}

}  // namespace io_detail

inline bool save_ds4gold(const std::string& path, const Ds4GoldFile& g, std::string& err) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { err = "save_ds4gold: cannot open " + path; return false; }
    f.write(kGoldMagic, 8);
    io_detail::write_pod(f, kGoldVersion);
    io_detail::write_str(f, g.probe_id);
    io_detail::write_pod(f, g.n_layers);
    io_detail::write_pod(f, g.d_model);
    io_detail::write_pod(f, g.hc_count);
    io_detail::write_pod(f, g.vocab_size);
    io_detail::write_pod(f, g.n_expert);
    io_detail::write_pod(f, g.expert_used);
    io_detail::write_pod(f, g.mean_nll);
    io_detail::write_pod(f, g.ppl);

    io_detail::write_vec(f, g.tokens);
    io_detail::write_vec(f, g.is_dead);
    io_detail::write_vec(f, g.eval_positions);
    io_detail::write_vec(f, g.tap_positions);
    io_detail::write_vec(f, g.router_top_ids);

    const uint32_t n_idx = (uint32_t) g.indexer_pins.size();
    io_detail::write_pod(f, n_idx);
    for (const auto& pin : g.indexer_pins) {
        io_detail::write_pod(f, pin.layer);
        io_detail::write_vec(f, pin.offsets);
        io_detail::write_vec(f, pin.indices);
    }

    io_detail::write_vec(f, g.l20_cand_offsets);
    io_detail::write_vec(f, g.l20_cand_blocks);
    io_detail::write_vec(f, g.tap2_comp_kv);
    io_detail::write_vec(f, g.tap5_comp_kv);

    for (uint32_t t = 0; t < kNumTaps; ++t) {
        io_detail::write_pod(f, g.taps[t].tap_id);
        io_detail::write_pod(f, g.taps[t].layer);
        io_detail::write_pod(f, g.taps[t].dim_per_pos);
        io_detail::write_vec(f, g.taps[t].data);
    }
    io_detail::write_vec(f, g.dspark_l37_39);
    io_detail::write_vec(f, g.eval_logits);
    io_detail::write_vec(f, g.greedy_tokens);
    f.flush();
    if (!f) { err = "save_ds4gold: write failed for " + path; return false; }
    return true;
}

inline bool load_ds4gold(const std::string& path, Ds4GoldFile& g, std::string& err) {
    g = Ds4GoldFile{};
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "load_ds4gold: cannot open " + path; return false; }
    char magic[8]{};
    if (!f.read(magic, 8) || std::memcmp(magic, kGoldMagic, 8) != 0) {
        err = "load_ds4gold: bad magic in " + path;
        return false;
    }
    uint32_t ver = 0;
    if (!io_detail::read_pod(f, ver) || ver != kGoldVersion) {
        err = "load_ds4gold: unsupported version";
        return false;
    }
    if (!io_detail::read_str(f, g.probe_id) ||
        !io_detail::read_pod(f, g.n_layers) || !io_detail::read_pod(f, g.d_model) ||
        !io_detail::read_pod(f, g.hc_count) || !io_detail::read_pod(f, g.vocab_size) ||
        !io_detail::read_pod(f, g.n_expert) || !io_detail::read_pod(f, g.expert_used) ||
        !io_detail::read_pod(f, g.mean_nll) || !io_detail::read_pod(f, g.ppl)) {
        err = "load_ds4gold: truncated header";
        return false;
    }
    if (!io_detail::read_vec(f, g.tokens) || !io_detail::read_vec(f, g.is_dead) ||
        !io_detail::read_vec(f, g.eval_positions) || !io_detail::read_vec(f, g.tap_positions) ||
        !io_detail::read_vec(f, g.router_top_ids)) {
        err = "load_ds4gold: truncated body";
        return false;
    }
    uint32_t n_idx = 0;
    if (!io_detail::read_pod(f, n_idx) || n_idx > 64u) {
        err = "load_ds4gold: invalid indexer pin count";
        return false;
    }
    g.indexer_pins.resize(n_idx);
    for (uint32_t i = 0; i < n_idx; ++i) {
        if (!io_detail::read_pod(f, g.indexer_pins[i].layer) ||
            !io_detail::read_vec(f, g.indexer_pins[i].offsets) ||
            !io_detail::read_vec(f, g.indexer_pins[i].indices)) {
            err = "load_ds4gold: truncated indexer pin";
            return false;
        }
    }
    if (!io_detail::read_vec(f, g.l20_cand_offsets) || !io_detail::read_vec(f, g.l20_cand_blocks) ||
        !io_detail::read_vec(f, g.tap2_comp_kv) || !io_detail::read_vec(f, g.tap5_comp_kv)) {
        err = "load_ds4gold: truncated auxiliary pins";
        return false;
    }
    for (uint32_t t = 0; t < kNumTaps; ++t) {
        if (!io_detail::read_pod(f, g.taps[t].tap_id) || !io_detail::read_pod(f, g.taps[t].layer) ||
            !io_detail::read_pod(f, g.taps[t].dim_per_pos) || !io_detail::read_vec(f, g.taps[t].data)) {
            err = "load_ds4gold: truncated tap";
            return false;
        }
    }
    if (!io_detail::read_vec(f, g.dspark_l37_39) || !io_detail::read_vec(f, g.eval_logits) ||
        !io_detail::read_vec(f, g.greedy_tokens)) {
        err = "load_ds4gold: truncated eval logits";
        return false;
    }
    return true;
}

/// Metrics helper: cosine similarity, relative L2 error, and max abs error between two FP32 vectors.
struct VecCompareMetrics {
    double cos_sim = 1.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
};

inline VecCompareMetrics compare_f32_vectors(const float* ref, const float* got, size_t n) noexcept {
    double dot = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0, max_a = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = (double) ref[i];
        const double x = (double) got[i];
        dot += r * x;
        nr += r * r;
        ng += x * x;
        const double d = r - x;
        diff2 += d * d;
        const double ad = std::fabs(d);
        if (ad > max_a) max_a = ad;
    }
    VecCompareMetrics m{};
    m.max_abs = max_a;
    m.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    m.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : (diff2 == 0.0 ? 1.0 : 0.0);
    return m;
}

/// Compute kl16 (top-16 renormalized KL divergence) and top-1 match between ref summary and got full logits [vocab].
inline void compute_kl16_one(const EvalLogitSummary& ref, const float* got_logits, uint32_t vocab_size,
                             double& out_kl16, bool& out_top1_match, double& out_got_nll) noexcept {
    double max_r = -1e300, max_g = -1e300;
    double r16[16], g16[16];
    for (int k = 0; k < 16; ++k) {
        const int32_t id = ref.top_ids[k];
        r16[k] = (double) ref.top_vals[k];
        g16[k] = (id >= 0 && (uint32_t) id < vocab_size) ? (double) got_logits[id] : -1e30;
        if (r16[k] > max_r) max_r = r16[k];
        if (g16[k] > max_g) max_g = g16[k];
    }
    double sr = 0.0, sg = 0.0;
    for (int k = 0; k < 16; ++k) {
        r16[k] = std::exp(r16[k] - max_r);
        g16[k] = std::exp(g16[k] - max_g);
        sr += r16[k];
        sg += g16[k];
    }
    double kl = 0.0;
    for (int k = 0; k < 16; ++k) {
        const double pr = r16[k] / sr;
        const double pg = (std::max)(g16[k] / sg, 1e-30);
        if (pr > 1e-30) kl += pr * std::log(pr / pg);
    }
    out_kl16 = kl;

    // Top-1 argmax & full-vocab logsumexp on got_logits.
    uint32_t best_id = 0;
    float best_v = got_logits[0];
    for (uint32_t v = 1; v < vocab_size; ++v) {
        if (got_logits[v] > best_v) {
            best_v = got_logits[v];
            best_id = v;
        }
    }
    out_top1_match = ((int32_t) best_id == ref.top_ids[0]);

    double lse_sum = 0.0;
    for (uint32_t v = 0; v < vocab_size; ++v) {
        lse_sum += std::exp((double) got_logits[v] - (double) best_v);
    }
    const double lse = (double) best_v + std::log(lse_sum);
    if (ref.target_token >= 0 && (uint32_t) ref.target_token < vocab_size) {
        out_got_nll = lse - (double) got_logits[ref.target_token];
    } else {
        out_got_nll = 0.0;
    }
}

}  // namespace archi_own::ds4_gold
