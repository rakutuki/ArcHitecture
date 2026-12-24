// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_ds4/app/ds4_sampler.hpp - Pure C++20 sampler (greedy, temperature, top_k, top_p, min_p, top_nsigma,
// repetition/frequency/presence penalties, logit_bias, Language Guard v2 bias/phase tracker) and .sve multi-image
// embedding loader for `architec-ds4.exe --serve`. Zero SYCL or external dependencies.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "runtime/lang_guard_b70.hpp"
#include "runtime/serve_protocol_b70.hpp"

namespace archi_ds4 {

// ---- .sve multi-image loader (magic 0x31455653 = "SVE1") ----
struct SveEmbeddings {
    int32_t n_tokens = 0;
    int32_t n_embd = 0;
    std::vector<float> data; // [n_tokens, n_embd]
};

inline bool load_sve_concatenated(const std::string& path, int32_t expected_embd, SveEmbeddings& out, std::string& err) {
    out = SveEmbeddings{};
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open .sve file: " + path;
        return false;
    }
    int32_t n_blocks = 0;
    while (true) {
        int32_t hdr[5] = {};
        const size_t nr = std::fread(hdr, sizeof(int32_t), 5, f);
        if (nr == 0u) break;
        if (nr != 5u) {
            std::fclose(f);
            err = "truncated .sve header in " + path;
            return false;
        }
        if (hdr[0] != 0x31455653) {
            std::fclose(f);
            err = "bad .sve magic in " + path;
            return false;
        }
        const int32_t nt = hdr[1];
        const int32_t emb = hdr[4];
        if (nt < 0 || emb <= 0 || (expected_embd > 0 && emb != expected_embd)) {
            std::fclose(f);
            err = "unexpected .sve geometry (n_tokens=" + std::to_string(nt) +
                  ", n_embd=" + std::to_string(emb) + ", expected=" + std::to_string(expected_embd) + ")";
            return false;
        }
        if (out.n_embd == 0) out.n_embd = emb;
        const size_t prev = out.data.size();
        const size_t add = (size_t)nt * (size_t)emb;
        out.data.resize(prev + add);
        if (add > 0u && std::fread(out.data.data() + prev, sizeof(float), add, f) != add) {
            std::fclose(f);
            err = "truncated .sve payload in " + path;
            return false;
        }
        out.n_tokens += nt;
        ++n_blocks;
    }
    std::fclose(f);
    if (n_blocks == 0) {
        err = "empty .sve file: " + path;
        return false;
    }
    return true;
}

// ---- Extended per-request keys (adds top_nsigma & XT-10E inline think_budget on top of SamplingSpec) ----
struct Ds4ServeSampling {
    archi_own::serve_proto::SamplingSpec base{};
    float top_nsigma = -1.0f; // <= 0 means disabled
    int32_t max_think_tokens = 0;       // Phase XT-10E: >0 enables native inline </think> budget close
    int32_t think_start_id = -1;        // Optional explicit <think> token ID
    int32_t think_end_id = -1;          // Optional explicit </think> token ID
    std::vector<int32_t> think_close_ids; // Optional comma-separated close sequence (e.g. "\n</think>\n\n")
};

inline void parse_csv_int32_list(std::string_view v, std::vector<int32_t>& out) {
    out.clear();
    size_t pos = 0u;
    while (pos <= v.size()) {
        const size_t comma = v.find(',', pos);
        const std::string_view item = (comma == std::string_view::npos) ? v.substr(pos) : v.substr(pos, comma - pos);
        if (!item.empty()) {
            const std::string s(item);
            char* ep = nullptr;
            const long long val = std::strtoll(s.c_str(), &ep, 10);
            if (ep != s.c_str() && *ep == '\0' && val >= 0) {
                out.push_back((int32_t) val);
            }
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1u;
    }
}

// Parse GEN/GENI key=value pairs including top_nsigma and XT-10E think budget keys.
inline const char* parse_ds4_request_keys(const char* p, Ds4ServeSampling& out) {
    std::string ignored;
    for (;;) {
        while (*p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ' ') ++p;
        if (p == start) break;
        const std::string_view tok(start, (size_t)(p - start));
        const size_t eq = tok.find('=');
        if (eq == std::string_view::npos) return start;
        const std::string_view k = tok.substr(0, eq);
        const std::string_view v = tok.substr(eq + 1);
        if (k == "top_nsigma") {
            const std::string vs(v);
            out.top_nsigma = std::strtof(vs.c_str(), nullptr);
        } else if (k == "max_think_tokens" || k == "think_budget") {
            const std::string vs(v);
            out.max_think_tokens = (int32_t) (std::max)(0, std::atoi(vs.c_str()));
        } else if (k == "think_start_id") {
            const std::string vs(v);
            out.think_start_id = (int32_t) std::atoi(vs.c_str());
        } else if (k == "think_end_id") {
            const std::string vs(v);
            out.think_end_id = (int32_t) std::atoi(vs.c_str());
        } else if (k == "think_close_ids") {
            parse_csv_int32_list(v, out.think_close_ids);
        } else {
            archi_own::serve_proto::parse_sampling_kv(k, v, out.base, ignored);
        }
    }
    return p;
}

struct Ds4GenHeader {
    long long max_new = 0;
    const char* ids_begin = nullptr;
    std::string emb_path;
};

inline Ds4GenHeader parse_ds4_gen_header(const std::string& line, bool geni, Ds4ServeSampling& spec) {
    Ds4GenHeader h;
    char* endp = nullptr;
    h.max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &endp, 10);
    const char* p = parse_ds4_request_keys(endp, spec);
    if (geni) {
        while (*p == ' ') ++p;
        const char* gap = std::strchr(p, ' ');
        if (gap != nullptr) {
            h.emb_path.assign(p, (size_t)(gap - p));
            p = gap;
        }
    }
    h.ids_begin = p;
    return h;
}

// Parse "id:val,id:val,..." into dense [vocab_size] bias vector (empty if none).
inline bool parse_manual_logit_bias(std::string_view raw, int64_t n_vocab, std::vector<float>& out, std::string& err) {
    out.clear();
    while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) raw.remove_prefix(1);
    while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) raw.remove_suffix(1);
    if (raw.empty()) return true;

    bool any = false;
    size_t pos = 0;
    while (pos <= raw.size()) {
        const size_t comma = raw.find(',', pos);
        const std::string_view item = (comma == std::string_view::npos) ? raw.substr(pos) : raw.substr(pos, comma - pos);
        if (!item.empty()) {
            const size_t colon = item.find(':');
            if (colon == std::string_view::npos) {
                err = "logit_bias: expected id:value";
                out.clear();
                return false;
            }
            const std::string id_s(item.substr(0, colon));
            const std::string val_s(item.substr(colon + 1));
            char* e1 = nullptr;
            char* e2 = nullptr;
            const long long tid = std::strtoll(id_s.c_str(), &e1, 10);
            const float val = std::strtof(val_s.c_str(), &e2);
            if (e1 == id_s.c_str() || *e1 != '\0' || e2 == val_s.c_str() || *e2 != '\0' || !std::isfinite(val)) {
                err = "logit_bias: malformed entry";
                out.clear();
                return false;
            }
            if (tid >= 0 && tid < n_vocab && val != 0.0f) {
                if (out.empty()) out.assign((size_t)n_vocab, 0.0f);
                out[(size_t)tid] = std::clamp(val, -100.0f, 100.0f);
                any = true;
            }
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    if (!any) out.clear();
    return true;
}

// ---- Deterministic SplitMix64 RNG ----
struct SplitMix64 {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    explicit SplitMix64(uint64_t seed = 0x9E3779B97F4A7C15ull) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double next_unit() noexcept {
        return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); // [0, 1)
    }
};

// Normalized sparse probability distribution produced by Ds4TokenSampler (used for lossless Speculative Rejection Sampling).
struct SparseProbDist {
    std::vector<std::pair<int32_t, double>> items; // (token_id, probability), sum(prob) == 1.0

    double prob_of(int32_t tok) const noexcept {
        for (const auto& [tid, p] : items) {
            if (tid == tok) return p;
        }
        return 0.0;
    }
};

// Apply penalties + logit_bias/LangGuard + Top-n-sigma / Top-K / Temperature / Min-P / Top-P and sample one token.
// When `temperature <= 0` and no bias/penalties are active, performs exact argmax identical to Ds4Engine::run_bench_decode.
class Ds4TokenSampler {
public:
    using DistType = SparseProbDist;
    void prepare(uint32_t vocab_size, const Ds4ServeSampling& spec,
                 const archi_own::lang_guard::BiasGroupRegistry& registry,
                 std::string& err) {
        vocab_size_ = vocab_size;
        spec_ = spec;
        rng_ = SplitMix64(spec.base.seed ? (uint64_t)spec.base.seed : 0xD541F1A540000001ull);
        manual_bias_.clear();
        active_bias_.clear();
        has_guard_bias_ = false;
        tracker_.reset_inactive();

        if (spec.base.logit_bias_present) {
            std::string berr;
            (void)parse_manual_logit_bias(spec.base.logit_bias, (int64_t)vocab_size, manual_bias_, berr);
        }
        if (!spec.base.bias_groups.empty()) {
            std::string gerr;
            if (registry.compose_request_bias(spec.base.bias_groups, spec.base.bias_allow, manual_bias_,
                                              (int64_t)vocab_size, active_bias_, has_guard_bias_, gerr)) {
                if (has_guard_bias_) {
                    const auto phase = archi_own::lang_guard::parse_bias_phase(spec.base.bias_phase);
                    tracker_.reset(registry.meta(), phase, spec.base.bias_code_exempt != 0,
                                   spec.base.bias_relax_run, &active_bias_);
                }
            } else {
                err = gerr;
                active_bias_ = manual_bias_;
            }
        } else {
            active_bias_ = manual_bias_;
        }
        work_.resize(vocab_size_);
    }

    bool is_greedy() const noexcept { return spec_.base.temperature <= 0.0f; }
    float temperature() const noexcept { return spec_.base.temperature; }

    bool has_active_modifiers() const noexcept {
        return !active_bias_.empty() || !manual_bias_.empty() ||
               spec_.base.penalty_repeat != 1.0f || spec_.base.penalty_freq != 0.0f ||
               spec_.base.penalty_present != 0.0f;
    }

    void on_committed_token(int32_t tok) {
        if (has_guard_bias_) tracker_.on_token(tok);
    }

    /// Compute normalized sparse target/draft distribution p(.) after bias, penalties, top_nsigma, top_k,
    /// temperature (optionally overridden via `temp_override > 0` for sharpened lossless draft proposals),
    /// min_p, and top_p filtering. Does not advance RNG or LangGuard tracker state.
    void compute_distribution(const float* raw_logits, const std::vector<int32_t>& recent_tokens,
                              SparseProbDist& out_dist, float temp_override = -1.0f) {
        out_dist.items.clear();
        const uint32_t V = vocab_size_;
        if (V == 0u || raw_logits == nullptr) return;

        const bool guard_on = has_guard_bias_ && tracker_.active_request() &&
                              !tracker_.in_think() && !tracker_.in_code_block() && !tracker_.auto_relaxed();
        const float* bias_ptr = guard_on ? active_bias_.data()
                                         : (!manual_bias_.empty() ? manual_bias_.data() : nullptr);
        const bool use_pen = (spec_.base.penalty_repeat != 1.0f || spec_.base.penalty_freq != 0.0f ||
                              spec_.base.penalty_present != 0.0f) && !recent_tokens.empty();

        if (is_greedy() && !bias_ptr && !use_pen) {
            int32_t best = 0;
            float bv = raw_logits[0];
            for (uint32_t v = 1; v < V; ++v) {
                if (raw_logits[v] > bv) { bv = raw_logits[v]; best = (int32_t)v; }
            }
            out_dist.items.emplace_back(best, 1.0);
            return;
        }

        if (bias_ptr) {
            for (uint32_t v = 0; v < V; ++v) work_[v] = raw_logits[v] + bias_ptr[v];
        } else {
            std::memcpy(work_.data(), raw_logits, (size_t)V * sizeof(float));
        }

        if (use_pen) {
            const int last_n = spec_.base.penalty_last_n > 0 ? spec_.base.penalty_last_n : 64;
            const size_t start = recent_tokens.size() > (size_t)last_n ? (recent_tokens.size() - (size_t)last_n) : 0u;
            std::unordered_map<int32_t, int> counts;
            counts.reserve(recent_tokens.size() - start);
            for (size_t i = start; i < recent_tokens.size(); ++i) {
                const int32_t t = recent_tokens[i];
                if (t >= 0 && (uint32_t)t < V) ++counts[t];
            }
            const float pr = spec_.base.penalty_repeat;
            const float pf = spec_.base.penalty_freq;
            const float pp = spec_.base.penalty_present;
            for (const auto& [tid, cnt] : counts) {
                float& lg = work_[(size_t)tid];
                if (pr != 1.0f && pr > 0.0f) lg = (lg > 0.0f) ? (lg / pr) : (lg * pr);
                if (pf != 0.0f) lg -= pf * (float)cnt;
                if (pp != 0.0f) lg -= pp;
            }
        }

        if (is_greedy()) {
            int32_t best = 0;
            float bv = work_[0];
            for (uint32_t v = 1; v < V; ++v) {
                if (work_[v] > bv) { bv = work_[v]; best = (int32_t)v; }
            }
            out_dist.items.emplace_back(best, 1.0);
            return;
        }

        float max_l = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0; v < V; ++v) {
            if (std::isfinite(work_[v]) && work_[v] > max_l) max_l = work_[v];
        }
        if (!std::isfinite(max_l)) {
            out_dist.items.emplace_back(0, 1.0);
            return;
        }

        float thresh_nsigma = -std::numeric_limits<float>::infinity();
        if (spec_.top_nsigma > 0.0f) {
            double mean = 0.0;
            uint32_t cnt = 0;
            for (uint32_t v = 0; v < V; ++v) {
                if (std::isfinite(work_[v])) { mean += (double)work_[v]; ++cnt; }
            }
            if (cnt > 1u) {
                mean /= (double)cnt;
                double var = 0.0;
                for (uint32_t v = 0; v < V; ++v) {
                    if (std::isfinite(work_[v])) {
                        const double d = (double)work_[v] - mean;
                        var += d * d;
                    }
                }
                const double sigma = std::sqrt(var / (double)cnt);
                if (sigma > 0.0) {
                    thresh_nsigma = (float)((double)max_l - (double)spec_.top_nsigma * sigma);
                }
            }
        }

        const int top_k = std::clamp(spec_.base.top_k > 0 ? spec_.base.top_k : 64, 1, (int)V);
        cands_.clear();
        cands_.reserve((size_t)std::min<uint32_t>(V, 256u));
        if (thresh_nsigma > -1e30f) {
            for (uint32_t v = 0; v < V; ++v) {
                if (work_[v] >= thresh_nsigma) cands_.emplace_back(work_[v], (int32_t)v);
            }
            if (cands_.empty()) cands_.emplace_back(max_l, 0);
        } else {
            cands_.resize(V);
            for (uint32_t v = 0; v < V; ++v) cands_[v] = {work_[v], (int32_t)v};
        }

        const size_t k_eff = std::min<size_t>((size_t)top_k, cands_.size());
        std::partial_sort(cands_.begin(), cands_.begin() + (ptrdiff_t)k_eff, cands_.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });
        cands_.resize(k_eff);

        const float eff_temp = (temp_override > 0.0f) ? temp_override : spec_.base.temperature;
        const float inv_t = 1.0f / std::max(1e-5f, eff_temp);
        const float top_l = cands_[0].first;
        double sum_p = 0.0;
        probs_.resize(k_eff);
        for (size_t i = 0; i < k_eff; ++i) {
            const double p = std::exp((double)(cands_[i].first - top_l) * (double)inv_t);
            probs_[i] = p;
            sum_p += p;
        }
        if (sum_p <= 0.0) {
            out_dist.items.emplace_back(cands_[0].second, 1.0);
            return;
        }
        for (size_t i = 0; i < k_eff; ++i) probs_[i] /= sum_p;

        size_t keep = k_eff;
        if (spec_.base.min_p > 0.0f && spec_.base.min_p <= 1.0f) {
            const double p_cut = probs_[0] * (double)spec_.base.min_p;
            keep = 1;
            while (keep < k_eff && probs_[keep] >= p_cut) ++keep;
        }
        if (spec_.base.top_p > 0.0f && spec_.base.top_p < 1.0f) {
            double cum = 0.0;
            size_t nuc = 0;
            for (size_t i = 0; i < keep; ++i) {
                cum += probs_[i];
                nuc = i + 1;
                if (cum >= (double)spec_.base.top_p) break;
            }
            keep = std::max<size_t>(1u, nuc);
        }

        double norm = 0.0;
        for (size_t i = 0; i < keep; ++i) norm += probs_[i];
        out_dist.items.reserve(keep);
        if (norm <= 0.0) {
            out_dist.items.emplace_back(cands_[0].second, 1.0);
            return;
        }
        for (size_t i = 0; i < keep; ++i) {
            out_dist.items.emplace_back(cands_[i].second, probs_[i] / norm);
        }
    }

    int32_t sample_from_dist(const SparseProbDist& dist) {
        if (dist.items.empty()) return 0;
        if (dist.items.size() == 1u) return dist.items[0].first;
        const double u = rng_.next_unit();
        double acc = 0.0;
        for (const auto& [tid, p] : dist.items) {
            acc += p;
            if (u <= acc) return tid;
        }
        return dist.items.back().first;
    }

    /// Mathematically lossless Speculative Rejection Sampling (Leviathan et al. 2023):
    ///   - Accepts `draft_tok` with probability min(1, p(draft_tok) / q(draft_tok)).
    ///   - On rejection, draws `out_tok` from normalized residual distribution norm(max(0, p - q)).
    ///   - Guarantees P(output == v) == p(v) identically for every token v in vocabulary.
    bool speculative_accept_or_resample(const SparseProbDist& p_target, const SparseProbDist& q_draft,
                                        int32_t draft_tok, int32_t& out_tok) {
        const double px = p_target.prob_of(draft_tok);
        const double qx = q_draft.prob_of(draft_tok);
        if (qx > 0.0) {
            if (px >= qx) {
                out_tok = draft_tok;
                return true;
            }
            const double r = rng_.next_unit();
            if (r * qx <= px) {
                out_tok = draft_tok;
                return true;
            }
        }
        // Reject: sample from normalized residual max(0, p - q) (only support of p can be > 0).
        double sum_res = 0.0;
        for (const auto& [tid, pv] : p_target.items) {
            const double diff = pv - q_draft.prob_of(tid);
            if (diff > 0.0) sum_res += diff;
        }
        if (sum_res > 0.0) {
            const double u = rng_.next_unit() * sum_res;
            double acc = 0.0;
            int32_t last_tid = p_target.items[0].first;
            for (const auto& [tid, pv] : p_target.items) {
                const double diff = pv - q_draft.prob_of(tid);
                if (diff > 0.0) {
                    last_tid = tid;
                    acc += diff;
                    if (u <= acc) {
                        out_tok = tid;
                        return false;
                    }
                }
            }
            out_tok = last_tid;
            return false;
        }
        out_tok = sample_from_dist(p_target);
        return false;
    }

    /// Build a without-replacement conditional proposal distribution by excluding `excluded_tok`:
    ///   Q_cond(x) = (x == excluded_tok) ? 0 : Q_base(x) / (1 - Q_base(excluded_tok)).
    /// Also reports `out_rem_top_prob = max_{x != excluded_tok} Q_base(x)` (unnormalized mass of best remaining candidate).
    /// Returns false if remaining probability mass <= 1e-6 or no valid alternative token exists.
    static bool build_without_replacement_dist(const SparseProbDist& q_base, int32_t excluded_tok,
                                               SparseProbDist& q_cond, double& out_rem_top_prob) {
        q_cond.items.clear();
        out_rem_top_prob = 0.0;
        double rem_sum = 0.0;
        for (const auto& [tid, p] : q_base.items) {
            if (tid == excluded_tok) continue;
            if (p > out_rem_top_prob) out_rem_top_prob = p;
            rem_sum += p;
        }
        if (rem_sum <= 1e-6) return false;
        q_cond.items.reserve(q_base.items.size());
        const double inv = 1.0 / rem_sum;
        for (const auto& [tid, p] : q_base.items) {
            if (tid == excluded_tok) continue;
            q_cond.items.emplace_back(tid, p * inv);
        }
        return !q_cond.items.empty();
    }

    /// Phase XT-7B: Mathematically lossless Multi-Branch Iterative Residual Rejection Sampling.
    /// Evaluates k >= 1 sibling child proposals `(draft_toks[i], q_dists[i])` sequentially against
    /// iteratively updated residual Target distributions `P^(i+1) = norm(max(0, P^(i) - Q^(i)))`.
    /// Returns the accepted child index in `[0, k-1]` (setting `out_tok = draft_toks[idx]`),
    /// OR returns `-1` if all children are rejected (drawing bonus `out_tok` from the final residual `P^(k)`).
    /// Guarantees exact marginal P(out_tok == v) == p_target(v) for every token v in vocabulary (0 bias!).
    int speculative_accept_or_resample_multi(const SparseProbDist& p_target,
                                             const int32_t* draft_toks,
                                             const SparseProbDist* q_dists,
                                             size_t k,
                                             int32_t& out_tok) {
        if (k == 0u || draft_toks == nullptr || q_dists == nullptr) {
            out_tok = sample_from_dist(p_target);
            return -1;
        }
        if (k == 1u) {
            return speculative_accept_or_resample(p_target, q_dists[0], draft_toks[0], out_tok) ? 0 : -1;
        }
        SparseProbDist p_cur = p_target;
        SparseProbDist p_next;
        for (size_t i = 0u; i < k; ++i) {
            const int32_t xi = draft_toks[i];
            const double px = p_cur.prob_of(xi);
            const double qx = q_dists[i].prob_of(xi);
            if (qx > 0.0) {
                if (px >= qx) {
                    out_tok = xi;
                    return (int) i;
                }
                const double r = rng_.next_unit();
                if (r * qx <= px) {
                    out_tok = xi;
                    return (int) i;
                }
            }
            // Reject child i: update residual Target distribution P_next = norm(max(0, P_cur - Q^(i))).
            p_next.items.clear();
            p_next.items.reserve(p_cur.items.size());
            double sum_res = 0.0;
            for (const auto& [tid, pv] : p_cur.items) {
                const double diff = pv - q_dists[i].prob_of(tid);
                if (diff > 0.0) {
                    p_next.items.emplace_back(tid, diff);
                    sum_res += diff;
                }
            }
            if (sum_res > 1e-7) {
                const double inv = 1.0 / sum_res;
                for (auto& [tid, dv] : p_next.items) dv *= inv;
                p_cur.items.swap(p_next.items);
            }
        }
        out_tok = sample_from_dist(p_cur);
        return -1;
    }

    int32_t sample_one(const float* raw_logits, const std::vector<int32_t>& recent_tokens) {
        const uint32_t V = vocab_size_;
        const bool guard_on = has_guard_bias_ && tracker_.active_request() &&
                              !tracker_.in_think() && !tracker_.in_code_block() && !tracker_.auto_relaxed();
        const float* bias_ptr = guard_on ? active_bias_.data()
                                         : (!manual_bias_.empty() ? manual_bias_.data() : nullptr);
        const bool use_pen = (spec_.base.penalty_repeat != 1.0f || spec_.base.penalty_freq != 0.0f ||
                              spec_.base.penalty_present != 0.0f) && !recent_tokens.empty();

        // Fast exact greedy path (bit-identical to raw argmax when no modifiers are active)
        if (is_greedy() && !bias_ptr && !use_pen) {
            int32_t best = 0;
            float bv = raw_logits[0];
            for (uint32_t v = 1; v < V; ++v) {
                if (raw_logits[v] > bv) {
                    bv = raw_logits[v];
                    best = (int32_t)v;
                }
            }
            return best;
        }

        compute_distribution(raw_logits, recent_tokens, tmp_dist_);
        return sample_from_dist(tmp_dist_);
    }

private:
    uint32_t vocab_size_ = 0;
    Ds4ServeSampling spec_{};
    SplitMix64 rng_{};
    std::vector<float> manual_bias_;
    std::vector<float> active_bias_;
    bool has_guard_bias_ = false;
    archi_own::lang_guard::LangGuardPhaseTracker tracker_{};
    std::vector<float> work_;
    std::vector<std::pair<float, int32_t>> cands_;
    std::vector<double> probs_;
    SparseProbDist tmp_dist_;
};

} // namespace archi_ds4
