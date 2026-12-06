// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace archi_own::mtp_planner_b70 {

// -----------------------------------------------------------------------------
// Draft step host timing & GPU stage profiling
// -----------------------------------------------------------------------------

struct DraftStepStats {
    long long rounds = 0;
    long long steps = 0;
    double stage = 0.0;
    double round = 0.0;
    double step = 0.0;
    double sync = 0.0;
    double total = 0.0;
    double round_max = 0.0;
    double step_max = 0.0;
    double r_launch = 0.0;
    double r_ple = 0.0;
    double s_launch = 0.0;
    double s_ple = 0.0;
};

inline void report_draft_step_stats(DraftStepStats& dss, std::FILE* out = stderr) {
    if (dss.rounds <= 0) return;
    if (out != nullptr) {
        const double r = static_cast<double>(dss.rounds);
        const double sn = dss.steps ? static_cast<double>(dss.steps) : 1.0;
        std::fprintf(out,
                     "mtp draft: %lld rounds, stage %.3f ms, round %.3f ms (max %.3f), "
                     "%.2f further steps x %.3f ms (max %.3f), final sync %.3f ms, call %.3f ms\n",
                     dss.rounds, dss.stage / r, dss.round / r, dss.round_max,
                     static_cast<double>(dss.steps) / r,
                     dss.steps ? dss.step / static_cast<double>(dss.steps) : 0.0,
                     dss.step_max, dss.sync / r, dss.total / r);
        std::fprintf(out,
                     "mtp draft host split: %lld rounds, round: launch %.3f ms, idle+ple %.3f ms; "
                     "step: launch %.3f ms, idle+ple %.3f ms\n",
                     dss.rounds, dss.r_launch / r, dss.r_ple / r,
                     dss.s_launch / sn, dss.s_ple / sn);
    }
    dss = DraftStepStats{};
}

inline constexpr int kDpN = 16;
inline constexpr int kDpSec = 15;
inline constexpr std::array<const char*, kDpSec> kDpNames = {
    "-", "copy-in", "front", "q", "attn", "o-proj", "mlp-hc", "router",
    "experts", "combine", "mixer", "head", "argmax", "prob/map", "select"
};

struct DpDeviceOps {
    void* user = nullptr;
    bool (*alloc_device)(void* user, void** ptr, size_t bytes) = nullptr;
    void (*memset_zero)(void* user, void* ptr, size_t bytes) = nullptr;
};

struct DpSum {
    long long n = 0;
    double d[kDpSec] = {};
};

inline void dp_prepare(int base, bool enabled, unsigned long long*& dp_buf, int& dp_base, const DpDeviceOps& ops) {
    dp_base = -1;
    if (!enabled) return;
    if (dp_buf == nullptr) {
        void* p = nullptr;
        if (ops.alloc_device == nullptr || !ops.alloc_device(ops.user, &p, static_cast<size_t>(10 * kDpN * 8))) {
            dp_buf = nullptr;
            return;
        }
        dp_buf = static_cast<unsigned long long*>(p);
        if (ops.memset_zero != nullptr) {
            ops.memset_zero(ops.user, dp_buf, static_cast<size_t>(10 * kDpN * 8));
        }
    }
    dp_base = base;
}

inline void dp_record(const unsigned long long* st, DpSum& a) {
    if (st == nullptr) return;
    for (int i = 1; i < kDpSec; ++i) {
        a.d[i] += st[i] >= st[i - 1] ? static_cast<double>(st[i] - st[i - 1]) : 0.0;
    }
    ++a.n;
}

inline void dp_report(int k, DpSum& a, std::FILE* out = stderr) {
    if (a.n == 0) return;
    if (out != nullptr) {
        std::fprintf(out, "mtp draft GPU stages, %s (M ticks, mean over %lld %s):",
                     k == 0 ? "round" : "step", a.n, k == 0 ? "rounds" : "steps");
        double tot = 0.0;
        for (int i = 1; i < kDpSec; ++i) {
            tot += a.d[i];
            std::fprintf(out, " %s %.3f |", kDpNames[i], a.d[i] / 1e6 / static_cast<double>(a.n));
        }
        std::fprintf(out, " total %.3f\n", tot / 1e6 / static_cast<double>(a.n));
    }
    a = DpSum{};
}

inline void dp_report(int k, DpSum (&dp)[2], std::FILE* out = stderr) {
    if (k < 0 || k > 1) return;
    dp_report(k, dp[k], out);
}

// -----------------------------------------------------------------------------
// Double-buffered pinned H2D file uploader
// -----------------------------------------------------------------------------

struct UploadOps {
    void* user = nullptr;
    bool (*alloc_host)(void* user, void** ptr, size_t bytes) = nullptr;
    void (*free_host)(void* user, void* ptr) = nullptr;
    bool (*copy_sync)(void* user, void* dst_dev, const void* src_host, size_t bytes) = nullptr;
    bool (*copy_async)(void* user, void* dst_dev, const void* src_host, size_t bytes) = nullptr;
    bool (*event_create)(void* user, void** ev) = nullptr;
    void (*event_destroy)(void* user, void* ev) = nullptr;
    bool (*event_record)(void* user, void* ev) = nullptr;
    bool (*event_sync)(void* user, void* ev) = nullptr;
    bool (*stream_sync)(void* user) = nullptr;
};

class FileToDeviceB70 {
public:
    explicit FileToDeviceB70(size_t slot_bytes, const UploadOps& ops)
        : slot_bytes_(slot_bytes), ops_(ops) {
        const bool can_pinned =
            ops_.alloc_host != nullptr && ops_.free_host != nullptr &&
            ops_.copy_async != nullptr && ops_.event_create != nullptr &&
            ops_.event_destroy != nullptr && ops_.event_record != nullptr &&
            ops_.event_sync != nullptr && ops_.stream_sync != nullptr;
        if (can_pinned) {
            for (size_t sz = slot_bytes; sz >= (static_cast<size_t>(8) << 20); sz /= 2) {
                if (!ops_.alloc_host(ops_.user, &slot_[0], sz)) {
                    slot_[0] = nullptr;
                    continue;
                }
                if (!ops_.alloc_host(ops_.user, &slot_[1], sz)) {
                    ops_.free_host(ops_.user, slot_[0]);
                    slot_[0] = slot_[1] = nullptr;
                    continue;
                }
                slot_bytes_ = sz;
                break;
            }
            if (slot_[0] != nullptr &&
                (!ops_.event_create(ops_.user, &ev_[0]) || !ops_.event_create(ops_.user, &ev_[1]))) {
                release_pinned();
            }
        }
        if (slot_[0] == nullptr) {
            const size_t fallback = slot_bytes_ == 0
                ? (static_cast<size_t>(1) << 20)
                : (slot_bytes_ < (static_cast<size_t>(16) << 20) ? slot_bytes_ : (static_cast<size_t>(16) << 20));
            heap_.resize(fallback);
        }
    }

    FileToDeviceB70(const FileToDeviceB70&) = delete;
    FileToDeviceB70& operator=(const FileToDeviceB70&) = delete;

    ~FileToDeviceB70() {
        (void) drain();
        release_pinned();
    }

    bool using_pinned() const noexcept { return slot_[0] != nullptr; }
    size_t slot_bytes() const noexcept { return slot_bytes_; }

    bool drain() {
        bool ok = true;
        for (int i = 0; i < 2; ++i) {
            if (pending_[i]) {
                ok = (ops_.event_sync != nullptr && ops_.event_sync(ops_.user, ev_[i])) && ok;
                pending_[i] = false;
            }
        }
        if (slot_[0] != nullptr) {
            ok = (ops_.stream_sync != nullptr && ops_.stream_sync(ops_.user)) && ok;
        }
        return ok;
    }

    bool upload(std::FILE* f, uint8_t* dst, uint64_t bytes, bool& truncated) {
        truncated = false;
        if (bytes == 0) return true;
        if (f == nullptr || dst == nullptr) return false;
        const size_t cap = slot_[0] != nullptr ? slot_bytes_ : heap_.size();
        if (cap == 0) return false;
        for (uint64_t off = 0, i = 0; off < bytes; ++i) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(cap, bytes - off));
            if (slot_[0] == nullptr) {
                if (std::fread(heap_.data(), 1, n, f) != n) {
                    truncated = true;
                    return false;
                }
                if (ops_.copy_sync == nullptr || !ops_.copy_sync(ops_.user, dst + off, heap_.data(), n)) {
                    return false;
                }
            } else {
                const int s = static_cast<int>(i & 1);
                if (pending_[s]) {
                    const bool done = ops_.event_sync != nullptr && ops_.event_sync(ops_.user, ev_[s]);
                    pending_[s] = false;
                    if (!done) return false;
                }
                if (std::fread(slot_[s], 1, n, f) != n) {
                    truncated = true;
                    return false;
                }
                if (ops_.copy_async == nullptr || !ops_.copy_async(ops_.user, dst + off, slot_[s], n)) {
                    return false;
                }
                if (ops_.event_record == nullptr || !ops_.event_record(ops_.user, ev_[s])) {
                    if (ops_.stream_sync != nullptr) (void) ops_.stream_sync(ops_.user);
                    return false;
                }
                pending_[s] = true;
            }
            off += n;
        }
        return true;
    }

private:
    void release_pinned() {
        for (int i = 0; i < 2; ++i) {
            if (ev_[i] != nullptr && ops_.event_destroy != nullptr) {
                ops_.event_destroy(ops_.user, ev_[i]);
            }
            ev_[i] = nullptr;
            if (slot_[i] != nullptr && ops_.free_host != nullptr) {
                ops_.free_host(ops_.user, slot_[i]);
            }
            slot_[i] = nullptr;
        }
    }

    size_t slot_bytes_ = 0;
    UploadOps ops_{};
    void* slot_[2] = {nullptr, nullptr};
    void* ev_[2] = {nullptr, nullptr};
    bool pending_[2] = {false, false};
    std::vector<uint8_t> heap_;
};

// -----------------------------------------------------------------------------
// Dense tensor manifest & Q8_0 row-rewrite metadata
// -----------------------------------------------------------------------------

struct MtpTensorDesc {
    std::string name;
    std::string kind;
    uint64_t rows = 0;
    uint64_t cols = 0;
    uint64_t off = 0;
    uint64_t bytes = 0;
    bool q8_rows = false;
};

namespace detail {

inline bool parse_u64(const std::string& s, uint64_t& out) {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline int seek64(std::FILE* f, int64_t offset, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, static_cast<long long>(offset), whence);
#else
    return fseeko(f, static_cast<off_t>(offset), whence);
#endif
}

inline int64_t tell64(std::FILE* f) {
#if defined(_WIN32)
    return static_cast<int64_t>(_ftelli64(f));
#else
    return static_cast<int64_t>(ftello(f));
#endif
}

}  // namespace detail

inline const std::array<const char*, 9>& required_q8_names() {
    static constexpr std::array<const char*, 9> kNames = {
        "fc_embedding.weight",
        "fc_hidden.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight"
    };
    return kNames;
}

inline bool is_rows_rewrite_tensor(std::string_view name) {
    for (const char* n : required_q8_names()) {
        if (name == n) return true;
    }
    return false;
}

inline bool parse_dense_txt(const std::string& path, std::vector<MtpTensorDesc>& out, std::string& err) {
    out.clear();
    std::ifstream in(path);
    if (!in.is_open()) {
        err = "mtp: cannot open " + path;
        return false;
    }
    std::string line;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream iss(line);
        std::vector<std::string> tok;
        std::string w;
        while (iss >> w) tok.push_back(std::move(w));
        if (tok.empty() || tok[0][0] == '#') continue;

        MtpTensorDesc t;
        t.name = tok[0];
        uint64_t v1 = 0;
        if (tok.size() >= 5 && !detail::parse_u64(tok[1], v1)) {
            // Format: <name> <kind> <rows> <cols> <off> [<bytes>]
            if (tok.size() != 5 && tok.size() != 6) {
                err = "mtp: bad dense.txt line " + std::to_string(line_no);
                return false;
            }
            t.kind = tok[1];
            if (!detail::parse_u64(tok[2], t.rows) ||
                !detail::parse_u64(tok[3], t.cols) ||
                !detail::parse_u64(tok[4], t.off) ||
                (tok.size() == 6 && !detail::parse_u64(tok[5], t.bytes))) {
                err = "mtp: bad dense.txt numbers at line " + std::to_string(line_no);
                return false;
            }
        } else if (tok.size() == 6) {
            // Format: <name> <off> <bytes> <kind> <rows> <cols>
            if (!detail::parse_u64(tok[1], t.off) ||
                !detail::parse_u64(tok[2], t.bytes) ||
                !detail::parse_u64(tok[4], t.rows) ||
                !detail::parse_u64(tok[5], t.cols)) {
                err = "mtp: bad dense.txt numbers at line " + std::to_string(line_no);
                return false;
            }
            t.kind = tok[3];
        } else {
            err = "mtp: bad dense.txt line " + std::to_string(line_no);
            return false;
        }
        out.push_back(std::move(t));
    }
    if (out.empty()) {
        err = "mtp: dense.txt is empty";
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Arena bump allocator, layout computation, KV ring length, bind estimate
// -----------------------------------------------------------------------------

struct MtpBump {
    uint8_t* base = nullptr;
    uint64_t used = 0;

    template <typename T>
    T* take(uint64_t n) {
        T* p = base ? reinterpret_cast<T*>(base + used) : nullptr;
        used += (n * sizeof(T) + 255ull) & ~255ull;
        return p;
    }

    template <typename T>
    uint64_t take_off(uint64_t n) {
        const uint64_t off = used;
        used += (n * sizeof(T) + 255ull) & ~255ull;
        return off;
    }
};

inline int64_t compute_kv_ring_len(int64_t window, int64_t max_cells, int max_t) {
    return (window > 0 && window < max_cells) ? (window + 4 * static_cast<int64_t>(max_t) + 64) : -1;
}

inline int64_t compute_kv_window_cap(int64_t window, int64_t max_cells) {
    const int64_t w = (window > 0 && window < max_cells) ? window : 0;
    return (((w > 0 ? w : max_cells) + 63) / 64) * 64;
}

struct MtpArenaConfig {
    int max_t = 0;
    int64_t max_cells = 0;
    int64_t window = 0;
    int64_t n_embd = 0;
    int64_t hc = 0;
    int64_t hc_lr = 0;
    int64_t k = 0;
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    int64_t n_expert = 0;
    int64_t attn_scratch_floats = 0;
    uint64_t xq_bytes = 0;
    uint64_t gr_workspace_bytes = 0;
    uint64_t hit_scratch_bytes = 0;
    uint64_t sh_scratch_bytes = 0;
    bool force_on = false;
};

struct MtpArenaLayout {
    int64_t window = 0;
    int64_t cap = 0;
    int64_t ring = -1;
    uint64_t total_bytes = 0;

    uint64_t mapped_tok_bytes = 0;
    uint64_t mapped_step_bytes = 0;
    uint64_t mapped_pos_bytes = 0;
    uint64_t mapped_row_bytes = 0;
    uint64_t mapped_out_bytes = 0;
    uint64_t mapped_prob_bytes = 0;
    uint64_t mapped_force_bytes = 0;

    uint64_t off_tok = 0;
    uint64_t off_step = 0;
    uint64_t off_pos = 0;
    uint64_t off_row = 0;
    uint64_t off_ident = 0;
    uint64_t off_Rin = 0;
    uint64_t off_R = 0;
    uint64_t off_emb = 0;
    uint64_t off_en = 0;
    uint64_t off_e2 = 0;
    uint64_t off_hn = 0;
    uint64_t off_h2 = 0;
    uint64_t off_mixed = 0;
    uint64_t off_inj = 0;
    uint64_t off_inj2 = 0;
    uint64_t off_lo = 0;
    uint64_t off_rs = 0;
    uint64_t off_bo = 0;
    uint64_t off_xn = 0;
    uint64_t off_xq = 0;
    uint64_t off_qfull = 0;
    uint64_t off_qcur = 0;
    uint64_t off_kcur = 0;
    uint64_t off_vcur = 0;
    uint64_t off_attn = 0;
    uint64_t off_attn32 = 0;
    uint64_t off_attn_scratch = 0;
    uint64_t off_logits = 0;
    uint64_t off_w = 0;
    uint64_t off_ids = 0;
    uint64_t off_shared = 0;
    uint64_t off_parts = 0;
    uint64_t off_y = 0;
    uint64_t off_sample = 0;
    uint64_t off_gr_mem = 0;
    uint64_t off_hit_slot = 0;
    uint64_t off_hit_dst = 0;
    uint64_t off_hit_count = 0;
    uint64_t off_grp_ptr = 0;
    uint64_t off_grp_start = 0;
    uint64_t off_grp_counts = 0;
    uint64_t off_hit_xq = 0;
    uint64_t off_hit_xs = 0;
    uint64_t off_hit_scratch = 0;
    uint64_t off_sh_scratch = 0;
    uint64_t off_x_bf16 = 0;
    uint64_t off_out_ids = 0;
    uint64_t off_probs = 0;
    uint64_t off_dummy_inj = 0;
};

struct MtpArenaPtrs {
    int32_t* tok = nullptr;
    int32_t* step = nullptr;
    int32_t* pos = nullptr;
    int32_t* row = nullptr;
    int32_t* ident = nullptr;
    float* Rin = nullptr;
    float* R = nullptr;
    float* emb = nullptr;
    float* en = nullptr;
    float* e2 = nullptr;
    float* hn = nullptr;
    float* h2 = nullptr;
    float* mixed = nullptr;
    float* inj = nullptr;
    float* inj2 = nullptr;
    float* lo = nullptr;
    float* rs = nullptr;
    float* bo = nullptr;
    float* xn = nullptr;
    uint8_t* xq = nullptr;
    float* qfull = nullptr;
    float* qcur = nullptr;
    float* kcur = nullptr;
    float* vcur = nullptr;
    float* attn = nullptr;
    float* attn32 = nullptr;
    float* attn_scratch = nullptr;
    float* logits = nullptr;
    float* w = nullptr;
    int32_t* ids = nullptr;
    float* shared = nullptr;
    float* parts = nullptr;
    float* y = nullptr;
    float* sample = nullptr;
    uint8_t* gr_mem = nullptr;
    int32_t* hit_slot = nullptr;
    int32_t* hit_dst = nullptr;
    int32_t* hit_count = nullptr;
    unsigned long long* grp_ptr = nullptr;
    int32_t* grp_start = nullptr;
    int32_t* grp_counts = nullptr;
    uint8_t* hit_xq = nullptr;
    float* hit_xs = nullptr;
    uint8_t* hit_scratch = nullptr;
    float* sh_scratch = nullptr;
    uint16_t* x_bf16 = nullptr;
    int32_t* out_ids = nullptr;
    float* probs = nullptr;
    float* dummy_inj = nullptr;
};

inline MtpArenaLayout compute_mtp_arena_layout(const MtpArenaConfig& cfg) {
    MtpArenaLayout L{};
    L.window = (cfg.window > 0 && cfg.window < cfg.max_cells) ? cfg.window : 0;
    L.cap = compute_kv_window_cap(cfg.window, cfg.max_cells);
    L.ring = compute_kv_ring_len(cfg.window, cfg.max_cells, cfg.max_t);

    const uint64_t T = static_cast<uint64_t>(cfg.max_t);
    const uint64_t N = static_cast<uint64_t>(cfg.n_embd);
    const uint64_t HC = static_cast<uint64_t>(cfg.hc);
    const uint64_t K = static_cast<uint64_t>(cfg.k);
    const uint64_t NH = static_cast<uint64_t>(cfg.n_head);
    const uint64_t HD = static_cast<uint64_t>(cfg.head_dim);
    const uint64_t NKV = static_cast<uint64_t>(cfg.n_head_kv);
    const uint64_t R2 = 2 * T;

    L.mapped_tok_bytes = T * 4 + 64;
    L.mapped_step_bytes = R2 * 4 * 4 + 64;
    L.mapped_pos_bytes = R2 * NH * 4 + 64;
    L.mapped_row_bytes = 64;
    L.mapped_out_bytes = T * 4 + 64;
    L.mapped_prob_bytes = T * 4 + 64;
    L.mapped_force_bytes = cfg.force_on ? 64 : 0;

    MtpBump b;
    L.off_tok = b.take_off<int32_t>(T);
    L.off_step = b.take_off<int32_t>(R2 * 4);
    L.off_pos = b.take_off<int32_t>(R2 * NH);
    L.off_row = b.take_off<int32_t>(4);
    L.off_ident = b.take_off<int32_t>(T * static_cast<uint64_t>(L.cap));
    L.off_Rin = b.take_off<float>(T * HC * N);
    L.off_R = b.take_off<float>(T * HC * N);
    L.off_emb = b.take_off<float>(T * N);
    L.off_en = b.take_off<float>(T * N);
    L.off_e2 = b.take_off<float>(T * N);
    L.off_hn = b.take_off<float>(T * HC * N);
    L.off_h2 = b.take_off<float>(T * HC * N);
    L.off_mixed = b.take_off<float>(T * N);
    L.off_inj = b.take_off<float>(T * HC);
    L.off_inj2 = b.take_off<float>(T * HC);
    L.off_lo = b.take_off<float>(T * static_cast<uint64_t>(cfg.hc_lr));
    L.off_rs = b.take_off<float>(T * HC);
    L.off_bo = b.take_off<float>(T * N);
    L.off_xn = b.take_off<float>(T * HC * N);
    L.off_xq = b.take_off<uint8_t>(cfg.xq_bytes);
    L.off_qfull = b.take_off<float>(T * NH * 2 * HD);
    L.off_qcur = b.take_off<float>(T * NH * HD);
    L.off_kcur = b.take_off<float>(T * NKV * HD);
    L.off_vcur = b.take_off<float>(T * NKV * HD);
    L.off_attn = b.take_off<float>(T * NH * HD);
    L.off_attn32 = b.take_off<float>(T * NH * HD);
    L.off_attn_scratch = b.take_off<float>(static_cast<uint64_t>(cfg.attn_scratch_floats));
    L.off_logits = b.take_off<float>(T * static_cast<uint64_t>(cfg.n_expert));
    L.off_w = b.take_off<float>(T * K);
    L.off_ids = b.take_off<int32_t>(T * K);
    L.off_shared = b.take_off<float>(T * N);
    L.off_parts = b.take_off<float>(T * K * N);
    L.off_y = b.take_off<float>(T * N);
    L.off_sample = b.take_off<float>(T * N);
    L.off_gr_mem = b.take_off<uint8_t>(cfg.gr_workspace_bytes);
    L.off_hit_slot = b.take_off<int32_t>(T * K);
    L.off_hit_dst = b.take_off<int32_t>(T * K);
    L.off_hit_count = b.take_off<int32_t>(4);
    L.off_grp_ptr = b.take_off<unsigned long long>(T * K);
    L.off_grp_start = b.take_off<int32_t>(T * K + 1);
    L.off_grp_counts = b.take_off<int32_t>(4);
    L.off_hit_xq = b.take_off<uint8_t>(T * (N / 32) * 34);
    L.off_hit_xs = b.take_off<float>(T * (N / 32));
    L.off_hit_scratch = b.take_off<uint8_t>(cfg.hit_scratch_bytes);
    L.off_sh_scratch = b.take_off<uint8_t>(cfg.sh_scratch_bytes);
    L.off_x_bf16 = b.take_off<uint16_t>(N);
    L.off_out_ids = b.take_off<int32_t>(T + 4);
    L.off_probs = b.take_off<float>(T + 4);
    L.off_dummy_inj = b.take_off<float>(HC);
    L.total_bytes = b.used;
    return L;
}

inline void bind_mtp_arena_ptrs(const MtpArenaLayout& L, void* arena_base, MtpArenaPtrs& p) {
    uint8_t* const base = static_cast<uint8_t*>(arena_base);
    if (base == nullptr) {
        p = MtpArenaPtrs{};
        return;
    }
    p.tok = reinterpret_cast<int32_t*>(base + L.off_tok);
    p.step = reinterpret_cast<int32_t*>(base + L.off_step);
    p.pos = reinterpret_cast<int32_t*>(base + L.off_pos);
    p.row = reinterpret_cast<int32_t*>(base + L.off_row);
    p.ident = reinterpret_cast<int32_t*>(base + L.off_ident);
    p.Rin = reinterpret_cast<float*>(base + L.off_Rin);
    p.R = reinterpret_cast<float*>(base + L.off_R);
    p.emb = reinterpret_cast<float*>(base + L.off_emb);
    p.en = reinterpret_cast<float*>(base + L.off_en);
    p.e2 = reinterpret_cast<float*>(base + L.off_e2);
    p.hn = reinterpret_cast<float*>(base + L.off_hn);
    p.h2 = reinterpret_cast<float*>(base + L.off_h2);
    p.mixed = reinterpret_cast<float*>(base + L.off_mixed);
    p.inj = reinterpret_cast<float*>(base + L.off_inj);
    p.inj2 = reinterpret_cast<float*>(base + L.off_inj2);
    p.lo = reinterpret_cast<float*>(base + L.off_lo);
    p.rs = reinterpret_cast<float*>(base + L.off_rs);
    p.bo = reinterpret_cast<float*>(base + L.off_bo);
    p.xn = reinterpret_cast<float*>(base + L.off_xn);
    p.xq = base + L.off_xq;
    p.qfull = reinterpret_cast<float*>(base + L.off_qfull);
    p.qcur = reinterpret_cast<float*>(base + L.off_qcur);
    p.kcur = reinterpret_cast<float*>(base + L.off_kcur);
    p.vcur = reinterpret_cast<float*>(base + L.off_vcur);
    p.attn = reinterpret_cast<float*>(base + L.off_attn);
    p.attn32 = reinterpret_cast<float*>(base + L.off_attn32);
    p.attn_scratch = reinterpret_cast<float*>(base + L.off_attn_scratch);
    p.logits = reinterpret_cast<float*>(base + L.off_logits);
    p.w = reinterpret_cast<float*>(base + L.off_w);
    p.ids = reinterpret_cast<int32_t*>(base + L.off_ids);
    p.shared = reinterpret_cast<float*>(base + L.off_shared);
    p.parts = reinterpret_cast<float*>(base + L.off_parts);
    p.y = reinterpret_cast<float*>(base + L.off_y);
    p.sample = reinterpret_cast<float*>(base + L.off_sample);
    p.gr_mem = base + L.off_gr_mem;
    p.hit_slot = reinterpret_cast<int32_t*>(base + L.off_hit_slot);
    p.hit_dst = reinterpret_cast<int32_t*>(base + L.off_hit_dst);
    p.hit_count = reinterpret_cast<int32_t*>(base + L.off_hit_count);
    p.grp_ptr = reinterpret_cast<unsigned long long*>(base + L.off_grp_ptr);
    p.grp_start = reinterpret_cast<int32_t*>(base + L.off_grp_start);
    p.grp_counts = reinterpret_cast<int32_t*>(base + L.off_grp_counts);
    p.hit_xq = base + L.off_hit_xq;
    p.hit_xs = reinterpret_cast<float*>(base + L.off_hit_xs);
    p.hit_scratch = base + L.off_hit_scratch;
    p.sh_scratch = reinterpret_cast<float*>(base + L.off_sh_scratch);
    p.x_bf16 = reinterpret_cast<uint16_t*>(base + L.off_x_bf16);
    p.out_ids = reinterpret_cast<int32_t*>(base + L.off_out_ids);
    p.probs = reinterpret_cast<float*>(base + L.off_probs);
    p.dummy_inj = reinterpret_cast<float*>(base + L.off_dummy_inj);
}

struct BindBytesInput {
    uint64_t head_row_bytes = 0;
    int64_t n_vocab = 0;
    int max_t = 0;
    bool has_head_logits = false;
    bool has_dhead = false;
    bool owns_draft_head = false;
    bool full_head = false;
    bool coupled_draft = false;
    bool has_cparams = false;
    int64_t coupled_hist_cap = 0;
    uint64_t coupled_scratch_bytes = 0;
    uint64_t draft_vocab_file_bytes = 0;
};

inline uint64_t estimate_bind_bytes(const BindBytesInput& in) {
    uint64_t bytes = in.has_head_logits
        ? 0ull
        : static_cast<uint64_t>(in.max_t) * static_cast<uint64_t>(in.n_vocab) * sizeof(float);
    if (!in.has_dhead && in.owns_draft_head && !in.full_head) {
        const uint64_t sz = in.draft_vocab_file_bytes;
        if (sz >= 4 && (sz % 4) == 0) {
            bytes += (sz / 4) * in.head_row_bytes + sz;
        }
    }
    if (in.coupled_draft && !in.has_cparams) {
        bytes += static_cast<uint64_t>(in.n_vocab) * 4 +
                 static_cast<uint64_t>(in.coupled_hist_cap + in.max_t) * 4 +
                 in.coupled_scratch_bytes + 4096ull;
    }
    return bytes;
}

inline uint64_t estimate_bind_bytes(BindBytesInput in, const std::string& draft_vocab_path) {
    if (in.draft_vocab_file_bytes == 0 && !in.has_dhead && in.owns_draft_head && !in.full_head) {
        if (std::FILE* f = std::fopen(draft_vocab_path.c_str(), "rb")) {
            if (detail::seek64(f, 0, SEEK_END) == 0) {
                const int64_t sz = detail::tell64(f);
                if (sz >= 4 && (sz % 4) == 0) {
                    in.draft_vocab_file_bytes = static_cast<uint64_t>(sz);
                }
            }
            std::fclose(f);
        }
    }
    return estimate_bind_bytes(in);
}

// -----------------------------------------------------------------------------
// Draft vocab, inverse table, OOM hint, CPU top-2 diagnostic
// -----------------------------------------------------------------------------

inline bool load_draft_vocab_file(const std::string& path, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "mtp: cannot open draft_vocab.bin";
        return false;
    }
    struct Closer {
        std::FILE* fp;
        ~Closer() {
            if (fp != nullptr) std::fclose(fp);
        }
    } closer{f};

    if (detail::seek64(f, 0, SEEK_END) != 0) {
        err = "mtp: cannot seek draft_vocab.bin";
        return false;
    }
    const int64_t size = detail::tell64(f);
    if (size < 4 || (size % 4) != 0) {
        err = "mtp: bad draft_vocab.bin size";
        return false;
    }
    if (detail::seek64(f, 0, SEEK_SET) != 0) {
        err = "mtp: cannot rewind draft_vocab.bin";
        return false;
    }
    out.resize(static_cast<size_t>(size / 4));
    if (std::fread(out.data(), sizeof(int32_t), out.size(), f) != out.size()) {
        out.clear();
        err = "mtp: truncated draft_vocab.bin";
        return false;
    }
    return true;
}

inline std::vector<int32_t> build_draft_vocab_inverse(const int32_t* dvocab, size_t n_dvocab, int64_t n_vocab) {
    if (n_vocab <= 0) return {};
    std::vector<int32_t> inv(static_cast<size_t>(n_vocab), -1);
    if (dvocab == nullptr) return inv;
    for (size_t i = 0; i < n_dvocab; ++i) {
        const int32_t tok = dvocab[i];
        if (tok >= 0 && static_cast<int64_t>(tok) < n_vocab && inv[static_cast<size_t>(tok)] < 0) {
            inv[static_cast<size_t>(tok)] = static_cast<int32_t>(i);
        }
    }
    return inv;
}

inline std::vector<int32_t> build_draft_vocab_inverse(const std::vector<int32_t>& dvocab, int64_t n_vocab) {
    return build_draft_vocab_inverse(dvocab.data(), dvocab.size(), n_vocab);
}

inline std::string format_draft_head_hint(int64_t n_tokens, int64_t row_bytes, bool have_free, size_t free_bytes) {
    auto mib = [&](int64_t n) {
        return static_cast<double>(n * row_bytes) / 1048576.0;
    };
    std::string free_s;
    if (have_free) {
        char b[64];
        std::snprintf(b, sizeof(b), " and %.0f MiB is free", static_cast<double>(free_bytes) / 1048576.0);
        free_s = b;
    }
    std::string msg;
    {
        char b[256];
        std::snprintf(b, sizeof(b),
                      "mtp: the draft head over %lld tokens needs %.0f MiB of VRAM%s.\n",
                      static_cast<long long>(n_tokens), mib(n_tokens), free_s.c_str());
        msg += b;
    }
    struct Subset {
        const char* name;
        int64_t tokens;
        const char* what;
    };
    constexpr std::array<Subset, 2> kSmaller = {{
        {"cyrillic", 58963, "English, code and the Cyrillic script"},
        {"en", 40525, "English and code"}
    }};
    std::string opts;
    for (const Subset& s : kSmaller) {
        if (s.tokens < n_tokens) {
            char b[160];
            std::snprintf(b, sizeof(b), "%s--draft-vocab %s (%s, ~%.0f MiB)",
                          opts.empty() ? "" : " or ", s.name, s.what, mib(s.tokens));
            opts += b;
        }
    }
    if (!opts.empty()) {
        msg += "mtp: hint: a smaller draft vocabulary needs less VRAM: ";
        msg += opts;
        msg += ". Run ./setup.sh once with it (./setup.sh --draft-vocab en) and the model keeps it "
               "(\"draft_vocab\" in its xestrata-*.json config); or a smaller --context in setup.\n";
    } else {
        msg += "mtp: hint: try a smaller --context in setup.\n";
    }
    return msg;
}

inline std::pair<int64_t, int64_t> find_top2_indices_cpu(const float* logits, int64_t nv) {
    if (logits == nullptr || nv <= 0) return {-1, -1};
    int64_t b1 = -1;
    int64_t b2 = -1;
    for (int64_t i = 0; i < nv; ++i) {
        const float v = logits[i];
        if (b1 < 0 || v > logits[b1]) {
            b2 = b1;
            b1 = i;
        } else if (b2 < 0 || v > logits[b2]) {
            b2 = i;
        }
    }
    return {b1, b2};
}

inline int32_t find_top2_cpu(const float* logits, int64_t nv, const int32_t* dvocab = nullptr) {
    const auto [b1, b2] = find_top2_indices_cpu(logits, nv);
    (void) b1;
    if (b2 < 0) return -1;
    return dvocab != nullptr ? dvocab[b2] : static_cast<int32_t>(b2);
}

// -----------------------------------------------------------------------------
// Unified step/pos record builder for prefill & draft host staging
// -----------------------------------------------------------------------------

inline void fill_step_pos_records(int64_t cell0,
                                  int64_t n,
                                  int64_t n_head,
                                  int32_t* step,
                                  int32_t* pos,
                                  const int32_t* next_tokens = nullptr,
                                  int32_t* tok = nullptr,
                                  int64_t pos_delta = 0) {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t cell = cell0 + i;
        if (tok != nullptr && next_tokens != nullptr) {
            tok[i] = next_tokens[i];
        }
        if (step != nullptr) {
            step[i * 4 + 0] = static_cast<int32_t>(cell);
            step[i * 4 + 1] = static_cast<int32_t>(cell + 1);
            step[i * 4 + 2] = static_cast<int32_t>((cell + 1) / 4);
            step[i * 4 + 3] = static_cast<int32_t>(cell + 1);
        }
        if (pos != nullptr) {
            const int32_t p = static_cast<int32_t>(cell + pos_delta);
            for (int64_t h = 0; h < n_head; ++h) {
                pos[i * n_head + h] = p;
            }
        }
    }
}

}  // namespace archi_own::mtp_planner_b70
