// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/conv_checkpoint_b70.hpp - ArcHitecture M7-4 (B3): the conversation cache's host planning, taken out of
// src/program/generate.cpp.  Header only, C++20, no GPU, no strata/ include (the checkpoint and picture-key types are
// template parameters: the engine passes strata::core::ConversationCheckpoint / ConversationImageKey).
//
//   * ConvCheckpointManager<Ck>   keep_checkpoint (tail replacement, LRU / spread retention), checkpoint_at (the existing
//                                 one is touched, else saved: assembled from a split's parts, staged for later, or copied
//                                 now) and finish_staged.  It holds REFERENCES to the engine's `checks`, LRU clock and tail
//                                 length (other code reads them), and a by-value ConvCkptOps<Ck> for what touches the GPU.
//   * resume search               longest-prefix choice between the live session, the checkpoints and an idle batch slot
//                                 (select_resume / select_slot_source), the picture-mismatch note (#2228), and which of
//                                 the RAM-parked / on-disk / borrowed sources wins (incoming_*).  Ties go to the FIRST
//                                 candidate seen of a length (a later one must be strictly longer), exactly as before.
//   * park budget                 park_gain_ok, park_admit (the RAM-floor admission loop: evict the oldest parked
//                                 conversation until the snapshot fits, or none is left)
//   * SessionIdentityMemo         the model and config fingerprints, each computed once
//   * disk_fingerprint            the --conversation-save fingerprint string
//
// No mutable static state; nothing is stored by pointer except the engine-owned references named above.
#pragma once

#include "runtime/serve_loop_b70.hpp"   // CheckpointMeta, VictimRules, PromptCutPlanner (own, MIT)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::conv_ckpt_b70 {

/// The pictures of a request that start before token L (the checkpoint of L tokens holds those).
template <class Img>
std::vector<Img> imgs_below(const std::vector<Img>& all, int64_t L) {
    std::vector<Img> v;
    for (const Img& k : all) if (k.start < L) v.push_back(k);
    return v;
}

// ---- the retention ---------------------------------------------------------------------------------------------------------

struct ConvCkptConfig {
    int prompt_cache = 0;            ///< --prompt-cache: the checkpoints kept
    bool spread = false;             ///< --prompt-cache-spread
    archi_own::serve_loop_b70::VictimRules rules;   ///< the victim rules (copied)
};

/// What touches the GPU or the engine's streams.  Every member takes `ctx`; the table is copied into the manager.
template <class Ck>
struct ConvCkptOps {
    void* ctx = nullptr;
    int n_stages = 0;                                                       ///< later stages of a layer split (0: one GPU)
    bool staging_ready = false;                                             ///< a pinned staging buffer and stream exist
    bool (*save_main)(void* ctx, Ck& c) = nullptr;                          ///< device sync + the first session's state
    bool (*save_stage)(void* ctx, int stage, Ck& part) = nullptr;           ///< a later stage's part (part.ids is set)
    bool (*stage_save)(void* ctx, int64_t L, std::string& e) = nullptr;     ///< device sync + copy to the staging buffer
    bool (*unstage)(void* ctx, Ck& c, std::string& e) = nullptr;            ///< the staged copy into RAM
};

template <class Ck>
class ConvCheckpointManager {
public:
    ConvCheckpointManager(std::vector<Ck>& checks, uint64_t& clock, int64_t& tail_len, const ConvCkptConfig& cfg,
                          const ConvCkptOps<Ck>& ops)
        : checks_(checks), clock_(clock), tail_len_(tail_len), cfg_(cfg), ops_(ops) {}

    /// `c` into the checkpoints: the tail kind replaces the previous one, and the least recently used leaves past
    /// --prompt-cache.
    void keep_checkpoint(Ck&& c, int64_t L, bool as_tail) {
        c.used = ++clock_;
        if (as_tail) {   // only one tail checkpoint stays alive: the previous request's goes
            const int64_t old_tail = tail_len_;
            checks_.erase(std::remove_if(checks_.begin(), checks_.end(), [&](const Ck& k) {
                              return old_tail >= 0 && (int64_t) k.ids.size() == old_tail;
                          }), checks_.end());
            tail_len_ = L;
        } else if (L == tail_len_) {
            tail_len_ = -1;   // the flagged tail was dropped and a normal checkpoint takes its length
        }
        checks_.push_back(std::move(c));
        while ((int) checks_.size() > cfg_.prompt_cache) {
            const size_t n = checks_.size();
            std::vector<archi_own::serve_loop_b70::CheckpointMeta> metas(n);
            for (size_t i = 0; i < n; ++i) metas[i] = {(int64_t) checks_[i].ids.size(), checks_[i].used, checks_[i].pinned};
            const size_t victim = archi_own::serve_loop_b70::PromptCutPlanner::pick_victim(
                metas.data(), n, cfg_.prompt_cache, tail_len_, cfg_.spread, cfg_.rules);
            checks_.erase(checks_.begin() + (std::ptrdiff_t) victim);
        }
    }

    /// A checkpoint of the state after `cur[0, L)`; false only when the copy itself failed.  `parts`: the stages' states
    /// saved at L (a split's mid-prompt checkpoint); without, they are read now (everything is at L).  `stage`: copy to the
    /// staging buffer now and into RAM after the reply (finish_staged).
    template <class Cur, class Img>
    bool checkpoint_at(int64_t L, const Cur& cur, const std::vector<Img>& req_imgs, std::vector<Ck>* parts = nullptr,
                       bool as_tail = false, bool stage = false) {
        if (cfg_.prompt_cache <= 0 || L < 1) return true;
        for (Ck& c : checks_)
            if ((int64_t) c.ids.size() == L) {
                c.used = ++clock_;
                if (!as_tail && L == tail_len_) tail_len_ = -1;   // a periodic one lands here: a normal item now
                return true;
            }
        Ck c;
        c.ids.assign(cur.begin(), cur.begin() + L);
        c.imgs = imgs_below(req_imgs, L);
        if (parts != nullptr) {
            if (parts->size() != (size_t) ops_.n_stages + 1) return false;
            c.gdn = std::move((*parts)[0].gdn);
            c.ple = std::move((*parts)[0].ple);
            c.tails = std::move((*parts)[0].tails);
            c.dead = std::move((*parts)[0].dead);
            c.block_pos = std::move((*parts)[0].block_pos);
            for (size_t i = 1; i < parts->size(); ++i) c.stage_parts.push_back(std::move((*parts)[i]));
        } else if (stage && ops_.staging_ready && ops_.n_stages == 0 && staged_len_ < 0) {
            std::string e;
            if (!ops_.stage_save(ops_.ctx, L, e)) {
                std::fprintf(stderr, "architec serve: checkpoint stage: %s\n", e.c_str());
                return false;
            }
            staged_ = std::move(c);
            staged_len_ = L;
            staged_tail_ = as_tail;
            return true;
        } else {
            if (!ops_.save_main(ops_.ctx, c)) return false;
            for (int i = 0; i < ops_.n_stages; ++i) {   // a layer split's later stages: their sessions' part
                Ck part;
                part.ids = c.ids;
                if (!ops_.save_stage(ops_.ctx, i, part)) return false;
                c.stage_parts.push_back(std::move(part));
            }
        }
        keep_checkpoint(std::move(c), L, as_tail);
        return true;
    }

    /// The staged checkpoint into RAM and the checkpoints (after the reply that it did not delay).
    bool finish_staged() {
        if (staged_len_ < 0) return true;
        std::string e;
        const bool ok = ops_.unstage(ops_.ctx, staged_, e);
        if (ok) keep_checkpoint(std::move(staged_), staged_len_, staged_tail_);
        else std::fprintf(stderr, "architec serve: checkpoint unstage: %s\n", e.c_str());
        staged_ = Ck{};
        staged_len_ = -1;
        return ok;
    }

    int64_t staged_len() const { return staged_len_; }

private:
    std::vector<Ck>& checks_;
    uint64_t& clock_;
    int64_t& tail_len_;
    ConvCkptConfig cfg_;       // copies: nothing points at a temporary
    ConvCkptOps<Ck> ops_;
    Ck staged_{};              // a staged checkpoint (see staging_ready): its tokens, and whether it is the tail kind
    int64_t staged_len_ = -1;  // -1 when none is staged
    bool staged_tail_ = false;
};

// ---- the longest-prefix search -------------------------------------------------------------------------------------------

/// `pre` (with its pictures) is exactly the start of the request: at most n - 1 tokens of it (the last token is always the
/// first window), the same tokens, the same pictures.
template <class Pre, class Ids, class Img>
bool starts_with(const Pre& pre, const std::vector<Img>& pre_imgs, const Ids& ids, int64_t n, const std::vector<Img>& req_imgs) {
    const int64_t L = (int64_t) pre.size();
    return archi_own::serve_loop_b70::PromptCutPlanner::prefix_len_ok(L, n) &&
           archi_own::serve_loop_b70::PromptCutPlanner::prefix_equal(pre, ids, L) && imgs_below(req_imgs, L) == pre_imgs;
}

struct ResumeChoice {
    int64_t resume = 0;
    bool from_live = false;
};

/// The live session, then each checkpoint in order: a checkpoint replaces the choice only when strictly longer.  Nothing
/// is reused when the control vector differs from the one the cache was read with.
template <class Ck, class Ids, class Img>
ResumeChoice select_resume(bool prompt_cache_on, bool cvec_matches, bool live_ok, const std::vector<int32_t>& live,
                           const std::vector<Img>& live_imgs, const std::vector<Ck>& checks, const Ids& ids, int64_t n,
                           const std::vector<Img>& req_imgs) {
    ResumeChoice r;
    if (!(prompt_cache_on && cvec_matches)) return r;
    if (live_ok && starts_with(live, live_imgs, ids, n, req_imgs)) { r.resume = (int64_t) live.size(); r.from_live = true; }
    for (const Ck& c : checks)
        if ((int64_t) c.ids.size() > r.resume && starts_with(c.ids, c.imgs, ids, n, req_imgs)) {
            r.resume = (int64_t) c.ids.size();
            r.from_live = false;
        }
    return r;
}

template <class Ck>
struct SlotChoice {
    int source = -1;                 ///< the batch slot to copy back, -1: none
    int64_t tokens = 0;
    const Ck* checkpoint = nullptr;  ///< the slot's checkpoint the prompt continues from (null: the slot's end)
};

/// --batch: an idle slot that holds the start of this prompt (the conversation it served last) is a source too.  A slot
/// is considered in index order, its own end first and then its checkpoints; each replaces the choice only when strictly
/// longer than both `resume` and the best slot so far.  `Slots`: indexable, elements with active, cached, cvec, ids, checks.
template <class Ck, class Slots, class Ids, class Img>
SlotChoice<Ck> select_slot_source(bool allowed, int64_t resume, bool want_cvec, const Slots& bs, const Ids& ids, int64_t n,
                                  const std::vector<Img>& req_imgs) {
    SlotChoice<Ck> r;
    if (!allowed) return r;
    for (int b = 0; b < (int) bs.size(); ++b) {
        const auto& sl = bs[(size_t) b];
        if (sl.active || !sl.cached || sl.cvec != want_cvec) continue;
        if ((int64_t) sl.ids.size() > std::max(resume, r.tokens) && starts_with(sl.ids, std::vector<Img>{}, ids, n, req_imgs)) {
            r.source = b;
            r.tokens = (int64_t) sl.ids.size();
            r.checkpoint = nullptr;
        }
        for (const Ck& c : sl.checks)
            if ((int64_t) c.ids.size() > std::max(resume, r.tokens) && starts_with(c.ids, c.imgs, ids, n, req_imgs)) {
                r.source = b;
                r.tokens = (int64_t) c.ids.size();
                r.checkpoint = &c;
            }
    }
    return r;
}

/// #2228: a checkpoint or the live state whose TOKENS this prompt starts with, deeper than what is reused, but whose
/// pictures differ.  `deep` = its length (0: none), `picture` = the 1-based index of the first picture that differs and
/// `at` its token (-1 when the request has fewer pictures there).
struct ImageMismatch {
    int64_t deep = 0;
    size_t picture = 0;
    int64_t at = -1;
};

template <class Ck, class Ids, class Img>
ImageMismatch find_image_mismatch(int64_t resume, bool live_ok, const std::vector<int32_t>& live,
                                  const std::vector<Img>& live_imgs, const std::vector<Ck>& checks, const Ids& ids, int64_t n,
                                  const std::vector<Img>& req_imgs) {
    ImageMismatch m;
    const std::vector<Img>* deep_imgs = nullptr;
    auto tokens_match = [&](const std::vector<int32_t>& pre) {
        const int64_t L = (int64_t) pre.size();
        return archi_own::serve_loop_b70::PromptCutPlanner::prefix_len_ok(L, n) &&
               archi_own::serve_loop_b70::PromptCutPlanner::prefix_equal(pre, ids, L);
    };
    auto consider = [&](const std::vector<int32_t>& pre, const std::vector<Img>& pre_imgs) {
        if ((int64_t) pre.size() > std::max(m.deep, resume) && tokens_match(pre) &&
            imgs_below(req_imgs, (int64_t) pre.size()) != pre_imgs) {
            m.deep = (int64_t) pre.size();
            deep_imgs = &pre_imgs;
        }
    };
    if (live_ok) consider(live, live_imgs);
    for (const Ck& c : checks) consider(c.ids, c.imgs);
    if (deep_imgs != nullptr) {
        const std::vector<Img> now = imgs_below(req_imgs, m.deep);
        size_t k = 0;
        while (k < now.size() && k < deep_imgs->size() && now[k] == (*deep_imgs)[k]) ++k;
        m.picture = k + 1;
        m.at = k < now.size() ? (int64_t) now[k].start : -1;
    }
    return m;
}

/// A file goes further than the live session, a slot and every parked conversation (strictly longer than each).
inline bool disk_wins(int64_t saved_tokens, int64_t resume, int64_t slot_tokens, int64_t parked_tokens) {
    return saved_tokens > std::max(resume, slot_tokens) && saved_tokens > parked_tokens;
}
/// A parked conversation goes further than the live session and a slot.
inline bool parked_wins(int64_t parked_tokens, int64_t resume, int64_t slot_tokens) {
    return parked_tokens > std::max(resume, slot_tokens);
}
/// A checkpoint inside ANOTHER parked conversation is borrowed (a layer split never borrows; a file already read wins).
/// `donor_borrowable` is asked only when everything before it holds (it may look at the cache entry of the parked match).
template <class F>
bool borrow_wanted(bool multi_gpu, bool have_incoming, int64_t parked_tokens, int64_t resume, int64_t slot_tokens,
                   F&& donor_borrowable) {
    return !multi_gpu && !have_incoming && parked_wins(parked_tokens, resume, slot_tokens) && donor_borrowable();
}

// ---- parking -----------------------------------------------------------------------------------------------------------------

/// --conversation-cache-park-gain N: a park that would supersede the entry parked for this conversation `held` tokens ago
/// is skipped unless the conversation advanced N tokens since.  N <= 0 parks every turn.
inline bool park_gain_ok(int64_t gain, size_t held, int64_t live_tokens) {
    return gain <= 0 || held == 0 || live_tokens >= (int64_t) held + gain;
}

struct ParkAdmitOps {
    void* ctx = nullptr;
    bool (*admit)(void* ctx) = nullptr;          ///< the snapshot fits beside the RAM floor
    size_t (*cache_size)(void* ctx) = nullptr;   ///< conversations parked
    size_t (*cache_slots)(void* ctx) = nullptr;
    /// Evicts the least recently active one and, when it did, writes the pushed-out images (--conversation-save).
    bool (*evict_oldest)(void* ctx) = nullptr;
};

struct ParkAdmit {
    bool admitted = false;
    size_t freed = 0;   ///< parked conversations evicted to make room
};

/// The physical-RAM gate: evict the least recently active parked conversation until the snapshot fits, or until none is
/// left (at most one eviction per slot).
inline ParkAdmit park_admit(const ParkAdmitOps& ops) {
    ParkAdmit r;
    while (!ops.admit(ops.ctx) && ops.cache_size(ops.ctx) > 0 && r.freed < ops.cache_slots(ops.ctx) && ops.evict_oldest(ops.ctx))
        ++r.freed;
    r.admitted = ops.admit(ops.ctx);
    return r;
}

// ---- identity ---------------------------------------------------------------------------------------------------------------

/// The model and config fingerprints of a session file, each computed on first use and kept.
template <class Id>
class SessionIdentityMemo {
public:
    struct Ops {
        void* ctx = nullptr;
        /// false: failed (e filled).  `next_file` announces each blocking file read.
        bool (*model)(void* ctx, uint64_t& out, std::string& e, const std::function<void()>& next_file) = nullptr;
        uint64_t (*config)(void* ctx) = nullptr;
    };
    explicit SessionIdentityMemo(const Ops& ops) : ops_(ops) {}

    bool resolve(Id& id, std::string& e, const std::function<void()>& next_file) {
        if (!model_fp_) {
            uint64_t fp = 0;
            if (!ops_.model(ops_.ctx, fp, e, next_file)) return false;
            model_fp_ = fp;
        }
        if (!config_fp_) config_fp_ = ops_.config(ops_.ctx);
        id.model = *model_fp_;
        id.config = *config_fp_;
        return true;
    }

private:
    Ops ops_;
    std::optional<uint64_t> model_fp_, config_fp_;
};

struct DiskFingerprintEntry {
    std::string key, identity;
    bool has_scale = false;
    double scale = 0.0;
};

struct DiskFingerprintInput {
    std::string engine;
    std::vector<DiskFingerprintEntry> entries;   ///< pack, native, ple, embd, head, dense..., mtp, cvec...
    std::string kv, rot;
    int64_t max_context = 0, mtp_window = 0, turn_token = 0;
    int no_ple = 0;
    std::string cvec_summary;
    std::vector<int64_t> split_at;               ///< a layer split's boundaries (empty: one GPU)
};

/// What --conversation-save binds a file to: a file is used only by an engine with the same model files, engine version
/// and settings its state depends on.
inline std::string disk_fingerprint(const DiskFingerprintInput& in) {
    std::string fp = "engine=" + in.engine;
    for (const DiskFingerprintEntry& e : in.entries) {
        fp += "\n" + e.key + "=" + e.identity;
        if (e.has_scale) fp += " scale=" + std::to_string(e.scale);
    }
    fp += "\nkv=" + in.kv + " rot=" + in.rot + " max_context=" + std::to_string(in.max_context) +
          " mtp_window=" + std::to_string(in.mtp_window) + " turn_token=" + std::to_string(in.turn_token) +
          " no_ple=" + std::to_string(in.no_ple) + " cvec=" + in.cvec_summary;
    if (!in.split_at.empty()) {   // a layer split's files hold each GPU's state: read only by the same split
        fp += "\nsplit=";
        for (const int64_t k : in.split_at) fp += std::to_string(k) + ",";
    }
    return fp;
}

}  // namespace archi_own::conv_ckpt_b70
