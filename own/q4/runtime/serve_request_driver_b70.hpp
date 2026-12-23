// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/serve_request_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/serve_request_driver_b70.hpp - ArcHitecture Phase 7-7 (Track B1): --serve GEN / GENI request
// orchestration (prefix resume, multimodal M-RoPE, prompt chunk/window read, pipelined & serial speculative decode,
// conversation checkpointing, and request telemetry). Header-only C++20, zero strata/ or sycl/ dependency.
#pragma once

#include <algorithm>
#include "../../runtime/env_b70.hpp"
#include "q4_ephemeral_q4.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../../runtime/adapt_tier_b70.hpp"
#include "../../runtime/batch_scheduler_b70.hpp"
#include "cli_options_b70.hpp"
#include "mtp_adaptive_q4.hpp"
#include "q4_uma_policy_q4.hpp"
#include "../../runtime/cli_runner_b70.hpp"
#include "../../runtime/conv_checkpoint_b70.hpp"
#include "lang_guard_b70.hpp"
#include "runtime_control_b70.hpp"
#include "../../runtime/serve_loop_b70.hpp"
#include "serve_protocol_b70.hpp"
#include "../memory/q4_uma_direct_loader.hpp"

namespace archi_own::serve_request_driver_b70 {

using Clock = std::chrono::steady_clock;

/// Returns 0 to continue the --serve loop, 1 for fatal exit.
template <class O, class BindT>
inline int handle_gen_request(BindT& b) {
    using BSlot = typename BindT::BSlot;
    using PlSnap = typename BindT::PlSnap;
    using AState = typename BindT::AState;
    auto& cmd = b.cmd; (void) cmd;
    auto& line = b.line; (void) line;
    auto& o = b.o; (void) o;
    auto& g = b.g; (void) g;
    auto& K = b.K; (void) K;
    auto& n_vocab = b.n_vocab; (void) n_vocab;
    auto& ss = b.ss; (void) ss;
    auto& main_cs = b.main_cs; (void) main_cs;
    auto& d_mrope = b.d_mrope; (void) d_mrope;
    auto& mrope_host = b.mrope_host; (void) mrope_host;
    auto& mrope_identity = b.mrope_identity; (void) mrope_identity;
    auto& xcache = b.xcache; (void) xcache;
    auto& srcp = b.srcp; (void) srcp;
    auto& src = b.src; (void) src;
    auto& uma_slab_io = b.uma_slab_io; (void) uma_slab_io;
    auto& uma_arena_path = b.uma_arena_path; (void) uma_arena_path;
    auto& pool = b.pool; (void) pool;
    auto& profile = b.profile; (void) profile;
    auto& host_res = b.host_res; (void) host_res;
    auto& logits = b.logits; (void) logits;
    auto& fill_tmp = b.fill_tmp; (void) fill_tmp;
    auto& err = b.err; (void) err;
    auto& stages = b.stages; (void) stages;
    auto& multi_gpu = b.multi_gpu; (void) multi_gpu;
    auto& n_stages = b.n_stages; (void) n_stages;
    auto& use_mtp = b.use_mtp; (void) use_mtp;
    auto& mtp = b.mtp; (void) mtp;
    auto& slot_mtp = b.slot_mtp; (void) slot_mtp;
    auto& ver = b.ver; (void) ver;
    auto& ver_b = b.ver_b; (void) ver_b;
    auto& sp = b.sp; (void) sp;
    auto& prefill_helper_src = b.prefill_helper_src; (void) prefill_helper_src;
    auto& req_imgs = b.req_imgs; (void) req_imgs;
    auto& row_ptr = b.row_ptr; (void) row_ptr;
    auto& remote_experts = b.remote_experts; (void) remote_experts;
    auto& drive = b.drive; (void) drive;
    auto& split_drive = b.split_drive; (void) split_drive;
    auto& split_drive_b = b.split_drive_b; (void) split_drive_b;
    auto& win_pool_fn = b.win_pool_fn; (void) win_pool_fn;
    auto& win_pool_user = b.win_pool_user; (void) win_pool_user;
    auto& stage_ver = b.stage_ver; (void) stage_ver;
    auto& stage_ver_p = b.stage_ver_p; (void) stage_ver_p;
    auto& pipe = b.pipe; (void) pipe;
    auto& PV = b.PV; (void) PV;
    auto& PSD = b.PSD; (void) PSD;
    auto& pl_mtp_ev = b.pl_mtp_ev; (void) pl_mtp_ev;
    auto& pl_mtp_live = b.pl_mtp_live; (void) pl_mtp_live;
    auto& pl_nf = b.pl_nf; (void) pl_nf;
    auto& pl_snaps = b.pl_snaps; (void) pl_snaps;
    auto& pl_snap_ok = b.pl_snap_ok; (void) pl_snap_ok;
    auto& pl_snap_overlap = b.pl_snap_overlap; (void) pl_snap_overlap;
    auto& pl_prepare = b.pl_prepare; (void) pl_prepare;
    auto& pl_drain = b.pl_drain; (void) pl_drain;
    auto& pl_stream = b.pl_stream; (void) pl_stream;
    auto& live = b.live; (void) live;
    auto& live_imgs = b.live_imgs; (void) live_imgs;
    auto& live_ok = b.live_ok; (void) live_ok;
    auto& checks = b.checks; (void) checks;
    auto& cvec_cached = b.cvec_cached; (void) cvec_cached;
    auto& cvec_scale_cached = b.cvec_scale_cached; (void) cvec_scale_cached;
    auto& cvec_scale2_cached = b.cvec_scale2_cached; (void) cvec_scale2_cached;
    auto& tail_ckpt_len = b.tail_ckpt_len; (void) tail_ckpt_len;
    auto& nan_flush = b.nan_flush; (void) nan_flush;
    auto& check_clock = b.check_clock; (void) check_clock;
    auto& conversations = b.conversations; (void) conversations;
    auto& conv_stages = b.conv_stages; (void) conv_stages;
    auto& disk = b.disk; (void) disk;
    auto& park_current = b.park_current; (void) park_current;
    auto& checkpoint_at = b.checkpoint_at; (void) checkpoint_at;
    auto& nonfinite_hit = b.nonfinite_hit; (void) nonfinite_hit;
    auto& snapshot_validate = b.snapshot_validate; (void) snapshot_validate;
    auto& kvg = b.kvg; (void) kvg;
    auto& kvg_ensure = b.kvg_ensure; (void) kvg_ensure;
    auto& kvg_trim = b.kvg_trim; (void) kvg_trim;
    auto& lend_slots = b.lend_slots; (void) lend_slots;
    auto& lend_slots_of = b.lend_slots_of; (void) lend_slots_of;
    auto& lend_bytes = b.lend_bytes; (void) lend_bytes;
    auto& lend_bytes_of = b.lend_bytes_of; (void) lend_bytes_of;
    auto& lend_first = b.lend_first; (void) lend_first;
    auto& lend_first_now = b.lend_first_now; (void) lend_first_now;
    auto& st_lend_first = b.st_lend_first; (void) st_lend_first;
    auto& res_upload = b.res_upload; (void) res_upload;
    auto& sync_no_pcie = b.sync_no_pcie; (void) sync_no_pcie;
    auto& pcie_num_of = b.pcie_num_of; (void) pcie_num_of;
    auto& bs = b.bs; (void) bs;
    auto& batch_mtp = b.batch_mtp; (void) batch_mtp;
    auto& batch_on = b.batch_on; (void) batch_on;
    auto& batch_step = b.batch_step; (void) batch_step;
    auto& copy_to_slot = b.copy_to_slot; (void) copy_to_slot;
    auto& copy_from_slot = b.copy_from_slot; (void) copy_from_slot;
    auto& admit_slot = b.admit_slot; (void) admit_slot;
    auto& admit_max_new = b.admit_max_new; (void) admit_max_new;
    auto& pump = b.pump; (void) pump;
    auto& in_prompt_read = b.in_prompt_read; (void) in_prompt_read;
    auto& in_queue = b.in_queue; (void) in_queue;
    auto& stop_req = b.stop_req; (void) stop_req;
    auto& adapt_ctl = b.adapt_ctl; (void) adapt_ctl;
    auto& adapt_auto = b.adapt_auto; (void) adapt_auto;
    auto& adapt_period = b.adapt_period; (void) adapt_period;
    auto& adapt_swaps_n = b.adapt_swaps_n; (void) adapt_swaps_n;
    auto& adapt_quiesce = b.adapt_quiesce; (void) adapt_quiesce;
    auto& adapt_tick = b.adapt_tick; (void) adapt_tick;
    auto& apply_pending = b.apply_pending; (void) apply_pending;
    auto& a_arena = b.a_arena; (void) a_arena;
    auto& a_batch = b.a_batch; (void) a_batch;
    auto& a_gap = b.a_gap; (void) a_gap;
    auto& a_inline = b.a_inline; (void) a_inline;
    auto& a_pl_settle = b.a_pl_settle; (void) a_pl_settle;
    auto& a_wait = b.a_wait; (void) a_wait;
    auto& ajob = b.ajob; (void) ajob;
    auto& pcie_move_decided = b.pcie_move_decided; (void) pcie_move_decided;
    auto& routed_seen = b.routed_seen; (void) routed_seen;
    auto& routing = b.routing; (void) routing;
    auto& sr_cost = b.sr_cost; (void) sr_cost;
    auto& nf_hit = b.nf_hit; (void) nf_hit;
    auto& nf_prompt_windows = b.nf_prompt_windows; (void) nf_prompt_windows;
    auto& d_hist = b.d_hist; (void) d_hist;
    auto& hist_dev = b.hist_dev; (void) hist_dev;
    auto& hist_stage = b.hist_stage; (void) hist_stage;
    auto& img_rows = b.img_rows; (void) img_rows;
    auto& imgs_below = b.imgs_below; (void) imgs_below;
    auto& finish_staged = b.finish_staged; (void) finish_staged;
    auto& part_at = b.part_at; (void) part_at;
    auto& part_mu = b.part_mu; (void) part_mu;
    auto& part_next = b.part_next; (void) part_next;
    auto& pp_reached = b.pp_reached; (void) pp_reached;
    auto& pp_t0 = b.pp_t0; (void) pp_t0;
    auto& pp_tail_saved = b.pp_tail_saved; (void) pp_tail_saved;
    auto& pp_total = b.pp_total; (void) pp_total;
    auto& helper_blobs_before = b.helper_blobs_before; (void) helper_blobs_before;
    auto& helper_bytes_before = b.helper_bytes_before; (void) helper_bytes_before;
    auto& kImagePad = b.kImagePad; (void) kImagePad;
    auto& kPenaltyWindowCap = b.kPenaltyWindowCap; (void) kPenaltyWindowCap;
    auto& sfx = b.sfx; (void) sfx;
    auto& S = b.S; (void) S;
    auto& S_mtp = b.S_mtp; (void) S_mtp;
    auto& adapt = b.adapt; (void) adapt;
    auto& adapt_sync_n = b.adapt_sync_n; (void) adapt_sync_n;
    auto& cur = b.cur; (void) cur;
    auto& main_stream = b.main_stream; (void) main_stream;
    auto& pcie_split_ptr = b.pcie_split_ptr; (void) pcie_split_ptr;
    auto& pending = b.pending; (void) pending;
    auto& pending_age = b.pending_age; (void) pending_age;
    auto& policy = b.policy; (void) policy;
    auto& pp_from = b.pp_from; (void) pp_from;
    auto& pp_next_check = b.pp_next_check; (void) pp_next_check;
    auto& rounds = b.rounds; (void) rounds;
    auto& short_read_off_once = b.short_read_off_once; (void) short_read_off_once;
    auto& split_same = b.split_same; (void) split_same;
    auto& st_lend_first_now = b.st_lend_first_now; (void) st_lend_first_now;
    auto& tr = b.tr; (void) tr;
    auto& trace = b.trace; (void) trace;
    auto& wset = b.wset; (void) wset;
    auto& bias_registry = b.bias_registry; (void) bias_registry;
    auto& h_rt_ctl = b.h_rt_ctl; (void) h_rt_ctl;
    auto& m_rt_ctl = b.m_rt_ctl; (void) m_rt_ctl;
    auto& ensure_rt_ctl = b.ensure_rt_ctl; (void) ensure_rt_ctl;
    auto& h_ctx_mask = b.h_ctx_mask; (void) h_ctx_mask;
    auto& m_ctx_mask = b.m_ctx_mask; (void) m_ctx_mask;
    auto& ensure_ctx_mask = b.ensure_ctx_mask; (void) ensure_ctx_mask;
    auto& m_ends_ja_mask = b.m_ends_ja_mask; (void) m_ends_ja_mask;               // Wave 4a: JA-ending ids bitset (host-mapped USM)
    auto& ensure_ends_ja_mask = b.ensure_ends_ja_mask; (void) ensure_ends_ja_mask;

            const bool geni = cmd.kind == archi_own::serve_proto::CommandKind::GenI;
            if (!geni && cmd.kind != archi_own::serve_proto::CommandKind::Gen) {
                std::fputs(archi_own::serve_proto::format_err(
                               "expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>").c_str(),
                           stdout);
                std::fflush(stdout);
                return 0;
            }
            // optional sampling keys between max_new and the ids: temperature=F, top_p=F, top_k=N, min_p=F,
            // penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N (text requests
            // only).  Absent keys keep today's behavior: greedy, no penalties.
            // ArcHitecture M7-1: the keys are read by own/runtime/serve_protocol_b70.hpp (same lenient strtol/strtof reading)
            archi_own::serve_proto::SamplingSpec spec;
            spec.pcie_frac = o.pcie_frac;
            spec.spec_min_p = o.spec_min_p;
            spec.top_nsigma = o.top_nsigma;   // the start-up default; a request's top_nsigma=F key overrides it
            spec.minp_rule = o.spec_window == "min-p";   // the window rule: a request's spec_min_p is the floor
            // GENI takes the same keys (#75: image requests were always greedy); its embedding file path is the first
            // token without an =.  Unknown keys are skipped: the ids start at the first token without '='.
            const archi_own::serve_proto::GenHeader hdr = archi_own::serve_proto::parse_gen_header(line, geni, spec);
            const long long max_new = hdr.max_new;
            float req_temperature = spec.temperature, req_top_p = spec.top_p;
            int req_top_k = spec.top_k;   // the sampler's own default; the sampled path REQUIRES top_k in 1..64
            unsigned long long req_seed = spec.seed;
            float req_min_p = spec.min_p, req_penalty_repeat = spec.penalty_repeat, req_penalty_freq = spec.penalty_freq,
                  req_penalty_present = spec.penalty_present;
            int req_penalty_last_n = spec.penalty_last_n;
            std::string req_bias_text = spec.logit_bias;
            bool req_bias_present = spec.logit_bias_present;
            int req_cvec = spec.cvec;   // cvec=0|1: a loaded control vector for this request (on when absent)
            // ckpt=0: a one-shot call whose turn no later request extends.  No checkpoint at its last turn boundary
            // (so no split there) nor every --prompt-cache-every tokens, and its session is neither continued nor
            // parked after it.  It still resumes from a checkpoint it matches, and still saves the system-prompt root
            // when that reaches --prompt-cache-root.  Absent = checkpointed as before.
            int req_ckpt = spec.ckpt;
            // pin=N: the first N prompt tokens are a shared read-only prefix (a long document that many short queries
            // follow).  The prompt is read in two parts at N, the checkpoint there is PINNED (retention never evicts it,
            // a parked conversation holding it stays parked) and a later request that resumes from it does not park the
            // branch it leaves: N queries cost one prefix, not N.  Absent = as before.
            int64_t req_pin = spec.pin;
            // tuning keys (setup's calibration measures settings without restarting the engine): the PCIe share of
            // the missed experts and the draft-probability floor, for this request only
            double req_pcie_frac = spec.pcie_frac, req_spec_min_p = spec.spec_min_p;
            bool req_minp_rule = spec.minp_rule;
            int req_aux_cpus = spec.aux_cpus;   // aux_cpus=0|1: --aux-cpus for this request (-1 = the start-up value)
            // #2228: img_keys=<hex>,<hex>,... (GENI): each picture's key from the server (its normalized bytes' hash),
            // in prompt order.  With them the conversation cache matches a picture by its key and grid, not by its
            // embedding floats, so a picture encoded again with other bits still matches.  Absent: the embeddings' hash.
            std::vector<uint64_t> req_img_keys = std::move(spec.img_keys);
            bool req_pcie_set = spec.pcie_set;   // the request set pcie_frac: its share, not the measured split
            // logprobs=K (0..20; upstream's Intel port 4ba35fd): after each "T id" an "LP logprob id:logprob ..." line
            // with the token's log-probability and the K most likely tokens', from the verify window's head logits
            // (before sampling, penalties and temperature).  -1 (absent): no LP lines
            int req_logprobs = spec.logprobs;
            std::vector<float> req_bias;
            std::vector<float> manual_bias;
            std::string bias_error;
            // Wave 3c: logit_bias / bias_groups / bias_ctx_pen also work in --batch mode (per-slot state in the Verifier)
            if (req_bias_present && !O::parse_logit_bias(req_bias_text, (int) n_vocab, manual_bias, bias_error)) {
                std::fputs(archi_own::serve_proto::format_err(std::string("logit_bias: ") + bias_error).c_str(), stdout);
                std::fflush(stdout);
                return 0;
            }
            bool req_has_guard_bias = false;
            const bool lg_kill = archi_own::rt_ctl::lang_guard_kill_switched();
            if (!lg_kill && !spec.bias_groups.empty()) {
                if (!bias_registry.compose_request_bias(spec.bias_groups, spec.bias_allow, manual_bias,
                                                        n_vocab, req_bias, req_has_guard_bias, bias_error)) {
                    std::fputs(archi_own::serve_proto::format_err(bias_error).c_str(), stdout);
                    std::fflush(stdout);
                    return 0;
                }
            } else {
                req_bias = std::move(manual_bias);
            }
            // Wave 3b-2: context-dependent soft penalty (prev token ends in JA -> TOK_BARE_LOWER_ASCII ids)
            bool req_has_ctx_bias = false;
            float req_ctx_pen = 0.0f;
            std::vector<uint32_t> ctx_words;
            if (!lg_kill && !spec.bias_ctx_pen.empty()) {
                if (!bias_registry.compose_request_ctx_mask(spec.bias_ctx_pen, spec.bias_allow, n_vocab, ctx_words,
                                                            req_ctx_pen, req_has_ctx_bias, bias_error)) {
                    std::fputs(archi_own::serve_proto::format_err(bias_error).c_str(), stdout);
                    std::fflush(stdout);
                    return 0;
                }
            }
            const std::string& emb_path = hdr.emb_path;
            std::vector<int64_t> ids;
            std::string pe;
            if (max_new < 1 || hdr.ids_begin == nullptr || (geni && emb_path.empty()) ||
                !O::call_parse_i64_list(hdr.ids_begin, ids, pe)) {
                std::fputs(archi_own::serve_proto::format_err(
                               std::string("bad request: ") + (pe.empty() ? "max_new" : pe)).c_str(),
                           stdout);
                std::fflush(stdout);
                return 0;
            }
            const int64_t n = (int64_t) ids.size();
            req_imgs.clear();
            if (geni && !o.vision) {
                std::fputs(archi_own::serve_proto::format_err("this engine was started without --vision").c_str(),
                           stdout);
                std::fflush(stdout);
                return 0;
            }
            if (geni || !mrope_identity) {
                // positions for every cell this request can reach; the identity again for a text request
                std::string ve;
                row_ptr.assign((size_t) n, nullptr);
                const int64_t cells = (int64_t) mrope_host.size() / 3;
                auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
                    mrope_host[(size_t) c * 3] = (int32_t) t;
                    mrope_host[(size_t) c * 3 + 1] = (int32_t) h;
                    mrope_host[(size_t) c * 3 + 2] = (int32_t) w;
                };
                if (!geni) {
                    for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                } else {
                    struct Img { int64_t n, nx, ny; size_t off; };
                    std::vector<Img> imgs;
                    img_rows.clear();
                    std::FILE* f = std::fopen(emb_path.c_str(), "rb");
                    if (!f) ve = "cannot open " + emb_path;
                    while (f && ve.empty()) {
                        int32_t hdr[5];
                        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
                        if (got == 0) break;
                        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
                            (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != (int32_t) g.n_embd) {
                            ve = "bad embeddings file (expected architec-vision records of width" +
                                 std::to_string((long long) g.n_embd) + ")";
                            break;
                        }
                        const size_t off = img_rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
                        img_rows.resize(off + cnt);
                        if (std::fread(img_rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
                        imgs.push_back({hdr[1], hdr[2], hdr[3], off});
                    }
                    if (f) std::fclose(f);
                    int64_t p = 0, i = 0;
                    size_t k = 0;
                    while (ve.empty() && i < n) {
                        if (ids[(size_t) i] != kImagePad) { put(i, p, p, p); ++p; ++i; continue; }
                        if (k >= imgs.size()) { ve = "the prompt has more images than the embeddings file"; break; }
                        const Img& im = imgs[k++];
                        {   // what the conversation cache compares: a picture is its grid and its key (else embeddings)
                            const int64_t grid[3] = {im.n, im.nx, im.ny};
                            uint64_t h = O::call_fnv1a(grid, sizeof grid);
                            if (req_img_keys.size() == imgs.size())   // #2228: the server's key for picture k
                                h = O::call_fnv1a(&req_img_keys[k - 1], sizeof(uint64_t), h);
                            else
                                h = O::call_fnv1a(img_rows.data() + im.off, (size_t) im.n * (size_t) g.n_embd * sizeof(float), h);
                            req_imgs.push_back({i, h});
                        }
                        for (int64_t j = 0; j < im.n && ve.empty(); ++j)
                            if (i + j >= n || ids[(size_t) (i + j)] != kImagePad)
                                ve = "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                                     " rows but fewer <|image_pad|> tokens";
                        for (int64_t j = 0; j < im.n && ve.empty(); ++j) {
                            const int64_t y = j / im.nx, x = j % im.nx;
                            put(i + j, p, p + y, p + x);
                            row_ptr[(size_t) (i + j)] = img_rows.data() + im.off + (size_t) j * (size_t) g.n_embd;
                        }
                        i += im.n;
                        p += std::max(im.nx, im.ny);
                    }
                    if (ve.empty() && k != imgs.size()) ve = "the embeddings file has more images than the prompt";
                    if (ve.empty() && n > 0 && ids[(size_t) (n - 1)] == kImagePad) ve = "the prompt cannot end in an image";
                    for (int64_t c = n; ve.empty() && c < cells; ++c) put(c, p + (c - n), p + (c - n), p + (c - n));
                }
                tr("positions built", (long long) img_rows.size());
                O::gpu_device_sync();
                tr("device idle");
                // CUDA0's table and, with a layer split, every later stage's (each device reads its own)
                auto upload_mrope = [&]() -> bool {
                    bool ok = O::gpu_copy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t));
                    for (auto& st : stages) {
                        const typename O::OnDeviceT on(st->dev);
                        O::gpu_device_sync();
                        ok = ok && O::gpu_copy(st->mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t));
                    }
                    return ok;
                };
                if (ve.empty() && !upload_mrope()) ve = "the image position upload failed";
                if (!ve.empty()) {
                    // leave the table as the identity so the next text request is untouched
                    for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                    upload_mrope();
                    mrope_identity = true;
                    std::fputs(archi_own::serve_proto::format_err(ve).c_str(), stdout);
                    std::fflush(stdout);
                    return 0;
                }
                mrope_identity = !geni;
            }
            sp.embd_rows = geni ? row_ptr.data() : nullptr;
            if (n + max_new + 8 > o.max_context) {
                std::fputs(archi_own::serve_proto::format_err(
                               "prompt (" + std::to_string(n) + " tokens) + max_new (" + std::to_string(max_new) +
                               ") exceeds the context (" + std::to_string(o.max_context) + ")").c_str(),
                           stdout);
                std::fflush(stdout);
                return 0;
            }
            bool bad = false;
            for (int64_t t : ids) bad = bad || t < 0 || t >= n_vocab;
            if (bad) {
                std::fputs(archi_own::serve_proto::format_err("a token id is outside the vocabulary").c_str(), stdout);
                std::fflush(stdout);
                return 0;
            }
            std::array<int64_t, 3> remote_before{};
            std::array<int64_t, 3> launches_before{};
            std::array<uint64_t, 3> compact_before{}, full_before{};
            for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
            {
                remote_before[(size_t) r] = remote_experts[(size_t) r].computed();
                launches_before[(size_t) r] = remote_experts[(size_t) r].launched_layers();
                compact_before[(size_t) r] = remote_experts[(size_t) r].returned_bytes();
                full_before[(size_t) r] = remote_experts[(size_t) r].full_row_bytes();
            }
            cur = ids;
            const Clock::time_point r0 = Clock::now();
            // ---- where this request starts reading: the live session, or a checkpoint, whose tokens AND pictures are
            // exactly the start of this prompt - at most n - 1 of them, the last token is always the first window
            auto starts_with = [&](const std::vector<int32_t>& pre, const std::vector<typename O::ImgKey>& pre_imgs) -> bool {
                return archi_own::conv_ckpt_b70::starts_with(pre, pre_imgs, ids, n, req_imgs);
            };
            const bool cvec_loaded = O::cvec().loaded();
            const bool cvec_kill = archi_own::rt_ctl::cvec_kill_switched();
            float req_cvec_scale = 0.0f;
            if (cvec_loaded && !cvec_kill) {
                if (spec.cvec_scale_set) {
                    req_cvec_scale = std::isfinite(spec.cvec_scale) ? spec.cvec_scale : 0.0f;
                    if (req_cvec == 0) req_cvec_scale = 0.0f;
                } else {
                    req_cvec_scale = (req_cvec != 0) ? 1.0f : 0.0f;
                }
            }
            // Rank-2 second axis: absent means linked to the first axis (identical to set_cvec_scale).
            float req_cvec_scale2 = 0.0f;
            if (cvec_loaded && !cvec_kill) {
                if (req_cvec == 0) req_cvec_scale2 = 0.0f;
                else if (spec.cvec_scale2_set) req_cvec_scale2 = std::isfinite(spec.cvec_scale2) ? spec.cvec_scale2 : 0.0f;
                else req_cvec_scale2 = req_cvec_scale;
            }
            const bool want_cvec = cvec_loaded ? (req_cvec_scale != 0.0f || req_cvec_scale2 != 0.0f) : true;
            const float want_cvec_scale = cvec_loaded ? req_cvec_scale : 1.0f;
            const float want_cvec_scale2 = cvec_loaded ? req_cvec_scale2 : 1.0f;
            const bool cvec_exact_match = (want_cvec == cvec_cached) &&
                (!cvec_loaded || (std::fabs(want_cvec_scale - cvec_scale_cached) <= 1e-6f &&
                                  std::fabs(want_cvec_scale2 - cvec_scale2_cached) <= 1e-6f));
            const bool cvec_std_scale = !cvec_loaded || !want_cvec ||
                (std::fabs(want_cvec_scale - 1.0f) <= 1e-6f && std::fabs(want_cvec_scale2 - 1.0f) <= 1e-6f);
            // the last request's final commit may still run on the verifier's queue (set_commit_async): everything
            // below reads, restores or zeroes the session from other queues and the host
            if (!ver.wait_commit(err)) {
                std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                return 1;
            }
            auto kv_quiesce = adapt_quiesce;
            if (kvg.on) {   // the elastic K/V: this prompt's cells (it gives back what it does not need below)
                // a failed growth may leave the tier half-changed: the engine stops (as for any device failure)
                if (!kvg_ensure(n + 256, kv_quiesce)) {
                    std::fputs(archi_own::serve_proto::format_err("the K/V cannot grow to this prompt: no VRAM is left").c_str(),
                               stdout);
                    std::fflush(stdout);
                    return 1;
                }
            }
            nf_hit = false;
            // #879: an earlier window met non-finite logits.  The poison sits in a conversation's K/V and recurrent
            // state, so nothing that may hold it is continued: the live session, every checkpoint, every parked
            // conversation and every idle batch slot go, and this prompt is read from token 0 (resume == 0 below)
            if (nan_flush) {
                nan_flush = false;
                if (nf_prompt_windows) {
                    nf_prompt_windows = false;
                    short_read_off_once = o.short_read > 0;
                }
                const size_t n_checks = checks.size();
                live_ok = false;
                checks.clear();
                tail_ckpt_len = -1;
                const size_t n_parked = conversations.clear();
                size_t n_slots = 0, n_running = 0;
                for (BSlot& sl : bs)
                    if (sl.active) {   // a running slot finishes its reply, but is not kept as a cache after it
                        sl.tainted = true;
                        ++n_running;
                    } else if (sl.cached) {
                        sl.cached = false;
                        sl.partial = false;
                        sl.checks.clear();
                        ++n_slots;
                    }
                std::fprintf(stderr, "architec serve: after non-finite logits (#879): dropped the live session, %zu "
                                     "checkpoint%s, %zu parked conversation%s and %zu idle slot%s (%zu running slot%s "
                                     "not kept after their reply); reading this prompt from token 0\n", n_checks,
                             n_checks == 1 ? "" : "s", n_parked, n_parked == 1 ? "" : "s", n_slots,
                             n_slots == 1 ? "" : "s", n_running, n_running == 1 ? "" : "s");
            }
            if (!finish_staged()) {   // (after every reply already; here for a request that ended another way)
                std::fputs(archi_own::serve_proto::format_err("saving a conversation checkpoint failed").c_str(), stdout);
                return 1;
            }
            {   // upstream #2065: the free VRAM now, for the stall report (the verify windows' captures and the batch
                // layouts eat into what the start reported)
                size_t vf_b = 0, vt_b = 0;
                if (O::gpu_mem_info(&vf_b, &vt_b)) O::get_req_vram_free_mib().store((int64_t) (vf_b >> 20));
            }
            int64_t resume = 0;
            bool from_live = false;
            // the live session and the checkpoints were read with the control vector one way: a switch reads the
            // prompt again from the start (or from a parked conversation read the other way)
            {
                const archi_own::conv_ckpt_b70::ResumeChoice rc = archi_own::conv_ckpt_b70::select_resume<typename O::ConvCheckpoint>(
                    o.prompt_cache > 0, cvec_exact_match, live_ok, live, live_imgs, checks, ids, n, req_imgs);
                resume = rc.resume;
                from_live = rc.from_live;
            }
            // --batch: an idle slot that holds the start of this prompt (the conversation it served last) is a source
            // too - its session is copied back below, so only the new part is read (#465)
            int slot_source = -1;
            int64_t slot_tokens = 0;
            bool resumed_from0 = false;   // a prompt read parked in a slot (BYIELD) that had started at token 0
            const typename O::ConvCheckpoint* slot_ck = nullptr;   // the slot's checkpoint the prompt continues from (else its end)
            // (not with a layer split: a slot's state is spread over the GPUs, and copy_from_slot reads one session)
            {
                const archi_own::conv_ckpt_b70::SlotChoice<typename O::ConvCheckpoint> sc =
                    archi_own::conv_ckpt_b70::select_slot_source<typename O::ConvCheckpoint>(
                        o.prompt_cache > 0 && cvec_std_scale && req_imgs.empty() && !multi_gpu && !split_same, resume, want_cvec, bs, ids, n, req_imgs);
                slot_source = sc.source;
                slot_tokens = sc.tokens;
                slot_ck = sc.checkpoint;
                if (slot_source >= 0 && cvec_loaded && (std::fabs(bs[(size_t) slot_source].cvec_scale - want_cvec_scale) > 1e-6f ||
                                                std::fabs(bs[(size_t) slot_source].cvec_scale2 - want_cvec_scale2) > 1e-6f)) {
                    slot_source = -1; slot_tokens = 0; slot_ck = nullptr;
                }
            }
            // #2228: a checkpoint or the live state whose TOKENS this prompt starts with, deeper than what is reused, but
            // whose pictures differ (a picture encoded again with other bits by an older server, which sends no keys, no
            // longer matches).  The reuse then falls back to a checkpoint before that picture; said once per request, so
            // the log tells this apart from a client that rewrote its history.
            if (o.prompt_cache > 0 && !req_imgs.empty()) {
                const archi_own::conv_ckpt_b70::ImageMismatch mm = archi_own::conv_ckpt_b70::find_image_mismatch<typename O::ConvCheckpoint>(
                    resume, live_ok, live, live_imgs, checks, ids, n, req_imgs);
                if (mm.deep > 0)
                    std::fprintf(stderr, "architec serve: conversation cache: the state at %lld tokens has this prompt's "
                                         "tokens but picture %zu (at token %lld) is not the same as when it was saved: it "
                                         "cannot be reused (#2228)\n", (long long) mm.deep, mm.picture, (long long) mm.at);
            }
            const auto parked = cvec_std_scale ? conversations.best(ids, req_imgs, want_cvec)
                                               : decltype(conversations.best(ids, req_imgs, want_cvec)){};
            std::optional<typename O::SavedConvT> incoming;
            int64_t in_tokens = 0;
            bool in_live = false;
            const char* in_source = "ram";
            // --conversation-save: a file goes further than the live session and every parked conversation
            const auto saved = (disk.enabled() && cvec_std_scale) ? disk.best(ids, req_imgs, want_cvec)
                                                                  : typename O::ConvDiskMatch{};
            if (archi_own::conv_ckpt_b70::disk_wins((int64_t) saved.tokens, resume, slot_tokens, (int64_t) parked.tokens)) {
                const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib * 1024 * 1024;
                const size_t need = disk.load_bytes(saved.index);
                if (!O::conversation_memory_admit(O::available_host_bytes(), need,
                                                             floor)) {
                    std::fprintf(stderr, "architec serve: conversation save: skip reading %zu MiB (physical RAM "
                                         "admission)\n", need >> 20);
                } else {
                    const auto t0 = Clock::now();
                    std::string de;
                    try {
                        typename O::SavedConvT image;
                        if (disk.load(saved.index, image, de)) {
                            disk.touch(saved.index);
                            incoming.emplace(std::move(image));
                            in_tokens = saved.tokens;
                            in_live = saved.live;
                            in_source = "disk";
                            std::fprintf(stderr, "architec serve: conversation save: read %zu MiB in %.1f ms\n",
                                         need >> 20,
                                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                        } else {
                            std::fprintf(stderr, "architec serve: conversation save: %s\n", de.c_str());
                        }
                    } catch (const std::bad_alloc&) {
                        std::fprintf(stderr, "architec serve: conversation save: allocation failed; reading the prompt\n");
                    }
                }
            }
            // A checkpoint inside ANOTHER parked conversation (a sibling subagent's system prompt and tools, say) is
            // borrowed: its K/V up to there and the checkpoint come over, and that conversation stays parked for its
            // own next turn (ConversationCache::borrows, upstream c9e571e0, #1164).  Everything else is taken whole,
            // as before.  (A layer split restores whole images only, so it never borrows; a file that goes further
            // and a batch slot that holds a longer start of this prompt win as before.)
            bool borrow = archi_own::conv_ckpt_b70::borrow_wanted(multi_gpu, (bool) incoming, (int64_t) parked.tokens, resume,
                                                                  slot_tokens, [&] { return conversations.borrows(parked); });
            if (!incoming && !borrow && archi_own::conv_ckpt_b70::parked_wins((int64_t) parked.tokens, resume, slot_tokens)) {
                incoming.emplace(conversations.take(parked.index));
                in_tokens = parked.tokens;
                in_live = parked.live;
            }
            // the whole image is checked before the outgoing state is parked or overwritten: an invalid one is
            // dropped and the request falls back to the prefix it had
            if (incoming && !snapshot_validate(*incoming, err)) {
                std::fprintf(stderr, "architec serve: conversation cache: discard invalid snapshot from %s (%s)\n",
                             in_source, err.c_str());
                incoming.reset();
                err.clear();
            }
            if (borrow) {
                const typename O::SavedConvT* donor = conversations.find(parked.serial);
                if (donor == nullptr || !snapshot_validate(*donor, err)) {
                    std::fprintf(stderr, "architec serve: conversation cache: cannot borrow from a parked conversation "
                                         "(%s)\n", err.empty() ? "gone" : err.c_str());
                    borrow = false;
                    err.clear();
                }
            }
            // the outgoing conversation is parked before a checkpoint rewind, a reset or the incoming restore
            // overwrites the positional state it needs.
            // pin=N: this request resumes exactly at the pinned shared prefix of the conversation the session holds
            // (a sibling query of the last one).  What the last query added past it is its private suffix - a few
            // dozen tokens, cheaper to read than the prefix's whole K/V is to copy to the host - so it is not parked:
            // N queries keep one prefix.  A request without pin=, or one that resumes anywhere else, parks as before.
            if (incoming || borrow) slot_source = -1;
            bool pin_sibling = false;
            if (req_pin > 0 && req_ckpt && o.prompt_cache >= 3 && !from_live && !incoming && slot_source < 0 &&
                resume == req_pin && live_ok)
                for (const typename O::ConvCheckpoint& c : checks)
                    if ((int64_t) c.ids.size() == resume && c.pinned) pin_sibling = true;
            // --conversation-cache-park-gain N: a park now would supersede the entry parked_prefix_tokens() reports (the copy
            // this conversation wrote last), so a conversation that advanced fewer than N tokens since then keeps it:
            // it still holds this conversation's prefix, and re-parking writes the whole snapshot only for the next
            // turn to drop it again.  0 (the default) parks every turn, as before.
            const size_t park_held = o.conversation_cache_park_gain > 0
                                         ? conversations.parked_prefix_tokens(live, live_imgs, checks, cvec_cached)
                                         : 0;
            const bool park_worth = archi_own::conv_ckpt_b70::park_gain_ok((int64_t) o.conversation_cache_park_gain, park_held,
                                                                           (int64_t) live.size());
            if (borrow && !pin_sibling && park_worth) {
                conversations.guard(parked.serial);   // parking the outgoing conversation must not evict the donor
                const bool parked_ok = park_current(0);
                const bool blocked = conversations.guard_blocked();
                conversations.unguard();
                if (!parked_ok) {
                    std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                    return 1;
                }
                if (blocked) {
                    // the outgoing conversation fits only in the donor's room: it keeps its place, the donor is
                    // taken whole as before (it was validated above)
                    std::fprintf(stderr, "architec serve: conversation cache: no room beside the parked conversation "
                                         "this request starts with; taking it instead of borrowing\n");
                    borrow = false;
                    if (const size_t at = conversations.index_of(parked.serial); at != SIZE_MAX)
                        incoming.emplace(conversations.take(at));
                    if (!park_current(incoming ? incoming->bytes() : 0)) {
                        std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                        return 1;
                    }
                }
            } else if ((!from_live || incoming || slot_source >= 0) && !pin_sibling && park_worth &&
                       !park_current(incoming ? incoming->bytes() : 0)) {
                std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                return 1;
            }
            if (slot_source >= 0) {
                const auto t0 = Clock::now();
                if (!copy_from_slot(slot_source, slot_ck, err)) {
                    // the main session may be half written: read this prompt from the start
                    std::fprintf(stderr, "architec batch: restoring slot %d failed (%s); reading the prompt\n",
                                 slot_source, err.c_str());
                    err.clear();
                    live.clear();
                    live_imgs.clear();
                    checks.clear();
                    resume = 0;
                    from_live = false;
                } else {
                    checks.clear();   // the main session's checkpoints were of the conversation it held before
                    // a read that gave way, the same request again (into its own slot): on with it - its parts and
                    // checkpoints as if it had not stopped
                    if (slot_ck == nullptr && bs[(size_t) slot_source].partial && admit_slot == slot_source) {
                        resumed_from0 = bs[(size_t) slot_source].partial_from0;
                        for (const typename O::ConvCheckpoint& c : bs[(size_t) slot_source].checks) checks.push_back(c);
                        bs[(size_t) slot_source].partial = false;
                    }
                    if (slot_ck != nullptr) {
                        live = slot_ck->ids;
                        checks.push_back(*slot_ck);   // the main session's chain has it now
                        checks.back().used = ++check_clock;
                    } else {
                        live = bs[(size_t) slot_source].ids;
                    }
                    live_imgs.clear();
                    resume = slot_tokens;
                    from_live = true;
                    std::fprintf(stderr, "architec batch: slot %d gave back %lld tokens of this conversation (%s) in "
                                 "%.1f ms\n", slot_source, (long long) slot_tokens,
                                 slot_ck != nullptr ? "its turn checkpoint" : "all it holds",
                                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
            }
            // the elastic K/V: a parked conversation is restored whole, and it may be longer than this prompt
            if (incoming && !kvg_ensure((int64_t) incoming->live.ids.size() + 256, kv_quiesce)) {
                std::fputs(archi_own::serve_proto::format_err(
                               "the K/V cannot grow to the parked conversation: no VRAM is left").c_str(), stdout);
                return 1;
            }
            if (borrow) {
                const auto t0 = Clock::now();
                const typename O::SavedConvT* donor = conversations.find(parked.serial);   // still parked
                if (donor == nullptr ||
                    O::conversation_snapshot_restore_prefix(*donor, parked.tokens, ss, g, mtp.kv_state(),
                                                                       err) !=
                        O::kConvRestored) {
                    // validated above and guarded while parking: a failure here is fatal, as for a whole restore
                    std::fputs(archi_own::serve_proto::format_err(
                                   std::string("restoring a borrowed conversation prefix: ") +
                                   (err.empty() ? "gone" : err)).c_str(), stdout);
                    return 1;
                }
                // the donor's checkpoints on this prompt's path, copied: the donor keeps its own (the one at
                // parked.tokens is mounted below, as for any checkpoint resume)
                checks.clear();
                for (const typename O::ConvCheckpoint& c : donor->checkpoints)
                    if ((int64_t) c.ids.size() <= parked.tokens && starts_with(c.ids, c.imgs)) checks.push_back(c);
                for (const typename O::ConvCheckpoint& c : checks)
                    if ((int64_t) c.ids.size() == parked.tokens) { live = c.ids; live_imgs = c.imgs; }
                cvec_cached = donor->cvec;
                cvec_scale_cached = donor->cvec ? 1.0f : 0.0f;
                cvec_scale2_cached = donor->cvec ? 1.0f : 0.0f;
                resume = parked.tokens;
                from_live = false;
                conversations.count_borrow();
                std::fprintf(stderr, "architec serve: conversation cache: borrowed %lld tokens from a parked "
                             "conversation, which stays parked, in %.1f ms; parked=%zu bytes=%zu borrowed=%zu\n",
                             (long long) resume, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                             conversations.size(), conversations.bytes(), conversations.borrowed());
            }
            if (incoming) {
                const auto t0 = Clock::now();
                if ((conv_stages.empty()
                         ? O::conversation_snapshot_restore(*incoming, ss, g, mtp.kv_state(), err)
                         : O::conversation_split_restore(*incoming, conv_stages, g, mtp.kv_state(), err)) !=
                    O::kConvRestored) {
                    // validated above: a failure here is fatal, never a session to decode from half restored
                    std::fputs(archi_own::serve_proto::format_err("restoring parked conversation: " + err).c_str(),
                               stdout);
                    return 1;
                }
                if (archi::env::get("ARCHI_SNAPSHOT_VERIFY") != nullptr) {
                    const typename O::OnDeviceT on_draft(conv_stages.empty() ? -1 : conv_stages.back().device);
                    uint64_t draft_hash = 0;
                    if (!O::conversation_kv_verify(incoming->kv.back(), mtp.kv_state(), g,
                                                              int64_t(incoming->live.ids.size()), false, draft_hash, err)) {
                        std::fputs(archi_own::serve_proto::format_err("verifying restored draft KV: " + err).c_str(),
                                   stdout);
                        return 1;
                    }
                    std::fprintf(stderr, "architec serve: SNAPSHOT_VERIFY draft=%016llx cells=%lld mode=%d source=%s "
                                         "resident=%lld\n",
                                 (unsigned long long) draft_hash, (long long) incoming->kv.back().cells,
                                 mtp.kv_state().kv_mode, in_source,
                                 (long long) mtp.kv_state().n_slots * O::qsa_real_shapes().page_size);
                }
                live = std::move(incoming->live.ids);
                live_imgs = std::move(incoming->live.imgs);
                checks = std::move(incoming->checkpoints);
                cvec_cached = incoming->cvec;
                cvec_scale_cached = incoming->cvec ? 1.0f : 0.0f;
                cvec_scale2_cached = incoming->cvec ? 1.0f : 0.0f;
                resume = in_tokens;
                from_live = in_live;
                // (a layer split captures in full: its K/V is copied from several devices)
                if (archi::env::get("ARCHI_SNAPSHOT_FULL_CAPTURE") == nullptr && conv_stages.empty())
                    conversations.retain(std::move(incoming->kv), int64_t(live.size()));
                incoming.reset();   // the running state and checkpoint copies are not needed any more
                std::fprintf(stderr, "architec serve: conversation cache: restored %lld tokens (%s, from %s) in %.1f ms; "
                                     "parked=%zu bytes=%zu\n",
                             (long long) resume, from_live ? "live" : "checkpoint", in_source,
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                             conversations.size(), conversations.bytes());
            }
            if (want_cvec != cvec_cached || (cvec_loaded && (std::fabs(want_cvec_scale - cvec_scale_cached) > 1e-6f ||
                                                              std::fabs(want_cvec_scale2 - cvec_scale2_cached) > 1e-6f))) {
                live_ok = false;
                checks.clear();
                cvec_cached = want_cvec;
                cvec_scale_cached = want_cvec_scale;
                cvec_scale2_cached = want_cvec_scale2;
            }
            if (cvec_loaded) {
                if (h_rt_ctl != nullptr) {
                    archi_own::rt_ctl::set_cvec_scales(h_rt_ctl, want_cvec_scale, want_cvec_scale2, O::cvec().mode == 1);
                }
                O::cvec_set_scale(want_cvec_scale);
                O::cvec_set_scale2(want_cvec_scale2);
            }
            // this request rewrites every cell from `resume` on, so a checkpoint past it (or not on this prompt's
            // path) no longer has its cells; the ones kept are prefixes of both the old tokens and the new
            checks.erase(std::remove_if(checks.begin(), checks.end(), [&](const typename O::ConvCheckpoint& c) {
                             return (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
                         }), checks.end());
            live_ok = false;   // until this request has finished, the session is in between
            // the elastic K/V: the outgoing session is parked and this request rewrites every cell from `resume` on,
            // so cells past this prompt's are no longer anyone's - far more than it needs go back to the cache
            if (kvg.on) {
                kv_quiesce();
                // ARCHI_KV_GROW_HOLD=1 (opt-in, #1128): keep the K/V as long as the longest parked conversation;
                // default: trim to this request alone
                static const bool hold_on = [] {
                    const char* v = archi::env::get("ARCHI_KV_GROW_HOLD");
                    return v != nullptr && std::strtol(v, nullptr, 10) != 0;
                }();
                if (!kvg_trim(n + 256, hold_on ? conversations.longest_tokens() + 256 : 0)) {
                    std::fputs(archi_own::serve_proto::format_err(
                                   "the K/V could not give its VRAM back to the expert cache").c_str(), stdout);
                    std::fflush(stdout);
                    return 1;
                }
            }
            int64_t reread_to = -1;   // ARCHI_CKPT_REREAD only: read [0, reread_to) again instead of restoring
            if (resume == 0) {
                O::session_zero(ss, g, nullptr, main_cs);
                O::gpu_stream_sync(main_stream);
                for (auto& st : stages) {
                    const typename O::OnDeviceT on(st->dev);
                    O::session_zero(st->ss, g, nullptr, (void*) st->stream);
                    O::gpu_stream_sync(st->stream);
                }
                checks.clear();
            } else if (!from_live) {
                typename O::ConvCheckpoint* c = nullptr;
                for (typename O::ConvCheckpoint& k : checks) if ((int64_t) k.ids.size() == resume) c = &k;
                if (c != nullptr) c->used = ++check_clock;   // mounting through it is the use LRU counts
                static const bool reread = archi::env::get("ARCHI_CKPT_REREAD") != nullptr;
                auto restore_stages = [&](const typename O::ConvCheckpoint& cp) {   // a layer split's later stages, each on its card
                    for (size_t i = 0; i < stages.size(); ++i) {
                        const typename O::OnDeviceT on(stages[i]->dev);
                        if (!O::call_checkpoint_restore(cp.stage_parts[i], stages[i]->ss, g)) return false;
                    }
                    return true;
                };
                if (reread && c != nullptr) {
                    // THE CHECK OF THE CHECKPOINT: instead of restoring it, read its tokens again from position 0 in
                    // one run (below, with the prompt path's slots lent like any read) - the same chunks the request
                    // that saved it read them in, when that request started at 0.  With the VRAM expert set fixed
                    // (--adapt-swaps 0) the answer must match the restored one token for token; anything the
                    // checkpoint missed shows up as a difference.
                    O::session_zero(ss, g, nullptr, main_cs);
                    O::gpu_stream_sync(main_stream);
                    for (auto& st : stages) {
                        const typename O::OnDeviceT on(st->dev);
                        O::session_zero(st->ss, g, nullptr, (void*) st->stream);
                        O::gpu_stream_sync(st->stream);
                    }
                    reread_to = resume;
                    std::fprintf(stderr, "architec serve: ARCHI_CKPT_REREAD: reading %lld tokens again instead of "
                                         "restoring\n", (long long) resume);
                } else if (c == nullptr || !O::call_checkpoint_restore(*c, ss, g) || c->stage_parts.size() != stages.size() ||
                           !restore_stages(*c)) {
                    std::fputs(archi_own::serve_proto::format_err("restoring a conversation checkpoint failed").c_str(),
                               stdout);
                    return 1;
                }
            }
            // KV streaming: the drafter's ring may hold cells past `resume` from a longer turn; the main layers'
            // host copies and slots are always current (every writer writes both), so they need nothing
            if (use_mtp && resume > 0 && reread_to <= 0) mtp.kv_restore(resume);
            tr("request", n, geni ? 1 : 0);
            if (use_mtp) mtp.set_prompt_len(n);
            bool req_mtp_active = use_mtp;   // Wave 5a (P0-3): per-request non-MTP degradation flag on capture/draft failure
            const int64_t read_from = reread_to > 0 ? 0 : resume;
            conversations.limit_reuse(read_from);
            pp_total = n;
            pp_from = read_from;
            pp_reached = read_from;
            pp_t0 = r0;
            pp_next_check = reread_to > 0 || !req_ckpt ? INT64_MAX : resume + o.prompt_cache_every;   // ckpt=0: none
            pp_tail_saved = reread_to > 0 || !req_ckpt;   // ckpt=0 (#861): no tail checkpoint either
            {
                std::lock_guard<std::mutex> lk(part_mu);
                part_at.clear();
                std::fill(part_next.begin(), part_next.end(), pp_next_check);
            }
            std::fputs(archi_own::serve_proto::format_resume(resume).c_str(), stdout);   // before reading: this many prompt tokens are reused
            O::progress_at("reading the prompt, from token", read_from);
            std::fflush(stdout);
            // A SHORT PART OF THE PROMPT - the new message of a chat that continues from a checkpoint, the assistant
            // header - goes through the verify windows, S tokens at a time, as decode reads them.  The batched path
            // costs ~300 ms per run however few tokens it has (it streams every expert the chunk routes to that is
            // not in VRAM over PCIe), and it borrows slots it must refill after (~180 ms); a window costs ~16 ms a
            // token, with the misses on the CPU.  Each part below is decided on its own, so a long first message is
            // read batched and its header still goes through the windows.  Picture rows need the batched path.
            // ARCHI_CKPT_REREAD compares a restored checkpoint with a batched re-read, so it keeps every read batched.
            static const bool no_short = archi::env::get("ARCHI_CKPT_REREAD") != nullptr;
            int64_t req_short_read = o.short_read;   // ARCHI_PIPELINE_SWITCH may set it per request (short_read=)
            if (short_read_off_once) {   // upstream #3465: the request after non-finite logits in a prompt window
                short_read_off_once = false;
                req_short_read = 0;
                std::fprintf(stderr, "architec serve: after non-finite logits in a prompt window (#3465): this request reads "
                                     "its whole prompt through the batched path, none of it through the verify windows\n");
            }
            auto windows_ok = [&](int64_t a, int64_t b) -> bool {
                if (no_short || !sr_cost.windows(b - a, req_short_read,
                                                 o.short_read_given || req_short_read != o.short_read, a))
                    return false;
                if (sp.embd_rows != nullptr)
                    for (int64_t i = a; i < b; ++i)
                        if (sp.embd_rows[i] != nullptr) return false;
                return true;
            };
            // --pipeline-windows, testing: ARCHI_PIPELINE_SWITCH=<file> (with ARCHI_PIPELINE_DEBUG=1) is read at every
            // request, "pw=<0|1|2> theta=<f> force_miss=<k> short_read=<n>" - an A/B of the pipelined and the serial loops
            // (and forced rollbacks) on one server, with the same expert placement
            int pl_pw = pipe ? o.pipeline_windows : 0;
            float pl_theta = [] {   // a speculative window is launched only when its estimated chance is at least this
                const char* v = O::call_pipe_dbg_env("ARCHI_PIPELINE_THETA");
                return v ? (float) std::strtod(v, nullptr) : 0.2f;
            }();
            int pl_force_miss = [] {   // exactness test: every k-th speculative window gets a wrong first token
                const char* v = O::call_pipe_dbg_env("ARCHI_PIPELINE_FORCE_MISS");
                return v ? std::max(0, (int) std::strtol(v, nullptr, 10)) : 0;
            }();
            if (static const char* sw = O::call_pipe_dbg_env("ARCHI_PIPELINE_SWITCH"); sw != nullptr && pipe) {
                if (std::FILE* f = std::fopen(sw, "r")) {
                    char buf[256] = {};
                    const size_t nr = std::fread(buf, 1, sizeof buf - 1, f);
                    std::fclose(f);
                    buf[nr] = 0;
                    if (const char* q = std::strstr(buf, "pw=")) pl_pw = std::max(0, std::min(2, (int) std::strtol(q + 3, nullptr, 10)));
                    if (const char* q = std::strstr(buf, "theta=")) pl_theta = (float) std::strtod(q + 6, nullptr);
                    if (const char* q = std::strstr(buf, "force_miss=")) pl_force_miss = std::max(0, (int) std::strtol(q + 11, nullptr, 10));
                    if (const char* q = std::strstr(buf, "short_read=")) req_short_read = std::max(0LL, std::strtoll(q + 11, nullptr, 10));
                    std::fprintf(stderr, "architec pipeline switch: pw=%d theta=%.3f force_miss=%d short_read=%lld\n", pl_pw,
                                 pl_theta, pl_force_miss, (long long) req_short_read);
                }
            }
            // --pipeline-windows: tokens [a, b) through the windows with the stages overlapped.  The tokens are known,
            // so every window commits whole: stage 0 runs window K+1 while stage 1 runs window K (each parity's verifier
            // keeps its own window).  Every stage runs the same windows in the same order as read_windows below, so the
            // session ends the same.  On a card, nothing is queued while a window there waits for this thread: a
            // window's commit follows its completion, and the next window follows that commit (upstream queues window
            // K, its commit and window K+1 back to back; on the B70 the commit's submission behind the running window
            // did not return, as run() never does it).
            auto read_windows_pl = [&](int64_t a, int64_t b, std::string& e) -> bool {
                O::progress_at("reading the prompt (pipelined verify windows), from token", a);
                if (!pl_prepare(e)) return false;
                for (int par = 0; par < 2; ++par) PV[0][par]->set_head_sampling(false);   // reaches stage 1 (set_next)
                struct Restore {
                    typename O::VerifierT* v[2];
                    ~Restore() { v[0]->set_head_sampling(true); v[1]->set_head_sampling(true); }
                } restore{{PV[0][0], PV[0][1]}};
                struct Win { int T; int64_t q; };
                std::vector<Win> wins;
                for (int64_t q = a; q < b;) {
                    const int T = wset.prompt_window(S, b - q);
                    wins.push_back({T, q});
                    q += T;
                }
                const size_t N = wins.size();
                std::vector<int32_t> w0((size_t) S), w1((size_t) S), nx((size_t) S);
                size_t l0 = 0, f0 = 0, l1 = 0, f1 = 0;   // stage 0 launched / finished, stage 1 launched / finished
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;
                auto fail = [&](const std::string& why) -> bool {
                    pl_drain();
                    e = why.empty() ? std::string("a pipelined prompt window failed") : why;
                    return false;
                };
                while (f1 < N) {
                    if (stop_req.load()) return fail("cancelled");
                    // stage 0: one window at a time; window K+2 (K's parity) only once stage 1 has finished window K,
                    // whose hand-off K+2 overwrites
                    if (l0 < N && l0 == f0 && l0 < f1 + 2) {
                        const Win& w = wins[l0];
                        for (int t = 0; t < w.T; ++t) w0[(size_t) t] = (int32_t) cur[(size_t) (w.q + t)];
                        if (!PV[0][l0 & 1]->pl_launch(w.T, w0.data(), w.q, e)) return fail(e);
                        ++l0;
                    }
                    if (f0 < l0) {
                        typename O::VerifierT& v = *PV[0][f0 & 1];
                        if (v.service(win_pool_fn, PSD[f0 & 1], e) < 0) return fail(e);
                        if (v.done(e)) {
                            if (!v.pl_finish(nullptr, e) || !v.pl_commit_async(wins[f0].T, e)) return fail(e);
                            ++f0;
                        } else if (!e.empty()) return fail(e);
                    }
                    if (l1 < f0 && l1 == f1) {   // stage 1: the next window, its stage 0 done
                        const Win& w = wins[l1];
                        for (int t = 0; t < w.T; ++t) w1[(size_t) t] = (int32_t) cur[(size_t) (w.q + t)];
                        typename O::VerifierT& v = *PV[1][l1 & 1];
                        if (pl_mtp_live[l1 & 1] && !O::gpu_stream_wait_event(v.stream(), pl_mtp_ev[l1 & 1]))
                            return fail("pipeline: the wait for the drafter failed");   // it has read this parity's rows
                        if (!v.pl_launch(w.T, w1.data(), w.q, e)) return fail(e);
                        ++l1;
                    }
                    if (f1 < l1) {
                        typename O::VerifierT& v = *PV[1][f1 & 1];
                        if (v.service(win_pool_fn, PSD[f1 & 1], e) < 0) return fail(e);
                        if (v.done(e)) {
                            if (!v.pl_finish(nullptr, e) || !v.pl_commit_async(wins[f1].T, e)) return fail(e);
                            if (nonfinite_hit(v, "prompt")) return fail("non-finite logits (#879)");
                            const Win& w = wins[f1];
                            for (int t = 0; t < w.T; ++t) nx[(size_t) t] = (int32_t) cur[(size_t) (w.q + t + 1)];
                            if (req_mtp_active) {
                                std::string mtp_err;
                                if (!mtp.prefill(v.final_R(0), nx.data(), w.T, w.q, mtp_err, false)) {
                                    std::fprintf(stderr, "architec serve: WARNING: pipeline MTP prefill failed (%s); degrading request to non-MTP\n",
                                                 mtp_err.c_str());
                                    req_mtp_active = false;
                                } else {
                                    if (!O::gpu_event_record(pl_mtp_ev[f1 & 1], mtp.stream()))
                                        return fail("pipeline: event record failed");
                                    pl_mtp_live[f1 & 1] = true;
                                }
                            }
                            pp_reached = w.q + w.T;   // #471
                            ++f1;
                        } else if (!e.empty()) return fail(e);
                    }
                    if (drive.d.failed) return fail(drive.d.fail ? drive.d.fail : "the expert pool failed");
                }
                pl_drain();   // nothing in flight: both stages' commits and the drafter's rows have landed
                pl_mtp_live[0] = pl_mtp_live[1] = false;
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                std::fputs(archi_own::serve_proto::format_pp(b, pp_total, ms, pp_from).c_str(), stdout);
                O::progress_beat();
                std::fflush(stdout);
                return true;
            };
            // tokens [a, b) through the windows: commit all of them, then give the draft layer their residuals
            auto read_windows = [&](int64_t a, int64_t b, std::string& e) -> bool {
                // (ARCHI_LOGPOS reads every window's logits: the serial loop)
                // the pipelined prompt read stays two-stage (three or more stages read serially; only the decode
                // overlaps there)
                if (pipe && n_stages == 2 && pl_pw >= 1 && archi::env::get("ARCHI_LOGPOS") == nullptr)
                    return read_windows_pl(a, b, e);
                // every token is committed and the picks are discarded: no head sampling (see set_head_sampling)
                struct NoHeadSampling {
                    typename O::VerifierT& v;
                    explicit NoHeadSampling(typename O::VerifierT& x) : v(x) { v.set_head_sampling(false); }
                    ~NoHeadSampling() { v.set_head_sampling(true); }
                } no_head_sampling(ver);
                std::vector<int32_t> win((size_t) S), outw((size_t) S), nxt((size_t) S);
                for (int64_t q = a; q < b;) {
                    if (stop_req.load()) { e = "cancelled"; return false; }
                    const int T = wset.prompt_window(S, b - q);
                    for (int t = 0; t < T; ++t) {
                        win[(size_t) t] = (int32_t) cur[(size_t) (q + t)];
                        nxt[(size_t) t] = (int32_t) cur[(size_t) (q + t + 1)];
                    }
                    drive.d.layers = 0;
                    drive.d.experts = 0;
                    drive.d.failed = false;
                    if (!ver.run(T, win.data(), q, win_pool_fn, win_pool_user, outw.data(), e) || drive.d.failed) {
                        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
                        return false;
                    }
                    if (nonfinite_hit(ver, "prompt")) {   // (its commit is not needed: the next request reads from 0)
                        e = "non-finite logits (#879)";
                        return false;
                    }
                    // ARCHI_LOGPOS=<path>: the teacher-forced log-probability of every token read here (every token
                    // is committed and nxt[t] is the prompt's own next token), appended to <path>; the last column
                    // is that of ARCHI_LOGPOS_EXTRA (default 248046, <|im_end|>), so the end-of-turn mass a chat
                    // model puts on raw text can be taken out (upstream 06b82fe)
                    static std::FILE* logpos = []() -> std::FILE* {
                        if (archi_own::q4_ephemeral::runtime_ephemeral_active()) return nullptr;
                        const char* p = archi::env::get("ARCHI_LOGPOS");
                        return p != nullptr ? std::fopen(p, "ab") : nullptr;
                    }();
                    static const int32_t logpos_extra = [] {
                        const char* p = archi::env::get("ARCHI_LOGPOS_EXTRA");
                        return p != nullptr ? (int32_t) std::strtol(p, nullptr, 10) : (int32_t) 248046;
                    }();
                    if (logpos != nullptr && !ver.window_logprobs(nxt.data(), T, q, logpos_extra, logpos, e))
                        return false;
                    if (!ver.commit(T, e))
                        return false;
                    if (req_mtp_active) {
                        std::string mtp_err;
                        if (!mtp.prefill(ver.final_R_all(), nxt.data(), T, q, mtp_err)) {
                            std::fprintf(stderr, "architec serve: WARNING: MTP prefill failed (%s); degrading request to non-MTP\n",
                                         mtp_err.c_str());
                            req_mtp_active = false;
                        }
                    }
                    q += T;
                    pp_reached = q;   // #471
                }
                // the batched prompt path (other queues), checkpoints and snapshots may follow: the last commit first
                if (!ver.wait_commit(e)) return false;
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                std::fputs(archi_own::serve_proto::format_pp(b, pp_total, ms, pp_from).c_str(), stdout);
                O::progress_beat();
                std::fflush(stdout);
                return true;
            };
            // the batched path's slots are lent just before its first run and given back (refilled) before a window
            // reads - so the windows always see the whole expert cache - or once the prompt is read
            std::vector<std::pair<int32_t, int32_t>> lent_now;
            int64_t lent_chunk = 0;   // the chunk the lent slots hold the prompt path's buffers for
            // a residency index's GPU (a layer split: the stage that runs its layer; -1: CUDA0) and its cache
            auto stage_at = [&](int32_t i) -> int {
                int st = -1;
                while (st + 1 < (int) stages.size() && i / g.n_expert >= stages[(size_t) st + 1]->lb) ++st;
                return st;
            };
            auto refill = [&](std::string& e) -> bool {
                if (lent_now.empty()) return true;
                tr("refill start", (long long) lent_now.size());
                // each GPU's slots on its own queue (lent_now runs CUDA0's first, then each stage's), one wait each
                for (int st = -1; st < (int) stages.size(); ++st) {
                    typename O::ExpertCacheT& c = st < 0 ? xcache : stages[(size_t) st]->cache;
                    const typename O::OnDeviceT on(st < 0 ? -1 : stages[(size_t) st]->dev);
                    if (st < 0 && !multi_gpu && uma_slab_io.is_open() && !uma_arena_path.empty()) {
                        // Wave 6 Stage S1-2: direct 1x unbuffered refill straight into host-USM slab (0 WS bloat, 0 DMA).
                        const auto& lay_u = O::expert_layout();
                        std::vector<archi_own::q4_uma_io::DirectSlabItem> ditems;
                        ditems.reserve(lent_now.size());
                        for (const auto& [i, slot] : lent_now) {
                            if (stage_at(i) != st) continue;
                            const int64_t l = i / g.n_expert, eidx = i % g.n_expert;
                            ditems.push_back({lay_u.blob_offset(l, eidx), (size_t) lay_u.blob_bytes(l), c.device_slot(slot)});
                        }
                        if (!ditems.empty()) {
                            bool ok_u = false;
                            if (ditems.size() >= 8) {
                                archi_own::q4_uma_io::DirectSlabStats dsts;
                                ok_u = archi_own::q4_uma_io::load_direct_to_host_slab(uma_arena_path, ditems, 4, dsts, e);
                            } else {
                                std::vector<uint64_t> offs(ditems.size());
                                std::vector<size_t> szs(ditems.size());
                                std::vector<uint8_t*> dsts(ditems.size());
                                for (size_t k = 0; k < ditems.size(); ++k) {
                                    offs[k] = ditems[k].file_offset;
                                    szs[k] = ditems[k].bytes;
                                    dsts[k] = ditems[k].dst_ptr;
                                }
                                ok_u = uma_slab_io.read_batch(offs.data(), szs.data(), dsts.data(), (int) ditems.size());
                                if (!ok_u) e = "UMA direct refill failed";
                            }
                            if (!ok_u) return false;
                            std::atomic_thread_fence(std::memory_order_seq_cst);
                            for (const auto& [i, slot] : lent_now) {
                                if (stage_at(i) == st) host_res[(size_t) i] = slot;
                            }
                        }
                        continue;
                    }
                    bool any = false;
                    for (const auto& [i, slot] : lent_now) {   // D-4: queued, one wait (ARCHI_REFILL_BLOCKING=1: each)
                        if (stage_at(i) != st) continue;
                        // a transient source's blob is copied into fill_tmp, so each fill must be over before the next
                        const bool tb = srcp->transient(i / g.n_expert, i % g.n_expert);
                        const uint8_t* b = O::call_blob_to_copy(srcp, i / g.n_expert, i % g.n_expert, fill_tmp);
                        const int64_t nb = (int64_t) O::expert_layout().blob_bytes(i / g.n_expert);
                        if (b == nullptr || !(O::call_refill_blocking() || tb ? c.fill_slot_blocking(slot, b, e, nb)
                                                                      : c.fill_slot_queued(slot, b, e, nb)))
                            return false;
                        host_res[(size_t) i] = slot;
                        any = true;
                    }
                    if (any && !c.sync_queued(e)) return false;
                }
                res_upload();
                lent_now.clear();
                lent_chunk = 0;
                return true;
            };
            // lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
            // rounded up to 256), laid out in the last of the slots it may borrow
            auto lend = [&](int64_t tokens, std::string& e) -> bool {
                if (lend_first < 0) return true;                       // its own buffers: nothing to lend
                const int64_t want = std::min<int64_t>(o.prefill_chunk, (tokens + 255) / 256 * 256);
                if (!lent_now.empty()) {
                    if (want <= lent_chunk) return true;
                    if (!refill(e)) return false;
                }
                const int32_t first = std::max<int32_t>(lend_first, (int32_t) (xcache.slots() - lend_slots(want)));
                if (want != sp.chunk() || first != lend_first_now) {
                    if (!sp.relayout(want, xcache.device_slot(first), lend_bytes(first), e)) return false;
                    lend_first_now = first;
                }
                // CUDA0's layers, then each later stage's from its own cache (a slot number names a slot of the cache
                // of the GPU that runs the layer)
                const size_t end0 = stages.empty() ? host_res.size() : (size_t) (stages[0]->lb * g.n_expert);
                for (size_t i = 0; i < end0; ++i)
                    if (host_res[i] >= first) {
                        lent_now.emplace_back((int32_t) i, host_res[i]);
                        host_res[i] = O::kNotResident;
                    }
                for (size_t j = 0; j < stages.size(); ++j) {
                    typename O::GpuStage& st = *stages[j];
                    const int32_t sf = std::max<int32_t>(
                        st_lend_first[j], (int32_t) (st.cache.slots() - lend_slots_of(st.cache, st.ss, st.dev, want)));
                    if (want != st.sp.chunk() || sf != st_lend_first_now[j]) {
                        const typename O::OnDeviceT on(st.dev);
                        if (!st.sp.relayout(want, st.cache.device_slot(sf), lend_bytes_of(st.cache, sf), e)) return false;
                        st_lend_first_now[j] = sf;
                    }
                    for (size_t i = (size_t) (st.lb * g.n_expert); i < (size_t) (st.le * g.n_expert); ++i)
                        if (host_res[i] >= sf) {
                            lent_now.emplace_back((int32_t) i, host_res[i]);
                            host_res[i] = O::kNotResident;
                        }
                }
                res_upload();
                lent_chunk = want;
                return true;
            };
            // --batch: a prompt read while slots are decoding goes one prompt chunk at a time (the same chunks as one
            // run: each run starts where the last ended, at a multiple of the chunk), and between two chunks the slots
            // decode for a share of the time the chunk took (ARCHI_BATCH_DECODE_SHARE, default 0.5), so a long
            // prompt does not stop the others.  The slots' windows then see the cache without the slots this prompt
            // borrowed (marked missing: those experts run on the CPU), never a prompt buffer (#465).
            static const double decode_share = [] {
                const char* v = archi::env::get("ARCHI_BATCH_DECODE_SHARE");
                return v != nullptr ? std::max(0.0, std::strtod(v, nullptr)) : 0.5;
            }();
            bool batch_fatal = false;
            int64_t il_parts = 0;   // the slots' windows run between this prompt's chunks
            double il_ms = 0;
            int64_t yielded_at = -1;   // BYIELD: the read stopped here and its slot holds it
            int yielded_slot = -1;
            // `BYIELD <slot>` (the server: a shorter request is waiting): at the next chunk boundary the part read so
            // far is copied into <slot> (this admission's own, or a free one the server reserved for a solo request),
            // the request ends with `YIELDED <slot> <tokens>` + DONE cancel, and the server sends it again later: it
            // continues from the slot with the same chunks (upstream #656's cooperative preemption, a slot as the park)
            auto read_part = [&](int64_t a0, int64_t b0, std::string& e) -> bool {
                if (o.batch <= 0) {
                    const int64_t cpu0 = sp.stats().experts_cpu;
                    if (!sp.run(ids.data() + a0, b0 - a0, a0, e)) return false;
                    // the measured share, which setup's warm-up writes into the config (--prefill-cpu-share)
                    if (O::cpu_share_setting() < 0.0 && sp.stats().experts_cpu > cpu0)
                        std::fprintf(stderr, "architec serve: prefill CPU share %.2f (measured)\n", sp.stats().cpu_share);
                    return true;
                }
                const int64_t C = std::max<int64_t>(sp.chunk(), 1);
                for (int64_t q = a0; q < b0;) {
                    const int64_t r = std::min(b0, q + C);
                    const auto tq = Clock::now();
                    if (!sp.run(ids.data() + q, r - q, q, e)) return false;
                    q = r;
                    if (q >= b0) continue;
                    int ys = -1;
                    {   // a BSTOP that came meanwhile ends its slot at its next window; a BYIELD is for this read
                        struct DrainCtx {
                            std::vector<BSlot>& bs;
                            int& ys;
                        } dctx{bs, ys};
                        in_queue.drain_prompt_controls(
                            [](void* c, int b) {
                                auto& d = *static_cast<DrainCtx*>(c);
                                if (b >= 0 && b < (int) d.bs.size()) d.bs[(size_t) b].stop = true;
                            },
                            [](void* c, int slot) { static_cast<DrainCtx*>(c)->ys = slot; },
                            &dctx);
                    }
                    if (ys >= 0) {
                        // only where the rest is read the same way after it (more than a chunk and more than a short
                        // read left), text only, and into a slot that is not decoding
                        const bool can = ys < (int) bs.size() && !bs[(size_t) ys].active &&
                                         (admit_slot < 0 || ys == admit_slot) && req_imgs.empty() && o.prompt_cache > 0 &&
                                         b0 - q > std::max<int64_t>(C, o.short_read);
                        std::string ye;
                        const auto ty = Clock::now();
                        std::vector<int32_t> pre(ids.begin(), ids.begin() + q);
                        if (can && copy_to_slot(ys, pre, ye)) {
                            BSlot& sl = bs[(size_t) ys];
                            sl = BSlot{};
                            sl.ids = std::move(pre);
                            sl.cached = true;
                            sl.partial = true;
                            sl.partial_from0 = read_from == 0 || resumed_from0;
                            sl.cvec = cvec_cached;
                            sl.cvec_scale = cvec_scale_cached;
                            for (const typename O::ConvCheckpoint& c : checks)   // the root / periodic checkpoints of this read
                                if ((int64_t) c.ids.size() <= q && std::equal(c.ids.begin(), c.ids.end(), ids.begin(),
                                        [](int32_t xa, int64_t yb) { return (int64_t) xa == yb; }))
                                    sl.checks.push_back(c);
                            yielded_at = q;
                            yielded_slot = ys;
                            std::fprintf(stderr, "architec batch: the prompt read gives way at %lld of %lld tokens; slot %d "
                                                 "holds it (copied in %.1f ms)\n", (long long) q, (long long) n, ys,
                                         std::chrono::duration<double, std::milli>(Clock::now() - ty).count());
                            e = "yield";
                            return false;
                        }
                        if (can) bs[(size_t) ys].cached = false;   // half written
                        std::fprintf(stderr, "architec batch: BYIELD %d not taken at %lld of %lld%s%s\n", ys, (long long) q,
                                     (long long) n, ye.empty() ? "" : ": ", ye.c_str());
                    }
                    if (decode_share <= 0.0 || !batch_on()) continue;
                    const double budget = decode_share * std::chrono::duration<double, std::milli>(Clock::now() - tq).count();
                    const auto td = Clock::now();
                    in_prompt_read = true;
                    do {
                        if (!batch_step()) {
                            in_prompt_read = false;
                            batch_fatal = true;
                            e = "a batch window failed";
                            return false;
                        }
                    } while (batch_on() && std::chrono::duration<double, std::milli>(Clock::now() - td).count() < budget);
                    in_prompt_read = false;
                    ++il_parts;
                    il_ms += std::chrono::duration<double, std::milli>(Clock::now() - td).count();
                    if (trace) {
                        std::fprintf(stderr, "architec trace: prompt chunk to %lld, then the slots decoded %.0f ms\n",
                                     (long long) q, std::chrono::duration<double, std::milli>(Clock::now() - td).count());
                        std::fflush(stderr);
                    }
                }
                return true;
            };
            apply_pending(true);
            if (!adapt_tick(true)) {   // --adapt-async: the round in flight lands before the prompt lends any slot
                std::fputs(archi_own::serve_proto::format_err("an adaptive refill failed").c_str(), stdout);
                return 1;
            }
            // per-request sampling for the verify window's head (greedy when temperature is absent)
            typename O::SamplerParamsT req_sp;
            req_sp.greedy = req_temperature <= 0.0f;
            req_sp.temperature = req_temperature;
            req_sp.top_p = req_top_p;
            req_sp.top_k = req_top_k;
            req_sp.seed = req_seed ? req_seed
                                   : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
            req_sp.min_p = std::clamp(req_min_p, 0.0f, 1.0f);
            req_sp.top_nsigma = (std::isfinite(spec.top_nsigma) && spec.top_nsigma > 0.0f) ? spec.top_nsigma : -1.0f;   // solo + batch slots (slot_sp = req_sp)
            req_sp.penalty_last_n = std::max(req_penalty_last_n, 0);
            req_sp.penalty_repeat = req_penalty_repeat;
            req_sp.penalty_freq = req_penalty_freq;
            req_sp.penalty_present = req_penalty_present;
            req_sp.counter = 0;
            if (!ver.set_logit_bias(req_bias, err) || (pipe && !ver_b.set_logit_bias(req_bias, err))) {
                std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                return 1;
            }
            archi_own::lang_guard::LangGuardPhaseTracker lg_tracker;
            req_sp.ctx_bias_mask = nullptr;
            req_sp.ctx_bias_scale = 0.0f;
            req_sp.ctx_prev_ja_mask = 0u;
            if (req_has_guard_bias || req_has_ctx_bias) {
                if (!ensure_rt_ctl(err)) {
                    std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                    return 1;
                }
                if (req_has_ctx_bias) {
                    if (!ensure_ctx_mask(ctx_words.size(), err)) {
                        std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                        return 1;
                    }
                    std::memcpy(h_ctx_mask, ctx_words.data(), ctx_words.size() * sizeof(uint32_t));
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    // Wave 4a MTP x Language Guard: the drafter reads the JA-ending ids as a bitset to decide, on the device, whether
                    // the token before a draft ends in Japanese (the verifier's per-window ctx_prev_ja_mask cannot know the drafts)
                    if (use_mtp && !ensure_ends_ja_mask(bias_registry.meta().ends_ja_ids, (int64_t) n_vocab, err)) {
                        std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                        return 1;
                    }
                }
                lg_tracker.reset(bias_registry.meta(), archi_own::lang_guard::parse_bias_phase(spec.bias_phase),
                                 spec.bias_code_exempt != 0, spec.bias_relax_run, &req_bias, req_has_ctx_bias, req_ctx_pen);
                const float init_sc = req_has_guard_bias ? lg_tracker.active_scale() : 0.0f;
                archi_own::rt_ctl::set_bias_scale(h_rt_ctl, init_sc);
                req_sp.bias_scale = req_has_guard_bias ? init_sc : 1.0f;
                if (req_has_ctx_bias) {
                    req_sp.ctx_bias_mask = m_ctx_mask;
                    req_sp.ctx_bias_scale = lg_tracker.active_ctx_scale();
                    req_sp.ctx_prev_ja_mask = 0u;
                    archi_own::rt_ctl::set_ctx_bias_scale(h_rt_ctl, req_sp.ctx_bias_scale);
                }
            } else {
                lg_tracker.reset_inactive();
                req_sp.bias_scale = 1.0f;
            }
            // Re-derives the ctx penalty for a window about to be verified and pushes it to both verifiers only on change.
            auto ctx_sync = [&](const int32_t* win_tokens, int T) {
                if (!req_has_ctx_bias) return;
                const float csc = lg_tracker.active_ctx_scale();
                const uint32_t pmask = (csc != 0.0f) ? lg_tracker.compute_prev_ja_mask(win_tokens, T) : 0u;
                if (csc != req_sp.ctx_bias_scale || pmask != req_sp.ctx_prev_ja_mask) {
                    req_sp.ctx_bias_scale = csc;
                    req_sp.ctx_prev_ja_mask = pmask;
                    ver.set_ctx_bias(m_ctx_mask, csc, pmask);
                    if (pipe) ver_b.set_ctx_bias(m_ctx_mask, csc, pmask);
                    archi_own::rt_ctl::set_ctx_bias_scale(h_rt_ctl, csc);
                }
            };
            ver.set_sampling(req_sp);
            if (pipe) ver_b.set_sampling(req_sp);   // (reaches the later stage's odd verifier)
            if (use_mtp) {
                mtp.set_draft_sampling(req_sp);
                if (req_has_guard_bias && stage_ver(n_stages - 1).device() == mtp.device()) {
                    const float* d_bias_ptr = stage_ver(n_stages - 1).logit_bias_device();
                    mtp.set_draft_bias(d_bias_ptr, &h_rt_ctl->bias_scale, &m_rt_ctl->bias_scale);
                } else {
                    mtp.set_draft_bias(nullptr, nullptr, nullptr);
                }
                // Wave 4a: the context bias in the draft graphs (the mask, its scale as the host / the graphs read it, the JA-ending bitset)
                if (req_has_ctx_bias && m_ends_ja_mask != nullptr && stage_ver(n_stages - 1).device() == mtp.device())
                    mtp.set_draft_ctx_bias(m_ctx_mask, &h_rt_ctl->ctx_bias_scale, &m_rt_ctl->ctx_bias_scale, m_ends_ja_mask);
                else
                    mtp.set_draft_ctx_bias(nullptr, nullptr, nullptr, nullptr);
            }
            {   // aux_cpus=0|1: where the non-pool, non-host threads run for this request (-1 = the start-up --aux-cpus); moves
                // threads only.  An enabled placement is swept at every request: it catches threads created since.
                static const bool aux_start = O::aux_cpus_enabled();
                const bool was_on = O::aux_cpus_enabled();
                const bool want = req_aux_cpus < 0 ? aux_start : req_aux_cpus != 0;
                O::aux_cpus_set_enabled(want);
                if (want != was_on)
                    std::fprintf(stderr, "architec serve: aux cpus %s for this request%s\n",
                                 O::aux_cpus_enabled() ? "ON" : "off",
                                 want && !O::aux_cpus_enabled() ? " (asked for, but no CPU is spare: see the start-up line)" : "");
            }
            drive.d.pcie_num = std::max(0, std::min(256, (int) std::lround(req_pcie_frac * 256.0)));
            drive.d.pcie_split = req_pcie_set ? nullptr : pcie_split_ptr;
            // a layer split: CUDA0's share as asked; a later GPU keeps its own (its link) unless the request sets one
            for (int st = 0; st < split_drive.n; ++st)
                split_drive.pcie_num[st] = st > 0 && !split_same && !stages[(size_t) st - 1]->pcie_reads ? 0
                                           : (st == 0 || split_same || req_pcie_frac != o.pcie_frac)
                                               ? drive.d.pcie_num : pcie_num_of(stages[(size_t) st - 1]->pcie_frac);
            if (pipe) for (int st = 0; st < split_drive.n; ++st) split_drive_b.pcie_num[st] = split_drive.pcie_num[st];
            sync_no_pcie();
            const int hist_n = std::min(req_sp.penalty_last_n, kPenaltyWindowCap);
            ver.set_history(hist_n > 0 ? d_hist : nullptr, hist_n);
            if (pipe) ver_b.set_history(hist_n > 0 ? d_hist : nullptr, hist_n);
            bool cancelled = false;
            tr("prompt start", n - 1);
            // The prompt is read in two parts when it has a turn boundary past `resume`: up to the last <|im_start|>
            // (the conversation so far), a checkpoint there, then the new turn's header.  The next request of the same
            // chat renders the same history - but not always the same header or the thinking of this reply - so that
            // checkpoint is the one it reuses.
            int64_t turn_at = -1;
            if (o.prompt_cache > 0 && o.turn_token >= 0)
                for (int64_t i = n - 1; i > resume; --i)
                    if (ids[(size_t) i] == o.turn_token) { turn_at = i; break; }
            // #458 (opt-in): a short turn of --tail-role-token's role right before the new assistant turn (the
            // server's trailing reasoning-effort turn) stays out of the checkpoint, so the next request - another
            // effort, or the next turn of the chat - finds the conversation without it
            if (turn_at > 0 && o.tail_role_token >= 0)
                for (int64_t i = turn_at - 1; i > resume; --i)
                    if (ids[(size_t) i] == o.turn_token) {
                        if (ids[(size_t) i + 1] == o.tail_role_token) turn_at = i;
                        break;
                    }
            // A prompt read from token 0 also stops at its FIRST turn boundary: the end of the system prompt (with
            // the tools), which every new chat of the same client shares.  That checkpoint becomes the chain's root,
            // which the retention policy pins (conv_cache.hpp), so the next new chat reads only what comes after it.
            // (PR #65, code-martin.)  Only for a system prompt of --prompt-cache-root tokens or more: a small one
            // is cheaper to read again than the extra part costs (~0.3 s).
            const int64_t last_turn = turn_at;   // ckpt=0 drops the split there, the root is still looked for before it
            if (!req_ckpt) turn_at = -1;
            int64_t root_at = -1;
            if (o.prompt_cache > 0 && o.turn_token >= 0 && o.prompt_cache_root > 0 && (read_from == 0 || resumed_from0))
                for (int64_t i = 1; i < last_turn; ++i)
                    if (ids[(size_t) i] == o.turn_token) {
                        if (i >= o.prompt_cache_root) root_at = i;
                        break;
                    }
            static const bool message_checkpoint = [] {
                const char* e = archi::env::get("ARCHI_CACHE_MESSAGE_BOUNDARY");
                return e != nullptr && std::strtol(e, nullptr, 10) != 0;
            }();
            // Only add a snapshot; the existing token and image checks still decide reuse.
            const int64_t message_at = message_checkpoint && !multi_gpu && o.prompt_cache > 0
                ? O::message_checkpoint_boundary(ids, resume, turn_at, o.turn_token) : -1;
            // pin=N (opt-in): one more place the prompt is read to and checkpointed.  One pinned prefix at a time: a
            // new pin replaces the old; it needs room for the root, the pin and a rotating checkpoint
            int64_t pin_at = -1;
            auto pin_checkpoint = [&](int64_t L) {
                bool found = false;
                for (typename O::ConvCheckpoint& c : checks) {
                    c.pinned = (int64_t) c.ids.size() == L;
                    found = found || c.pinned;
                }
                return found;
            };
            if (req_pin > 0) {
                if (o.prompt_cache < 3 || !req_ckpt)
                    std::fprintf(stderr, "architec serve: pin=%lld ignored: %s\n", (long long) req_pin,
                                 req_ckpt ? "it needs --prompt-cache 3 or more" : "ckpt=0 keeps no checkpoint");
                else if (req_pin >= n - 1)
                    std::fprintf(stderr, "architec serve: pin=%lld ignored: the prefix must be shorter than the prompt "
                                 "(%lld tokens)\n", (long long) req_pin, (long long) n);
                else if (req_pin > read_from) pin_at = req_pin;
                else if (!pin_checkpoint(req_pin))
                    std::fprintf(stderr, "architec serve: pin=%lld: the cache has no checkpoint there to pin (it resumed from "
                                 "%lld)\n", (long long) req_pin, (long long) read_from);
            }
            std::vector<int64_t> cuts = {reread_to, root_at, message_at, turn_at, n - 1};
            if (pin_at >= 0) {
                cuts.push_back(pin_at);
                std::sort(cuts.begin(), cuts.end());   // the skipped -1s first, n - 1 still last
            }
            int64_t at = read_from;
            int64_t bat_tokens = 0;   // this request's batched parts, for sr_cost: their tokens and ms (lend, refill)
            double bat_ms = 0;
            for (const int64_t to : cuts) {
                if (to <= at) continue;
                err.clear();
                const bool win = windows_ok(at, to);
                const auto tpart = Clock::now();
                if (win && !refill(err)) {
                    std::fputs(archi_own::serve_proto::format_err("refilling a lent slot failed: " + err).c_str(), stdout);
                    return 1;
                }
                if (!win && !lend(to - at, err)) {
                    std::fputs(archi_own::serve_proto::format_err(
                                   "lending the prompt path its slots failed: " + err).c_str(), stdout);
                    return 1;
                }
                const auto tsp = Clock::now();
                const bool sp_ok = win ? read_windows(at, to, err) : read_part(at, to, err);
                {
                    const auto now = Clock::now();
                    if (win) {   // a refill before the windows is the batched part's
                        bat_ms += std::chrono::duration<double, std::milli>(tsp - tpart).count();
                        if (sp_ok) sr_cost.add_windows(to - at, std::chrono::duration<double, std::milli>(now - tsp).count(), at);
                    } else {
                        bat_tokens += to - at;
                        bat_ms += std::chrono::duration<double, std::milli>(now - tpart).count();
                    }
                }
                if (trace) {
                    std::fprintf(stderr, "architec trace: read %lld tokens (%s) in %.1f ms\n", (long long) (to - at),
                                 win ? "windows" : "batched",
                                 std::chrono::duration<double, std::milli>(Clock::now() - tsp).count());
                    std::fflush(stderr);
                }
                if (!sp_ok && nf_hit) {   // #879: DONE nonfinite (the lent slots are refilled below)
                    cancelled = true;
                    break;
                }
                if (!sp_ok) {
                    if (yielded_at < 0 && (batch_fatal || !stop_req.load())) {
                        std::fprintf(stderr, "architec serve: %s\n", err.c_str());
                        std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                        return 1;
                    }
                    cancelled = true;   // stopped while reading the prompt: refill the lent slots below, then DONE cancel
                    break;
                }
                at = to;
                // the turn boundary's checkpoint (the next request of the chat resumes there) is only staged now and
                // goes to RAM after the reply (finish_staged)
                if ((to == turn_at || to == root_at || to == message_at || to == pin_at) &&
                    !checkpoint_at(to, nullptr, to == message_at && to != turn_at && to != root_at && to != pin_at,
                                   to == turn_at && to != root_at && to != message_at && to != pin_at)) {   // the tail kind leaves first
                    std::fputs(archi_own::serve_proto::format_err("saving a conversation checkpoint failed").c_str(),
                               stdout);
                    return 1;
                }
                if (to == pin_at && !pin_checkpoint(pin_at))
                    std::fprintf(stderr, "architec serve: pin=%lld: its checkpoint was not kept\n", (long long) pin_at);
                if (trace && to == message_at)
                    std::fprintf(stderr, "architec serve: message boundary checkpoint: %lld tokens, %lld tail\n",
                                 (long long) message_at, (long long) (turn_at - message_at));
            }
            const auto tref = Clock::now();
            if (!refill(err)) {
                std::fputs(archi_own::serve_proto::format_err("refilling a lent slot failed: " + err).c_str(), stdout);
                return 1;
            }
            if (bat_tokens > 0 && !cancelled) {
                sr_cost.add_batched(bat_tokens,
                                    bat_ms + std::chrono::duration<double, std::milli>(Clock::now() - tref).count(),
                                    read_from);
            }
            if (!o.short_read_given) {
                const int64_t lim = sr_cost.limit_now(read_from);
                if (lim >= 0 && (sr_cost.said < 0 || std::llabs(lim - sr_cost.said) * 4 > std::max<int64_t>(sr_cost.said, 4))) {
                    std::fprintf(stderr, "architec serve: short reads go through the verify windows up to %lld tokens (a "
                                 "window token %.1f ms, a batched read %.0f ms + %.1f ms a token)\n", (long long) lim,
                                 sr_cost.window_ms(read_from), sr_cost.batched_ms(0, read_from),
                                 sr_cost.batched_ms(1, read_from) - sr_cost.batched_ms(0, read_from));
                    sr_cost.said = lim;
                }
            }
            tr("prompt done (slots refilled)");
            if (il_parts > 0)
                std::fprintf(stderr, "architec batch: the prompt was read in %lld parts, the slots decoding %.0f ms between "
                                     "them\n", (long long) il_parts + 1, il_ms);
            const double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
            std::fputs(archi_own::serve_proto::format_reused(resume).c_str(), stdout);   // the prompt is read; the first window comes next
            std::fflush(stdout);
            // the verify windows: the first holds the last prompt token alone
            int64_t p = n - 1;
            int32_t x = (int32_t) ids[(size_t) (n - 1)];
            // (the drafter writes max_t - 1 drafts: 8 rows with --pipeline-windows 2)
            const size_t DS = (size_t) std::max(S, use_mtp ? mtp.max_t() : 0);
            std::vector<int32_t> drafts(DS, 0), window((size_t) S), outv((size_t) S);
            std::vector<float> dprob(DS, 0.0f);
            int n_drafts_made = 0;   // P9-1: the drafts the last mtp.draft() made (a window can be as long as this + 1)
            std::vector<int32_t> sbuf((size_t) S, 0);
            const bool sfx_on = o.suffix_draft > 0 || o.lookup_chain > 0;
            if (sfx_on) {
                sfx.reset();
                for (int64_t t : ids) sfx.append((int32_t) t);
            }
            if (o.lookup_chain > 0) {
                O::call_extra_sources_reset();
                for (int64_t t : ids) { const int32_t t32 = (int32_t) t; O::call_extra_sources_append(&t32, 1); }
            }
            bool first_window = true;
            int64_t produced_n = 0, sfx_windows = 0, sfx_drafts = 0, sfx_ok = 0;
            int64_t chain_windows = 0, chain_drafts = 0, chain_ok = 0;   // --lookup-chain's own counts
            int64_t t2_rej[8] = {}, t2_hit[8] = {};   // ARCHI_MTP_TOP2: rejections inside the MTP drafts by depth, runner-up hits
            int64_t dp_tested[8] = {}, dp_ok[8] = {};   // ARCHI_SPEC_DEPTH=1: MTP drafts tested / accepted by depth
            std::vector<int32_t> cbuf((size_t) S, 0), ctail;
            typename O::PromptLookupSourceT lookup_src(sfx);
            static const bool chain_fixed = archi::env::get("ARCHI_LOOKUP_CHAIN_FIXED") != nullptr;   // no policy gate
            int64_t draft_offered = 0, draft_accepted = 0;
            // what the session holds once this request is done: the prompt read so far, then every committed token
            std::vector<int32_t> consumed;
            consumed.reserve((size_t) (n + max_new + S));
            for (int64_t i = 0; i < n - 1; ++i) consumed.push_back((int32_t) ids[(size_t) i]);
            const char* finish = "length";
            const Clock::time_point d0 = Clock::now();
            // ARCHI_DECODE_TIMING=1: where a request's decode time goes (one line per request)
            static const bool dec_timing = archi::env::get("ARCHI_DECODE_TIMING") != nullptr;
            struct DecSnap {
                double wait, pool, host, plan, actq, jobs, run;
                int64_t misses, entries, hits, pcie;
            };
            auto dec_snap = [&]() {
                return DecSnap{ver.ms_wait, ver.ms_pool, ver.ms_host, drive.d.ms_plan, drive.d.ms_actq, drive.d.ms_jobs,
                               drive.d.ms_run, drive.d.multi_misses, drive.d.multi_entries, drive.d.cache_hits,
                               drive.d.pcie_experts};
            };
            const DecSnap ds0 = dec_snap();
            double dt_run = 0, dt_commit = 0, dt_draft = 0, dt_pre = 0, dt_join = 0, dt_adapt = 0;
            const int64_t adapt_swaps0 = adapt_swaps_n, adapt_sync0 = adapt_sync_n;
            int64_t dec_windows = 0, dec_T = 0;
            const int64_t decode_hits0 = drive.d.cache_hits;
            // the expert tiers this request read from (DONE's RAM / file blobs and file MB)
            const int64_t ram0 = src.ram_reads(), files0 = src.file_reads();
            const uint64_t file_bytes0 = src.file_read_bytes();
            const int64_t decode_look0 = drive.d.cache_hits + drive.d.cache_admitted + drive.d.cache_refused;
            const int64_t offload0 = drive.d.offload_entries;   // #588
            if (cancelled) finish = nf_hit ? "nonfinite" : "cancel";
            // ======== --pipeline-windows 2: the decode windows with the two cards overlapped ========
            // LAYER SPLIT, same process only: this loop drives every stage's verifiers and GDN snapshots itself.
            // Stage 0 (the first card) runs window K+1 while stage 1 verifies window K, on the guess that K is accepted
            // whole and that its bonus token is the drafter's.  The drafter, teacher-forced through K+1's drafts,
            // guesses K+1's bonus and drafts K+2 while stage 1 runs K+1.  A wrong guess costs the speculative window:
            // stage 0's GDN state comes back from a snapshot and K's commit is replayed with its real count (the
            // window's own commit inputs are intact in its parity's verifier).  Stage 1 never runs a speculative
            // window, and the tokens are picked by the serial loop's rules (sampled requests with the same Philox draw
            // per position).  The windows are cut differently, and a window row's rounding can depend on the window's
            // rows (B70 + 4070 and the B70 alone, ARCHI_IQ_MT_MIN=1: a near-tie flipped as it does between serial
            // runs with another --spec-min-p), so greedy output is not bit for bit the serial loop's.
            bool pl_ran = false;
            const bool pl_want = pipe && pl_pw >= 2 && pl_snap_ok;
            const char* pl_serial = !pl_want ? nullptr
                                  : hist_n > 0 ? "repetition penalties (penalty_last_n)"
                                  : mtp.coupled() ? "coupled draft sampling"
                                  : req_logprobs >= 0 ? "log-probabilities"
                                  : o.lookup_chain > 0 ? "--lookup-chain" : nullptr;
            if (pl_serial != nullptr) {   // said once per reason
                static std::set<std::string> said;
                if (said.insert(pl_serial).second)
                    std::fprintf(stderr, "architec serve: --pipeline-windows: a request with %s decodes serially\n",
                                 pl_serial);
            }
            if (pl_want && pl_serial == nullptr && !cancelled && produced_n < max_new && kvg.on &&
                !kvg_ensure(std::min<int64_t>(o.max_context, p + max_new + 2 * (int64_t) O::kVerifyMaxT + 64),
                            adapt_quiesce)) {
                std::fputs(archi_own::serve_proto::format_err("the K/V cannot grow: no VRAM is left").c_str(), stdout);
                return 1;
            }
            if (pl_want && pl_serial == nullptr && !cancelled && produced_n < max_new) {
                pl_ran = true;
                if (!pl_prepare(err)) {
                    std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                    return 1;
                }
                struct PW {
                    int T = 0, seq = 0;
                    int64_t p = 0;
                    int32_t tok[8] = {};
                    float prob[8] = {};    // prob[i]: the drafter's probability of tok[i + 1]
                    float p_on = 0.0f;     // the chain's estimate that the window before is accepted whole, tok[0] its bonus
                    // launched: on stage 0; finished: done on every front stage (all but the last); s1: on the last
                    bool ready = false, launched = false, finished = false, s1 = false, s1_done = false;
                    int fr = 0;            // front stages done
                    bool fl = false;       // in flight on front stage `fr`
                    uint32_t com = 0;      // the front stages it was committed on speculatively (bit per stage)
                    bool spec = false;     // launched speculatively (behind the window before, ahead of its verdict)
                    bool made = false;     // made from a chain (its outcome can be scored even when the gate held it)
                    bool sfx = false;      // a lookup window (the suffix drafter's drafts)
                    int sfx_match = 0;
                };
                // front stage `st`'s verifier of w's parity, and the last stage's
                auto VF = [&](int st, const PW& w) -> typename O::VerifierT& { return stage_ver_p(st, w.seq & 1); };
                auto V1 = [&](const PW& w) -> typename O::VerifierT& { return *PV[1][w.seq & 1]; };
                auto SDf = [&](const PW& w) { return (void*) PSD[w.seq & 1]; };
                const float theta = pl_theta;
                const int force_miss = pl_force_miss;
                static const bool pl_log = O::call_pipe_dbg_env("ARCHI_PIPELINE_LOG") != nullptr;
                // the snapshot of the GDN state window `seq` reads on front stage `st` (overlapped: before its launch
                // there, on the stage's side stream)
                auto snap_take = [&](int st, int seq) -> bool {
                    if (!pl_snap_overlap) return true;
                    PlSnap& sn = pl_snaps[(size_t) st];
                    if (sn.bytes == 0) return true;
                    const typename O::OnDeviceT on(sn.dev);
                    const typename O::GpuStreamT cs = pl_stream[(size_t) st];
                    const int q = seq & 1;
                    return O::gpu_event_record(sn.pre[q], cs) &&
                           O::gpu_stream_wait_event(sn.side, sn.pre[q]) &&
                           O::gpu_copy_async(sn.buf[q], sn.state, sn.bytes, sn.side) &&
                           O::gpu_event_record(sn.ev[q], sn.side);
                };
                PW A, B, D;              // A: the oldest window not verified; B: the next; D: a wrong speculative window
                bool doomed = false;     // D still runs: when it finishes, stage 0 goes back to undo_w's real commit
                PW undo_w;
                int undo_keep = 0;
                int32_t undo_ple[2] = {-1, -1};
                int chain_kind = 0;      // 1: after an on-path verdict (A's drafts forced); 2: fresh (A's drafts from it)
                bool early_used = false;
                bool b_done = false;     // B has been made from the chain in flight
                int chain_n = 0;
                int64_t pl_spec = 0, pl_on = 0, pl_undo = 0, pl_gate = 0, pl_fm = 0;
                std::vector<int32_t> outp(8, 0);
                bool ending = false;
                A.T = 1;
                A.p = p;
                A.tok[0] = x;
                A.ready = true;
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;
                // an error ends the engine, as the serial loop's do: every GPU wait is released first (#267), so no
                // window in flight keeps spinning on a flag nobody raises (the asynchronous tier's job does host work
                // alone: it ends)
                auto die = [&](const std::string& m) -> int {
                    std::fprintf(stderr, "architec serve: pipelined decode: %s\n", m.c_str());
                    O::diag_pipeline_fn().store(nullptr);
                    O::release_gpu_waits(stderr);
                    if (ajob) {
                        ajob->wait();
                        adapt_ctl.clear_pipelined();
                    }
                    std::fputs(archi_own::serve_proto::format_err(m).c_str(), stdout);
                    std::fflush(stdout);
                    return 1;
                };
                // ARCHI_PIPELINE_TRACE=<file>: every event of the loop with its time (appended per request)
                static const char* pl_trace_path = O::call_pipe_dbg_env("ARCHI_PIPELINE_TRACE");
                std::string pl_trace;
                const Clock::time_point pl_tr0 = Clock::now();
                auto pl_tr = [&](const char* ev, int seq, int x0 = 0, int x1 = 0) {
                    if (pl_trace_path == nullptr) return;
                    char b[96];
                    std::snprintf(b, sizeof b, "%.3f %s %d %d %d\n",
                                  std::chrono::duration<double, std::milli>(Clock::now() - pl_tr0).count(), ev, seq, x0, x1);
                    pl_trace += b;
                };
                auto pump0 = [&](PW& w) -> bool {   // w's front stage in flight
                    if (!w.fl) return true;
                    typename O::VerifierT& v = VF(w.fr, w);
                    // a doomed window (its guess was wrong) gets empty plans: no expert work on the CPU or the GPU for
                    // its remaining layers, so it frees stage 0 and the pool sooner (its rows are discarded and the
                    // undo restores everything it wrote).  ARCHI_PIPELINE_DOOM_SKIP=0: served in full.
                    static const bool doom_skip = [] { const char* e = O::call_pipe_dbg_env("ARCHI_PIPELINE_DOOM_SKIP"); return e == nullptr || (int) std::strtol(e, nullptr, 10) != 0; }();
                    const bool skip = doom_skip && doomed && &w == &D;
                    if (v.service(skip ? nullptr : O::call_drive_pool_split, SDf(w), err) < 0) return false;
                    if (v.done(err)) {
                        if (!v.pl_finish(nullptr, err)) return false;
                        w.fl = false;
                        if (++w.fr == pl_nf) w.finished = true;
                        pl_tr("F0", w.seq, w.fr, w.spec);
                    }
                    return err.empty();
                };
                // the serial loop's window size over the chain's outputs from index `from` (`avail` of them)
                auto t_rule = [&](const float* pr, int from, int avail) {
                    int T = S_mtp;
                    if (req_spec_min_p > 0.0) {
                        T = 1;
                        while (T < S_mtp && from + T - 1 < avail && pr[from + T - 1] >= (float) req_spec_min_p) ++T;
                    }
                    return std::max(1, std::min(T, 1 + avail - from));
                };
                // B from the chain's outputs: its row 0 is the guess at index `base`, its drafts follow
                auto make_b = [&](const int32_t* oc, const float* op, int base, int avail, float pa) {
                    B = PW{};
                    if (base >= avail) return;
                    B.seq = A.seq + 1;
                    B.p = A.p + A.T;
                    B.tok[0] = oc[base];
                    B.T = t_rule(op, base + 1, avail);
                    for (int i = 1; i < B.T; ++i) {
                        B.tok[i] = oc[base + i];
                        B.prob[i - 1] = op[base + i];
                    }
                    B.p_on = pa * op[base];
                    if (force_miss > 0 && ++pl_fm % force_miss == 0) B.tok[0] = B.tok[0] == 0 ? 1 : 0;
                    B.ready = true;
                    B.made = true;
                };
                // The adaptive tier: the serial loop's rule, run at a verdict with nothing in flight on either card (no
                // speculative window, no rollback), its swaps landed there too (apply_pending).  Upstream adapts on a
                // thread beside the windows in flight, its copies fenced on the host; on the B70 the query of the tier's
                // copy event then did not return while a window waited for this loop, and the engine stalled.  A round
                // that falls on a verdict with a window in flight waits for the next idle one.
                // --adapt-async: the asynchronous tier beside the windows instead (see adapt_tick).  A stage is idle when
                // neither of its verifiers has a window in flight (a commit or a snapshot copy waits on nothing of the
                // host's)
                if (ajob) adapt_ctl.set_pipelined([&](int st) { return !PV[st][0]->in_flight() && !PV[st][1]->in_flight(); });
                double a_poll_ms = 0.0;
                bool pl_adapt_due = false;
                auto pl_adapt = [&]() -> bool {   // the blocking tier (--adapt-async 0)
                    apply_pending(true);
                    pl_adapt_due = pl_adapt_due || (rounds % std::max(1, o.adapt_every)) == 0;
                    if (!pl_adapt_due || drive.d.usage.empty() || o.adapt_every <= 0) return true;
                    pl_adapt_due = false;
                    return adapt();
                };
                // the serial loop's prompt lookup for a fresh window: where the text repeats an earlier stretch and the
                // drafter's own first guess agrees, the policy may take the lookup's continuation (up to S rows)
                std::vector<int32_t> pl_sbuf((size_t) (2 * S), 0);
                // a lookup window's continuation goes on past it: the next window (B) is taken from the same lookup and
                // speculated behind it (a copied stretch is mostly accepted whole).  ARCHI_PIPELINE_LOOKUP_PON: B's
                // estimate (default 0.75; 0 = no lookup B)
                static const float pl_lookup_pon = [] {
                    const char* v = O::call_pipe_dbg_env("ARCHI_PIPELINE_LOOKUP_PON");
                    return v ? (float) std::strtod(v, nullptr) : 0.75f;
                }();
                auto pick_lookup = [&](PW& w, const int32_t* chain0) {
                    if (o.suffix_draft <= 0 || w.seq == 0) return;
                    const int k = sfx.propose(2 * S - 1, pl_sbuf.data());
                    const int match = sfx.last_match();
                    if (k <= 0 || pl_sbuf[0] != chain0[0]) return;
                    const typename O::DraftPickT pk = policy.choose(w.T, std::min(k, S - 1), match);
                    if (!pk.lookup) return;
                    w.T = pk.t;
                    for (int i = 1; i < w.T; ++i) {
                        w.tok[i] = pl_sbuf[(size_t) i - 1];
                        w.prob[i - 1] = 1.0f;
                    }
                    w.sfx = true;
                    w.sfx_match = match;
                    const int rest = k - (w.T - 1);   // lookup tokens past w: B's row 0 (w's bonus guess) and its drafts
                    if (&w == &A && rest >= 1 && pl_lookup_pon > 0.0f && !b_done) {
                        B = PW{};
                        B.seq = A.seq + 1;
                        B.p = A.p + A.T;
                        B.T = std::min(S, rest);
                        for (int i = 0; i < B.T; ++i) B.tok[i] = pl_sbuf[(size_t) A.T - 1 + (size_t) i];
                        for (int i = 1; i < B.T; ++i) B.prob[i - 1] = 1.0f;
                        B.p_on = pl_lookup_pon;
                        B.ready = true;
                        B.made = true;
                        b_done = true;   // the chain in flight makes no B for this A
                        pl_tr("CD", A.seq + 1, 3, (int) (1000.0f * B.p_on));
                    }
                };
                const Clock::time_point pl_t0 = Clock::now();
                for (int st = 0; st < 2; ++st)
                    for (int par = 0; par < 2; ++par) O::get_pl_diag().v[st][par] = PV[st][par];
                O::diag_pipeline_fn().store(O::call_pl_diag_print);
                auto pw_bits = [](const PW& w) {
                    return (w.ready ? 1 : 0) | (w.launched ? 2 : 0) | (w.finished ? 4 : 0) | (w.com != 0 ? 8 : 0) |
                           (w.s1 ? 16 : 0) | (w.s1_done ? 32 : 0);
                };
                // per window class (0: fresh, 1: run speculatively ahead of its predecessor's verdict): the time from
                // the previous verdict, the tokens it emitted, how many
                double cls_ms[2] = {0, 0}, cls_tok[2] = {0, 0}, cls_n[2] = {0, 0};
                int64_t cal_n[10] = {}, cal_on[10] = {};   // per p_on decile: windows scored, on the path
                double last_verdict = 0.0;
                int64_t pl_disagree = 0, pl_late = 0;
                static const bool pl_prestage = [] {   // ARCHI_PIPELINE_PRESTAGE=0: B staged at its launch
                    const char* v = O::call_pipe_dbg_env("ARCHI_PIPELINE_PRESTAGE");
                    return v == nullptr || (int) std::strtol(v, nullptr, 10) != 0;
                }();
                static const bool pl_agree = [] {   // ARCHI_PIPELINE_AGREE=0: only the old chain's probabilities
                    const char* v = O::call_pipe_dbg_env("ARCHI_PIPELINE_AGREE");
                    return v == nullptr || (int) std::strtol(v, nullptr, 10) != 0;
                }();
                auto ms_now = [&]() { return std::chrono::duration<double, std::milli>(Clock::now() - pl_t0).count(); };
                while (true) {
                    O::get_pl_diag().iters.fetch_add(1, std::memory_order_relaxed);
                    O::get_pl_diag().a_seq.store(A.seq, std::memory_order_relaxed);
                    O::get_pl_diag().a_bits.store(pw_bits(A), std::memory_order_relaxed);
                    O::get_pl_diag().b_bits.store(pw_bits(B), std::memory_order_relaxed);
                    O::get_pl_diag().d_bits.store(pw_bits(D), std::memory_order_relaxed);
                    O::get_pl_diag().chain_kind.store(chain_kind, std::memory_order_relaxed);
                    O::get_pl_diag().chain_live.store(mtp.chain_live() ? 1 : 0, std::memory_order_relaxed);
                    O::get_pl_diag().doomed.store(doomed ? 1 : 0, std::memory_order_relaxed);
                    O::get_pl_diag().ending.store(ending ? 1 : 0, std::memory_order_relaxed);
                    // ---- --adapt-async: the round in flight moves on between verdicts too (at most every 0.5 ms)
                    if (ajob && adapt_ctl.state() != AState::Idle) {
                        const double t = ms_now();
                        if (t - a_poll_ms >= 0.5) {
                            a_poll_ms = t;
                            if (!adapt_tick(false, false)) return die("an adaptive refill failed");
                        }
                    }
                    // ---- every window in flight served
                    if ((doomed && !pump0(D)) || !pump0(A) || !pump0(B)) return die(err);
                    if (A.s1 && !A.s1_done) {
                        typename O::VerifierT& v = V1(A);
                        if (v.service(O::call_drive_pool_split, SDf(A), err) < 0) return die(err);
                        if (v.done(err)) {
                            if (!v.pl_finish(outp.data(), err)) return die(err);
                            A.s1_done = true;
                            pl_tr("F1", A.seq, A.T);
                        } else if (!err.empty()) return die(err);
                    }
                    if (drive.d.failed) return die(drive.d.fail ? drive.d.fail : "the expert pool failed");
                    // ---- a wrong speculative window has stopped (it is launched on no further stage once doomed):
                    // every front stage it ran on back to the verified window's real commit
                    if (doomed && !D.fl) {
                        for (int st = 0; st < pl_nf; ++st) {
                            if ((undo_w.com & (1u << st)) == 0) continue;
                            PlSnap& sn = pl_snaps[(size_t) st];
                            if (sn.bytes > 0) {
                                const typename O::OnDeviceT on(sn.dev);
                                if (!O::gpu_copy_async(sn.state, sn.buf[pl_snap_overlap ? (undo_w.seq & 1) : 0],
                                                             sn.bytes, pl_stream[(size_t) st]))
                                    return die("restoring the GDN snapshot failed");
                            }
                            if (st == 0) {
                                ss.ple_prev[0] = undo_ple[0];
                                ss.ple_prev[1] = undo_ple[1];
                            }
                            if (!VF(st, undo_w).pl_commit_async(undo_keep, err)) return die(err);
                        }
                        doomed = false;
                        ++pl_undo;
                        pl_tr("U", undo_w.seq, undo_keep);
                    }
                    if (ending) {
                        if (!doomed) break;
                        continue;
                    }
                    // ---- the drafter's chain, read as its outputs land (an event after each): a fresh A once its size
                    // is decided, then B once ITS size is decided - its bonus guess and a draft below spec_min_p (or
                    // S_mtp - 1 drafts) - so stage 0 need not wait for the whole chain
                    if (chain_kind != 0) {
                        const int k_ready = mtp.chain_outputs_ready(err);
                        if (k_ready < 0) return die(err);
                        if (chain_kind == 2 && !early_used) {
                            // A's size is decided by its first outputs: a draft below spec_min_p ends it (the serial
                            // loop's rule), so A goes to stage 0 as soon as that is known, not after all S_mtp - 1
                            const int k = k_ready;
                            bool decided = k >= S_mtp - 1;
                            if (!decided && req_spec_min_p > 0.0)
                                for (int j = 0; j < k; ++j)
                                    if (mtp.chain_prob()[j] < (float) req_spec_min_p) { decided = true; break; }
                            if (decided) {
                                A.T = t_rule(mtp.chain_prob(), 0, std::min(k, S_mtp - 1));
                                for (int i = 1; i < A.T; ++i) {
                                    A.tok[i] = mtp.chain_tok()[i - 1];
                                    A.prob[i - 1] = mtp.chain_prob()[i - 1];
                                }
                                pick_lookup(A, mtp.chain_tok());
                                A.ready = true;
                                early_used = true;
                                pl_tr("CE", A.seq, A.T);
                            }
                        }
                        const int r = mtp.chain_poll(err);
                        if (r < 0) return die(err);
                        const int k = r == 1 ? chain_n : k_ready;
                        const int32_t* oc = mtp.chain_tok();
                        const float* op = mtp.chain_prob();
                        if (r == 1 && chain_kind == 2 && !early_used) {
                            A.T = t_rule(op, 0, std::min(chain_n, S_mtp - 1));
                            for (int i = 1; i < A.T; ++i) {
                                A.tok[i] = oc[i - 1];
                                A.prob[i - 1] = op[i - 1];
                            }
                            pick_lookup(A, oc);
                            A.ready = true;
                            early_used = true;
                        }
                        if (!b_done && (chain_kind == 1 || early_used)) {
                            const int base = A.T - 1;                    // B's row 0: the guess of A's bonus
                            bool decided = r == 1 || k >= base + S_mtp;
                            if (!decided && k > base + 1 && req_spec_min_p > 0.0)
                                for (int j = base + 1; j < k; ++j)
                                    if (op[j] < (float) req_spec_min_p) { decided = true; break; }
                            if (decided) {
                                float pa = 1.0f;
                                if (chain_kind == 1) {
                                    // forced through A's drafts: its outputs there are the drafter's own picks from
                                    // A's verified predecessor, a better estimate of A's acceptance than the chain that
                                    // drafted A; a disagreement means A is unlikely to be accepted whole
                                    bool agree = true;
                                    for (int i = 0; i + 1 < A.T; ++i) {
                                        if (oc[i] != A.tok[i + 1]) agree = false;
                                        pa *= pl_agree ? op[i] : A.prob[i];
                                    }
                                    if (pl_agree && !agree) { pa = 0.0f; ++pl_disagree; }
                                } else {
                                    for (int i = 0; i + 1 < A.T; ++i) pa *= A.prob[i];
                                }
                                if (!A.sfx) make_b(oc, op, base, k, pa);   // a lookup window's bonus is not the chain's
                                // stage B now (its PLE rows from the tokens before it as they will be once A is
                                // committed whole), so its launch behind A is only the graph launch (never while a
                                // rollback is pending: B's verifier is the one the undo commit reads)
                                if (B.ready && B.p_on >= theta && pl_prestage && !VF(0, B).in_flight() && !doomed) {
                                    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
                                    for (int i = 0; i < A.T; ++i) { prev[0] = prev[1]; prev[1] = A.tok[i]; }
                                    if (!VF(0, B).prestage(B.T, B.tok, B.p, prev, err)) return die(err);
                                }
                                b_done = true;
                                pl_tr("CD", A.seq, chain_kind, (int) (1000.0f * B.p_on));
                                if (pl_log)
                                    std::fprintf(stderr, "architec pipeline: chain %d for p=%lld T=%d: B T=%d p_on %.3f (%d "
                                                         "outputs)\n", chain_kind, (long long) A.p, A.T, B.T, B.p_on, k);
                            }
                        }
                        if (r == 1) chain_kind = 0;
                    }
                    // ---- the front stages: A on its next one (never while a wrong window still holds a front stage's
                    // state)
                    if (A.ready && !A.fl && A.fr < pl_nf && !doomed) {
                        const int st = A.fr;
                        if (st == 0 && A.p + A.T > o.max_context) { ending = true; continue; }
                        if (ajob && st == 0) a_gap(0);   // --adapt-async: stage 0 is idle until this launch
                        if (!snap_take(st, A.seq)) return die("the GDN snapshot failed");
                        if (!VF(st, A).pl_launch(A.T, A.tok, A.p, err)) return die(err);
                        A.fl = true;
                        if (st == 0) A.launched = true;
                        pl_tr("L0", A.seq, A.T, st);
                    }
                    // ---- the front stages: B, speculatively, one stage behind A.  On each stage A is committed there
                    // (its snapshot taken first) right before B launches, as stage 0 alone did with two stages; B goes
                    // on a stage only once A has left it, so nothing is queued behind a window in flight there.
                    // ARCHI_PIPELINE_SPEC_DEPTH=k (debug): B runs speculatively on the first k front stages only
                    static const int pl_spec_depth = [] {
                        const char* v = O::call_pipe_dbg_env("ARCHI_PIPELINE_SPEC_DEPTH");
                        return v ? std::max(1, (int) std::strtol(v, nullptr, 10)) : 1 << 20;
                    }();
                    if (B.ready && !B.fl && B.fr < pl_nf && B.fr < pl_spec_depth && A.fr > B.fr && !doomed) {
                        const int st = B.fr;
                        if (st > 0 || (B.p_on >= theta && B.p + B.T <= o.max_context)) {
                            if (ajob && st == 0) a_gap(0);   // --adapt-async: stage 0 is idle until this launch
                            PlSnap& sn = pl_snaps[(size_t) st];
                            const typename O::GpuStreamT cs = pl_stream[(size_t) st];
                            if (sn.bytes > 0) {
                                const typename O::OnDeviceT on(sn.dev);
                                if (pl_snap_overlap ? !O::gpu_stream_wait_event(cs, sn.ev[A.seq & 1])
                                                    : !O::gpu_copy_async(sn.buf[0], sn.state, sn.bytes, cs))
                                    return die("the GDN snapshot failed");
                            }
                            if (st == 0) {
                                undo_ple[0] = ss.ple_prev[0];
                                undo_ple[1] = ss.ple_prev[1];
                            }
                            if (!VF(st, A).pl_commit_async(A.T, err) || !snap_take(st, B.seq) ||
                                !VF(st, B).pl_launch(B.T, B.tok, B.p, err))
                                return die(err.empty() ? std::string("the GDN snapshot failed") : err);
                            A.com |= 1u << st;
                            B.fl = true;
                            if (st == 0) {
                                B.launched = true;
                                B.spec = true;
                                ++pl_spec;
                            }
                            pl_tr("L0", B.seq, B.T, 10 + st);
                        } else {
                            B.ready = false;   // not worth it: A's verdict decides the next window
                            ++pl_gate;
                        }
                    }
                    // ---- the last stage: A, once every front stage is done
                    if (A.finished && !A.s1) {
                        if (chain_kind == 1 && !B.ready) ++pl_late;   // stage 0 idles until the chain has B
                        if (ajob) a_gap(1);   // --adapt-async: stage 1 is idle until this launch
                        ctx_sync(A.tok, A.T);
                        if (!V1(A).pl_launch(A.T, A.tok, A.p, err)) return die(err);
                        A.s1 = true;
                        pl_tr("L1", A.seq, A.T);
                    }
                    // ---- A's verdict
                    if (!A.s1_done) continue;
                    // the drafter must be idle before the next chain.  The chain needs nothing from the host, so this
                    // wait is bounded even with B (made from its first outputs) in flight on stage 0; in practice the
                    // chain ended long before a verdict that needs a whole stage-1 window.
                    while (chain_kind != 0 && mtp.chain_live())
                        if (mtp.chain_poll(err) < 0) return die(err);
                    if (chain_kind != 0 && !B.launched && !B.made) B = PW{};
                    chain_kind = 0;
                    int a = 0;
                    while (a < A.T - 1 && A.tok[a + 1] == outp[(size_t) a]) ++a;
                    if (!V1(A).pl_commit_async(a + 1, err)) return die(err);
                    for (int i = 0; i <= a; ++i) consumed.push_back(A.tok[i]);
                    draft_offered += A.T - 1;
                    draft_accepted += a;
                    ++rounds;
                    ++dec_windows;
                    dec_T += A.T;
                    const bool nf = nonfinite_hit(V1(A), "decode");   // #879: none of its tokens goes out
                    bool eos = false;
                    for (int i = 0; !nf && i <= a && produced_n < max_new && !eos; ++i) {
                        std::fputs(archi_own::serve_proto::format_token((int) outp[(size_t) i]).c_str(), stdout);
                        O::progress_beat();
                        ++produced_n;
                        if (req_has_guard_bias || req_has_ctx_bias) lg_tracker.on_token(outp[(size_t) i]);
                        if (sfx_on) sfx.append(outp[(size_t) i]);
                        eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outp[(size_t) i]) != o.eos_ids.end();
                    }
                    if (req_has_guard_bias || req_has_ctx_bias) {
                        const float next_sc = lg_tracker.active_scale();
                        if (req_has_guard_bias && next_sc != req_sp.bias_scale) {
                            req_sp.bias_scale = next_sc;
                            ver.set_bias_scale(next_sc);
                            if (pipe) ver_b.set_bias_scale(next_sc);
                            archi_own::rt_ctl::set_bias_scale(h_rt_ctl, next_sc);
                        }
                        if (req_has_ctx_bias) {   // ctx scale follows the same phase machine; the row mask is refreshed at the next launch
                            const float next_csc = lg_tracker.active_ctx_scale();
                            if (next_csc != req_sp.ctx_bias_scale) {
                                req_sp.ctx_bias_scale = next_csc;
                                ver.set_ctx_bias_scale(next_csc);
                                if (pipe) ver_b.set_ctx_bias_scale(next_csc);
                                archi_own::rt_ctl::set_ctx_bias_scale(h_rt_ctl, next_csc);
                            }
                        }
                    }
                    std::fflush(stdout);
                    if (nf) finish = "nonfinite";
                    else if (eos) finish = "stop";
                    else if (stop_req.load()) finish = "cancel";
                    const bool last = nf || eos || produced_n >= max_new || stop_req.load();
                    const bool on = !nf && B.launched && a == A.T - 1 && B.tok[0] == outp[(size_t) A.T - 1];
                    if (B.made) {   // the gate's calibration: would B have been on the path, by its estimate p_on
                        const bool would = a == A.T - 1 && B.tok[0] == outp[(size_t) A.T - 1];
                        const int bin = std::min(9, std::max(0, (int) (B.p_on * 10.0f)));
                        cal_n[bin] += 1;
                        cal_on[bin] += would ? 1 : 0;
                    }
                    pl_tr("V", A.seq, a, on ? 1 : (B.launched ? -1 : 0));
                    {
                        const double now = ms_now();
                        const int c = A.spec ? 1 : 0;
                        if (A.sfx) { ++sfx_windows; sfx_drafts += A.T - 1; sfx_ok += a; }
                        if (A.seq > 0 && !last) policy.observe(A.sfx, A.T, a, A.sfx_match, now - last_verdict);
                        cls_ms[c] += now - last_verdict;
                        cls_tok[c] += a + 1;
                        cls_n[c] += 1;
                        last_verdict = now;
                    }
                    if (pl_log)
                        std::fprintf(stderr, "architec pipeline: verdict p=%lld T=%d a=%d B %s%s\n", (long long) A.p, A.T, a,
                                     B.launched ? "launched" : B.ready ? "ready" : "none", on ? " ON" : "");
                    x = outp[(size_t) a];
                    p = A.p + a + 1;
                    if (!last && !ajob && !B.launched && !doomed && !pl_adapt()) return die("an adaptive refill failed");
                    if (on && !last) {
                        ++pl_on;
                        // the chain over A, forced through B's drafts: B's bonus guess and the next window's drafts
                        mtp.set_source_R(V1(A).final_R(0));
                        chain_n = std::min(O::kVerifyMaxT - 1, B.T + S_mtp - 1);
                        if (!mtp.chain_launch(A.T, outp.data(), A.p, a, B.tok + 1, B.T - 1, chain_n, chain_n, err))
                            return die(err);
                        chain_kind = 1;
                        pl_tr("CL", A.seq, 1);
                        early_used = false;
                        b_done = false;
                        // A accepted whole: its commit on the front stages B has not reached yet (B, now A, runs there
                        // after it; nothing is in flight there)
                        for (int st = 0; st < pl_nf; ++st)
                            if ((A.com & (1u << st)) == 0 && !VF(st, A).pl_commit_async(A.T, err)) return die(err);
                        A = B;
                        B = PW{};
                    } else {
                        // the front stages B never ran on take A's real commit now; those it did run on are undone
                        // (snapshot restored, the commit replayed) once it has stopped
                        for (int st = 0; st < pl_nf; ++st)
                            if ((A.com & (1u << st)) == 0 && !VF(st, A).pl_commit_async(a + 1, err)) return die(err);
                        if (B.launched) {   // a wrong guess (or the end): undo once it has stopped
                            doomed = true;
                            D = B;
                            undo_w = A;
                            undo_keep = a + 1;
                        }
                        // B is D now (or dropped): never pump it twice (whichever copy saw the window complete first
                        // would finish it, and the other would wait for it forever)
                        B = PW{};
                        if (!last) {
                            mtp.set_source_R(V1(A).final_R(0));
                            chain_n = O::kVerifyMaxT - 1;
                            if (!mtp.chain_launch(A.T, outp.data(), A.p, a, nullptr, 0, chain_n, chain_n, err))
                                return die(err);
                            chain_kind = 2;
                            pl_tr("CL", A.seq, 2);
                            early_used = false;
                            b_done = false;
                            PW nA;
                            nA.seq = A.seq + 1;
                            nA.p = A.p + a + 1;
                            nA.tok[0] = outp[(size_t) a];
                            A = nA;
                        }
                    }
                    // --adapt-async: the verdict's tick, once the drafter's chain is launched (off its critical path)
                    if (!last && ajob && !adapt_tick(false)) return die("an adaptive refill failed");
                    if (last) ending = true;
                }
                pl_drain();   // nothing in flight: both stages' commits and the drafter have landed
                O::diag_pipeline_fn().store(nullptr);
                // --adapt-async: both stages idle now: the copies still due are queued and the round in flight goes on
                // unfenced (the INVARIANT at pl_drain: a checkpoint, a park, the serial loop and the next request find
                // nothing pipelined in flight) at the next tick, the next request's drain
                a_pl_settle();
                if (pl_trace_path != nullptr && !pl_trace.empty() && !archi_own::q4_ephemeral::runtime_ephemeral_active()) {
                    if (std::FILE* f = std::fopen(pl_trace_path, "a")) {
                        std::fprintf(f, "# request p0=%lld\n", (long long) (n - 1));
                        std::fwrite(pl_trace.data(), 1, pl_trace.size(), f);
                        std::fclose(f);
                    }
                }
                // the odd windows' counters and GPU profiles into the verifiers that report them
                for (int st = 0; st < n_stages; ++st) stage_ver_p(st, 0).absorb_stats(stage_ver_p(st, 1));
                while (mtp.chain_live() && mtp.chain_poll(err) == 0) {}
                mtp.set_source_R(ver.final_R_all());   // the serial loop's rows again
                const double pl_ms = std::chrono::duration<double, std::milli>(Clock::now() - pl_t0).count();
                dt_run += pl_ms;
                if (dec_timing) {
                    auto avg = [](double s_, double n_) { return n_ > 0 ? s_ / n_ : 0.0; };
                    std::fprintf(stderr, "architec pipeline: %lld windows in %.0f ms (%.2f ms/window): %lld speculative, %lld on "
                                         "the path, %lld rolled back, %lld below the gate (theta %.2f)\n",
                                 (long long) dec_windows, pl_ms, avg(pl_ms, (double) dec_windows), (long long) pl_spec,
                                 (long long) pl_on, (long long) pl_undo, (long long) pl_gate, theta);
                    std::fprintf(stderr, "architec pipeline classes: fresh %.0f windows %.2f ms %.2f tok | speculative %.0f "
                                         "windows %.2f ms %.2f tok | forced-chain disagreements %lld, chain late %lld\n",
                                 cls_n[0], avg(cls_ms[0], cls_n[0]), avg(cls_tok[0], cls_n[0]), cls_n[1],
                                 avg(cls_ms[1], cls_n[1]), avg(cls_tok[1], cls_n[1]), (long long) pl_disagree,
                                 (long long) pl_late);
                    std::string cal;
                    char b[48];
                    for (int i = 0; i < 10; ++i)
                        if (cal_n[i] > 0) {
                            std::snprintf(b, sizeof b, " %.1f:%lld/%lld", i / 10.0, (long long) cal_on[i], (long long) cal_n[i]);
                            cal += b;
                        }
                    std::fprintf(stderr, "architec pipeline calibration (p_on decile: on/scored):%s\n", cal.c_str());
                }
            }
            if (!pcie_move_decided && drive.d.pcie_split == pcie_split_ptr)
                pcie_move_decided = O::call_pcie_move_if_pays(drive.d, ver.fetch_branch(), sp.stats(), host_res, o.spec);
            O::call_seed_usage_from_prompt(drive.d.usage, sp.stats(), routed_seen, g.n_expert, 4 * (int64_t) o.adapt_every, o.adapt_decay);
            // the window rule, as the chain drafts: another draft after n when the rule would keep it (--spec-window)
            // Wave 4a, method D-2: the adaptive chain length (K = 2..4 from an EMA of the accepted / offered ratio), cooperating with the
            // window policy: a draft is made only when BOTH the policy's rule and the controller want one, so the controller only ever
            // ends a chain earlier (low acceptance, or a draft the head is unsure of); it never forces a longer one.  Only with the
            // automatic window (--spec-window auto); ARCHI_Q4_ADAPTIVE_MTP=0 turns it off.
            archi_own::mtp_adaptive_q4::AdaptiveDraftController adaptive_ctl;
            const char* adaptive_env = archi::env::get("ARCHI_Q4_ADAPTIVE_MTP");
            const bool adaptive_on = use_mtp && !req_minp_rule && !(adaptive_env != nullptr && std::strcmp(adaptive_env, "0") == 0);
            const bool is_uma_igpu = archi_own::mtp_adaptive_q4::is_process_uma_igpu() || (!multi_gpu && uma_slab_io.is_open());
            const bool all_res_srv = !host_res.empty() &&
                                     std::all_of(host_res.begin(), host_res.end(), [](int32_t s) { return s >= 0; });
            const bool evict_adaptive_on = archi_own::mtp_adaptive_q4::resolve_mtp_adaptive_window_active_v2(
                o.mtp_adaptive_window, archi::env::get("ARCHI_MTP_ADAPTIVE_WINDOW"),
                is_uma_igpu, all_res_srv, use_mtp, req_minp_rule);
            const auto evict_prof = archi_own::mtp_adaptive_q4::resolve_evict_window_profile(
                o.mtp_adaptive_window, archi::env::get("ARCHI_MTP_ADAPTIVE_WINDOW"), is_uma_igpu, all_res_srv);
            if (use_mtp) {
                static bool s_logged_evict = false;
                if (!s_logged_evict) {
                    s_logged_evict = true;
                    const auto em = archi_own::mtp_adaptive_q4::resolve_mtp_adaptive_window_mode(
                        o.mtp_adaptive_window, archi::env::get("ARCHI_MTP_ADAPTIVE_WINDOW"));
                    const char* mstr = em == archi_own::mtp_adaptive_q4::MtpAdaptiveWindowMode::On ? "on"
                                     : em == archi_own::mtp_adaptive_q4::MtpAdaptiveWindowMode::Off ? "off"
                                     : em == archi_own::mtp_adaptive_q4::MtpAdaptiveWindowMode::B70 ? "b70" : "auto";
                    std::fprintf(stderr, "architec serve: mtp_adaptive_window: active=%d mode=%s uma=%d all_res=%d profile=%s\n",
                                 evict_adaptive_on ? 1 : 0, mstr, is_uma_igpu ? 1 : 0, all_res_srv ? 1 : 0,
                                 archi_own::mtp_adaptive_q4::evict_window_profile_name(evict_prof));
                }
            }
            archi_own::mtp_adaptive_q4::EvictWindowConfig evict_cfg =
                archi_own::mtp_adaptive_q4::resolve_evict_window_config_v2(
                    o.mtp_adaptive_window, archi::env::get("ARCHI_MTP_ADAPTIVE_WINDOW"), is_uma_igpu, all_res_srv);
            archi_own::mtp_adaptive_q4::apply_evict_tau_env(archi::env::get("ARCHI_MTP_EVICT_TAU"), evict_cfg);
            archi_own::mtp_adaptive_q4::EvictAdaptiveWindowController evict_ctl(evict_cfg);
            const typename O::MtpMore draft_more = [&](int n, const float* pr) {
                if (req_minp_rule) return pr[n - 1] >= (float) req_spec_min_p;
                const bool policy_ok = policy.mtp_extend(pr, n, S_mtp);
                if (evict_adaptive_on) return policy_ok && evict_ctl.should_extend_draft(n, pr, S_mtp - 1);
                return adaptive_on ? (policy_ok && adaptive_ctl.should_extend(n, pr, S_mtp - 1)) : policy_ok;
            };
            policy.set_scale_all(req_minp_rule);
            while (!pl_ran && !cancelled && produced_n < max_new) {
                // Phase Q-UMA1 (4-Layer Safety Layer 3C): runtime physical RAM pressure guard on UMA.
                if (is_uma_igpu) {
                    const auto osm_rt = archi_own::q4_uma::query_os_memory();
                    const auto press = archi_own::q4_uma::evaluate_uma_ram_pressure(osm_rt.avail_phys_bytes, osm_rt.valid);
                    if (press != archi_own::q4_uma::UmaRamPressure::Ok && uma_slab_io.is_open() &&
                        uma_slab_io.l2_capacity_bytes() > 0) {
                        const size_t freed_mib = uma_slab_io.l2_used_bytes() >> 20;
                        uma_slab_io.enable_l2_cache(0);
                        uma_slab_io.clear_l2_cache();
                        std::fprintf(stderr,
                                     "architec serve: uma_safety_guard: avail_phys=%.2f GiB < 1.50 GiB -> released L2 "
                                     "cache (%zu MiB)\n",
                                     (double) osm_rt.avail_phys_bytes / 1073741824.0, freed_mib);
                    }
                    if (press == archi_own::q4_uma::UmaRamPressure::AbortRequest) {
                        std::fprintf(stderr,
                                     "architec serve: uma_safety_guard: avail_phys=%.2f GiB < 0.75 GiB -> aborting "
                                     "request safely (finish=oom_guard) to prevent system freeze\n",
                                     (double) osm_rt.avail_phys_bytes / 1073741824.0);
                        finish = "oom_guard";
                        break;
                    }
                }
                int T = req_mtp_active ? S_mtp : 1;   // no --mtp (or degraded): one token a round unless a lookup draft fires
                if (req_mtp_active && !req_minp_rule) {
                    const int pol_t = policy.mtp_window(dprob.data(), S_mtp);
                    T = evict_adaptive_on ? std::min(pol_t, evict_ctl.select_verify_window(n_drafts_made, dprob.data(), S_mtp))
                                          : pol_t;
                }
                else if (req_mtp_active && req_spec_min_p > 0.0) {
                    T = 1;
                    while (T < S_mtp && dprob[(size_t) T - 1] >= (float) req_spec_min_p) ++T;
                }
                if (first_window) T = 1;
                // a repeat of earlier context (prompt lookup) where the MTP's own first guess agrees: the policy takes it
                // when its expected tokens per ms, from the measured acceptance and window costs, beat the MTP window's
                bool from_sfx = false;
                int sfx_match = 0, sfx_k = 0, chain_raw = 0;
                int wlim = S;   // P9-1: the cuts below, which the window may not pass
                if (o.suffix_draft > 0 && !first_window) {
                    const int k = sfx.propose(S - 1, sbuf.data());
                    sfx_match = sfx.last_match();
                    if (k > 0 && (!req_mtp_active || sbuf[0] == drafts[0])) {
                        const typename O::DraftPickT pk = policy.choose(T, k, sfx_match);
                        if (pk.lookup) { T = pk.t; from_sfx = true; sfx_k = k; }
                    }
                }
                // --lookup-chain: what followed an earlier occurrence of the context + the MTP's drafts, after them
                int chain_n = 0, cm = 0;
                if (o.lookup_chain > 0 && !first_window && !from_sfx && T < S) {
                    int csrc = -1;
                    const int nt = O::call_chain_tail(sfx, drafts.data(), T - 1, ctail);
                    chain_n = O::propose_from_sources(lookup_src, ctail.data(), nt, T - 1,
                                                                 std::min(o.lookup_chain, S - T), o.lookup_chain_min,
                                                                 cbuf.data(), &cm, &csrc);
                    chain_raw = chain_n;
                    // the policy keeps the chained tokens that pay at this machine's measured window costs
                    if (chain_n > 0 && !chain_fixed) {
                        double p_mtp = 1.0;
                        for (int i = 0; i < T - 1; ++i) p_mtp *= dprob[(size_t) i];
                        chain_n = policy.chain(T, p_mtp, chain_n, cm);
                    }
                }
                const bool uma_gpu_only_cold = evict_adaptive_on && req_mtp_active && !multi_gpu && uma_slab_io.is_open();
                if (adapt_period > 0 && !uma_gpu_only_cold && O::call_adapt_cuts_windows()) {   // the window ends at the adaptive tier's next position
                    const int lim = (int) std::min<int64_t>(S, (p / adapt_period + 1) * adapt_period - p);
                    T = std::min(T, lim);
                    wlim = std::min(wlim, lim);
                    chain_n = std::max(0, std::min(chain_n, lim - T));
                }
                {   // nor past the tokens still to be sent: a draft committed beyond them would be in the session but
                    // not in the reply, so the next request of the chat could not continue it and would read again
                    // from an earlier checkpoint - by the prompt path, with other bits than the decode's
                    const int lim = (int) std::min<int64_t>(S, max_new - produced_n);
                    T = std::min(T, lim);
                    wlim = std::min(wlim, lim);
                    chain_n = std::max(0, std::min(chain_n, lim - T));
                }
                if (wset.on() && p + T + chain_n <= o.max_context) {
                    // ArcHitecture P9-1: the window is the set's size.  Every route above (the MTP's window, a lookup,
                    // the chain, a probe of a stale size) has set T / chain_n by now, so this is the one place the
                    // sizes are cut to the set: up to the smallest size of the set >= the pick (the largest if the pick
                    // is beyond it), or down to the largest size the rows at hand allow.  `cap` = the cuts above (the
                    // adaptive tier's boundary, the tokens still to send), the context's end and the rows had: the
                    // drafts made + 1 (the MTP), the lookup's proposal + 1, the MTP's + the chain's tokens.  A window of
                    // fewer or more drafts verifies the same tokens: the accepted drafts are those the verify rows
                    // agree with, and the rows' values do not depend on the rows after them.
                    const int cap = std::min(wlim, (int) std::min<int64_t>(S, o.max_context - p));
                    const int mtp_rows = req_mtp_active ? n_drafts_made + 1 : 1;
                    if (from_sfx) {
                        T = wset.fit(T, std::min(cap, sfx_k + 1));
                    } else if (chain_n > 0) {
                        const int tot = wset.fit(T + chain_n, std::min(cap, T + chain_raw));
                        if (tot >= T) {
                            chain_n = tot - T;
                        } else {   // no size of the set between the MTP's window and what the chain could add
                            chain_n = 0;
                            T = wset.fit(T, std::min(cap, mtp_rows));
                        }
                    } else {
                        T = wset.fit(T, std::min(cap, mtp_rows));
                    }
                }
                // Phase Q-UMA1 (4-Layer Safety Layer 3B): degrade uncaptured window width before launch when OS
                // avail_phys < 2.0 GiB on UMA (or VRAM headroom is tight), preventing virtual-memory exhaustion.
                if (is_uma_igpu) {
                    const int T_before_fit = T + chain_n;
                    while (T + chain_n > 1 && !ver.window_fits(T + chain_n)) {
                        if (chain_n > 0) --chain_n;
                        else --T;
                    }
                    if (T + chain_n < T_before_fit) {
                        static bool s_logged_uma_deg_srv = false;
                        if (!s_logged_uma_deg_srv) {
                            s_logged_uma_deg_srv = true;
                            std::fprintf(stderr,
                                         "architec serve: uma_safety_guard: degraded new graph capture window %d -> %d "
                                         "(avail_phys < 2.00 GiB)\n",
                                         T_before_fit, T + chain_n);
                        }
                    }
                }
                const int T_mtp = T;
                T += chain_n;
                const bool timed_round = !first_window;
                const Clock::time_point round0 = Clock::now();
                // P6-2 ARCHI_WINDOW_TRACE: this window's parts (stay 0 when the trace is off)
                const long long wt_vcaps0 = O::wt_ver_caps().load(std::memory_order_relaxed);
                const long long wt_mcaps0 = O::wt_mtp_caps().load(std::memory_order_relaxed);
                double wt_pre = 0, wt_ver = 0, wt_commit = 0, wt_draft = 0, wt_join = 0;
                if (p + T > o.max_context) break;
                window[0] = x;
                for (int i = 1; i < T_mtp; ++i) window[(size_t) i] = from_sfx ? sbuf[(size_t) i - 1] : drafts[(size_t) i - 1];
                for (int i = 0; i < chain_n; ++i) window[(size_t) T_mtp + (size_t) i] = cbuf[(size_t) i];
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;
                // #463: the previous adapt round's copies land first - with a non-blocking query, whether a swapped-in
                // expert ran on the GPU or the CPU (they round differently) depended on the copy's timing
                // (ARCHI_ADAPT_NOWAIT=1: 0.1.37's non-blocking query, the A/B)
                if (O::call_adapt_nowait()) apply_pending(false);
                else if (pending.empty() || ++pending_age >= O::call_adapt_lag()) apply_pending(true);
                // ARCHI_RAM_ADAPT=<n> (opt-in, the resident RAM mode on one GPU): the RAM copy is chosen once, at
                // start, so an expert it does not hold is read from the file every time the conversation routes to
                // it.  With this, before a window and while no adaptive round is in flight, up to n experts the windows
                // keep routing to (the adaptive tier's decayed count, at least its own candidate floor of 2) take the
                // RAM places of experts of their layer that are not routed to (count below 0.5), one pair per layer,
                // the largest difference first.  One blob read each, on this thread; the RAM stays the same size, and
                // the routing, the weights and the VRAM tier's own rule are untouched.
                static const int ram_adapt_n = [] {
                    const char* e = archi::env::get("ARCHI_RAM_ADAPT");
                    return e != nullptr ? std::max(0, (int) std::strtol(e, nullptr, 10)) : 0;
                }();
                if (ram_adapt_n > 0 && !first_window && !drive.d.usage.empty() && pending.empty() &&
                    (!ajob || adapt_ctl.state() == AState::Idle) && src.complement_ready() && !multi_gpu &&
                    drive.d.remote_count == 0 && o.batch == 0) {
                    constexpr float kRamAdaptRouted = 2.0f, kRamAdaptUnused = 0.5f;
                    struct RamSwap { float gain; int32_t layer, in, out; };
                    std::vector<RamSwap> swaps;
                    for (int64_t l = 0; l < g.n_layers; ++l) {
                        const float* u = drive.d.usage.data() + l * g.n_expert;
                        const int32_t* r = host_res.data() + l * g.n_expert;
                        int32_t in = -1, out = -1;
                        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                            if (r[e] >= 0) continue;   // in VRAM: the RAM copy does not hold it
                            if (src.has_resident(l, e)) { if (out < 0 || u[e] < u[out]) out = e; }
                            else if (u[e] >= kRamAdaptRouted && (in < 0 || u[e] > u[in])) in = e;
                        }
                        if (in >= 0 && out >= 0 && u[out] < kRamAdaptUnused)
                            swaps.push_back({u[in] - u[out], (int32_t) l, in, out});
                    }
                    std::sort(swaps.begin(), swaps.end(),
                              [](const RamSwap& a, const RamSwap& b) { return a.gain > b.gain; });
                    if ((int) swaps.size() > ram_adapt_n) swaps.resize((size_t) ram_adapt_n);
                    for (const RamSwap& x : swaps) src.replace_resident(x.layer, x.in, x.out);
                }
                if (!adapt_tick(false)) {   // --adapt-async: the round in flight moves on a step when it can
                    std::fputs(archi_own::serve_proto::format_err("an adaptive refill failed").c_str(), stdout);
                    return 1;
                }
                if (hist_n > 0) {
                    // the tails the penalties count over, ONE PER ROW: the tokens the state has consumed, the
                    // fed-back head `x` (it joins `consumed` only after this window commits), then the drafts
                    // before that row - what plain decode would have counted there.  (Until 0.1.19 only row 0
                    // was staged, and the drafted rows read unwritten slots.)
                    O::penalty_rows(consumed.data(), (int64_t) consumed.size(), window.data(), T,
                                                  hist_n, hist_stage.data());
                    const typename O::OnDeviceT on_h(hist_dev);
                    O::gpu_copy(d_hist, hist_stage.data(), (size_t) T * (size_t) hist_n * sizeof(int32_t));
                }
                // the elastic K/V: the window's cells and the drafter's beyond them
                if (kvg.on && p + T + 64 > kvg.cells &&
                    !kvg_ensure(p + T + 64, adapt_quiesce)) {
                    std::fputs(archi_own::serve_proto::format_err("the K/V cannot grow: no VRAM is left").c_str(), stdout);
                    return 1;
                }
                tr("window", p, T);
                const Clock::time_point tw0 = Clock::now();
                dt_pre += std::chrono::duration<double, std::milli>(tw0 - round0).count();
                ctx_sync(window.data(), T);
                const double wait_before_srv = ver.ms_wait;
                if (!ver.run(T, window.data(), p, win_pool_fn, win_pool_user, outv.data(), err) || drive.d.failed) {
                    std::fputs(archi_own::serve_proto::format_err(
                                   drive.d.failed && drive.d.fail ? drive.d.fail : err.c_str()).c_str(), stdout);
                    return 1;
                }
                const double wait_delta_srv = std::max(0.0, ver.ms_wait - wait_before_srv);
                const double ver_elapsed_srv = std::max(0.1, std::chrono::duration<double, std::milli>(Clock::now() - tw0).count());
                // Diagnostics (as in generate): ARCHI_DUMP_FIRST_LOGITS=<path> writes the logits of each request's first
                // window to <path>.<n>, so the prompt paths (a peer card's share, a split) can be compared by KL
                if (first_window) {
                    static const char* fl = archi::env::get("ARCHI_DUMP_FIRST_LOGITS");
                    static int fl_n = 0;
                    if (fl != nullptr && !archi_own::q4_ephemeral::runtime_ephemeral_active()) {
                        std::vector<float> row((size_t) ver.vocab());
                        const std::string path = std::string(fl) + "." + std::to_string(fl_n++);
                        std::FILE* f = ver.copy_logits(0, row.data()) ? std::fopen(path.c_str(), "wb") : nullptr;
                        if (f == nullptr || std::fwrite(row.data(), sizeof(float), row.size(), f) != row.size())
                            std::fprintf(stderr, "architec serve: ARCHI_DUMP_FIRST_LOGITS: cannot write %s\n", path.c_str());
                        if (f) std::fclose(f);
                    }
                }
                int a = 0;
                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
                if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }
                if (chain_n > 0) { ++chain_windows; chain_drafts += chain_n; chain_ok += std::max(0, a - (T_mtp - 1)); }
                if (!from_sfx && !first_window) {
                    policy.observe_mtp_drafts(dprob.data(), T_mtp, a);   // this round's drafts, before the next are made
                    if (evict_adaptive_on && T_mtp > 1)
                        evict_ctl.observe_round(dprob.data(), T_mtp, std::min(a, T_mtp - 1),
                                                archi_own::mtp_adaptive_q4::last_verify_unique_experts(), (int) K,
                                                all_res_srv ? -1.0 : (wait_delta_srv / ver_elapsed_srv));
                    if (adaptive_on && T_mtp > 1) adaptive_ctl.observe(T_mtp - 1, std::min(a, T_mtp - 1));
                    for (int d = 0; d < T_mtp - 1 && d < 8 && d <= a; ++d) { ++dp_tested[d]; dp_ok[d] += d < a; }
                }
                if (O::mtp_top2_env() && !from_sfx && !first_window && a < T_mtp - 1 && a < 8) {
                    ++t2_rej[a];
                    if (mtp.top2(a) == outv[(size_t) a]) ++t2_hit[a];
                }
                const Clock::time_point tw1 = Clock::now();
                std::thread adapt_thr;   // the adaptive tier beside the commit and the draft (as in generate)
                bool adapt_ok = true;
                if (adapt_period > 0 || (ajob != nullptr && drive.d.usage_by_window))
                    for (int st = 0; st < n_stages; ++st) stage_ver(st).add_routing(drive.d.usage.data(), g.n_expert, a + 1);
                if (adapt_auto && produced_n >= archi_own::adapt_tier_b70::kAdaptDecideAt) {
                    adapt_auto = false;
                    adapt_period = O::call_auto_adapt_period(ver, adapt_period, srcp == &src && !src.complement_ready(), "serve");
                }
                if (!drive.d.usage.empty() && !ajob &&
                    (adapt_period > 0 ? (p + a + 1) / adapt_period > p / adapt_period : ((rounds + 1) % o.adapt_every) == 0))
                    adapt_thr = std::thread([&] {
                        O::name_this_thread("architec-adapt");
                        O::aux_cpus_pin_current_thread();
                        const Clock::time_point ta = Clock::now();
                        adapt_ok = adapt();
                        dt_adapt += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
                    });
                if (!ver.commit(a + 1, err)) {
                    if (adapt_thr.joinable()) adapt_thr.join();
                    std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                    return 1;
                }
                if (nonfinite_hit(ver, first_window ? "first decode" : "decode")) {   // #879: none of its tokens goes out
                    if (adapt_thr.joinable()) adapt_thr.join();
                    if (!adapt_ok) {
                        std::fputs(archi_own::serve_proto::format_err("an adaptive refill failed").c_str(), stdout);
                        return 1;
                    }
                    finish = "nonfinite";
                    break;
                }
                // the window's first a + 1 tokens are in the session now (the last output is not: it is next x)
                for (int i = 0; i <= a; ++i) consumed.push_back(window[(size_t) i]);
                draft_offered += T - 1;
                draft_accepted += a;
                first_window = false;
                bool eos = false;
                for (int i = 0; i <= a && produced_n < max_new && !eos; ++i) {
                    std::fputs(archi_own::serve_proto::format_token((int) outv[(size_t) i]).c_str(), stdout);
                    if (req_logprobs >= 0) {   // row i of this window's head logits is the distribution token i came from
                        static std::vector<float> lrow;
                        static std::vector<int32_t> lord;
                        static std::vector<double> top_lps;
                        lrow.resize((size_t) ver.vocab());
                        if (!ver.copy_logits(i, lrow.data())) {
                            std::fputs(archi_own::serve_proto::format_logprob_nan().c_str(), stdout);
                        } else {
                            float mx = -INFINITY;
                            for (const float v : lrow) mx = std::max(mx, v);
                            double se = 0.0;
                            for (const float v : lrow) se += std::exp((double) v - mx);
                            const double lse = (double) mx + std::log(se);
                            const double tok_lp = (double) lrow[(size_t) outv[(size_t) i]] - lse;
                            if (req_logprobs > 0) {
                                lord.resize(lrow.size());
                                for (size_t v = 0; v < lrow.size(); ++v) lord[v] = (int32_t) v;
                                std::partial_sort(lord.begin(), lord.begin() + req_logprobs, lord.end(),
                                                  [&](int32_t x1, int32_t x2) { return lrow[(size_t) x1] > lrow[(size_t) x2]; });
                                top_lps.resize((size_t) req_logprobs);
                                for (int j = 0; j < req_logprobs; ++j)
                                    top_lps[(size_t) j] = (double) lrow[(size_t) lord[(size_t) j]] - lse;
                            }
                            std::fputs(archi_own::serve_proto::format_logprob(
                                           tok_lp, lord.data(), top_lps.data(), req_logprobs).c_str(), stdout);
                        }
                    }
                    O::progress_beat();
                    ++produced_n;
                    if (req_has_guard_bias || req_has_ctx_bias) lg_tracker.on_token(outv[(size_t) i]);
                    if (sfx_on) sfx.append(outv[(size_t) i]);
                    if (o.lookup_chain > 0) O::call_extra_sources_append(&outv[(size_t) i], 1);
                    eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outv[(size_t) i]) != o.eos_ids.end();
                }
                std::fflush(stdout);
                if (req_has_guard_bias || req_has_ctx_bias) {
                    const float next_sc = lg_tracker.active_scale();
                    if (req_has_guard_bias && next_sc != req_sp.bias_scale) {
                        req_sp.bias_scale = next_sc;
                        ver.set_bias_scale(next_sc);
                        if (pipe) ver_b.set_bias_scale(next_sc);
                        archi_own::rt_ctl::set_bias_scale(h_rt_ctl, next_sc);
                    }
                    if (req_has_ctx_bias) {   // ctx scale follows the same phase machine; the row mask is refreshed at the next launch
                        const float next_csc = lg_tracker.active_ctx_scale();
                        if (next_csc != req_sp.ctx_bias_scale) {
                            req_sp.ctx_bias_scale = next_csc;
                            ver.set_ctx_bias_scale(next_csc);
                            if (pipe) ver_b.set_ctx_bias_scale(next_csc);
                            archi_own::rt_ctl::set_ctx_bias_scale(h_rt_ctl, next_csc);
                        }
                    }
                }
                ++rounds;
                const Clock::time_point tw2 = Clock::now();
                if (req_mtp_active && hist_n > 0 && mtp.coupled() && !eos && produced_n < max_new)
                    mtp.set_draft_history(consumed.data(), (int64_t) consumed.size(), outv[(size_t) a]);
                const bool drafted = !req_mtp_active || eos || produced_n >= max_new ||
                                     mtp.draft(T, outv.data(), p, a, drafts.data(), err, dprob.data(), draft_more, &n_drafts_made);
                {
                    const Clock::time_point tw3 = Clock::now();
                    auto msd = [](Clock::time_point a0, Clock::time_point b0) { return std::chrono::duration<double, std::milli>(b0 - a0).count(); };
                    dt_run += msd(tw0, tw1); dt_commit += msd(tw1, tw2); dt_draft += msd(tw2, tw3);
                    wt_pre = msd(round0, tw0); wt_ver = msd(tw0, tw1); wt_commit = msd(tw1, tw2); wt_draft = msd(tw2, tw3);   // P6-2
                    ++dec_windows; dec_T += T;
                }
                const Clock::time_point tj0 = Clock::now();
                if (adapt_thr.joinable()) adapt_thr.join();
                dt_join += std::chrono::duration<double, std::milli>(Clock::now() - tj0).count();
                if (O::wt_on()) wt_join = std::chrono::duration<double, std::milli>(Clock::now() - tj0).count();   // P6-2 (a second reading, only when tracing)
                if (!adapt_ok) {
                    std::fputs(archi_own::serve_proto::format_err("an adaptive refill failed").c_str(), stdout);
                    return 1;
                }
                if (!drafted) {
                    // Wave 5a (P0-3): degrade solo decode cleanly to non-MTP instead of killing the engine process.
                    std::fprintf(stderr, "architec serve: WARNING: MTP draft failed (%s); degrading request to non-MTP\n",
                                 err.c_str());
                    err.clear();
                    req_mtp_active = false;
                    n_drafts_made = 0;
                }
                // ArcHitecture P2-1 (AD-025): ARCHI_SERVE_SKIP_CAPTURE=1 keeps a round that captured its window's
                // graph out of the cost table (as the CLI loop does); =2 also the next timed round of that size.
                // Unset/0 = the original behaviour (such a round prices its size, and a priced-out size stays out).
                static const int kSkipCapture = [] {
                    const char* v = archi::env::get("ARCHI_SERVE_SKIP_CAPTURE");
                    return v ? std::atoi(v) : 0;
                }();
                static std::array<int, O::kDraftMaxT + 1> skip_next_{};
                bool skip_obs = false;
                if ((kSkipCapture >= 1 || evict_adaptive_on) && timed_round && !eos) {
                    const int tk = std::clamp(T, 1, O::kDraftMaxT);
                    const bool mtp_cap_now = evict_adaptive_on && (O::wt_mtp_caps().load(std::memory_order_relaxed) != wt_mcaps0);
                    if (ver.captured_last() || mtp_cap_now) {
                        skip_obs = true;
                        if (kSkipCapture >= 2) skip_next_[(size_t) tk] = 1;
                    } else if (kSkipCapture >= 1 && skip_next_[(size_t) tk]) {
                        skip_obs = true;
                        skip_next_[(size_t) tk] = 0;
                    }
                    if (skip_obs) ++O::get_archi_skipped_rounds();
                }
                // P6-2: the round as the cost table sees it (round0 .. the draft and the join), read just before observe
                const bool wt_on = O::wt_on();
                const double full_round_ms = std::chrono::duration<double, std::milli>(Clock::now() - round0).count();
                const double wt_round = wt_on ? full_round_ms : 0.0;
                const double obs_ms = evict_adaptive_on ? (wt_pre + wt_ver + wt_commit + wt_draft) : full_round_ms;
                if (skip_obs) {
                } else if (timed_round && !eos && chain_n == 0)
                    policy.observe(from_sfx, T, a, sfx_match, obs_ms);
                else if (timed_round && !eos)   // a chained window: its MTP part, its chain, its cost
                    policy.observe_chain(T_mtp, chain_n, a, cm, obs_ms);
                if (wt_on) {   // P6-2: one line per window; off = the branch above is the only cost
                    static long long wt_n = 0;
                    ++wt_n;
                    if (wt_n <= O::wt_limit()) {
                        const int tk = std::clamp(T, 1, O::kDraftMaxT);
                        const bool vcap = O::wt_ver_caps().load(std::memory_order_relaxed) != wt_vcaps0;
                        const long long mcap = O::wt_mtp_caps().load(std::memory_order_relaxed) - wt_mcaps0;
                        const bool entered = timed_round && !eos;
                        char fb[48];
                        fb[0] = 0;
                        // free VRAM: every window for the first 50, then every 50th (a sysman query; read after the round was measured)
                        if (wt_n <= 50 || wt_n % 50 == 0)
                            std::snprintf(fb, sizeof fb, " free_mib=%lld", O::wt_free_mib());
                        std::fprintf(stderr,
                                     "architec trace: win n=%lld T=%d T_mtp=%d chain=%d lookup=%d acc=%d p=%lld timed=%d "
                                     "round_ms=%.3f pre_ms=%.3f verify_ms=%.3f commit_ms=%.3f draft_ms=%.3f join_ms=%.3f "
                                     "vgraph=%s mnew=%lld vcaps=%lld mcaps=%lld skip=%d table_in=%s tab_cost=%.2f tab_n=%.0f%s\n",
                                     wt_n, T, T_mtp, chain_n, from_sfx ? 1 : 0, a, (long long) p, timed_round ? 1 : 0, wt_round,
                                     wt_pre, wt_ver, wt_commit, wt_draft, wt_join, vcap ? "capture" : "replay", mcap,
                                     O::wt_ver_caps().load(std::memory_order_relaxed),
                                     O::wt_mtp_caps().load(std::memory_order_relaxed), skip_obs ? 1 : 0,
                                     (entered && !skip_obs) ? (chain_n == 0 ? "observe" : "observe_chain") : "no",
                                     policy.cost_raw(tk), policy.cost_count(tk), fb);
                        std::fflush(stderr);

                    }
                }
                if (eos) { finish = "stop"; break; }
                if (stop_req.load()) { finish = "cancel"; break; }
                x = outv[(size_t) a];
                p += a + 1;
            }
            const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
            // the last commit (set_commit_async): the session is complete before anything reads or copies it
            if (!ver.wait_commit(err)) {
                std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                return 1;
            }
            if (dec_timing && dec_windows > 0) {
                const DecSnap d1 = dec_snap();
                const double w = (double) dec_windows, L = (double) g.n_layers;
                std::fprintf(stderr, "architec decode timing: %lld windows, avg T %.2f, %.2f tokens/window, %.2f ms/window = "
                                     "verify %.2f (GPU-reach wait %.2f + per-layer host %.2f [plan %.2f actq %.2f jobs %.2f "
                                     "CPU %.2f] + stage %.2f) + commit/emit %.2f + draft %.2f; per layer-window: CPU experts "
                                     "%.2f (%.2f entries), VRAM hits %.2f, PCIe %.2f; before the window %.2f, adapt join %.2f "
                                     "(adapt %.2f, %lld swaps, %lld synchronous)\n",
                             (long long) dec_windows, (double) dec_T / w, (double) produced_n / w, decode_ms / w, dt_run / w,
                             (d1.wait - ds0.wait) / w, (d1.pool - ds0.pool) / w, (d1.plan - ds0.plan) / w,
                             (d1.actq - ds0.actq) / w, (d1.jobs - ds0.jobs) / w, (d1.run - ds0.run) / w,
                             (d1.host - ds0.host) / w, dt_commit / w, dt_draft / w, (double) (d1.misses - ds0.misses) / (w * L),
                             (double) (d1.entries - ds0.entries) / (w * L), (double) (d1.hits - ds0.hits) / (w * L),
                             (double) (d1.pcie - ds0.pcie) / (w * L), dt_pre / w, dt_join / w, dt_adapt / w, (long long) (adapt_swaps_n - adapt_swaps0),
                             (long long) (adapt_sync_n - adapt_sync0));
                for (int st = 0; st < n_stages; ++st) {   // every stage's GPU profile (upstream fe9c10ca, b4405a0e)
                    const std::string pr = stage_ver(st).profile_report();
                    if (pr.empty()) continue;
                    if (st == 0)   // the first card's line keeps its text
                        std::fprintf(stderr, "architec decode GPU stages (millions of device-clock ticks per window):%s\n", pr.c_str());
                    else
                        std::fprintf(stderr, "architec decode GPU stages, stage %d (millions of device-clock ticks per window):%s\n",
                                     st, pr.c_str());
                }
            }
            if (!cancelled) {
                // a prompt stopped halfway leaves the session somewhere between two chunks: nothing to continue from
                // (the checkpoints taken while reading it are still good)
                live.swap(consumed);
                live_imgs = imgs_below(req_imgs, (int64_t) live.size());
                live_ok = o.prompt_cache > 0 && req_ckpt;   // ckpt=0: nothing to continue or park (#830)
                if (nf_hit) live_ok = false;   // #879 (the next request's start drops the rest)
            }
            static const bool state_hash = archi::env::get("ARCHI_STATE_HASH") != nullptr;
            if (state_hash && !cancelled && o.prompt_cache > 0) {   // every finished request, ckpt=0 too (parity gates)
                // DEBUG: a fingerprint of every part of the session over the positions it holds ([0, L)), and
                // separately of what lies past them in the last KV page (stale cells, fine unless something reads them)
                O::gpu_device_sync();
                const int64_t L = (int64_t) live.size();
                const typename O::QsaShapesT qs = [&] {
                    typename O::QsaShapesT s = O::qsa_real_shapes();
                    s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_dim = g.idx_key_dim;
                    return s;
                }();
                auto hash_dev = [&](const void* p, size_t bytes, uint64_t h) {
                    std::vector<uint8_t> b(bytes);
                    if (bytes) O::gpu_copy(b.data(), p, bytes);   // VRAM or a streamed host copy
                    return O::call_fnv1a(b.data(), b.size(), h);
                };
                // the cells [c0, c1) of one int8 K or V pool ([page][kv_head][page_size][head_dim]), bytes per value `w`
                auto hash_cells = [&](const void* pool, int64_t per_cell, int64_t c0, int64_t c1, uint64_t h) {
                    const int64_t ps = qs.page_size;
                    for (int64_t pg = c0 / ps; pg * ps < c1; ++pg)
                        for (int64_t hd = 0; hd < qs.n_head_kv; ++hd) {
                            const int64_t a = std::max(c0, pg * ps) - pg * ps, e = std::min(c1, (pg + 1) * ps) - pg * ps;
                            const size_t off = (size_t) (((pg * qs.n_head_kv + hd) * ps + a) * per_cell);
                            h = hash_dev((const uint8_t*) pool + off, (size_t) ((e - a) * per_cell), h);
                        }
                    return h;
                };
                const typename O::ConvStateSizes z = O::call_conv_state_sizes(g);
                // the GDN rows this session owns (a layer split's carve holds its own layers only)
                const size_t per_gdn = g.n_gdn_layers() > 0 ? z.gdn / (size_t) g.n_gdn_layers() : 0;
                uint64_t h_gdn = hash_dev(ss.gdn_state, per_gdn * (size_t) ss.gdn_alloc, 1469598103934665603ull);
                if (archi::env::get("ARCHI_STATE_HASH_GDN") != nullptr && ss.gdn_alloc > 0) {   // which layer first
                    const size_t per = per_gdn;
                    std::string s;
                    char b[8];
                    for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
                        std::snprintf(b, sizeof(b), "%04llx ", (unsigned long long) (hash_dev((const uint8_t*) ss.gdn_state + i * per, per, 1469598103934665603ull) & 0xffff));
                        s += b;
                    }
                    std::fprintf(stderr, "architec serve: STATE_HASH_GDN %s\n", s.c_str());
                }
                uint64_t h_ple = hash_dev(ss.ple_hist, ss.ple_hist ? z.ple : 0, 1469598103934665603ull);
                uint64_t h_tail = 1469598103934665603ull, h_pool = h_tail, h_kv = h_tail, h_stale = h_tail;
                // pooled= the completed rows [0, L / idx_block) only; pooled_full= adds the spare row at L / idx_block
                // (the `dead` key the next block completion overwrites), which a conversation restore writes back
                uint64_t h_dead = h_tail, h_pool_full = h_tail;
                const int64_t kvb = qs.head_dim, scb = (qs.head_dim / 64) * 2;
                // a state's K/V arrays and their bytes per (cell, head) row: the host copy when it has one
                auto kv_arrays = [&](const typename O::QsaStateT& st) {
                    const bool h = st.kv_mode != 0;
                    std::vector<std::pair<const void*, int64_t>> a;
                    if (st.kv_q4) {
                        const int64_t q4b = (int64_t) O::kv_q4_bytes_per_head((int) qs.head_dim);
                        a = {{h ? st.host.k_q4 : st.k_q4, q4b}, {h ? st.host.v_q4 : st.v_q4, q4b}};
                    } else if (st.kv_hybrid) {
                        const int64_t q4b = (int64_t) O::kv_q4_bytes_per_head((int) qs.head_dim);
                        a = {{h ? st.host.k_q : st.k_q, kvb}, {h ? st.host.v_q4 : st.v_q4, q4b},
                             {h ? st.host.k_scale : st.k_scale, scb}};
                    } else if (st.kv_int8) {
                        a = {{h ? st.host.k_q : st.k_q, kvb}, {h ? st.host.v_q : st.v_q, kvb},
                             {h ? st.host.k_scale : st.k_scale, scb}, {h ? st.host.v_scale : st.v_scale, scb}};
                    } else {
                        a = {{h ? st.host.k_pool : st.k_pool, qs.head_dim * 2},
                             {h ? st.host.v_pool : st.v_pool, qs.head_dim * 2}};
                    }
                    return a;
                };
                const int64_t end_cell = std::min<int64_t>(((L + qs.page_size - 1) / qs.page_size) * qs.page_size,
                                                           ss.max_cells);
                for (int64_t i = ss.qsa_ord0; i < ss.qsa_ord0 + ss.qsa_alloc; ++i) {   // the owned QSA layers
                    const typename O::QsaStateT& st = ss.qsa_states[i];
                    h_tail = hash_dev(st.idx_tail, z.tail, h_tail);
                    h_dead = hash_dev(st.idx_dead, z.dead, h_dead);
                    h_pool = hash_dev(st.idx_pooled, (size_t) (L / qs.idx_block) * qs.idx_dim * 4, h_pool);
                    h_pool_full = hash_dev(st.idx_pooled, (size_t) (L > 0 ? L / qs.idx_block + 1 : 0) * qs.idx_dim * 4,
                                           h_pool_full);
                    // KV streaming: the host copy is the identity layout and holds every cell
                    for (const auto& [pool, w] : kv_arrays(st)) {
                        h_kv = hash_cells(pool, w, 0, L, h_kv);
                        h_stale = hash_cells(pool, w, L, end_cell, h_stale);
                    }
                }
                const typename O::QsaStateT& ms = mtp.kv_state();
                uint64_t h_mtp = 1469598103934665603ull;
                const int64_t mL = std::min<int64_t>(L, ms.max_cells);
                for (const auto& [pool, w] : kv_arrays(ms))
                    if (pool != nullptr) h_mtp = hash_cells(pool, w, 0, mL, h_mtp);
                std::fprintf(stderr, "architec serve: STATE_HASH L=%lld gdn=%016llx ple=%016llx tail=%016llx pooled=%016llx "
                                     "kv=%016llx mtp=%016llx stale=%016llx dead=%016llx pooled_full=%016llx ple_prev=%d,%d\n",
                             (long long) L,
                             (unsigned long long) h_gdn, (unsigned long long) h_ple, (unsigned long long) h_tail,
                             (unsigned long long) h_pool, (unsigned long long) h_kv, (unsigned long long) h_mtp,
                             (unsigned long long) h_stale, (unsigned long long) h_dead,
                             (unsigned long long) h_pool_full, ss.ple_prev[0], ss.ple_prev[1]);
            }
            const int64_t req_hits = drive.d.cache_hits - decode_hits0;
            const int64_t req_look = (drive.d.cache_hits + drive.d.cache_admitted + drive.d.cache_refused) - decode_look0;
            const int64_t req_offload = drive.d.offload_entries - offload0;
            // #471: the prompt tokens this request read - all the fresh ones, or as far as the prompt pass got when a
            // cancel stopped it part-way (a cancelled request used to be logged and counted as having read them all)
            const int64_t fresh = n - resume;
            const int64_t read_n = cancelled ? std::clamp<int64_t>(pp_reached - resume, 0, fresh) : fresh;
            // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused> [hits] [lookups]
            //      [RAM blobs] [file blobs] [file MB]   (CS-T tiers; appended, so an older server reads the rest)
            //      [prompt tokens read]   (#471: fewer than <prompt> - <reused> when a cancel stopped the read)
            //      [offloaded]   (#588: the decode's routed experts the GPU read over PCIe or another GPU computed;
            //                    not in [lookups])
            //      [lookup-chain accepted] [lookup-chain offered] [suffix accepted] [suffix offered] [windows]
            //      (only with --lookup-chain)
            archi_own::serve_proto::DoneFields done_fields;   // ArcHitecture M7-1: own/runtime/serve_protocol_b70.hpp
            if (o.lookup_chain > 0) {
                done_fields.with_chain = true;
                done_fields.chain_accepted = chain_ok;
                done_fields.chain_offered = chain_drafts;
                done_fields.suffix_accepted = sfx_ok;
                done_fields.suffix_offered = sfx_drafts;
                done_fields.windows = dec_windows;
            }
            if (yielded_at >= 0)
                std::fputs(archi_own::serve_proto::format_yielded(yielded_slot, yielded_at).c_str(), stdout);
            done_fields.generated = produced_n;
            done_fields.prompt = n;
            done_fields.prompt_ms = prompt_ms;
            done_fields.decode_ms = decode_ms;
            done_fields.finish = finish;
            done_fields.draft_accepted = draft_accepted;
            done_fields.draft_offered = draft_offered;
            done_fields.reused = resume;
            done_fields.hits = req_hits;
            done_fields.lookups = req_look;
            done_fields.ram_blobs = (int64_t) (src.ram_reads() - ram0);
            done_fields.file_blobs = (int64_t) (src.file_reads() - files0);
            done_fields.file_mb = (double) (src.file_read_bytes() - file_bytes0) / 1e6;
            done_fields.prompt_read = read_n;
            done_fields.offloaded = req_offload;
            std::fputs(archi_own::serve_proto::format_done_line(done_fields).c_str(), stdout);
            std::fflush(stdout);
            if (archi::kernels::loop_runtime_active()) {
                const auto ls = archi::kernels::loop_runtime_stats();
                std::fprintf(stderr,
                             "architec loop_stats: tokens=%llu p1=%llu p2=%llu p3=%llu mean_passes=%.4f windows=%llu\n",
                             (unsigned long long) ls.tokens, (unsigned long long) ls.p1,
                             (unsigned long long) ls.p2, (unsigned long long) ls.p3,
                             ls.tokens > 0 ? (double) ls.passes_sum / (double) ls.tokens : 0.0,
                             (unsigned long long) ls.windows);
                std::fflush(stderr);
            }
            if (!finish_staged()) {
                std::fputs(archi_own::serve_proto::format_err("saving a conversation checkpoint failed").c_str(), stdout);
                return 1;
            }
            if (admit_slot >= 0) {   // --batch: BADM <slot> <1 = continues in the batch windows | 0 = done>
                bool cont = !cancelled && produced_n == 1 && admit_max_new > 1 && std::strcmp(finish, "length") == 0 &&
                            (int64_t) live.size() == p;
                const auto tc0 = Clock::now();
                if (cont && !copy_to_slot(admit_slot, live, err)) {
                    std::fprintf(stderr, "architec serve: batch admission failed: %s\n", err.c_str());
                    err.clear();
                    bs[(size_t) admit_slot].cached = false;   // its session may be half written
                    cont = false;
                }
                if (cont) {
                    // the request's own sampling, row by row.  Wave 3c: without the request-wide guard pointers (they belong to the
                    // solo path); sample_rows arms the slot's OWN bias / context mask / scales / history per row
                    typename O::SamplerParamsT slot_sp = req_sp;
                    slot_sp.logit_bias = nullptr;
                    slot_sp.bias_scale = 1.0f;
                    slot_sp.ctx_bias_mask = nullptr;
                    slot_sp.ctx_bias_scale = 0.0f;
                    slot_sp.ctx_prev_ja_mask = 0u;
                    ver.set_slot_sampling(admit_slot, slot_sp);
                    BSlot& sl = bs[(size_t) admit_slot];
                    sl = BSlot{};
                    sl.active = true;
                    sl.x = x;
                    sl.p = p;
                    sl.produced = 1;
                    sl.max_new = admit_max_new;
                    sl.t0 = Clock::now();
                    sl.ids = live;
                    sl.cvec = want_cvec;
                    sl.cvec_scale = want_cvec_scale;
                    sl.cvec_scale2 = want_cvec_scale2;
                    for (int st = 0; st < n_stages; ++st) stage_ver(st).set_slot_cvec_scales(admit_slot, cvec_loaded ? want_cvec_scale : 0.0f, cvec_loaded ? want_cvec_scale2 : 0.0f);
                    // Wave 3c: this request's Language Guard / penalty state moves into the slot (its guard bias and scales in the
                    // last stage's verifier, the phase machine in the slot).  The tracker has already seen the first token x.
                    auto& gv = stage_ver(n_stages - 1);
                    sl.has_bias = !req_bias.empty();
                    sl.has_guard_bias = req_has_guard_bias && sl.has_bias;
                    sl.has_ctx_bias = req_has_ctx_bias && !ctx_words.empty();
                    sl.ctx_bias_pen = req_ctx_pen;
                    sl.guard_bias = req_bias;
                    sl.lg_phase = lg_tracker;
                    sl.lg_phase.rebind_bias(sl.has_bias ? &sl.guard_bias : nullptr);
                    if (sl.has_ctx_bias) {   // the JA-ending ids bitset, host-readable: row t's "previous token ends in Japanese"
                        if (!ensure_ends_ja_mask(bias_registry.meta().ends_ja_ids, (int64_t) n_vocab, err)) {
                            std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                            return 1;
                        }
                        gv.set_ends_ja_host_mask(m_ends_ja_mask);   // host USM: the mapped pointer is the host pointer
                    }
                    const float cur_bias_scale = sl.has_bias ? (sl.has_guard_bias ? sl.lg_phase.active_scale() : 1.0f) : 0.0f;
                    const float cur_ctx_scale = sl.has_ctx_bias ? sl.lg_phase.active_ctx_scale() : 0.0f;
                    if (!gv.set_slot_lang_guard(admit_slot, req_bias.empty() ? nullptr : req_bias.data(), !req_bias.empty(),
                                                ctx_words.empty() ? nullptr : ctx_words.data(), ctx_words.size(),
                                                sl.has_ctx_bias, cur_bias_scale, cur_ctx_scale, err)) {
                        std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                        return 1;
                    }
                    const bool req_pen = req_sp.penalty_last_n > 0 &&
                                         (req_sp.penalty_repeat != 1.0f || req_sp.penalty_freq != 0.0f || req_sp.penalty_present != 0.0f);
                    sl.pen_last_n = req_pen ? req_sp.penalty_last_n : 0;
                    if (req_pen) {   // its history: the tail of what the session holds, then the token the next window feeds
                        std::vector<int32_t> rec;
                        const size_t want = (size_t) std::min(req_sp.penalty_last_n, 256);
                        const size_t from_ids = std::min(want > 0 ? want - 1 : (size_t) 0, live.size());
                        rec.assign(live.end() - (std::ptrdiff_t) from_ids, live.end());
                        rec.push_back(sl.x);
                        if (!gv.set_slot_recent(admit_slot, rec.data(), (int) rec.size(), err)) {
                            std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                            return 1;
                        }
                    } else {
                        gv.set_slot_recent(admit_slot, nullptr, 0, err);
                    }
                    sl.mtp_degraded = false;
                    sl.draft_count = 0;
                    sl.draft_ready = false;
                    if (batch_mtp) {   // the slot's first proposal, from the prompt's last row
                        // the slot's drafter reads the slot's OWN bias vector, context mask and scales (not the solo path's)
                        auto& dm = *slot_mtp[(size_t) admit_slot];
                        const bool same_dev = gv.device() == dm.device();
                        const float* d_bias_ptr = gv.slot_logit_bias_dev(admit_slot);
                        if (sl.has_bias && d_bias_ptr != nullptr && same_dev)
                            dm.set_draft_bias(d_bias_ptr, gv.slot_bias_scale_host(admit_slot), gv.slot_bias_scale_mapped(admit_slot));
                        else
                            dm.set_draft_bias(nullptr, nullptr, nullptr);
                        if (sl.has_ctx_bias && m_ends_ja_mask != nullptr && same_dev)
                            dm.set_draft_ctx_bias(gv.slot_ctx_mask_mapped(admit_slot), gv.slot_ctx_scale_host(admit_slot),
                                                  gv.slot_ctx_scale_mapped(admit_slot), m_ends_ja_mask);
                        else
                            dm.set_draft_ctx_bias(nullptr, nullptr, nullptr, nullptr);
                        if (!req_mtp_active) {
                            std::fprintf(stderr, "architec batch: WARNING: MTP prefill degraded for slot %d; admitting slot in non-MTP mode\n",
                                         admit_slot);
                            sl.draft_count = 0;
                            sl.draft_ready = false;
                            sl.mtp_degraded = true;
                        } else {
                            dm.set_max_drafts(1);   // the first proposal is one token; batch_step sets the budget for the windows after
                            if (!dm.draft_first(1, ver.final_R_all(), sl.x, sl.p - 1, sl.draft.data(), err)) {
                                // Wave 5a (P0-3): never kill the serve process or peer slots on admission draft failure;
                                // fall back this slot cleanly to non-MTP.
                                std::fprintf(stderr, "architec batch: WARNING: MTP admission for slot %d failed (%s); degrading slot to non-MTP\n",
                                             admit_slot, err.c_str());
                                err.clear();
                                sl.draft_count = 0;
                                sl.draft_ready = false;
                                sl.mtp_degraded = true;
                            } else {
                                sl.draft_count = 1;
                                sl.draft_ready = true;
                            }
                        }
                    }
                    sl.cvec = cvec_cached;
                    sl.img = !live_imgs.empty();   // pictures: not matched again by tokens alone, so not cached
                    const typename O::ConvCheckpoint* best = nullptr;
                    for (const typename O::ConvCheckpoint& c : checks)
                        if (c.ids.size() < live.size() && (best == nullptr || c.ids.size() > best->ids.size()) &&
                            std::equal(c.ids.begin(), c.ids.end(), live.begin()))
                            best = &c;
                    if (best != nullptr && !sl.img) sl.checks.push_back(*best);
                    std::fprintf(stderr, "architec batch: slot %d takes %lld tokens (copied in %.1f ms)\n", admit_slot,
                                 (long long) live.size(),
                                 std::chrono::duration<double, std::milli>(Clock::now() - tc0).count());
                }
                std::fputs(archi_own::serve_proto::format_badm(admit_slot, cont).c_str(), stdout);
                std::fflush(stdout);
            }
            if (drive.routing != nullptr) std::fflush(drive.routing);   // the routing trace survives a crash and is watchable mid-session
            // "12288 of 98179" when cancelled mid-read (#471), the rate from what was read
            char read_txt[64];
            if (cancelled)
                std::snprintf(read_txt, sizeof(read_txt), "%lld of %lld", (long long) read_n, (long long) fresh);
            else
                std::snprintf(read_txt, sizeof(read_txt), "%lld", (long long) fresh);
            std::fprintf(stderr, "architec serve: prompt %lld tokens = %lld reused + %s read in %.0f ms (%.1f tok/s), "
                                 "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, %zu checkpoints%s\n",
                         (long long) n, (long long) resume, read_txt, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * (double) read_n / prompt_ms : 0.0, (long long) produced_n, decode_ms,
                         decode_ms > 0 ? 1000.0 * (double) produced_n / decode_ms : 0.0, (long long) draft_accepted,
                         (long long) draft_offered, checks.size(), cancelled ? " (cancelled)" : "");
            {   // ArcHitecture P2-1 diagnostics (ARCHI_DRAFT_COST_LOG=1): the draft policy's cost table after this request
                static const bool kCostLog = [] { const char* v = archi::env::get("ARCHI_DRAFT_COST_LOG"); return v && *v && *v != '0'; }();
                if (kCostLog) {
                    std::string line = "architec serve: draft cost table:";
                    char cell[48];
                    for (int t = 1; t <= O::kDraftMaxT; ++t) {
                        if (policy.cost_count(t) <= 0) continue;
                        std::snprintf(cell, sizeof cell, " t%d=%.1fms/n%.0f", t, policy.cost_raw(t), policy.cost_count(t));
                        line += cell;
                    }
                    if (policy.cost_own()) {   // ArcHitecture P20-4: own/ costs (median/count per size, the priced table)
                        line += policy.own_dev() > 0.0 ? " | own2" : " | own";
                        for (int t = 1; t <= O::kDraftMaxT; ++t) {
                            std::snprintf(cell, sizeof cell, " t%d=%.1f(m%.1f/n%d)", t, policy.own_cost(t), policy.own_median(t), policy.own_count(t));
                            line += cell;
                        }
                    }
                    std::snprintf(cell, sizeof cell, "; skipped capture rounds %lld", (long long) O::get_archi_skipped_rounds());
                    line += cell;
                    std::fprintf(stderr, "%s\n", line.c_str());
                }
            }
            // the VRAM share of the experts the pool looked up while decoding; experts it sent over PCIe for the GPU
            // to read (--pcie-frac) are in neither count - #588: so that share is said beside it (raising --pcie-frac
            // raises the hit rate while the PCIe reads may make the decode slower)
            if (req_look > 0) {
                char off[160] = "";
                if (req_offload > 0)
                    std::snprintf(off, sizeof off, "; %lld more read by the GPU over PCIe or from another GPU (%.1f%% of "
                                  "all %lld routed)", (long long) req_offload,
                                  100.0 * (double) req_offload / (double) (req_look + req_offload),
                                  (long long) req_look + (long long) req_offload);
                std::fprintf(stderr, "architec serve: decode expert cache hit rate: %.1f%% (%lld hits / %lld lookups)%s\n",
                             100.0 * (double) req_hits / (double) req_look,
                             (long long) req_hits, (long long) req_look, off);
            }
            if (drive.d.tail_experts > 0)   // ARCHI_ROUTE_TAIL_SKIP, cumulative
                std::fprintf(stderr, "architec serve: route tail skip: %lld missed experts skipped (%lld entries) since the "
                                     "start\n", (long long) drive.d.tail_experts, (long long) drive.d.tail_skipped);
            if (src.ram_adapts() > 0)   // ARCHI_RAM_ADAPT, cumulative
                std::fprintf(stderr, "architec serve: resident RAM: %lld experts moved in from the file in place of "
                                     "unused ones (ARCHI_RAM_ADAPT)\n", (long long) src.ram_adapts());
            if (ajob)   // --adapt-async, cumulative (a round may still be in flight: it lands before the next request)
                std::fprintf(stderr, "architec serve: asynchronous adaptive tier: %lld rounds, %lld experts swapped in, "
                                     "%.1f ms per round (start to flip, between windows)%s\n",
                             (long long) adapt_ctl.rounds(), (long long) adapt_ctl.swapped(), adapt_ctl.rounds() > 0 ? adapt_ctl.ms() / (double) adapt_ctl.rounds() : 0.0,
                             a_arena ? (" (arena, copy-in only, batch " + std::to_string(a_batch) + ", wait " +
                                        std::to_string((int) a_wait) + ", pick " + (a_inline ? "inline " : "on the job ") +
                                        std::to_string(adapt_ctl.rounds() > 0 ? adapt_ctl.pick_ms() / (double) adapt_ctl.rounds() : 0.0) + " ms/round)")
                                           .c_str()
                                     : "");
            if (src.exchange_rotation())
                std::fprintf(stderr, "architec serve: exchange rotation: %llu blocks, %llu host memcpy bytes avoided "
                                     "(cumulative payload)\n", (unsigned long long) src.rotated_exchanges(),
                             (unsigned long long) src.avoided_exchange_copy_bytes());
            // ARCHI_SPLIT_TIMING: where each verify stage's host time went, cumulative per window since the start
            // (waiting for its GPU to ring a layer, the CPU pool and plan per layer, staging the window)
            if (static const bool st_timing = archi::env::get("ARCHI_SPLIT_TIMING") != nullptr; st_timing)
                for (int st = 0; st < n_stages; ++st) {
                    const typename O::VerifierT& v = stage_ver(st);
                    const double w = v.windows > 0 ? (double) v.windows : 1.0;
                    std::fprintf(stderr, "architec serve: stage %d: %lld windows; per window: wait for the GPU %.3f ms, "
                                         "pool + plan %.3f ms, host staging %.3f ms, commit %.3f ms\n", st,
                                 (long long) v.windows, v.ms_wait / w, v.ms_pool / w, v.ms_host / w, v.ms_commit / w);
                }
            if (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {
                // KV streaming, cumulative over the process: blocks the selections named vs blocks read from RAM
                uint64_t miss = 0, look = 0;
                bool over = false;
                for (int64_t i = ss.qsa_ord0; i < ss.qsa_ord0 + ss.qsa_alloc; ++i) {
                    const typename O::KvStreamCountersT c = O::kv_stream_counters(ss.qsa_states[i].map);
                    miss += c.misses; look += c.lookups; over = over || c.overflow;
                }
                std::fprintf(stderr, "architec serve: KV streaming: %.2f%% of %llu block reads hit VRAM, %.1f MiB read "
                                     "from RAM%s\n", look ? 100.0 * (double) (look - miss) / (double) look : 100.0,
                             (unsigned long long) look, (double) miss * 4224.0 / 1048576.0,
                             over ? " - OVERFLOW (too few resident cells)" : "");
            }
            if (sfx_windows > 0)
                std::fprintf(stderr, "architec serve: suffix drafts: %lld windows, %lld of %lld drafts accepted\n",
                             (long long) sfx_windows, (long long) sfx_ok, (long long) sfx_drafts);
            if (o.lookup_chain > 0)
                std::fprintf(stderr, "architec serve: lookup chain: %lld of %lld windows, %lld of %lld chained drafts accepted\n",
                             (long long) chain_windows, (long long) dec_windows, (long long) chain_ok, (long long) chain_drafts);
            if (archi::env::get("ARCHI_SPEC_DEPTH") != nullptr)
                std::fprintf(stderr, "architec serve: spec depth: accepted/tested %lld/%lld %lld/%lld %lld/%lld %lld/%lld %lld/%lld\n",
                             (long long) dp_ok[0], (long long) dp_tested[0], (long long) dp_ok[1], (long long) dp_tested[1],
                             (long long) dp_ok[2], (long long) dp_tested[2], (long long) dp_ok[3], (long long) dp_tested[3],
                             (long long) dp_ok[4], (long long) dp_tested[4]);
            if (O::mtp_top2_env())
                std::fprintf(stderr, "architec serve: mtp top2: rejected/runner-up by depth %lld/%lld %lld/%lld %lld/%lld %lld/%lld "
                                     "of %lld windows\n", (long long) t2_rej[0], (long long) t2_hit[0], (long long) t2_rej[1],
                             (long long) t2_hit[1], (long long) t2_rej[2], (long long) t2_hit[2], (long long) t2_rej[3],
                             (long long) t2_hit[3], (long long) dec_windows);
            for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
                std::fprintf(stderr, "architec serve: CUDA%d: %lld expert entries, %lld active layer launches, %.1f MiB returned "
                                     "(%.1f MiB with full rows) in this request; host %.0f ms staging+launching, %.0f ms "
                                     "waiting for it (since start)\n", r + 1,
                             (long long) (remote_experts[(size_t) r].computed() - remote_before[(size_t) r]),
                             (long long) (remote_experts[(size_t) r].launched_layers() - launches_before[(size_t) r]),
                             (double) (remote_experts[(size_t) r].returned_bytes() - compact_before[(size_t) r]) / 1048576.0,
                             (double) (remote_experts[(size_t) r].full_row_bytes() - full_before[(size_t) r]) / 1048576.0,
                             remote_experts[(size_t) r].ms_begin(), remote_experts[(size_t) r].ms_wait());
            if (prefill_helper_src) {
                const uint64_t blobs = prefill_helper_src->helper_blobs(), bytes = prefill_helper_src->helper_bytes();
                std::fprintf(stderr, "architec serve: prefill helper source: %lld blobs / %.1f MiB taken from a helper's "
                                     "cache in this request\n",
                             (long long) (blobs - helper_blobs_before), (double) (bytes - helper_bytes_before) / 1048576.0);
                helper_blobs_before = blobs;
                helper_bytes_before = bytes;
            }

    return 0;
}

}  // namespace archi_own::serve_request_driver_b70
