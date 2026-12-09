// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/serve_session_io_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/serve_session_io_b70.hpp - ArcHitecture Phase 7-7 (Track B1): --serve SAVE / RESTORE disk-session
// command driver. Header-only C++20, zero strata/ or sycl/ dependency.
#pragma once

#include <algorithm>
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
#include "../../runtime/cli_runner_b70.hpp"
#include "../../runtime/conv_checkpoint_b70.hpp"
#include "../../runtime/serve_loop_b70.hpp"
#include "../../runtime/serve_protocol_b70.hpp"

namespace archi_own::serve_session_io_b70 {

using Clock = std::chrono::steady_clock;

/// Returns 0 to continue the --serve loop, 1 for fatal exit.
template <class O, class B>
inline int handle_save_restore(B& b) {
    auto& cmd = b.cmd; (void) cmd;
    auto& o = b.o; (void) o;
    auto& g = b.g; (void) g;
    auto& ss = b.ss; (void) ss;
    auto& mtp = b.mtp; (void) mtp;
    auto& ver = b.ver; (void) ver;
    auto& stages = b.stages; (void) stages;
    auto& multi_gpu = b.multi_gpu; (void) multi_gpu;
    auto& use_mtp = b.use_mtp; (void) use_mtp;
    auto& live = b.live; (void) live;
    auto& live_imgs = b.live_imgs; (void) live_imgs;
    auto& live_ok = b.live_ok; (void) live_ok;
    auto& checks = b.checks; (void) checks;
    auto& cvec_cached = b.cvec_cached; (void) cvec_cached;
    auto& cvec_scale_cached = b.cvec_scale_cached; (void) cvec_scale_cached;
    auto& tail_ckpt_len = b.tail_ckpt_len; (void) tail_ckpt_len;
    auto& nan_flush = b.nan_flush; (void) nan_flush;
    auto& check_clock = b.check_clock; (void) check_clock;
    auto& bs = b.bs; (void) bs;
    auto& conversations = b.conversations; (void) conversations;
    auto& disk = b.disk; (void) disk;
    auto& adapt_quiesce = b.adapt_quiesce; (void) adapt_quiesce;
    auto& kvg_ensure = b.kvg_ensure; (void) kvg_ensure;
    auto& session_identity = b.session_identity; (void) session_identity;
    auto& err = b.err; (void) err;

            if (cmd.kind == archi_own::serve_proto::CommandKind::Save ||
                cmd.kind == archi_own::serve_proto::CommandKind::Restore) {
                const bool save = cmd.kind == archi_own::serve_proto::CommandKind::Save;
                const std::string& path = cmd.text;
                const auto t0 = Clock::now();
                auto ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
                auto refuse = [&](const std::string& why, typename O::SessionErrorT kind = O::kSessErrInvalid,
                                  bool published = false) {
                    std::fprintf(stderr, "architec serve: session %s %s: %s\n", save ? "save" : "restore", path.c_str(),
                                 why.c_str());
                    std::fputs(archi_own::serve_proto::format_serr(O::session_error_name(kind), published, why).c_str(),
                               stdout);
                    std::fflush(stdout);
                    err.clear();
                };
                if (!use_mtp) {   // a session file carries the draft layer's K/V, as a parked conversation does
                    refuse("session files need --mtp");
                    return 0;
                }
                auto moving = [&](uint64_t done, uint64_t total) {
                    O::progress_at(save ? "writing a session file, MiB" : "reading a session file, MiB",
                                              (int64_t) (done >> 20));
                    O::progress_allow(0);   // a block moved: the ordinary watchdog limit again, and a beat
                    std::fputs(archi_own::serve_proto::format_session((unsigned long long) done,
                                                                      (unsigned long long) total).c_str(), stdout);
                    std::fflush(stdout);
                };
                // a step that blocks in one call: its explicit allowance, on both sides, announced before it starts
                auto blocking = [&](const char* phase, uint64_t bytes) {
                    const int64_t s = O::session_phase_limit_s(bytes);
                    O::progress_at(phase);
                    O::progress_allow(s);
                    std::fputs(archi_own::serve_proto::format_swait(phase, (long long) s).c_str(), stdout);
                    std::fflush(stdout);
                };
                O::progress_at(save ? "saving a session" : "restoring a session");
                if (path.empty()) { refuse("missing path"); return 0; }
                if (!stages.empty() || multi_gpu) { refuse("session files do not support --layer-split"); return 0; }
                if (o.batch > 0) { refuse("session files do not support --batch (parallel requests)"); return 0; }
                if (o.prompt_cache <= 0) { refuse("session files need --prompt-cache > 0"); return 0; }
                if (!ver.wait_commit(err)) {
                    std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                    return 1;
                }
                typename O::SessionFileIdentityT id;
                try {
                    if (!session_identity(id, err, [&] { blocking("fingerprint", 2u << 20); })) {
                        refuse(err, O::kSessErrIo);
                        return 0;
                    }
                } catch (const std::bad_alloc&) {
                    refuse("session identity: out of memory", O::kSessErrMemory);
                    return 0;
                } catch (const std::exception& e) {
                    refuse(std::string("session identity: ") + e.what(), O::kSessErrIo);
                    return 0;
                }
                if (save) {
                    if (!live_ok || live.empty()) { refuse("no complete session to save"); return 0; }
                    size_t bytes = 0, kept = 0;
                    double capture_ms = 0;
                    try {
                        // RAM PREFLIGHT for the save (not a reservation), BEFORE anything is copied: the deepest
                        // checkpoint is chosen by reference, and the copies it will take (the list below and the one
                        // in `meta`), the copied live running state with its tokens and images, the K/V source
                        // directory and the 16 MiB write buffer are asked for above the parking floor.  Only the
                        // deepest checkpoint goes to disk (the next turn's resume point); the K/V is streamed from
                        // the authoritative pools straight into the file, without a full host capture.
                        typename O::SessionSaveLiveT sl;
                        {
                            typename O::ConvStateSizes z;
                            std::string why;
                            uint64_t state = UINT64_MAX;   // unknown sizes: the preflight refuses rather than guesses
                            if (O::conversation_session_sizes(g, ss, z, why)) {
                                const uint64_t q = (uint64_t) std::max<int64_t>(ss.qsa_alloc, 0);
                                const uint64_t per = (uint64_t) z.tail + z.dead + z.block_pos;
                                if (q == 0 || per <= (UINT64_MAX - z.gdn - z.ple) / q) state = z.gdn + z.ple + q * per;
                            }
                            sl.state_bytes = state;
                            sl.tokens = live.size();
                            sl.images = live_imgs.size();
                            sl.kv_layers = (uint64_t) std::max<int64_t>(ss.qsa_alloc, 0) + 1;
                        }
                        const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
                        if (o.session_save_reclaim) {
                            const auto freed = O::session_save_reclaim(
                                checks, conversations, sl, floor, O::available_host_bytes);
                            if (freed.bytes || freed.checkpoints || freed.parked) {
                                // A removed tail must not mark a later checkpoint at this length as a tail.
                                if (tail_ckpt_len >= 0 && std::none_of(checks.begin(), checks.end(), [&](const auto& c) {
                                        return int64_t(c.ids.size()) == tail_ckpt_len;
                                    })) tail_ckpt_len = -1;
                                std::fprintf(stderr, "architec serve: save reclaimed %zu checkpoints, %zu parked, "
                                                     "%zu host bytes; checking RAM again\n",
                                             freed.checkpoints, freed.parked, freed.bytes);
                            }
                        }
                        auto admit = [&](uint64_t need, std::string& why) {
                            const auto mem = O::sample_host_memory();
                            const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
                            if (O::conversation_memory_admit(avail, need, floor)) return true;
                            why = "not enough RAM to save the session (" +
                                  (need == UINT64_MAX ? std::string("unknown") : std::to_string(need >> 20)) +
                                  " MiB plus a floor of " + std::to_string((long long) o.conversation_cache_min_free_mib) +
                                  " MiB needed, " + O::call_ram_note(mem) + ")";
                            return false;
                        };
                        std::vector<typename O::ConvCheckpoint> disk_checks;
                        std::string why;
                        if (!O::session_save_checkpoints(checks, sl, admit, disk_checks, why)) {
                            refuse(why, O::kSessErrMemory);
                            return 0;
                        }
                        kept = disk_checks.size();
                        const typename O::ConvView view{live, live_imgs, disk_checks, cvec_cached};
                        typename O::SavedConvT meta;
                        std::vector<typename O::SessionKvSourceT> sources;
                        // the live running state comes off the device in one synchronous copy
                        blocking("capture", sl.state_bytes == UINT64_MAX ? 0 : sl.state_bytes);
                        if (!O::conversation_snapshot_sources(meta, sources, view, ss, g, mtp.kv_state(),
                                                                         err)) {
                            refuse(err, O::kSessErrIo);
                            return 0;
                        }
                        capture_ms = ms();
                        typename O::SessionWriteOptionsT wo;
                        wo.min_free_bytes = (uint64_t) o.session_min_free_mib << 20;
                        wo.progress = moving;
                        wo.phase = blocking;
                        typename O::SessionStatusT st;
                        if (!O::session_file_write(path, meta, sources, id, bytes, err, wo, &st)) {
                            refuse(err, st.error, st.published);
                            return 0;
                        }
                        if (st.dir_flush_unsupported)
                            std::fprintf(stderr, "architec serve: session saved to %s; this filesystem cannot flush a "
                                                 "folder, so the new name is not flushed\n", path.c_str());
                    } catch (const std::bad_alloc&) {
                        refuse("not enough RAM to save the session", O::kSessErrMemory);
                        return 0;
                    }
                    std::fprintf(stderr, "architec serve: session saved %zu tokens, %zu of %zu checkpoints, %zu bytes to %s "
                                 "in %.1f ms (state %.1f ms)\n", live.size(), kept, checks.size(), bytes,
                                 path.c_str(), ms(), capture_ms);
                    std::fputs(archi_own::serve_proto::format_saved((unsigned long long) live.size(),
                                                                    (unsigned long long) bytes, ms()).c_str(), stdout);
                } else {
                    typename O::SavedConvT image;
                    size_t bytes = 0;
                    try {
                        // bounds this session can ever restore (geometry, layer range, tokens, checkpoints, every
                        // state and K/V part), checked as the file is parsed and before each array is allocated; the
                        // file size follows from them.  The RAM the parse needs at its peak is asked first.
                        typename O::SessionReadLimitsT limits;
                        limits.progress = moving;
                        const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
                        limits.admit = [floor, &o](uint64_t need, std::string& why) {
                            const auto mem = O::sample_host_memory();
                            const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
                            if (O::conversation_memory_admit(avail, need, floor)) return true;
                            why = "not enough RAM to read it (" + std::to_string(need >> 20) + " MiB plus a floor of " +
                                  std::to_string((long long) o.conversation_cache_min_free_mib) + " MiB needed, " +
                                  O::call_ram_note(mem) + ")";
                            return false;
                        };
                        if (!O::conversation_session_read_limits(
                                limits, ss, g, mtp.kv_state(), (uint64_t) o.max_context,
                                (uint64_t) std::max(o.prompt_cache, 1), err)) {
                            refuse(err, O::kSessErrIo);
                            return 0;
                        }
                        typename O::SessionStatusT st;
                        if (!O::session_file_read(path, id, image, bytes, err, limits, &st)) {
                            refuse(err, st.error);
                            return 0;
                        }
                    } catch (const std::bad_alloc&) {
                        refuse("not enough RAM to read the session", O::kSessErrMemory);
                        return 0;
                    }
                    const double read_ms = ms();
                    // the whole image against this engine, still without any device write
                    blocking("validate", bytes);
                    if (!O::conversation_snapshot_validate(image, ss, g, mtp.kv_state(), err)) {
                        refuse(err);
                        return 0;
                    }
                    // the elastic K/V (--kv-grow) maps only the cells it has grown to: make room for the file's cells
                    if (!kvg_ensure((int64_t) image.live.ids.size() + 256,
                                    adapt_quiesce)) {
                        refuse("the K/V cannot grow to the saved conversation: no VRAM is left",
                               O::kSessErrMemory);
                        return 0;
                    }
                    conversations.take_reuse();   // retained K/V described the outgoing session
                    live_ok = false;
                    // host -> device in synchronous copies of the whole state: one bounded allowance
                    blocking("transfer", bytes);
                    if (O::conversation_snapshot_restore(image, ss, g, mtp.kv_state(), err) !=
                        O::kConvRestored) {
                        // validated above: a failure here is a transfer failure, after device writes began - never
                        // decode from a partial state; the server starts the engine again
                        std::fprintf(stderr, "architec serve: session restore %s: transfer failed: %s\n", path.c_str(),
                                     err.c_str());
                        std::fputs(archi_own::serve_proto::format_fatal_restore(err).c_str(), stdout);
                        std::fflush(stdout);
                        return 1;
                    }
                    live = std::move(image.live.ids);
                    live_imgs = std::move(image.live.imgs);
                    checks = std::move(image.checkpoints);
                    for (const typename O::ConvCheckpoint& c : checks) check_clock = std::max(check_clock, c.used);
                    cvec_cached = image.cvec;
                    cvec_scale_cached = image.cvec ? 1.0f : 0.0f;
                    live_ok = true;
                    if (nan_flush) {   // #879: the file replaced the poisoned session; the parked ones and idle slots go
                        nan_flush = false;
                        const size_t n_parked = conversations.clear();
                        for (auto& sl : bs)
                            if (sl.active) sl.tainted = true;
                            else if (sl.cached) {
                                sl.cached = false;
                                sl.partial = false;
                                sl.checks.clear();
                            }
                        std::fprintf(stderr, "architec serve: after non-finite logits (#879): the restored session "
                                             "replaces the live one; dropped %zu parked conversation%s\n", n_parked,
                                     n_parked == 1 ? "" : "s");
                    }
                    std::fprintf(stderr, "architec serve: session restored %zu tokens, %zu checkpoints, %zu bytes from %s "
                                 "in %.1f ms (read+check %.1f ms)\n", live.size(), checks.size(), bytes, path.c_str(),
                                 ms(), read_ms);
                    std::fputs(archi_own::serve_proto::format_restored((unsigned long long) live.size(),
                                                                       (unsigned long long) bytes, ms()).c_str(), stdout);
                }
                std::fflush(stdout);
                return 0;
            }

    return 0;
}

}  // namespace archi_own::serve_session_io_b70
