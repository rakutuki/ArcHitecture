// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::layer_split_b70 {

inline constexpr int64_t kMinStageLayers = 3;

struct Placement {
    std::vector<int64_t> cuts;
    double ms = 0.0;
    int64_t min_spare = 0;
};

struct SplitAutoInput {
    using CapRawFn = int64_t (*)(int stage_idx, int64_t lo, int64_t hi, bool is_last, void* ctx);
    using HelperCapFn = int64_t (*)(int gpu_idx, void* ctx);
    using OrderSyncFn = void (*)(const int* ord, int ns, void* ctx);
    using DevPciFn = const char* (*)(int dev_id, void* ctx);

    int ns = 0;
    int64_t L = 0;
    int Ka = 0;
    bool native_pack = false;
    bool drafts = false;
    bool split_order_given = false;
    bool own_prompt = false;
    bool allow_helper = true;

    std::vector<int> ord;
    std::vector<int> dev_ids;
    std::vector<std::string> dev_pcis;

    std::vector<double> bw;
    std::vector<double> link_gbps;
    std::vector<double> copy_ms;
    std::vector<double> link_scale;
    double cpu_bw = 0.0;

    int64_t canon_all = 0;
    int64_t nat_all = 0;
    int64_t head_bytes = 0;
    int64_t handoff_bytes = 0;
    int64_t prompt_min = 0;

    double rows = 3.0;
    double mass_exp = 0.8;
    double gain_pct = 5.0;
    std::string role_env;

    bool headroom = true;
    double headroom_tol = 0.002;
    double near_tie_pct = 4.0;

    std::vector<int64_t> layer_blob_bytes;
    std::vector<int64_t> layer_slot_cost;
    std::vector<std::pair<int64_t, int64_t>> prof;

    CapRawFn cap_raw_fn = nullptr;
    HelperCapFn helper_cap_fn = nullptr;
    OrderSyncFn order_sync_fn = nullptr;
    DevPciFn dev_pci_fn = nullptr;
    void* ctx = nullptr;

    std::FILE* log_file = stderr;
};

struct SplitAutoResult {
    bool ok = false;
    std::vector<int64_t> best_at;
    std::vector<int> best_ord;
    double best_ms = 1e30;
    double best_mass = 0.0;
    int64_t best_held = 0;
    bool use_helper = false;
    int helper_gpu_dev = -1;
    int64_t helper_slots = 0;
    std::string stderr_log;
};

inline int64_t smallest_stage(const std::vector<int64_t>& at, int64_t L) {
    if (at.empty()) return L;
    int64_t mn = at[0];
    for (size_t i = 1; i < at.size(); ++i) mn = std::min(mn, at[i] - at[i - 1]);
    mn = std::min(mn, L - at.back());
    return mn;
}

inline bool restriction_possible(int64_t L, int ns) {
    return ns >= 2 && L >= (int64_t) ns * kMinStageLayers;
}

inline bool has_tiny_stage(const std::vector<int64_t>& at, int64_t L) {
    return smallest_stage(at, L) < kMinStageLayers;
}

inline bool below_floors(const std::vector<int64_t>& at, int64_t L, const std::vector<int64_t>& floors) {
    const size_t nst = at.size() + 1;
    if (floors.size() != nst) return false;
    for (size_t i = 0; i < nst; ++i) {
        const int64_t lo = i == 0 ? 0 : at[i - 1];
        const int64_t hi = i + 1 < nst ? at[i] : L;
        if (hi - lo < floors[i]) return true;
    }
    return false;
}

inline std::vector<int64_t> share_floors(const std::vector<int64_t>& rooms, int64_t L) {
    const size_t n = rooms.size();
    if (n == 0 || L <= 0) return {};
    double total = 0.0;
    for (const int64_t r : rooms) total += (double) std::max<int64_t>(r, 0);
    if (total <= 0.0) return std::vector<int64_t>(n, kMinStageLayers);
    std::vector<int64_t> floors(n);
    int64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        const double share = (double) std::max<int64_t>(rooms[i], 0) / total * (double) L;
        floors[i] = std::max<int64_t>(kMinStageLayers, (int64_t) std::floor(share));
        sum += floors[i];
    }
    if (sum > L) return std::vector<int64_t>(n, kMinStageLayers);
    return floors;
}

inline bool floors_exceed_minimum(const std::vector<int64_t>& floors) {
    if (floors.empty()) return false;
    for (const int64_t f : floors) {
        if (f > kMinStageLayers) return true;
    }
    return false;
}

inline size_t pick_with_headroom(const std::vector<Placement>& cand, double tol) {
    if (cand.empty()) return 0;
    double min_ms = cand[0].ms;
    for (size_t i = 1; i < cand.size(); ++i) {
        if (cand[i].ms < min_ms) min_ms = cand[i].ms;
    }
    const double limit = min_ms * (1.0 + std::max(0.0, tol)) + 1e-9;
    size_t pick = 0;
    int64_t best_spare = INT64_MIN;
    double pick_ms = 1e30;
    for (size_t i = 0; i < cand.size(); ++i) {
        if (cand[i].ms > limit) continue;
        if (cand[i].min_spare > best_spare ||
            (cand[i].min_spare == best_spare && cand[i].ms < pick_ms - 1e-9)) {
            pick = i;
            best_spare = cand[i].min_spare;
            pick_ms = cand[i].ms;
        }
    }
    return pick;
}

inline void append_log(std::string& log_buf, std::FILE* stream, const char* fmt, ...) {
    va_list args1;
    va_start(args1, fmt);
    va_list args2;
    va_copy(args2, args1);
    const int n = std::vsnprintf(nullptr, 0, fmt, args1);
    va_end(args1);
    if (n > 0) {
        const size_t old_sz = log_buf.size();
        log_buf.resize(old_sz + (size_t) n);
        std::vsnprintf(log_buf.data() + old_sz, (size_t) n + 1, fmt, args2);
        if (stream != nullptr) {
            std::fwrite(log_buf.data() + old_sz, 1, (size_t) n, stream);
        }
    }
    va_end(args2);
}

inline SplitAutoResult plan_layer_split_auto(const SplitAutoInput& in) {
    SplitAutoResult res;
    const int ns = in.ns;
    const int64_t L = in.L;
    if (ns <= 0 || L <= 0 || in.cap_raw_fn == nullptr ||
        (int) in.ord.size() < ns || (int) in.dev_ids.size() < ns ||
        (int) in.bw.size() < ns || (int) in.link_gbps.size() < ns ||
        (int) in.copy_ms.size() < ns || (int) in.link_scale.size() < ns ||
        (int64_t) in.layer_blob_bytes.size() < L ||
        (int64_t) in.layer_slot_cost.size() < L) {
        return res;
    }

    auto dev_of_stage = [&](int d) -> int { return in.dev_ids[(size_t) d]; };

    std::vector<int> ord(in.ord.begin(), in.ord.begin() + ns);
    const std::vector<double>& link_scale = in.link_scale;
    const std::vector<double>& bw = in.bw;
    const std::vector<double>& link_gbps = in.link_gbps;
    const std::vector<double>& copy_ms = in.copy_ms;

    for (int i = 0; i < ns; ++i) {
        const double lbw = link_gbps[(size_t) i];
        append_log(res.stderr_log, in.log_file,
                   "architec generate: layer split auto: CUDA%d link %.1f GB/s (a 64 KiB copy %.3f ms) -> "
                   "miss cost x%.2f\n",
                   dev_of_stage(i), lbw, copy_ms[(size_t) i], link_scale[(size_t) i]);
    }

    const double rows = in.rows;
    const double dense_layer = (double) (in.canon_all + in.nat_all) / (double) L;
    const double mass_exp = in.mass_exp;
    std::vector<double> mass(in.prof.size());
    for (size_t r = 0; r < in.prof.size(); ++r) mass[r] = std::pow((double) r + 1.0, -mass_exp);
    std::vector<double> layer_mass((size_t) L, 0.0), layer_held((size_t) L, 0.0);
    for (size_t r = 0; r < in.prof.size(); ++r) layer_mass[(size_t) in.prof[r].first] += mass[r];

    auto cost = [&](int64_t l) -> int64_t {
        return in.layer_slot_cost[(size_t) l];
    };

    const double hand_bytes = rows * (double) in.handoff_bytes;
    auto side_ms = [&](int d) -> double {
        return link_gbps[(size_t) d] > 0.0 && copy_ms[(size_t) d] >= 0.0
                   ? copy_ms[(size_t) d] + hand_bytes / (link_gbps[(size_t) d] * 1e6) : 0.05;
    };
    const bool drafts = in.drafts;

    std::vector<int64_t> cap((size_t) ns), used((size_t) ns);
    std::vector<uint8_t> full((size_t) ns, 0);
    bool startable = true;
    auto predict = [&](const std::vector<int64_t>& at, double& held_mass, int64_t& held) -> double {
        const int nst = (int) at.size() + 1;
        startable = true;
        for (int i = 0; i < nst; ++i) {
            const int64_t lo = i == 0 ? 0 : at[(size_t) i - 1], hi = i + 1 < nst ? at[(size_t) i] : L;
            const int64_t raw = in.cap_raw_fn(i, nst == 1 ? 0 : lo, nst == 1 ? -1 : hi, i + 1 == nst, in.ctx);
            if (raw < in.prompt_min) startable = false;
            cap[(size_t) i] = std::max<int64_t>(raw, 0);
        }
        std::fill(used.begin(), used.end(), 0);
        std::fill(layer_held.begin(), layer_held.end(), 0.0);
        held = 0;
        std::fill(full.begin(), full.end(), 0);
        for (size_t r = 0; r < in.prof.size(); ++r) {
            const int64_t l = in.prof[r].first;
            int st = 0;
            while (st + 1 < nst && l >= at[(size_t) st]) ++st;
            if (full[(size_t) st]) continue;
            if (used[(size_t) st] + cost(l) > cap[(size_t) st]) { full[(size_t) st] = 1; continue; }
            used[(size_t) st] += cost(l);
            layer_held[(size_t) l] += mass[r];
            ++held;
        }
        double ms = 0, all = 0, kept = 0;
        for (int i = 1; i < nst; ++i) ms += side_ms(ord[(size_t) i - 1]) + side_ms(ord[(size_t) i]);
        for (int64_t l = 0; l < L; ++l) {
            int st = 0;
            while (st + 1 < nst && l >= at[(size_t) st]) ++st;
            const int d = ord[(size_t) st];
            const double hit = layer_mass[(size_t) l] > 0 ? layer_held[(size_t) l] / layer_mass[(size_t) l] : 1.0;
            const double experts = (double) in.Ka * rows * (double) in.layer_blob_bytes[(size_t) l];
            ms += dense_layer / bw[(size_t) d] +
                  std::max(experts * hit / bw[(size_t) d], experts * (1.0 - hit) / in.cpu_bw * link_scale[(size_t) d]);
            all += layer_mass[(size_t) l];
            kept += layer_held[(size_t) l];
        }
        const int last = ord[(size_t) nst - 1];
        ms += ((double) in.head_bytes + (drafts ? (rows - 1.0) * dense_layer : 0.0)) / bw[(size_t) last];
        held_mass = all > 0 ? kept / all : 1.0;
        return ms;
    };

    if (in.order_sync_fn != nullptr) in.order_sync_fn(ord.data(), ns, in.ctx);
    {
        double hm = 0;
        int64_t held = 0;
        const double one = predict({}, hm, held);
        append_log(res.stderr_log, in.log_file,
                   "architec generate: layer split auto: CUDA0 alone would take %.1f ms per window (~%.1f%% "
                   "of the routed mass cached)\n",
                   one, 100.0 * hm);
    }

    if (ns == 1) {
        res.best_ord = ord;
        return res;
    }

    std::vector<int64_t> best, at((size_t) ns - 1);
    double best_ms = 1e30, best_mass = 0;
    int64_t best_held = 0, best_room = 0;
    bool gate = true;
    std::vector<std::pair<double, std::vector<int64_t>>> priced;
    int64_t min_stage_layers = 1;
    std::vector<int64_t> stage_floors;
    struct Scored { Placement p; double mass; int64_t held; };
    std::vector<Scored> scored;

    auto consider = [&]() {
        if (min_stage_layers > 1 && smallest_stage(at, L) < min_stage_layers) return;
        if (!stage_floors.empty() && below_floors(at, L, stage_floors)) return;
        double hm = 0;
        int64_t held = 0;
        const double ms = predict(at, hm, held);
        if (gate && !startable) return;
        if (ns <= 3) priced.emplace_back(ms, at);
        int64_t room = INT64_MAX;
        for (size_t i = 0; i < at.size() + 1; ++i) room = std::min(room, cap[i] - used[i]);
        scored.push_back({{at, ms, room}, hm, held});
        if (ms < best_ms - 1e-9 || (ms <= best_ms + 1e-9 && room > best_room)) {
            best = at; best_ms = ms; best_mass = hm; best_held = held; best_room = room;
        }
    };

    auto search = [&] {
        priced.clear();
        scored.clear();
        if (ns == 2) {
            for (int64_t k = 2; k < L; ++k) { at[0] = k; consider(); }
        } else if (ns == 3) {
            for (int64_t k1 = 2; k1 + 1 < L; ++k1)
                for (int64_t k2 = k1 + 1; k2 < L; ++k2) { at[0] = k1; at[1] = k2; consider(); }
        } else if (ns == 4) {
            for (int64_t k1 = 2; k1 + 2 < L; ++k1)
                for (int64_t k2 = k1 + 1; k2 + 1 < L; ++k2)
                    for (int64_t k3 = k2 + 1; k3 < L; ++k3) { at[0] = k1; at[1] = k2; at[2] = k3; consider(); }
        } else {
            double total = 0;
            for (const double c : bw) total += c;
            double acc = 0;
            for (int i = 0; i + 1 < ns; ++i) {
                acc += bw[(size_t) i];
                at[(size_t) i] = std::clamp<int64_t>((int64_t) std::llround(acc / total * (double) L),
                                                    i == 0 ? 2 : at[(size_t) i - 1] + 1, L - (ns - 1 - i));
            }
            consider();
        }
    };

    auto run_order = [&](const std::vector<int>& order) -> double {
        ord = order;
        if (in.order_sync_fn != nullptr) in.order_sync_fn(ord.data(), ns, in.ctx);
        best.clear();
        best_ms = 1e30; best_mass = 0; best_held = 0; best_room = 0;
        search();
        return best.empty() ? 1e30 : best_ms;
    };

    auto order_text = [&](const std::vector<int>& order) {
        std::string str;
        for (const int d : order) str += (str.empty() ? "CUDA" : ", CUDA") + std::to_string(dev_of_stage(d));
        return str;
    };

    std::vector<int> given(ord), pick(ord);
    auto by_bw = [&](int x, int y) { return bw[(size_t) x] < bw[(size_t) y]; };
    if (!in.split_order_given && ns > 1) {
        const double given_ms = run_order(given);
        double pick_ms = given_ms;
        std::vector<int> rest(given.begin() + 1, given.end());
        std::vector<std::vector<int>> orders;
        if (ns <= 4) {
            std::sort(rest.begin(), rest.end());
            do {
                std::vector<int> c{0};
                c.insert(c.end(), rest.begin(), rest.end());
                if (c != given) orders.push_back(c);
            } while (std::next_permutation(rest.begin(), rest.end()));
        } else {
            std::stable_sort(rest.begin(), rest.end(), by_bw);
            std::vector<int> c{0};
            c.insert(c.end(), rest.begin(), rest.end());
            if (c != given) orders.push_back(c);
        }
        for (const auto& c : orders)
            if (const double m = run_order(c); m < pick_ms) { pick_ms = m; pick = c; }
        if (pick_ms >= given_ms * 0.98) pick = given;
        else
            append_log(res.stderr_log, in.log_file,
                       "architec generate: layer split auto: stage order %s (%.1f ms per decode window, "
                       "%.1f in the given order %s; --split-order as-given keeps that)\n",
                       order_text(pick).c_str(), pick_ms, given_ms, order_text(given).c_str());

        if (ns <= 4) {
            std::vector<int> first_best;
            double first_ms = pick == given ? given_ms : pick_ms;
            for (int f = 1; f < ns; ++f) {
                std::vector<int> c{f};
                for (int d = 0; d < ns; ++d)
                    if (d != f) c.push_back(d);
                std::stable_sort(c.begin() + 1, c.end(), by_bw);
                if (const double m = run_order(c); m < first_ms * 0.98) { first_ms = m; first_best = c; }
            }
            if (!first_best.empty()) {
                std::string pcis;
                for (const int d : first_best) {
                    std::string pci;
                    if ((size_t) d < in.dev_pcis.size() && !in.dev_pcis[(size_t) d].empty()) {
                        pci = in.dev_pcis[(size_t) d];
                    } else if (in.dev_pci_fn != nullptr) {
                        const char* p = in.dev_pci_fn(dev_of_stage(d), in.ctx);
                        if (p != nullptr) pci = p;
                    }
                    if (pci.empty()) pci = std::to_string(dev_of_stage(d));
                    pcis += (pcis.empty() ? "" : ",") + pci;
                }
                append_log(res.stderr_log, in.log_file,
                           "architec generate: layer split auto: with %s first the window is predicted at "
                           "%.1f ms: setup --gpus in that order (the cards %s) would be faster\n",
                           order_text(first_best).c_str(), first_ms, pcis.c_str());
            }
        }
    }

    ord = pick;
    if (in.order_sync_fn != nullptr) in.order_sync_fn(ord.data(), ns, in.ctx);
    best.clear();
    best_ms = 1e30; best_mass = 0; best_held = 0; best_room = 0;
    search();

    auto fmt = [](const std::vector<int64_t>& v) {
        std::string str;
        for (const int64_t k : v) str += (str.empty() ? "" : ",") + std::to_string(k);
        return str;
    };

    if (!best.empty() && restriction_possible(L, ns) && has_tiny_stage(best, L)) {
        const std::vector<int64_t> first = best;
        const double first_ms = best_ms, first_mass = best_mass;
        const int64_t first_held = best_held, first_room = best_room;
        std::vector<std::pair<double, std::vector<int64_t>>> first_priced;
        first_priced.swap(priced);

        bool share_pick = false;
        if (ns == 2) {
            std::vector<int64_t> rooms((size_t) ns);
            for (int i = 0; i < ns; ++i)
                rooms[(size_t) i] =
                    std::max<int64_t>(0, in.cap_raw_fn(i, L * i / ns, L * (i + 1) / ns, i + 1 == ns, in.ctx));
            const std::vector<int64_t> floors = share_floors(rooms, L);
            if (floors_exceed_minimum(floors)) {
                best.clear();
                best_ms = 1e30; best_mass = 0; best_held = 0; best_room = 0;
                stage_floors = floors;
                search();
                stage_floors.clear();
                share_pick = !best.empty();
                if (share_pick)
                    append_log(res.stderr_log, in.log_file,
                               "architec generate: layer split auto: K=%s would give a stage fewer than "
                               "%lld layers (a tiny expert cache there clamps the prompt chunk of every "
                               "card) and leave that card idle; chose K=%s instead, which gives each card "
                               "at least its share of the layers by its room for experts (%.1f ms per "
                               "decode window, not %.1f; --layer-split N sets it by hand)\n",
                               fmt(first).c_str(), (long long) kMinStageLayers,
                               fmt(best).c_str(), best_ms, first_ms);
            }
        }
        if (!share_pick) {
            best.clear();
            best_ms = 1e30; best_mass = 0; best_held = 0; best_room = 0;
            min_stage_layers = kMinStageLayers;
            search();
            min_stage_layers = 1;
            if (best.empty()) {
                best = first; best_ms = first_ms; best_mass = first_mass;
                best_held = first_held; best_room = first_room;
                priced = std::move(first_priced);
                append_log(res.stderr_log, in.log_file,
                           "architec generate: layer split auto: K=%s gives a stage fewer than %lld "
                           "layers (a tiny expert cache clamps the prompt chunk), but no placement with "
                           "at least that many layers can start; keeping it\n",
                           fmt(first).c_str(), (long long) kMinStageLayers);
            } else {
                append_log(res.stderr_log, in.log_file,
                           "architec generate: layer split auto: K=%s would give a stage fewer than %lld "
                           "layers (a tiny expert cache there clamps the prompt chunk of every card); "
                           "chose K=%s instead (%.1f ms per decode window, not %.1f)\n",
                           fmt(first).c_str(), (long long) kMinStageLayers,
                           fmt(best).c_str(), best_ms, first_ms);
            }
        }
    }

    if (best.empty()) {
        gate = false;
        search();
        append_log(res.stderr_log, in.log_file,
                   "architec generate: layer split auto: WARNING: no placement leaves every card room for the "
                   "prompt path's buffers (%lld MiB a stage%s); the engine may run out of VRAM at start: a "
                   "smaller --max-context, a smaller --prefill chunk or a smaller --vram-reserve-mib leaves "
                   "more\n",
                   (long long) (std::max<int64_t>(in.prompt_min, 0) >> 20),
                   in.own_prompt ? ", its own buffers counted in" : " lent from its cache");
    }

    if (in.headroom && !best.empty() && scored.size() > 1) {
        std::vector<Placement> cand;
        cand.reserve(scored.size());
        for (const Scored& s : scored) cand.push_back(s.p);
        const size_t i = pick_with_headroom(cand, in.headroom_tol);
        if (cand[i].cuts != best) {
            append_log(res.stderr_log, in.log_file,
                       "architec generate: layer split auto: K=%s instead of K=%s (%.1f against %.1f ms per "
                       "decode window, its fullest card keeps %lld MiB, not %lld; #1440, "
                       "STRATA_SPLIT_HEADROOM=0 keeps K=%s)\n",
                       fmt(cand[i].cuts).c_str(), fmt(best).c_str(), cand[i].ms, best_ms,
                       (long long) (cand[i].min_spare >> 20), (long long) (best_room >> 20), fmt(best).c_str());
            best = cand[i].cuts; best_ms = cand[i].ms; best_mass = scored[i].mass; best_held = scored[i].held;
            best_room = cand[i].min_spare;
        }
    }

    res.ok = !best.empty();
    res.best_at = best;
    res.best_ord = ord;
    res.best_ms = best_ms;
    res.best_mass = best_mass;
    res.best_held = best_held;

    std::string ks;
    for (const int64_t k : best) ks += (ks.empty() ? "" : ",") + std::to_string(k);
    append_log(res.stderr_log, in.log_file,
               "architec generate: layer split auto: K=%s - predicted %.1f ms per decode window; the caches "
               "hold %lld of %zu profiled pairs (~%.1f%% of the routed mass)\n",
               ks.c_str(), best_ms, (long long) best_held, in.prof.size(), 100.0 * best_mass);

    {
        const auto [bw_lo, bw_hi] = std::minmax_element(bw.begin(), bw.begin() + ns);
        const auto [ls_lo, ls_hi] = std::minmax_element(link_scale.begin(), link_scale.begin() + ns);
        const bool mixed = *bw_hi > *bw_lo * 1.10 || *ls_hi > *ls_lo * 1.10;
        const double near_pct = in.near_tie_pct;
        const std::vector<int64_t>* alt = nullptr;
        double alt_ms = 1e30;
        if (mixed && near_pct > 0 && ns <= 3 && best_ms > 0) {
            for (const auto& pc : priced) {
                if (pc.first > best_ms * (1.0 + near_pct / 100.0) || pc.first >= alt_ms) continue;
                int64_t dist = 0;
                for (size_t i = 0; i < pc.second.size() && i < best.size(); ++i)
                    dist = std::max<int64_t>(dist, std::llabs(pc.second[i] - best[i]));
                if (dist < 3) continue;
                alt = &pc.second;
                alt_ms = pc.first;
            }
        }
        if (alt != nullptr) {
            std::string as;
            for (const int64_t k : *alt) as += (as.empty() ? "" : ",") + std::to_string(k);
            append_log(res.stderr_log, in.log_file,
                       "architec generate: layer split auto: NEAR TIE - K=%s is predicted %.1f ms per "
                       "decode window, within %.1f%% of K=%s (%.1f ms); the cards differ, so the "
                       "prediction may not rank them (it prices decode, not the prompt).  To try the "
                       "other: --layer-split %s\n",
                       as.c_str(), alt_ms, 100.0 * (alt_ms / best_ms - 1.0), ks.c_str(), best_ms, as.c_str());
        }
    }

    const std::string& role = in.role_env;
    if (ns == 2 && in.allow_helper && role != "split" && in.helper_cap_fn != nullptr) {
        const int h = 1;
        std::vector<double> held0_l((size_t) L, 0.0), heldh_l((size_t) L, 0.0);
        const int64_t cap0 = std::max<int64_t>(in.cap_raw_fn(0, 0, -1, true, in.ctx), 0);
        const int64_t caph = in.helper_cap_fn(h, in.ctx);
        int64_t u0 = 0, uh = 0, nh = 0;
        bool full0 = false;
        for (size_t r = 0; r < in.prof.size(); ++r) {
            const int64_t l = in.prof[r].first, c = cost(l);
            if (!full0) {
                if (u0 + c <= cap0) {
                    u0 += c;
                    held0_l[(size_t) l] += mass[r];
                    continue;
                }
                full0 = true;
            }
            if (uh + c > caph) break;
            uh += c;
            heldh_l[(size_t) l] += mass[r];
            ++nh;
        }
        const double rt = 2.0 * side_ms(h);
        double ms = 0, kept = 0, all = 0;
        for (int64_t l = 0; l < L; ++l) {
            const double lm = layer_mass[(size_t) l];
            const double hit0 = lm > 0 ? held0_l[(size_t) l] / lm : 1.0;
            const double hith = lm > 0 ? heldh_l[(size_t) l] / lm : 0.0;
            const double experts = (double) in.Ka * rows * (double) in.layer_blob_bytes[(size_t) l];
            const double gpu = experts * hit0 / bw[0];
            const double cpu = experts * std::max(0.0, 1.0 - hit0 - hith) / in.cpu_bw * link_scale[0];
            const double help = hith > 0 ? experts * hith / bw[(size_t) h] + rt : 0.0;
            ms += dense_layer / bw[0] + std::max({gpu, cpu, help});
            kept += held0_l[(size_t) l] + heldh_l[(size_t) l];
            all += lm;
        }
        ms += ((double) in.head_bytes + (drafts ? (rows - 1.0) * dense_layer : 0.0)) / bw[0];
        const double gain_pct = in.gain_pct;
        const bool faster = ms < best_ms * (1.0 - gain_pct / 100.0);
        const bool helper = nh > 0 && (role == "helper" || (role.empty() && faster));
        append_log(res.stderr_log, in.log_file,
                   "architec generate: layer split auto: CUDA%d as a helper expert cache instead: %.1f ms per "
                   "decode window (%lld more experts there, ~%.1f%% of the routed mass on the GPUs) "
                   "against %.1f split at K=%s -> %s%s\n",
                   dev_of_stage(h), ms, (long long) nh, all > 0 ? 100.0 * kept / all : 0.0, best_ms, ks.c_str(),
                   helper ? "the helper" : "the split",
                   !role.empty() ? " (STRATA_SPLIT_ROLE)"
                   : !helper && nh > 0 && ms < best_ms ? " (not faster by STRATA_SPLIT_HELPER_GAIN_PCT; the "
                                                         "split also reads the prompt on both GPUs)" : "");
        if (helper) {
            res.use_helper = true;
            res.helper_gpu_dev = dev_of_stage(h);
            res.helper_slots = nh;
        }
    }

    return res;
}

}  // namespace archi_own::layer_split_b70
