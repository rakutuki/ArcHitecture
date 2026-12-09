// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/prefill_m17_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/runtime/prefill_m17_b70.hpp - ArcHitecture Phase 17 Wave 2 (Track H2): the pure-host leftovers of
// src/prefill/prefill.cpp, so that the .cpp keeps only the engine bindings (zero strata/, zero SYCL).
//   PfIndexConstants    the stage-timer slot indices and names every driver template reads as `Ops::kPf...`
//   clamp_ring_override / clamp_expert_group / clamp_cpu_share / clamp_pinned_share   the setter rules
//   format_pf_timer_line  one " name ms (pct%)" cell of the stage-timer report
#pragma once

#include "prefill_driver_b70.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

namespace archi_own::prefill_m17_b70 {
namespace drv = archi_own::prefill_driver_b70;

struct PfIndexConstants {
    static constexpr auto kPfCombine = drv::kPfCombine; static constexpr auto kPfCount = drv::kPfCount;
    static constexpr auto kPfDequant = drv::kPfDequant; static constexpr auto kPfGather = drv::kPfGather;
    static constexpr auto kPfGdn = drv::kPfGdn; static constexpr auto kPfGdnConv = drv::kPfGdnConv;
    static constexpr auto kPfGdnOut = drv::kPfGdnOut; static constexpr auto kPfGdnRec = drv::kPfGdnRec;
    static constexpr auto kPfGemmD = drv::kPfGemmD; static constexpr auto kPfGemmGU = drv::kPfGemmGU;
    static constexpr auto kPfHc = drv::kPfHc; static constexpr auto kPfHcWrite = drv::kPfHcWrite;
    static constexpr auto kPfHostGroup = drv::kPfHostGroup; static constexpr auto kPfKvStage = drv::kPfKvStage;
    static constexpr auto kPfPle = drv::kPfPle; static constexpr auto kPfQsa = drv::kPfQsa;
    static constexpr auto kPfQsaAttn = drv::kPfQsaAttn; static constexpr auto kPfQsaIdx = drv::kPfQsaIdx;
    static constexpr auto kPfQsaSel = drv::kPfQsaSel; static constexpr auto kPfRouter = drv::kPfRouter;
    static constexpr auto kPfStart = drv::kPfStart; static constexpr auto kPfWaitCopy = drv::kPfWaitCopy;
    static inline auto& kPfNames = drv::kPfNames;
};

inline int clamp_ring_override(int slots, int ring_max) { return std::clamp(slots, 0, ring_max); }
inline int clamp_expert_group(int g) { return std::clamp(g, 1, 64); }
// A negative share means "not fixed" (-1); a share above 1 is 1.
inline double clamp_cpu_share(double share) { return share < 0.0 ? -1.0 : std::min(share, 1.0); }

inline std::string format_pf_timer_line(const char* name, double ms, double total_ms) {
    char b[64];
    std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", name, ms, total_ms > 0 ? 100.0 * ms / total_ms : 0.0);
    return b;
}

}  // namespace archi_own::prefill_m17_b70
