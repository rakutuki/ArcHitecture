// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace archi_own::plan_cli_b70 {

inline constexpr uint64_t kDefaultCtx = 20480;
inline constexpr uint64_t kDefaultFreeVram = 12ull * 1000 * 1000 * 1000;

struct PlanCliArgs {
    uint64_t ctx = kDefaultCtx;
    uint64_t free_vram = kDefaultFreeVram;
    uint64_t dense_bytes = 0;
    uint64_t embd_bytes = 0;
    uint64_t workspace_bytes = 0;
    uint64_t state_bytes = 0;
    bool state_given = false;
    bool show_help = false;
    bool ok = true;
    std::string error_msg;
};

inline const char* usage_text() noexcept {
    return "usage: architec-plan[--max-context N] [--vram BYTES] [--dense B] [--embd B]\n"
           "                   [--workspace B] [--state B] [--pool B]\n"
           "  --state defaults to the geometry's own GDN recurrence + conv history, NOT to 0:\n"
           "  the flag used to default to zero and nothing passed it, so the planner silently\n"
           "  planned without 117.7 MB (85 expert slots) of non-evictable state.\n";
}

inline PlanCliArgs parse_plan_cli_args(int argc, char** argv) {
    PlanCliArgs out;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](uint64_t& dst) -> bool {
            if (i + 1 >= argc) {
                out.ok = false;
                out.error_msg = a + " needs a value\n";
                return false;
            }
            dst = std::strtoull(argv[++i], nullptr, 10);
            return true;
        };
        if (a == "--max-context") {
            if (!next(out.ctx)) return out;
        } else if (a == "--vram") {
            if (!next(out.free_vram)) return out;
        } else if (a == "--dense") {
            if (!next(out.dense_bytes)) return out;
        } else if (a == "--embd") {
            if (!next(out.embd_bytes)) return out;
        } else if (a == "--workspace") {
            if (!next(out.workspace_bytes)) return out;
        } else if (a == "--state") {
            if (!next(out.state_bytes)) return out;
            out.state_given = true;
        } else if (a == "--pool") {
            uint64_t v = 0;
            if (!next(v)) return out;
            out.free_vram = v;
        } else if (a == "--help" || a == "-h") {
            out.show_help = true;
            return out;
        } else {
            out.ok = false;
            out.error_msg = "unknown argument: " + a + "\n";
            return out;
        }
    }
    return out;
}

inline uint64_t compute_effective_pool(uint64_t free_vram, uint64_t dense_bytes, uint64_t embd_bytes,
                                       uint64_t default_pool) noexcept {
    const uint64_t overhead = dense_bytes + embd_bytes;
    const uint64_t pool = free_vram > overhead ? free_vram - overhead : 0;
    return pool != 0 ? pool : default_pool;
}

template <class GeomT, class CostsT, class PlanT, class DoesNotCloseT, class OpsT>
inline int run_plan_cli(int argc, char** argv, const OpsT& ops) {
    const PlanCliArgs args = parse_plan_cli_args(argc, argv);
    if (!args.ok) {
        std::fputs(args.error_msg.c_str(), stderr);
        return 2;
    }
    if (args.show_help) {
        std::fputs(usage_text(), stdout);
        return 0;
    }
    CostsT costs{};
    costs.dense_bytes = args.dense_bytes;
    costs.embd_bytes = args.embd_bytes;
    costs.workspace_bytes = args.workspace_bytes;
    costs.state_bytes = args.state_given ? args.state_bytes : ops.default_state_bytes(GeomT{});
    const uint64_t pool = compute_effective_pool(args.free_vram, costs.dense_bytes, costs.embd_bytes,
                                                 ops.default_vram_pool_bytes());
    try {
        const PlanT p = ops.make_plan(args.ctx, GeomT{}, costs, pool);
        std::printf("%s", ops.to_string(p).c_str());
        return 0;
    } catch (const DoesNotCloseT& e) {
        std::fprintf(stderr, "architec-plan: %s\n", e.what());
        return 1;
    }
}

} // namespace archi_own::plan_cli_b70
