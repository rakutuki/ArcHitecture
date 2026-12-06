// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/plan/plan.hpp"
#include "runtime/plan_cli_b70.hpp"

int main(int argc, char** argv) {
    struct Ops {
        uint64_t default_state_bytes(const archi::plan::Geometry& g) const { return archi::plan::state_bytes(g); }
        uint64_t default_vram_pool_bytes() const { return archi::plan::vram_pool_bytes(); }
        archi::plan::Plan make_plan(uint64_t ctx, const archi::plan::Geometry& g, const archi::plan::Costs& c, uint64_t pool) const { return archi::plan::make_plan(ctx, g, c, pool); }
        std::string to_string(const archi::plan::Plan& p) const { return archi::plan::to_string(p); }
    };
    return archi_own::plan_cli_b70::run_plan_cli<archi::plan::Geometry, archi::plan::Costs, archi::plan::Plan, archi::plan::DoesNotClose>(argc, argv, Ops{});
}
