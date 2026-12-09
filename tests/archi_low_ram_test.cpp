// Origin: own (ArcHitecture)
// Phase 31b low-RAM auto-profile unit test (pure MIT, no GPU/SYCL).
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "memory/low_ram_profile_b70.hpp"

using namespace archi_own;

static int g_fail = 0, g_n = 0;
#define CHECK(c) do { ++g_n; if (!(c)) { ++g_fail; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

static std::map<std::string, std::string> g_env;
static const char* fake_env(const char* k) { auto it = g_env.find(k); return it == g_env.end() ? nullptr : it->second.c_str(); }

static constexpr uint64_t GiB = 1ULL << 30;
static MemProbe probe(uint64_t ram_gib, uint64_t commit_gib) { return MemProbe{ram_gib * GiB, commit_gib * GiB}; }
static bool approx(double a, double b) { return a - b < 1e-9 && b - a < 1e-9; }

int main() {
    // auto-detect
    g_env.clear();
    auto p = resolve_low_ram_profile(probe(32, 64), fake_env);
    CHECK(p.low_ram && approx(p.pin_budget_gib, 0.0) && approx(p.os_headroom_gib, 6.5) && p.trim_mode == 1);
    p = resolve_low_ram_profile(probe(64, 96), fake_env);
    CHECK(!p.low_ram && approx(p.pin_budget_gib, 12.0) && approx(p.os_headroom_gib, 12.0) && p.trim_mode == -1);
    CHECK(!p.commit_warning);
    // boundary
    p = resolve_low_ram_profile(MemProbe{40 * GiB, 96 * GiB}, fake_env);
    CHECK(p.low_ram);
    p = resolve_low_ram_profile(MemProbe{40 * GiB + 1, 96 * GiB}, fake_env);
    CHECK(!p.low_ram);
    // unknown probe stays standard
    p = resolve_low_ram_profile(MemProbe{}, fake_env);
    CHECK(!p.low_ram);
    // forced
    g_env["ARCHI_LOW_RAM_PROFILE"] = "1";
    p = resolve_low_ram_profile(probe(64, 96), fake_env);
    CHECK(p.low_ram && approx(p.pin_budget_gib, 0.0));
    g_env["ARCHI_LOW_RAM_PROFILE"] = "0";
    p = resolve_low_ram_profile(probe(32, 64), fake_env);
    CHECK(!p.low_ram && approx(p.pin_budget_gib, 12.0) && approx(p.os_headroom_gib, 12.0) && p.trim_mode == -1);
    // explicit precedence (including explicit pin=1.0 override on low-RAM)
    g_env.clear();
    g_env["STRATA_ARENA_PIN_BUDGET_GIB"] = "1.0";
    p = resolve_low_ram_profile(probe(32, 64), fake_env);
    CHECK(p.low_ram && approx(p.pin_budget_gib, 1.0));
    g_env["STRATA_ARENA_PIN_BUDGET_GIB"] = "0.5";
    g_env["STRATA_ARENA_OS_HEADROOM_GIB"] = "9";
    g_env["STRATA_ARENA_TRIM_WS"] = "0";
    p = resolve_low_ram_profile(probe(32, 64), fake_env);
    CHECK(p.low_ram && approx(p.pin_budget_gib, 0.5) && approx(p.os_headroom_gib, 9.0) && p.trim_mode == 0);
    g_env["STRATA_ARENA_TRIM_WS"] = "1";
    p = resolve_low_ram_profile(probe(64, 96), fake_env);
    CHECK(!p.low_ram && approx(p.pin_budget_gib, 0.5) && p.trim_mode == 1);
    // parsing: negative clamps to 0, junk ignored
    g_env.clear();
    g_env["STRATA_ARENA_PIN_BUDGET_GIB"] = "-3";
    g_env["STRATA_ARENA_OS_HEADROOM_GIB"] = "abc";
    p = resolve_low_ram_profile(probe(32, 64), fake_env);
    CHECK(approx(p.pin_budget_gib, 0.0) && approx(p.os_headroom_gib, 6.5));
    // v1.2.0: canonical ARCHI_ARENA_* alone
    g_env.clear();
    g_env["ARCHI_ARENA_PIN_BUDGET_GIB"] = "1.0";
    g_env["ARCHI_ARENA_OS_HEADROOM_GIB"] = "7";
    g_env["ARCHI_ARENA_TRIM_WS"] = "0";
    p = resolve_low_ram_profile(probe(32, 64), fake_env);
    CHECK(p.low_ram && approx(p.pin_budget_gib, 1.0) && approx(p.os_headroom_gib, 7.0) && p.trim_mode == 0);
    // legacy STRATA_ARENA_* fallback when the canonical name is unset
    g_env.clear();
    g_env["STRATA_ARENA_PIN_BUDGET_GIB"] = "0.75";
    g_env["STRATA_ARENA_OS_HEADROOM_GIB"] = "8";
    g_env["STRATA_ARENA_TRIM_WS"] = "1";
    p = resolve_low_ram_profile(probe(64, 96), fake_env);
    CHECK(!p.low_ram && approx(p.pin_budget_gib, 0.75) && approx(p.os_headroom_gib, 8.0) && p.trim_mode == 1);
    // legacy STRATA_LOW_RAM_PROFILE fallback
    g_env.clear();
    g_env["STRATA_LOW_RAM_PROFILE"] = "1";
    p = resolve_low_ram_profile(probe(64, 96), fake_env);
    CHECK(p.low_ram);
    // precedence: ARCHI_* wins over STRATA_* (even when explicit 0 / "")
    g_env.clear();
    g_env["ARCHI_ARENA_PIN_BUDGET_GIB"] = "0.5";
    g_env["STRATA_ARENA_PIN_BUDGET_GIB"] = "1.0";
    g_env["ARCHI_ARENA_OS_HEADROOM_GIB"] = "9";
    g_env["STRATA_ARENA_OS_HEADROOM_GIB"] = "7";
    g_env["ARCHI_ARENA_TRIM_WS"] = "0";
    g_env["STRATA_ARENA_TRIM_WS"] = "1";
    p = resolve_low_ram_profile(probe(32, 64), fake_env);
    CHECK(approx(p.pin_budget_gib, 0.5) && approx(p.os_headroom_gib, 9.0) && p.trim_mode == 0);
    g_env.clear();
    g_env["ARCHI_LOW_RAM_PROFILE"] = "0";
    g_env["STRATA_LOW_RAM_PROFILE"] = "1";
    p = resolve_low_ram_profile(probe(64, 96), fake_env);
    CHECK(!p.low_ram);
    // commit limit warning
    g_env.clear();
    p = resolve_low_ram_profile(probe(32, 40), fake_env);
    CHECK(p.commit_warning && !format_commit_limit_warning(p).empty());
    p = resolve_low_ram_profile(probe(32, 56), fake_env);
    CHECK(!p.commit_warning && format_commit_limit_warning(p).empty());
    p = resolve_low_ram_profile(probe(64, 60), fake_env);
    CHECK(!p.commit_warning);
    p = resolve_low_ram_profile(probe(64, 50), fake_env);
    CHECK(p.commit_warning);
    // message prefixes
    p = resolve_low_ram_profile(probe(32, 40), fake_env);
    const std::string d = format_low_ram_diagnostic(p), w = format_commit_limit_warning(p);
    CHECK(d.rfind("architec:", 0) == 0 && w.rfind("architec:", 0) == 0);
    CHECK(d.find("strata:") == std::string::npos && w.find("strata:") == std::string::npos);
    CHECK(d.find("low-ram-32g") != std::string::npos && d.find("total_phys_gib=32.00") != std::string::npos &&
          d.find("commit_limit_gib=40.00") != std::string::npos && d.find("pin_budget_gib=0.00") != std::string::npos &&
          d.find("os_headroom_gib=6.50") != std::string::npos && d.find("trim_ws=true") != std::string::npos);
    p = resolve_low_ram_profile(probe(64, 96), fake_env);
    CHECK(format_low_ram_diagnostic(p).find("profile=standard") != std::string::npos);

    std::printf("archi_low_ram_test: %d/%d passed\n", g_n - g_fail, g_n);
    return g_fail == 0 ? 0 : 1;
}
