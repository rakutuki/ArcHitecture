// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_h_dispatch_test.cpp - ArcHitecture-H: run-time ISA dispatch contract.
//   1. copy_to_pinned_b70: byte-exact on every boundary size / alignment, normal and ARCHI_FORCE_AVX2=1
//   2. vision_dispatch: tier selection, forced AVX2, numeric agreement of every available tier (linear F32/F16/Q8_0, MHSA)
//   3. b70_startup_policy: B70 / B65 / ARCHI_FORCE_GENERIC_GPU
//   4. expert_layout_b70: STRATA_FORCE_AVX2 / ARCHI_FORCE_AVX2 / ARCHI_NO_AVXVNNI make avx512_ok() / avxvnni_ok() false
// Must finish with exit code 0 on CPUs with and without AVX-512.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

#include "archi/platform/memory.hpp"
#include "memory/prefill_stager_b70.hpp"
#include "runtime/b70_startup_policy.hpp"
#include "vision/vision_dispatch.hpp"
#include "vision/vision_kernels_zen5.hpp"
#include "vision/vision_synth_mmproj_b70.hpp"
#include "weights/expert_layout_b70.hpp"

namespace {

int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...)                                          \
    do {                                                          \
        if (cond) {                                               \
            ++g_pass;                                             \
        } else {                                                  \
            ++g_fail;                                             \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);      \
            std::printf(__VA_ARGS__);                             \
            std::printf("\n");                                    \
        }                                                         \
    } while (0)

void set_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1); else unsetenv(k);
#endif
}
void clear_env(const char* k) { set_env(k, nullptr); }

void* aligned_alloc64(size_t n) {
#if defined(_WIN32)
    return _aligned_malloc(n, 64);
#else
    return std::aligned_alloc(64, (n + 63) / 64 * 64);
#endif
}
void aligned_free64(void* p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

// ---- 1. copy_to_pinned_b70 ---------------------------------------------------------------------------------
void copy_matrix(const char* label) {
    namespace psb = archi_own::prefill_stager_b70;
    const size_t sizes[] = {0, 1, 31, 32, 63, 64, 4095, 4096, 4097, 8192, 65536};
    const size_t offsets[] = {0, 32, 1, 8};   // 64B-aligned, 32B-aligned (not 64), misaligned
    constexpr size_t kGuard = 128;
    const size_t cap = 65536 + 512;
    std::vector<uint8_t> src(cap + 64);
    uint32_t x = 12345u;
    for (auto& b : src) { x = x * 1664525u + 1013904223u; b = (uint8_t)(x >> 24); }
    uint8_t* raw = (uint8_t*)aligned_alloc64(cap + 4 * kGuard);
    bool all_ok = true;
    for (bool nt : {true, false})
        for (size_t off : offsets)
            for (size_t n : sizes) {
                std::memset(raw, 0xA5, cap + 4 * kGuard);
                uint8_t* dst = raw + 64 + off;   // raw is 64B-aligned; 64 keeps a guard in front
                const uint8_t* s = src.data() + (off == 1 ? 3 : 0);
                psb::copy_to_pinned_b70(dst, s, n, nt);
                bool ok = n == 0 || std::memcmp(dst, s, n) == 0;
                for (size_t i = 0; i < 64; ++i) ok = ok && raw[i] == 0xA5;                       // before
                for (size_t i = 0; i < 64; ++i) ok = ok && dst[n + i] == 0xA5;                     // after
                if (!ok) { all_ok = false; std::printf("  [%s] copy mismatch n=%zu off=%zu nt=%d\n", label, n, off, (int)nt); }
            }
    aligned_free64(raw);
    CHECK(all_ok, "copy_to_pinned_b70 matrix (%s)", label);
}

void test_copy() {
    namespace psb = archi_own::prefill_stager_b70;
    (void)archi::platform::total_physical_memory();   // keep memory.cpp (and the AVX-512 NT registration) linked
    clear_env("ARCHI_FORCE_AVX2");
    clear_env("STRATA_FORCE_AVX2");
    const bool hw = psb::isa_detail::cpu_avx512f_raw();
    std::printf("copy: cpu avx512f=%d registered=%d have_avx512_runtime=%d compile-time kHaveAvx512=%d\n", (int)hw,
                (int)(psb::avx512_nt_fn_slot().load() != nullptr), (int)psb::have_avx512_runtime(), (int)psb::kHaveAvx512);
#if !defined(__AVX512F__)
    CHECK(psb::avx512_nt_fn_slot().load() != nullptr, "AVX-512 NT copy registered by the platform library");
#endif
    CHECK(psb::have_avx512_runtime() == (hw && (psb::kHaveAvx512 || psb::avx512_nt_fn_slot().load() != nullptr)),
          "have_avx512_runtime follows CPUID/XCR0");
    copy_matrix("default");
    set_env("ARCHI_FORCE_AVX2", "1");
    CHECK(!psb::runtime_avx512f_ok() && !psb::have_avx512_runtime(), "ARCHI_FORCE_AVX2=1 disables the AVX-512 copy");
    copy_matrix("ARCHI_FORCE_AVX2=1");
    clear_env("ARCHI_FORCE_AVX2");
    set_env("STRATA_FORCE_AVX2", "1");
    CHECK(!psb::runtime_avx512f_ok(), "STRATA_FORCE_AVX2=1 disables the AVX-512 copy");
    copy_matrix("STRATA_FORCE_AVX2=1");
    // v1.2.0 precedence: canonical ARCHI_FORCE_AVX2=0 overrides legacy STRATA_FORCE_AVX2=1 (no force -> hardware answer)
    set_env("STRATA_FORCE_AVX2", "1");
    set_env("ARCHI_FORCE_AVX2", "0");
    CHECK(psb::have_avx512_runtime() == (hw && (psb::kHaveAvx512 || psb::avx512_nt_fn_slot().load() != nullptr)),
          "ARCHI_FORCE_AVX2=0 overrides STRATA_FORCE_AVX2=1");
    set_env("ARCHI_FORCE_AVX2", "1");
    set_env("STRATA_FORCE_AVX2", "0");
    CHECK(!psb::runtime_avx512f_ok(), "ARCHI_FORCE_AVX2=1 overrides STRATA_FORCE_AVX2=0");
    clear_env("ARCHI_FORCE_AVX2");
    clear_env("STRATA_FORCE_AVX2");
    CHECK(psb::have_avx512_runtime() == (hw && (psb::kHaveAvx512 || psb::avx512_nt_fn_slot().load() != nullptr)),
          "AVX-512 copy back after the force is cleared");
}

// ---- 2. vision dispatch ----------------------------------------------------------------------------------------
using archi::vision::VisionIsa;

struct Diff { double max_abs = 0; long nonfinite = 0; };
Diff compare(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++d.nonfinite; continue; }
        d.max_abs = std::fmax(d.max_abs, std::fabs((double)a[i] - (double)b[i]));
    }
    return d;
}

void test_vision() {
    using namespace archi::vision;
    clear_env("ARCHI_FORCE_AVX2"); clear_env("STRATA_FORCE_AVX2"); clear_env("STRATA_NO_AVXVNNI"); clear_env("ARCHI_NO_AVXVNNI");
    vision_isa_reset_for_test();
    const VisionIsa best = active_vision_isa();
    const bool a2 = vision_isa_available(VisionIsa::Avx2), av = vision_isa_available(VisionIsa::AvxVnni),
               a5 = vision_isa_available(VisionIsa::Avx512);
    std::printf("vision: available avx2=%d avxvnni=%d avx512=%d active=%s\n", (int)a2, (int)av, (int)a5, active_vision_isa_name());
    CHECK(a2, "avx2 tier is runnable on this CPU");
    CHECK(best == (a5 ? VisionIsa::Avx512 : av ? VisionIsa::AvxVnni : VisionIsa::Avx2), "active tier is the best available");
    CHECK(std::strcmp(active_vision_isa_name(), vision_isa_name(best)) == 0, "name matches");

    set_env("ARCHI_FORCE_AVX2", "1"); vision_isa_reset_for_test();
    CHECK(active_vision_isa() == VisionIsa::Avx2 && std::strcmp(active_vision_isa_name(), "avx2") == 0, "ARCHI_FORCE_AVX2=1 -> avx2");
    clear_env("ARCHI_FORCE_AVX2");
    set_env("STRATA_FORCE_AVX2", "1"); vision_isa_reset_for_test();
    CHECK(active_vision_isa() == VisionIsa::Avx2, "STRATA_FORCE_AVX2=1 -> avx2");
    clear_env("STRATA_FORCE_AVX2");
    set_env("STRATA_NO_AVXVNNI", "1"); vision_isa_reset_for_test();
    CHECK(active_vision_isa() == (a5 ? VisionIsa::Avx512 : VisionIsa::Avx2), "STRATA_NO_AVXVNNI=1 removes only the avxvnni tier");
    clear_env("STRATA_NO_AVXVNNI");
    set_env("ARCHI_NO_AVXVNNI", "1"); vision_isa_reset_for_test();
    CHECK(active_vision_isa() == (a5 ? VisionIsa::Avx512 : VisionIsa::Avx2), "ARCHI_NO_AVXVNNI=1 removes only the avxvnni tier");
    clear_env("ARCHI_NO_AVXVNNI");
    // v1.2.0 precedence: ARCHI_* wins over STRATA_* in both directions
    set_env("STRATA_FORCE_AVX2", "1"); set_env("ARCHI_FORCE_AVX2", "0"); vision_isa_reset_for_test();
    CHECK(active_vision_isa() == best, "ARCHI_FORCE_AVX2=0 overrides STRATA_FORCE_AVX2=1");
    set_env("ARCHI_FORCE_AVX2", "1"); set_env("STRATA_FORCE_AVX2", "0"); vision_isa_reset_for_test();
    CHECK(active_vision_isa() == VisionIsa::Avx2, "ARCHI_FORCE_AVX2=1 overrides STRATA_FORCE_AVX2=0");
    clear_env("ARCHI_FORCE_AVX2"); clear_env("STRATA_FORCE_AVX2");
    set_env("STRATA_NO_AVXVNNI", "1"); set_env("ARCHI_NO_AVXVNNI", "0"); vision_isa_reset_for_test();
    CHECK(active_vision_isa() == best, "ARCHI_NO_AVXVNNI=0 overrides STRATA_NO_AVXVNNI=1");
    set_env("ARCHI_NO_AVXVNNI", "1"); set_env("STRATA_NO_AVXVNNI", "0"); vision_isa_reset_for_test();
    CHECK(active_vision_isa() == (a5 ? VisionIsa::Avx512 : VisionIsa::Avx2), "ARCHI_NO_AVXVNNI=1 overrides STRATA_NO_AVXVNNI=0");
    clear_env("ARCHI_NO_AVXVNNI"); clear_env("STRATA_NO_AVXVNNI");
    vision_isa_reset_for_test();
    CHECK(active_vision_isa() == best, "tier restored");

    const VisionIsa tiers[] = {VisionIsa::Avx2, VisionIsa::AvxVnni, VisionIsa::Avx512};
    // unavailable tiers refuse instead of executing
    {
        ThreadPool pool(1);
        std::vector<float> w(64, 1.0f), x(64, 1.0f), y(1);
        for (VisionIsa t : tiers)
            if (!vision_isa_available(t))
                CHECK(!linear_forward_isa(t, pool, w.data(), 0, 64, 1, x.data(), 1, nullptr, y.data()), "unavailable tier %s refuses", vision_isa_name(t));
    }
    // linear: every available tier agrees with the avx2 tier
    synth::Lcg r(77);
    for (uint32_t type : {0u, 1u, 8u})
        for (int in_dim : (type == 8 ? std::vector<int>{32, 96, 256} : std::vector<int>{1, 7, 16, 70, 257}))
            for (int n_tok : {1, 5, 8, 13, 67}) {
                const int out_dim = 37;
                std::vector<float> w((size_t)in_dim * out_dim), x((size_t)n_tok * in_dim), bias(out_dim);
                for (auto& v : w) v = r.uniform();
                for (auto& v : x) v = r.uniform() * 2;
                for (auto& v : bias) v = r.uniform();
                const auto enc = synth::encode_tensor(w, type);
                ThreadPool pool(3);
                std::vector<float> ref((size_t)n_tok * out_dim);
                CHECK(linear_forward_avx2(pool, enc.data(), (int)type, in_dim, out_dim, x.data(), n_tok, bias.data(), ref.data()), "avx2 call");
                for (VisionIsa t : tiers) {
                    if (t == VisionIsa::Avx2 || !vision_isa_available(t)) continue;
                    std::vector<float> y((size_t)n_tok * out_dim);
                    const bool ok = linear_forward_isa(t, pool, enc.data(), (int)type, in_dim, out_dim, x.data(), n_tok, bias.data(), y.data());
                    const Diff d = compare(ref, y);
                    CHECK(ok && d.max_abs <= 1e-4 && d.nonfinite == 0, "linear %s vs avx2 type=%u in=%d tok=%d max_abs=%g nonfinite=%ld",
                          vision_isa_name(t), type, in_dim, n_tok, d.max_abs, d.nonfinite);
                }
                // the dispatched entry point equals the active tier's result
                std::vector<float> yd((size_t)n_tok * out_dim), ya((size_t)n_tok * out_dim);
                CHECK(linear_forward(pool, enc.data(), (int)type, in_dim, out_dim, x.data(), n_tok, bias.data(), yd.data()), "dispatch call");
                CHECK(linear_forward_isa(active_vision_isa(), pool, enc.data(), (int)type, in_dim, out_dim, x.data(), n_tok, bias.data(), ya.data()) &&
                          std::memcmp(yd.data(), ya.data(), yd.size() * sizeof(float)) == 0, "dispatch == active tier");
            }
    // unsupported geometry is refused by every tier
    {
        ThreadPool pool(2);
        std::vector<float> w(64, 1.0f), x(64, 1.0f), y(1);
        CHECK(!linear_forward(pool, w.data(), 12, 64, 1, x.data(), 1, nullptr, y.data()), "unsupported type");
        CHECK(!linear_forward(pool, w.data(), 8, 33, 1, x.data(), 1, nullptr, y.data()), "q8 geometry");
    }
    // MHSA
    for (int n_head : {1, 3})
        for (int d_head : {16, 64, 72})
            for (int n_pos : {1, 5, 64, 70, 131})
                for (bool use_rope : {false, true}) {
                    const int64_t n_embd = (int64_t)n_head * d_head;
                    std::vector<float> qkv((size_t)n_pos * 3 * (size_t)n_embd);
                    for (auto& v : qkv) v = r.uniform();
                    std::vector<int32_t> py((size_t)n_pos), px((size_t)n_pos);
                    for (int i = 0; i < n_pos; ++i) { py[(size_t)i] = i / 8; px[(size_t)i] = i % 8; }
                    VisionRopeCache rc;
                    if (use_rope) CHECK(build_vision_rope_cache(py.data(), px.data(), n_pos, d_head, rc), "rope cache");
                    ThreadPool pool(3);
                    std::vector<float> ref((size_t)n_pos * (size_t)n_embd), scratch;
                    CHECK(mhsa_full_forward_avx2(pool, qkv.data(), n_pos, n_head, d_head, use_rope ? &rc : nullptr, ref.data(), scratch), "mhsa avx2");
                    for (VisionIsa t : tiers) {
                        if (t == VisionIsa::Avx2 || !vision_isa_available(t)) continue;
                        std::vector<float> o((size_t)n_pos * (size_t)n_embd), sc2;
                        const bool ok = mhsa_full_forward_isa(t, pool, qkv.data(), n_pos, n_head, d_head, use_rope ? &rc : nullptr, o.data(), sc2);
                        const Diff d = compare(ref, o);
                        CHECK(ok && d.max_abs <= 1e-4 && d.nonfinite == 0, "mhsa %s vs avx2 head=%d d=%d pos=%d rope=%d max_abs=%g nonfinite=%ld",
                              vision_isa_name(t), n_head, d_head, n_pos, (int)use_rope, d.max_abs, d.nonfinite);
                    }
                }
    {
        ThreadPool pool(1);
        std::vector<float> qkv(3 * 16), o(16), sc;
        CHECK(!mhsa_full_forward(pool, qkv.data(), 1, 1, 256, nullptr, o.data(), sc), "d_head > 128 refused");
    }
}

// ---- 3. startup policy -------------------------------------------------------------------------------------------
void test_policy() {
    namespace bs = archi_own::b70_startup;
    clear_env("ARCHI_FORCE_GENERIC_GPU");
    clear_env("STRATA_OWN_STARTUP_POLICY");
    const std::string b70 = "Intel(R) Arc(TM) Pro B70 Graphics", b65 = "Intel(R) Arc(TM) Pro B65 Graphics";
    CHECK(bs::is_arc_pro_b70(b70), "B70 name");
    CHECK(bs::is_arc_pro_b65(b65), "B65 name");
    CHECK(!bs::is_arc_pro_b70(b65), "B65 is not B70");
    CHECK(!bs::is_arc_pro_b65(b70), "B70 is not B65");
    CHECK(!bs::is_arc_pro_b65("NVIDIA B65") && !bs::is_arc_pro_b65("Intel(R) UHD Graphics"), "B65 needs intel + b65");
    CHECK(std::strcmp(bs::gpu_profile_name(b70), "b70-fast") == 0, "profile b70-fast");
    CHECK(std::strcmp(bs::gpu_profile_name(b65), "b65-compat") == 0, "profile b65-compat");
    CHECK(std::strcmp(bs::gpu_profile_name("Intel(R) Arc(TM) A770"), "generic-probe") == 0, "profile generic-probe");
    // B70 gets its fixed answers
    CHECK(bs::hc_q8_policy(b70, false, false).has_value() && bs::fetch_blobs_wg_policy(b70, false).has_value() &&
              bs::graph_branch_policy(b70, false).has_value() && bs::event_mark_policy(b70, false).has_value() &&
              bs::ple_probe_policy(b70, false).has_value() && bs::skip_pcie_probe_policy(b70, false, false).has_value() &&
              bs::mmq_int8_rows_below_policy(b70, bs::kGgmlIq3S, bs::kGgmlIq4Nl, 2560, 640, false).has_value() &&
              bs::skip_probe_kernel_policy(b70, true, true, 20, 1ull << 30, false) && bs::skip_xmx_probe_policy(b70, true, false),
          "B70 keeps the 9 start-up policies");
    auto all_fallback = [&](const std::string& dev, const char* what) {
        const bool ok = !bs::hc_q8_policy(dev, false, false).has_value() && !bs::fetch_blobs_wg_policy(dev, false).has_value() &&
                        !bs::graph_branch_policy(dev, false).has_value() && !bs::event_mark_policy(dev, false).has_value() &&
                        !bs::ple_probe_policy(dev, false).has_value() && !bs::skip_pcie_probe_policy(dev, false, false).has_value() &&
                        !bs::mmq_int8_rows_below_policy(dev, bs::kGgmlIq3S, bs::kGgmlIq4Nl, 2560, 640, false).has_value() &&
                        !bs::skip_probe_kernel_policy(dev, true, true, 20, 1ull << 30, false) && !bs::skip_xmx_probe_policy(dev, true, false);
        CHECK(ok, "all 9 start-up policies fall back for %s", what);
    };
    all_fallback(b65, "B65");
    set_env("ARCHI_FORCE_GENERIC_GPU", "1");
    CHECK(bs::force_generic_gpu() && !bs::is_arc_pro_b70(b70), "ARCHI_FORCE_GENERIC_GPU=1: B70 is treated as generic");
    CHECK(std::strcmp(bs::gpu_profile_name(b70), "generic-probe-forced") == 0, "forced profile name");
    all_fallback(b70, "B70 with ARCHI_FORCE_GENERIC_GPU=1");
    all_fallback(b65, "B65 with ARCHI_FORCE_GENERIC_GPU=1");
    clear_env("ARCHI_FORCE_GENERIC_GPU");
    CHECK(bs::is_arc_pro_b70(b70), "B70 again after clearing");
}

// ---- 4. expert_layout (cached statics: probed in a child process) -------------------------------------------------
int child_main(const char* what) {
    namespace el = archi_own::expert_layout_b70;
    const std::string w = what;
    if (w == "avx512") return el::avx512_ok() ? 1 : 0;           // exit 0 = false
    if (w == "avxvnni") return el::avxvnni_ok(true) ? 1 : 0;
    return 2;
}

int run_child(const std::string& exe, const char* what) {
    const std::string cmd = "\"\"" + exe + "\" --child " + what + "\"";
    return std::system(cmd.c_str());
}

void test_expert_layout(const std::string& exe) {
    namespace el = archi_own::expert_layout_b70;
    std::printf("expert_layout: avx512_ok=%d avx2_ok=%d (this process)\n", (int)el::avx512_ok(), (int)el::avx2_ok());
    for (const char* var : {"STRATA_FORCE_AVX2", "ARCHI_FORCE_AVX2"}) {
        set_env(var, "1");
        CHECK(run_child(exe, "avx512") == 0, "%s=1 -> avx512_ok() == false", var);
        clear_env(var);
    }
    for (const char* var : {"STRATA_NO_AVXVNNI", "ARCHI_NO_AVXVNNI"}) {
        set_env(var, "1");
        CHECK(run_child(exe, "avxvnni") == 0, "%s=1 -> avxvnni_ok() == false", var);
        clear_env(var);
    }
}

// Phase 30 Track B: the start-up timing lines carry the "architec:" prefix (the old "strata:" is only parsed, never written).
void test_startup_log_prefix() {
    using namespace archi_own::b70_startup;
    StartupChrono sc;
    sc.mark("a");
    const std::string l1 = sc.format_line();
    CHECK(l1.rfind("architec: startup_timing_ms:", 0) == 0, "StartupChrono line: %s", l1.c_str());
    CHECK(l1.find("strata") == std::string::npos, "old prefix in: %s", l1.c_str());
    CHECK(l1.find(" a=") != std::string::npos && l1.find(" total=") != std::string::npos && l1.back() == '\n', "line shape: %s", l1.c_str());
    StartupSubChrono sub;
    sub.mark("x");
    const std::string l2 = sub.format_line(kGpuInitDetailPrefix);
    if (!l2.empty()) {   // empty only when STRATA_STARTUP_SUBCHRONO=0
        CHECK(l2.rfind("architec: gpu_init_detail_ms:", 0) == 0, "StartupSubChrono line: %s", l2.c_str());
        CHECK(l2.find("strata") == std::string::npos, "old prefix in: %s", l2.c_str());
    }
    CHECK(std::strcmp(kStartupTimingPrefix, "architec: startup_timing_ms:") == 0, "kStartupTimingPrefix");
    CHECK(std::strcmp(kGpuInitDetailPrefix, "architec: gpu_init_detail_ms:") == 0, "kGpuInitDetailPrefix");
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--child") == 0) return child_main(argv[2]);
    test_copy();
    test_vision();
    test_policy();
    test_expert_layout(argv[0]);
    test_startup_log_prefix();
    std::printf("archi_h_dispatch_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
