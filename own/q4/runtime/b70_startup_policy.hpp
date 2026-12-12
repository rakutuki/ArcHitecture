// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/b70_startup_policy.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/b70_startup_policy.hpp - ArcHitecture M7-1 (B2): deterministic start-up decisions for the one machine this
// engine ships for (Intel Arc Pro B70, the qwen4exp IQ3_S pack).  Header only, C++20, no GPU, no environment reads
// except enabled().
//
// The engine used to time four things at every start (the hyper-connection Q8_0 read, the PCIe fetch work-groups, the
// graph side branches, the int8-vs-FP16 prompt-product crossover).  On this device each timing has come out the same in
// every logged start (AD-419 runs: Q8_0 with the q8_1 in the read; 18 work-groups; side branches not used; int8 below
// 362 rows an expert), so the policy returns those answers and the timing is skipped.  Each function returns nullopt
// - "run the timing as before" - when:
//   * ARCHI_OWN_STARTUP_POLICY=0 (the whole policy is off), or
//   * the device is not an Arc Pro B70 (or ARCHI_FORCE_GENERIC_GPU=1), or
//   * the operator fixed the thing by its own environment variable (the variable always wins), or
//   * the shape / type is not the one the answer was measured on.
#pragma once

#include <cctype>
#include "../../runtime/env_b70.hpp"
#include "q4_selective_spirv_q4.hpp"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace archi_own::b70_startup {

/// ARCHI_OWN_STARTUP_POLICY unset or anything but "0": on.
inline bool enabled() {
    const char* v = archi::env::get("ARCHI_OWN_STARTUP_POLICY");
    return !(v != nullptr && v[0] == '0');
}

namespace detail {
inline bool contains_ci(std::string_view hay, std::string_view needle) {
    if (needle.empty() || hay.size() < needle.size()) return false;
    for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        size_t j = 0;
        while (j < needle.size() &&
               std::tolower((unsigned char) hay[i + j]) == std::tolower((unsigned char) needle[j]))
            ++j;
        if (j == needle.size()) return true;
    }
    return false;
}
}  // namespace detail

/// "Intel(R) Arc(TM) Pro B70 Graphics": the name holds "intel" and "b70" (case-insensitive).
/// ARCHI_FORCE_GENERIC_GPU=1: treat every GPU (a B70 too) as an unknown device, so the dynamic-probe path of an Arc Pro
/// B65 (or any other card) can be exercised on a B70.
inline bool force_generic_gpu() {
    const char* v = archi::env::get("ARCHI_FORCE_GENERIC_GPU");
    return v != nullptr && v[0] == '1';
}

/// "Intel(R) Arc(TM) Pro B65 Graphics": the name holds "intel" and "b65" (case-insensitive).  Not given the B70's fixed
/// start-up answers: it takes the dynamic probes plus the CU-count auto-scaling already in the engine.
inline bool is_arc_pro_b65(std::string_view device_name) {
    return detail::contains_ci(device_name, "intel") && detail::contains_ci(device_name, "b65");
}

inline bool is_arc_pro_b70(std::string_view device_name) {
    if (force_generic_gpu()) return false;
    return detail::contains_ci(device_name, "intel") && detail::contains_ci(device_name, "b70");
}

inline bool is_arc_xe2_lnl_igpu(std::string_view device_name) {
    if (force_generic_gpu() || !archi_own::q4_selective_spirv::selective_spirv_enabled()) return false;
    return detail::contains_ci(device_name, "intel") && detail::contains_ci(device_name, "arc") &&
           (detail::contains_ci(device_name, "140v") || detail::contains_ci(device_name, "130v"));
}

/// "b70-fast" | "b65-compat" | "igpu-uma" | "generic-probe" | "generic-probe-forced" (diagnostic log only).
inline const char* gpu_profile_name(std::string_view device_name, bool is_integrated_uma) {
    if (force_generic_gpu()) return "generic-probe-forced";
    if (is_arc_pro_b70(device_name)) return "b70-fast";
    if (is_arc_pro_b65(device_name)) return "b65-compat";
    if (is_integrated_uma) return "igpu-uma";
    return "generic-probe";
}

inline const char* gpu_profile_name(std::string_view device_name) {
    return gpu_profile_name(device_name, false);
}

/// ggml type ids of the shapes the 362 was measured on (gguf_reader.hpp).
inline constexpr int kGgmlIq3Xxs = 18;
inline constexpr int kGgmlIq4Nl = 20;
inline constexpr int kGgmlIq3S = 21;
inline constexpr int kGgmlIq2S = 22;
inline constexpr int kGgmlIq4Xs = 23;
inline constexpr int kGgmlQ2_0 = 42;

/// What the hyper-connection read timing decides.
struct HcQ8Decision {
    bool use_q8 = true;      ///< the Q8_0 copies, not the BF16 read
    bool fuse_q8_1 = true;   ///< the Q8_0 up writes mixed's q8_1 itself ("Q8_0 (q8_1 in the read)")
};

/// ARCHI_HC_Q8_FUSE and the choice ARCHI_HC_Q8 fixes are the operator's: either set -> nullopt.
inline std::optional<HcQ8Decision> hc_q8_policy(std::string_view device_name, bool env_hc_q8_set,
                                                bool env_hc_q8_fuse_set) {
    if (!enabled() || env_hc_q8_set || env_hc_q8_fuse_set) return std::nullopt;
    if (is_arc_pro_b70(device_name)) return HcQ8Decision{true, true};
    if (is_arc_xe2_lnl_igpu(device_name)) return HcQ8Decision{true, false};
    return std::nullopt;
}

/// The PCIe share's fetch work-groups (fetch_blobs_tune), 0 -> the timing runs.  ARCHI_FETCH_GROUPS set -> nullopt.
inline std::optional<int> fetch_blobs_wg_policy(std::string_view device_name, bool env_fetch_groups_set) {
    if (!enabled() || !is_arc_pro_b70(device_name) || env_fetch_groups_set) return std::nullopt;
    return 18;
}

/// Whether the mixer's side branches pay (graph_branch_pays): not on the B70 (223.5 us in a row, 243.8 branched).
/// ARCHI_DF_BRANCH / ARCHI_FETCH_BRANCH set -> nullopt.
inline std::optional<bool> graph_branch_policy(std::string_view device_name, bool env_df_branch_set) {
    if (!enabled() || env_df_branch_set) return std::nullopt;
    if (is_arc_pro_b70(device_name) || is_arc_xe2_lnl_igpu(device_name)) return false;
    return std::nullopt;
}

/// The rows an expert from which FP16 beats the int8 products (int8_rows_below): 362 for the qwen4exp shape (n_embd 2560,
/// n_ff 640) with one of the (gate/up, down) type pairs measured on the B70 - a table, not a product of the type lists:
///   (IQ3_XXS 18, IQ4_NL 20)  the production iq3_s_abl pack's layer 0
///   (IQ3_XXS 18, IQ3_XXS 18), (IQ3_XXS 18, Q2_0 42)
///   (IQ3_S 21, IQ4_NL 20), (IQ3_S 21, IQ3_S 21), (IQ3_S 21, IQ4_XS 23), (IQ3_S 21, Q2_0 42)
/// Any other pair (IQ4_XS or a K-quant gate/up, an unmeasured down) or shape -> nullopt (time it).  ARCHI_PREFILL_MMQ
/// set -> nullopt.
inline std::optional<int64_t> mmq_int8_rows_below_policy(std::string_view device_name, int gu_type, int d_type,
                                                         int64_t n_embd, int64_t n_ff, bool has_env_override) {
    if (!enabled() || has_env_override || n_embd != 2048 || n_ff != 512) return std::nullopt;
    if (is_arc_xe2_lnl_igpu(device_name)) {
        if ((gu_type == 23 && d_type == 12) ||
            ((gu_type == 12 || gu_type == 13) && (d_type == 13 || d_type == 14))) {
            return 362;
        }
    }
    if (!is_arc_pro_b70(device_name)) return std::nullopt;
    struct Pair { int gu, d; };
    static constexpr Pair kMeasured[] = {
        {kGgmlIq3Xxs, kGgmlIq4Nl}, {kGgmlIq3Xxs, kGgmlIq3Xxs}, {kGgmlIq3Xxs, kGgmlQ2_0},
        {kGgmlIq3S, kGgmlIq4Nl},   {kGgmlIq3S, kGgmlIq3S},     {kGgmlIq3S, kGgmlIq4Xs},
        {kGgmlIq3S, kGgmlQ2_0},
    };
    for (const Pair& p : kMeasured)
        if (p.gu == gu_type && p.d == d_type) return 362;
    return std::nullopt;
}

/// Whether the event marks are barriers, without the 64 x 6 round benchmark (Runtime::measure_marks).  On the B70 the
/// barrier won every logged start.  ARCHI_EVENT_MARK set (env_override_set) -> nullopt: the operator's choice wins.
inline std::optional<bool> event_mark_policy(const std::string& device_name, bool env_override_set) {
    if (!enabled() || env_override_set || (!is_arc_pro_b70(device_name) && !is_arc_xe2_lnl_igpu(device_name)))
        return std::nullopt;
    return std::optional<bool>(true);
}

/// M7-5 (A4): skip the redundant temporary sycl::context + ProbeKernel JIT inside find_devices()/unusable() on
/// Windows Level Zero Intel Arc Pro B70 when hardware metadata is valid and ARCHI_FORCE_PROBE_KERNEL!=1.
inline bool skip_probe_kernel_policy(std::string_view device_name, bool is_level_zero, bool is_gpu,
                                     uint64_t compute_units, uint64_t global_mem_bytes, bool env_force_probe) {
    if (!enabled() || env_force_probe || !is_level_zero || !is_gpu) return false;
    if (compute_units == 0 || global_mem_bytes == 0) return false;
    return is_arc_pro_b70(device_name);
}

/// M7-5 (A5): deterministic PLE direct-read probe policy on Arc Pro B70 (~150k-175k rows/s measured in AD-420..423).
/// Returns nullopt when ARCHI_PLE_PROBE=1 or non-B70 or policy disabled.
inline std::optional<double> ple_probe_policy(std::string_view device_name, bool env_force_probe) {
    if (!enabled() || env_force_probe || !is_arc_pro_b70(device_name)) return std::nullopt;
    return 150000.0;
}

/// M7-6 (A5): defer background kernel preloading until after xcache_alloc (during xcache_prefill) to avoid
/// Level Zero runtime lock contention with dense/xcache allocations. Controlled by ARCHI_OWN_DEFER_PRELOAD (default 1 on B70).
/// `env_defer` is the raw value of ARCHI_OWN_DEFER_PRELOAD (nullptr when unset): a non-empty value always wins.
inline bool defer_preload_policy(std::string_view device_name, const char* env_defer) {
    if (env_defer != nullptr && env_defer[0] != '\0') return env_defer[0] != '0';
    (void) device_name;
    // M7-6b: Slot 1 A/B measured DEFER0=6.59s (6054ms) vs DEFER1=7.11s (6230ms) on B70; keep early preload default.
    return false;
}

/// M7-9 (A1): PCIe host->device bench skip.  On an Arc Pro B70 with no --pcie-frac given and ARCHI_PCIE_PROBE!=1 the
/// 1.25 GiB probe_pcie_h2d_gbps is replaced by the default share 0.55.  `force_probe` = ARCHI_PCIE_PROBE=1.
inline std::optional<double> skip_pcie_probe_policy(std::string_view device_name, bool pcie_frac_given,
                                                    bool force_probe) {
    if (!enabled() || pcie_frac_given || force_probe || !is_arc_pro_b70(device_name)) return std::nullopt;
    return 0.55;
}

/// M7-9 (A1): true = the ProbeKernel JIT (temporary sycl::context + kernel bundle) may be skipped for a device that
/// cannot be the engine's target: one ARCHI_GPU_PCI does not name, or an integrated GPU.  Pure.  Kill-switches:
/// force_probe (ARCHI_FORCE_PROBE_KERNEL=1) and env_skip_non_target == "0" (ARCHI_SKIP_NON_TARGET_PROBE=0).
/// nullptr env_skip_non_target = unset = on.
inline bool skip_non_target_probe_policy(bool integrated_gpu, bool pci_filter_set, bool pci_matches, bool force_probe,
                                         const char* env_skip_non_target) {
    if (force_probe) return false;
    if (env_skip_non_target != nullptr && env_skip_non_target[0] == '0' && env_skip_non_target[1] == '\0')
        return false;
    return (pci_filter_set && !pci_matches) || integrated_gpu;
}

/// M7-9b (A1): Arc Pro B70 (Xe2 BMG-G31, Level Zero) supports grf_size<256> and Xe2 8x16x32 int8 XMX natively.
/// Skipping the 3 synchronous startup JIT/layout probes (xmx_gemm large_grf_ok, iq_mmq intel_fits, intel_layout_ok)
/// saves ~59 ms from gemm_info while preload_kernels compiles the real kernels on the background thread.
/// Kill-switches: ARCHI_OWN_STARTUP_POLICY=0 or ARCHI_FORCE_PROBE_KERNEL=1.
inline bool skip_xmx_probe_policy(std::string_view device_name, bool is_level_zero, bool force_probe) {
    if (!enabled() || force_probe || !is_level_zero) return false;
    return is_arc_pro_b70(device_name) || is_arc_xe2_lnl_igpu(device_name);
}

/// ARCHI_STARTUP_SUBCHRONO unset or anything but "0": the sub-phase detail lines are written.
inline bool subchrono_enabled() {
    const char* v = archi::env::get("ARCHI_STARTUP_SUBCHRONO");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

/// M7-9 (A1): sub-phase timer for one start-up phase (e.g. gpu_init).  mark(name) closes the interval since the previous
/// mark / construction; format_line(prefix) = "<prefix> a=1.2 b=3.4 total=4.6\n" (empty when ARCHI_STARTUP_SUBCHRONO=0).
/// Not thread-safe; local object.
class StartupSubChrono {
public:
    StartupSubChrono() : t_begin_(clock::now()), t_last_(t_begin_) {}

    void mark(const char* name) {
        const auto now = clock::now();
        marks_.emplace_back(name != nullptr ? name : "?", ms(t_last_, now));
        t_last_ = now;
    }

    double total_ms() const { return ms(t_begin_, t_last_); }

    std::string format_line(const char* prefix) const {
        if (!subchrono_enabled()) return {};
        std::string line = prefix != nullptr ? prefix : "";
        char buf[96];
        for (const auto& p : marks_) {
            std::snprintf(buf, sizeof buf, " %s=%.1f", p.first.c_str(), p.second);
            line += buf;
        }
        std::snprintf(buf, sizeof buf, " total=%.1f\n", total_ms());
        line += buf;
        return line;
    }

    void emit_stderr(const char* prefix) const {
        const std::string line = format_line(prefix);
        if (line.empty()) return;
        std::fputs(line.c_str(), stderr);
        std::fflush(stderr);
    }

private:
    using clock = std::chrono::steady_clock;
    static double ms(clock::time_point a, clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
    clock::time_point t_begin_;
    clock::time_point t_last_;
    std::vector<std::pair<std::string, double>> marks_;
};

/// Engine log prefixes of the start-up timing lines (Phase 30 Track B: "architec:"; log parsers also accept the old strata-form).
inline constexpr const char* kStartupTimingPrefix = "architec: startup_timing_ms:";
inline constexpr const char* kGpuInitDetailPrefix = "architec: gpu_init_detail_ms:";

/// Start-up phase timer: names and milliseconds, one stderr line.  Never writes to stdout.  Not thread-safe (one thread
/// marks); a local object, no static state.
class StartupChrono {
public:
    StartupChrono() : t_begin_(clock::now()), t_last_(t_begin_) {}

    /// Closes the phase that ran since the previous mark / begin_phase's end and names it.
    void mark(const char* label) {
        const auto now = clock::now();
        phases_.emplace_back(label != nullptr ? label : "?", ms(t_last_, now));
        t_last_ = now;
    }
    void begin_phase() { t_last_ = clock::now(); }
    void end_phase(const char* label) { mark(label); }

    double total_ms() const { return ms(t_begin_, clock::now()); }

    /// "architec: startup_timing_ms: a=1.0 b=2.0 total=3.0\n" on stderr, flushed.
    void emit_stderr() const {
        const std::string line = format_line();
        std::fputs(line.c_str(), stderr);
        std::fflush(stderr);
    }

    /// The line emit_stderr writes: kStartupTimingPrefix, " label=ms" per phase, " total=ms\n".
    std::string format_line() const {
        std::string line = kStartupTimingPrefix;
        char buf[96];
        for (const auto& p : phases_) {
            std::snprintf(buf, sizeof buf, " %s=%.1f", p.first.c_str(), p.second);
            line += buf;
        }
        std::snprintf(buf, sizeof buf, " total=%.1f\n", total_ms());
        line += buf;
        return line;
    }

private:
    using clock = std::chrono::steady_clock;
    static double ms(clock::time_point a, clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
    clock::time_point t_begin_;
    clock::time_point t_last_;
    std::vector<std::pair<std::string, double>> phases_;
};

}  // namespace archi_own::b70_startup
