// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// tests/archi_cvec_tap_test.cpp - pure CPU C++20 unit tests for own/runtime/cvec_tap_b70.hpp (Stage W9-1b).
#include "runtime/cli_options_b70.hpp"
#include "runtime/cvec_tap_b70.hpp"
#include "runtime/prefill_driver_b70.hpp"
#include "runtime/verify_window_driver_b70.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace tap = archi_own::cvec_tap_b70;
static int g_fail = 0;

#define CHECK(cond)                                                                                       \
    do {                                                                                                  \
        if (!(cond)) {                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                          \
            ++g_fail;                                                                                     \
        }                                                                                                 \
    } while (0)

static std::string tmp_path(const char* name) {
    return (std::filesystem::temp_directory_path() / (std::string("archi_cvec_tap_b70_") + name)).string();
}

static void test_acvi_acvt_48x2560() {
    const std::string p_in = tmp_path("in.acvi");
    tap::AcviFile in;
    in.max_probe_tokens = 4;
    in.samples.push_back({{248045, 10, 20, 30}});
    in.samples.push_back({{1, 2, 3}});
    std::string err;
    CHECK(tap::write_acvi(p_in, in, err));
    tap::AcviFile rd;
    CHECK(tap::read_acvi(p_in, rd, err));
    CHECK(rd.max_probe_tokens == 4 && rd.samples.size() == 2 && rd.samples[0].tokens == in.samples[0].tokens);
    std::filesystem::remove(p_in);

    // 48-layer x 2560d (Qwen3.8 H/L geometry) ACVT roundtrip
    const std::string p_out = tmp_path("out_48x2560.acvt");
    const uint32_t L = 48, D = 2560;
    std::vector<int32_t> probes = {101, 202, 303, 404};
    std::vector<float> res((size_t) L * D, 0.0f);
    for (size_t i = 0; i < res.size(); ++i) res[i] = (float) ((int) (i % 97) - 48) * 0.01f;
    {
        tap::AcvtWriter w;
        CHECK(w.open(p_out, 1, L, D, 4, tap::kFlagStreamAveraged, err));
        CHECK(w.write_sample(probes.data(), probes.size(), res.data(), res.size(), err));
        CHECK(w.close(err));
    }
    tap::AcvtFile af;
    CHECK(tap::read_acvt(p_out, af, err));
    CHECK(af.hdr.n_samples == 1 && af.hdr.n_layers == L && af.hdr.n_embd == D && af.hdr.n_probe_tokens == 4);
    CHECK(af.samples[0].probe_ids == probes && af.samples[0].residuals == res);
    std::filesystem::remove(p_out);
}

static void test_tapsink_and_mode() {
    CHECK(!tap::tap_mode_active() && !tap::tap_active());
    tap::TapSink sink;
    sink.init(48, 4, 8);
    {
        tap::ScopedTapModeGuard mg(true);
        CHECK(tap::tap_mode_active());
        CHECK(!tap::tap_active());
        tap::ScopedTapGuard g(&sink);
        sink.armed = true;
        CHECK(tap::tap_active());
        for (int64_t l = 0; l < 48; ++l) {
            float* dst = tap::tap_layer_dst(l, 32);
            CHECK(dst == &sink.raw_stage[(size_t) (l * 32)]);
        }
        CHECK(sink.all_captured());
        sink.armed = false;
        CHECK(!tap::tap_active());
        CHECK(tap::tap_mode_active());
    }
    CHECK(!tap::tap_mode_active() && !tap::tap_active());
}

static void test_cli_and_apply_options() {
    archi_own::cli::Options o;
    bool have_tokens = false, have_stride = false;
    const char* argv[] = {"architec", "--cvec-tap-in", "in.acvi", "--cvec-tap-out", "out.acvt", "--mtp", "D:/mtp/rt", "--batch", "4"};
    const auto r = archi_own::cli::parse_cli_args(9, argv, o, have_tokens, have_stride);
    CHECK(r.status == archi_own::cli::ParseResult::Status::ok);
    CHECK(o.cvec_tap_in == "in.acvi" && o.cvec_tap_out == "out.acvt" && o.mtp == "D:/mtp/rt");

    archi_own::cli::Options o_off;
    bool ht_off = false, hs_off = false;
    const char* argv_off[] = {"architec", "--mtp", "off"};
    CHECK(archi_own::cli::parse_cli_args(3, argv_off, o_off, ht_off, hs_off).status == archi_own::cli::ParseResult::Status::ok);
    CHECK(o_off.mtp.empty());

    std::string err;
    {
        tap::ScopedTapModeGuard restore(false);
        CHECK(tap::apply_tap_mode_options(o, have_tokens, err));
        CHECK(o.batch == 0);
        CHECK(o.mtp.empty());
        CHECK(o.no_token_graph);
        CHECK(o.vram_reserve_mib >= 1536);
        CHECK(have_tokens && !o.tokens.empty());
        CHECK(tap::tap_mode_active());
    }
    CHECK(!tap::tap_mode_active());

    archi_own::cli::Options bad;
    bad.cvec_tap_in = "in.acvi";
    bool ht = false;
    CHECK(!tap::apply_tap_mode_options(bad, ht, err));
    bad.cvec_tap_out = "out.acvt";
    bad.serve = true;
    CHECK(!tap::apply_tap_mode_options(bad, ht, err));
    bad.serve = false;
    bad.cvec_files.push_back({"x.gguf", 1.0f});
    {
        // Stage 5B: On-Policy Pass-2 steered tap allows --cvec-tap-in/out + --control-vector together.
        tap::ScopedTapModeGuard restore(false);
        CHECK(tap::apply_tap_mode_options(bad, ht, err));
        CHECK(tap::tap_mode_active());
    }
    CHECK(!tap::tap_mode_active());
}

void test_stage5b_readout_and_256_probe() {
    CHECK(tap::kMaxProbeTokens == 256u);
    CHECK(tap::kFlagHeadReadoutWeighted == (1u << 3));
    CHECK(tap::kFlagSteeredTap == (1u << 4));

    // Verify 256 probe token ACVI/ACVT roundtrip
    const std::string p_in = (std::filesystem::temp_directory_path() / "archi_cvec_tap_256.acvi").string();
    const std::string p_out = (std::filesystem::temp_directory_path() / "archi_cvec_tap_256.acvt").string();
    {
        std::ofstream f(p_in, std::ios::binary);
        f.write(tap::kAcviMagic, 4);
        const uint32_t hdr[3] = {tap::kFormatVersion, 1u, 256u};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        const uint32_t n_tok = 3u;
        const int32_t toks[3] = {10, 20, 30};
        f.write(reinterpret_cast<const char*>(&n_tok), sizeof(n_tok));
        f.write(reinterpret_cast<const char*>(toks), sizeof(toks));
    }
    tap::AcviFile acvi;
    std::string err;
    CHECK(tap::read_acvi(p_in, acvi, err));
    CHECK(acvi.max_probe_tokens == 256u);
    CHECK(acvi.samples.size() == 1u);

    tap::AcvtWriter wr;
    const uint32_t flags = tap::kFlagHeadReadoutWeighted | tap::kFlagSteeredTap;
    CHECK(wr.open(p_out, 1u, 2u, 4u, 256u, flags, err));
    std::vector<int32_t> probes(256u);
    for (uint32_t i = 0; i < 256u; ++i) probes[i] = static_cast<int32_t>(100 + i);
    std::vector<float> acts(8u, 0.25f);
    CHECK(wr.write_sample(probes.data(), probes.size(), acts.data(), acts.size(), err));
    CHECK(wr.close(err));
    std::filesystem::remove(p_in);
    std::filesystem::remove(p_out);

    // Verify readout_weighted_streams_to_f32 parity (uniform weights == average; non-uniform weights exact)
    constexpr int64_t kL = 2, kHC = 4, kN = 4;
    std::vector<float> raw((size_t) (kL * kHC * kN), 0.0f);
    for (int64_t l = 0; l < kL; ++l) {
        for (int64_t c = 0; c < kHC; ++c) {
            for (int64_t d = 0; d < kN; ++d) {
                raw[(size_t) ((l * kHC + c) * kN + d)] = static_cast<float>((l + 1) * 10 + (c + 1) * 2 + d * 0.25f);
            }
        }
    }
    std::vector<float> avg((size_t) (kL * kN), 0.0f), uni((size_t) (kL * kN), 0.0f), wgt((size_t) (kL * kN), 0.0f);
    tap::average_streams_to_f32(raw.data(), kL, kHC, kN, avg.data());
    const float w_uni[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    const float w_non[4] = {0.70f, 0.10f, 0.10f, 0.10f};
    tap::readout_weighted_streams_to_f32(raw.data(), kL, kHC, kN, w_uni, uni.data());
    tap::readout_weighted_streams_to_f32(raw.data(), kL, kHC, kN, w_non, wgt.data());
    for (size_t i = 0; i < avg.size(); ++i) {
        CHECK(std::fabs(avg[i] - uni[i]) < 1e-6f);
        CHECK(std::fabs(wgt[i] - avg[i]) > 0.1f);
    }
    // Check exact value for layer 0, d=0: streams = {12, 14, 16, 18} -> 0.7*12 + 0.1*(14+16+18) = 8.4 + 4.8 = 13.2
    CHECK(std::fabs(wgt[0] - 13.2f) < 1e-5f);
}

struct MockPrefillTapOps {
    using gpu_Stream = void*;
    static constexpr int64_t HC = 4;
    static constexpr int64_t N = 4;
    static constexpr int64_t D = 16;
    static constexpr float EPS = 1e-6f;
    static inline int n_branch = 0;
    static inline int n_fused_cvec = 0;
    static inline int n_fused_norm = 0;
    static inline int n_gr_write = 0;
    static inline int n_cvec_apply = 0;
    static void reset() { n_branch = n_fused_cvec = n_fused_norm = n_gr_write = n_cvec_apply = 0; }
    static void k_cvec_apply_branch(float* bo, int64_t, int64_t T, int64_t ld, void*) {
        ++n_branch;
        for (int64_t i = 0; i < T * ld; ++i) bo[i] -= 1.0f;
    }
    static void gr_write_cvec_norm_rs(float* R, const float* bo, const float*, int64_t, int64_t, const float*, float, float*, uint16_t*, int64_t T, void*, uint16_t*) {
        ++n_fused_cvec;
        for (int64_t i = 0; i < T * D; ++i) R[i] += bo[i % N] + 0.5f;
    }
    static void gr_write_norm_rs(float* R, const float* bo, const float*, int64_t, const float*, float, float*, uint16_t*, int64_t T, void*, uint16_t*) {
        ++n_fused_norm;
        for (int64_t i = 0; i < T * D; ++i) R[i] += bo[i % N];
    }
    static void gr_write(float* R, const float* bo, const float*, int64_t, int64_t T, void*) {
        ++n_gr_write;
        for (int64_t i = 0; i < T * D; ++i) R[i] += bo[i % N];
    }
    static void k_cvec_apply(float* R, int64_t, int64_t T, int64_t r_ld, const float*, int64_t, const float*, int64_t, bool, void*) {
        ++n_cvec_apply;
        for (int64_t i = 0; i < T * r_ld; ++i) R[i] -= 2.0f;
    }
};

void test_stage5b_hotfix_driver_dispatch() {
    namespace pfd = archi_own::prefill_driver_b70;
    namespace vwd = archi_own::verify_window_driver_b70;

    // Fix 1: Pass-2 On-Policy steered tap must remain active even when tap_mode_active() == true.
    {
        tap::ScopedTapModeGuard guard(true);
        CHECK(tap::tap_mode_active());
        // Pass-1 (unsteered tap, --control-vector absent -> covers == false)
        const auto p1 = pfd::plan_prefill_cvec(/*half=*/1, /*nl=*/23, /*LE=*/48, /*ple=*/false,
                                               /*covers=*/false, /*apply_target=*/0, /*rank=*/1, /*cvec_fuse=*/true);
        CHECK(!p1.apply_branch && !p1.steered_block_end && p1.fuse_next_norm);

        // Pass-2 (steered tap, --control-vector loaded -> covers == true)
        const auto p2 = pfd::plan_prefill_cvec(/*half=*/1, /*nl=*/23, /*LE=*/48, /*ple=*/false,
                                               /*covers=*/true, /*apply_target=*/0, /*rank=*/2, /*cvec_fuse=*/true);
        CHECK(!p2.apply_branch && p2.steered_block_end && p2.fuse_next_norm);
    }

    // Fix 2: Rank>2 block_end must disable gr_write_cvec_norm_rs fusion and fall back to gr_write + k_cvec_apply.
    using MockOps = MockPrefillTapOps;

    float wnn_dummy[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float inj_dummy[4] = {1.0f, 1.0f, 1.0f, 1.0f};

    // Rank-5 block_end under ARCHI_CVEC_FUSE=1 -> fuse_next_norm must be false -> gr_write + k_cvec_apply
    {
        const auto cp = pfd::plan_prefill_cvec(1, 23, 48, false, true, /*apply_target=*/0, /*rank=*/5, /*cvec_fuse=*/true);
        CHECK(!cp.apply_branch && cp.steered_block_end && !cp.fuse_next_norm);
        MockOps::reset();
        float R[16] = {}, bo[4] = {1, 2, 3, 4};
        bool normed = false;
        pfd::dispatch_prefill_hc_write_cvec<MockOps>(
            cp, 22, 1, false, R, bo, inj_dummy, cp.fuse_next_norm ? wnn_dummy : nullptr,
            nullptr, nullptr, nullptr, nullptr, normed, [](bool) {});
        CHECK(MockOps::n_fused_cvec == 0);
        CHECK(MockOps::n_gr_write == 1 && MockOps::n_cvec_apply == 1 && MockOps::n_branch == 0);
        CHECK(!normed);
        CHECK(std::fabs(R[0] - (1.0f - 2.0f)) < 1e-6f);
    }

    // Fix 3: branch_writes (apply_target=1) on both half=0 and half=1 fires k_cvec_apply_branch and preserves fused HC write.
    for (int half = 0; half < 2; ++half) {
        const auto cp = pfd::plan_prefill_cvec(half, half == 0 ? 22 : 23, 48, false, true, /*apply_target=*/1, /*rank=*/5, /*cvec_fuse=*/true);
        CHECK(cp.apply_branch && !cp.steered_block_end && cp.fuse_next_norm);
        MockOps::reset();
        float R[16] = {}, bo[4] = {10, 20, 30, 40};
        bool normed = false;
        pfd::dispatch_prefill_hc_write_cvec<MockOps>(
            cp, 22, 1, false, R, bo, inj_dummy, wnn_dummy,
            nullptr, nullptr, nullptr, nullptr, normed, [](bool) {});
        CHECK(MockOps::n_branch == 1 && MockOps::n_fused_norm == 1);
        CHECK(MockOps::n_fused_cvec == 0 && MockOps::n_cvec_apply == 0);
        CHECK(normed);
        CHECK(std::fabs(R[0] - 9.0f) < 1e-6f);
    }

    // Verify Window helpers: pending stays true under branch_writes, half0 branch fires only when apply_target==1.
    CHECK(vwd::cvec_prev_block_end_applied(10, true, /*apply_target=*/0) == true);
    CHECK(vwd::cvec_prev_block_end_applied(10, true, /*apply_target=*/1) == false);
    int vw_branch_calls = 0;
    float vw_bo[4] = {1, 2, 3, 4};
    CHECK(!vwd::cvec_apply_half0_branch_if_needed(true, 0, vw_bo, 10, 1, 4, nullptr,
        [&](float*, int64_t, int, int64_t, void*) { ++vw_branch_calls; }));
    CHECK(vw_branch_calls == 0);
    CHECK(vwd::cvec_apply_half0_branch_if_needed(true, 1, vw_bo, 10, 1, 4, nullptr,
        [&](float*, int64_t, int, int64_t, void*) { ++vw_branch_calls; }));
    CHECK(vw_branch_calls == 1);
}

int main() {
    test_acvi_acvt_48x2560();
    test_tapsink_and_mode();
    test_cli_and_apply_options();
    test_stage5b_readout_and_256_probe();
    test_stage5b_hotfix_driver_dispatch();
    if (g_fail != 0) { std::fprintf(stderr, "archi_cvec_tap_test: %d FAILED\n", g_fail); return 1; }
    std::printf("archi_cvec_tap_test: all PASS\n");
    return 0;
}
