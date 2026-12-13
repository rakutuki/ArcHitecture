// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// tests/archi_cvec_tap_test.cpp - pure CPU C++20 unit tests for own/runtime/cvec_tap_b70.hpp (Stage W9-1b).
#include "runtime/cli_options_b70.hpp"
#include "runtime/cvec_tap_b70.hpp"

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
    CHECK(!tap::apply_tap_mode_options(bad, ht, err));
}

int main() {
    test_acvi_acvt_48x2560();
    test_tapsink_and_mode();
    test_cli_and_apply_options();
    if (g_fail != 0) { std::fprintf(stderr, "archi_cvec_tap_test: %d FAILED\n", g_fail); return 1; }
    std::printf("archi_cvec_tap_test: all PASS\n");
    return 0;
}
