// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// CPU-only tests for own/q4/runtime/cvec_tap_q4.hpp (ACVI/ACVT contract, TapSink, stream averaging).
#include "../own/q4/runtime/cvec_tap_q4.hpp"
#include "../own/q4/runtime/cli_options_b70.hpp"
#include "../own/q4/runtime/prefill_driver_b70.hpp"
#include "../own/q4/runtime/verify_window_driver_b70.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace tap = archi_own::cvec_tap_q4;
namespace fs = std::filesystem;

static int g_fail = 0;
#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static std::string tmp_path(const char* name) { return (fs::temp_directory_path() / (std::string("archi_cvec_tap_") + name)).string(); }

static void put_bytes(const std::string& p, const std::vector<uint8_t>& b) {
    std::ofstream o(p, std::ios::binary);
    o.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
}
static std::vector<uint8_t> get_bytes(const std::string& p) {
    std::ifstream i(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(i)), std::istreambuf_iterator<char>());
}
static void app_u32(std::vector<uint8_t>& v, uint32_t x) { for (int i = 0; i < 4; ++i) v.push_back((uint8_t) (x >> (8 * i))); }
static void app_magic(std::vector<uint8_t>& v, const char* m) { for (int i = 0; i < 4; ++i) v.push_back((uint8_t) m[i]); }

static std::vector<uint8_t> acvi_bytes(const char* magic, uint32_t ver, uint32_t ns, uint32_t probe,
                                       const std::vector<std::vector<int32_t>>& recs) {
    std::vector<uint8_t> v;
    app_magic(v, magic); app_u32(v, ver); app_u32(v, ns); app_u32(v, probe);
    for (const auto& r : recs) {
        app_u32(v, (uint32_t) r.size());
        for (int32_t t : r) app_u32(v, (uint32_t) t);
    }
    return v;
}

static void test_acvi_roundtrip() {
    for (uint32_t probe : {0u, 4u}) {
        tap::AcviFile in;
        in.max_probe_tokens = probe;
        in.samples.push_back({{1, 2, 3}});
        in.samples.push_back({{-5, 100000, 7, 8, 9}});
        in.samples.push_back({std::vector<int32_t>(300, 42)});
        const std::string p = tmp_path("rt.acvi");
        std::string err;
        CHECK(tap::write_acvi(p, in, err));
        tap::AcviFile out;
        CHECK(tap::read_acvi(p, out, err));
        CHECK(out.max_probe_tokens == probe);
        CHECK(out.samples.size() == 3);
        for (size_t i = 0; i < in.samples.size() && i < out.samples.size(); ++i) CHECK(out.samples[i].tokens == in.samples[i].tokens);
        fs::remove(p);
    }
}

static void test_acvi_rejects() {
    const std::string p = tmp_path("bad.acvi");
    std::string err;
    tap::AcviFile out;
    const std::vector<std::vector<int32_t>> one = {{1, 2, 3}};

    put_bytes(p, acvi_bytes("XXXX", 1, 1, 4, one));
    CHECK(!tap::read_acvi(p, out, err));
    put_bytes(p, acvi_bytes("ACVI", 2, 1, 4, one));
    CHECK(!tap::read_acvi(p, out, err));
    put_bytes(p, acvi_bytes("ACVI", 1, 0, 4, {}));
    CHECK(!tap::read_acvi(p, out, err));
    put_bytes(p, acvi_bytes("ACVI", 1, tap::kMaxSamples + 1, 4, one));
    CHECK(!tap::read_acvi(p, out, err));
    put_bytes(p, acvi_bytes("ACVI", 1, 1, tap::kMaxProbeTokens + 1, one));
    CHECK(!tap::read_acvi(p, out, err));
    {   // truncated EOF
        auto v = acvi_bytes("ACVI", 1, 1, 4, one);
        v.resize(v.size() - 2);
        put_bytes(p, v);
        CHECK(!tap::read_acvi(p, out, err));
    }
    {   // truncated header
        auto v = acvi_bytes("ACVI", 1, 1, 4, one);
        v.resize(10);
        put_bytes(p, v);
        CHECK(!tap::read_acvi(p, out, err));
    }
    {   // trailing garbage
        auto v = acvi_bytes("ACVI", 1, 1, 4, one);
        v.push_back(0xAB);
        put_bytes(p, v);
        CHECK(!tap::read_acvi(p, out, err));
    }
    put_bytes(p, acvi_bytes("ACVI", 1, 1, 4, {{}}));   // empty sample
    CHECK(!tap::read_acvi(p, out, err));
    {   // oversized sample
        std::vector<uint8_t> v;
        app_magic(v, "ACVI"); app_u32(v, 1); app_u32(v, 1); app_u32(v, 4); app_u32(v, tap::kMaxPromptTokens + 1);
        put_bytes(p, v);
        CHECK(!tap::read_acvi(p, out, err));
    }
    CHECK(!tap::read_acvi(tmp_path("does_not_exist.acvi"), out, err));
    // the writer refuses what the reader would refuse
    tap::AcviFile bad;
    CHECK(!tap::write_acvi(p, bad, err));
    bad.samples.push_back({});
    CHECK(!tap::write_acvi(p, bad, err));
    fs::remove(p);
}

static void test_acvt_roundtrip() {
    CHECK(sizeof(tap::AcvtHeader) == 32);
    for (uint32_t layers : {32u, 40u, 64u}) {
        const uint32_t n_embd = 16, n_probe = 4, n_samples = 3;
        const std::string p = tmp_path("rt.acvt");
        std::string err;
        std::vector<tap::AcvtSample> ref(n_samples);
        {
            tap::AcvtWriter w;
            CHECK(w.open(p, n_samples, layers, n_embd, n_probe, tap::kFlagStreamAveraged, err));
            for (uint32_t s = 0; s < n_samples; ++s) {
                ref[s].probe_ids = {(int32_t) s, (int32_t) s + 1, (int32_t) s + 2, (int32_t) s + 3};
                ref[s].residuals.resize((size_t) layers * n_embd);
                for (size_t i = 0; i < ref[s].residuals.size(); ++i) ref[s].residuals[i] = (float) s * 1000.0f + (float) i * 0.25f - 7.0f;
                CHECK(w.write_sample(ref[s].probe_ids.data(), ref[s].probe_ids.size(), ref[s].residuals.data(), ref[s].residuals.size(), err));
            }
            CHECK(w.close(err));
        }
        const size_t expect = 32 + (size_t) n_samples * (n_probe * 4 + (size_t) layers * n_embd * 4);
        CHECK(get_bytes(p).size() == expect);
        tap::AcvtFile f;
        CHECK(tap::read_acvt(p, f, err));
        CHECK(std::string(f.hdr.magic, 4) == "ACVT");
        CHECK(f.hdr.version == 1 && f.hdr.n_samples == n_samples && f.hdr.n_layers == layers && f.hdr.n_embd == n_embd);
        CHECK(f.hdr.n_probe_tokens == n_probe && f.hdr.flags == tap::kFlagStreamAveraged && f.hdr.reserved == 0);
        CHECK(f.samples.size() == n_samples);
        for (uint32_t s = 0; s < n_samples && s < f.samples.size(); ++s) {
            CHECK(f.samples[s].probe_ids == ref[s].probe_ids);
            CHECK(f.samples[s].residuals == ref[s].residuals);
        }
        fs::remove(p);
    }
    {   // shape mismatches and short files
        const std::string p = tmp_path("shape.acvt");
        std::string err;
        tap::AcvtWriter w;
        CHECK(w.open(p, 1, 2, 3, 1, 0, err));
        const int32_t id = 5;
        const float r[6] = {};
        CHECK(!w.write_sample(&id, 2, r, 6, err));
        CHECK(!w.write_sample(&id, 1, r, 5, err));
        CHECK(!w.close(err));   // declared 1 sample, wrote 0
        tap::AcvtFile f;
        CHECK(!tap::read_acvt(p, f, err));
        fs::remove(p);
    }
}

static void test_tapsink() {
    CHECK(!tap::tap_active());
    CHECK(tap::tap_layer_dst(0, 8) == nullptr);
    tap::TapSink sink;
    sink.init(4, 4, 2);   // 4 layers, hc 4, n_embd 2 -> 8 floats per layer
    CHECK(sink.raw_stage.size() == 32 && sink.captured.size() == 4);
    {
        tap::ScopedTapGuard guard(&sink);
        CHECK(tap::g_active_sink == &sink);
        CHECK(!tap::tap_active());                       // registered but not armed
        CHECK(sink.layer_dst(0, 8) == nullptr);
        CHECK(tap::tap_layer_dst(0, 8) == nullptr);
        CHECK(!sink.all_captured());
        sink.armed = true;
        CHECK(tap::tap_active());
        CHECK(sink.layer_dst(0, 7) == nullptr);          // size mismatch
        CHECK(sink.layer_dst(-1, 8) == nullptr);
        CHECK(sink.layer_dst(4, 8) == nullptr);
        CHECK(!sink.all_captured());
        for (int64_t l = 0; l < 4; ++l) {
            float* d = tap::tap_layer_dst(l, 8);
            CHECK(d == &sink.raw_stage[(size_t) (l * 8)]);
            CHECK(sink.captured[(size_t) l] == 1);
            CHECK(l == 3 ? true : !sink.all_captured());
        }
        CHECK(sink.all_captured());
        sink.reset_sample();
        CHECK(!sink.all_captured());
        sink.armed = false;
        CHECK(!tap::tap_active());
    }
    CHECK(tap::g_active_sink == nullptr);
    CHECK(!tap::tap_active());
    tap::TapSink empty;
    CHECK(!empty.all_captured());
}

static void test_average() {
    const int64_t L = 3, HC = 4, E = 5;
    std::vector<float> raw((size_t) (L * HC * E));
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = (float) ((double) i * 0.37 - 11.1 + (i % 7) * 1e-3);
    std::vector<float> out((size_t) (L * E), -1.0f);
    tap::average_streams_to_f32(raw.data(), L, HC, E, out.data());
    for (int64_t l = 0; l < L; ++l)
        for (int64_t d = 0; d < E; ++d) {
            double s = 0;
            for (int64_t c = 0; c < HC; ++c) s += (double) raw[(size_t) ((l * HC + c) * E + d)];
            CHECK(out[(size_t) (l * E + d)] == (float) (s / (double) HC));
        }
    // hc = 1 is the identity
    std::vector<float> one(E), o1(E);
    for (int64_t d = 0; d < E; ++d) one[(size_t) d] = (float) d * 1.5f;
    tap::average_streams_to_f32(one.data(), 1, 1, E, o1.data());
    CHECK(one == o1);
}

static void test_cli_options_cvec_tap() {
    archi_own::cli::Options o;
    bool have_tokens = false, have_stride = false;
    const char* argv[] = {"architec-q4", "--cvec-tap-in", "in.acvi", "--cvec-tap-out", "out.acvt"};
    const auto r = archi_own::cli::parse_cli_args(5, argv, o, have_tokens, have_stride);
    CHECK(r.status == archi_own::cli::ParseResult::Status::ok);
    CHECK(o.cvec_tap_in == "in.acvi");
    CHECK(o.cvec_tap_out == "out.acvt");

    archi_own::cli::Options o2;
    const char* argv_missing[] = {"architec-q4", "--cvec-tap-in"};
    const auto r2 = archi_own::cli::parse_cli_args(2, argv_missing, o2, have_tokens, have_stride);
    CHECK(r2.status == archi_own::cli::ParseResult::Status::error);
}

static void test_tap_mode_and_loop_disable() {
    CHECK(!tap::tap_mode_active());
    {
        tap::ScopedTapModeGuard guard(true);
        CHECK(tap::tap_mode_active());
        // tap_mode_active stays true even when no sink is armed (covers make_mmq_plan & probe steps)
        CHECK(!tap::tap_active());
    }
    CHECK(!tap::tap_mode_active());

    // Combined --loop-adapter + --cvec-tap-in/--cvec-tap-out must force single-pass (loop off) and tap_mode_active
    archi_own::cli::Options o;
    bool have_tokens = false, have_stride = false;
    const char* argv[] = {
        "architec-q4",
        "--cvec-tap-in", "in.acvi",
        "--cvec-tap-out", "out.acvt",
        "--loop-adapter", "loop_sidecar.safetensors",
        "--loop-mode", "fixed",
        "--loop-passes", "3",
        "--loop-prefill", "same",
        "--loopcd-omega", "0.5",
        "--mtp", "auto",
        "--batch", "4",
    };
    const auto pr = archi_own::cli::parse_cli_args(19, argv, o, have_tokens, have_stride);
    CHECK(pr.status == archi_own::cli::ParseResult::Status::ok);
    CHECK(o.loop_adapter == "loop_sidecar.safetensors");
    CHECK(o.loop_mode == "fixed");
    CHECK(o.loop_passes == 3);

    std::string err;
    bool disabled_loop = false;
    {
        tap::ScopedTapModeGuard restore(false);
        CHECK(tap::apply_tap_mode_options(o, have_tokens, err, &disabled_loop));
        CHECK(disabled_loop);
        CHECK(o.loop_adapter.empty());
        CHECK(o.loop_mode == "off");
        CHECK(o.loop_passes == 1);
        CHECK(o.loop_prefill == "off");
        CHECK(o.loopcd_omega == 0.0f);
        CHECK(o.mtp == "off");
        CHECK(o.batch == 0 && !o.batch_auto);
        CHECK(o.no_token_graph);
        CHECK(o.vram_reserve_mib >= 1536);
        CHECK(have_tokens && !o.tokens.empty());
        CHECK(tap::tap_mode_active());
    }
    CHECK(!tap::tap_mode_active());

    // Reject missing pair, --serve, and --control-vector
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

void test_stage5b_q4_readout_256_and_floop_nogo8() {
    CHECK(tap::kMaxProbeTokens == 256u);
    CHECK(tap::kFlagHeadReadoutWeighted == (1u << 3));
    CHECK(tap::kFlagSteeredTap == (1u << 4));

    // Verify 256 probe token ACVI roundtrip
    const std::string p_in = (std::filesystem::temp_directory_path() / "archi_q4_cvec_tap_256.acvi").string();
    {
        std::ofstream f(p_in, std::ios::binary);
        f.write(tap::kAcviMagic, 4);
        const uint32_t hdr[3] = {tap::kFormatVersion, 1u, 256u};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        const uint32_t n_tok = 2u;
        const int32_t toks[2] = {7, 8};
        f.write(reinterpret_cast<const char*>(&n_tok), sizeof(n_tok));
        f.write(reinterpret_cast<const char*>(toks), sizeof(toks));
    }
    tap::AcviFile acvi;
    std::string err;
    CHECK(tap::read_acvi(p_in, acvi, err));
    CHECK(acvi.max_probe_tokens == 256u);
    std::filesystem::remove(p_in);

    // Verify readout_weighted_streams_to_f32
    constexpr int64_t kL = 2, kHC = 4, kN = 4;
    std::vector<float> raw((size_t) (kL * kHC * kN), 0.0f);
    for (int64_t l = 0; l < kL; ++l)
        for (int64_t c = 0; c < kHC; ++c)
            for (int64_t d = 0; d < kN; ++d)
                raw[(size_t) ((l * kHC + c) * kN + d)] = static_cast<float>((l + 1) * 10 + (c + 1) * 2 + d * 0.25f);
    std::vector<float> avg((size_t) (kL * kN), 0.0f), uni((size_t) (kL * kN), 0.0f), wgt((size_t) (kL * kN), 0.0f);
    tap::average_streams_to_f32(raw.data(), kL, kHC, kN, avg.data());
    const float w_uni[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    const float w_non[4] = {0.70f, 0.10f, 0.10f, 0.10f};
    tap::readout_weighted_streams_to_f32(raw.data(), kL, kHC, kN, w_uni, uni.data());
    tap::readout_weighted_streams_to_f32(raw.data(), kL, kHC, kN, w_non, wgt.data());
    for (size_t i = 0; i < avg.size(); ++i) CHECK(std::fabs(avg[i] - uni[i]) < 1e-6f);
    CHECK(std::fabs(wgt[0] - 13.2f) < 1e-5f);

    // NO-GO 8 mandatory guard: F-loop Core layers [12..27] must ONLY allow ControlVector on pass 0.
    for (int64_t l = 0; l < 40; ++l) {
        const bool is_core = (l >= 12 && l < 28);
        CHECK(tap::floop_cvec_pass_allowed(false, 0, l, 12, 28) == true);
        CHECK(tap::floop_cvec_pass_allowed(false, 1, l, 12, 28) == true);
        CHECK(tap::floop_cvec_pass_allowed(false, 2, l, 12, 28) == true);
        CHECK(tap::floop_cvec_pass_allowed(true,  0, l, 12, 28) == true);
        CHECK(tap::floop_cvec_pass_allowed(true,  1, l, 12, 28) == !is_core);
        CHECK(tap::floop_cvec_pass_allowed(true,  2, l, 12, 28) == !is_core);
    }
}

void test_stage5b_hotfix_q4_driver_dispatch() {
    namespace pfd = archi_own::prefill_driver_b70;
    namespace vwd = archi_own::verify_window_driver_b70;

    // Fix 1: Pass-2 On-Policy steered tap stays active under tap_mode_active() == true.
    {
        tap::ScopedTapModeGuard guard(true);
        CHECK(tap::tap_mode_active());
        const auto p1 = pfd::plan_prefill_cvec(1, 21, 40, false, /*covers=*/false, 0, 1, true);
        const auto p2 = pfd::plan_prefill_cvec(1, 21, 40, false, /*covers=*/true, 0, 2, true);
        CHECK(!p1.steered_block_end && p2.steered_block_end && p2.fuse_next_norm);
    }

    // Fix 2: Rank-5 block_end disables gr_write_cvec_norm_rs fusion.
    {
        const auto r2 = pfd::plan_prefill_cvec(1, 21, 40, false, true, 0, 2, true);
        const auto r5 = pfd::plan_prefill_cvec(1, 21, 40, false, true, 0, 5, true);
        CHECK(r2.steered_block_end && r2.fuse_next_norm);
        CHECK(r5.steered_block_end && !r5.fuse_next_norm);
    }

    // Fix 3: branch_writes in Q4 Verify Window + F-loop NO-GO 8 + flush_hc + Wave 3c row_scales slice.
    CHECK(vwd::cvec_q4_block_end_applied(true, /*apply_target=*/0, /*loop_on=*/true, /*pass=*/0, 16, 12, 28) == true);
    CHECK(vwd::cvec_q4_block_end_applied(true, /*apply_target=*/0, /*loop_on=*/true, /*pass=*/1, 16, 12, 28) == false);
    // Under branch_writes (apply_target==1), post() never writes R_ via block_end cvec_apply, so flush_hc must NOT skip!
    CHECK(vwd::cvec_q4_block_end_applied(true, /*apply_target=*/1, /*loop_on=*/true, /*pass=*/0, 16, 12, 28) == false);
    CHECK(vwd::cvec_q4_block_end_applied(true, /*apply_target=*/1, /*loop_on=*/false, /*pass=*/0, 20, 12, 28) == false);

    float scales[4] = {1.0f, 0.0f, 0.5f, 0.0f};
    CHECK(vwd::cvec_q4_row_scales_slice(false, scales, 1) == nullptr);
    CHECK(vwd::cvec_q4_row_scales_slice(true, nullptr, 1) == nullptr);
    CHECK(vwd::cvec_q4_row_scales_slice(true, scales, 1) == scales + 1);

    int calls = 0;
    const float* got_rsc = nullptr;
    float dummy_bo[4] = {};
    // F-loop pass=0 on Core layer 16 -> fires with row_scales slice
    CHECK(vwd::cvec_q4_apply_branch_if_needed(true, 1, true, 0, 16, 12, 28, true, scales, 1, dummy_bo, 3, 2048, nullptr,
        [&](float*, int64_t, int, int64_t, const float* rsc, void*) { ++calls; got_rsc = rsc; }));
    CHECK(calls == 1 && got_rsc == scales + 1);
    // F-loop pass=1 on Core layer 16 -> blocked by NO-GO 8
    CHECK(!vwd::cvec_q4_apply_branch_if_needed(true, 1, true, 1, 16, 12, 28, true, scales, 1, dummy_bo, 3, 2048, nullptr,
        [&](float*, int64_t, int, int64_t, const float*, void*) { ++calls; }));
    CHECK(calls == 1);
    // F-loop pass=1 on Prelude layer 8 -> allowed
    CHECK(vwd::cvec_q4_apply_branch_if_needed(true, 1, true, 1, 8, 12, 28, false, scales, 0, dummy_bo, 2, 2048, nullptr,
        [&](float*, int64_t, int, int64_t, const float* rsc, void*) { ++calls; got_rsc = rsc; }));
    CHECK(calls == 2 && got_rsc == nullptr);
}

int main() {
    test_acvi_roundtrip();
    test_acvi_rejects();
    test_acvt_roundtrip();
    test_tapsink();
    test_average();
    test_cli_options_cvec_tap();
    test_tap_mode_and_loop_disable();
    test_stage5b_q4_readout_256_and_floop_nogo8();
    test_stage5b_hotfix_q4_driver_dispatch();
    if (g_fail != 0) { std::fprintf(stderr, "archi_q4_cvec_tap_test: %d FAILED\n", g_fail); return 1; }
    std::printf("archi_q4_cvec_tap_test: all PASS\n");
    return 0;
}
