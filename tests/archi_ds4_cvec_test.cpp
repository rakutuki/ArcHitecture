// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Pure-CPU unit tests for DeepSeek-V4.1 (5120d / mHC 4-stream) ControlVector & ACVI/ACVT Tap.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "ds4/runtime/cvec_tap_ds4.hpp"

namespace fs = std::filesystem;
using namespace archi_own::ds4_cvec;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void write_synth_cvec_gguf(const fs::path& p, uint32_t dim, int lo, int hi, bool rank2) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    auto w32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
    auto w64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
    auto wf32 = [&](float v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
    auto wstr = [&](const std::string& s) {
        w64(s.size());
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    const uint64_t n_layers = static_cast<uint64_t>(hi - lo + 1);
    const uint64_t n_tensors = rank2 ? n_layers * 2 : n_layers;
    ofs.write("GGUF", 4);
    w32(3);
    w64(n_tensors);
    w64(2);  // metadata KVs: recommended_scale, scale2_ratio

    wstr("controlvector.recommended_scale");
    w32(6);  // GGUF_TYPE_FLOAT32
    wf32(0.85f);

    wstr("controlvector.scale2_ratio");
    w32(6);
    wf32(0.80f);

    uint64_t off = 0;
    for (int l = lo; l <= hi; ++l) {
        wstr("direction." + std::to_string(l));
        w32(1);
        w64(dim);
        w32(0);  // F32
        w64(off);
        off += static_cast<uint64_t>(dim) * 4;
    }
    if (rank2) {
        for (int l = lo; l <= hi; ++l) {
            wstr("direction2." + std::to_string(l));
            w32(1);
            w64(dim);
            w32(0);  // F32
            w64(off);
            off += static_cast<uint64_t>(dim) * 4;
        }
    }
    const size_t pos = static_cast<size_t>(ofs.tellp());
    const size_t pad = (32 - (pos % 32)) % 32;
    if (pad) {
        std::vector<char> z(pad, 0);
        ofs.write(z.data(), static_cast<std::streamsize>(pad));
    }
    std::vector<float> d1(dim, 0.0f);
    d1[0] = 0.6f;
    d1[1] = 0.8f;
    for (int l = lo; l <= hi; ++l) {
        ofs.write(reinterpret_cast<const char*>(d1.data()), static_cast<std::streamsize>(d1.size() * 4));
    }
    if (rank2) {
        std::vector<float> d2(dim, 0.0f);
        d2[0] = 0.6f;  // intentionally non-orthogonal to test FP64 Gram-Schmidt
        d2[2] = 0.8f;
        for (int l = lo; l <= hi; ++l) {
            ofs.write(reinterpret_cast<const char*>(d2.data()), static_cast<std::streamsize>(d2.size() * 4));
        }
    }
}

void test_acvi_acvt_and_sink_roundtrip(const fs::path& tmp) {
    const fs::path acvi_p = tmp / L"tap_in.acvi";
    AcviFile in_file;
    in_file.max_probe_tokens = 2;
    in_file.samples = {AcviSample{{10, 20, 30}}, AcviSample{{40, 50}}};
    std::string err;
    CHECK(write_acvi(acvi_p.string(), in_file, err));

    AcviFile rd_file;
    CHECK(read_acvi(acvi_p.string(), rd_file, err));
    CHECK(rd_file.max_probe_tokens == 2);
    CHECK(rd_file.samples.size() == 2);
    CHECK(rd_file.samples[0].tokens.size() == 3 && rd_file.samples[0].tokens[2] == 30);
    CHECK(rd_file.samples[1].tokens.size() == 2 && rd_file.samples[1].tokens[1] == 50);

    // Ds4TapSink + average_streams_to_f32 + AcvtWriter/read_acvt round-trip
    Ds4TapSink sink;
    sink.init(40u, 4u, 5120u);
    sink.arm_for_pos(2);  // pos = T - 1
    for (uint32_t l = 0; l < 40u; ++l) {
        float* dst = sink.layer_dst(l);
        CHECK(dst != nullptr);
        std::fill(dst, dst + 4u * 5120u, 0.0f);
        for (uint32_t s = 0; s < 4u; ++s) {
            dst[(size_t) s * 5120u + 7u] = float(s + 1);  // mean = 2.5
        }
    }
    CHECK(sink.all_captured());
    std::vector<float> avg(40u * 5120u, 0.0f);
    average_streams_to_f32(sink.raw_stage.data(), 40u, 4u, 5120u, avg.data());
    CHECK(std::fabs(avg[7] - 2.5f) < 1e-6f);

    const fs::path acvt_p = tmp / L"tap_out.acvt";
    AcvtWriter writer;
    CHECK(writer.open(acvt_p.string(), 2u, 40u, 5120u, 2u, kFlagStreamAveraged, err));
    const int32_t probes[2] = {101, 102};
    CHECK(writer.write_sample(probes, 2u, avg.data(), avg.size(), err));
    CHECK(writer.write_sample(probes, 2u, avg.data(), avg.size(), err));
    CHECK(writer.close(err));

    AcvtFile acvt;
    CHECK(read_acvt(acvt_p.string(), acvt, err));
    CHECK(acvt.hdr.n_samples == 2u && acvt.hdr.n_layers == 40u && acvt.hdr.n_embd == 5120u);
    CHECK(acvt.samples.size() == 2u);
    CHECK(std::fabs(acvt.samples[0].residuals[7] - 2.5f) < 1e-6f);
    CHECK(acvt.samples[0].probe_ids[0] == 101 && acvt.samples[0].probe_ids[1] == 102);
}

void test_mhc4_mean_projection_and_broadcast(const fs::path& tmp) {
    const fs::path gguf_p = tmp / L"ds4_5120_r2.gguf";
    write_synth_cvec_gguf(gguf_p, 5120, 4, 36, true);

    Ds4CvecLoadOptions opt;
    opt.files.push_back(Ds4CvecFileSpec{gguf_p.string(), 1.0f});
    opt.layer_start = 4;
    opt.layer_end = 36;
    opt.mode = 0;  // project
    opt.dir = "per-layer";

    Ds4CvecHostData host;
    std::string err;
    CHECK(load_ds4_cvec_gguf(opt, 40u, 5120u, host, err));
    CHECK(host.loaded);
    CHECK(host.rank == 2);
    CHECK(host.first_layer == 4 && host.last_layer == 36);
    CHECK(std::fabs(host.scale2_ratio - 0.80f) < 1e-5f);
    CHECK(host.info_summary() == "project:4-36:r2");

    const float* d1 = host.dir1.data() + (size_t) 10u * 5120u;
    const float* d2 = host.dir2.data() + (size_t) 10u * 5120u;
    double n1 = 0.0, n2 = 0.0, dot12 = 0.0;
    for (int i = 0; i < 5120; ++i) {
        n1 += double(d1[i]) * d1[i];
        n2 += double(d2[i]) * d2[i];
        dot12 += double(d1[i]) * d2[i];
    }
    CHECK(std::fabs(n1 - 1.0) < 1e-5);
    CHECK(std::fabs(n2 - 1.0) < 1e-5);
    CHECK(std::fabs(dot12) < 1e-5);

    // 4 streams with distinct values: verify mean-based dot product and uniform 4-stream broadcast delta
    std::vector<float> orig(4 * 5120, 0.0f);
    for (int s = 0; s < 4; ++s) {
        for (int i = 0; i < 5120; ++i) {
            orig[static_cast<size_t>(s) * 5120 + i] = 0.1f * float(s + 1) * std::sin(float(i + 1) * 0.01f);
        }
    }
    // 1. Scale == 0 must be 0-ULP unchanged
    std::vector<float> zero_s = orig;
    apply_mhc4_cvec_cpu(zero_s.data(), 1u, 4u, 5120u, 0, d1, 1.0f, 0.0f, d2, 1.0f, 0.0f);
    CHECK(std::memcmp(zero_s.data(), orig.data(), orig.size() * sizeof(float)) == 0);

    // 2. Project with s1=1.0, s2=1.0: mean vector becomes orthogonal to BOTH d1 and d2, and delta is identical across all 4 streams
    std::vector<float> proj = orig;
    apply_mhc4_cvec_cpu(proj.data(), 1u, 4u, 5120u, 0, d1, 1.0f, 1.0f, d2, 1.0f, 1.0f);
    double mean_dot1 = 0.0, mean_dot2 = 0.0;
    double max_stream_diff = 0.0;
    for (int i = 0; i < 5120; ++i) {
        double m = 0.0;
        const float ref_delta = proj[i] - orig[i];
        for (int s = 0; s < 4; ++s) {
            const float cur_delta = proj[static_cast<size_t>(s) * 5120 + i] - orig[static_cast<size_t>(s) * 5120 + i];
            max_stream_diff = std::max(max_stream_diff, std::fabs(double(cur_delta) - double(ref_delta)));
            m += proj[static_cast<size_t>(s) * 5120 + i];
        }
        m *= 0.25;
        mean_dot1 += m * d1[i];
        mean_dot2 += m * d2[i];
    }
    CHECK(std::fabs(mean_dot1) < 1e-4);
    CHECK(std::fabs(mean_dot2) < 1e-4);
    CHECK(max_stream_diff < 1e-5);
}

struct MockTurnCheckpoint {
    bool valid = false;
    int32_t pos = 0;
    std::vector<int32_t> tokens;
    std::vector<uint8_t> dead;
    bool has_vl = false;
    uint32_t vl_token_count = 0;
    uint64_t vl_hash = 0;
    bool cvec_on = false;
    float cvec_scale1 = 0.0f;
    float cvec_scale2 = 0.0f;
};

void test_turn_checkpoint_cvec_key_matching() {
    // Direct matcher checks: OFF/ON polarity and scale1/scale2 matching when ON.
    CHECK(turn_checkpoint_cvec_matches(false, 0.0f, 0.0f, false, 0.0f, 0.0f));
    CHECK(turn_checkpoint_cvec_matches(false, 0.0f, 0.0f, false, 1.0f, 1.0f));
    CHECK(!turn_checkpoint_cvec_matches(false, 0.0f, 0.0f, true, 0.75f, 0.75f));
    CHECK(!turn_checkpoint_cvec_matches(true, 0.75f, 0.75f, false, 0.0f, 0.0f));
    CHECK(turn_checkpoint_cvec_matches(true, 0.75f, 0.60f, true, 0.75f, 0.60f));
    CHECK(!turn_checkpoint_cvec_matches(true, 0.75f, 0.60f, true, 0.80f, 0.60f));
    CHECK(!turn_checkpoint_cvec_matches(true, 0.75f, 0.60f, true, 0.75f, 0.55f));

    // Slot selection over 4 TurnCheckpoint slots with identical prefix tokens.
    const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60};
    const std::vector<uint8_t> dead(prompt.size(), 0u);

    auto make_cp = [&](int32_t pos, bool cv_on, float s1, float s2) {
        MockTurnCheckpoint cp{};
        cp.valid = true;
        cp.pos = pos;
        cp.tokens.assign(prompt.begin(), prompt.begin() + pos);
        cp.dead.assign(static_cast<size_t>(pos), 0u);
        cp.cvec_on = cv_on;
        cp.cvec_scale1 = cv_on ? s1 : 0.0f;
        cp.cvec_scale2 = cv_on ? s2 : 0.0f;
        return cp;
    };

    // Case 1: Only CVec-OFF checkpoint saved -> OFF hits, ON skips.
    MockTurnCheckpoint slots_off[4]{};
    slots_off[0] = make_cp(4, false, 0.0f, 0.0f);
    CHECK(select_best_turn_checkpoint_slot(slots_off, 4, prompt, dead, false, 0u, 0ull, false, 0.0f, 0.0f) == 0);
    CHECK(select_best_turn_checkpoint_slot(slots_off, 4, prompt, dead, false, 0u, 0ull, true, 0.75f, 0.75f) == -1);

    // Case 2: Only CVec-ON (s1=0.75, s2=0.60) saved -> exact ON hits, OFF skips, altered scale1/scale2 skip.
    MockTurnCheckpoint slots_on[4]{};
    slots_on[1] = make_cp(5, true, 0.75f, 0.60f);
    CHECK(select_best_turn_checkpoint_slot(slots_on, 4, prompt, dead, false, 0u, 0ull, true, 0.75f, 0.60f) == 1);
    CHECK(select_best_turn_checkpoint_slot(slots_on, 4, prompt, dead, false, 0u, 0ull, false, 0.0f, 0.0f) == -1);
    CHECK(select_best_turn_checkpoint_slot(slots_on, 4, prompt, dead, false, 0u, 0ull, true, 1.00f, 0.60f) == -1);
    CHECK(select_best_turn_checkpoint_slot(slots_on, 4, prompt, dead, false, 0u, 0ull, true, 0.75f, 0.75f) == -1);

    // Case 3: Mixed slots with longer mismatched CVec checkpoint vs shorter matching CVec checkpoint.
    MockTurnCheckpoint slots_mix[4]{};
    slots_mix[0] = make_cp(3, true, 0.75f, 0.60f);  // shorter, matches (0.75, 0.60)
    slots_mix[1] = make_cp(5, true, 1.25f, 1.00f);  // longer, different scale
    slots_mix[2] = make_cp(4, false, 0.0f, 0.0f);   // medium, OFF
    CHECK(select_best_turn_checkpoint_slot(slots_mix, 4, prompt, dead, false, 0u, 0ull, true, 0.75f, 0.60f) == 0);
    CHECK(select_best_turn_checkpoint_slot(slots_mix, 4, prompt, dead, false, 0u, 0ull, true, 1.25f, 1.00f) == 1);
    CHECK(select_best_turn_checkpoint_slot(slots_mix, 4, prompt, dead, false, 0u, 0ull, false, 0.0f, 0.0f) == 2);
    CHECK(select_best_turn_checkpoint_slot(slots_mix, 4, prompt, dead, false, 0u, 0ull, true, 0.50f, 0.50f) == -1);
}

}  // namespace

int main() {
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path(ec) / L"archi_ds4_cvec_test";
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    test_acvi_acvt_and_sink_roundtrip(tmp);
    test_mhc4_mean_projection_and_broadcast(tmp);
    test_turn_checkpoint_cvec_key_matching();
    fs::remove_all(tmp, ec);
    std::printf("[archi_ds4_cvec_test] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
