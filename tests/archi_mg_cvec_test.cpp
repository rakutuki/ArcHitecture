// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_mg_cvec_test.cpp - Phase MG-2 Dual-Mode ControlVector unit, Sandwich Post-Norm
// mathematical contract, Zero-Regraph dynamic switching, CVec OFF 0-ULP, and ACVI/ACVT tap parity test.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../engine_mg/core/mg_engine.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (cond) {                                                                   \
            ++g_pass;                                                                 \
        } else {                                                                      \
            ++g_fail;                                                                 \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", msg, __LINE__);             \
        }                                                                             \
    } while (0)

void put_u32(std::vector<uint8_t>& b, uint32_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 4); }
void put_u64(std::vector<uint8_t>& b, uint64_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 8); }
void put_f32(std::vector<uint8_t>& b, float v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 4); }
void put_str(std::vector<uint8_t>& b, const std::string& s) { put_u64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }
void put_kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) { put_str(b, k); put_u32(b, 8u); put_str(b, v); }
void put_kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) { put_str(b, k); put_u32(b, 4u); put_u32(b, v); }
void put_kv_f32(std::vector<uint8_t>& b, const std::string& k, float v) { put_str(b, k); put_u32(b, 6u); put_f32(b, v); }
void put_kv_f32_arr(std::vector<uint8_t>& b, const std::string& k, const std::vector<float>& vals) {
    put_str(b, k); put_u32(b, 9u); put_u32(b, 6u); put_u64(b, vals.size());
    for (float v : vals) put_f32(b, v);
}

struct TensorRec {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t gtype;
    std::vector<uint8_t> bytes;
};

std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 4u);
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

bool write_gguf_file(const std::filesystem::path& p, uint64_t n_kv,
                     const std::vector<uint8_t>& kv_bytes, const std::vector<TensorRec>& tensors) {
    std::vector<uint8_t> hdr;
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    put_u32(hdr, 3u);
    put_u64(hdr, tensors.size());
    put_u64(hdr, n_kv);
    hdr.insert(hdr.end(), kv_bytes.begin(), kv_bytes.end());

    std::vector<uint8_t> data;
    for (const auto& t : tensors) {
        const uint64_t off = data.size();
        put_str(hdr, t.name);
        put_u32(hdr, static_cast<uint32_t>(t.ne.size()));
        for (uint64_t d : t.ne) put_u64(hdr, d);
        put_u32(hdr, t.gtype);
        put_u64(hdr, off);
        data.insert(data.end(), t.bytes.begin(), t.bytes.end());
        while (data.size() % 32u != 0u) data.push_back(0u);
    }
    while (hdr.size() % 32u != 0u) hdr.push_back(0u);
    hdr.insert(hdr.end(), data.begin(), data.end());

    std::ofstream f(p, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    return static_cast<bool>(f);
}

/// Builds a tiny deterministic 4-layer Muse Glimmer GGUF (D=128, FF=256, H=4, HKV=2, HD=32, V=64).
bool build_synth_mg_model(const std::filesystem::path& p) {
    const uint32_t L = 4u, D = 128u, FF = 256u, H = 4u, HKV = 2u, HD = 32u, QD = H * HD, KVD = HKV * HD, V = 64u;
    std::vector<uint8_t> kv;
    uint64_t n_kv = 0u;
    auto add_s = [&](const std::string& k, const std::string& v) { put_kv_str(kv, k, v); ++n_kv; };
    auto add_u = [&](const std::string& k, uint32_t v) { put_kv_u32(kv, k, v); ++n_kv; };
    auto add_f = [&](const std::string& k, float v) { put_kv_f32(kv, k, v); ++n_kv; };

    add_s("general.architecture", "muse-glimmer");
    add_u("general.alignment", 32u);
    add_u("muse-glimmer.block_count", L);
    add_u("muse-glimmer.embedding_length", D);
    add_u("muse-glimmer.feed_forward_length", FF);
    add_u("muse-glimmer.attention.head_count", H);
    add_u("muse-glimmer.attention.head_count_kv", HKV);
    add_u("muse-glimmer.attention.key_length", HD);
    add_u("muse-glimmer.attention.value_length", HD);
    add_u("muse-glimmer.attention.sliding_window", 8u);
    add_u("muse-glimmer.context_length", 128u);
    add_f("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    add_f("muse-glimmer.rope.freq_base", 500000.0f);
    add_f("muse-glimmer.final_logit_softcapping", 20.0f);
    add_f("muse-glimmer.logit_scale", 0.196116135f);
    add_u("tokenizer.ggml.bos_token_id", 1u);
    add_u("tokenizer.ggml.eos_token_id", 2u);
    add_u("tokenizer.ggml.eot_token_id", 3u);

    auto make_mat = [](uint32_t K, uint32_t N, float seed) {
        std::vector<float> w(static_cast<size_t>(N) * K);
        for (size_t i = 0; i < w.size(); ++i) w[i] = 0.04f * std::sin(seed + static_cast<float>(i) * 0.137f);
        return f32_bytes(w);
    };
    auto make_norm = [](uint32_t n, float base) {
        std::vector<float> w(n);
        for (uint32_t i = 0; i < n; ++i) w[i] = base + 0.02f * std::cos(static_cast<float>(i) * 0.21f);
        return f32_bytes(w);
    };

    std::vector<TensorRec> ts;
    ts.push_back({"token_embd.weight", {D, V}, 0u, make_mat(D, V, 0.3f)});
    ts.push_back({"output_norm.weight", {D}, 0u, make_norm(D, 1.0f)});
    ts.push_back({"output.weight", {D, V}, 0u, make_mat(D, V, 1.1f)});

    for (uint32_t il = 0u; il < L; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        const float s = 2.0f + static_cast<float>(il) * 3.1f;
        ts.push_back({pfx + "attn_norm.weight", {D}, 0u, make_norm(D, 1.0f)});
        ts.push_back({pfx + "post_attention_norm.weight", {D}, 0u, make_norm(D, 1.0f)});
        ts.push_back({pfx + "attn_q_norm.weight", {HD}, 0u, std::vector<uint8_t>(f32_bytes(std::vector<float>(HD, 3.87f)))});
        ts.push_back({pfx + "attn_k_norm.weight", {HD}, 0u, std::vector<uint8_t>(f32_bytes(std::vector<float>(HD, 1.0f)))});
        ts.push_back({pfx + "ffn_norm.weight", {D}, 0u, make_norm(D, 1.0f)});
        ts.push_back({pfx + "post_ffw_norm.weight", {D}, 0u, make_norm(D, 1.0f)});

        ts.push_back({pfx + "attn_q.weight", {D, QD}, 0u, make_mat(D, QD, s + 0.1f)});
        ts.push_back({pfx + "attn_k.weight", {D, KVD}, 0u, make_mat(D, KVD, s + 0.2f)});
        ts.push_back({pfx + "attn_v.weight", {D, KVD}, 0u, make_mat(D, KVD, s + 0.3f)});
        ts.push_back({pfx + "attn_gate.weight", {D, QD}, 0u, make_mat(D, QD, s + 0.4f)});
        ts.push_back({pfx + "attn_output.weight", {QD, D}, 0u, make_mat(QD, D, s + 0.5f)});
        ts.push_back({pfx + "ffn_gate.weight", {D, FF}, 0u, make_mat(D, FF, s + 0.6f)});
        ts.push_back({pfx + "ffn_up.weight", {D, FF}, 0u, make_mat(D, FF, s + 0.7f)});
        ts.push_back({pfx + "ffn_down.weight", {FF, D}, 0u, make_mat(FF, D, s + 0.8f)});
    }
    return write_gguf_file(p, n_kv, kv, ts);
}

bool build_synth_cvec_gguf(const std::filesystem::path& p, uint32_t L, uint32_t D, uint32_t rank,
                           const std::string& mode, const std::string& target) {
    std::vector<uint8_t> kv;
    uint64_t n_kv = 0u;
    put_kv_str(kv, "general.architecture", "controlvector"); ++n_kv;
    put_kv_u32(kv, "general.alignment", 32u); ++n_kv;
    put_kv_str(kv, "cvec.mode", mode); ++n_kv;
    put_kv_str(kv, "cvec.apply_target", target); ++n_kv;
    put_kv_u32(kv, "cvec.layer_start", 1u); ++n_kv;
    put_kv_u32(kv, "cvec.layer_end", L - 1u); ++n_kv;
    put_kv_f32(kv, "cvec.recommended_scale", 1.0f); ++n_kv;
    put_kv_f32_arr(kv, "cvec.s_attn", std::vector<float>(L, 1.0f)); ++n_kv;
    put_kv_f32_arr(kv, "cvec.s_ffn", std::vector<float>(L, 1.0f)); ++n_kv;
    put_kv_f32_arr(kv, "cvec.s_block", std::vector<float>(L, 1.0f)); ++n_kv;
    put_kv_f32_arr(kv, "cvec.sigma_ref", std::vector<float>(L, 1.25f)); ++n_kv;

    std::vector<TensorRec> ts;
    for (uint32_t r = 0u; r < rank; ++r) {
        const std::string pfx = (r == 0u) ? "direction." : ("direction" + std::to_string(r + 1u) + ".");
        for (uint32_t l = 1u; l < L; ++l) {
            std::vector<float> v(D);
            for (uint32_t d = 0u; d < D; ++d) {
                v[d] = std::sin(static_cast<float>((r + 1u) * 19u + l * 7u + d) * 0.23f);
            }
            ts.push_back({pfx + std::to_string(l), {D}, 0u, f32_bytes(v)});
        }
    }
    return write_gguf_file(p, n_kv, kv, ts);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = (std::max)(mx, std::fabs(a[i] - b[i]));
    return mx;
}

} // namespace

int main() {
    using namespace archi_mg;
    const auto tmp = std::filesystem::temp_directory_path() / "archi_mg_cvec_test_tmp";
    std::filesystem::create_directories(tmp);

    const auto model_p = tmp / "synth_mg4.gguf";
    const auto cvec_proj_p = tmp / "synth_cvec_proj_r3.gguf";
    const auto cvec_add_p = tmp / "synth_cvec_add.gguf";
    CHECK(build_synth_mg_model(model_p), "build synthetic 4-layer MG GGUF");
    CHECK(build_synth_cvec_gguf(cvec_proj_p, 4u, 128u, 3u, "project_orth", "branch_writes"), "build synthetic Rank-3 ProjectOrth GGUF");
    CHECK(build_synth_cvec_gguf(cvec_add_p, 4u, 128u, 1u, "additive_rms", "block_end"), "build synthetic AdditiveRms GGUF");

    // 1. Sandwich Post-Norm branch-write orthogonality unit test (direct kernel vs CPU)
    {
        auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
        sycl::queue q(dev, sycl::property::queue::in_order{});

        const uint32_t T = 2u, D = 128u, L = 4u;
        cvec::MgCvecHostData host;
        cvec::MgCvecLoadOptions opt{};
        opt.path = cvec_proj_p.string();
        std::string err;
        CHECK(cvec::load_mg_cvec_gguf(opt, L, D, host, err), "load Rank-3 ProjectOrth GGUF");
        CHECK(host.rank == 3u, "host rank == 3");
        CHECK(host.apply_target == cvec::MgCvecApplyTarget::BranchWrites, "host target == BranchWrites");

        // Verify FP64 MGS orthonormality across Rank-3 directions at layer 2
        double max_orth = 0.0;
        for (uint32_t i = 0u; i < 3u; ++i) {
            for (uint32_t j = 0u; j < 3u; ++j) {
                double dot = 0.0;
                for (uint32_t d = 0u; d < D; ++d) {
                    dot += static_cast<double>(host.dirs[i][2u * D + d]) * static_cast<double>(host.dirs[j][2u * D + d]);
                }
                const double expect = (i == j) ? 1.0 : 0.0;
                max_orth = (std::max)(max_orth, std::fabs(dot - expect));
            }
        }
        CHECK(max_orth < 1e-6, "Rank-3 MGS orthonormality < 1e-6");

        kernels::MgCvecDeviceState dev_cvec;
        CHECK(dev_cvec.init(q, L, D, err), "MgCvecDeviceState init");
        CHECK(dev_cvec.upload_directions(q, host, err), "MgCvecDeviceState upload Rank-3");

        std::vector<float> br(T * D), w(D), res0(T * D, 0.0f);
        for (size_t i = 0; i < br.size(); ++i) br[i] = std::sin(static_cast<float>(i) * 0.17f);
        for (uint32_t d = 0; d < D; ++d) w[d] = 1.0f + 0.05f * std::cos(static_cast<float>(d));

        // Because initial residual == 0, after branch_writes ProjectOrth the output residual IS the projected post-norm branch write!
        std::vector<float> res_cpu = res0;
        std::array<const float*, cvec::kMaxRank> dirs{};
        std::array<float, cvec::kMaxRank> es{};
        for (uint32_t r = 0u; r < 3u; ++r) { dirs[r] = host.dirs[r].data() + 2u * D; es[r] = 1.0f; }
        cvec::mg_post_rmsnorm_cvec_residual_add_cpu(
            br.data(), w.data(), res_cpu.data(), T, D, 1e-8f,
            MgCvecMode::ProjectOrth, cvec::MgCvecApplyTarget::BranchWrites, false, 3u, dirs, es, es, 1.25f);

        // Verify post-norm branch write is strictly orthogonal to all 3 directions (zero post-norm attenuation!)
        double max_proj_leak = 0.0;
        for (uint32_t r = 0u; r < 3u; ++r) {
            double dot = 0.0;
            for (uint32_t d = 0u; d < D; ++d) dot += static_cast<double>(res_cpu[d]) * static_cast<double>(dirs[r][d]);
            max_proj_leak = (std::max)(max_proj_leak, std::fabs(dot));
        }
        CHECK(max_proj_leak < 1e-5, "Post-Norm branch write strictly orthogonal to Rank-3 subspace (<1e-5)");

        float* d_br = sycl::malloc_device<float>(T * D, q);
        float* d_w  = sycl::malloc_device<float>(D, q);
        float* d_r  = sycl::malloc_device<float>(T * D, q);
        q.memcpy(d_br, br.data(), T * D * sizeof(float));
        q.memcpy(d_w, w.data(), D * sizeof(float));
        q.memcpy(d_r, res0.data(), T * D * sizeof(float));
        kernels::launch_mg_post_rmsnorm_cvec_residual_add(q, d_br, d_w, d_r, dev_cvec.device_ctrl(), T, D, 2u, false, 1e-8f);
        std::vector<float> res_gpu(T * D);
        q.memcpy(res_gpu.data(), d_r, T * D * sizeof(float)).wait();
        const float err_bw = max_abs_diff(res_cpu, res_gpu);
        CHECK(err_bw < 1e-5f, "GPU vs CPU parity for BranchWrites ProjectOrth Rank-3 (<1e-5)");

        // Switch dynamically to AdditiveRms on layer 2 (is_ffn=true)
        dev_cvec.set_dynamic_control(q, MgCvecMode::AdditiveRms, 0.5f, 1u, 3u, cvec::MgCvecApplyTarget::BlockEnd);
        std::vector<float> res_add_cpu(T * D), res_add_gpu(T * D);
        for (size_t i = 0; i < res_add_cpu.size(); ++i) res_add_cpu[i] = 0.3f * std::cos(static_cast<float>(i) * 0.11f);
        q.memcpy(d_r, res_add_cpu.data(), T * D * sizeof(float));
        std::array<float, cvec::kMaxRank> es_add{0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f};
        cvec::mg_post_rmsnorm_cvec_residual_add_cpu(
            br.data(), w.data(), res_add_cpu.data(), T, D, 1e-8f,
            MgCvecMode::AdditiveRms, cvec::MgCvecApplyTarget::BlockEnd, true, 3u, dirs, es_add, es_add, 1.25f);
        kernels::launch_mg_post_rmsnorm_cvec_residual_add(q, d_br, d_w, d_r, dev_cvec.device_ctrl(), T, D, 2u, true, 1e-8f);
        q.memcpy(res_add_gpu.data(), d_r, T * D * sizeof(float)).wait();
        const float err_add = max_abs_diff(res_add_cpu, res_add_gpu);
        CHECK(err_add < 1e-5f, "GPU vs CPU parity for post-FFW AdditiveRms (<1e-5)");

        sycl::free(d_br, q); sycl::free(d_w, q); sycl::free(d_r, q);
        dev_cvec.release(q);
    }

    // 2. End-to-end MgEngine: CVec OFF 0-ULP, Zero-Regraph dynamic switching, CPU/GPU parity, and ACVI/ACVT tap
    {
        MgEngineConfig cfg{};
        cfg.model_path = model_p.string();
        cfg.max_ctx = 64u;
        cfg.prefill_chunk = 8u;
        cfg.use_graph = true;
        cfg.enable_eviction_guard = false;

        MgEngine eng;
        std::string err;
        CHECK(eng.load(cfg, err), "MgEngine load synthetic 4-layer model");

        const std::vector<int32_t> prompt = {1, 5, 11, 17, 23, 29};
        std::vector<float> logits_base_pf, logits_base_dec;
        CHECK(eng.forward_prefill(prompt, logits_base_pf, err), "baseline prefill (CVec unloaded)");
        CHECK(eng.forward_decode_one(31, logits_base_dec, err), "baseline decode step 1 (records graph)");
        const uint32_t rec_after_base = eng.graph_record_count();
        CHECK(rec_after_base == 1u, "decode graph recorded exactly once");
        CHECK(eng.last_decode_used_graph(), "baseline decode used SYCL Graph");

        // Load CVec (ProjectOrth Rank-3) -> must NOT re-record graph!
        cvec::MgCvecLoadOptions copts{};
        copts.path = cvec_proj_p.string();
        CHECK(eng.load_cvec(copts, err), "MgEngine load_cvec Rank-3 ProjectOrth");

        // Turn CVec OFF dynamically -> MUST match unloaded baseline 0-ULP bit-for-bit AND graph_record_count == 1!
        CHECK(eng.set_cvec_control(MgCvecMode::Off, 0.0f, 1u, 3u), "dynamic switch -> Off");
        eng.reset_kv();
        std::vector<float> logits_off_pf, logits_off_dec;
        CHECK(eng.forward_prefill(prompt, logits_off_pf, err), "CVec OFF prefill");
        CHECK(eng.forward_decode_one(31, logits_off_dec, err), "CVec OFF decode");
        CHECK(eng.graph_record_count() == 1u, "Zero-Regraph invariant after load_cvec + Off");
        CHECK(std::memcmp(logits_base_pf.data(), logits_off_pf.data(), logits_base_pf.size() * sizeof(float)) == 0,
              "CVec OFF prefill logits 0-ULP bit-identical to unloaded baseline");
        CHECK(std::memcmp(logits_base_dec.data(), logits_off_dec.data(), logits_base_dec.size() * sizeof(float)) == 0,
              "CVec OFF decode logits 0-ULP bit-identical to unloaded baseline");

        // Switch dynamically to ProjectOrth BranchWrites -> graph_record_count STILL 1, matches CPU reference!
        CHECK(eng.set_cvec_control(MgCvecMode::ProjectOrth, 1.0f, 1u, 3u, cvec::MgCvecApplyTarget::BranchWrites),
              "dynamic switch -> ProjectOrth BranchWrites");
        eng.reset_kv();
        std::vector<float> logits_po_pf, logits_po_dec, logits_po_cpu;
        CHECK(eng.forward_prefill(prompt, logits_po_pf, err), "ProjectOrth prefill");
        CHECK(eng.forward_decode_one(31, logits_po_dec, err), "ProjectOrth decode");
        CHECK(eng.graph_record_count() == 1u, "Zero-Regraph invariant after dynamic switch to ProjectOrth");
        CHECK(max_abs_diff(logits_base_dec, logits_po_dec) > 1e-4f, "ProjectOrth actually steers decode logits");

        std::vector<int32_t> full_seq = prompt;
        full_seq.push_back(31);
        CHECK(eng.forward_cpu_reference(full_seq, logits_po_cpu, err), "CPU ref ProjectOrth");
        CHECK(max_abs_diff(logits_po_cpu, logits_po_dec) < 2e-4f, "ProjectOrth E2E GPU vs CPU parity (<2e-4)");

        // Switch dynamically to AdditiveRms BlockEnd -> graph_record_count STILL 1, matches CPU reference!
        CHECK(eng.set_cvec_control(MgCvecMode::AdditiveRms, 0.45f, 1u, 3u, cvec::MgCvecApplyTarget::BlockEnd),
              "dynamic switch -> AdditiveRms BlockEnd");
        eng.reset_kv();
        std::vector<float> logits_ar_pf, logits_ar_dec, logits_ar_cpu;
        CHECK(eng.forward_prefill(prompt, logits_ar_pf, err), "AdditiveRms prefill");
        CHECK(eng.forward_decode_one(31, logits_ar_dec, err), "AdditiveRms decode");
        CHECK(eng.graph_record_count() == 1u, "Zero-Regraph invariant after dynamic switch to AdditiveRms");
        CHECK(eng.forward_cpu_reference(full_seq, logits_ar_cpu, err), "CPU ref AdditiveRms");
        CHECK(max_abs_diff(logits_ar_cpu, logits_ar_dec) < 2e-4f, "AdditiveRms E2E GPU vs CPU parity (<2e-4)");

        // Test ACVI -> ACVT tap collection (Pass-1 unsteered vs Pass-2 steered --cvec-tap-with-cvec)
        const auto acvi_p = tmp / "tap_in.acvi";
        const auto acvt_p1 = tmp / "tap_out_p1.acvt";
        const auto acvt_p2 = tmp / "tap_out_p2.acvt";
        const auto acvt_te = tmp / "tap_out_think.acvt";
        cvec::MgAcviFile acvi;
        acvi.max_probe_tokens = 4u;
        acvi.samples.push_back({{1, 5, 11, 17}});
        acvi.samples.push_back({{1, 7, 13, 19, 23}});
        CHECK(cvec::write_acvi(acvi_p.string(), acvi, err), "write ACVI");

        CHECK(eng.collect_tap_acvi(acvi_p.string(), acvt_p1.string(), MgCvecTapKind::PromptEnd, false, {}, 8u, err),
              "collect_tap_acvi PromptEnd Pass-1");
        CHECK(eng.collect_tap_acvi(acvi_p.string(), acvt_p2.string(), MgCvecTapKind::PromptEnd, true, {}, 8u, err),
              "collect_tap_acvi PromptEnd Pass-2 (--cvec-tap-with-cvec)");
        CHECK(eng.collect_tap_acvi(acvi_p.string(), acvt_te.string(), MgCvecTapKind::ThinkEnd, false, {3}, 4u, err),
              "collect_tap_acvi ThinkEnd rollout");

        cvec::MgAcvtFile f1, f2, f3;
        CHECK(cvec::read_acvt(acvt_p1.string(), f1, err), "read ACVT Pass-1");
        CHECK(cvec::read_acvt(acvt_p2.string(), f2, err), "read ACVT Pass-2");
        CHECK(cvec::read_acvt(acvt_te.string(), f3, err), "read ACVT ThinkEnd");
        CHECK(f1.hdr.n_samples == 2u && f1.hdr.n_layers == 4u && f1.hdr.n_embd == 128u, "ACVT header dims valid");
        CHECK((f2.hdr.flags & cvec::kFlagTapSteered) != 0u, "ACVT Pass-2 steered flag set");
        CHECK((f3.hdr.flags & cvec::kFlagTapThinkEnd) != 0u, "ACVT ThinkEnd flag set");
        // Under AdditiveRms on L1..3, layer 0 is unsteered (identical) while layer 1..3 differ between tap_with_cvec=false/true
        float diff_l0 = 0.0f, diff_l2 = 0.0f;
        for (uint32_t d = 0u; d < 128u; ++d) {
            diff_l0 = (std::max)(diff_l0, std::fabs(f1.samples[0].residuals[d] - f2.samples[0].residuals[d]));
            diff_l2 = (std::max)(diff_l2, std::fabs(f1.samples[0].residuals[2u * 128u + d] - f2.samples[0].residuals[2u * 128u + d]));
        }
        CHECK(diff_l0 == 0.0f, "Pass-1 vs Pass-2 layer 0 identical (outside active range)");
        CHECK(diff_l2 > 1e-3f, "Pass-1 vs Pass-2 layer 2 reflects AdditiveRms steering");
    }

    std::filesystem::remove_all(tmp);
    std::printf("[archi_mg_cvec_test] pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
