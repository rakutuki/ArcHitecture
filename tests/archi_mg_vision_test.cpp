// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_mg_vision_test.cpp - Deterministic unit & CPU-vs-SYCL parity tests for
// ArcHitecture-MG ViT-G/14 Vision encoder (muse-glimmer-1.5, use_ij_pos_encoding=true).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "architec_mg/mg_vision_config.hpp"
#include "../engine_mg/vision/mg_vision_encoder.hpp"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

struct WBuf {
    std::vector<uint8_t> b;
    void u32(uint32_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 4); }
    void u64(uint64_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 8); }
    void f32(float v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 4); }
    void str(const std::string& s) { u64(s.size()); b.insert(b.end(), s.begin(), s.end()); }
    void kv_str(const std::string& k, const std::string& v) { str(k); u32(8u); str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k); u32(4u); u32(v); }
    void kv_f32(const std::string& k, float v) { str(k); u32(6u); f32(v); }
    void kv_bool(const std::string& k, bool v) { str(k); u32(7u); b.push_back(v ? 1u : 0u); }
    void kv_f32_arr(const std::string& k, const std::vector<float>& vs) {
        str(k); u32(9u); u32(6u); u64(vs.size());
        for (float v : vs) f32(v);
    }
    void pad32() { while ((b.size() % 32u) != 0u) b.push_back(0u); }
};

float det_val(uint64_t seed, uint64_t idx, float scale) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + idx * 0xBF58476D1CE4E5B9ull + 0x94D049BB133111EBull;
    x ^= (x >> 30); x *= 0xBF58476D1CE4E5B9ull;
    x ^= (x >> 27); x *= 0x94D049BB133111EBull;
    x ^= (x >> 31);
    const double u = static_cast<double>(x & 0xFFFFFFull) / static_cast<double>(0x1000000ull);
    return static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(scale));
}

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t gtype = 0u;
    std::vector<uint8_t> data;
};

std::vector<uint8_t> pack_f32(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 4u);
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<uint8_t> pack_bf16(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 2u);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t h = archi_mg::vision::detail_mg_vit::f32_to_bf16_rne_host(v[i]);
        std::memcpy(out.data() + i * 2u, &h, 2u);
    }
    return out;
}

/// Build a miniature Muse Glimmer 1.5 mmproj-BF16 GGUF (4 layers, E=32, FF=64, H=2, P=4, merge=2, pos_grid=4, proj=64).
std::vector<uint8_t> build_synth_mg_mmproj() {
    const uint32_t P = 4u;
    const uint32_t E = 32u;
    const uint32_t FF = 64u;
    const uint32_t H = 2u;   // Hd = 16 (divisible by 4 -> 4 pairs per axis)
    const uint32_t L = 4u;   // Layers 0,1,2 = window_attention; Layer 3 = global full_attention
    const uint32_t PG = 4u;  // 4x4 pos grid (forces multiple sparse windows on 6x4 patch grid!)
    const uint32_t M = 2u;
    const uint32_t AD = 64u;
    const uint32_t PROJ = 64u;

    std::vector<TensorSpec> ts;
    auto add_1d = [&](const std::string& name, uint32_t n, uint64_t seed, float sc, float bias_add = 0.0f) {
        std::vector<float> v(n);
        for (uint32_t i = 0; i < n; ++i) v[i] = det_val(seed, i, sc) + bias_add;
        ts.push_back({name, {n}, archi_mg::kMgGgmlF32, pack_f32(v)});
    };
    auto add_2d_bf16 = [&](const std::string& name, uint32_t K, uint32_t N, uint64_t seed, float sc) {
        std::vector<float> v(static_cast<size_t>(N) * K);
        for (size_t i = 0; i < v.size(); ++i) v[i] = det_val(seed, i, sc);
        ts.push_back({name, {K, N}, archi_mg::kMgGgmlBF16, pack_bf16(v)});
    };

    // v.patch_embd.weight & .1 [P, P, 3, E] F32
    {
        const size_t n = static_cast<size_t>(P) * P * 3u * E;
        std::vector<float> w0(n), w1(n);
        for (size_t i = 0; i < n; ++i) {
            w0[i] = det_val(101, i, 0.08f);
            w1[i] = det_val(102, i, 0.08f);
        }
        ts.push_back({"v.patch_embd.weight", {P, P, 3u, E}, archi_mg::kMgGgmlF32, pack_f32(w0)});
        ts.push_back({"v.patch_embd.weight.1", {P, P, 3u, E}, archi_mg::kMgGgmlF32, pack_f32(w1)});
    }
    // v.position_embd.weight [E, PG*PG] F32
    {
        const size_t n = static_cast<size_t>(E) * PG * PG;
        std::vector<float> pos(n);
        for (size_t i = 0; i < n; ++i) pos[i] = det_val(103, i, 0.05f);
        ts.push_back({"v.position_embd.weight", {E, PG * PG}, archi_mg::kMgGgmlF32, pack_f32(pos)});
    }
    add_1d("v.pre_ln.weight", E, 104, 0.05f, 1.0f);
    add_1d("v.pre_ln.bias", E, 105, 0.02f);
    add_1d("v.post_ln.weight", E, 106, 0.05f, 1.0f);
    add_1d("v.post_ln.bias", E, 107, 0.02f);

    for (uint32_t il = 0u; il < L; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        const uint64_t s0 = 1000ull + il * 50ull;
        add_1d(p + "ln1.weight", E, s0 + 1, 0.05f, 1.0f);
        add_1d(p + "ln1.bias", E, s0 + 2, 0.02f);
        add_2d_bf16(p + "attn_q.weight", E, E, s0 + 3, 0.12f);
        add_1d(p + "attn_q.bias", E, s0 + 4, 0.02f);
        add_2d_bf16(p + "attn_k.weight", E, E, s0 + 5, 0.12f);
        add_1d(p + "attn_k.bias", E, s0 + 6, 0.02f);
        add_2d_bf16(p + "attn_v.weight", E, E, s0 + 7, 0.12f);
        add_1d(p + "attn_v.bias", E, s0 + 8, 0.02f);
        add_2d_bf16(p + "attn_out.weight", E, E, s0 + 9, 0.12f);
        add_1d(p + "attn_out.bias", E, s0 + 10, 0.02f);
        add_1d(p + "ln2.weight", E, s0 + 11, 0.05f, 1.0f);
        add_1d(p + "ln2.bias", E, s0 + 12, 0.02f);
        add_2d_bf16(p + "ffn_up.weight", E, FF, s0 + 13, 0.12f);
        add_1d(p + "ffn_up.bias", FF, s0 + 14, 0.02f);
        add_2d_bf16(p + "ffn_down.weight", FF, E, s0 + 15, 0.12f);
        add_1d(p + "ffn_down.bias", E, s0 + 16, 0.02f);
    }

    add_2d_bf16("mm.0.weight", E * M * M, AD, 5001, 0.08f);
    add_2d_bf16("mm.1.weight", AD, AD, 5002, 0.08f);
    add_2d_bf16("mm.2.weight", AD, PROJ, 5003, 0.08f);

    WBuf w;
    w.b.insert(w.b.end(), {'G', 'G', 'U', 'F'});
    w.u32(3u);
    w.u64(ts.size());
    w.u64(15u);
    w.kv_str("general.architecture", "clip");
    w.kv_str("general.type", "mmproj");
    w.kv_bool("clip.has_vision_encoder", true);
    w.kv_str("clip.vision.projector_type", "muse-glimmer-1.5");
    w.kv_u32("clip.vision.patch_size", P);
    w.kv_u32("clip.vision.spatial_merge_size", M);
    w.kv_u32("clip.vision.embedding_length", E);
    w.kv_u32("clip.vision.feed_forward_length", FF);
    w.kv_u32("clip.vision.block_count", L);
    w.kv_u32("clip.vision.attention.head_count", H);
    w.kv_u32("clip.vision.projection_dim", PROJ);
    w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    w.kv_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    w.kv_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    w.kv_bool("clip.vision.use_ij_pos_encoding", true);

    uint64_t off = 0u;
    for (const auto& t : ts) {
        w.str(t.name);
        w.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) w.u64(d);
        w.u32(t.gtype);
        w.u64(off);
        off = ((off + t.data.size() + 31ull) / 32ull) * 32ull;
    }
    w.pad32();
    const size_t data0 = w.b.size();
    uint64_t pos = 0u;
    for (const auto& t : ts) {
        while (w.b.size() - data0 < pos) w.b.push_back(0u);
        w.b.insert(w.b.end(), t.data.begin(), t.data.end());
        pos = ((pos + t.data.size() + 31ull) / 32ull) * 32ull;
    }
    while (w.b.size() - data0 < pos) w.b.push_back(0u);
    return w.b;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

} // namespace

int main() {
    using namespace archi_mg::vision;

    // 1. Grid planning tests (aspect-ratio preservation + max_tokens=4096 cap)
    {
        const auto g1 = plan_mg_image_grid(896u, 896u, 14u, 2u, 4096u);
        check(g1.out_w == 32u && g1.out_h == 32u && g1.n_out_tokens() == 1024u, "896x896 -> 32x32=1024 tokens");

        const auto g2 = plan_mg_image_grid(4000u, 3000u, 14u, 2u, 4096u);
        check(g2.n_out_tokens() <= 4096u && g2.out_w > g2.out_h, "4000x3000 capped <=4096 preserving landscape AR");

        const auto g3 = plan_mg_image_grid(1280u, 720u, 14u, 2u, 4096u);
        check(g3.target_w % 28u == 0u && g3.target_h % 28u == 0u, "1280x720 target aligned to 28px");
    }

    // 2. Global layer map verification (50 layers: every 4th [3,7,...,47] + last [49] = 13 global, 37 window)
    {
        MgVisionConfig cfg{};
        uint32_t n_glob = 0u, n_win = 0u;
        for (uint32_t il = 0u; il < 50u; ++il) {
            if (cfg.is_global_layer(il)) ++n_glob;
            else ++n_win;
        }
        check(n_glob == 13u && n_win == 37u, "50-layer ViT-G/14 has 13 global + 37 window layers");
        check(cfg.is_global_layer(3u) && cfg.is_global_layer(47u) && cfg.is_global_layer(49u), "global indices 3,47,49");
        check(!cfg.is_global_layer(0u) && !cfg.is_global_layer(48u), "window indices 0,48");
    }

    // 3. Synthetic non-square Muse Glimmer 1.5 mmproj CPU vs Xe2 SYCL GPU parity (both resident & streaming!)
    const auto tmp_gguf = std::filesystem::temp_directory_path() / "archi_mg_vision_synth_test.gguf";
    {
        const auto bytes = build_synth_mg_mmproj();
        std::ofstream ofs(tmp_gguf, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    // Non-square RGB test image (31x23 -> stretches to 24x16 -> 6x4 patches -> spans 2 sparse windows of 4x4!)
    const uint32_t img_w = 31u, img_h = 23u;
    std::vector<uint8_t> rgb(static_cast<size_t>(img_w) * img_h * 3u);
    for (uint32_t y = 0; y < img_h; ++y) {
        for (uint32_t x = 0; x < img_w; ++x) {
            const size_t i = (static_cast<size_t>(y) * img_w + x) * 3u;
            rgb[i + 0u] = static_cast<uint8_t>((x * 7u + y * 3u) & 0xFFu);
            rgb[i + 1u] = static_cast<uint8_t>((x * 5u + y * 11u + 40u) & 0xFFu);
            rgb[i + 2u] = static_cast<uint8_t>((x * 13u + y * 2u + 90u) & 0xFFu);
        }
    }

    try {
        auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
        sycl::queue q(dev, sycl::property::queue::in_order{});

        // 3a. Resident GPU mode vs CPU reference
        MgVisionEncoder enc;
        std::string err;
        check(enc.load(q, tmp_gguf.string(), err, /*force_streaming=*/false), "load synth mmproj (resident)");
        check(enc.config().use_ij_pos_encoding, "use_ij_pos_encoding=true detected");

        MgVisionEncodeResult cpu_res, gpu_res;
        check(enc.encode_rgb_cpu_ref(rgb.data(), img_w, img_h, 64u, cpu_res, err), "CPU ref encode");
        check(enc.encode_rgb(rgb.data(), img_w, img_h, 64u, gpu_res, err), "SYCL GPU encode (resident)");
        check(cpu_res.n_tokens == gpu_res.n_tokens && cpu_res.proj_dim == gpu_res.proj_dim, "output shape match");
        check(cpu_res.n_tokens == 12u && cpu_res.out_w == 4u && cpu_res.out_h == 3u, "non-square grid 4x3=12 tokens");

        double max_abs = 0.0;
        for (size_t i = 0; i < cpu_res.embeddings.size(); ++i) {
            const double d = std::fabs(static_cast<double>(cpu_res.embeddings[i]) - static_cast<double>(gpu_res.embeddings[i]));
            if (d > max_abs) max_abs = d;
        }
        const double cos_res = cosine_sim(cpu_res.embeddings, gpu_res.embeddings);
        std::fprintf(stderr, "[mg-vision-test] resident: tokens=%u (%ux%u) dim=%u cos=%.8f max_abs=%.6f gpu_ms=%.2f\n",
                     gpu_res.n_tokens, gpu_res.out_w, gpu_res.out_h, gpu_res.proj_dim, cos_res, max_abs, gpu_res.encode_ms);
        check(cos_res >= 0.9999 && max_abs < 2e-2, "resident GPU vs CPU parity >= 0.9999 cosine");

        // 3b. Layer-streaming GPU mode vs resident GPU mode
        MgVisionEncoder enc_stream;
        check(enc_stream.load(q, tmp_gguf.string(), err, /*force_streaming=*/true), "load synth mmproj (streaming)");
        check(!enc_stream.is_resident(), "streaming mode active");
        MgVisionEncodeResult stream_res;
        check(enc_stream.encode_rgb(rgb.data(), img_w, img_h, 64u, stream_res, err), "SYCL GPU encode (streaming)");
        const double cos_stream = cosine_sim(gpu_res.embeddings, stream_res.embeddings);
        std::fprintf(stderr, "[mg-vision-test] streaming vs resident cos=%.8f\n", cos_stream);
        check(cos_stream >= 0.999999, "streaming vs resident exact parity");
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[FAIL] SYCL exception: %s\n", ex.what());
        ++g_fail;
    }

    std::error_code ec;
    std::filesystem::remove(tmp_gguf, ec);

    if (g_fail == 0) {
        std::printf("[PASS] archi_mg_vision_test: ALL CHECKS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] archi_mg_vision_test: %d failures\n", g_fail);
    return 1;
}
