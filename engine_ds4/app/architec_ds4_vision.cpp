// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_ds4/app/architec_ds4_vision.cpp - Pure-CPU resident vision encoder binary for DeepSeek-V4.1-Flash ("deepseek41v").
// Completely isolated from engine/app/vision_main.cpp (architec-vision.exe remains 0 lines changed).
// Reuses archi_vision_kernels (3-ISA AVX-512 / AVX-VNNI / AVX2 runtime dispatch, 0 B VRAM) and speaks the
// ResidentVision ENC/OK/QUIT .sve line protocol.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "ds4/vision/deepseek41_vit_b70.hpp"
#include "runtime/eviction_guard_b70.hpp"

namespace {

constexpr const char* kVersion = "architec-ds4-vision-1.0.0";

void usage() {
    std::fprintf(stderr,
                 "usage: architec-ds4-vision --mmproj FILE [--model FILE] [--threads N] [--max-tokens N]\n"
                 "                           [--min-tokens N] [--selftest] [--version]\n");
}

bool parse_int(const char* s, int lo, int hi, int& out) {
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (!s || !s[0] || *end || v < lo || v > hi) return false;
    out = (int)v;
    return true;
}

// ---- Minimal synthetic deepseek41v GGUF builder (BF16 and Q8_0 variants) for --selftest ----
namespace ds4_synth {

struct WBuf {
    std::vector<uint8_t> b;
    void u32(uint32_t v) { const auto* p = (const uint8_t*)&v; b.insert(b.end(), p, p + 4); }
    void u64(uint64_t v) { const auto* p = (const uint8_t*)&v; b.insert(b.end(), p, p + 8); }
    void f32(float v) { const auto* p = (const uint8_t*)&v; b.insert(b.end(), p, p + 4); }
    void str(const std::string& s) { u64(s.size()); b.insert(b.end(), s.begin(), s.end()); }
    void kv_str(const std::string& k, const std::string& v) { str(k); u32(8); str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k); u32(4); u32(v); }
    void kv_f32(const std::string& k, float v) { str(k); u32(6); f32(v); }
    void kv_bool(const std::string& k, bool v) { str(k); u32(7); b.push_back(v ? 1u : 0u); }
    void kv_f32_arr(const std::string& k, const std::vector<float>& vs) {
        str(k); u32(9); u32(6); u64(vs.size());
        for (float v : vs) f32(v);
    }
    void pad32() { while (b.size() % 32u) b.push_back(0u); }
};

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    std::vector<uint8_t> data;
};

inline float det_val(uint64_t seed, uint64_t idx, float scale) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + idx * 0xBF58476D1CE4E5B9ull + 0x94D049BB133111EBull;
    x ^= (x >> 30); x *= 0xBF58476D1CE4E5B9ull;
    x ^= (x >> 27); x *= 0x94D049BB133111EBull;
    x ^= (x >> 31);
    const double u = (double)(x & 0xFFFFFFull) / (double)0x1000000ull; // [0, 1)
    return (float)((u * 2.0 - 1.0) * (double)scale);
}

inline uint16_t f32_to_f16_simple(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

inline std::vector<uint8_t> pack_f32(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 4u);
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

inline std::vector<uint8_t> pack_bf16(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 2u);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t h = archi_own::ds4_vision::f32_to_bf16_rne(v[i]);
        std::memcpy(&out[i * 2u], &h, 2);
    }
    return out;
}

inline std::vector<uint8_t> pack_q8_0(const std::vector<float>& v) {
    const size_t nb = v.size() / 32u;
    std::vector<uint8_t> out(nb * 34u, 0u);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(v[b * 32u + j]));
        const float d = amax / 127.0f;
        const uint16_t d16 = f32_to_f16_simple(d);
        const float d32 = archi::vision::fp16_to_fp32(d16);
        std::memcpy(&out[b * 34u], &d16, 2);
        for (size_t j = 0; j < 32u; ++j) {
            int q = (d32 > 0.0f) ? (int)std::lrint(v[b * 32u + j] / d32) : 0;
            q = std::max(-127, std::min(127, q));
            out[b * 34u + 2u + j] = (uint8_t)(int8_t)q;
        }
    }
    return out;
}

struct SynthCfg {
    int patch = 4;
    int scale = 3;
    int embd = 32;
    int ffn = 64;
    int n_layer = 2;
    int n_head = 2; // d_head = 16 (% 4 == 0)
    int proj = 64;
    int min_pixels = 16 * 16;
};

inline std::vector<uint8_t> build_gguf(const SynthCfg& c, bool quant_q8) {
    std::vector<TensorSpec> ts;
    auto add_1d = [&](const std::string& name, int n, uint64_t seed, float sc, float bias_add = 0.0f) {
        std::vector<float> v((size_t)n);
        for (int i = 0; i < n; ++i) v[(size_t)i] = det_val(seed, (uint64_t)i, sc) + bias_add;
        ts.push_back({name, {(uint64_t)n}, 0u, pack_f32(v)});
    };
    auto add_2d = [&](const std::string& name, int in_d, int out_d, uint64_t seed, float sc) {
        std::vector<float> v((size_t)in_d * (size_t)out_d);
        for (size_t i = 0; i < v.size(); ++i) {
            // Round through BF16 so BF16 and Q8_0 share the exact same underlying BF16 source weights.
            v[i] = archi_own::ds4_vision::bf16_to_f32(
                archi_own::ds4_vision::f32_to_bf16_rne(det_val(seed, (uint64_t)i, sc)));
        }
        if (quant_q8) ts.push_back({name, {(uint64_t)in_d, (uint64_t)out_d}, 8u, pack_q8_0(v)});
        else ts.push_back({name, {(uint64_t)in_d, (uint64_t)out_d}, 30u, pack_bf16(v)});
    };

    // v.patch_embd.weight [P, P, 3, E] (F32) + bias [E]
    {
        const size_t n = (size_t)c.patch * (size_t)c.patch * 3u * (size_t)c.embd;
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = det_val(101, (uint64_t)i, 0.15f);
        ts.push_back({"v.patch_embd.weight",
                      {(uint64_t)c.patch, (uint64_t)c.patch, 3u, (uint64_t)c.embd},
                      0u, pack_f32(v)});
        add_1d("v.patch_embd.bias", c.embd, 102, 0.05f);
    }

    for (int il = 0; il < c.n_layer; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        const uint64_t s0 = 1000ull + (uint64_t)il * 100ull;
        add_1d(b + "ln1.weight", c.embd, s0 + 1, 0.05f, 1.0f);
        add_2d(b + "attn_qkv.weight", c.embd, 3 * c.embd, s0 + 2, 0.12f);
        add_1d(b + "attn_qkv.bias", 3 * c.embd, s0 + 3, 0.03f);
        add_2d(b + "attn_out.weight", c.embd, c.embd, s0 + 4, 0.12f);
        add_1d(b + "attn_out.bias", c.embd, s0 + 5, 0.03f);
        add_1d(b + "ln2.weight", c.embd, s0 + 6, 0.05f, 1.0f);
        add_2d(b + "ffn_gate.weight", c.embd, c.ffn, s0 + 7, 0.12f);
        add_2d(b + "ffn_up.weight", c.embd, c.ffn, s0 + 8, 0.12f);
        add_2d(b + "ffn_down.weight", c.ffn, c.embd, s0 + 9, 0.12f);
    }
    add_1d("v.post_ln.weight", c.embd, 5001, 0.05f, 1.0f);
    const int align_in = c.embd * c.scale * c.scale;
    add_2d("mm.1.weight", align_in, c.proj, 5002, 0.08f);
    add_1d("mm.1.bias", c.proj, 5003, 0.03f);
    add_2d("mm.2.weight", c.proj, c.proj, 5004, 0.08f);
    add_1d("mm.2.bias", c.proj, 5005, 0.03f);
    add_1d("v.token_embd.img_start", c.proj, 5006, 0.25f);
    add_1d("v.token_embd.img_end", c.proj, 5007, 0.25f);
    add_1d("v.image_newline", c.proj, 5008, 0.25f);

    WBuf w;
    w.b.insert(w.b.end(), {'G', 'G', 'U', 'F'});
    w.u32(3u);
    w.u64(ts.size());
    w.u64(15u);
    w.kv_str("general.architecture", "clip");
    w.kv_str("general.type", "mmproj");
    w.kv_bool("clip.has_vision_encoder", true);
    w.kv_str("clip.projector_type", "deepseek41v");
    w.kv_u32("clip.vision.patch_size", (uint32_t)c.patch);
    w.kv_u32("clip.vision.embedding_length", (uint32_t)c.embd);
    w.kv_u32("clip.vision.feed_forward_length", (uint32_t)c.ffn);
    w.kv_u32("clip.vision.block_count", (uint32_t)c.n_layer);
    w.kv_u32("clip.vision.attention.head_count", (uint32_t)c.n_head);
    w.kv_u32("clip.vision.projection_dim", (uint32_t)c.proj);
    w.kv_u32("clip.vision.projector.scale_factor", (uint32_t)c.scale);
    w.kv_u32("clip.vision.image_min_pixels", (uint32_t)c.min_pixels);
    w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    w.kv_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    w.kv_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

    uint64_t off = 0;
    for (const auto& t : ts) {
        w.str(t.name);
        w.u32((uint32_t)t.dims.size());
        for (uint64_t d : t.dims) w.u64(d);
        w.u32(t.type);
        w.u64(off);
        off = ((off + t.data.size() + 31ull) / 32ull) * 32ull;
    }
    w.pad32();
    const size_t data0 = w.b.size();
    uint64_t pos = 0;
    for (const auto& t : ts) {
        while (w.b.size() - data0 < pos) w.b.push_back(0u);
        w.b.insert(w.b.end(), t.data.begin(), t.data.end());
        pos = ((pos + t.data.size() + 31ull) / 32ull) * 32ull;
    }
    while (w.b.size() - data0 < pos) w.b.push_back(0u);
    return w.b;
}

inline bool write_bytes(const std::string& p, const std::vector<uint8_t>& data) {
    std::FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    return std::fclose(f) == 0 && ok;
}

inline double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

} // namespace ds4_synth

int run_selftest() {
    namespace fs = std::filesystem;
    using namespace archi_own::ds4_vision;

    // 1. Grid planning unit checks (official image_processor.py parity)
    {
        // Standard 672x672 -> 48x48 patches -> 16x16 LLM grid -> 16*(16+1)+2 = 274 tokens
        const auto p1 = plan_ds41_image_grid(672, 672, 14, 3, 295936, 1024);
        if (p1.n_vit_h != 48 || p1.n_vit_w != 48 || p1.n_llm_h != 16 || p1.n_llm_w != 16 || p1.n_tokens != 274) {
            std::fprintf(stderr, "selftest FAILED: 672x672 grid plan mismatch\n");
            return 1;
        }
        // Oversized 4096x2048 -> must respect max_n_token <= 1024
        const auto p2 = plan_ds41_image_grid(4096, 2048, 14, 3, 295936, 1024);
        if (p2.n_tokens > 1024 || p2.n_tokens <= 0) {
            std::fprintf(stderr, "selftest FAILED: 4096x2048 exceeded max_n_token (%d)\n", p2.n_tokens);
            return 1;
        }
        // Small 100x100 -> upscaled to >= min_pixels (295936 -> ~544x544 -> 39x39 patches -> 13x13 grid -> 184 tokens)
        const auto p3 = plan_ds41_image_grid(100, 100, 14, 3, 295936, 1024);
        if (p3.best_width * p3.best_height < 295936 || p3.n_tokens != p3.n_llm_h * (p3.n_llm_w + 1) + 2) {
            std::fprintf(stderr, "selftest FAILED: 100x100 min_pixels upscale mismatch\n");
            return 1;
        }
    }

    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec);
    const std::string tag = std::to_string((unsigned long long)std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string mm_bf16 = (dir / ("ds4_vis_bf16_" + tag + ".gguf")).string();
    const std::string mm_q8   = (dir / ("ds4_vis_q8_" + tag + ".gguf")).string();
    const std::string sve_p   = (dir / ("ds4_vis_" + tag + ".sve")).string();
    auto cleanup = [&] {
        std::error_code e2;
        fs::remove(mm_bf16, e2);
        fs::remove(mm_q8, e2);
        fs::remove(sve_p, e2);
    };
    auto fail = [&](const std::string& why) {
        std::fprintf(stderr, "selftest FAILED: %s\n", why.c_str());
        cleanup();
        return 1;
    };

    ds4_synth::SynthCfg cfg;
    if (!ds4_synth::write_bytes(mm_bf16, ds4_synth::build_gguf(cfg, false)) ||
        !ds4_synth::write_bytes(mm_q8, ds4_synth::build_gguf(cfg, true))) {
        return fail("cannot write synthetic deepseek41v GGUFs");
    }

    DeepSeek41ViTEncoder enc_bf16(2), enc_q8(2);
    std::string err;
    if (!enc_bf16.load(mm_bf16, err)) return fail("load BF16: " + err);
    if (!enc_q8.load(mm_q8, err)) return fail("load Q8_0: " + err);

    // Non-multiple-of-3 patch grid (20x28 -> 5x7 ViT patches -> 2x3 LLM grid -> 2*(3+1)+2 = 10 tokens)
    // exercises bottom/right zero-padding in 3x3 pixel-unshuffle!
    archi::vision::RgbImage img;
    img.width = 28;
    img.height = 20;
    img.rgb.resize((size_t)img.width * (size_t)img.height * 3u);
    for (size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = (uint8_t)((i * 17 + (i / 3) * 31) & 0xFFu);

    Ds41VisionResult r_bf16, r_q8;
    if (!enc_bf16.encode_rgb(img, 128, r_bf16, err)) return fail("encode BF16: " + err);
    if (!enc_q8.encode_rgb(img, 128, r_q8, err)) return fail("encode Q8_0: " + err);

    if (r_bf16.nx != 3 || r_bf16.ny != 2 || r_bf16.n_tokens != 10 || r_bf16.n_embd != cfg.proj) {
        return fail("unexpected output geometry (" + std::to_string(r_bf16.n_tokens) + "," +
                    std::to_string(r_bf16.nx) + "," + std::to_string(r_bf16.ny) + ")");
    }
    if (r_q8.n_tokens != r_bf16.n_tokens || r_q8.nx != r_bf16.nx || r_q8.ny != r_bf16.ny) {
        return fail("Q8_0 vs BF16 geometry mismatch");
    }

    // Verify sentinel placement: row 0 == img_start, rows 4 and 8 == img_newline, row 9 == img_end
    // Both BF16 and Q8_0 keep sentinels as exact F32, so those rows must match bit-for-bit!
    for (int srow : {0, 4, 8, 9}) {
        const float* a = &r_bf16.embeddings[(size_t)srow * (size_t)cfg.proj];
        const float* b = &r_q8.embeddings[(size_t)srow * (size_t)cfg.proj];
        if (std::memcmp(a, b, (size_t)cfg.proj * sizeof(float)) != 0) {
            return fail("sentinel row " + std::to_string(srow) + " mismatch between BF16 and Q8_0");
        }
    }

    // Verify BF16 vs Q8_0 cosine similarity >= 0.9995 across all aligner output tokens
    const double cos_all = ds4_synth::cosine_sim(r_bf16.embeddings, r_q8.embeddings);
    if (cos_all < 0.9995) {
        return fail("BF16 vs Q8_0 cosine similarity too low: " + std::to_string(cos_all));
    }

    // Verify .sve round-trip
    if (!write_ds41_sve_file(sve_p, r_q8, err)) return fail(err);
    std::FILE* f = std::fopen(sve_p.c_str(), "rb");
    if (!f) return fail("cannot reopen .sve");
    int32_t hdr[5] = {};
    std::vector<float> back(r_q8.embeddings.size());
    const bool rd_ok = (std::fread(hdr, 4, 5, f) == 5u &&
                        std::fread(back.data(), 4, back.size(), f) == back.size());
    std::fclose(f);
    if (!rd_ok || hdr[0] != 0x31455653 || hdr[1] != r_q8.n_tokens || hdr[2] != r_q8.nx ||
        hdr[3] != r_q8.ny || hdr[4] != r_q8.n_embd) {
        return fail(".sve header mismatch");
    }
    if (std::memcmp(back.data(), r_q8.embeddings.data(), back.size() * sizeof(float)) != 0) {
        return fail(".sve payload mismatch");
    }

    // Verify IPC loop handles QUIT and malformed command cleanly
    {
        std::istringstream iss("BADCMD\nQUIT\n");
        std::ostringstream oss;
        if (run_ds41_vision_ipc_loop(iss, oss, enc_q8, 128) != 0) return fail("IPC loop rc != 0");
        const std::string out_s = oss.str();
        if (out_s.find("READY\n") != 0 || out_s.find("ERR ") == std::string::npos) {
            return fail("IPC loop unexpected output: " + out_s);
        }
    }

    cleanup();
#if defined(ARCHI_VISION_DISPATCH_LINKED)
    const char* isa = archi::vision::active_vision_isa_name();
#else
    const char* isa = "native";
#endif
    std::fprintf(stderr, "architec-ds4-vision: selftest isa=%s bf16_vs_q8_cos=%.6f tokens=%d (%dx%d)\n",
                 isa, cos_all, r_q8.n_tokens, r_q8.nx, r_q8.ny);
    std::fputs("ARCHITEC_DS4_VISION_SELFTEST_OK\n", stdout);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    archi_own::eviction_guard_b70::disable_console_quick_edit();
    using namespace archi_own::ds4_vision;
    std::string mmproj, model;
    int threads = 0;
    int max_tokens = 1024;
    int min_tokens = 8; // accepted for ResidentVision compatibility
    bool selftest = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char*& v) {
            if (i + 1 >= argc) return false;
            v = argv[++i];
            return true;
        };
        const char* v = nullptr;
        if (a == "--version") {
            std::printf("%s\n", kVersion);
            return 0;
        } else if (a == "--selftest") {
            selftest = true;
        } else if (a == "--gpu") {
            std::fprintf(stderr, "architec-ds4-vision: --gpu accepted for compatibility; running on CPU (0 B VRAM)\n");
        } else if (a == "--gpu-pci" || a == "--flash-attn") {
            if (!val(v)) { usage(); return 2; }
            std::fprintf(stderr, "architec-ds4-vision: %s accepted for compatibility; running on CPU (0 B VRAM)\n", a.c_str());
        } else if (a == "--mmproj") {
            if (!val(v)) { usage(); return 2; }
            mmproj = v;
        } else if (a == "--model") {
            if (!val(v)) { usage(); return 2; }
            model = v;
        } else if (a == "--threads") {
            if (!val(v) || !parse_int(v, 1, 256, threads)) { usage(); return 2; }
        } else if (a == "--max-tokens") {
            if (!val(v) || !parse_int(v, 4, 1 << 20, max_tokens)) { usage(); return 2; }
        } else if (a == "--min-tokens") {
            if (!val(v) || !parse_int(v, 1, 1 << 20, min_tokens)) { usage(); return 2; }
        } else {
            std::fprintf(stderr, "architec-ds4-vision: unknown argument '%s'\n", a.c_str());
            usage();
            return 2;
        }
    }
    (void)min_tokens;
    if (selftest) return run_selftest();
    if (mmproj.empty()) {
        usage();
        return 2;
    }
    if (threads <= 0) {
        const int hw = (int)std::thread::hardware_concurrency();
        threads = std::max(1, std::min(16, hw > 1 ? hw / 2 : 1));
    }

    DeepSeek41ViTEncoder enc(threads);
    std::string err;
    if (!enc.load(mmproj, err)) {
        std::fprintf(stderr, "architec-ds4-vision: %s\n", err.c_str());
        return 1;
    }
    if (!verify_ds41_model_embd_optional(model, enc.projection_dim(), err)) {
        std::fprintf(stderr, "architec-ds4-vision: %s\n", err.c_str());
        return 1;
    }
#if defined(ARCHI_VISION_DISPATCH_LINKED)
    const char* isa = archi::vision::active_vision_isa_name();
#else
    const char* isa = "native";
#endif
    std::fprintf(stderr, "architec-ds4-vision: ready (%s, %d layers, d=%d->%d, threads=%d, max_tokens=%d, isa=%s)\n",
                 kVersion, enc.n_layers(), enc.n_embd(), enc.projection_dim(), threads, max_tokens, isa);
    return run_ds41_vision_ipc_loop(std::cin, std::cout, enc, max_tokens);
}
