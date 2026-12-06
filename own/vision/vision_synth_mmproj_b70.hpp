// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once
// Deterministic synthetic mini mmproj (GGUF v3, F32 / F16 / Q8_0 mixed) used by --selftest and the unit tests.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace archi::vision::synth {

struct SynthConfig {
    int patch = 16, merge = 2, n_embd = 64, ffn = 128, n_layer = 2, n_head = 4, proj = 48, pos_n = 6;
    uint32_t seed = 1;
    bool second_patch = true;
};

// IEEE binary16, round to nearest even.
inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | 0x7C00u | (m ? 0x200u : 0));
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t)(sign | r);
    }
    uint32_t r = ((uint32_t)e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t)(sign | r);
}

class Lcg {
public:
    explicit Lcg(uint32_t s) : s_(s ? s : 1u) {}
    float uniform() { // [-1, 1)
        s_ = s_ * 1664525u + 1013904223u;
        return (float)(s_ >> 8) / (float)(1u << 23) - 1.0f;
    }

private:
    uint32_t s_;
};

class GgufWriter {
public:
    void u32(uint32_t v) { put(&v, 4); }
    void u64(uint64_t v) { put(&v, 8); }
    void str(const std::string& s) {
        u64(s.size());
        put(s.data(), s.size());
    }
    void put(const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*)p;
        buf.insert(buf.end(), b, b + n);
    }
    std::vector<uint8_t> buf;
};

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 0;
    std::vector<uint8_t> data;
};

inline std::vector<uint8_t> encode_tensor(const std::vector<float>& v, uint32_t type) {
    std::vector<uint8_t> d;
    if (type == 0) {
        d.resize(v.size() * 4);
        std::memcpy(d.data(), v.data(), d.size());
    } else if (type == 1) {
        d.resize(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            const uint16_t h = fp32_to_fp16(v[i]);
            std::memcpy(&d[i * 2], &h, 2);
        }
    } else { // Q8_0
        const size_t nb = v.size() / 32;
        d.resize(nb * 34);
        for (size_t b = 0; b < nb; ++b) {
            float amax = 0;
            for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[b * 32 + j]));
            const float dd = amax / 127.0f, id = dd != 0 ? 1.0f / dd : 0.0f;
            const uint16_t h = fp32_to_fp16(dd);
            std::memcpy(&d[b * 34], &h, 2);
            for (size_t j = 0; j < 32; ++j) d[b * 34 + 2 + j] = (uint8_t)(int8_t)std::lround(v[b * 32 + j] * id);
        }
    }
    return d;
}

// Builds the GGUF image of a qwen3vl_merger mmproj with random but deterministic weights.
inline std::vector<uint8_t> build_mmproj_gguf(const SynthConfig& c) {
    Lcg rng(c.seed);
    std::vector<TensorSpec> ts;
    auto rnd = [&](size_t n, float scale, float offset) {
        std::vector<float> v(n);
        for (auto& x : v) x = offset + scale * rng.uniform();
        return v;
    };
    auto add = [&](const std::string& name, std::vector<uint64_t> shape, uint32_t type, float scale, float offset) {
        size_t n = 1;
        for (auto d : shape) n *= (size_t)d;
        TensorSpec t;
        t.name = name;
        t.shape = std::move(shape);
        t.type = type;
        t.data = encode_tensor(rnd(n, scale, offset), type);
        ts.push_back(std::move(t));
    };
    const uint64_t E = (uint64_t)c.n_embd, P = (uint64_t)c.patch, F = (uint64_t)c.ffn, E4 = E * (uint64_t)c.merge * (uint64_t)c.merge;
    const float pw = 2.0f / std::sqrt((float)(3 * P * P));
    add("v.patch_embd.weight", {P, P, 3, E}, 1, pw, 0);
    if (c.second_patch) add("v.patch_embd.weight.1", {P, P, 3, E}, 0, pw, 0);
    add("v.patch_embd.bias", {E}, 0, 0.05f, 0);
    add("v.position_embd.weight", {E, (uint64_t)c.pos_n * (uint64_t)c.pos_n}, 0, 0.5f, 0);
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        const uint32_t tq = (l % 2 == 0) ? 8 : 1, to = (l % 2 == 0) ? 1 : 8, tu = (l % 2 == 0) ? 8 : 0, td = (l % 2 == 0) ? 0 : 8;
        add(b + "ln1.weight", {E}, 0, 0.1f, 1.0f);
        add(b + "ln1.bias", {E}, 0, 0.05f, 0);
        add(b + "attn_qkv.weight", {E, 3 * E}, tq, 1.5f / std::sqrt((float)E), 0);
        add(b + "attn_qkv.bias", {3 * E}, 0, 0.05f, 0);
        add(b + "attn_out.weight", {E, E}, to, 1.5f / std::sqrt((float)E), 0);
        add(b + "attn_out.bias", {E}, 0, 0.05f, 0);
        add(b + "ln2.weight", {E}, 0, 0.1f, 1.0f);
        add(b + "ln2.bias", {E}, 0, 0.05f, 0);
        add(b + "ffn_up.weight", {E, F}, tu, 1.5f / std::sqrt((float)E), 0);
        add(b + "ffn_up.bias", {F}, 0, 0.05f, 0);
        add(b + "ffn_down.weight", {F, E}, td, 1.5f / std::sqrt((float)F), 0);
        add(b + "ffn_down.bias", {E}, 0, 0.05f, 0);
    }
    add("v.post_ln.weight", {E}, 0, 0.1f, 1.0f);
    add("v.post_ln.bias", {E}, 0, 0.05f, 0);
    add("mm.0.weight", {E4, E4}, 8, 1.5f / std::sqrt((float)E4), 0);
    add("mm.0.bias", {E4}, 0, 0.05f, 0);
    add("mm.2.weight", {E4, (uint64_t)c.proj}, 1, 1.5f / std::sqrt((float)E4), 0);
    add("mm.2.bias", {(uint64_t)c.proj}, 0, 0.05f, 0);

    GgufWriter w;
    auto kv_u32 = [&](const char* k, uint32_t v) { w.str(k); w.u32(4); w.u32(v); };
    auto kv_f32 = [&](const char* k, float v) { w.str(k); w.u32(6); w.put(&v, 4); };
    auto kv_str = [&](const char* k, const char* v) { w.str(k); w.u32(8); w.str(v); };
    auto kv_bool = [&](const char* k, bool v) { w.str(k); w.u32(7); const uint8_t b = v; w.put(&b, 1); };
    auto kv_arr_f32 = [&](const char* k, float a, float b2, float c2) {
        w.str(k); w.u32(9); w.u32(6); w.u64(3);
        w.put(&a, 4); w.put(&b2, 4); w.put(&c2, 4);
    };
    auto kv_arr_bool = [&](const char* k, int n) {
        w.str(k); w.u32(9); w.u32(7); w.u64((uint64_t)n);
        for (int i = 0; i < n; ++i) { const uint8_t b = 0; w.put(&b, 1); }
    };
    w.u32(0x46554747u); // "GGUF"
    w.u32(3);
    w.u64(ts.size());
    w.u64(14);
    kv_str("general.architecture", "clip");
    kv_str("clip.projector_type", "qwen3vl_merger");
    kv_u32("clip.vision.patch_size", (uint32_t)c.patch);
    kv_u32("clip.vision.spatial_merge_size", (uint32_t)c.merge);
    kv_u32("clip.vision.embedding_length", (uint32_t)c.n_embd);
    kv_u32("clip.vision.feed_forward_length", (uint32_t)c.ffn);
    kv_u32("clip.vision.block_count", (uint32_t)c.n_layer);
    kv_u32("clip.vision.attention.head_count", (uint32_t)c.n_head);
    kv_u32("clip.vision.projection_dim", (uint32_t)c.proj);
    kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    kv_arr_f32("clip.vision.image_mean", 0.5f, 0.5f, 0.5f);
    kv_arr_f32("clip.vision.image_std", 0.5f, 0.5f, 0.5f);
    kv_bool("clip.use_gelu", true);
    kv_arr_bool("clip.vision.is_deepstack_layers", c.n_layer);
    // tensor directory
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const auto& t : ts) {
        offs.push_back(off);
        off += (t.data.size() + 31) / 32 * 32;
    }
    for (size_t i = 0; i < ts.size(); ++i) {
        w.str(ts[i].name);
        w.u32((uint32_t)ts[i].shape.size());
        for (auto d : ts[i].shape) w.u64(d);
        w.u32(ts[i].type);
        w.u64(offs[i]);
    }
    while (w.buf.size() % 32) w.buf.push_back(0);
    for (size_t i = 0; i < ts.size(); ++i) {
        w.put(ts[i].data.data(), ts[i].data.size());
        while (w.buf.size() % 32) w.buf.push_back(0);
    }
    return w.buf;
}

inline bool write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    return std::fclose(f) == 0 && ok;
}

} // namespace archi::vision::synth
