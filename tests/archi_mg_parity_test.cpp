// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_mg_parity_test.cpp - Phase MG-1 end-to-end synthetic Muse Glimmer 4-layer
// (3 Local SWA + 1 Global NoPE) GGUF loader + Xe2 SYCL engine + SWA ring wrap +
// SYCL Command Graph ON vs OFF + CPU reference parity test.
#include <algorithm>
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

#define MG_PCHECK(cond, msg)                                                      \
    do {                                                                          \
        if (cond) {                                                               \
            ++g_pass;                                                             \
        } else {                                                                  \
            ++g_fail;                                                             \
            std::fprintf(stderr, "[archi_mg_parity_test] FAIL (%s:%d): %s\n",     \
                         __FILE__, __LINE__, msg);                                \
        }                                                                         \
    } while (0)

void append_bytes(std::vector<uint8_t>& buf, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
}

template <typename T>
void append_val(std::vector<uint8_t>& buf, T v) {
    append_bytes(buf, &v, sizeof(T));
}

void append_str(std::vector<uint8_t>& buf, const std::string& s) {
    append_val<uint64_t>(buf, static_cast<uint64_t>(s.size()));
    append_bytes(buf, s.data(), s.size());
}

uint16_t f32_to_f16(float f) {
    sycl::half h = static_cast<sycl::half>(f);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

std::vector<uint8_t> make_q4k_matrix(uint32_t rows, uint32_t cols, uint32_t& rng) {
    const uint32_t nb = cols / 256u;
    std::vector<uint8_t> out(static_cast<size_t>(rows) * nb * 144u, 0u);
    auto next = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t b = 0u; b < nb; ++b) {
            uint8_t* blk = out.data() + (static_cast<size_t>(r) * nb + b) * 144u;
            const uint16_t d = f32_to_f16(0.008f + 0.002f * static_cast<float>(next() & 3u));
            const uint16_t dm = f32_to_f16(0.004f + 0.001f * static_cast<float>(next() & 3u));
            blk[0] = static_cast<uint8_t>(d & 0xFFu); blk[1] = static_cast<uint8_t>(d >> 8);
            blk[2] = static_cast<uint8_t>(dm & 0xFFu); blk[3] = static_cast<uint8_t>(dm >> 8);
            for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(next() & 0x3Fu);
            for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(next() & 0xFFu);
        }
    }
    return out;
}

std::vector<uint8_t> make_f32_vec(uint32_t n, float val) {
    std::vector<float> v(n, val);
    std::vector<uint8_t> out(v.size() * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

bool write_mini_mg_gguf(const std::filesystem::path& path) {
    // 4 layers = [Local SWA, Local SWA, Local SWA, Global NoPE], sliding_window = 8
    const uint32_t L = 4u, D = 256u, FF = 512u, H = 4u, HKV = 2u, HD = 128u, SWA = 8u, V = 64u;
    const uint32_t QD = H * HD;   // 512
    const uint32_t KVD = HKV * HD; // 256

    struct TensorRec {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t gtype;
        std::vector<uint8_t> data;
    };

    uint32_t rng = 0x20261220u;
    std::vector<TensorRec> tensors;
    tensors.push_back({"token_embd.weight", {D, V}, archi_mg::kMgGgmlQ4_K, make_q4k_matrix(V, D, rng)});
    tensors.push_back({"output_norm.weight", {D}, archi_mg::kMgGgmlF32, make_f32_vec(D, archi_mg::quantize_bf16_one_plus_w(0.05f))});
    tensors.push_back({"output.weight", {D, V}, archi_mg::kMgGgmlQ4_K, make_q4k_matrix(V, D, rng)});

    for (uint32_t il = 0u; il < L; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        tensors.push_back({p + "attn_norm.weight", {D}, archi_mg::kMgGgmlF32, make_f32_vec(D, archi_mg::quantize_bf16_one_plus_w(0.02f))});
        tensors.push_back({p + "post_attention_norm.weight", {D}, archi_mg::kMgGgmlF32, make_f32_vec(D, archi_mg::quantize_bf16_one_plus_w(0.03f))});
        tensors.push_back({p + "attn_q.weight", {D, QD}, archi_mg::kMgGgmlQ4_K, make_q4k_matrix(QD, D, rng)});
        tensors.push_back({p + "attn_k.weight", {D, KVD}, archi_mg::kMgGgmlQ4_K, make_q4k_matrix(KVD, D, rng)});
        tensors.push_back({p + "attn_v.weight", {D, KVD}, archi_mg::kMgGgmlQ4_K, make_q4k_matrix(KVD, D, rng)});
        tensors.push_back({p + "attn_output.weight", {QD, D}, archi_mg::kMgGgmlQ4_K, make_q4k_matrix(D, QD, rng)});
        tensors.push_back({p + "attn_gate.weight", {D, QD}, archi_mg::kMgGgmlQ4_K, make_q4k_matrix(QD, D, rng)});
        tensors.push_back({p + "attn_q_norm.weight", {HD}, archi_mg::kMgGgmlF32, make_f32_vec(HD, archi_mg::kMgDefaultQkScaleFactor)});
        tensors.push_back({p + "attn_k_norm.weight", {HD}, archi_mg::kMgGgmlF32, make_f32_vec(HD, 1.0f)});
        tensors.push_back({p + "ffn_norm.weight", {D}, archi_mg::kMgGgmlF32, make_f32_vec(D, archi_mg::quantize_bf16_one_plus_w(0.01f))});
        tensors.push_back({p + "post_ffw_norm.weight", {D}, archi_mg::kMgGgmlF32, make_f32_vec(D, archi_mg::quantize_bf16_one_plus_w(0.04f))});
        tensors.push_back({p + "ffn_gate.weight", {D, FF}, archi_mg::kMgGgmlQ4_K, make_q4k_matrix(FF, D, rng)});
        tensors.push_back({p + "ffn_up.weight", {D, FF}, archi_mg::kMgGgmlQ4_K, make_q4k_matrix(FF, D, rng)});
        tensors.push_back({p + "ffn_down.weight", {FF, D}, archi_mg::kMgGgmlQ4_K, make_q4k_matrix(D, FF, rng)});
    }

    std::vector<uint8_t> buf;
    append_bytes(buf, "GGUF", 4u);
    append_val<uint32_t>(buf, 3u);
    append_val<uint64_t>(buf, static_cast<uint64_t>(tensors.size()));
    append_val<uint64_t>(buf, 16u); // n_kv

    auto add_u32 = [&](const std::string& k, uint32_t v) { append_str(buf, k); append_val<uint32_t>(buf, 4u); append_val<uint32_t>(buf, v); };
    auto add_f32 = [&](const std::string& k, float v) { append_str(buf, k); append_val<uint32_t>(buf, 6u); append_val<float>(buf, v); };
    auto add_str = [&](const std::string& k, const std::string& v) { append_str(buf, k); append_val<uint32_t>(buf, 8u); append_str(buf, v); };

    add_str("general.architecture", "muse-glimmer");
    add_u32("general.alignment", 32u);
    add_u32("muse-glimmer.block_count", L);
    add_u32("muse-glimmer.context_length", 1024u);
    add_u32("muse-glimmer.embedding_length", D);
    add_u32("muse-glimmer.feed_forward_length", FF);
    add_u32("muse-glimmer.attention.head_count", H);
    add_u32("muse-glimmer.attention.head_count_kv", HKV);
    add_u32("muse-glimmer.attention.key_length", HD);
    add_u32("muse-glimmer.attention.value_length", HD);
    add_u32("muse-glimmer.attention.sliding_window", SWA);
    // sliding_window_pattern = [true, true, true, false]
    append_str(buf, "muse-glimmer.attention.sliding_window_pattern");
    append_val<uint32_t>(buf, 9u); // array
    append_val<uint32_t>(buf, 7u); // bool
    append_val<uint64_t>(buf, 4u);
    const uint8_t pat[4] = {1u, 1u, 1u, 0u};
    append_bytes(buf, pat, 4u);

    add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", archi_mg::kMgDefaultRmsNormEps);
    add_f32("muse-glimmer.rope.freq_base", archi_mg::kMgDefaultRopeTheta);
    add_f32("muse-glimmer.logit_scale", archi_mg::kMgDefaultLogitScale);
    add_f32("muse-glimmer.final_logit_softcapping", archi_mg::kMgDefaultFinalLogitSoftcapping);

    std::vector<uint64_t> offs(tensors.size(), 0u);
    uint64_t cur = 0u;
    for (size_t i = 0; i < tensors.size(); ++i) {
        offs[i] = cur;
        cur += ((tensors[i].data.size() + 31u) / 32u) * 32u;
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        append_str(buf, tensors[i].name);
        append_val<uint32_t>(buf, static_cast<uint32_t>(tensors[i].dims.size()));
        for (uint64_t d : tensors[i].dims) append_val<uint64_t>(buf, d);
        append_val<uint32_t>(buf, tensors[i].gtype);
        append_val<uint64_t>(buf, offs[i]);
    }
    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    for (size_t i = 0; i < tensors.size(); ++i) {
        append_bytes(buf, tensors[i].data.data(), tensors[i].data.size());
        while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    }

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return f.good();
}

} // namespace

int main() {
    const auto tmp = std::filesystem::temp_directory_path() / "archi_mg_mini_parity_test.gguf";
    MG_PCHECK(write_mini_mg_gguf(tmp), "synthetic 4-layer Muse Glimmer GGUF written");

    {
        archi_mg::MgEngineConfig cfg{};
        cfg.model_path = tmp.string();
        cfg.max_ctx = 64u;
        cfg.prefill_chunk = 16u;
        cfg.use_graph = true;
        cfg.enable_eviction_guard = false; // unit test focuses on math/graph parity

        archi_mg::MgEngine eng;
        std::string err;
        MG_PCHECK(eng.load(cfg, err), ("MgEngine loaded mini model: " + err).c_str());
        if (eng.is_loaded()) {
            MG_PCHECK(eng.config().local_swa_layer_count() == 3u, "mini model has 3 Local SWA layers");
            MG_PCHECK(eng.config().global_full_layer_count() == 1u, "mini model has 1 Global Full layer");

            // Sequence length = 15 (> sliding_window=8, exercises SWA ring wrap & XMX Prefill M>=8!)
            const std::vector<int32_t> prompt = {1, 5, 12, 3, 9, 27, 4, 18, 33, 2, 11, 40}; // 12 tokens -> XMX Prefill
            const std::vector<int32_t> decode_toks = {7, 19, 44};                            // 3 decode steps (pos 12,13,14)
            std::vector<int32_t> full_seq = prompt;
            full_seq.insert(full_seq.end(), decode_toks.begin(), decode_toks.end());

            // 1. Exact CPU reference over all 15 tokens
            std::vector<float> logits_cpu;
            MG_PCHECK(eng.forward_cpu_reference(full_seq, logits_cpu, err), ("CPU ref forward: " + err).c_str());

            // 2. GPU Prefill(12) + Decode(3) with SYCL Command Graph ON
            std::vector<float> logits_pf, logits_gpu_graph;
            MG_PCHECK(eng.forward_prefill(prompt, logits_pf, err), ("GPU prefill: " + err).c_str());
            for (int32_t tok : decode_toks) {
                MG_PCHECK(eng.forward_decode_one(tok, logits_gpu_graph, err, /*force_no_graph=*/false),
                          ("GPU decode graph: " + err).c_str());
            }
            const bool graph_used_step2 = eng.last_decode_used_graph();

            // 3. GPU Prefill(12) + Decode(3) with SYCL Command Graph OFF
            eng.reset_kv();
            std::vector<float> logits_gpu_eager;
            MG_PCHECK(eng.forward_prefill(prompt, logits_pf, err), ("GPU prefill #2: " + err).c_str());
            for (int32_t tok : decode_toks) {
                MG_PCHECK(eng.forward_decode_one(tok, logits_gpu_eager, err, /*force_no_graph=*/true),
                          ("GPU decode eager: " + err).c_str());
            }

            // 4. Verify CPU vs GPU(Graph) and GPU(Graph) vs GPU(Eager)
            float max_cpu_gpu = 0.0f;
            float max_graph_eager = 0.0f;
            int32_t arg_cpu = 0, arg_graph = 0, arg_eager = 0;
            for (size_t i = 0; i < logits_cpu.size(); ++i) {
                max_cpu_gpu = (std::max)(max_cpu_gpu, std::fabs(logits_cpu[i] - logits_gpu_graph[i]));
                max_graph_eager = (std::max)(max_graph_eager, std::fabs(logits_gpu_graph[i] - logits_gpu_eager[i]));
                if (logits_cpu[i] > logits_cpu[arg_cpu]) arg_cpu = static_cast<int32_t>(i);
                if (logits_gpu_graph[i] > logits_gpu_graph[arg_graph]) arg_graph = static_cast<int32_t>(i);
                if (logits_gpu_eager[i] > logits_gpu_eager[arg_eager]) arg_eager = static_cast<int32_t>(i);
            }
            std::printf("[archi_mg_parity_test] max_cpu_gpu=%.3e max_graph_eager=%.3e top1(cpu=%d graph=%d eager=%d) graph_used=%s\n",
                        max_cpu_gpu, max_graph_eager, arg_cpu, arg_graph, arg_eager,
                        graph_used_step2 ? "true" : "false");
            MG_PCHECK(graph_used_step2, "SYCL Command Graph capture & replay active on T=1 decode");
            MG_PCHECK(max_cpu_gpu < 5e-2f, "CPU vs GPU end-to-end 4-layer SWA-wrap logits close");
            MG_PCHECK(max_graph_eager < 1e-4f, "SYCL Command Graph vs Eager decode exact parity");
            MG_PCHECK(arg_cpu == arg_graph && arg_graph == arg_eager, "Top-1 greedy token matches across CPU/Graph/Eager");
        }
    }

    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    std::printf("[archi_mg_parity_test] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
