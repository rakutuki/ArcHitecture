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

        // ---- 2. Direct parity tests for Xe2 Hd128 XMX Prefill Attn, Hd128 Split-K Decode Attn, and Q4_K dp4a variants ----
        try {
            using namespace archi_mg;
            sycl::queue tq(sycl::gpu_selector_v, sycl::property::queue::in_order{});
            constexpr uint32_t H = 32u, HKV = 2u, HD = 128u, GQA = 16u;
            constexpr uint32_t T = 19u;      // non-multiple of 4 to test tail masking
            constexpr uint32_t POS0 = 73u;   // exercises SWA ring wrap & causal masking
            constexpr uint32_t WIN = 64u;
            constexpr uint32_t CAP = 128u;
            const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HD));

            std::vector<float> hQ(static_cast<size_t>(T) * H * HD);
            std::vector<sycl::half> hK(static_cast<size_t>(CAP) * HKV * HD);
            std::vector<sycl::half> hV(static_cast<size_t>(CAP) * HKV * HD);
            for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = 0.25f * std::sin(static_cast<float>(i) * 0.013f + 0.1f);
            for (size_t i = 0; i < hK.size(); ++i) {
                hK[i] = static_cast<sycl::half>(0.25f * std::cos(static_cast<float>(i) * 0.017f - 0.2f));
                hV[i] = static_cast<sycl::half>(0.30f * std::sin(static_cast<float>(i) * 0.011f + 0.3f));
            }

            float* dQ = sycl::malloc_device<float>(hQ.size(), tq);
            sycl::half* dK = sycl::malloc_device<sycl::half>(hK.size(), tq);
            sycl::half* dV = sycl::malloc_device<sycl::half>(hV.size(), tq);
            float* dOut = sycl::malloc_device<float>(hQ.size(), tq);
            float* dSm = sycl::malloc_device<float>(static_cast<size_t>(H) * 64u, tq);
            float* dSl = sycl::malloc_device<float>(static_cast<size_t>(H) * 64u, tq);
            float* dSo = sycl::malloc_device<float>(static_cast<size_t>(H) * 64u * HD, tq);
            tq.memcpy(dQ, hQ.data(), hQ.size() * sizeof(float));
            tq.memcpy(dK, hK.data(), hK.size() * sizeof(sycl::half));
            tq.memcpy(dV, hV.data(), hV.size() * sizeof(sycl::half));
            tq.wait();

            auto cpu_attn = [&](uint32_t t_cnt, uint32_t pos_base, bool is_swa) -> std::vector<float> {
                std::vector<float> ref(static_cast<size_t>(t_cnt) * H * HD, 0.0f);
                for (uint32_t t = 0u; t < t_cnt; ++t) {
                    const uint32_t pq = pos_base + t;
                    const uint32_t tot = pq + 1u;
                    const uint32_t start = (is_swa && tot > WIN) ? (tot - WIN) : 0u;
                    for (uint32_t qh = 0u; qh < H; ++qh) {
                        const uint32_t kh = qh / GQA;
                        const float* qp = hQ.data() + (static_cast<size_t>(t) * H + qh) * HD;
                        double mx = -1e30;
                        std::vector<double> sc(tot - start);
                        for (uint32_t p = start; p < tot; ++p) {
                            const uint32_t slot = is_swa ? (p % CAP) : p;
                            const sycl::half* kp = hK.data() + (static_cast<size_t>(slot) * HKV + kh) * HD;
                            double dot = 0.0;
                            for (uint32_t d = 0u; d < HD; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(static_cast<float>(kp[d]));
                            sc[p - start] = dot * static_cast<double>(kq_scale);
                            if (sc[p - start] > mx) mx = sc[p - start];
                        }
                        double lsum = 0.0;
                        std::vector<double> acc(HD, 0.0);
                        for (uint32_t p = start; p < tot; ++p) {
                            const double w = std::exp(sc[p - start] - mx);
                            lsum += w;
                            const uint32_t slot = is_swa ? (p % CAP) : p;
                            const sycl::half* vp = hV.data() + (static_cast<size_t>(slot) * HKV + kh) * HD;
                            for (uint32_t d = 0u; d < HD; ++d) acc[d] += w * static_cast<double>(static_cast<float>(vp[d]));
                        }
                        float* dst = ref.data() + (static_cast<size_t>(t) * H + qh) * HD;
                        for (uint32_t d = 0u; d < HD; ++d) dst[d] = static_cast<float>(acc[d] / lsum);
                    }
                }
                return ref;
            };

            std::vector<float> hOut(hQ.size());
            for (int mode = 0; mode < 2; ++mode) {
                const bool is_swa = (mode == 0);
                kernels::launch_mg_prefill_attn(tq, dQ, dK, dV, dOut, POS0, T, H, HKV, HD, WIN, CAP, is_swa, kq_scale);
                tq.memcpy(hOut.data(), dOut, hOut.size() * sizeof(float)).wait();
                auto ref = cpu_attn(T, POS0, is_swa);
                float max_err = 0.0f;
                for (size_t i = 0; i < ref.size(); ++i) max_err = (std::max)(max_err, std::fabs(ref[i] - hOut[i]));
                std::printf("  [PARITY] Hd128 Prefill Attn (%s, xmx=%s): max_err=%.6f\n",
                            is_swa ? "SWA" : "Global",
                            kernels::mg_attn_device_supports_xmx_cached(tq.get_device()) ? "YES" : "NO",
                            max_err);
                MG_PCHECK(max_err < 2e-3f, is_swa ? "Hd128 Prefill Attn SWA matches CPU" : "Hd128 Prefill Attn Global matches CPU");

                const uint32_t n_sp = is_swa ? 32u : 64u;
                kernels::launch_mg_decode_attn_t1(tq, dQ, dK, dV, dOut, nullptr, POS0, H, HKV, HD, WIN, CAP, is_swa, kq_scale,
                                                  dSm, dSl, dSo, n_sp);
                tq.memcpy(hOut.data(), dOut, static_cast<size_t>(H) * HD * sizeof(float)).wait();
                auto ref1 = cpu_attn(1u, POS0, is_swa);
                float max_err1 = 0.0f;
                for (size_t i = 0; i < ref1.size(); ++i) max_err1 = (std::max)(max_err1, std::fabs(ref1[i] - hOut[i]));
                std::printf("  [PARITY] Hd128 Decode Split-K Attn (%s, sp=%u): max_err=%.6f\n",
                            is_swa ? "SWA" : "Global", n_sp, max_err1);
                MG_PCHECK(max_err1 < 1e-3f, is_swa ? "Hd128 Decode Attn SWA matches CPU" : "Hd128 Decode Attn Global matches CPU");
            }

            // Test all Q4_K dp4a variants (0..4) + pair fusion against FP32 CPU oracle
            constexpr uint32_t Nq = 128u, Kq = 512u;
            const size_t nblk = static_cast<size_t>(Nq) * (Kq / 256u);
            std::vector<uint8_t> hW1(nblk * 144u), hW2(nblk * 144u);
            auto fill_q4k = [](std::vector<uint8_t>& buf, uint32_t seed) {
                for (size_t b = 0; b < buf.size() / 144u; ++b) {
                    uint8_t* p = buf.data() + b * 144u;
                    const sycl::half2 dm(static_cast<sycl::half>(0.02f), static_cast<sycl::half>(0.01f));
                    std::memcpy(p, &dm, 4u);
                    for (int i = 0; i < 12; ++i) p[4 + i] = static_cast<uint8_t>((b * 7u + i * 13u + seed) & 0x3Fu);
                    for (int i = 0; i < 128; ++i) p[16 + i] = static_cast<uint8_t>((b * 11u + i * 29u + seed * 3u) & 0xFFu);
                }
            };
            fill_q4k(hW1, 1u);
            fill_q4k(hW2, 5u);
            std::vector<float> hX(Kq), hYref1(Nq), hYref2(Nq), hY1(Nq), hY2(Nq);
            for (uint32_t i = 0; i < Kq; ++i) hX[i] = 0.5f * std::sin(static_cast<float>(i) * 0.07f - 0.4f);
            kernels::mg_linear_cpu(hW1.data(), kMgGgmlQ4_K, (Kq / 256u) * 144u, hX.data(), hYref1.data(), 1u, Nq, Kq, false);
            kernels::mg_linear_cpu(hW2.data(), kMgGgmlQ4_K, (Kq / 256u) * 144u, hX.data(), hYref2.data(), 1u, Nq, Kq, false);

            uint8_t* dW1 = sycl::malloc_device<uint8_t>(hW1.size(), tq);
            uint8_t* dW2 = sycl::malloc_device<uint8_t>(hW2.size(), tq);
            float* dX = sycl::malloc_device<float>(Kq, tq);
            float* dY1 = sycl::malloc_device<float>(Nq, tq);
            float* dY2 = sycl::malloc_device<float>(Nq, tq);
            auto* dXq81 = sycl::malloc_device<kernels::detail_mg_q::MgQ81Block>(Kq / 32u, tq);
            tq.memcpy(dW1, hW1.data(), hW1.size());
            tq.memcpy(dW2, hW2.data(), hW2.size());
            tq.memcpy(dX, hX.data(), Kq * sizeof(float));
            std::vector<float> hYfp32(Nq);
            kernels::launch_mg_gemv_t1(tq, dW1, kMgGgmlQ4_K, dX, dY1, Nq, Kq, false, nullptr);
            tq.memcpy(hYfp32.data(), dY1, Nq * sizeof(float)).wait();
            float me_fp32 = 0.0f, ref_max = 0.0f;
            for (uint32_t i = 0; i < Nq; ++i) {
                me_fp32 = (std::max)(me_fp32, std::fabs(hYfp32[i] - hYref1[i]));
                ref_max = (std::max)(ref_max, std::fabs(hYref1[i]));
            }
            std::printf("  [PARITY] Q4_K fp32 vs CPU: max_err=%.6f ref_max=%.3f\n", me_fp32, ref_max);
            MG_PCHECK(me_fp32 < 1e-4f, "Q4_K fp32 GPU matches CPU Q4_K oracle");

            kernels::launch_mg_quantize_q81(tq, dX, dXq81, Kq);
            for (int var = 0; var <= 4; ++var) {
                kernels::launch_mg_q4k_dp4a_variant(tq, dW1, dW2, dXq81, dY1, dY2, Nq, Kq, false, var);
                tq.memcpy(hY1.data(), dY1, Nq * sizeof(float));
                tq.memcpy(hY2.data(), dY2, Nq * sizeof(float));
                tq.wait();
                float me = 0.0f;
                for (uint32_t i = 0; i < Nq; ++i) {
                    me = (std::max)(me, std::fabs(hY1[i] - hYref1[i]));
                    me = (std::max)(me, std::fabs(hY2[i] - hYref2[i]));
                }
                const float rel = (ref_max > 0.0f) ? (me / ref_max) : me;
                std::printf("  [PARITY] Q4_K dp4a pair variant %d: max_err=%.6f rel=%.6f (y0=%.4f ref0=%.4f)\n",
                            var, me, rel, hY1[0], hYref1[0]);
                MG_PCHECK(rel < 1e-2f, "Q4_K dp4a pair variant matches CPU Q4_K oracle within 1%");
            }
            for (int var = 0; var <= 5; ++var) {
                kernels::launch_mg_q4k_coalesced_variant(tq, dW1, dW2, dX, dXq81, dY1, dY2, Nq, Kq, false, var);
                tq.memcpy(hY1.data(), dY1, Nq * sizeof(float));
                tq.memcpy(hY2.data(), dY2, Nq * sizeof(float));
                tq.wait();
                float me = 0.0f;
                for (uint32_t i = 0; i < Nq; ++i) {
                    me = (std::max)(me, std::fabs(hY1[i] - hYref1[i]));
                    me = (std::max)(me, std::fabs(hY2[i] - hYref2[i]));
                }
                const float rel = (ref_max > 0.0f) ? (me / ref_max) : me;
                std::printf("  [PARITY] Q4_K 128B-coalesced pair variant %d: max_err=%.6f rel=%.6f\n", var, me, rel);
                MG_PCHECK(rel < (var >= 3 ? 1e-5f : 1e-2f), "Q4_K 128B-coalesced pair variant matches CPU Q4_K oracle");
            }
            sycl::free(dQ, tq); sycl::free(dK, tq); sycl::free(dV, tq); sycl::free(dOut, tq);
            sycl::free(dSm, tq); sycl::free(dSl, tq); sycl::free(dSo, tq);
            sycl::free(dW1, tq); sycl::free(dW2, tq); sycl::free(dX, tq); sycl::free(dY1, tq); sycl::free(dY2, tq); sycl::free(dXq81, tq);
        } catch (const std::exception& ex) {
            std::printf("  [FAIL] Direct Hd128/Q4_K parity exception: %s\n", ex.what());
            ++g_fail;
        }
    }

    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    std::printf("[archi_mg_parity_test] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
