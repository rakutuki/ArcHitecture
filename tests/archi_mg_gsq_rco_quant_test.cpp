// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_mg_gsq_rco_quant_test.cpp - Phase MG-6A/6B/6C comprehensive verification:
//   1. All 12 GSQ-RCO quantization types + Q8_0 + IQ4_NL (14 types total):
//      - CPU dequantization reference vs GPU T=1 GEMV (overwrite & accumulate)
//      - GPU Verify T=5 / T=8 (with d_active_m=5 mask) / T=16 (with d_active_m=11 mask)
//      - GPU Zero-Scratch INT8 XMX Prefill T=64 & T=512 (d_bf16_scratch == nullptr)
//   2. Phase MG-6B Pair Fusion:
//      - Homogeneous Q8_0+Q8_0 pair (T=1, T=8, T=64)
//      - Homogeneous IQ3_XXS+IQ3_XXS & Q2_K+Q2_K pair (T=8, T=64)
//      - Heterogeneous WG-partitioned pair (IQ3_XXS+IQ2_S, Q2_0+IQ3_S, Q2_K+IQ4_XS)
//   3. Synthetic mixed-type GSQ-RCO GGUF E2E:
//      - d_bf16_scratch_ == 0 B
//      - CPU reference vs GPU prefill + decode + verify_m8 parity
//      - Phase MG-6C UMA partial MapViewOfFile remap: 0-ULP bit-identical token_embd lookup
//        (first / middle / last token IDs) before & after remap
//      - Phase MG-6C 4-Gear adaptive ratio calibration monotonicity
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

#define MG6_CHECK(cond, msg)                                                          \
    do {                                                                              \
        if (cond) {                                                                   \
            ++g_pass;                                                                 \
        } else {                                                                      \
            ++g_fail;                                                                 \
            std::fprintf(stderr, "[archi_mg_gsq_rco_quant_test] FAIL (%s:%d): %s\n",  \
                         __FILE__, __LINE__, msg);                                    \
        }                                                                             \
    } while (0)

uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

uint16_t f32_to_f16_bits(float f) noexcept {
    sycl::half h = static_cast<sycl::half>(f);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

void write_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

/// Generate a valid deterministic quantized weight matrix [N, K] for any supported MG GGML type.
std::vector<uint8_t> make_quant_matrix(uint32_t gtype, uint32_t N, uint32_t K, uint32_t& rng) {
    uint32_t qk = 0u, bs = 0u;
    if (!archi_mg::mg_ggml_block_spec(gtype, qk, bs) || qk == 0u || (K % qk) != 0u) return {};
    const uint32_t nb = K / qk;
    std::vector<uint8_t> out(static_cast<size_t>(N) * nb * bs, 0u);

    auto rand_scale = [&](float base) -> uint16_t {
        const float mag = base * (0.5f + static_cast<float>(xorshift32(rng) & 7u) * 0.25f);
        return f32_to_f16_bits(mag);
    };

    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t b = 0u; b < nb; ++b) {
            uint8_t* blk = out.data() + (static_cast<size_t>(r) * nb + b) * bs;
            for (uint32_t i = 0u; i < bs; ++i) {
                blk[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
            }
            switch (gtype) {
                case archi_mg::kMgGgmlQ8_0:
                    write_u16_le(blk, rand_scale(0.01f));
                    break;
                case archi_mg::kMgGgmlQ2_0:
                    write_u16_le(blk, rand_scale(0.02f));
                    break;
                case archi_mg::kMgGgmlIQ4_NL:
                    write_u16_le(blk, rand_scale(0.01f));
                    break;
                case archi_mg::kMgGgmlQ2_K:
                    write_u16_le(blk + 80u, rand_scale(0.01f));
                    write_u16_le(blk + 82u, rand_scale(0.005f));
                    break;
                case archi_mg::kMgGgmlQ3_K:
                    write_u16_le(blk + 108u, rand_scale(0.01f));
                    break;
                case archi_mg::kMgGgmlQ4_K:
                    write_u16_le(blk + 0u, rand_scale(0.008f));
                    write_u16_le(blk + 2u, rand_scale(0.004f));
                    break;
                case archi_mg::kMgGgmlQ6_K:
                    write_u16_le(blk + 208u, rand_scale(0.004f));
                    break;
                case archi_mg::kMgGgmlIQ2_XXS:
                case archi_mg::kMgGgmlIQ2_XS:
                case archi_mg::kMgGgmlIQ2_S:
                case archi_mg::kMgGgmlIQ3_XXS:
                case archi_mg::kMgGgmlIQ3_S:
                case archi_mg::kMgGgmlIQ1_S:
                    write_u16_le(blk, rand_scale(0.015f));
                    break;
                case archi_mg::kMgGgmlIQ4_XS:
                    write_u16_le(blk, rand_scale(0.01f));
                    break;
                case archi_mg::kMgGgmlIQ1_M: {
                    // Encode finite positive FP16 scale into top nibbles of scales[0..3]
                    const uint16_t d_bits = rand_scale(0.02f);
                    uint16_t sc[4];
                    for (int k = 0; k < 4; ++k) {
                        const uint16_t low12 = static_cast<uint16_t>(xorshift32(rng) & 0x0FFFu);
                        const uint16_t top4  = static_cast<uint16_t>(((d_bits >> (4 * k)) & 0x0Fu) << 12);
                        sc[k] = static_cast<uint16_t>(low12 | top4);
                        write_u16_le(blk + 48u + 2 * k, sc[k]);
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }
    return out;
}

void cpu_matmul_ref(const std::vector<uint8_t>& W_raw, uint32_t gtype,
                    const std::vector<float>& X, std::vector<float>& Y,
                    uint32_t T, uint32_t N, uint32_t K) {
    const size_t rb = archi_mg::mg_ggml_row_bytes(gtype, K);
    std::vector<float> wrow(K, 0.0f);
    Y.assign(static_cast<size_t>(T) * N, 0.0f);
    for (uint32_t n = 0u; n < N; ++n) {
        const bool ok = archi_mg::mg_dequantize_row_cpu(W_raw.data() + static_cast<size_t>(n) * rb, gtype, K, wrow.data());
        if (!ok) return;
        for (uint32_t t = 0u; t < T; ++t) {
            double acc = 0.0;
            const float* xt = X.data() + static_cast<size_t>(t) * K;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<double>(xt[k]) * static_cast<double>(wrow[k]);
            }
            Y[static_cast<size_t>(t) * N + n] = static_cast<float>(acc);
        }
    }
}

double rel_l2_err(const float* a, const float* b, size_t n, double& max_abs) {
    double num = 0.0, den = 0.0;
    max_abs = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += diff * diff;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        max_abs = (std::max)(max_abs, std::fabs(diff));
    }
    return (den > 1e-12) ? std::sqrt(num / den) : std::sqrt(num);
}

void append_bytes(std::vector<uint8_t>& buf, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
}
template <typename T>
void append_val(std::vector<uint8_t>& buf, T v) { append_bytes(buf, &v, sizeof(T)); }
void append_str(std::vector<uint8_t>& buf, const std::string& s) {
    append_val<uint64_t>(buf, static_cast<uint64_t>(s.size()));
    append_bytes(buf, s.data(), s.size());
}

bool build_synthetic_gsq_rco_gguf(const std::string& path) {
    constexpr uint32_t L = 4u;
    constexpr uint32_t D = 256u;
    constexpr uint32_t FF = 512u;
    constexpr uint32_t H = 4u;
    constexpr uint32_t KVH = 2u;
    constexpr uint32_t HD = 64u;
    constexpr uint32_t QD = H * HD;   // 256
    constexpr uint32_t KVD = KVH * HD; // 128
    constexpr uint32_t V = 128u;

    uint32_t rng = 0x6A09E667u;
    struct TDef { std::string name; uint32_t gtype; std::vector<uint64_t> ne; std::vector<uint8_t> data; };
    std::vector<TDef> tensors;

    // BF16 token_embd placed at non-64KiB offset to test aligned subrange remap thoroughly
    {
        std::vector<uint8_t> te(static_cast<size_t>(V) * D * 2u);
        for (uint32_t v = 0u; v < V; ++v) {
            for (uint32_t d = 0u; d < D; ++d) {
                const float val = 0.05f * std::sin(static_cast<float>(v * 13u + d * 7u));
                const uint16_t b = archi_mg::f32_to_bf16_rne(val);
                write_u16_le(te.data() + (static_cast<size_t>(v) * D + d) * 2u, b);
            }
        }
        tensors.push_back({"token_embd.weight", archi_mg::kMgGgmlBF16, {D, V}, std::move(te)});
    }

    auto make_f32_vec = [](uint32_t n, float val) {
        std::vector<float> v(n, val);
        std::vector<uint8_t> b(v.size() * sizeof(float));
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };

    tensors.push_back({"output_norm.weight", archi_mg::kMgGgmlF32, {D}, make_f32_vec(D, 1.0f)});
    // Match real GSQ-RCO: output.weight is IQ4_XS!
    tensors.push_back({"output.weight", archi_mg::kMgGgmlIQ4_XS, {D, V},
                       make_quant_matrix(archi_mg::kMgGgmlIQ4_XS, V, D, rng)});

    // Cycle all 12 GSQ-RCO quantization types across the 4 layers
    const uint32_t q_types[4]    = {archi_mg::kMgGgmlIQ3_XXS, archi_mg::kMgGgmlIQ2_S,  archi_mg::kMgGgmlQ2_0,    archi_mg::kMgGgmlQ2_K};
    const uint32_t gate_types[4] = {archi_mg::kMgGgmlIQ3_S,   archi_mg::kMgGgmlIQ2_XS, archi_mg::kMgGgmlIQ1_S,   archi_mg::kMgGgmlQ3_K};
    const uint32_t o_types[4]    = {archi_mg::kMgGgmlIQ2_XXS, archi_mg::kMgGgmlIQ1_M,  archi_mg::kMgGgmlIQ4_XS,  archi_mg::kMgGgmlQ4_K};
    const uint32_t fg_types[4]   = {archi_mg::kMgGgmlIQ3_XXS, archi_mg::kMgGgmlQ2_0,   archi_mg::kMgGgmlQ2_K,    archi_mg::kMgGgmlIQ2_S};
    const uint32_t fu_types[4]   = {archi_mg::kMgGgmlIQ2_XS,  archi_mg::kMgGgmlIQ3_S,  archi_mg::kMgGgmlQ3_K,    archi_mg::kMgGgmlIQ4_NL};
    const uint32_t fd_types[4]   = {archi_mg::kMgGgmlIQ3_S,   archi_mg::kMgGgmlIQ2_XXS,archi_mg::kMgGgmlIQ1_M,   archi_mg::kMgGgmlIQ1_S};

    for (uint32_t il = 0u; il < L; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        tensors.push_back({p + "attn_norm.weight",           archi_mg::kMgGgmlF32, {D}, make_f32_vec(D, 1.0f)});
        tensors.push_back({p + "post_attention_norm.weight", archi_mg::kMgGgmlF32, {D}, make_f32_vec(D, 1.0f)});
        tensors.push_back({p + "ffn_norm.weight",            archi_mg::kMgGgmlF32, {D}, make_f32_vec(D, 1.0f)});
        tensors.push_back({p + "post_ffw_norm.weight",       archi_mg::kMgGgmlF32, {D}, make_f32_vec(D, 1.0f)});
        tensors.push_back({p + "attn_q_norm.weight",         archi_mg::kMgGgmlF32, {HD}, make_f32_vec(HD, 3.87f)});
        tensors.push_back({p + "attn_k_norm.weight",         archi_mg::kMgGgmlF32, {HD}, make_f32_vec(HD, 1.0f)});

        tensors.push_back({p + "attn_q.weight",      q_types[il],           {D, QD},  make_quant_matrix(q_types[il], QD, D, rng)});
        tensors.push_back({p + "attn_gate.weight",   gate_types[il],        {D, QD},  make_quant_matrix(gate_types[il], QD, D, rng)});
        // Match real GSQ-RCO: attn_k and attn_v are Q8_0 on every layer!
        tensors.push_back({p + "attn_k.weight",      archi_mg::kMgGgmlQ8_0, {D, KVD}, make_quant_matrix(archi_mg::kMgGgmlQ8_0, KVD, D, rng)});
        tensors.push_back({p + "attn_v.weight",      archi_mg::kMgGgmlQ8_0, {D, KVD}, make_quant_matrix(archi_mg::kMgGgmlQ8_0, KVD, D, rng)});
        tensors.push_back({p + "attn_output.weight", o_types[il],           {QD, D},  make_quant_matrix(o_types[il], D, QD, rng)});
        tensors.push_back({p + "ffn_gate.weight",    fg_types[il],          {D, FF},  make_quant_matrix(fg_types[il], FF, D, rng)});
        tensors.push_back({p + "ffn_up.weight",      fu_types[il],          {D, FF},  make_quant_matrix(fu_types[il], FF, D, rng)});
        tensors.push_back({p + "ffn_down.weight",    fd_types[il],          {FF, D},  make_quant_matrix(fd_types[il], D, FF, rng)});
    }

    std::vector<uint8_t> buf;
    append_bytes(buf, "GGUF", 4u);
    append_val<uint32_t>(buf, 3u);
    append_val<uint64_t>(buf, static_cast<uint64_t>(tensors.size()));
    constexpr uint64_t n_kv = 13u;
    append_val<uint64_t>(buf, n_kv);

    auto add_kv_str = [&](const std::string& k, const std::string& v) {
        append_str(buf, k); append_val<uint32_t>(buf, 8u); append_str(buf, v);
    };
    auto add_kv_u32 = [&](const std::string& k, uint32_t v) {
        append_str(buf, k); append_val<uint32_t>(buf, 4u); append_val<uint32_t>(buf, v);
    };
    auto add_kv_f32 = [&](const std::string& k, float v) {
        append_str(buf, k); append_val<uint32_t>(buf, 6u); append_val<float>(buf, v);
    };

    add_kv_str("general.architecture", "muse-glimmer");
    add_kv_u32("muse-glimmer.block_count", L);
    add_kv_u32("muse-glimmer.embedding_length", D);
    add_kv_u32("muse-glimmer.feed_forward_length", FF);
    add_kv_u32("muse-glimmer.attention.head_count", H);
    add_kv_u32("muse-glimmer.attention.head_count_kv", KVH);
    add_kv_u32("muse-glimmer.attention.key_length", HD);
    add_kv_u32("muse-glimmer.attention.sliding_window", 16u);
    add_kv_u32("muse-glimmer.context_length", 128u);
    add_kv_f32("muse-glimmer.rope.freq_base", 500000.0f);
    add_kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    add_kv_f32("muse-glimmer.final_logit_softcapping", 30.0f);
    add_kv_f32("muse-glimmer.logit_scale", 1.0f);

    uint64_t cur_rel = 0u;
    constexpr uint64_t align = 32u;
    for (const auto& t : tensors) {
        append_str(buf, t.name);
        append_val<uint32_t>(buf, static_cast<uint32_t>(t.ne.size()));
        for (uint64_t d : t.ne) append_val<uint64_t>(buf, d);
        append_val<uint32_t>(buf, t.gtype);
        append_val<uint64_t>(buf, cur_rel);
        const uint64_t sz = static_cast<uint64_t>(t.data.size());
        cur_rel = ((cur_rel + sz + align - 1u) / align) * align;
    }
    while ((buf.size() % align) != 0u) buf.push_back(0u);
    const size_t data_base = buf.size();
    buf.resize(data_base + static_cast<size_t>(cur_rel), 0u);

    uint64_t write_rel = 0u;
    for (const auto& t : tensors) {
        std::memcpy(buf.data() + data_base + static_cast<size_t>(write_rel), t.data.data(), t.data.size());
        const uint64_t sz = static_cast<uint64_t>(t.data.size());
        write_rel = ((write_rel + sz + align - 1u) / align) * align;
    }

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return ofs.good();
}

} // namespace

int main() {
    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
    sycl::queue q(dev, sycl::property::queue::in_order{});
    const bool has_i8_xmx = archi_mg::kernels::detail_mg_q::mg_device_supports_int8_xmx_cached(dev);
    std::printf("[archi_mg_gsq_rco_quant_test] device=%s int8_xmx=%s\n",
                dev.get_info<sycl::info::device::name>().c_str(), has_i8_xmx ? "true" : "false");

    // -------------------------------------------------------------------------
    // 1. All 12 GSQ-RCO types + Q8_0 + IQ4_NL (14 formats) Kernel Parity
    // -------------------------------------------------------------------------
    const uint32_t all_types[] = {
        archi_mg::kMgGgmlQ8_0,
        archi_mg::kMgGgmlQ2_K,
        archi_mg::kMgGgmlQ3_K,
        archi_mg::kMgGgmlQ4_K,
        archi_mg::kMgGgmlQ6_K,
        archi_mg::kMgGgmlIQ2_XXS,
        archi_mg::kMgGgmlIQ2_XS,
        archi_mg::kMgGgmlIQ3_XXS,
        archi_mg::kMgGgmlIQ1_S,
        archi_mg::kMgGgmlIQ4_NL,
        archi_mg::kMgGgmlIQ3_S,
        archi_mg::kMgGgmlIQ2_S,
        archi_mg::kMgGgmlIQ4_XS,
        archi_mg::kMgGgmlIQ1_M,
        archi_mg::kMgGgmlQ2_0,
    };

    constexpr uint32_t N = 128u;
    constexpr uint32_t K = 512u;
    constexpr uint32_t kMaxT = 512u;
    uint32_t rng = 0x13579BDFu;

    std::vector<float> h_x(static_cast<size_t>(kMaxT) * K);
    for (size_t i = 0u; i < h_x.size(); ++i) {
        const int32_t r = static_cast<int32_t>(xorshift32(rng) & 0xFFFFu) - 32768;
        h_x[i] = static_cast<float>(r) / 32768.0f;
    }

    float* d_x = sycl::malloc_device<float>(h_x.size(), q);
    float* d_y = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * N, q);
    float* d_y2 = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * N, q);
    auto* d_xq81 = sycl::malloc_device<archi_mg::kernels::detail_mg_q::MgQ81Block>(16u * (K / 32u), q);
    auto* d_gq81 = sycl::malloc_device<own::iq_ggml::block_q8_1>(kMaxT * (K / 32u), q);
    int8_t* d_qs = sycl::malloc_device<int8_t>(static_cast<size_t>(kMaxT) * K, q);
    sycl::half2* d_ds = sycl::malloc_device<sycl::half2>(static_cast<size_t>(kMaxT) * (K / 32u), q);
    uint32_t* d_active_m = sycl::malloc_device<uint32_t>(1u, q);
    q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(float)).wait();

    for (uint32_t gtype : all_types) {
        const char* tname = archi_mg::mg_ggml_type_name(gtype);
        const std::vector<uint8_t> h_w = make_quant_matrix(gtype, N, K, rng);
        MG6_CHECK(!h_w.empty(), (std::string("make_quant_matrix ") + tname).c_str());
        uint8_t* d_w = sycl::malloc_device<uint8_t>(h_w.size(), q);
        q.memcpy(d_w, h_w.data(), h_w.size()).wait();

        // (a) T=1 GEMV (overwrite + accumulate)
        {
            std::vector<float> y_ref, y_gpu(N, 0.0f);
            cpu_matmul_ref(h_w, gtype, h_x, y_ref, 1u, N, K);
            archi_mg::kernels::launch_mg_quantize_q81(q, d_x, d_xq81, K);
            archi_mg::kernels::launch_mg_quantize_ggml_q81(q, d_x, d_gq81, 1u, K);
            archi_mg::kernels::launch_mg_gemv_t1(q, d_w, gtype, d_x, d_y, N, K, false, d_xq81, d_gq81);
            q.memcpy(y_gpu.data(), d_y, N * sizeof(float)).wait();
            double ma = 0.0;
            const double rel = rel_l2_err(y_gpu.data(), y_ref.data(), N, ma);
            MG6_CHECK(rel < 0.025, (std::string("T=1 GEMV parity ") + tname + " rel=" + std::to_string(rel)).c_str());

            // Also save T=1 output for strict T=1 vs T=8 row-0 comparison
            const std::vector<float> y_t1_saved = y_gpu;
            {
                std::vector<float> y_m8(static_cast<size_t>(8u) * N, 0.0f);
                const uint32_t act8 = 8u;
                q.memcpy(d_active_m, &act8, sizeof(uint32_t));
                archi_mg::kernels::launch_mg_quantize_q81_soa(q, d_x, d_qs, d_ds, 8u, K, d_active_m);
                archi_mg::kernels::launch_mg_quantize_q81_batch(q, d_x, d_xq81, 8u, K, d_active_m);
                archi_mg::kernels::launch_mg_quantize_ggml_q81(q, d_x, d_gq81, 8u, K, d_active_m);
                archi_mg::kernels::launch_mg_linear(q, d_w, gtype, d_x, d_y, 8u, N, K,
                                                    nullptr, 0u, false, d_xq81, nullptr, nullptr, d_active_m, d_qs, d_ds, d_gq81);
                q.memcpy(y_m8.data(), d_y, y_m8.size() * sizeof(float)).wait();
                double ma18 = 0.0;
                const double rel18 = rel_l2_err(y_t1_saved.data(), y_m8.data(), N, ma18);
                std::printf("  [t1_vs_m8] %-8s rel_cpu=%.5f rel_1v8=%.6e max_abs_1v8=%.6e\n", tname, rel, rel18, ma18);
                MG6_CHECK(rel18 < 1e-3, (std::string("T=1 vs M=8 consistency ") + tname + " rel18=" + std::to_string(rel18)).c_str());
            }

            // Accumulate mode (Y starts at 1.5 -> expect 1.5 + y_ref)
            std::vector<float> y_init(N, 1.5f), y_acc(N, 0.0f);
            q.memcpy(d_y, y_init.data(), N * sizeof(float)).wait();
            archi_mg::kernels::launch_mg_gemv_t1(q, d_w, gtype, d_x, d_y, N, K, true, d_xq81, d_gq81);
            q.memcpy(y_acc.data(), d_y, N * sizeof(float)).wait();
            std::vector<float> y_exp(N);
            for (uint32_t i = 0u; i < N; ++i) y_exp[i] = 1.5f + y_ref[i];
            const double rel_acc = rel_l2_err(y_acc.data(), y_exp.data(), N, ma);
            MG6_CHECK(rel_acc < 0.025, (std::string("T=1 GEMV acc ") + tname + " rel=" + std::to_string(rel_acc)).c_str());
        }

        // (b) Verify T=8 with d_active_m=5 mask + Verify T=16 with d_active_m=11 mask
        for (auto [T_full, act_m] : std::vector<std::pair<uint32_t, uint32_t>>{{8u, 5u}, {16u, 11u}}) {
            std::vector<float> y_ref, y_gpu(static_cast<size_t>(T_full) * N, -777.0f);
            cpu_matmul_ref(h_w, gtype, h_x, y_ref, act_m, N, K);
            q.memcpy(d_y, y_gpu.data(), y_gpu.size() * sizeof(float));
            q.memcpy(d_active_m, &act_m, sizeof(uint32_t));
            archi_mg::kernels::launch_mg_quantize_q81_soa(q, d_x, d_qs, d_ds, T_full, K, d_active_m);
            archi_mg::kernels::launch_mg_quantize_q81_batch(q, d_x, d_xq81, T_full, K, d_active_m);
            archi_mg::kernels::launch_mg_quantize_ggml_q81(q, d_x, d_gq81, T_full, K, d_active_m);
            archi_mg::kernels::launch_mg_linear(q, d_w, gtype, d_x, d_y, T_full, N, K,
                                                nullptr, 0u, false, d_xq81, nullptr, nullptr, d_active_m, d_qs, d_ds, d_gq81);
            q.memcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float)).wait();
            double ma = 0.0;
            const double rel = rel_l2_err(y_gpu.data(), y_ref.data(), static_cast<size_t>(act_m) * N, ma);
            MG6_CHECK(rel < 0.025, (std::string("Verify T=") + std::to_string(T_full) + " active=" + std::to_string(act_m) + " " + tname + " rel=" + std::to_string(rel)).c_str());
            // Ensure inactive tail rows were NOT overwritten when XMX path ran
            if (has_i8_xmx) {
                bool tail_untouched = true;
                for (size_t i = static_cast<size_t>(act_m) * N; i < y_gpu.size(); ++i) {
                    if (y_gpu[i] != -777.0f) { tail_untouched = false; break; }
                }
                MG6_CHECK(tail_untouched, (std::string("d_active_m tail preserved ") + tname).c_str());
            }
        }

        // (c) Zero-Scratch Prefill T=64 & T=512 (d_bf16_scratch == nullptr!)
        for (uint32_t Tp : {64u, 512u}) {
            std::vector<float> y_ref, y_gpu(static_cast<size_t>(Tp) * N, 0.0f);
            cpu_matmul_ref(h_w, gtype, h_x, y_ref, Tp, N, K);
            archi_mg::kernels::launch_mg_quantize_q81_soa(q, d_x, d_qs, d_ds, Tp, K, nullptr);
            if (!has_i8_xmx) {
                archi_mg::kernels::launch_mg_quantize_ggml_q81(q, d_x, d_gq81, Tp, K, nullptr);
            }
            archi_mg::kernels::launch_mg_linear(q, d_w, gtype, d_x, d_y, Tp, N, K,
                                                nullptr, 0u, false, nullptr, nullptr, nullptr, nullptr, d_qs, d_ds,
                                                has_i8_xmx ? nullptr : d_gq81);
            q.memcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float)).wait();
            double ma = 0.0;
            const double rel = rel_l2_err(y_gpu.data(), y_ref.data(), y_gpu.size(), ma);
            MG6_CHECK(rel < 0.025, (std::string("Prefill T=") + std::to_string(Tp) + " " + tname + " rel=" + std::to_string(rel)).c_str());
        }

        sycl::free(d_w, q);
    }

    // -------------------------------------------------------------------------
    // 2. Phase MG-6B Homogeneous & Heterogeneous Pair Fusion Parity
    // -------------------------------------------------------------------------
    {
        const std::vector<std::pair<uint32_t, uint32_t>> pairs = {
            {archi_mg::kMgGgmlQ8_0,    archi_mg::kMgGgmlQ8_0},    // wk+wv homogeneous Q8_0
            {archi_mg::kMgGgmlIQ3_XXS, archi_mg::kMgGgmlIQ3_XXS}, // homogeneous IQ3_XXS
            {archi_mg::kMgGgmlQ2_K,    archi_mg::kMgGgmlQ2_K},    // homogeneous Q2_K
            {archi_mg::kMgGgmlIQ3_XXS, archi_mg::kMgGgmlIQ2_S},   // heterogeneous wq+wgate
            {archi_mg::kMgGgmlQ2_0,    archi_mg::kMgGgmlIQ3_S},   // heterogeneous Q2_0+IQ3_S
            {archi_mg::kMgGgmlQ2_K,    archi_mg::kMgGgmlIQ4_XS},  // heterogeneous Q2_K+IQ4_XS
        };
        for (auto [t1, t2] : pairs) {
            const auto h_w1 = make_quant_matrix(t1, N, K, rng);
            const auto h_w2 = make_quant_matrix(t2, N, K, rng);
            uint8_t* d_w1 = sycl::malloc_device<uint8_t>(h_w1.size(), q);
            uint8_t* d_w2 = sycl::malloc_device<uint8_t>(h_w2.size(), q);
            q.memcpy(d_w1, h_w1.data(), h_w1.size());
            q.memcpy(d_w2, h_w2.data(), h_w2.size()).wait();

            std::vector<float> r1, r2, g1(N), g2(N);
            cpu_matmul_ref(h_w1, t1, h_x, r1, 1u, N, K);
            cpu_matmul_ref(h_w2, t2, h_x, r2, 1u, N, K);

            archi_mg::kernels::launch_mg_quantize_ggml_q81(q, d_x, d_gq81, 1u, K);
            if (t1 == archi_mg::kMgGgmlQ8_0 && t2 == archi_mg::kMgGgmlQ8_0) {
                archi_mg::kernels::launch_mg_q80_gemv_t1_pair(q, d_w1, d_y, d_w2, d_y2, d_gq81, N, K);
            } else {
                const bool ok = archi_mg::kernels::launch_mg_iq_gemv_t1_mixed_pair(
                    q, d_w1, t1, d_y, d_w2, t2, d_y2, d_gq81, N, K);
                MG6_CHECK(ok, "launch_mg_iq_gemv_t1_mixed_pair returned true");
            }
            q.memcpy(g1.data(), d_y, N * sizeof(float));
            q.memcpy(g2.data(), d_y2, N * sizeof(float)).wait();
            double ma1 = 0.0, ma2 = 0.0;
            const double e1 = rel_l2_err(g1.data(), r1.data(), N, ma1);
            const double e2 = rel_l2_err(g2.data(), r2.data(), N, ma2);
            MG6_CHECK(e1 < 0.025 && e2 < 0.025,
                      (std::string("Pair T=1 ") + archi_mg::mg_ggml_type_name(t1) + "+" +
                       archi_mg::mg_ggml_type_name(t2) + " e1=" + std::to_string(e1) + " e2=" + std::to_string(e2)).c_str());

            // Multi-col pair T=8 and T=64
            for (uint32_t Tp : {8u, 64u}) {
                std::vector<float> rm1, rm2, gm1(static_cast<size_t>(Tp) * N), gm2(static_cast<size_t>(Tp) * N);
                cpu_matmul_ref(h_w1, t1, h_x, rm1, Tp, N, K);
                cpu_matmul_ref(h_w2, t2, h_x, rm2, Tp, N, K);
                archi_mg::kernels::launch_mg_quantize_q81_soa(q, d_x, d_qs, d_ds, Tp, K);
                archi_mg::kernels::launch_mg_quantize_ggml_q81(q, d_x, d_gq81, Tp, K);
                archi_mg::kernels::launch_mg_gemm_multicol_pair(q, d_w1, t1, d_y, d_w2, t2, d_y2,
                                                                d_x, Tp, N, K, nullptr, nullptr, nullptr, 0u,
                                                                nullptr, nullptr, d_qs, d_ds, d_gq81);
                q.memcpy(gm1.data(), d_y, gm1.size() * sizeof(float));
                q.memcpy(gm2.data(), d_y2, gm2.size() * sizeof(float)).wait();
                const double em1 = rel_l2_err(gm1.data(), rm1.data(), gm1.size(), ma1);
                const double em2 = rel_l2_err(gm2.data(), rm2.data(), gm2.size(), ma2);
                MG6_CHECK(em1 < 0.025 && em2 < 0.025,
                          (std::string("Pair T=") + std::to_string(Tp) + " " + archi_mg::mg_ggml_type_name(t1) + "+" +
                           archi_mg::mg_ggml_type_name(t2)).c_str());
            }

            // Phase MG-6.1B: Direct WG-uniform heterogeneous Multi-Col pair test (M=8 active=5, M=16 active=11)
            if (has_i8_xmx && t1 != t2) {
                for (auto [Tp, act_m] : std::vector<std::pair<uint32_t, uint32_t>>{{8u, 5u}, {16u, 11u}}) {
                    std::vector<float> rm1, rm2;
                    std::vector<float> gm1(static_cast<size_t>(Tp) * N, -555.0f);
                    std::vector<float> gm2(static_cast<size_t>(Tp) * N, -555.0f);
                    cpu_matmul_ref(h_w1, t1, h_x, rm1, act_m, N, K);
                    cpu_matmul_ref(h_w2, t2, h_x, rm2, act_m, N, K);
                    q.memcpy(d_y, gm1.data(), gm1.size() * sizeof(float));
                    q.memcpy(d_y2, gm2.data(), gm2.size() * sizeof(float));
                    const uint32_t* act_ptr = (act_m < Tp) ? d_active_m : nullptr;
                    if (act_ptr) q.memcpy(d_active_m, &act_m, sizeof(uint32_t));
                    archi_mg::kernels::launch_mg_quantize_q81_soa(q, d_x, d_qs, d_ds, Tp, K, act_ptr);
                    const bool ok_mx = archi_mg::kernels::launch_mg_iq_vnni_xmx_mixed_pair_soa(
                        q, d_w1, t1, d_y, d_w2, t2, d_y2, d_qs, d_ds, Tp, N, K, act_ptr);
                    MG6_CHECK(ok_mx, "launch_mg_iq_vnni_xmx_mixed_pair_soa returned true");
                    q.memcpy(gm1.data(), d_y, gm1.size() * sizeof(float));
                    q.memcpy(gm2.data(), d_y2, gm2.size() * sizeof(float)).wait();
                    const double em1 = rel_l2_err(gm1.data(), rm1.data(), static_cast<size_t>(act_m) * N, ma1);
                    const double em2 = rel_l2_err(gm2.data(), rm2.data(), static_cast<size_t>(act_m) * N, ma2);
                    MG6_CHECK(em1 < 0.025 && em2 < 0.025,
                              (std::string("MixedXMX T=") + std::to_string(Tp) + " act=" + std::to_string(act_m) + " " +
                               archi_mg::mg_ggml_type_name(t1) + "+" + archi_mg::mg_ggml_type_name(t2) +
                               " e1=" + std::to_string(em1) + " e2=" + std::to_string(em2)).c_str());
                    if (act_m < Tp) {
                        bool tail_ok = true;
                        for (size_t i = static_cast<size_t>(act_m) * N; i < gm1.size(); ++i) {
                            if (gm1[i] != -555.0f || gm2[i] != -555.0f) { tail_ok = false; break; }
                        }
                        MG6_CHECK(tail_ok, "MixedXMX d_active_m tail preserved");
                    }
                }
            }

            sycl::free(d_w1, q);
            sycl::free(d_w2, q);
        }
    }

    sycl::free(d_x, q);
    sycl::free(d_y, q);
    sycl::free(d_y2, q);
    sycl::free(d_xq81, q);
    sycl::free(d_gq81, q);
    sycl::free(d_qs, q);
    sycl::free(d_ds, q);
    sycl::free(d_active_m, q);

    // -------------------------------------------------------------------------
    // 3. Synthetic GSQ-RCO E2E + Zero-Scratch + UMA Partial MapViewOfFile 0-ULP
    // -------------------------------------------------------------------------
    const auto tmp_path = (std::filesystem::temp_directory_path() / "archi_mg6_gsq_rco_synth.gguf").string();
    MG6_CHECK(build_synthetic_gsq_rco_gguf(tmp_path), "build_synthetic_gsq_rco_gguf");

    // 3a. Verify UMA partial MapViewOfFile remap preserves token_embd 0-ULP bit-exactness
    {
        archi_mg::MgGgufModel m;
        std::string err;
        MG6_CHECK(m.load(tmp_path, err), ("MgGgufModel::load " + err).c_str());
        const size_t full_map_bytes = m.mapped_bytes();
        const uint32_t D = m.config().hidden_size;
        const uint32_t V = m.config().vocab_size;
        const uint32_t check_ids[3] = {0u, V / 2u, V - 1u};
        std::vector<float> before[3];
        for (int k = 0; k < 3; ++k) {
            before[k].resize(D);
            const auto& te = m.token_embd();
            MG6_CHECK(archi_mg::mg_dequantize_row_cpu(te.data + static_cast<size_t>(check_ids[k]) * te.row_bytes,
                                                      te.gtype, D, before[k].data()),
                      "dequant token_embd before remap");
        }
        MG6_CHECK(m.release_device_uploaded_mmap_on_uma(err), ("UMA partial remap " + err).c_str());
        MG6_CHECK(m.is_uma_partial_mapped(), "is_uma_partial_mapped == true");
        MG6_CHECK(m.mapped_bytes() < full_map_bytes, "partial mapped_bytes < full_map_bytes");
        for (int k = 0; k < 3; ++k) {
            std::vector<float> after(D);
            const auto& te = m.token_embd();
            MG6_CHECK(archi_mg::mg_dequantize_row_cpu(te.data + static_cast<size_t>(check_ids[k]) * te.row_bytes,
                                                      te.gtype, D, after.data()),
                      "dequant token_embd after remap");
            const bool exact = (std::memcmp(before[k].data(), after.data(), D * sizeof(float)) == 0);
            MG6_CHECK(exact, "token_embd 0-ULP bit-identical after UMA partial remap");
        }
        m.close();
    }

    // 3b. Full MgEngine E2E (keep_host_weights_for_cpu_check=true -> CPU ref vs GPU Prefill + Decode + Verify M=8)
    {
        archi_mg::MgEngine eng;
        archi_mg::MgEngineConfig cfg{};
        cfg.model_path = tmp_path;
        cfg.max_ctx = 64u;
        cfg.prefill_chunk = 32u;
        cfg.enable_eviction_guard = false;
        cfg.keep_host_weights_for_cpu_check = true;
        std::string err;
        MG6_CHECK(eng.load(cfg, err), ("MgEngine::load synthetic GSQ-RCO: " + err).c_str());
        if (has_i8_xmx) {
            MG6_CHECK(eng.bf16_scratch_bytes() == 0u, "d_bf16_scratch_ == 0 B on GSQ-RCO model");
        }

        const std::vector<int32_t> prompt = {1, 5, 17, 42, 63, 7, 19, 100};
        std::vector<float> logits_cpu, logits_gpu;
        MG6_CHECK(eng.forward_cpu_reference(prompt, logits_cpu, err), ("CPU ref: " + err).c_str());
        MG6_CHECK(eng.forward_prefill(prompt, logits_gpu, err), ("GPU prefill: " + err).c_str());
        double ma = 0.0;
        const double rel_pf = rel_l2_err(logits_gpu.data(), logits_cpu.data(), logits_cpu.size(), ma);
        double dot = 0.0, na = 0.0, nb = 0.0;
        int32_t arg_cpu = 0, arg_gpu = 0;
        for (size_t i = 0u; i < logits_cpu.size(); ++i) {
            dot += static_cast<double>(logits_gpu[i]) * static_cast<double>(logits_cpu[i]);
            na += static_cast<double>(logits_gpu[i]) * static_cast<double>(logits_gpu[i]);
            nb += static_cast<double>(logits_cpu[i]) * static_cast<double>(logits_cpu[i]);
            if (logits_cpu[i] > logits_cpu[arg_cpu]) arg_cpu = static_cast<int32_t>(i);
            if (logits_gpu[i] > logits_gpu[arg_gpu]) arg_gpu = static_cast<int32_t>(i);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        std::printf("[archi_mg_gsq_rco_quant_test] E2E synthetic GSQ-RCO prefill: cos=%.6f max_abs=%.6f rel=%.6f top1(cpu=%d gpu=%d)\n",
                    cos_sim, ma, rel_pf, arg_cpu, arg_gpu);
        MG6_CHECK(cos_sim > 0.995 && rel_pf < 0.10, ("E2E synthetic GSQ-RCO prefill parity cos=" + std::to_string(cos_sim) + " rel=" + std::to_string(rel_pf)).c_str());
        MG6_CHECK(arg_cpu == arg_gpu, "E2E synthetic GSQ-RCO top-1 argmax matches CPU");

        // Decode 1 token Graph ON vs OFF
        std::vector<float> l_dec_g, l_dec_ng;
        MG6_CHECK(eng.forward_decode_one(11, l_dec_g, err, false), ("decode graph ON: " + err).c_str());
        eng.truncate_kv(static_cast<uint32_t>(prompt.size()));
        MG6_CHECK(eng.forward_decode_one(11, l_dec_ng, err, true), ("decode graph OFF: " + err).c_str());
        const double rel_gr = rel_l2_err(l_dec_g.data(), l_dec_ng.data(), l_dec_g.size(), ma);
        MG6_CHECK(rel_gr < 1e-5, ("decode graph ON vs OFF parity rel=" + std::to_string(rel_gr)).c_str());
    }

    // 3c. Phase MG-6C 4-Gear adaptive verify ratio calibration check
    {
        archi_mg::MgDraftGearController c_b70, c_258v;
        c_b70.configure_for_verify_ratio(1.135);
        c_258v.configure_for_verify_ratio(1.22);
        MG6_CHECK(c_b70.gear3_enter_threshold() >= 4.50 && c_b70.gear3_enter_threshold() < 4.60, "B70 Gear3 enter ~4.50");
        MG6_CHECK(c_258v.gear3_enter_threshold() > c_b70.gear3_enter_threshold(), "258V higher ratio raises Gear3 enter");
        MG6_CHECK(c_258v.gear3_exit_threshold() > c_b70.gear3_exit_threshold(), "258V higher ratio raises Gear3 exit");
        MG6_CHECK(c_258v.gear2_full_streak_for_gear3() == 3u, "258V requires 3 consecutive 8/8 accepts for Gear3");
    }

    // 3d. Phase MG-6.1A/C ALU parity (ksigns odd-parity & IQ4_NL SWAR) + default MIXED_PAIR=1 check
    {
        bool ksigns_ok = true;
        for (uint32_t i = 0u; i < 128u; ++i) {
            if (archi_mg::kernels::detail_mg_iq::mg_ksigns_byte(i) != own::iq_ggml::ksigns_iq2xs[i]) {
                ksigns_ok = false;
                break;
            }
            // Also verify high bit ignored when raw >= 128
            if (archi_mg::kernels::detail_mg_iq::mg_ksigns_byte(i | 0x80u) != own::iq_ggml::ksigns_iq2xs[i]) {
                ksigns_ok = false;
                break;
            }
        }
        MG6_CHECK(ksigns_ok, "mg_ksigns_byte 128/128 bit-exact vs ksigns_iq2xs");

        bool iq4_swar_ok = true;
        for (uint32_t a = 0u; a < 16u; ++a) {
            const uint32_t b = (a + 3u) & 15u, c = (a + 7u) & 15u, d = (a + 11u) & 15u;
            const uint32_t packed_lo = a | (b << 8) | (c << 16) | (d << 24);
            const uint32_t got = archi_mg::kernels::detail_mg_iq::mg_iq4_lut4_swar(packed_lo);
            const uint8_t e0 = static_cast<uint8_t>(own::iq_ggml::kvalues_iq4nl[a]);
            const uint8_t e1 = static_cast<uint8_t>(own::iq_ggml::kvalues_iq4nl[b]);
            const uint8_t e2 = static_cast<uint8_t>(own::iq_ggml::kvalues_iq4nl[c]);
            const uint8_t e3 = static_cast<uint8_t>(own::iq_ggml::kvalues_iq4nl[d]);
            const uint32_t exp = static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 8) |
                                 (static_cast<uint32_t>(e2) << 16) | (static_cast<uint32_t>(e3) << 24);
            if (got != exp) { iq4_swar_ok = false; break; }
        }
        MG6_CHECK(iq4_swar_ok, "mg_iq4_lut4_swar 16/16 bit-exact vs kvalues_iq4nl");

        const char* env_mp = std::getenv("ARCHI_MG_MIXED_PAIR");
        if (!env_mp || !env_mp[0]) {
            MG6_CHECK(archi_mg::kernels::detail_mg_iq::mg_mixed_pair_mode() >= 1,
                      "mg_mixed_pair_mode defaults to >= 1 in Phase MG-6.1C");
        }

        // Large-N (N=2112 > 2048) ROWS_PER_SG=4 T=1 single & mixed-pair parity check
        {
            const uint32_t N_big = 2112u;
            const auto h_w1 = make_quant_matrix(archi_mg::kMgGgmlIQ3_XXS, N_big, K, rng);
            const auto h_w2 = make_quant_matrix(archi_mg::kMgGgmlIQ2_S, N_big, K, rng);
            float* dx = sycl::malloc_device<float>(K, q);
            auto* dgq81 = sycl::malloc_device<own::iq_ggml::block_q8_1>(K / 32u, q);
            uint8_t* dw1 = sycl::malloc_device<uint8_t>(h_w1.size(), q);
            uint8_t* dw2 = sycl::malloc_device<uint8_t>(h_w2.size(), q);
            float* dy1 = sycl::malloc_device<float>(N_big, q);
            float* dy2 = sycl::malloc_device<float>(N_big, q);
            q.memcpy(dx, h_x.data(), K * sizeof(float));
            q.memcpy(dw1, h_w1.data(), h_w1.size());
            q.memcpy(dw2, h_w2.data(), h_w2.size()).wait();
            archi_mg::kernels::launch_mg_quantize_ggml_q81(q, dx, dgq81, 1u, K);

            std::vector<float> r1, r2, g1(N_big), g2(N_big);
            cpu_matmul_ref(h_w1, archi_mg::kMgGgmlIQ3_XXS, h_x, r1, 1u, N_big, K);
            cpu_matmul_ref(h_w2, archi_mg::kMgGgmlIQ2_S, h_x, r2, 1u, N_big, K);

            archi_mg::kernels::launch_mg_iq_gemv_t1(q, dw1, archi_mg::kMgGgmlIQ3_XXS, dgq81, dy1, N_big, K, false);
            q.memcpy(g1.data(), dy1, N_big * sizeof(float)).wait();
            double ma1 = 0.0, ma2 = 0.0;
            const double es1 = rel_l2_err(g1.data(), r1.data(), N_big, ma1);
            MG6_CHECK(es1 < 0.025, ("Large-N ROWS_PER_SG=4 single IQ3_XXS rel=" + std::to_string(es1)).c_str());

            const bool okp = archi_mg::kernels::launch_mg_iq_gemv_t1_mixed_pair(
                q, dw1, archi_mg::kMgGgmlIQ3_XXS, dy1, dw2, archi_mg::kMgGgmlIQ2_S, dy2, dgq81, N_big, K);
            MG6_CHECK(okp, "Large-N mixed pair returned true");
            q.memcpy(g1.data(), dy1, N_big * sizeof(float));
            q.memcpy(g2.data(), dy2, N_big * sizeof(float)).wait();
            const double ep1 = rel_l2_err(g1.data(), r1.data(), N_big, ma1);
            const double ep2 = rel_l2_err(g2.data(), r2.data(), N_big, ma2);
            MG6_CHECK(ep1 < 0.025 && ep2 < 0.025, ("Large-N mixed pair IQ3_XXS+IQ2_S ep1=" + std::to_string(ep1) + " ep2=" + std::to_string(ep2)).c_str());

            sycl::free(dx, q); sycl::free(dgq81, q);
            sycl::free(dw1, q); sycl::free(dw2, q); sycl::free(dy1, q); sycl::free(dy2, q);
        }
    }

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    std::printf("[archi_mg_gsq_rco_quant_test] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
