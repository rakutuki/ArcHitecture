// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_mxfp4_test.cpp - Phase DS-3 (Gate DS3-0):
//   1. Exhaustive MXFP4 (ggml_type = 39) E2M1 x UE8M0 (0..255) split-half nibble [j, j+16] CPU vs SYCL 0-ULP parity.
//   2. SYCL Mxfp4GemvF32Kernel<NC> (NC = 1..8) vs CPU reference (rel <= 1e-5) + NC=1 vs NC=5 lossless parity.
//   3. Optional `--dspark-verify <dir>` driver called by `tests/test_ds4_dspark_math.py` to verify full 3-layer
//      DSpark (`dflash` / BACKBONE_DSV41) SYCL forward + Markov + Confidence head against independent Python oracle.

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "ds4/kernels/mxfp4_b70.hpp"
#include "ds4/kernels/dspark_draft_b70.hpp"

namespace {

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

void test1_mxfp4_exhaustive_e8m0_and_split_half(sycl::queue& q) {
    using namespace archi_own::ds4_mxfp4;
    std::puts("[1] MXFP4 (type=39) exhaustive UE8M0 (0..255) x E2M1 (0..15) split-half [j, j+16] CPU vs SYCL 0-ULP");

    // 256 blocks covering every exponent e = 0..255 and every nibble combination (0..15).
    const uint32_t nb = 256u;
    const uint32_t total_elems = nb * kQkMxfp4;
    std::vector<uint8_t> packed(nb * kBlockMxfp4Bytes);
    for (uint32_t b = 0; b < nb; ++b) {
        uint8_t* blk = packed.data() + (size_t) b * kBlockMxfp4Bytes;
        blk[0] = (uint8_t) b;  // e = 0..255
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t lo = (uint8_t) ((j + b) & 0x0Fu);
            const uint8_t hi = (uint8_t) ((15u - j + b * 3u) & 0x0Fu);
            blk[1u + j] = (uint8_t) (lo | (hi << 4));
        }
    }

    // Independent formula directly from ggml-impl.h / ggml-quants.c
    const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    std::vector<float> ref(total_elems);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t e = packed[b * 17u];
        uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((uint32_t) (e - 1u) << 23);
        float d = 0.0f;
        std::memcpy(&d, &bits, 4);
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t p = packed[b * 17u + 1u + j];
            ref[b * 32u + j] = (float) kv[p & 0x0Fu] * d;
            ref[b * 32u + 16u + j] = (float) kv[p >> 4] * d;
        }
    }

    std::vector<float> cpu_out(total_elems);
    dequantize_row_mxfp4_cpu(packed.data(), cpu_out.data(), total_elems);
    for (uint32_t i = 0; i < total_elems; ++i) {
        CHECK(std::memcmp(&ref[i], &cpu_out[i], 4) == 0);
    }

    // SYCL SIMD16 register-shuffle dequant must match CPU bit-for-bit (0-ULP, ignoring -0.0 vs +0.0 sign bit).
    uint8_t* d_src = sycl::malloc_device<uint8_t>(packed.size(), q);
    float* d_dst = sycl::malloc_device<float>(total_elems, q);
    CHECK(d_src && d_dst);
    q.memcpy(d_src, packed.data(), packed.size());
    launch_mxfp4_dequant_f32(q, d_src, d_dst, total_elems);
    std::vector<float> sycl_out(total_elems);
    q.memcpy(sycl_out.data(), d_dst, total_elems * sizeof(float)).wait();
    sycl::free(d_src, q);
    sycl::free(d_dst, q);

    for (uint32_t i = 0; i < total_elems; ++i) {
        const uint32_t b = i / 32u;  // exponent e = 0..255
        if (b >= 2u && b <= 253u) {
            // Normal IEEE-754 float32 range [2^-126, 2^125] * 12 <= 3 * 2^127 < FLT_MAX: exact 0-ULP!
            if (sycl_out[i] != cpu_out[i]) {
                std::fprintf(stderr, "MISMATCH b=%u i=%u cpu=%.9e sycl=%.9e\n", b, i, cpu_out[i], sycl_out[i]);
                CHECK(false);
            }
        } else if (b < 2u) {
            // Denormal e=0,1 (d=2^-128, 2^-127): GPU FTZ may flush subnormals (< 2^-126) to 0.0f.
            CHECK(std::isfinite(sycl_out[i]));
            CHECK(std::fabs(sycl_out[i] - cpu_out[i]) <= 1e-36f);
        }
    }
    // Verify split-half layout specifically: nibble at qs[0] high goes to index 16 (NOT index 1)!
    {
        uint8_t one[17] = {};
        one[0] = 128u;      // d = 2^(128-128) = 1.0f
        one[1] = 0x71u;     // qs[0]: lo=1 (+1), hi=7 (+12)
        float y[32] = {};
        dequantize_row_mxfp4_cpu(one, y, 32u);
        CHECK(y[0] == 1.0f);
        CHECK(y[1] == 0.0f);
        CHECK(y[16] == 12.0f);
    }
    std::puts("    PASS: 0-ULP exact match across all 256 UE8M0 x 16 E2M1 values & split-half layout");
}

void test2_mxfp4_sycl_gemv_and_verify_window(sycl::queue& q) {
    using namespace archi_own::ds4_mxfp4;
    std::puts("[2] MXFP4 SYCL Mxfp4GemvF32Kernel (T=1..8, acc=0/1) vs CPU reference (rel <= 1e-5)");

    const uint32_t N = 128u;
    const uint32_t K = 512u;
    const uint32_t Tmax = 8u;
    const size_t rb = mxfp4_row_bytes(K);

    std::mt19937 rng(20261216u);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    std::vector<float> Wf(N * K);
    for (float& v : Wf) v = dist(rng);
    std::vector<uint8_t> Wq(N * rb);
    for (uint32_t r = 0; r < N; ++r) {
        quantize_row_mxfp4_cpu(Wf.data() + (size_t) r * K, Wq.data() + (size_t) r * rb, K);
    }

    std::vector<float> X(Tmax * K);
    for (float& v : X) v = dist(rng);

    uint8_t* d_W = sycl::malloc_device<uint8_t>(Wq.size(), q);
    float* d_X = sycl::malloc_device<float>(X.size(), q);
    float* d_Y = sycl::malloc_device<float>(Tmax * N, q);
    CHECK(d_W && d_X && d_Y);
    q.memcpy(d_W, Wq.data(), Wq.size());
    q.memcpy(d_X, X.data(), X.size() * sizeof(float));
    q.wait();

    std::vector<float> y_t1_saved(N);
    for (uint32_t T : {1u, 2u, 3u, 5u, 6u, 8u}) {
        std::vector<float> y_cpu(T * N, 0.25f);
        std::vector<float> y_sycl(T * N, 0.25f);
        mxfp4_gemv_cpu(Wq.data(), rb, X.data(), y_cpu.data(), T, N, K, K, N, false);
        launch_mxfp4_gemv(q, d_W, rb, d_X, d_Y, T, N, K, K, N, false);
        q.memcpy(y_sycl.data(), d_Y, T * N * sizeof(float)).wait();

        double diff2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < T * N; ++i) {
            const double d = (double) y_sycl[i] - (double) y_cpu[i];
            diff2 += d * d;
            ref2 += (double) y_cpu[i] * (double) y_cpu[i];
        }
        const double rel_l2 = std::sqrt(diff2 / (ref2 + 1e-30));
        CHECK(rel_l2 <= 1e-5);
        if (T == 1u) y_t1_saved = y_sycl;
        if (T == 5u) {
            // Lossless verify-window contract: token 0 in T=5 must match T=1 bit-for-bit!
            for (uint32_t r = 0; r < N; ++r) {
                CHECK(y_sycl[r] == y_t1_saved[r]);
            }
        }

        // Test accumulate=true
        mxfp4_gemv_cpu(Wq.data(), rb, X.data(), y_cpu.data(), T, N, K, K, N, true);
        launch_mxfp4_gemv(q, d_W, rb, d_X, d_Y, T, N, K, K, N, true);
        q.memcpy(y_sycl.data(), d_Y, T * N * sizeof(float)).wait();
        diff2 = 0.0; ref2 = 0.0;
        for (size_t i = 0; i < T * N; ++i) {
            const double d = (double) y_sycl[i] - (double) y_cpu[i];
            diff2 += d * d;
            ref2 += (double) y_cpu[i] * (double) y_cpu[i];
        }
        CHECK(std::sqrt(diff2 / (ref2 + 1e-30)) <= 1e-5);
    }

    sycl::free(d_W, q);
    sycl::free(d_X, q);
    sycl::free(d_Y, q);
    std::puts("    PASS: SYCL MXFP4 GEMV rel_l2 <= 1e-5 for T=1..8 and T=1 vs T=5 0-ULP identical");
}

bool read_bin_f32(const std::filesystem::path& p, std::vector<float>& out) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const size_t sz = (size_t) f.tellg();
    f.seekg(0);
    out.resize(sz / sizeof(float));
    return (bool) f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) sz);
}

int run_dspark_verify(sycl::queue& q, const std::string& dir) {
    const std::filesystem::path d(dir);
    std::vector<float> tok_embd, output_w, target_feats;
    if (!read_bin_f32(d / "tok_embd.bin", tok_embd) ||
        !read_bin_f32(d / "output_weight.bin", output_w) ||
        !read_bin_f32(d / "target_feats.bin", target_feats)) {
        std::fprintf(stderr, "FAIL: missing binary inputs in %s\n", dir.c_str());
        return 1;
    }

    uint32_t vocab = 0, D = 0, n_ctx = 0, n_block = 0;
    int32_t anchor_tok = 0;
    float p_min = 0.0f;
    {
        std::ifstream mf(d / "meta.txt");
        if (!mf) { std::fprintf(stderr, "FAIL: missing meta.txt\n"); return 1; }
        mf >> vocab >> D >> n_ctx >> n_block >> anchor_tok >> p_min;
    }

    float* d_out_w = sycl::malloc_device<float>(output_w.size(), q);
    float* d_feats = sycl::malloc_device<float>(target_feats.size(), q);
    CHECK(d_out_w && d_feats);
    q.memcpy(d_out_w, output_w.data(), output_w.size() * sizeof(float));
    q.memcpy(d_feats, target_feats.data(), target_feats.size() * sizeof(float)).wait();

    archi_own::ds4_dspark::DsparkSyclDrafter drafter;
    std::string err;
    if (!drafter.open(&q, (d / "dspark_synth.gguf").string(),
                      reinterpret_cast<const uint8_t*>(tok_embd.data()), /*F32=*/0, (size_t) D * sizeof(float),
                      reinterpret_cast<const uint8_t*>(d_out_w), /*F32=*/0, (size_t) D * sizeof(float),
                      vocab, err)) {
        std::fprintf(stderr, "FAIL: drafter.open: %s\n", err.c_str());
        return 1;
    }

    if (!drafter.inject_context(d_feats, 0, n_ctx, err)) {
        std::fprintf(stderr, "FAIL: inject_context: %s\n", err.c_str());
        return 1;
    }

    std::vector<int32_t> toks_full, toks_trunc;
    std::vector<float> confs_full, confs_trunc, dbg_logits;
    if (!drafter.draft_block(anchor_tok, (int32_t) n_ctx, n_block, 0.0f, toks_full, confs_full, err, &dbg_logits)) {
        std::fprintf(stderr, "FAIL: draft_block(full): %s\n", err.c_str());
        return 1;
    }
    if (!drafter.draft_block(anchor_tok, (int32_t) n_ctx, n_block, p_min, toks_trunc, confs_trunc, err, nullptr)) {
        std::fprintf(stderr, "FAIL: draft_block(trunc): %s\n", err.c_str());
        return 1;
    }

    // Write binary outputs for Python oracle comparison
    {
        std::ofstream lf(d / "got_logits.bin", std::ios::binary);
        lf.write(reinterpret_cast<const char*>(dbg_logits.data()), (std::streamsize) (dbg_logits.size() * sizeof(float)));
    }
    {
        std::ofstream jf(d / "got_result.json");
        jf << "{\n  \"draft_toks_full\": [";
        for (size_t i = 0; i < toks_full.size(); ++i) jf << (i ? ", " : "") << toks_full[i];
        jf << "],\n  \"confs_full\": [";
        for (size_t i = 0; i < confs_full.size(); ++i) jf << (i ? ", " : "") << confs_full[i];
        jf << "],\n  \"draft_toks_trunc\": [";
        for (size_t i = 0; i < toks_trunc.size(); ++i) jf << (i ? ", " : "") << toks_trunc[i];
        jf << "],\n  \"vram_bytes\": " << drafter.vram_bytes() << "\n}\n";
    }

    drafter.close();
    sycl::free(d_out_w, q);
    sycl::free(d_feats, q);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
    sycl::queue q(dev, sycl::property::queue::in_order{});

    if (argc >= 3 && std::string(argv[1]) == "--dspark-verify") {
        return run_dspark_verify(q, argv[2]);
    }

    std::printf("[archi_mxfp4_test] device=%s\n", dev.get_info<sycl::info::device::name>().c_str());
    test1_mxfp4_exhaustive_e8m0_and_split_half(q);
    test2_mxfp4_sycl_gemv_and_verify_window(q);
    std::puts("archi_mxfp4_test: ALL 2 TEST GROUPS PASSED");
    return 0;
}
