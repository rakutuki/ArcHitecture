// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// tests/archi_cvec_test.cpp - Phase 27 (R2): host loader + B70 GPU parity, SYCL Graph Capture
// dynamic scale, and 0-ULP OFF-path test for 41-layer HC orthogonal projection control vector.
// Uses strictly synthetic vectors only (no real control-vector GGUF data bundled).

#include "archi/core/gpu.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/cvec.hpp"
#include "archi/prefill/kernels.hpp"
#include "runtime/cli_options_b70.hpp"
#include "runtime/cvec_tap_b70.hpp"
#include "runtime/prefill_driver_b70.hpp"
#include "runtime/verify_window_driver_b70.hpp"
#include "runtime/kv_grow_b70.hpp"
#include "runtime/runtime_control_b70.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace kvb = archi_own::kv_grow_b70;
namespace rc = archi_own::rt_ctl;
namespace ks = archi::kernels;
namespace pf = archi::prefill;
namespace gpu = archi::gpu;

namespace {

int g_cases = 0;
int g_fail = 0;

void check(bool ok, const char* expr, int line) {
    ++g_cases;
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL archi_cvec_test.cpp:%d: %s\n", line, expr);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t r = ((u >> 16) & 1u) + 0x7FFFu;
    return static_cast<uint16_t>((u + r) >> 16);
}

uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -14) return static_cast<uint16_t>(sign);
    const uint32_t he = static_cast<uint32_t>(exp + 15) << 10;
    const uint32_t hm = (mant + 0x00001000u) >> 13;
    return static_cast<uint16_t>(sign | (he + hm));
}

float det_val(int64_t seed) {
    uint64_t x = static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= (x >> 31);
    const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(u * 2.0 - 1.0);
}

struct FakeTensor {
    std::string name;
    int32_t type = 0;
    uint64_t n_elements = 0;
    std::vector<float> f32;
    std::vector<uint16_t> u16;
    bool expose_raw = true;
};

struct FakeGguf {
    std::string arch = "controlvector";
    std::map<std::string, std::string> meta_str;
    std::map<std::string, double> meta_num;
    std::vector<FakeTensor> tensors;
};

void test_host_loader_and_cli() {
    std::map<std::string, FakeGguf> files;

    // 1) 48-layer synthetic F32 vector with layers 4..44 valid, layer 10 NaN, layer 11 tiny zero
    constexpr int64_t L = 48;
    constexpr int64_t N = 16;
    FakeGguf g41;
    for (int l = 1; l < L; ++l) {
        FakeTensor ft;
        ft.name = "direction." + std::to_string(l);
        ft.type = 0;
        ft.n_elements = N;
        ft.f32.resize(N);
        for (int j = 0; j < N; ++j) ft.f32[(size_t) j] = det_val(l * 100 + j);
        if (l == 10) ft.f32[3] = std::numeric_limits<float>::quiet_NaN();
        if (l == 11) std::fill(ft.f32.begin(), ft.f32.end(), 1e-16f);
        g41.tensors.push_back(std::move(ft));
    }
    files["synth41.gguf"] = std::move(g41);

    // 2) F16 and BF16 synthetic files
    FakeGguf gf16;
    {
        FakeTensor ft;
        ft.name = "direction.4";
        ft.type = 1;  // F16
        ft.n_elements = N;
        ft.u16.resize(N);
        for (int j = 0; j < N; ++j) ft.u16[(size_t) j] = f32_to_f16(j == 0 ? 3.0f : (j == 1 ? 4.0f : 0.0f));
        gf16.tensors.push_back(std::move(ft));
    }
    files["f16.gguf"] = std::move(gf16);

    FakeGguf gbf16;
    {
        FakeTensor ft;
        ft.name = "direction.4";
        ft.type = 30;  // BF16
        ft.n_elements = N;
        ft.u16.resize(N);
        for (int j = 0; j < N; ++j) ft.u16[(size_t) j] = f32_to_bf16(j == 0 ? 3.0f : (j == 1 ? 4.0f : 0.0f));
        gbf16.tensors.push_back(std::move(ft));
    }
    files["bf16.gguf"] = std::move(gbf16);

    kvb::ControlVecFileOps ops;
    ops.ctx = &files;
    ops.open_file = [](const char* path, std::string* err, void* ctx) -> void* {
        auto* m = static_cast<std::map<std::string, FakeGguf>*>(ctx);
        auto it = m->find(path);
        if (it == m->end()) {
            if (err) *err = std::string("missing: ") + path;
            return nullptr;
        }
        return &it->second;
    };
    ops.close_file = [](void*, void*) {};
    ops.get_meta_string = [](void* h, const char* key, std::string* out, void*) -> bool {
        auto* fg = static_cast<FakeGguf*>(h);
        if (std::strcmp(key, "general.architecture") == 0) {
            *out = fg->arch;
            return true;
        }
        auto it = fg->meta_str.find(key);
        if (it != fg->meta_str.end()) {
            *out = it->second;
            return true;
        }
        return false;
    };
    ops.get_meta_num = [](void* h, const char* key, double* out, void*) -> bool {
        auto* fg = static_cast<FakeGguf*>(h);
        auto it = fg->meta_num.find(key);
        if (it == fg->meta_num.end()) return false;
        *out = it->second;
        return true;
    };
    ops.tensor_count = [](void* h, void*) -> int64_t {
        return static_cast<int64_t>(static_cast<FakeGguf*>(h)->tensors.size());
    };
    ops.get_tensor = [](void* h, int64_t idx, kvb::ControlVecTensorInfo* out, std::string*, void*) -> bool {
        const auto& t = static_cast<FakeGguf*>(h)->tensors[(size_t) idx];
        out->name = t.name.c_str();
        out->type = t.type;
        out->n_elements = t.n_elements;
        out->data = t.f32.empty() ? nullptr : t.f32.data();
        out->raw_data = t.expose_raw ? (t.type == 0 ? static_cast<const void*>(t.f32.data())
                                                    : static_cast<const void*>(t.u16.data()))
                                     : nullptr;
        return true;
    };

    kvb::ControlVecHostResult res;
    std::string err;
    CHECK(kvb::load_control_vectors_host({{"synth41.gguf", 1.0f}}, L, N, 0, 4, 44, -1, ops, res, err));
    // 41 layers in [4..44] minus 2 skipped (layer 10 NaN, layer 11 zero) = 39 steered
    CHECK(res.first == 4 && res.last == 44 && res.steered == 39);
    CHECK(res.active[3] == 0 && res.active[4] == 1 && res.active[44] == 1 && res.active[45] == 0);
    CHECK(res.active[10] == 0 && res.scales[10] == 0.0f);  // NaN layer safely skipped
    CHECK(res.active[11] == 0 && res.scales[11] == 0.0f);  // zero-norm layer safely skipped
    // Verify unit normalization on layer 4
    double nrm2 = 0.0;
    for (int j = 0; j < N; ++j) {
        const double v = res.dir[(size_t) (4 * N + j)];
        CHECK(std::isfinite(v));
        nrm2 += v * v;
    }
    CHECK(std::fabs(std::sqrt(nrm2) - 1.0) < 1e-6);

    // F16 load check
    CHECK(kvb::load_control_vectors_host({{"f16.gguf", 1.0f}}, L, N, 0, 4, 4, -1, ops, res, err));
    CHECK(res.steered == 1 && std::fabs(res.scales[4] - 5.0f) < 1e-4f);
    CHECK(std::fabs(res.dir[4 * N + 0] - 0.6f) < 1e-5f && std::fabs(res.dir[4 * N + 1] - 0.8f) < 1e-5f);

    // BF16 load check
    CHECK(kvb::load_control_vectors_host({{"bf16.gguf", 1.0f}}, L, N, 0, 4, 4, -1, ops, res, err));
    CHECK(res.steered == 1 && std::fabs(res.scales[4] - 5.0f) < 1e-4f);
    CHECK(std::fabs(res.dir[4 * N + 0] - 0.6f) < 1e-5f && std::fabs(res.dir[4 * N + 1] - 0.8f) < 1e-5f);

    // --cvec-dir shared (-2) copies layer 4 across [4..8]
    CHECK(kvb::load_control_vectors_host({{"f16.gguf", 1.0f}}, L, N, 0, 4, 8, -2, ops, res, err));
    CHECK(res.steered == 5 && res.single == 4);
    for (int l = 4; l <= 8; ++l) {
        CHECK(res.active[(size_t) l] == 1 && std::fabs(res.dir[(size_t) (l * N + 0)] - 0.6f) < 1e-5f);
    }

    // CLI option parsing for --cvec-dir shared / per-layer / single:L
    {
        archi_own::cli::Options o;
        bool ht = false, hls = false;
        const char* argv[] = {
            "architec", "--control-vector-scaled", "synth.gguf:1.0",
            "--control-vector-layer-range", "4", "44",
            "--cvec-mode", "project", "--cvec-dir", "shared"
        };
        const auto pr = archi_own::cli::parse_cli_args(
            static_cast<int>(sizeof(argv) / sizeof(argv[0])), const_cast<char**>(argv), o, ht, hls);
        CHECK(pr.status == archi_own::cli::ParseResult::Status::ok);
        CHECK(o.cvec_files.size() == 1 && o.cvec_files[0].first == "synth.gguf" && o.cvec_files[0].second == 1.0f);
        CHECK(o.cvec_first == 4 && o.cvec_last == 44 && o.cvec_mode == 0 && o.cvec_single == -2);
    }

    // Kill-Switch helpers
    CHECK(rc::cvec_kill_switched_str("0", nullptr));
    CHECK(rc::cvec_kill_switched_str(nullptr, "0"));
    CHECK(rc::cvec_kill_switched_str("false", "1"));
    CHECK(!rc::cvec_kill_switched_str("1", "1"));
    CHECK(!rc::cvec_kill_switched_str(nullptr, nullptr));

    // Wave 10: Rank-2 GGUF v2 metadata, float64 re-orthogonalization, degeneracy fallback, CLI --cvec-scale2 & tap exclusion
    {
        FakeGguf gr2;
        gr2.meta_num["controlvector.rank"] = 2.0;
        gr2.meta_num["controlvector.layer_start"] = 8.0;
        gr2.meta_num["controlvector.layer_end"] = 33.0;
        gr2.meta_num["controlvector.recommended_scale"] = 1.75;
        gr2.meta_num["controlvector.recommended_scale2"] = 1.50;
        gr2.meta_num["controlvector.scale2_ratio"] = 1.50 / 1.75;
        gr2.meta_str["controlvector.basis_type"] = "dual_mode_gs";
        for (int l = 8; l <= 33; ++l) {
            FakeTensor t1, t2;
            t1.name = "direction." + std::to_string(l);
            t2.name = "direction2." + std::to_string(l);
            t1.type = 0; t2.type = 0;
            t1.n_elements = N; t2.n_elements = N;
            t1.f32.resize(N); t2.f32.resize(N);
            double n1 = 0.0;
            for (int j = 0; j < N; ++j) {
                t1.f32[(size_t) j] = det_val(9000 + l * 64 + j);
                n1 += (double) t1.f32[(size_t) j] * (double) t1.f32[(size_t) j];
            }
            n1 = std::sqrt(n1);
            for (int j = 0; j < N; ++j) t1.f32[(size_t) j] = (float) (t1.f32[(size_t) j] / n1);
            if (l == 15) {
                // Intentionally collinear degenerate layer -> must fallback to Rank-1 on layer 15
                for (int j = 0; j < N; ++j) t2.f32[(size_t) j] = 2.5f * t1.f32[(size_t) j];
            } else if (l == 16) {
                // Intentionally tiny norm < 1e-6 -> must fallback to Rank-1 on layer 16
                std::fill(t2.f32.begin(), t2.f32.end(), 1e-9f);
            } else {
                // Non-orthogonal second vector (mixed with 0.4 * u1) -> must re-orthogonalize in float64
                for (int j = 0; j < N; ++j) {
                    t2.f32[(size_t) j] = det_val(19000 + l * 64 + j) + 0.4f * t1.f32[(size_t) j];
                }
            }
            gr2.tensors.push_back(std::move(t1));
            gr2.tensors.push_back(std::move(t2));
        }
        files["rank2.gguf"] = std::move(gr2);

        // Default range from KV (8..33) and default scale2 = scale * scale2_ratio in project mode
        kvb::ControlVecHostResult r2;
        CHECK(kvb::load_control_vectors_host({{"rank2.gguf", 1.75f}}, L, N, 0, -1, -1, -1, ops, r2, err));
        CHECK(r2.rank == 2 && r2.first == 8 && r2.last == 33 && r2.steered == 26 && r2.steered_rank2 == 24);
        CHECK(r2.basis_type == "dual_mode_gs");
        CHECK(r2.active[7] == 0 && r2.active[8] == 1 && r2.active[33] == 1 && r2.active[34] == 0);
        CHECK(r2.active2[15] == 0 && r2.scales2[15] == 0.0f);  // collinear degenerate fallback
        CHECK(r2.active2[16] == 0 && r2.scales2[16] == 0.0f);  // tiny norm fallback
        CHECK(r2.active2[8] == 1 && std::fabs(r2.scales[8] - 1.75f) < 1e-5f && std::fabs(r2.scales2[8] - 1.50f) < 1e-5f);
        // Verify float64 re-orthogonalization & unit norm on layer 8
        double dot12 = 0.0, n2sq = 0.0;
        for (int j = 0; j < N; ++j) {
            const double u1 = r2.dir[(size_t) (8 * N + j)];
            const double u2 = r2.dir2[(size_t) (8 * N + j)];
            dot12 += u1 * u2;
            n2sq += u2 * u2;
        }
        CHECK(std::fabs(dot12) < 1e-6);
        CHECK(std::fabs(std::sqrt(n2sq) - 1.0) < 1e-6);

        // Explicit --cvec-scale2 override
        CHECK(kvb::load_control_vectors_host({{"rank2.gguf", 1.75f}}, L, N, 0, -1, -1, -1, ops, r2, err, true, 0.90f));
        CHECK(r2.rank == 2 && std::fabs(r2.scales2[8] - 0.90f) < 1e-6f);

        // mode=add with omitted --cvec-scale2 defaults to s2=0 -> auto fallback to Rank-1 fast path
        CHECK(kvb::load_control_vectors_host({{"rank2.gguf", 1.0f}}, L, N, 1, -1, -1, -1, ops, r2, err, false, 0.0f));
        CHECK(r2.rank == 1 && r2.dir2.empty() && r2.scales2.empty());

        // mode=add with explicit --cvec-scale2 enables Rank-2
        CHECK(kvb::load_control_vectors_host({{"rank2.gguf", 1.0f}}, L, N, 1, -1, -1, -1, ops, r2, err, true, 0.25f));
        CHECK(r2.rank == 2 && r2.steered_rank2 == 24);

        // Rank-1 GGUF (no direction2.*) ignores --cvec-scale2 and stays Rank-1
        CHECK(kvb::load_control_vectors_host({{"f16.gguf", 1.0f}}, L, N, 0, 4, 4, -1, ops, r2, err, true, 1.50f));
        CHECK(r2.rank == 1 && r2.dir2.empty());

        // CLI --cvec-scale2 parsing + validation + --cvec-tap-out exclusion
        {
            archi_own::cli::Options o;
            bool ht = false, hls = false;
            const char* argv[] = {
                "architec", "--control-vector-scaled", "rank2.gguf:1.75",
                "--cvec-mode", "project", "--cvec-scale2", "1.50"
            };
            const auto pr = archi_own::cli::parse_cli_args(
                static_cast<int>(sizeof(argv) / sizeof(argv[0])), const_cast<char**>(argv), o, ht, hls);
            CHECK(pr.status == archi_own::cli::ParseResult::Status::ok);
            CHECK(o.cvec_scale2_set && std::fabs(o.cvec_scale2 - 1.50f) < 1e-6f);
        }
        {
            archi_own::cli::Options o;
            bool ht = false, hls = false;
            const char* argv[] = {"architec", "--cvec-scale2", "not_a_float"};
            const auto pr = archi_own::cli::parse_cli_args(
                static_cast<int>(sizeof(argv) / sizeof(argv[0])), const_cast<char**>(argv), o, ht, hls);
            CHECK(pr.status == archi_own::cli::ParseResult::Status::error);
        }
        {
            // Stage 5B: On-Policy Pass-2 steered tap allows --cvec-tap-in/out + --control-vector / --cvec-scale2.
            archi_own::cli::Options o;
            o.cvec_tap_in = "in.acvi";
            o.cvec_tap_out = "out.acvt";
            o.cvec_files = {{"rank2.gguf", 1.75f}};
            bool ht = false;
            std::string tap_err;
            {
                archi_own::cvec_tap_b70::ScopedTapModeGuard restore(false);
                CHECK(archi_own::cvec_tap_b70::apply_tap_mode_options(o, ht, tap_err));
            }
            o.cvec_files.clear();
            o.cvec_scale2_set = true;
            o.cvec_scale2 = 1.50f;
            {
                archi_own::cvec_tap_b70::ScopedTapModeGuard restore(false);
                CHECK(archi_own::cvec_tap_b70::apply_tap_mode_options(o, ht, tap_err));
            }
        }
    }
}

void test_gpu_cvec_parity_and_graph() {
    if (archi::core::Runtime::count() <= 0) {
        std::printf("INFO: no GPU available, skipping B70 cvec GPU parity section\n");
        return;
    }

    constexpr int64_t kL = 48;
    constexpr int64_t kN = 2560;
    constexpr int64_t kHC = 4;
    constexpr int kFirst = 4;
    constexpr int kLast = 44;
    constexpr size_t kCanary = 1024;
    constexpr float kCanaryVal = 12345.625f;

    // Build 41-layer unit directions [4..44]
    std::vector<float> dir_proj((size_t) (kL * kN), 0.0f);
    std::vector<float> s_proj((size_t) kL, 0.0f);
    std::vector<float> dir_add((size_t) (kL * kN), 0.0f);
    std::vector<float> s_add((size_t) kL, 0.0f);
    for (int l = kFirst; l <= kLast; ++l) {
        double nrm2 = 0.0;
        std::vector<double> tmp(kN);
        for (int d = 0; d < kN; ++d) {
            tmp[(size_t) d] = static_cast<double>(det_val(l * 4096 + d));
            nrm2 += tmp[(size_t) d] * tmp[(size_t) d];
        }
        const double nrm = std::sqrt(nrm2);
        s_proj[(size_t) l] = 1.0f;
        s_add[(size_t) l] = 1.0f;
        for (int d = 0; d < kN; ++d) {
            dir_proj[(size_t) (l * kN + d)] = static_cast<float>(tmp[(size_t) d] / nrm);
            dir_add[(size_t) (l * kN + d)] = static_cast<float>(0.05 * tmp[(size_t) d] / nrm);
        }
    }

    // Allocate 64-byte host-mapped RuntimeControlState
    void* hp = nullptr;
    void* mp = nullptr;
    CHECK(gpu::alloc_host(&hp, sizeof(rc::RuntimeControlState)));
    CHECK(gpu::device_pointer(&mp, hp));
    auto* h_rt = static_cast<rc::RuntimeControlState*>(hp);
    auto* m_rt = static_cast<rc::RuntimeControlState*>(mp);
    *h_rt = rc::RuntimeControlState{};

    gpu::Stream st = gpu::stream_create();
    CHECK(st != nullptr);

    double worst_rel_apply = 0.0;
    double worst_rel_prefill = 0.0;
    double worst_rel_graph = 0.0;
    int nonfinite_total = 0;
    int canary_broken = 0;

    // ---- A. cvec_apply parity across T, mode (project/add), write (false/true), continuous scales ----
    const int64_t ts[] = {1, 4, 17, 64};
    const float scales[] = {0.0f, 0.25f, 0.5f, 1.0f, 1.5f};

    for (int mode = 0; mode <= 1; ++mode) {
        std::string err;
        CHECK(ks::cvec_upload(mode == 0 ? dir_proj : dir_add, mode == 0 ? s_proj : s_add,
                              mode, kFirst, kLast, kN, kHC, err));
        rc::set_cvec_scale(h_rt, 1.0f, mode == 1);
        ks::cvec_bind_scale_ptr(&m_rt->cvec_scale);

        for (int64_t T : ts) {
            const size_t nR = (size_t) (T * kHC * kN);
            const size_t nBo = (size_t) (T * kN);
            const size_t nInj = (size_t) (T * kHC);
            std::vector<float> hR0(nR), hBo(nBo), hInj(nInj);
            for (size_t i = 0; i < nR; ++i) hR0[i] = det_val(100000 + (int64_t) i);
            for (size_t i = 0; i < nBo; ++i) hBo[i] = det_val(200000 + (int64_t) i);
            for (size_t i = 0; i < nInj; ++i) hInj[i] = det_val(300000 + (int64_t) i);

            std::vector<float> hR_pad(kCanary + nR + kCanary, kCanaryVal);
            float* dR_pad = nullptr;
            float* dBo = nullptr;
            float* dInj = nullptr;
            CHECK(gpu::alloc_device(&dR_pad, hR_pad.size() * sizeof(float)));
            CHECK(gpu::alloc_device(&dBo, nBo * sizeof(float)));
            CHECK(gpu::alloc_device(&dInj, nInj * sizeof(float)));
            CHECK(gpu::copy(dBo, hBo.data(), nBo * sizeof(float)));
            CHECK(gpu::copy(dInj, hInj.data(), nInj * sizeof(float)));

            const int layer = (mode == 0) ? 17 : 31;
            const auto& dir_ref = (mode == 0) ? dir_proj : dir_add;
            const auto& s_ref = (mode == 0) ? s_proj : s_add;

            for (int wr = 0; wr <= 1; ++wr) {
                for (float sc : scales) {
                    std::copy(hR0.begin(), hR0.end(), hR_pad.begin() + kCanary);
                    CHECK(gpu::copy(dR_pad, hR_pad.data(), hR_pad.size() * sizeof(float)));

                    rc::set_cvec_scale(h_rt, sc, mode == 1);
                    ks::cvec_set_scale(sc);
                    ks::cvec_apply(dR_pad + kCanary, layer, T, kHC * kN,
                                   wr ? dBo : nullptr, wr ? kN : 0,
                                   wr ? dInj : nullptr, wr ? kHC : 0,
                                   wr != 0, st);
                    CHECK(gpu::stream_sync(st));

                    std::vector<float> hOut(hR_pad.size(), 0.0f);
                    CHECK(gpu::copy(hOut.data(), dR_pad, hOut.size() * sizeof(float)));
                    for (size_t i = 0; i < kCanary; ++i) {
                        if (hOut[i] != kCanaryVal || hOut[kCanary + nR + i] != kCanaryVal) ++canary_broken;
                    }

                    // Strict 0-ULP check when sc == 0.0f and !wr
                    if (sc == 0.0f && wr == 0) {
                        const bool exact = std::memcmp(hOut.data() + kCanary, hR0.data(), nR * sizeof(float)) == 0;
                        CHECK(exact);
                        continue;
                    }

                    // FP64 reference comparison across all T * HC streams
                    for (int64_t t = 0; t < T; ++t) {
                        for (int64_t c = 0; c < kHC; ++c) {
                            const double w = wr ? 2.0 / (1.0 + std::exp(-static_cast<double>(hInj[(size_t) (t * kHC + c)]) / (double) kHC)) : 0.0;
                            std::vector<double> ref(kN);
                            double dot = 0.0;
                            for (int64_t d = 0; d < kN; ++d) {
                                double xv = static_cast<double>(hR0[(size_t) ((t * kHC + c) * kN + d)]);
                                if (wr) xv += static_cast<double>(hBo[(size_t) (t * kN + d)]) * w;
                                ref[(size_t) d] = xv;
                                if (sc != 0.0f && mode == 0)
                                    dot += xv * static_cast<double>(dir_ref[(size_t) (layer * kN + d)]);
                            }
                            const double eff_dot = dot * static_cast<double>(s_ref[(size_t) layer]) * static_cast<double>(sc);
                            double max_abs_ref = 0.0;
                            for (int64_t d = 0; d < kN; ++d) {
                                if (sc != 0.0f) {
                                    if (mode == 0) ref[(size_t) d] -= eff_dot * static_cast<double>(dir_ref[(size_t) (layer * kN + d)]);
                                    else           ref[(size_t) d] += static_cast<double>(sc) * static_cast<double>(dir_ref[(size_t) (layer * kN + d)]);
                                }
                                max_abs_ref = std::max(max_abs_ref, std::fabs(ref[(size_t) d]));
                            }
                            const double denom = std::max(max_abs_ref, 1.0);
                            for (int64_t d = 0; d < kN; ++d) {
                                const float got = hOut[kCanary + (size_t) ((t * kHC + c) * kN + d)];
                                if (!std::isfinite(got)) { ++nonfinite_total; continue; }
                                const double rel = std::fabs(static_cast<double>(got) - ref[(size_t) d]) / denom;
                                worst_rel_apply = std::max(worst_rel_apply, rel);
                            }
                        }
                    }
                }
            }
            gpu::free(dR_pad);
            gpu::free(dBo);
            gpu::free(dInj);
        }
    }

    // ---- B. SYCL Graph Capture dynamic RuntimeControlState::cvec_scale without graph rebuild ----
    {
        std::string err;
        CHECK(ks::cvec_upload(dir_proj, s_proj, 0, kFirst, kLast, kN, kHC, err));
        rc::set_cvec_scale(h_rt, 1.0f, false);
        ks::cvec_bind_scale_ptr(&m_rt->cvec_scale);

        constexpr int64_t T = 4;
        constexpr int layer = 22;
        const size_t nR = (size_t) (T * kHC * kN);
        std::vector<float> hR0(nR);
        for (size_t i = 0; i < nR; ++i) hR0[i] = det_val(400000 + (int64_t) i);

        float* dR = nullptr;
        CHECK(gpu::alloc_device(&dR, nR * sizeof(float)));
        CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));

        gpu::Graph* gr = nullptr;
        CHECK(gpu::begin_capture(st));
        ks::cvec_apply(dR, layer, T, kHC * kN, nullptr, 0, nullptr, 0, false, st);
        CHECK(gpu::end_capture(st, &gr) && gr != nullptr);

        const float g_scales[] = {0.0f, 0.5f, 1.0f, 0.25f, 0.0f};
        for (float sc : g_scales) {
            CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
            rc::set_cvec_scale(h_rt, sc, false);  // 4-byte mapped update only; NO graph rebuild!
            CHECK(gpu::graph_launch(gr, st));
            CHECK(gpu::stream_sync(st));

            std::vector<float> hOut(nR);
            CHECK(gpu::copy(hOut.data(), dR, nR * sizeof(float)));
            if (sc == 0.0f) {
                CHECK(std::memcmp(hOut.data(), hR0.data(), nR * sizeof(float)) == 0);
            } else {
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t c = 0; c < kHC; ++c) {
                        double dot = 0.0;
                        for (int64_t d = 0; d < kN; ++d)
                            dot += (double) hR0[(size_t) ((t * kHC + c) * kN + d)] * (double) dir_proj[(size_t) (layer * kN + d)];
                        const double eff = dot * (double) sc;
                        for (int64_t d = 0; d < kN; ++d) {
                            const double ref = (double) hR0[(size_t) ((t * kHC + c) * kN + d)] - eff * (double) dir_proj[(size_t) (layer * kN + d)];
                            const double rel = std::fabs((double) hOut[(size_t) ((t * kHC + c) * kN + d)] - ref) / std::max(std::fabs(ref), 1.0);
                            worst_rel_graph = std::max(worst_rel_graph, rel);
                        }
                    }
                }
            }
        }
        gpu::graph_destroy(gr);
        gpu::free(dR);
    }

    // ---- B2. 41-layer Graph Capture micro-benchmark (T=4, HC=4, N=2560, write=true) ----
    {
        std::string err;
        CHECK(ks::cvec_upload(dir_proj, s_proj, 0, kFirst, kLast, kN, kHC, err));
        rc::set_cvec_scale(h_rt, 1.0f, false);
        ks::cvec_bind_scale_ptr(&m_rt->cvec_scale);

        constexpr int64_t T = 4;
        const size_t nR = (size_t) (T * kHC * kN);
        const size_t nBo = (size_t) (T * kN);
        const size_t nInj = (size_t) (T * kHC);
        float *dR = nullptr, *dBo = nullptr, *dInj = nullptr;
        CHECK(gpu::alloc_device(&dR, nR * sizeof(float)));
        CHECK(gpu::alloc_device(&dBo, nBo * sizeof(float)));
        CHECK(gpu::alloc_device(&dInj, nInj * sizeof(float)));
        CHECK(gpu::memset(dR, 0, nR * sizeof(float)));
        CHECK(gpu::memset(dBo, 0, nBo * sizeof(float)));
        CHECK(gpu::memset(dInj, 0, nInj * sizeof(float)));

        gpu::Graph* gr41 = nullptr;
        CHECK(gpu::begin_capture(st));
        for (int l = kFirst; l <= kLast; ++l) {
            ks::cvec_apply(dR, l, T, kHC * kN, dBo, kN, dInj, kHC, true, st);
        }
        CHECK(gpu::end_capture(st, &gr41) && gr41 != nullptr);

        // Warmup + timed 100 launches for ON (scale=1.0) and OFF (scale=0.0)
        constexpr int kIters = 100;
        for (int i = 0; i < 10; ++i) CHECK(gpu::graph_launch(gr41, st));
        CHECK(gpu::stream_sync(st));

        rc::set_cvec_scale(h_rt, 1.0f, false);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) CHECK(gpu::graph_launch(gr41, st));
        CHECK(gpu::stream_sync(st));
        const double on_41_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIters;

        rc::set_cvec_scale(h_rt, 0.0f, false);
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) CHECK(gpu::graph_launch(gr41, st));
        CHECK(gpu::stream_sync(st));
        const double off_41_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / kIters;

        std::printf("archi_cvec_test 41-layer graph (T=4, HC=4, N=2560): ON=%.4f ms (%.2f us/layer) OFF_wr=%.4f ms (delta=%.4f ms)\n",
                    on_41_ms, on_41_ms * 1000.0 / 41.0, off_41_ms, on_41_ms - off_41_ms);

        gpu::graph_destroy(gr41);
        gpu::free(dR);
        gpu::free(dBo);
        gpu::free(dInj);
    }

    // ---- C. Prefill fused gr_write_cvec_norm_rs parity & 0-ULP identity vs gr_write_norm_rs when scale=0 ----
    {
        const int64_t pts[] = {1, 8, 32};
        const float pscales[] = {0.0f, 0.5f, 1.0f};
        constexpr float kEps = 1e-6f;
        constexpr int layer = 12;

        for (int mode = 0; mode <= 1; ++mode) {
            std::string err;
            CHECK(ks::cvec_upload(mode == 0 ? dir_proj : dir_add, mode == 0 ? s_proj : s_add,
                                  mode, kFirst, kLast, kN, kHC, err));
            rc::set_cvec_scale(h_rt, 0.0f, mode == 1);
            ks::cvec_bind_scale_ptr(&m_rt->cvec_scale);

            for (int64_t T : pts) {
                const size_t nR = (size_t) (T * kHC * kN);
                const size_t nBo = (size_t) (T * kN);
                const size_t nInj = (size_t) (T * kHC);
                const size_t nW = (size_t) (kHC * kN);
                const size_t nRs = (size_t) (T * kHC);

                std::vector<float> hR0(nR), hBo(nBo), hInj(nInj), hW(nW);
                for (size_t i = 0; i < nR; ++i) hR0[i] = det_val(500000 + (int64_t) i);
                for (size_t i = 0; i < nBo; ++i) hBo[i] = det_val(600000 + (int64_t) i);
                for (size_t i = 0; i < nInj; ++i) hInj[i] = det_val(700000 + (int64_t) i);
                for (size_t i = 0; i < nW; ++i) hW[i] = 0.5f + 0.5f * det_val(800000 + (int64_t) i);

                float *dR_ref = nullptr, *dR_cv = nullptr, *dBo = nullptr, *dInj = nullptr, *dW = nullptr;
                float *dRs_ref = nullptr, *dRs_cv = nullptr;
                uint16_t *dXn_ref = nullptr, *dXn_cv = nullptr, *dLo_ref = nullptr, *dLo_cv = nullptr;
                CHECK(gpu::alloc_device(&dR_ref, nR * sizeof(float)));
                CHECK(gpu::alloc_device(&dR_cv, nR * sizeof(float)));
                CHECK(gpu::alloc_device(&dBo, nBo * sizeof(float)));
                CHECK(gpu::alloc_device(&dInj, nInj * sizeof(float)));
                CHECK(gpu::alloc_device(&dW, nW * sizeof(float)));
                CHECK(gpu::alloc_device(&dRs_ref, nRs * sizeof(float)));
                CHECK(gpu::alloc_device(&dRs_cv, nRs * sizeof(float)));
                CHECK(gpu::alloc_device(&dXn_ref, nR * sizeof(uint16_t)));
                CHECK(gpu::alloc_device(&dXn_cv, nR * sizeof(uint16_t)));
                CHECK(gpu::alloc_device(&dLo_ref, nR * sizeof(uint16_t)));
                CHECK(gpu::alloc_device(&dLo_cv, nR * sizeof(uint16_t)));

                CHECK(gpu::copy(dBo, hBo.data(), nBo * sizeof(float)));
                CHECK(gpu::copy(dInj, hInj.data(), nInj * sizeof(float)));
                CHECK(gpu::copy(dW, hW.data(), nW * sizeof(float)));

                // Baseline gr_write_norm_rs
                CHECK(gpu::copy(dR_ref, hR0.data(), nR * sizeof(float)));
                pf::gr_write_norm_rs(dR_ref, dBo, dInj, kHC, dW, kEps, dRs_ref, dXn_ref, T, st, dLo_ref);
                CHECK(gpu::stream_sync(st));
                std::vector<float> hR_base(nR), hRs_base(nRs);
                std::vector<uint16_t> hXn_base(nR), hLo_base(nR);
                CHECK(gpu::copy(hR_base.data(), dR_ref, nR * sizeof(float)));
                CHECK(gpu::copy(hRs_base.data(), dRs_ref, nRs * sizeof(float)));
                CHECK(gpu::copy(hXn_base.data(), dXn_ref, nR * sizeof(uint16_t)));
                CHECK(gpu::copy(hLo_base.data(), dLo_ref, nR * sizeof(uint16_t)));

                const auto& dir_ref = (mode == 0) ? dir_proj : dir_add;
                for (float sc : pscales) {
                    CHECK(gpu::copy(dR_cv, hR0.data(), nR * sizeof(float)));
                    rc::set_cvec_scale(h_rt, sc, mode == 1);
                    pf::gr_write_cvec_norm_rs(dR_cv, dBo, dInj, kHC, layer, dW, kEps, dRs_cv, dXn_cv, T, st, dLo_cv);
                    CHECK(gpu::stream_sync(st));

                    std::vector<float> hR_cv(nR), hRs_cv(nRs);
                    std::vector<uint16_t> hXn_cv(nR), hLo_cv(nR);
                    CHECK(gpu::copy(hR_cv.data(), dR_cv, nR * sizeof(float)));
                    CHECK(gpu::copy(hRs_cv.data(), dRs_cv, nRs * sizeof(float)));
                    CHECK(gpu::copy(hXn_cv.data(), dXn_cv, nR * sizeof(uint16_t)));
                    CHECK(gpu::copy(hLo_cv.data(), dLo_cv, nR * sizeof(uint16_t)));

                    if (sc == 0.0f) {
                        // Strict 0-ULP bitwise identity with gr_write_norm_rs across all 4 outputs
                        CHECK(std::memcmp(hR_cv.data(), hR_base.data(), nR * sizeof(float)) == 0);
                        CHECK(std::memcmp(hRs_cv.data(), hRs_base.data(), nRs * sizeof(float)) == 0);
                        CHECK(std::memcmp(hXn_cv.data(), hXn_base.data(), nR * sizeof(uint16_t)) == 0);
                        CHECK(std::memcmp(hLo_cv.data(), hLo_base.data(), nR * sizeof(uint16_t)) == 0);
                        continue;
                    }

                    // FP64 reference check for R and rs_out
                    for (int64_t t = 0; t < T; ++t) {
                        for (int64_t c = 0; c < kHC; ++c) {
                            const double w = 2.0 / (1.0 + std::exp(-static_cast<double>(hInj[(size_t) (t * kHC + c)]) / (double) kHC));
                            std::vector<double> ref(kN);
                            double dot = 0.0;
                            for (int64_t d = 0; d < kN; ++d) {
                                const double xv = (double) hR0[(size_t) ((t * kHC + c) * kN + d)] + (double) hBo[(size_t) (t * kN + d)] * w;
                                ref[(size_t) d] = xv;
                                if (mode == 0) dot += xv * (double) dir_ref[(size_t) (layer * kN + d)];
                            }
                            const double eff = dot * (double) sc;
                            double ss = 0.0, max_r = 0.0;
                            for (int64_t d = 0; d < kN; ++d) {
                                if (mode == 0) ref[(size_t) d] -= eff * (double) dir_ref[(size_t) (layer * kN + d)];
                                else           ref[(size_t) d] += (double) sc * (double) dir_ref[(size_t) (layer * kN + d)];
                                ss += ref[(size_t) d] * ref[(size_t) d];
                                max_r = std::max(max_r, std::fabs(ref[(size_t) d]));
                            }
                            const double rs_ref = 1.0 / std::sqrt(ss / (double) kN + (double) kEps);
                            const float rs_got = hRs_cv[(size_t) (t * kHC + c)];
                            if (!std::isfinite(rs_got)) ++nonfinite_total;
                            else worst_rel_prefill = std::max(worst_rel_prefill, std::fabs((double) rs_got - rs_ref) / std::max(rs_ref, 1.0));
                            const double denom = std::max(max_r, 1.0);
                            for (int64_t d = 0; d < kN; ++d) {
                                const float got = hR_cv[(size_t) ((t * kHC + c) * kN + d)];
                                if (!std::isfinite(got)) { ++nonfinite_total; continue; }
                                worst_rel_prefill = std::max(worst_rel_prefill, std::fabs((double) got - ref[(size_t) d]) / denom);
                            }
                        }
                    }
                }

                gpu::free(dR_ref); gpu::free(dR_cv); gpu::free(dBo); gpu::free(dInj); gpu::free(dW);
                gpu::free(dRs_ref); gpu::free(dRs_cv); gpu::free(dXn_ref); gpu::free(dXn_cv);
                gpu::free(dLo_ref); gpu::free(dLo_cv);
            }
        }
    }

    // ---- D. Wave 10: Rank-2 single-pass fused kernel (commutativity, orthogonal complement 0-distortion,
    //         non-target layers 0-ULP, Graph Capture 0-re-record independent s1/s2, prefill fused Rank-2) ----
    {
        constexpr int kR2First = 8;
        constexpr int kR2Last = 33;
        std::vector<float> u1_all((size_t) (kL * kN), 0.0f);
        std::vector<float> u2_all((size_t) (kL * kN), 0.0f);
        std::vector<float> s1_all((size_t) kL, 0.0f);
        std::vector<float> s2_all((size_t) kL, 0.0f);
        for (int l = kR2First; l <= kR2Last; ++l) {
            std::vector<double> a(kN), b(kN);
            double na = 0.0;
            for (int d = 0; d < kN; ++d) {
                a[(size_t) d] = (double) det_val(900000 + l * 4096 + d);
                na += a[(size_t) d] * a[(size_t) d];
            }
            na = std::sqrt(na);
            for (int d = 0; d < kN; ++d) a[(size_t) d] /= na;
            double dot = 0.0;
            for (int d = 0; d < kN; ++d) {
                b[(size_t) d] = (double) det_val(950000 + l * 4096 + d);
                dot += a[(size_t) d] * b[(size_t) d];
            }
            double nb = 0.0;
            for (int d = 0; d < kN; ++d) {
                b[(size_t) d] -= dot * a[(size_t) d];
                nb += b[(size_t) d] * b[(size_t) d];
            }
            nb = std::sqrt(nb);
            for (int d = 0; d < kN; ++d) {
                u1_all[(size_t) (l * kN + d)] = (float) a[(size_t) d];
                u2_all[(size_t) (l * kN + d)] = (float) (b[(size_t) d] / nb);
            }
            s1_all[(size_t) l] = 1.75f;
            s2_all[(size_t) l] = 1.50f;
        }

        std::string err;
        CHECK(ks::cvec_upload(u1_all, s1_all, u2_all, s2_all, 0, kR2First, kR2Last, kN, kHC, err));
        CHECK(ks::cvec().rank == 2 && ks::cvec().dir2 != nullptr && ks::cvec().s2 != nullptr);

        constexpr int64_t T = 4;
        constexpr int kTestLayer = 20;
        const size_t nR = (size_t) (T * kHC * kN);
        std::vector<float> hR0(nR);
        for (size_t i = 0; i < nR; ++i) hR0[i] = det_val(1200000 + (int64_t) i);

        float* dR = nullptr;
        CHECK(gpu::alloc_device(&dR, nR * sizeof(float)));

        // D1. Graph Capture with independent RuntimeControlState::cvec_scale and cvec_scale2 (0 graph rebuilds)
        rc::set_cvec_scales(h_rt, 1.0f, 1.0f, false);
        ks::cvec_bind_scale_ptr(&m_rt->cvec_scale);
        ks::cvec_bind_scale2_ptr(&m_rt->cvec_scale2);

        gpu::Graph* gr2 = nullptr;
        CHECK(gpu::begin_capture(st));
        ks::cvec_apply(dR, kTestLayer, T, kHC * kN, nullptr, 0, nullptr, 0, false, st);
        CHECK(gpu::end_capture(st, &gr2) && gr2 != nullptr);

        const std::pair<float, float> pairs[] = {
            {0.0f, 0.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}, {0.5f, 0.25f}, {0.0f, 0.0f}
        };
        std::vector<float> hOut_12(nR);
        for (const auto& [m1, m2] : pairs) {
            CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
            rc::set_cvec_scales(h_rt, m1, m2, false);
            CHECK(gpu::graph_launch(gr2, st));
            CHECK(gpu::stream_sync(st));
            std::vector<float> hOut(nR);
            CHECK(gpu::copy(hOut.data(), dR, nR * sizeof(float)));
            if (m1 == 0.0f && m2 == 0.0f) {
                CHECK(std::memcmp(hOut.data(), hR0.data(), nR * sizeof(float)) == 0);
            } else {
                if (m1 == 1.0f && m2 == 1.0f) hOut_12 = hOut;
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t c = 0; c < kHC; ++c) {
                        double d1 = 0.0, d2 = 0.0;
                        for (int64_t d = 0; d < kN; ++d) {
                            const double hv = hR0[(size_t) ((t * kHC + c) * kN + d)];
                            d1 += hv * u1_all[(size_t) (kTestLayer * kN + d)];
                            d2 += hv * u2_all[(size_t) (kTestLayer * kN + d)];
                        }
                        const double e1 = d1 * 1.75 * m1;
                        const double e2 = d2 * 1.50 * m2;
                        for (int64_t d = 0; d < kN; ++d) {
                            const size_t idx = (size_t) ((t * kHC + c) * kN + d);
                            const double ref = (double) hR0[idx] - e1 * u1_all[(size_t) (kTestLayer * kN + d)]
                                                                 - e2 * u2_all[(size_t) (kTestLayer * kN + d)];
                            const double rel = std::fabs((double) hOut[idx] - ref) / std::max(std::fabs(ref), 1.0);
                            worst_rel_graph = std::max(worst_rel_graph, rel);
                        }
                    }
                }
            }
        }
        gpu::graph_destroy(gr2);

        // D2. Non-target layers (L0..7, L34..47) strict 0-ULP
        rc::set_cvec_scales(h_rt, 1.0f, 1.0f, false);
        for (int l : {0, 1, 7, 34, 39, 47}) {
            CHECK(!ks::cvec().covers(l));
            CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
            ks::cvec_apply(dR, l, T, kHC * kN, nullptr, 0, nullptr, 0, false, st);
            CHECK(gpu::stream_sync(st));
            std::vector<float> hOut(nR);
            CHECK(gpu::copy(hOut.data(), dR, nR * sizeof(float)));
            CHECK(std::memcmp(hOut.data(), hR0.data(), nR * sizeof(float)) == 0);
        }

        // D3. Orthogonal complement (remaining d-2 = 2558 dims) zero distortion & eigenvalues (1-s1, 1-s2)
        {
            std::vector<float> hPerp(nR);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t c = 0; c < kHC; ++c) {
                    double d1 = 0.0, d2 = 0.0;
                    for (int64_t d = 0; d < kN; ++d) {
                        const size_t idx = (size_t) ((t * kHC + c) * kN + d);
                        d1 += (double) hR0[idx] * (double) u1_all[(size_t) (kTestLayer * kN + d)];
                        d2 += (double) hR0[idx] * (double) u2_all[(size_t) (kTestLayer * kN + d)];
                    }
                    for (int64_t d = 0; d < kN; ++d) {
                        const size_t idx = (size_t) ((t * kHC + c) * kN + d);
                        hPerp[idx] = (float) ((double) hR0[idx] - d1 * u1_all[(size_t) (kTestLayer * kN + d)]
                                                                - d2 * u2_all[(size_t) (kTestLayer * kN + d)]);
                    }
                }
            }
            CHECK(gpu::copy(dR, hPerp.data(), nR * sizeof(float)));
            rc::set_cvec_scales(h_rt, 1.0f, 1.0f, false);
            ks::cvec_apply(dR, kTestLayer, T, kHC * kN, nullptr, 0, nullptr, 0, false, st);
            CHECK(gpu::stream_sync(st));
            std::vector<float> hOut(nR);
            CHECK(gpu::copy(hOut.data(), dR, nR * sizeof(float)));
            double max_perp_err = 0.0;
            for (size_t i = 0; i < nR; ++i) max_perp_err = std::max(max_perp_err, std::fabs((double) hOut[i] - (double) hPerp[i]));
            CHECK(max_perp_err < 1e-5);

            // Eigenvalues on hOut_12: h' . u1 == (1 - 1.75)(h . u1) = -0.75 (h . u1), h' . u2 == -0.50 (h . u2)
            double orig1 = 0.0, orig2 = 0.0, post1 = 0.0, post2 = 0.0;
            for (int64_t d = 0; d < kN; ++d) {
                orig1 += (double) hR0[(size_t) d] * u1_all[(size_t) (kTestLayer * kN + d)];
                orig2 += (double) hR0[(size_t) d] * u2_all[(size_t) (kTestLayer * kN + d)];
                post1 += (double) hOut_12[(size_t) d] * u1_all[(size_t) (kTestLayer * kN + d)];
                post2 += (double) hOut_12[(size_t) d] * u2_all[(size_t) (kTestLayer * kN + d)];
            }
            CHECK(std::fabs(post1 - (-0.75 * orig1)) < 1e-4);
            CHECK(std::fabs(post2 - (-0.50 * orig2)) < 1e-4);
        }

        // D4. Commutativity: swap (u1, s1) <-> (u2, s2) yields identical projection
        {
            CHECK(ks::cvec_upload(u2_all, s2_all, u1_all, s1_all, 0, kR2First, kR2Last, kN, kHC, err));
            rc::set_cvec_scales(h_rt, 1.0f, 1.0f, false);
            ks::cvec_bind_scale_ptr(&m_rt->cvec_scale);
            ks::cvec_bind_scale2_ptr(&m_rt->cvec_scale2);
            CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
            ks::cvec_apply(dR, kTestLayer, T, kHC * kN, nullptr, 0, nullptr, 0, false, st);
            CHECK(gpu::stream_sync(st));
            std::vector<float> hOut_21(nR);
            CHECK(gpu::copy(hOut_21.data(), dR, nR * sizeof(float)));
            double max_comm = 0.0;
            for (size_t i = 0; i < nR; ++i) {
                max_comm = std::max(max_comm, std::fabs((double) hOut_12[i] - (double) hOut_21[i]));
            }
            CHECK(max_comm < 1e-5);
        }

        // D5. Prefill fused gr_write_cvec_norm_rs Rank-2 parity & (0,0) 0-ULP
        {
            CHECK(ks::cvec_upload(u1_all, s1_all, u2_all, s2_all, 0, kR2First, kR2Last, kN, kHC, err));
            rc::set_cvec_scales(h_rt, 1.0f, 1.0f, false);
            ks::cvec_bind_scale_ptr(&m_rt->cvec_scale);
            ks::cvec_bind_scale2_ptr(&m_rt->cvec_scale2);

            const size_t nBo = (size_t) (T * kN);
            const size_t nInj = (size_t) (T * kHC);
            const size_t nW = (size_t) (kHC * kN);
            const size_t nRs = (size_t) (T * kHC);
            std::vector<float> hBo(nBo), hInj(nInj), hW(nW);
            for (size_t i = 0; i < nBo; ++i) hBo[i] = det_val(1300000 + (int64_t) i);
            for (size_t i = 0; i < nInj; ++i) hInj[i] = det_val(1400000 + (int64_t) i);
            for (size_t i = 0; i < nW; ++i) hW[i] = 0.5f + 0.5f * det_val(1500000 + (int64_t) i);

            float *dR_ref = nullptr, *dBo = nullptr, *dInj = nullptr, *dW = nullptr, *dRs_ref = nullptr, *dRs_cv = nullptr;
            uint16_t *dXn_ref = nullptr, *dXn_cv = nullptr;
            CHECK(gpu::alloc_device(&dR_ref, nR * sizeof(float)));
            CHECK(gpu::alloc_device(&dBo, nBo * sizeof(float)));
            CHECK(gpu::alloc_device(&dInj, nInj * sizeof(float)));
            CHECK(gpu::alloc_device(&dW, nW * sizeof(float)));
            CHECK(gpu::alloc_device(&dRs_ref, nRs * sizeof(float)));
            CHECK(gpu::alloc_device(&dRs_cv, nRs * sizeof(float)));
            CHECK(gpu::alloc_device(&dXn_ref, nR * sizeof(uint16_t)));
            CHECK(gpu::alloc_device(&dXn_cv, nR * sizeof(uint16_t)));
            CHECK(gpu::copy(dBo, hBo.data(), nBo * sizeof(float)));
            CHECK(gpu::copy(dInj, hInj.data(), nInj * sizeof(float)));
            CHECK(gpu::copy(dW, hW.data(), nW * sizeof(float)));

            // Baseline gr_write_norm_rs vs Rank-2 at (0,0) -> strict 0-ULP
            CHECK(gpu::copy(dR_ref, hR0.data(), nR * sizeof(float)));
            pf::gr_write_norm_rs(dR_ref, dBo, dInj, kHC, dW, 1e-6f, dRs_ref, dXn_ref, T, st, nullptr);
            rc::set_cvec_scales(h_rt, 0.0f, 0.0f, false);
            CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
            pf::gr_write_cvec_norm_rs(dR, dBo, dInj, kHC, kTestLayer, dW, 1e-6f, dRs_cv, dXn_cv, T, st, nullptr);
            CHECK(gpu::stream_sync(st));
            std::vector<float> bR(nR), cR(nR), bRs(nRs), cRs(nRs);
            std::vector<uint16_t> bX(nR), cX(nR);
            CHECK(gpu::copy(bR.data(), dR_ref, nR * sizeof(float)));
            CHECK(gpu::copy(cR.data(), dR, nR * sizeof(float)));
            CHECK(gpu::copy(bRs.data(), dRs_ref, nRs * sizeof(float)));
            CHECK(gpu::copy(cRs.data(), dRs_cv, nRs * sizeof(float)));
            CHECK(gpu::copy(bX.data(), dXn_ref, nR * sizeof(uint16_t)));
            CHECK(gpu::copy(cX.data(), dXn_cv, nR * sizeof(uint16_t)));
            CHECK(std::memcmp(bR.data(), cR.data(), nR * sizeof(float)) == 0);
            CHECK(std::memcmp(bRs.data(), cRs.data(), nRs * sizeof(float)) == 0);
            CHECK(std::memcmp(bX.data(), cX.data(), nR * sizeof(uint16_t)) == 0);

            // Rank-2 active (1.75, 1.50) parity against FP64 oracle
            rc::set_cvec_scales(h_rt, 1.0f, 1.0f, false);
            CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
            pf::gr_write_cvec_norm_rs(dR, dBo, dInj, kHC, kTestLayer, dW, 1e-6f, dRs_cv, dXn_cv, T, st, nullptr);
            CHECK(gpu::stream_sync(st));
            CHECK(gpu::copy(cR.data(), dR, nR * sizeof(float)));
            CHECK(gpu::copy(cRs.data(), dRs_cv, nRs * sizeof(float)));
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t c = 0; c < kHC; ++c) {
                    const double w = 2.0 / (1.0 + std::exp(-(double) hInj[(size_t) (t * kHC + c)] / (double) kHC));
                    std::vector<double> ref(kN);
                    double d1 = 0.0, d2 = 0.0;
                    for (int64_t d = 0; d < kN; ++d) {
                        const double xv = (double) hR0[(size_t) ((t * kHC + c) * kN + d)] + (double) hBo[(size_t) (t * kN + d)] * w;
                        ref[(size_t) d] = xv;
                        d1 += xv * u1_all[(size_t) (kTestLayer * kN + d)];
                        d2 += xv * u2_all[(size_t) (kTestLayer * kN + d)];
                    }
                    double ss = 0.0, max_r = 0.0;
                    for (int64_t d = 0; d < kN; ++d) {
                        ref[(size_t) d] -= (d1 * 1.75) * u1_all[(size_t) (kTestLayer * kN + d)]
                                         + (d2 * 1.50) * u2_all[(size_t) (kTestLayer * kN + d)];
                        ss += ref[(size_t) d] * ref[(size_t) d];
                        max_r = std::max(max_r, std::fabs(ref[(size_t) d]));
                    }
                    const double rs_ref = 1.0 / std::sqrt(ss / (double) kN + 1e-6);
                    worst_rel_prefill = std::max(worst_rel_prefill, std::fabs((double) cRs[(size_t) (t * kHC + c)] - rs_ref) / std::max(rs_ref, 1.0));
                    for (int64_t d = 0; d < kN; ++d) {
                        const double got = cR[(size_t) ((t * kHC + c) * kN + d)];
                        worst_rel_prefill = std::max(worst_rel_prefill, std::fabs(got - ref[(size_t) d]) / std::max(max_r, 1.0));
                    }
                }
            }
            gpu::free(dR_ref); gpu::free(dBo); gpu::free(dInj); gpu::free(dW);
            gpu::free(dRs_ref); gpu::free(dRs_cv); gpu::free(dXn_ref); gpu::free(dXn_cv);
        }
        gpu::free(dR);
    }

    ks::cvec_bind_scale_ptr(nullptr);
    gpu::stream_destroy(st);
    gpu::free(h_rt);

    CHECK(nonfinite_total == 0);
    CHECK(canary_broken == 0);
    CHECK(worst_rel_apply <= 1e-6);
    CHECK(worst_rel_graph <= 1e-6);
    CHECK(worst_rel_prefill <= 1e-6);

    std::printf("archi_cvec_test GPU parity: worst_rel_apply=%.3e worst_rel_graph=%.3e worst_rel_prefill=%.3e nonfinite=%d canary_broken=%d\n",
                worst_rel_apply, worst_rel_graph, worst_rel_prefill, nonfinite_total, canary_broken);
}

void test_stage5b_h_rank5_mgs_cvec_meta_and_branch() {
    namespace kvb = archi_own::kv_grow_b70;
    namespace gpu = archi::gpu;
    namespace ks = archi::kernels;

    constexpr int64_t kL = 48;
    constexpr int64_t kN = 2560;
    constexpr int64_t kHC = 4;
    constexpr int kFirst = 8;
    constexpr int kLast = 39;
    constexpr int kLayer = 22;

    struct MockFile {
        std::vector<std::string> names;
        std::vector<std::vector<float>> vecs;
    } mf;
    for (int l = kFirst; l <= kLast; ++l) {
        std::vector<float> base(kN);
        for (int64_t d = 0; d < kN; ++d) base[(size_t) d] = det_val(1700000 + l * 4096 + d);
        for (int r = 1; r <= 5; ++r) {
            std::vector<float> v(kN);
            for (int64_t d = 0; d < kN; ++d) {
                v[(size_t) d] = det_val(1800000 + r * 250000 + l * 4096 + d) + 0.30f * base[(size_t) d];
            }
            mf.names.push_back((r == 1 ? std::string("direction.") : ("direction" + std::to_string(r) + ".")) + std::to_string(l));
            mf.vecs.push_back(std::move(v));
        }
    }
    kvb::ControlVecFileOps fops{};
    fops.ctx = &mf;
    fops.open_file = [](const char*, std::string*, void* ctx) -> void* { return ctx; };
    fops.close_file = [](void*, void*) {};
    fops.get_meta_string = [](void*, const char* key, std::string* out, void*) -> bool {
        if (std::strcmp(key, "general.architecture") == 0) { *out = "controlvector"; return true; }
        if (std::strcmp(key, "cvec.apply_target") == 0) { *out = "branch_writes"; return true; }
        return false;
    };
    fops.get_meta_num = [](void*, const char* key, double* out, void*) -> bool {
        if (std::strcmp(key, "cvec.rank") == 0) { *out = 5.0; return true; }
        if (std::strcmp(key, "cvec.layer_start") == 0) { *out = 8.0; return true; }
        if (std::strcmp(key, "cvec.layer_end") == 0) { *out = 39.0; return true; }
        if (std::strcmp(key, "cvec.recommended_scale") == 0) { *out = 1.4; return true; }
        if (std::strcmp(key, "cvec.scale2_ratio") == 0) { *out = 0.85; return true; }
        if (std::strcmp(key, "cvec.scale3_ratio") == 0) { *out = 0.70; return true; }
        if (std::strcmp(key, "cvec.scale4_ratio") == 0) { *out = 0.55; return true; }
        if (std::strcmp(key, "cvec.scale5_ratio") == 0) { *out = 0.40; return true; }
        return false;
    };
    fops.tensor_count = [](void* h, void*) -> int64_t {
        return static_cast<int64_t>(static_cast<MockFile*>(h)->names.size());
    };
    fops.get_tensor = [](void* h, int64_t idx, kvb::ControlVecTensorInfo* out, std::string*, void*) -> bool {
        auto* m = static_cast<MockFile*>(h);
        out->name = m->names[(size_t) idx].c_str();
        out->type = 0;
        out->n_elements = m->vecs[(size_t) idx].size();
        out->data = m->vecs[(size_t) idx].data();
        out->raw_data = out->data;
        return true;
    };

    kvb::ControlVecHostResult res;
    std::string err;
    std::vector<kvb::ControlVecSpec> specs{{"mock_h_v4_r5.gguf", 1.0f}};
    CHECK(kvb::load_control_vectors_host(specs, kL, kN, 0, -1, -1, -1, fops, res, err));
    CHECK(res.rank == 5 && res.apply_target == 1);
    CHECK(res.first == 8 && res.last == 39);

    const float* bases[5] = {
        res.dir.data() + (size_t) (kLayer * kN),
        res.dir2.data() + (size_t) (kLayer * kN),
        res.extra_dirs[0].data() + (size_t) (kLayer * kN),
        res.extra_dirs[1].data() + (size_t) (kLayer * kN),
        res.extra_dirs[2].data() + (size_t) (kLayer * kN),
    };
    for (int a = 0; a < 5; ++a) {
        for (int b = a; b < 5; ++b) {
            double dp = 0.0;
            for (int64_t d = 0; d < kN; ++d) dp += (double) bases[a][d] * (double) bases[b][d];
            CHECK(std::fabs(dp - ((a == b) ? 1.0 : 0.0)) < 1e-5);
        }
    }

    CHECK(ks::cvec_upload(res.dir, res.scales, res.dir2, res.scales2,
                          res.extra_dirs, res.extra_scales, res.apply_target,
                          0, res.first, res.last, kN, kHC, err));
    CHECK(ks::cvec().rank == 5 && ks::cvec().apply_target == 1);

    void* st = gpu::stream_create();
    CHECK(st != nullptr);
    constexpr int64_t kT = 2;
    const size_t nR = (size_t) (kT * kHC * kN);
    const size_t nX = (size_t) (kT * kN);
    std::vector<float> hR0(nR), hX0(nX);
    for (size_t i = 0; i < nR; ++i) hR0[i] = det_val(2500000 + (int64_t) i);
    for (size_t i = 0; i < nX; ++i) hX0[i] = det_val(2600000 + (int64_t) i);
    float *dR = nullptr, *dX = nullptr;
    CHECK(gpu::alloc_device(&dR, nR * sizeof(float)));
    CHECK(gpu::alloc_device(&dX, nX * sizeof(float)));

    const float sc_vals[5] = {
        res.scales[(size_t) kLayer],
        res.scales2[(size_t) kLayer],
        res.extra_scales[0][(size_t) kLayer],
        res.extra_scales[1][(size_t) kLayer],
        res.extra_scales[2][(size_t) kLayer],
    };

    ks::cvec_set_scale(1.0f);
    CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
    ks::cvec_apply(dR, kLayer, kT, kHC * kN, nullptr, 0, nullptr, 0, false, st);
    CHECK(gpu::stream_sync(st));
    std::vector<float> gotR(nR);
    CHECK(gpu::copy(gotR.data(), dR, nR * sizeof(float)));
    double worst_r5 = 0.0;
    for (int64_t t = 0; t < kT; ++t) {
        for (int64_t c = 0; c < kHC; ++c) {
            const size_t base_off = (size_t) ((t * kHC + c) * kN);
            double dots[5] = {};
            for (int a = 0; a < 5; ++a) {
                for (int64_t d = 0; d < kN; ++d) dots[a] += (double) hR0[base_off + (size_t) d] * (double) bases[a][d];
                dots[a] *= (double) sc_vals[a];
            }
            for (int64_t d = 0; d < kN; ++d) {
                double ref = (double) hR0[base_off + (size_t) d];
                for (int a = 0; a < 5; ++a) ref -= dots[a] * (double) bases[a][d];
                worst_r5 = std::max(worst_r5, std::fabs((double) gotR[base_off + (size_t) d] - ref) / std::max(std::fabs(ref), 1.0));
            }
        }
    }
    CHECK(worst_r5 < 1e-5);

    CHECK(gpu::copy(dX, hX0.data(), nX * sizeof(float)));
    ks::cvec_apply_branch(dX, kLayer, kT, kN, st);
    CHECK(gpu::stream_sync(st));
    std::vector<float> gotX(nX);
    CHECK(gpu::copy(gotX.data(), dX, nX * sizeof(float)));
    double worst_br = 0.0;
    for (int64_t t = 0; t < kT; ++t) {
        const size_t base_off = (size_t) (t * kN);
        double dots[5] = {};
        for (int a = 0; a < 5; ++a) {
            for (int64_t d = 0; d < kN; ++d) dots[a] += (double) hX0[base_off + (size_t) d] * (double) bases[a][d];
            dots[a] *= (double) sc_vals[a];
        }
        for (int64_t d = 0; d < kN; ++d) {
            double ref = (double) hX0[base_off + (size_t) d];
            for (int a = 0; a < 5; ++a) ref -= dots[a] * (double) bases[a][d];
            worst_br = std::max(worst_br, std::fabs((double) gotX[base_off + (size_t) d] - ref) / std::max(std::fabs(ref), 1.0));
        }
    }
    CHECK(worst_br < 1e-5);

    ks::cvec_set_scale(0.0f);
    CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
    CHECK(gpu::copy(dX, hX0.data(), nX * sizeof(float)));
    ks::cvec_apply(dR, kLayer, kT, kHC * kN, nullptr, 0, nullptr, 0, false, st);
    ks::cvec_apply_branch(dX, kLayer, kT, kN, st);
    CHECK(gpu::stream_sync(st));
    CHECK(gpu::copy(gotR.data(), dR, nR * sizeof(float)));
    CHECK(gpu::copy(gotX.data(), dX, nX * sizeof(float)));
    CHECK(std::memcmp(gotR.data(), hR0.data(), nR * sizeof(float)) == 0);
    CHECK(std::memcmp(gotX.data(), hX0.data(), nX * sizeof(float)) == 0);

    CHECK(ks::cvec_upload(res.dir, res.scales, 0, res.first, res.last, kN, kHC, err));
    CHECK(ks::cvec().rank == 1 && ks::cvec().apply_target == 0);
    for (int ax = 0; ax < 4; ++ax) CHECK(ks::cvec().dir_extra[(size_t) ax] == nullptr);

    gpu::stream_destroy(st);
    gpu::free(dR);
    gpu::free(dX);
}

}  // namespace

struct HotfixPrefillGpuOps {
    using gpu_Stream = void*;
    static constexpr int64_t HC = 4;
    static constexpr int64_t N = 2560;
    static constexpr int64_t D = 4 * 2560;
    static constexpr float EPS = 1e-6f;
    static inline int n_branch = 0;
    static inline int n_fused_cvec = 0;
    static inline int n_fused_norm = 0;
    static inline int n_gr_write = 0;
    static inline int n_cvec_apply = 0;
    static void reset() { n_branch = n_fused_cvec = n_fused_norm = n_gr_write = n_cvec_apply = 0; }
    static void k_cvec_apply_branch(float* bo, int64_t l, int64_t T, int64_t ld, void* cs) {
        ++n_branch;
        ks::cvec_apply_branch(bo, l, T, ld, cs);
    }
    static void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t hc, int64_t l,
                                      const float* wnn, float eps, float* xn, uint16_t* xn16, int64_t T, void* cs, uint16_t* xn16_lo) {
        ++n_fused_cvec;
        pf::gr_write_cvec_norm_rs(R, bo, inj, hc, l, wnn, eps, xn, xn16, T, cs, xn16_lo);
    }
    static void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t hc,
                                 const float* wnn, float eps, float* xn, uint16_t* xn16, int64_t T, void* cs, uint16_t* xn16_lo) {
        ++n_fused_norm;
        pf::gr_write_norm_rs(R, bo, inj, hc, wnn, eps, xn, xn16, T, cs, xn16_lo);
    }
    static void gr_write(float* R, const float* bo, const float* inj, int64_t hc, int64_t T, void* cs) {
        ++n_gr_write;
        pf::gr_write(R, bo, inj, hc, T, cs);
    }
    static void k_cvec_apply(float* R, int64_t l, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld,
                             const float* inj, int64_t inj_ld, bool write, void* cs) {
        ++n_cvec_apply;
        ks::cvec_apply(R, l, T, r_ld, bo, bo_ld, inj, inj_ld, write, cs);
    }
};

void test_stage5b_hotfix_driver_wiring_gpu() {
    namespace pfd = archi_own::prefill_driver_b70;
    namespace vwd = archi_own::verify_window_driver_b70;
    namespace tap = archi_own::cvec_tap_b70;

    constexpr int64_t kL = 48;
    constexpr int64_t kN = 2560;
    constexpr int64_t kHC = 4;
    constexpr int64_t kD = kHC * kN;
    constexpr int64_t kT = 2;
    constexpr int kFirst = 8, kLast = 39, kLayer = 22;

    // Build 5 orthonormal basis vectors for kLayer
    std::array<std::vector<float>, 5> dirs;
    for (int a = 0; a < 5; ++a) {
        dirs[(size_t) a].assign((size_t) (kL * kN), 0.0f);
        std::vector<double> v((size_t) kN, 0.0);
        for (int64_t d = 0; d < kN; ++d) v[(size_t) d] = (double) det_val(3100000 + a * 8192 + d);
        for (int b = 0; b < a; ++b) {
            double dp = 0.0;
            const float* ub = dirs[(size_t) b].data() + (size_t) (kLayer * kN);
            for (int64_t d = 0; d < kN; ++d) dp += v[(size_t) d] * (double) ub[d];
            for (int64_t d = 0; d < kN; ++d) v[(size_t) d] -= dp * (double) ub[d];
        }
        double nrm = 0.0;
        for (double x : v) nrm += x * x;
        nrm = std::sqrt(nrm);
        float* dst = dirs[(size_t) a].data() + (size_t) (kLayer * kN);
        for (int64_t d = 0; d < kN; ++d) dst[d] = (float) (v[(size_t) d] / nrm);
    }

    std::vector<float> s1((size_t) kL, 0.0f), s2((size_t) kL, 0.0f);
    std::array<std::vector<float>, 4> ex_d, ex_s;
    for (int i = 0; i < 3; ++i) ex_s[(size_t) i].assign((size_t) kL, 0.0f);
    // Deliberately put strong scales on axes 3..5 (and also non-zero on 1..2) to verify no Rank>2 drop.
    s1[(size_t) kLayer] = 0.25f;
    s2[(size_t) kLayer] = 0.30f;
    ex_d[0] = dirs[2]; ex_s[0][(size_t) kLayer] = 0.70f;
    ex_d[1] = dirs[3]; ex_s[1][(size_t) kLayer] = 0.65f;
    ex_d[2] = dirs[4]; ex_s[2][(size_t) kLayer] = 0.60f;

    void* st = gpu::stream_create();
    CHECK(st != nullptr);
    const size_t nR = (size_t) (kT * kD);
    const size_t nBo = (size_t) (kT * kN);
    const size_t nInj = (size_t) (kT * kHC);
    std::vector<float> hR0(nR), hBo0(nBo), hInj(nInj), hWnn((size_t) kD, 1.0f);
    for (size_t i = 0; i < nR; ++i) hR0[i] = det_val(3200000 + (int64_t) i);
    for (size_t i = 0; i < nBo; ++i) hBo0[i] = det_val(3300000 + (int64_t) i);
    for (size_t i = 0; i < nInj; ++i) hInj[i] = 0.35f + 0.1f * (float) (i % kHC);

    float *dR = nullptr, *dBo = nullptr, *dInj = nullptr, *dWnn = nullptr, *dXn = nullptr;
    uint16_t* dXn16 = nullptr;
    CHECK(gpu::alloc_device(&dR, nR * sizeof(float)));
    CHECK(gpu::alloc_device(&dBo, nBo * sizeof(float)));
    CHECK(gpu::alloc_device(&dInj, nInj * sizeof(float)));
    CHECK(gpu::alloc_device(&dWnn, (size_t) kD * sizeof(float)));
    CHECK(gpu::alloc_device(&dXn, (size_t) (kT * kHC) * sizeof(float)));
    CHECK(gpu::alloc_device(&dXn16, nR * sizeof(uint16_t)));
    CHECK(gpu::copy(dInj, hInj.data(), nInj * sizeof(float)));
    CHECK(gpu::copy(dWnn, hWnn.data(), (size_t) kD * sizeof(float)));

    std::string err;

    // -----------------------------------------------------------------------
    // E2E Test 1: Pass-2 Steered Tap efficacy under tap_mode_active() == true
    // -----------------------------------------------------------------------
    {
        CHECK(ks::cvec_upload(dirs[0], s1, dirs[1], s2, 0, kFirst, kLast, kN, kHC, err));
        ks::cvec_set_enabled(true);
        ks::cvec_set_scale(1.0f);
        ks::cvec_set_scale2(1.0f);
        tap::ScopedTapModeGuard tap_guard(true);
        CHECK(tap::tap_mode_active());

        // Pass-1 (unsteered: covers == false)
        CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        CHECK(gpu::copy(dBo, hBo0.data(), nBo * sizeof(float)));
        HotfixPrefillGpuOps::reset();
        bool normed1 = false;
        const auto cp1 = pfd::plan_prefill_cvec(1, kLayer + 1, kL, false, /*covers=*/false, 0, 2, true);
        pfd::dispatch_prefill_hc_write_cvec<HotfixPrefillGpuOps>(
            cp1, kLayer, kT, false, dR, dBo, dInj, cp1.fuse_next_norm ? dWnn : nullptr, dXn, dXn16, nullptr, st, normed1, [](bool) {});
        CHECK(gpu::stream_sync(st));
        std::vector<float> r_pass1(nR);
        CHECK(gpu::copy(r_pass1.data(), dR, nR * sizeof(float)));
        CHECK(HotfixPrefillGpuOps::n_fused_norm == 1 && HotfixPrefillGpuOps::n_fused_cvec == 0);

        // Pass-2 (steered: covers == true, tap_mode_active() == true -> must still steer!)
        CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        CHECK(gpu::copy(dBo, hBo0.data(), nBo * sizeof(float)));
        HotfixPrefillGpuOps::reset();
        bool normed2 = false;
        const auto cp2 = pfd::plan_prefill_cvec(1, kLayer + 1, kL, false, ks::cvec().covers(kLayer), ks::cvec().apply_target, ks::cvec().rank, true);
        CHECK(cp2.steered_block_end && cp2.fuse_next_norm);
        pfd::dispatch_prefill_hc_write_cvec<HotfixPrefillGpuOps>(
            cp2, kLayer, kT, false, dR, dBo, dInj, cp2.fuse_next_norm ? dWnn : nullptr, dXn, dXn16, nullptr, st, normed2, [](bool) {});
        CHECK(gpu::stream_sync(st));
        std::vector<float> r_pass2(nR);
        CHECK(gpu::copy(r_pass2.data(), dR, nR * sizeof(float)));
        CHECK(HotfixPrefillGpuOps::n_fused_cvec == 1);
        double max_diff = 0.0;
        for (size_t i = 0; i < nR; ++i) max_diff = std::max(max_diff, std::fabs((double) r_pass2[i] - (double) r_pass1[i]));
        CHECK(max_diff > 1e-2);
    }

    // -----------------------------------------------------------------------
    // E2E Test 2: Rank-5 block_end Prefill (ARCHI_CVEC_FUSE=1) == Decode (unfused cvec_apply)
    // -----------------------------------------------------------------------
    {
        CHECK(ks::cvec_upload(dirs[0], s1, dirs[1], s2, ex_d, ex_s, /*apply_target=*/0, 0, kFirst, kLast, kN, kHC, err));
        CHECK(ks::cvec().rank == 5 && ks::cvec().apply_target == 0);
        ks::cvec_set_enabled(true);
        ks::cvec_set_scale(1.0f);
        ks::cvec_set_scale2(1.0f);

        // Prefill driver path with cvec_fuse=true
        CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        CHECK(gpu::copy(dBo, hBo0.data(), nBo * sizeof(float)));
        HotfixPrefillGpuOps::reset();
        bool normed = false;
        const auto cp = pfd::plan_prefill_cvec(1, kLayer + 1, kL, false, ks::cvec().covers(kLayer), ks::cvec().apply_target, ks::cvec().rank, /*cvec_fuse=*/true);
        CHECK(cp.steered_block_end && !cp.fuse_next_norm);
        pfd::dispatch_prefill_hc_write_cvec<HotfixPrefillGpuOps>(
            cp, kLayer, kT, false, dR, dBo, dInj, cp.fuse_next_norm ? dWnn : nullptr, dXn, dXn16, nullptr, st, normed, [](bool) {});
        CHECK(gpu::stream_sync(st));
        CHECK(HotfixPrefillGpuOps::n_fused_cvec == 0 && HotfixPrefillGpuOps::n_gr_write == 1 && HotfixPrefillGpuOps::n_cvec_apply == 1);
        std::vector<float> r_prefill(nR);
        CHECK(gpu::copy(r_prefill.data(), dR, nR * sizeof(float)));

        // Reference Decode / unfused path: gr_write + cvec_apply
        CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        pf::gr_write(dR, dBo, dInj, kHC, kT, st);
        ks::cvec_apply(dR, kLayer, kT, kD, nullptr, 0, nullptr, 0, false, st);
        CHECK(gpu::stream_sync(st));
        std::vector<float> r_decode(nR);
        CHECK(gpu::copy(r_decode.data(), dR, nR * sizeof(float)));
        CHECK(std::memcmp(r_prefill.data(), r_decode.data(), nR * sizeof(float)) == 0);

        // Also prove axes 3..5 actually changed R vs Rank-2-only fused kernel
        CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        pf::gr_write_cvec_norm_rs(dR, dBo, dInj, kHC, kLayer, dWnn, 1e-6f, dXn, dXn16, kT, st, nullptr);
        CHECK(gpu::stream_sync(st));
        std::vector<float> r_rank2_only(nR);
        CHECK(gpu::copy(r_rank2_only.data(), dR, nR * sizeof(float)));
        double diff_axes35 = 0.0;
        for (size_t i = 0; i < nR; ++i) diff_axes35 = std::max(diff_axes35, std::fabs((double) r_prefill[i] - (double) r_rank2_only[i]));
        CHECK(diff_axes35 > 1e-2);
    }

    // -----------------------------------------------------------------------
    // E2E Test 3: apply_target=1 (branch_writes) across Prefill + Verify Window drivers
    // -----------------------------------------------------------------------
    {
        CHECK(ks::cvec_upload(dirs[0], s1, dirs[1], s2, ex_d, ex_s, /*apply_target=*/1, 0, kFirst, kLast, kN, kHC, err));
        CHECK(ks::cvec().rank == 5 && ks::cvec().apply_target == 1);
        ks::cvec_set_enabled(true);
        ks::cvec_set_scale(1.0f);
        ks::cvec_set_scale2(1.0f);

        // Prefill half=0 and half=1: branch_writes steers dBo, leaves gr_write_norm_rs intact, never calls block_end cvec
        for (int half = 0; half < 2; ++half) {
            CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
            CHECK(gpu::copy(dBo, hBo0.data(), nBo * sizeof(float)));
            HotfixPrefillGpuOps::reset();
            bool normed = false;
            const auto cp = pfd::plan_prefill_cvec(half, half == 0 ? kLayer : kLayer + 1, kL, false,
                                                   ks::cvec().covers(kLayer), ks::cvec().apply_target, ks::cvec().rank, true);
            CHECK(cp.apply_branch && !cp.steered_block_end && cp.fuse_next_norm);
            pfd::dispatch_prefill_hc_write_cvec<HotfixPrefillGpuOps>(
                cp, kLayer, kT, false, dR, dBo, dInj, dWnn, dXn, dXn16, nullptr, st, normed, [](bool) {});
            CHECK(gpu::stream_sync(st));
            CHECK(HotfixPrefillGpuOps::n_branch == 1 && HotfixPrefillGpuOps::n_fused_norm == 1);
            CHECK(HotfixPrefillGpuOps::n_fused_cvec == 0 && HotfixPrefillGpuOps::n_cvec_apply == 0);
            std::vector<float> got_bo(nBo);
            CHECK(gpu::copy(got_bo.data(), dBo, nBo * sizeof(float)));
            double bo_diff = 0.0;
            for (size_t i = 0; i < nBo; ++i) bo_diff = std::max(bo_diff, std::fabs((double) got_bo[i] - (double) hBo0[i]));
            CHECK(bo_diff > 1e-2);
        }

        // Verify Window half=0 branch_writes helper + real GPU cvec_apply_branch
        CHECK(vwd::cvec_prev_block_end_applied(kLayer + 1, ks::cvec().covers(kLayer), ks::cvec().apply_target) == false);
        CHECK(gpu::copy(dBo, hBo0.data(), nBo * sizeof(float)));
        const bool fired = vwd::cvec_apply_half0_branch_if_needed(
            ks::cvec().covers(kLayer), ks::cvec().apply_target, dBo, kLayer, (int) kT, kN, st,
            [](float* x, int64_t l, int t, int64_t ld, void* s) { ks::cvec_apply_branch(x, l, t, ld, s); });
        CHECK(fired);
        CHECK(gpu::stream_sync(st));
        std::vector<float> vw_bo(nBo);
        CHECK(gpu::copy(vw_bo.data(), dBo, nBo * sizeof(float)));
        double vw_diff = 0.0;
        for (size_t i = 0; i < nBo; ++i) vw_diff = std::max(vw_diff, std::fabs((double) vw_bo[i] - (double) hBo0[i]));
        CHECK(vw_diff > 1e-2);
    }

    gpu::stream_destroy(st);
    gpu::free(dR);
    gpu::free(dBo);
    gpu::free(dInj);
    gpu::free(dWnn);
    gpu::free(dXn);
    gpu::free(dXn16);
}

int main() {
    test_host_loader_and_cli();
    test_gpu_cvec_parity_and_graph();
    test_stage5b_h_rank5_mgs_cvec_meta_and_branch();
    test_stage5b_hotfix_driver_wiring_gpu();
    std::printf("archi_cvec_test: %d/%d passed\n", g_cases - g_fail, g_cases);
    return g_fail == 0 ? 0 : 1;
}
