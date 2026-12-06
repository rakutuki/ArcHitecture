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
        if (std::strcmp(key, "general.architecture") == 0) {
            *out = static_cast<FakeGguf*>(h)->arch;
            return true;
        }
        return false;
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

}  // namespace

int main() {
    test_host_loader_and_cli();
    test_gpu_cvec_parity_and_graph();
    std::printf("archi_cvec_test: %d/%d passed\n", g_cases - g_fail, g_cases);
    return g_fail == 0 ? 0 : 1;
}
