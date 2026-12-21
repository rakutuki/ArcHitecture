// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// tests/archi_q4_cvec_test.cpp - Control Vector (R2) verification for Qwen4-35B-A3B (architec-q4):
//   1. Synthetic 1D [2048] 40-layer GGUF generation in temp dir (always deleted on exit; 0 .gguf left in repo).
//   2. Pre-load guards: 2560-dim rejection, 2D [2, 1024] rejection, non-numeric direction.abc rejection,
//      layer range start >= 40 rejection (no inverted "41..39"), inverted range rejection, and 4..36 / 4..39 loading.
//   3. GPU section (self-skips when no GPU is present): apply_2048_sg32 single & per-row batch isolation
//      (row_scales = {0, 1, 0.5, 0} for project and {0, 1, -0.5, 2} for add) with 0-ULP zero rows and FP64 oracle parity.

#include "archi/core/gpu.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/cvec.hpp"
#include "kernels/cvec_b70.hpp"
#include "kernels/prefill_elem_b70.hpp"
#include "runtime/cli_options_b70.hpp"
#include "runtime/cvec_tap_q4.hpp"
#include "runtime/prefill_driver_b70.hpp"
#include "runtime/verify_window_driver_b70.hpp"
#include "runtime/generate_helpers_b70.hpp"
#include "runtime/runtime_control_b70.hpp"
#include "weights/gguf_reader_b70.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_cases = 0;
int g_fail = 0;

void check(bool ok, const char* expr, int line) {
    ++g_cases;
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL archi_q4_cvec_test.cpp:%d: %s\n", line, expr);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        std::error_code ec;
        if (!path.empty()) std::filesystem::remove(path, ec);
    }
};

struct GgufTensorSpec {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 0;   // 0 = F32
    std::vector<float> data;
};

void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
void append_str(std::vector<uint8_t>& b, const std::string& s) {
    append_u64(b, static_cast<uint64_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}

void append_f32(std::vector<uint8_t>& b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    append_u32(b, u);
}

struct GgufKvSpec {
    std::string key;
    uint32_t type = 8;   // 4 = UINT32, 6 = FLOAT32, 8 = STRING
    uint32_t u32 = 0;
    float f32 = 0.0f;
    std::string str;
};

bool write_synthetic_cvec_gguf(const std::filesystem::path& path, const std::vector<GgufTensorSpec>& tensors,
                               const std::string& arch = "controlvector", const std::string& hint = "qwen4exp",
                               const std::vector<GgufKvSpec>& extra_kvs = {}) {
    std::vector<uint8_t> buf;
    // GGUF v3 header
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_u32(buf, 3u);
    append_u64(buf, static_cast<uint64_t>(tensors.size()));
    append_u64(buf, 2u + static_cast<uint64_t>(extra_kvs.size()));
    // KV 1: general.architecture (string type = 8)
    append_str(buf, "general.architecture");
    append_u32(buf, 8u);
    append_str(buf, arch);
    // KV 2: controlvector.model_hint
    append_str(buf, "controlvector.model_hint");
    append_u32(buf, 8u);
    append_str(buf, hint);
    for (const auto& kv : extra_kvs) {
        append_str(buf, kv.key);
        append_u32(buf, kv.type);
        if (kv.type == 4u) append_u32(buf, kv.u32);
        else if (kv.type == 6u) append_f32(buf, kv.f32);
        else append_str(buf, kv.str);
    }
    // Tensor headers (32-byte aligned offsets)
    uint64_t cur_off = 0;
    std::vector<uint64_t> offsets;
    for (const auto& t : tensors) {
        append_str(buf, t.name);
        append_u32(buf, static_cast<uint32_t>(t.shape.size()));
        for (uint64_t d : t.shape) append_u64(buf, d);
        append_u32(buf, t.type);
        append_u64(buf, cur_off);
        offsets.push_back(cur_off);
        uint64_t bytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
        cur_off += (bytes + 31u) & ~31ull;
    }
    while ((buf.size() & 31u) != 0u) buf.push_back(0u);
    const size_t data_start = buf.size();
    buf.resize(data_start + static_cast<size_t>(cur_off), 0u);
    for (size_t i = 0; i < tensors.size(); ++i) {
        const size_t dst = data_start + static_cast<size_t>(offsets[i]);
        std::memcpy(buf.data() + dst, tensors[i].data.data(), tensors[i].data.size() * sizeof(float));
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return out.good();
}

archi_own::kv_grow_b70::ControlVecFileOps make_test_file_ops() {
    namespace kvb = archi_own::kv_grow_b70;
    kvb::ControlVecFileOps ops;
    ops.open_file = [](const char* path, std::string* e, void*) -> void* {
        try { return new archi::weights::GgufFile(path); }
        catch (const std::exception& ex) { if (e) *e = ex.what(); return nullptr; }
    };
    ops.close_file = [](void* h, void*) { delete static_cast<archi::weights::GgufFile*>(h); };
    ops.get_meta_string = [](void* h, const char* key, std::string* out, void*) -> bool {
        const auto* m = static_cast<archi::weights::GgufFile*>(h)->get(key);
        if (m == nullptr) return false;
        *out = m->s;
        return true;
    };
    ops.get_meta_num = [](void* h, const char* key, double* out, void*) -> bool {
        const auto* m = static_cast<archi::weights::GgufFile*>(h)->get(key);
        if (m == nullptr || !m->is_num()) return false;
        *out = m->num();
        return true;
    };
    ops.tensor_count = [](void* h, void*) -> int64_t {
        return static_cast<int64_t>(static_cast<archi::weights::GgufFile*>(h)->tensors().size());
    };
    ops.get_tensor = [](void* h, int64_t idx, kvb::ControlVecTensorInfo* out, std::string*, void*) -> bool {
        auto* f = static_cast<archi::weights::GgufFile*>(h);
        const auto& t = f->tensors()[static_cast<size_t>(idx)];
        out->name = t.name.c_str();
        out->type = static_cast<int32_t>(t.type);
        out->n_elements = t.elements();
        const void* ptr = f->tensor_data(t);
        out->data = reinterpret_cast<const float*>(ptr);
        out->raw_data = ptr;
        return true;
    };
    return ops;
}

void test_cpu_guards_and_load() {
    constexpr int64_t kL = 40;
    constexpr int64_t kN = 2048;
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const std::string tag = std::to_string(reinterpret_cast<uintptr_t>(&g_cases));

    // 1. Valid 40-layer 1D [2048] GGUF (direction.1..39)
    TempFileGuard g_ok{tmp_dir / ("archi_q4_cvec_ok_" + tag + ".gguf")};
    {
        std::vector<GgufTensorSpec> ts;
        for (int l = 1; l < kL; ++l) {
            std::vector<float> v((size_t) kN, 0.0f);
            for (int i = 0; i < kN; ++i) v[(size_t) i] = std::sin(0.01f * (float) (l * 13 + i));
            ts.push_back({"direction." + std::to_string(l), {(uint64_t) kN}, 0u, std::move(v)});
        }
        CHECK(write_synthetic_cvec_gguf(g_ok.path, ts));
    }
    const std::vector<archi_own::kv_grow_b70::ControlVecSpec> ok_specs{{g_ok.path.string(), 1.0f}};
    std::string err;
    CHECK(archi_own::generate_helpers_b70::validate_control_vector_inputs_q4(ok_specs, kL, kN, 4, 36, err));
    CHECK(archi_own::generate_helpers_b70::validate_control_vector_inputs_q4(ok_specs, kL, kN, 4, 39, err));
    CHECK(archi_own::generate_helpers_b70::validate_control_vector_inputs_q4(ok_specs, kL, kN, -1, -1, err));

    // Range 4..36 vs 4..39 host load
    {
        auto ops = make_test_file_ops();
        archi_own::kv_grow_b70::ControlVecHostResult r36, r39;
        CHECK(archi_own::kv_grow_b70::load_control_vectors_host(ok_specs, kL, kN, 0, 4, 36, -1, ops, r36, err));
        CHECK(r36.first == 4 && r36.last == 36 && r36.steered == 33);
        CHECK(r36.active[0] == 0 && r36.active[3] == 0 && r36.active[4] == 1 && r36.active[36] == 1 && r36.active[37] == 0 && r36.active[39] == 0);
        CHECK(archi_own::kv_grow_b70::load_control_vectors_host(ok_specs, kL, kN, 1, 4, 39, -1, ops, r39, err));
        CHECK(r39.first == 4 && r39.last == 39 && r39.steered == 36);
        CHECK(r39.active[39] == 1 && r39.scales[39] == 1.0f);
    }

    // 2. Out-of-range start >= 40 (no inverted "41..39") & inverted range
    err.clear();
    CHECK(!archi_own::generate_helpers_b70::validate_control_vector_inputs_q4(ok_specs, kL, kN, 41, 44, err));
    CHECK(err.find("exceeds model layers") != std::string::npos);
    CHECK(err.find("41..39") == std::string::npos);
    err.clear();
    CHECK(!archi_own::generate_helpers_b70::validate_control_vector_inputs_q4(ok_specs, kL, kN, 40, 44, err));
    CHECK(err.find("exceeds model layers") != std::string::npos);
    err.clear();
    CHECK(!archi_own::generate_helpers_b70::validate_control_vector_inputs_q4(ok_specs, kL, kN, 20, 10, err));
    CHECK(err.find("inverted") != std::string::npos);

    // 3. 2560-dim GGUF rejection
    TempFileGuard g_2560{tmp_dir / ("archi_q4_cvec_2560_" + tag + ".gguf")};
    {
        std::vector<GgufTensorSpec> ts;
        ts.push_back({"direction.5", {2560u}, 0u, std::vector<float>(2560u, 0.1f)});
        CHECK(write_synthetic_cvec_gguf(g_2560.path, ts));
    }
    err.clear();
    CHECK(!archi_own::generate_helpers_b70::validate_control_vector_inputs_q4({{g_2560.path.string(), 1.0f}}, kL, kN, 4, 36, err));
    CHECK(err.find("1D [2048]") != std::string::npos && err.find("2560") != std::string::npos);

    // 4. 2D [2, 1024] tensor rejection (same 2048 element count but not 1D)
    TempFileGuard g_2d{tmp_dir / ("archi_q4_cvec_2d_" + tag + ".gguf")};
    {
        std::vector<GgufTensorSpec> ts;
        ts.push_back({"direction.5", {2u, 1024u}, 0u, std::vector<float>(2048u, 0.1f)});
        CHECK(write_synthetic_cvec_gguf(g_2d.path, ts));
    }
    err.clear();
    CHECK(!archi_own::generate_helpers_b70::validate_control_vector_inputs_q4({{g_2d.path.string(), 1.0f}}, kL, kN, 4, 36, err));
    CHECK(err.find("2D [2, 1024]") != std::string::npos);

    // 5. Non-numeric suffix direction.abc rejection
    TempFileGuard g_badname{tmp_dir / ("archi_q4_cvec_badname_" + tag + ".gguf")};
    {
        std::vector<GgufTensorSpec> ts;
        ts.push_back({"direction.abc", {(uint64_t) kN}, 0u, std::vector<float>((size_t) kN, 0.1f)});
        CHECK(write_synthetic_cvec_gguf(g_badname.path, ts));
    }
    err.clear();
    CHECK(!archi_own::generate_helpers_b70::validate_control_vector_inputs_q4({{g_badname.path.string(), 1.0f}}, kL, kN, 4, 36, err));
    CHECK(err.find("non-numeric") != std::string::npos);

    // 6. Wave 10: Rank-2 GGUF v2 (L8..33, direction.{L} + direction2.{L} + 7 KVs) real GgufFile load & guards
    TempFileGuard g_r2{tmp_dir / ("archi_q4_cvec_r2_" + tag + ".gguf")};
    {
        std::vector<GgufTensorSpec> ts;
        for (int l = 8; l <= 33; ++l) {
            std::vector<float> v1((size_t) kN), v2((size_t) kN);
            double n1 = 0.0;
            for (int i = 0; i < kN; ++i) {
                v1[(size_t) i] = std::sin(0.011f * (float) (l * 17 + i));
                n1 += (double) v1[(size_t) i] * (double) v1[(size_t) i];
            }
            n1 = std::sqrt(n1);
            for (int i = 0; i < kN; ++i) v1[(size_t) i] = (float) (v1[(size_t) i] / n1);
            for (int i = 0; i < kN; ++i) {
                // Intentionally skewed by 0.35 * v1 so loader must re-orthogonalize in float64
                v2[(size_t) i] = std::cos(0.019f * (float) (l * 23 + i)) + 0.35f * v1[(size_t) i];
            }
            ts.push_back({"direction." + std::to_string(l), {(uint64_t) kN}, 0u, std::move(v1)});
            ts.push_back({"direction2." + std::to_string(l), {(uint64_t) kN}, 0u, std::move(v2)});
        }
        const std::vector<GgufKvSpec> kvs = {
            {"controlvector.rank", 4u, 2u, 0.0f, ""},
            {"controlvector.layer_start", 4u, 8u, 0.0f, ""},
            {"controlvector.layer_end", 4u, 33u, 0.0f, ""},
            {"controlvector.recommended_scale", 6u, 0u, 1.75f, ""},
            {"controlvector.recommended_scale2", 6u, 0u, 1.50f, ""},
            {"controlvector.scale2_ratio", 6u, 0u, 1.50f / 1.75f, ""},
            {"controlvector.basis_type", 8u, 0u, 0.0f, "dual_mode_svd"},
        };
        CHECK(write_synthetic_cvec_gguf(g_r2.path, ts, "controlvector", "qwen4", kvs));
    }
    {
        const std::vector<archi_own::kv_grow_b70::ControlVecSpec> r2_specs{{g_r2.path.string(), 1.75f}};
        CHECK(archi_own::generate_helpers_b70::validate_control_vector_inputs_q4(r2_specs, kL, kN, -1, -1, err));
        auto ops = make_test_file_ops();
        archi_own::kv_grow_b70::ControlVecHostResult res;
        CHECK(archi_own::kv_grow_b70::load_control_vectors_host(r2_specs, kL, kN, 0, -1, -1, -1, ops, res, err));
        CHECK(res.rank == 2 && res.first == 8 && res.last == 33 && res.steered == 26 && res.steered_rank2 == 26);
        CHECK(res.meta_rank == 2 && res.meta_layer_start == 8 && res.meta_layer_end == 33);
        CHECK(res.basis_type == "dual_mode_svd");
        CHECK(std::fabs(res.scales[8] - 1.75f) < 1e-5f && std::fabs(res.scales2[8] - 1.50f) < 1e-5f);
        // Non-target layers L0..7, L34..39 must be inactive
        for (int l = 0; l <= 7; ++l) CHECK(res.active[(size_t) l] == 0 && res.active2[(size_t) l] == 0);
        for (int l = 34; l <= 39; ++l) CHECK(res.active[(size_t) l] == 0 && res.active2[(size_t) l] == 0);
        // Verify float64 orthogonality across L8..33
        for (int l = 8; l <= 33; ++l) {
            double dot12 = 0.0, n2 = 0.0;
            for (int i = 0; i < kN; ++i) {
                dot12 += (double) res.dir[(size_t) (l * kN + i)] * (double) res.dir2[(size_t) (l * kN + i)];
                n2 += (double) res.dir2[(size_t) (l * kN + i)] * (double) res.dir2[(size_t) (l * kN + i)];
            }
            CHECK(std::fabs(dot12) < 1e-6);
            CHECK(std::fabs(std::sqrt(n2) - 1.0) < 1e-6);
        }
        // mode=add without --cvec-scale2 falls back to Rank-1
        CHECK(archi_own::kv_grow_b70::load_control_vectors_host(r2_specs, kL, kN, 1, -1, -1, -1, ops, res, err, false, 0.0f));
        CHECK(res.rank == 1 && res.dir2.empty());
    }

    // 7. direction2 bad shape / non-numeric suffix rejection & --cvec-tap-out exclusion
    TempFileGuard g_bad_d2{tmp_dir / ("archi_q4_cvec_badd2_" + tag + ".gguf")};
    {
        std::vector<GgufTensorSpec> ts;
        ts.push_back({"direction.8", {(uint64_t) kN}, 0u, std::vector<float>((size_t) kN, 0.1f)});
        ts.push_back({"direction2.xyz", {(uint64_t) kN}, 0u, std::vector<float>((size_t) kN, 0.1f)});
        CHECK(write_synthetic_cvec_gguf(g_bad_d2.path, ts));
    }
    err.clear();
    CHECK(!archi_own::generate_helpers_b70::validate_control_vector_inputs_q4({{g_bad_d2.path.string(), 1.0f}}, kL, kN, 8, 33, err));
    CHECK(err.find("non-numeric") != std::string::npos);
    {
        // Stage 5B: On-Policy Pass-2 steered tap allows --cvec-tap-in/out + --control-vector / --cvec-scale2.
        archi_own::cli::Options o;
        o.cvec_tap_in = "in.acvi";
        o.cvec_tap_out = "out.acvt";
        o.cvec_files = {{g_r2.path.string(), 1.75f}};
        bool ht = false;
        std::string tap_err;
        {
            archi_own::cvec_tap_q4::ScopedTapModeGuard restore(false);
            CHECK(archi_own::cvec_tap_q4::apply_tap_mode_options(o, ht, tap_err));
        }
        o.cvec_files.clear();
        o.cvec_scale2_set = true;
        o.cvec_scale2 = 1.50f;
        {
            archi_own::cvec_tap_q4::ScopedTapModeGuard restore(false);
            CHECK(archi_own::cvec_tap_q4::apply_tap_mode_options(o, ht, tap_err));
        }
    }
}

void test_gpu_batch_row_isolation() {
    if (archi::core::Runtime::count() <= 0) {
        std::printf("INFO: no GPU available, skipping Q4 cvec GPU batch isolation section\n");
        return;
    }
    constexpr int64_t kL = 40;
    constexpr int64_t kN = 2048;
    constexpr int64_t kHC = 4;
    constexpr int64_t kT = 4;
    constexpr int64_t kLayer = 7;

    std::vector<float> dir((size_t) (kL * kN), 0.0f);
    std::vector<float> sv((size_t) kL, 0.0f);
    double norm2 = 0.0;
    for (int i = 0; i < kN; ++i) {
        const float x = std::sin(0.017f * (float) (i + 1)) + 0.3f * std::cos(0.031f * (float) i);
        dir[(size_t) (kLayer * kN + i)] = x;
        norm2 += (double) x * (double) x;
    }
    const double norm = std::sqrt(norm2);
    for (int i = 0; i < kN; ++i) dir[(size_t) (kLayer * kN + i)] = static_cast<float>(dir[(size_t) (kLayer * kN + i)] / norm);
    sv[(size_t) kLayer] = 0.85f;

    std::vector<float> hR0((size_t) (kT * kHC * kN));
    std::vector<float> hBo((size_t) (kT * kN));
    std::vector<float> hInj((size_t) (kT * kHC));
    for (size_t i = 0; i < hR0.size(); ++i) hR0[i] = std::sin(0.007f * (float) (i + 3)) * 1.5f;
    for (size_t i = 0; i < hBo.size(); ++i) hBo[i] = std::cos(0.013f * (float) (i + 5)) * 0.4f;
    for (size_t i = 0; i < hInj.size(); ++i) hInj[i] = 0.25f * (float) ((int) (i % 5) - 2);

    float *dR = nullptr, *dBo = nullptr, *dInj = nullptr;
    float *hRowScales = nullptr, *mRowScales = nullptr;
    void *hp = nullptr, *mp = nullptr;
    CHECK(archi::gpu::alloc_device(&dR, hR0.size() * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&dBo, hBo.size() * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&dInj, hInj.size() * sizeof(float)));
    CHECK(archi::gpu::alloc_host(&hp, (size_t) kT * sizeof(float)));
    CHECK(archi::gpu::device_pointer(&mp, hp));
    hRowScales = static_cast<float*>(hp);
    mRowScales = static_cast<float*>(mp);
    CHECK(archi::gpu::copy(dBo, hBo.data(), hBo.size() * sizeof(float)));
    CHECK(archi::gpu::copy(dInj, hInj.data(), hInj.size() * sizeof(float)));

    auto run_case = [&](int mode, bool write, const float scales[kT]) {
        std::string err;
        std::vector<float> s_use = sv;
        if (mode == 1) s_use[(size_t) kLayer] = 1.0f;
        CHECK(archi::kernels::cvec_upload(dir, s_use, mode, 1, 39, kN, kHC, err));
        // Set global scale to a DIFFERENT decoy value (9.5f) to prove batch rows ignore global scale completely!
        archi::kernels::cvec_set_scale(9.5f);
        for (int t = 0; t < kT; ++t) hRowScales[t] = scales[t];
        CHECK(archi::gpu::copy(dR, hR0.data(), hR0.size() * sizeof(float)));

        archi::kernels::cvec_apply_rows(dR, kLayer, kT, kHC * kN, write ? dBo : nullptr, write ? kN : 0,
                                        write ? dInj : nullptr, write ? kHC : 0, write, mRowScales, nullptr);
        std::vector<float> got(hR0.size(), 0.0f);
        CHECK(archi::gpu::copy(got.data(), dR, got.size() * sizeof(float)));

        double worst_rel = 0.0;
        for (int t = 0; t < kT; ++t) {
            const double rs = scales[t];
            for (int c = 0; c < kHC; ++c) {
                const double w = write ? 2.0 / (1.0 + std::exp(-static_cast<double>(hInj[(size_t) (t * kHC + c)]) / (double) kHC)) : 0.0;
                std::vector<double> ref((size_t) kN);
                double dot = 0.0;
                for (int i = 0; i < kN; ++i) {
                    const size_t idx = (size_t) (t * kHC * kN + c * kN + i);
                    double x = (double) hR0[idx];
                    if (write) x += (double) hBo[(size_t) (t * kN + i)] * w;
                    ref[(size_t) i] = x;
                    if (mode == 0 && rs != 0.0) dot += x * (double) dir[(size_t) (kLayer * kN + i)];
                }
                for (int i = 0; i < kN; ++i) {
                    const size_t idx = (size_t) (t * kHC * kN + c * kN + i);
                    if (!write && scales[t] == 0.0f) {
                        // scale == 0 & write == false: exact 0-ULP bit identity
                        CHECK(std::memcmp(&got[idx], &hR0[idx], sizeof(float)) == 0);
                        continue;
                    }
                    double exp_v = ref[(size_t) i];
                    if (rs != 0.0) {
                        const double dv = (double) dir[(size_t) (kLayer * kN + i)];
                        if (mode == 0) exp_v -= (dot * (double) s_use[(size_t) kLayer] * rs) * dv;
                        else exp_v += rs * dv;
                    }
                    const double diff = std::fabs((double) got[idx] - exp_v);
                    const double rel = diff / std::max(std::fabs(exp_v), 1.0);
                    if (rel > worst_rel) worst_rel = rel;
                }
            }
        }
        if (worst_rel > 1e-5) {
            std::fprintf(stderr, "cvec_apply_rows mode=%d write=%d worst_rel=%.3e\n", mode, (int) write, worst_rel);
        }
        CHECK(worst_rel <= 1e-5);
    };

    const float proj_scales[kT] = {0.0f, 1.0f, 0.5f, 0.0f};
    const float add_scales[kT] = {0.0f, 1.0f, -0.5f, 2.0f};
    run_case(0, false, proj_scales);
    run_case(0, true, proj_scales);
    run_case(1, false, add_scales);
    run_case(1, true, add_scales);

    archi::gpu::free(hp);
    archi::gpu::free(dInj);
    archi::gpu::free(dBo);
    archi::gpu::free(dR);
}

void test_gpu_q4_rank2_and_graph() {
    if (archi::core::Runtime::count() <= 0) {
        std::printf("INFO: no GPU available, skipping Q4 cvec Rank-2 GPU section\n");
        return;
    }
    namespace rc = archi_own::rt_ctl;
    constexpr int64_t kL = 40;
    constexpr int64_t kN = 2048;
    constexpr int64_t kHC = 4;
    constexpr int64_t kT = 4;
    constexpr int kFirst = 8;
    constexpr int kLast = 33;
    constexpr int kLayer = 18;

    std::vector<float> u1((size_t) (kL * kN), 0.0f);
    std::vector<float> u2((size_t) (kL * kN), 0.0f);
    std::vector<float> s1((size_t) kL, 0.0f);
    std::vector<float> s2((size_t) kL, 0.0f);
    for (int l = kFirst; l <= kLast; ++l) {
        std::vector<double> a((size_t) kN), b((size_t) kN);
        double na = 0.0;
        for (int i = 0; i < kN; ++i) {
            a[(size_t) i] = std::sin(0.013 * (double) (l * 31 + i + 1));
            na += a[(size_t) i] * a[(size_t) i];
        }
        na = std::sqrt(na);
        for (int i = 0; i < kN; ++i) a[(size_t) i] /= na;
        double dot = 0.0;
        for (int i = 0; i < kN; ++i) {
            b[(size_t) i] = std::cos(0.021 * (double) (l * 47 + i + 3));
            dot += a[(size_t) i] * b[(size_t) i];
        }
        double nb = 0.0;
        for (int i = 0; i < kN; ++i) {
            b[(size_t) i] -= dot * a[(size_t) i];
            nb += b[(size_t) i] * b[(size_t) i];
        }
        nb = std::sqrt(nb);
        for (int i = 0; i < kN; ++i) {
            u1[(size_t) (l * kN + i)] = (float) a[(size_t) i];
            u2[(size_t) (l * kN + i)] = (float) (b[(size_t) i] / nb);
        }
        s1[(size_t) l] = 1.75f;
        s2[(size_t) l] = 1.50f;
    }

    const size_t nR = (size_t) (kT * kHC * kN);
    std::vector<float> hR0(nR);
    for (size_t i = 0; i < nR; ++i) hR0[i] = std::sin(0.005f * (float) (i + 7)) * 1.25f;

    float* dR = nullptr;
    void *hp_rt = nullptr, *mp_rt = nullptr, *hp_rs = nullptr, *mp_rs = nullptr;
    CHECK(archi::gpu::alloc_device(&dR, nR * sizeof(float)));
    CHECK(archi::gpu::alloc_host(&hp_rt, sizeof(rc::RuntimeControlState)));
    CHECK(archi::gpu::device_pointer(&mp_rt, hp_rt));
    CHECK(archi::gpu::alloc_host(&hp_rs, (size_t) kT * sizeof(float)));
    CHECK(archi::gpu::device_pointer(&mp_rs, hp_rs));
    auto* h_rt = static_cast<rc::RuntimeControlState*>(hp_rt);
    auto* m_rt = static_cast<rc::RuntimeControlState*>(mp_rt);
    auto* h_rs = static_cast<float*>(hp_rs);
    auto* m_rs = static_cast<float*>(mp_rs);
    *h_rt = rc::RuntimeControlState{};

    archi::gpu::Stream st = archi::gpu::stream_create();
    CHECK(st != nullptr);

    // 1. Rank-1 regression: dir2 == nullptr fast path & 0-ULP when scale == 0
    {
        std::string err;
        CHECK(archi::kernels::cvec_upload(u1, s1, 0, kFirst, kLast, kN, kHC, err));
        CHECK(archi::kernels::cvec().rank == 1 && archi::kernels::cvec().dir2 == nullptr);
        rc::set_cvec_scale(h_rt, 0.0f, false);
        archi::kernels::cvec_bind_scale_ptr(&m_rt->cvec_scale);
        CHECK(archi::gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        archi::kernels::cvec_apply(dR, kLayer, kT, kHC * kN, nullptr, 0, nullptr, 0, false, st);
        CHECK(archi::gpu::stream_sync(st));
        std::vector<float> got(nR);
        CHECK(archi::gpu::copy(got.data(), dR, nR * sizeof(float)));
        CHECK(std::memcmp(got.data(), hR0.data(), nR * sizeof(float)) == 0);
    }

    // 2. Rank-2 upload + Graph Capture 0 re-record + FP64 oracle + orthogonal complement + commutativity
    std::vector<float> out_12(nR);
    {
        std::string err;
        CHECK(archi::kernels::cvec_upload(u1, s1, u2, s2, 0, kFirst, kLast, kN, kHC, err));
        CHECK(archi::kernels::cvec().rank == 2 && archi::kernels::cvec().dir2 != nullptr);
        rc::set_cvec_scales(h_rt, 1.0f, 1.0f, false);
        archi::kernels::cvec_bind_scale_ptr(&m_rt->cvec_scale);
        archi::kernels::cvec_bind_scale2_ptr(&m_rt->cvec_scale2);

        archi::gpu::Graph* gr = nullptr;
        CHECK(archi::gpu::begin_capture(st));
        archi::kernels::cvec_apply(dR, kLayer, kT, kHC * kN, nullptr, 0, nullptr, 0, false, st);
        CHECK(archi::gpu::end_capture(st, &gr) && gr != nullptr);

        // Toggle (0,0) -> (1,1) -> (1,0) -> (0,1) -> (0,0) with ZERO graph rebuilds
        const std::pair<float, float> cases[] = {{0.0f, 0.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}, {0.0f, 0.0f}};
        double worst_rel = 0.0;
        for (const auto& [m1, m2] : cases) {
            CHECK(archi::gpu::copy(dR, hR0.data(), nR * sizeof(float)));
            rc::set_cvec_scales(h_rt, m1, m2, false);
            CHECK(archi::gpu::graph_launch(gr, st));
            CHECK(archi::gpu::stream_sync(st));
            std::vector<float> got(nR);
            CHECK(archi::gpu::copy(got.data(), dR, nR * sizeof(float)));
            if (m1 == 0.0f && m2 == 0.0f) {
                CHECK(std::memcmp(got.data(), hR0.data(), nR * sizeof(float)) == 0);
            } else {
                if (m1 == 1.0f && m2 == 1.0f) out_12 = got;
                for (int64_t t = 0; t < kT; ++t) {
                    for (int64_t c = 0; c < kHC; ++c) {
                        double d1 = 0.0, d2 = 0.0;
                        for (int64_t i = 0; i < kN; ++i) {
                            const size_t idx = (size_t) ((t * kHC + c) * kN + i);
                            d1 += (double) hR0[idx] * u1[(size_t) (kLayer * kN + i)];
                            d2 += (double) hR0[idx] * u2[(size_t) (kLayer * kN + i)];
                        }
                        for (int64_t i = 0; i < kN; ++i) {
                            const size_t idx = (size_t) ((t * kHC + c) * kN + i);
                            const double ref = (double) hR0[idx] - (d1 * 1.75 * m1) * u1[(size_t) (kLayer * kN + i)]
                                                                 - (d2 * 1.50 * m2) * u2[(size_t) (kLayer * kN + i)];
                            worst_rel = std::max(worst_rel, std::fabs((double) got[idx] - ref) / std::max(std::fabs(ref), 1.0));
                        }
                    }
                }
            }
        }
        CHECK(worst_rel <= 1e-5);
        archi::gpu::graph_destroy(gr);

        // Non-target layers L0..7 and L34..39 strict 0-ULP
        rc::set_cvec_scales(h_rt, 1.0f, 1.0f, false);
        for (int l : {0, 1, 7, 34, 35, 39}) {
            CHECK(!archi::kernels::cvec().covers(l));
            CHECK(archi::gpu::copy(dR, hR0.data(), nR * sizeof(float)));
            archi::kernels::cvec_apply(dR, l, kT, kHC * kN, nullptr, 0, nullptr, 0, false, st);
            CHECK(archi::gpu::stream_sync(st));
            std::vector<float> got(nR);
            CHECK(archi::gpu::copy(got.data(), dR, nR * sizeof(float)));
            CHECK(std::memcmp(got.data(), hR0.data(), nR * sizeof(float)) == 0);
        }

        // Orthogonal complement (2046 dims) zero distortion
        std::vector<float> hPerp(nR);
        for (int64_t t = 0; t < kT; ++t) {
            for (int64_t c = 0; c < kHC; ++c) {
                double d1 = 0.0, d2 = 0.0;
                for (int64_t i = 0; i < kN; ++i) {
                    const size_t idx = (size_t) ((t * kHC + c) * kN + i);
                    d1 += (double) hR0[idx] * u1[(size_t) (kLayer * kN + i)];
                    d2 += (double) hR0[idx] * u2[(size_t) (kLayer * kN + i)];
                }
                for (int64_t i = 0; i < kN; ++i) {
                    const size_t idx = (size_t) ((t * kHC + c) * kN + i);
                    hPerp[idx] = (float) ((double) hR0[idx] - d1 * u1[(size_t) (kLayer * kN + i)]
                                                            - d2 * u2[(size_t) (kLayer * kN + i)]);
                }
            }
        }
        CHECK(archi::gpu::copy(dR, hPerp.data(), nR * sizeof(float)));
        archi::kernels::cvec_apply(dR, kLayer, kT, kHC * kN, nullptr, 0, nullptr, 0, false, st);
        CHECK(archi::gpu::stream_sync(st));
        std::vector<float> got_perp(nR);
        CHECK(archi::gpu::copy(got_perp.data(), dR, nR * sizeof(float)));
        double max_perp_err = 0.0;
        for (size_t i = 0; i < nR; ++i) max_perp_err = std::max(max_perp_err, std::fabs((double) got_perp[i] - (double) hPerp[i]));
        CHECK(max_perp_err < 1e-5);

        // Batch4 cvec_apply_rows Rank-2 isolation: {0, 1, 0.5, 0}
        const float rscales[kT] = {0.0f, 1.0f, 0.5f, 0.0f};
        for (int t = 0; t < kT; ++t) h_rs[t] = rscales[t];
        CHECK(archi::gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        archi::kernels::cvec_apply_rows(dR, kLayer, kT, kHC * kN, nullptr, 0, nullptr, 0, false, m_rs, st);
        CHECK(archi::gpu::stream_sync(st));
        std::vector<float> got_rows(nR);
        CHECK(archi::gpu::copy(got_rows.data(), dR, nR * sizeof(float)));
        double worst_row = 0.0;
        for (int64_t t = 0; t < kT; ++t) {
            if (rscales[t] == 0.0f) {
                CHECK(std::memcmp(&got_rows[(size_t) (t * kHC * kN)], &hR0[(size_t) (t * kHC * kN)], (size_t) (kHC * kN) * sizeof(float)) == 0);
                continue;
            }
            for (int64_t c = 0; c < kHC; ++c) {
                double d1 = 0.0, d2 = 0.0;
                for (int64_t i = 0; i < kN; ++i) {
                    const size_t idx = (size_t) ((t * kHC + c) * kN + i);
                    d1 += (double) hR0[idx] * u1[(size_t) (kLayer * kN + i)];
                    d2 += (double) hR0[idx] * u2[(size_t) (kLayer * kN + i)];
                }
                for (int64_t i = 0; i < kN; ++i) {
                    const size_t idx = (size_t) ((t * kHC + c) * kN + i);
                    const double ref = (double) hR0[idx] - (d1 * 1.75 * rscales[t]) * u1[(size_t) (kLayer * kN + i)]
                                                         - (d2 * 1.50 * rscales[t]) * u2[(size_t) (kLayer * kN + i)];
                    worst_row = std::max(worst_row, std::fabs((double) got_rows[idx] - ref) / std::max(std::fabs(ref), 1.0));
                }
            }
        }
        CHECK(worst_row <= 1e-5);
    }

    // 3. Commutativity: swapped (u2, s2, u1, s1) matches out_12
    {
        std::string err;
        CHECK(archi::kernels::cvec_upload(u2, s2, u1, s1, 0, kFirst, kLast, kN, kHC, err));
        rc::set_cvec_scales(h_rt, 1.0f, 1.0f, false);
        archi::kernels::cvec_bind_scale_ptr(&m_rt->cvec_scale);
        archi::kernels::cvec_bind_scale2_ptr(&m_rt->cvec_scale2);
        CHECK(archi::gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        archi::kernels::cvec_apply(dR, kLayer, kT, kHC * kN, nullptr, 0, nullptr, 0, false, st);
        CHECK(archi::gpu::stream_sync(st));
        std::vector<float> out_21(nR);
        CHECK(archi::gpu::copy(out_21.data(), dR, nR * sizeof(float)));
        double max_comm = 0.0;
        for (size_t i = 0; i < nR; ++i) max_comm = std::max(max_comm, std::fabs((double) out_12[i] - (double) out_21[i]));
        CHECK(max_comm < 1e-5);
    }

    archi::kernels::cvec_bind_scale_ptr(nullptr);
    archi::gpu::stream_destroy(st);
    archi::gpu::free(hp_rs);
    archi::gpu::free(hp_rt);
    archi::gpu::free(dR);
}

void test_stage5b_q4_rank5_mgs_cvec_meta_and_branch() {
    namespace kvb = archi_own::kv_grow_b70;
    auto det_val = [](int64_t idx) -> float {
        uint64_t z = static_cast<uint64_t>(idx) + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z = z ^ (z >> 31);
        return static_cast<float>(static_cast<int32_t>(z & 0xffffu) - 32768) / 32768.0f;
    };
    constexpr int64_t kL = 40;
    constexpr int64_t kN = 2048;
    constexpr int64_t kHC = 4;
    constexpr int kFirst = 8;
    constexpr int kLast = 33;
    constexpr int kLayer = 20;

    // 1. Host loader: Rank-5 non-orthogonal inputs + cvec.* metadata + branch_writes
    struct MockFile {
        std::vector<std::string> names;
        std::vector<std::vector<float>> vecs;
    } mf;
    for (int l = kFirst; l <= kLast; ++l) {
        std::vector<float> base(kN);
        for (int64_t d = 0; d < kN; ++d) base[(size_t) d] = det_val(1500000 + l * 4096 + d);
        for (int r = 1; r <= 5; ++r) {
            std::vector<float> v(kN);
            for (int64_t d = 0; d < kN; ++d) {
                // Intentionally mix in earlier direction to verify FP64 2-pass MGS orthonormalization.
                v[(size_t) d] = det_val(1600000 + r * 200000 + l * 4096 + d) + 0.35f * base[(size_t) d];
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
        if (std::strcmp(key, "cvec.basis_type") == 0) { *out = "svd_mgs_v4"; return true; }
        return false;
    };
    fops.get_meta_num = [](void*, const char* key, double* out, void*) -> bool {
        if (std::strcmp(key, "cvec.rank") == 0) { *out = 5.0; return true; }
        if (std::strcmp(key, "cvec.layer_start") == 0) { *out = 8.0; return true; }
        if (std::strcmp(key, "cvec.layer_end") == 0) { *out = 33.0; return true; }
        if (std::strcmp(key, "cvec.recommended_scale") == 0) { *out = 1.6; return true; }
        if (std::strcmp(key, "cvec.scale2_ratio") == 0) { *out = 0.80; return true; }
        if (std::strcmp(key, "cvec.scale3_ratio") == 0) { *out = 0.65; return true; }
        if (std::strcmp(key, "cvec.scale4_ratio") == 0) { *out = 0.50; return true; }
        if (std::strcmp(key, "cvec.scale5_ratio") == 0) { *out = 0.35; return true; }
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
    std::vector<kvb::ControlVecSpec> specs{{"mock_v4_r5.gguf", 1.0f}};
    CHECK(kvb::load_control_vectors_host(specs, kL, kN, 0, -1, -1, -1, fops, res, err));
    CHECK(res.rank == 5);
    CHECK(res.meta_rank == 5);
    CHECK(res.first == 8 && res.last == 33);
    CHECK(std::fabs(res.recommended_scale - 1.6f) < 1e-5f);
    CHECK(res.apply_target == 1 && res.apply_target_str == "branch_writes");
    CHECK(res.extra_dirs[0].size() == (size_t) (kL * kN));
    CHECK(res.extra_dirs[1].size() == (size_t) (kL * kN));
    CHECK(res.extra_dirs[2].size() == (size_t) (kL * kN));
    CHECK(res.extra_dirs[3].empty());

    // Verify pairwise orthonormality across all 5 bases on kLayer (< 1e-6)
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
            const double target = (a == b) ? 1.0 : 0.0;
            CHECK(std::fabs(dp - target) < 1e-5);
        }
    }

    // 2. GPU Rank-5 4-stream apply + 1-stream branch_writes apply parity + scale=0 0-ULP
    CHECK(archi::kernels::cvec_upload(res.dir, res.scales, res.dir2, res.scales2,
                                      res.extra_dirs, res.extra_scales, res.apply_target,
                                      0, res.first, res.last, kN, kHC, err));
    CHECK(archi::kernels::cvec().rank == 5);
    CHECK(archi::kernels::cvec().apply_target == 1);
    CHECK(archi::kernels::cvec().dir_extra[0] != nullptr && archi::kernels::cvec().dir_extra[2] != nullptr &&
          archi::kernels::cvec().dir_extra[3] == nullptr);

    void* st = archi::gpu::stream_create();
    CHECK(st != nullptr);
    constexpr int64_t kT = 2;
    const size_t nR = (size_t) (kT * kHC * kN);
    const size_t nX = (size_t) (kT * kN);
    std::vector<float> hR0(nR), hX0(nX);
    for (size_t i = 0; i < nR; ++i) hR0[i] = det_val(2100000 + (int64_t) i);
    for (size_t i = 0; i < nX; ++i) hX0[i] = det_val(2200000 + (int64_t) i);
    float *dR = nullptr, *dX = nullptr;
    CHECK(archi::gpu::alloc_device(&dR, nR * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&dX, nX * sizeof(float)));

    const float sc_vals[5] = {
        res.scales[(size_t) kLayer],
        res.scales2[(size_t) kLayer],
        res.extra_scales[0][(size_t) kLayer],
        res.extra_scales[1][(size_t) kLayer],
        res.extra_scales[2][(size_t) kLayer],
    };

    // 2a. ON parity for 4-stream Rank-5 apply
    archi::kernels::cvec_set_scale(1.0f);
    CHECK(archi::gpu::copy(dR, hR0.data(), nR * sizeof(float)));
    archi::kernels::cvec_apply(dR, kLayer, kT, kHC * kN, nullptr, 0, nullptr, 0, false, st);
    CHECK(archi::gpu::stream_sync(st));
    std::vector<float> gotR(nR);
    CHECK(archi::gpu::copy(gotR.data(), dR, nR * sizeof(float)));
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

    // 2b. ON parity for 1-stream branch_writes apply (Rank-5)
    CHECK(archi::gpu::copy(dX, hX0.data(), nX * sizeof(float)));
    archi::kernels::cvec_apply_branch(dX, kLayer, kT, kN, nullptr, st);
    CHECK(archi::gpu::stream_sync(st));
    std::vector<float> gotX(nX);
    CHECK(archi::gpu::copy(gotX.data(), dX, nX * sizeof(float)));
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

    // 2c. OFF (scale=0) strict 0-ULP identity on both 4-stream and 1-stream
    archi::kernels::cvec_set_scale(0.0f);
    CHECK(archi::gpu::copy(dR, hR0.data(), nR * sizeof(float)));
    CHECK(archi::gpu::copy(dX, hX0.data(), nX * sizeof(float)));
    archi::kernels::cvec_apply(dR, kLayer, kT, kHC * kN, nullptr, 0, nullptr, 0, false, st);
    archi::kernels::cvec_apply_branch(dX, kLayer, kT, kN, nullptr, st);
    CHECK(archi::gpu::stream_sync(st));
    CHECK(archi::gpu::copy(gotR.data(), dR, nR * sizeof(float)));
    CHECK(archi::gpu::copy(gotX.data(), dX, nX * sizeof(float)));
    CHECK(std::memcmp(gotR.data(), hR0.data(), nR * sizeof(float)) == 0);
    CHECK(std::memcmp(gotX.data(), hX0.data(), nX * sizeof(float)) == 0);

    // 2d. Rank-1 re-upload clears all extra device pointers (0 extra VRAM)
    CHECK(archi::kernels::cvec_upload(res.dir, res.scales, 0, res.first, res.last, kN, kHC, err));
    CHECK(archi::kernels::cvec().rank == 1);
    CHECK(archi::kernels::cvec().apply_target == 0);
    for (int ax = 0; ax < 4; ++ax) CHECK(archi::kernels::cvec().dir_extra[(size_t) ax] == nullptr);

    archi::gpu::stream_destroy(st);
    archi::gpu::free(dR);
    archi::gpu::free(dX);
}

}  // namespace

struct HotfixQ4PrefillGpuOps {
    using gpu_Stream = void*;
    static constexpr int64_t HC = 4;
    static constexpr int64_t N = 2048;
    static constexpr int64_t D = 4 * 2048;
    static constexpr float EPS = 1e-6f;
    static inline int n_branch = 0;
    static inline int n_fused_cvec = 0;
    static inline int n_fused_norm = 0;
    static inline int n_gr_write = 0;
    static inline int n_cvec_apply = 0;
    static void reset() { n_branch = n_fused_cvec = n_fused_norm = n_gr_write = n_cvec_apply = 0; }
    static void k_cvec_apply_branch(float* bo, int64_t l, int64_t T, int64_t ld, void* cs) {
        ++n_branch;
        archi::kernels::cvec_apply_branch(bo, l, T, ld, nullptr, cs);
    }
    static void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t hc, int64_t l,
                                      const float* wnn, float eps, float* xn, uint16_t* xn16, int64_t T, void* cs, uint16_t* xn16_lo) {
        ++n_fused_cvec;
        const auto tb = archi::kernels::cvec_tables();
        own::kernels::prefill_elem::gr_write_cvec_norm_rs_b70(
            archi::core::Runtime::get().stream(cs), R, bo, inj, hc, l,
            tb.dir, tb.s, tb.on, archi::kernels::cvec().mode,
            wnn, eps, xn, xn16, T, xn16_lo,
            tb.req_scale, tb.dir2, tb.s2, tb.req_scale2);
    }
    static void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t hc,
                                 const float* wnn, float eps, float* xn, uint16_t* xn16, int64_t T, void* cs, uint16_t* xn16_lo) {
        ++n_fused_norm;
        own::kernels::prefill_elem::gr_write_norm_rs_b70(
            archi::core::Runtime::get().stream(cs), R, bo, inj, hc, wnn, eps, xn, xn16, T, xn16_lo);
    }
    static void gr_write(float* R, const float* bo, const float* inj, int64_t hc, int64_t T, void* cs) {
        ++n_gr_write;
        own::kernels::prefill_elem::gr_write_b70(archi::core::Runtime::get().stream(cs), R, bo, inj, hc, T);
    }
    static void k_cvec_apply(float* R, int64_t l, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld,
                             const float* inj, int64_t inj_ld, bool write, void* cs) {
        ++n_cvec_apply;
        archi::kernels::cvec_apply(R, l, T, r_ld, bo, bo_ld, inj, inj_ld, write, cs);
    }
};

void test_stage5b_hotfix_q4_driver_wiring_gpu() {
    namespace pfd = archi_own::prefill_driver_b70;
    namespace vwd = archi_own::verify_window_driver_b70;
    namespace tap = archi_own::cvec_tap_q4;
    namespace gpu = archi::gpu;
    namespace ks = archi::kernels;

    auto det_val = [](int64_t idx) -> float {
        uint64_t z = static_cast<uint64_t>(idx) + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z = z ^ (z >> 31);
        return static_cast<float>(static_cast<int32_t>(z & 0xffffu) - 32768) / 32768.0f;
    };

    constexpr int64_t kL = 40;
    constexpr int64_t kN = 2048;
    constexpr int64_t kHC = 4;
    constexpr int64_t kD = kHC * kN;
    constexpr int64_t kT = 4;
    constexpr int kFirst = 8, kLast = 33, kLayer = 20;   // inside F-loop Core [12..28)

    // 5 orthonormal directions at kLayer
    std::array<std::vector<float>, 5> dirs;
    for (int a = 0; a < 5; ++a) {
        dirs[(size_t) a].assign((size_t) (kL * kN), 0.0f);
        std::vector<double> v((size_t) kN, 0.0);
        for (int64_t d = 0; d < kN; ++d) v[(size_t) d] = (double) det_val(4100000 + a * 8192 + d);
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
    s1[(size_t) kLayer] = 0.30f;
    s2[(size_t) kLayer] = 0.25f;
    ex_d[0] = dirs[2]; ex_s[0][(size_t) kLayer] = 0.70f;
    ex_d[1] = dirs[3]; ex_s[1][(size_t) kLayer] = 0.65f;
    ex_d[2] = dirs[4]; ex_s[2][(size_t) kLayer] = 0.60f;

    void* st = gpu::stream_create();
    CHECK(st != nullptr);
    const size_t nR = (size_t) (kT * kD);
    const size_t nBo = (size_t) (kT * kN);
    const size_t nInj = (size_t) (kT * kHC);
    std::vector<float> hR0(nR), hBo0(nBo), hInj(nInj), hWnn((size_t) kD, 1.0f);
    for (size_t i = 0; i < nR; ++i) hR0[i] = det_val(4200000 + (int64_t) i);
    for (size_t i = 0; i < nBo; ++i) hBo0[i] = det_val(4300000 + (int64_t) i);
    for (size_t i = 0; i < nInj; ++i) hInj[i] = 0.30f + 0.1f * (float) (i % kHC);

    float *dR = nullptr, *dBo = nullptr, *dInj = nullptr, *dWnn = nullptr, *dXn = nullptr, *dRowSc = nullptr;
    uint16_t* dXn16 = nullptr;
    CHECK(gpu::alloc_device(&dR, nR * sizeof(float)));
    CHECK(gpu::alloc_device(&dBo, nBo * sizeof(float)));
    CHECK(gpu::alloc_device(&dInj, nInj * sizeof(float)));
    CHECK(gpu::alloc_device(&dWnn, (size_t) kD * sizeof(float)));
    CHECK(gpu::alloc_device(&dXn, (size_t) (kT * kHC) * sizeof(float)));
    CHECK(gpu::alloc_device(&dXn16, nR * sizeof(uint16_t)));
    CHECK(gpu::alloc_device(&dRowSc, (size_t) kT * sizeof(float)));
    CHECK(gpu::copy(dInj, hInj.data(), nInj * sizeof(float)));
    CHECK(gpu::copy(dWnn, hWnn.data(), (size_t) kD * sizeof(float)));
    std::string err;

    // 1. Pass-2 Steered Tap under tap_mode_active() == true
    {
        CHECK(ks::cvec_upload(dirs[0], s1, dirs[1], s2, 0, kFirst, kLast, kN, kHC, err));
        ks::cvec_set_enabled(true);
        ks::cvec_set_scale(1.0f);
        ks::cvec_set_scale2(1.0f);
        tap::ScopedTapModeGuard guard(true);
        CHECK(tap::tap_mode_active());

        CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        CHECK(gpu::copy(dBo, hBo0.data(), nBo * sizeof(float)));
        HotfixQ4PrefillGpuOps::reset();
        bool normed1 = false;
        const auto cp1 = pfd::plan_prefill_cvec(1, kLayer + 1, kL, false, false, 0, 2, true);
        pfd::dispatch_prefill_hc_write_cvec<HotfixQ4PrefillGpuOps>(
            cp1, kLayer, kT, false, dR, dBo, dInj, dWnn, dXn, dXn16, nullptr, st, normed1, [](bool) {});
        CHECK(gpu::stream_sync(st));
        std::vector<float> r_p1(nR);
        CHECK(gpu::copy(r_p1.data(), dR, nR * sizeof(float)));

        CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        CHECK(gpu::copy(dBo, hBo0.data(), nBo * sizeof(float)));
        HotfixQ4PrefillGpuOps::reset();
        bool normed2 = false;
        const auto cp2 = pfd::plan_prefill_cvec(1, kLayer + 1, kL, false, ks::cvec().covers(kLayer), ks::cvec().apply_target, ks::cvec().rank, true);
        pfd::dispatch_prefill_hc_write_cvec<HotfixQ4PrefillGpuOps>(
            cp2, kLayer, kT, false, dR, dBo, dInj, dWnn, dXn, dXn16, nullptr, st, normed2, [](bool) {});
        CHECK(gpu::stream_sync(st));
        std::vector<float> r_p2(nR);
        CHECK(gpu::copy(r_p2.data(), dR, nR * sizeof(float)));
        CHECK(HotfixQ4PrefillGpuOps::n_fused_cvec == 1);
        double md = 0.0;
        for (size_t i = 0; i < nR; ++i) md = std::max(md, std::fabs((double) r_p2[i] - (double) r_p1[i]));
        CHECK(md > 1e-2);
    }

    // 2. Rank-5 block_end Prefill (ARCHI_CVEC_FUSE=1) == Decode (unfused cvec_apply)
    {
        CHECK(ks::cvec_upload(dirs[0], s1, dirs[1], s2, ex_d, ex_s, /*apply_target=*/0, 0, kFirst, kLast, kN, kHC, err));
        CHECK(ks::cvec().rank == 5 && ks::cvec().apply_target == 0);
        ks::cvec_set_enabled(true);
        ks::cvec_set_scale(1.0f);
        ks::cvec_set_scale2(1.0f);

        CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        CHECK(gpu::copy(dBo, hBo0.data(), nBo * sizeof(float)));
        HotfixQ4PrefillGpuOps::reset();
        bool normed = false;
        const auto cp = pfd::plan_prefill_cvec(1, kLayer + 1, kL, false, ks::cvec().covers(kLayer), ks::cvec().apply_target, ks::cvec().rank, true);
        CHECK(cp.steered_block_end && !cp.fuse_next_norm);
        pfd::dispatch_prefill_hc_write_cvec<HotfixQ4PrefillGpuOps>(
            cp, kLayer, kT, false, dR, dBo, dInj, cp.fuse_next_norm ? dWnn : nullptr, dXn, dXn16, nullptr, st, normed, [](bool) {});
        CHECK(gpu::stream_sync(st));
        CHECK(HotfixQ4PrefillGpuOps::n_fused_cvec == 0 && HotfixQ4PrefillGpuOps::n_gr_write == 1 && HotfixQ4PrefillGpuOps::n_cvec_apply == 1);
        std::vector<float> r_pf(nR);
        CHECK(gpu::copy(r_pf.data(), dR, nR * sizeof(float)));

        CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
        own::kernels::prefill_elem::gr_write_b70(archi::core::Runtime::get().stream(st), dR, dBo, dInj, kHC, kT);
        ks::cvec_apply(dR, kLayer, kT, kD, nullptr, 0, nullptr, 0, false, st);
        CHECK(gpu::stream_sync(st));
        std::vector<float> r_dec(nR);
        CHECK(gpu::copy(r_dec.data(), dR, nR * sizeof(float)));
        CHECK(std::memcmp(r_pf.data(), r_dec.data(), nR * sizeof(float)) == 0);
    }

    // 3. apply_target=1 (branch_writes) + Q4 Wave 3c row_scales 0-ULP isolation + F-loop NO-GO 8
    {
        CHECK(ks::cvec_upload(dirs[0], s1, dirs[1], s2, ex_d, ex_s, /*apply_target=*/1, 0, kFirst, kLast, kN, kHC, err));
        CHECK(ks::cvec().rank == 5 && ks::cvec().apply_target == 1);
        ks::cvec_set_enabled(true);
        ks::cvec_set_scale(1.0f);
        ks::cvec_set_scale2(1.0f);

        // 3a. Prefill branch_writes on both halves
        for (int half = 0; half < 2; ++half) {
            CHECK(gpu::copy(dR, hR0.data(), nR * sizeof(float)));
            CHECK(gpu::copy(dBo, hBo0.data(), nBo * sizeof(float)));
            HotfixQ4PrefillGpuOps::reset();
            bool normed = false;
            const auto cp = pfd::plan_prefill_cvec(half, half == 0 ? kLayer : kLayer + 1, kL, false,
                                                   ks::cvec().covers(kLayer), ks::cvec().apply_target, ks::cvec().rank, true);
            CHECK(cp.apply_branch && !cp.steered_block_end && cp.fuse_next_norm);
            pfd::dispatch_prefill_hc_write_cvec<HotfixQ4PrefillGpuOps>(
                cp, kLayer, kT, false, dR, dBo, dInj, dWnn, dXn, dXn16, nullptr, st, normed, [](bool) {});
            CHECK(gpu::stream_sync(st));
            CHECK(HotfixQ4PrefillGpuOps::n_branch == 1 && HotfixQ4PrefillGpuOps::n_fused_norm == 1);
            CHECK(HotfixQ4PrefillGpuOps::n_fused_cvec == 0 && HotfixQ4PrefillGpuOps::n_cvec_apply == 0);
        }

        // 3b. Verify Window Q4 branch_writes with per-row batch isolation: row_scales = {1.0f, 0.0f, 0.5f, 0.0f}
        const float hRowSc[4] = {1.0f, 0.0f, 0.5f, 0.0f};
        CHECK(gpu::copy(dRowSc, hRowSc, sizeof(hRowSc)));
        CHECK(gpu::copy(dBo, hBo0.data(), nBo * sizeof(float)));
        const bool fired0 = vwd::cvec_q4_apply_branch_if_needed(
            ks::cvec().covers(kLayer), ks::cvec().apply_target, /*loop_on=*/true, /*loop_pass=*/0,
            kLayer, 12, 28, /*batch_rec=*/true, dRowSc, /*tb=*/0, dBo, (int) kT, kN, st,
            [](float* x, int64_t l, int t, int64_t ld, const float* rsc, void* s) {
                ks::cvec_apply_branch(x, l, t, ld, rsc, s);
            });
        CHECK(fired0);
        CHECK(gpu::stream_sync(st));
        std::vector<float> gotBo(nBo);
        CHECK(gpu::copy(gotBo.data(), dBo, nBo * sizeof(float)));

        const float* bases[5] = {
            dirs[0].data() + (size_t) (kLayer * kN),
            dirs[1].data() + (size_t) (kLayer * kN),
            dirs[2].data() + (size_t) (kLayer * kN),
            dirs[3].data() + (size_t) (kLayer * kN),
            dirs[4].data() + (size_t) (kLayer * kN),
        };
        const float sc_vals[5] = {s1[(size_t) kLayer], s2[(size_t) kLayer], ex_s[0][(size_t) kLayer], ex_s[1][(size_t) kLayer], ex_s[2][(size_t) kLayer]};

        // Zero rows (1 and 3) MUST match CVec OFF strictly 0-ULP!
        CHECK(std::memcmp(gotBo.data() + 1 * kN, hBo0.data() + 1 * kN, (size_t) kN * sizeof(float)) == 0);
        CHECK(std::memcmp(gotBo.data() + 3 * kN, hBo0.data() + 3 * kN, (size_t) kN * sizeof(float)) == 0);

        // Active rows (0 with 1.0f, 2 with 0.5f) MUST match FP64 Rank-5 projection oracle
        for (int row : {0, 2}) {
            const double rsc = (double) hRowSc[row];
            const size_t off = (size_t) row * (size_t) kN;
            double dots[5] = {};
            for (int a = 0; a < 5; ++a) {
                for (int64_t d = 0; d < kN; ++d) dots[a] += (double) hBo0[off + (size_t) d] * (double) bases[a][d];
                dots[a] *= (double) sc_vals[a] * rsc;
            }
            double worst = 0.0, diff0 = 0.0;
            for (int64_t d = 0; d < kN; ++d) {
                double ref = (double) hBo0[off + (size_t) d];
                for (int a = 0; a < 5; ++a) ref -= dots[a] * (double) bases[a][d];
                worst = std::max(worst, std::fabs((double) gotBo[off + (size_t) d] - ref) / std::max(std::fabs(ref), 1.0));
                diff0 = std::max(diff0, std::fabs((double) gotBo[off + (size_t) d] - (double) hBo0[off + (size_t) d]));
            }
            CHECK(worst < 1e-5);
            CHECK(diff0 > 1e-2);
        }

        // 3c. F-loop pass=1 on Core layer 20 -> NO-GO 8 MUST block branch apply (strict 0-ULP)
        CHECK(gpu::copy(dBo, hBo0.data(), nBo * sizeof(float)));
        const bool fired1 = vwd::cvec_q4_apply_branch_if_needed(
            ks::cvec().covers(kLayer), ks::cvec().apply_target, /*loop_on=*/true, /*loop_pass=*/1,
            kLayer, 12, 28, /*batch_rec=*/true, dRowSc, /*tb=*/0, dBo, (int) kT, kN, st,
            [](float* x, int64_t l, int t, int64_t ld, const float* rsc, void* s) {
                ks::cvec_apply_branch(x, l, t, ld, rsc, s);
            });
        CHECK(!fired1);
        CHECK(gpu::stream_sync(st));
        CHECK(gpu::copy(gotBo.data(), dBo, nBo * sizeof(float)));
        CHECK(std::memcmp(gotBo.data(), hBo0.data(), nBo * sizeof(float)) == 0);
    }

    gpu::stream_destroy(st);
    gpu::free(dR);
    gpu::free(dBo);
    gpu::free(dInj);
    gpu::free(dWnn);
    gpu::free(dXn);
    gpu::free(dXn16);
    gpu::free(dRowSc);
}

int main() {
    test_cpu_guards_and_load();
    test_gpu_batch_row_isolation();
    test_gpu_q4_rank2_and_graph();
    test_stage5b_q4_rank5_mgs_cvec_meta_and_branch();
    test_stage5b_hotfix_q4_driver_wiring_gpu();
    std::printf("archi_q4_cvec_test: %d/%d PASS\n", g_cases - g_fail, g_cases);
    return g_fail == 0 ? 0 : 1;
}
