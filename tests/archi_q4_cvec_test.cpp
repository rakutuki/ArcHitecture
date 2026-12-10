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
#include "runtime/generate_helpers_b70.hpp"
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

bool write_synthetic_cvec_gguf(const std::filesystem::path& path, const std::vector<GgufTensorSpec>& tensors,
                               const std::string& arch = "controlvector", const std::string& hint = "qwen4exp") {
    std::vector<uint8_t> buf;
    // GGUF v3 header
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_u32(buf, 3u);
    append_u64(buf, static_cast<uint64_t>(tensors.size()));
    append_u64(buf, 2u);   // general.architecture + controlvector.model_hint
    // KV 1: general.architecture (string type = 8)
    append_str(buf, "general.architecture");
    append_u32(buf, 8u);
    append_str(buf, arch);
    // KV 2: controlvector.model_hint
    append_str(buf, "controlvector.model_hint");
    append_u32(buf, 8u);
    append_str(buf, hint);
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

}  // namespace

int main() {
    test_cpu_guards_and_load();
    test_gpu_batch_row_isolation();
    std::printf("archi_q4_cvec_test: %d/%d PASS\n", g_cases - g_fail, g_cases);
    return g_fail == 0 ? 0 : 1;
}
