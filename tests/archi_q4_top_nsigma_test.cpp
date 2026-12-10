// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// tests/archi_q4_top_nsigma_test.cpp - Top-n-sigma (Language Guard spec section 7) for the Q4 engine.
// CPU sections (oracle helpers, protocol key, CLI flag / env) run everywhere.  The GPU sections (the raw-logit std kernel,
// sample_tokens, coupled_draft_sample_ctx) self-skip when no GPU is present, so the binary exits 0 on a GPU-less host.

#include "archi/core/gpu.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/sampler.hpp"
#include "kernels/sampler_b70.hpp"
#include "runtime/cli_options_b70.hpp"
#include "runtime/serve_protocol_b70.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace sp = archi_own::serve_proto;
namespace ks = archi::kernels;
namespace os = own::sampler_b70;

using OP = os::Params;
static_assert(sizeof(OP) == sizeof(ks::SamplerParams), "Q4 Params / SamplerParams size drift");
static_assert(offsetof(OP, top_nsigma) == offsetof(ks::SamplerParams, top_nsigma), "top_nsigma");
static_assert(offsetof(OP, top_nsigma) > offsetof(OP, ctx_prev_ja_mask), "top_nsigma is appended at the end");

namespace {

int g_cases = 0;
int g_fail = 0;

void check(bool ok, const char* expr, int line) {
    ++g_cases;
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL archi_q4_top_nsigma_test.cpp:%d: %s\n", line, expr);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// ---- CPU: raw std oracle ----
void test_raw_std_cpu() {
    // -inf / +inf / NaN are excluded: the std of {1, 2, 3} (population) = sqrt(2/3)
    const float a[] = {1.0f, -kInf, 2.0f, kNaN, 3.0f, kInf};
    CHECK(std::fabs(os::compute_raw_logit_std_cpu(a, 6) - std::sqrt(2.0f / 3.0f)) < 1e-6f);
    // all equal, one finite value, none: 0
    const float eq[] = {4.0f, 4.0f, 4.0f, 4.0f};
    CHECK(os::compute_raw_logit_std_cpu(eq, 4) == 0.0f);
    const float one[] = {-kInf, 7.0f, kNaN};
    CHECK(os::compute_raw_logit_std_cpu(one, 3) == 0.0f);
    const float none[] = {-kInf, kNaN};
    CHECK(os::compute_raw_logit_std_cpu(none, 2) == 0.0f);
    CHECK(os::compute_raw_logit_std_cpu(eq, 0) == 0.0f);
    // a large common offset does not inflate sigma (two-pass, mean subtracted)
    std::vector<float> big(1000), small(1000);
    for (int i = 0; i < 1000; ++i) { small[i] = (float) (i % 7) - 3.0f; big[i] = small[i] + 20000.0f; }
    const float s_small = os::compute_raw_logit_std_cpu(small.data(), 1000);
    const float s_big = os::compute_raw_logit_std_cpu(big.data(), 1000);
    CHECK(s_small > 1.0f && std::fabs(s_big - s_small) / s_small < 1e-4f);
}

// ---- CPU: the cut ----
void test_cutoff_cpu() {
    // descending list
    const float l[] = {10.0f, 9.5f, 9.0f, 7.0f, 3.0f, -1.0f};
    CHECK(os::apply_top_nsigma_cutoff_sorted_cpu(l, 6, 1.0f, 1.0f) == 3);    // >= 9.0
    CHECK(os::apply_top_nsigma_cutoff_sorted_cpu(l, 6, 2.0f, 1.0f) == 3);    // >= 8.0 -> 10, 9.5, 9
    CHECK(os::apply_top_nsigma_cutoff_sorted_cpu(l, 6, 3.0f, 1.0f) == 4);    // >= 7.0 (the boundary is kept)
    CHECK(os::apply_top_nsigma_cutoff_sorted_cpu(l, 6, 0.1f, 1.0f) == 1);    // never below one
    CHECK(os::apply_top_nsigma_cutoff_sorted_cpu(l, 6, 100.0f, 1.0f) == 6);
    // bypass: top_nsigma <= 0, raw_std <= 0, non-finite top
    CHECK(os::apply_top_nsigma_cutoff_sorted_cpu(l, 6, -1.0f, 1.0f) == 6);
    CHECK(os::apply_top_nsigma_cutoff_sorted_cpu(l, 6, 0.0f, 1.0f) == 6);
    CHECK(os::apply_top_nsigma_cutoff_sorted_cpu(l, 6, 1.0f, 0.0f) == 6);
    const float ninf[] = {-kInf, -kInf};
    CHECK(os::apply_top_nsigma_cutoff_sorted_cpu(ninf, 2, 1.0f, 1.0f) == 2);

    // Language Guard soft subtraction: sigma comes from the RAW logits (before the -5 / -3), M' from the penalized list.
    std::vector<float> raw(512, -2.0f);
    raw[37] = 5.0f;
    raw[82] = 4.2f;
    const float sigma_raw = os::compute_raw_logit_std_cpu(raw.data(), 512);
    CHECK(sigma_raw > 0.0f);
    for (const float pen : {-5.0f, -3.0f}) {
        std::vector<float> pl = raw;
        pl[37] += pen;                                   // 0.0 or 2.0: pushed below 82
        std::vector<float> sorted(pl);
        std::sort(sorted.begin(), sorted.end(), std::greater<float>());
        CHECK(sorted[0] == 4.2f);
        const int k = os::apply_top_nsigma_cutoff_sorted_cpu(sorted.data(), 20, 1.0f, sigma_raw);
        CHECK(k == 1);                                   // the pushed-out id 37 (<= 2.0) is cut, 4.2 - 1 * sigma > 2.0
        // sigma of the PENALIZED logits would be a different (smaller or equal) cut: raw sigma must not be inflated by it
        CHECK(sigma_raw == os::compute_raw_logit_std_cpu(raw.data(), 512));
    }
    // legitimate top token is kept (M' - n * sigma <= M')
    CHECK(os::apply_top_nsigma_cutoff_sorted_cpu(l, 6, 1.0f, 1.0f) >= 1);

    // temperature invariance: the cut sees the raw (un-scaled) logits only; a constant factor c on both the list and
    // sigma_raw leaves the surviving set unchanged.
    for (const float c : {0.5f, 2.0f, 4.0f}) {
        std::vector<float> sc(l, l + 6);
        for (float& x : sc) x *= c;
        CHECK(os::apply_top_nsigma_cutoff_sorted_cpu(sc.data(), 6, 2.0f, 1.0f * c) ==
              os::apply_top_nsigma_cutoff_sorted_cpu(l, 6, 2.0f, 1.0f));
    }
}

// ---- CPU: protocol key / CLI / defaults ----
void test_protocol_and_cli() {
    sp::SamplingSpec spec;
    CHECK(spec.top_nsigma == -1.0f);
    std::string err;
    CHECK(sp::parse_sampling_kv("top_nsigma", "1.0", spec, err));
    CHECK(spec.top_nsigma == 1.0f);
    sp::SamplingSpec spec2;
    CHECK(sp::parse_sampling_kv("min_p", "0.1", spec2, err));
    CHECK(spec2.top_nsigma == -1.0f);                    // unspecified: off
    sp::InfoFields f;
    CHECK(sp::format_info(f).find(" top_nsigma=1") != std::string::npos);

    set_env("ARCHI_TOP_NSIGMA", nullptr);
    set_env("ARCH_TOP_NSIGMA", nullptr);
    auto parse = [&](std::vector<std::string> args, archi_own::cli::Options& o) {
        std::vector<const char*> argv = {"architec-q4"};
        for (const std::string& a : args) argv.push_back(a.c_str());
        bool have_tokens = false, have_logits_stride = false;
        return archi_own::cli::parse_cli_args((int) argv.size(), argv.data(), o, have_tokens, have_logits_stride);
    };
    {
        archi_own::cli::Options o;
        const auto r = parse({}, o);
        CHECK(r.status == archi_own::cli::ParseResult::Status::ok);
        CHECK(o.top_nsigma == -1.0f);
    }
    {
        archi_own::cli::Options o;
        const auto r = parse({"--top-nsigma", "1.2"}, o);
        CHECK(r.status == archi_own::cli::ParseResult::Status::ok);
        CHECK(std::fabs(o.top_nsigma - 1.2f) < 1e-6f);
    }
    set_env("ARCHI_TOP_NSIGMA", "2.5");
    {
        archi_own::cli::Options o;
        parse({}, o);
        CHECK(std::fabs(o.top_nsigma - 2.5f) < 1e-6f);   // the env seeds the default
        archi_own::cli::Options o2;
        parse({"--top-nsigma", "1.5"}, o2);
        CHECK(std::fabs(o2.top_nsigma - 1.5f) < 1e-6f);  // the CLI beats the env
    }
    set_env("ARCHI_TOP_NSIGMA", nullptr);
    set_env("ARCH_TOP_NSIGMA", "0.75");
    {
        archi_own::cli::Options o;
        parse({}, o);
        CHECK(std::fabs(o.top_nsigma - 0.75f) < 1e-6f);  // the compat name
    }
    set_env("ARCH_TOP_NSIGMA", "nan");
    {
        archi_own::cli::Options o;
        parse({}, o);
        CHECK(o.top_nsigma == -1.0f);                    // a non-finite env value is ignored
    }
    set_env("ARCH_TOP_NSIGMA", nullptr);
}

// ---- GPU ----
sycl::queue& Q() { return archi::core::Runtime::get().stream(nullptr); }

void test_gpu_raw_std() {
    constexpr int kV = 248320;
    constexpr int kRows = 3;
    std::vector<float> h((size_t) kRows * kV);
    uint64_t s = 0x1234abcdULL;
    auto rnd = [&]() {   // roughly N(0, 1) via the sum of 12 uniforms
        double a = 0;
        for (int i = 0; i < 12; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            a += (double) (uint32_t) (s >> 32) / 4294967296.0;
        }
        return (float) (a - 6.0);
    };
    for (int r = 0; r < kRows; ++r)
        for (int i = 0; i < kV; ++i) h[(size_t) r * kV + i] = rnd() * (r == 0 ? 1.0f : 3.0f) + (r == 2 ? 10.0f : 0.0f);
    for (int i = 0; i < kV; i += 97) h[(size_t) 1 * kV + i] = -kInf;      // row 1: -inf mixed in
    h[(size_t) 1 * kV + 5] = kNaN;
    h[(size_t) 1 * kV + 6] = kInf;
    // row 2 stays finite with an offset of 10

    float* d_logits = nullptr;
    float* d_std = nullptr;
    CHECK(archi::gpu::alloc_device(&d_logits, h.size() * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_std, kRows * sizeof(float)));
    CHECK(archi::gpu::copy(d_logits, h.data(), h.size() * sizeof(float)));
    sycl::queue& q = Q();
    q.wait();
    os::compute_raw_std_b70(q, d_logits, kRows, kV, d_std);
    q.wait();
    float got[kRows] = {-1.0f, -1.0f, -1.0f};
    CHECK(archi::gpu::copy(got, d_std, sizeof(got)));
    for (int r = 0; r < kRows; ++r) {
        const float ref = os::compute_raw_logit_std_cpu(h.data() + (size_t) r * kV, kV);
        const float rel = std::fabs(got[r] - ref) / std::max(ref, 1e-12f);
        if (rel > 1e-5f) std::fprintf(stderr, "raw std row %d: gpu %.9g cpu %.9g rel %.3g\n", r, got[r], ref, rel);
        CHECK(rel <= 1e-5f);
    }

    // degenerate rows: all equal, a single finite value -> 0
    std::vector<float> dg((size_t) 2 * kV, 3.0f);
    for (int i = 0; i < kV; ++i) dg[(size_t) kV + i] = (i == 11) ? 4.0f : -kInf;
    float* d_dg = nullptr;
    CHECK(archi::gpu::alloc_device(&d_dg, dg.size() * sizeof(float)));
    CHECK(archi::gpu::copy(d_dg, dg.data(), dg.size() * sizeof(float)));
    q.wait();
    os::compute_raw_std_b70(q, d_dg, 2, kV, d_std);
    q.wait();
    float g2[2] = {-1.0f, -1.0f};
    CHECK(archi::gpu::copy(g2, d_std, sizeof(g2)));
    CHECK(g2[0] == 0.0f && g2[1] == 0.0f);
    archi::gpu::free(d_dg);
    archi::gpu::free(d_std);
    archi::gpu::free(d_logits);
}

// sample_tokens: id 37 has the top raw logit but the Language-Guard-style soft subtraction (logit_bias -3) pushes it below id 82.
void test_gpu_sample_tokens() {
    constexpr int kV = 512;
    constexpr int kRows = 256;
    std::vector<float> h((size_t) kRows * kV, -2.0f);
    for (int r = 0; r < kRows; ++r) {
        h[(size_t) r * kV + 37] = 5.0f;
        h[(size_t) r * kV + 82] = 4.2f;
    }
    std::vector<float> bias(kV, 0.0f);
    bias[37] = -3.0f;
    float *d_logits = nullptr, *d_bias = nullptr;
    int32_t* d_out = nullptr;
    CHECK(archi::gpu::alloc_device(&d_logits, h.size() * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_bias, bias.size() * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_out, kRows * sizeof(int32_t)));
    CHECK(archi::gpu::copy(d_logits, h.data(), h.size() * sizeof(float)));
    CHECK(archi::gpu::copy(d_bias, bias.data(), bias.size() * sizeof(float)));

    auto run = [&](float nsigma, std::vector<int32_t>& got) {
        ks::SamplerParams p;
        p.greedy = false;
        p.temperature = 1.0f;
        p.top_k = 8;
        p.top_p = 1.0f;
        p.seed = 99;
        p.counter = 1;
        p.logit_bias = d_bias;
        p.bias_scale = 1.0f;
        p.top_nsigma = nsigma;
        ks::sample_tokens(d_logits, kRows, kV, nullptr, 0, p, d_out, nullptr);
        got.assign(kRows, -1);
        CHECK(archi::gpu::copy(got.data(), d_out, kRows * sizeof(int32_t)));
    };
    std::vector<int32_t> off, off0, offn, on;
    run(-1.0f, off);
    run(0.0f, off0);
    run(-7.5f, offn);
    CHECK(off == off0 && off == offn);                    // <= 0: the same bits as the old path
    run(1.0f, on);
    int pushed_off = 0, pushed_on = 0, top_on = 0;
    for (int r = 0; r < kRows; ++r) {
        pushed_off += off[r] == 37;
        pushed_on += on[r] == 37;
        top_on += on[r] == 82;
    }
    CHECK(pushed_off > 0);                                // without the cut the penalized token still gets drawn
    CHECK(pushed_on == 0);                                // pushed out 100%
    CHECK(top_on == kRows);                               // the legitimate top token is kept
    // greedy never touches it
    ks::SamplerParams g;
    g.greedy = true;
    g.temperature = 0.0f;
    g.logit_bias = d_bias;
    g.top_nsigma = 1.0f;
    ks::sample_tokens(d_logits, kRows, kV, nullptr, 0, g, d_out, nullptr);
    std::vector<int32_t> gg(kRows, -1);
    CHECK(archi::gpu::copy(gg.data(), d_out, kRows * sizeof(int32_t)));
    CHECK(gg[0] == 82 && gg[kRows - 1] == 82);

    archi::gpu::free(d_out);
    archi::gpu::free(d_bias);
    archi::gpu::free(d_logits);
}

// coupled_draft_sample_ctx: the same graph for ON and OFF; top_nsigma is read from the params at run time.
void test_gpu_coupled() {
    constexpr int kV = 512;
    constexpr int kCalls = 128;
    constexpr int kCap = 8;
    const size_t scratch_bytes = ks::coupled_draft_scratch_bytes(kV);
    CHECK(scratch_bytes > 0);
    std::vector<float> h(kV, -2.0f);
    h[37] = 5.0f;
    h[82] = 4.2f;
    std::vector<float> bias(kV, 0.0f);
    bias[37] = -3.0f;
    float *d_logits = nullptr, *d_bias = nullptr, *d_prob = nullptr;
    int32_t *d_ring = nullptr, *d_step = nullptr, *d_out = nullptr;
    void* d_scratch = nullptr;
    ks::SamplerParams* mp = nullptr;      // host-mapped params: the kernel reads top_nsigma from here at run time
    void* mp_dev = nullptr;
    CHECK(archi::gpu::alloc_device(&d_logits, kV * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_bias, kV * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_prob, sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_ring, (kCap + 4) * sizeof(int32_t)));
    CHECK(archi::gpu::alloc_device(&d_step, sizeof(int32_t)));
    CHECK(archi::gpu::alloc_device(&d_out, sizeof(int32_t)));
    d_scratch = archi::gpu::alloc_device(scratch_bytes);
    CHECK(d_scratch != nullptr);
    CHECK(archi::gpu::alloc_host(&mp, sizeof(ks::SamplerParams)));
    CHECK(archi::gpu::device_pointer(&mp_dev, mp));
    CHECK(archi::gpu::copy(d_bias, bias.data(), kV * sizeof(float)));
    new (mp) ks::SamplerParams();
    mp->greedy = false;
    mp->temperature = 1.0f;
    mp->top_k = 8;
    mp->top_p = 1.0f;
    mp->seed = 7;
    mp->penalty_last_n = 0;
    mp->logit_bias = d_bias;
    mp->bias_scale = 1.0f;
    const auto* dparams = static_cast<const ks::SamplerParams*>(mp_dev);
    sycl::queue& q = Q();

    auto run_all = [&](float nsigma, std::vector<int32_t>& got) {
        mp->top_nsigma = nsigma;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        got.assign(kCalls, -1);
        for (int c = 0; c < kCalls; ++c) {
            int32_t step = c;
            CHECK(archi::gpu::copy(d_logits, h.data(), kV * sizeof(float)));   // the call rewrites the logits in place
            CHECK(archi::gpu::copy(d_step, &step, sizeof(step)));
            q.wait();
            ks::coupled_draft_sample_ctx(d_logits, kV, nullptr, nullptr, kV, dparams, d_ring, kCap, 0, d_step, d_scratch, nullptr,
                                         nullptr, nullptr, d_out, d_prob, nullptr);
            q.wait();
            CHECK(archi::gpu::copy(&got[(size_t) c], d_out, sizeof(int32_t)));
        }
    };
    std::vector<int32_t> off1, on, off2, offz;
    run_all(-1.0f, off1);
    run_all(1.0f, on);
    run_all(-1.0f, off2);
    run_all(0.0f, offz);
    CHECK(off1 == off2 && off1 == offz);                  // ON in between does not disturb OFF
    int pushed_off = 0, pushed_on = 0, top_on = 0;
    for (int c = 0; c < kCalls; ++c) {
        pushed_off += off1[c] == 37;
        pushed_on += on[c] == 37;
        top_on += on[c] == 82;
    }
    CHECK(pushed_off > 0);
    CHECK(pushed_on == 0);
    CHECK(top_on == kCalls);

    archi::gpu::free(mp);
    archi::gpu::free(d_scratch);
    archi::gpu::free(d_out);
    archi::gpu::free(d_step);
    archi::gpu::free(d_ring);
    archi::gpu::free(d_prob);
    archi::gpu::free(d_bias);
    archi::gpu::free(d_logits);
}

void test_gpu() {
    if (archi::core::Runtime::count() <= 0) {
        std::printf("INFO: no GPU available, skipping Top-n-sigma GPU sections\n");
        return;
    }
    test_gpu_raw_std();
    test_gpu_sample_tokens();
    test_gpu_coupled();
}

}  // namespace

int main() {
    try {
        test_raw_std_cpu();
        test_cutoff_cpu();
        test_protocol_and_cli();
        test_gpu();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }
    std::printf("archi_q4_top_nsigma_test: %d/%d PASS\n", g_cases - g_fail, g_cases);
    return g_fail == 0 ? 0 : 1;
}
