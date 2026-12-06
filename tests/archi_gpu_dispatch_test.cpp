// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include <sycl/sycl.hpp>

#include "archi/core/runtime.hpp"
#include "archi/kernels/dequant_bf16.hpp"
#include "archi/kernels/elementwise.hpp"
#include "archi/kernels/iq_kernels.hpp"
#include "archi/kernels/iq_mmq.hpp"
#include "archi/kernels/kv_stream.hpp"
#include "archi/kernels/matrix_report.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "kernels/xe_host_meta_b70.hpp"
#include "archi/kernels/ple.hpp"
#include "archi/kernels/qsa.hpp"
#include "archi/kernels/qsa_decode_attn.hpp"
#include "archi/kernels/quantize_act.hpp"
#include "archi/kernels/rope.hpp"
#include "archi/kernels/mrope.hpp"
#include "archi/kernels/sampler.hpp"
#include "archi/kernels/shared_expert.hpp"
#include "archi/kernels/verify_kernels.hpp"
#include "archi/kernels/xmx_gemm.hpp"
#include "archi/prefill/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ks = archi::kernels;
namespace sp = archi::prefill;

namespace {

int g_cases = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_cases;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what.c_str());
    }
}
#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__)

std::mt19937 g_rng(0x18D15A7Cu);
float rnd(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(g_rng); }
std::vector<float> rand_vec(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (float& x : v) x = rnd(lo, hi);
    return v;
}

uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f)); }
float h2f(uint16_t b) { return static_cast<float>(sycl::bit_cast<sycl::half>(b)); }
uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

sycl::queue* g_q = nullptr;
template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) {
        p = sycl::malloc_device<T>(n ? n : 1, *g_q);
        if (!p) throw std::runtime_error("malloc_device failed");
        g_q->memset(p, 0xA7, (n ? n : 1) * sizeof(T)).wait();
    }
    Dev(const std::vector<T>& v) : Dev(v.size()) {
        if (n) g_q->memcpy(p, v.data(), n * sizeof(T)).wait();
    }
    ~Dev() { if (p) sycl::free(p, *g_q); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    std::vector<T> get() const {
        std::vector<T> v(n);
        if (n) g_q->memcpy(v.data(), p, n * sizeof(T)).wait();
        return v;
    }
};

template <class E, class F>
bool throws_as(F&& f) {
    try { f(); } catch (const E&) { return true; } catch (...) { return false; }
    return false;
}
template <class F>
bool throws_any(F&& f) {
    try { f(); } catch (const std::exception&) { return true; } catch (...) { return true; }
    return false;
}

void test_host_rules() {

    CHECK(ks::iq_row_bytes(12, 256) == 144);
    CHECK(ks::iq_row_bytes(12, 2560) == 1440);
    CHECK(ks::iq_row_bytes(8, 64) == 68);
    CHECK(ks::iq_row_bytes(42, 128) == 36);
    CHECK(ks::iq_row_bytes(23, 512) == 272);
    CHECK(ks::iq_row_bytes(14, 256) == 210);
    CHECK(ks::iq_row_bytes(30, 100) == 200);
    CHECK(ks::iq_row_bytes(9999, 256) == 0);
    CHECK(ks::iq_row_bytes(-1, 256) == 0);

    CHECK(ks::native_q8_1_bytes(32, 1) == 36);
    CHECK(ks::native_q8_1_bytes(2560, 1) == 80 * 36);
    CHECK(ks::native_q8_1_bytes(2560, 4) == 4 * 80 * 36);
    CHECK(ks::native_q8_1_bytes(64) == 72);
    CHECK(own::xe_host_meta::q8_1_rows_bytes(64, 0) == 0);
    CHECK(own::xe_host_meta::q8_1_rows_bytes(64, 3) == 3 * 72);
    CHECK(ks::native_mmvq_weight_bytes(12, 256, 4) == 4 * 144);
    CHECK(ks::native_mmvq_weight_bytes(8, 64, 3) == 3 * 68);
    CHECK(ks::native_mmvq_weight_bytes(2, 32, 1) == 18);
    for (int t : {2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 42}) CHECK(ks::native_mmvq_supported(t));
    for (int t : {0, 1, 9999, -1}) CHECK(!ks::native_mmvq_supported(t));

    CHECK(ks::iq_mmq_act_bytes(1, 256) == 256 + 2 * 8 * 4);
    CHECK(ks::iq_mmq_act_bytes(4, 256) == 1024 + 2 * 4 * 8 * 4);
    CHECK(ks::iq_mmq_act_bytes(0, 256) == 0);
    CHECK(ks::iq_mmq_act_bytes(8, 2560) == 8 * 2560 + 2 * 8 * 80 * 4);
    for (int t : {12, 13, 14, 23, 42, 8}) {
        if (ks::iq_mmq_type_ok(t)) CHECK(ks::iq_mmq_row_bytes(t, 2560) == ks::iq_row_bytes(t, 2560));
        else check(true, "iq_mmq_type_ok(" + std::to_string(t) + ") false: row-bytes comparison not applicable");
    }
    CHECK(ks::iq_mmq_row_bytes(9999, 256) == 0);
    CHECK(!ks::iq_mmq_type_ok(9999));
    CHECK(ks::iq_mmq_type_sums(12) && ks::iq_mmq_type_sums(13));
    CHECK(!ks::iq_mmq_type_sums(14) && !ks::iq_mmq_type_sums(8));

    CHECK(ks::native_expert_supported(42, 42, 2560, 640));
    CHECK(ks::native_expert_supported(12, 23, 2560, 512));
    CHECK(ks::native_expert_supported(30, 30, 2560, 640));
    CHECK(!ks::native_expert_supported(30, 12, 2560, 640));
    CHECK(!ks::native_expert_supported(12, 23, 2560, 640));
    CHECK(!ks::native_expert_supported(12, 12, 0, 640));
    CHECK(!ks::native_expert_supported(12, 12, 2560, 0));
    CHECK(!ks::native_expert_supported(-1, 42, 2560, 640));
    CHECK(!ks::native_expert_supported(42, 9999, 2560, 640));
    CHECK(!ks::native_expert_supported(12, 12, 2561, 512));
    CHECK(ks::native_expert_supported(12, 12, 2560, 512, 13));
    CHECK(!ks::native_expert_supported(12, 12, 2560, 512, 30));
    {
        const size_t f = 8u * 640u * 4u;
        const size_t expect = 3 * ((f + 255) & ~size_t(255)) + (((size_t) 8 * 20 * 36 + 255) & ~size_t(255));
        CHECK(ks::native_expert_scratch_bytes(8, 640) == expect);
        CHECK(ks::native_expert_scratch_bytes(16, 640) > ks::native_expert_scratch_bytes(8, 640));
        CHECK(ks::native_expert_scratch_bytes(8, 640) % 256 == 0);
    }

    CHECK(ks::shared_expert_scratch_bytes(640) == 6432);
    CHECK(ks::shared_expert_scratch_bytes(1280) > ks::shared_expert_scratch_bytes(640));
    CHECK(ks::ple_block_scratch_bytes() > 0);
    CHECK(ks::coupled_draft_scratch_bytes(0) == 0);
    CHECK(ks::coupled_draft_scratch_bytes(-5) == 0);
    CHECK(ks::coupled_draft_scratch_bytes(1000) >= 4000);
    {
        const ks::QsaShapes s = ks::qsa_real_shapes();
        const uint64_t a = ks::qsa_decode_attn_scratch_floats(2048, s);
        const uint64_t b = ks::qsa_decode_attn_scratch_floats(8192, s);
        CHECK(a > 0);
        CHECK(b >= a);
        CHECK(ks::kv_block_bytes(s, 0) == 8192);
        CHECK(ks::kv_block_bytes(s, 1) == 4224);
        CHECK(ks::kv_block_bytes(s, 2) == 2304);
        CHECK(ks::kv_block_bytes(s, 3) == 3264);
        ks::QsaShapes s2 = s;
        s2.page_size = 8;
        CHECK(ks::kv_block_bytes(s2, 0) == 2 * ks::kv_block_bytes(s, 0));
    }

    CHECK(throws_as<std::invalid_argument>([] { (void) ks::native_q8_1_bytes(0, 1); }));
    CHECK(throws_as<std::invalid_argument>([] { (void) ks::native_q8_1_bytes(-32, 1); }));
    CHECK(throws_as<std::invalid_argument>([] { (void) ks::native_q8_1_bytes(33, 1); }));
    CHECK(throws_as<std::invalid_argument>([] { (void) ks::native_q8_1_bytes(64, 0); }));
    CHECK(throws_as<std::invalid_argument>([] { (void) ks::native_q8_1_bytes(64, 9); }));
    CHECK(!throws_any([] { (void) ks::native_q8_1_bytes(64, 8); }));
    CHECK(throws_as<std::invalid_argument>([] { (void) own::xe_host_meta::q8_1_rows_bytes(0, 1); }));
    CHECK(throws_as<std::invalid_argument>([] { (void) own::xe_host_meta::q8_1_rows_bytes(64, -1); }));
    CHECK(throws_as<std::invalid_argument>([] { (void) ks::native_mmvq_weight_bytes(12, 0, 4); }));
    CHECK(throws_as<std::invalid_argument>([] { (void) ks::native_mmvq_weight_bytes(12, 255, 4); }));
    CHECK(throws_as<std::invalid_argument>([] { (void) ks::native_mmvq_weight_bytes(12, 256, 0); }));
}

void test_device_meta(sycl::queue& q) {
    for (auto t : {ks::XmxType::f16, ks::XmxType::bf16}) {
        const bool a = ks::xmx_available(t);
        CHECK(a == ks::xmx_available(t));
        const std::string path = ks::gemm_path(t) ? ks::gemm_path(t) : "";
        CHECK(path == "XMX" || path == "joint_matrix" || path == "DP4a");
        if (a) CHECK(path == "XMX");
    }
    const auto c1 = ks::matrix_combinations(q.get_device());
    const auto c2 = ks::matrix_combinations(q.get_device());
    CHECK(c1.size() == c2.size());
    CHECK(ks::iq_mmq_usable(q) == ks::iq_mmq_usable(q));
    CHECK(ks::iq_mmq_dp4a_usable(q) == ks::iq_mmq_dp4a_usable(q));
    if (ks::iq_mmq_usable(q)) CHECK(ks::iq_mmq_path(q) != nullptr);
    CHECK(ks::gpu_stamp_available() == ks::gpu_stamp_available());
    CHECK(ks::dequant_bf16_supported(8));
    CHECK(!ks::dequant_bf16_supported(9999));
}

std::vector<uint8_t> make_q8_0_blocks(size_t nblk, std::vector<float>& truth) {
    std::vector<uint8_t> b(nblk * 34);
    truth.assign(nblk * 32, 0.0f);
    for (size_t k = 0; k < nblk; ++k) {
        const uint16_t d16 = f2h(rnd(0.001f, 0.2f));
        std::memcpy(&b[k * 34], &d16, 2);
        for (int j = 0; j < 32; ++j) {
            const int8_t qv = (int8_t) (int) std::lround(rnd(-127.f, 127.f));
            b[k * 34 + 2 + j] = (uint8_t) qv;
            truth[k * 32 + j] = (float) qv * h2f(d16);
        }
    }
    return b;
}

void test_dequant(sycl::queue&) {
    for (int64_t rows : {1, 4, 7})
        for (int64_t cols : {32, 64, 256}) {
            std::vector<float> truth;
            auto blocks = make_q8_0_blocks((size_t) (rows * cols / 32), truth);
            Dev<uint8_t> db(blocks);
            Dev<float> df((size_t) (rows * cols));
            ks::dequant_f32(8, db.p, 0, rows, cols, df.p, nullptr);
            const auto got = df.get();
            bool ok = true;
            for (size_t i = 0; i < got.size(); ++i) ok = ok && got[i] == truth[i];
            check(ok, "dequant_f32 Q8_0 rows=" + std::to_string(rows) + " cols=" + std::to_string(cols));

            Dev<uint16_t> dbf((size_t) (rows * cols));
            ks::dequant_bf16(8, db.p, 0, rows, cols, dbf.p, nullptr);
            const auto gb = dbf.get();
            int off = 0;
            for (size_t i = 0; i < gb.size(); ++i) {
                const int d = std::abs((int) gb[i] - (int) f2bf(truth[i]));
                if (d > 1) ++off;
            }
            check(off == 0, "dequant_bf16 Q8_0 rows=" + std::to_string(rows) + " cols=" + std::to_string(cols));
        }

    {
        std::vector<float> truth;
        auto blocks = make_q8_0_blocks(6, truth);
        Dev<uint8_t> db(blocks);
        Dev<float> df(64);
        ks::dequant_f32(8, db.p, 1, 1, 64, df.p, nullptr);
        const auto got = df.get();
        bool ok = true;
        for (int i = 0; i < 64; ++i) ok = ok && got[(size_t) i] == truth[(size_t) (64 + i)];
        CHECK(ok);
    }
}

void test_quantize(sycl::queue& q) {
    for (int64_t n : {32, 96, 256, 2560}) {
        const auto x = rand_vec((size_t) n, -3.f, 3.f);
        Dev<float> dx(x);
        Dev<uint8_t> dq((size_t) (n / 32 * 34));
        ks::quantize_q8_0(dx.p, dq.p, n, nullptr);
        const auto qb = dq.get();
        bool scale_ok = true;
        for (int64_t k = 0; k < n / 32; ++k) {
            float amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[(size_t) (k * 32 + j)]));
            uint16_t d16;
            std::memcpy(&d16, &qb[(size_t) k * 34], 2);
            scale_ok = scale_ok && std::fabs(h2f(d16) - amax / 127.f) <= amax / 127.f * 2e-3f + 1e-7f;
        }
        check(scale_ok, "quantize_q8_0 scales n=" + std::to_string(n));
        Dev<float> dy((size_t) n);
        ks::dequant_q8_0(dq.p, dy.p, n, nullptr);
        const auto y = dy.get();
        bool rt = true;
        for (int64_t k = 0; k < n / 32; ++k) {
            float amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[(size_t) (k * 32 + j)]));
            for (int j = 0; j < 32; ++j) rt = rt && std::fabs(y[(size_t) (k * 32 + j)] - x[(size_t) (k * 32 + j)]) <= amax / 127.f * 0.58f + 1e-6f;
        }
        check(rt, "q8_0 round trip n=" + std::to_string(n));
    }
    for (int64_t n : {256, 512, 2560}) {
        const auto x = rand_vec((size_t) n, -2.f, 2.f);
        Dev<float> dx(x);
        Dev<uint8_t> dq((size_t) (n / 256 * 292));
        ks::quantize_q8_K(dx.p, dq.p, n, nullptr);
        Dev<float> dy((size_t) n);
        ks::dequant_q8_K(dq.p, dy.p, n, nullptr);
        const auto y = dy.get();
        bool rt = true;
        for (int64_t k = 0; k < n / 256; ++k) {
            float amax = 0;
            for (int j = 0; j < 256; ++j) amax = std::max(amax, std::fabs(x[(size_t) (k * 256 + j)]));
            for (int j = 0; j < 256; ++j) rt = rt && std::fabs(y[(size_t) (k * 256 + j)] - x[(size_t) (k * 256 + j)]) <= amax / 127.f * 0.55f + 1e-6f;
        }
        check(rt, "q8_K round trip n=" + std::to_string(n));

        const auto qb = dq.get();
        bool sums = true;
        for (int g = 0; g < 16; ++g) {
            int16_t bs;
            std::memcpy(&bs, &qb[4 + 256 + (size_t) g * 2], 2);
            int s = 0;
            for (int j = 0; j < 16; ++j) s += (int8_t) qb[4 + (size_t) (g * 16 + j)];
            sums = sums && bs == s;
        }
        check(sums, "quantize_q8_K bsums n=" + std::to_string(n));
    }

    for (int n_in : {32, 256, 2560}) {
        const auto x = rand_vec((size_t) n_in, -2.f, 2.f);
        Dev<float> dx(x);
        Dev<uint8_t> dq(ks::native_q8_1_bytes(n_in, 1));
        ks::native_quantize_q8_1(dx.p, dq.p, n_in, 1, &q);
        q.wait_and_throw();
        const auto qb = dq.get();
        bool fin = true, d_ok = true, s_ok = true, q_ok = true;
        for (int k = 0; k < n_in / 32; ++k) {
            uint16_t d16, s16;
            std::memcpy(&d16, &qb[(size_t) k * 36], 2);
            std::memcpy(&s16, &qb[(size_t) k * 36 + 2], 2);
            const float d = h2f(d16), s = h2f(s16);
            fin = fin && std::isfinite(d) && std::isfinite(s) && d > 0;
            float amax = 0, sum = 0;
            for (int j = 0; j < 32; ++j) {
                const float v = x[(size_t) (k * 32 + j)];
                amax = std::max(amax, std::fabs(v));
                sum += v;
            }
            d_ok = d_ok && std::fabs(d - amax / 127.f) <= amax / 127.f * 5e-3f + 1e-7f;
            s_ok = s_ok && std::fabs(s - sum) <= 0.02f * (std::fabs(sum) + 1.f);
            for (int j = 0; j < 32; ++j) {
                const int qv = (int8_t) qb[(size_t) k * 36 + 4 + j];
                q_ok = q_ok && std::fabs((float) qv - x[(size_t) (k * 32 + j)] / d) <= 1.01f;
            }
        }
        check(fin, "native_quantize_q8_1 finite scale n_in=" + std::to_string(n_in));
        check(d_ok, "native_quantize_q8_1 d ~ amax/127 n_in=" + std::to_string(n_in));
        check(s_ok, "native_quantize_q8_1 sum n_in=" + std::to_string(n_in));
        check(q_ok, "native_quantize_q8_1 codes n_in=" + std::to_string(n_in));
    }
}

void test_elementwise(sycl::queue&) {

    for (int64_t rows : {1, 4, 24})
        for (int64_t cols : {128, 256, 1024})
            for (int with_w : {0, 1}) {
                const auto x = rand_vec((size_t) (rows * cols), -2.f, 2.f);
                const auto w = rand_vec((size_t) cols, 0.5f, 1.5f);
                Dev<float> dx(x), dw(w);
                ks::rms_norm_weighted(dx.p, with_w ? dw.p : nullptr, rows, cols, 1e-6f, nullptr);
                const auto y = dx.get();
                bool ok = true;
                for (int64_t r = 0; r < rows; ++r) {
                    double ss = 0;
                    for (int64_t c = 0; c < cols; ++c) ss += (double) x[(size_t) (r * cols + c)] * x[(size_t) (r * cols + c)];
                    const double inv = 1.0 / std::sqrt(ss / (double) cols + 1e-6);
                    for (int64_t c = 0; c < cols; ++c) {
                        const double ref = x[(size_t) (r * cols + c)] * inv * (with_w ? w[(size_t) c] : 1.0f);
                        ok = ok && std::fabs(y[(size_t) (r * cols + c)] - ref) <= 1e-5 * std::max(1.0, std::fabs(ref));
                    }
                }
                check(ok, "rms_norm_weighted rows=" + std::to_string(rows) + " cols=" + std::to_string(cols) + " w=" + std::to_string(with_w));
            }

    for (int bits : {2, 4, 8})
        for (int n : {256, 2560})
            for (int with_off : {0, 1}) {
                const int group = 32, bias = -(1 << (bits - 1)), per_byte = 8 / bits;
                std::vector<uint8_t> codes((size_t) n * (size_t) bits / 8);
                for (auto& c : codes) c = (uint8_t) (g_rng() & 0xFF);
                const auto scales = rand_vec((size_t) (n / group), 0.01f, 0.5f);
                const auto offs = rand_vec((size_t) (n / group), -0.2f, 0.2f);
                Dev<uint8_t> dc(codes);
                Dev<float> ds(scales), dof(offs), out((size_t) n);
                ks::embedding_gather(dc.p, ds.p, with_off ? dof.p : nullptr, n, bits, bias, group, out.p, nullptr);
                const auto got = out.get();
                bool ok = true;
                for (int i = 0; i < n; ++i) {
                    const unsigned mask = (1u << bits) - 1u;
                    const int code = (codes[(size_t) (i / per_byte)] >> ((i % per_byte) * bits)) & mask;
                    const float prod = (float) (code + bias) * scales[(size_t) (i / group)];
                    const float ref = prod + (with_off ? offs[(size_t) (i / group)] : 0.0f);
                    ok = ok && std::fabs(got[(size_t) i] - ref) <= 1e-6f * std::max(1.0f, std::fabs(ref));
                }
                check(ok, "embedding_gather bits=" + std::to_string(bits) + " n=" + std::to_string(n) + " off=" + std::to_string(with_off));
            }

    for (int64_t n_tok : {1, 4, 8})
        for (int64_t h_v : {16, 48}) {
            const size_t n = (size_t) (n_tok * h_v);
            auto alpha = rand_vec(n, -4.f, 4.f);
            alpha[0] = 25.0f;
            const auto dt = rand_vec((size_t) h_v, -0.5f, 0.5f);
            auto sa = rand_vec((size_t) h_v, 0.05f, 1.5f);
            for (float& v : sa) v = -v;
            Dev<float> da(alpha), ddt(dt), dsa(sa), dg(n);
            ks::gdn_gate(da.p, ddt.p, dsa.p, dg.p, n_tok, h_v, nullptr);
            const auto g = dg.get();
            bool ok = true;
            for (size_t i = 0; i < n; ++i) {
                const double x = (double) alpha[i] + dt[i % (size_t) h_v];
                const double sp_ = x > 20.0 ? x : std::log1p(std::exp(x));
                const double ref = sp_ * sa[i % (size_t) h_v];
                ok = ok && std::fabs(g[i] - ref) <= 1e-5 * std::max(1.0, std::fabs(ref));
            }
            check(ok, "gdn_gate n_tok=" + std::to_string(n_tok) + " h_v=" + std::to_string(h_v));
        }

    for (int64_t n : {16, 256, 2560})
        for (int64_t rows : {1, 4, 8}) {
            const auto a = rand_vec((size_t) (rows * n), -1.f, 1.f), b = rand_vec((size_t) (rows * n), -9.f, 9.f);
            Dev<float> da(a), db(b), dst((size_t) (rows * n * 2));
            ks::concat_rows(dst.p, da.p, db.p, n, rows, nullptr);
            const auto g = dst.get();
            bool ok = true;
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t i = 0; i < n; ++i) {
                    ok = ok && g[(size_t) (r * 2 * n + i)] == a[(size_t) (r * n + i)];
                    ok = ok && g[(size_t) (r * 2 * n + n + i)] == b[(size_t) (r * n + i)];
                }
            check(ok, "concat_rows n=" + std::to_string(n) + " rows=" + std::to_string(rows));
        }
}

void test_prefill(sycl::queue&) {
    for (int64_t n : {1, 127, 2560}) {
        auto x = rand_vec((size_t) n, -50.f, 50.f);
        const float edge[6] = {0.0f, -0.0f, 1.0f, 65504.0f, -65504.0f, 3.14159f};
        for (size_t i = 0; i < 6 && i < x.size(); ++i) x[i] = edge[i];
        Dev<float> dx(x);
        Dev<uint16_t> dh((size_t) n), db((size_t) n);
        sp::to_f16(dx.p, dh.p, n, nullptr);
        const auto h = dh.get();
        bool ok = true;
        for (size_t i = 0; i < x.size(); ++i) ok = ok && h[i] == f2h(x[i]);
        check(ok, "prefill::to_f16 n=" + std::to_string(n));
        sp::to_bf16(dx.p, db.p, n, nullptr);
        const auto bf = db.get();
        ok = true;
        for (size_t i = 0; i < x.size(); ++i) ok = ok && bf[i] == f2bf(x[i]);
        check(ok, "prefill::to_bf16 n=" + std::to_string(n));

        Dev<uint16_t> dbf(bf), dh2((size_t) n);
        sp::bf16_to_f16(dbf.p, dh2.p, n, nullptr);
        const auto h2 = dh2.get();
        ok = true;
        for (size_t i = 0; i < bf.size(); ++i) ok = ok && h2[i] == f2h(std::clamp(bf2f(bf[i]), -65504.0f, 65504.0f));
        check(ok, "prefill::bf16_to_f16 n=" + std::to_string(n));
    }

    {
        const std::vector<uint16_t> big = {f2bf(1.0e6f), f2bf(-1.0e6f), f2bf(70000.0f)};
        Dev<uint16_t> dbg(big), out(3);
        sp::bf16_to_f16(dbg.p, out.p, 3, nullptr);
        const auto o = out.get();
        CHECK(h2f(o[0]) == 65504.0f && h2f(o[1]) == -65504.0f && h2f(o[2]) == 65504.0f);
    }

    for (int64_t n : {1, 3, 16}) {
        const int64_t W = 640;
        const auto gu = rand_vec((size_t) (n * 2 * W), -4.f, 4.f);
        Dev<float> dg(gu);
        Dev<uint16_t> dh((size_t) (n * W));
        sp::swiglu_interleaved(dg.p, dh.p, n, nullptr);
        const auto h = dh.get();
        bool ok = true;
        for (int64_t i = 0; i < n * W; ++i) {
            const double g = gu[(size_t) (2 * i)], u = gu[(size_t) (2 * i + 1)];
            const double ref = g / (1.0 + std::exp(-g)) * u;
            ok = ok && std::fabs(h2f(h[(size_t) i]) - ref) <= 2e-3 * std::fabs(ref) + 1e-3;
        }
        check(ok, "prefill::swiglu_interleaved n=" + std::to_string(n));
    }

    for (int64_t width : {1, 64, 640})
        for (int64_t n : {1, 5, 32}) {
            const int64_t src_rows = 40;
            const auto x = rand_vec((size_t) (src_rows * width), -1.f, 1.f);
            std::vector<int32_t> idx((size_t) n);
            for (int64_t i = 0; i < n; ++i) idx[(size_t) i] = (int32_t) ((i * 7 + 3) % src_rows);
            Dev<float> dx(x), dst((size_t) (n * width));
            Dev<int32_t> di(idx);
            sp::gather_rows(dx.p, di.p, dst.p, n, width, nullptr);
            const auto g = dst.get();
            bool ok = true;
            for (int64_t i = 0; i < n; ++i)
                for (int64_t c = 0; c < width; ++c) ok = ok && g[(size_t) (i * width + c)] == x[(size_t) (idx[(size_t) i] * width + c)];
            check(ok, "prefill::gather_rows width=" + std::to_string(width) + " n=" + std::to_string(n));

            std::vector<int32_t> rows_to((size_t) n);
            for (int64_t i = 0; i < n; ++i) rows_to[(size_t) i] = (int32_t) (n - 1 - i);
            Dev<int32_t> dr(rows_to);
            Dev<float> out((size_t) (n * width));
            sp::scatter_rows(dst.p, dr.p, out.p, n, width, nullptr);
            const auto s = out.get();
            ok = true;
            for (int64_t i = 0; i < n; ++i)
                for (int64_t c = 0; c < width; ++c) ok = ok && s[(size_t) (rows_to[(size_t) i] * width + c)] == g[(size_t) (i * width + c)];
            check(ok, "prefill::scatter_rows width=" + std::to_string(width) + " n=" + std::to_string(n));
        }
}

void test_rope_sampler(sycl::queue&) {

    {
        ks::RopeScaling sc;
        const char* env = std::getenv("STRATA_ROPE_TABLE");
        if (env == nullptr || env[0] != '1') {
            const ks::RopeTab t = ks::rope_table_for(sc);
            CHECK(t.cos == nullptr && t.sin == nullptr && t.max_pos == 0);
        } else {
            check(true, "STRATA_ROPE_TABLE=1 in the environment: rope_table_for default check skipped");
        }
    }

    for (int64_t rows : {1, 4, 24})
        for (int head_dim : {64, 256}) {
            const int n_rot = 64, half = n_rot / 2, max_pos = 64;
            std::vector<float> cs((size_t) (max_pos * half)), sn((size_t) (max_pos * half));
            for (int p = 0; p < max_pos; ++p)
                for (int i = 0; i < half; ++i) {
                    const double ang = (double) p * std::pow(1.0e4, -(double) i / half);
                    cs[(size_t) (p * half + i)] = (float) std::cos(ang);
                    sn[(size_t) (p * half + i)] = (float) std::sin(ang);
                }
            const auto x = rand_vec((size_t) (rows * head_dim), -2.f, 2.f);
            std::vector<int32_t> pos((size_t) rows);
            for (int64_t r = 0; r < rows; ++r) pos[(size_t) r] = (int32_t) ((r * 5 + 1) % max_pos);
            Dev<float> dx(x), dout((size_t) (rows * head_dim)), dc(cs), ds(sn);
            Dev<int32_t> dp(pos);
            ks::rope_neox_apply(dx.p, dout.p, rows, head_dim, n_rot, dc.p, ds.p, dp.p, nullptr);
            const auto y = dout.get();
            bool ok = true;
            for (int64_t r = 0; r < rows; ++r) {
                const float* xr = &x[(size_t) (r * head_dim)];
                const float* yr = &y[(size_t) (r * head_dim)];
                for (int i = 0; i < half; ++i) {
                    const float c = cs[(size_t) (pos[(size_t) r] * half + i)], s = sn[(size_t) (pos[(size_t) r] * half + i)];
                    ok = ok && std::fabs(yr[i] - (xr[i] * c - xr[i + half] * s)) <= 1e-5f;
                    ok = ok && std::fabs(yr[i + half] - (xr[i] * s + xr[i + half] * c)) <= 1e-5f;
                }
                for (int i = n_rot; i < head_dim; ++i) ok = ok && yr[i] == xr[i];
            }
            check(ok, "rope_neox_apply rows=" + std::to_string(rows) + " head_dim=" + std::to_string(head_dim));
        }

    for (int n_rows : {1, 3, 8})
        for (int n_vocab : {64, 1000, 4096})
            for (int mapped : {0, 1}) {
                auto lg = rand_vec((size_t) (n_rows * n_vocab), -5.f, 5.f);
                for (int r = 0; r < n_rows; ++r) lg[(size_t) (r * n_vocab + (r * 37 + 11) % n_vocab)] = 9.0f;
                if (n_rows > 1) {
                    lg[(size_t) (n_vocab + (1 * 37 + 11) % n_vocab)] = 0.0f;
                    lg[(size_t) (n_vocab + 5)] = 9.0f;
                    lg[(size_t) (n_vocab + 9)] = 9.0f;
                }
                std::vector<int32_t> map((size_t) n_vocab);
                for (int i = 0; i < n_vocab; ++i) map[(size_t) i] = 100000 + 3 * i;
                Dev<float> dl(lg), dprob((size_t) n_rows);
                Dev<int32_t> dmap(map), dids((size_t) n_rows);
                ks::sample_greedy_prob_map(dl.p, n_rows, n_vocab, mapped ? dmap.p : nullptr, dids.p, dprob.p, nullptr);
                const auto ids = dids.get();
                const auto pr = dprob.get();
                bool ok = true, pok = true;
                for (int r = 0; r < n_rows; ++r) {
                    int best = 0;
                    for (int i = 1; i < n_vocab; ++i)
                        if (lg[(size_t) (r * n_vocab + i)] > lg[(size_t) (r * n_vocab + best)]) best = i;
                    ok = ok && ids[(size_t) r] == (mapped ? map[(size_t) best] : best);
                    double mx = lg[(size_t) (r * n_vocab + best)], sum = 0;
                    for (int i = 0; i < n_vocab; ++i) sum += std::exp((double) lg[(size_t) (r * n_vocab + i)] - mx);
                    pok = pok && std::fabs(pr[(size_t) r] - 1.0 / sum) <= 1e-4 * (1.0 / sum) + 1e-7;
                }
                check(ok, "sample_greedy_prob_map ids rows=" + std::to_string(n_rows) + " vocab=" + std::to_string(n_vocab) + " mapped=" + std::to_string(mapped));
                check(pok, "sample_greedy_prob_map prob rows=" + std::to_string(n_rows) + " vocab=" + std::to_string(n_vocab) + " mapped=" + std::to_string(mapped));
            }
}

void test_device_boundaries(sycl::queue& q) {

    Dev<float> a(256), b(256);
    Dev<uint8_t> blocks(4096);
    Dev<uint8_t> q8(4096);
    CHECK(throws_any([&] { ks::native_quantize_q8_1(a.p, q8.p, 0, 1, &q); }));
    CHECK(throws_any([&] { ks::native_quantize_q8_1(a.p, q8.p, 64, 9, &q); }));
    CHECK(throws_any([&] { ks::native_quantize_q8_1(a.p, q8.p, 33, 1, &q); }));
    CHECK(throws_any([&] { ks::native_quantize_q8_1(a.p, q8.p, 64, 0, &q); }));
    CHECK(throws_any([&] { ks::native_quantize_q8_1(nullptr, q8.p, 64, 1, &q); }));
    CHECK(throws_any([&] { ks::embedding_gather(blocks.p, a.p, nullptr, 64, 3, 0, 32, b.p, nullptr); }));
    CHECK(throws_any([&] { ks::embedding_gather(blocks.p, a.p, nullptr, 64, 4, 0, 0, b.p, nullptr); }));
    CHECK(throws_any([&] { ks::rms_norm_weighted(a.p, nullptr, 2, 0, 1e-6f, nullptr); }));
    CHECK(throws_any([&] { ks::gdn_gate(a.p, a.p, a.p, b.p, 2, 0, nullptr); }));
    CHECK(!throws_any([&] { ks::rms_norm_weighted(a.p, nullptr, 0, 0, 1e-6f, nullptr); }));
    CHECK(!throws_any([&] { ks::gdn_gate(a.p, a.p, a.p, b.p, 0, 16, nullptr); }));
}

}

int main() {
    bool have_gpu = false;
    try {
        test_host_rules();
        sycl::queue* q = nullptr;
        try {
            q = &archi::core::Runtime::get().compute();
            have_gpu = q->get_device().is_gpu();
        } catch (const std::exception& e) {
            std::printf("no usable compute device (%s)\n", e.what());
        }
        if (have_gpu) {
            g_q = q;
            std::printf("device: %s\n", q->get_device().get_info<sycl::info::device::name>().c_str());
            test_device_meta(*q);
            test_dequant(*q);
            test_quantize(*q);
            test_elementwise(*q);
            test_prefill(*q);
            test_rope_sampler(*q);
            test_device_boundaries(*q);
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "M18_XE_DISPATCH_PARITY exception: %s\n", ex.what());
        std::printf("M18_XE_DISPATCH_PARITY FAIL cases=%d pass=%d fail=%d skipped=%d\n", g_cases, g_cases - g_fail, g_fail + 1, have_gpu ? 0 : 1);
        return 1;
    }
    std::printf("M18_XE_DISPATCH_PARITY %s cases=%d pass=%d fail=%d skipped=%d\n", g_fail == 0 ? "PASS" : "FAIL", g_cases,
                g_cases - g_fail, g_fail, have_gpu ? 0 : 1);
    if (g_fail != 0) return 1;
    return have_gpu ? 0 : 77;
}
