// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

// CPU unit + FP64 parity test for archi::kernels::cpu.
// Runs on AVX2-only machines (AVX-512 sections are skipped) and on AVX-512 machines.

#include "archi/kernels/cpu/canon_expert.hpp"
#include "archi/kernels/cpu/expert.hpp"
#include "archi/kernels/cpu/hadamard.hpp"
#include "archi/kernels/cpu/iq_avx2.hpp"
#include "archi/kernels/cpu/iq_avx512.hpp"
#include "archi/kernels/cpu/kq_avx2.hpp"
#include "archi/kernels/cpu/native_expert.hpp"
#include "archi/kernels/cpu/pool.hpp"
#include "archi/kernels/cpu/tq_cpu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace archi::kernels::cpu;

namespace {

int g_checks = 0;
int g_fail = 0;

#define CHECK(c)                                                                  \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(c)) {                                                               \
            ++g_fail;                                                             \
            std::printf("  FAIL line %d: %s\n", __LINE__, #c);                    \
        }                                                                         \
    } while (0)

std::mt19937 g_rng(12345u);

float urand(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(g_rng);
}

uint16_t f32_to_f16(float f) {
    // Only used for finite normal-range values (and zero).
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    if ((u & 0x7fffffffu) == 0) return (uint16_t) sign;
    int32_t e = (int32_t) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    uint32_t r = (uint32_t) (e << 10) | (m >> 13);
    if (m & 0x1000u) ++r;  // round to nearest (ties up)
    return (uint16_t) (sign | r);
}

[[maybe_unused]] float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1f;
    uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = sign;
        } else {
            float v = std::ldexp((float) m, -24);
            return (sign ? -v : v);
        }
    } else {
        u = sign | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Compare two float arrays: finite, and max|a-b| <= rel*max|b| + 1e-6.
bool close_vec(const char* what, const float* a, const float* b, size_t n, double rel) {
    ++g_checks;
    double mx = 0, md = 0;
    bool fin = true;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            fin = false;
            continue;
        }
        mx = std::max(mx, (double) std::fabs(b[i]));
        md = std::max(md, (double) std::fabs((double) a[i] - (double) b[i]));
    }
    bool ok = fin && md <= rel * mx + 1e-6;
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL %s: finite=%d maxdiff=%.3e maxref=%.3e rel=%.1e\n", what, (int) fin, md, mx, rel);
    }
    return ok;
}

bool nontrivial(const char* what, const std::vector<float>& v) {
    ++g_checks;
    double mx = 0;
    for (float x : v) mx = std::max(mx, (double) std::fabs(x));
    if (!(mx > 0.0) || !std::isfinite(mx)) {
        ++g_fail;
        std::printf("  FAIL %s: output is all-zero or non-finite\n", what);
        return false;
    }
    return true;
}

// Random bytes in [0, 0x3B]: every aligned/unaligned little-endian fp16 field has a
// high byte <= 0x3B, so it is always finite (no inf/nan scales in synthetic weights).
void fill_safe_bytes(uint8_t* p, size_t n) {
    std::uniform_int_distribution<int> d(0, 0x3b);
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) d(g_rng);
}

struct Outs {
    int nt = 0;
    int rows = 0;
    std::vector<float> store;
    std::vector<float*> ptr;
    Outs(int nt_, int rows_) : nt(nt_), rows(rows_), store((size_t) nt_ * (rows_ + 64), 0.0f), ptr((size_t) nt_) {
        for (int t = 0; t < nt; ++t) ptr[(size_t) t] = store.data() + (size_t) t * (rows + 64);
    }
    std::vector<float> flat() const {
        std::vector<float> v;
        for (int t = 0; t < nt; ++t) v.insert(v.end(), ptr[(size_t) t], ptr[(size_t) t] + rows);
        return v;
    }
    float* const* data() { return ptr.data(); }
};

// ---------------------------------------------------------------- features / cores
void test_features() {
    std::printf("[features]\n");
    CpuFeatures f = cpu_features();
    CHECK(f.usable() == (f.avx512f && f.avx512bw && f.avx512vl && f.avx512_vnni && f.avx512_vbmi));
    const char* r = f.reason();
    CHECK(r != nullptr);
    CpuFeatures f2 = cpu_features();
    CHECK(f2.usable() == f.usable());
    std::printf("  avx512 usable=%d reason=%s\n", (int) f.usable(), r ? r : "(null)");

    auto pc = physical_cores(false);
    auto pc1 = physical_cores(true);
    CHECK(!pc.empty());
    CHECK(pc1.size() <= pc.size());
    for (int c : pc) CHECK(c >= 0);
    std::printf("  physical cores=%zu (skip_first=%zu)\n", pc.size(), pc1.size());

    auto layout = logical_cpu_layout();
    CHECK(!layout.empty());

    // Pin / restore round trip must not crash and must leave the thread runnable.
    ThreadAffinity prev = pin_current_thread(pc.empty() ? 0 : pc[0]);
    if (prev.valid) restore_thread_affinity(prev);
    volatile int sink = 0;
    for (int i = 0; i < 1000; ++i) sink += i;
    CHECK(sink > 0);
}

// ---------------------------------------------------------------- hadamard
void wht64(std::vector<double>& v, int off, int b) {
    for (int h = 1; h < b; h <<= 1)
        for (int i = 0; i < b; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                double a = v[(size_t) (off + j)], c = v[(size_t) (off + j + h)];
                v[(size_t) (off + j)] = a + c;
                v[(size_t) (off + j + h)] = a - c;
            }
}

double norm2(const std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += (double) x * x;
    return std::sqrt(s);
}

void test_hadamard() {
    std::printf("[hadamard]\n");
    const int sizes[] = {64, 128, 256};
    for (int block : sizes) {
        const int n = block * 2;
        std::vector<float> ones((size_t) n, 1.0f), sg((size_t) n);
        for (auto& s : sg) s = (g_rng() & 1u) ? 1.0f : -1.0f;
        std::vector<float> x((size_t) n);
        for (auto& v : x) v = urand(-1.f, 1.f);

        // FP64 reference (natural-order Walsh-Hadamard), per block.
        std::vector<double> ref(x.begin(), x.end());
        for (int o = 0; o < n; o += block) wht64(ref, o, block);
        double rmax = 0;
        for (double v : ref) rmax = std::max(rmax, std::fabs(v));

        std::vector<float> y = x;
        hadamard_rotate(y.data(), n, block, ones.data());
        double e_un = 0, e_nm = 0;
        const double sc = 1.0 / std::sqrt((double) block);
        for (int i = 0; i < n; ++i) {
            e_un = std::max(e_un, std::fabs((double) y[(size_t) i] - ref[(size_t) i]));
            e_nm = std::max(e_nm, std::fabs((double) y[(size_t) i] - ref[(size_t) i] * sc));
        }
        const bool normalized = e_nm <= e_un;
        const double err = std::min(e_un, e_nm);
        const double c = normalized ? 1.0 : std::sqrt((double) block);  // norm gain
        std::printf("  block=%d normalized=%d ref_err=%.3e\n", block, (int) normalized, err);
        CHECK(err <= 1e-5 * rmax + 1e-6);

        // Norm preservation (up to the fixed gain c).
        const double nx = norm2(x), ny = norm2(y);
        CHECK(std::fabs(ny / nx - c) <= 1e-5 * c);

        // Self-inverse: H(Hx) = c^2 * x.
        std::vector<float> z = y;
        hadamard_rotate(z.data(), n, block, ones.data());
        double md = 0;
        for (int i = 0; i < n; ++i)
            md = std::max(md, std::fabs((double) z[(size_t) i] - c * c * (double) x[(size_t) i]));
        CHECK(md <= 1e-5 * c * c + 1e-6);

        // With +-1 signs the transform is still norm-preserving (same gain).
        std::vector<float> w = x;
        hadamard_rotate(w.data(), n, block, sg.data());
        CHECK(std::fabs(norm2(w) / nx - c) <= 1e-5 * c);
    }

    // Spec bookkeeping.
    HadamardSpec h;
    h.block = 64;
    h.roles = {1, 4, 5, 0};
    std::vector<float> s256(256);
    for (auto& s : s256) s = (g_rng() & 1u) ? 1.0f : -1.0f;
    h.signs[256] = s256;
    CHECK(h.any());
    CHECK(h.gu(0) && !h.down(0));
    CHECK(!h.gu(1) && h.down(1));
    CHECK(h.gu(2) && h.down(2));
    CHECK(!h.gu(3) && !h.down(3));
    hadamard_set(h);
    CHECK(hadamard_spec().any());
    CHECK(hadamard_spec().block == 64);
    const float* sp = hadamard_signs(256);
    CHECK(sp != nullptr);
    if (sp) {
        bool eq = true;
        for (int i = 0; i < 256; ++i) eq = eq && (sp[i] == s256[(size_t) i]);
        CHECK(eq);
    }
    hadamard_set(HadamardSpec{});
    CHECK(!hadamard_spec().any());

    HadamardSpec hp;
    std::string err;
    bool ok = hadamard_parse("this_file_does_not_exist.archi-hadamard", 4, hp, err);
    CHECK(!ok);
}

// ---------------------------------------------------------------- Q8_1 activation quant
void test_act_quant(bool avx512) {
    std::printf("[act_quant_q8_1]\n");
    std::vector<float> x((size_t) H);
    for (auto& v : x) v = urand(-3.f, 3.f);
    auto a_av2 = std::make_unique<ActQ>();
    auto a_dsp = std::make_unique<ActQ>();
    act_quant_q8_1_avx2(x.data(), H, *a_av2);
    CHECK(a_av2->nchunks == MAXC);
    std::vector<const ActQ*> to_check = {a_av2.get()};
    if (avx512) {
        act_quant_q8_1(x.data(), H, *a_dsp);
        CHECK(a_dsp->nchunks == MAXC);
        to_check.push_back(a_dsp.get());
    }

    for (const ActQ* a : to_check) {
        bool bounded = true;
        for (int c = 0; c < MAXC; ++c) {
            double sc = a->scale[c];
            for (int i = 0; i < QKA; ++i) {
                double deq = sc * (double) a->q[c * QKA + i];
                if (std::fabs(deq - (double) x[(size_t) (c * QKA + i)]) > std::fabs(sc) * 0.51 + 1e-6)
                    bounded = false;
            }
        }
        CHECK(bounded);
    }
    if (avx512) {
        bool same = true;
        for (int c = 0; c < MAXC; ++c) {
            if (std::fabs(a_av2->scale[c] - a_dsp->scale[c]) > 1e-6f * std::fabs(a_dsp->scale[c]) + 1e-12f) same = false;
            for (int i = 0; i < QKA; ++i)
                if (std::abs((int) a_av2->q[c * QKA + i] - (int) a_dsp->q[c * QKA + i]) > 1) same = false;
        }
        CHECK(same);
    }
}

// ---------------------------------------------------------------- Q8_K quant
constexpr size_t kQ8KBlock = 4 + 256 + 32;  // float d; int8 qs[256]; int16 bsums[16]

void test_q8k() {
    std::printf("[q8k_quant_avx2]\n");
    const int n = 1024;
    std::vector<float> x((size_t) n);
    for (auto& v : x) v = urand(-2.f, 2.f);
    std::vector<uint8_t> y((size_t) (n / 256) * kQ8KBlock + 64, 0);
    q8k_quant_avx2(x.data(), y.data(), n);
    bool ok = true, bs_ok = true;
    for (int b = 0; b < n / 256; ++b) {
        const uint8_t* p = y.data() + (size_t) b * kQ8KBlock;
        float d;
        std::memcpy(&d, p, 4);
        const int8_t* qs = (const int8_t*) (p + 4);
        if (!(std::fabs(d) > 0) || !std::isfinite(d)) ok = false;
        for (int i = 0; i < 256; ++i)
            if (std::fabs((double) d * qs[i] - (double) x[(size_t) (b * 256 + i)]) > std::fabs((double) d) * 1.0 + 1e-6)
                ok = false;
        for (int j = 0; j < 16; ++j) {
            int s = 0;
            for (int i = 0; i < 16; ++i) s += qs[j * 16 + i];
            int16_t bs;
            std::memcpy(&bs, p + 4 + 256 + 2 * j, 2);
            if (bs != s) bs_ok = false;
        }
    }
    CHECK(ok);
    CHECK(bs_ok);
}

std::vector<std::vector<uint8_t>> make_q8k_acts(int nt, int n) {
    std::vector<std::vector<uint8_t>> acts;
    for (int t = 0; t < nt; ++t) {
        std::vector<float> x((size_t) n);
        for (auto& v : x) v = urand(-2.f, 2.f);
        std::vector<uint8_t> y((size_t) (n / 256) * kQ8KBlock + 256, 0);
        q8k_quant_avx2(x.data(), y.data(), n);
        acts.push_back(std::move(y));
    }
    return acts;
}

// ---------------------------------------------------------------- IQ / K-quant rows
using RowsFn = std::function<void(const void* const* act, int nt, float* const* out)>;

std::vector<float> run_rows(const RowsFn& fn, const std::vector<const void*>& act, int nt, int R, int t0 = 0) {
    Outs o(nt, R);
    fn(act.data() + t0, nt, o.data());
    return o.flat();
}

// Checks fn_ref against: per-token (nt=1) calls of fn_ref, and each alternative.
void check_family(const char* tag, int type, const RowsFn& ref, const std::vector<std::pair<std::string, RowsFn>>& alts,
                  const std::vector<const void*>& act, int NT, int R) {
    std::vector<float> full = run_rows(ref, act, NT, R);
    std::string nm = std::string(tag) + " type " + std::to_string(type);
    if (!nontrivial(nm.c_str(), full)) return;
    // batch vs single token
    std::vector<float> cat;
    for (int t = 0; t < NT; ++t) {
        auto one = run_rows(ref, act, 1, R, t);
        cat.insert(cat.end(), one.begin(), one.end());
    }
    close_vec((nm + " batch-vs-single").c_str(), cat.data(), full.data(), full.size(), 1e-5);
    for (const auto& a : alts) {
        auto v = run_rows(a.second, act, NT, R);
        close_vec((nm + " " + a.first).c_str(), v.data(), full.data(), full.size(), 1e-4);
    }
}

void test_quant_rows(bool avx512) {
    std::printf("[iq/kq rows] avx512=%d\n", (int) avx512);
    const int n = 512, R = 16, NT = 3;
    auto acts = make_q8k_acts(NT, n);
    std::vector<const void*> act;
    for (auto& a : acts) act.push_back(a.data());

    const size_t row_bytes = (size_t) (n / 256) * 512;
    std::vector<uint8_t> w((size_t) row_bytes * R + 8192);
    fill_safe_bytes(w.data(), w.size());

    const int variants = iq256_variants();
    (void) iq256_variant();
    CHECK(iq_prefetch_bytes() >= 0);
    int tested = 0;
    for (int t = 0; t < 64; ++t) {
        const bool iq = iq256_supported(t);
        const bool kq = kq256_supported(t);
        if (iq) {
            RowsFn ref = [&](const void* const* a, int nt, float* const* o) {
                iq256_rows(t, w.data(), row_bytes, n, a, nt, o, 0, R);
            };
            std::vector<std::pair<std::string, RowsFn>> alts;
            alts.emplace_back("gather", [&](const void* const* a, int nt, float* const* o) {
                iq256_rows_v(kIq256Gather, t, w.data(), row_bytes, n, a, nt, o, 0, R);
            });
            if (avx512 && (variants & kIq256Vnni))
                alts.emplace_back("vnni", [&](const void* const* a, int nt, float* const* o) {
                    iq256_rows_v(kIq256Vnni, t, w.data(), row_bytes, n, a, nt, o, 0, R);
                });
            if (avx512 && iq512_supported(t))
                alts.emplace_back("avx512", [&](const void* const* a, int nt, float* const* o) {
                    iq512_rows(t, w.data(), row_bytes, n, a, nt, o, 0, R);
                });
            check_family("iq256", t, ref, alts, act, NT, R);
            ++tested;
        }
        if (kq) {
            RowsFn ref = [&](const void* const* a, int nt, float* const* o) {
                kq256_rows(t, w.data(), row_bytes, n, a, nt, o, 0, R);
            };
            std::vector<std::pair<std::string, RowsFn>> alts;
            alts.emplace_back("gather", [&](const void* const* a, int nt, float* const* o) {
                kq256_rows_v(kIq256Gather, t, w.data(), row_bytes, n, a, nt, o, 0, R);
            });
            if (avx512 && (variants & kIq256Vnni))
                alts.emplace_back("vnni", [&](const void* const* a, int nt, float* const* o) {
                    kq256_rows_v(kIq256Vnni, t, w.data(), row_bytes, n, a, nt, o, 0, R);
                });
            check_family("kq256", t, ref, alts, act, NT, R);
            ++tested;
        }
    }
    std::printf("  families tested=%d\n", tested);
}

// ---------------------------------------------------------------- BF16 dot vs FP64
void test_bf16() {
    std::printf("[bf16_rows_dot_multi]\n");
    const int rows = 16, cols = 256;
    for (int nt : {1, 3}) {
        std::vector<uint16_t> w((size_t) rows * cols);
        std::vector<float> wf(w.size());
        for (size_t i = 0; i < w.size(); ++i) {
            float f = urand(-1.f, 1.f);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            w[i] = (uint16_t) (u >> 16);
            uint32_t uu = (uint32_t) w[i] << 16;
            std::memcpy(&wf[i], &uu, 4);
        }
        std::vector<float> x((size_t) nt * cols);
        for (auto& v : x) v = urand(-1.f, 1.f);
        std::vector<double> ref((size_t) nt * rows);
        double bound = 0;
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < rows; ++r) {
                double s = 0, sa = 0;
                for (int c = 0; c < cols; ++c) {
                    double p = (double) wf[(size_t) r * cols + c] * (double) x[(size_t) t * cols + c];
                    s += p;
                    sa += std::fabs(p);
                }
                ref[(size_t) t * rows + r] = s;
                bound = std::max(bound, sa);
            }
        std::vector<float> out((size_t) nt * rows + 64, 0.0f);
        bf16_rows_dot_multi(w.data(), rows, cols, x.data(), nt, out.data());
        auto matches = [&](bool token_major) {
            double md = 0;
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < rows; ++r) {
                    double v = token_major ? out[(size_t) t * rows + r] : out[(size_t) r * nt + t];
                    md = std::max(md, std::fabs(v - ref[(size_t) t * rows + r]));
                }
            return md <= 1e-5 * bound + 1e-6;
        };
        CHECK(matches(true) || (nt > 1 && matches(false)));
    }
}

// ---------------------------------------------------------------- TQ
void test_tq() {
    std::printf("[tq_cpu]\n");
    CHECK(tq_state_table() != nullptr);
    TqIsa cur = tq_isa();
    CHECK(tq_isa_ok(cur));
    CHECK(tq_isa_ok(TqIsa::scalar));
    for (TqIsa i : {TqIsa::scalar, TqIsa::avx2, TqIsa::avx512}) CHECK(tq_isa_name(i) != nullptr);
    (void) tq_kernels_enabled();

    const int n = 1024, R = 8, NT = 3;
    // Q8_0 activations: fp16 scale + 32 int8.
    std::vector<std::vector<uint8_t>> acts;
    for (int t = 0; t < NT; ++t) {
        std::vector<uint8_t> a((size_t) (n / 32) * 34 + 64, 0);
        for (int b = 0; b < n / 32; ++b) {
            uint16_t d = f32_to_f16(urand(0.002f, 0.05f));
            std::memcpy(&a[(size_t) b * 34], &d, 2);
            for (int i = 0; i < 32; ++i) a[(size_t) b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (g_rng() % 255) - 127);
        }
        acts.push_back(std::move(a));
    }
    std::vector<const void*> act;
    for (auto& a : acts) act.push_back(a.data());

    int tested = 0;
    for (int t = 0; t < 256; ++t) {
        if (!tq_supported(t)) continue;
        const int kb = tq_kbits(t);
        CHECK(kb > 0);
        const size_t row_bytes = (size_t) (n / kTqBlock) * tq_block_bytes(t);
        std::vector<uint8_t> w(row_bytes * R + 4096);
        fill_safe_bytes(w.data(), w.size());
        std::string nm = "tq type " + std::to_string(t);

        auto run_isa = [&](TqIsa isa, int nt, int t0) {
            Outs o(nt, R);
            tq_rows(isa, t, w.data(), row_bytes, n, act.data() + t0, nt, o.data(), 0, R);
            return o.flat();
        };
        auto ref = run_isa(TqIsa::scalar, NT, 0);
        if (!nontrivial(nm.c_str(), ref)) continue;

        // scalar detail kernel on unpacked activations (must match tq_rows(scalar)).
        std::vector<tq_detail::TqAct> ua((size_t) NT);
        std::vector<const tq_detail::TqAct*> up((size_t) NT);
        for (int i = 0; i < NT; ++i) {
            tq_detail::unpack_act(act[(size_t) i], n, ua[(size_t) i]);
            up[(size_t) i] = &ua[(size_t) i];
        }
        {
            Outs o(NT, R);
            tq_detail::tq_rows_scalar(kb, w.data(), row_bytes, n, up.data(), NT, o.data(), 0, R);
            auto v = o.flat();
            close_vec((nm + " detail-scalar").c_str(), v.data(), ref.data(), ref.size(), 1e-6);
        }
        // batch vs single
        std::vector<float> cat;
        for (int i = 0; i < NT; ++i) {
            auto one = run_isa(TqIsa::scalar, 1, i);
            cat.insert(cat.end(), one.begin(), one.end());
        }
        close_vec((nm + " batch-vs-single").c_str(), cat.data(), ref.data(), ref.size(), 1e-5);

        if (tq_isa_ok(TqIsa::avx2)) {
            auto v = run_isa(TqIsa::avx2, NT, 0);
            close_vec((nm + " avx2-vs-scalar").c_str(), v.data(), ref.data(), ref.size(), 1e-4);
        }
        if (tq_isa_ok(TqIsa::avx512) && cpu_features().usable()) {
            auto v = run_isa(TqIsa::avx512, NT, 0);
            close_vec((nm + " avx512-vs-scalar").c_str(), v.data(), ref.data(), ref.size(), 1e-4);
        }
        ++tested;
    }
    std::printf("  tq types tested=%d\n", tested);
}

// ---------------------------------------------------------------- expert (scalar / VNNI)
std::vector<uint8_t> make_blob() {
    std::vector<uint8_t> b(BLOB + 4096, 0);
    for (size_t i = 0; i < O_GU_SCALES; ++i) b[i] = (uint8_t) (g_rng() & 0xff);
    for (size_t i = O_GU_SCALES; i + 1 < BLOB; i += 2) {
        uint16_t h = f32_to_f16(urand(0.005f, 0.05f));
        std::memcpy(&b[i], &h, 2);
    }
    return b;
}

void test_expert_and_pool(bool avx512) {
    std::printf("[expert/pool] avx512=%d\n", (int) avx512);

    if (!avx512) {
        // No VNNI kernels here: only check that a pool starts and shuts down cleanly.
        for (int rep = 0; rep < 3; ++rep) {
            ExpertPool pool(2, false, true, 0, 0);
            CHECK(pool.workers() >= 0);
        }
        std::printf("  AVX-512 expert/pool run SKIPPED (not usable); pool start/stop OK\n");
        return;
    }

    auto blob = make_blob();
    std::vector<float> x((size_t) H), y((size_t) H);
    for (auto& v : x) v = urand(-1.f, 1.f);
    for (auto& v : y) v = urand(-1.f, 1.f);

    auto ax = std::make_unique<ActQ>();
    auto ay = std::make_unique<ActQ>();
    act_quant_q8_1(x.data(), H, *ax);
    act_quant_q8_1(y.data(), H, *ay);

    auto ws = std::make_unique<ExpertScratch>();
    std::vector<float> o_sc((size_t) H, 0.f), o_v((size_t) H, 0.f), o_vq((size_t) H, 0.f), o_vy((size_t) H, 0.f);
    s2_expert_scalar(blob.data(), x.data(), o_sc.data(), true);
    s2_expert_vnni(blob.data(), x.data(), o_v.data(), *ws);
    s2_expert_vnni_q(blob.data(), *ax, o_vq.data(), *ws);
    s2_expert_vnni_q(blob.data(), *ay, o_vy.data(), *ws);
    nontrivial("expert vnni", o_v);
    close_vec("expert vnni vs vnni_q", o_vq.data(), o_v.data(), H, 1e-4);
    close_vec("expert scalar vs vnni", o_sc.data(), o_v.data(), H, 5e-3);

    // multi-token kernel vs per-token
    {
        auto wm = std::make_unique<ExpertScratchMulti>();
        const ActQ* a[2] = {ax.get(), ay.get()};
        std::vector<float> m0((size_t) H, 0.f), m1((size_t) H, 0.f);
        float* outs[2] = {m0.data(), m1.data()};
        s2_expert_vnni_multi(blob.data(), a, 2, outs, *wm);
        close_vec("expert multi tok0", m0.data(), o_vq.data(), H, 1e-4);
        close_vec("expert multi tok1", m1.data(), o_vy.data(), H, 1e-4);
    }

    // Pool: small batches, then clean shutdown (twice, to check restart).
    for (int rep = 0; rep < 2; ++rep) {
        ExpertPool pool(3, false, true, 0, 0);
        {
            std::vector<std::vector<float>> outs(4, std::vector<float>((size_t) H + 64, 0.f));
            ExpertJob jobs[4];
            for (int i = 0; i < 4; ++i) {
                jobs[i].blob = blob.data();
                jobs[i].act = ax.get();
                jobs[i].out = outs[(size_t) i].data();
                jobs[i].weight = 1.0f;
                jobs[i].slot = i;
            }
            pool.run(jobs, 4);
            for (int i = 0; i < 4; ++i) close_vec("pool.run", outs[(size_t) i].data(), o_vq.data(), H, 1e-4);
        }
        {
            std::vector<float> out((size_t) H + 64, 0.f);
            ExpertJob job;
            job.blob = blob.data();
            job.act = ax.get();
            job.out = out.data();
            job.weight = 1.0f;
            job.slot = 0;
            pool.run_split(&job, 1);
            close_vec("pool.run_split", out.data(), o_vq.data(), H, 1e-3);
        }
        {
            std::vector<float> p0((size_t) H + 64, 0.f), p1((size_t) H + 64, 0.f);
            ExpertJobMulti m;
            m.blob = blob.data();
            m.nt = 2;
            m.act[0] = ax.get();
            m.act[1] = ay.get();
            m.out[0] = p0.data();
            m.out[1] = p1.data();
            pool.run_split_multi(&m, 1);
            close_vec("pool.run_split_multi tok0", p0.data(), o_vq.data(), H, 1e-3);
            close_vec("pool.run_split_multi tok1", p1.data(), o_vy.data(), H, 1e-3);
        }
        // ~ExpertPool joins workers here; a hang would trip the watchdog.
    }
    std::printf("  pool run/shutdown OK\n");
}

}  // namespace

int main() {
    std::atomic<bool> finished{false};
    std::thread watchdog([&finished] {
        for (int i = 0; i < 3000 && !finished.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!finished.load()) {
            std::printf("WATCHDOG: test hung for 300 s\n");
            std::fflush(stdout);
            std::_Exit(3);
        }
    });

    const bool avx512 = cpu_features().usable();
    std::printf("archi_cpu_parity_test (avx512 usable=%d)\n", (int) avx512);

    test_features();
    test_hadamard();
    test_act_quant(avx512);
    test_q8k();
    test_quant_rows(avx512);
    test_bf16();
    test_tq();
    test_expert_and_pool(avx512);

    std::printf("checks=%d failures=%d\n", g_checks, g_fail);
    std::printf(g_fail == 0 ? "PASS\n" : "FAIL\n");
    finished.store(true);
    watchdog.join();
    return g_fail == 0 ? 0 : 1;
}
