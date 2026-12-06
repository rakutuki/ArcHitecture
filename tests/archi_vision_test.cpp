// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Unit tests of the pure-CPU vision runner (geometry, resize, RoPE, linear layers, attention, WIC decode,
// synthetic mmproj end to end, line protocol).

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "vision/vision_ipc_server_b70.hpp"
#include "vision/vision_synth_mmproj_b70.hpp"

using namespace archi::vision;

static int g_fail = 0, g_checks = 0;
#define CHECK(cond, ...)                                                                   \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            ++g_fail;                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s  ", __FILE__, __LINE__, #cond);          \
            std::fprintf(stderr, "" __VA_ARGS__);                                          \
            std::fprintf(stderr, "\n");                                                    \
        }                                                                                  \
    } while (0)

namespace fs = std::filesystem;

static std::string tmp_path(const std::string& stem, const std::string& ext) {
    static int counter = 0;
    std::error_code ec;
    const auto t = std::chrono::steady_clock::now().time_since_epoch().count();
    return (fs::temp_directory_path(ec) / (stem + "_" + std::to_string((long long)t) + "_" + std::to_string(counter++) + ext)).string();
}

struct TmpFile {
    std::string path;
    explicit TmpFile(std::string p) : path(std::move(p)) {}
    ~TmpFile() {
        std::error_code ec;
        fs::remove(path, ec);
    }
};

// ---- 1. calc_smart_resize --------------------------------------------------------------------------------------
static void test_smart_resize() {
    const int mn = 8 * 1024, mx = 4096 * 1024;
    auto eq = [&](int w, int h, int ew, int eh) {
        const auto r = calc_smart_resize(w, h, 32, mn, mx);
        CHECK(r.first == ew && r.second == eh, "%dx%d -> %dx%d (want %dx%d)", w, h, r.first, r.second, ew, eh);
    };
    eq(1, 1, 96, 96);
    eq(32, 32, 96, 96);
    eq(224, 224, 224, 224);
    eq(512, 384, 512, 384);
    eq(1920, 1080, 1920, 1088);
    eq(4000, 3000, 2336, 1760);
    eq(10, 1000, 32, 992);
    eq(1000, 10, 992, 32);
    const int mx2 = 1024 * 1024;
    const auto r = calc_smart_resize(4000, 3000, 32, mn, mx2);
    CHECK(r.first == 1152 && r.second == 864, "got %dx%d", r.first, r.second);
    for (int w : {1, 7, 33, 100, 640, 1919, 4000, 9000})
        for (int h : {1, 5, 31, 97, 480, 1081, 3000, 12000}) {
            const auto a = calc_smart_resize(w, h, 32, mn, mx2);
            CHECK(a.first % 32 == 0 && a.second % 32 == 0 && a.first >= 32 && a.second >= 32, "align %dx%d", w, h);
            CHECK((int64_t)a.first * a.second <= (int64_t)mx2 || (a.first == 32 || a.second == 32), "max %dx%d", w, h);
        }
}

// ---- 2. resize ---------------------------------------------------------------------------------------------------
static RgbImage make_img(int w, int h, const std::function<void(int, int, uint8_t*)>& f) {
    RgbImage im;
    im.width = w;
    im.height = h;
    im.rgb.resize((size_t)w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) f(x, y, &im.rgb[((size_t)y * w + x) * 3]);
    return im;
}

static void test_resize() {
    // solid colour invariance, up and down
    const RgbImage solid = make_img(100, 60, [](int, int, uint8_t* p) { p[0] = 200; p[1] = 17; p[2] = 255; });
    for (auto tw_th : {std::pair<int, int>{64, 64}, {300, 300}, {50, 30}, {100, 60}}) {
        const RgbImage o = resize_bicubic_pad_ceil(solid, tw_th.first, tw_th.second);
        bool all = o.width == tw_th.first && o.height == tw_th.second;
        const double sc = std::min((double)tw_th.first / 100, (double)tw_th.second / 60);
        const int nw = std::min((int)std::ceil(100 * sc), tw_th.first), nh = std::min((int)std::ceil(60 * sc), tw_th.second);
        const int ox = (tw_th.first - nw) / 2, oy = (tw_th.second - nh) / 2;
        for (int y = 0; y < o.height && all; ++y)
            for (int x = 0; x < o.width; ++x) {
                const uint8_t* p = &o.rgb[((size_t)y * o.width + x) * 3];
                const bool inside = x >= ox && x < ox + nw && y >= oy && y < oy + nh;
                const bool good = inside ? (p[0] == 200 && p[1] == 17 && p[2] == 255) : (p[0] == 0 && p[1] == 0 && p[2] == 0);
                if (!good) {
                    all = false;
                    break;
                }
            }
        CHECK(all, "solid/pad to %dx%d", tw_th.first, tw_th.second);
    }
    // PAD_CEIL geometry: 100x50 -> 64x64 keeps 64x32 centred (16 black rows top and bottom)
    {
        const RgbImage im = make_img(100, 50, [](int, int, uint8_t* p) { p[0] = p[1] = p[2] = 128; });
        const RgbImage o = resize_bicubic_pad_ceil(im, 64, 64);
        CHECK(o.rgb[(15 * 64 + 10) * 3] == 0 && o.rgb[(16 * 64 + 10) * 3] == 128 && o.rgb[(47 * 64 + 10) * 3] == 128 &&
                  o.rgb[(48 * 64 + 10) * 3] == 0,
              "pad rows");
    }
    // identity size is returned unchanged
    {
        const RgbImage im = make_img(32, 32, [](int x, int y, uint8_t* p) { p[0] = (uint8_t)(x * 8); p[1] = (uint8_t)(y * 8); p[2] = (uint8_t)(x ^ y); });
        const RgbImage o = resize_bicubic_pad_ceil(im, 32, 32);
        CHECK(o.rgb == im.rgb, "identity");
    }
    // mirror symmetry (horizontal) and transposed symmetry (vertical)
    for (auto sz : {std::pair<int, int>{64, 32}, {64, 128}, {37, 37}}) {
        const RgbImage im = make_img(64, 64, [](int x, int y, uint8_t* p) {
            const int xm = std::min(x, 63 - x), ym = std::min(y, 63 - y);
            p[0] = (uint8_t)((xm * 37 + ym * 11) & 0xFF);
            p[1] = (uint8_t)((xm * xm + ym) & 0xFF);
            p[2] = (uint8_t)((xm * 5 + ym * ym) & 0xFF);
        });
        const RgbImage o = resize_bicubic_pad_ceil(im, sz.first, sz.second);
        bool sym = true;
        for (int y = 0; y < o.height; ++y)
            for (int x = 0; x < o.width / 2; ++x)
                for (int c = 0; c < 3; ++c)
                    if (o.rgb[((size_t)y * o.width + x) * 3 + c] != o.rgb[((size_t)y * o.width + (o.width - 1 - x)) * 3 + c]) sym = false;
        for (int y = 0; y < o.height / 2; ++y)
            for (int x = 0; x < o.width; ++x)
                for (int c = 0; c < 3; ++c)
                    if (o.rgb[((size_t)y * o.width + x) * 3 + c] != o.rgb[((size_t)(o.height - 1 - y) * o.width + x) * 3 + c]) sym = false;
        CHECK(sym, "symmetry %dx%d", sz.first, sz.second);
    }
    // clamping: a hard 0 / 255 edge keeps both extremes after 4x upsampling and never wraps
    {
        const RgbImage im = make_img(8, 8, [](int x, int, uint8_t* p) { p[0] = p[1] = p[2] = (uint8_t)(x < 4 ? 0 : 255); });
        const RgbImage o = resize_bicubic_pad_ceil(im, 32, 32);
        bool mono_ok = o.rgb[0] == 0 && o.rgb[31 * 3] == 255;
        int lo = 255, hi = 0;
        for (size_t i = 0; i < o.rgb.size(); ++i) {
            lo = std::min<int>(lo, o.rgb[i]);
            hi = std::max<int>(hi, o.rgb[i]);
        }
        CHECK(mono_ok && lo == 0 && hi == 255, "clamp lo=%d hi=%d", lo, hi);
        // overshoot region next to the edge must be clamped, not wrapped
        bool wrap = false;
        for (int x = 8; x < 24; ++x) {
            const int v = o.rgb[(size_t)(4 * 32 + x) * 3];
            if (x < 14 && v > 40 && v < 215 && x < 12) wrap = true; // far from the edge: still saturated
        }
        CHECK(!wrap, "no wrap-around far from the edge");
    }
    // normalisation
    {
        const RgbImage im = make_img(2, 1, [](int x, int, uint8_t* p) { p[0] = (uint8_t)(x ? 255 : 0); p[1] = 51; p[2] = 255; });
        const float mean[3] = {0.5f, 0.25f, 0.5f}, sd[3] = {0.5f, 0.5f, 0.25f};
        const auto n = normalize_rgb_planar(im, mean, sd);
        CHECK(n.size() == 6 && std::fabs(n[0] - (-1.0f)) < 1e-6f && std::fabs(n[1] - 1.0f) < 1e-6f &&
                  std::fabs(n[2] - (0.2f - 0.25f) / 0.5f) < 1e-6f && std::fabs(n[4] - 2.0f) < 1e-6f,
              "normalise planar");
    }
}

// ---- 3. position embedding interpolation -----------------------------------------------------------------------
static void test_pos_interp() {
    const int D = 5;
    {
        const int N = 48;
        std::vector<float> pe((size_t)N * N * D);
        synth::Lcg r(7);
        for (auto& v : pe) v = r.uniform();
        std::vector<float> o;
        interpolate_position_embd(pe.data(), N, D, N, N, o);
        CHECK(o == pe, "48x48 identity");
    }
    const int N = 6;
    std::vector<float> pe((size_t)N * N * D);
    const double a = 0.37, b = -0.21;
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x)
            for (int d = 0; d < D; ++d) pe[((size_t)y * N + x) * D + d] = (float)(a * y + b * x + 0.01 * d);
    for (auto g : {std::pair<int, int>{7, 4}, {13, 9}, {2, 2}, {1, 1}, {6, 3}}) {
        std::vector<float> o;
        interpolate_position_embd(pe.data(), N, D, g.first, g.second, o);
        double maxe = 0;
        for (int y = 0; y < g.second; ++y)
            for (int x = 0; x < g.first; ++x) {
                const double v = g.second > 1 ? y * (double)(N - 1) / (g.second - 1) : 0.0, u = g.first > 1 ? x * (double)(N - 1) / (g.first - 1) : 0.0;
                for (int d = 0; d < D; ++d)
                    maxe = std::max(maxe, std::fabs((double)o[((size_t)y * g.first + x) * D + d] - (a * v + b * u + 0.01 * d)));
            }
        CHECK(maxe < 1e-5, "linear gradient %dx%d err=%g", g.first, g.second, maxe);
        if (g.first > 1 && g.second > 1) {
            const auto at = [&](int y, int x, int d) { return o[((size_t)y * g.first + x) * D + d]; };
            const auto src = [&](int y, int x, int d) { return pe[((size_t)y * N + x) * D + d]; };
            CHECK(at(0, 0, 2) == src(0, 0, 2) && at(0, g.first - 1, 2) == src(0, N - 1, 2) &&
                      at(g.second - 1, 0, 3) == src(N - 1, 0, 3) && at(g.second - 1, g.first - 1, 4) == src(N - 1, N - 1, 4),
                  "corners exact %dx%d", g.first, g.second);
        }
    }
}

// ---- 4. RoPE -----------------------------------------------------------------------------------------------------
static void test_rope() {
    const int d_head = 72, n_pos = 12;
    std::vector<int32_t> py(n_pos), px(n_pos);
    for (int i = 0; i < n_pos; ++i) {
        py[(size_t)i] = (i * 5) % 48;
        px[(size_t)i] = (i * 11 + 3) % 48;
    }
    py[0] = px[0] = 0;
    VisionRopeCache rc;
    CHECK(build_vision_rope_cache(py.data(), px.data(), n_pos, d_head, rc) && rc.n_dims == 36, "cache");
    synth::Lcg r(3);
    double max_abs = 0, max_norm = 0;
    for (int p = 0; p < n_pos; ++p) {
        std::vector<float> v(d_head);
        for (auto& x : v) x = r.uniform();
        const std::vector<float> v0 = v;
        apply_vision_rope_inplace(v.data(), d_head, &rc.cos[(size_t)p * 36], &rc.sin[(size_t)p * 36]);
        double n0 = 0, n1 = 0;
        for (int i = 0; i < d_head; ++i) {
            n0 += (double)v0[(size_t)i] * v0[(size_t)i];
            n1 += (double)v[(size_t)i] * v[(size_t)i];
        }
        max_norm = std::max(max_norm, std::fabs(std::sqrt(n1) - std::sqrt(n0)));
        // FP64 reference
        for (int ic = 0; ic < 36; ++ic) {
            const int sec = 18;
            const double ang = ic < sec ? py[(size_t)p] * std::pow(10000.0, -(double)ic / sec) : px[(size_t)p] * std::pow(10000.0, -(double)(ic - sec) / sec);
            const double c = std::cos(ang), s = std::sin(ang), x0 = v0[(size_t)ic], x1 = v0[(size_t)ic + 36];
            max_abs = std::max(max_abs, std::fabs(x0 * c - x1 * s - v[(size_t)ic]));
            max_abs = std::max(max_abs, std::fabs(x0 * s + x1 * c - v[(size_t)ic + 36]));
        }
        if (p == 0) CHECK(v == v0, "identity at (0,0)");
    }
    CHECK(max_abs < 1e-6, "rope vs fp64 %g", max_abs);
    CHECK(max_norm < 1e-5, "rope norm %g", max_norm);
    CHECK(!build_vision_rope_cache(py.data(), px.data(), n_pos, 70, rc), "d_head must be a multiple of 4");
}

// ---- 5. linear_forward -------------------------------------------------------------------------------------------
static void test_fp16() {
    CHECK(fp16_to_fp32(0x3C00) == 1.0f && fp16_to_fp32(0xC000) == -2.0f && fp16_to_fp32(0x0000) == 0.0f, "basic");
    CHECK(fp16_to_fp32(0x0001) == std::ldexp(1.0f, -24) && fp16_to_fp32(0x0400) == std::ldexp(1.0f, -14), "subnormal / min normal");
    CHECK(fp16_to_fp32(0x7BFF) == 65504.0f && std::isinf(fp16_to_fp32(0x7C00)) && std::isnan(fp16_to_fp32(0x7E00)), "max / inf / nan");
    CHECK(std::signbit(fp16_to_fp32(0x8000)), "negative zero");
    int bad = 0;
    for (uint32_t h = 0; h < 0x10000; ++h) {
        const float f = fp16_to_fp32((uint16_t)h);
        if (std::isnan(f)) continue;
        if (synth::fp32_to_fp16(f) != (uint16_t)h) ++bad;
    }
    CHECK(bad == 0, "fp16 roundtrip mismatches=%d", bad);
}

static std::vector<double> dequant_ref(const std::vector<uint8_t>& d, uint32_t type, size_t n) {
    std::vector<double> o(n);
    if (type == 0) {
        for (size_t i = 0; i < n; ++i) {
            float f;
            std::memcpy(&f, &d[i * 4], 4);
            o[i] = f;
        }
    } else if (type == 1) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, &d[i * 2], 2);
            o[i] = fp16_to_fp32(h);
        }
    } else {
        for (size_t b = 0; b < n / 32; ++b) {
            uint16_t h;
            std::memcpy(&h, &d[b * 34], 2);
            const double sc = fp16_to_fp32(h);
            for (size_t j = 0; j < 32; ++j) o[b * 32 + j] = sc * (int8_t)d[b * 34 + 2 + j];
        }
    }
    return o;
}

// Reference of the on-the-fly Q8_0 activation quantisation (independent of the kernel: std::lround).
static std::vector<double> q8_act_dequant(const float* x, size_t n) {
    std::vector<double> o(n);
    for (size_t b = 0; b < n / 32; ++b) {
        float amax = 0;
        for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = amax > 0 ? 127.0f / amax : 0.0f;
        for (size_t j = 0; j < 32; ++j) {
            long q = std::lround(x[b * 32 + j] * id);
            q = std::max(-127L, std::min(127L, q));
            o[b * 32 + j] = (double)q * (double)d;
        }
    }
    return o;
}

static double cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    return ab / std::sqrt(aa * bb);
}

static void test_vexp() {
    using namespace archi::vision::detail;
    constexpr int W = kVW;
    double max_rel = 0, max_sub = 0;
    bool finite = true;
    long n = 0;
    for (double x0 = -88.0; x0 <= 0.0; x0 += 0.00137) {
        float in[W], out[W];
        for (int i = 0; i < W; ++i) in[i] = (float)std::min(0.0, x0 + i * 0.000071);
        vstore(out, vexp_f32(vload(in)));
        for (int i = 0; i < W; ++i) {
            const double ref = std::exp((double)in[i]);
            finite = finite && std::isfinite(out[i]);
            if (ref >= (double)std::numeric_limits<float>::min()) max_rel = std::max(max_rel, std::fabs(out[i] - ref) / ref);
            else max_sub = std::max(max_sub, std::fabs(out[i] - ref)); // denormal range: the toolchain may flush to 0
            ++n;
        }
    }
    CHECK(finite && max_rel < 1e-5 && max_sub < 1.2e-38, "vexp_f32 vs exp over [-88, 0] (%ld points) max_rel=%g denormal-range abs=%g", n, max_rel, max_sub);
    float in[W], out[W];
    bool ok = true;
    for (float v : {-100.0f, -88.5f, -1e30f, -std::numeric_limits<float>::infinity()}) {
        for (int i = 0; i < W; ++i) in[i] = v;
        vstore(out, vexp_f32(vload(in)));
        for (int i = 0; i < W; ++i) ok = ok && out[i] == 0.0f && !std::isnan(out[i]);
    }
    CHECK(ok, "vexp_f32 below -88 is exactly 0 and not NaN");
    for (int i = 0; i < W; ++i) in[i] = 0.0f;
    vstore(out, vexp_f32(vload(in)));
    CHECK(std::fabs(out[0] - 1.0f) < 1e-6f, "vexp_f32(0) = %g", out[0]);
}

static void test_linear() {
    synth::Lcg r(11);
    for (uint32_t type : {0u, 1u, 8u})
        for (int in_dim : (type == 8 ? std::vector<int>{32, 96, 256} : std::vector<int>{1, 7, 16, 70, 257}))
            for (int n_tok : {1, 3, 4, 7, 8, 13, 16, 67})
                for (int threads : {1, 4}) {
                    const int out_dim = 37;
                    std::vector<float> w((size_t)in_dim * out_dim), x((size_t)n_tok * in_dim), bias(out_dim);
                    for (auto& v : w) v = r.uniform();
                    for (auto& v : x) v = r.uniform() * 2;
                    for (auto& v : bias) v = r.uniform();
                    const auto enc = synth::encode_tensor(w, type);
                    const auto wd = dequant_ref(enc, type, w.size());
                    ThreadPool pool(threads);
                    std::vector<float> y((size_t)n_tok * out_dim);
                    CHECK(linear_forward(pool, enc.data(), (int)type, in_dim, out_dim, x.data(), n_tok, bias.data(), y.data()), "call");
                    double max_rel = 0, max_abs = 0;
                    std::vector<double> y_f32, y_ref;
                    for (int t = 0; t < n_tok; ++t) {
                        // Q8_0 weights see Q8_0-quantised activations (same as the reference engine)
                        const std::vector<double> xd = type == 8 ? q8_act_dequant(&x[(size_t)t * in_dim], (size_t)in_dim) : std::vector<double>();
                        for (int o = 0; o < out_dim; ++o) {
                            double s = bias[(size_t)o], s32 = bias[(size_t)o];
                            for (int i = 0; i < in_dim; ++i) {
                                const double xi = type == 8 ? xd[(size_t)i] : (double)x[(size_t)t * in_dim + i];
                                s += wd[(size_t)o * in_dim + i] * xi;
                                s32 += wd[(size_t)o * in_dim + i] * (double)x[(size_t)t * in_dim + i];
                            }
                            const double yy = y[(size_t)t * out_dim + o];
                            max_rel = std::max(max_rel, std::fabs(s - yy) / (1.0 + std::fabs(s)));
                            max_abs = std::max(max_abs, std::fabs(s - yy));
                            y_ref.push_back(s32);
                            y_f32.push_back(yy);
                        }
                    }
                    if (type == 8) {
                        CHECK(max_abs < 1e-5, "q8xq8 type=8 in=%d tok=%d thr=%d max_abs=%g", in_dim, n_tok, threads, max_abs);
                        const double cs = cosine(y_ref, y_f32);
                        CHECK(cs >= 0.9995, "q8 vs F32 cosine in=%d tok=%d thr=%d cos=%.6f", in_dim, n_tok, threads, cs);
                    } else {
                        CHECK(max_rel < 1e-5, "type=%u in=%d tok=%d thr=%d rel=%g", type, in_dim, n_tok, threads, max_rel);
                    }
                }
    // no bias, unsupported type / geometry
    {
        ThreadPool pool(2);
        std::vector<float> w(64, 1.0f), x(64, 1.0f), y(1);
        CHECK(linear_forward(pool, w.data(), 0, 64, 1, x.data(), 1, nullptr, y.data()) && y[0] == 64.0f, "no bias");
        CHECK(!linear_forward(pool, w.data(), 12, 64, 1, x.data(), 1, nullptr, y.data()), "unsupported type");
        CHECK(!linear_forward(pool, w.data(), 8, 33, 1, x.data(), 1, nullptr, y.data()), "q8 geometry");
    }
    // thread pool: coverage, repeated use, exception propagation
    {
        ThreadPool pool(4);
        std::vector<std::atomic<int>> hits(1000);
        for (auto& h : hits) h = 0;
        for (int rep = 0; rep < 50; ++rep) pool.parallel_for(0, 1000, [&](int64_t i) { hits[(size_t)i]++; });
        bool ok = true;
        for (auto& h : hits) ok = ok && h.load() == 50;
        CHECK(ok, "parallel_for coverage");
        bool threw = false;
        try {
            pool.parallel_for(0, 100, [&](int64_t i) {
                if (i == 57) throw std::runtime_error("boom");
            });
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "exception propagates");
        std::atomic<int> n{0};
        pool.parallel_for(0, 64, [&](int64_t) { n++; });
        CHECK(n == 64, "pool usable after exception");
    }
}

// ---- 6. LayerNorm / GELU / MHSA --------------------------------------------------------------------------------
static void rope_ref(std::vector<double>& v, int d_head, int py, int px) {
    const int n_dims = d_head / 2, sec = d_head / 4;
    for (int ic = 0; ic < n_dims; ++ic) {
        const double ang = ic < sec ? py * std::pow(10000.0, -(double)ic / sec) : px * std::pow(10000.0, -(double)(ic - sec) / sec);
        const double c = std::cos(ang), s = std::sin(ang), x0 = v[(size_t)ic], x1 = v[(size_t)ic + (size_t)n_dims];
        v[(size_t)ic] = x0 * c - x1 * s;
        v[(size_t)ic + (size_t)n_dims] = x0 * s + x1 * c;
    }
}

static void test_ln_gelu_mhsa() {
    synth::Lcg r(5);
    ThreadPool pool(4);
    {
        const int rows = 9, dim = 70;
        std::vector<float> x((size_t)rows * dim), w(dim), b(dim), y((size_t)rows * dim);
        for (auto& v : x) v = r.uniform() * 3 + 0.5f;
        for (auto& v : w) v = r.uniform();
        for (auto& v : b) v = r.uniform();
        layer_norm_rows(pool, x.data(), w.data(), b.data(), y.data(), rows, dim, 1e-6f);
        double me = 0;
        for (int i = 0; i < rows; ++i) {
            double s = 0, s2 = 0;
            for (int d = 0; d < dim; ++d) s += x[(size_t)i * dim + d];
            s /= dim;
            for (int d = 0; d < dim; ++d) s2 += (x[(size_t)i * dim + d] - s) * (x[(size_t)i * dim + d] - s);
            s2 /= dim;
            for (int d = 0; d < dim; ++d)
                me = std::max(me, std::fabs((x[(size_t)i * dim + d] - s) / std::sqrt(s2 + 1e-6) * w[(size_t)d] + b[(size_t)d] - y[(size_t)i * dim + d]));
        }
        CHECK(me < 1e-5, "layer norm %g", me);
        std::vector<float> z = x;
        layer_norm_rows(pool, z.data(), w.data(), b.data(), z.data(), rows, dim, 1e-6f);
        CHECK(z == y, "layer norm in place");
    }
    {
        std::vector<float> x(10000), ref(10000);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (float)(((int)i % 2001 - 1000) * 0.01);
        for (size_t i = 0; i < x.size(); ++i) {
            const double v = x[i];
            ref[i] = (float)(0.5 * v * (1.0 + std::tanh(0.7978845608028654 * v * (1.0 + 0.044715 * v * v))));
        }
        gelu_tanh_inplace(pool, x.data(), (int64_t)x.size());
        double me = 0;
        for (size_t i = 0; i < x.size(); ++i) me = std::max(me, (double)std::fabs(x[i] - ref[i]));
        CHECK(me < 1e-5, "gelu %g", me);
    }
    for (int d_head : {16, 72, 128})
        for (int n_pos : {4, 16, 73, 130, 256})
            for (bool use_rope : {false, true}) {
                const int n_head = 3, n_embd = n_head * d_head;
                std::vector<float> qkv((size_t)n_pos * 3 * n_embd);
                for (auto& v : qkv) v = r.uniform() * 1.5f;
                std::vector<int32_t> py((size_t)n_pos), px((size_t)n_pos);
                for (int p = 0; p < n_pos; ++p) {
                    py[(size_t)p] = p / 7;
                    px[(size_t)p] = p % 7;
                }
                VisionRopeCache rc;
                build_vision_rope_cache(py.data(), px.data(), n_pos, d_head, rc);
                std::vector<float> out((size_t)n_pos * n_embd), scratch;
                CHECK(mhsa_full_forward(pool, qkv.data(), n_pos, n_head, d_head, use_rope ? &rc : nullptr, out.data(), scratch), "call");
                double me = 0;
                for (int h = 0; h < n_head; ++h) {
                    std::vector<std::vector<double>> Q((size_t)n_pos), K((size_t)n_pos), V((size_t)n_pos);
                    for (int p = 0; p < n_pos; ++p) {
                        const float* src = &qkv[(size_t)p * 3 * n_embd];
                        Q[(size_t)p].assign(src + h * d_head, src + (h + 1) * d_head);
                        K[(size_t)p].assign(src + n_embd + h * d_head, src + n_embd + (h + 1) * d_head);
                        V[(size_t)p].assign(src + 2 * n_embd + h * d_head, src + 2 * n_embd + (h + 1) * d_head);
                        if (use_rope) {
                            rope_ref(Q[(size_t)p], d_head, py[(size_t)p], px[(size_t)p]);
                            rope_ref(K[(size_t)p], d_head, py[(size_t)p], px[(size_t)p]);
                        }
                    }
                    for (int i = 0; i < n_pos; ++i) {
                        std::vector<double> s((size_t)n_pos);
                        double m = -1e300;
                        for (int j = 0; j < n_pos; ++j) {
                            double a = 0;
                            for (int d = 0; d < d_head; ++d) a += Q[(size_t)i][(size_t)d] * K[(size_t)j][(size_t)d];
                            s[(size_t)j] = a / std::sqrt((double)d_head);
                            m = std::max(m, s[(size_t)j]);
                        }
                        double l = 0;
                        for (int j = 0; j < n_pos; ++j) l += (s[(size_t)j] = std::exp(s[(size_t)j] - m));
                        for (int d = 0; d < d_head; ++d) {
                            double a = 0;
                            for (int j = 0; j < n_pos; ++j) a += s[(size_t)j] * V[(size_t)j][(size_t)d];
                            me = std::max(me, std::fabs(a / l - out[(size_t)i * n_embd + (size_t)h * d_head + (size_t)d]));
                        }
                    }
                }
                CHECK(me < 1e-5, "mhsa d_head=%d n_pos=%d rope=%d err=%g", d_head, n_pos, (int)use_rope, me);
            }
}

// ---- 7. WIC decode ------------------------------------------------------------------------------------------------
static uint32_t crc32_of(const uint8_t* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

static void be32(std::vector<uint8_t>& v, uint32_t x) {
    for (int s = 24; s >= 0; s -= 8) v.push_back((uint8_t)(x >> s));
}

static void png_chunk(std::vector<uint8_t>& out, const char* type, const std::vector<uint8_t>& data) {
    be32(out, (uint32_t)data.size());
    std::vector<uint8_t> td(type, type + 4);
    td.insert(td.end(), data.begin(), data.end());
    out.insert(out.end(), td.begin(), td.end());
    be32(out, crc32_of(td.data(), td.size()));
}

// 8-bit RGBA PNG with stored (uncompressed) deflate blocks.
static std::vector<uint8_t> make_png_rgba(int w, int h, const std::vector<uint8_t>& rgba) {
    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::vector<uint8_t> ihdr;
    be32(ihdr, (uint32_t)w);
    be32(ihdr, (uint32_t)h);
    ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});
    png_chunk(out, "IHDR", ihdr);
    std::vector<uint8_t> raw;
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), rgba.begin() + (size_t)y * w * 4, rgba.begin() + (size_t)(y + 1) * w * 4);
    }
    std::vector<uint8_t> z = {0x78, 0x01};
    for (size_t pos = 0; pos < raw.size() || pos == 0;) {
        const size_t n = std::min<size_t>(65535, raw.size() - pos);
        const bool last = pos + n >= raw.size();
        z.push_back(last ? 1 : 0);
        z.push_back((uint8_t)(n & 0xFF));
        z.push_back((uint8_t)(n >> 8));
        z.push_back((uint8_t)(~n & 0xFF));
        z.push_back((uint8_t)((~n >> 8) & 0xFF));
        z.insert(z.end(), raw.begin() + (long)pos, raw.begin() + (long)(pos + n));
        pos += n;
        if (last) break;
    }
    uint32_t a = 1, b = 0;
    for (uint8_t c : raw) {
        a = (a + c) % 65521u;
        b = (b + a) % 65521u;
    }
    be32(z, (b << 16) | a);
    png_chunk(out, "IDAT", z);
    png_chunk(out, "IEND", {});
    return out;
}

static std::vector<uint8_t> make_bmp24(int w, int h, const std::vector<uint8_t>& rgb) {
    const int stride = (w * 3 + 3) / 4 * 4;
    const uint32_t size = 54 + (uint32_t)stride * (uint32_t)h;
    std::vector<uint8_t> o(size, 0);
    auto le32 = [&](size_t at, uint32_t v) { for (int i = 0; i < 4; ++i) o[at + (size_t)i] = (uint8_t)(v >> (8 * i)); };
    o[0] = 'B';
    o[1] = 'M';
    le32(2, size);
    le32(10, 54);
    le32(14, 40);
    le32(18, (uint32_t)w);
    le32(22, (uint32_t)h);
    o[26] = 1;
    o[28] = 24;
    le32(34, (uint32_t)stride * (uint32_t)h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const uint8_t* p = &rgb[((size_t)y * w + x) * 3];
            uint8_t* q = &o[54 + (size_t)(h - 1 - y) * stride + (size_t)x * 3];
            q[0] = p[2];
            q[1] = p[1];
            q[2] = p[0];
        }
    return o;
}

static void test_decode() {
#ifdef _WIN32
    RgbImage im;
    std::string err;
    // 1x1 transparent pixel: the RGB channels must survive alpha = 0
    {
        const auto png = make_png_rgba(1, 1, {10, 20, 30, 0});
        CHECK(decode_image_memory(png.data(), png.size(), im, err), "%s", err.c_str());
        CHECK(im.width == 1 && im.height == 1 && im.rgb.size() == 3 && im.rgb[0] == 10 && im.rgb[1] == 20 && im.rgb[2] == 30,
              "transparent rgb = %d %d %d", im.rgb.empty() ? -1 : im.rgb[0], im.rgb.size() > 2 ? im.rgb[1] : -1, im.rgb.size() > 2 ? im.rgb[2] : -1);
    }
    // 7x5 RGBA PNG with translucent pixels
    {
        const int W = 7, H = 5;
        std::vector<uint8_t> rgba((size_t)W * H * 4);
        for (size_t i = 0; i < (size_t)W * H; ++i) {
            rgba[i * 4 + 0] = (uint8_t)(i * 7);
            rgba[i * 4 + 1] = (uint8_t)(255 - i * 3);
            rgba[i * 4 + 2] = (uint8_t)(i * i);
            rgba[i * 4 + 3] = (uint8_t)(i % 3 == 0 ? 0 : (i % 3 == 1 ? 128 : 255));
        }
        const auto png = make_png_rgba(W, H, rgba);
        CHECK(decode_image_memory(png.data(), png.size(), im, err), "%s", err.c_str());
        bool same = im.width == W && im.height == H && im.rgb.size() == (size_t)W * H * 3;
        for (size_t i = 0; same && i < (size_t)W * H; ++i)
            for (int c = 0; c < 3; ++c) same = same && im.rgb[i * 3 + (size_t)c] == rgba[i * 4 + (size_t)c];
        CHECK(same, "png 7x5 rgb exact");
        TmpFile f(tmp_path("archi_vision_png", ".png"));
        {
            std::ofstream o(f.path, std::ios::binary);
            o.write((const char*)png.data(), (std::streamsize)png.size());
        }
        RgbImage im2;
        CHECK(load_image_file(f.path, im2, err) && im2.rgb == im.rgb && im2.width == W, "file decode == memory decode");
    }
    // 5x3 BMP (row padding)
    {
        const int W = 5, H = 3;
        std::vector<uint8_t> rgb((size_t)W * H * 3);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = (uint8_t)(i * 17 + 3);
        const auto bmp = make_bmp24(W, H, rgb);
        CHECK(decode_image_memory(bmp.data(), bmp.size(), im, err), "%s", err.c_str());
        CHECK(im.width == W && im.height == H && im.rgb == rgb, "bmp exact");
        TmpFile f(tmp_path("archi_vision_bmp", ".bmp"));
        {
            std::ofstream o(f.path, std::ios::binary);
            o.write((const char*)bmp.data(), (std::streamsize)bmp.size());
        }
        CHECK(load_image_file(f.path, im, err) && im.rgb == rgb, "bmp file");
    }
    // failures never throw / crash
    {
        const std::vector<uint8_t> junk(200, 0xAB);
        CHECK(!decode_image_memory(junk.data(), junk.size(), im, err) && !err.empty() && im.rgb.empty(), "junk");
        auto png = make_png_rgba(4, 4, std::vector<uint8_t>(64, 200));
        png.resize(33); // signature + IHDR only: the pixel data is missing
        CHECK(!decode_image_memory(png.data(), png.size(), im, err) && im.rgb.empty(), "png without pixel data");
        png.resize(20); // cut inside IHDR
        CHECK(!decode_image_memory(png.data(), png.size(), im, err), "png cut inside the header");
        CHECK(!decode_image_memory(nullptr, 0, im, err), "empty buffer");
        CHECK(!load_image_file(tmp_path("archi_vision_missing", ".png"), im, err) && !err.empty(), "missing file");
        CHECK(!load_image_file("", im, err), "empty path");
        TmpFile f(tmp_path("archi_vision_bad", ".png"));
        {
            std::ofstream o(f.path, std::ios::binary);
            o.write("not an image", 12);
        }
        CHECK(!load_image_file(f.path, im, err), "corrupt file");
    }
#else
    RgbImage im;
    std::string err;
    CHECK(!load_image_file("x", im, err) && !err.empty(), "non-windows stub");
#endif
}

// ---- 8. synthetic mmproj end to end ---------------------------------------------------------------------------
struct RefTensor {
    std::vector<double> v;
    std::vector<uint64_t> shape;
    uint32_t type = 0;
};

static RefTensor ref_load(const archi::weights::GgufFile& g, const std::string& name) {
    const auto* t = g.find(name);
    RefTensor r;
    if (!t) return r;
    r.shape = t->shape;
    r.type = t->type;
    const size_t n = (size_t)t->elements();
    const size_t bytes = (size_t)archi::weights::tensor_payload_bytes(*t);
    std::vector<uint8_t> raw(g.tensor_data(*t), g.tensor_data(*t) + bytes);
    r.v = dequant_ref(raw, t->type, n);
    return r;
}

// q8act: Q8_0 weights are multiplied with Q8_0-quantised activations (what the kernels / the reference engine do);
// false = plain F32 activations (used for the cosine check).
static bool g_ref_q8act = true;
static std::vector<double> ref_linear(const std::vector<double>& x, int64_t n_tok, const RefTensor& w, const RefTensor& b) {
    const int64_t in = (int64_t)w.shape[0], out = (int64_t)w.shape[1];
    std::vector<double> y((size_t)(n_tok * out));
    for (int64_t t = 0; t < n_tok; ++t) {
        std::vector<double> xr(x.begin() + (size_t)(t * in), x.begin() + (size_t)((t + 1) * in));
        if (g_ref_q8act && w.type == 8) {
            std::vector<float> xf(xr.begin(), xr.end()); // the kernels see float activations
            xr = q8_act_dequant(xf.data(), xf.size());
        }
        for (int64_t o = 0; o < out; ++o) {
            double s = b.v[(size_t)o];
            for (int64_t i = 0; i < in; ++i) s += w.v[(size_t)(o * in + i)] * xr[(size_t)i];
            y[(size_t)(t * out + o)] = s;
        }
    }
    return y;
}

static void ref_ln(std::vector<double>& x, int64_t rows, int64_t dim, const RefTensor& w, const RefTensor& b) {
    for (int64_t r = 0; r < rows; ++r) {
        double m = 0, v = 0;
        for (int64_t d = 0; d < dim; ++d) m += x[(size_t)(r * dim + d)];
        m /= (double)dim;
        for (int64_t d = 0; d < dim; ++d) v += (x[(size_t)(r * dim + d)] - m) * (x[(size_t)(r * dim + d)] - m);
        v /= (double)dim;
        for (int64_t d = 0; d < dim; ++d)
            x[(size_t)(r * dim + d)] = (x[(size_t)(r * dim + d)] - m) / std::sqrt(v + 1e-6) * w.v[(size_t)d] + b.v[(size_t)d];
    }
}

static double ref_gelu(double v) { return 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * v * (1.0 + 0.044715 * v * v))); }

static std::vector<double> reference_encode(const std::string& mm_path, const RgbImage& img, int min_tokens, int max_tokens,
                                            const synth::SynthConfig& c, int& n_tokens_out) {
    archi::weights::GgufFile g(mm_path);
    const int align = c.patch * c.merge;
    const auto [W, H] = calc_smart_resize(img.width, img.height, align, min_tokens * align * align, max_tokens * align * align);
    const RgbImage rs = resize_bicubic_pad_ceil(img, W, H);
    const float mean[3] = {0.5f, 0.5f, 0.5f}, sd[3] = {0.5f, 0.5f, 0.5f};
    const std::vector<float> plane = normalize_rgb_planar(rs, mean, sd);
    const int P = c.patch, gw = W / P, gh = H / P, n_pos = gw * gh, E = c.n_embd, d_head = E / c.n_head;
    // macroblock ordered positions
    std::vector<int> py, px;
    for (int by = 0; by < gh; by += 2)
        for (int bx = 0; bx < gw; bx += 2)
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    py.push_back(by + dy);
                    px.push_back(bx + dx);
                }
    const RefTensor pw0 = ref_load(g, "v.patch_embd.weight"), pw1 = ref_load(g, "v.patch_embd.weight.1"), pb = ref_load(g, "v.patch_embd.bias");
    const RefTensor pos = ref_load(g, "v.position_embd.weight");
    const int N = (int)std::lround(std::sqrt((double)pos.shape[1]));
    std::vector<double> h((size_t)n_pos * E);
    for (int p = 0; p < n_pos; ++p) {
        std::vector<double> patch((size_t)3 * P * P);
        for (int ch = 0; ch < 3; ++ch)
            for (int ky = 0; ky < P; ++ky)
                for (int kx = 0; kx < P; ++kx)
                    patch[(size_t)((ch * P + ky) * P + kx)] = plane[(size_t)((ch * H + py[(size_t)p] * P + ky) * W + px[(size_t)p] * P + kx)];
        // bilinear position
        const double v = gh > 1 ? py[(size_t)p] * (double)(N - 1) / (gh - 1) : 0.0, u = gw > 1 ? px[(size_t)p] * (double)(N - 1) / (gw - 1) : 0.0;
        const int y0 = (int)std::floor(v), x0 = (int)std::floor(u), y1 = std::min(y0 + 1, N - 1), x1 = std::min(x0 + 1, N - 1);
        const double fy = v - y0, fx = u - x0;
        for (int e = 0; e < E; ++e) {
            double s = pb.v[(size_t)e];
            for (size_t i = 0; i < patch.size(); ++i) s += (pw0.v[(size_t)e * patch.size() + i] + pw1.v[(size_t)e * patch.size() + i]) * patch[i];
            auto pe = [&](int yy, int xx) { return pos.v[((size_t)yy * N + xx) * E + e]; };
            s += (1 - fy) * ((1 - fx) * pe(y0, x0) + fx * pe(y0, x1)) + fy * ((1 - fx) * pe(y1, x0) + fx * pe(y1, x1));
            h[(size_t)p * E + e] = s;
        }
    }
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        std::vector<double> x = h;
        ref_ln(x, n_pos, E, ref_load(g, b + "ln1.weight"), ref_load(g, b + "ln1.bias"));
        const std::vector<double> qkv = ref_linear(x, n_pos, ref_load(g, b + "attn_qkv.weight"), ref_load(g, b + "attn_qkv.bias"));
        std::vector<double> att((size_t)n_pos * E);
        for (int hd = 0; hd < c.n_head; ++hd) {
            std::vector<std::vector<double>> Q((size_t)n_pos), K((size_t)n_pos), V((size_t)n_pos);
            for (int p = 0; p < n_pos; ++p) {
                const double* s = &qkv[(size_t)p * 3 * E];
                Q[(size_t)p].assign(s + hd * d_head, s + (hd + 1) * d_head);
                K[(size_t)p].assign(s + E + hd * d_head, s + E + (hd + 1) * d_head);
                V[(size_t)p].assign(s + 2 * E + hd * d_head, s + 2 * E + (hd + 1) * d_head);
                rope_ref(Q[(size_t)p], d_head, py[(size_t)p], px[(size_t)p]);
                rope_ref(K[(size_t)p], d_head, py[(size_t)p], px[(size_t)p]);
            }
            for (int i = 0; i < n_pos; ++i) {
                std::vector<double> sc((size_t)n_pos);
                double m = -1e300;
                for (int j = 0; j < n_pos; ++j) {
                    double a = 0;
                    for (int d = 0; d < d_head; ++d) a += Q[(size_t)i][(size_t)d] * K[(size_t)j][(size_t)d];
                    sc[(size_t)j] = a / std::sqrt((double)d_head);
                    m = std::max(m, sc[(size_t)j]);
                }
                double lsum = 0;
                for (int j = 0; j < n_pos; ++j) lsum += (sc[(size_t)j] = std::exp(sc[(size_t)j] - m));
                for (int d = 0; d < d_head; ++d) {
                    double a = 0;
                    for (int j = 0; j < n_pos; ++j) a += sc[(size_t)j] * V[(size_t)j][(size_t)d];
                    att[(size_t)i * E + (size_t)hd * d_head + (size_t)d] = a / lsum;
                }
            }
        }
        const std::vector<double> ao = ref_linear(att, n_pos, ref_load(g, b + "attn_out.weight"), ref_load(g, b + "attn_out.bias"));
        for (size_t i = 0; i < h.size(); ++i) h[i] += ao[i];
        x = h;
        ref_ln(x, n_pos, E, ref_load(g, b + "ln2.weight"), ref_load(g, b + "ln2.bias"));
        std::vector<double> up = ref_linear(x, n_pos, ref_load(g, b + "ffn_up.weight"), ref_load(g, b + "ffn_up.bias"));
        for (auto& v2 : up) v2 = ref_gelu(v2);
        const std::vector<double> dn = ref_linear(up, n_pos, ref_load(g, b + "ffn_down.weight"), ref_load(g, b + "ffn_down.bias"));
        for (size_t i = 0; i < h.size(); ++i) h[i] += dn[i];
    }
    ref_ln(h, n_pos, E, ref_load(g, "v.post_ln.weight"), ref_load(g, "v.post_ln.bias"));
    const int n_tok = n_pos / (c.merge * c.merge);
    n_tokens_out = n_tok;
    std::vector<double> m0 = ref_linear(h, n_tok, ref_load(g, "mm.0.weight"), ref_load(g, "mm.0.bias"));
    for (auto& v2 : m0) v2 = ref_gelu(v2);
    return ref_linear(m0, n_tok, ref_load(g, "mm.2.weight"), ref_load(g, "mm.2.bias"));
}

static RgbImage synthetic_photo(int w, int h) {
    return make_img(w, h, [](int x, int y, uint8_t* p) {
        p[0] = (uint8_t)((x * 3 + y) & 0xFF);
        p[1] = (uint8_t)((x * x + y * 5) & 0xFF);
        p[2] = (uint8_t)(((x ^ y) * 9) & 0xFF);
    });
}

static void test_encoder_end_to_end() {
    synth::SynthConfig cfg;
    TmpFile mm(tmp_path("archi_vision_mmproj", ".gguf"));
    CHECK(synth::write_file(mm.path, synth::build_mmproj_gguf(cfg)), "write mmproj");
    for (int threads : {1, 4}) {
        Qwen3VlEncoder enc(threads);
        std::string err;
        CHECK(enc.load(mm.path, err), "%s", err.c_str());
        CHECK(enc.projection_dim() == cfg.proj && enc.n_embd() == cfg.n_embd && enc.n_layers() == cfg.n_layer, "metadata");
        for (auto sz : {std::pair<int, int>{100, 70}, {64, 64}, {200, 40}}) {
            const RgbImage img = synthetic_photo(sz.first, sz.second);
            VisionEncodeResult res;
            CHECK(enc.encode_rgb(img, 4, 64, res, err), "%s", err.c_str());
            int n_tok = 0;
            g_ref_q8act = true;
            const std::vector<double> ref = reference_encode(mm.path, img, 4, 64, cfg, n_tok);
            g_ref_q8act = false;
            int n_tok32 = 0;
            const std::vector<double> ref32 = reference_encode(mm.path, img, 4, 64, cfg, n_tok32);
            g_ref_q8act = true;
            CHECK(res.n_tokens == n_tok && res.n_tokens == res.nx * res.ny && res.n_embd == cfg.proj &&
                      res.embeddings.size() == ref.size(),
                  "geometry %dx%d: %d tokens (ref %d)", sz.first, sz.second, res.n_tokens, n_tok);
            double me = 0;
            for (size_t i = 0; i < ref.size() && i < res.embeddings.size(); ++i) me = std::max(me, std::fabs(ref[i] - res.embeddings[i]));
            const std::vector<double> got(res.embeddings.begin(), res.embeddings.end());
            size_t n_over = 0;
            for (size_t i = 0; i < ref.size() && i < got.size(); ++i) n_over += std::fabs(ref[i] - got[i]) >= 1e-4;
            // Exact up to float-vs-double rounding.  A Q8_0 rounding boundary can flip one activation in one tier (the
            // float accumulation order differs per SIMD tier) which shifts a whole token by ~1e-3; accept that
            // single-flip signature (tiny max_abs, cosine ~ 1) but nothing coarser.
            const double cs_q8 = cosine(ref, got);
            CHECK(me < 1e-4 || (me < 2e-2 && cs_q8 >= 0.99998), "encoder vs fp64 Q8xQ8 reference %dx%d thr=%d max_abs=%g over=%zu/%zu cos=%.9f", sz.first, sz.second, threads, me, n_over, ref.size(), cs_q8);
            const double cs = cosine(ref32, got);
            CHECK(n_tok32 == n_tok && cs >= 0.999, "encoder vs fp64 F32 reference %dx%d thr=%d cosine=%.6f", sz.first, sz.second, threads, cs);
            // .sve round trip
            if (sz.first == 100) {
                TmpFile sve(tmp_path("archi_vision_out", ".sve"));
                CHECK(write_sve_file(sve.path, res, err), "%s", err.c_str());
                std::ifstream in(sve.path, std::ios::binary);
                int32_t hdr[5] = {0};
                in.read((char*)hdr, 20);
                std::vector<float> back(res.embeddings.size());
                in.read((char*)back.data(), (std::streamsize)(back.size() * 4));
                CHECK(in && hdr[0] == 0x31455653 && std::memcmp(hdr, "SVE1", 4) == 0 && hdr[1] == res.n_tokens && hdr[2] == res.nx &&
                          hdr[3] == res.ny && hdr[4] == res.n_embd && back == res.embeddings,
                      ".sve");
                CHECK(fs::file_size(sve.path) == 20 + res.embeddings.size() * 4, ".sve size");
            }
        }
    }
    // invalid inputs
    {
        Qwen3VlEncoder enc(1);
        std::string err;
        VisionEncodeResult res;
        CHECK(!enc.encode_rgb(synthetic_photo(8, 8), 4, 64, res, err), "unloaded encoder");
        CHECK(!enc.load(tmp_path("archi_vision_nofile", ".gguf"), err) && !err.empty(), "missing mmproj");
        CHECK(enc.load(mm.path, err), "%s", err.c_str());
        RgbImage bad;
        bad.width = 4;
        bad.height = 4;
        CHECK(!enc.encode_rgb(bad, 4, 64, res, err), "inconsistent image");
        // truncated GGUF: payload bounds check must reject, not crash
        auto bytes = synth::build_mmproj_gguf(cfg);
        bytes.resize(bytes.size() - 4096);
        TmpFile tr(tmp_path("archi_vision_trunc", ".gguf"));
        CHECK(synth::write_file(tr.path, bytes), "write truncated");
        Qwen3VlEncoder enc2(1);
        CHECK(!enc2.load(tr.path, err), "truncated mmproj rejected");
        // wrong projector
        bytes = synth::build_mmproj_gguf(cfg);
        const char* key = "qwen3vl_merger";
        for (size_t i = 0; i + std::strlen(key) < bytes.size(); ++i)
            if (std::memcmp(&bytes[i], key, std::strlen(key)) == 0) {
                bytes[i] = 'X';
                break;
            }
        TmpFile wp(tmp_path("archi_vision_wrongproj", ".gguf"));
        CHECK(synth::write_file(wp.path, bytes), "write wrong projector");
        CHECK(!enc2.load(wp.path, err) && err.find("projector") != std::string::npos, "wrong projector rejected: %s", err.c_str());
    }
    // text-model embedding check
    {
        std::string err;
        std::vector<uint8_t> b;
        synth::GgufWriter w;
        w.u32(0x46554747u);
        w.u32(3);
        w.u64(0);
        w.u64(2);
        w.str("general.architecture");
        w.u32(8);
        w.str("toylm");
        w.str("toylm.embedding_length");
        w.u32(4);
        w.u32(48);
        TmpFile tm(tmp_path("archi_vision_text", ".gguf"));
        CHECK(synth::write_file(tm.path, w.buf), "write text model");
        CHECK(verify_text_model_embd(tm.path, 48, err), "%s", err.c_str());
        CHECK(!verify_text_model_embd(tm.path, 2560, err) && !err.empty(), "mismatch detected");
        CHECK(!verify_text_model_embd(tmp_path("archi_vision_nomodel", ".gguf"), 48, err), "missing model");
    }
}

// ---- 9. IPC loop -----------------------------------------------------------------------------------------------
static void test_ipc() {
    synth::SynthConfig cfg;
    TmpFile mm(tmp_path("archi_vision_ipc_mm", ".gguf"));
    CHECK(synth::write_file(mm.path, synth::build_mmproj_gguf(cfg)), "write mmproj");
    Qwen3VlEncoder enc(2);
    std::string err;
    CHECK(enc.load(mm.path, err), "%s", err.c_str());
    // empty / unknown / EOF handling does not need an image decoder
    {
        std::istringstream in("bogus\nENC onlyone\n\n");
        std::ostringstream out;
        CHECK(run_ipc_loop(in, out, enc, 4, 64) == 0, "rc");
        CHECK(out.str() == "READY\nERR unknown command\nERR usage: ENC <image> <sve>\n", "got '%s'", out.str().c_str());
    }
#ifdef _WIN32
    const int W = 100, H = 70;
    const RgbImage photo = synthetic_photo(W, H);
    TmpFile img(tmp_path("archi_vision_ipc_img", ".bmp"));
    {
        const auto bmp = make_bmp24(W, H, photo.rgb);
        std::ofstream o(img.path, std::ios::binary);
        o.write((const char*)bmp.data(), (std::streamsize)bmp.size());
    }
    TmpFile sve1(tmp_path("archi_vision_ipc_a", ".sve")), sve2(tmp_path("archi_vision_ipc_b", ".sve"));
    const std::string missing = tmp_path("archi_vision_ipc_missing", ".bmp");
    std::istringstream in("ENC " + img.path + " " + sve1.path + "\nENC " + missing + " " + sve2.path + "\nENC " + img.path + " " +
                          sve2.path + "\nQUIT\nENC " + img.path + " " + sve1.path + "\n");
    std::ostringstream out;
    CHECK(run_ipc_loop(in, out, enc, 4, 64) == 0, "rc");
    std::istringstream lines(out.str());
    std::string l0, l1, l2, l3, l4;
    std::getline(lines, l0);
    std::getline(lines, l1);
    std::getline(lines, l2);
    std::getline(lines, l3);
    CHECK(!std::getline(lines, l4), "nothing after QUIT");
    CHECK(l0 == "READY" && l1 == "OK 6 3 2" && l2.compare(0, 4, "ERR ") == 0 && l3 == "OK 6 3 2", "protocol: [%s] [%s] [%s] [%s]", l0.c_str(), l1.c_str(),
          l2.c_str(), l3.c_str());
    CHECK(fs::exists(sve1.path) && fs::exists(sve2.path) && fs::file_size(sve1.path) == 20 + 6 * (size_t)cfg.proj * 4, "sve files");
#endif
}

int main() {
    test_smart_resize();
    test_resize();
    test_pos_interp();
    test_rope();
    test_fp16();
    test_vexp();
    test_linear();
    test_ln_gelu_mhsa();
    test_decode();
    test_encoder_end_to_end();
    test_ipc();
    std::printf("archi_vision_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
