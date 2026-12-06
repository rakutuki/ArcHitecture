// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once
// Image decode (Windows Imaging Component), smart-resize geometry, Pillow-compatible bicubic resize with
// PAD_CEIL padding, and planar normalisation for the pure-CPU vision runner.  Header-only.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#endif

namespace archi::vision {

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // RGB, 3 bytes per pixel, row-major
};

// ---- smart-resize geometry -------------------------------------------------------------------------------
inline std::pair<int, int> calc_smart_resize(int in_w, int in_h, int align_size, int min_pixels, int max_pixels) {
    const int f = std::max(1, align_size);
    auto round_f = [f](double x) { return std::max(f, (int)std::lround(x / f) * f); };
    auto floor_f = [f](double x) { return std::max(f, (int)std::floor(x / f) * f); };
    auto ceil_f = [f](double x) { return std::max(f, (int)std::ceil(x / f) * f); };
    int wb = round_f((double)in_w);
    int hb = round_f((double)in_h);
    if ((int64_t)hb * wb > (int64_t)max_pixels) {
        const double beta = std::sqrt((double)in_h * (double)in_w / (double)max_pixels);
        hb = floor_f((double)in_h / beta);
        wb = floor_f((double)in_w / beta);
    } else if ((int64_t)hb * wb < (int64_t)min_pixels) {
        const double beta = std::sqrt((double)min_pixels / ((double)in_h * (double)in_w));
        hb = ceil_f((double)in_h * beta);
        wb = ceil_f((double)in_w * beta);
    }
    return {wb, hb};
}

// ---- Pillow-compatible two-pass bicubic (Keys a = -0.5, 22-bit fixed point) -------------------------------
namespace detail {

inline double bicubic_kernel(double x) {
    const double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

struct ResampleCoeffs {
    int ksize = 0;
    std::vector<int> xmin, xsize;
    std::vector<int32_t> k; // [out_size * ksize]
};

inline ResampleCoeffs precompute_coeffs(int in_size, int out_size) {
    constexpr int kBits = 22;
    ResampleCoeffs rc;
    const double ratio = (double)in_size / (double)out_size;
    const double filterscale = std::max(1.0, ratio);
    const double support = 2.0 * filterscale;
    rc.ksize = (int)std::ceil(support) * 2 + 1;
    rc.xmin.assign((size_t)out_size, 0);
    rc.xsize.assign((size_t)out_size, 0);
    rc.k.assign((size_t)out_size * (size_t)rc.ksize, 0);
    std::vector<double> w((size_t)rc.ksize);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = ((double)xx + 0.5) * ratio;
        int xmin = std::max(0, (int)(center - support + 0.5));
        int xmax = std::min(in_size, (int)(center + support + 0.5));
        if (xmin >= xmax) {
            xmin = std::min(xmin, in_size - 1);
            xmax = xmin + 1;
        }
        int n = std::min(xmax - xmin, rc.ksize);
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            w[(size_t)i] = bicubic_kernel(((double)(xmin + i) - center + 0.5) / filterscale);
            sum += w[(size_t)i];
        }
        if (sum != 0.0) {
            for (int i = 0; i < n; ++i) w[(size_t)i] /= sum;
        } else {
            for (int i = 0; i < n; ++i) w[(size_t)i] = 0.0;
            w[0] = 1.0;
        }
        rc.xmin[(size_t)xx] = xmin;
        rc.xsize[(size_t)xx] = n;
        for (int i = 0; i < n; ++i)
            rc.k[(size_t)xx * (size_t)rc.ksize + (size_t)i] =
                (int32_t)(w[(size_t)i] * (double)(1 << kBits) + (w[(size_t)i] >= 0 ? 0.5 : -0.5));
    }
    return rc;
}

inline uint8_t clip8(int64_t v) { return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v)); }

} // namespace detail

// Scale to fit inside (target_w x target_h) keeping aspect (ceil), then centre on a zero (black) canvas.
inline RgbImage resize_bicubic_pad_ceil(const RgbImage& src, int target_w, int target_h) {
    RgbImage out;
    out.width = target_w;
    out.height = target_h;
    out.rgb.assign((size_t)target_w * (size_t)target_h * 3, 0);
    if (src.width <= 0 || src.height <= 0 || target_w <= 0 || target_h <= 0) return out;

    const double scale = std::min((double)target_w / src.width, (double)target_h / src.height);
    const int new_w = std::max(1, std::min((int)std::ceil(src.width * scale), target_w));
    const int new_h = std::max(1, std::min((int)std::ceil(src.height * scale), target_h));

    constexpr int kBits = 22;
    // horizontal pass: uint8 -> uint8
    std::vector<uint8_t> tmp;
    const int mid_w = new_w;
    if (src.width == new_w) {
        tmp = src.rgb;
    } else {
        const detail::ResampleCoeffs ch = detail::precompute_coeffs(src.width, new_w);
        tmp.assign((size_t)src.height * (size_t)mid_w * 3, 0);
        for (int y = 0; y < src.height; ++y) {
            const uint8_t* row = &src.rgb[(size_t)y * (size_t)src.width * 3];
            uint8_t* orow = &tmp[(size_t)y * (size_t)mid_w * 3];
            for (int x = 0; x < mid_w; ++x) {
                const int32_t* k = &ch.k[(size_t)x * (size_t)ch.ksize];
                const int x0 = ch.xmin[(size_t)x], n = ch.xsize[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    int64_t acc = (int64_t)1 << (kBits - 1);
                    for (int i = 0; i < n; ++i) acc += (int64_t)row[(size_t)(x0 + i) * 3 + (size_t)c] * k[i];
                    orow[(size_t)x * 3 + (size_t)c] = detail::clip8(acc >> kBits);
                }
            }
        }
    }
    // vertical pass: uint8 -> uint8
    std::vector<uint8_t> res;
    if (src.height == new_h) {
        res = std::move(tmp);
    } else {
        const detail::ResampleCoeffs cv = detail::precompute_coeffs(src.height, new_h);
        res.assign((size_t)new_h * (size_t)mid_w * 3, 0);
        for (int y = 0; y < new_h; ++y) {
            const int32_t* k = &cv.k[(size_t)y * (size_t)cv.ksize];
            const int y0 = cv.xmin[(size_t)y], n = cv.xsize[(size_t)y];
            uint8_t* orow = &res[(size_t)y * (size_t)mid_w * 3];
            for (int x = 0; x < mid_w * 3; ++x) {
                int64_t acc = (int64_t)1 << (kBits - 1);
                for (int i = 0; i < n; ++i) acc += (int64_t)tmp[(size_t)(y0 + i) * (size_t)mid_w * 3 + (size_t)x] * k[i];
                orow[x] = detail::clip8(acc >> kBits);
            }
        }
    }
    if (new_w == target_w && new_h == target_h) {
        out.rgb = std::move(res);
        return out;
    }
    const int ox = (target_w - new_w) / 2, oy = (target_h - new_h) / 2;
    for (int y = 0; y < new_h; ++y)
        std::copy_n(&res[(size_t)y * (size_t)new_w * 3], (size_t)new_w * 3,
                    &out.rgb[((size_t)(y + oy) * (size_t)target_w + (size_t)ox) * 3]);
    return out;
}

// planar [3, H, W]
inline std::vector<float> normalize_rgb_planar(const RgbImage& img, const float mean[3], const float stdv[3]) {
    const size_t W = (size_t)img.width, H = (size_t)img.height;
    std::vector<float> out(3 * H * W);
    for (size_t c = 0; c < 3; ++c)
        for (size_t y = 0; y < H; ++y)
            for (size_t x = 0; x < W; ++x)
                out[(c * H + y) * W + x] = ((float)img.rgb[(y * W + x) * 3 + c] / 255.0f - mean[c]) / stdv[c];
    return out;
}

// ---- decoding ----------------------------------------------------------------------------------------------
#ifdef _WIN32
namespace detail {

class ComGuard {
public:
    ComGuard() {
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        init_ = (hr == S_OK || hr == S_FALSE); // RPC_E_CHANGED_MODE: COM already usable on this thread
    }
    ~ComGuard() {
        if (init_) CoUninitialize();
    }
    ComGuard(const ComGuard&) = delete;
    ComGuard& operator=(const ComGuard&) = delete;

private:
    bool init_ = false;
};

template <class T> class ComPtr {
public:
    ComPtr() = default;
    ~ComPtr() { reset(); }
    ComPtr(const ComPtr&) = delete;
    ComPtr& operator=(const ComPtr&) = delete;
    void reset() {
        if (p_) p_->Release();
        p_ = nullptr;
    }
    T** put() {
        reset();
        return &p_;
    }
    T* get() const { return p_; }
    T* operator->() const { return p_; }
    explicit operator bool() const { return p_ != nullptr; }

private:
    T* p_ = nullptr;
};

inline std::string hr_str(HRESULT hr) {
    char b[40];
    std::snprintf(b, sizeof b, "0x%08lX", (unsigned long)hr);
    return b;
}

// GUIDs spelled out locally so that no extra GUID import library is needed.
inline const GUID& wic_factory_clsid() {
    static const GUID g = {0xcacaf262, 0x9370, 0x4615, {0xa1, 0x3b, 0x9f, 0x55, 0x39, 0xda, 0x4c, 0x0a}};
    return g;
}
inline const GUID& wic_factory_iid() {
    static const GUID g = {0xec5ec8a9, 0xc395, 0x4314, {0x9c, 0x77, 0x54, 0xd7, 0xa9, 0x35, 0xff, 0x70}};
    return g;
}
inline const GUID& wic_fmt_rgba() {
    static const GUID g = {0xf5c7ad2d, 0x6a8d, 0x43dd, {0xa7, 0xa8, 0xa2, 0x99, 0x35, 0x26, 0x1a, 0xe9}};
    return g;
}

// Convert frame 0 of a decoder into tightly packed RGB (via 32bppRGBA so RGB survives under alpha = 0).
inline bool decoder_to_rgb(IWICImagingFactory* factory, IWICBitmapDecoder* dec, RgbImage& out, std::string& err) {
    ComPtr<IWICBitmapFrameDecode> frame;
    HRESULT hr = dec->GetFrame(0, frame.put());
    if (FAILED(hr)) {
        err = "image: GetFrame failed " + hr_str(hr);
        return false;
    }
    UINT w = 0, h = 0;
    hr = frame->GetSize(&w, &h);
    if (FAILED(hr) || w == 0 || h == 0) {
        err = "image: empty or unreadable size";
        return false;
    }
    if ((uint64_t)w * (uint64_t)h > (uint64_t)(1u << 28)) {
        err = "image: too large";
        return false;
    }
    ComPtr<IWICFormatConverter> conv;
    hr = factory->CreateFormatConverter(conv.put());
    if (FAILED(hr)) {
        err = "image: CreateFormatConverter failed " + hr_str(hr);
        return false;
    }
    hr = conv->Initialize(frame.get(), wic_fmt_rgba(), WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) {
        err = "image: pixel format conversion failed " + hr_str(hr);
        return false;
    }
    std::vector<uint8_t> rgba((size_t)w * (size_t)h * 4);
    hr = conv->CopyPixels(nullptr, w * 4, (UINT)rgba.size(), rgba.data());
    if (FAILED(hr)) {
        err = "image: CopyPixels failed " + hr_str(hr);
        return false;
    }
    out.width = (int)w;
    out.height = (int)h;
    out.rgb.resize((size_t)w * (size_t)h * 3);
    for (size_t i = 0, n = (size_t)w * (size_t)h; i < n; ++i) {
        out.rgb[i * 3 + 0] = rgba[i * 4 + 0];
        out.rgb[i * 3 + 1] = rgba[i * 4 + 1];
        out.rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    return true;
}

} // namespace detail

inline bool load_image_file(const std::string& path, RgbImage& out, std::string& err) {
    out = RgbImage{};
    if (path.empty()) {
        err = "image: empty path";
        return false;
    }
    const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wn <= 0) {
        err = "image: path is not valid UTF-8";
        return false;
    }
    std::wstring wpath((size_t)wn, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wn);
    detail::ComGuard com;
    detail::ComPtr<IWICImagingFactory> factory;
    HRESULT hr = CoCreateInstance(detail::wic_factory_clsid(), nullptr, CLSCTX_INPROC_SERVER,
                                  detail::wic_factory_iid(), (void**)factory.put());
    if (FAILED(hr)) {
        err = "image: WIC factory unavailable " + detail::hr_str(hr);
        return false;
    }
    detail::ComPtr<IWICBitmapDecoder> dec;
    hr = factory->CreateDecoderFromFilename(wpath.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnLoad, dec.put());
    if (FAILED(hr)) {
        err = "image: cannot decode '" + path + "' " + detail::hr_str(hr);
        return false;
    }
    return detail::decoder_to_rgb(factory.get(), dec.get(), out, err);
}

inline bool decode_image_memory(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    out = RgbImage{};
    if (!data || size == 0 || size > 0xFFFFFFFFull) {
        err = "image: empty buffer";
        return false;
    }
    detail::ComGuard com;
    detail::ComPtr<IWICImagingFactory> factory;
    HRESULT hr = CoCreateInstance(detail::wic_factory_clsid(), nullptr, CLSCTX_INPROC_SERVER,
                                  detail::wic_factory_iid(), (void**)factory.put());
    if (FAILED(hr)) {
        err = "image: WIC factory unavailable " + detail::hr_str(hr);
        return false;
    }
    detail::ComPtr<IWICStream> stream;
    hr = factory->CreateStream(stream.put());
    if (FAILED(hr)) {
        err = "image: CreateStream failed " + detail::hr_str(hr);
        return false;
    }
    hr = stream->InitializeFromMemory(const_cast<BYTE*>(data), (DWORD)size);
    if (FAILED(hr)) {
        err = "image: InitializeFromMemory failed " + detail::hr_str(hr);
        return false;
    }
    detail::ComPtr<IWICBitmapDecoder> dec;
    hr = factory->CreateDecoderFromStream(stream.get(), nullptr, WICDecodeMetadataCacheOnLoad, dec.put());
    if (FAILED(hr)) {
        err = "image: unrecognised or corrupt image data " + detail::hr_str(hr);
        return false;
    }
    return detail::decoder_to_rgb(factory.get(), dec.get(), out, err);
}
#else
inline bool load_image_file(const std::string&, RgbImage& out, std::string& err) {
    out = RgbImage{};
    err = "image: decoding is only implemented on Windows (WIC)";
    return false;
}
inline bool decode_image_memory(const uint8_t*, size_t, RgbImage& out, std::string& err) {
    out = RgbImage{};
    err = "image: decoding is only implemented on Windows (WIC)";
    return false;
}
#endif

} // namespace archi::vision
