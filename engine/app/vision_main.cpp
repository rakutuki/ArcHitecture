// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// architec-vision: pure-CPU vision runner (mmproj encoder + line protocol).  No GPU API is linked.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>

#include "vision/vision_ipc_server_b70.hpp"
#if defined(ARCHI_VISION_DISPATCH_LINKED)
#include "vision/vision_dispatch.hpp"
#endif
#include "vision/vision_synth_mmproj_b70.hpp"

namespace {

constexpr const char* kVersion = "architec-vision-core-1.2.0";

// ArcHitecture-H: the CPU kernel tier chosen at run time (avx512 | avxvnni | avx2); stderr only, never part of the protocol.
const char* isa_name() {
#if defined(ARCHI_VISION_DISPATCH_LINKED)
    return archi::vision::active_vision_isa_name();
#else
    return "native";
#endif
}

void usage() {
    std::fprintf(stderr,
                 "usage: architec-vision --mmproj <path> [--model <path>] [--threads N] [--max-tokens N] [--min-tokens N]\n"
                 "                       [--gpu] [--gpu-pci <addr>] [--flash-attn <mode>]\n"
                 "       architec-vision --version | --selftest\n");
}

bool parse_int(const char* s, int lo, int hi, int& out) {
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (!s[0] || *end || v < lo || v > hi) return false;
    out = (int)v;
    return true;
}

int run_selftest() {
    namespace fs = std::filesystem;
    using namespace archi::vision;
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec);
    const std::string tag = std::to_string((unsigned long long)std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string mm = (dir / ("architec_vision_selftest_" + tag + ".gguf")).string();
    const std::string sve = (dir / ("architec_vision_selftest_" + tag + ".sve")).string();
    auto cleanup = [&] {
        std::error_code e2;
        fs::remove(mm, e2);
        fs::remove(sve, e2);
    };
    auto fail = [&](const std::string& why) {
        std::fprintf(stderr, "selftest FAILED: %s\n", why.c_str());
        cleanup();
        return 1;
    };
    synth::SynthConfig cfg;
    if (!synth::write_file(mm, synth::build_mmproj_gguf(cfg))) return fail("cannot write synthetic mmproj");
    Qwen3VlEncoder enc(2);
    std::string err;
    if (!enc.load(mm, err)) return fail(err);
    RgbImage img;
    img.width = 70;
    img.height = 50;
    img.rgb.resize((size_t)img.width * img.height * 3);
    for (size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = (uint8_t)((i * 7 + (i / 3) * 13) & 0xFF);
    VisionEncodeResult res;
    if (!enc.encode_rgb(img, 4, 64, res, err)) return fail(err);
    if (res.n_tokens != res.nx * res.ny || res.n_tokens <= 0 || res.n_embd != cfg.proj) return fail("bad result geometry");
    if (!write_sve_file(sve, res, err)) return fail(err);
    std::FILE* f = std::fopen(sve.c_str(), "rb");
    if (!f) return fail("cannot reopen .sve");
    int32_t hdr[5] = {0};
    std::vector<float> back(res.embeddings.size());
    const bool ok = std::fread(hdr, 4, 5, f) == 5 && std::fread(back.data(), 4, back.size(), f) == back.size();
    std::fclose(f);
    if (!ok || hdr[0] != 0x31455653 || hdr[1] != res.n_tokens || hdr[2] != res.nx || hdr[3] != res.ny || hdr[4] != res.n_embd)
        return fail(".sve header mismatch");
    if (std::memcmp(back.data(), res.embeddings.data(), back.size() * sizeof(float)) != 0) return fail(".sve payload mismatch");
    cleanup();
    std::fprintf(stderr, "architec-vision: selftest isa=%s\n", isa_name());
    std::fputs("ARCHITEC_VISION_SELFTEST_OK\n", stdout);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    using namespace archi::vision;
    std::string mmproj, model;
    int threads = 0, max_tokens = 4096, min_tokens = 8;
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char*& v) {
            if (i + 1 >= argc) return false;
            v = argv[++i];
            return true;
        };
        const char* v = nullptr;
        if (a == "--version") {
            std::printf("%s\n", kVersion);
            return 0;
        } else if (a == "--selftest") {
            selftest = true;
        } else if (a == "--gpu") {
            std::fprintf(stderr, "architec-vision: --gpu accepted for compatibility; running on CPU\n");
        } else if (a == "--gpu-pci" || a == "--flash-attn") {
            if (!val(v)) { usage(); return 2; }
            std::fprintf(stderr, "architec-vision: %s accepted for compatibility; running on CPU\n", a.c_str());
        } else if (a == "--mmproj") {
            if (!val(v)) { usage(); return 2; }
            mmproj = v;
        } else if (a == "--model") {
            if (!val(v)) { usage(); return 2; }
            model = v;
        } else if (a == "--threads") {
            if (!val(v) || !parse_int(v, 1, 256, threads)) { usage(); return 2; }
        } else if (a == "--max-tokens") {
            if (!val(v) || !parse_int(v, 1, 1 << 20, max_tokens)) { usage(); return 2; }
        } else if (a == "--min-tokens") {
            if (!val(v) || !parse_int(v, 1, 1 << 20, min_tokens)) { usage(); return 2; }
        } else {
            std::fprintf(stderr, "architec-vision: unknown argument '%s'\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (selftest) return run_selftest();
    if (mmproj.empty()) {
        usage();
        return 2;
    }
    if (threads <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        threads = (int)std::max(1u, std::min(16u, hc / 2));
    }
    Qwen3VlEncoder enc(threads);
    std::string err;
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!enc.load(mmproj, err)) {
        std::fprintf(stderr, "architec-vision: %s\n", err.c_str());
        return 1;
    }
    if (!model.empty() && !verify_text_model_embd(model, enc.projection_dim(), err)) {
        std::fprintf(stderr, "architec-vision: %s\n", err.c_str());
        return 1;
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::fprintf(stderr, "architec-vision: %s ready in %.3f s (CPU, %d threads, layers=%d, proj_dim=%d, min_tokens=%d, max_tokens=%d)\n",
                 kVersion, load_s, threads, enc.n_layers(), enc.projection_dim(), min_tokens, max_tokens);
    std::fprintf(stderr, "architec-vision: isa=%s\n", isa_name());
    std::fflush(stderr);
    return run_ipc_loop(std::cin, std::cout, enc, min_tokens, max_tokens);
}
