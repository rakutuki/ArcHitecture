// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once
// Line protocol of the vision runner:
//   -> READY
//   <- ENC <image_path> <sve_path>      -> OK <n_tokens> <nx> <ny>   |  ERR <message>
//   <- QUIT (or EOF)                    -> loop ends
// The loop works on abstract streams so it can be tested with string streams.

#include <istream>
#include <ostream>
#include <string>

#include "vision/qwen3vl_encoder_b70.hpp"

namespace archi::vision {

namespace detail {
inline std::string trim_ws(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}
inline std::string one_line(std::string s) {
    for (char& c : s)
        if (c == '\n' || c == '\r') c = ' ';
    return s;
}
} // namespace detail

inline int run_ipc_loop(std::istream& in, std::ostream& out, Qwen3VlEncoder& enc, int min_tokens, int max_tokens) {
    out << "READY\n" << std::flush;
    std::string line;
    while (std::getline(in, line)) {
        line = detail::trim_ws(line);
        if (line.empty()) continue;
        if (line == "QUIT") break;
        if (line.compare(0, 4, "ENC ") == 0) {
            const std::string rest = detail::trim_ws(line.substr(4));
            const size_t sp = rest.find_last_of(" \t");
            if (sp == std::string::npos) {
                out << "ERR usage: ENC <image> <sve>\n" << std::flush;
                continue;
            }
            const std::string img_path = detail::trim_ws(rest.substr(0, sp));
            const std::string sve_path = detail::trim_ws(rest.substr(sp + 1));
            try {
                RgbImage img;
                std::string err;
                VisionEncodeResult res;
                if (!load_image_file(img_path, img, err) || !enc.encode_rgb(img, min_tokens, max_tokens, res, err) ||
                    !write_sve_file(sve_path, res, err)) {
                    out << "ERR " << detail::one_line(err) << "\n" << std::flush;
                    continue;
                }
                out << "OK " << res.n_tokens << ' ' << res.nx << ' ' << res.ny << "\n" << std::flush;
            } catch (const std::exception& ex) {
                out << "ERR " << detail::one_line(ex.what()) << "\n" << std::flush;
            }
            continue;
        }
        out << "ERR unknown command\n" << std::flush;
    }
    return 0;
}

} // namespace archi::vision
