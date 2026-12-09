// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/hadamard_cpu_b70.hpp - Hadamard-folded experts, CPU side (hadamard.txt parser, FWHT rotation).
//
// The format and the transform are described in include/strata/kernels/cpu/hadamard.hpp.  This header is
// independent of strata/: the spec struct is a template parameter (`Spec` needs `block`, `signs`, `roles`), so
// the engine's HadamardSpec and this header's own HadamardSpecB70 (used by the host tests) both go through it.
// The arithmetic is the engine's, operation for operation (0 ULP).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::hadamard_b70 {

/// The same fields as strata::kernels::cpu::HadamardSpec.
struct HadamardSpecB70 {
    int block = 0;                              ///< 0: no Hadamard-folded experts
    std::map<int, std::vector<float>> signs;    ///< width -> +1/-1 per input value
    std::vector<uint8_t> roles;                 ///< per layer: bit 0 gate, bit 1 up, bit 2 down
    bool any() const { return block > 0; }
    bool gu(int64_t layer) const { return block > 0 && (roles[(size_t) layer] & 3u) != 0; }
    bool down(int64_t layer) const { return block > 0 && (roles[(size_t) layer] & 4u) != 0; }
};

/// The sign vector of `width`, or nullptr (identity signs).
template <class Spec>
inline const float* signs_of(const Spec& spec, int width) {
    const auto it = spec.signs.find(width);
    return it == spec.signs.end() ? nullptr : it->second.data();
}

/// Parses `path` (hadamard.txt) for a model of `n_layers` layers.  False with a reason in `err` when it is malformed.
template <class Spec>
inline bool parse(const std::string& path, int64_t n_layers, Spec& h, std::string& err) {
    std::ifstream in(path);
    if (!in) { err = "cannot read " + path; return false; }
    h = Spec{};
    h.roles.assign((size_t) n_layers, 0);
    std::vector<uint8_t> seen((size_t) n_layers, 0);
    std::string line;
    bool versioned = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            // canonical "# architec hadamard v1" (v1.2.0) or the legacy "# strata hadamard v1"
            static const char tag[] = "# architec hadamard v", legacy_tag[] = "# strata hadamard v";
            const bool canon = line.compare(0, sizeof tag - 1, tag) == 0;
            const bool legacy = !canon && line.compare(0, sizeof legacy_tag - 1, legacy_tag) == 0;
            if (canon || legacy) {
                if (std::atoi(line.c_str() + (canon ? sizeof tag : sizeof legacy_tag) - 1) != 1) {
                    err = path + ": an unknown hadamard.txt version (this engine reads v1)";
                    return false;
                }
                versioned = true;
            }
            continue;
        }
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "block") {
            long long b = 0;
            if (!(ss >> b) || b < 2 || b > 4096 || (b & (b - 1)) != 0 || h.block) {
                err = path + ": a bad or repeated block line: " + line;
                return false;
            }
            h.block = (int) b;
        } else if (key == "signs") {
            long long w = 0;
            if (!(ss >> w) || w <= 0 || w > (1 << 20) || h.signs.count((int) w)) {
                err = path + ": a bad or repeated signs line";
                return false;
            }
            std::vector<float> v((size_t) w);
            for (auto& x : v) {
                int s = 0;
                if (!(ss >> s) || (s != 1 && s != -1)) { err = path + ": sign values must be +1 or -1"; return false; }
                x = (float) s;
            }
            std::string extra;
            if (ss >> extra) { err = path + ": a signs line longer than its width"; return false; }
            h.signs.emplace((int) w, std::move(v));
        } else if (key == "layer") {
            long long l = -1;
            int g = -1, u = -1, d = -1;
            if (!(ss >> l >> g >> u >> d) || l < 0 || l >= n_layers || (g | u | d) & ~1 || seen[(size_t) l]) {
                err = path + ": a bad or repeated layer line: " + line;
                return false;
            }
            if (g != u) {   // gate and up read one activation: a transform for one of them only is not runnable
                err = path + ": layer " + std::to_string(l) + " folds only one of gate/up";
                return false;
            }
            seen[(size_t) l] = 1;
            h.roles[(size_t) l] = (uint8_t) (g | (u << 1) | (d << 2));
        } else {
            err = path + ": an unknown line: " + line;
            return false;
        }
    }
    if (!versioned || h.block == 0) { err = path + ": no version header or no block line"; return false; }
    for (const auto& [w, v] : h.signs)
        if (w % h.block) { err = path + ": sign width " + std::to_string(w) + " is not whole blocks"; return false; }
    return true;
}

/// In place: x[i] *= signs[i] (when signs is not null), then each block of `block` values -> H_block x / sqrt(block)
/// by the fast Walsh-Hadamard transform in natural (Sylvester) order.  `n` must be a multiple of `block`.
inline void rotate(float* x, int n, int block, const float* signs) {
    if (signs)
        for (int i = 0; i < n; ++i) x[i] *= signs[i];
    const float scale = 1.0f / std::sqrt((float) block);
    for (int b0 = 0; b0 < n; b0 += block) {
        float* v = x + b0;
        for (int len = 1; len < block; len <<= 1)
            for (int i = 0; i < block; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const float a = v[j], c = v[j + len];
                    v[j] = a + c;
                    v[j + len] = a - c;
                }
        for (int i = 0; i < block; ++i) v[i] *= scale;
    }
}

}  // namespace archi_own::hadamard_b70
