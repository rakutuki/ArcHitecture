// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace archi::kernels::cpu {

struct HadamardSpec {
    int block = 0;
    std::map<int, std::vector<float>> signs;
    std::vector<uint8_t> roles;
    bool any() const { return block > 0; }
    bool gu(int64_t layer) const { return block > 0 && (roles[(size_t) layer] & 3u) != 0; }
    bool down(int64_t layer) const { return block > 0 && (roles[(size_t) layer] & 4u) != 0; }
};

bool hadamard_parse(const std::string& path, int64_t n_layers, HadamardSpec& h, std::string& err);

const HadamardSpec& hadamard_spec();
void hadamard_set(HadamardSpec h);

const float* hadamard_signs(int width);

void hadamard_rotate(float* x, int n, int block, const float* signs);

}
