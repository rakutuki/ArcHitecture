// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/hadamard.hpp"
#include "kernels/hadamard_cpu_b70.hpp"

namespace archi::kernels::cpu {
namespace {
HadamardSpec g_spec;
}

const HadamardSpec& hadamard_spec() { return g_spec; }
void hadamard_set(HadamardSpec h) { g_spec = std::move(h); }

const float* hadamard_signs(int width) { return archi_own::hadamard_b70::signs_of(g_spec, width); }

bool hadamard_parse(const std::string& path, int64_t n_layers, HadamardSpec& h, std::string& err) {
    return archi_own::hadamard_b70::parse(path, n_layers, h, err);
}

void hadamard_rotate(float* x, int n, int block, const float* signs) {
    archi_own::hadamard_b70::rotate(x, n, block, signs);
}

}
