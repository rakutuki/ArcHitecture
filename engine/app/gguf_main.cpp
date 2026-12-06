// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/artifact/gguf_reader.hpp"
#include "weights/artifact_cli_b70.hpp"

#ifndef STRATA_GGUF_MAIN_DISABLED
int main(int argc, char** argv) {
    struct Ops {
        bool block_geometry(int type, int& el, int& by) const { return archi::block_geometry(type, el, by); }
        std::string check_architecture(const archi::GgufFile& g) const { return archi::check_architecture(g); }
    };
    return archi_own::artifact_cli_b70::run_gguf_cli<archi::GgufFile>(argc, argv, Ops{});
}
#endif
