// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "artifact_dequant_b70.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::artifact_cli_b70 {

namespace ad = archi_own::artifact_dequant_b70;

template <class GgufFileT, class OpsT>
inline int run_dequant_cli(int argc, char** argv, const OpsT& ops) {
    if (argc < 2) {
        std::printf("usage: dequant <file.gguf>\n");
        return 2;
    }
    try {
        GgufFileT g(argv[1]);
        int checked = 0, bad = 0;
        const ad::BlockDequantFn q2_0_fn = ops.q2_0_fn;
        const ad::BlockScaleFn q2_0_scale = ops.q2_0_scale;
        for (const auto& t : g.tensors()) {
            if (t.type != ad::kTypeQ2_0) continue;
            if (checked >= ad::kMaxSpotCheckQ2_0Tensors) break;
            const uint8_t* base = g.tensor_data(t);
            const uint64_t nblocks = t.elements() / static_cast<uint64_t>(ad::kQ2_0BlockElems);
            ad::check_q2_0_tensor_window(
                base, nblocks, ad::kCrossCheckWindowBlocks, q2_0_fn, q2_0_scale, bad,
                [&t](uint64_t b, int j, float v, float d) {
                    std::printf("  VIOLATION %s block %llu elem %d: v=%g d=%g\n", t.name.c_str(),
                                static_cast<unsigned long long>(b), j, v, d);
                });
            if (checked == 0) {
                const ad::WindowChecksum cs = ad::compute_window_checksum(
                    base, nblocks, ad::kCrossCheckWindowBlocks, ad::kQ2_0BlockBytes, ad::kQ2_0BlockElems, q2_0_fn);
                std::printf("  CHECKSUM %s sum=%.10g sumabs=%.10g\n", t.name.c_str(), cs.sum, cs.sumabs);
            }
            ++checked;
        }
        const ad::CrossCheckDispatch dispatch = ops.dispatch();
        for (const auto& t : g.tensors()) {
            if (!ad::is_crosscheck_type(t.type)) continue;
            const ad::CrossCheckWindowResult res =
                ad::run_crosscheck_window(g.tensor_data(t), t.elements(), t.type, dispatch);
            std::printf("  CHECKSUM %s %s sum=%.10g sumabs=%.10g\n", t.type_name(), t.name.c_str(),
                        res.checksum.sum, res.checksum.sumabs);
            std::printf("  REF first8:");
            for (int j = 0; j < 8; ++j) std::printf(" %.6g", res.ref_first8[j]);
            std::printf("\n");
            if (ad::crosscheck_should_stop(t.type)) break;
        }
        std::printf("%s\n  Q2_0 tensors spot-checked: %d\n  symbolic invariant violations: %d -> %s\n",
                    argv[1], checked, bad, bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
}

template <class GgufFileT, class OpsT>
inline int run_gguf_cli(int argc, char** argv, const OpsT& ops) {
    const ad::GgufCliArgs cli = ad::parse_gguf_cli_args(argc, argv);
    if (!cli.valid) {
        std::printf("usage: gguf_reader <file.gguf> [--check]\n");
        return 2;
    }
    try {
        GgufFileT g(cli.path);
        std::printf("%s\n", cli.path);
        std::printf("  version %u  tensors %zu  metadata %zu  data_start %llu  size %llu\n", g.version(),
                    g.tensors().size(), g.metadata().size(), static_cast<unsigned long long>(g.data_start()),
                    static_cast<unsigned long long>(g.file_size()));
        if (cli.check) {
            size_t n_blk = 0;
            std::vector<ad::TensorLayoutSpan> spans;
            spans.reserve(g.tensors().size());
            for (const auto& t : g.tensors()) {
                if (ad::is_block_tensor_name(t.name)) ++n_blk;
                spans.push_back(ad::TensorLayoutSpan{t.offset, t.elements(), t.type});
            }
            std::printf("  blk.* tensors %zu  globals %zu\n", n_blk, g.tensors().size() - n_blk);
            std::printf("  Q2_0 %llu  BF16 %llu  F32 %llu\n",
                        static_cast<unsigned long long>(g.count_type("Q2_0")),
                        static_cast<unsigned long long>(g.count_type("BF16")),
                        static_cast<unsigned long long>(g.count_type("F32")));
            const ad::GeometryBracketReport report = ad::validate_geometry_brackets(
                std::move(spans), g.data_start(), g.file_size(),
                [&ops](int type, int& el, int& by) { return ops.block_geometry(type, el, by); });
            std::printf("  geometry bracket: %zu out of range, %zu types unknown\n",
                        report.out_of_range, report.unknown_types);
            const std::string err = ops.check_architecture(g);
            std::printf("  architecture guard: %s\n", err.empty() ? "PASS" : ("FAIL - " + err).c_str());
            if (report.out_of_range) return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
}

} // namespace archi_own::artifact_cli_b70
