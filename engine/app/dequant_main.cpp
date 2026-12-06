// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/artifact/dequant.hpp"
#include "weights/artifact_cli_b70.hpp"

#ifdef STRATA_DEQUANT_SELFTEST
int main(int argc, char** argv) {
    namespace ad = archi_own::artifact_dequant_b70;
    struct Ops {
        ad::BlockDequantFn q2_0_fn = &archi::dequantize_q2_0;
        ad::BlockScaleFn q2_0_scale = [](const uint8_t* blk) { return archi::fp16_to_fp32(archi::read_u16(blk)); };
        ad::CrossCheckDispatch dispatch() const {
            return ad::CrossCheckDispatch{&archi::dequantize_q5_0, &archi::dequantize_q3_K, &archi::dequantize_q4_K, &archi::dequantize_q5_K,
                                          &archi::dequantize_q6_K, &archi::dequantize_iq4_nl, &archi::dequantize_iq4_xs};
        }
    };
    return archi_own::artifact_cli_b70::run_dequant_cli<archi::GgufFile>(argc, argv, Ops{});
}
#endif
