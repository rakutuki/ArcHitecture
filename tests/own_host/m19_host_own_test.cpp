// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// tests/m19_host_own_test.cpp - Phase 19 pure-MIT host/backend/adapter unit test suite (Batch 1-4).
#include "m19_batch1_cases.inl"
#include "m19_batch2_cases.inl"
#include "m19_batch3_cases.inl"
#include "m19_batch4_cases.inl"

#include <cstdio>

int main() {
    int passed = 0;
    int failed = 0;
    run_m19_batch1_tests(passed, failed);
    run_m19_batch2_tests(passed, failed);
    run_m19_batch3_tests(passed, failed);
    run_m19_batch4_tests(passed, failed);
    std::printf("m19_host_own_test: passed=%d failed=%d\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
