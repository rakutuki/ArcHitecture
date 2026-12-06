// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>

#include "kernels/ngram_ple_b70.hpp"

namespace archi::kernels {

class PleTable {
public:
    PleTable();
    ~PleTable();
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;

    bool open(const std::string& gguf_path, std::string& err, const PleIoOptions& io);
    bool issue(const uint32_t* rows16);
    bool collect(float* out2560, std::string& err);
    bool gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err);
    void prefetch_rows(const uint32_t* rows16);
    void wait_prefetches();
    void set_injected_delay_us(double us);

    bool open(const std::string& gguf_path, std::string& err);
    void close();
    bool is_open() const;
    bool locked() const;
    uint64_t rows() const;
    const char* format() const;
    void gather(const uint32_t* rows16, float* out2560) const;
    void read_row(uint32_t row, float* out160) const;
    uint64_t bytes_read() const;
    std::string io_report() const;
    PleIo mode() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}
