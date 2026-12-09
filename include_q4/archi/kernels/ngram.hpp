// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// include_q4/archi/kernels/ngram.hpp - Wave 3b (Package B3): the Q4 (Qwen4-35B-A3B) override of include/archi/kernels/ngram.hpp.
//
// With `-I include_q4` ahead of `-I include`, every `#include "archi/kernels/ngram.hpp"` lands here.  The original (NOT modified)
// pulls in kernels/ngram_ple_b70.hpp (n_embd 2560, 160-value PLE rows, 320,001,536 table rows).  This header pulls in
// own/q4/kernels/ngram_ple_q4.hpp instead (n_embd 2048, 128-value rows, 160,003,584 rows, 72-byte IQ4_NL rows) and re-exports its
// `archi::kernels::q4` symbols into `archi::kernels`, so the engine's unchanged code (`archi::kernels::PleConsts`, `PleTable`,
// `ngram_rows`, `NG_N_EMBD`, ...) compiles against the Q4 geometry.
//
// DO NOT include this header and kernels/ngram_ple_b70.hpp in one translation unit: both would declare `archi::kernels::PleConsts`
// (the Q4 header keeps its own namespace for exactly that reason; the re-export below is the one place the two meet).
//
// PleTable is the original's declaration plus the three Q4 additions (set_consts / consts / consts_from_metadata).  Its members are
// defined by own/q4/runtime/ngram_table_q4.cpp (the Q4 counterpart of engine/ngram/ngram.cpp, which is NOT modified: a Q4 build
// compiles the Q4 file in its place).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "../../../own/q4/kernels/ngram_ple_q4.hpp"

namespace archi::kernels {

// ---- geometry constants (Q4 values: 2048 / 128 / 160,003,584 / 72) ----
using q4::NG_N_EMBD;
using q4::PLE_HEAD_DIM;
using q4::NGRAM_SIZE;
using q4::HEADS_PER_NGRAM;
using q4::PLE_N_HEADS;
using q4::PLE_CONV_KERNEL;
using q4::PLE_EOS_TOKEN_ID;
using q4::NG_HC;
using q4::NG_HC_DIM;
using q4::NG_HIST;
using q4::TOKEN_NULL;
using q4::NG_RMS_EPS;
using q4::PLE_TABLE_ROWS;
using q4::PLE_ROW_BYTES;
using q4::PLE_ROW_BYTES_FP8;
using q4::PLE_ROW_BYTES_Q5_1;
using q4::PLE_ROW_BYTES_Q8_0;
using q4::PLE_ROW_BYTES_BF16;
using q4::PLE_ROW_BYTES_MAX;
using q4::PLE_ROWS_PAD_MAX;

// ---- types ----
using q4::PleFormat;
using q4::PleFormatInfo;
using q4::PleConsts;
using q4::PleIo;
using q4::PleIoOptions;

// ---- functions ----
using q4::ple_artifact_consts;
using q4::ple_consts_validate;
using q4::ple_consts_from_gguf;
using q4::ngram_mixed;
using q4::ngram_rows;
using q4::iq4nl_code;
using q4::iq4nl_dequant_row;
using q4::fp8_e4m3_dequant_row;
using q4::bf16_dequant_row;
using q4::kPleFormatCount;
using q4::ple_formats;
using q4::ple_format_count;
using q4::ple_format_info;
using q4::ple_format_for_type;
using q4::ple_format_list;

#if defined(ARCHI_NGRAM_PLE_WITH_TABLE)
using q4::PleTableCore;
#endif

class PleTable {
public:
    PleTable();
    ~PleTable();
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;

    bool open(const std::string& gguf_path, std::string& err, const PleIoOptions& io);
    bool issue(const uint32_t* rows16);
    bool collect(float* out2048, std::string& err);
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
    void gather(const uint32_t* rows16, float* out2048) const;
    void read_row(uint32_t row, float* out128) const;
    uint64_t bytes_read() const;
    std::string io_report() const;
    PleIo mode() const;

    // ---- Q4 additions ----
    /// Injects the hash constants (read from the model shard's metadata by ple_consts_from_gguf: the table shard of a split
    /// keeps the tensor, not the keys).  Forwards to PleTableCore::set_consts: validated against the table's rows when it is
    /// open (false + `err` when they fail), kept across close()/open().  Call it before open().
    bool set_consts(const PleConsts& c, std::string* err = nullptr);
    const PleConsts& consts() const;
    /// true: the constants came from GGUF metadata (open() or set_consts), false: the artifact defaults.
    bool consts_from_metadata() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace archi::kernels
