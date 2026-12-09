// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/q4/kernels/ngram_ple_q4.hpp - Wave 3b (Package B1): the Q4 (Qwen4-35B-A3B) PLE n-gram hash, row dequantizers and table reader.
//
// Derived from own/kernels/ngram_ple_b70.hpp (NOT modified).  Same algorithms, Q4 geometry: 128-value rows (4 blocks of 32;
// IQ4_NL row = 72 B), 160,003,584 table rows, n_embd 2048 (16 heads x 128), hc_dim 8192.  Everything lives in
// `archi::kernels::q4`, so this header can coexist with the b70 one in a translation unit.
//
// Added over the b70 header:
//   * ple_artifact_consts(): the Qwen4-35B-A3B hash constants (layer multipliers, 16 head vocab sizes, 16 head offsets);
//   * ple_consts_validate(): offsets are the running sum of the vocab sizes, and the sum fits the table's rows;
//   * ple_consts_from_gguf(): reads qwen4exp.ple.{layer_multipliers,head_vocab_sizes,head_offsets} from a GGUF's metadata
//     (all three present: adopted after validation; none present: the artifact defaults);
//   * PleTableCore::set_consts / consts: the table lives in shard 2 (00002-of-00002) while the metadata is in shard 1, so
//     the caller reads the constants from shard 1 and injects them.  open() also adopts them from the file it opens, when
//     that file carries them.
//
// THE HASH IS THE ONE PLACE IN THIS MODEL WHERE A WRONG BIT IS SILENTLY PLAUSIBLE (see the b70 header for the list of rival
// readings: XOR not sum, `%` not `&`, the EOS cut propagates forward, TOKEN_NULL = -1 tested as `t < 0`, own EOS does not cut).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "../../kernels/b70_float_bits.hpp"
#include "../../weights/dequant_b70.hpp"

namespace archi::kernels::q4 {

// ---- geometry, every value confirmed against the artifact ----
inline constexpr int NG_N_EMBD = 2048;          // n_embd
inline constexpr int PLE_HEAD_DIM = 128;        // embedding_length_per_layer_input
inline constexpr int NGRAM_SIZE = 3;            // ple.ngram_size
inline constexpr int HEADS_PER_NGRAM = 8;       // ple.heads_per_ngram
inline constexpr int PLE_N_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM;   // 16
inline constexpr int PLE_CONV_KERNEL = 4;       // ple.conv_kernel
inline constexpr int32_t PLE_EOS_TOKEN_ID = 248044;
inline constexpr int NG_HC = 4;                 // hyper_connection.count
inline constexpr int NG_HC_DIM = NG_HC * NG_N_EMBD;                      // 8192
inline constexpr int NG_HIST = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE;       // 9
inline constexpr int32_t TOKEN_NULL = -1;       // LLAMA_TOKEN_NULL
inline constexpr float NG_RMS_EPS = 1e-6f;

// The table: [128, 160003584] IQ4_NL.  ne0 = 128 is the FAST axis, so one row is 128 contiguous elements =
// 4 blocks of 32 at 18 bytes = 72 bytes.  The head-slowest flatten then makes 16 rows exactly n_embd = 2048.
inline constexpr uint64_t PLE_TABLE_ROWS = 160003584ull;
inline constexpr int PLE_ROW_BYTES = (PLE_HEAD_DIM / 32) * 18;           // 72: an IQ4_NL row
inline constexpr int PLE_ROW_BYTES_FP8 = PLE_HEAD_DIM;                   // 128: an F8_E4M3 row, one byte a value
inline constexpr int PLE_ROW_BYTES_Q5_1 = (PLE_HEAD_DIM / 32) * 24;     // 96: a Q5_1 row
inline constexpr int PLE_ROW_BYTES_Q8_0 = (PLE_HEAD_DIM / 32) * 34;     // 136: a Q8_0 row
inline constexpr int PLE_ROW_BYTES_BF16 = PLE_HEAD_DIM * 2;             // 256: a BF16 row, two bytes a value
static_assert(PLE_ROW_BYTES == 72 && PLE_ROW_BYTES_FP8 == 128 && PLE_ROW_BYTES_Q5_1 == 96 && PLE_ROW_BYTES_Q8_0 == 136 &&
                  PLE_ROW_BYTES_BF16 == 256 && NG_HC_DIM == 8192 && PLE_N_HEADS * PLE_HEAD_DIM == NG_N_EMBD,
              "Q4 PLE geometry");
inline constexpr int PLE_ROW_BYTES_MAX = PLE_ROW_BYTES_BF16;             // the widest row any format in `ple_formats()` has

/// THE FORMATS OF THE TABLE, ONE ROW EACH.  A table type is one entry in the list (its GGUF type name, the bytes of one
/// 160-value row, how to turn a row into floats) and nothing else: open, format(), the reader's row size, the error string and
/// the buffers' size all read the list, so a new format cannot be in one switch and missing from another.
enum class PleFormat : uint8_t { IQ4_NL, Q5_0, F8_E4M3, Q5_1, Q8_0, Q4_0, BF16 };

// NOLINTNEXTLINE(clang-analyzer-optin.performance.Padding): seven entries, kept in reading order
struct PleFormatInfo {
    PleFormat id;
    const char* name;          ///< what the table's format() returns
    const char* gguf_type;     ///< the table tensor's GGUF type name ("I8" for F8_E4M3: GGUF has no FP8 type)
    uint32_t row_bytes;        ///< bytes of one 160-value row in the file
    bool needs_scale;          ///< the table has one scale in the GGUF metadata (`strata.ple.scale`), F8_E4M3 only
    void (*dequant)(const uint8_t* row, float scale, float* out160);
};

/// The artifact's own hash constants (transcribed from the GGUF dump): `layer_multipliers`, the 16 `head_vocab_sizes` (NOT an
/// arithmetic sequence) and `head_offsets` (their running sum).
struct PleConsts {
    uint64_t mult[NGRAM_SIZE];
    uint64_t vocab[PLE_N_HEADS];
    uint64_t offset[PLE_N_HEADS];
};

/// How the table's rows are read.  `Direct` (default): unbuffered 4 KiB reads from the SSD, so the table never occupies RAM or
/// the OS file cache.  `Mmap`: the memory-mapped A/B arm; it returns the same bytes.  NEVER KEEP THE SHARD MAPPED WHILE READING
/// IT DIRECT: a live section on the same file serializes the unbuffered reads (311 -> 1,575 us per token).
enum class PleIo { Direct, Mmap };

struct PleIoOptions {
    PleIo mode = PleIo::Direct;
    uint32_t max_inflight = 256;     ///< outstanding SSD reads (decode needs 16; a prompt chunk saturates the SSD at 256)
    uint64_t cache_rows = 1u << 20;  ///< bounded row cache, in ROWS: 1,048,576 x 90 B ~ 95 MB (IQ4_NL); 0 disables
    bool io_thread = true;           ///< reads submitted by a worker thread, not the caller
    /// Mmap mode only (`--ple-io ram`): lock the whole mapped table in RAM at open.  Needs RAM for the full table.
    bool lock = false;
    /// Direct mode with the I/O worker only: keep the SSD awake while rows are asked for - one page of the table after this long
    /// without a read (0 = off), until `keepalive_window_s` after the last request for rows.
    double keepalive_ms = 0;
    double keepalive_window_s = 60;
};

/// Rows of table padding the offsets' sum may leave below the table's row count (the table is padded to a 256-row multiple).
inline constexpr uint64_t PLE_ROWS_PAD_MAX = 4096;

/// The Qwen4-35B-A3B hash constants: `layer_multipliers`, the 16 `head_vocab_sizes` and `head_offsets`.
/// NOTE: `head_offsets` is the running sum of `head_vocab_sizes` (offset[0] = 0, offset[i+1] = offset[i] + vocab[i]); the
/// values below satisfy that, and `ple_consts_validate` enforces it.  (The task text listed offset[11..14] as 100001659,
/// 100001912, 100002173, 100002444 - a leading-digit slip: offset[10] = 100001412 + vocab[10] = 110001659, and so on up to
/// the given offset[15] = 150002747, which only the running sum reaches.)  A GGUF that carries the arrays overrides these.
inline PleConsts ple_artifact_consts() {
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
    const uint64_t offset[PLE_N_HEADS] = {
        0,         10000019,  20000098,  30000201,  40000322,  50000461,  60000602,  70000771,
        80000960,  90001183,  100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    return c;
}

/// Consistency of a constants set against a table of `table_rows` rows: every vocab size is non-zero, offset[0] = 0, the
/// offsets are the running sum of the vocab sizes, and the total fits the table with at most PLE_ROWS_PAD_MAX rows of padding.
/// (A hash index is `mixed % vocab[h] + offset[h]`, so the largest index is offset[15] + vocab[15] - 1.)  false: `err` says why.
inline bool ple_consts_validate(const PleConsts& c, uint64_t table_rows, std::string& err) {
    if (c.offset[0] != 0) { err = "PLE head_offsets[0] is not 0"; return false; }
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        if (c.vocab[i] == 0) { err = "PLE head_vocab_sizes[" + std::to_string(i) + "] is 0"; return false; }
        if (i + 1 < PLE_N_HEADS && c.offset[i + 1] != c.offset[i] + c.vocab[i]) {
            err = "PLE head_offsets[" + std::to_string(i + 1) + "] = " + std::to_string(c.offset[i + 1]) +
                  " is not head_offsets[" + std::to_string(i) + "] + head_vocab_sizes[" + std::to_string(i) + "] = " +
                  std::to_string(c.offset[i] + c.vocab[i]);
            return false;
        }
    }
    for (int j = 0; j < NGRAM_SIZE; ++j)
        if (c.mult[j] == 0) { err = "PLE layer_multipliers[" + std::to_string(j) + "] is 0"; return false; }
    const uint64_t total = c.offset[PLE_N_HEADS - 1] + c.vocab[PLE_N_HEADS - 1];
    if (total > table_rows || table_rows - total > PLE_ROWS_PAD_MAX) {
        err = "PLE head vocab sizes sum to " + std::to_string(total) + " rows, the table has " + std::to_string(table_rows);
        return false;
    }
    return true;
}

/// The hash constants from a GGUF's metadata (`File::get(key)` -> a value with `items[i].u`, as the GGUF reader's MetaValue):
///   qwen4exp.ple.layer_multipliers (3), qwen4exp.ple.head_vocab_sizes (16), qwen4exp.ple.head_offsets (16).
/// None of the three present: `out` = ple_artifact_consts(), `*from_meta` = false, true returned (the file simply has no
/// metadata; that is the case for the table shard of a split, which keeps the tensor and not the keys).  Some but not all
/// present, a wrong count, or constants that fail ple_consts_validate against `table_rows`: false, with `err`.
template <class File>
bool ple_consts_from_gguf(const File& f, uint64_t table_rows, PleConsts& out, std::string& err, bool* from_meta = nullptr) {
    if (from_meta != nullptr) *from_meta = false;
    const auto* m = f.get("qwen4exp.ple.layer_multipliers");
    const auto* v = f.get("qwen4exp.ple.head_vocab_sizes");
    const auto* o = f.get("qwen4exp.ple.head_offsets");
    if (m == nullptr && v == nullptr && o == nullptr) {
        out = ple_artifact_consts();
        return true;
    }
    if (m == nullptr || v == nullptr || o == nullptr) {
        err = "PLE metadata is incomplete: qwen4exp.ple.layer_multipliers, head_vocab_sizes and head_offsets must all be present";
        return false;
    }
    if (m->items.size() != (size_t) NGRAM_SIZE || v->items.size() != (size_t) PLE_N_HEADS ||
        o->items.size() != (size_t) PLE_N_HEADS) {
        err = "PLE metadata arrays have the wrong length (want " + std::to_string(NGRAM_SIZE) + " multipliers, " +
              std::to_string(PLE_N_HEADS) + " vocab sizes and offsets)";
        return false;
    }
    PleConsts c{};
    for (int i = 0; i < NGRAM_SIZE; ++i) c.mult[i] = (uint64_t) m->items[(size_t) i].u;
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = (uint64_t) v->items[(size_t) i].u;
        c.offset[i] = (uint64_t) o->items[(size_t) i].u;
    }
    if (!ple_consts_validate(c, table_rows, err)) return false;
    out = c;
    if (from_meta != nullptr) *from_meta = true;
    return true;
}

/// `mixed_n = (ctx[0]*m[0]) ^ (ctx[1]*m[1]) ^ ... ^ (ctx[n-1]*m[n-1])` in uint64.
inline uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it.  Every product wraps
    // mod 2^64, which is what the `(uint64_t)` casts make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

/// The sixteen row indices per token.  tokens (n_tokens,); prev (n_tokens, 2) predecessors OLDEST FIRST, `TOKEN_NULL` where there
/// is none; out (n_tokens, 16) row indices into the PLE table.  The window is built once per token and then only its PREFIXES are
/// used, which is what makes the bigram heads (0..7) and the trigram heads (8..15) agree about the recent history.
inline void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the NEWEST.  Reading
            // index (s-1) instead walks the window backwards, which still produces indices in range and so cannot be caught
            // by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is itself EOS.
            cut = cut || t < 0 || t == PLE_EOS_TOKEN_ID;
            ctx[s] = cut ? PLE_EOS_TOKEN_ID : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

/// The IQ4_NL codebook value of a 4-bit code.  There is NO `-8` in this version of ggml: some releases of dequantize_row_iq4_nl
/// subtract 8 from the codebook value; here they do not, and the difference would shift every one of the 51.2e9 elements.
inline int iq4nl_code(int code) { return archi::weights::kvalues_iq4nl[code & 15]; }

/// One 90-byte row -> 160 floats: `value = cb[code] * d`.  THE NIBBLE ORDER IS SPLIT-HALF, NOT INTERLEAVED: byte j carries
/// elements j and j+16 - NOT 2j and 2j+1, which produces a perfectly plausible embedding of the wrong 160 values.
inline void iq4nl_dequant_row(const uint8_t* row, float* out160) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) archi::weights::kvalues_iq4nl[qs[j] & 0x0F];
            out160[b * 32 + j + 16] = d * (float) archi::weights::kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

namespace ple_detail {
// x * 2^exp for exp in [-6, +8] (the e4m3 range used here), exact at the bit level: builds the power of two
// directly from its IEEE-754 exponent field, so no std::ldexp (no __imp_ldexpf CRT import) is needed.
inline float pow2_scale(float x, int exp) noexcept {
    const uint32_t bits = static_cast<uint32_t>(127 + exp) << 23;
    float p;
    std::memcpy(&p, &bits, sizeof(p));
    return x * p;
}
struct Fp8Table {
    float v[256];
    Fp8Table() noexcept {
        for (int x = 0; x < 256; ++x) {
            const int s = x >> 7, e = (x >> 3) & 15, m = x & 7;
            float f;
            if (e == 15 && m == 7) f = 0.0f;                     // NaN in e4m3fn; never in a real table, read as 0
            else if (e == 0) f = pow2_scale((float) m / 8.0f, -6);
            else f = pow2_scale(1.0f + (float) m / 8.0f, e - 7);
            v[x] = s ? -f : f;
        }
    }
};
inline const Fp8Table& fp8_table() {
    static const Fp8Table t;
    return t;
}
template <void (*Block)(const uint8_t*, float*), int BlockBytes>
void dequant_blocks(const uint8_t* row, float /*scale*/, float* out160) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) Block(row + (size_t) b * BlockBytes, out160 + (size_t) b * 32);
}
}  // namespace ple_detail

/// One FP8 row -> 160 floats: each byte an E4M3 value (the "fn" variant: no infinities, 0x7F/0xFF are NaN), times the table's one
/// scale (a table as the Flash-Next checkpoint ships it, kept byte for byte by tools/ple_fp8_pack.py).
inline void fp8_e4m3_dequant_row(const uint8_t* row, float scale, float* out160) {
    const ple_detail::Fp8Table& t = ple_detail::fp8_table();
    for (int j = 0; j < PLE_HEAD_DIM; ++j) out160[j] = t.v[row[j]] * scale;
}

/// One BF16 row -> 160 floats, EXACTLY: bfloat16 is the top half of a float32, so this is a shift and a copy with no rounding
/// anywhere; there is no scale.  Bytes are assembled little-endian explicitly, so this is the same on a big-endian host.
inline void bf16_dequant_row(const uint8_t* row, float* out160) {
    for (int j = 0; j < PLE_HEAD_DIM; ++j) {
        const uint32_t bits = (uint32_t) row[(size_t) 2 * j] | ((uint32_t) row[(size_t) 2 * j + 1] << 8);
        const uint32_t wide = bits << 16;
        float v;
        std::memcpy(&v, &wide, sizeof v);
        out160[j] = v;
    }
}

namespace ple_detail {
inline void dequant_iq4_nl(const uint8_t* row, float, float* out160) { iq4nl_dequant_row(row, out160); }
inline void dequant_fp8(const uint8_t* row, float scale, float* out160) { fp8_e4m3_dequant_row(row, scale, out160); }
inline void dequant_bf16(const uint8_t* row, float, float* out160) { bf16_dequant_row(row, out160); }
inline const PleFormatInfo* format_table() {
    static const PleFormatInfo kPleFormats[] = {
        {PleFormat::IQ4_NL, "IQ4_NL", "IQ4_NL", PLE_ROW_BYTES, false, dequant_iq4_nl},
        {PleFormat::Q5_0, "Q5_0", "Q5_0", (PLE_HEAD_DIM / 32) * 22, false, dequant_blocks<archi::weights::dequantize_q5_0, 22>},
        {PleFormat::F8_E4M3, "F8_E4M3", "I8", PLE_ROW_BYTES_FP8, true, dequant_fp8},
        // Ordinary GGUFs ship the table in other types: Q8_0 (UD-Q6_K_XL, Swift-1.5 Q4_K_L), Q5_1 (a Q5_K_M finetune)
        {PleFormat::Q5_1, "Q5_1", "Q5_1", PLE_ROW_BYTES_Q5_1, false, dequant_blocks<archi::weights::dequantize_q5_1, 24>},
        {PleFormat::Q8_0, "Q8_0", "Q8_0", PLE_ROW_BYTES_Q8_0, false, dequant_blocks<archi::weights::dequantize_q8_0, 34>},
        // Q4_0 (plain llama-quantize Q4_0 files): 90-byte rows like IQ4_NL (18-byte blocks), a linear 4-bit grid
        {PleFormat::Q4_0, "Q4_0", "Q4_0", PLE_ROW_BYTES, false, dequant_blocks<archi::weights::dequantize_q4_0, 18>},
        // BF16: the checkpoint's own table at full precision, 320-byte rows; self-describing, so no scale and no metadata to trust
        {PleFormat::BF16, "BF16", "BF16", PLE_ROW_BYTES_BF16, false, dequant_bf16},
    };
    return kPleFormats;
}
}  // namespace ple_detail

inline constexpr int kPleFormatCount = 7;

/// Every format, in the order of `PleFormat`; `ple_format_count()` entries.
inline const PleFormatInfo* ple_formats() { return ple_detail::format_table(); }
inline int ple_format_count() { return kPleFormatCount; }
inline const PleFormatInfo& ple_format_info(PleFormat f) { return ple_detail::format_table()[(int) f]; }
/// The format whose table tensor has this GGUF type name, or nullptr.  F8_E4M3's name is "I8"; the caller checks the format marker
/// and the scale.
inline const PleFormatInfo* ple_format_for_type(const char* gguf_type_name) {
    const PleFormatInfo* k = ple_detail::format_table();
    for (int i = 0; i < kPleFormatCount; ++i)
        if (std::strcmp(k[i].gguf_type, gguf_type_name) == 0) return &k[i];
    return nullptr;
}
/// "IQ4_NL, Q5_0 or FP8 (I8)": the formats for an error message, built from the list.
inline std::string ple_format_list() {
    const PleFormatInfo* k = ple_detail::format_table();
    std::string out;
    for (int i = 0; i < kPleFormatCount; ++i) {
        const PleFormatInfo& f = k[i];
        if (i > 0) out += i + 1 == kPleFormatCount ? " or " : ", ";
        out += std::strcmp(f.gguf_type, "I8") == 0 ? "FP8 (I8)" : f.name;
    }
    return out;
}

static_assert(PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES && PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES_FP8, "row buffers too small");

}  // namespace archi::kernels::q4

// =====================================================================================================================================
// The table reader core.  Only in a unit that says ARCHI_NGRAM_PLE_WITH_TABLE (it needs the operating system's memory headers).
//
// `Host` is what the engine supplies; the core takes no other dependency:
//   Host::File        the GGUF parse: File(path) may throw std::exception; find(name) -> const T* (shape, offset, type_name());
//                     get(key) -> const M* (s, num()); tensors().size(); data_start(); file_size(); tensor_data(const T&)
//   Host::open_file(path) -> File*      (owning; the core deletes it)
//   Host::Reader      the SSD row reader: open(path, table_offset, n_rows, max_inflight, cache_rows, err, io_thread, row_bytes),
//                     close, is_open, issue(rows, n, out) -> Ticket, collect(Ticket, err), set_keepalive, set_injected_delay_us,
//                     snapshot() -> stats (requests, cache_hits, reads, bytes, wait_us, submit_us, keepalive_reads,
//                     keepalive_us_max, percentile(q)), cache_size, cache_capacity; a nested default-constructible Ticket
//   Host::lock_resident(void*, uint64_t) -> {ok, locked_bytes, note};  Host::unlock_resident(void*, uint64_t)
// =====================================================================================================================================
#if defined(ARCHI_NGRAM_PLE_WITH_TABLE)

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace archi::kernels::q4 {

template <class Host>
class PleTableCore {
public:
    PleTableCore() = default;
    ~PleTableCore() { close(); }
    PleTableCore(const PleTableCore&) = delete;
    PleTableCore& operator=(const PleTableCore&) = delete;

    bool open(const std::string& gguf_path, std::string& err) { return open(gguf_path, err, PleIoOptions{}); }

    bool open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
        close();
        try {
            file_ = Host::open_file(gguf_path);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        const auto* t = file_->find("per_layer_token_embd.weight");
        if (t == nullptr) {
            err = "per_layer_token_embd.weight is not in " + gguf_path;
            close();
            return false;
        }
        // [128, 160003584]: ne0 = 128 is the FAST axis, so the ROW index is shape[1] and a row is contiguous.
        if (t->shape.size() != 2 || t->shape[0] != (uint64_t) PLE_HEAD_DIM) {
            err = "per_layer_token_embd.weight has an unexpected shape";
            close();
            return false;
        }
        // The table's type is looked up in the format list (ple_formats()): IQ4_NL, Q5_0, or the FP8 table as shipped: I8 bytes
        // marked architec.ple.format = f8_e4m3 with architec.ple.scale (tools/ple_fp8_pack.py); the legacy
        // strata.ple.* keys are read when the canonical ones are absent
        const PleFormatInfo* f = ple_format_for_type(t->type_name());
        if (f == nullptr) {
            err = std::string("per_layer_token_embd.weight is ") + t->type_name() + ", not " + ple_format_list();
            close();
            return false;
        }
        if (f->needs_scale) {
            const auto* fm = file_->get("architec.ple.format");
            if (fm == nullptr) fm = file_->get("strata.ple.format");
            const auto* sc = file_->get("architec.ple.scale");
            if (sc == nullptr) sc = file_->get("strata.ple.scale");
            if (fm == nullptr || fm->s != "f8_e4m3" || sc == nullptr || !(sc->num() > 0.0)) {
                err = "per_layer_token_embd.weight is I8 without architec.ple.format = f8_e4m3 and a positive architec.ple.scale";
                close();
                return false;
            }
            scale_ = (float) sc->num();
        }
        fmt_ = f;
        rb_ = f->row_bytes;
        n_rows_ = t->shape[1];

        // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is relative to the GGUF's DATA
        // SECTION: the file's first 192 bytes are a header, and reading at 0 would decode the header plus 192 bytes of shifted
        // rows - still plausible IQ4_NL, and wrong for every row.  The parse knows `data_start`; this asserts the tensor fits the
        // file from there (and, alone in its shard, fills it exactly).  The size arithmetic is checked before it is used: a
        // header that claims enough rows to wrap the 64-bit product, or a data section that starts past the end of the file,
        // must be refused, not compared after wrapping.
        if (n_rows_ > std::numeric_limits<uint64_t>::max() / rb_ || file_->data_start() > file_->file_size()) {
            err = "PLE table size overflow or invalid data offset in " + gguf_path;
            close();
            return false;
        }
        const uint64_t need = n_rows_ * (uint64_t) rb_;
        const uint64_t have = file_->file_size() - file_->data_start();
        const bool alone = file_->tensors().size() == 1;
        if (t->offset > have || need > have - t->offset || (alone && (t->offset != 0 || need != have))) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                          "data_start %llu",
                          (unsigned long long) n_rows_, (int) rb_, (unsigned long long) need,
                          (unsigned long long) t->offset, (unsigned long long) have,
                          (unsigned long long) file_->data_start());
            err = buf;
            if (alone && have > need)   // extra bytes after the table: a damaged or wrong file, not a format question
                err += "; the file is longer than its table - delete it and its .done mark and run setup again";
            close();
            return false;
        }
        // The hash constants: this file's own metadata when it has them (validated against the table's rows), else whatever
        // set_consts() injected, else the artifact defaults.  A split model keeps the keys in shard 1: inject them from there.
        {
            PleConsts from_file{};
            bool from_meta = false;
            if (!ple_consts_from_gguf(*file_, n_rows_, from_file, err, &from_meta)) {
                close();
                return false;
            }
            if (from_meta) {
                consts_ = from_file;
                consts_from_meta_ = true;
            } else if (consts_from_meta_ && !ple_consts_validate(consts_, n_rows_, err)) {   // injected earlier by set_consts
                close();
                return false;
            }
        }
        data_ = file_->tensor_data(*t);        // only a table that fits the file is mapped
        if (io.mode == PleIo::Direct) {
            // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of the table can
            // enter this process's working set or the file cache through it.
            const uint64_t table_offset = file_->data_start() + t->offset;
            const uint64_t n_rows = n_rows_;
            delete file_;
            file_ = nullptr;
            data_ = nullptr;
            if (!reader_.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread, rb_)) {
                close();
                return false;
            }
            reader_.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
            n_rows_ = n_rows;
        }
        if (io.mode == PleIo::Mmap && io.lock && data_ != nullptr) lock_table(need);
        mode_ = io.mode;
        return true;
    }

    void wait_prefetches() {
        if (n_prefetch_ == 0) return;
        std::string dummy;
        for (size_t i = 0; i < n_prefetch_; ++i) (void) reader_.collect(prefetch_tickets_[i], dummy);
        n_prefetch_ = 0;
    }

    void prefetch_rows(const uint32_t* rows16) {
        if (mode_ != PleIo::Direct || !reader_.is_open()) return;
        for (size_t i = 0; i < n_prefetch_; ++i)
            if (std::memcmp(prefetch_keys_[i], rows16, sizeof(uint32_t) * PLE_N_HEADS) == 0) return;
        if (n_prefetch_ >= kMaxPrefetch) wait_prefetches();
        const size_t slot = n_prefetch_++;
        std::memcpy(prefetch_keys_[slot], rows16, sizeof(uint32_t) * PLE_N_HEADS);
        prefetch_tickets_[slot] = reader_.issue(prefetch_keys_[slot], PLE_N_HEADS, prefetch_raw_[slot]);
    }

    void close() {
        wait_prefetches();
        reader_.close();
        pending_ = false;
        locked_ = false;   // the unmap below releases the lock
        mode_ = PleIo::Mmap;
        delete file_;
        file_ = nullptr;
        data_ = nullptr;
        n_rows_ = 0;
        rb_ = PLE_ROW_BYTES;
        fmt_ = &ple_format_info(PleFormat::IQ4_NL);
        scale_ = 1.0f;
        bytes_read_ = 0;
    }

    /// Injects the hash constants (read from shard 1's metadata by ple_consts_from_gguf).  Validated against the table's rows
    /// when the table is open; refused (false, `err`) when they fail.  Survives close()/open(): a later open() of a file with
    /// its own metadata replaces them, a file without keeps them.
    bool set_consts(const PleConsts& c, std::string* err = nullptr) {
        std::string why;
        if (n_rows_ != 0 && !ple_consts_validate(c, n_rows_, why)) {
            if (err != nullptr) *err = why;
            return false;
        }
        consts_ = c;
        consts_from_meta_ = true;
        return true;
    }
    const PleConsts& consts() const { return consts_; }
    /// true: the constants came from GGUF metadata (open() or set_consts), false: the artifact defaults.
    bool consts_from_metadata() const { return consts_from_meta_; }

    bool is_open() const { return data_ != nullptr || reader_.is_open(); }
    bool locked() const { return locked_; }
    const char* format() const { return fmt_->name; }
    PleIo mode() const { return mode_; }
    uint64_t rows() const { return n_rows_; }
    uint64_t bytes_read() const { return bytes_read_; }

    void read_row(uint32_t row, float* out160) const {
        if (mode_ == PleIo::Direct && reader_.is_open()) {
            uint8_t raw[PLE_ROW_BYTES_MAX];
            std::string err;
            const auto t = reader_.issue(&row, 1, raw);
            if (!reader_.collect(t, err)) {
                std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                return;
            }
            decode(raw, out160);
            bytes_read_ += rb_;
            return;
        }
        if (data_ == nullptr || row >= n_rows_) {
            std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
            return;
        }
        decode(data_ + (size_t) row * rb_, out160);
        bytes_read_ += rb_;
    }

    bool issue(const uint32_t* rows16) {
        wait_prefetches();
        std::memcpy(rows_, rows16, sizeof rows_);
        if (mode_ == PleIo::Direct) {
            if (pending_) return false;              // one token in flight per table
            ticket_ = reader_.issue(rows_, PLE_N_HEADS, raw_);
            pending_ = true;
            return true;
        }
        pending_ = true;
        return true;
    }

    bool collect(float* out2560, std::string& err) {
        if (!pending_) { err = "PleTable::collect without issue"; return false; }
        pending_ = false;
        if (mode_ == PleIo::Direct) {
            if (!reader_.collect(ticket_, err)) return false;
            for (int h = 0; h < PLE_N_HEADS; ++h)
                decode(raw_ + (size_t) h * rb_, out2560 + (size_t) h * PLE_HEAD_DIM);
            bytes_read_ += (uint64_t) PLE_N_HEADS * rb_;
            return true;
        }
        for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows_[h], out2560 + (size_t) h * PLE_HEAD_DIM);
        return true;
    }

    bool gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
        if (pending_) { err = "PleTable::gather_batch while a token is in flight"; return false; }
        const size_t n = n_tokens * (size_t) PLE_N_HEADS;
        if (mode_ == PleIo::Direct) {
            // the rows read ahead (prefetch_rows), when every token of this batch is among them, in any order: a token found
            // twice shares one slot
            if (n_tokens > 0 && n_tokens <= kMaxPrefetch) {
                size_t matched[kMaxPrefetch];
                bool match = true;
                for (size_t t = 0; t < n_tokens && match; ++t) {
                    size_t i = 0;
                    while (i < n_prefetch_ &&
                           std::memcmp(prefetch_keys_[i], rows + t * PLE_N_HEADS, sizeof(uint32_t) * PLE_N_HEADS) != 0)
                        ++i;
                    match = i < n_prefetch_;
                    matched[t] = i;
                }
                if (match) {
                    bool ok = true;
                    for (size_t i = 0; i < n_prefetch_; ++i) {   // every ticket drained, the first error kept
                        std::string later;
                        ok = reader_.collect(prefetch_tickets_[i], ok ? err : later) && ok;
                    }
                    n_prefetch_ = 0;
                    if (!ok) return false;
                    for (size_t t = 0; t < n_tokens; ++t)
                        for (int h = 0; h < PLE_N_HEADS; ++h)
                            decode(prefetch_raw_[matched[t]] + (size_t) h * rb_,
                                   out + (t * PLE_N_HEADS + (size_t) h) * PLE_HEAD_DIM);
                    bytes_read_ += (uint64_t) n * rb_;
                    return true;
                }
            }
            wait_prefetches();
            std::vector<uint8_t> raw(n * rb_);
            const auto ticket = reader_.issue(rows, n, raw.data());
            if (!reader_.collect(ticket, err)) return false;
            for (size_t i = 0; i < n; ++i) decode(raw.data() + i * rb_, out + i * PLE_HEAD_DIM);
            bytes_read_ += (uint64_t) n * rb_;
            return true;
        }
        wait_prefetches();
        // A mapped table that is not in the file cache served this loop as serial demand faults, one random 4 KiB page at a time
        // (16 rows a token, 16 x the chunk's tokens for a prompt), and the first chunk of a prompt has only layer 0 to hide it
        // behind: a cold 27 GB table at ~0.2-1 ms a fault is minutes with no progress mark.  Ask the OS for the next window's
        // pages in one go while this window is read (a hint that cannot change a value: an unfetched page is faulted by the read).
        constexpr size_t kWin = 4096;   // rows a window
        hint_rows(rows, 0, std::min(n, kWin));
        for (size_t w = 0; w < n; w += kWin) {
            if (w + kWin < n) hint_rows(rows, w + kWin, std::min(n, w + 2 * kWin));
            const size_t e = std::min(n, w + kWin);
            for (size_t i = w; i < e; ++i) read_row(rows[i], out + i * PLE_HEAD_DIM);
        }
        return true;
    }

    void set_injected_delay_us(double us) { reader_.set_injected_delay_us(us); }

    std::string io_report() const {
        if (mode_ != PleIo::Direct || !reader_.is_open()) return {};
        const auto s = reader_.snapshot();
        char buf[400];
        int n = std::snprintf(buf, sizeof buf,
                      "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                      "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                      (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                      (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                      s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) reader_.cache_size(),
                      (unsigned long long) reader_.cache_capacity());
        if (s.keepalive_reads > 0 && n > 0 && n < (int) sizeof buf)
            std::snprintf(buf + n, sizeof buf - (size_t) n, ", SSD kept awake by %llu reads (slowest %.1f ms)",
                          (unsigned long long) s.keepalive_reads, s.keepalive_us_max / 1000.0);
        return buf;
    }

    void gather(const uint32_t* rows16, float* out2560) const {
        if (mode_ == PleIo::Direct) {
            // `gather` stays const for its callers; the reader's state is the table's I/O state.
            PleTableCore* self = const_cast<PleTableCore*>(this);
            std::string err;
            if (!self->issue(rows16) || !self->collect(out2560, err)) {
                std::fprintf(stderr, "PleTable::gather: %s\n", err.empty() ? "a token is already in flight" : err.c_str());
                std::memset(out2560, 0, (size_t) NG_N_EMBD * sizeof(float));
            }
            return;
        }
        // HEAD-SLOWEST, which is what `ggml_get_rows` does: head h's 160 values occupy [h*160, (h+1)*160).  A head-fastest layout
        // would put element (d, h) at d*16 + h and needs a real transpose - a reshape of the same flat buffer compares equal and
        // would make the check vacuous.
        for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out2560 + (size_t) h * PLE_HEAD_DIM);
    }

private:
    using Ticket = typename Host::Reader::Ticket;
    static constexpr size_t kMaxPrefetch = 16;

    void decode(const uint8_t* row, float* out160) const { fmt_->dequant(row, scale_, out160); }

    // Mmap + lock: pin the whole mapped table in RAM, or say why not and pre-touch its pages.
    void lock_table(uint64_t need) {
#if defined(_WIN32)
        // Windows has no mlock: the host raises the process's minimum working set and VirtualLocks the mapped table instead
        // (ordinary accounts hold the privilege).  A failure falls back to touching the pages, i.e. plain mmap behaviour, with a
        // warning.  A table that is more than half of the RAM leaves the rest of the process little: say so, and go on.
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && need > ms.ullTotalPhys / 2)
            std::fprintf(stderr, "architec: warning: --ple-io ram locks %.1f GiB, more than half of this PC's %.1f GiB of RAM\n",
                         (double) need / (1ull << 30), (double) ms.ullTotalPhys / (1ull << 30));
        const auto lr = Host::lock_resident((void*) data_, need);
        if (lr.ok && lr.locked_bytes >= need) {
            locked_ = true;
        } else {
            // a partial lock is not a lock: the unlocked rest would fault on the token path, so give it back
            if (lr.locked_bytes > 0) Host::unlock_resident((void*) data_, lr.locked_bytes);
            std::fprintf(stderr, "architec: PLE table lock failed (%s): touching its pages instead\n",
                         lr.note.c_str());
            volatile uint8_t sink = 0;
            for (uint64_t off = 0; off < need; off += 4096) sink = sink + data_[off];
            (void) sink;
        }
#else
        const uint64_t page = 4096;
        const uintptr_t a0 = (uintptr_t) data_ & ~(uintptr_t) (page - 1);
        const uintptr_t a1 = (uintptr_t) data_ + (uintptr_t) need;
        madvise((void*) a0, a1 - a0, MADV_WILLNEED);
        // Fault the table in with several threads first: mlock (and a single toucher) brings it in one page at a time from one
        // thread, ~0.5 GB/s from a cold file - 106 s for a 54 GB Q8_0 table.  The pages are then resident and mlock only pins them.
        {
            constexpr uintptr_t kPiece = 64ull << 20;
            const uintptr_t pieces = (a1 - a0 + kPiece - 1) / kPiece;
            const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            std::atomic<uintptr_t> next{0};
            auto touch = [&] {
                volatile uint8_t sink = 0;
                for (uintptr_t i; (i = next.fetch_add(1)) < pieces;)
                    for (uintptr_t p = a0 + i * kPiece, e = std::min(a1, p + kPiece); p < e; p += page)
                        sink = sink + *(const volatile uint8_t*) p;
                (void) sink;
            };
            std::vector<std::thread> pool;
            pool.reserve(threads);
            for (unsigned t = 0; t < threads; ++t) pool.emplace_back(touch);
            for (auto& t : pool) t.join();
        }
        if (mlock((const void*) a0, a1 - a0) == 0) {
            locked_ = true;
        } else {
            std::fprintf(stderr, "architec: PLE table mlock failed (%s; raise `ulimit -l`): its pages stay faulted in "
                                 "but may be reclaimed\n", std::strerror(errno));
        }
#endif
    }

    // the OS's prefetch hint for rows[a, b) of the mapped table
    void hint_rows(const uint32_t* rows, size_t a, size_t b) const {
        if (data_ == nullptr) return;
#if defined(_WIN32)
        constexpr size_t kWin = 4096;
        WIN32_MEMORY_RANGE_ENTRY ranges[kWin];
        ULONG_PTR k = 0;
        for (size_t i = a; i < b; ++i) {
            if (rows[i] >= n_rows_) continue;
            ranges[k].VirtualAddress = (PVOID) (data_ + (size_t) rows[i] * rb_);
            ranges[k].NumberOfBytes = rb_;
            ++k;
        }
        if (k > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), k, ranges, 0);
#else
        for (size_t i = a; i < b; ++i) {
            if (rows[i] >= n_rows_) continue;
            const uintptr_t r0 = (uintptr_t) (data_ + (size_t) rows[i] * rb_);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + rb_ - p0), MADV_WILLNEED);
        }
#endif
    }

    typename Host::File* file_ = nullptr;
    const uint8_t* data_ = nullptr;
    uint64_t n_rows_ = 0;
    const PleFormatInfo* fmt_ = &ple_format_info(PleFormat::IQ4_NL);   // the table's format
    mutable uint64_t bytes_read_ = 0;
    // Direct mode: the mapping above is released after the header parse and every row comes from an unbuffered SSD read into `raw_`.
    PleIo mode_ = PleIo::Mmap;
    mutable typename Host::Reader reader_;
    Ticket ticket_;
    bool pending_ = false;
    bool locked_ = false;
    uint32_t rows_[PLE_N_HEADS] = {};
    uint8_t raw_[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    size_t n_prefetch_ = 0;
    Ticket prefetch_tickets_[kMaxPrefetch] = {};
    uint32_t prefetch_keys_[kMaxPrefetch][PLE_N_HEADS] = {};
    uint8_t prefetch_raw_[kMaxPrefetch][PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    float scale_ = 1.0f;               // the FP8 table's one scale
    PleConsts consts_ = ple_artifact_consts();   // the hash constants (artifact defaults until metadata / set_consts)
    bool consts_from_meta_ = false;
    uint32_t rb_ = PLE_ROW_BYTES;      // bytes per row
};

}  // namespace archi::kernels::q4

#endif  // ARCHI_NGRAM_PLE_WITH_TABLE
