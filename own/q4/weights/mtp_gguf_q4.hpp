// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/weights/mtp_gguf_q4.hpp - Wave 4a (Package A): probe and load the MTP layer (blk.40, nextn_predict_layers = 1)
// that is embedded in the body GGUF itself, under the logical tensor names the existing MtpDrafter uses.
//
// What the drafter gets:
//   * 7 F32 norms, copied as is;
//   * 9 dense quantized weights (Q5_K, or Q8_0), copied byte for byte; the fused `nextn.eh_proj` [4096, 2048] is split per row
//     into its front half (fc_embedding) and back half (fc_hidden) with no loss (`eh_swap` exchanges the halves);
//   * 10 BF16 weights (the hyper-connection mixers, the router, the shared-expert gate), expanded from whatever type the file
//     stores them in; the fused `hc_*_down_inject` [8192, 260] is split into 256 rows (input_mix_weight_down) + 4 rows
//     (block_inject_weight);
//   * the 256 experts, streamed in the native layout [gate | up | down] (up_off = gate_bytes, down_off = gate_bytes +
//     up_bytes, blob_bytes = sum - the contract of expert_layout_calc), 32 experts per read.
//
// A single shard is enough: the file is opened with GgufFile (not GgufModel), so a directory whose shard 2 is missing still
// works as long as blk.40 is in the file given.  Standard C++20 plus the MIT readers of own/ only.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef NOGDI
#    define NOGDI
#  endif
#  include <windows.h>
#  ifdef near
#    undef near
#  endif
#  ifdef far
#    undef far
#  endif
#  ifdef ERROR
#    undef ERROR
#  endif
#endif

#include "../kernels/cpu/gguf_cpu_traits_b70.hpp"
#include "../../runtime/env_b70.hpp"
#include "gguf_reader_q4.hpp"

namespace archi_own::mtp_gguf_q4 {

namespace tr = own::cpu::traits;

inline constexpr int kTypeF32 = 0, kTypeF16 = 1, kTypeQ8_0 = 8, kTypeQ4_K = 12, kTypeQ5_K = 13, kTypeQ6_K = 14, kTypeBF16 = 30;
inline constexpr uint64_t kDenseAlign = 256;
inline constexpr int64_t kExpertChunk = 32;   ///< experts per read (about 66 MiB for Q5_K)

/// IEEE round-to-nearest-even float -> bfloat16; a NaN stays a (quiet) NaN, infinities are kept.
inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

/// One source row of `cols` values of `ggml_type` -> `cols` bfloat16.  False for an unsupported type or a `cols` that is not
/// a whole number of blocks.
inline bool dequant_row_to_bf16(int ggml_type, const uint8_t* src, int64_t cols, uint16_t* dst) {
    if (src == nullptr || dst == nullptr || cols <= 0) return false;
    switch (ggml_type) {
        case kTypeBF16:
            std::memcpy(dst, src, (size_t) cols * 2);
            return true;
        case kTypeF32:
            for (int64_t i = 0; i < cols; ++i) {
                float f;
                std::memcpy(&f, src + (size_t) i * 4, 4);
                dst[i] = f32_to_bf16_rne(f);
            }
            return true;
        case kTypeF16: case kTypeQ8_0: case kTypeQ5_K: case kTypeQ4_K: case kTypeQ6_K: {
            const int b = tr::blck_size(ggml_type);
            if (b <= 0 || cols % b != 0) return false;
            thread_local std::vector<float> tmp;
            tmp.resize((size_t) cols);
            tr::to_float(ggml_type, src, tmp.data(), cols);
            for (int64_t i = 0; i < cols; ++i) dst[i] = f32_to_bf16_rne(tmp[(size_t) i]);
            return true;
        }
        default: return false;
    }
}

struct EmbeddedMtpTensorDesc {
    std::string name;       ///< logical name, e.g. "self_attn.q_proj.weight"
    std::string kind;       ///< "f32" | "q5_k" | "q8_0" | "bf16"
    int ggml_type = 0;      ///< type of the bytes in dense_host (bf16 kind: 30)
    int64_t rows = 0;
    int64_t cols = 0;
    uint64_t off = 0;       ///< byte offset in dense_host
    uint64_t bytes = 0;
};

struct EmbeddedMtpExpertMeta {
    int gu_type = 13;
    int d_type = 13;
    int64_t n_expert = 256;
    int64_t n_embd = 2048;
    int64_t n_ff = 512;
    uint64_t gate_bytes = 0;        ///< one expert's gate bytes (= its up bytes)
    uint64_t up_off = 0;            ///< in the blob: gate_bytes
    uint64_t down_off = 0;          ///< in the blob: gate_bytes + up bytes
    uint64_t blob_bytes = 0;        ///< one expert: gate + up + down
    uint64_t total_bytes = 0;       ///< blob_bytes * n_expert
    uint64_t gate_file_off = 0;     ///< absolute file offsets of the three stacked tensors
    uint64_t up_file_off = 0;
    uint64_t down_file_off = 0;
};

struct EmbeddedMtpPlan {
    int mtp_layer = 40;
    std::vector<EmbeddedMtpTensorDesc> tensors;
    uint64_t dense_bytes = 0;
    EmbeddedMtpExpertMeta experts;
};

namespace detail {

enum class Role { F32Copy, QuantCopy, EhHalf0, EhHalf1, Bf16Rows };

struct MapEntry {
    const char* src;       ///< tensor name after "blk.<L>."
    const char* out;       ///< logical name
    Role role;
    int64_t src_ne0, src_ne1;   ///< expected GGUF shape (ne1 = 1 for a vector)
    int64_t row0, rows, cols;   ///< output rows / cols; row0 = first source row (Bf16Rows)
};

inline const std::vector<MapEntry>& map_table() {
    static const std::vector<MapEntry> t = {
        // F32 norms (7)
        {"nextn.enorm.weight", "pre_fc_norm_embedding.weight", Role::F32Copy, 2048, 1, 0, 1, 2048},
        {"nextn.hnorm.weight", "pre_fc_norm_hidden.weight", Role::F32Copy, 8192, 1, 0, 1, 8192},
        {"hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", Role::F32Copy, 8192, 1, 0, 1, 8192},
        {"attn_q_norm.weight", "self_attn.q_norm.weight", Role::F32Copy, 256, 1, 0, 1, 256},
        {"attn_k_norm.weight", "self_attn.k_norm.weight", Role::F32Copy, 256, 1, 0, 1, 256},
        {"hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", Role::F32Copy, 8192, 1, 0, 1, 8192},
        {"nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight", Role::F32Copy, 8192, 1, 0, 1, 8192},
        // dense quantized (8 sources -> 9)
        {"nextn.eh_proj.weight", "fc_embedding.weight", Role::EhHalf0, 4096, 2048, 0, 2048, 2048},
        {"nextn.eh_proj.weight", "fc_hidden.weight", Role::EhHalf1, 4096, 2048, 0, 2048, 2048},
        {"attn_q.weight", "self_attn.q_proj.weight", Role::QuantCopy, 2048, 8192, 0, 8192, 2048},
        {"attn_k.weight", "self_attn.k_proj.weight", Role::QuantCopy, 2048, 512, 0, 512, 2048},
        {"attn_v.weight", "self_attn.v_proj.weight", Role::QuantCopy, 2048, 512, 0, 512, 2048},
        {"attn_output.weight", "self_attn.o_proj.weight", Role::QuantCopy, 4096, 2048, 0, 2048, 4096},
        {"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", Role::QuantCopy, 2048, 512, 0, 512, 2048},
        {"ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight", Role::QuantCopy, 2048, 512, 0, 512, 2048},
        {"ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", Role::QuantCopy, 512, 2048, 0, 2048, 512},
        // BF16 expanded (8 sources -> 10)
        {"hc_attn_down_inject.weight", "attn_hyper_connection.input_mix_weight_down.weight", Role::Bf16Rows, 8192, 260, 0, 256, 8192},
        {"hc_attn_down_inject.weight", "attn_hyper_connection.block_inject_weight.weight", Role::Bf16Rows, 8192, 260, 256, 4, 8192},
        {"hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", Role::Bf16Rows, 256, 8192, 0, 8192, 256},
        {"hc_ffn_down_inject.weight", "mlp_hyper_connection.input_mix_weight_down.weight", Role::Bf16Rows, 8192, 260, 0, 256, 8192},
        {"hc_ffn_down_inject.weight", "mlp_hyper_connection.block_inject_weight.weight", Role::Bf16Rows, 8192, 260, 256, 4, 8192},
        {"hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", Role::Bf16Rows, 256, 8192, 0, 8192, 256},
        {"nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight", Role::Bf16Rows, 8192, 256, 0, 256, 8192},
        {"nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight", Role::Bf16Rows, 256, 8192, 0, 8192, 256},
        {"ffn_gate_inp.weight", "mlp.gate.weight", Role::Bf16Rows, 2048, 256, 0, 256, 2048},
        {"ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", Role::Bf16Rows, 2048, 1, 0, 1, 2048},
    };
    return t;
}

inline std::string tname(int layer, const char* suffix) { return "blk." + std::to_string(layer) + "." + suffix; }

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

inline const char* quant_kind(int t) { return t == kTypeQ5_K ? "q5_k" : t == kTypeQ8_0 ? "q8_0" : nullptr; }

inline bool bf16_source_ok(int t) {
    return t == kTypeF32 || t == kTypeBF16 || t == kTypeF16 || t == kTypeQ8_0 || t == kTypeQ4_K || t == kTypeQ5_K || t == kTypeQ6_K;
}

/// Bytes of `rows` rows of `cols` values (0 when `cols` is not a whole number of blocks of the type).
inline uint64_t rows_bytes(int type, int64_t rows, int64_t cols) {
    return (uint64_t) rows * (uint64_t) tr::row_size(type, cols);
}

struct Src {
    const archi::weights::TensorInfo* t = nullptr;
    int type = 0;
    int64_t ne0 = 0, ne1 = 1;
    uint64_t row_bytes = 0;
    uint64_t file_off = 0;   ///< absolute
};

inline bool in_file(const archi::weights::GgufFile& g, const archi::weights::TensorInfo& t, uint64_t bytes) {
    const uint64_t payload = g.file_size() > g.data_start() ? g.file_size() - g.data_start() : 0;
    return bytes != 0 && t.offset <= payload && bytes <= payload - t.offset;
}

/// Find, shape-check, type-check and bounds-check the source tensor of one table entry.
inline bool resolve(const archi::weights::GgufFile& g, int layer, const MapEntry& e, Src& s, std::string& err) {
    const std::string name = tname(layer, e.src);
    const archi::weights::TensorInfo* t = g.find(name);
    if (!t) { err = "tensor " + name + " not found in " + g.path(); return false; }
    if (t->shape.empty() || t->shape.size() > 2) { err = name + ": unexpected rank " + std::to_string(t->shape.size()); return false; }
    s.t = t;
    s.type = (int) t->type;
    s.ne0 = (int64_t) t->shape[0];
    s.ne1 = t->shape.size() > 1 ? (int64_t) t->shape[1] : 1;
    if (s.ne0 != e.src_ne0 || s.ne1 != e.src_ne1) {
        err = name + ": shape [" + std::to_string(s.ne0) + ", " + std::to_string(s.ne1) + "], expected [" +
              std::to_string(e.src_ne0) + ", " + std::to_string(e.src_ne1) + "]";
        return false;
    }
    switch (e.role) {
        case Role::F32Copy:
            if (s.type != kTypeF32) { err = name + ": type " + std::to_string(s.type) + ", expected F32"; return false; }
            break;
        case Role::QuantCopy: case Role::EhHalf0: case Role::EhHalf1:
            if (!quant_kind(s.type)) { err = name + ": type " + std::to_string(s.type) + " is not Q5_K / Q8_0"; return false; }
            break;
        case Role::Bf16Rows:
            if (!bf16_source_ok(s.type)) { err = name + ": type " + std::to_string(s.type) + " cannot be expanded to BF16"; return false; }
            break;
    }
    const int blck = tr::blck_size(s.type);
    if (blck <= 0 || s.ne0 % blck != 0) { err = name + ": row length " + std::to_string(s.ne0) + " is not whole blocks"; return false; }
    if ((e.role == Role::EhHalf0 || e.role == Role::EhHalf1) && (s.ne0 / 2) % blck != 0) {
        err = name + ": half row is not whole blocks"; return false;
    }
    s.row_bytes = (uint64_t) tr::row_size(s.type, s.ne0);
    if (!in_file(g, *t, s.row_bytes * (uint64_t) s.ne1)) { err = name + ": payload is outside the file"; return false; }
    s.file_off = g.data_start() + t->offset;
    return true;
}

struct FileCloser {
    void operator()(FILE* f) const { if (f) std::fclose(f); }
};
using FilePtr = std::unique_ptr<FILE, FileCloser>;

inline int seek64(FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (long long) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

inline constexpr size_t kDirectSector = 4096;

inline bool q4_direct_io_enabled() {
    const char* v = archi::env::get("ARCHI_Q4_BUFFERED_IO");
    if (v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    return true;
}

#ifdef _WIN32
inline std::wstring widen_utf8_strict(const std::string& s) {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t) n, L'\0');
    if (::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), w.data(), n) != n) return {};
    return w;
}

struct DirectWinFile {
    HANDLE h = INVALID_HANDLE_VALUE;
    DirectWinFile() = default;
    ~DirectWinFile() { close(); }
    DirectWinFile(const DirectWinFile&) = delete;
    DirectWinFile& operator=(const DirectWinFile&) = delete;
    bool open(const std::string& path) {
        close();
        const std::wstring w = widen_utf8_strict(path);
        if (w.empty()) return false;
        h = ::CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          nullptr, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        return h != INVALID_HANDLE_VALUE;
    }
    void close() {
        if (h != INVALID_HANDLE_VALUE) {
            ::CloseHandle(h);
            h = INVALID_HANDLE_VALUE;
        }
    }
    bool valid() const { return h != INVALID_HANDLE_VALUE; }
    /// Read [offset, offset + len) into 4 KiB-aligned `dst` (capacity >= ((offset & 4095) + len + 4095) & ~4095).
    /// Returns true if all `len` bytes were read; `out_head` is the byte offset inside `dst`.
    bool read_aligned(uint64_t offset, uint8_t* dst, size_t len, size_t& out_head) const {
        if (h == INVALID_HANDLE_VALUE || dst == nullptr) return false;
        if (len == 0) { out_head = 0; return true; }
        const uint64_t aoff = offset & ~uint64_t{kDirectSector - 1};
        out_head = (size_t) (offset - aoff);
        const size_t need = out_head + len;
        const size_t alen = (need + kDirectSector - 1) & ~size_t{kDirectSector - 1};
        LARGE_INTEGER pos;
        pos.QuadPart = (LONGLONG) aoff;
        if (!::SetFilePointerEx(h, pos, nullptr, FILE_BEGIN)) return false;
        size_t done = 0;
        while (done < alen) {
            const DWORD want = (DWORD) (std::min<size_t>)(alen - done, (size_t) 32 << 20);
            DWORD got = 0;
            if (!::ReadFile(h, dst + done, want, &got, nullptr)) return false;
            if (got == 0) return done >= need;
            done += got;
            if (got < want) break;
        }
        return done >= need;
    }
};

struct AlignedHostBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    AlignedHostBuf() = default;
    ~AlignedHostBuf() { release(); }
    AlignedHostBuf(const AlignedHostBuf&) = delete;
    AlignedHostBuf& operator=(const AlignedHostBuf&) = delete;
    bool ensure(size_t bytes) {
        if (bytes <= cap && ptr != nullptr) return true;
        release();
        const size_t alloc_sz = (bytes + kDirectSector - 1) & ~size_t{kDirectSector - 1};
        void* p = ::VirtualAlloc(nullptr, alloc_sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!p) return false;
        ptr = static_cast<uint8_t*>(p);
        cap = alloc_sz;
        return true;
    }
    void release() {
        if (ptr != nullptr) {
            ::VirtualFree(ptr, 0, MEM_RELEASE);
            ptr = nullptr;
            cap = 0;
        }
    }
};
#endif

}  // namespace detail

inline bool direct_io_enabled() { return detail::q4_direct_io_enabled(); }

/// Read the header of `gguf_path` (one shard is enough) and describe blk.<mtp_layer>.  Nothing of the payload is read.
inline bool probe_embedded_mtp_gguf(const std::string& gguf_path, EmbeddedMtpPlan* out_plan, std::string* err = nullptr) {
    std::string e;
    EmbeddedMtpPlan plan;
    try {
        archi::weights::GgufFile g(gguf_path);
        e = archi::weights::check_architecture_q4(g);
        if (!e.empty()) { if (err) *err = e; return false; }
        const auto* bc = g.get("qwen4exp.block_count");
        const auto* nx = g.get("qwen4exp.nextn_predict_layers");
        if (!nx || nx->u < 1) { if (err) *err = "no embedded MTP layer: qwen4exp.nextn_predict_layers is absent or 0"; return false; }
        plan.mtp_layer = bc && bc->u > nx->u ? (int) (bc->u - nx->u) : 40;

        uint64_t cursor = 0;
        for (const auto& m : detail::map_table()) {
            detail::Src s;
            if (!detail::resolve(g, plan.mtp_layer, m, s, e)) { if (err) *err = e; return false; }
            EmbeddedMtpTensorDesc d;
            d.name = m.out;
            d.rows = m.rows;
            d.cols = m.cols;
            switch (m.role) {
                case detail::Role::F32Copy:
                    d.kind = "f32"; d.ggml_type = kTypeF32; d.bytes = (uint64_t) m.cols * 4;
                    break;
                case detail::Role::QuantCopy: case detail::Role::EhHalf0: case detail::Role::EhHalf1:
                    d.kind = detail::quant_kind(s.type); d.ggml_type = s.type;
                    d.bytes = detail::rows_bytes(s.type, m.rows, m.cols);
                    break;
                case detail::Role::Bf16Rows:
                    d.kind = "bf16"; d.ggml_type = kTypeBF16; d.bytes = (uint64_t) m.rows * (uint64_t) m.cols * 2;
                    break;
            }
            if (d.bytes == 0) { if (err) *err = d.name + ": zero-size output"; return false; }
            cursor = detail::align_up(cursor, kDenseAlign);
            d.off = cursor;
            cursor += d.bytes;
            plan.tensors.push_back(std::move(d));
        }
        plan.dense_bytes = detail::align_up(cursor, kDenseAlign);

        // experts: three stacked tensors, one expert per slice of the last dimension
        const auto find3 = [&](const char* suffix, const archi::weights::TensorInfo*& t) {
            const std::string n = detail::tname(plan.mtp_layer, suffix);
            t = g.find(n);
            if (!t) { e = "tensor " + n + " not found in " + g.path(); return false; }
            if (t->shape.size() != 3) { e = n + ": expected a 3-D tensor"; return false; }
            return true;
        };
        const archi::weights::TensorInfo *tg = nullptr, *tu = nullptr, *td = nullptr;
        if (!find3("ffn_gate_exps.weight", tg) || !find3("ffn_up_exps.weight", tu) || !find3("ffn_down_exps.weight", td)) {
            if (err) *err = e; return false;
        }
        auto& x = plan.experts;
        x.gu_type = (int) tg->type;
        x.d_type = (int) td->type;
        x.n_embd = (int64_t) tg->shape[0];
        x.n_ff = (int64_t) tg->shape[1];
        x.n_expert = (int64_t) tg->shape[2];
        const bool shape_ok = tu->type == tg->type && tu->shape == tg->shape && (int64_t) td->shape[0] == x.n_ff &&
                              (int64_t) td->shape[1] == x.n_embd && (int64_t) td->shape[2] == x.n_expert;
        if (!shape_ok) { if (err) *err = "expert tensors disagree (gate/up type or shape, or down shape)"; return false; }
        const int bg = tr::blck_size(x.gu_type), bd = tr::blck_size(x.d_type);
        if (bg <= 0 || bd <= 0 || x.n_embd % bg != 0 || x.n_ff % bd != 0) {
            if (err) *err = "expert tensors: unsupported type or row length"; return false;
        }
        x.gate_bytes = detail::rows_bytes(x.gu_type, x.n_ff, x.n_embd);
        x.up_off = x.gate_bytes;
        x.down_off = x.gate_bytes + x.gate_bytes;
        x.blob_bytes = x.down_off + detail::rows_bytes(x.d_type, x.n_embd, x.n_ff);
        x.total_bytes = x.blob_bytes * (uint64_t) x.n_expert;
        const uint64_t dbytes = x.blob_bytes - x.down_off;
        if (!detail::in_file(g, *tg, x.gate_bytes * (uint64_t) x.n_expert) ||
            !detail::in_file(g, *tu, x.gate_bytes * (uint64_t) x.n_expert) ||
            !detail::in_file(g, *td, dbytes * (uint64_t) x.n_expert)) {
            if (err) *err = "expert tensor payload is outside the file (is this the shard that holds blk." +
                            std::to_string(plan.mtp_layer) + "?)";
            return false;
        }
        x.gate_file_off = g.data_start() + tg->offset;
        x.up_file_off = g.data_start() + tu->offset;
        x.down_file_off = g.data_start() + td->offset;
    } catch (const std::exception& ex) {
        if (err) *err = std::string("GGUF: ") + ex.what();
        return false;
    }
    if (out_plan) *out_plan = std::move(plan);
    return true;
}

/// True when `gguf_path` carries a complete embedded MTP layer (the `native_has_embedded_mtp` of resolve_mtp_source).
inline bool has_embedded_mtp_gguf(const std::string& gguf_path) {
    return probe_embedded_mtp_gguf(gguf_path, nullptr, nullptr);
}

/// Fill `dense_host` (plan.dense_bytes) with the dense part of blk.<mtp_layer>: norms, quantized weights, BF16 weights, laid
/// out at the offsets of `plan.tensors`.  `eh_swap` exchanges the halves of eh_proj (fc_embedding <-> fc_hidden).
inline bool load_embedded_mtp_dense_host(const std::string& gguf_path, const EmbeddedMtpPlan& plan,
                                         std::vector<uint8_t>& dense_host, bool eh_swap, std::string& err) {
    try {
        archi::weights::GgufFile g(gguf_path);
        dense_host.assign((size_t) plan.dense_bytes, 0);

        struct ResolvedItem {
            const detail::MapEntry* m = nullptr;
            const EmbeddedMtpTensorDesc* d = nullptr;
            detail::Src s{};
            uint64_t src_bytes = 0;
        };
        std::vector<ResolvedItem> items;
        items.reserve(detail::map_table().size());
        for (const auto& m : detail::map_table()) {
            const EmbeddedMtpTensorDesc* d = nullptr;
            for (const auto& c : plan.tensors)
                if (c.name == m.out) { d = &c; break; }
            if (!d) { err = std::string("plan has no tensor ") + m.out; return false; }
            if (d->off + d->bytes > dense_host.size()) { err = d->name + ": outside dense_host"; return false; }
            detail::Src s;
            if (!detail::resolve(g, plan.mtp_layer, m, s, err)) return false;
            items.push_back(ResolvedItem{&m, d, s, s.row_bytes * (uint64_t) s.ne1});
        }

        // Sort by ascending file offset so sequential Direct-I/O reads monotonically and shares one read per source tensor.
        std::stable_sort(items.begin(), items.end(), [](const ResolvedItem& a, const ResolvedItem& b) {
            return a.s.file_off < b.s.file_off;
        });

        auto copy_from_base = [&](const ResolvedItem& it, const uint8_t* base) -> bool {
            const auto& m = *it.m;
            const auto* d = it.d;
            const auto& s = it.s;
            uint8_t* dst = dense_host.data() + d->off;
            switch (m.role) {
                case detail::Role::F32Copy:
                    if (d->bytes != (uint64_t) m.cols * 4) { err = d->name + ": plan size mismatch"; return false; }
                    std::memcpy(dst, base, (size_t) d->bytes);
                    return true;
                case detail::Role::QuantCopy:
                    if (d->bytes != detail::rows_bytes(s.type, m.rows, m.cols) || d->ggml_type != s.type) {
                        err = d->name + ": plan mismatch"; return false;
                    }
                    std::memcpy(dst, base, (size_t) d->bytes);
                    return true;
                case detail::Role::EhHalf0: case detail::Role::EhHalf1: {
                    const uint64_t half = (uint64_t) tr::row_size(s.type, s.ne0 / 2);
                    if (d->bytes != half * (uint64_t) m.rows || d->ggml_type != s.type) { err = d->name + ": plan mismatch"; return false; }
                    const int which = (m.role == detail::Role::EhHalf1 ? 1 : 0) ^ (eh_swap ? 1 : 0);
                    for (int64_t r = 0; r < s.ne1; ++r)
                        std::memcpy(dst + (size_t) r * half, base + (size_t) r * s.row_bytes + (size_t) which * half, (size_t) half);
                    return true;
                }
                case detail::Role::Bf16Rows: {
                    if (d->bytes != (uint64_t) m.rows * (uint64_t) m.cols * 2) { err = d->name + ": plan mismatch"; return false; }
                    uint16_t* o = reinterpret_cast<uint16_t*>(dst);   // dst is 256-byte aligned relative to the vector start
                    for (int64_t r = 0; r < m.rows; ++r) {
                        const uint8_t* row = base + (size_t) (m.row0 + r) * s.row_bytes;
                        if (!dequant_row_to_bf16(s.type, row, m.cols, o + (size_t) r * m.cols)) {
                            err = d->name + ": row dequantization failed"; return false;
                        }
                    }
                    return true;
                }
            }
            return false;
        };

#ifdef _WIN32
        if (detail::q4_direct_io_enabled()) {
            detail::DirectWinFile df;
            detail::AlignedHostBuf abuf;
            if (df.open(gguf_path)) {
                bool io_ok = true;
                uint64_t cached_off = UINT64_MAX;
                uint64_t cached_len = 0;
                size_t cached_head = 0;
                for (const auto& it : items) {
                    if (it.s.file_off != cached_off || it.src_bytes != cached_len) {
                        const size_t need = (size_t) it.src_bytes + 2 * detail::kDirectSector;
                        if (!abuf.ensure(need) || !df.read_aligned(it.s.file_off, abuf.ptr, (size_t) it.src_bytes, cached_head)) {
                            io_ok = false;
                            break;
                        }
                        cached_off = it.s.file_off;
                        cached_len = it.src_bytes;
                    }
                    if (!copy_from_base(it, abuf.ptr + cached_head)) return false;
                }
                if (io_ok) return true;
            }
        }
#endif

        // Fallback: mmap payload read
        for (const auto& it : items) {
            const uint8_t* base = g.tensor_data(*it.s.t);
            if (!copy_from_base(it, base)) return false;
        }
    } catch (const std::exception& ex) {
        err = std::string("GGUF: ") + ex.what();
        return false;
    }
    return true;
}

/// Stream the experts 0..n_expert-1 in the native layout [gate | up | down] (blob_bytes each) to `on_expert`.  The three
/// stacked tensors are read 32 experts at a time.  Uses Win32 FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN by default
/// (ARCHI_Q4_BUFFERED_IO=1 restores buffered fread).  `on_expert` returns false to stop (an error is set).
inline bool stream_embedded_mtp_experts(const std::string& gguf_path, const EmbeddedMtpPlan& plan,
                                        const std::function<bool(int64_t exp_idx, const uint8_t* blob, size_t blob_bytes)>& on_expert,
                                        std::string& err) {
    const auto& x = plan.experts;
    if (x.n_expert <= 0 || x.blob_bytes == 0 || x.gate_bytes == 0 || x.down_off != 2 * x.gate_bytes || x.blob_bytes <= x.down_off) {
        err = "expert plan is empty or inconsistent (probe_embedded_mtp_gguf first)";
        return false;
    }
    const uint64_t gb = x.gate_bytes, db = x.blob_bytes - x.down_off;

#ifdef _WIN32
    if (detail::q4_direct_io_enabled()) {
        detail::DirectWinFile df;
        if (df.open(gguf_path)) {
            detail::AlignedHostBuf ag, au, ad;
            const size_t max_g = (size_t) (gb * (uint64_t) std::min<int64_t>(kExpertChunk, x.n_expert)) + 2 * detail::kDirectSector;
            const size_t max_d = (size_t) (db * (uint64_t) std::min<int64_t>(kExpertChunk, x.n_expert)) + 2 * detail::kDirectSector;
            if (ag.ensure(max_g) && au.ensure(max_g) && ad.ensure(max_d)) {
                std::vector<uint8_t> blob((size_t) x.blob_bytes);
                bool direct_ok = true;
                for (int64_t e0 = 0; e0 < x.n_expert; e0 += kExpertChunk) {
                    const int64_t n = std::min<int64_t>(kExpertChunk, x.n_expert - e0);
                    size_t hg = 0, hu = 0, hd = 0;
                    if (!df.read_aligned(x.gate_file_off + (uint64_t) e0 * gb, ag.ptr, (size_t) (gb * (uint64_t) n), hg) ||
                        !df.read_aligned(x.up_file_off + (uint64_t) e0 * gb, au.ptr, (size_t) (gb * (uint64_t) n), hu) ||
                        !df.read_aligned(x.down_file_off + (uint64_t) e0 * db, ad.ptr, (size_t) (db * (uint64_t) n), hd)) {
                        if (e0 == 0) { direct_ok = false; break; }
                        err = "direct read failed at expert " + std::to_string(e0) + " of " + gguf_path;
                        return false;
                    }
                    const uint8_t* pg = ag.ptr + hg;
                    const uint8_t* pu = au.ptr + hu;
                    const uint8_t* pd = ad.ptr + hd;
                    for (int64_t i = 0; i < n; ++i) {
                        std::memcpy(blob.data(), pg + (size_t) (i * (int64_t) gb), (size_t) gb);
                        std::memcpy(blob.data() + x.up_off, pu + (size_t) (i * (int64_t) gb), (size_t) gb);
                        std::memcpy(blob.data() + x.down_off, pd + (size_t) (i * (int64_t) db), (size_t) db);
                        if (!on_expert(e0 + i, blob.data(), blob.size())) {
                            err = "stopped by the callback at expert " + std::to_string(e0 + i);
                            return false;
                        }
                    }
                }
                if (direct_ok) return true;
            }
        }
    }
#endif

    detail::FilePtr f(std::fopen(gguf_path.c_str(), "rb"));
    if (!f) { err = "cannot open " + gguf_path; return false; }
    std::vector<uint8_t> bg((size_t) (gb * kExpertChunk)), bu((size_t) (gb * kExpertChunk)), bd((size_t) (db * kExpertChunk));
    std::vector<uint8_t> blob((size_t) x.blob_bytes);
    for (int64_t e0 = 0; e0 < x.n_expert; e0 += kExpertChunk) {
        const int64_t n = std::min<int64_t>(kExpertChunk, x.n_expert - e0);
        const struct { uint64_t base, stride; std::vector<uint8_t>* buf; } rd[3] = {
            {x.gate_file_off, gb, &bg}, {x.up_file_off, gb, &bu}, {x.down_file_off, db, &bd}};
        for (const auto& r : rd) {
            if (detail::seek64(f.get(), r.base + (uint64_t) e0 * r.stride) != 0 ||
                std::fread(r.buf->data(), 1, (size_t) (r.stride * (uint64_t) n), f.get()) != (size_t) (r.stride * (uint64_t) n)) {
                err = "read failed at expert " + std::to_string(e0) + " of " + gguf_path;
                return false;
            }
        }
        for (int64_t i = 0; i < n; ++i) {
            std::memcpy(blob.data(), bg.data() + (size_t) (i * (int64_t) gb), (size_t) gb);
            std::memcpy(blob.data() + x.up_off, bu.data() + (size_t) (i * (int64_t) gb), (size_t) gb);
            std::memcpy(blob.data() + x.down_off, bd.data() + (size_t) (i * (int64_t) db), (size_t) db);
            if (!on_expert(e0 + i, blob.data(), blob.size())) { err = "stopped by the callback at expert " + std::to_string(e0 + i); return false; }
        }
    }
    return true;
}

}  // namespace archi_own::mtp_gguf_q4
