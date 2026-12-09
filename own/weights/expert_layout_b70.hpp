// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/weights/expert_layout_b70.hpp - CPU feature probes and the native expert layout reader.
//
// Independent of strata/ (no strata, sycl or ggml header).  Two parts:
//   * CPUID probes (AVX-512 / AVX2 / AVX-VNNI / hybrid gather / brand string), one function each; the env knobs
//     (ARCHI_FORCE_AVX2, ARCHI_NO_AVXVNNI, ARCHI_IQ256_GATHER) are read where the engine read them.
//   * load_native_layout: native_experts.txt (v2-v5, xs1-xs2) + hadamard.txt -> a layout.  The layout and the
//     per-layer format are template parameters (`Layout`: native, n_layers, n_expert, fmt, offset, bytes,
//     gguf_off, gguf_file, version, max_blob, total; `Fmt`: bytes, n_embd, n_ff, gu_type, d_type, had_*,
//     *_signs).  What needs the engine (native_fmt, the process-wide Hadamard spec) comes in through `Ops`.
// The arithmetic and every message are the engine's (src/kernels/cpu/expert_layout.cpp, before the move).
#pragma once

#include "../runtime/ops_fwd_b70.hpp"
#include "runtime/env_b70.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace archi_own::expert_layout_b70 {

// ---------------------------------------------------------------- CPUID
inline void cpuid_regs(unsigned leaf, unsigned sub, unsigned r[4]) {
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, (int) leaf, (int) sub);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

inline unsigned long long read_xcr0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long) hi << 32) | lo;
#endif
}

/// AVX-512 F, BW, VL, VNNI, VBMI as CPUID 7.0 reports them (no OS check).
struct Avx512Bits {
    bool f = false, bw = false, vl = false, vnni = false, vbmi = false;
    bool usable() const { return f && bw && vl && vnni && vbmi; }
};
inline Avx512Bits avx512_bits() {
    Avx512Bits b;
    unsigned r[4] = {0, 0, 0, 0};
    cpuid_regs(0, 0, r);
    if (r[0] < 7) return b;
    cpuid_regs(7, 0, r);
    const unsigned ebx = r[1], ecx = r[2];
    b.f = (ebx >> 16) & 1u;
    b.bw = (ebx >> 30) & 1u;
    b.vl = (ebx >> 31) & 1u;
    b.vnni = (ecx >> 11) & 1u;
    b.vbmi = (ecx >> 1) & 1u;
    return b;
}

/// "missing AVX512F AVX512BW ..." for the bits a CPU lacks; "ok" when nothing is missing.  Into `buf`.
inline const char* missing_text(const Avx512Bits& b, char* buf, size_t cap) {
    if (b.usable()) return "ok";
    std::snprintf(buf, cap, "missing %s%s%s%s%s", b.f ? "" : "AVX512F ", b.bw ? "" : "AVX512BW ", b.vl ? "" : "AVX512VL ",
                  b.vnni ? "" : "AVX512-VNNI ", b.vbmi ? "" : "AVX512-VBMI");
    return buf;
}

/// The CPU and the OS run the AVX-512 kernels (F, BW, VL, VNNI, VBMI; the OS saves the state).  ARCHI_FORCE_AVX2=1 / ARCHI_FORCE_AVX2=1: no.
inline bool avx512_ok() {
    static const bool ok = [] {
        if (const char* f = archi::env::get("ARCHI_FORCE_AVX2"); f != nullptr && f[0] == '1') return false;
        if (const char* f = archi::env::get("ARCHI_FORCE_AVX2"); f != nullptr && f[0] == '1') return false;
        unsigned r[4] = {0, 0, 0, 0};
        cpuid_regs(0, 0, r);
        if (r[0] < 7) return false;
        cpuid_regs(1, 0, r);
        if (!((r[2] >> 27) & 1u)) return false;             // OSXSAVE
        if ((read_xcr0() & 0xE6) != 0xE6) return false;     // the OS saves the AVX-512 state
        cpuid_regs(7, 0, r);
        const unsigned ebx = r[1], ecx = r[2];
        return ((ebx >> 16) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u) && ((ecx >> 11) & 1u) && ((ecx >> 1) & 1u);
    }();
    return ok;
}

/// AVX, AVX2, FMA, F16C and the OS state for them.
inline bool avx2_ok() {
    static const bool ok = [] {
        unsigned r[4] = {0, 0, 0, 0};
        cpuid_regs(0, 0, r);
        if (r[0] < 7) return false;
        cpuid_regs(1, 0, r);
        const unsigned ecx1 = r[2];
        // FMA (12), OSXSAVE (27), AVX (28), F16C (29)
        if (!((ecx1 >> 12) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 29) & 1u)) return false;
        if ((read_xcr0() & 0x6) != 0x6) return false;       // the OS saves the SSE and AVX state
        cpuid_regs(7, 0, r);
        return ((r[1] >> 5) & 1u) != 0;                     // AVX2
    }();
    return ok;
}

/// AVX-VNNI (CPUID 7.1 EAX bit 4) on top of AVX2.  `build_has` is whether the build compiled those kernels.
/// ARCHI_NO_AVXVNNI=1 answers no.
inline bool avxvnni_ok(bool build_has) {
    if (!build_has) return false;
    static const bool ok = [] {
        if (const char* e = archi::env::get("ARCHI_NO_AVXVNNI"); e != nullptr && e[0] == '1') return false;
        if (const char* e = archi::env::get("ARCHI_NO_AVXVNNI"); e != nullptr && e[0] == '1') return false;
        if (!avx2_ok()) return false;
        unsigned r[4] = {0, 0, 0, 0};
        cpuid_regs(0, 0, r);
        if (r[0] < 7) return false;
        cpuid_regs(7, 0, r);
        if (r[0] < 1) return false;                         // no sub-leaf 1
        cpuid_regs(7, 1, r);
        return ((r[0] >> 4) & 1u) != 0;
    }();
    return ok;
}

/// ARCHI_IQ256_GATHER: -1 unset or empty, else 1 for a non-zero number and 0 for zero.
inline int iq256_gather_setting() {
    static const int s = [] {
        const char* v = archi::env::get("ARCHI_IQ256_GATHER");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::strtol(v, nullptr, 10) != 0 ? 1 : 0;
    }();
    return s;
}

/// AVX-VNNI on a hybrid CPU (7.0:EDX[15]).  Feature bits only, never a vendor string or a model.
inline bool gather_fast(bool avxvnni) {
    static const bool ok = [avxvnni] {
        if (!avxvnni) return false;
        unsigned r[4];
        cpuid_regs(7, 0, r);
        return ((r[3] >> 15) & 1u) != 0;
    }();
    return ok;
}

/// The CALLING THREAD runs on a performance core (CPUID 1Ah core type 40h), probed once per thread.
inline bool gather_fast_here(bool fast) {
    if (!fast) return false;
    static const unsigned max_leaf = [] { unsigned r[4]; cpuid_regs(0, 0, r); return r[0]; }();
    thread_local int here = -1;
    if (here < 0) {
        unsigned type = 0;
        if (max_leaf >= 0x1A) {
            unsigned r[4];
            cpuid_regs(0x1A, 0, r);
            type = r[0] >> 24;
        }
        here = type == 0x40 ? 1 : 0;   // 40h a performance core, 20h an E-core
    }
    return here == 1;
}

/// The brand string (CPUID 0x80000002..4), trimmed; "unknown" when the CPU has none.
inline std::string cpu_name() {
    unsigned r[12] = {};
    unsigned x[4] = {};
    cpuid_regs(0x80000000u, 0, x);
    if (x[0] < 0x80000004u) return "unknown";
    for (unsigned i = 0; i < 3; ++i) {
        cpuid_regs(0x80000002u + i, 0, x);
        for (int j = 0; j < 4; ++j) r[i * 4 + j] = x[j];
    }
    char s[49] = {};
    std::memcpy(s, r, 48);
    std::string name(s);
    const size_t b0 = name.find_first_not_of(' '), b1 = name.find_last_not_of(' ');
    return b0 == std::string::npos ? std::string("unknown") : name.substr(b0, b1 - b0 + 1);
}

// ---------------------------------------------------------------- the native_experts.txt reader
/// One name -> three; "gate,up,down" (an empty field: the --native shard) -> three; three names with "-" for the
/// --native shard -> three.  Empty in, empty out.  False for any other count.
inline bool split_shards(std::vector<std::string>& files) {
    if (files.size() == 1 && files[0].find(',') != std::string::npos) {
        const std::string col = files[0];
        files.clear();
        for (size_t from = 0;;) {
            const size_t comma = col.find(',', from);
            files.push_back(col.substr(from, comma == std::string::npos ? comma : comma - from));
            if (comma == std::string::npos) break;
            from = comma + 1;
        }
    }
    for (auto& f : files)
        if (f == "-") f.clear();
    if (files.size() == 1) {
        const std::string one = files[0];
        files.assign(3, one);
    }
    return files.empty() || files.size() == 3;
}

/// Reads `<pack_dir>/native_experts.txt` when it exists (else the canonical layout: `canon_blob` bytes, every
/// layer alike).  `native_enabled`: the engine has the native kernels (ARCHI_NATIVE_EXPERTS); without them a
/// native pack is refused.  `Ops` (all static):
///   bool native_fmt(int gate_type, int down_type, int64_t H, int64_t FF, Fmt& out, std::string& err)
///   bool hadamard_install(bool have, const std::string& path, int64_t n_layers, std::string& err)
///        parse `path` when `have` (false on a bad file), else install the empty spec
///   bool had_any(); int had_block(); bool had_gu(int64_t l); bool had_down(int64_t l); bool had_has_signs();
///   const float* had_signs(int width)
/// On success `out` is the layout; on failure `out` is untouched and `err` says why.
template <class Layout, class Fmt, class Ops>
inline bool load_native_layout(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, int64_t H, int64_t FF,
                               uint64_t canon_blob, bool native_enabled, Layout& out, std::string& err) {
    Layout L;
    L.n_layers = n_layers;
    L.n_expert = n_expert;
    std::ifstream in(pack_dir + "/native_experts.txt");
    if (!in) {
        L.total = (uint64_t) n_layers * (uint64_t) n_expert * canon_blob;
        (void) Ops::hadamard_install(false, std::string(), n_layers, err);
        out = L;
        return true;
    }
    if (!native_enabled) {
        err = "this pack has native (IQ) experts but the engine was built without ARCHI_NATIVE_EXPERTS";
        return false;
    }
    L.native = true;
    L.fmt.resize((size_t) n_layers);
    L.offset.assign((size_t) n_layers, ~0ull);
    L.bytes.assign((size_t) n_layers, 0);
    L.max_blob = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            if (!line.empty() && line[0] == '#') {
                // The version: the canonical "# architec native experts vN" (v2-v5, same semantics as the legacy
                // "# strata native experts vN") or the legacy "# xestrata native experts xsN" (xs1-xs2), numbered
                // apart so neither is taken for the other.  A version this engine does not know may mean columns it
                // would misread, so it is refused.
                static const char arch_tag[] = "# architec native experts v", up_tag[] = "# strata native experts v",
                                  xs_tag[] = "# xestrata native experts xs";
                const bool arch = line.compare(0, sizeof arch_tag - 1, arch_tag) == 0;
                const bool up = arch || line.compare(0, sizeof up_tag - 1, up_tag) == 0;
                const bool xs = line.compare(0, sizeof xs_tag - 1, xs_tag) == 0;
                if (up || xs) {
                    const char* num = line.c_str() + (arch ? sizeof arch_tag : up ? sizeof up_tag : sizeof xs_tag) - 1;
                    const int v = (int) std::strtol(num, nullptr, 10);
                    // xs2: xs1's lines with Hadamard-folded experts (hadamard.txt), what upstream's v5 says
                    L.version = up ? v : v >= 2 ? 5 : 4;
                    if (v > (up ? 5 : 2)) {
                        err = std::string("native_experts.txt is ") + (up ? "v" : "xs") + std::to_string(v) +
                              "; this engine reads architec/strata v2-v5 and legacy xestrata xs1-xs2 (repack with this "
                              "checkout's tools/iq_pack.py)";
                        return false;
                    }
                }
                // v3 packs record their expert count in the header (a pruned model ships fewer experts than the
                // canonical geometry the caller passes), so the header wins.
                const size_t at = line.find("(n_expert ");
                if (at != std::string::npos) L.n_expert = std::atoll(line.c_str() + at + 10);
            }
            continue;
        }
        std::istringstream ss(line);
        long long l = -1, gt = -1, dt = -1;
        unsigned long long off = 0, blob = 0, go = 0, uo = 0, dox = 0;
        if (!(ss >> l >> gt >> dt >> off >> blob) || l < 0 || l >= n_layers) {
            err = "native_experts.txt: a malformed line: " + line;
            return false;
        }
        Fmt f;
        if (!Ops::native_fmt((int) gt, (int) dt, H, FF, f, err)) return false;
        if (f.bytes != blob) {
            err = "native_experts.txt: layer " + std::to_string(l) + " blob is " + std::to_string(blob) +
                  " B but its formats make " + std::to_string(f.bytes);
            return false;
        }
        if (ss >> go >> uo >> dox) {   // v2 lines: the GGUF offsets
            if (L.gguf_off.empty()) L.gguf_off.assign((size_t) (3 * n_layers), 0);
            L.gguf_off[(size_t) (3 * l)] = go;
            L.gguf_off[(size_t) (3 * l + 1)] = uo;
            L.gguf_off[(size_t) (3 * l + 2)] = dox;
            // The shards (file names beside --native): one for the layer, or one per role.  A GGUF name has no
            // comma or space.
            std::vector<std::string> files;
            for (std::string file; ss >> file;) files.push_back(file);
            if (!split_shards(files)) {
                err = "native_experts.txt: layer " + std::to_string(l) + ": the shard column is one name, "
                      "gate,up,down or three names, not: " + line;
                return false;
            }
            if (!files.empty()) {
                if (L.gguf_file.empty()) L.gguf_file.assign((size_t) (3 * n_layers), std::string());
                for (int r = 0; r < 3; ++r) L.gguf_file[(size_t) (3 * l + r)] = files[(size_t) r];
            }
        }
        L.fmt[(size_t) l] = f;
        L.offset[(size_t) l] = off;
        L.bytes[(size_t) l] = blob;
        if (blob > L.max_blob) L.max_blob = blob;
    }
    uint64_t at = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if (L.offset[(size_t) l] != at) {
            err = "native_experts.txt: layer " + std::to_string(l) + " is missing or not contiguous";
            return false;
        }
        at += L.bytes[(size_t) l] * (uint64_t) L.n_expert;
    }
    L.total = at;
    // v5: Hadamard-folded experts.  The pack must say which layers are rotated and with what signs; a v5 pack
    // without hadamard.txt (or the reverse) is refused, never run unrotated.
    {
        std::ifstream probe(pack_dir + "/hadamard.txt");
        const bool have = (bool) probe;
        if (L.version >= 5 && !have) {
            err = "native_experts.txt v5 declares Hadamard-folded experts, but " + pack_dir + "/hadamard.txt is missing";
            return false;
        }
        if (have && L.version < 5) {
            err = pack_dir + "/hadamard.txt exists but native_experts.txt is v" + std::to_string(L.version) +
                  ": the pack is inconsistent (repack with tools/iq_pack.py)";
            return false;
        }
        if (!Ops::hadamard_install(have, pack_dir + "/hadamard.txt", n_layers, err)) return false;
        for (int64_t l = 0; Ops::had_any() && l < n_layers; ++l) {
            Fmt& f = L.fmt[(size_t) l];
            const int block = Ops::had_block();
            f.had_block = block;
            f.had_gu = Ops::had_gu(l);
            f.had_d = Ops::had_down(l);
            if ((f.had_gu && f.n_embd % block) || (f.had_d && f.n_ff % block)) {
                err = "hadamard.txt: block " + std::to_string(block) + " does not divide layer " + std::to_string(l) +
                      "'s expert widths";
                return false;
            }
            // the Q2_0 rows quantize their activations with Strata's own act_quant_any, which does not rotate
            if ((f.had_gu && f.gu_type == 42) || (f.had_d && f.d_type == 42)) {
                err = "hadamard.txt: layer " + std::to_string(l) + " folds a Q2_0 expert, which this engine cannot rotate";
                return false;
            }
            f.gu_signs = f.had_gu ? Ops::had_signs((int) f.n_embd) : nullptr;
            f.d_signs = f.had_d ? Ops::had_signs((int) f.n_ff) : nullptr;
            // explicit signs are per width: a width without a vector would silently mean identity signs
            if (Ops::had_has_signs() && ((f.had_gu && !f.gu_signs) || (f.had_d && !f.d_signs))) {
                err = "hadamard.txt: no sign vector for layer " + std::to_string(l) + "'s expert width";
                return false;
            }
        }
    }
    out = L;
    return true;
}

// ---------------------------------------------------------------- glue moved out of expert_layout.cpp (Phase 17 Track C4)
/// A feature struct with the engine's field names (avx512f, avx512bw, avx512vl, avx512_vnni, avx512_vbmi) from CPUID.
template <class Features>
inline Features features_from_cpuid() {
    const Avx512Bits b = avx512_bits();
    Features f;
    f.avx512f = b.f;
    f.avx512bw = b.bw;
    f.avx512vl = b.vl;
    f.avx512_vnni = b.vnni;
    f.avx512_vbmi = b.vbmi;
    return f;
}
/// missing_text over the engine's feature struct.
template <class Features>
inline const char* features_reason(const Features& f, char* buf, std::size_t n) {
    return missing_text(Avx512Bits{f.avx512f, f.avx512bw, f.avx512vl, f.avx512_vnni, f.avx512_vbmi}, buf, n);
}
/// cpu_require_expert_support's message and exit: the engine needs AVX512-VNNI and AVX512-VBMI.
[[noreturn]] inline void exit_without_expert_support(const char* reason) {
    std::fprintf(stderr,
                 "architec: this CPU cannot run the expert kernel: %s.\n"
                 "        The engine needs AVX512-VNNI and AVX512-VBMI (Intel Ice Lake / AMD Zen 4 or newer).\n"
                 "        The scalar fallback exists for tests only and is far too slow to decode with.\n",
                 reason);
    std::exit(1);
}

/// CpuFeatures::reason() over a caller-owned static buffer.
template <class Features>
inline const char* features_reason_static(const Features& f) {
    static char buf[160];
    return features_reason(f, buf, sizeof buf);
}
/// cpu_require_expert_support: the CPU's features, and the message and exit when they are not usable.
template <class Features>
inline void require_expert_support() {
    const Features f = features_from_cpuid<Features>();
    if (!f.usable()) exit_without_expert_support(f.reason());
}
/// The AVX-512 kernel when the CPU has AVX-512, else the AVX2 one (`Ops::avx512_ok`, `Ops::*_avx512`, `Ops::*_avx2`).
template <class Ops, class... A>
inline void q2_rows_any(A&&... a) {
    if (Ops::avx512_ok()) Ops::q2_rows_avx512(static_cast<A&&>(a)...);
    else Ops::q2_rows_avx2(static_cast<A&&>(a)...);
}
template <class Ops, class... A>
inline void act_quant_any(A&&... a) {
    if (Ops::avx512_ok()) Ops::act_quant_avx512(static_cast<A&&>(a)...);
    else Ops::act_quant_avx2(static_cast<A&&>(a)...);
}

/// Phase 20: ctrl=1 of expert_layout.cpp - parse (when the pack has a hadamard.txt) and install the process-wide spec.
template <class Spec, class ParseFn, class SetFn>
inline bool hadamard_install(bool have, const std::string& path, int64_t n_layers, std::string& err, ParseFn&& parse, SetFn&& set) {
    Spec h;
    if (have && !parse(path, n_layers, h, err)) return false;
    set(std::move(h));
    return true;
}

/// Phase 20: the Hadamard queries load_native_layout asks of its Ops, over `D::spec()` and `D::signs(width)`.
template <class D>
struct HadamardAccess {
    static bool had_any() { return D::spec().any(); }
    static int had_block() { return D::spec().block; }
    static bool had_gu(int64_t l) { return D::spec().gu(l); }
    static bool had_down(int64_t l) { return D::spec().down(l); }
    static bool had_has_signs() { return !D::spec().signs.empty(); }
    static const float* had_signs(int width) { return D::signs(width); }
};

}  // namespace archi_own::expert_layout_b70
