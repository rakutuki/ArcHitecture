// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/conv_disk_codec_b70.hpp - Phase 23: the conversation folder's floating-point compression, written in-tree
// (no external library): the ACZ1 format, a byte shuffle plus an LZ4-style block coder, run in parallel over 256 KiB
// sub-blocks.  Header only, host only.
//
// ACZ1, all integers little-endian:
//   header, 20 bytes:   magic "ACZ1" | u8 version = 1 | u8 typesize (1..4) | u16 flags = 0 | u32 raw_len | u32 num_blocks |
//                       u32 block_size (262144 as written; any value > 0 is read)
//   then for each sub-block b in [0, num_blocks):  u32 entry, then the payload
//     entry bit 31 = 1: stored raw, the payload is the sub-block's bytes (min(block_size, rest))
//     entry bit 31 = 0: the low 31 bits are the payload length; the payload is the LZ4 block coding of the sub-block after
//                       a byte shuffle (when typesize > 1 and the sub-block holds at least one element: every element's
//                       byte 0, then every byte 1, ...; the remainder of len % typesize bytes follows unchanged)
//   A sub-block is stored compressed only when that is smaller than the raw bytes, so the worst case is 4 + len per
//   sub-block.  The reader checks the header, every entry against the buffer, every LZ4 offset and length, and that the
//   buffer is consumed exactly; any violation refuses the whole chunk.
#pragma once

#include "conversation_disk_b70.hpp"
#include "cpu_pool_b70.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace archi_own::conv_disk_codec {

namespace cd = archi_own::conv_disk;

inline constexpr std::size_t kHeaderBytes = 20;
inline constexpr std::uint32_t kBlockSize = 262144;
inline constexpr std::size_t kParallelMinBytes = 512u * 1024u;
inline constexpr int kMaxThreads = 8;

inline constexpr bool can_compress() noexcept { return true; }

namespace detail {

inline void put32(std::uint8_t* p, std::uint32_t v) noexcept {
    p[0] = (std::uint8_t) v;
    p[1] = (std::uint8_t) (v >> 8);
    p[2] = (std::uint8_t) (v >> 16);
    p[3] = (std::uint8_t) (v >> 24);
}
inline std::uint32_t get32(const std::uint8_t* p) noexcept {
    return (std::uint32_t) p[0] | ((std::uint32_t) p[1] << 8) | ((std::uint32_t) p[2] << 16) | ((std::uint32_t) p[3] << 24);
}

// ---- byte shuffle: element byte planes, the remainder (len % ts bytes) unchanged at the end ----
inline void shuffle(const std::uint8_t* src, std::size_t n, std::size_t ts, std::uint8_t* dst) noexcept {
    const std::size_t ne = n / ts;
    for (std::size_t b = 0; b < ts; ++b)
        for (std::size_t i = 0; i < ne; ++i) dst[b * ne + i] = src[i * ts + b];
    std::memcpy(dst + ne * ts, src + ne * ts, n - ne * ts);
}
inline void unshuffle(const std::uint8_t* src, std::size_t n, std::size_t ts, std::uint8_t* dst) noexcept {
    const std::size_t ne = n / ts;
    for (std::size_t b = 0; b < ts; ++b)
        for (std::size_t i = 0; i < ne; ++i) dst[i * ts + b] = src[b * ne + i];
    std::memcpy(dst + ne * ts, src + ne * ts, n - ne * ts);
}

// ---- LZ4 block coder (the standard token format: 4-bit literal length, 4-bit match length - 4, u16 offset) ----
inline constexpr int kHashBits = 12;
inline constexpr std::size_t kMfLimit = 12;      // a match starts at least 12 bytes before the end
inline constexpr std::size_t kLastLiterals = 5;  // the last 5 bytes are literals

inline std::uint32_t load32(const std::uint8_t* p) noexcept {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// Writes the length extension bytes of a field whose nibble holds 15; false when `cap` would be exceeded.
inline bool put_len(std::uint8_t*& op, const std::uint8_t* oend, std::size_t rest) noexcept {
    while (rest >= 255) {
        if (op >= oend) return false;
        *op++ = 255;
        rest -= 255;
    }
    if (op >= oend) return false;
    *op++ = (std::uint8_t) rest;
    return true;
}

// One sequence: `lit` literals from `anchor`, then (offset, mlen >= 4) unless mlen == 0 (the closing sequence).
inline bool emit(std::uint8_t*& op, const std::uint8_t* oend, const std::uint8_t* anchor, std::size_t lit,
                 std::size_t offset, std::size_t mlen) noexcept {
    if (op >= oend) return false;
    std::uint8_t* token = op++;
    *token = (std::uint8_t) ((lit >= 15 ? 15 : lit) << 4);
    if (lit >= 15 && !put_len(op, oend, lit - 15)) return false;
    if ((std::size_t) (oend - op) < lit) return false;
    std::memcpy(op, anchor, lit);
    op += lit;
    if (mlen == 0) return true;
    if (oend - op < 2) return false;
    *op++ = (std::uint8_t) offset;
    *op++ = (std::uint8_t) (offset >> 8);
    const std::size_t m = mlen - 4;
    *token = (std::uint8_t) (*token | (m >= 15 ? 15 : m));
    return m < 15 || put_len(op, oend, m - 15);
}

// Compresses src[0, n) into dst[0, cap); returns the size, or 0 when it does not fit in `cap`.
inline std::size_t lz4_compress(const std::uint8_t* src, std::size_t n, std::uint8_t* dst, std::size_t cap) {
    std::uint8_t* op = dst;
    const std::uint8_t* const oend = dst + cap;
    std::size_t anchor = 0, ip = 0;
    if (n >= kMfLimit + 1) {
        std::uint32_t table[1u << kHashBits];
        std::memset(table, 0, sizeof table);
        const std::size_t mf_limit = n - kMfLimit;        // a match starts at ip < mf_limit
        const std::size_t match_limit = n - kLastLiterals;  // a match ends at or before this
        while (ip < mf_limit) {
            const std::uint32_t seq = load32(src + ip);
            const std::uint32_t h = (seq * 2654435761u) >> (32 - kHashBits);
            const std::size_t ref = table[h];
            table[h] = (std::uint32_t) ip;
            if (ref < ip && ip - ref <= 65535 && load32(src + ref) == seq) {
                std::size_t mlen = 4;
                while (ip + mlen < match_limit && src[ref + mlen] == src[ip + mlen]) ++mlen;
                if (!emit(op, oend, src + anchor, ip - anchor, ip - ref, mlen)) return 0;
                ip += mlen;
                anchor = ip;
            } else {
                ip += 1 + ((ip - anchor) >> 6);   // skip faster through incompressible data
            }
        }
    }
    if (!emit(op, oend, src + anchor, n - anchor, 0, 0)) return 0;
    return (std::size_t) (op - dst);
}

// Decodes exactly `csize` bytes into exactly `blen` bytes; false on any violation.
inline bool lz4_decompress(const std::uint8_t* in, std::size_t csize, std::uint8_t* out, std::size_t blen) noexcept {
    std::size_t ip = 0, op = 0;
    for (;;) {
        if (ip >= csize) return false;
        const unsigned token = in[ip++];
        std::size_t lit = token >> 4;
        if (lit == 15) {
            for (;;) {
                if (ip >= csize) return false;
                const unsigned b = in[ip++];
                lit += b;
                if (lit > blen) return false;
                if (b != 255) break;
            }
        }
        if (lit > csize - ip || lit > blen - op) return false;
        std::memcpy(out + op, in + ip, lit);
        ip += lit;
        op += lit;
        if (ip == csize) break;   // the closing sequence has literals only
        if (csize - ip < 2) return false;
        const std::size_t off = (std::size_t) in[ip] | ((std::size_t) in[ip + 1] << 8);
        ip += 2;
        if (off == 0 || off > op) return false;
        std::size_t mlen = token & 15;
        if (mlen == 15) {
            for (;;) {
                if (ip >= csize) return false;
                const unsigned b = in[ip++];
                mlen += b;
                if (mlen > blen) return false;
                if (b != 255) break;
            }
        }
        mlen += 4;
        if (mlen > blen - op) return false;
        std::uint8_t* d = out + op;
        const std::uint8_t* s = d - off;
        if (off >= mlen) std::memcpy(d, s, mlen);
        else
            for (std::size_t i = 0; i < mlen; ++i) d[i] = s[i];
        op += mlen;
    }
    return op == blen && ip == csize;
}

// Runs fn(index) for index in [0, count) on up to `threads` threads (the caller is one of them); false when any returned false.
template <class Fn>
inline bool run_parallel(std::size_t count, std::size_t threads, Fn&& fn) {
    std::atomic<std::size_t> next{0};
    std::atomic<bool> ok{true};
    auto worker = [&] {
        for (;;) {
            const std::size_t i = next.fetch_add(1);
            if (i >= count) return;
            if (ok.load(std::memory_order_relaxed) && !fn(i)) ok.store(false);
        }
    };
    std::vector<std::thread> pool;
    if (threads > 1) {
        pool.reserve(threads - 1);
        for (std::size_t t = 1; t < threads; ++t) {
            try {
                pool.emplace_back(worker);
            } catch (...) {
                break;   // fewer helpers; the calling thread drains the rest
            }
        }
    }
    worker();
    for (std::thread& t : pool) t.join();
    return ok.load();
}

inline std::size_t thread_count(std::size_t len, std::size_t blocks) {
    if (blocks < 2 || len < kParallelMinBytes) return 1;
    const int cpus = std::clamp(archi_own::cpu_pool_b70::start_affinity_cpu_count(), 1, kMaxThreads);
    return std::min<std::size_t>(blocks, (std::size_t) cpus);
}

struct Packed {
    std::vector<std::uint8_t> bytes;
    std::uint32_t entry = 0;
};

// One sub-block: shuffled and LZ4-coded when that is smaller, else stored raw.
inline bool compress_block(const std::uint8_t* src, std::size_t blen, std::size_t ts, Packed& out) {
    out.bytes.resize(blen);
    if (blen >= 2) {
        std::vector<std::uint8_t> shuffled;
        const std::uint8_t* in = src;
        if (ts > 1 && blen >= ts) {
            shuffled.resize(blen);
            shuffle(src, blen, ts, shuffled.data());
            in = shuffled.data();
        }
        const std::size_t c = lz4_compress(in, blen, out.bytes.data(), blen - 1);
        if (c != 0 && c < blen) {
            out.bytes.resize(c);
            out.entry = (std::uint32_t) c;
            return true;
        }
    }
    std::memcpy(out.bytes.data(), src, blen);
    out.entry = 0x80000000u;
    return true;
}

} // namespace detail

/// Packs src[0, len) into dst[0, cap); returns the packed size, or -1 when it does not fit or `len` is out of range.
inline std::int64_t compress(int typesize, const std::uint8_t* src, std::size_t len, std::uint8_t* dst, std::size_t cap) {
    using namespace detail;
    if (len > 0xFFFFFFFFu || cap < kHeaderBytes) return -1;
    const std::size_t ts = typesize >= 1 && typesize <= 4 ? (std::size_t) typesize : 1;
    const std::size_t blocks = (len + kBlockSize - 1) / kBlockSize;
    std::vector<Packed> packed(blocks);
    const bool ok = run_parallel(blocks, thread_count(len, blocks), [&](std::size_t b) {
        const std::size_t off = b * (std::size_t) kBlockSize;
        return compress_block(src + off, std::min<std::size_t>(kBlockSize, len - off), ts, packed[b]);
    });
    if (!ok) return -1;
    std::size_t need = kHeaderBytes;
    for (const Packed& p : packed) need += 4 + p.bytes.size();
    if (need > cap) return -1;
    dst[0] = 'A';
    dst[1] = 'C';
    dst[2] = 'Z';
    dst[3] = '1';
    dst[4] = 1;
    dst[5] = (std::uint8_t) ts;
    dst[6] = 0;
    dst[7] = 0;
    put32(dst + 8, (std::uint32_t) len);
    put32(dst + 12, (std::uint32_t) blocks);
    put32(dst + 16, kBlockSize);
    std::size_t pos = kHeaderBytes;
    for (const Packed& p : packed) {
        put32(dst + pos, p.entry);
        std::memcpy(dst + pos + 4, p.bytes.data(), p.bytes.size());
        pos += 4 + p.bytes.size();
    }
    return (std::int64_t) pos;
}

/// Unpacks `bytes` bytes at `packed` into dst[0, len); false when the buffer is not a valid ACZ1 image of exactly `len` bytes.
inline bool decompress(const std::uint8_t* packed, std::size_t bytes, std::uint8_t* dst, std::size_t len) {
    using namespace detail;
    if (bytes < kHeaderBytes || std::memcmp(packed, "ACZ1", 4) != 0 || packed[4] != 1) return false;
    const std::size_t ts = packed[5];
    const std::uint32_t flags = (std::uint32_t) packed[6] | ((std::uint32_t) packed[7] << 8);
    const std::uint32_t raw_len = get32(packed + 8), num_blocks = get32(packed + 12), block_size = get32(packed + 16);
    if (ts < 1 || ts > 4 || flags != 0 || raw_len != len || block_size == 0) return false;
    if ((std::uint64_t) num_blocks != ((std::uint64_t) len + block_size - 1) / block_size) return false;
    if (num_blocks > (bytes - kHeaderBytes) / 4) return false;   // every sub-block holds at least its 4-byte entry
    struct Item {
        std::size_t in_off, csize;   // payload position and length
        bool raw;
    };
    std::vector<Item> items(num_blocks);
    std::size_t in_pos = kHeaderBytes;
    for (std::uint32_t b = 0; b < num_blocks; ++b) {
        if (bytes - in_pos < 4) return false;
        const std::uint32_t entry = get32(packed + in_pos);
        in_pos += 4;
        const std::size_t blen = std::min<std::size_t>(block_size, len - (std::size_t) b * block_size);
        const bool raw = (entry & 0x80000000u) != 0;
        if (raw && (entry & 0x7FFFFFFFu) != 0) return false;   // reserved bits of a raw entry must be zero
        const std::size_t csize = raw ? blen : (std::size_t) (entry & 0x7FFFFFFFu);
        if (csize > bytes - in_pos) return false;
        items[b] = {in_pos, csize, raw};
        in_pos += csize;
    }
    if (in_pos != bytes) return false;
    return run_parallel(num_blocks, thread_count(len, num_blocks), [&](std::size_t b) {
        const std::size_t off = b * (std::size_t) block_size;
        const std::size_t blen = std::min<std::size_t>(block_size, len - off);
        const Item& it = items[b];
        if (it.raw) {
            std::memcpy(dst + off, packed + it.in_off, blen);
            return true;
        }
        if (ts > 1 && blen >= ts) {
            std::vector<std::uint8_t> shuffled(blen);
            if (!lz4_decompress(packed + it.in_off, it.csize, shuffled.data(), blen)) return false;
            unshuffle(shuffled.data(), blen, ts, dst + off);
            return true;
        }
        return lz4_decompress(packed + it.in_off, it.csize, dst + off, blen);
    });
}

inline cd::Codec make_codec(std::size_t chunk_bytes, int kv_f16) {
    cd::Codec c;
    c.chunk_bytes = chunk_bytes;
    c.kv_f16 = kv_f16;
    c.available = true;
    c.min_packed = kHeaderBytes;
    c.max_overhead = kHeaderBytes + 4 * ((chunk_bytes + (kBlockSize - 1)) / kBlockSize) + 64;
    c.compress_fn = [](int typesize, const std::uint8_t* src, std::size_t len, std::uint8_t* dst, std::size_t cap) -> std::int64_t {
        return compress(typesize, src, len, dst, cap);
    };
    c.decompress_fn = [](const std::uint8_t* packed, std::size_t bytes, std::uint8_t* dst, std::size_t len) -> bool {
        return decompress(packed, bytes, dst, len);
    };
    c.wide_scope = [] {
        using archi_own::cpu_pool_b70::WideAffinity;
        return std::shared_ptr<void>(new WideAffinity, [](void* p) { delete static_cast<WideAffinity*>(p); });
    };
    return c;
}

template <class OptsT, class EntriesT>
inline std::size_t expire_disk(bool enabled, const OptsT& options, EntriesT& entries, std::size_t& folder_bytes) {
    if (!enabled) return 0;
    return cd::expire(options, entries, folder_bytes);
}

template <class OptsT, class EntriesT>
inline bool open_disk(bool& enabled, OptsT& options_field, EntriesT& entries, std::size_t& folder_bytes,
                      OptsT new_options, const cd::Codec& codec, std::string& error) {
    enabled = false;
    entries.clear();
    options_field = std::move(new_options);
    if (!cd::prepare_folder(options_field, codec, error)) return false;
    enabled = true;
    (void) expire_disk(enabled, options_field, entries, folder_bytes);
    cd::index_folder(options_field, entries);
    return true;
}

template <class OptsT, class EntriesT, class ImageT, class ChainHoldsFn>
inline bool save_disk(bool enabled, const OptsT& options, EntriesT& entries, std::size_t& folder_bytes,
                      const ImageT& image, const cd::Codec& codec, ChainHoldsFn&& chain_holds,
                      std::size_t& written, std::string& error) {
    written = 0;
    if (!enabled) return true;
    return cd::save(options, entries, folder_bytes, image, codec, std::forward<ChainHoldsFn>(chain_holds), written, error);
}

template <class OptsT, class EntriesT, class ImageT, class KvSourcesT, class ChainHoldsFn>
inline bool save_streamed_disk(bool enabled, const OptsT& options, EntriesT& entries, std::size_t& folder_bytes,
                               const ImageT& meta, const KvSourcesT& kv, const cd::Codec& codec,
                               ChainHoldsFn&& chain_holds, std::size_t& written, std::string& error) {
    written = 0;
    if (!enabled) return true;
    return cd::save_streamed(options, entries, folder_bytes, meta, kv, codec,
                             std::forward<ChainHoldsFn>(chain_holds), written, error);
}

} // namespace archi_own::conv_disk_codec
