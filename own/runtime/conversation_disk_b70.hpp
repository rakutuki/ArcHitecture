// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/conversation_disk_b70.hpp - ArcHitecture M7-2 (B2): the parked conversations on disk (.xsc files).
// Header only, C++20, standard library plus the C file calls; no strata/ header and no compression library.  The file
// layout, the hashes, the checkpoint choice, the expiry and the refusal messages are the ones
// src/core/conversation_disk.cpp had before this move, so a folder written by either side is read by the other.
//
// ODR isolation: compression is a plain callback struct (Codec).  Whatever library the build has lives in the adapter's
// translation unit; this header sees only std::function.  The saved-image, entry and K/V-source types are the engine's,
// so the operations are templates over them (members used: see each function).  The adapter names them.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace archi_own::conv_disk {

namespace fs = std::filesystem;

// ---- the file's fixed numbers
inline constexpr char kMagic[4] = {'X', 'S', 'C', 'V'};
inline constexpr uint32_t kVersion = 1;
inline constexpr uint8_t kCodecNone = 0, kCodecPacked = 1;
inline constexpr const char* kExtension = ".xsc";
inline constexpr uint64_t kMaxHeader = uint64_t{1} << 30;   // a header is the token IDs and a few hundred bytes more
inline constexpr uint64_t kMaxLayers = 4096;                // K/V layers in a file: far more than any model has
inline constexpr uint64_t kFnvOffset = 1469598103934665603ull, kFnvPrime = 1099511628211ull;
inline constexpr size_t kPartHeader = sizeof(uint64_t) + sizeof(uint8_t);
inline constexpr size_t kLayerHeader = sizeof(int32_t) + 6 * sizeof(int64_t);
static_assert(sizeof(int) == 4 && sizeof(uint32_t) == 4 && sizeof(uint64_t) == 8 && sizeof(int64_t) == 8,
              ".xsc stores fixed-width little-endian integers");
static_assert(kPartHeader == 9 && kLayerHeader == 52, ".xsc part and layer headers");

/// What the host supplies for compressed parts.  `available` false: compressed files are neither written nor read.
/// A chunk is `chunk_bytes` raw bytes (the last one shorter).  `compress_fn(typesize, src, len, dst, cap)` returns the
/// packed size (<= 0: failed).  `decompress_fn(packed, bytes, dst, len)` checks the packed chunk's own sizes against
/// `bytes` and `len` and fills `dst` (false: refused).  A packed chunk is `min_packed..len + max_overhead` bytes.
/// `wide_scope` (optional) returns a holder that widens the thread's CPU set while it lives.
struct Codec {
    bool available = false;
    size_t chunk_bytes = size_t{16} << 20;
    int kv_f16 = 0;                       // the K/V format id whose parts are 2-byte elements (the low 4 bits)
    size_t min_packed = 0, max_overhead = 0;
    std::function<int64_t(int typesize, const uint8_t* src, size_t len, uint8_t* dst, size_t cap)> compress_fn;
    std::function<bool(const uint8_t* packed, size_t bytes, uint8_t* dst, size_t len)> decompress_fn;
    std::function<std::shared_ptr<void>()> wide_scope;
    std::string missing_on_read = "compressed, and this build cannot read it";
    std::string missing_on_open = "compression is not available in this build";
};

namespace detail {

inline bool add(size_t& total, size_t n) {
    if (n > std::numeric_limits<size_t>::max() - total) return false;
    total += n;
    return true;
}

// FNV-1a over 64-bit words in four independent lanes, so a multi-GB file hashes at memory speed.  It detects damage; it
// is not a defence against a crafted file (the folder is the user's own, mode 0700).
class Hash {
public:
    void update(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_ += n;
        if (pending_) {
            const size_t take = std::min(n, sizeof block_ - pending_);
            std::memcpy(block_ + pending_, p, take);
            pending_ += take; p += take; n -= take;
            if (pending_ < sizeof block_) return;
            mix(block_);
            pending_ = 0;
        }
        for (; n >= sizeof block_; p += sizeof block_, n -= sizeof block_) mix(p);
        std::memcpy(block_, p, n);
        pending_ = n;
    }
    uint64_t digest() const {
        uint64_t h = kFnvOffset;
        for (uint64_t lane : lanes_) h = (h ^ lane) * kFnvPrime;
        for (size_t i = 0; i < pending_; ++i) h = (h ^ block_[i]) * kFnvPrime;
        h = (h ^ total_) * kFnvPrime;
        // splitmix64's finalizer spreads a multiply's high bits over the digest
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
        return h ^ (h >> 31);
    }
private:
    void mix(const uint8_t* p) {
        for (size_t i = 0; i < 4; ++i) {
            uint64_t w;
            std::memcpy(&w, p + 8 * i, 8);
            lanes_[i] = (lanes_[i] ^ w) * kFnvPrime;
        }
    }
    uint64_t lanes_[4] = {kFnvOffset, kFnvOffset ^ 1, kFnvOffset ^ 2, kFnvOffset ^ 3};
    uint8_t block_[32] = {};
    size_t pending_ = 0;
    uint64_t total_ = 0;
};

// ---- the header, built in memory (little-endian, as every machine this engine runs on)
template<class Key>
struct Header {
    std::string fingerprint;
    bool cvec = true;
    std::array<int64_t, 18> geometry{};
    std::vector<int32_t> ids;
    std::vector<Key> imgs;
    struct Checkpoint { uint64_t tokens = 0, images = 0, used = 0; };
    std::vector<Checkpoint> checkpoints;
    uint64_t payload = 0, body_hash = 0;
};

template<class T> void put(std::vector<uint8_t>& out, const T& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof v);
}

template<class Key>
std::vector<uint8_t> encode(const Header<Key>& h) {
    std::vector<uint8_t> out;
    put(out, (uint32_t) h.fingerprint.size());
    out.insert(out.end(), h.fingerprint.begin(), h.fingerprint.end());
    put(out, (uint8_t) h.cvec);
    for (int64_t v : h.geometry) put(out, v);
    put(out, (uint64_t) h.ids.size());
    for (int32_t v : h.ids) put(out, v);
    put(out, (uint64_t) h.imgs.size());
    for (const auto& k : h.imgs) { put(out, k.start); put(out, k.hash); }
    put(out, (uint64_t) h.checkpoints.size());
    for (const auto& c : h.checkpoints) { put(out, c.tokens); put(out, c.images); put(out, c.used); }
    put(out, h.payload);
    put(out, h.body_hash);
    return out;
}

class Reader {
public:
    Reader(const uint8_t* p, size_t n) : p_(p), n_(n) {}
    template<class T> bool get(T& v) {
        if (sizeof v > n_ - at_) return false;
        std::memcpy(&v, p_ + at_, sizeof v);
        at_ += sizeof v;
        return true;
    }
    bool bytes(void* dst, size_t n) {
        if (n > n_ - at_) return false;
        std::memcpy(dst, p_ + at_, n);
        at_ += n;
        return true;
    }
    size_t left() const { return n_ - at_; }
private:
    const uint8_t* p_;
    size_t n_, at_ = 0;
};

template<class Key>
bool decode(const std::vector<uint8_t>& raw, Header<Key>& h) {
    Reader r(raw.data(), raw.size());
    uint32_t fp = 0;
    uint8_t cvec = 0;
    uint64_t n = 0;
    if (!r.get(fp) || fp > r.left()) return false;
    h.fingerprint.resize(fp);
    if (!r.bytes(h.fingerprint.data(), fp) || !r.get(cvec) || cvec > 1) return false;
    h.cvec = cvec != 0;
    for (int64_t& v : h.geometry) if (!r.get(v)) return false;
    if (!r.get(n) || n > r.left() / sizeof(int32_t)) return false;
    h.ids.resize((size_t) n);
    for (int32_t& v : h.ids) if (!r.get(v)) return false;
    if (!r.get(n) || n > r.left() / 16) return false;
    h.imgs.resize((size_t) n);
    for (auto& k : h.imgs) if (!r.get(k.start) || !r.get(k.hash)) return false;
    if (!r.get(n) || n > r.left() / 24) return false;
    h.checkpoints.resize((size_t) n);
    for (auto& c : h.checkpoints) {
        if (!r.get(c.tokens) || !r.get(c.images) || !r.get(c.used) || c.tokens == 0 || c.tokens > h.ids.size() ||
            c.images > h.imgs.size() || (c.images < h.imgs.size() && (uint64_t) h.imgs[c.images].start < c.tokens) ||
            (c.images > 0 && (uint64_t) h.imgs[c.images - 1].start >= c.tokens))
            return false;
    }
    return r.get(h.payload) && r.get(h.body_hash) && r.left() == 0 && !h.ids.empty();
}

// The checkpoints a file keeps: the deepest, the chain's root, then the most recently used; in their chain order.
template<class Chain>
std::vector<size_t> kept_checkpoints(const Chain& all, size_t limit) {
    std::vector<size_t> order;
    if (all.empty() || limit == 0) return order;
    size_t deepest = 0, root = 0;
    for (size_t i = 1; i < all.size(); ++i) {
        if (all[i].ids.size() >= all[deepest].ids.size()) deepest = i;
        if (all[i].ids.size() < all[root].ids.size()) root = i;
    }
    order.push_back(deepest);
    if (root != deepest) order.push_back(root);
    std::vector<size_t> rest;
    for (size_t i = 0; i < all.size(); ++i) if (i != deepest && i != root) rest.push_back(i);
    std::stable_sort(rest.begin(), rest.end(), [&](size_t a, size_t b) { return all[a].used > all[b].used; });
    order.insert(order.end(), rest.begin(), rest.end());
    if (order.size() > limit) order.resize(limit);
    std::sort(order.begin(), order.end());
    return order;
}

template<class Checkpoint>
std::array<const std::vector<uint8_t>*, 5> state_parts(const Checkpoint& c) {
    return {&c.gdn, &c.ple, &c.tails, &c.dead, &c.block_pos};
}

// ---- the body: every running state (the live one first), then every K/V layer.  Each part is its size, its codec and
// its bytes.  Parts that compress (the DeltaNet states, the indexer rows, FP16 K/V) go through the Codec in chunks.
struct Writer {
    explicit Writer(const Codec& c) : codec(c) {}
    const Codec& codec;
    std::FILE* f = nullptr;
    Hash hash;
    bool ok = true;
    bool compress = false;
    std::vector<uint8_t> stage, packed;   // a chunk gathered from a buffer's segments, and its compressed form
    void write(const void* p, size_t n) {
        if (!ok || n == 0) return;
        ok = std::fwrite(p, 1, n, f) == n;
        hash.update(p, n);
    }
    template<class T> void value(const T& v) { write(&v, sizeof v); }
    // typesize: the element size the shuffle groups bytes by (2 or 4), 0 for a part stored as it is
    bool compressing(size_t n, int typesize) const { return compress && typesize > 0 && n > 0; }
    void raw_part(const void* p, size_t n, int typesize = 0) {
        value((uint64_t) n);
        if (!compressing(n, typesize)) {
            value(kCodecNone);
            write(p, n);
            return;
        }
        value(kCodecPacked);
        for (size_t at = 0; at < n && ok; at += codec.chunk_bytes)
            chunk(static_cast<const uint8_t*>(p) + at, std::min(codec.chunk_bytes, n - at), typesize);
    }
    template<class Buffer> void part(const Buffer& b, int typesize = 0) {
        value((uint64_t) b.size());
        if (!compressing(b.size(), typesize)) {
            value(kCodecNone);
            b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t) { write(p, n); return ok; });
            return;
        }
        value(kCodecPacked);
        for (size_t at = 0; at < b.size() && ok; at += codec.chunk_bytes) {
            const size_t len = std::min(codec.chunk_bytes, b.size() - at);
            const uint8_t* src = nullptr;
            b.visit(at, len, [&](const uint8_t* p, size_t k, size_t) { if (k == len) src = p; return true; });
            if (src == nullptr) {   // the chunk spans segments: gather it
                stage.resize(len);
                ok = b.read(stage.data(), at, len);
                src = stage.data();
            }
            if (ok) chunk(src, len, typesize);
        }
    }
    // a part streamed from a live source (device or pinned pool): one block at a time, so the host never holds more
    // than the block.  The bytes are identical to part()'s for a captured buffer.
    template<class Src> void part_source(const Src& s, size_t which, int typesize = 0) {
        const size_t n = s.sizes[which];
        value((uint64_t) n);
        if (!compressing(n, typesize)) {
            value(kCodecNone);
            for (size_t at = 0; at < n && ok; at += codec.chunk_bytes) {
                const size_t len = std::min(codec.chunk_bytes, n - at);
                stage.resize(len);
                ok = s.read && s.read(which, at, stage.data(), len);
                if (ok) write(stage.data(), len);
            }
            return;
        }
        value(kCodecPacked);
        for (size_t at = 0; at < n && ok; at += codec.chunk_bytes) {
            const size_t len = std::min(codec.chunk_bytes, n - at);
            stage.resize(len);
            ok = s.read && s.read(which, at, stage.data(), len);
            if (ok) chunk(stage.data(), len, typesize);
        }
    }
    void chunk(const uint8_t* src, size_t len, int typesize) {
        if (!codec.compress_fn) { ok = false; return; }
        packed.resize(len + codec.max_overhead);
        const int64_t n = codec.compress_fn(typesize, src, len, packed.data(), packed.size());
        if (n <= 0) { ok = false; return; }
        value((uint64_t) n);
        write(packed.data(), (size_t) n);
    }
};

// a whole read, with the stream still good for the next one
inline bool read_exact(std::FILE* f, void* p, size_t n) {
    return std::fread(p, 1, n, f) == n && !std::ferror(f) && !std::feof(f);
}

// The checksum covers the stored bytes, so a compressed chunk is decompressed before the file's checksum is known: its
// sizes are checked first, and the Codec checks the rest of a chunk itself.
struct FileReader {
    explicit FileReader(const Codec& c) : codec(c) {}
    const Codec& codec;
    std::FILE* f = nullptr;
    Hash hash;
    uint64_t left = 0;            // payload bytes the header promised and the body has not used yet
    const char* why = nullptr;    // a reason more useful than "damaged", when there is one
    std::vector<uint8_t> stage, packed;
    bool read(void* p, size_t n) {
        if (n == 0) return true;
        if (!read_exact(f, p, n)) return false;
        hash.update(p, n);
        return true;
    }
    template<class T> bool value(T& v) { return read(&v, sizeof v); }
    bool size(uint64_t& n, uint8_t& tag) {
        if (!value(n) || !value(tag) || n > left) return false;
        if (tag == kCodecPacked && !codec.available) {
            why = codec.missing_on_read.c_str();
            return false;
        }
        if (tag != kCodecNone && tag != kCodecPacked) return false;
        left -= n;
        return true;
    }
    bool part(std::vector<uint8_t>& v) {
        uint64_t n = 0;
        uint8_t tag = 0;
        if (!size(n, tag)) return false;
        v.resize((size_t) n);
        if (tag == kCodecNone) return read(v.data(), v.size());
        for (size_t at = 0; at < v.size(); at += codec.chunk_bytes)
            if (!chunk(v.data() + at, std::min(codec.chunk_bytes, v.size() - at))) return false;
        return true;
    }
    template<class Buffer> bool part(Buffer& b) {
        uint64_t n = 0;
        uint8_t tag = 0;
        if (!size(n, tag)) return false;
        b.resize((size_t) n);
        if (tag == kCodecNone) return b.visit(0, b.size(), [&](uint8_t* p, size_t k, size_t) { return read(p, k); });
        for (size_t at = 0; at < b.size(); at += codec.chunk_bytes) {
            const size_t len = std::min(codec.chunk_bytes, b.size() - at);
            uint8_t* dst = nullptr;
            b.visit(at, len, [&](uint8_t* p, size_t k, size_t) { if (k == len) dst = p; return true; });
            if (dst != nullptr) {
                if (!chunk(dst, len)) return false;
                continue;
            }
            stage.resize(len);   // the chunk spans segments: decompress, then scatter
            if (!chunk(stage.data(), len)) return false;
            b.visit(at, len, [&](uint8_t* p, size_t k, size_t from) {
                std::memcpy(p, stage.data() + (from - at), k);
                return true;
            });
        }
        return true;
    }
    bool chunk(uint8_t* dst, size_t len) {
        if (!codec.decompress_fn) return false;
        uint64_t bytes = 0;
        if (!value(bytes) || bytes < codec.min_packed || bytes > len + codec.max_overhead) return false;
        packed.resize((size_t) bytes);
        if (!read(packed.data(), packed.size())) return false;
        return codec.decompress_fn(packed.data(), (size_t) bytes, dst, len);
    }
};

inline std::string hex(uint64_t v) {
    char s[17];
    std::snprintf(s, sizeof s, "%016llx", (unsigned long long) v);
    return s;
}

struct Found {
    fs::path path;
    fs::file_time_type time;
    uint64_t bytes = 0;
};

inline std::vector<Found> scan(const fs::path& dir) {
    std::vector<Found> out;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        if (!it->is_regular_file(e) || it->path().extension() != kExtension) continue;
        const auto time = it->last_write_time(e);
        const auto bytes = e ? 0 : it->file_size(e);
        if (!e) out.push_back({it->path(), time, bytes});
    }
    std::sort(out.begin(), out.end(), [](const Found& a, const Found& b) { return a.time < b.time; });
    return out;
}

inline std::FILE* open_read(const fs::path& p) {
#ifdef _WIN32
    return _wfopen(p.c_str(), L"rb");
#else
    return std::fopen(p.c_str(), "rb");
#endif
}

template<class Key>
bool read_header(std::FILE* f, Header<Key>& h) {
    char magic[4];
    uint32_t version = 0;
    uint64_t length = 0, stored = 0;
    if (!read_exact(f, magic, 4) || std::memcmp(magic, kMagic, 4) != 0 ||
        !read_exact(f, &version, sizeof version) || version != kVersion ||
        !read_exact(f, &length, sizeof length) || length == 0 || length > kMaxHeader) return false;
    // the header and its checksum, in one read
    std::vector<uint8_t> raw((size_t) length + sizeof stored);
    if (!read_exact(f, raw.data(), raw.size())) return false;
    std::memcpy(&stored, raw.data() + length, sizeof stored);
    raw.resize((size_t) length);
    Hash hash;
    hash.update(raw.data(), raw.size());
    return hash.digest() == stored && decode(raw, h);
}

template<class E> using CheckpointOf = typename decltype(std::declval<E>().checkpoints)::value_type;

template<class Checkpoint, class Key>
Checkpoint prefix_of(const Header<Key>& h, const typename Header<Key>::Checkpoint& c) {
    Checkpoint out;
    out.ids.assign(h.ids.begin(), h.ids.begin() + (std::ptrdiff_t) c.tokens);
    out.imgs.assign(h.imgs.begin(), h.imgs.begin() + (std::ptrdiff_t) c.images);
    out.used = c.used;
    return out;
}

template<class Entry>
bool remove_entry_file(std::vector<Entry>& entries, const fs::path& path) {
    // Windows: a brief sharing violation (indexer, AV) fails the delete while the file is still there; retry briefly
    std::error_code ec;
    bool removed = fs::remove(path, ec);
#ifdef _WIN32
    for (int tries = 0; ec && tries < 5; ++tries) {
        std::error_code e;
        const bool still = fs::exists(path, e);
        if (!e && !still) { ec.clear(); break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        ec.clear();
        removed = fs::remove(path, ec);
    }
#endif
    entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.path == path; }),
                  entries.end());
    return removed;
}

// the K/V layers of a save, as the walk needs them: counted, and written
template<class Kv>
struct BufferLayers {
    const std::vector<Kv>& layers;
    const Codec& codec;
    uint64_t count() const { return layers.size(); }
    bool sized(size_t& payload, size_t& body) const {
        bool good = true;
        for (const auto& kv : layers) {
            for (const auto* b : {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled})
                good = good && add(payload, b->size()) && add(body, kPartHeader);
            good = good && add(body, kLayerHeader);
        }
        return good;
    }
    void write(Writer& w) const {
        for (const auto& kv : layers) {
            w.value(kv.format); w.value(kv.cells); w.value(kv.heads); w.value(kv.head_dim);
            w.value(kv.page_size); w.value(kv.pooled_rows); w.value(kv.idx_dim);
            // the format carries +16 for a rotated K/V; FP16 K/V is 2-byte elements, the others 1-byte codes
            const int kv_type = (kv.format & 15) == codec.kv_f16 ? 2 : 0;
            w.part(kv.k, kv_type); w.part(kv.v, kv_type); w.part(kv.k_scale); w.part(kv.v_scale);
            w.part(kv.pooled, (int) sizeof(float));
        }
    }
};
template<class Src>
struct SourceLayers {
    const std::vector<Src>& layers;
    const Codec& codec;
    uint64_t count() const { return layers.size(); }
    bool sized(size_t& payload, size_t& body) const {
        bool good = true;
        for (const auto& s : layers) {
            for (size_t part = 0; part < 5; ++part) good = good && add(payload, s.sizes[part]) && add(body, kPartHeader);
            good = good && add(body, kLayerHeader);
        }
        return good;
    }
    void write(Writer& w) const {
        for (const auto& s : layers) {
            w.value(s.format); w.value(s.cells); w.value(s.heads); w.value(s.head_dim);
            w.value(s.page_size); w.value(s.pooled_rows); w.value(s.idx_dim);
            const int kv_type = (s.format & 15) == codec.kv_f16 ? 2 : 0;
            w.part_source(s, 0, kv_type); w.part_source(s, 1, kv_type);
            w.part_source(s, 2); w.part_source(s, 3);
            w.part_source(s, 4, (int) sizeof(float));
        }
    }
};

}  // namespace detail

/// What a saved conversation's state depends on beyond the geometry: canonical path, size and modification time of a
/// file, or of every regular file directly in a folder.  "-" when the path is empty, "?" when it cannot be read.
inline std::string file_identity(const std::string& path) {
    if (path.empty()) return "-";
    std::error_code ec;
    const fs::path p = fs::weakly_canonical(path, ec);
    if (ec) return "?" + path;
    auto stamp = [](const fs::path& file) {
        std::error_code e;
        const auto bytes = fs::file_size(file, e);
        if (e) return std::string("?");
        const auto time = fs::last_write_time(file, e);
        if (e) return std::string("?");
        return std::to_string(bytes) + "@" + std::to_string((long long) time.time_since_epoch().count());
    };
    if (!fs::is_directory(p, ec)) return p.string() + ":" + stamp(p);
    std::vector<std::string> files;
    for (fs::directory_iterator it(p, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        if (it->is_regular_file(e)) files.push_back(it->path().filename().string() + ":" + stamp(it->path()));
    }
    if (ec) return "?" + p.string();
    std::sort(files.begin(), files.end());
    std::string out = p.string() + "/{";
    for (const auto& f : files) out += f + ",";
    return out + "}";
}

/// Creates the folder (0700), removes stale .tmp files, refuses compression the Codec cannot do.  `Opt` has dir,
/// compress.  The caller then marks the folder enabled, expires and indexes.
template<class Opt>
bool prepare_folder(const Opt& options, const Codec& codec, std::string& error) {
    std::error_code ec;
    if (!fs::exists(options.dir, ec)) {
        if (!fs::create_directories(options.dir, ec) || ec) {
            error = "cannot create " + options.dir.string() + ": " + ec.message();
            return false;
        }
        // the files hold what was computed from the conversations: the owner's only
        fs::permissions(options.dir, fs::perms::owner_all, fs::perm_options::replace, ec);
    }
    if (!fs::is_directory(options.dir, ec)) {
        error = options.dir.string() + " is not a folder";
        return false;
    }
    // a write cut short by a crash leaves its .tmp; nothing reads one
    for (fs::directory_iterator it(options.dir, ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (name.size() > 8 && name.compare(name.size() - 8, 8, ".xsc.tmp") == 0) {
            std::error_code e;
            fs::remove(it->path(), e);
        }
    }
    if (options.compress && !codec.available) {
        error = codec.missing_on_open;
        return false;
    }
    return true;
}

/// Indexes the usable files (oldest first); `Entry` has path, live{ids,imgs}, checkpoints, cvec, payload.
template<class Opt, class Entry>
void index_folder(const Opt& options, std::vector<Entry>& entries) {
    for (const detail::Found& found : detail::scan(options.dir)) {
        std::FILE* f = detail::open_read(found.path);
        if (f == nullptr) continue;
        using Key = typename decltype(Entry{}.live.imgs)::value_type;
        detail::Header<Key> h;
        const bool ok = detail::read_header(f, h);
        std::fclose(f);
        // another model, engine or setting (kept until it expires: its own engine may still use it), or damaged
        if (!ok || h.fingerprint != options.fingerprint) continue;
        Entry e;
        e.path = found.path;
        for (const auto& c : h.checkpoints) e.checkpoints.push_back(detail::prefix_of<detail::CheckpointOf<Entry>>(h, c));
        e.live.ids = std::move(h.ids);
        e.live.imgs = std::move(h.imgs);
        e.cvec = h.cvec;
        e.payload = (size_t) h.payload;
        entries.push_back(std::move(e));
    }
}

/// Deletes files older than max_age, then the oldest while the folder is over its budget.  Returns how many.
template<class Opt, class Entry>
size_t expire(const Opt& options, std::vector<Entry>& entries, size_t& folder_bytes) {
    const auto now = fs::file_time_type::clock::now();
    size_t removed = 0;
    auto found = detail::scan(options.dir);
    folder_bytes = 0;
    std::vector<detail::Found> kept;
    for (const detail::Found& f : found) {
        if (options.max_age.count() > 0 && now - f.time > options.max_age) {
            removed += detail::remove_entry_file(entries, f.path);
            continue;
        }
        kept.push_back(f);
        folder_bytes += (size_t) f.bytes;
    }
    // oldest first, every file in the folder (another model's too: the budget is the folder's)
    for (size_t i = 0; i < kept.size() && folder_bytes > options.budget; ++i) {
        folder_bytes -= (size_t) kept[i].bytes;
        removed += detail::remove_entry_file(entries, kept[i].path);
    }
    return removed;
}

template<class Entry>
bool remove_file(std::vector<Entry>& entries, const fs::path& path) { return detail::remove_entry_file(entries, path); }

/// The file was used: its age starts again, and it becomes the most recent.
template<class Entry>
void touch(std::vector<Entry>& entries, size_t index) {
    Entry e = std::move(entries.at(index));
    entries.erase(entries.begin() + (std::ptrdiff_t) index);
    std::error_code ec;
    fs::last_write_time(e.path, fs::file_time_type::clock::now(), ec);
    entries.push_back(std::move(e));
}

/// Reads and checks the whole file.  A file that fails is deleted (false, error says why).  `Image` has geometry, cvec,
/// live, checkpoints, kv; buffers have resize()/visit().
template<class Opt, class Entry, class Image>
bool load(const Opt& options, std::vector<Entry>& entries, size_t index, Image& image, const Codec& codec,
          std::string& error) {
    const fs::path path = entries.at(index).path;
    // the handle must be closed before the delete: Windows refuses to remove a file that is still open
    struct Close {
        std::FILE* f = nullptr;
        void reset() noexcept { if (f != nullptr) { std::fclose(f); f = nullptr; } }
        ~Close() { reset(); }
    } close;
    auto reject = [&](const char* why) {
        error = path.filename().string() + ": " + why + " (deleted)";
        close.reset();
        detail::remove_entry_file(entries, path);
        return false;
    };
    std::FILE* f = detail::open_read(path);
    if (f == nullptr) return reject("cannot open");
    close.f = f;
    using Key = typename decltype(Image{}.live.imgs)::value_type;
    detail::Header<Key> h;
    if (!detail::read_header(f, h) || h.fingerprint != options.fingerprint) return reject("unreadable header");
    const std::shared_ptr<void> widened = codec.wide_scope ? codec.wide_scope() : nullptr;
    detail::FileReader r(codec);
    r.f = f;
    r.left = h.payload;
    Image out;
    using Checkpoint = decltype(out.live);
    out.geometry = h.geometry;
    out.cvec = h.cvec;
    out.live.ids = h.ids;
    out.live.imgs = h.imgs;
    for (const auto& c : h.checkpoints) out.checkpoints.push_back(detail::prefix_of<Checkpoint>(h, c));
    auto one = [&](Checkpoint& c) {
        return r.part(c.gdn) && r.part(c.ple) && r.part(c.tails) && r.part(c.dead) && r.part(c.block_pos);
    };
    auto state = [&](Checkpoint& c) {   // its own, then the later GPUs' of a layer split
        bool good = one(c);
        c.stage_parts.resize(options.stage_parts);
        for (auto& part : c.stage_parts) {
            part.ids = c.ids;
            part.imgs = c.imgs;
            good = good && one(part);
        }
        return good;
    };
    bool ok = state(out.live);
    for (auto& c : out.checkpoints) ok = ok && state(c);
    uint64_t layers = 0;
    ok = ok && r.value(layers) && layers <= kMaxLayers;
    if (ok) out.kv.resize((size_t) layers);
    for (auto& kv : out.kv) {
        ok = ok && r.value(kv.format) && r.value(kv.cells) && r.value(kv.heads) && r.value(kv.head_dim) &&
             r.value(kv.page_size) && r.value(kv.pooled_rows) && r.value(kv.idx_dim) &&
             r.part(kv.k) && r.part(kv.v) && r.part(kv.k_scale) && r.part(kv.v_scale) && r.part(kv.pooled);
        if (!ok) break;
    }
    if (!ok) return reject(r.why != nullptr ? r.why : "short or damaged body");
    char extra;
    if (r.left != 0 || std::fread(&extra, 1, 1, f) != 0) return reject("unexpected length");
    if (r.hash.digest() != h.body_hash) return reject("checksum differs");
    image = std::move(out);
    return true;
}

namespace detail {

// The one writer behind save() and save_streamed(): `meta` carries the running states, `layers` the K/V (a captured
// image's buffers, or live sources).  `holds(deepest, ids, imgs, checkpoints)` is the engine's chain test.
template<class Opt, class Entry, class Image, class Layers, class Holds>
bool save_file(const Opt& options, std::vector<Entry>& entries, size_t& folder_bytes, const Image& meta,
               const Layers& layers, const Codec& codec, Holds&& holds, size_t& written, std::string& error) {
    using Key = typename decltype(Image{}.live.imgs)::value_type;
    using Checkpoint = decltype(Image{}.live);
    written = 0;
    const auto kept = kept_checkpoints(meta.checkpoints, options.checkpoints);
    Header<Key> h;
    h.fingerprint = options.fingerprint;
    h.cvec = meta.cvec;
    h.geometry = meta.geometry;
    h.ids = meta.live.ids;
    h.imgs = meta.live.imgs;
    // the payload: what a load allocates, and with the part and layer headers what the body holds uncompressed
    size_t payload = 0, body = 0;
    auto count_one = [&](const Checkpoint& c) {
        for (const auto* p : state_parts(c))
            if (!add(payload, p->size()) || !add(body, kPartHeader)) return false;
        return true;
    };
    auto count_state = [&](const Checkpoint& c) {
        if (c.stage_parts.size() != options.stage_parts) return false;
        bool good = count_one(c);
        for (const auto& part : c.stage_parts) good = good && count_one(part);
        return good;
    };
    if (meta.live.stage_parts.size() != options.stage_parts) {
        error = "the conversation's layer-split parts differ from the folder's";
        return false;
    }
    bool sized = count_state(meta.live) && add(body, sizeof(uint64_t));
    for (size_t i : kept) {
        const auto& c = meta.checkpoints[i];
        if (c.ids.empty() || c.ids.size() > h.ids.size() || !std::equal(c.ids.begin(), c.ids.end(), h.ids.begin())) {
            error = "a checkpoint is not a prefix of the conversation";
            return false;
        }
        size_t images = 0;
        while (images < h.imgs.size() && (uint64_t) h.imgs[images].start < c.ids.size()) ++images;
        h.checkpoints.push_back({c.ids.size(), images, c.used});
        sized = sized && count_state(c);
    }
    sized = layers.sized(payload, body) && sized;
    sized = sized && add(body, payload);
    h.payload = payload;
    std::vector<uint8_t> header = encode(h);
    size_t total = 4 + 4 + 8 + header.size() + 8;
    if (!sized || !add(total, body)) {
        error = "conversation size overflow";
        return false;
    }
    if (total > options.budget) {
        error = "the conversation (" + std::to_string(total >> 20) + " MiB) exceeds the folder's budget";
        return false;
    }
    Hash name;
    name.update(options.fingerprint.data(), options.fingerprint.size());
    name.update(h.ids.data(), h.ids.size() * sizeof(int32_t));
    for (const auto& k : h.imgs) { name.update(&k.start, 8); name.update(&k.hash, 8); }
    const uint8_t cvec = h.cvec;
    name.update(&cvec, 1);
    const fs::path path = options.dir / (hex(name.digest()) + kExtension);
    const fs::path tmp = path.string() + ".tmp";
#ifdef _WIN32
    const int fd = _wopen(tmp.c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
    std::FILE* f = fd < 0 ? nullptr : _fdopen(fd, "wb");
    if (f == nullptr) {
        if (fd >= 0) _close(fd);
#else
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    std::FILE* f = fd < 0 ? nullptr : ::fdopen(fd, "wb");
    if (f == nullptr) {
        if (fd >= 0) ::close(fd);
#endif
        error = "cannot create " + tmp.string();
        return false;
    }
    const uint64_t length = header.size();
    auto prefix = [&]() {
        Hash hh;
        hh.update(header.data(), header.size());
        const uint64_t header_hash = hh.digest();
        return std::fwrite(kMagic, 1, 4, f) == 4 && std::fwrite(&kVersion, 4, 1, f) == 1 &&
               std::fwrite(&length, 8, 1, f) == 1 && std::fwrite(header.data(), 1, header.size(), f) == header.size() &&
               std::fwrite(&header_hash, 8, 1, f) == 1;
    };
    // the body's checksum is in the header: write the header, the body, then the header again with it
    const std::shared_ptr<void> widened = options.compress && codec.wide_scope ? codec.wide_scope() : nullptr;
    Writer w(codec);
    w.f = f;
    w.compress = options.compress;
    w.ok = prefix();
    auto write_one = [&](const Checkpoint& c) {
        w.raw_part(c.gdn.data(), c.gdn.size(), (int) sizeof(float));   // the DeltaNet states; the rest is about 1 MiB
        for (const auto* p : state_parts(c))
            if (p != &c.gdn) w.raw_part(p->data(), p->size());
    };
    auto write_state = [&](const Checkpoint& c) {   // its own, then the later GPUs' (count_state)
        write_one(c);
        for (const auto& part : c.stage_parts) write_one(part);
    };
    write_state(meta.live);
    for (size_t i : kept) write_state(meta.checkpoints[i]);
    w.value((uint64_t) layers.count());
    layers.write(w);
#ifdef _WIN32
    const long long end = _ftelli64(f);   // long is 32-bit on Windows: ftell returns -1 past 2 GiB
#else
    const long end = std::ftell(f);       // a 130k+ token conversation's file is past that; 64-bit both ways
#endif
    bool ok = w.ok && end > 0;
    if (ok) {
        h.body_hash = w.hash.digest();
        header = encode(h);
        ok = header.size() == length && std::fseek(f, 0, SEEK_SET) == 0 && prefix();
    }
    ok = std::fflush(f) == 0 && ok;
#ifdef _WIN32
    ok = _commit(_fileno(f)) == 0 && ok;
#else
    ok = ::fsync(::fileno(f)) == 0 && ok;
#endif
    ok = std::fclose(f) == 0 && ok;
    std::error_code ec;
    if (ok) fs::rename(tmp, path, ec);
    if (!ok || ec) {
        fs::remove(tmp, ec);
        error = "cannot write " + path.string();
        return false;
    }
    written = (size_t) end;
    // #342 as the RAM cache applies it: a file whose deepest checkpoint this conversation's chain holds is the same
    // chat a turn (or a restart) back
    for (size_t i = 0; i < entries.size();) {
        const Entry& e = entries[i];
        const CheckpointOf<Entry>* deepest = nullptr;
        for (const auto& c : e.checkpoints)
            if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
        if (e.path != path && e.cvec == meta.cvec && deepest && holds(*deepest, h.ids, h.imgs, meta.checkpoints)) {
            remove_entry_file(entries, e.path);
            continue;
        }
        ++i;
    }
    entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.path == path; }),
                  entries.end());
    Entry e;
    e.path = path;
    e.live.ids = h.ids;
    e.live.imgs = h.imgs;
    for (const auto& c : h.checkpoints) e.checkpoints.push_back(prefix_of<CheckpointOf<Entry>>(h, c));
    e.cvec = h.cvec;
    e.payload = payload;
    entries.push_back(std::move(e));
    expire(options, entries, folder_bytes);
    return true;
}

}  // namespace detail

/// Writes `image` (its checkpoints cut to the configured count), then deletes the files it supersedes and the oldest
/// ones over the budget.
template<class Opt, class Entry, class Image, class Holds>
bool save(const Opt& options, std::vector<Entry>& entries, size_t& folder_bytes, const Image& image,
          const Codec& codec, Holds&& holds, size_t& written, std::string& error) {
    return detail::save_file(options, entries, folder_bytes, image,
                             detail::BufferLayers<std::remove_cvref_t<decltype(image.kv[0])>>{image.kv, codec}, codec,
                             std::forward<Holds>(holds), written, error);
}

/// The same file, but the K/V layers are streamed from live sources (`Src`: format, cells, heads, head_dim, page_size,
/// pooled_rows, idx_dim, sizes[5], read) a block at a time; `meta.kv` is empty.
template<class Opt, class Entry, class Image, class Src, class Holds>
bool save_streamed(const Opt& options, std::vector<Entry>& entries, size_t& folder_bytes, const Image& meta,
                   const std::vector<Src>& kv, const Codec& codec, Holds&& holds, size_t& written,
                   std::string& error) {
    return detail::save_file(options, entries, folder_bytes, meta, detail::SourceLayers<Src>{kv, codec}, codec,
                             std::forward<Holds>(holds), written, error);
}

}  // namespace archi_own::conv_disk
