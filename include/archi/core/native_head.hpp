// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace archi::core {

class NativeHead {
public:
    NativeHead() = default;
    ~NativeHead();
    NativeHead(const NativeHead&) = delete;
    NativeHead& operator=(const NativeHead&) = delete;

    bool load(const std::string& gguf, int64_t n_in, int64_t n_out, std::string& err);
    bool run(const float* mixed, float* logits, void* stream, std::string& err) const;
    uint64_t weight_bytes() const { return bytes_; }
    bool loaded() const { return weights_ != nullptr; }

    const void* weights() const { return weights_; }
    int type() const { return type_; }

    size_t row_bytes() const { return n_out_ > 0 ? (size_t) (bytes_ / (uint64_t) n_out_) : 0; }

    void set_staging_view(const void* borrowed_slab, size_t borrowed_slab_bytes, const uint64_t* borrowed_events,
                          size_t borrowed_event_count) {
        staging_slab_ = const_cast<void*>(borrowed_slab);
        staging_slab_bytes_ = borrowed_slab_bytes;
        staging_events_ = borrowed_events;
        staging_event_count_ = borrowed_event_count;
    }

private:
    void* weights_ = nullptr;
    void* scratch_ = nullptr;
    uint64_t bytes_ = 0;
    int n_in_ = 0, n_out_ = 0;
    int type_ = -1;
    void* staging_slab_ = nullptr;
    size_t staging_slab_bytes_ = 0;
    const uint64_t* staging_events_ = nullptr;
    size_t staging_event_count_ = 0;
};

class NativeEmbed {
public:
    NativeEmbed() = default;
    ~NativeEmbed();
    NativeEmbed(const NativeEmbed&) = delete;
    NativeEmbed& operator=(const NativeEmbed&) = delete;
    bool load(const std::string& gguf, int64_t n_embd, int64_t n_vocab, std::string& err);

    bool load_async(const std::string& gguf, int64_t n_embd, int64_t n_vocab, std::string& err);

    bool wait_ready(std::string& err);

    void gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const;

    void gather_one(int64_t token, float* out, void* stream) const;
    uint64_t bytes() const { return bytes_; }
    int type() const { return type_; }

private:

    const void* table_for(void* stream) const;

    void ensure_ready() const;
    void* host_ = nullptr;
    std::atomic<bool> copy_pending_{false};
    mutable std::mutex ready_mutex_;
    std::thread copy_thread_;
    std::atomic<bool> copy_ok_{true};
    std::string copy_err_;
    const void* dev_ = nullptr;
    mutable std::mutex copies_mutex_;
    mutable std::vector<void*> copies_;
    uint64_t bytes_ = 0;
    size_t row_ = 0;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    int type_ = -1;
};
void set_native_embed(const NativeEmbed* e);
const NativeEmbed* native_embed();

}
