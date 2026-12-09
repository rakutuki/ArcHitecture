// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/q4/runtime/ngram_table_q4.cpp - Wave 3b (Package B3): the Q4 counterpart of engine/ngram/ngram.cpp (NOT modified).
//
// Defines archi::kernels::PleTable (declared in include_q4/archi/kernels/ngram.hpp) over the Q4 PleTableCore, and forwards the
// Q4 additions set_consts / consts / consts_from_metadata.  A Q4 build compiles THIS file in place of engine/ngram/ngram.cpp
// (linking both would define PleTable twice) and puts include_q4 ahead of include on the include path.

#define ARCHI_NGRAM_PLE_WITH_TABLE 1
#include "archi/kernels/ngram.hpp"
#include "archi/artifact/gguf_reader.hpp"
#include "archi/ngram/ple_reader.hpp"
#include "archi/platform/memory.hpp"

namespace archi::kernels {
namespace {
struct PleHost {
    using File = GgufFile;
    using Reader = archi::ngram::PleReader;
    static File* open_file(const std::string& path) { return new File(path); }
    static platform::LockResult lock_resident(void* p, uint64_t bytes) { return platform::lock_resident(p, bytes); }
    static void unlock_resident(void* p, uint64_t bytes) { platform::unlock_resident(p, bytes); }
};
using Core = PleTableCore<PleHost>;
}  // namespace

struct PleTable::Impl {
    Core core;
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { delete impl_; }

bool PleTable::open(const std::string& gguf_path, std::string& err) { return impl_->core.open(gguf_path, err); }
bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) { return impl_->core.open(gguf_path, err, io); }
void PleTable::wait_prefetches() { impl_->core.wait_prefetches(); }
void PleTable::prefetch_rows(const uint32_t* rows16) { impl_->core.prefetch_rows(rows16); }
void PleTable::close() { impl_->core.close(); }
bool PleTable::is_open() const { return impl_->core.is_open(); }
bool PleTable::locked() const { return impl_->core.locked(); }
const char* PleTable::format() const { return impl_->core.format(); }
PleIo PleTable::mode() const { return impl_->core.mode(); }
uint64_t PleTable::rows() const { return impl_->core.rows(); }
uint64_t PleTable::bytes_read() const { return impl_->core.bytes_read(); }
void PleTable::read_row(uint32_t row, float* out128) const { impl_->core.read_row(row, out128); }
bool PleTable::issue(const uint32_t* rows16) { return impl_->core.issue(rows16); }
bool PleTable::collect(float* out2048, std::string& err) { return impl_->core.collect(out2048, err); }
bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    return impl_->core.gather_batch(rows, n_tokens, out, err);
}
void PleTable::set_injected_delay_us(double us) { impl_->core.set_injected_delay_us(us); }
std::string PleTable::io_report() const { return impl_->core.io_report(); }
void PleTable::gather(const uint32_t* rows16, float* out2048) const { impl_->core.gather(rows16, out2048); }

// ---- Q4 additions: the hash constants read from the model shard's metadata ----
bool PleTable::set_consts(const PleConsts& c, std::string* err) { return impl_->core.set_consts(c, err); }
const PleConsts& PleTable::consts() const { return impl_->core.consts(); }
bool PleTable::consts_from_metadata() const { return impl_->core.consts_from_metadata(); }

}  // namespace archi::kernels
