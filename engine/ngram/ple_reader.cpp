// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/ngram/ple_reader.hpp"
#include "archi/platform/aux_cpus.hpp"

#include "runtime/ple_reader_b70.hpp"

namespace archi::ngram {
using Core = archi_own::ple_reader_b70::PleReaderCoreT<ReaderStats, platform::Completion>;

double ReaderStats::percentile(double q) const { return archi_own::ple_reader_b70::percentile_of(read_us, q); }
struct PleReader::Impl { Core core{&archi::aux_cpus::pin_current_thread}; };

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() { delete impl_; }
bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight, uint64_t cache_rows, std::string& err,
                     bool io_thread, uint32_t row_bytes) {
    return impl_->core.open(path, table_offset, n_rows, max_inflight, cache_rows, err, io_thread, row_bytes);
}
void PleReader::close() { impl_->core.close(); }
bool PleReader::is_open() const { return impl_->core.is_open(); }
uint32_t PleReader::row_bytes() const { return impl_->core.row_bytes(); }
PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) { return Ticket{impl_->core.issue(rows, n, out_raw)}; }
bool PleReader::collect(Ticket t, std::string& err) { return impl_->core.collect(t.id, err); }
void PleReader::set_keepalive(double period_ms, double window_s) { impl_->core.set_keepalive(period_ms, window_s); }
void PleReader::set_injected_delay_us(double delay_us) { impl_->core.set_injected_delay_us(delay_us); }
const ReaderStats& PleReader::stats() const { return impl_->core.stats(); }
ReaderStats PleReader::snapshot() const { return impl_->core.snapshot(); }
void PleReader::reset_stats() { impl_->core.reset_stats(); }
uint64_t PleReader::cache_capacity() const { return impl_->core.cache_capacity(); }
uint64_t PleReader::cache_size() const { return impl_->core.cache_size(); }

}
