// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/platform/direct_file.hpp"
#include "archi/platform/aux_cpus.hpp"

#include "runtime/direct_file_b70.hpp"

namespace archi::platform {
using Core = archi_own::direct_file_b70::DirectFileCoreT<Completion>;
struct DirectFile::Impl { Core core{&archi::aux_cpus::pin_current_thread}; };

double now_us() { return archi_own::direct_file_b70::now_us(); }
void* DirectFile::alloc_aligned(size_t bytes) { return Core::alloc_aligned(bytes); }
void DirectFile::free_aligned(void* p) { Core::free_aligned(p); }
DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { delete impl_; }
bool DirectFile::open(const std::string& path, std::string& err) { return impl_->core.open(path, err); }
void DirectFile::close() { impl_->core.close(); }
bool DirectFile::is_open() const { return impl_->core.is_open(); }
uint64_t DirectFile::size() const { return impl_->core.size(); }
bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) { return impl_->core.submit(offset, buffer, length, tag, err); }
int DirectFile::wait(Completion* out, int max, int timeout_ms) { return impl_->core.wait(out, max, timeout_ms); }
void DirectFile::wake() { impl_->core.wake(); }

}
