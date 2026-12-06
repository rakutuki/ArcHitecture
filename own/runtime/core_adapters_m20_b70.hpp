// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// own/runtime/core_adapters_m20_b70.hpp - ArcHitecture Phase 20 (Batch 1B): the GPU forwarding struct that
// native_dense.cpp, native_head.cpp, weights.cpp and mtp.cpp each spelled out, as one preprocessor definition
// (no Strata or SYCL dependency).  `ns` is the namespace whose free functions are forwarded.
//
//   ARCHI_DEFINE_GPU_XFER_API(Name, ns)   struct Name { static forwarders for the host/device transfer, event and
//                                         stream calls }; templates, so an unused name costs nothing.
//   Use it as the GpuApi of ca19::GpuTransferMixin<GpuApi, Event>.
#pragma once

#include "runtime/generate_m17_b70.hpp"

#define ARCHI_DEFINE_GPU_XFER_API(Name, ns) \
    struct Name { \
        ARCHI_FWD_EACH(, ns, alloc_host, free, alloc_device, copy, last_error, mem_info, device_pointer, \
                       event_create, event_destroy, event_record, event_sync, copy_async) \
        ARCHI_FWD_EACH(, ns, copy_async_after, stream_sync, device_sync) \
    }
