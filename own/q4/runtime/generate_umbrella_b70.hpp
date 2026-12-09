// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/generate_umbrella_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/runtime/generate_umbrella_b70.hpp - ArcHitecture Phase 20 Batch 1A: umbrella include for src/program/generate.cpp.
// Pure MIT, zero strata/.  Every own/ driver header, the Win32 headers and the standard library headers that the
// `generate` driver needs, in the order the driver always saw them (own group 1 -> Win32 -> std -> own group 2).
// src/program/generate.cpp keeps only its strata/ includes and includes this header after them.
#pragma once

// ---- own group 1 (drivers + memory helpers) ----
#include "../../runtime/conversation_memory_win.hpp"
#include "../../runtime/serve_protocol_b70.hpp"
#include "../../runtime/serve_loop_b70.hpp"
#include "serve_session_io_b70.hpp"
#include "serve_request_driver_b70.hpp"
#include "serve_subsystem_driver_b70.hpp"
#include "cli_exec_driver_b70.hpp"
#include "cli_options_b70.hpp"
#include "../../runtime/adapt_tier_b70.hpp"
#include "../../runtime/batch_scheduler_b70.hpp"
#include "../../runtime/conv_checkpoint_b70.hpp"
#include "b70_startup_policy.hpp"
#include "../../memory/startup_prefetch_b70.hpp"
#include "../../memory/startup_staging_pool_b70.hpp"
#include "../../memory/same_view_prefetch_b70.hpp"
#include "../../memory/startup_prewarm_b70.hpp"
#include "../../runtime/watchdog_b70.hpp"
#include "../../runtime/cli_bench_diag_b70.hpp"
#include "../../runtime/layer_split_planner_b70.hpp"
#include "../../runtime/kv_grow_b70.hpp"
#include "../../runtime/cli_runner_b70.hpp"
#include "../../memory/expert_cache_planner.hpp"
#include "../../memory/expert_cache_loader_b70.hpp"

// ---- Win32 + POSIX file headers ----
#include <fcntl.h>
#include <filesystem>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <io.h>
#undef near
#undef far
#endif

// ---- standard library ----
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// ---- own group 2 (init / tail drivers and the glue macros) ----
#include "startup_init_driver_b70.hpp"
#include "xcache_init_driver_b70.hpp"
#include "generate_tail_driver_b70.hpp"
#include "../../runtime/generate_m17_b70.hpp"
#include "generate_m19_b70.hpp"
