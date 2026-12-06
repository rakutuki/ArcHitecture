// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// own/runtime/generate_umbrella_b70.hpp - ArcHitecture Phase 20 Batch 1A: umbrella include for src/program/generate.cpp.
// Pure MIT, zero strata/.  Every own/ driver header, the Win32 headers and the standard library headers that the
// `generate` driver needs, in the order the driver always saw them (own group 1 -> Win32 -> std -> own group 2).
// src/program/generate.cpp keeps only its strata/ includes and includes this header after them.
#pragma once

// ---- own group 1 (drivers + memory helpers) ----
#include "conversation_memory_win.hpp"
#include "serve_protocol_b70.hpp"
#include "serve_loop_b70.hpp"
#include "serve_session_io_b70.hpp"
#include "serve_request_driver_b70.hpp"
#include "serve_subsystem_driver_b70.hpp"
#include "cli_exec_driver_b70.hpp"
#include "cli_options_b70.hpp"
#include "adapt_tier_b70.hpp"
#include "batch_scheduler_b70.hpp"
#include "conv_checkpoint_b70.hpp"
#include "b70_startup_policy.hpp"
#include "../memory/startup_prefetch_b70.hpp"
#include "../memory/startup_staging_pool_b70.hpp"
#include "../memory/same_view_prefetch_b70.hpp"
#include "../memory/startup_prewarm_b70.hpp"
#include "watchdog_b70.hpp"
#include "cli_bench_diag_b70.hpp"
#include "layer_split_planner_b70.hpp"
#include "kv_grow_b70.hpp"
#include "cli_runner_b70.hpp"
#include "../memory/expert_cache_planner.hpp"
#include "../memory/expert_cache_loader_b70.hpp"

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
#include "generate_m17_b70.hpp"
#include "generate_m19_b70.hpp"
