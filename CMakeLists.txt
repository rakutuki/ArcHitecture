# Origin: own (ArcHitecture)
# SPDX-FileCopyrightText: 2026 ArcHitecture contributors
# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.24)
project(ArcHitectureCore VERSION 1.14.0 LANGUAGES CXX C)

if(NOT CMAKE_SYSTEM_NAME MATCHES "^(Windows|Linux)$")
  message(FATAL_ERROR "ArcHitecture-core builds for Windows and Linux")
endif()

set(ARCHI_CORE_VERSION "architec-core-1.14.0")
add_compile_definitions(
  ARCHI_CORE_VERSION="${ARCHI_CORE_VERSION}"
  ARCHI_BACKEND="xe"
  ARCHI_UPSTREAM_VERSION="1.14.0"
  ARCHI_UPSTREAM_COMMIT="core-mit"
  ARCHI_KEEP_LEGACY_FALLBACK=0
  ARCHI_BUILD_PLAIN_MODELS=0
  ARCHI_MULTI_GPU=0
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(WIN32)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

option(ARCHI_BUILD_TESTS "Build pure-MIT unit and GPU test suites" ON)
option(ARCHI_BUILD_LAUNCHER "Build pure-MIT Win32 GUI launcher (architec-launcher.exe)" ON)
option(ARCHI_WERROR "Treat warnings as errors" OFF)
option(ARCHI_XE_IQ4_LUT_SWAR "Use SWAR LUT for IQ4_NL codebook lookup" OFF)

function(archi_utf8_manifest target)
  if(WIN32)
    set(_manifest "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cmake/architec-utf8.manifest")
    target_link_options(${target} PRIVATE "LINKER:/MANIFESTINPUT:${_manifest}")
  endif()
endfunction()

# ---- Host compiler flags (ArcHitecture-H: generic x86-64-v3 or Zen 5 native) ----
set(ARCHI_CPU_TARGET "generic-x86_64-v3" CACHE STRING "CPU target ISA preset: generic-x86_64-v3 or zen5-b70-native")
set_property(CACHE ARCHI_CPU_TARGET PROPERTY STRINGS generic-x86_64-v3 zen5-b70-native)
if(NOT ARCHI_CPU_TARGET STREQUAL "generic-x86_64-v3" AND NOT ARCHI_CPU_TARGET STREQUAL "zen5-b70-native")
  message(FATAL_ERROR "ARCHI_CPU_TARGET must be generic-x86_64-v3 or zen5-b70-native (got '${ARCHI_CPU_TARGET}')")
endif()
add_compile_definitions(ARCHI_CPU_TARGET_NAME="${ARCHI_CPU_TARGET}")

add_library(archi_warnings INTERFACE)
target_compile_options(archi_warnings INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
)
if(ARCHI_WERROR)
  target_compile_options(archi_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
endif()

set(ARCHI_AVX512_FLAGS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native ARCHI_HAVE_MARCH_NATIVE)
check_cxx_compiler_flag(-march=x86-64-v3 ARCHI_HAVE_MARCH_X86_64_V3)
if(ARCHI_HAVE_MARCH_X86_64_V3)
  set(ARCHI_X86_64_V3_FLAGS "-march=x86-64-v3")
else()
  set(ARCHI_X86_64_V3_FLAGS "-mavx2;-mfma;-mf16c;-mbmi;-mbmi2;-mlzcnt;-mpopcnt")
endif()

if(ARCHI_CPU_TARGET STREQUAL "zen5-b70-native")
  if(ARCHI_HAVE_MARCH_NATIVE)
    target_compile_options(archi_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
  else()
    foreach(_f IN LISTS ARCHI_AVX512_FLAGS)
      target_compile_options(archi_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:${_f}>)
    endforeach()
  endif()
else()
  # generic-x86_64-v3: never -march=native / -mavx512* here (AVX-512 lives in dedicated TUs only)
  foreach(_f IN LISTS ARCHI_X86_64_V3_FLAGS)
    target_compile_options(archi_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:${_f}>)
  endforeach()
endif()

find_package(Threads REQUIRED)

# ---- SYCL toolchain (Intel Arc Pro B70 SPIR-V JIT) -------------------------
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS -fsycl)
check_cxx_source_compiles("#include <sycl/sycl.hpp>
int main() { return 0; }" ARCHI_HAVE_SYCL)
check_cxx_source_compiles("#include <sycl/sycl.hpp>
#if __LIBSYCL_MAJOR_VERSION < 9
#error old
#endif
int main() {}" ARCHI_HAVE_SYCL9)
unset(CMAKE_REQUIRED_FLAGS)
if(NOT ARCHI_HAVE_SYCL OR NOT ARCHI_HAVE_SYCL9)
  message(FATAL_ERROR "ArcHitecture-core requires Intel oneAPI icx / DPC++ with libsycl >= 9")
endif()

add_library(archi_sycl INTERFACE)
cmake_host_system_information(RESULT _archi_link_jobs QUERY NUMBER_OF_LOGICAL_CORES)
target_compile_options(archi_sycl INTERFACE -fsycl -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
target_link_options(archi_sycl INTERFACE
  -fsycl -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
  -fsycl-max-parallel-link-jobs=${_archi_link_jobs}
  "SHELL:-Xspirv-translator --spirv-ext=+SPV_KHR_integer_dot_product"
)

# ---- Header-only interface libraries ---------------------------------------
add_library(archi_artifact INTERFACE)
target_include_directories(archi_artifact INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/own
)
target_link_libraries(archi_artifact INTERFACE archi_warnings)

add_library(archi_plan INTERFACE)
target_include_directories(archi_plan INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/own
)
target_link_libraries(archi_plan INTERFACE archi_warnings)

# ---- Platform & N-gram (PLE) -----------------------------------------------
add_library(archi_platform STATIC
  engine/platform/memory.cpp
  engine/platform/direct_file.cpp
)
target_include_directories(archi_platform PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/own
)
target_link_libraries(archi_platform PUBLIC archi_warnings Threads::Threads)

# AVX-512 NT copy lives in its own TU (runtime-dispatched via CPUID/XCR0; does not inherit archi_warnings)
add_library(archi_pinned_copy_avx512 STATIC engine/platform/pinned_copy_avx512.cpp)
target_include_directories(archi_pinned_copy_avx512 PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/own
)
target_compile_options(archi_pinned_copy_avx512 PRIVATE -Wall -Wextra -mavx512f)
target_link_libraries(archi_platform PRIVATE archi_pinned_copy_avx512)

add_library(archi_ngram STATIC
  engine/ngram/ngram.cpp
  engine/ngram/ple_reader.cpp
)
target_include_directories(archi_ngram PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/own)
target_link_libraries(archi_ngram PUBLIC archi_platform archi_artifact)

# ---- Speculation -----------------------------------------------------------
add_library(archi_spec STATIC
  engine/spec/suffix_drafter.cpp
  engine/spec/controller.cpp
  engine/spec/draft_policy.cpp
  engine/spec/draft_source.cpp
)
target_include_directories(archi_spec PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/own
)
target_link_libraries(archi_spec PUBLIC archi_warnings)

# ---- CPU kernels (13 TUs, strict ISA separation) ---------------------------
add_library(archi_kernels_cpu STATIC
  engine/kernels/cpu/expert.cpp
  engine/kernels/cpu/pool.cpp
  engine/kernels/cpu/expert_layout.cpp
  engine/kernels/cpu/q2_avx2.cpp
  engine/kernels/cpu/hadamard.cpp
  engine/kernels/cpu/kq_avx2.cpp
  engine/kernels/cpu/native_expert.cpp
  engine/kernels/cpu/iq_avx512.cpp
  engine/kernels/cpu/iq_avx2.cpp
  engine/kernels/cpu/canon_expert.cpp
  engine/kernels/cpu/tq_cpu.cpp
  engine/kernels/cpu/tq_avx2.cpp
  engine/kernels/cpu/tq_avx512.cpp
)
target_include_directories(archi_kernels_cpu PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/own
)
set_source_files_properties(
  engine/kernels/cpu/expert.cpp
  engine/kernels/cpu/iq_avx512.cpp
  engine/kernels/cpu/tq_avx512.cpp
  PROPERTIES COMPILE_OPTIONS "${ARCHI_AVX512_FLAGS}"
)
set_source_files_properties(
  engine/kernels/cpu/q2_avx2.cpp
  engine/kernels/cpu/kq_avx2.cpp
  engine/kernels/cpu/iq_avx2.cpp
  engine/kernels/cpu/canon_expert.cpp
  engine/kernels/cpu/tq_avx2.cpp
  PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c"
)

set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
check_cxx_source_compiles([=[
#include <immintrin.h>
__attribute__((target("avxvnni")))
static __m256i dots(__m256i a, __m256i b) {
  return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b);
}
int main() {
  volatile int x = 1;
  return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] ARCHI_HAVE_AVXVNNI_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)

if(ARCHI_HAVE_AVXVNNI_INTRINSICS)
  set(_archi_avxvnni ARCHI_AVXVNNI=1)
  target_compile_definitions(archi_kernels_cpu PRIVATE ARCHI_HAVE_AVXVNNI=1)
else()
  set(_archi_avxvnni ARCHI_AVXVNNI=0)
endif()
set_property(SOURCE
  engine/kernels/cpu/q2_avx2.cpp
  engine/kernels/cpu/canon_expert.cpp
  engine/kernels/cpu/iq_avx2.cpp
  APPEND PROPERTY COMPILE_DEFINITIONS ${_archi_avxvnni}
)
target_link_libraries(archi_kernels_cpu PUBLIC Threads::Threads)
target_compile_definitions(archi_kernels_cpu PUBLIC ARCHI_NATIVE_EXPERTS=1)

# ---- Vision kernels (strict per-TU ISA separation, runtime CPUID dispatch) -----
set(_archi_vision_srcs
  engine/vision/vision_dispatch.cpp
  engine/vision/vision_kernels_avx2.cpp
  engine/vision/vision_kernels_avx512.cpp
)
if(ARCHI_HAVE_AVXVNNI_INTRINSICS)
  list(APPEND _archi_vision_srcs engine/vision/vision_kernels_avxvnni.cpp)
endif()
add_library(archi_vision_kernels STATIC ${_archi_vision_srcs})
target_include_directories(archi_vision_kernels PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/own
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
)
target_link_libraries(archi_vision_kernels PUBLIC Threads::Threads)
target_compile_definitions(archi_vision_kernels PUBLIC ARCHI_VISION_DISPATCH_LINKED=1)
set_source_files_properties(
  engine/vision/vision_dispatch.cpp
  engine/vision/vision_kernels_avx2.cpp
  PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;${ARCHI_X86_64_V3_FLAGS}"
)
if(ARCHI_HAVE_AVXVNNI_INTRINSICS)
  set_source_files_properties(engine/vision/vision_dispatch.cpp
    PROPERTIES COMPILE_DEFINITIONS "ARCHI_VISION_HAVE_AVXVNNI=1")
  set_source_files_properties(engine/vision/vision_kernels_avxvnni.cpp
    PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;${ARCHI_X86_64_V3_FLAGS};-mavxvnni")
endif()
set_source_files_properties(engine/vision/vision_kernels_avx512.cpp
  PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;${ARCHI_AVX512_FLAGS}")

# ---- Core GPU runtime (7 TUs) ----------------------------------------------
add_library(archi_core STATIC
  engine/core/device.cpp
  engine/core/pinned.cpp
  engine/core/gpu.cpp
  engine/core/graph.cpp
  engine/core/stall_hook.cpp
  engine/core/weights.cpp
  engine/core/layout.cpp
)
target_include_directories(archi_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/own
)
target_link_libraries(archi_core PUBLIC archi_sycl archi_warnings archi_plan archi_platform)

# ---- Xe2 GPU kernels (40 TUs, exact SPIR-V image boundary preservation) ----
add_library(archi_kernels_xe STATIC
  engine/kernels/xe/elementwise.cpp
  engine/kernels/xe/iq_kernels.cpp
  engine/kernels/xe/native_mmvq.cpp
  engine/kernels/xe/rope.cpp
  engine/kernels/xe/router.cpp
  engine/kernels/xe/bf16_gemv.cpp
  engine/kernels/xe/quantize_act.cpp
  engine/kernels/xe/qsa.cpp
  engine/kernels/xe/kv_q8.cpp
  engine/kernels/xe/kv_q4.cpp
  engine/kernels/xe/qsa_decode_attn.cpp
  engine/kernels/xe/kv_stream.cpp
  engine/kernels/xe/gdn.cpp
  engine/kernels/xe/gr.cpp
  engine/kernels/xe/fused_gr.cpp
  engine/kernels/xe/cvec.cpp
  engine/kernels/xe/verify_kernels.cpp
  engine/kernels/xe/s_gemv.cpp
  engine/kernels/xe/s2_gemv.cpp
  engine/kernels/xe/shared_expert.cpp
  engine/kernels/xe/sampler.cpp
  engine/kernels/xe/native_gdn.cpp
  engine/kernels/xe/native_moe.cpp
  engine/kernels/xe/fused_gdn.cpp
  engine/kernels/xe/native_gdn_preprocess.cpp
  engine/kernels/xe/native_ple_postops.cpp
  engine/kernels/xe/native_qsa.cpp
  engine/kernels/xe/native_qsa_indexer.cpp
  engine/kernels/xe/native_flash_attn.cpp
  engine/kernels/xe/qsa_select.cpp
  engine/kernels/xe/dequant_bf16.cpp
  engine/kernels/xe/ple.cpp
  engine/kernels/xe/s2_expert_grouped.cpp
  engine/kernels/xe/qsa_prompt_attn.cpp
  engine/kernels/xe/xmx_gemm.cpp
  engine/kernels/xe/iq_mmq.cpp
  engine/kernels/xe/matrix_report.cpp
  engine/kernels/xe/expert_own.cpp
  engine/kernels/xe/native_mmvq_ext.cpp
  engine/kernels/xe/iq_gemm_f16.cpp
)
target_include_directories(archi_kernels_xe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/own)
target_link_libraries(archi_kernels_xe PUBLIC archi_core archi_ngram)
if(ARCHI_XE_IQ4_LUT_SWAR)
  target_compile_definitions(archi_kernels_xe PRIVATE ARCHI_XE_IQ4_LUT_SWAR=1)
endif()
target_compile_options(archi_kernels_xe PRIVATE -fno-fast-math -ffp-contract=off)
if(MSVC OR CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  # Preserve exact non-contracted IEEE FP on iq_kernels TU without polluting RoPE/pow images
  set_source_files_properties(engine/kernels/xe/iq_kernels.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
endif()

# ---- Engine runtime (15 TUs) -----------------------------------------------
add_library(archi_engine STATIC
  engine/core/layer.cpp
  engine/core/session.cpp
  engine/core/expert_source.cpp
  engine/core/expert_cache.cpp
  engine/core/native_head.cpp
  engine/core/native_dense.cpp
  engine/core/verify.cpp
  engine/core/pcie_split.cpp
  engine/core/mtp.cpp
  engine/core/conv_snapshot.cpp
  engine/core/conv_state.cpp
  engine/core/conv_memory.cpp
  engine/core/conv_disk.cpp
  engine/core/conv_file.cpp
  engine/core/vmm.cpp
)
target_include_directories(archi_engine PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/own
)
target_link_libraries(archi_engine PUBLIC archi_core archi_kernels_xe archi_kernels_cpu)

# ---- Prefill pipeline (4 TUs) ----------------------------------------------
add_library(archi_prefill STATIC
  engine/prefill/gemm.cpp
  engine/prefill/kernels.cpp
  engine/prefill/prefill.cpp
  engine/prefill/moe_mmq.cpp
)
target_include_directories(archi_prefill PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/own
)
target_link_libraries(archi_prefill PUBLIC archi_engine)

# ---- Executables -----------------------------------------------------------
add_executable(architec engine/app/architec_main.cpp)
archi_utf8_manifest(architec)
target_link_libraries(architec PRIVATE archi_engine archi_prefill archi_spec)

add_executable(architec-device engine/app/device_main.cpp)
archi_utf8_manifest(architec-device)
target_link_libraries(architec-device PRIVATE archi_core archi_kernels_cpu)

add_executable(architec-gguf engine/app/gguf_main.cpp)
target_link_libraries(architec-gguf PRIVATE archi_artifact)

add_executable(architec-dequant engine/app/dequant_main.cpp)
target_link_libraries(architec-dequant PRIVATE archi_artifact)
target_compile_definitions(architec-dequant PRIVATE ARCHI_DEQUANT_SELFTEST)

add_executable(architec-plan engine/app/plan_main.cpp)
target_link_libraries(architec-plan PRIVATE archi_plan)

# Pure-CPU vision runner: no SYCL / GPU API / external library is linked (zero resident VRAM).
add_executable(architec-vision engine/app/vision_main.cpp)
archi_utf8_manifest(architec-vision)
target_link_libraries(architec-vision PRIVATE archi_artifact archi_vision_kernels archi_warnings Threads::Threads)
if(WIN32)
  target_link_libraries(architec-vision PRIVATE windowscodecs ole32)
endif()

# Pure-MIT Win32 GUI Launcher: zero SYCL/GPU, zero external DLLs (static CRT + Windows system DLLs only).
if(WIN32 AND ARCHI_BUILD_LAUNCHER)
  set_source_files_properties(
    own/launcher/architec_launcher.rc
    PROPERTIES OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/own/launcher/architec_launcher.ico"
  )
  add_executable(architec-launcher WIN32 engine/app/launcher_main.cpp own/launcher/architec_launcher.rc)
  target_include_directories(architec-launcher PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/own)
  target_compile_definitions(architec-launcher PRIVATE UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX)
  target_compile_options(architec-launcher PRIVATE -Wall -Wextra -Os /GR-)
  set_property(TARGET architec-launcher PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
  target_link_libraries(architec-launcher PRIVATE
    user32 gdi32 comctl32 comdlg32 shell32 advapi32 winhttp dwmapi uxtheme ole32
  )
  set(_launcher_manifest "${CMAKE_CURRENT_SOURCE_DIR}/cmake/architec-launcher.manifest")
  target_link_options(architec-launcher PRIVATE
    "LINKER:/MANIFESTINPUT:${_launcher_manifest}"
    "LINKER:/OPT:REF"
    "LINKER:/OPT:ICF"
    "LINKER:/DEBUG:NONE"
  )
endif()

configure_file(cmake/BUILD.json.in BUILD.json @ONLY)

# ---- Pure-MIT Test Suites --------------------------------------------------
if(ARCHI_BUILD_TESTS)
  enable_testing()

  function(archi_add_own_test name src)
    add_executable(${name} ${src})
    target_include_directories(${name} PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/own
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/own_host
    )
    target_link_libraries(${name} PRIVATE archi_warnings Threads::Threads)
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 60)
  endfunction()

  archi_add_own_test(own_memory_test own/memory/test_own_memory.cpp)
  archi_add_own_test(native_dense_loader_test own/memory/test_native_dense_loader.cpp)
  archi_add_own_test(expert_source_b70_test own/memory/test_expert_source_b70.cpp)
  archi_add_own_test(prefill_stager_core_test own/memory/test_prefill_stager_core.cpp)
  archi_add_own_test(prefill_planner_b70_test own/runtime/test_prefill_planner_b70.cpp)
  archi_add_own_test(p7_runtime_test own/runtime/test_p7_runtime.cpp)
  archi_add_own_test(p72_runtime_test own/runtime/test_p72_runtime.cpp)
  archi_add_own_test(p73_serve_loop_test own/runtime/test_p73_serve_loop.cpp)
  archi_add_own_test(p74_runtime_test own/runtime/test_p74_runtime.cpp)
  archi_add_own_test(p75_runtime_test own/runtime/test_p75_runtime.cpp)
  archi_add_own_test(p76_runtime_test own/runtime/test_p76_runtime.cpp)
  archi_add_own_test(p77_runtime_test own/runtime/test_p77_runtime.cpp)
  archi_add_own_test(p78_runtime_test own/runtime/test_p78_runtime.cpp)
  archi_add_own_test(p79_runtime_test own/runtime/test_p79_runtime.cpp)
  archi_add_own_test(m22_phase22_own_test own/runtime/test_m22_phase22_own.cpp)
  if(MSVC)
    target_compile_options(m22_phase22_own_test PRIVATE /fp:precise)
  else()
    target_compile_options(m22_phase22_own_test PRIVATE -fno-fast-math -ffp-contract=off)
  endif()

  archi_add_own_test(m12_host_runtime_test tests/own_host/m12_host_runtime_test.cpp)
  archi_add_own_test(m13_host_runtime_test tests/own_host/m13_host_runtime_test.cpp)
  archi_add_own_test(m16_host_runtime_test tests/own_host/m16_host_runtime_test.cpp)
  archi_add_own_test(m17_host_xe_helpers_test tests/own_host/m17_host_xe_helpers_test.cpp)

  # SYCL-header pure-MIT host tests
  foreach(_st m18_xe_orch_host_test m19_host_own_test m20_phase20_own_test m21_phase21_own_test)
    add_executable(${_st} tests/own_host/${_st}.cpp)
    target_include_directories(${_st} PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/own
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/own_host
    )
    target_link_libraries(${_st} PRIVATE archi_sycl archi_warnings Threads::Threads)
    add_test(NAME ${_st} COMMAND ${_st})
    set_tests_properties(${_st} PROPERTIES TIMEOUT 60)
  endforeach()

  # Pure-MIT B70 GPU dispatch parity test
  add_executable(archi_gpu_dispatch_test tests/archi_gpu_dispatch_test.cpp)
  target_include_directories(archi_gpu_dispatch_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/own
  )
  target_link_libraries(archi_gpu_dispatch_test PRIVATE archi_prefill archi_kernels_xe archi_core)
  target_compile_options(archi_gpu_dispatch_test PRIVATE -fno-fast-math -ffp-contract=off)
  add_test(NAME archi_gpu_dispatch_test COMMAND archi_gpu_dispatch_test)
  set_tests_properties(archi_gpu_dispatch_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

  add_test(NAME architec_device_selftest COMMAND architec-device --selftest)
  set_tests_properties(architec_device_selftest PROPERTIES TIMEOUT 60)

  # Pure-MIT, pure-CPU vision runner tests
  add_executable(archi_vision_test tests/archi_vision_test.cpp)
  target_link_libraries(archi_vision_test PRIVATE archi_artifact archi_vision_kernels archi_warnings Threads::Threads)
  if(WIN32)
    target_link_libraries(archi_vision_test PRIVATE windowscodecs ole32)
  endif()
  add_test(NAME archi_vision_test COMMAND archi_vision_test)
  set_tests_properties(archi_vision_test PROPERTIES TIMEOUT 120)
  add_test(NAME architec_vision_selftest COMMAND architec-vision --selftest)
  set_tests_properties(architec_vision_selftest PROPERTIES TIMEOUT 60)

  # ArcHitecture-H runtime ISA dispatch test (copy_to_pinned / vision / B65 policy / AVX2 force)
  add_executable(archi_h_dispatch_test tests/archi_h_dispatch_test.cpp)
  target_include_directories(archi_h_dispatch_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/own
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
  )
  target_link_libraries(archi_h_dispatch_test PRIVATE archi_platform archi_vision_kernels archi_kernels_cpu archi_artifact Threads::Threads)
  add_test(NAME archi_h_dispatch_test COMMAND archi_h_dispatch_test)
  set_tests_properties(archi_h_dispatch_test PROPERTIES TIMEOUT 120)

  # Phase 31b low-RAM auto-profile test (pure MIT, header-only, no GPU)
  add_executable(archi_low_ram_test tests/archi_low_ram_test.cpp)
  target_include_directories(archi_low_ram_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/own)
  add_test(NAME archi_low_ram_test COMMAND archi_low_ram_test)
  set_tests_properties(archi_low_ram_test PROPERTIES TIMEOUT 60)
  add_executable(archi_eviction_guard_test tests/archi_eviction_guard_test.cpp)
  target_include_directories(archi_eviction_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/own)
  target_link_libraries(archi_eviction_guard_test PRIVATE Threads::Threads)
  add_test(NAME archi_eviction_guard_test COMMAND archi_eviction_guard_test)
  set_tests_properties(archi_eviction_guard_test PROPERTIES TIMEOUT 120)

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_core_test.cpp")
    add_executable(archi_core_test tests/archi_core_test.cpp)
    target_link_libraries(archi_core_test PRIVATE archi_engine archi_spec archi_ngram archi_artifact)
    add_test(NAME archi_core_test COMMAND archi_core_test)
    set_tests_properties(archi_core_test PROPERTIES TIMEOUT 60)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_cpu_parity_test.cpp")
    add_executable(archi_cpu_parity_test tests/archi_cpu_parity_test.cpp engine/core/stall_hook.cpp)
    target_link_libraries(archi_cpu_parity_test PRIVATE archi_kernels_cpu archi_artifact)
    add_test(NAME archi_cpu_parity_test COMMAND archi_cpu_parity_test)
    set_tests_properties(archi_cpu_parity_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_zero_deps_test.cpp")
    add_executable(archi_zero_deps_test tests/archi_zero_deps_test.cpp)
    target_link_libraries(archi_zero_deps_test PRIVATE archi_kernels_cpu archi_artifact Threads::Threads)
    add_test(NAME archi_zero_deps_test COMMAND archi_zero_deps_test)
    set_tests_properties(archi_zero_deps_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_lang_guard_test.cpp")
    add_executable(archi_lang_guard_test tests/archi_lang_guard_test.cpp)
    target_include_directories(archi_lang_guard_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(archi_lang_guard_test PRIVATE archi_kernels_xe archi_core Threads::Threads)
    target_compile_options(archi_lang_guard_test PRIVATE -fno-fast-math -ffp-contract=off)
    add_test(NAME archi_lang_guard_test COMMAND archi_lang_guard_test)
    set_tests_properties(archi_lang_guard_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_cvec_test.cpp")
    add_executable(archi_cvec_test tests/archi_cvec_test.cpp)
    target_include_directories(archi_cvec_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(archi_cvec_test PRIVATE archi_prefill archi_kernels_xe archi_core Threads::Threads)
    target_compile_options(archi_cvec_test PRIVATE -fno-fast-math -ffp-contract=off)
    add_test(NAME archi_cvec_test COMMAND archi_cvec_test)
    set_tests_properties(archi_cvec_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_cvec_tap_test.cpp")
    add_executable(archi_cvec_tap_test tests/archi_cvec_tap_test.cpp)
    target_include_directories(archi_cvec_tap_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/own)
    target_link_libraries(archi_cvec_tap_test PRIVATE archi_warnings Threads::Threads)
    add_test(NAME archi_cvec_tap_test COMMAND archi_cvec_tap_test)
    set_tests_properties(archi_cvec_tap_test PROPERTIES TIMEOUT 60)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_launcher_test.cpp")
    add_executable(archi_launcher_test tests/archi_launcher_test.cpp)
    target_include_directories(archi_launcher_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/own)
    target_compile_options(archi_launcher_test PRIVATE -Wall -Wextra)
    target_link_libraries(archi_launcher_test PRIVATE Threads::Threads)
    if(WIN32)
      target_compile_definitions(archi_launcher_test PRIVATE UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX)
      set_property(TARGET archi_launcher_test PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
      target_link_libraries(archi_launcher_test PRIVATE winhttp)
    endif()
    add_test(NAME archi_launcher_test COMMAND archi_launcher_test)
    set_tests_properties(archi_launcher_test PROPERTIES TIMEOUT 60)
  endif()
  if(WIN32 AND ARCHI_BUILD_LAUNCHER)
    add_test(NAME architec_launcher_selftest COMMAND architec-launcher --selftest)
    set_tests_properties(architec_launcher_selftest PROPERTIES TIMEOUT 60)
  endif()
endif()

# ---- Dedicated Qwen4-35B-A3B Engine (ArcHitecture-F / Wave 3b) -------------
# Zero-modification isolation: architec.exe (engine/, include/, own/{kernels,runtime,weights,memory}/)
# is untouched; architec-q4 overlays include_q4/ and own/q4/ BEFORE include/ and own/.
option(ARCHI_BUILD_Q4 "Build dedicated Qwen4-35B-A3B engine (architec-q4.exe)" ON)
if(ARCHI_BUILD_Q4)
  set(_archi_q4_inc_before
    ${CMAKE_CURRENT_SOURCE_DIR}/include_q4
    ${CMAKE_CURRENT_SOURCE_DIR}/own/q4
  )
  set(_archi_q4_inc_base
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/own
  )

  add_library(archi_q4_ngram STATIC
    own/q4/runtime/ngram_table_q4.cpp
    engine/ngram/ple_reader.cpp
  )
  target_include_directories(archi_q4_ngram BEFORE PUBLIC ${_archi_q4_inc_before})
  target_include_directories(archi_q4_ngram PUBLIC ${_archi_q4_inc_base})
  target_link_libraries(archi_q4_ngram PUBLIC archi_warnings archi_platform Threads::Threads)

  add_library(archi_q4_kernels_cpu STATIC
    engine/kernels/cpu/expert.cpp
    engine/kernels/cpu/pool.cpp
    engine/kernels/cpu/expert_layout.cpp
    engine/kernels/cpu/q2_avx2.cpp
    engine/kernels/cpu/hadamard.cpp
    engine/kernels/cpu/kq_avx2.cpp
    engine/kernels/cpu/native_expert.cpp
    engine/kernels/cpu/iq_avx512.cpp
    engine/kernels/cpu/iq_avx2.cpp
    engine/kernels/cpu/canon_expert.cpp
    engine/kernels/cpu/tq_cpu.cpp
    engine/kernels/cpu/tq_avx2.cpp
    engine/kernels/cpu/tq_avx512.cpp
  )
  target_include_directories(archi_q4_kernels_cpu BEFORE PUBLIC ${_archi_q4_inc_before})
  target_include_directories(archi_q4_kernels_cpu PUBLIC ${_archi_q4_inc_base})
  if(ARCHI_HAVE_AVXVNNI_INTRINSICS)
    target_compile_definitions(archi_q4_kernels_cpu PRIVATE ARCHI_HAVE_AVXVNNI=1)
  endif()
  target_link_libraries(archi_q4_kernels_cpu PUBLIC archi_warnings Threads::Threads)
  target_compile_definitions(archi_q4_kernels_cpu PUBLIC ARCHI_NATIVE_EXPERTS=1)

  add_library(archi_q4_core STATIC
    engine/core/device.cpp
    engine/core/pinned.cpp
    engine/core/gpu.cpp
    engine/core/graph.cpp
    engine/core/stall_hook.cpp
    engine/core/weights.cpp
    engine_q4/core/layout.cpp
  )
  target_include_directories(archi_q4_core BEFORE PUBLIC ${_archi_q4_inc_before})
  target_include_directories(archi_q4_core PUBLIC ${_archi_q4_inc_base})
  target_link_libraries(archi_q4_core PUBLIC archi_sycl archi_warnings archi_platform)

  add_library(archi_q4_kernels_xe STATIC
    engine/kernels/xe/elementwise.cpp
    engine/kernels/xe/iq_kernels.cpp
    engine/kernels/xe/native_mmvq.cpp
    engine/kernels/xe/rope.cpp
    engine/kernels/xe/router.cpp
    engine/kernels/xe/bf16_gemv.cpp
    engine/kernels/xe/quantize_act.cpp
    engine/kernels/xe/qsa.cpp
    engine/kernels/xe/kv_q8.cpp
    engine/kernels/xe/kv_q4.cpp
    engine/kernels/xe/qsa_decode_attn.cpp
    engine/kernels/xe/kv_stream.cpp
    engine/kernels/xe/gdn.cpp
    engine/kernels/xe/gr.cpp
    engine/kernels/xe/fused_gr.cpp
    engine_q4/kernels/xe/cvec.cpp
    engine/kernels/xe/verify_kernels.cpp
    engine/kernels/xe/s_gemv.cpp
    engine/kernels/xe/s2_gemv.cpp
    engine/kernels/xe/shared_expert.cpp
    engine_q4/kernels/xe/sampler.cpp
    engine/kernels/xe/native_gdn.cpp
    engine/kernels/xe/native_moe.cpp
    engine/kernels/xe/fused_gdn.cpp
    engine/kernels/xe/native_gdn_preprocess.cpp
    engine/kernels/xe/native_ple_postops.cpp
    engine/kernels/xe/native_qsa.cpp
    engine/kernels/xe/native_qsa_indexer.cpp
    engine/kernels/xe/native_flash_attn.cpp
    engine/kernels/xe/qsa_select.cpp
    engine/kernels/xe/dequant_bf16.cpp
    engine/kernels/xe/ple.cpp
    engine/kernels/xe/s2_expert_grouped.cpp
    engine/kernels/xe/qsa_prompt_attn.cpp
    engine/kernels/xe/xmx_gemm.cpp
    engine/kernels/xe/iq_mmq.cpp
    engine/kernels/xe/matrix_report.cpp
    engine/kernels/xe/expert_own.cpp
    engine/kernels/xe/native_mmvq_ext.cpp
    engine/kernels/xe/iq_gemm_f16.cpp
  )
  target_include_directories(archi_q4_kernels_xe BEFORE PUBLIC ${_archi_q4_inc_before})
  target_include_directories(archi_q4_kernels_xe PUBLIC ${_archi_q4_inc_base})
  target_link_libraries(archi_q4_kernels_xe PUBLIC archi_q4_core archi_q4_ngram)
  if(ARCHI_XE_IQ4_LUT_SWAR)
    target_compile_definitions(archi_q4_kernels_xe PRIVATE ARCHI_XE_IQ4_LUT_SWAR=1)
  endif()
  target_compile_options(archi_q4_kernels_xe PRIVATE -fno-fast-math -ffp-contract=off)

  # Wave 5b P1: Adaptive Looped bridge kernels, a TU of their own with -fno-fast-math ONLY (the contraction mode stays at the
  # default), so the SPIR-V ContractionOff count of architec-q4.exe stays unchanged.  No AVX-512 / host ISA code in this TU.
  add_library(archi_q4_loop_xe STATIC
    engine_q4/kernels/xe/loop_bridge_q4.cpp
  )
  target_include_directories(archi_q4_loop_xe BEFORE PUBLIC ${_archi_q4_inc_before})
  target_include_directories(archi_q4_loop_xe PUBLIC ${_archi_q4_inc_base})
  target_link_libraries(archi_q4_loop_xe PUBLIC archi_q4_core)
  target_compile_options(archi_q4_loop_xe PRIVATE -fno-fast-math)

  add_library(archi_q4_engine STATIC
    engine_q4/core/layer_q4.cpp
    engine_q4/core/session_q4.cpp
    engine/core/expert_source.cpp
    engine_q4/core/expert_cache_q4.cpp
    engine_q4/core/native_head_q4.cpp
    engine_q4/core/native_dense.cpp
    engine_q4/core/verify.cpp
    engine/core/pcie_split.cpp
    engine_q4/core/mtp.cpp
    engine/core/conv_snapshot.cpp
    engine/core/conv_state.cpp
    engine/core/conv_memory.cpp
    engine/core/conv_disk.cpp
    engine/core/conv_file.cpp
    engine/core/vmm.cpp
  )
  target_include_directories(archi_q4_engine BEFORE PUBLIC ${_archi_q4_inc_before})
  target_include_directories(archi_q4_engine PUBLIC ${_archi_q4_inc_base})
  target_link_libraries(archi_q4_engine PUBLIC archi_q4_core archi_q4_kernels_xe archi_q4_kernels_cpu archi_q4_loop_xe)

  add_library(archi_q4_prefill STATIC
    engine/prefill/gemm.cpp
    engine/prefill/kernels.cpp
    engine/prefill/prefill.cpp
    engine/prefill/moe_mmq.cpp
  )
  target_include_directories(archi_q4_prefill BEFORE PUBLIC ${_archi_q4_inc_before})
  target_include_directories(archi_q4_prefill PUBLIC ${_archi_q4_inc_base})
  target_link_libraries(archi_q4_prefill PUBLIC archi_q4_engine)

  add_executable(architec-q4 engine_q4/app/architec_q4_main.cpp)
  archi_utf8_manifest(architec-q4)
  target_include_directories(architec-q4 BEFORE PRIVATE ${_archi_q4_inc_before})
  target_include_directories(architec-q4 PRIVATE ${_archi_q4_inc_base})
  target_link_libraries(architec-q4 PRIVATE archi_q4_engine archi_q4_prefill archi_spec)

  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_q4_core_test.cpp")
    add_executable(archi_q4_core_test tests/archi_q4_core_test.cpp)
    target_include_directories(archi_q4_core_test BEFORE PRIVATE ${_archi_q4_inc_before})
    target_include_directories(archi_q4_core_test PRIVATE ${_archi_q4_inc_base})
    target_link_libraries(archi_q4_core_test PRIVATE archi_warnings Threads::Threads)
    add_test(NAME archi_q4_core_test COMMAND archi_q4_core_test)
    set_tests_properties(archi_q4_core_test PROPERTIES TIMEOUT 60)
  endif()

  # Wave 3b-2: CPU unit tests always run; the sampler ctx-bias GPU parity section self-skips when no GPU is present
  # (same contract as archi_lang_guard_test, so it passes on a non-AVX512 / no-B70 host and on the B70 Desktop alike).
  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_q4_lang_guard_test.cpp")
    add_executable(archi_q4_lang_guard_test tests/archi_q4_lang_guard_test.cpp)
    target_include_directories(archi_q4_lang_guard_test BEFORE PRIVATE ${_archi_q4_inc_before})
    target_include_directories(archi_q4_lang_guard_test PRIVATE ${_archi_q4_inc_base})
    target_link_libraries(archi_q4_lang_guard_test PRIVATE archi_q4_kernels_xe archi_q4_core archi_warnings Threads::Threads)
    target_compile_options(archi_q4_lang_guard_test PRIVATE -fno-fast-math -ffp-contract=off)
    add_test(NAME archi_q4_lang_guard_test COMMAND archi_q4_lang_guard_test)
    set_tests_properties(archi_q4_lang_guard_test PROPERTIES TIMEOUT 120)
  endif()

  # Top-n-sigma (Language Guard spec section 7): CPU oracle / protocol / CLI sections always run; the GPU sections (raw-logit
  # std kernel, sample_tokens, coupled_draft_sample_ctx) self-skip when no GPU is present.
  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_q4_top_nsigma_test.cpp")
    add_executable(archi_q4_top_nsigma_test tests/archi_q4_top_nsigma_test.cpp)
    target_include_directories(archi_q4_top_nsigma_test BEFORE PRIVATE ${_archi_q4_inc_before})
    target_include_directories(archi_q4_top_nsigma_test PRIVATE ${_archi_q4_inc_base})
    target_link_libraries(archi_q4_top_nsigma_test PRIVATE archi_q4_kernels_xe archi_q4_core archi_warnings Threads::Threads)
    target_compile_options(archi_q4_top_nsigma_test PRIVATE -fno-fast-math -ffp-contract=off)
    add_test(NAME archi_q4_top_nsigma_test COMMAND archi_q4_top_nsigma_test)
    set_tests_properties(archi_q4_top_nsigma_test PROPERTIES TIMEOUT 120)
  endif()

  # Q4 Control Vector (R2): synthetic 1D [2048] 40-layer GGUF validation, range/dim guards, and GPU per-row batch isolation.
  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_q4_cvec_test.cpp")
    add_executable(archi_q4_cvec_test tests/archi_q4_cvec_test.cpp)
    target_include_directories(archi_q4_cvec_test BEFORE PRIVATE ${_archi_q4_inc_before})
    target_include_directories(archi_q4_cvec_test PRIVATE ${_archi_q4_inc_base})
    target_link_libraries(archi_q4_cvec_test PRIVATE archi_q4_kernels_xe archi_q4_core archi_warnings Threads::Threads)
    target_compile_options(archi_q4_cvec_test PRIVATE -fno-fast-math -ffp-contract=off)
    add_test(NAME archi_q4_cvec_test COMMAND archi_q4_cvec_test)
    set_tests_properties(archi_q4_cvec_test PROPERTIES TIMEOUT 120)
  endif()

  # Wave 4a (Package C): embedded-MTP unit tests (synthetic GGUF, state slot key, VRAM admission, adaptive chain) always run;
  # the ctx-bias draft sampler GPU parity section self-skips when no GPU is present.
  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_q4_mtp_test.cpp")
    add_executable(archi_q4_mtp_test tests/archi_q4_mtp_test.cpp)
    target_include_directories(archi_q4_mtp_test BEFORE PRIVATE ${_archi_q4_inc_before})
    target_include_directories(archi_q4_mtp_test PRIVATE ${_archi_q4_inc_base})
    target_link_libraries(archi_q4_mtp_test PRIVATE archi_q4_kernels_xe archi_q4_core archi_warnings Threads::Threads)
    target_compile_options(archi_q4_mtp_test PRIVATE -fno-fast-math -ffp-contract=off)
    add_test(NAME archi_q4_mtp_test COMMAND archi_q4_mtp_test)
    set_tests_properties(archi_q4_mtp_test PROPERTIES TIMEOUT 180)
  endif()

  # Wave 3c (Track A): batch admission / dynamic multi-draft scheduler / per-slot Language Guard isolation.  CPU only (header
  # only logic + the Language Guard phase tracker), no GPU and no engine library: fast on the 258V and on the Desktop alike.
  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_q4_batch_test.cpp")
    add_executable(archi_q4_batch_test tests/archi_q4_batch_test.cpp)
    target_include_directories(archi_q4_batch_test BEFORE PRIVATE ${_archi_q4_inc_before})
    target_include_directories(archi_q4_batch_test PRIVATE ${_archi_q4_inc_base})
    target_link_libraries(archi_q4_batch_test PRIVATE archi_warnings Threads::Threads)
    add_test(NAME archi_q4_batch_test COMMAND archi_q4_batch_test)
    set_tests_properties(archi_q4_batch_test PROPERTIES TIMEOUT 60)
  endif()

  # Wave 5b P1: Adaptive Looped sidecar (config, kill-switches, json / safetensors loader, pre-fold) CPU tests always run; the
  # bridge-kernel and MTP-window anchor-GDN GPU parity sections self-skip only when no GPU is present.
  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_q4_loop_test.cpp")
    add_executable(archi_q4_loop_test tests/archi_q4_loop_test.cpp)
    target_include_directories(archi_q4_loop_test BEFORE PRIVATE ${_archi_q4_inc_before})
    target_include_directories(archi_q4_loop_test PRIVATE ${_archi_q4_inc_base})
    target_link_libraries(archi_q4_loop_test PRIVATE archi_q4_loop_xe archi_q4_kernels_xe archi_q4_core archi_warnings Threads::Threads)
    target_compile_options(archi_q4_loop_test PRIVATE -fno-fast-math -ffp-contract=off)
    add_test(NAME archi_q4_loop_test COMMAND archi_q4_loop_test)
    set_tests_properties(archi_q4_loop_test PROPERTIES TIMEOUT 180)
  endif()

  # Wave 6 Stage S1: pure MIT unit tests for iGPU UMA auto-policy, real-time OS RAM budget, and Direct I/O 1x loader.
  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_q4_uma_test.cpp")
    add_executable(archi_q4_uma_test tests/archi_q4_uma_test.cpp)
    target_include_directories(archi_q4_uma_test BEFORE PRIVATE ${_archi_q4_inc_before})
    target_include_directories(archi_q4_uma_test PRIVATE ${_archi_q4_inc_base})
    target_link_libraries(archi_q4_uma_test PRIVATE archi_warnings Threads::Threads)
    add_test(NAME archi_q4_uma_test COMMAND archi_q4_uma_test)
    set_tests_properties(archi_q4_uma_test PROPERTIES TIMEOUT 60)
  endif()

  # Wave 9 Stage W9-1a: pure MIT unit tests for ACVI/ACVT residual tap binary contract, TapSink, and stream averaging.
  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_q4_cvec_tap_test.cpp")
    add_executable(archi_q4_cvec_tap_test tests/archi_q4_cvec_tap_test.cpp)
    target_include_directories(archi_q4_cvec_tap_test BEFORE PRIVATE ${_archi_q4_inc_before})
    target_include_directories(archi_q4_cvec_tap_test PRIVATE ${_archi_q4_inc_base})
    target_link_libraries(archi_q4_cvec_tap_test PRIVATE archi_warnings Threads::Threads)
    add_test(NAME archi_q4_cvec_tap_test COMMAND archi_q4_cvec_tap_test)
    set_tests_properties(archi_q4_cvec_tap_test PROPERTIES TIMEOUT 60)
  endif()
endif()

# ---- Dedicated DeepSeek-V4.1-Flash Engine & I/O Layer (Phase DS-1+) ---------
# Zero-modification isolation: engine/, engine_q4/, include/, include_q4/, own/runtime/eviction_guard_b70.hpp
# remain completely untouched. All DS4 code lives under include_ds4/, own/ds4/, engine_ds4/, tests/.
option(ARCHI_BUILD_DS4 "Build DeepSeek-V4.1-Flash (engine_ds4) benchmarks and tests" ON)
if(ARCHI_BUILD_DS4)
  # Dedicated AVX-512 TU for IQ1_S expert rows (strictly isolated; allow-listed in tools/audit_avx512_isa.py).
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/own/ds4/kernels/cpu/ds4_iq1s_avx512.cpp")
    add_library(archi_ds4_iq1s_avx512 STATIC own/ds4/kernels/cpu/ds4_iq1s_avx512.cpp)
    target_include_directories(archi_ds4_iq1s_avx512 PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR}/include_ds4
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_compile_options(archi_ds4_iq1s_avx512 PRIVATE -Wall -Wextra ${ARCHI_AVX512_FLAGS})
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine_ds4/app/architec_ds4_io_bench.cpp")
    add_executable(architec-ds4-io-bench engine_ds4/app/architec_ds4_io_bench.cpp)
    archi_utf8_manifest(architec-ds4-io-bench)
    target_include_directories(architec-ds4-io-bench PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_ds4
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(architec-ds4-io-bench PRIVATE archi_sycl archi_warnings Threads::Threads)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine_ds4/app/architec_ds4_oracle.cpp")
    add_executable(architec-ds4-oracle engine_ds4/app/architec_ds4_oracle.cpp)
    archi_utf8_manifest(architec-ds4-oracle)
    target_include_directories(architec-ds4-oracle PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_ds4
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(architec-ds4-oracle PRIVATE archi_ds4_iq1s_avx512 archi_warnings Threads::Threads)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine_ds4/app/architec_ds4_quant.cpp")
    add_executable(architec-ds4-quant engine_ds4/app/architec_ds4_quant.cpp)
    archi_utf8_manifest(architec-ds4-quant)
    target_include_directories(architec-ds4-quant PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_ds4
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(architec-ds4-quant PRIVATE archi_warnings Threads::Threads)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine_ds4/app/architec_ds4_main.cpp")
    add_executable(architec-ds4 engine_ds4/app/architec_ds4_main.cpp)
    archi_utf8_manifest(architec-ds4)
    target_include_directories(architec-ds4 PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_ds4
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    # Strict ContractionOff == 0 discipline: rely on archi_sycl (-foffload-fp32-prec-div/sqrt) + #pragma clang fp reciprocal(off).
    # Never pass /fp:precise or -ffp-contract=off here (icx emits SPIR-V OpExecutionMode ContractionOff for those).
    target_link_libraries(architec-ds4 PRIVATE archi_sycl archi_ds4_iq1s_avx512 archi_warnings Threads::Threads)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine_ds4/app/architec_ds4_vision.cpp")
    add_executable(architec-ds4-vision engine_ds4/app/architec_ds4_vision.cpp)
    archi_utf8_manifest(architec-ds4-vision)
    target_include_directories(architec-ds4-vision PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_ds4
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(architec-ds4-vision PRIVATE archi_vision_kernels archi_warnings Threads::Threads)
    if(WIN32)
      target_link_libraries(architec-ds4-vision PRIVATE windowscodecs ole32)
    endif()
  endif()

  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_ds4_io_test.cpp")
    add_executable(archi_ds4_io_test tests/archi_ds4_io_test.cpp)
    target_include_directories(archi_ds4_io_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_ds4
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(archi_ds4_io_test PRIVATE archi_warnings Threads::Threads)
    add_test(NAME archi_ds4_io_test COMMAND archi_ds4_io_test)
    set_tests_properties(archi_ds4_io_test PROPERTIES TIMEOUT 120)
  endif()

  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_ds4_math_test.cpp")
    add_executable(archi_ds4_math_test tests/archi_ds4_math_test.cpp)
    target_include_directories(archi_ds4_math_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_ds4
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(archi_ds4_math_test PRIVATE archi_ds4_iq1s_avx512 archi_warnings Threads::Threads)
    add_test(NAME archi_ds4_math_test COMMAND archi_ds4_math_test)
    set_tests_properties(archi_ds4_math_test PROPERTIES TIMEOUT 120)
  endif()

  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_mxfp4_test.cpp")
    add_executable(archi_mxfp4_test tests/archi_mxfp4_test.cpp)
    target_include_directories(archi_mxfp4_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_ds4
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(archi_mxfp4_test PRIVATE archi_sycl archi_warnings Threads::Threads)
    add_test(NAME archi_mxfp4_test COMMAND archi_mxfp4_test)
    set_tests_properties(archi_mxfp4_test PROPERTIES TIMEOUT 120)
  endif()

  if(ARCHI_BUILD_TESTS AND TARGET architec-ds4-io-bench)
    add_test(NAME architec_ds4_io_bench_selftest COMMAND architec-ds4-io-bench --selftest)
    set_tests_properties(architec_ds4_io_bench_selftest PROPERTIES TIMEOUT 60)
  endif()

  if(ARCHI_BUILD_TESTS AND TARGET architec-ds4-oracle)
    add_test(NAME architec_ds4_oracle_selftest COMMAND architec-ds4-oracle --selftest)
    set_tests_properties(architec_ds4_oracle_selftest PROPERTIES TIMEOUT 60)
  endif()
  if(ARCHI_BUILD_TESTS AND TARGET architec-ds4-quant)
    add_test(NAME architec_ds4_quant_selftest COMMAND architec-ds4-quant --selftest)
    set_tests_properties(architec_ds4_quant_selftest PROPERTIES TIMEOUT 60)
  endif()

  if(ARCHI_BUILD_TESTS AND TARGET architec-ds4)
    add_test(NAME architec_ds4_selftest COMMAND architec-ds4 --selftest)
    set_tests_properties(architec_ds4_selftest PROPERTIES TIMEOUT 120)
  endif()

  if(ARCHI_BUILD_TESTS AND TARGET architec-ds4-vision)
    add_test(NAME architec_ds4_vision_selftest COMMAND architec-ds4-vision --selftest)
    set_tests_properties(architec_ds4_vision_selftest PROPERTIES TIMEOUT 60)
  endif()

  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_ds4_launcher_test.cpp")
    add_executable(archi_ds4_launcher_test tests/archi_ds4_launcher_test.cpp)
    target_include_directories(archi_ds4_launcher_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/own)
    target_compile_options(archi_ds4_launcher_test PRIVATE -Wall -Wextra)
    target_link_libraries(archi_ds4_launcher_test PRIVATE Threads::Threads)
    if(WIN32)
      target_compile_definitions(archi_ds4_launcher_test PRIVATE UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX)
      set_property(TARGET archi_ds4_launcher_test PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
      target_link_libraries(archi_ds4_launcher_test PRIVATE winhttp)
    endif()
    add_test(NAME archi_ds4_launcher_test COMMAND archi_ds4_launcher_test)
    set_tests_properties(archi_ds4_launcher_test PROPERTIES TIMEOUT 60)
  endif()

  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_ds4_cvec_test.cpp")
    add_executable(archi_ds4_cvec_test tests/archi_ds4_cvec_test.cpp)
    target_include_directories(archi_ds4_cvec_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_ds4
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(archi_ds4_cvec_test PRIVATE archi_warnings Threads::Threads)
    add_test(NAME archi_ds4_cvec_test COMMAND archi_ds4_cvec_test)
    set_tests_properties(archi_ds4_cvec_test PROPERTIES TIMEOUT 60)
  endif()
endif()

# ---- Dedicated Mistral 5 Nano (NemoChonk-95B-A7B-Preview) Engine (Phase M5) -
# Zero-modification isolation: engine/, engine_q4/, engine_ds4/, include/, include_q4/,
# and own/runtime/eviction_guard_b70.hpp remain completely untouched.
option(ARCHI_BUILD_M5 "Build Mistral 5 Nano (NemoChonk) standalone engine (architec-m5.exe)" ON)
if(ARCHI_BUILD_M5)
  # Dedicated AVX-512 TU for MXFP4 cold expert rows (strictly isolated; allow-listed in tools/audit_avx512_isa.py).
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/own/m5/kernels/cpu/m5_mxfp4_avx512.cpp")
    add_library(archi_m5_mxfp4_avx512 STATIC own/m5/kernels/cpu/m5_mxfp4_avx512.cpp)
    target_include_directories(archi_m5_mxfp4_avx512 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/own)
    target_compile_options(archi_m5_mxfp4_avx512 PRIVATE -Wall -Wextra ${ARCHI_AVX512_FLAGS})
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine_m5/app/architec_m5_main.cpp")
    add_executable(architec-m5 engine_m5/app/architec_m5_main.cpp)
    archi_utf8_manifest(architec-m5)
    target_include_directories(architec-m5 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/own)
    # Strict ContractionOff == 0 discipline: never pass /fp:precise or -ffp-contract=off here.
    target_link_libraries(architec-m5 PRIVATE archi_sycl archi_m5_mxfp4_avx512 archi_warnings Threads::Threads)
  endif()

  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_m5_mxfp4_cpu_test.cpp")
    add_executable(archi_m5_mxfp4_cpu_test tests/archi_m5_mxfp4_cpu_test.cpp)
    target_include_directories(archi_m5_mxfp4_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/own)
    target_link_libraries(archi_m5_mxfp4_cpu_test PRIVATE archi_m5_mxfp4_avx512 archi_warnings Threads::Threads)
    add_test(NAME archi_m5_mxfp4_cpu_test COMMAND archi_m5_mxfp4_cpu_test)
    set_tests_properties(archi_m5_mxfp4_cpu_test PROPERTIES TIMEOUT 60)
  endif()

  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_m5_parity_test.cpp")
    add_executable(archi_m5_parity_test tests/archi_m5_parity_test.cpp)
    target_include_directories(archi_m5_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/own)
    target_link_libraries(archi_m5_parity_test PRIVATE archi_sycl archi_m5_mxfp4_avx512 archi_warnings Threads::Threads)
    add_test(NAME archi_m5_parity_test COMMAND archi_m5_parity_test)
    set_tests_properties(archi_m5_parity_test PROPERTIES TIMEOUT 120)
  endif()

  if(ARCHI_BUILD_TESTS AND TARGET architec-m5)
    add_test(NAME architec_m5_selftest COMMAND architec-m5 --selftest)
    set_tests_properties(architec_m5_selftest PROPERTIES TIMEOUT 120)
  endif()

  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_m5_launcher_test.cpp")
    add_executable(archi_m5_launcher_test tests/archi_m5_launcher_test.cpp)
    target_include_directories(archi_m5_launcher_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/own)
    target_compile_options(archi_m5_launcher_test PRIVATE -Wall -Wextra)
    target_link_libraries(archi_m5_launcher_test PRIVATE Threads::Threads)
    if(WIN32)
      target_compile_definitions(archi_m5_launcher_test PRIVATE UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX)
      set_property(TARGET archi_m5_launcher_test PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
      target_link_libraries(archi_m5_launcher_test PRIVATE winhttp)
    endif()
    add_test(NAME archi_m5_launcher_test COMMAND archi_m5_launcher_test)
    set_tests_properties(archi_m5_launcher_test PROPERTIES TIMEOUT 60)
  endif()
endif()

# ---- Dedicated Meta Muse Glimmer 1.5 30B Engine (ArcHitecture-MG / Phase MG-0..MG-1) -
# Zero-modification isolation: engine/, include/, engine_q4/, include_q4/, engine_ds4/,
# and engine_m5/ remain completely untouched. All MG code lives under include_mg/ and engine_mg/.
option(ARCHI_BUILD_MG "Build Meta Muse Glimmer 1.5 standalone engine (architec-mg.exe)" ON)
if(ARCHI_BUILD_MG)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine_mg/app/architec_mg_main.cpp")
    add_executable(architec-mg engine_mg/app/architec_mg_main.cpp)
    archi_utf8_manifest(architec-mg)
    target_include_directories(architec-mg PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_mg
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    # Strict ContractionOff == 0 discipline: rely on archi_sycl (-foffload-fp32-prec-div/sqrt) + #pragma clang fp reciprocal(off).
    # Never pass /fp:precise or -ffp-contract=off here (icx emits SPIR-V OpExecutionMode ContractionOff for those).
    target_link_libraries(architec-mg PRIVATE archi_sycl archi_warnings Threads::Threads)
    if(WIN32)
      target_link_libraries(architec-mg PRIVATE windowscodecs ole32)
    endif()
  endif()

  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/mg_config_test.cpp")
    add_executable(mg_config_test tests/mg_config_test.cpp)
    target_include_directories(mg_config_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_mg
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(mg_config_test PRIVATE archi_warnings Threads::Threads)
    add_test(NAME mg_config_test COMMAND mg_config_test)
    set_tests_properties(mg_config_test PROPERTIES TIMEOUT 60)
  endif()

  if(ARCHI_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_mg_parity_test.cpp")
    add_executable(archi_mg_parity_test tests/archi_mg_parity_test.cpp)
    target_include_directories(archi_mg_parity_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_mg
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(archi_mg_parity_test PRIVATE archi_sycl archi_warnings Threads::Threads)
    add_test(NAME archi_mg_parity_test COMMAND archi_mg_parity_test)
    set_tests_properties(archi_mg_parity_test PROPERTIES TIMEOUT 180)

    add_executable(archi_mg_cvec_test tests/archi_mg_cvec_test.cpp)
    target_include_directories(archi_mg_cvec_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include_mg
      ${CMAKE_CURRENT_SOURCE_DIR}/own
    )
    target_link_libraries(archi_mg_cvec_test PRIVATE archi_sycl archi_warnings Threads::Threads)
    add_test(NAME archi_mg_cvec_test COMMAND archi_mg_cvec_test)
    set_tests_properties(archi_mg_cvec_test PROPERTIES TIMEOUT 180)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_mg_vision_test.cpp")
      add_executable(archi_mg_vision_test tests/archi_mg_vision_test.cpp)
      target_include_directories(archi_mg_vision_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include_mg
        ${CMAKE_CURRENT_SOURCE_DIR}/own
      )
      target_link_libraries(archi_mg_vision_test PRIVATE archi_sycl archi_warnings Threads::Threads)
      if(WIN32)
        target_link_libraries(archi_mg_vision_test PRIVATE windowscodecs ole32)
      endif()
      add_test(NAME archi_mg_vision_test COMMAND archi_mg_vision_test)
      set_tests_properties(archi_mg_vision_test PROPERTIES TIMEOUT 180)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_mg_dflash_test.cpp")
      add_executable(archi_mg_dflash_test tests/archi_mg_dflash_test.cpp)
      target_include_directories(archi_mg_dflash_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include_mg
        ${CMAKE_CURRENT_SOURCE_DIR}/own
      )
      target_link_libraries(archi_mg_dflash_test PRIVATE archi_sycl archi_warnings Threads::Threads)
      add_test(NAME archi_mg_dflash_test COMMAND archi_mg_dflash_test)
      set_tests_properties(archi_mg_dflash_test PROPERTIES TIMEOUT 180)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_mg_gsq_rco_quant_test.cpp")
      add_executable(archi_mg_gsq_rco_quant_test tests/archi_mg_gsq_rco_quant_test.cpp)
      target_include_directories(archi_mg_gsq_rco_quant_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include_mg
        ${CMAKE_CURRENT_SOURCE_DIR}/own
      )
      target_link_libraries(archi_mg_gsq_rco_quant_test PRIVATE archi_sycl archi_warnings Threads::Threads)
      if(WIN32)
        target_link_libraries(archi_mg_gsq_rco_quant_test PRIVATE windowscodecs ole32)
      endif()
      add_test(NAME archi_mg_gsq_rco_quant_test COMMAND archi_mg_gsq_rco_quant_test)
      set_tests_properties(archi_mg_gsq_rco_quant_test PROPERTIES TIMEOUT 240)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/archi_mg_launcher_test.cpp")
      add_executable(archi_mg_launcher_test tests/archi_mg_launcher_test.cpp)
      target_include_directories(archi_mg_launcher_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include_mg
        ${CMAKE_CURRENT_SOURCE_DIR}/own
      )
      target_link_libraries(archi_mg_launcher_test PRIVATE archi_warnings Threads::Threads)
      if(WIN32)
        target_link_libraries(archi_mg_launcher_test PRIVATE dxgi)
      endif()
      add_test(NAME archi_mg_launcher_test COMMAND archi_mg_launcher_test)
      set_tests_properties(archi_mg_launcher_test PROPERTIES TIMEOUT 60)
    endif()
  endif()

  if(ARCHI_BUILD_TESTS AND TARGET architec-mg)
    add_test(NAME architec_mg_selftest COMMAND architec-mg --selftest)
    set_tests_properties(architec_mg_selftest PROPERTIES TIMEOUT 120)
  endif()
endif()
