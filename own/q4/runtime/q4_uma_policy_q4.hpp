// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/runtime/q4_uma_policy_q4.hpp - Wave 6 Stage S1: Core Ultra 200V / iGPU UMA auto-detection policy,
// OS real-time available physical RAM budget control, window minimization, CPU worker cap, and kill-switch.
// Pure MIT, header-only, zero SYCL or engine dependency.
//
// Invariant for discrete GPUs (B70 / B65 / B580 / B570 / Pro B50 / Pro B60):
//   When `device_is_integrated == false` and `ARCHI_UMA_FORCE` is not set, `uma_active()` is ALWAYS false,
//   leaving every discrete-GPU code path, VRAM accounting, and 0-ULP output 100% untouched.
//
// Kill-switch:
//   ARCHI_UMA_DISABLE=1 (any non-empty value other than "0") disables all UMA overrides on integrated GPUs.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../../runtime/env_b70.hpp"
#include "q4_vram_budget.hpp"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef NOGDI
#    define NOGDI
#  endif
#  pragma push_macro("near")
#  pragma push_macro("far")
#  pragma push_macro("ERROR")
#  include <windows.h>
#  ifdef near
#    undef near
#  endif
#  ifdef far
#    undef far
#  endif
#  ifdef ERROR
#    undef ERROR
#  endif
#  pragma pop_macro("ERROR")
#  pragma pop_macro("far")
#  pragma pop_macro("near")
#endif

namespace archi_own::q4_uma {

inline constexpr const char* kUmaDisableEnv = "ARCHI_UMA_DISABLE";
inline constexpr const char* kUmaForceEnv = "ARCHI_UMA_FORCE";
inline constexpr const char* kUmaReserveMibEnv = "ARCHI_UMA_RESERVE_MIB";
inline constexpr const char* kUmaMaxSpecEnv = "ARCHI_UMA_MAX_SPEC";
inline constexpr const char* kUmaGraphReserveMibEnv = "ARCHI_UMA_GRAPH_RESERVE_MIB";
inline constexpr const char* kUmaZeroCopySlabEnv = "ARCHI_UMA_ZEROCOPY_SLAB";
inline constexpr const char* kUmaDirectColdEnv = "ARCHI_UMA_DIRECT_COLD";
inline constexpr const char* kUmaWddmCapMibEnv = "ARCHI_UMA_WDDM_CAP_MIB";
inline constexpr const char* kUmaL1HotswapEnv = "ARCHI_UMA_L1_HOTSWAP";
inline constexpr const char* kUmaHotswapCapEnv = "ARCHI_UMA_HOTSWAP_CAP";
inline constexpr const char* kUmaHotswapEveryEnv = "ARCHI_UMA_HOTSWAP_EVERY";
inline constexpr const char* kUmaHotswapMinGainEnv = "ARCHI_UMA_HOTSWAP_MIN_GAIN";

/// Default OS physical RAM safety reserve kept free on UMA devices (3.0 GiB = 3072 MiB).
inline constexpr int64_t kDefaultUmaSafetyReserveMiB = 3072;
/// Phase Q-UMA1 (4-Layer Safety): OS physical RAM safety reserve when 24 GiB+ shared GPU cap allows 100% all-resident
/// L1 (`exec_res_`). Strict 2048 + 1024 = 3072 MiB margin required before unlocking 24 GB DXGI cap (tight tier removed).
inline constexpr int64_t kAllResidentUmaSafetyReserveMiB = 2048;
/// Phase Q-UMA1 (4-Layer Safety): SYCL Graph reserve for zero-doorbell all-resident single graphs `exec_res_[1..4]`.
inline constexpr int64_t kAllResidentUmaGraphReserveMiB = 1024;
/// Phase Q-UMA1 (4-Layer Safety): Partial-resident segmented graph reserve at W=4 (40-layer segmented graphs take ~2.5-3.0 GiB).
inline constexpr int64_t kPartialUmaGraphReserveW4MiB = 3072;
/// Phase Q-UMA1 (4-Layer Safety): Hard physical RAM safety floors on UMA.
inline constexpr uint64_t kUmaStartupHardFloorBytes = 3072ull << 20;   ///< 3.0 GiB: abort startup immediately
inline constexpr uint64_t kUmaGraphCaptureFloorBytes = 2048ull << 20;  ///< 2.0 GiB: refuse new graph capture (T > 1)
inline constexpr uint64_t kUmaL2DropFloorBytes = 1536ull << 20;        ///< 1.5 GiB: release L2 cache during decode
inline constexpr uint64_t kUmaRuntimeAbortFloorBytes = 768ull << 20;   ///< 768 MiB: abort active generation safely
/// Phase Q-UMA1: minimum DXGI SharedSystemMemory (22.5 GiB = 23040 MiB) to treat an iGPU as 24 GB extended UMA.
inline constexpr uint64_t kUmaAllResidentSharedMinBytes = 23040ull << 20;
/// Phase Q-UMA1: WDDM internal overhead margin subtracted from DXGI SharedSystemMemory (1.0 GiB = 1024 MiB).
inline constexpr uint64_t kUmaDxgiWddmMarginBytes = 1024ull << 20;
/// Extra physical RAM reserve when `--vision` is enabled on UMA (`architec-vision.exe` + `mmproj-Q8_0` sidecar ~950 MiB).
inline constexpr int64_t kDefaultUmaVisionSidecarReserveMiB = 1024;
/// Extra L2 auto-sizing floor when `--vision` is enabled on UMA (covers lazy `architec-vision.exe` + post-init graph capture).
inline constexpr uint64_t kDefaultUmaL2BaseFloorMiB = 3584;
inline constexpr uint64_t kDefaultUmaL2VisionExtraFloorMiB = 1408;
/// Default max verify window width on UMA when MTP is active (avoids 7-window 5.57 GiB SYCL Graph bloat).
inline constexpr int kDefaultUmaMaxSpec = 4;
/// Default CPU pool worker threads on UMA (3 workers + 1 host = 4T P-core cap; prevents 8T GPU starvation).
inline constexpr int kDefaultUmaPoolWorkers = 3;
/// Default GPU-only fetch fraction on UMA (Stage S0 measured pcie=1.00 fastest on 258V).
inline constexpr double kDefaultUmaPcieFrac = 1.00;
/// Estimated SYCL Graph + runtime working overhead per active window count (MiB).
inline constexpr int64_t kDefaultUmaGraphReserveMiB = 1024;
/// Minimum SYCL Graph reserve floor (MiB) even for 1-2 windows.
inline constexpr int64_t kMinUmaGraphReserveMiB = 512;

namespace detail {
inline bool env_truthy(const char* v) {
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline int64_t parse_nonneg_i64(const char* s, int64_t fallback) {
    const int64_t v = archi_own::q4_vram::detail::parse_nonneg(s);
    return v >= 0 ? v : fallback;
}
}  // namespace detail

/// True when ARCHI_UMA_DISABLE is set to anything non-empty other than "0".
inline bool uma_kill_switched(const char* disable_env = archi::env::get(kUmaDisableEnv)) {
    return detail::env_truthy(disable_env);
}

/// True when ARCHI_UMA_FORCE is set to anything non-empty other than "0" (diagnostic/test override).
inline bool uma_forced(const char* force_env = archi::env::get(kUmaForceEnv)) {
    return detail::env_truthy(force_env);
}

/// True when the UMA policy should activate for this device.
inline bool uma_active(bool device_is_integrated,
                       const char* disable_env = archi::env::get(kUmaDisableEnv),
                       const char* force_env = archi::env::get(kUmaForceEnv)) {
    if (uma_kill_switched(disable_env)) return false;
    return device_is_integrated || uma_forced(force_env);
}

/// True when the UMA zero-copy `usm_host` expert slab is enabled (default ON on active UMA; ARCHI_UMA_ZEROCOPY_SLAB=0 disables).
inline bool uma_zerocopy_slab_enabled(bool device_is_integrated,
                                      const char* slab_env = archi::env::get(kUmaZeroCopySlabEnv),
                                      const char* disable_env = archi::env::get(kUmaDisableEnv),
                                      const char* force_env = archi::env::get(kUmaForceEnv)) {
    if (!uma_active(device_is_integrated, disable_env, force_env)) return false;
    if (slab_env != nullptr && slab_env[0] != '\0') return std::strcmp(slab_env, "0") != 0;
    return true;
}

/// True when unbuffered DirectColdReader is enabled for cold misses on partial UMA residency (default ON; ARCHI_UMA_DIRECT_COLD=0 disables).
inline bool uma_direct_cold_enabled(bool device_is_integrated,
                                    const char* cold_env = archi::env::get(kUmaDirectColdEnv),
                                    const char* disable_env = archi::env::get(kUmaDisableEnv),
                                    const char* force_env = archi::env::get(kUmaForceEnv)) {
    if (!uma_active(device_is_integrated, disable_env, force_env)) return false;
    if (cold_env != nullptr && cold_env[0] != '\0') return std::strcmp(cold_env, "0") != 0;
    return true;
}

struct OsMemorySnapshot {
    uint64_t total_phys_bytes = 0;
    uint64_t avail_phys_bytes = 0;
    uint64_t total_pagefile_bytes = 0;
    uint64_t avail_pagefile_bytes = 0;
    bool valid = false;
};

/// Query real-time OS physical RAM availability via GlobalMemoryStatusEx (Windows).
inline OsMemorySnapshot query_os_memory() {
    OsMemorySnapshot s;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
        s.total_phys_bytes = (uint64_t) ms.ullTotalPhys;
        s.avail_phys_bytes = (uint64_t) ms.ullAvailPhys;
        s.total_pagefile_bytes = (uint64_t) ms.ullTotalPageFile;
        s.avail_pagefile_bytes = (uint64_t) ms.ullAvailPageFile;
        s.valid = (s.total_phys_bytes > 0);
    }
#endif
    return s;
}

/// Phase Q-UMA1: Dynamic DXGI shared GPU memory cap snapshot (zero static dxgi.dll PE import).
struct UmaDxgiSharedCap {
    uint64_t shared_system_bytes = 0;  ///< DXGI_ADAPTER_DESC1::SharedSystemMemory (e.g. 23.96 GiB on 24 GB cap)
    uint64_t qvmi_budget_bytes = 0;    ///< max(NON_LOCAL.Budget, LOCAL.Budget) from IDXGIAdapter3::QueryVideoMemoryInfo
    uint64_t dedicated_vram_bytes = 0; ///< DXGI_ADAPTER_DESC1::DedicatedVideoMemory
    uint32_t vendor_id = 0;
    bool valid = false;
};

#ifdef _WIN32
namespace detail_dxgi_uma {

struct MinimalAdapterDesc1 {
    wchar_t Description[128];
    UINT VendorId;
    UINT DeviceId;
    UINT SubSysId;
    UINT Revision;
    SIZE_T DedicatedVideoMemory;
    SIZE_T DedicatedSystemMemory;
    SIZE_T SharedSystemMemory;
    LUID AdapterLuid;
    UINT Flags;
};

struct MinimalQueryVideoMemoryInfo {
    UINT64 Budget;
    UINT64 CurrentUsage;
    UINT64 AvailableForReservation;
    UINT64 CurrentReservation;
};

struct MinimalAdapter1Vtbl {
    HRESULT(STDMETHODCALLTYPE* QueryInterface)(void*, REFIID, void**);
    ULONG(STDMETHODCALLTYPE* AddRef)(void*);
    ULONG(STDMETHODCALLTYPE* Release)(void*);
    HRESULT(STDMETHODCALLTYPE* SetPrivateData)(void*, REFGUID, UINT, const void*);
    HRESULT(STDMETHODCALLTYPE* SetPrivateDataInterface)(void*, REFGUID, const void*);
    HRESULT(STDMETHODCALLTYPE* GetPrivateData)(void*, REFGUID, UINT*, void*);
    HRESULT(STDMETHODCALLTYPE* GetParent)(void*, REFIID, void**);
    HRESULT(STDMETHODCALLTYPE* EnumOutputs)(void*, UINT, void**);
    HRESULT(STDMETHODCALLTYPE* GetDesc)(void*, void*);
    HRESULT(STDMETHODCALLTYPE* CheckInterfaceSupport)(void*, REFGUID, LARGE_INTEGER*);
    HRESULT(STDMETHODCALLTYPE* GetDesc1)(void*, MinimalAdapterDesc1*);
};

struct MinimalAdapter1 {
    MinimalAdapter1Vtbl* lpVtbl;
};

struct MinimalAdapter3Vtbl {
    HRESULT(STDMETHODCALLTYPE* QueryInterface)(void*, REFIID, void**);
    ULONG(STDMETHODCALLTYPE* AddRef)(void*);
    ULONG(STDMETHODCALLTYPE* Release)(void*);
    HRESULT(STDMETHODCALLTYPE* SetPrivateData)(void*, REFGUID, UINT, const void*);
    HRESULT(STDMETHODCALLTYPE* SetPrivateDataInterface)(void*, REFGUID, const void*);
    HRESULT(STDMETHODCALLTYPE* GetPrivateData)(void*, REFGUID, UINT*, void*);
    HRESULT(STDMETHODCALLTYPE* GetParent)(void*, REFIID, void**);
    HRESULT(STDMETHODCALLTYPE* EnumOutputs)(void*, UINT, void**);
    HRESULT(STDMETHODCALLTYPE* GetDesc)(void*, void*);
    HRESULT(STDMETHODCALLTYPE* CheckInterfaceSupport)(void*, REFGUID, LARGE_INTEGER*);
    HRESULT(STDMETHODCALLTYPE* GetDesc1)(void*, MinimalAdapterDesc1*);
    HRESULT(STDMETHODCALLTYPE* GetDesc2)(void*, void*);
    HRESULT(STDMETHODCALLTYPE* RegisterHardwareContentProtectionTeardownStatusEvent)(void*, HANDLE, DWORD*);
    void(STDMETHODCALLTYPE* UnregisterHardwareContentProtectionTeardownStatus)(void*, DWORD);
    HRESULT(STDMETHODCALLTYPE* QueryVideoMemoryInfo)(void*, UINT, UINT, MinimalQueryVideoMemoryInfo*);
};

struct MinimalAdapter3 {
    MinimalAdapter3Vtbl* lpVtbl;
};

struct MinimalFactory1Vtbl {
    HRESULT(STDMETHODCALLTYPE* QueryInterface)(void*, REFIID, void**);
    ULONG(STDMETHODCALLTYPE* AddRef)(void*);
    ULONG(STDMETHODCALLTYPE* Release)(void*);
    HRESULT(STDMETHODCALLTYPE* SetPrivateData)(void*, REFGUID, UINT, const void*);
    HRESULT(STDMETHODCALLTYPE* SetPrivateDataInterface)(void*, REFGUID, const void*);
    HRESULT(STDMETHODCALLTYPE* GetPrivateData)(void*, REFGUID, UINT*, void*);
    HRESULT(STDMETHODCALLTYPE* GetParent)(void*, REFIID, void**);
    HRESULT(STDMETHODCALLTYPE* EnumAdapters)(void*, UINT, void**);
    HRESULT(STDMETHODCALLTYPE* MakeWindowAssociation)(void*, HWND, UINT);
    HRESULT(STDMETHODCALLTYPE* GetWindowAssociation)(void*, HWND*);
    HRESULT(STDMETHODCALLTYPE* CreateSwapChain)(void*, void*, void*, void**);
    HRESULT(STDMETHODCALLTYPE* CreateSoftwareAdapter)(void*, HMODULE, void**);
    HRESULT(STDMETHODCALLTYPE* EnumAdapters1)(void*, UINT, MinimalAdapter1**);
};

struct MinimalFactory1 {
    MinimalFactory1Vtbl* lpVtbl;
};

inline const GUID kIidDxgiFactory1 = {0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
inline const GUID kIidDxgiAdapter3 = {0x645967a4, 0x1392, 0x4310, {0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd}};

}  // namespace detail_dxgi_uma
#endif

/// Dynamically probe the integrated GPU's DXGI SharedSystemMemory and QueryVideoMemoryInfo budget.
/// Uses LoadLibraryW(L"dxgi.dll") + GetProcAddress("CreateDXGIFactory1") so zero static dxgi.dll PE import is added.
/// Note: On Windows WDDM UMA iGPUs (e.g. Arc 140V), QueryVideoMemoryInfo reports the unified GPU budget under
/// DXGI_MEMORY_SEGMENT_GROUP_LOCAL (0) while NON_LOCAL (1) is 0; we query both and take the larger non-zero budget.
inline UmaDxgiSharedCap query_uma_dxgi_shared_cap() {
    UmaDxgiSharedCap out{};
#ifdef _WIN32
    using PfnCreateDXGIFactory1 = HRESULT(WINAPI*)(REFIID, void**);
    HMODULE h_dxgi = ::LoadLibraryW(L"dxgi.dll");
    if (h_dxgi == nullptr) return out;
    auto fn = reinterpret_cast<PfnCreateDXGIFactory1>(reinterpret_cast<void*>(::GetProcAddress(h_dxgi, "CreateDXGIFactory1")));
    if (fn != nullptr) {
        detail_dxgi_uma::MinimalFactory1* fac = nullptr;
        if (SUCCEEDED(fn(detail_dxgi_uma::kIidDxgiFactory1, reinterpret_cast<void**>(&fac))) && fac != nullptr) {
            UmaDxgiSharedCap best_intel_igpu{};
            UmaDxgiSharedCap best_any_hw{};
            for (UINT idx = 0; idx < 16; ++idx) {
                detail_dxgi_uma::MinimalAdapter1* ad = nullptr;
                if (FAILED(fac->lpVtbl->EnumAdapters1(fac, idx, &ad)) || ad == nullptr) break;
                detail_dxgi_uma::MinimalAdapterDesc1 desc{};
                if (SUCCEEDED(ad->lpVtbl->GetDesc1(ad, &desc))) {
                    const bool is_sw = (desc.Flags & 2u) != 0u;  // DXGI_ADAPTER_FLAG_SOFTWARE
                    if (!is_sw && desc.SharedSystemMemory > 0) {
                        UmaDxgiSharedCap cur{};
                        cur.shared_system_bytes = static_cast<uint64_t>(desc.SharedSystemMemory);
                        cur.dedicated_vram_bytes = static_cast<uint64_t>(desc.DedicatedVideoMemory);
                        cur.vendor_id = static_cast<uint32_t>(desc.VendorId);
                        cur.valid = true;
                        detail_dxgi_uma::MinimalAdapter3* ad3 = nullptr;
                        if (SUCCEEDED(ad->lpVtbl->QueryInterface(ad, detail_dxgi_uma::kIidDxgiAdapter3,
                                                                 reinterpret_cast<void**>(&ad3))) &&
                            ad3 != nullptr) {
                            detail_dxgi_uma::MinimalQueryVideoMemoryInfo nl{};
                            detail_dxgi_uma::MinimalQueryVideoMemoryInfo loc{};
                            uint64_t best_b = 0;
                            if (SUCCEEDED(ad3->lpVtbl->QueryVideoMemoryInfo(ad3, 0, 1 /*NON_LOCAL*/, &nl))) {
                                best_b = std::max(best_b, static_cast<uint64_t>(nl.Budget));
                            }
                            if (SUCCEEDED(ad3->lpVtbl->QueryVideoMemoryInfo(ad3, 0, 0 /*LOCAL*/, &loc))) {
                                best_b = std::max(best_b, static_cast<uint64_t>(loc.Budget));
                            }
                            cur.qvmi_budget_bytes = best_b;
                            ad3->lpVtbl->Release(ad3);
                        }
                        if (!best_any_hw.valid) best_any_hw = cur;
                        const bool is_intel_igpu =
                            (cur.vendor_id == 0x8086u && cur.dedicated_vram_bytes < (2ull << 30));
                        if (is_intel_igpu &&
                            (!best_intel_igpu.valid || cur.shared_system_bytes > best_intel_igpu.shared_system_bytes)) {
                            best_intel_igpu = cur;
                        }
                    }
                }
                ad->lpVtbl->Release(ad);
            }
            fac->lpVtbl->Release(fac);
            out = best_intel_igpu.valid ? best_intel_igpu : best_any_hw;
        }
    }
    ::FreeLibrary(h_dxgi);
#endif
    return out;
}

inline std::atomic<uint64_t>& cached_dxgi_shared_slot() {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline std::atomic<uint64_t>& cached_dxgi_budget_slot() {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline void set_cached_dxgi_shared_cap(const UmaDxgiSharedCap& c) {
    cached_dxgi_shared_slot().store(c.valid ? c.shared_system_bytes : 0ull, std::memory_order_relaxed);
    cached_dxgi_budget_slot().store(c.valid ? c.qvmi_budget_bytes : 0ull, std::memory_order_relaxed);
}
inline UmaDxgiSharedCap get_cached_dxgi_shared_cap() {
    UmaDxgiSharedCap c{};
    c.shared_system_bytes = cached_dxgi_shared_slot().load(std::memory_order_relaxed);
    c.qvmi_budget_bytes = cached_dxgi_budget_slot().load(std::memory_order_relaxed);
    c.valid = c.shared_system_bytes > 0;
    return c;
}

/// Resolve total WDDM GPU USM ceiling in MiB (0 = unlimited).
/// Priority:
///   1. Explicit `ARCHI_UMA_WDDM_CAP_MIB` environment variable (always wins; 0 disables cap).
///   2. Dynamic DXGI SharedSystemMemory minus 1024 MiB WDDM margin (bounded by QVMI budget when available),
///      preserving the legacy `total_phys / 2 + 1024 MiB` floor on default 50%-cap 32 GiB hosts so 18 GiB / default
///      hosts never regress expert slots while 24 GiB+ extended UMA unlocks ~22.96 GiB (23,509 MiB).
///   3. Legacy fallback `total_phys / 2 + 1024 MiB` when DXGI probe is unavailable.
inline int64_t resolve_uma_wddm_total_mib(uint64_t total_phys_bytes, const char* wddm_cap_env,
                                          uint64_t dxgi_shared_bytes = 0, uint64_t dxgi_budget_bytes = 0,
                                          bool* dxgi_used_out = nullptr) {
    if (dxgi_used_out != nullptr) *dxgi_used_out = false;
    if (wddm_cap_env != nullptr && wddm_cap_env[0] != '\0') {
        return archi_own::q4_vram::detail::parse_nonneg(wddm_cap_env);
    }
    const int64_t fallback_mib =
        total_phys_bytes > 0 ? ((int64_t) ((total_phys_bytes >> 20) / 2) + 1024) : -1;
    if (dxgi_shared_bytes > 0) {
        const uint64_t shared_eff_b = dxgi_shared_bytes > kUmaDxgiWddmMarginBytes
                                          ? (dxgi_shared_bytes - kUmaDxgiWddmMarginBytes)
                                          : 0ull;
        const uint64_t dxgi_eff_b =
            (dxgi_budget_bytes > 0) ? std::min(shared_eff_b, dxgi_budget_bytes) : shared_eff_b;
        const int64_t dxgi_mib = (int64_t) (dxgi_eff_b >> 20);
        // On extended shared-cap configurations (e.g. 24 GB Intel Graphics Center override -> 23.96 GiB) or whenever
        // DXGI reports a higher safe cap than the 50% heuristic, use the DXGI-derived ceiling directly.
        if (dxgi_mib > 0 && (dxgi_shared_bytes >= kUmaAllResidentSharedMinBytes || fallback_mib <= 0 || dxgi_mib > fallback_mib)) {
            if (dxgi_used_out != nullptr) *dxgi_used_out = true;
            return dxgi_mib;
        }
    }
    return fallback_mib;
}

/// Resolve OS safety reserve in MiB (default 3072 MiB = 3.0 GiB; ARCHI_UMA_RESERVE_MIB overrides, clamped to [512, 16384]).
inline int64_t resolve_uma_reserve_mib(const char* env_val = archi::env::get(kUmaReserveMibEnv)) {
    const int64_t v = detail::parse_nonneg_i64(env_val, kDefaultUmaSafetyReserveMiB);
    return std::clamp<int64_t>(v, 512, 16384);
}

/// Resolve max verify window spec on UMA (default 4; ARCHI_UMA_MAX_SPEC overrides, clamped to [1, 8]).
inline int resolve_uma_max_spec(const char* env_val = archi::env::get(kUmaMaxSpecEnv)) {
    const int64_t v = detail::parse_nonneg_i64(env_val, kDefaultUmaMaxSpec);
    return (int) std::clamp<int64_t>(v, 1, 8);
}

/// Estimate SYCL Graph capture reserve in MiB for the effective spec width on UMA partial residency (segmented graphs).
/// Phase Q-UMA1 (4-Layer Safety): 40-layer segmented graphs consume ~2.5-3.0 GiB across W=1..4 on WDDM UMA, so
/// reserve 3072 MiB at W=4 (1536 at W<=2, 2304 at W=3, 768*W for W>4) to prevent virtual-memory exhaustion.
inline int64_t estimate_uma_graph_reserve_mib(int effective_spec,
                                              const char* env_val = archi::env::get(kUmaGraphReserveMibEnv)) {
    const int64_t override_v = archi_own::q4_vram::detail::parse_nonneg(env_val);
    if (override_v >= 0) return std::clamp<int64_t>(override_v, 0, 8192);
    const int win = std::clamp(effective_spec > 0 ? effective_spec : 2, 1, 8);
    if (win <= 2) return 1536;
    if (win == 3) return 2304;
    if (win == 4) return kPartialUmaGraphReserveW4MiB;
    return (int64_t) win * 768;
}

/// Phase Q-UMA1 (4-Layer Safety): Layer 3 runtime physical RAM guards.
enum class UmaRamPressure { Ok, DropL2, AbortRequest };

inline bool uma_startup_ram_ok(uint64_t avail_phys_bytes, bool avail_valid) {
    return !avail_valid || avail_phys_bytes >= kUmaStartupHardFloorBytes;
}

inline bool uma_graph_capture_ram_ok(uint64_t avail_phys_bytes, bool avail_valid) {
    return !avail_valid || avail_phys_bytes >= kUmaGraphCaptureFloorBytes;
}

inline bool uma_graph_capture_ram_ok_live() {
    const auto osm = query_os_memory();
    return uma_graph_capture_ram_ok(osm.avail_phys_bytes, osm.valid);
}

inline UmaRamPressure evaluate_uma_ram_pressure(uint64_t avail_phys_bytes, bool avail_valid) {
    if (!avail_valid) return UmaRamPressure::Ok;
    if (avail_phys_bytes < kUmaRuntimeAbortFloorBytes) return UmaRamPressure::AbortRequest;
    if (avail_phys_bytes < kUmaL2DropFloorBytes) return UmaRamPressure::DropL2;
    return UmaRamPressure::Ok;
}

inline UmaRamPressure evaluate_uma_ram_pressure_live() {
    const auto osm = query_os_memory();
    return evaluate_uma_ram_pressure(osm.avail_phys_bytes, osm.valid);
}

struct UmaPresetInput {
    bool device_is_integrated = false;
    int pool_workers = 0;
    bool pool_workers_given = false;
    double pcie_frac = -1.0;
    bool pcie_given = false;
    int spec = 0;
    int spec_raw = 0;          ///< `--spec` value before suffix_draft/lookup_chain expansion
    bool spec_given = false;
    int suffix_draft = 3;
    bool suffix_draft_given = false;
    int lookup_chain = 0;
    bool lookup_chain_given = false;
    int mtp_max_t = 0;
    bool mtp_enabled = false;
    bool vram_reserve_given = false;
    int vram_reserve_mib = 700;
};

struct UmaPresetDecision {
    bool active = false;
    int pool_workers = 0;
    bool pool_workers_adjusted = false;
    double pcie_frac = -1.0;
    bool pcie_frac_adjusted = false;
    int spec = 0;
    int suffix_draft = 3;
    int lookup_chain = 0;
    int mtp_max_t = 0;
    bool windows_minimized = false;
    int vram_reserve_mib = 700;
    bool vram_reserve_adjusted = false;
    bool use_direct_io_loader = false;
    bool suppress_os_cache_prewarm = false;
    bool prefer_segmented_on_doorbell = false;
    bool prefer_solo_res_graph = false;
    int64_t os_safety_reserve_mib = kDefaultUmaSafetyReserveMiB;
    int64_t graph_reserve_mib = kDefaultUmaGraphReserveMiB;
};

/// Compute all UMA runtime defaults cleanly from CLI flags and environment overrides.
/// Explicit CLI arguments always take precedence over UMA defaults.
inline UmaPresetDecision resolve_uma_preset(const UmaPresetInput& in,
                                            const char* disable_env = archi::env::get(kUmaDisableEnv),
                                            const char* force_env = archi::env::get(kUmaForceEnv),
                                            const char* reserve_env = archi::env::get(kUmaReserveMibEnv),
                                            const char* max_spec_env = archi::env::get(kUmaMaxSpecEnv),
                                            const char* graph_res_env = archi::env::get(kUmaGraphReserveMibEnv)) {
    UmaPresetDecision d;
    d.pool_workers = in.pool_workers;
    d.pcie_frac = in.pcie_frac;
    d.spec = in.spec;
    d.suffix_draft = in.suffix_draft;
    d.lookup_chain = in.lookup_chain;
    d.mtp_max_t = in.mtp_max_t;
    d.vram_reserve_mib = in.vram_reserve_mib;

    if (!uma_active(in.device_is_integrated, disable_env, force_env)) {
        d.active = false;
        return d;
    }

    d.active = true;
    d.use_direct_io_loader = true;
    d.suppress_os_cache_prewarm = true;
    d.prefer_segmented_on_doorbell = true;
    d.prefer_solo_res_graph = true;
    d.os_safety_reserve_mib = resolve_uma_reserve_mib(reserve_env);

    // 1. CPU pool worker cap (3 workers + 1 host = 4T P-core limit; avoids 8T GPU bandwidth starvation to 13.1%).
    if (!in.pool_workers_given && in.pool_workers == 0) {
        d.pool_workers = kDefaultUmaPoolWorkers;
        d.pool_workers_adjusted = true;
    }

    // 2. GPU-only fetch default on UMA (--pcie-frac 1.00; skips PCIe H2D probe).
    if (!in.pcie_given && in.pcie_frac < 0.0) {
        d.pcie_frac = kDefaultUmaPcieFrac;
        d.pcie_frac_adjusted = true;
    }

    // 3. SYCL Graph window minimization: disable implicit suffix_draft / lookup_chain expansion unless explicit.
    const int max_spec = resolve_uma_max_spec(max_spec_env);
    if (!in.suffix_draft_given && in.suffix_draft > 0) {
        d.suffix_draft = 0;
        d.windows_minimized = true;
    }
    if (!in.lookup_chain_given && in.lookup_chain > 0) {
        d.lookup_chain = 0;
        d.windows_minimized = true;
    }
    if (d.windows_minimized && in.spec >= 2) {
        // Recover pre-expansion spec (or clamp to max_spec when not explicitly forced above it)
        const int base_spec = (in.spec_raw > 0) ? in.spec_raw : in.spec;
        if (d.suffix_draft == 0 && d.lookup_chain == 0) {
            d.mtp_max_t = 0;
            d.spec = in.spec_given ? std::min(base_spec, in.spec) : std::min(base_spec, max_spec);
            if (!in.spec_given && d.spec > max_spec) d.spec = max_spec;
        }
    } else if (!in.spec_given && d.spec > max_spec) {
        d.spec = max_spec;
        d.windows_minimized = true;
    }
    // Even if --spec was given > max_spec with implicit suffix_draft=3, undo the implicit +2 expansion.
    if (d.suffix_draft == 0 && d.lookup_chain == 0 && in.spec_raw > 0 && d.spec > in.spec_raw) {
        d.spec = in.spec_raw;
        d.mtp_max_t = 0;
        d.windows_minimized = true;
    }

    d.graph_reserve_mib = estimate_uma_graph_reserve_mib(d.spec, graph_res_env);

    // 4. Lower default VRAM reserve slightly when explicit reserve is absent, because OS safety reserve is enforced
    //    separately via real-time avail_phys (avoid double-counting reserve + headroom).
    if (!in.vram_reserve_given && in.vram_reserve_mib > 512) {
        d.vram_reserve_mib = 512;
        d.vram_reserve_adjusted = true;
    }

    return d;
}

struct UmaBudgetResult {
    bool uma_clamped = false;            ///< OS real-time avail_phys or WDDM residency cap clamped the cache budget
    bool dxgi_cap_used = false;          ///< true when dynamic DXGI shared GPU cap determined wddm_total_mib
    int64_t wddm_total_mib = 0;          ///< resolved total GPU USM ceiling in MiB (0 = unlimited)
    uint64_t sycl_free_bytes = 0;
    uint64_t avail_phys_bytes = 0;
    uint64_t os_reserve_bytes = 0;
    uint64_t graph_reserve_bytes = 0;
    uint64_t wddm_cache_cap_bytes = 0;   ///< WDDM GPU residency ceiling for the expert cache (0 = unlimited)
    uint64_t phys_cache_cap_bytes = 0;   ///< max bytes the expert cache allocation itself may take from physical RAM
    uint64_t effective_free_bytes = 0;   ///< value passed into expert cache sizing (includes vram_reserve_bytes)
};

/// Compute real-time physical-RAM-bounded effective_free_bytes for the expert cache on UMA.
/// Ensures that after allocating `cache_bytes + graph_reserve_bytes`, the OS retains at least `os_reserve_mib`
/// (default 3.0 GiB, or 1.75 GiB when all-resident `exec_res_` mode fits safely) of real physical RAM, AND on
/// Windows WDDM stays within the GPU residency ceiling (dynamic DXGI SharedSystemMemory when available, falling back
/// to `total_phys / 2 + 1024 MiB`) so `verify: the device arena` never fails with UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY.
///
/// Override WDDM cap via `ARCHI_UMA_WDDM_CAP_MIB` (`0` disables the WDDM cap; positive sets total GPU USM cap in MiB).
inline UmaBudgetResult plan_uma_cache_budget(uint64_t start_free_b, uint64_t sycl_cur_free_b,
                                             uint64_t cur_avail_phys_b, bool avail_phys_valid,
                                             int64_t explicit_budget_mib, uint64_t vram_reserve_bytes,
                                             int64_t os_reserve_mib, int64_t graph_reserve_mib,
                                             bool use_usm_host_slab = false, uint64_t device_max_alloc_b = 0,
                                             uint64_t total_phys_bytes = 0,
                                             const char* wddm_cap_env = archi::env::get(kUmaWddmCapMibEnv),
                                             int64_t vision_reserve_mib = 0,
                                             uint64_t dxgi_shared_bytes = 0,
                                             uint64_t dxgi_budget_bytes = 0,
                                             bool allow_dxgi_extended_cap = true) {
    UmaBudgetResult r;
    r.sycl_free_bytes = sycl_cur_free_b;
    r.avail_phys_bytes = cur_avail_phys_b;
    r.os_reserve_bytes = (uint64_t) std::max<int64_t>(0, os_reserve_mib) << 20;
    r.graph_reserve_bytes = (uint64_t) std::max<int64_t>(0, graph_reserve_mib) << 20;
    const uint64_t vision_res_bytes = (uint64_t) std::max<int64_t>(0, vision_reserve_mib) << 20;

    // When allocating the expert cache in `usm_host` on UMA (Stage S1-2), bypass the legacy 50% WDDM `apply_uma_limit`
    // cap embedded in `sycl_cur_free_b` and bound instead by `device_max_alloc_b` (22.08 GiB on Arc 140V), real-time
    // OS physical RAM availability, and the WDDM total GPU residency ceiling.
    uint64_t base_free = sycl_cur_free_b;
    if (use_usm_host_slab && device_max_alloc_b > 0) {
        base_free = std::max(sycl_cur_free_b, device_max_alloc_b);
    }
    if (explicit_budget_mib > 0) {
        const auto vb = archi_own::q4_vram::apply_vram_budget(start_free_b, sycl_cur_free_b, explicit_budget_mib);
        base_free = use_usm_host_slab
                        ? std::min(base_free, ((uint64_t) explicit_budget_mib << 20) > vb.fixed_used_bytes
                                                  ? ((uint64_t) explicit_budget_mib << 20) - vb.fixed_used_bytes
                                                  : 0ull)
                        : vb.effective_free_bytes;
    }

    if (!avail_phys_valid) {
        r.effective_free_bytes = base_free;
        r.phys_cache_cap_bytes = base_free > vram_reserve_bytes ? base_free - vram_reserve_bytes : 0;
        r.uma_clamped = false;
        return r;
    }

    // Physical RAM available for the expert cache right now, leaving os_reserve + graph_reserve (+ vision sidecar) untouched.
    const uint64_t keep_phys = r.os_reserve_bytes + r.graph_reserve_bytes + vision_res_bytes;
    r.phys_cache_cap_bytes = cur_avail_phys_b > keep_phys ? cur_avail_phys_b - keep_phys : 0;
    if (use_usm_host_slab && device_max_alloc_b > 0) {
        r.phys_cache_cap_bytes = std::min(r.phys_cache_cap_bytes, device_max_alloc_b);
    }

    // Windows WDDM GPU residency ceiling:
    // Phase Q-UMA1 (4-Layer Safety): Unlock the extended 24 GiB DXGI ceiling ONLY when `allow_dxgi_extended_cap` is
    // true (100% all-resident exec_res_ qualified). On partial-resident fallback, cap strictly at legacy
    // `total_phys / 2 + 1024 MiB` so partial segmented graphs never overcommit WDDM virtual memory.
    if (use_usm_host_slab && explicit_budget_mib <= 0) {
        bool dxgi_used = false;
        const uint64_t eff_dxgi_shared = allow_dxgi_extended_cap ? dxgi_shared_bytes : 0ull;
        const uint64_t eff_dxgi_budget = allow_dxgi_extended_cap ? dxgi_budget_bytes : 0ull;
        const int64_t wddm_total_mib =
            resolve_uma_wddm_total_mib(total_phys_bytes, wddm_cap_env, eff_dxgi_shared, eff_dxgi_budget, &dxgi_used);
        r.dxgi_cap_used = dxgi_used;
        r.wddm_total_mib = wddm_total_mib > 0 ? wddm_total_mib : 0;
        if (wddm_total_mib > 0) {
            const uint64_t wddm_total_b = (uint64_t) wddm_total_mib << 20;
            const uint64_t fixed_gpu_b = start_free_b > sycl_cur_free_b ? (start_free_b - sycl_cur_free_b) : 0;
            constexpr uint64_t kPostCacheDevHeadroom = 512ull << 20;
            const uint64_t used_plus_headroom = fixed_gpu_b + kPostCacheDevHeadroom;
            r.wddm_cache_cap_bytes = wddm_total_b > used_plus_headroom ? (wddm_total_b - used_plus_headroom) : 0;
            r.phys_cache_cap_bytes = std::min(r.phys_cache_cap_bytes, r.wddm_cache_cap_bytes);
        }
    }

    // The caller subtracts `vram_reserve_bytes` from `effective_free_bytes` when sizing cache slots, so expose
    // `phys_cache_cap_bytes + vram_reserve_bytes` (capped by `base_free`) to avoid double-deducting the reserve.
    const uint64_t uma_effective = (r.phys_cache_cap_bytes > UINT64_MAX - vram_reserve_bytes)
                                       ? UINT64_MAX
                                       : (r.phys_cache_cap_bytes + vram_reserve_bytes);
    r.effective_free_bytes = std::min(base_free, uma_effective);
    r.uma_clamped = r.effective_free_bytes < base_free;
    return r;
}

/// Phase Q-UMA1: Pre-check whether a 24 GiB+ UMA host can fit 100% of all model experts in L1 safely with
/// zero-doorbell `exec_res_` reserves (1792 MiB OS + 768 MiB graph), without overriding explicit user env vars.
struct UmaAllResidentPlan {
    bool eligible = false;               ///< true -> auto-activate all-resident reserves & L2=0 / hotswap=off
    bool env_overridden = false;         ///< true -> user set ARCHI_UMA_RESERVE_MIB or ARCHI_UMA_GRAPH_RESERVE_MIB
    bool shared_cap_sufficient = false;  ///< true -> WDDM shared GPU ceiling fits fixed + all experts + headroom
    bool ram_sufficient = false;         ///< true -> real-time avail_phys fits all experts + safe all-resident reserves
    int64_t eff_os_reserve_mib = kDefaultUmaSafetyReserveMiB;
    int64_t eff_graph_reserve_mib = kDefaultUmaGraphReserveMiB;
    uint64_t missing_ram_mib = 0;        ///< additional free RAM (MiB) needed to reach 100% all-resident exec_res_
    uint64_t missing_wddm_mib = 0;       ///< additional shared GPU cap (MiB) needed when WDDM cap is the bottleneck
};

inline UmaAllResidentPlan plan_uma_all_resident_reserves(
    uint64_t total_experts_bytes, uint64_t extra_reserved_bytes,
    uint64_t start_free_b, uint64_t sycl_cur_free_b,
    uint64_t cur_avail_phys_b, bool avail_phys_valid,
    int64_t explicit_budget_mib, uint64_t device_max_alloc_b,
    uint64_t total_phys_bytes, int64_t base_os_reserve_mib, int64_t base_graph_reserve_mib,
    int64_t vision_reserve_mib = 0,
    uint64_t dxgi_shared_bytes = 0, uint64_t dxgi_budget_bytes = 0,
    const char* reserve_env = archi::env::get(kUmaReserveMibEnv),
    const char* graph_res_env = archi::env::get(kUmaGraphReserveMibEnv),
    const char* wddm_cap_env = archi::env::get(kUmaWddmCapMibEnv)) {
    UmaAllResidentPlan p;
    p.eff_os_reserve_mib = base_os_reserve_mib;
    p.eff_graph_reserve_mib = base_graph_reserve_mib;
    if (total_experts_bytes == 0 || explicit_budget_mib > 0 || !avail_phys_valid) return p;

    const bool has_res_env = (reserve_env != nullptr && reserve_env[0] != '\0');
    const bool has_gres_env = (graph_res_env != nullptr && graph_res_env[0] != '\0');
    p.env_overridden = has_res_env || has_gres_env;

    const int64_t target_os_mib = has_res_env ? base_os_reserve_mib : kAllResidentUmaSafetyReserveMiB;
    const int64_t target_graph_mib = has_gres_env ? base_graph_reserve_mib : kAllResidentUmaGraphReserveMiB;
    const uint64_t need_cache_b = total_experts_bytes + extra_reserved_bytes;
    // Strict 2048 + 1024 = 3072 MiB margin required right before expert cache allocation (no tight tier).
    const uint64_t need_phys_b =
        need_cache_b + (((uint64_t) std::max<int64_t>(0, target_os_mib + target_graph_mib + vision_reserve_mib)) << 20);

    bool dxgi_used = false;
    const int64_t wddm_total_mib =
        resolve_uma_wddm_total_mib(total_phys_bytes, wddm_cap_env, dxgi_shared_bytes, dxgi_budget_bytes, &dxgi_used);
    const uint64_t fixed_gpu_b = start_free_b > sycl_cur_free_b ? (start_free_b - sycl_cur_free_b) : 0;
    constexpr uint64_t kPostCacheDevHeadroom = 512ull << 20;
    uint64_t wddm_cap_b = (device_max_alloc_b > 0) ? device_max_alloc_b : UINT64_MAX;
    if (wddm_total_mib > 0) {
        const uint64_t wt_b = (uint64_t) wddm_total_mib << 20;
        const uint64_t used_h = fixed_gpu_b + kPostCacheDevHeadroom;
        const uint64_t c_b = wt_b > used_h ? (wt_b - used_h) : 0ull;
        wddm_cap_b = std::min(wddm_cap_b, c_b);
    }

    p.shared_cap_sufficient = (wddm_cap_b >= need_cache_b) &&
                              (wddm_total_mib == 0 || wddm_total_mib >= 22528 ||
                               dxgi_shared_bytes >= kUmaAllResidentSharedMinBytes);
    if (!p.shared_cap_sufficient && need_cache_b > wddm_cap_b) {
        p.missing_wddm_mib = (need_cache_b - wddm_cap_b + (1ull << 20) - 1) >> 20;
    }

    p.ram_sufficient = (cur_avail_phys_b >= need_phys_b);
    if (!p.ram_sufficient) {
        p.missing_ram_mib = (need_phys_b - cur_avail_phys_b + (1ull << 20) - 1) >> 20;
    }

    if (p.shared_cap_sufficient && p.ram_sufficient) {
        p.eligible = true;
        if (!p.env_overridden) {
            p.eff_os_reserve_mib = target_os_mib;
            p.eff_graph_reserve_mib = target_graph_mib;
        }
    }
    return p;
}

/// Decide whether `segmented_` should default to ON on an integrated GPU when ARCHI_VERIFY_SEGMENTED is unset.
/// Stage S0 + Probe B proved WDDM iGPU doorbell spin stalls ~16.7 ms/layer (~1.2 tok/s) when segmented=0.
/// Explicit `ARCHI_VERIFY_SEGMENTED=0` or `1` always overrides this default.
inline bool resolve_uma_segmented_default(bool device_is_integrated, const char* segmented_env,
                                          bool doorbell_visible,
                                          const char* disable_env = archi::env::get(kUmaDisableEnv),
                                          const char* force_env = archi::env::get(kUmaForceEnv)) {
    if (segmented_env != nullptr && segmented_env[0] != '\0') {
        return std::strcmp(segmented_env, "0") != 0;
    }
    if (uma_active(device_is_integrated, disable_env, force_env)) {
        return true;
    }
    return !doorbell_visible;
}

/// Decide whether solo decode should prefer the zero-doorbell all-resident graph (`exec_res_[T]`) even when PLE is on.
/// On dGPU B70, `ple_late` beats `exec_res_` by ~2.2% (AD-479). On UMA iGPU, `exec_res_` avoids 40x segmented host
/// syncs (~35-50 ms/window) while NVMe `--ple-io direct` takes only 0.07-0.36 ms, yielding a ~2x speedup.
inline bool prefer_solo_res_graph_with_ple(bool device_is_integrated, const char* solo_res_env,
                                           const char* disable_env = archi::env::get(kUmaDisableEnv),
                                           const char* force_env = archi::env::get(kUmaForceEnv)) {
    if (solo_res_env != nullptr && solo_res_env[0] != '\0') {
        return std::strtol(solo_res_env, nullptr, 10) != 0;
    }
    return uma_active(device_is_integrated, disable_env, force_env);
}

/// Compute bounded non-WDDM L2 LRU/Victim host RAM cache size in MiB on UMA partial residency.
/// Keeps >= 3.5 GiB untouched by default, and >= 4.875 GiB (+1408 MiB) when `--vision` is active so that
/// post-init 4-window SYCL Graph capture + lazy `architec-vision.exe` (~960 MiB) never push OS `avail_phys` below 3.0 GiB.
inline size_t plan_uma_l2_cache_mib(uint64_t avail_phys_bytes, bool avail_valid, bool vision_enabled = false,
                                    const char* l2_env = archi::env::get("ARCHI_UMA_L2_MIB")) {
    if (l2_env != nullptr && l2_env[0] != '\0') {
        const long long v = std::strtoll(l2_env, nullptr, 10);
        return v > 0 ? (size_t) std::min<long long>(v, 8192) : 0;
    }
    const uint64_t floor_mib = kDefaultUmaL2BaseFloorMiB + (vision_enabled ? kDefaultUmaL2VisionExtraFloorMiB : 0ull);
    const uint64_t floor_bytes = floor_mib << 20;
    if (!avail_valid || avail_phys_bytes <= floor_bytes) return 0;
    const uint64_t avail_above = (avail_phys_bytes - floor_bytes) >> 20;
    return (size_t) std::min<uint64_t>(avail_above, 2048ull);
}

/// Default max swaps per asynchronous L1 hot-swap round on UMA (24 blobs <= 39.9 MiB: ~1 ms from L2 / ~10 ms from NVMe,
/// finishing well inside a single 50-80 ms Verify window for 0.00 ms join stall and deterministic window boundaries).
inline constexpr int64_t kDefaultUmaHotswapCap = 24;
/// Default Verify-window interval between asynchronous L1 hot-swap ticks on UMA (4 windows = ~10 tokens, matching
/// `--adapt-every 4` statistical horizon so transient 2-token noise never evicts warm L1 experts or steals 17W PL1 power).
inline constexpr int kDefaultUmaHotswapEvery = 4;
/// Default minimum decayed routing count advantage required to hot-swap an expert on UMA (`2.5f` filters 1-2 token bursts).
inline constexpr float kDefaultUmaHotswapMinGain = 2.5f;

/// True when zero-stall asynchronous L1 `usm_host` hot-swap via `DirectColdReader` (L2 RAM + Direct I/O) is enabled
/// on UMA devices (default ON when UMA zero-copy slab is active; `ARCHI_UMA_L1_HOTSWAP=0` restores blocking adapt).
/// Strictly FALSE on discrete GPUs (B70 / B580 / B570) unless `ARCHI_UMA_FORCE=1`.
inline bool uma_l1_hotswap_enabled(bool device_is_integrated,
                                   const char* hotswap_env = archi::env::get(kUmaL1HotswapEnv),
                                   const char* slab_env = archi::env::get(kUmaZeroCopySlabEnv),
                                   const char* disable_env = archi::env::get(kUmaDisableEnv),
                                   const char* force_env = archi::env::get(kUmaForceEnv)) {
    if (!uma_zerocopy_slab_enabled(device_is_integrated, slab_env, disable_env, force_env)) return false;
    if (hotswap_env != nullptr && hotswap_env[0] != '\0') return std::strcmp(hotswap_env, "0") != 0;
    return true;
}

/// Phase Q-UMA1: Residency-aware hot-swap gate. When every expert is already resident in L1 (`all_resident == true`),
/// automatically turns hot-swap OFF unless explicitly forced via `ARCHI_UMA_L1_HOTSWAP=1`.
inline bool uma_l1_hotswap_enabled_for_residency(bool device_is_integrated, bool all_resident,
                                                 const char* hotswap_env = archi::env::get(kUmaL1HotswapEnv),
                                                 const char* slab_env = archi::env::get(kUmaZeroCopySlabEnv),
                                                 const char* disable_env = archi::env::get(kUmaDisableEnv),
                                                 const char* force_env = archi::env::get(kUmaForceEnv)) {
    if (!uma_l1_hotswap_enabled(device_is_integrated, hotswap_env, slab_env, disable_env, force_env)) return false;
    if (all_resident && (hotswap_env == nullptr || hotswap_env[0] == '\0')) return false;
    return true;
}

/// Resolve max swaps per asynchronous L1 hot-swap round on UMA (clamped to `[1, cli_swaps]`).
inline int64_t resolve_uma_hotswap_cap(int64_t cli_swaps,
                                       const char* env_val = archi::env::get(kUmaHotswapCapEnv)) {
    const int64_t hi = std::max<int64_t>(1, cli_swaps);
    const int64_t v = archi_own::q4_vram::detail::parse_nonneg(env_val);
    if (v >= 1) return std::min<int64_t>(v, hi);
    return std::min<int64_t>(kDefaultUmaHotswapCap, hi);
}

/// Resolve Verify-window cadence for asynchronous L1 hot-swap on UMA (`[1, 64]`, default 2 when `--adapt-every` omitted).
inline int resolve_uma_hotswap_every(int cli_every, bool cli_every_given,
                                     const char* env_val = archi::env::get(kUmaHotswapEveryEnv)) {
    const int64_t v = archi_own::q4_vram::detail::parse_nonneg(env_val);
    if (v >= 1) return (int) std::clamp<int64_t>(v, 1, 64);
    if (cli_every_given) return std::max(1, cli_every);
    return kDefaultUmaHotswapEvery;
}

/// Preserve the per-token EMA routing half-life when `eff_every` differs from `base_every` (`cli_decay` is calibrated
/// per `base_every` windows, e.g. `0.7` per 4 windows -> `0.7^(2/4) = 0.8367` per 2 windows), preventing L1 thrashing.
inline float resolve_uma_hotswap_decay(float cli_decay, int base_every, int eff_every) {
    if (!(cli_decay > 0.0f && cli_decay < 1.0f)) return cli_decay;
    const int b = std::max(1, base_every);
    const int e = std::max(1, eff_every);
    if (b == e) return cli_decay;
    return std::pow(cli_decay, (float) e / (float) b);
}

/// Resolve minimum decayed routing gain for UMA async L1 hot-swap (honors `ARCHI_UMA_HOTSWAP_MIN_GAIN` or higher CLI gain).
inline float resolve_uma_hotswap_min_gain(float cli_min_gain,
                                          const char* env_val = archi::env::get(kUmaHotswapMinGainEnv)) {
    if (env_val != nullptr && env_val[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(env_val, &end);
        if (end != env_val && v >= 0.1f && v <= 64.0f) return v;
    }
    return std::max(cli_min_gain, kDefaultUmaHotswapMinGain);
}

}  // namespace archi_own::q4_uma
