#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Headless PC hardware & environment diagnostics for ArcHitecture (pure stdlib).

Combines `architec-launcher.exe --check-env` (when available) with native Windows
Win32/IOCTL storage bus & physical disk number probing, RAM/pagefile commit limits,
and GPU VRAM/UMA classification, emitting a strict deterministic JSON schema
(`architec.pc_diagnosis.v1`) for both humans and autonomous AI agents.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
from typing import Any

SCHEMA_VERSION = "architec.pc_diagnosis.v1"

BUS_TYPE_NAMES: dict[int, str] = {
    0: "Unknown",
    1: "SCSI",
    2: "ATAPI",
    3: "ATA",
    4: "1394",
    5: "SSA",
    6: "Fibre",
    7: "USB",
    8: "RAID",
    9: "iSCSI",
    10: "SAS",
    11: "SATA",
    12: "SD",
    13: "MMC",
    14: "Virtual",
    15: "FileBackedVirtual",
    16: "Spaces",
    17: "NVMe",
    18: "SCM",
    19: "UFS",
}

IGPU_SUBSTRINGS = (
    "arc(tm) 140v",
    "arc(tm) 130v",
    "arc 140v",
    "arc 130v",
    "arc(tm) graphics",
    "arc graphics",
    "iris(r) xe",
    "uhd graphics",
    "radeon(tm) graphics",
    "amd radeon graphics",
)


def is_igpu_adapter_name(name: str) -> bool:
    low = (name or "").lower()
    if any(k in low for k in ("pro b70", "pro b65", "pro b60", "b580", "b570", "a770", "a750")):
        return False
    return any(k in low for k in IGPU_SUBSTRINGS)


def _query_memory_win32() -> dict[str, Any]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        gib = 1024.0 ** 3
        total_phys = ms.ullTotalPhys / gib
        avail_phys = ms.ullAvailPhys / gib
        commit_lim = ms.ullTotalPageFile / gib
        avail_commit = ms.ullAvailPageFile / gib
        pagefile_est = max(0.0, commit_lim - total_phys)
        return {
            "valid": True,
            "total_phys_gib": round(total_phys, 2),
            "avail_phys_gib": round(avail_phys, 2),
            "commit_limit_gib": round(commit_lim, 2),
            "avail_commit_gib": round(avail_commit, 2),
            "pagefile_approx_gib": round(pagefile_est, 2),
        }
    return {
        "valid": False,
        "total_phys_gib": 0.0,
        "avail_phys_gib": 0.0,
        "commit_limit_gib": 0.0,
        "avail_commit_gib": 0.0,
        "pagefile_approx_gib": 0.0,
    }


def query_memory_info() -> dict[str, Any]:
    if os.name == "nt":
        try:
            return _query_memory_win32()
        except Exception:
            pass
    return {
        "valid": False,
        "total_phys_gib": 0.0,
        "avail_phys_gib": 0.0,
        "commit_limit_gib": 0.0,
        "avail_commit_gib": 0.0,
        "pagefile_approx_gib": 0.0,
    }


def _query_drive_win32(path_str: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "path": path_str,
        "drive_root": "",
        "valid": False,
        "free_gib": 0.0,
        "total_gib": 0.0,
        "device_number": -1,
        "bus_type": "Unknown",
        "is_nvme": False,
        "is_sata_or_slow": False,
    }
    if not path_str:
        return out
    try:
        p = pathlib.Path(path_str)
        drive = p.drive
        if not drive and len(path_str) >= 2 and path_str[1] == ":":
            drive = path_str[:2]
        if not drive:
            return out
        letter = drive[0].upper()
        root = f"{letter}:\\"
        out["drive_root"] = root
        try:
            du = shutil.disk_usage(root)
            gib = 1024.0 ** 3
            out["free_gib"] = round(du.free / gib, 2)
            out["total_gib"] = round(du.total / gib, 2)
            out["valid"] = True
        except OSError:
            return out

        k32 = ctypes.windll.kernel32
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
        FILE_SHARE_READ = 0x00000001
        FILE_SHARE_WRITE = 0x00000002
        OPEN_EXISTING = 3
        IOCTL_STORAGE_GET_DEVICE_NUMBER = 0x002D1080
        IOCTL_STORAGE_QUERY_PROPERTY = 0x002D1400

        k32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.DeviceIoControl.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
            ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
        ]
        k32.DeviceIoControl.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        vol_path = f"\\\\.\\{letter}:"
        h = k32.CreateFileW(vol_path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, None, OPEN_EXISTING, 0, None)
        if h and h != INVALID_HANDLE_VALUE:
            try:
                class STORAGE_DEVICE_NUMBER(ctypes.Structure):
                    _fields_ = [
                        ("DeviceType", wintypes.DWORD),
                        ("DeviceNumber", wintypes.DWORD),
                        ("PartitionNumber", wintypes.DWORD),
                    ]

                sdn = STORAGE_DEVICE_NUMBER()
                returned = wintypes.DWORD(0)
                if k32.DeviceIoControl(
                    h, IOCTL_STORAGE_GET_DEVICE_NUMBER, None, 0,
                    ctypes.byref(sdn), ctypes.sizeof(sdn), ctypes.byref(returned), None
                ):
                    out["device_number"] = int(sdn.DeviceNumber)

                class STORAGE_PROPERTY_QUERY(ctypes.Structure):
                    _fields_ = [
                        ("PropertyId", wintypes.DWORD),
                        ("QueryType", wintypes.DWORD),
                        ("AdditionalParameters", ctypes.c_ubyte * 1),
                    ]

                q = STORAGE_PROPERTY_QUERY()
                q.PropertyId = 0  # StorageDeviceProperty
                q.QueryType = 0   # PropertyStandardQuery
                buf = (ctypes.c_ubyte * 1024)()
                returned2 = wintypes.DWORD(0)
                if k32.DeviceIoControl(
                    h, IOCTL_STORAGE_QUERY_PROPERTY, ctypes.byref(q), ctypes.sizeof(q),
                    ctypes.byref(buf), ctypes.sizeof(buf), ctypes.byref(returned2), None
                ) and returned2.value >= 32:
                    # STORAGE_DEVICE_DESCRIPTOR.BusType is at offset 28 (uint32)
                    bus_code = int.from_bytes(bytes(buf[28:32]), "little")
                    bname = BUS_TYPE_NAMES.get(bus_code, "Unknown")
                    out["bus_type"] = bname
                    out["is_nvme"] = (bus_code == 17)
                    out["is_sata_or_slow"] = bus_code in (11, 3, 2, 7, 12, 13)
            finally:
                k32.CloseHandle(h)
    except Exception:
        pass
    return out


def enumerate_fixed_drives() -> list[dict[str, Any]]:
    drives: list[dict[str, Any]] = []
    if os.name != "nt":
        return drives
    try:
        k32 = ctypes.windll.kernel32
        mask = k32.GetLogicalDrives()
        DRIVE_FIXED = 3
        for idx in range(26):
            if not (mask & (1 << idx)):
                continue
            letter = chr(ord("A") + idx)
            root = f"{letter}:\\"
            if k32.GetDriveTypeW(root) == DRIVE_FIXED:
                info = _query_drive_win32(root)
                if info["valid"]:
                    drives.append(info)
    except Exception:
        pass
    return drives


def query_gpu_via_dxgi_registry_or_logs(root: pathlib.Path, launcher_env: dict[str, Any]) -> dict[str, Any]:
    # 1. Prefer launcher's hardware-diagnosis.json if recently generated and valid
    hw_log = root / "logs" / "hardware-diagnosis.json"
    if hw_log.is_file():
        try:
            d = json.loads(hw_log.read_text(encoding="utf-8"))
            gpu = d.get("hardware", {}).get("gpu", {})
            if isinstance(gpu, dict) and gpu.get("detected"):
                return {
                    "detected": True,
                    "adapter_name": str(gpu.get("adapter_name", "")),
                    "dedicated_vram_gib": round(float(gpu.get("dedicated_vram_gib", 0.0)), 2),
                    "shared_mem_gib": round(float(gpu.get("shared_mem_gib", 0.0)), 2),
                    "is_igpu_uma": bool(gpu.get("is_igpu_uma", False)),
                    "source": "logs/hardware-diagnosis.json",
                }
        except Exception:
            pass

    # 2. Pure Windows registry Video adapter probe (zero external tools / zero PowerShell spawn)
    if os.name == "nt":
        try:
            import winreg  # stdlib on Windows

            base_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
            candidates: list[dict[str, Any]] = []
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base_key) as root_k:
                i = 0
                while True:
                    try:
                        sub = winreg.EnumKey(root_k, i)
                        i += 1
                    except OSError:
                        break
                    if not re.fullmatch(r"\d{4}", sub):
                        continue
                    try:
                        with winreg.OpenKey(root_k, sub) as sk:
                            desc = ""
                            for kname in ("DriverDesc", "HardwareInformation.AdapterString"):
                                try:
                                    val, _ = winreg.QueryValueEx(sk, kname)
                                    if isinstance(val, bytes):
                                        val = val.decode("utf-16-le", errors="ignore").rstrip("\x00")
                                    if val:
                                        desc = str(val).strip()
                                        break
                                except OSError:
                                    pass
                            if not desc or "microsoft basic" in desc.lower():
                                continue
                            qw_mem = 0
                            for mkey in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                                try:
                                    val, _ = winreg.QueryValueEx(sk, mkey)
                                    if isinstance(val, int) and val > 0:
                                        qw_mem = val
                                        break
                                    if isinstance(val, bytes) and len(val) in (4, 8):
                                        qw_mem = int.from_bytes(val, "little")
                                        break
                                except OSError:
                                    pass
                            vram_gib = round(qw_mem / (1024.0 ** 3), 2) if qw_mem > 0 else 0.0
                            igpu = is_igpu_adapter_name(desc) or (vram_gib < 4.0 and "intel" in desc.lower())
                            candidates.append({
                                "detected": True,
                                "adapter_name": desc,
                                "dedicated_vram_gib": vram_gib,
                                "shared_mem_gib": 0.0,
                                "is_igpu_uma": igpu,
                                "source": "winreg_display_class",
                            })
                    except OSError:
                        continue
            if candidates:
                dgpu = [c for c in candidates if not c["is_igpu_uma"] and c["dedicated_vram_gib"] >= 4.0]
                if dgpu:
                    dgpu.sort(key=lambda x: x["dedicated_vram_gib"], reverse=True)
                    return dgpu[0]
                candidates.sort(key=lambda x: x["dedicated_vram_gib"], reverse=True)
                return candidates[0]
        except Exception:
            pass

    return {
        "detected": False,
        "adapter_name": str(launcher_env.get("gpu_adapter_name", "")),
        "dedicated_vram_gib": 0.0,
        "shared_mem_gib": 0.0,
        "is_igpu_uma": False,
        "source": "fallback",
    }


def find_launcher_exe(root: pathlib.Path, override: str) -> pathlib.Path | None:
    if override:
        p = pathlib.Path(override)
        return p if p.is_file() else None
    candidates = [
        root / "ArcHitecture-Launcher.exe",
        root / "bin" / "architec-launcher.exe",
        root / "build" / "architec-launcher.exe",
        root / "build-v3" / "architec-launcher.exe",
        root / "build_v3" / "architec-launcher.exe",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def run_launcher_check_env(launcher_exe: pathlib.Path | None, root: pathlib.Path, cfg_path: str) -> dict[str, Any]:
    if not launcher_exe or not launcher_exe.is_file():
        return {"invoked": False, "ok": False, "data": {}}
    cmd = [str(launcher_exe), "--check-env", "--root", str(root)]
    if cfg_path:
        cmd.extend(["--config", cfg_path])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        if r.returncode == 0 and r.stdout.strip():
            data = json.loads(r.stdout)
            return {"invoked": True, "ok": True, "exe": str(launcher_exe), "data": data}
        return {"invoked": True, "ok": False, "exe": str(launcher_exe), "returncode": r.returncode, "data": {}}
    except Exception as e:
        return {"invoked": True, "ok": False, "exe": str(launcher_exe), "error": str(e), "data": {}}


def compute_recommendation(
    memory: dict[str, Any],
    gpu: dict[str, Any],
    storage: dict[str, Any],
    discovered_packs: list[dict[str, Any]],
) -> dict[str, Any]:
    phys_gib = float(memory.get("total_phys_gib", 0.0))
    commit_gib = float(memory.get("commit_limit_gib", 0.0))
    vram_gib = float(gpu.get("dedicated_vram_gib", 0.0))
    is_uma = bool(gpu.get("is_igpu_uma", False))
    dual_nvme = bool(storage.get("dual_nvme_distinct_physical_disks", False))

    pack_names = " ".join(
        str(p.get("folder", "")) + " " + str(p.get("display_name", "")) + " " + str(p.get("path", ""))
        for p in discovered_packs
    ).lower()
    has_ds4_pack = ("pack_iq1s" in pack_names) or ("deepseek" in pack_names)
    has_ud_iq4 = ("ud_iq4_xs" in pack_names) or ("iq4_xs" in pack_names)
    has_iq3 = ("iq3_s" in pack_names)

    warnings: list[str] = []
    if is_uma or (gpu.get("detected") and vram_gib < 16.0) or (memory.get("valid") and phys_gib < 28.0):
        profile = "S"
        max_ctx = 65536 if phys_gib >= 28.0 else 32768
        mem_profile = "low-ram" if phys_gib < 48.0 else "standard"
        ds4_speed = None
        rationale = "iGPU UMA or <16 GiB VRAM or <28 GiB RAM detected; ArcHitecture-S (Qwen4-35B-A3B) is required."
    elif memory.get("valid") and phys_gib < 56.0:
        profile = "L"
        max_ctx = 131072
        mem_profile = "low-ram"
        ds4_speed = None
        rationale = "28..55 GiB RAM detected with discrete GPU; ArcHitecture-L (Gyro-M TQ2_0, 128K) fits safely."
        if commit_gib > 0.0 and commit_gib < 64.0:
            warnings.append("PAGEFILE_COMMIT_BELOW_64GIB")
    elif (
        phys_gib >= 56.0
        and (not gpu.get("detected") or vram_gib >= 28.0)
        and dual_nvme
        and has_ds4_pack
    ):
        profile = "X"
        max_ctx = 262144
        mem_profile = "standard"
        ds4_speed = "lossless"
        rationale = "64GB+ RAM, 32GB-class dGPU, Dual distinct NVMe SSDs, and DeepSeek-V4.1 pack detected; ArcHitecture-X ready."
        if commit_gib > 0.0 and commit_gib < 80.0:
            warnings.append("DS4_COMMIT_BELOW_80GIB")
    else:
        profile = "H" if (has_ud_iq4 or not has_iq3) else "N"
        max_ctx = 262144
        mem_profile = "standard"
        ds4_speed = None
        rationale = "64GB+ RAM and discrete GPU detected; ArcHitecture-H (UD-IQ4_XS) or ArcHitecture-N (GSQ-RCO-IQ3_S) recommended."
        if has_ds4_pack and not dual_nvme:
            warnings.append("DS4_MISSING_DUAL_DISTINCT_NVME")

    prim = storage.get("primary_drive", {})
    mir = storage.get("mirror_drive", {})
    if prim.get("valid") and prim.get("is_sata_or_slow"):
        warnings.append("PRIMARY_STORAGE_IS_SLOW_BUS")
    if mir.get("valid") and mir.get("is_sata_or_slow"):
        warnings.append("MIRROR_STORAGE_IS_SLOW_BUS")
    if storage.get("same_physical_disk_for_mirror"):
        warnings.append("MIRROR_ON_SAME_PHYSICAL_SSD")

    return {
        "profile": profile,
        "max_context": max_ctx,
        "memory_profile": mem_profile,
        "ds4_speed_mode": ds4_speed,
        "default_temperature": None,
        "reasoning_budget_tokens": 0,
        "control_vector_enabled": False,
        "warnings": warnings,
        "rationale": rationale,
    }


def validate_diagnosis_schema(doc: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not isinstance(doc, dict):
        return ["root must be a JSON object"]
    if doc.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"schema_version must be {SCHEMA_VERSION!r}")
    for key in ("platform", "cpu", "memory", "gpu", "storage", "launcher_env", "recommendation"):
        if key not in doc or not isinstance(doc[key], dict):
            errs.append(f"missing object key: {key}")
    mem = doc.get("memory", {})
    for k in ("valid", "total_phys_gib", "commit_limit_gib", "pagefile_approx_gib"):
        if k not in mem:
            errs.append(f"memory.{k} missing")
    gpu = doc.get("gpu", {})
    for k in ("detected", "adapter_name", "dedicated_vram_gib", "is_igpu_uma"):
        if k not in gpu:
            errs.append(f"gpu.{k} missing")
    st = doc.get("storage", {})
    for k in ("fixed_drives", "nvme_physical_disk_count", "dual_nvme_distinct_physical_disks",
              "primary_drive", "mirror_drive", "same_physical_disk_for_mirror"):
        if k not in st:
            errs.append(f"storage.{k} missing")
    rec = doc.get("recommendation", {})
    if rec.get("profile") not in ("X", "H", "N", "M5", "L", "S"):
        errs.append(f"recommendation.profile invalid: {rec.get('profile')!r}")
    if not isinstance(rec.get("max_context"), int) or rec["max_context"] < 4096:
        errs.append("recommendation.max_context must be int >= 4096")
    if rec.get("control_vector_enabled") is not False:
        errs.append("recommendation.control_vector_enabled must default to False")
    if not isinstance(rec.get("warnings"), list):
        errs.append("recommendation.warnings must be list")
    return errs


def collect_diagnosis(
    root: pathlib.Path,
    launcher_exe: pathlib.Path | None = None,
    cfg_path: str = "",
    primary_path: str = "",
    mirror_path: str = "",
) -> dict[str, Any]:
    l_env = run_launcher_check_env(launcher_exe, root, cfg_path)
    ldata = l_env.get("data", {}) if isinstance(l_env.get("data"), dict) else {}

    mem = query_memory_info()
    if not mem["valid"] and ldata.get("ram_total_phys_gib"):
        phys = float(ldata.get("ram_total_phys_gib", 0.0))
        comm = float(ldata.get("ram_commit_limit_gib", 0.0))
        mem = {
            "valid": True,
            "total_phys_gib": round(phys, 2),
            "avail_phys_gib": 0.0,
            "commit_limit_gib": round(comm, 2),
            "avail_commit_gib": 0.0,
            "pagefile_approx_gib": round(max(0.0, comm - phys), 2),
        }

    gpu = query_gpu_via_dxgi_registry_or_logs(root, ldata)
    fixed = enumerate_fixed_drives()
    nvme_disks = {d["device_number"] for d in fixed if d.get("is_nvme") and d.get("device_number", -1) >= 0}

    prim_target = primary_path or str(ldata.get("model_pack_path") or root)
    prim_info = _query_drive_win32(prim_target) if os.name == "nt" else {
        "path": prim_target, "drive_root": "", "valid": False, "free_gib": 0.0, "total_gib": 0.0,
        "device_number": -1, "bus_type": "Unknown", "is_nvme": False, "is_sata_or_slow": False,
    }
    mir_info = _query_drive_win32(mirror_path) if (os.name == "nt" and mirror_path) else {
        "path": mirror_path, "drive_root": "", "valid": False, "free_gib": 0.0, "total_gib": 0.0,
        "device_number": -1, "bus_type": "Unknown", "is_nvme": False, "is_sata_or_slow": False,
    }
    same_disk = bool(
        prim_info["valid"]
        and mir_info["valid"]
        and prim_info["device_number"] >= 0
        and mir_info["device_number"] >= 0
        and prim_info["device_number"] == mir_info["device_number"]
    )
    storage = {
        "fixed_drives": fixed,
        "nvme_physical_disk_count": len(nvme_disks),
        "dual_nvme_distinct_physical_disks": len(nvme_disks) >= 2,
        "primary_drive": prim_info,
        "mirror_drive": mir_info,
        "same_physical_disk_for_mirror": same_disk,
    }

    discovered = ldata.get("discovered_packs", [])
    if not isinstance(discovered, list):
        discovered = []
    rec = compute_recommendation(mem, gpu, storage, discovered)

    return {
        "schema_version": SCHEMA_VERSION,
        "platform": {
            "os": platform.system(),
            "release": platform.release(),
            "arch": platform.machine(),
            "python": platform.python_version(),
        },
        "cpu": {
            "isa": str(ldata.get("cpu_isa") or "unknown"),
            "logical_cores": os.cpu_count() or 0,
        },
        "memory": mem,
        "gpu": gpu,
        "storage": storage,
        "launcher_env": {
            "invoked": bool(l_env.get("invoked", False)),
            "ok": bool(l_env.get("ok", False)),
            "ready_to_launch": bool(ldata.get("ready_to_launch", False)),
            "ready_to_build": bool(ldata.get("ready_to_build", False)),
            "discovered_packs_count": len(discovered),
            "discovered_packs": discovered,
        },
        "recommendation": rec,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ArcHitecture headless PC hardware & environment diagnosis")
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--launcher-exe", default="", help="Path to architec-launcher.exe (optional)")
    ap.add_argument("--config", default="", help="Optional config JSON passed to --check-env")
    ap.add_argument("--primary-path", default="", help="Primary model/pack path for storage bus check")
    ap.add_argument("--mirror-path", default="", help="Optional mirror path (for ArcHitecture-X dual-NVMe check)")
    ap.add_argument("--json", action="store_true", help="Emit strict JSON schema to stdout")
    ap.add_argument("--out", default="", help="Write JSON output to file path")
    ap.add_argument("--validate-schema", action="store_true", help="Validate output against architec.pc_diagnosis.v1")
    args = ap.parse_args(argv)

    root = pathlib.Path(args.root).resolve()
    launcher = find_launcher_exe(root, args.launcher_exe)
    doc = collect_diagnosis(root, launcher, args.config, args.primary_path, args.mirror_path)

    errs = validate_diagnosis_schema(doc)
    if args.validate_schema and errs:
        for e in errs:
            print(f"SCHEMA ERROR: {e}", file=sys.stderr)
        return 2

    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8", newline="\n")

    if args.json:
        sys.stdout.write(text)
    else:
        rec = doc["recommendation"]
        mem = doc["memory"]
        gpu = doc["gpu"]
        st = doc["storage"]
        print(f"ArcHitecture PC Diagnosis ({SCHEMA_VERSION})")
        print(f"  CPU ISA   : {doc['cpu']['isa']} ({doc['cpu']['logical_cores']} threads)")
        print(f"  RAM/Commit: {mem['total_phys_gib']} GiB phys / {mem['commit_limit_gib']} GiB commit (pagefile ~{mem['pagefile_approx_gib']} GiB)")
        print(f"  GPU       : {gpu['adapter_name'] or 'unknown'} ({gpu['dedicated_vram_gib']} GiB VRAM, UMA={gpu['is_igpu_uma']})")
        print(f"  NVMe Disks: {st['nvme_physical_disk_count']} distinct physical NVMe (dual={st['dual_nvme_distinct_physical_disks']})")
        print(f"  Recommend : Profile {rec['profile']} | ctx={rec['max_context']} | mem={rec['memory_profile']} | speed={rec['ds4_speed_mode']}")
        if rec["warnings"]:
            print(f"  Warnings  : {', '.join(rec['warnings'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
